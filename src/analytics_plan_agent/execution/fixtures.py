"""Recorded warehouse answers for evaluation and tests; production never imports this.

The executor replays measured answers, but refuses exactly what a warehouse
executor refuses: nothing here relaxes the boundary, approval, gate or verifier.
"""

import hashlib
import hmac
import json
import secrets
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import monotonic
from typing import Any

from pydantic import Field, TypeAdapter, ValidationError

from ..analysis.verifier import verify, verify_raw_sql
from ..domain.errors import AnalysisError
from ..domain.models import (
    AnalysisPlan,
    Cell,
    CompiledQuery,
    QueryResult,
    VerificationReport,
)
from ..domain.parameters import SqlParameter, StrictModel
from ..semantic.catalog import SemanticCatalog
from ..sql.compiler import compile_query
from ..sql.dialects import SqlDialect
from ..sql.fingerprint import fingerprint
from ..sql.gate_l3 import check_query_runtime, guard_deadline
from ..sql.gate_models import (
    ColumnType,
    ExplainPlanSummary,
    GateMode,
    RuntimeGuardReport,
    WarehouseType,
)
from ..sql.safety import check_query, check_query_static
from .approval import consume
from .boundary import (
    AttestationVerifier,
    BoundaryAttestation,
    ExecutionBoundary,
    ExecutionLimits,
    ExecutionMode,
)
from .executor import PlanOnlyExecutor
from .metadata import ColumnMetadata

_FANOUT = {"DIM_KEY_NOT_UNIQUE", "CTE_GRAIN_NOT_UNIQUE", "JOIN_FANOUT_DETECTED"}


def _exactly[T](kind: type[T]) -> Callable[[object], T]:
    def check(value: object) -> T:
        # An isinstance check would also accept True as an integer.
        if type(value) is not kind:
            raise ValueError("A recorded cell does not have its column type")
        return value

    return check


def _decimal(value: object) -> Decimal:
    return Decimal(_exactly(str)(value))


def _date(value: object) -> date:
    return date.fromisoformat(_exactly(str)(value))


# JSON has no dates or decimals, so the column type restores the measured value.
# A result cell holds a midnight TIMESTAMP as a date, and cannot hold a BOOLEAN.
_DECODERS: dict[WarehouseType, Callable[[object], Cell]] = {
    WarehouseType.VARCHAR: _exactly(str),
    WarehouseType.INTEGER: _exactly(int),
    WarehouseType.BIGINT: _exactly(int),
    WarehouseType.DOUBLE: _exactly(float),
    WarehouseType.FLOAT: _exactly(float),
    WarehouseType.DECIMAL: _decimal,
    WarehouseType.DATE: _date,
    WarehouseType.TIMESTAMP: _date,
}


def _encoded(value: Cell) -> object:
    if isinstance(value, date):
        return value.isoformat()
    return str(value) if isinstance(value, Decimal) else value


class RecordedResult(StrictModel):
    """A ``QueryResult`` in JSON, with the column types needed to read it back."""

    columns: list[str]
    column_types: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    elapsed_ms: int = Field(default=0, ge=0)

    @classmethod
    def encode(
        cls, result: QueryResult, column_types: Sequence[str]
    ) -> "RecordedResult":
        return cls(
            columns=result.columns,
            column_types=list(column_types),
            rows=[{k: _encoded(v) for k, v in row.items()} for row in result.rows],
            row_count=result.row_count,
        )

    def decode(self) -> QueryResult:
        """Build a fresh result; raises ValueError for a recording it cannot trust."""
        try:
            decoders = {
                name: _DECODERS[ColumnType.parse(sql_type).kind]
                for name, sql_type in zip(self.columns, self.column_types, strict=True)
            }
            if self.row_count != len(self.rows) or any(
                row.keys() != decoders.keys() for row in self.rows
            ):
                raise ValueError("The recorded rows break the recorded shape")
            rows = [
                {
                    name: None if row[name] is None else decode(row[name])
                    for name, decode in decoders.items()
                }
                for row in self.rows
            ]
        except (KeyError, InvalidOperation):
            raise ValueError("A recorded cell does not have its column type") from None
        return QueryResult(
            columns=list(self.columns),
            rows=rows,
            row_count=self.row_count,
            elapsed_ms=self.elapsed_ms,
        )


class RecordedExecution(StrictModel):
    """Every answer that one approved query needs, keyed by statement fingerprint."""

    dialect: SqlDialect
    describe: list[tuple[str, str]]
    # Types of the CTEs, UNION branches and join keys that the L3 guard describes.
    scopes: dict[str, list[tuple[str, str]]]
    explain: ExplainPlanSummary
    probes: dict[str, list[tuple[Cell, ...]]]
    result: RecordedResult
    controls: dict[str, RecordedResult]


class RecordedSchema(StrictModel):
    dialect: SqlDialect
    tables: dict[str, list[ColumnMetadata]]


def _load[T](path: Path, kind: type[T]) -> T:
    try:
        return TypeAdapter(kind).validate_json(path.read_bytes())
    except (OSError, ValidationError):
        raise AnalysisError("FIXTURE_INVALID", path.name) from None


def load_recordings(path: Path) -> dict[str, RecordedExecution]:
    """Read recorded executions, keyed by the fingerprint of the main query."""
    return _load(path, dict[str, RecordedExecution])


class FixtureAttestationVerifier:
    """Signs and checks boundaries with a key that exists only in this object."""

    issuer = "fixture"
    key_id = "in-memory"

    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def _signature(self, attestation: BoundaryAttestation) -> str:
        payload = attestation.model_dump_json(exclude={"signature"})
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()

    def sign(self, attestation: BoundaryAttestation) -> BoundaryAttestation:
        signature = self._signature(attestation)
        return attestation.model_copy(update={"signature": signature})

    def attest(
        self, catalog: SemanticCatalog, *, limits: ExecutionLimits | None = None
    ) -> ExecutionBoundary:
        """An executable boundary for replay, which never reaches a warehouse."""
        dialect = catalog.dialect
        limits = limits or PlanOnlyExecutor(catalog, dialect=dialect).boundary.limits
        now = datetime.now(UTC)
        unsigned = BoundaryAttestation(
            attestation_id=secrets.token_hex(16),
            dialect=dialect,
            issuer=self.issuer,
            key_id=self.key_id,
            signature="",
            read_only_enforced=True,
            principal_scoped=True,
            configured_cap_bytes=limits.max_scan_bytes,
            overshoot_bound_bytes=0,
            guaranteed_worst_case_bytes=limits.max_scan_bytes,
            policy_fingerprint=limits.policy_fingerprint(dialect, catalog.fingerprint),
            issued_at=now,
            expires_at=now + timedelta(hours=1),
        )
        return ExecutionBoundary(
            dialect=dialect,
            mode=ExecutionMode.AUTO_EXEC_ENABLED,
            limits=limits,
            attestation=self.sign(unsigned),
        )

    def verify(
        self,
        attestation: BoundaryAttestation,
        *,
        expected_dialect: SqlDialect,
        expected_policy_fingerprint: str,
        now: datetime,
    ) -> bool:
        return (
            (attestation.issuer, attestation.key_id) == (self.issuer, self.key_id)
            and hmac.compare_digest(
                attestation.signature.encode(), self._signature(attestation).encode()
            )
            and attestation.dialect == expected_dialect
            and attestation.policy_fingerprint == expected_policy_fingerprint
            and attestation.issued_at <= now < attestation.expires_at
        )


class FixtureWarehouseExecutor:
    """Replays recorded executions; without a proven boundary it refuses them all."""

    def __init__(
        self,
        catalog: SemanticCatalog,
        recordings: Mapping[str, RecordedExecution],
        *,
        boundary: ExecutionBoundary | None = None,
        attestation_verifier: AttestationVerifier | None = None,
        dialect: SqlDialect | None = None,
    ) -> None:
        self.catalog = catalog
        self.recordings = recordings
        self.dialect = dialect or catalog.dialect
        self.boundary = (
            boundary or PlanOnlyExecutor(catalog, dialect=self.dialect).boundary
        )
        self.attestation_verifier = attestation_verifier
        self.db_calls = 0
        self._recording: RecordedExecution | None = None
        self._approved_query: CompiledQuery | None = None
        self._executed = False
        self._guard_report: RuntimeGuardReport | None = None

    @classmethod
    def load(cls, path: Path, catalog: SemanticCatalog) -> "FixtureWarehouseExecutor":
        """Replay the recordings in ``path`` behind a boundary signed in memory."""
        verifier = FixtureAttestationVerifier()
        return cls(
            catalog,
            load_recordings(path),
            boundary=verifier.attest(catalog),
            attestation_verifier=verifier,
        )

    def _require_boundary(self, query: CompiledQuery) -> None:
        reasons = self.boundary.verify_or_reasons(
            catalog_dialect=self.catalog.dialect,
            executor_dialect=self.dialect,
            current_policy_fingerprint=self.boundary.limits.policy_fingerprint(
                self.boundary.dialect, self.catalog.fingerprint
            ),
            verifier=self.attestation_verifier,
            query_dialect=query.dialect,
        )
        if reasons:
            raise AnalysisError("BOUNDARY_UNVERIFIED", ", ".join(reasons))

    def _fingerprint(self, sql: str, params: list[SqlParameter]) -> str:
        return fingerprint(sql, params, self.catalog.version)

    def _find(self, query: CompiledQuery) -> RecordedExecution:
        key = self._fingerprint(query.sql_template, query.params)
        if key != query.query_fingerprint:
            raise AnalysisError("APPROVAL_REQUIRED")
        recording = self.recordings.get(key)
        # The fingerprint does not cover the dialect, whose answers may differ.
        if recording is None or recording.dialect != query.dialect:
            raise AnalysisError("FIXTURE_NOT_RECORDED")
        return recording

    @contextmanager
    def approved(
        self, directory: Path, run_id: str, query: CompiledQuery
    ) -> Iterator[None]:
        # Nothing that is bound to fail may spend the single-use approval.
        self._require_boundary(query)
        check_query(query, self.catalog)
        recording = self._find(query)
        consume(directory, run_id, query)
        self._recording = recording
        self._approved_query = query.model_copy(deep=True)
        self._guard_report = None
        self._executed = False
        try:
            yield
        finally:
            self._recording = None
            self._approved_query = None
            self._guard_report = None

    def _open(self) -> tuple[RecordedExecution, str]:
        """The approved recording and the fingerprint of its main query."""
        if self._recording is None or self._approved_query is None:
            raise AnalysisError("APPROVAL_REQUIRED")
        return self._recording, self._approved_query.query_fingerprint

    def _replay[T](
        self, recorded: Mapping[str, T], sql: str, params: list[SqlParameter]
    ) -> T:
        """Count one warehouse call and look up its recorded answer."""
        self.db_calls += 1
        key = self._fingerprint(sql, params)
        if key not in recorded:
            raise AnalysisError("FIXTURE_NOT_RECORDED")
        return recorded[key]

    @contextmanager
    def _timed(self, deadline: float) -> Iterator[None]:
        """Refuse a replay that ends late, as a warehouse cuts off such a call."""
        yield
        if monotonic() >= deadline:
            raise AnalysisError("DB_TIMEOUT")

    @contextmanager
    def _probe_call(self) -> Iterator[None]:
        """Bound a probe by the guard deadline and the attested probe timeout."""
        now = monotonic()
        if now >= guard_deadline.get():
            raise AnalysisError("DB_TIMEOUT")
        limit = now + self.boundary.limits.probe_timeout_seconds
        with self._timed(min(guard_deadline.get(), limit)):
            yield

    def describe_query(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[str, ColumnType]]:
        recording, main = self._open()
        described = {**recording.scopes, main: recording.describe}
        with self._probe_call():
            columns = self._replay(described, sql, params)
        return [(name, ColumnType.parse(raw, self.dialect)) for name, raw in columns]

    def explain_query(self, sql: str, params: list[SqlParameter]) -> ExplainPlanSummary:
        recording, main = self._open()
        with self._probe_call():
            return self._replay({main: recording.explain}, sql, params)

    def execute_probe(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[Cell, ...]]:
        recording, _ = self._open()
        with self._probe_call():
            return list(self._replay(recording.probes, sql, params))

    def guard(self, query: CompiledQuery) -> RuntimeGuardReport:
        if self._approved_query is None or query != self._approved_query:
            raise AnalysisError("APPROVAL_REQUIRED")
        if self._guard_report is None:
            self._guard_report = check_query_runtime(query, self.catalog, self)
        report = self._guard_report
        if not report.passed:
            rejection = report.rejection
            assert rejection is not None
            code = (
                "JOIN_FANOUT_DETECTED"
                if rejection.reason_code in _FANOUT
                else "SQL_SAFETY_REJECTED"
            )
            raise AnalysisError(code, rejection.reason_code, rejection=rejection)
        return report

    def run(self, query: CompiledQuery) -> QueryResult:
        if query != self._approved_query or self._executed:
            raise AnalysisError("APPROVAL_REQUIRED")
        self._executed = True
        self.guard(query)
        return self._read(query)

    def verify(
        self, plan: AnalysisPlan | None, query: CompiledQuery, raw: QueryResult
    ) -> VerificationReport:
        if (
            not self._executed
            or query != self._approved_query
            or self._guard_report is None
        ):
            raise AnalysisError("APPROVAL_REQUIRED")
        if query.origin == "raw_sql":
            return verify_raw_sql(query, raw, self.catalog, self._guard_report)
        if plan is None or compile_query(plan, self.catalog) != query:
            raise AnalysisError("APPROVAL_REQUIRED")
        return verify(
            plan,
            query,
            raw,
            self.catalog,
            self._read,
            run_control=self._run_control,
            runtime_guard=self._guard_report,
        )

    def _run_control(self, query: CompiledQuery) -> QueryResult:
        """Run the compiler's own group count, the only INTERNAL_CONTROL caller."""
        return self._read(query, GateMode.INTERNAL_CONTROL)

    def _read(self, query: CompiledQuery, mode: GateMode | None = None) -> QueryResult:
        recording, main = self._open()
        check_query_static(query, self.catalog, mode=mode)
        limits = self.boundary.limits
        results = {**recording.controls, main: recording.result}
        with self._timed(monotonic() + limits.query_timeout_seconds):
            recorded = self._replay(results, query.sql_template, query.params)
            if recorded.elapsed_ms > limits.query_timeout_seconds * 1000:
                raise AnalysisError("DB_TIMEOUT")
            try:
                result = recorded.decode()
            except ValueError:
                raise AnalysisError("RESULT_CONTRACT_FAILED") from None
        size = len(json.dumps(result.rows, default=str, ensure_ascii=False).encode())
        if len(result.rows) > limits.max_result_rows or size > limits.max_result_bytes:
            raise AnalysisError("RESULT_TOO_LARGE")
        return result


class FixtureMetadataProvider:
    """Column metadata from a recorded schema."""

    def __init__(self, schema: RecordedSchema) -> None:
        self._schema = schema

    @classmethod
    def load(cls, path: Path) -> "FixtureMetadataProvider":
        return cls(_load(path, RecordedSchema))

    @property
    def dialect(self) -> SqlDialect:
        return self._schema.dialect

    def list_table_columns(
        self, tables: Sequence[str]
    ) -> dict[str, list[ColumnMetadata]]:
        if missing := set(tables) - self._schema.tables.keys():
            raise AnalysisError("SCHEMA_MISMATCH", ", ".join(sorted(missing)))
        return {table: list(self._schema.tables[table]) for table in tables}

    def verify_catalog_schema(self, catalog: SemanticCatalog) -> None:
        """Require exactly the catalog's columns, each with its exact type."""
        if catalog.dialect != self.dialect:
            raise AnalysisError("SCHEMA_MISMATCH", "dialect")
        rules = catalog.raw["tables"]
        for table, columns in self.list_table_columns(list(rules)).items():
            expected = {
                name: catalog.column_type(table, name)
                for name in rules[table]["allowed_columns"]
            }
            try:
                actual = {
                    c.name: ColumnType.parse(c.sql_type, self.dialect) for c in columns
                }
            except ValueError:  # A type outside the warehouse contract.
                raise AnalysisError("SCHEMA_MISMATCH", table) from None
            if len(columns) != len(actual) or actual != expected:
                raise AnalysisError("SCHEMA_MISMATCH", table)
