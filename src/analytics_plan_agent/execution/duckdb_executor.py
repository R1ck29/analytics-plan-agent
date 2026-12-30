"""Temporary warehouse executor over one local, read-only DuckDB file.

It stands in for a Trino warehouse so that the recorded evaluations keep
running until recorded fixtures replace the local database.
"""

import hashlib
import hmac
import json
import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Timer
from time import monotonic
from typing import Any

import duckdb
from pydantic import ValidationError

from ..analysis.verifier import verify, verify_raw_sql
from ..domain.errors import AnalysisError
from ..domain.models import (
    AnalysisPlan,
    Cell,
    CompiledQuery,
    QueryResult,
    SqlParameter,
    VerificationReport,
)
from ..semantic.catalog import SemanticCatalog
from ..sql.compiler import compile_query
from ..sql.dialects import SqlDialect
from ..sql.gate_l3 import check_query_runtime, guard_deadline
from ..sql.gate_models import (
    ColumnType,
    ExplainPlanSummary,
    GateMode,
    RuntimeGuardReport,
)
from ..sql.safety import check_query, check_query_static
from .approval import consume
from .boundary import BoundaryAttestation, ExecutionBoundary, ExecutionMode
from .executor import PlanOnlyExecutor

# Trino's DATE_TRUNC returns the type of its argument; DuckDB always returns a
# TIMESTAMP.
_TRINO_DATE_TRUNC = (
    "CREATE TEMP MACRO date_trunc(part, value DATE) AS "
    "CAST(system.main.date_trunc(part, value) AS DATE), "
    "(part, value TIMESTAMP) AS system.main.date_trunc(part, value)"
)
_NESTED_LOOPS = {"NESTED_LOOP_JOIN", "BLOCKWISE_NL_JOIN", "PIECEWISE_MERGE_JOIN"}


@contextmanager
def connect(db: Path, catalog: SemanticCatalog) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open ``db`` read-only and bounded. Only Trino SQL can run on DuckDB."""
    if catalog.dialect is not SqlDialect.TRINO:
        raise AnalysisError("BOUNDARY_UNVERIFIED")
    with duckdb.connect(
        str(db),
        read_only=True,
        config={
            "enable_external_access": "false",
            "memory_limit": "256MB",
            "threads": "1",
        },
    ) as connection:
        connection.execute(_TRINO_DATE_TRUNC)
        yield connection


class _LocalAttestor:
    """Sign and check the boundary of a file that this process opens itself.

    A real warehouse needs an attestation issued outside the agent. A local
    synthetic file has no principal or metered scan to attest, so the key lives
    only in this process, and nothing signed here is valid anywhere else.
    """

    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def _signature(self, attestation: BoundaryAttestation) -> str:
        payload = attestation.model_dump_json(exclude={"signature"})
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()

    def attest(self, db: Path, catalog: SemanticCatalog) -> ExecutionBoundary:
        plan_only = PlanOnlyExecutor(catalog).boundary
        limits = plan_only.limits
        # The file size stands in for the scan cap of a warehouse. Without a
        # readable file there is nothing to attest, and no approval to spend.
        try:
            size = db.stat().st_size if db.is_file() else 0
        except OSError:
            size = 0
        if not size:
            return plan_only
        now = datetime.now(UTC)
        unsigned = BoundaryAttestation(
            attestation_id=secrets.token_hex(16),
            dialect=SqlDialect.TRINO,
            issuer="local-file",
            key_id="in-process",
            signature="",
            read_only_enforced=True,
            principal_scoped=True,
            configured_cap_bytes=size,
            overshoot_bound_bytes=0,
            guaranteed_worst_case_bytes=size,
            policy_fingerprint=limits.policy_fingerprint(
                SqlDialect.TRINO, catalog.fingerprint
            ),
            issued_at=now,
            expires_at=now + timedelta(hours=1),
        )
        signed = unsigned.model_copy(update={"signature": self._signature(unsigned)})
        return ExecutionBoundary(
            dialect=SqlDialect.TRINO,
            mode=ExecutionMode.AUTO_EXEC_ENABLED,
            limits=limits,
            attestation=signed,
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
            hmac.compare_digest(attestation.signature, self._signature(attestation))
            and attestation.dialect == expected_dialect
            and attestation.policy_fingerprint == expected_policy_fingerprint
            and attestation.issued_at <= now < attestation.expires_at
        )


def _summarize(nodes: Any, facts: set[str]) -> ExplainPlanSummary:
    """Reduce DuckDB's JSON plan to the dialect-independent summary.

    Raises ValueError, TypeError or KeyError for a plan it cannot read in full.
    """
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("Empty physical plan")
    cross = nested = cast = False
    unfiltered: set[str] = set()
    largest_scan = 0
    stack = list(nodes)
    while stack:
        node = stack.pop()
        name = node["name"].strip().upper()
        info, children = node["extra_info"], node["children"]
        if not name or not isinstance(children, list) or not isinstance(info, dict):
            raise ValueError("Malformed plan node")
        if name in {"RECURSIVE_CTE", "REC_CTE"}:
            raise ValueError("Recursive plan")
        stack.extend(children)
        cross |= name == "CROSS_PRODUCT"
        nested |= name in _NESTED_LOOPS
        if name.endswith("_JOIN") and name not in _NESTED_LOOPS:
            conditions = info.get("Conditions")
            cross |= not conditions or not isinstance(conditions, (str, list))
            cast |= bool(re.search(r"\bCAST\s*\(", str(conditions), re.IGNORECASE))
        if name == "SEQ_SCAN" and (table := info["Table"].split(".")[-1]) in facts:
            if not info.get("Filters"):
                unfiltered.add(table)
                continue
            estimate = int(info["Estimated Cardinality"])
            if estimate < 0:
                raise ValueError("Negative scan estimate")
            largest_scan = max(largest_scan, estimate)
    return ExplainPlanSummary(
        has_cross_join=cross,
        has_nested_loop_join=nested,
        has_implicit_join_cast=cast,
        unfiltered_fact_tables=sorted(unfiltered),
        estimated_scan_rows=largest_scan,
    )


class DuckDBExecutor:
    """One approved read-only snapshot for the main query and its controls."""

    dialect = SqlDialect.TRINO

    def __init__(self, db: Path, catalog: SemanticCatalog):
        self.db = db
        self.catalog = catalog
        self.db_calls = 0
        self.attestation_verifier = _LocalAttestor()
        self.boundary = self.attestation_verifier.attest(db, catalog)
        self._approved_query: CompiledQuery | None = None
        self._executed = False
        self._guard_report: RuntimeGuardReport | None = None
        self.connection: duckdb.DuckDBPyConnection | None = None

    def _require_boundary(self, query: CompiledQuery) -> None:
        reasons = self.boundary.verify_or_reasons(
            catalog_dialect=self.catalog.dialect,
            executor_dialect=self.dialect,
            current_policy_fingerprint=self.boundary.limits.policy_fingerprint(
                self.catalog.dialect, self.catalog.fingerprint
            ),
            verifier=self.attestation_verifier,
            query_dialect=query.dialect,
        )
        if reasons:
            raise AnalysisError("BOUNDARY_UNVERIFIED", ", ".join(reasons))

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        """Open the file for schema and guard calls; ``run`` still needs approval."""
        try:
            with connect(self.db, self.catalog) as connection:
                self.connection = connection
                connection.begin()
                try:
                    yield
                finally:
                    self.connection = None
        except duckdb.Error:
            raise AnalysisError("DB_ERROR") from None

    @contextmanager
    def approved(
        self, directory: Path, run_id: str, query: CompiledQuery
    ) -> Iterator[None]:
        # An unproven boundary must not spend the single-use approval.
        self._require_boundary(query)
        check_query(query, self.catalog)
        consume(directory, run_id, query)
        with self.snapshot():
            self._approved_query = query.model_copy(deep=True)
            self._guard_report = None
            self._executed = False
            try:
                yield
            finally:
                self._approved_query = None
                self._guard_report = None

    @contextmanager
    def _call(self, seconds: float) -> Iterator[duckdb.DuckDBPyConnection]:
        """Count and time one database call on the open snapshot."""
        conn = self.connection
        if conn is None:
            raise AnalysisError("APPROVAL_REQUIRED")
        timer = Timer(seconds, conn.interrupt)
        timer.start()
        try:
            self.db_calls += 1
            yield conn
        except duckdb.InterruptException:
            raise AnalysisError("DB_TIMEOUT") from None
        except duckdb.Error:
            raise AnalysisError("DB_ERROR") from None
        finally:
            timer.cancel()
            timer.join()

    def _probe(self, sql: str, params: list[SqlParameter]) -> list[tuple]:
        remaining = guard_deadline.get() - monotonic()
        if remaining <= 0:
            raise AnalysisError("DB_TIMEOUT")
        seconds = min(remaining, self.boundary.limits.probe_timeout_seconds)
        with self._call(seconds) as conn:
            return conn.execute(sql, [p.value for p in params]).fetchall()

    def describe_query(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[str, ColumnType]]:
        # DuckDB sums integers as HUGEINT, where Trino returns BIGINT.
        return [
            (name, ColumnType.parse("BIGINT" if raw == "HUGEINT" else raw))
            for name, raw, *_ in self._probe("DESCRIBE " + sql, params)
        ]

    def explain_query(self, sql: str, params: list[SqlParameter]) -> ExplainPlanSummary:
        rows = self._probe("EXPLAIN (FORMAT JSON) " + sql, params)
        tables = self.catalog.raw["tables"]
        facts = {name for name, rule in tables.items() if rule["role"] == "fact"}
        return _summarize(json.loads(rows[0][1]), facts)

    def execute_probe(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[Cell, ...]]:
        return self._probe(sql, params)

    def guard(self, query: CompiledQuery) -> RuntimeGuardReport:
        if self.connection is None or query != self._approved_query:
            raise AnalysisError("APPROVAL_REQUIRED")
        if self._guard_report is None:
            self._guard_report = check_query_runtime(query, self.catalog, self)
        report = self._guard_report
        if not report.passed:
            rejection = report.rejection
            assert rejection is not None
            code = (
                "JOIN_FANOUT_DETECTED"
                if rejection.reason_code
                in {
                    "DIM_KEY_NOT_UNIQUE",
                    "CTE_GRAIN_NOT_UNIQUE",
                    "JOIN_FANOUT_DETECTED",
                }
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
        if self.connection is None:
            raise AnalysisError("APPROVAL_REQUIRED")
        check_query_static(query, self.catalog, mode=mode)
        limits = self.boundary.limits
        start = monotonic()
        with self._call(limits.query_timeout_seconds) as conn:
            cursor = conn.execute(query.sql_template, [p.value for p in query.params])
            columns = [field[0] for field in cursor.description]
            records = cursor.fetchmany(limits.max_result_rows + 1)
        rows = [dict(zip(columns, record, strict=True)) for record in records]
        if (
            len(rows) > limits.max_result_rows
            or len(json.dumps(rows, default=str, ensure_ascii=False).encode())
            > limits.max_result_bytes
        ):
            raise AnalysisError("RESULT_TOO_LARGE")
        try:
            return QueryResult(
                columns=columns,
                rows=rows,
                row_count=len(rows),
                elapsed_ms=int((monotonic() - start) * 1000),
                warnings=[],
            )
        except ValidationError:  # Such as a TIMESTAMP with a time of day.
            raise AnalysisError("RESULT_CONTRACT_FAILED") from None
