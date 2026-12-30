"""Warehouse executor contract and the default that never connects."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn, Protocol

from ..domain.errors import AnalysisError
from ..sql.dialects import SqlDialect
from .boundary import AttestationVerifier, ExecutionBoundary, ExecutionLimits

# domain.models imports ExecutionMode from this package, so a runtime import of
# the models here would be circular.
if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from pathlib import Path

    from ..domain.models import (
        AnalysisPlan,
        Cell,
        CompiledQuery,
        QueryResult,
        VerificationReport,
    )
    from ..domain.parameters import SqlParameter
    from ..semantic.catalog import SemanticCatalog
    from ..sql.gate_models import ColumnType, ExplainPlanSummary, RuntimeGuardReport

# Used until the catalog policies define max_scan_bytes.
_DEFAULT_MAX_SCAN_BYTES = 50 * 1024**3


class WarehouseExecutor(Protocol):
    @property
    def dialect(self) -> SqlDialect: ...
    @property
    def boundary(self) -> ExecutionBoundary: ...
    @property
    def attestation_verifier(self) -> AttestationVerifier | None: ...
    @property
    def db_calls(self) -> int: ...
    def approved(
        self, directory: Path, run_id: str, query: CompiledQuery
    ) -> AbstractContextManager[None]: ...
    def describe_query(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[str, ColumnType]]: ...
    def explain_query(
        self, sql: str, params: list[SqlParameter]
    ) -> ExplainPlanSummary: ...
    def execute_probe(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[Cell, ...]]: ...
    def guard(self, query: CompiledQuery) -> RuntimeGuardReport: ...
    def run(self, query: CompiledQuery) -> QueryResult: ...
    def verify(
        self, plan: AnalysisPlan | None, query: CompiledQuery, raw: QueryResult
    ) -> VerificationReport: ...


def unmet_boundary(
    executor: WarehouseExecutor,
    catalog: SemanticCatalog,
    query_dialect: SqlDialect | None = None,
) -> list[str]:
    """Check the executor's boundary afresh; an empty list allows execution."""
    boundary = executor.boundary
    return boundary.verify_or_reasons(
        catalog_dialect=catalog.dialect,
        executor_dialect=executor.dialect,
        current_policy_fingerprint=boundary.limits.policy_fingerprint(
            boundary.dialect, catalog.fingerprint
        ),
        verifier=executor.attestation_verifier,
        query_dialect=query_dialect,
    )


class PlanOnlyExecutor:
    """Refuses every operation before an approval is spent or a connection opens."""

    def __init__(
        self, catalog: SemanticCatalog, *, dialect: SqlDialect = SqlDialect.TRINO
    ) -> None:
        policies = catalog.raw["policies"]
        self._boundary = ExecutionBoundary(
            dialect=dialect,
            limits=ExecutionLimits(
                max_scan_bytes=policies.get("max_scan_bytes", _DEFAULT_MAX_SCAN_BYTES),
                max_result_rows=policies["max_result_rows"],
                max_result_bytes=policies["max_result_bytes"],
                query_timeout_seconds=policies["query_timeout_seconds"],
                probe_timeout_seconds=policies["probe_timeout_seconds"],
                max_runtime_probes=policies["max_runtime_probes"],
            ),
        )

    @property
    def dialect(self) -> SqlDialect:
        return self._boundary.dialect

    @property
    def boundary(self) -> ExecutionBoundary:
        return self._boundary

    @property
    def attestation_verifier(self) -> None:
        return None

    @property
    def db_calls(self) -> int:
        return 0

    def approved(self, directory: Path, run_id: str, query: CompiledQuery) -> NoReturn:
        self._refuse()

    def describe_query(self, sql: str, params: list[SqlParameter]) -> NoReturn:
        self._refuse()

    def explain_query(self, sql: str, params: list[SqlParameter]) -> NoReturn:
        self._refuse()

    def execute_probe(self, sql: str, params: list[SqlParameter]) -> NoReturn:
        self._refuse()

    def guard(self, query: CompiledQuery) -> NoReturn:
        self._refuse()

    def run(self, query: CompiledQuery) -> NoReturn:
        self._refuse()

    def verify(
        self, plan: AnalysisPlan | None, query: CompiledQuery, raw: QueryResult
    ) -> NoReturn:
        self._refuse()

    def _refuse(self) -> NoReturn:
        raise AnalysisError("BOUNDARY_UNVERIFIED")
