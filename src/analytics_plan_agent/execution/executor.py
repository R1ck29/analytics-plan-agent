"""Warehouse executor contract and the default that never connects."""

from __future__ import annotations

from dataclasses import replace
from threading import Lock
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
    @property
    def execution_lock(self) -> Lock:
        """Held for a whole run: the open approval and the call count are shared."""
        ...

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


def catalog_limits(catalog: SemanticCatalog) -> ExecutionLimits:
    """The loosest limits that the catalog policies allow."""
    policies = catalog.raw["policies"]
    return ExecutionLimits(
        max_scan_bytes=policies.get("max_scan_bytes", _DEFAULT_MAX_SCAN_BYTES),
        max_result_rows=policies["max_result_rows"],
        max_result_bytes=policies["max_result_bytes"],
        query_timeout_seconds=policies["query_timeout_seconds"],
        probe_timeout_seconds=policies["probe_timeout_seconds"],
        max_runtime_probes=policies["max_runtime_probes"],
    )


def bounded_catalog(
    catalog: SemanticCatalog, limits: ExecutionLimits
) -> SemanticCatalog:
    """The catalog with its probe and scan caps lowered to stricter ``limits``."""
    policies = catalog.raw["policies"]
    caps = {
        "max_runtime_probes": min(
            policies["max_runtime_probes"], limits.max_runtime_probes
        ),
        "max_scan_bytes": min(policies["max_scan_bytes"], limits.max_scan_bytes),
    }
    return replace(catalog, raw={**catalog.raw, "policies": {**policies, **caps}})


def unmet_boundary(
    executor: WarehouseExecutor,
    catalog: SemanticCatalog,
    query_dialect: SqlDialect | None = None,
) -> list[str]:
    """Check the executor's boundary afresh; an empty list allows execution."""
    boundary = executor.boundary
    reasons = boundary.verify_or_reasons(
        catalog_dialect=catalog.dialect,
        executor_dialect=executor.dialect,
        current_policy_fingerprint=boundary.limits.policy_fingerprint(
            boundary.dialect, catalog.fingerprint
        ),
        verifier=executor.attestation_verifier,
        query_dialect=query_dialect,
    )
    if boundary.limits.exceeds(catalog_limits(catalog)):
        reasons.append("LIMITS_EXCEED_CATALOG")
    return reasons


class PlanOnlyExecutor:
    """Refuses every operation before an approval is spent or a connection opens."""

    def __init__(
        self, catalog: SemanticCatalog, *, dialect: SqlDialect = SqlDialect.TRINO
    ) -> None:
        self._boundary = ExecutionBoundary(
            dialect=dialect, limits=catalog_limits(catalog)
        )
        self.execution_lock = Lock()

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
