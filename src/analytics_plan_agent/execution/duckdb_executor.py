"""One approved read-only snapshot for the main query and its controls."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Timer
from time import monotonic

import duckdb

from ..analysis.verifier import verify, verify_raw_sql
from ..domain.errors import AnalysisError
from ..domain.models import AnalysisPlan, CompiledQuery, QueryResult, VerificationReport
from ..semantic.catalog import SemanticCatalog
from ..sql.compiler import compile_query
from ..sql.gate_l3 import check_query_runtime
from ..sql.gate_models import RuntimeGuardReport
from ..sql.safety import check_query
from .approval import consume


class DuckDBExecutor:
    def __init__(self, db: Path, catalog: SemanticCatalog):
        self.db = db
        self.catalog = catalog
        self.db_calls = 0
        self._approved_query: CompiledQuery | None = None
        self._executed = False
        self._guard_report: RuntimeGuardReport | None = None
        self.connection: duckdb.DuckDBPyConnection | None = None

    @contextmanager
    def approved(
        self, directory: Path, run_id: str, query: CompiledQuery
    ) -> Iterator[None]:
        check_query(query, self.catalog)
        consume(directory, run_id, query)
        try:
            with duckdb.connect(
                str(self.db),
                read_only=True,
                config={
                    "enable_external_access": "false",
                    "memory_limit": f"{self.catalog.raw['policies']['runtime_memory_limit_mb']}MB",
                    "threads": "1",
                },
            ) as connection:
                self._approved_query = query.model_copy(deep=True)
                self._guard_report = None
                self._executed = False
                self.connection = connection
                connection.begin()
                try:
                    yield
                finally:
                    self.connection = None
                    self._approved_query = None
                    self._guard_report = None
        except duckdb.Error:
            raise AnalysisError("DB_ERROR") from None

    def _bump_db_calls(self) -> None:
        self.db_calls += 1

    def guard(self, query: CompiledQuery) -> RuntimeGuardReport:
        conn = self.connection
        if conn is None or query != self._approved_query:
            raise AnalysisError("APPROVAL_REQUIRED")
        if self._guard_report is None:
            self._guard_report = check_query_runtime(
                query, self.catalog, conn, on_db_call=self._bump_db_calls
            )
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
            plan, query, raw, self.catalog, self._read, runtime_guard=self._guard_report
        )

    def _read(self, query: CompiledQuery) -> QueryResult:
        conn = self.connection
        if conn is None:
            raise AnalysisError("APPROVAL_REQUIRED")
        check_query(query, self.catalog)
        policy = self.catalog.raw["policies"]
        start = monotonic()
        timer = Timer(policy["query_timeout_seconds"], conn.interrupt)
        timer.start()
        try:
            self.db_calls += 1
            cursor = conn.execute(query.sql_template, [p.value for p in query.params])
            columns = [field[0] for field in cursor.description]
            records = cursor.fetchmany(policy["max_result_rows"] + 1)
        except duckdb.InterruptException:
            raise AnalysisError("DB_TIMEOUT") from None
        finally:
            timer.cancel()
            timer.join()
        rows = [dict(zip(columns, record, strict=True)) for record in records]
        if (
            len(rows) > policy["max_result_rows"]
            or len(json.dumps(rows, default=str, ensure_ascii=False).encode())
            > policy["max_result_bytes"]
        ):
            raise AnalysisError("RESULT_TOO_LARGE")
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            elapsed_ms=int((monotonic() - start) * 1000),
            warnings=[],
        )
