"""Persistent offline analysis workflow with explicit execution approval."""

import json
import re
from datetime import date
from pathlib import Path
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from ..analysis.charts import select_chart
from ..analysis.comparisons import compare
from ..analysis.summaries import summarize
from ..config import Settings, resource
from ..domain.errors import AnalysisError
from ..domain.models import (
    AnalysisArtifact,
    AnalysisRequest,
    CompiledQuery,
    QueryResult,
    QueryWarning,
)
from ..execution.approval import issue
from ..execution.boundary import ExecutionMode
from ..execution.executor import (
    PlanOnlyExecutor,
    WarehouseExecutor,
    bounded_catalog,
    unmet_boundary,
)
from ..execution.inspector import DataInspectorProtocol
from ..llm.base import RawSqlPlannerInput, RawSqlPlannerProtocol
from ..observability.events import record
from ..planning.preflight import preflight
from ..planning.service import get_planner, plan_question
from ..semantic.catalog import SemanticCatalog
from ..sql.compiler import compile_query
from ..sql.exemplars import ExemplarStore
from ..sql.fingerprint import fingerprint
from ..sql.gate_models import GateMode, GateRejection
from ..sql.safety import build_raw_query, check_query, check_query_static
from .planner_context import (
    DEFAULT_CONTEXT_BUDGET_CHARS,
    ContextPacker,
    TracingInspector,
    validate_budget,
)


class Manifest(BaseModel):
    artifact: AnalysisArtifact
    history: list[tuple[str, str]] = Field(default_factory=list)


class Workflow:
    def __init__(
        self,
        planner: Literal["offline", "rule", "recorded"] = "offline",
        root: Path | None = None,
        config: Path | None = None,
        recordings: Path | None = None,
        *,
        executor: WarehouseExecutor | None = None,
        context_budget_chars: int = DEFAULT_CONTEXT_BUDGET_CHARS,
    ):
        settings = Settings()
        self.root = root or settings.root
        self.mode = planner
        self.catalog = SemanticCatalog.load(config or resource("configs/semantic.yaml"))
        self.executor: WarehouseExecutor = executor or PlanOnlyExecutor(
            self.catalog, dialect=settings.dialect
        )
        self.recordings = recordings or resource("data/evals/recorded_plans.jsonl")
        self.context_budget_chars = validate_budget(context_budget_chars)

    def _directory(self, run_id: str) -> Path:
        if not re.fullmatch("[0-9a-f]{32}", run_id):
            raise AnalysisError("INVALID_RUN_ID")
        return self.root / "runs" / run_id

    def _save(self, state: Manifest) -> AnalysisArtifact:
        directory = self._directory(state.artifact.run_id)
        directory.mkdir(parents=True, exist_ok=True)
        temp = directory / f"{uuid4().hex}.tmp"
        temp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        temp.replace(directory / "manifest.json")
        record(directory, state.artifact)
        return state.artifact

    def _load(self, run_id: str) -> Manifest:
        try:
            state = Manifest.model_validate_json(
                (self._directory(run_id) / "manifest.json").read_bytes()
            )
        except (OSError, ValidationError):
            raise AnalysisError("RUN_UNAVAILABLE") from None
        if state.artifact.run_id != run_id:
            raise AnalysisError("RUN_UNAVAILABLE")
        return state

    def show(self, run_id: str) -> AnalysisArtifact:
        return self._load(run_id).artifact

    def plan(
        self,
        question: str,
        as_of_date: date = date(2026, 6, 30),
        locale: Literal["en", "ja"] = "en",
    ) -> AnalysisArtifact:
        code = None
        try:
            question = preflight(question)
        except AnalysisError as err:
            question, code = "[redacted]", err.code
        req = AnalysisRequest(
            question=question,
            locale=locale,
            as_of_date=as_of_date,
            planner_mode=self.mode,
        )
        art = AnalysisArtifact(
            request=req,
            run_id=uuid4().hex,
            status="rejected" if code else "planning",
            error_code=code,
            planner_id=self.mode,
            db_calls=0,
            elapsed_ms=0,
        )
        state = Manifest(artifact=art)
        return self._save(state) if code else self._prepare(state)

    def _offer(self, query: CompiledQuery) -> dict[str, object]:
        """Ask for approval only where the executor proves its boundary."""
        reasons = unmet_boundary(self.executor, self.catalog, query.dialect)
        mode = ExecutionMode.PLAN_ONLY if reasons else ExecutionMode.AUTO_EXEC_ENABLED
        return {
            "query": query,
            "status": "plan_only" if reasons else "awaiting_approval",
            "execution_mode": mode,
            "boundary_unverified_reasons": reasons,
            "execution_limits": self.executor.boundary.limits,
        }

    def _gate_catalog(self) -> SemanticCatalog:
        """The catalog under the executor's limits where those are stricter."""
        return bounded_catalog(self.catalog, self.executor.boundary.limits)

    def _refusals(
        self,
        executor: WarehouseExecutor,
        artifact: AnalysisArtifact,
        query: CompiledQuery,
    ) -> list[str]:
        """Why an approved run may not start; it may not exceed the limits shown."""
        reasons = unmet_boundary(executor, self.catalog, query.dialect)
        shown = artifact.execution_limits
        if shown is None or executor.boundary.limits.exceeds(shown):
            return [*reasons, "LIMITS_EXCEED_APPROVAL"]
        return reasons

    def _withhold(
        self, state: Manifest, reasons: list[str], db_calls: int = 0
    ) -> AnalysisArtifact:
        """Refuse an approved run; checked before it starts, its approval is unspent."""
        state.artifact = state.artifact.model_copy(
            update={
                "status": "plan_only",
                "error_code": "BOUNDARY_UNVERIFIED",
                "execution_mode": ExecutionMode.PLAN_ONLY,
                "boundary_unverified_reasons": reasons,
                "db_calls": db_calls,
            }
        )
        return self._save(state)

    def _prepare(self, state: Manifest) -> AnalysisArtifact:
        start = monotonic()
        a = state.artifact
        changes: dict = {"query": None, "plan": None, "error_code": None}
        try:
            planner = get_planner(a.request.planner_mode, self.recordings)
            response = plan_question(a.request, self.catalog, state.history, planner)
            plan = response.plan
            changes.update(plan=plan, planner_id=response.planner_id)
            if plan.status == "needs_clarification":
                if len(state.history) >= 2:
                    changes.update(
                        status="failed", error_code="CLARIFICATION_LIMIT_REACHED"
                    )
                else:
                    changes["status"] = "clarification"
            elif plan.status == "unsupported":
                changes.update(status="unsupported", error_code="UNSUPPORTED_REQUEST")
            else:
                query = compile_query(plan, self.catalog)
                check_query(query, self._gate_catalog())
                changes.update(self._offer(query))
        except AnalysisError as err:
            changes.update(status="failed", error_code=err.code)
        changes["elapsed_ms"] = int((monotonic() - start) * 1000)
        state.artifact = a.model_copy(update=changes)
        return self._save(state)

    def plan_raw_sql(
        self,
        question: str,
        raw_planner: RawSqlPlannerProtocol,
        *,
        as_of_date: date = date(2026, 6, 30),
        locale: Literal["en", "ja"] = "en",
        exemplars: ExemplarStore | None = None,
        inspector: DataInspectorProtocol | None = None,
    ) -> AnalysisArtifact:
        """Gate a planner-authored SQL draft (L1+L2+L4) before human approval.

        Without an inspector this makes zero database calls.
        """
        start = monotonic()
        context = ContextPacker(self.context_budget_chars)
        code = None
        try:
            question = preflight(question)
        except AnalysisError as err:
            question, code = "[redacted]", err.code
        art = AnalysisArtifact(
            request=AnalysisRequest(
                question=question, locale=locale, as_of_date=as_of_date
            ),
            run_id=uuid4().hex,
            status="rejected" if code else "planning",
            error_code=code,
            planner_id=raw_planner.planner_id,
            context_trace=context.trace(),
        )
        if code:
            return self._save(Manifest(artifact=art))
        changes: dict = {}
        try:
            store = exemplars or ExemplarStore.load(
                resource("configs/exemplars"), self.catalog
            )
            # Repairs reuse the same grounding. Inspector deliveries spend the
            # remaining run budget as the planner requests them.
            packed = context.pack_exemplars(store.select(question))
            traced_inspector = (
                TracingInspector(inspector, context) if inspector is not None else None
            )
            repairs: list[GateRejection] = []
            for attempt in range(2):
                draft = raw_planner.generate_sql(
                    RawSqlPlannerInput(
                        sanitized_question=question,
                        locale=locale,
                        as_of_date=as_of_date,
                        schema_context_json=_schema_context(self.catalog),
                        exemplars=packed,
                        repair_errors=repairs,
                    ),
                    traced_inspector,
                ).draft
                if context.inspector_over_budget:
                    raise AnalysisError("CONTEXT_BUDGET_EXCEEDED")
                try:
                    query = build_raw_query(draft, self._gate_catalog())
                    break
                except AnalysisError as err:
                    if err.rejection is None or attempt:
                        raise
                    repairs = [err.rejection]
            changes.update(self._offer(query))
        except AnalysisError as err:
            changes.update(
                status="failed", error_code=err.code, gate_rejection=err.rejection
            )
        changes.update(
            context_trace=context.trace(),
            db_calls=inspector.calls_used if inspector is not None else 0,
            elapsed_ms=int((monotonic() - start) * 1000),
        )
        return self._save(Manifest(artifact=art.model_copy(update=changes)))

    def clarify(self, run_id: str, answer: str) -> AnalysisArtifact:
        state = self._load(run_id)
        a = state.artifact
        if (
            a.status != "clarification"
            or not a.plan
            or not a.plan.clarification_question
        ):
            raise AnalysisError("CLARIFICATION_NOT_PENDING")
        try:
            answer = preflight(answer)
        except AnalysisError as err:
            state.artifact = a.model_copy(
                update={"status": "rejected", "error_code": err.code}
            )
            return self._save(state)
        state.history.append((a.plan.clarification_question, answer))
        return self._prepare(state)

    def approve(self, run_id: str) -> AnalysisArtifact:
        state = self._load(run_id)
        a = state.artifact
        if a.status != "awaiting_approval" or not a.query:
            raise AnalysisError("APPROVAL_REQUIRED")
        issue(self._directory(run_id), run_id, a.query)
        state.artifact = a.model_copy(update={"status": "approved"})
        return self._save(state)

    def cancel(self, run_id: str) -> AnalysisArtifact:
        state = self._load(run_id)
        if state.artifact.status != "awaiting_approval":
            raise AnalysisError("APPROVAL_REQUIRED")
        state.artifact = state.artifact.model_copy(update={"status": "cancelled"})
        return self._save(state)

    def execute(self, run_id: str) -> AnalysisArtifact:
        executor = self.executor
        with executor.execution_lock:
            return self._execute(run_id, executor)

    def _execute(self, run_id: str, executor: WarehouseExecutor) -> AnalysisArtifact:
        state = self._load(run_id)
        a = state.artifact
        if a.status != "approved" or not a.query:
            raise AnalysisError("APPROVAL_REQUIRED")
        if a.query.origin == "raw_sql":
            return self._execute_raw(state, executor)
        if not a.plan:
            raise AnalysisError("APPROVAL_REQUIRED")
        # Regenerate from the validated plan and current catalog before consuming approval.
        query = compile_query(a.plan, self.catalog)
        if query != a.query:
            raise AnalysisError("APPROVAL_REQUIRED")
        if reasons := self._refusals(executor, a, query):
            return self._withhold(state, reasons)
        start = monotonic()
        calls_before = executor.db_calls
        changes: dict = {}
        try:
            with executor.approved(self._directory(run_id), run_id, query):
                raw = executor.run(query)
                report = executor.verify(a.plan, query, raw)
                changes["verification"] = report
                if not report.passed:
                    raise AnalysisError(
                        next(c.details for c in report.checks if not c.passed)
                    )
            columns = [c for c in raw.columns if not c.startswith("proof_")]
            result = QueryResult(
                columns=columns,
                rows=[{c: r[c] for c in columns} for r in raw.rows],
                row_count=raw.row_count,
                elapsed_ms=raw.elapsed_ms,
                warnings=raw.warnings,
            )
            deltas, warnings = compare(a.plan, result)
            chart = select_chart(a.plan, result, self.catalog)
            if chart.chart_type == "table_only" and "twenty" in chart.reason:
                warnings.append(
                    QueryWarning(
                        code="CHART_OMITTED_HIGH_CARDINALITY", message=chart.reason
                    )
                )
            warnings.extend(
                [
                    QueryWarning(
                        code="NON_CAUSAL_NOTICE",
                        message="These aggregates describe observations. Causal effects are outside their scope.",
                    ),
                    QueryWarning(
                        code="SYNTHETIC_DATA_NOTICE",
                        message="All payment activity in this dataset is fictional.",
                    ),
                ]
            )
            changes.update(
                result=result,
                comparisons=deltas,
                chart_spec=chart,
                status="succeeded",
                deterministic_summary=summarize(a.plan, result, deltas),
                warnings=list(
                    {
                        w.code: w for w in [*raw.warnings, *report.warnings, *warnings]
                    }.values()
                ),
            )
        except AnalysisError as err:
            if err.code == "APPROVAL_REQUIRED":
                raise
            if err.code == "BOUNDARY_UNVERIFIED":  # It lapsed after the check above.
                calls = executor.db_calls - calls_before
                return self._withhold(state, [err.details or err.code], calls)
            changes.update(status="failed", error_code=err.code, result=None)
        changes.update(
            db_calls=executor.db_calls - calls_before,
            elapsed_ms=int((monotonic() - start) * 1000),
        )
        state.artifact = a.model_copy(update=changes)
        return self._save(state)

    def _execute_raw(
        self, state: Manifest, executor: WarehouseExecutor
    ) -> AnalysisArtifact:
        a = state.artifact
        query = a.query
        assert query is not None
        # Re-gate the persisted SQL and its binding before consuming approval.
        try:
            check_query_static(query, self.catalog, mode=GateMode.RAW_SQL)
        except AnalysisError:
            raise AnalysisError("APPROVAL_REQUIRED") from None
        if (
            fingerprint(query.sql_template, query.params, self.catalog.version)
            != query.query_fingerprint
        ):
            raise AnalysisError("APPROVAL_REQUIRED")
        if reasons := self._refusals(executor, a, query):
            return self._withhold(state, reasons)
        start = monotonic()
        calls_before = executor.db_calls
        changes: dict = {}
        try:
            with executor.approved(self._directory(a.run_id), a.run_id, query):
                raw = executor.run(query)
                report = executor.verify(None, query, raw)
                changes["verification"] = report
                if not report.passed:
                    raise AnalysisError(
                        next(c.details for c in report.checks if not c.passed)
                    )
            changes.update(
                result=raw,
                status="succeeded",
                deterministic_summary=(
                    f"The approved SQL returned {raw.row_count} aggregate rows "
                    "and passed runtime verification."
                ),
                warnings=[
                    *report.warnings,
                    QueryWarning(
                        code="RAW_SQL_SEMANTICS_UNVERIFIED",
                        message="Business definitions in planner-written SQL rely on review.",
                    ),
                    QueryWarning(
                        code="SYNTHETIC_DATA_NOTICE",
                        message="All payment activity in this dataset is fictional.",
                    ),
                ],
            )
        except AnalysisError as err:
            if err.code == "APPROVAL_REQUIRED":
                raise
            if err.code == "BOUNDARY_UNVERIFIED":  # It lapsed after the check above.
                calls = executor.db_calls - calls_before
                return self._withhold(state, [err.details or err.code], calls)
            changes.update(
                status="failed",
                error_code=err.code,
                gate_rejection=err.rejection,
                result=None,
            )
        changes.update(
            db_calls=executor.db_calls - calls_before,
            elapsed_ms=int((monotonic() - start) * 1000),
        )
        state.artifact = a.model_copy(update=changes)
        return self._save(state)


def _schema_context(catalog: SemanticCatalog) -> str:
    """Catalog-only grounding for SQL authors; reading it opens no database."""
    raw = catalog.raw
    policy = raw["policies"]
    return json.dumps(
        {
            "tables": {
                name: {
                    "role": table["role"],
                    "date_column": table.get("date_column"),
                    "column_types": table["column_types"],
                }
                for name, table in raw["tables"].items()
            },
            "allowed_joins": raw["allowed_joins"],
            "forbidden_output_columns": raw["forbidden_output_columns"],
            "policies": {
                key: policy[key]
                for key in (
                    "earliest_date",
                    "latest_date",
                    "max_lookback_days",
                    "max_result_rows",
                    "min_group_users",
                )
            },
        },
        sort_keys=True,
    )
