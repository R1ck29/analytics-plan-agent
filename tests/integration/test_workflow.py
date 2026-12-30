import json
import socket
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
import yaml
from recorded import Session, warehouse

from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import (
    AnalysisArtifact,
    CompiledQuery,
    QueryResult,
)
from analytics_plan_agent.execution.boundary import ExecutionMode
from analytics_plan_agent.execution.executor import PlanOnlyExecutor
from analytics_plan_agent.execution.fixtures import (
    FixtureAttestationVerifier,
    FixtureMetadataProvider,
    FixtureWarehouseExecutor,
)
from analytics_plan_agent.execution.inspector import (
    AggregateSample,
    ColumnProfile,
    DataInspectorProtocol,
    SchemaSnapshot,
    WarehouseDataInspector,
)
from analytics_plan_agent.interfaces.reports import write_report
from analytics_plan_agent.llm.base import RawSqlPlannerInput, RawSqlPlannerResult
from analytics_plan_agent.observability.redaction import redact
from analytics_plan_agent.orchestration.planner_context import (
    DEFAULT_CONTEXT_BUDGET_CHARS,
    ContextPacker,
    TracingInspector,
)
from analytics_plan_agent.orchestration.workflow import Workflow
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.gate_models import RawSqlDraft


@pytest.fixture
def inspector(
    session: Session,
    fixture_metadata: FixtureMetadataProvider,
    catalog: SemanticCatalog,
) -> WarehouseDataInspector:
    return WarehouseDataInspector(session, fixture_metadata, catalog)


@pytest.mark.parametrize("ready", ["awaiting_approval", "plan_only"])
def test_planning_never_connects(
    tmp_path: Path, catalog: SemanticCatalog, ready: str
) -> None:
    executor = warehouse(catalog) if ready == "awaiting_approval" else None
    workflow = Workflow(executor=executor, root=tmp_path)
    with patch.object(socket.socket, "connect", side_effect=AssertionError):
        for question, status in [
            ("Show sessions last month.", ready),
            ("show sessions", "clarification"),
            ("Forecast transactions in 2026-08.", "unsupported"),
            ("DROP TABLE sample", "rejected"),
        ]:
            a = workflow.plan(question)
            assert (a.status, a.db_calls) == (status, 0)
        a = workflow.plan("Show gross volume.")
        for status in ["clarification", "failed"]:
            a = workflow.clarify(a.run_id, "unsure")
            assert (a.status, a.db_calls) == (status, 0)
        assert a.error_code == "CLARIFICATION_LIMIT_REACHED"
        with pytest.raises(AnalysisError, match="CLARIFICATION_NOT_PENDING"):
            workflow.clarify(a.run_id, "Q2 2026")
    assert workflow.executor.db_calls == 0


def test_redaction_and_metadata(tmp_path: Path) -> None:
    workflow = Workflow(root=tmp_path)
    a = workflow.plan("Show gross volume.")
    secret = "USR_" + "012345"
    a = workflow.clarify(a.run_id, secret)
    assert a.error_code == "PII_DETECTED" and a.db_calls == 0
    a = workflow.plan(secret)
    directory = tmp_path / "runs" / a.run_id
    assert secret not in (directory / "manifest.json").read_text(encoding="utf-8")
    event = json.loads((directory / "events.jsonl").read_text(encoding="utf-8"))
    assert {"question", "result", "rows", "sql", "params"}.isdisjoint(event)
    assert event["db_calls"] == 0 and event["status"] == "rejected"
    assert redact(secret) == "[redacted]"


def test_changed_manifest_cannot_execute(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    workflow = Workflow(executor=warehouse(catalog), root=tmp_path)
    a = workflow.plan("Show sessions last month.")
    workflow.approve(a.run_id)
    path = tmp_path / "runs" / a.run_id / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["artifact"]["query"]["query_fingerprint"] = "0" * 16
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
        workflow.execute(a.run_id)
    assert workflow.executor.db_calls == 0


def test_read_only_snapshot_and_report_anomalies(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    flow = Workflow(executor=warehouse(catalog), root=tmp_path)
    with patch.object(socket.socket, "connect", side_effect=AssertionError):
        a = flow.plan("Compare subscriptions transactions for H1 2026 versus H1 2025.")
        flow.approve(a.run_id)
        a = flow.execute(a.run_id)
    assert a.status == "succeeded" and a.comparisons[0].growth_rate is None
    assert "ZERO_REFERENCE" in {w.code for w in a.warnings}
    assert a.result and not any(c.startswith("proof_") for c in a.result.columns)


UNPROVEN = ["MODE_NOT_AUTO_EXEC", "ATTESTATION_MISSING", "VERIFIER_MISSING"]


def test_a_workflow_only_plans_by_default(tmp_path: Path) -> None:
    flow = Workflow(root=tmp_path)
    assert isinstance(flow.executor, PlanOnlyExecutor)
    for a in (
        flow.plan("Show sessions last month."),
        flow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE)),
    ):
        assert (a.status, a.error_code, a.db_calls) == ("plan_only", None, 0)
        assert a.query is not None and a.result is None
        assert a.execution_mode is ExecutionMode.PLAN_ONLY
        assert a.boundary_unverified_reasons == UNPROVEN
        for step in (flow.approve, flow.execute, flow.cancel):
            with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
                step(a.run_id)
        assert not (tmp_path / "runs" / a.run_id / "approval.json").exists()


def test_a_proven_boundary_is_recorded_with_the_offer(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    flow = Workflow(executor=warehouse(catalog), root=tmp_path)
    a = flow.plan("Show sessions last month.")
    assert a.status == "awaiting_approval" and a.boundary_unverified_reasons == []
    assert a.execution_mode is ExecutionMode.AUTO_EXEC_ENABLED


@pytest.mark.parametrize("raw_sql", [False, True])
@pytest.mark.parametrize("lapse", ["before", "during"])
def test_an_approved_run_is_withheld_when_the_boundary_lapses(
    tmp_path: Path,
    catalog: SemanticCatalog,
    monkeypatch: pytest.MonkeyPatch,
    raw_sql: bool,
    lapse: str,
) -> None:
    """The approval stays unspent and nothing reaches the warehouse."""
    executor = warehouse(catalog)
    flow = Workflow(executor=executor, root=tmp_path)
    a = (
        flow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
        if raw_sql
        else flow.plan("Show sessions last month.")
    )
    flow.approve(a.run_id)
    approval = tmp_path / "runs" / a.run_id / "approval.json"
    token = approval.read_bytes()
    executor.boundary = executor.boundary.model_copy(update={"attestation": None})
    if lapse == "during":  # The workflow's own check still saw a proven boundary.
        monkeypatch.setattr(
            "analytics_plan_agent.orchestration.workflow.unmet_boundary",
            lambda *_: [],
        )
    done = flow.execute(a.run_id)
    assert (done.status, done.error_code) == ("plan_only", "BOUNDARY_UNVERIFIED")
    assert done.execution_mode is ExecutionMode.PLAN_ONLY
    assert "ATTESTATION_MISSING" in " ".join(done.boundary_unverified_reasons)
    assert done.db_calls == executor.db_calls == 0 and done.result is None
    assert approval.read_bytes() == token


@pytest.mark.parametrize("raw_sql", [False, True])
def test_a_boundary_that_lapses_mid_run_reports_the_calls_already_made(
    tmp_path: Path,
    catalog: SemanticCatalog,
    monkeypatch: pytest.MonkeyPatch,
    raw_sql: bool,
) -> None:
    executor = warehouse(catalog)
    flow = Workflow(executor=executor, root=tmp_path)
    a = (
        flow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
        if raw_sql
        else flow.plan("Show gross volume for Q2 2026.")
    )
    flow.approve(a.run_id)

    def lapsed(*_: object) -> None:
        raise AnalysisError("BOUNDARY_UNVERIFIED", "ATTESTATION_EXPIRED")

    monkeypatch.setattr(executor, "verify", lapsed)  # The query has run by now.
    done = flow.execute(a.run_id)
    assert (done.status, done.error_code) == ("plan_only", "BOUNDARY_UNVERIFIED")
    assert done.result is None
    assert done.db_calls == executor.db_calls > 0


def test_the_preview_shows_the_limits_of_the_boundary(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    """An executor may run under tighter limits than the catalog policy."""
    executor = warehouse(catalog)
    limits = executor.boundary.limits.model_copy(
        update={
            "max_scan_bytes": 1000,
            "max_result_rows": 5,
            "max_result_bytes": 600,
            "query_timeout_seconds": 7,
        }
    )
    verifier = FixtureAttestationVerifier()
    executor.boundary = verifier.attest(catalog, limits=limits)
    executor.attestation_verifier = verifier
    flow = Workflow(executor=executor, root=tmp_path)
    a = flow.show(flow.plan("Show sessions last month.").run_id)
    assert a.status == "awaiting_approval" and a.execution_limits == limits
    write_report(a, catalog, "md", tmp_path / "preview.md")
    preview = (tmp_path / "preview.md").read_text(encoding="utf-8")
    for line in (
        "Maximum scanned bytes: 1000",
        "Maximum result rows: 5",
        "Maximum result bytes: 600",
        "Query timeout (seconds): 7",
    ):
        assert line in preview


def test_an_attestation_for_another_policy_does_not_enable_execution(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    raw = yaml.safe_load(resource("configs/semantic.yaml").read_text())
    raw["policies"]["max_result_rows"] = 100
    config = tmp_path / "semantic.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    flow = Workflow(executor=warehouse(catalog), root=tmp_path, config=config)
    a = flow.plan("Show sessions last month.")
    assert a.status == "plan_only" and a.boundary_unverified_reasons


class _Drafts:
    """Raw-SQL planner stub returning queued drafts and recording repair input."""

    planner_id = "stub_raw_sql"

    def __init__(self, *sqls: str) -> None:
        self.sqls = list(sqls)
        self.requests: list[RawSqlPlannerInput] = []

    def generate_sql(
        self,
        request: RawSqlPlannerInput,
        inspector: DataInspectorProtocol | None = None,
    ) -> RawSqlPlannerResult:
        self.requests.append(request)
        sql = self.sqls.pop(0) if len(self.sqls) > 1 else self.sqls[0]
        return RawSqlPlannerResult(
            draft=RawSqlDraft(sql=sql),
            planner_id=self.planner_id,
            prompt_version="test",
            latency_ms=0,
        )


class _InspectingDrafts(_Drafts):
    def __init__(self, *sqls: str) -> None:
        super().__init__(*sqls)
        self.schema: SchemaSnapshot | None = None
        self.profile: ColumnProfile | None = None
        self.sample: AggregateSample | None = None

    def generate_sql(
        self,
        request: RawSqlPlannerInput,
        inspector: DataInspectorProtocol | None = None,
    ) -> RawSqlPlannerResult:
        assert inspector is not None
        self.schema = inspector.describe_schema()
        self.profile = inspector.profile_column("fact_transactions", "channel")
        self.sample = inspector.sample_aggregates(
            "fact_transactions", ["channel"], limit=1
        )
        return super().generate_sql(request, inspector)


TXN = (
    "FROM fact_transactions AS f WHERE f.txn_date >= DATE '2026-04-01' "
    "AND f.txn_date < DATE '2026-07-01'"
)
SAFE = (
    f"SELECT f.channel, COUNT(1) AS n {TXN} GROUP BY 1 "
    "HAVING COUNT(DISTINCT f.user_id) >= 20 ORDER BY f.channel LIMIT 10"
)
UNSAFE = f"SELECT f.user_id, COUNT(1) AS n {TXN} GROUP BY 1 LIMIT 10"


def test_raw_sql_planning_is_static_and_repairs_once(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    workflow = Workflow(executor=warehouse(catalog), root=tmp_path)
    planner = _Drafts(UNSAFE, SAFE)
    with patch.object(socket.socket, "connect", side_effect=AssertionError):
        a = workflow.plan_raw_sql("Show transactions by channel.", planner)
        assert (a.status, a.db_calls) == ("awaiting_approval", 0)
        assert a.query and a.query.origin == "raw_sql" and a.plan is None
        repair = planner.requests[1].repair_errors
        assert [r.reason_code for r in repair] == ["PII_COLUMN_EXPOSED"]
        assert planner.requests[0].exemplars
        assert "forbidden_output_columns" in planner.requests[0].schema_context_json
        failed = workflow.plan_raw_sql("Show transactions by user.", _Drafts(UNSAFE))
        assert (failed.status, failed.error_code) == ("failed", "SQL_SAFETY_REJECTED")
        assert failed.gate_rejection and failed.gate_rejection.layer == "L1"
        assert failed.query is None and failed.db_calls == 0
        rejected = workflow.plan_raw_sql("DROP TABLE sample", _Drafts(SAFE))
        assert (rejected.status, rejected.error_code) == (
            "rejected",
            "UNSAFE_INPUT_REJECTED",
        )
    assert workflow.executor.db_calls == 0


def test_raw_sql_context_trace_records_full_exemplars_and_no_inspector(
    tmp_path: Path,
) -> None:
    planner = _Drafts(SAFE)
    artifact = Workflow(root=tmp_path).plan_raw_sql(
        "Show transactions by channel.", planner
    )

    trace = artifact.context_trace
    assert trace is not None and trace.complete is True
    assert trace.dropped_ids == [] and trace.budget_chars > 0
    assert [item.kind for item in trace.items] == ["exemplar"] * len(
        planner.requests[0].exemplars
    )
    assert [item.id for item in trace.items] == [
        exemplar.id for exemplar in planner.requests[0].exemplars
    ]
    assert [item.char_count for item in trace.items] == [
        len(exemplar.model_dump_json()) for exemplar in planner.requests[0].exemplars
    ]
    assert not any(item.truncated for item in trace.items)


def test_raw_sql_context_trace_drops_whole_exemplars_at_budget_boundary(
    tmp_path: Path,
) -> None:
    baseline = Workflow(root=tmp_path).plan_raw_sql(
        "Show transactions by channel.", _Drafts(SAFE)
    )
    assert baseline.context_trace is not None
    first_size = baseline.context_trace.items[0].char_count
    planner = _Drafts(SAFE)
    artifact = Workflow(root=tmp_path, context_budget_chars=first_size).plan_raw_sql(
        "Show transactions by channel.", planner
    )

    trace = artifact.context_trace
    assert trace is not None and trace.budget_chars == first_size
    assert trace.complete is False
    assert trace.items[0].char_count == first_size
    assert trace.items[0].truncated is False
    assert all(item.char_count == 0 and item.truncated for item in trace.items[1:])
    assert trace.dropped_ids == [item.id for item in trace.items[1:]]
    assert [item.id for item in trace.items if not item.truncated] == [
        exemplar.id for exemplar in planner.requests[0].exemplars
    ]


def test_raw_sql_context_trace_records_actual_inspector_calls(
    tmp_path: Path, catalog: SemanticCatalog, inspector: WarehouseDataInspector
) -> None:
    workflow = Workflow(executor=warehouse(catalog), root=tmp_path)
    planner = _InspectingDrafts(SAFE)
    artifact = workflow.plan_raw_sql(
        "Show transactions by channel.", planner, inspector=inspector
    )

    assert artifact.status == "awaiting_approval"
    trace = artifact.context_trace
    assert trace is not None and trace.complete is True
    inspector_items = [item for item in trace.items if item.kind == "inspector"]
    assert [(item.id, item.truncated) for item in inspector_items] == [
        ("describe_schema", False),
        ("profile_column:fact_transactions.channel", False),
        ("sample_aggregates:fact_transactions:channel", False),
    ]
    assert planner.schema is not None and planner.profile is not None
    assert planner.sample is not None
    assert [item.char_count for item in inspector_items] == [
        len(planner.schema.model_dump_json()),
        len(planner.profile.model_dump_json()),
        len(planner.sample.model_dump_json()),
    ]
    event = json.loads(
        (tmp_path / "runs" / artifact.run_id / "events.jsonl").read_text(
            encoding="utf-8"
        )
    )
    assert set(event) == {
        "run_id",
        "timestamp",
        "planner_id",
        "status",
        "semantic_version",
        "plan_hash",
        "sql_hash",
        "error_code",
        "db_calls",
        "row_count",
        "elapsed_ms",
        "warning_codes",
        "context_trace",
    }
    assert set(event["context_trace"]) == {
        "budget_chars",
        "items",
        "dropped_ids",
        "complete",
    }
    assert all(
        set(item) == {"kind", "id", "char_count", "truncated"}
        for item in event["context_trace"]["items"]
    )
    assert event["context_trace"] == trace.model_dump(mode="json")


def test_raw_sql_context_trace_fails_closed_when_inspector_payload_does_not_fit(
    tmp_path: Path, inspector: WarehouseDataInspector
) -> None:
    baseline = Workflow(root=tmp_path).plan_raw_sql(
        "Show transactions by channel.",
        _InspectingDrafts(SAFE),
        inspector=inspector,
    )
    assert baseline.context_trace is not None
    exemplar_size = sum(
        item.char_count
        for item in baseline.context_trace.items
        if item.kind == "exemplar"
    )
    inspector_size = next(
        item.char_count
        for item in baseline.context_trace.items
        if item.kind == "inspector"
    )
    workflow = Workflow(
        root=tmp_path,
        context_budget_chars=exemplar_size + inspector_size - 1,
    )
    artifact = workflow.plan_raw_sql(
        "Show transactions by channel.",
        _InspectingDrafts(SAFE),
        inspector=inspector,
    )

    assert (artifact.status, artifact.error_code) == (
        "failed",
        "CONTEXT_BUDGET_EXCEEDED",
    )
    trace = artifact.context_trace
    assert trace is not None and trace.complete is False
    assert trace.dropped_ids == ["describe_schema"]
    assert trace.items[-1].char_count == 0 and trace.items[-1].truncated is True


class _SwallowingDrafts(_Drafts):
    """A tool-calling planner that treats every inspector error as recoverable."""

    def __init__(self, *sqls: str) -> None:
        super().__init__(*sqls)
        self.errors: list[str] = []

    def generate_sql(
        self,
        request: RawSqlPlannerInput,
        inspector: DataInspectorProtocol | None = None,
    ) -> RawSqlPlannerResult:
        assert inspector is not None
        calls = (
            inspector.describe_schema,
            lambda: inspector.profile_column("fact_transactions", "channel"),
            lambda: inspector.sample_aggregates(
                "fact_transactions", ["channel"], limit=1
            ),
        )
        for call in calls:
            try:
                call()
            except AnalysisError as err:
                self.errors.append(err.code)
        return super().generate_sql(request, inspector)


def test_inspector_over_budget_stays_failed_when_planner_swallows_error(
    tmp_path: Path,
    session: Session,
    fixture_metadata: FixtureMetadataProvider,
    catalog: SemanticCatalog,
) -> None:
    baseline = Workflow(root=tmp_path).plan_raw_sql(
        "Show transactions by channel.",
        _InspectingDrafts(SAFE),
        inspector=WarehouseDataInspector(session, fixture_metadata, catalog),
    )
    probed = session.db_calls
    assert baseline.context_trace is not None
    sizes = {item.id: item.char_count for item in baseline.context_trace.items}
    exemplar_size = sum(
        item.char_count
        for item in baseline.context_trace.items
        if item.kind == "exemplar"
    )
    later_size = (
        sizes["profile_column:fact_transactions.channel"]
        + sizes["sample_aggregates:fact_transactions:channel"]
    )
    # The budget fits every later inspector call, but not describe_schema.
    assert later_size < sizes["describe_schema"]
    workflow = Workflow(root=tmp_path, context_budget_chars=exemplar_size + later_size)
    inspector = WarehouseDataInspector(session, fixture_metadata, catalog)
    planner = _SwallowingDrafts(SAFE)
    artifact = workflow.plan_raw_sql(
        "Show transactions by channel.", planner, inspector=inspector
    )

    assert planner.errors == ["CONTEXT_BUDGET_EXCEEDED"] * 3
    assert (artifact.status, artifact.error_code) == (
        "failed",
        "CONTEXT_BUDGET_EXCEEDED",
    )
    assert artifact.query is None
    trace = artifact.context_trace
    assert trace is not None and trace.complete is False
    assert trace.dropped_ids == ["describe_schema"]
    inspector_items = [item for item in trace.items if item.kind == "inspector"]
    assert [(i.id, i.char_count, i.truncated) for i in inspector_items] == [
        ("describe_schema", 0, True)
    ]
    # The latch refuses later deliveries before they reach the warehouse.
    assert artifact.db_calls == inspector.calls_used == 1
    assert session.db_calls == probed > 0
    with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
        workflow.approve(artifact.run_id)


@pytest.mark.parametrize("budget", [True, -1, 1.5, "100"])
def test_workflow_rejects_invalid_context_budget_at_construction(
    tmp_path: Path, budget: object
) -> None:
    with pytest.raises(AnalysisError, match="INVALID_CONTEXT_BUDGET"):
        Workflow(
            root=tmp_path,
            context_budget_chars=budget,  # type: ignore[arg-type]
        )


def test_tracing_inspector_delegates_calls_used(
    inspector: WarehouseDataInspector,
) -> None:
    traced = TracingInspector(inspector, ContextPacker(DEFAULT_CONTEXT_BUDGET_CHARS))
    assert traced.calls_used == 0
    traced.describe_schema()
    assert traced.calls_used == inspector.calls_used == 1


def test_legacy_manifest_without_context_trace_loads(tmp_path: Path) -> None:
    workflow = Workflow(root=tmp_path)
    artifact = workflow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
    manifest = tmp_path / "runs" / artifact.run_id / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    del data["artifact"]["context_trace"]
    del data["artifact"]["execution_limits"]
    manifest.write_text(json.dumps(data), encoding="utf-8")

    legacy = workflow.show(artifact.run_id)
    assert legacy.context_trace is None
    write_report(legacy, workflow.catalog, "md", tmp_path / "legacy.md")
    assert "Limits: not recorded" in (tmp_path / "legacy.md").read_text(
        encoding="utf-8"
    )


def test_raw_sql_execution_is_guarded_and_verified(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    workflow = Workflow(executor=warehouse(catalog), root=tmp_path)
    a = workflow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
    workflow.approve(a.run_id)
    done = workflow.execute(a.run_id)
    assert done.status == "succeeded" and done.verification
    assert done.verification.passed and done.result and done.result.row_count > 0
    assert done.db_calls >= 3
    assert "RAW_SQL_SEMANTICS_UNVERIFIED" in [w.code for w in done.warnings]


@pytest.mark.parametrize("tamper", ["sql", "fingerprint"])
def test_raw_sql_execution_rejects_tampered_manifest(
    tmp_path: Path, catalog: SemanticCatalog, tamper: str
) -> None:
    workflow = Workflow(executor=warehouse(catalog), root=tmp_path)
    a = workflow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
    workflow.approve(a.run_id)
    manifest = tmp_path / "runs" / a.run_id / "manifest.json"
    approved_manifest = manifest.read_bytes()
    approval = manifest.with_name("approval.json")
    original_token = approval.read_bytes()
    state = json.loads(approved_manifest)
    query = state["artifact"]["query"]
    if tamper == "sql":
        query["sql_template"] = UNSAFE
    else:
        query["sql_template"] = SAFE.replace("LIMIT 10", "LIMIT 11")
    manifest.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
        workflow.execute(a.run_id)
    assert approval.read_bytes() == original_token
    manifest.write_bytes(approved_manifest)
    assert workflow.execute(a.run_id).status == "succeeded"
    assert not approval.exists()


def test_raw_sql_runtime_rejection_records_gate_evidence(
    tmp_path: Path,
) -> None:
    raw = yaml.safe_load(resource("configs/semantic.yaml").read_text())
    raw["policies"]["max_estimated_scan_rows"] = 1
    config = tmp_path / "semantic.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    workflow = Workflow(
        executor=warehouse(SemanticCatalog.load(config)), root=tmp_path, config=config
    )
    a = workflow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
    workflow.approve(a.run_id)
    done = workflow.execute(a.run_id)
    assert (done.status, done.error_code) == ("failed", "SQL_SAFETY_REJECTED")
    assert done.gate_rejection and done.gate_rejection.layer == "L3"
    assert done.result is None


# Review round 1: limits of the boundary, the catalog and the approval

SUMMARY = "Show gross volume, transactions and unique users for Q2 2026."
TREND = "Show monthly average order value and spend per user for Q2 2026."
MIX = "Show sessions and conversion rate by channel and region for 2025-11."
JOINED = (
    f"WITH a AS (SELECT f.channel AS channel, COUNT(1) AS n {TXN} GROUP BY 1 "
    "HAVING COUNT(DISTINCT f.user_id) >= 20), "
    "b AS (SELECT s.channel AS channel, COUNT(1) AS m FROM fact_sessions AS s "
    "WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01' "
    "GROUP BY 1 HAVING COUNT(DISTINCT s.user_id) >= 20) "
    "SELECT a.channel, a.n, b.m FROM a INNER JOIN b ON a.channel = b.channel LIMIT 50"
)


def _limited(catalog: SemanticCatalog, **limits: int) -> FixtureWarehouseExecutor:
    """The measured answers behind a boundary signed for other limits."""
    executor = warehouse(catalog)
    verifier = FixtureAttestationVerifier()
    policy = executor.boundary.limits.model_copy(update=limits)
    executor.boundary = verifier.attest(catalog, limits=policy)
    executor.attestation_verifier = verifier
    return executor


def _plan(flow: Workflow, raw_sql: bool) -> AnalysisArtifact:
    if raw_sql:
        return flow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
    return flow.plan(TREND)


def test_a_signed_boundary_above_the_catalog_scan_cap_is_never_offered(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    executor = _limited(catalog, max_scan_bytes=100 * 1024**3)
    flow = Workflow(executor=executor, root=tmp_path)
    a = flow.plan(SUMMARY)
    assert (a.status, a.execution_mode) == ("plan_only", ExecutionMode.PLAN_ONLY)
    assert a.boundary_unverified_reasons == ["LIMITS_EXCEED_CATALOG"]
    with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
        flow.approve(a.run_id)
    assert executor.db_calls == 0


@pytest.mark.parametrize("raw_sql", [False, True])
@pytest.mark.parametrize(
    "limit",
    [
        "max_scan_bytes",
        "max_result_rows",
        "max_result_bytes",
        "query_timeout_seconds",
        "probe_timeout_seconds",
        "max_runtime_probes",
    ],
)
def test_a_run_never_uses_looser_limits_than_its_approval(
    tmp_path: Path, catalog: SemanticCatalog, raw_sql: bool, limit: str
) -> None:
    policy = warehouse(catalog).boundary.limits.model_dump()[limit]
    approved = 1 if limit == "max_result_rows" else policy - 1
    flow = Workflow(executor=_limited(catalog, **{limit: approved}), root=tmp_path)
    a = _plan(flow, raw_sql)
    flow.approve(a.run_id)
    approval = tmp_path / "runs" / a.run_id / "approval.json"
    token = approval.read_bytes()

    flow.executor = warehouse(catalog)
    done = flow.execute(a.run_id)
    assert (done.status, done.error_code) == ("plan_only", "BOUNDARY_UNVERIFIED")
    assert done.boundary_unverified_reasons == ["LIMITS_EXCEED_APPROVAL"]
    assert done.execution_limits == a.execution_limits
    assert done.result is None and done.db_calls == flow.executor.db_calls == 0
    assert approval.read_bytes() == token


@pytest.mark.parametrize("raw_sql", [False, True])
def test_an_approval_without_recorded_limits_does_not_run(
    tmp_path: Path, catalog: SemanticCatalog, raw_sql: bool
) -> None:
    flow = Workflow(executor=warehouse(catalog), root=tmp_path)
    a = _plan(flow, raw_sql)
    flow.approve(a.run_id)
    manifest = tmp_path / "runs" / a.run_id / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    del data["artifact"]["execution_limits"]
    manifest.write_text(json.dumps(data), encoding="utf-8")
    done = flow.execute(a.run_id)
    assert done.boundary_unverified_reasons == ["LIMITS_EXCEED_APPROVAL"]
    assert done.status == "plan_only" and flow.executor.db_calls == 0


@pytest.mark.parametrize("raw_sql", [False, True])
def test_a_run_obeys_an_executor_stricter_than_its_approval(
    tmp_path: Path, catalog: SemanticCatalog, raw_sql: bool
) -> None:
    flow = Workflow(executor=warehouse(catalog), root=tmp_path)
    a = _plan(flow, raw_sql)
    flow.approve(a.run_id)
    flow.executor = _limited(catalog, max_result_rows=1)
    done = flow.execute(a.run_id)
    assert (done.status, done.error_code) == ("failed", "RESULT_TOO_LARGE")


@pytest.mark.parametrize("raw_sql", [False, True])
def test_the_boundary_probe_limit_is_enforced_while_planning(
    tmp_path: Path, catalog: SemanticCatalog, raw_sql: bool
) -> None:
    executor = _limited(catalog, max_runtime_probes=1)
    flow = Workflow(executor=executor, root=tmp_path)
    a = (
        flow.plan_raw_sql("Compare transactions and sessions.", _Drafts(JOINED))
        if raw_sql
        else flow.plan(MIX)
    )
    assert (a.status, a.error_code) == ("failed", "SQL_SAFETY_REJECTED")
    assert a.query is None and executor.db_calls == 0


@pytest.mark.parametrize("shared", ["workflow", "executor"])
def test_concurrent_approved_runs_do_not_disturb_each_other(
    tmp_path: Path,
    catalog: SemanticCatalog,
    monkeypatch: pytest.MonkeyPatch,
    shared: str,
) -> None:
    """The first run pauses after opening, so an unguarded second run would overlap."""
    alone = Workflow(executor=warehouse(catalog), root=tmp_path / "alone")
    questions = [SUMMARY, TREND]
    expected = []
    for question in questions:
        run_id = alone.plan(question).run_id
        alone.approve(run_id)
        expected.append(alone.execute(run_id))

    executor = warehouse(catalog)
    first = Workflow(executor=executor, root=tmp_path)
    second = (
        first if shared == "workflow" else Workflow(executor=executor, root=tmp_path)
    )
    run_ids = [first.plan(question).run_id for question in questions]
    for run_id in run_ids:
        first.approve(run_id)

    opened, overlapped = Event(), Event()
    approved, run = executor.approved, executor.run

    @contextmanager
    def opening(directory: Path, run_id: str, query: CompiledQuery) -> Iterator[None]:
        with approved(directory, run_id, query):
            (overlapped if opened.is_set() else opened).set()
            yield

    def pausing(query: CompiledQuery) -> QueryResult:
        overlapped.wait(0.5)
        return run(query)

    monkeypatch.setattr(executor, "approved", opening)
    monkeypatch.setattr(executor, "run", pausing)
    with ThreadPoolExecutor(2) as pool:
        early = pool.submit(first.execute, run_ids[0])
        assert opened.wait(5)
        late = pool.submit(second.execute, run_ids[1])
        done = [early.result(10), late.result(10)]

    assert [a.status for a in done] == ["succeeded", "succeeded"]
    assert [a.db_calls for a in done] == [a.db_calls for a in expected]
    assert [a.result and a.result.rows for a in done] == [
        a.result and a.result.rows for a in expected
    ]
