import json
import socket
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.execution.inspector import DataInspectorProtocol
from analytics_plan_agent.llm.base import RawSqlPlannerInput, RawSqlPlannerResult
from analytics_plan_agent.observability.redaction import redact
from analytics_plan_agent.orchestration.workflow import Workflow
from analytics_plan_agent.sql.gate_models import RawSqlDraft


def test_planning_never_connects(tmp_path: Path) -> None:
    workflow = Workflow(tmp_path / "absent.duckdb", root=tmp_path)
    with (
        patch("duckdb.connect", side_effect=AssertionError),
        patch.object(socket.socket, "connect", side_effect=AssertionError),
    ):
        for question, status in [
            ("Show sessions last month.", "awaiting_approval"),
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


def test_changed_manifest_cannot_execute(tmp_path: Path) -> None:
    workflow = Workflow(root=tmp_path)
    a = workflow.plan("Show sessions last month.")
    workflow.approve(a.run_id)
    path = tmp_path / "runs" / a.run_id / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["artifact"]["query"]["query_fingerprint"] = "0" * 16
    path.write_text(json.dumps(data), encoding="utf-8")
    with (
        patch("duckdb.connect", side_effect=AssertionError),
        pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"),
    ):
        workflow.execute(a.run_id)


def test_read_only_snapshot_and_report_anomalies(
    tmp_path: Path, small_db: Path
) -> None:
    flow = Workflow(small_db, root=tmp_path)
    with patch.object(socket.socket, "connect", side_effect=AssertionError):
        a = flow.plan("Compare subscriptions transactions for H1 2026 versus H1 2025.")
        flow.approve(a.run_id)
        a = flow.execute(a.run_id)
    assert a.status == "succeeded" and a.comparisons[0].growth_rate is None
    assert "ZERO_REFERENCE" in {w.code for w in a.warnings}
    assert a.result and not any(c.startswith("proof_") for c in a.result.columns)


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


TXN = (
    "FROM fact_transactions AS f WHERE f.txn_date >= DATE '2026-04-01' "
    "AND f.txn_date < DATE '2026-07-01'"
)
SAFE = (
    f"SELECT f.channel, COUNT(1) AS n {TXN} GROUP BY 1 "
    "HAVING COUNT(DISTINCT f.user_id) >= 20 ORDER BY f.channel LIMIT 10"
)
UNSAFE = f"SELECT f.user_id, COUNT(1) AS n {TXN} GROUP BY 1 LIMIT 10"


def test_raw_sql_planning_is_static_and_repairs_once(tmp_path: Path) -> None:
    workflow = Workflow(tmp_path / "absent.duckdb", root=tmp_path)
    planner = _Drafts(UNSAFE, SAFE)
    with patch("duckdb.connect", side_effect=AssertionError):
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


def test_raw_sql_execution_is_guarded_and_verified(
    tmp_path: Path, small_db: Path
) -> None:
    workflow = Workflow(small_db, root=tmp_path)
    a = workflow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
    workflow.approve(a.run_id)
    done = workflow.execute(a.run_id)
    assert done.status == "succeeded" and done.verification
    assert done.verification.passed and done.result and done.result.row_count > 0
    assert done.db_calls >= 3
    assert "RAW_SQL_SEMANTICS_UNVERIFIED" in [w.code for w in done.warnings]


@pytest.mark.parametrize("tamper", ["sql", "fingerprint"])
def test_raw_sql_execution_rejects_tampered_manifest(
    tmp_path: Path, small_db: Path, tamper: str
) -> None:
    workflow = Workflow(small_db, root=tmp_path)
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
    tmp_path: Path, small_db: Path
) -> None:
    raw = yaml.safe_load(resource("configs/semantic.yaml").read_text())
    raw["policies"]["max_estimated_scan_rows"] = 1
    config = tmp_path / "semantic.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    workflow = Workflow(small_db, root=tmp_path, config=config)
    a = workflow.plan_raw_sql("Show transactions by channel.", _Drafts(SAFE))
    workflow.approve(a.run_id)
    done = workflow.execute(a.run_id)
    assert (done.status, done.error_code) == ("failed", "SQL_SAFETY_REJECTED")
    assert done.gate_rejection and done.gate_rejection.layer == "L3"
    assert done.result is None
