import json
import socket
from pathlib import Path
from unittest.mock import patch

import pytest

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.observability.redaction import redact
from analytics_plan_agent.orchestration.workflow import Workflow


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
