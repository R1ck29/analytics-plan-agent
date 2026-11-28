import json
import shutil
from pathlib import Path

import duckdb
import pytest
from typer.testing import CliRunner

from analytics_plan_agent.config import resource
from analytics_plan_agent.interfaces.cli import app

runner = CliRunner()
QUESTION = "Show gross volume, transactions and unique users for Q2 2026."


@pytest.fixture(autouse=True)
def local_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, small_db: Path
) -> None:
    monkeypatch.setenv("ANALYTICS_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("ANALYTICS_DB", str(small_db))


def invoke(*args: str, stdin: str | None = None, code: int = 0) -> str:
    result = runner.invoke(app, list(args), input=stdin)
    assert result.exit_code == code, (result.output, result.exception)
    assert "Traceback" not in result.output
    return result.output


def test_persist_preview_approve_execute_and_export(tmp_path: Path) -> None:
    a = json.loads(invoke("plan", "--question", QUESTION, "--json"))
    run = ("--run-id", a["run_id"])
    assert a["status"] == "awaiting_approval" and a["db_calls"] == 0
    preview = invoke("show", *run)
    assert (
        preview.index("Use fictional data")
        < preview.index("Interpreted plan")
        < preview.index("SQL preview")
    )
    assert "APPROVAL_REQUIRED" in invoke("execute", *run, code=1)
    assert "approved" in invoke("approve", *run)
    result = json.loads(invoke("execute", *run, "--json"))
    assert result["status"] == "succeeded" and result["verification"]["passed"]
    assert "APPROVAL_REQUIRED" in invoke("execute", *run, code=1)
    for fmt in ("md", "html", "json"):
        destination = tmp_path / f"result.{fmt}"
        invoke("report", *run, "--format", fmt, "--out", str(destination))
        content = destination.read_text(encoding="utf-8")
        assert "gross_volume" in content
        if fmt == "html":
            assert "<table>" in content and "<script" not in content
        if fmt == "json":
            assert json.loads(content)["result"] == result["result"]


def test_ask_defaults_and_approval(tmp_path: Path) -> None:
    declined = invoke("ask", "--question", QUESTION, stdin="\n")
    assert (
        "Execute read-only query?" in declined
        and "cancelled" in declined
        and "DB calls: 0" in declined
    )
    path = tmp_path / "monthly.md"
    a = json.loads(
        invoke(
            "ask",
            "--question",
            "2026年Q2の売上をチャネル別に表示。",
            "--locale",
            "ja",
            "--auto-approve",
            "--json",
            "--report",
            str(path),
        )
    )
    assert (
        a["status"] == "succeeded" and a["chart_spec"]["chart_type"] == "horizontal_bar"
    )
    assert "Vega-Lite" in path.read_text(encoding="utf-8")


def test_clarify_interactive_and_separate_commands() -> None:
    a = json.loads(invoke("plan", "--question", "Show gross volume.", "--json"))
    assert a["status"] == "clarification" and a["query"] is None
    assert "awaiting_approval" in invoke(
        "clarify", "--run-id", a["run_id"], "--answer", "Q2 2026"
    )
    output = invoke("ask", "--question", "Show gross volume.", stdin="Q2 2026\nn\n")
    assert "Clarification answer" in output and "cancelled" in output


def test_cli_errors_are_actionable() -> None:
    assert "INVALID_RUN_ID" in invoke("show", "--run-id", "../other", code=1)
    assert "RUN_UNAVAILABLE" in invoke("show", "--run-id", "a" * 32, code=1)
    assert "INPUT_EMPTY" in invoke("ask", "--question", " ", code=1)
    assert "UNSUPPORTED_REQUEST" in invoke(
        "ask", "--question", "Forecast transactions in 2026-08.", code=1
    )
    assert "Invalid arguments" in invoke(
        "plan", "--question", QUESTION, "--as-of", "yesterday", code=1
    )


def test_init_and_doctor(tmp_path: Path) -> None:
    db = tmp_path / "demo.duckdb"
    invoke("init-db", "--out", str(db))
    assert "Validated 5 SQL exemplars" in invoke("doctor", "--db", str(db))
    retyped = tmp_path / "retyped.duckdb"
    shutil.copy(db, retyped)
    with duckdb.connect(str(retyped)) as conn:
        conn.execute("ALTER TABLE fact_sessions ALTER converted TYPE VARCHAR")
    assert "SCHEMA_MISMATCH" in invoke("doctor", "--db", str(retyped), code=1)
    assert invoke("doctor", "--db", str(tmp_path / "missing.duckdb"), code=1)
    assert "CATALOG_INVALID" in invoke(
        "doctor", "--config", str(tmp_path / "missing.yaml"), code=1
    )


def test_golden_scorecard_and_failed_gate(tmp_path: Path) -> None:
    summary = tmp_path / "scores.json"
    assert "Overall: 40/40" in invoke("eval", "--out", str(summary))
    score = json.loads(summary.read_text(encoding="utf-8"))
    assert score["plan_fields"] == {"matched": 144, "total": 144}
    for group, n in (
        ("clarification", 4),
        ("unsupported_refusal", 4),
        ("safety_adversarial", 6),
        ("raw_sql_safety", 6),
    ):
        assert score["slices"][group] == {"passed": n, "total": n, "db_calls": 0}
    raw = score["slices"]["raw_sql_numeric"]
    assert (raw["passed"], raw["total"]) == (4, 4) and raw["db_calls"] > 0
    case = json.loads(
        resource("data/evals/cases.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    case["expected_result_snapshot"] = "incorrect.json"
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(case), encoding="utf-8")
    (tmp_path / "incorrect.json").write_text(
        '{"columns":[],"rows":[],"comparisons":[]}', encoding="utf-8"
    )
    assert "snapshot" in invoke("eval", "--cases", str(cases), code=1)


@pytest.mark.parametrize("name", ["out.MD", "out.Html", "out.JSON"])
def test_ask_report_extension_is_case_insensitive(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    invoke(
        "ask",
        "--question",
        "Show gross volume for Q2 2026.",
        "--auto-approve",
        "--report",
        str(path),
    )
    assert "gross_volume" in path.read_text(encoding="utf-8")


def test_ask_report_unknown_extension_is_rejected(tmp_path: Path) -> None:
    output = invoke(
        "ask",
        "--question",
        "Show gross volume for Q2 2026.",
        "--auto-approve",
        "--report",
        str(tmp_path / "out.txt"),
        code=1,
    )
    assert "INVALID_REPORT_FORMAT" in output
