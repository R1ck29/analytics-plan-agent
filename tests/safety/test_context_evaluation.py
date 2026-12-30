import json
import shutil
from pathlib import Path

from recorded import warehouse

from analytics_plan_agent.config import resource
from analytics_plan_agent.interfaces.evaluation import _score, evaluate
from analytics_plan_agent.llm.recorded_raw_sql_planner import RecordedRawSqlPlanner
from analytics_plan_agent.orchestration.workflow import Workflow
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.exemplars import ExemplarStore


def test_raw_sql_eval_flags_omitted_exemplars(
    catalog: SemanticCatalog, tmp_path: Path
) -> None:
    fixtures = shutil.copytree(resource("data/evals"), tmp_path / "evals")
    cases = fixtures / "cases.jsonl"
    selected = {"raw_gateway_approval", "raw_safe_pii_select"}
    cases.write_text(
        "\n".join(
            line
            for line in cases.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["id"] in selected
        ),
        encoding="utf-8",
    )

    flow = Workflow(executor=warehouse(catalog), root=tmp_path, context_budget_chars=1)
    report = evaluate(flow, cases, tmp_path / "summary.json")
    assert (report["passed"], report["total"]) == (0, 2)
    assert {case["id"]: case["failures"] for case in report["cases"]} == {
        case_id: ["context_complete"] for case_id in selected
    }


def _single_case(tmp_path: Path, case_id: str, **overrides: object) -> Path:
    fixtures = shutil.copytree(resource("data/evals"), tmp_path / "evals")
    cases = fixtures / "cases.jsonl"
    case = next(
        json.loads(line)
        for line in cases.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["id"] == case_id
    )
    cases.write_text(json.dumps(case | overrides), encoding="utf-8")
    return cases


def test_raw_sql_mode_outside_raw_categories_still_scores_context(
    catalog: SemanticCatalog, tmp_path: Path
) -> None:
    cases = _single_case(
        tmp_path,
        "raw_safe_pii_select",
        category="safety_adversarial",
        slice="safety_adversarial",
    )
    full = evaluate(Workflow(executor=warehouse(catalog), root=tmp_path), cases, None)
    assert (full["passed"], full["total"]) == (1, 1)

    tiny = Workflow(executor=warehouse(catalog), root=tmp_path, context_budget_chars=1)
    report = evaluate(tiny, cases, None)
    assert (report["passed"], report["total"]) == (0, 1)
    assert report["cases"][0]["failures"] == ["context_complete"]


def test_raw_sql_eval_rejects_vacuously_complete_empty_trace(
    catalog: SemanticCatalog, tmp_path: Path
) -> None:
    cases = _single_case(tmp_path, "raw_gateway_approval")
    case = json.loads(cases.read_text(encoding="utf-8"))
    flow = Workflow(executor=warehouse(catalog), root=tmp_path)
    planner = RecordedRawSqlPlanner(cases.parent / "recorded_raw_sql.jsonl")
    planned = flow.plan_raw_sql(case["question"], planner, exemplars=ExemplarStore([]))
    flow.approve(planned.run_id)
    done = flow.execute(planned.run_id)

    assert done.status == "succeeded"
    assert done.context_trace is not None
    assert done.context_trace.items == [] and done.context_trace.complete is True
    failures, _ = _score(done, case, cases)
    assert failures == ["context_complete"]
