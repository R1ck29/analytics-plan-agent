import json
import shutil
from pathlib import Path

from analytics_plan_agent.config import resource
from analytics_plan_agent.interfaces.evaluation import evaluate
from analytics_plan_agent.orchestration.workflow import Workflow


def test_raw_sql_eval_flags_omitted_exemplars(small_db: Path, tmp_path: Path) -> None:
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

    flow = Workflow(small_db, root=tmp_path, context_budget_chars=1)
    report = evaluate(flow, cases, tmp_path / "summary.json")
    assert (report["passed"], report["total"]) == (0, 2)
    assert {case["id"]: case["failures"] for case in report["cases"]} == {
        case_id: ["context_complete"] for case_id in selected
    }
