"""A prior month's approved exemplar must not determine the recorded answer."""

import json
import shutil
from pathlib import Path

import duckdb

from analytics_plan_agent.config import resource
from analytics_plan_agent.interfaces.evaluation import matches_snapshot
from analytics_plan_agent.llm.recorded_raw_sql_planner import RecordedRawSqlPlanner
from analytics_plan_agent.orchestration.workflow import Workflow
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.exemplars import ExemplarStore

QUESTION = "What was the approval rate by region and payment method in November 2025?"


def test_november_approval_rate_with_stale_october_exemplar(
    small_db: Path, tmp_path: Path, catalog: SemanticCatalog
) -> None:
    directory = shutil.copytree(resource("configs/exemplars"), tmp_path / "exemplars")
    fixture = (
        Path(__file__).parents[1] / "fixtures/stale_exemplars/october_approval_rate.sql"
    )
    shutil.copy(fixture, directory)
    with duckdb.connect(str(small_db), read_only=True) as conn:
        store = ExemplarStore.load(directory, catalog, conn)
        stale = store.select(QUESTION)[0]
        assert stale.id == "october_approval_rate"
        cursor = conn.execute(stale.sql)
        october_rates = {
            (region, method): rate for region, method, _, _, rate in cursor.fetchall()
        }

    flow = Workflow(small_db, root=tmp_path)
    planner = RecordedRawSqlPlanner(resource("data/evals/recorded_raw_sql.jsonl"))
    artifact = flow.plan_raw_sql(QUESTION, planner, exemplars=store)
    flow.approve(artifact.run_id)
    november = flow.execute(artifact.run_id)
    gold = json.loads(
        resource("data/evals/snapshots/raw_gateway_approval.json").read_text()
    )
    assert matches_snapshot(november, gold)
    assert november.result
    november_rates = {
        (r["region"], r["payment_method"]): r["approval_rate"]
        for r in november.result.rows
    }
    assert (
        october_rates["cross_border", "card"] != november_rates["cross_border", "card"]
    )
