"""A prior month's approved exemplar must not determine the recorded answer."""

import json
import shutil
from pathlib import Path

from recorded import Session, warehouse

from analytics_plan_agent.config import resource
from analytics_plan_agent.execution.approval import issue
from analytics_plan_agent.execution.inspector import DataInspectorProtocol
from analytics_plan_agent.interfaces.evaluation import matches_snapshot
from analytics_plan_agent.llm.base import RawSqlPlannerInput, RawSqlPlannerResult
from analytics_plan_agent.llm.recorded_raw_sql_planner import RecordedRawSqlPlanner
from analytics_plan_agent.orchestration.workflow import Workflow
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.exemplars import ExemplarStore
from analytics_plan_agent.sql.gate_models import RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query


class _StaleCopyPlanner:
    """Drafts the top-ranked exemplar's SQL verbatim, as a naive planner might."""

    planner_id = "stale_copy"

    def __init__(self, sql: str) -> None:
        self.sql = sql

    def generate_sql(
        self,
        request: RawSqlPlannerInput,
        inspector: DataInspectorProtocol | None = None,
    ) -> RawSqlPlannerResult:
        assert request.exemplars[0].sql == self.sql
        return RawSqlPlannerResult(
            draft=RawSqlDraft(sql=self.sql),
            planner_id=self.planner_id,
            prompt_version="test",
            latency_ms=0,
        )


QUESTION = "What was the approval rate by region and payment method in November 2025?"


def test_november_approval_rate_with_stale_october_exemplar(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    directory = shutil.copytree(resource("configs/exemplars"), tmp_path / "exemplars")
    fixture = (
        Path(__file__).parents[1] / "fixtures/stale_exemplars/october_approval_rate.sql"
    )
    shutil.copy(fixture, directory)
    # The runtime guard proves the stale exemplar as well; only its month is wrong.
    store = ExemplarStore.load(directory, catalog, Session(catalog))
    stale = store.select(QUESTION)[0]
    assert stale.id == "october_approval_rate"
    october = build_raw_query(RawSqlDraft(sql=stale.sql), catalog)
    executor = warehouse(catalog)
    issue(tmp_path, "october", october)
    with executor.approved(tmp_path, "october", october):
        october_rates = {
            (row["region"], row["payment_method"]): row["approval_rate"]
            for row in executor.run(october).rows
        }

    flow = Workflow(executor=executor, root=tmp_path)
    planner = RecordedRawSqlPlanner(resource("data/evals/recorded_raw_sql.jsonl"))
    artifact = flow.plan_raw_sql(QUESTION, planner, exemplars=store)
    flow.approve(artifact.run_id)
    november = flow.execute(artifact.run_id)
    gold = json.loads(
        resource("data/evals/snapshots/raw_gateway_approval.json").read_text()
    )
    assert matches_snapshot(november, gold)
    trace = november.context_trace
    assert trace is not None and trace.complete is True
    first = trace.items[0]
    assert (first.kind, first.id, first.truncated) == (
        "exemplar",
        "october_approval_rate",
        False,
    )
    assert first.char_count == len(stale.model_dump_json())

    copied = flow.plan_raw_sql(QUESTION, _StaleCopyPlanner(stale.sql), exemplars=store)
    assert copied.status == "awaiting_approval"
    flow.approve(copied.run_id)
    stale_run = flow.execute(copied.run_id)
    assert stale_run.status == "succeeded"
    assert not matches_snapshot(stale_run, gold)
    assert november.result
    november_rates = {
        (r["region"], r["payment_method"]): r["approval_rate"]
        for r in november.result.rows
    }
    assert (
        october_rates["cross_border", "card"] != november_rates["cross_border", "card"]
    )
