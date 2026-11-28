import json
from datetime import date
from pathlib import Path

import pytest

from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import AnalysisPlan, AnalysisRequest
from analytics_plan_agent.llm.base import (
    PlannerInput,
    PlannerResult,
    RawSqlPlannerInput,
)
from analytics_plan_agent.llm.recorded_planner import RecordedPlanner
from analytics_plan_agent.llm.recorded_raw_sql_planner import RecordedRawSqlPlanner
from analytics_plan_agent.llm.rule_planner import RuleBasedPlanner
from analytics_plan_agent.planning.service import get_planner, plan_question
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.semantic.public_context import public_context

RECORDINGS = Path("data/evals/recorded_plans.jsonl")
CASES = [
    json.loads(line)
    for line in Path("data/evals/cases.jsonl").read_text(encoding="utf-8").splitlines()
]


@pytest.fixture(scope="module")
def catalog() -> SemanticCatalog:
    return SemanticCatalog.load()


def _request(text: str) -> AnalysisRequest:
    return AnalysisRequest(question=text, as_of_date=date(2026, 6, 30))


@pytest.mark.parametrize(
    "case", [c for c in CASES if c["expected_plan"]], ids=lambda c: c["id"]
)
def test_rule_and_replay_match_starter_plans(
    catalog: SemanticCatalog, case: dict
) -> None:
    request = AnalysisRequest.model_validate(
        {k: case[k] for k in ("question", "locale", "as_of_date")}
    )
    for mode, planner_id in (
        ("rule", "rule"),
        ("offline", "recorded"),
        ("recorded", "recorded"),
    ):
        planner = get_planner(mode, RECORDINGS)
        response = plan_question(request, catalog, [], planner)
        assert response.planner_id == planner_id
        plan = response.plan.model_dump(mode="json")
        assert {k: plan[k] for k in case["expected_plan"]} == case["expected_plan"]


@pytest.mark.parametrize(
    ("text", "start", "reference"),
    [
        ("先月のオンラインの売上を前月と比較", date(2026, 5, 1), date(2026, 4, 1)),
        ("直近12か月のトラフィック", date(2025, 6, 1), None),
        ("Compare gross volume for 2024-03 MoM", date(2024, 3, 1), date(2024, 2, 1)),
        ("2025-01 card GMV by region", date(2025, 1, 1), None),
    ],
)
def test_unrecorded_dates(
    catalog: SemanticCatalog,
    tmp_path: Path,
    text: str,
    start: date,
    reference: date | None,
) -> None:
    plan = plan_question(
        _request(text), catalog, [], get_planner("offline", tmp_path / "absent.jsonl")
    ).plan
    assert plan.primary_period and plan.primary_period.start == start
    assert (
        plan.comparison_period.start if plan.comparison_period else None
    ) == reference


@pytest.mark.parametrize(
    "text",
    [
        "Traffic in 2026-13",
        "Sales volume 2025-02-29",
        "GMV last 9999 months",
        "Compare traffic in Q1 2025 versus Q1 2025",
    ],
)
def test_unclear_dates(catalog: SemanticCatalog, text: str) -> None:
    plan = plan_question(_request(text), catalog, [], RuleBasedPlanner()).plan
    assert plan.status == "needs_clarification" and len(plan.clarification_options) >= 2


@pytest.mark.parametrize(
    ("question", "answer", "start", "ref"),
    [
        ("Show gross volume.", "Q1 2026", date(2026, 1, 1), None),
        ("Show sessions in 2031-01.", "Q2 2025", date(2025, 4, 1), None),
        (
            "Compare transactions in 2026-04 to a baseline.",
            "Previous month",
            date(2026, 4, 1),
            date(2026, 3, 1),
        ),
        (
            "Compare transactions in 2026-04 to a baseline.",
            "Same month last year",
            date(2026, 4, 1),
            date(2025, 4, 1),
        ),
    ],
)
def test_recorded_to_rule_clarification(
    catalog: SemanticCatalog, question: str, answer: str, start: date, ref: date | None
) -> None:
    planner = get_planner("offline", RECORDINGS)
    request = _request(question)
    initial = plan_question(request, catalog, [], planner)
    assert initial.planner_id == "recorded" and initial.plan.clarification_question
    final = plan_question(
        request, catalog, [(initial.plan.clarification_question, answer)], planner
    )
    assert final.planner_id == "rule"
    assert final.plan.primary_period and final.plan.primary_period.start == start
    assert (
        final.plan.comparison_period.start if final.plan.comparison_period else None
    ) == ref


def test_recording_key_uses_all_fields(
    catalog: SemanticCatalog, tmp_path: Path
) -> None:
    row = json.loads(RECORDINGS.read_text(encoding="utf-8").splitlines()[0])
    row["clarification_history"] = [["Which metric?", "Transactions"]]
    file = tmp_path / "recording.jsonl"
    file.write_text(json.dumps(row), encoding="utf-8")
    planner = RecordedPlanner(file)
    prompt = PlannerInput(
        sanitized_question=row["normalized_question"].upper(),
        locale="en",
        as_of_date=date(2026, 6, 30),
        semantic_context_json=public_context(catalog),
        clarification_history=[("Which metric?", "Transactions")],
    )
    assert planner.generate_plan(prompt).planner_id == "recorded"
    different: list[dict[str, object]] = [
        {"clarification_history": []},
        {"locale": "ja"},
        {"as_of_date": date(2026, 6, 29)},
        {"sanitized_question": "different question"},
    ]
    for changes in different:
        with pytest.raises(AnalysisError, match="^RECORDING_NOT_FOUND$"):
            planner.generate_plan(prompt.model_copy(update=changes))
    file.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    with pytest.raises(AnalysisError, match="^RECORDINGS_INVALID$"):
        RecordedPlanner(file)
    with pytest.raises(AnalysisError, match="^PLANNER_UNAVAILABLE$"):
        get_planner("remote", file)


@pytest.mark.parametrize("code", ["PLAN_SCHEMA_INVALID", "PLAN_RULE_INVALID"])
@pytest.mark.parametrize("recover", [True, False])
def test_exactly_one_safe_repair(
    catalog: SemanticCatalog, code: str, recover: bool
) -> None:
    calls: list[PlannerInput] = []

    class FlakyPlanner:
        planner_id = "flaky"

        def generate_plan(self, prompt: PlannerInput) -> PlannerResult:
            calls.append(prompt)
            response = RuleBasedPlanner().generate_plan(prompt)
            if len(calls) == 2 and recover:
                return response
            if code == "PLAN_SCHEMA_INVALID":
                AnalysisPlan.model_validate({"unexpected": "private planner details"})
                raise AssertionError("expected schema failure")
            return response.model_copy(
                update={"plan": response.plan.model_copy(update={"metrics": []})}
            )

    if recover:
        result = plan_question(_request("Q2 2026 traffic"), catalog, [], FlakyPlanner())
        assert result.plan.metrics == ["sessions"]
    else:
        with pytest.raises(AnalysisError) as exc:
            plan_question(_request("Q2 2026 traffic"), catalog, [], FlakyPlanner())
        assert exc.value.code == code
    assert [c.repair_errors for c in calls] == [[], [code]]


def test_s01_to_s05_prevent_planning_on_any_turn(catalog: SemanticCatalog) -> None:
    class UnusedPlanner:
        planner_id = "unused"

        def generate_plan(self, prompt: PlannerInput) -> PlannerResult:
            pytest.fail("preflight should have stopped before planner invocation")

    for question, history in [
        ("drop table", []),
        ("show gmv", [("Which period?", "drop table")]),
    ]:
        with pytest.raises(AnalysisError, match="^UNSAFE_INPUT_REJECTED$"):
            plan_question(_request(question), catalog, history, UnusedPlanner())


def test_recorded_raw_sql_planner_replays_and_fails_closed(tmp_path: Path) -> None:
    planner = RecordedRawSqlPlanner(resource("data/evals/recorded_raw_sql.jsonl"))
    request = RawSqlPlannerInput(
        sanitized_question="Count the payments listed in the  UPLOADED spreadsheet.",
        locale="en",
        as_of_date=date(2026, 6, 30),
        schema_context_json="{}",
    )
    assert "read_csv" in planner.generate_sql(request).draft.sql
    with pytest.raises(AnalysisError, match="RECORDING_NOT_FOUND"):
        planner.generate_sql(request.model_copy(update={"locale": "ja"}))
    line = resource("data/evals/recorded_raw_sql.jsonl").read_text().splitlines()[0]
    for content in (f"{line}\n{line}\n", "{"):
        broken = tmp_path / "broken.jsonl"
        broken.write_text(content, encoding="utf-8")
        with pytest.raises(AnalysisError, match="RECORDINGS_INVALID"):
            RecordedRawSqlPlanner(broken)
