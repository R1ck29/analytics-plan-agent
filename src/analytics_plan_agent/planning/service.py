"""Pass sanitized requests and safe repair feedback across the planner boundary."""

from pathlib import Path

from pydantic import ValidationError

from ..domain.errors import AnalysisError
from ..domain.models import AnalysisRequest
from ..llm.base import PlannerInput, PlannerProtocol, PlannerResult
from ..llm.recorded_planner import RecordedPlanner
from ..llm.rule_planner import RuleBasedPlanner
from ..semantic.catalog import SemanticCatalog
from ..semantic.public_context import public_context
from .preflight import preflight
from .validator import validate_plan


class HybridOfflinePlanner:
    planner_id = "offline"

    def __init__(self, recordings: Path):
        self.recorded = RecordedPlanner(recordings) if recordings.is_file() else None
        self.rule = RuleBasedPlanner()

    def generate_plan(self, request: PlannerInput) -> PlannerResult:
        if self.recorded and self.recorded.lookup(request) is not None:
            return self.recorded.generate_plan(request)
        return self.rule.generate_plan(request)


def get_planner(mode: str, recordings: Path) -> PlannerProtocol:
    if mode == "recorded":
        return RecordedPlanner(recordings)
    if mode == "rule":
        return RuleBasedPlanner()
    if mode == "offline":
        return HybridOfflinePlanner(recordings)
    raise AnalysisError("PLANNER_UNAVAILABLE")


def plan_question(
    request: AnalysisRequest,
    catalog: SemanticCatalog,
    history: list[tuple[str, str]],
    planner: PlannerProtocol,
) -> PlannerResult:
    prompt = PlannerInput(
        sanitized_question=preflight(request.question),
        locale=request.locale,
        as_of_date=request.as_of_date,
        semantic_context_json=public_context(catalog),
        clarification_history=[(q, preflight(a)) for q, a in history],
    )
    for attempt in range(2):
        try:
            result = planner.generate_plan(prompt)
            plan = validate_plan(result.plan, catalog)
            return result.model_copy(update={"plan": plan})
        except ValidationError:
            code = "PLAN_SCHEMA_INVALID"
        except AnalysisError as error:
            if error.code not in {"PLAN_RULE_INVALID", "PLAN_SCHEMA_INVALID"}:
                raise
            code = error.code
        if attempt:
            raise AnalysisError(code)
        prompt = prompt.model_copy(update={"repair_errors": [code]})
    raise AssertionError("unreachable")
