"""Replay plans by question, locale, as-of date and full clarification history."""

import json
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from ..domain.errors import AnalysisError
from ..domain.models import AnalysisPlan, StrictModel
from .base import PlannerInput, PlannerResult, normalize


class Recording(StrictModel):
    normalized_question: str
    locale: str
    as_of_date: date
    clarification_history: list[tuple[str, str]]
    plan: AnalysisPlan


def _key(text: str, locale: str, as_of: date, history: list[tuple[str, str]]) -> tuple:
    return (
        normalize(text),
        locale,
        as_of,
        tuple((normalize(q), normalize(a)) for q, a in history),
    )


class RecordedPlanner:
    planner_id = "recorded"

    def __init__(self, path: Path):
        self._plans: dict[tuple, AnalysisPlan] = {}
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                record = Recording.model_validate(json.loads(line))
                key = _key(
                    record.normalized_question,
                    record.locale,
                    record.as_of_date,
                    record.clarification_history,
                )
                if key in self._plans:
                    raise ValueError("Duplicate recording")
                self._plans[key] = record.plan
        except (ValueError, ValidationError, OSError):
            raise AnalysisError("RECORDINGS_INVALID") from None

    def lookup(self, request: PlannerInput) -> AnalysisPlan | None:
        return self._plans.get(
            _key(
                request.sanitized_question,
                request.locale,
                request.as_of_date,
                request.clarification_history,
            )
        )

    def generate_plan(self, request: PlannerInput) -> PlannerResult:
        plan = self.lookup(request)
        if plan is None:
            raise AnalysisError("RECORDING_NOT_FOUND")
        return PlannerResult(
            plan=plan, planner_id=self.planner_id, prompt_version="1.0", latency_ms=0
        )
