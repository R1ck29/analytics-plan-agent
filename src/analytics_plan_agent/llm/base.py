"""Provider-independent planner boundary, expressed only in logical catalog terms."""

import unicodedata
from datetime import date
from typing import Literal, Protocol

from pydantic import Field

from ..domain.models import AnalysisPlan, StrictModel


class PlannerInput(StrictModel):
    sanitized_question: str
    locale: Literal["en", "ja"]
    as_of_date: date
    semantic_context_json: str
    clarification_history: list[tuple[str, str]] = Field(default_factory=list)
    repair_errors: list[str] = Field(default_factory=list)


class PlannerResult(StrictModel):
    plan: AnalysisPlan
    planner_id: str
    prompt_version: str
    latency_ms: int
    token_usage: dict[str, int] | None = None


class PlannerProtocol(Protocol):
    @property
    def planner_id(self) -> str: ...

    def generate_plan(self, request: PlannerInput) -> PlannerResult: ...


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
