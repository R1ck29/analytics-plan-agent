"""Provider-independent planner boundary, expressed only in logical catalog terms."""

import unicodedata
from datetime import date
from typing import Literal, Protocol

from pydantic import Field

from ..domain.models import AnalysisPlan, StrictModel
from ..execution.inspector import DataInspectorProtocol
from ..sql.exemplars import ExemplarSummary
from ..sql.gate_models import GateRejection, RawSqlDraft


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


class RawSqlPlannerInput(StrictModel):
    sanitized_question: str
    locale: Literal["en", "ja"]
    as_of_date: date
    schema_context_json: str
    exemplars: list[ExemplarSummary] = Field(default_factory=list)
    repair_errors: list[GateRejection] = Field(default_factory=list)


class RawSqlPlannerResult(StrictModel):
    draft: RawSqlDraft
    planner_id: str
    prompt_version: str
    latency_ms: int
    token_usage: dict[str, int] | None = None


class RawSqlPlannerProtocol(Protocol):
    """Sibling of PlannerProtocol for planners that author SQL directly."""

    @property
    def planner_id(self) -> str: ...

    def generate_sql(
        self,
        request: RawSqlPlannerInput,
        inspector: DataInspectorProtocol | None = None,
    ) -> RawSqlPlannerResult: ...


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
