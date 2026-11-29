"""Pack whole grounding items at the structured raw-SQL planner boundary."""

from typing import Literal

from ..domain.errors import AnalysisError
from ..domain.models import (
    DateRange,
    PlannerContextItem,
    PlannerContextTrace,
    StrictModel,
)
from ..execution.inspector import (
    AggregateSample,
    ColumnProfile,
    DataInspectorProtocol,
    SchemaSnapshot,
)
from ..sql.exemplars import ExemplarSummary

DEFAULT_CONTEXT_BUDGET_CHARS = 32_768


def validate_budget(budget_chars: int) -> int:
    if type(budget_chars) is not int or budget_chars < 0:
        raise AnalysisError("INVALID_CONTEXT_BUDGET")
    return budget_chars


class ContextPacker:
    """Count each item's compact JSON, including exemplar metadata and SQL."""

    def __init__(self, budget_chars: int) -> None:
        self.budget_chars = validate_budget(budget_chars)
        self.remaining = budget_chars
        self.items: list[PlannerContextItem] = []
        # Once an inspector payload is dropped, the run cannot be grounded;
        # stay closed even if the planner swallows the error.
        self.inspector_over_budget = False

    def _include_if_fits(
        self, kind: Literal["exemplar", "inspector"], item_id: str, payload: StrictModel
    ) -> bool:
        size = len(payload.model_dump_json())
        included = size <= self.remaining
        count = size if included else 0
        self.items.append(
            PlannerContextItem(
                kind=kind, id=item_id, char_count=count, truncated=not included
            )
        )
        self.remaining -= count
        return included

    def pack_exemplars(self, selected: list[ExemplarSummary]) -> list[ExemplarSummary]:
        return [
            item
            for item in selected
            if self._include_if_fits("exemplar", item.id, item)
        ]

    def ensure_inspector_open(self) -> None:
        if self.inspector_over_budget:
            raise AnalysisError("CONTEXT_BUDGET_EXCEEDED")

    def inspector_output[T: StrictModel](self, item_id: str, payload: T) -> T:
        self.ensure_inspector_open()
        if not self._include_if_fits("inspector", item_id, payload):
            self.inspector_over_budget = True
            raise AnalysisError("CONTEXT_BUDGET_EXCEEDED")
        return payload

    def trace(self) -> PlannerContextTrace:
        dropped = [item.id for item in self.items if item.truncated]
        return PlannerContextTrace(
            budget_chars=self.budget_chars,
            items=self.items,
            dropped_ids=dropped,
            complete=not dropped,
        )


class TracingInspector:
    def __init__(self, inspector: DataInspectorProtocol, packer: ContextPacker) -> None:
        self.inspector = inspector
        self.packer = packer

    @property
    def calls_used(self) -> int:
        return self.inspector.calls_used

    def describe_schema(self) -> SchemaSnapshot:
        self.packer.ensure_inspector_open()
        return self.packer.inspector_output(
            "describe_schema", self.inspector.describe_schema()
        )

    def profile_column(
        self, table: str, column: str, period: DateRange | None = None
    ) -> ColumnProfile:
        self.packer.ensure_inspector_open()
        profile = self.inspector.profile_column(table, column, period)
        return self.packer.inspector_output(
            f"profile_column:{profile.table}.{profile.column}", profile
        )

    def sample_aggregates(
        self,
        table: str,
        dimensions: list[str],
        period: DateRange | None = None,
        limit: int = 10,
    ) -> AggregateSample:
        self.packer.ensure_inspector_open()
        sample = self.inspector.sample_aggregates(table, dimensions, period, limit)
        item_id = f"sample_aggregates:{sample.table}:{','.join(sample.dimensions)}"
        return self.packer.inspector_output(item_id, sample)
