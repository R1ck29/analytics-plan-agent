"""Enforce semantic and policy constraints on structurally valid plans."""

from datetime import date, timedelta

from pydantic import ValidationError

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import (
    AnalysisPlan,
    DateRange,
    DimensionId,
    PlanStatus,
)
from analytics_plan_agent.semantic.catalog import SemanticCatalog


def _require(condition: object, field: str) -> None:
    if not condition:
        raise AnalysisError("PLAN_RULE_INVALID", field)


def _period(period: DateRange | None, catalog: SemanticCatalog) -> None:
    policy = catalog.raw["policies"]
    _require(period is not None, "period")
    assert period is not None
    _require(
        date.fromisoformat(policy["earliest_date"])
        <= period.start
        < period.end_exclusive
        <= date.fromisoformat(policy["latest_date"]) + timedelta(days=1),
        "period",
    )
    _require(
        (period.end_exclusive - period.start).days <= policy["max_lookback_days"],
        "period",
    )


def validate_plan(candidate: object, catalog: SemanticCatalog) -> AnalysisPlan:
    try:
        # Revalidate even model copies from custom planner implementations.
        plan = AnalysisPlan.model_validate(
            candidate.model_dump() if isinstance(candidate, AnalysisPlan) else candidate
        )
    except ValidationError as exc:
        code = (
            "PLAN_RULE_INVALID"
            if any(
                e["type"] == "too_long" and "values" in e["loc"] for e in exc.errors()
            )
            else "PLAN_SCHEMA_INVALID"
        )
        raise AnalysisError(code) from exc
    if plan.status == PlanStatus.NEEDS_CLARIFICATION:
        _require(
            plan.clarification_question
            and plan.clarification_question.strip()
            and 2 <= len(plan.clarification_options) <= 4
            and all(v.strip() for v in plan.clarification_options),
            "clarification_options",
        )
        return plan
    if plan.status == PlanStatus.UNSUPPORTED:
        _require(
            plan.unsupported_reason and plan.unsupported_reason.strip(),
            "unsupported_reason",
        )
        return plan
    _require(
        plan.intent
        and plan.clarification_question is None
        and plan.unsupported_reason is None
        and not plan.clarification_options,
        "status",
    )
    _require(
        1 <= len(plan.metrics) <= 6 and len(set(plan.metrics)) == len(plan.metrics),
        "metrics",
    )
    _period(plan.primary_period, catalog)
    dims = plan.dimensions
    policy = catalog.raw["policies"]
    _require(
        len(dims) <= policy["max_dimensions"] and len(set(dims)) == len(dims),
        "dimensions",
    )
    timed = set(dims) & {DimensionId.MONTH, DimensionId.WEEK}
    if plan.intent == "period_compare":
        _period(plan.comparison_period, catalog)
        assert plan.primary_period and plan.comparison_period
        _require(
            plan.primary_period.start >= plan.comparison_period.end_exclusive
            or plan.comparison_period.start >= plan.primary_period.end_exclusive,
            "comparison_period",
        )
        _require(not timed, "dimensions")
    else:
        _require(plan.comparison_period is None, "comparison_period")
        if plan.intent == "summary":
            _require(not dims, "dimensions")
        elif plan.intent == "trend":
            _require(len(timed) == 1, "dimensions")
        else:
            _require(dims and not timed, "dimensions")
    if plan.top_n is not None:
        _require(
            plan.intent in ("breakdown", "period_compare")
            and dims
            and 1 <= plan.top_n <= policy["max_top_n"],
            "top_n",
        )
    _require(plan.sort is None or plan.sort.metric in plan.metrics, "sort")
    used = {f.dimension for f in plan.filters}
    _require(len(used) == len(plan.filters) <= policy["max_filters"], "filters")
    if {"sessions", "conversion_rate"}.intersection(plan.metrics):
        _require(DimensionId.PAYMENT_METHOD not in used.union(dims), "payment_method")
    filters = []
    for filt in plan.filters:
        config = catalog.raw["dimensions"][filt.dimension]
        _require(
            config["filterable"] and len(filt.values) <= policy["max_filter_values"],
            "filters",
        )
        allowed = {v.casefold(): v for v in config["allowed_values"]}
        _require(all(v.casefold() in allowed for v in filt.values), "filters.values")
        _require(filt.operator != "eq" or len(filt.values) == 1, "filters.values")
        filters.append(
            filt.model_copy(
                update={"values": [allowed[v.casefold()] for v in filt.values]}
            )
        )
    return plan.model_copy(update={"filters": filters})
