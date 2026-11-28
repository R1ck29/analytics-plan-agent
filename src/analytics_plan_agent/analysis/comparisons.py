"""Exact descriptive differences on the union of current and reference keys."""

from decimal import Decimal

from ..domain.models import AnalysisPlan, ComparisonRow, QueryResult, QueryWarning


def compare(
    plan: AnalysisPlan, result: QueryResult
) -> tuple[list[ComparisonRow], list[QueryWarning]]:
    if plan.intent != "period_compare":
        return [], []
    groups: dict[tuple, dict] = {}
    for row in result.rows:
        key = tuple(
            str(row[d]) if row[d] is not None else None for d in plan.dimensions
        )
        groups.setdefault(key, {})[str(row["period_label"])] = row

    comparisons = []
    warnings = {}
    for key, periods in groups.items():
        for metric in plan.metrics:
            values = [
                periods.get(period, {}).get(metric)
                for period in ("current", "reference")
            ]
            current, reference = (
                Decimal(str(x)) if x is not None else None for x in values
            )
            change = (
                current - reference
                if current is not None and reference is not None
                else None
            )
            growth = change / reference if change is not None and reference else None
            if not reference:
                warnings["ZERO_REFERENCE"] = (
                    "Growth is unavailable for a zero or missing reference."
                )
            if len(periods) != 2:
                warnings["MISSING_COMPARISON_PERIOD"] = (
                    "A segment is absent from one period."
                )
            comparisons.append(
                ComparisonRow(
                    dimension_values=dict(zip(plan.dimensions, key, strict=True)),
                    metric=metric,
                    current_value=current,
                    reference_value=reference,
                    absolute_change=change,
                    growth_rate=growth,
                )
            )
    return comparisons, [QueryWarning(code=k, message=v) for k, v in warnings.items()]
