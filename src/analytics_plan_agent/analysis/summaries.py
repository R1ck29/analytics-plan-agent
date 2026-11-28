"""Describe verified evidence without causal inference."""

from decimal import Decimal

from ..domain.models import AnalysisPlan, ComparisonRow, QueryResult


def summarize(
    plan: AnalysisPlan, result: QueryResult, deltas: list[ComparisonRow]
) -> str:
    if not result.rows:
        return "No publishable aggregates for this selection."
    if deltas:
        lines = []
        for metric in plan.metrics:
            changes = [
                d
                for d in deltas
                if d.metric == metric and d.absolute_change is not None
            ]
            if changes:
                ordered = sorted(changes, key=lambda d: Decimal(str(d.absolute_change)))
                for label, item in (
                    ("Smallest change", ordered[0]),
                    ("Largest change", ordered[-1]),
                ):
                    key = (
                        ", ".join(str(v) for v in item.dimension_values.values())
                        or "overall"
                    )
                    lines.append(
                        f"{label} for {metric} ({key}): {item.current_value} vs {item.reference_value} ({item.absolute_change:+})."
                    )
        return (
            " ".join(lines)
            if lines
            else "No paired values are available for a period change."
        )
    if not plan.dimensions:
        return ", ".join(f"{m} = {result.rows[0][m]}" for m in plan.metrics) + "."
    metric = plan.metrics[0]
    rows = sorted(
        (row for row in result.rows if row[metric] is not None),
        key=lambda row: Decimal(str(row[metric])),
        reverse=True,
    )[:3]
    entries = [
        f"{', '.join(str(r[d]) for d in plan.dimensions)} ({r[metric]})" for r in rows
    ]
    return (
        f"Highest reported {metric}: " + ", ".join(entries) + "."
        if entries
        else "No defined values."
    )
