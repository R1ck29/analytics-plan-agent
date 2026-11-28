"""Choose local Vega-Lite encodings exclusively from verified aggregates."""

from typing import Any

from ..domain.models import AnalysisPlan, ChartSpec, QueryResult
from ..semantic.catalog import SemanticCatalog


def select_chart(
    plan: AnalysisPlan, result: QueryResult, catalog: SemanticCatalog
) -> ChartSpec:
    def table(kind: str, reason: str) -> ChartSpec:
        return ChartSpec(chart_type=kind, reason=reason, vega_lite_spec=None)

    dims = plan.dimensions
    if not dims:
        kind = (
            "metric_cards_with_delta"
            if plan.intent == "period_compare"
            else "metric_cards"
        )
        return table(kind, "Scalar aggregates.")
    trend = plan.intent == "trend"
    if plan.intent == "period_compare" and len(dims) > 1:
        return table("table_only", "Compare two-dimensional keys in the delta table.")
    if not trend and max(len({row[d] for row in result.rows}) for d in dims) > 20:
        return table("table_only", "More than twenty categories.")
    metrics = {**catalog.raw["base_metrics"], **catalog.raw["derived_metrics"]}
    units = {metrics[m]["unit"] for m in plan.metrics}
    x = next((d for d in dims if d in {"month", "week"}), dims[0])
    other = next((d for d in dims if d != x), None)
    values = [
        {
            **{str(d): str(row[d]) for d in dims},
            "metric": m,
            "unit": metrics[m]["unit"],
            "value": float(str(row[m])) if row[m] is not None else None,
            "period_label": row.get("period_label"),
        }
        for row in result.rows
        for m in plan.metrics
    ]
    encoding: dict[str, Any]
    if trend:
        kind = (
            "small_multiples_line"
            if len(units) > 1 or len(plan.metrics) > 3
            else "line_chart"
        )
        encoding = {
            "x": {"field": x, "type": "temporal", "sort": "ascending"},
            "y": {"field": "value", "type": "quantitative"},
            "color": {"field": "metric", "type": "nominal"},
        }
        if other:
            encoding["strokeDash"] = {"field": other, "type": "nominal"}
    else:
        kind = (
            "grouped_bar_compare"
            if plan.intent == "period_compare"
            else "grouped_bar"
            if other
            else "horizontal_bar"
        )
        encoding = {
            "y": {"field": x, "type": "nominal"},
            "x": {"field": "value", "type": "quantitative"},
        }
        series = "period_label" if plan.intent == "period_compare" else other
        if series:
            encoding.update(
                color={"field": series, "type": "nominal"}, yOffset={"field": series}
            )
    view = {"mark": "line" if trend else "bar", "encoding": encoding}
    spec: dict[str, Any] = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": values},
    }
    if kind == "small_multiples_line" or (not trend and len(plan.metrics) > 1):
        spec.update(
            facet={"row": {"field": "metric", "type": "nominal"}},
            spec=view,
            resolve={"scale": {"y" if trend else "x": "independent"}},
        )
    else:
        spec.update(view)
    return ChartSpec(
        chart_type=kind,
        reason="Aggregate grain, metric units and cardinality.",
        vega_lite_spec=spec,
    )
