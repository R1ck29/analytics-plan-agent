"""Compile representative plans independently of the planner and the database."""

from dataclasses import replace
from datetime import date
from itertools import product
from pathlib import Path

import pytest
import sqlglot

from analytics_plan_agent.domain.models import AnalysisIntent, AnalysisPlan, MetricId
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.compiler import compile_query
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.fingerprint import fingerprint
from analytics_plan_agent.sql.safety import check_query


@pytest.fixture(scope="module")
def catalog() -> SemanticCatalog:
    return SemanticCatalog.load()


@pytest.fixture(scope="module", params=list(SqlDialect))
def warehouse(
    request: pytest.FixtureRequest, catalog: SemanticCatalog
) -> SemanticCatalog:
    """The checked-in catalog, retargeted to each supported dialect."""
    return replace(catalog, raw={**catalog.raw, "dialect": request.param.value})


def plan(
    intent: AnalysisIntent, metric: MetricId, operator: str = "eq"
) -> AnalysisPlan:
    dimensions = {
        "summary": [],
        "breakdown": ["merchant_category", "region"],
        "trend": ["week", "channel"],
        "period_compare": ["channel"],
    }[intent]
    primary = {"start": "2026-04-01", "end_exclusive": "2026-07-01"}
    reference = {"start": "2025-04-01", "end_exclusive": "2025-07-01"}
    return AnalysisPlan.model_validate(
        {
            "schema_version": "1.0",
            "status": "ready",
            "intent": intent,
            "metrics": [metric],
            "dimensions": dimensions,
            "primary_period": primary,
            "comparison_period": reference if intent == "period_compare" else None,
            "filters": [
                {
                    "dimension": "merchant_tier",
                    "operator": operator,
                    "values": ["smb"] if operator == "eq" else ["smb", "enterprise"],
                }
            ],
            "sort": {"metric": metric, "direction": "desc"}
            if intent == "period_compare"
            else None,
            "top_n": 2 if intent == "period_compare" else None,
            "clarification_question": None,
            "clarification_options": [],
            "unsupported_reason": None,
            "interpretation_note": "Synthetic totals.",
        }
    )


@pytest.mark.parametrize(("intent", "metric"), list(product(AnalysisIntent, MetricId)))
def test_compiler_matrix(
    intent: AnalysisIntent, metric: MetricId, warehouse: SemanticCatalog
) -> None:
    catalog = warehouse
    query = compile_query(plan(intent, metric), catalog)
    check_query(query, catalog)
    assert query.dialect is catalog.dialect
    assert len(sqlglot.parse(query.sql_template, read=catalog.dialect.value)) == 1
    if catalog.dialect is SqlDialect.HIVE:
        assert "DATE_TRUNC" not in query.sql_template
    assert query.sql_template.count("?") == len(query.params)
    assert metric in query.output_columns
    assert "smb" not in query.sql_template
    assert "2026" not in query.sql_template
    assert query.query_fingerprint == fingerprint(
        query.sql_template.replace("\n", "\r\n"), query.params, catalog.version
    )
    if metric == "conversion_rate":
        assert "INNER JOIN sess_agg" in query.sql_template
        assert "FULL OUTER JOIN" not in query.sql_template
        assert set(query.referenced_tables) == {
            "fact_transactions",
            "fact_sessions",
            "dim_merchants",
        }
    if intent == "period_compare":
        assert query.estimated_max_rows == 4
        assert [p.value for p in query.params[-2:]] == [2, 4]


@pytest.mark.parametrize("op", ["eq", "in", "not_in"])
def test_filter_bind_order(warehouse: SemanticCatalog, op: str) -> None:
    catalog = warehouse
    query = compile_query(
        plan(AnalysisIntent.TREND, MetricId.GROSS_VOLUME, op), catalog
    )
    check_query(query, catalog)
    start = date(2026, 4, 1)
    values = [p.value for p in query.params]
    assert values == [
        start,
        start,
        date(2026, 7, 1),
        "smb",
        *(["enterprise"] if op != "eq" else []),
        20,
        200,
    ]
    assert {"eq": "= ?", "in": "IN (?, ?)", "not_in": "NOT IN (?, ?)"}[
        op
    ] in query.sql_template


def test_period_compare_sql_snapshot(catalog: SemanticCatalog) -> None:
    query = compile_query(
        plan(AnalysisIntent.PERIOD_COMPARE, MetricId.CONVERSION_RATE), catalog
    )
    assert query.sql_template + "\n" == (
        Path(__file__).parent / "snapshots/period_compare.sql"
    ).read_text(encoding="utf-8")


BUCKETS = {
    SqlDialect.TRINO: {
        "month": "DATE_TRUNC('month', {0})",
        "week": "DATE_TRUNC('week', {0})",
    },
    SqlDialect.HIVE: {
        "month": "CAST(TRUNC({0}, 'MM') AS DATE)",
        "week": ("CAST(DATE_SUB({0}, PMOD(DATEDIFF({0}, '1970-01-05'), 7)) AS DATE)"),
    },
    SqlDialect.DATABRICKS: {
        "month": "DATE_TRUNC('month', {0})",
        "week": "DATE_TRUNC('week', {0})",
    },
}


@pytest.mark.parametrize("unit", ["month", "week"])
def test_date_buckets_use_the_dialect_template(
    warehouse: SemanticCatalog, unit: str
) -> None:
    trend = AnalysisPlan.model_validate(
        {
            **plan(AnalysisIntent.TREND, MetricId.CONVERSION_RATE).model_dump(),
            "dimensions": [unit, "channel"],
        }
    )
    query = compile_query(trend, warehouse)
    check_query(query, warehouse)
    for column in ("f.txn_date", "s.session_date"):
        assert BUCKETS[warehouse.dialect][unit].format(column) in query.sql_template


@pytest.mark.parametrize(
    "metric", [MetricId.TRANSACTIONS, MetricId.CONVERSION_RATE, MetricId.UNIQUE_USERS]
)
def test_top_keys_cover_full_grain(
    metric: MetricId, warehouse: SemanticCatalog
) -> None:
    catalog = warehouse
    compare = AnalysisPlan.model_validate(
        {
            **plan(AnalysisIntent.PERIOD_COMPARE, metric).model_dump(),
            "dimensions": ["channel", "region"],
        }
    )
    query = compile_query(compare, catalog)
    check_query(query, catalog)
    assert "ON m.channel = k.channel AND m.region = k.region" in query.sql_template
