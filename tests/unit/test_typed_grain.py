"""Pure AST contract tests for the typed CTE classifier. No database is opened."""

from datetime import date

import pytest
from sqlglot import exp, parse_one

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import SqlParameter
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.gate_l2 import analyze_grains
from analytics_plan_agent.sql.gate_models import CteJoinPlan, TypedGrain


def classify(
    catalog: SemanticCatalog, sql: str, params: list[SqlParameter] | None = None
) -> tuple[dict[str, TypedGrain], list[CteJoinPlan]]:
    tree = parse_one(sql, read="duckdb")
    assert isinstance(tree, exp.Select)
    return analyze_grains(tree, catalog, params or [])


def counts(
    key: str,
    *,
    group: str = "1",
    table: str = "fact_sessions",
    metric: str = "COUNT(1)",
) -> str:
    return f"SELECT {key} AS k, {metric} AS n FROM {table} f GROUP BY {group}"


def paired(left: str, right: str | None = None, join: str = "INNER") -> str:
    return (
        f"WITH a AS ({left}), b AS ({right or left}) SELECT a.k, b.n FROM a "
        f"{join} JOIN b ON (b.k = a.k)"
    )


@pytest.mark.parametrize(
    ("key", "canonical", "raw", "group"),
    [
        ("f.region", "col:region", "VARCHAR", "region"),
        ("COALESCE(f.channel, 'UNKNOWN')", "coalesce:channel", "VARCHAR", "k"),
        ("COALESCE(f.converted, false)", "coalesce:converted", "BOOLEAN", "1"),
        (
            "DATE_TRUNC('day', f.session_date)",
            "date_trunc:day",
            "TIMESTAMP",
            "DATE_TRUNC('day', f.session_date)",
        ),
        (
            "CAST(DATE_TRUNC('month', f.session_date) AS DATE)",
            "date_trunc:month:date",
            "DATE",
            "1",
        ),
        (
            "GREATEST(DATE_TRUNC('year', f.session_date), DATE '2025-01-01')",
            "date_trunc:year",
            "TIMESTAMP",
            "1",
        ),
        (
            "GREATEST(DATE_TRUNC('week', f.session_date), CAST($1 AS DATE))",
            "date_trunc:week",
            "TIMESTAMP",
            "1",
        ),
    ],
)
def test_key_binding(
    catalog: SemanticCatalog, key: str, canonical: str, raw: str, group: str
) -> None:
    params = [SqlParameter(kind="date", source="period", value=date(2025, 1, 1))]
    grains, joins = classify(catalog, paired(counts(key, group=group)), params)
    assert grains["a"].key_signature() == {(canonical, raw)}
    assert joins[0].classification == "equal_grain"
    assert joins[0].on_pairs == [("k", "k")]


@pytest.mark.parametrize(
    ("metric", "raw"),
    [
        ("MAX(f.amount_usd)", "DECIMAL(12,2)"),
        ("MIN(f.txn_date)", "DATE"),
        ("COALESCE(SUM(f.amount_usd), 0)", "DECIMAL(38,2)"),
        ("SUM(CAST(f.amount_usd AS DOUBLE))", "DOUBLE"),
        ("SUM(CAST(f.amount_usd AS INTEGER))", "HUGEINT"),
        ("AVG(f.amount_usd)", "DOUBLE"),
        ("SUM(f.amount_usd) / COUNT(1)", "DOUBLE"),
    ],
)
def test_metric_binding(catalog: SemanticCatalog, metric: str, raw: str) -> None:
    grains, _ = classify(
        catalog, paired(counts("f.channel", table="fact_transactions", metric=metric))
    )
    assert grains["a"].output_types["n"].raw == raw


def test_renamed_grain_and_filtered_discriminator(catalog: SemanticCatalog) -> None:
    left = (
        counts("f.region")
        .replace("SELECT ", "SELECT 'current' AS label, ")
        .replace("GROUP BY 1", "GROUP BY 2")
    )
    sql = (
        f"WITH a AS ({left} UNION ALL {left.replace('current', 'reference')}), "
        "b AS (SELECT label, k AS region_key, n FROM a), "
        "c AS (SELECT region_key AS area FROM b WHERE label = 'current' LIMIT 3) "
        "SELECT b.n FROM b INNER JOIN c ON b.region_key = c.area"
    )
    grains, joins = classify(catalog, sql)
    assert grains["c"].filtered_discriminator == ("label", "current")
    assert {k.output_name for k in grains["c"].keys} == {"area"}
    assert joins[0].classification == "right_unique"
    assert joins[0].on_pairs == [("region_key", "area")]


def test_coarser_right_key(catalog: SemanticCatalog) -> None:
    grains, joins = classify(
        catalog,
        paired(
            "SELECT f.region AS k, f.channel, COUNT(1) AS n FROM fact_sessions f GROUP BY 1, 2",
            counts("f.region"),
            join="LEFT",
        ),
    )
    assert len(grains["a"].keys) == 2
    assert joins[0].classification == "right_unique"
    assert joins[0].join_type == "LEFT"


@pytest.mark.parametrize(
    ("key", "other", "reason", "detail"),
    [
        ("f.region", "f.session_date", "JOIN_KEY_TYPE_MISMATCH", ""),
        (
            "DATE_TRUNC('week', f.session_date)",
            "DATE_TRUNC('day', f.session_date)",
            "UNSAFE_JOIN",
            "GRAIN_UNIT_MISMATCH",
        ),
        ("UPPER(f.region)", "f.region", "UNCLASSIFIABLE_GRAIN", ""),
        ("COALESCE(f.channel, 0)", "f.region", "UNCLASSIFIABLE_GRAIN", ""),
        (
            "GREATEST(DATE_TRUNC('week', f.session_date), DATE 'bad')",
            "f.region",
            "UNCLASSIFIABLE_GRAIN",
            "",
        ),
    ],
)
def test_precise_diagnostics(
    catalog: SemanticCatalog, key: str, other: str, reason: str, detail: str
) -> None:
    with pytest.raises(AnalysisError) as error:
        classify(catalog, paired(counts(key), counts(other)))
    exc = error.value
    assert exc.rejection is not None and exc.details == reason
    assert exc.rejection.sub_reason == detail
    assert exc.rejection.column_or_key
    assert exc.rejection.layer == ("L4" if reason == "UNCLASSIFIABLE_GRAIN" else "L2")


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        ("MAX(f.session_date)", "UNION_TYPE_MISMATCH"),
        ("SUM(CASE WHEN f.converted THEN 1 ELSE 0 END)", "UNCLASSIFIABLE_GRAIN"),
    ],
)
def test_union_compares_every_metric(
    catalog: SemanticCatalog, second: str, expected: str
) -> None:
    query = counts("f.channel").replace(" AS k,", " AS k, 'current' AS label,")
    more = query.replace("current", "prior").replace("COUNT(1)", second)
    sql = f"WITH a AS ({query} UNION ALL {more}) SELECT l.k FROM a l INNER JOIN a r ON l.k = r.k AND l.label = r.label"
    with pytest.raises(AnalysisError) as error:
        classify(catalog, sql)
    assert error.value.details == expected


def test_unjoined_scope_has_no_grain_obligation(catalog: SemanticCatalog) -> None:
    grains, joins = classify(catalog, counts("LOWER(f.region)"))
    assert not grains and not joins


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (
            "GREATEST(DATE_TRUNC('month', f.session_date), f.session_date)",
            "UNCLASSIFIABLE_GRAIN",
        ),
        (
            "GREATEST(DATE_TRUNC('month', f.session_date), CAST(f.session_date AS DATE))",
            "UNCLASSIFIABLE_GRAIN",
        ),
        ("COALESCE(f.channel, f.region)", "UNCLASSIFIABLE_GRAIN"),
        ("COALESCE(f.region, 2.5)", "UNCLASSIFIABLE_GRAIN"),
    ],
)
def test_unknown_key_errors_identify_projection(
    catalog: SemanticCatalog, key: str, expected: str
) -> None:
    with pytest.raises(AnalysisError) as error:
        classify(catalog, paired(counts(key)))
    assert error.value.details == expected
    rejection = error.value.rejection
    assert rejection is not None and (
        rejection.scope_name,
        rejection.column_or_key,
    ) == ("a", "k")


def test_grouped_upstream_grain_is_typed(catalog: SemanticCatalog) -> None:
    sql = (
        f"WITH a AS ({counts('f.channel')}), "
        "b AS (SELECT a.k AS category, COUNT(1) AS n FROM a GROUP BY a.k) "
        "SELECT b.n FROM b INNER JOIN a ON b.category = a.k"
    )
    grains, _ = classify(catalog, sql)
    assert grains["b"].key_signature() == {("col:channel", "VARCHAR")}


@pytest.mark.parametrize(
    ("group", "detail"),
    [
        ("missing", "AMBIGUOUS_GROUP_KEY"),
        ("0", "INVALID_GROUP_POSITION"),
    ],
)
def test_invalid_group_binding(
    catalog: SemanticCatalog, group: str, detail: str
) -> None:
    with pytest.raises(AnalysisError) as error:
        classify(catalog, paired(counts("f.channel", group=group)))
    assert error.value.rejection and error.value.rejection.sub_reason == detail


def test_union_requires_matching_granularity(catalog: SemanticCatalog) -> None:
    left = counts("DATE_TRUNC('week', f.session_date)").replace(
        " AS k,", " AS k, 'current' AS label,"
    )
    right = left.replace("current", "prior").replace("'week'", "'month'")
    sql = (
        f"WITH a AS ({left} UNION ALL {right}) SELECT l.k FROM a l "
        "INNER JOIN a r ON l.k = r.k AND l.label = r.label"
    )
    with pytest.raises(AnalysisError) as error:
        classify(catalog, sql)
    assert (
        error.value.rejection
        and error.value.rejection.sub_reason == "UNION_GRAIN_MISMATCH"
    )


def test_numeric_coalesce_type_range(catalog: SemanticCatalog) -> None:
    from dataclasses import replace

    table_name = "fact_sessions"
    config = catalog.raw["tables"][table_name]
    tables = {
        **catalog.raw["tables"],
        table_name: {
            **config,
            "column_types": {**config["column_types"], "sample_rank": "INTEGER"},
        },
    }
    typed_catalog = replace(catalog, raw={**catalog.raw, "tables": tables})
    grains, _ = classify(typed_catalog, paired(counts("COALESCE(f.sample_rank, 0)")))
    assert grains["a"].key_signature() == {("coalesce:sample_rank", "INTEGER")}
