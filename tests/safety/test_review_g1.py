"""Gate v2 G1 cross-family review repros, pinned verbatim, plus their siblings.

Each repro passed the static gate before its fix. The compiled twin of a raw
repro binds the same literals as positional parameters.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import CompiledQuery, SqlParameter
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_l2 import analyze_grains
from analytics_plan_agent.sql.gate_models import RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query, check_query_static

DB = Path("data/generated/ci_small.duckdb")

type Build = Callable[[str], CompiledQuery]


@pytest.fixture(scope="module")
def db(request: pytest.FixtureRequest) -> Iterator[duckdb.DuckDBPyConnection]:
    path = DB if DB.exists() else request.getfixturevalue("small_db")
    con = duckdb.connect(str(path), read_only=True)
    yield con
    con.close()


def _query(
    sql: str, params: list[SqlParameter], origin: Literal["compiled", "raw_sql"]
) -> CompiledQuery:
    return CompiledQuery(
        origin=origin,
        sql_template=sql,
        params=params,
        referenced_tables=[],
        output_columns=[],
        estimated_max_rows=0,
        semantic_version="1",
        query_fingerprint="",
    )


_BINDABLE = re.compile(r"DATE '(\d{4}-\d\d-\d\d)'|(?<=>= )(\d+)|(?<=LIMIT )(\d+)")


def compiled(sql: str) -> CompiledQuery:
    """Bind every date bound, HAVING threshold and LIMIT as a parameter."""
    params: list[SqlParameter] = []

    def bind(match: re.Match[str]) -> str:
        day, threshold, cap = match.groups()
        if day:
            value = date.fromisoformat(day)
            params.append(SqlParameter(kind="date", source="period", value=value))
        elif threshold:
            params.append(
                SqlParameter(kind="integer", source="policy", value=int(threshold))
            )
        else:
            params.append(SqlParameter(kind="integer", source="limit", value=int(cap)))
        return "?"

    return _query(_BINDABLE.sub(bind, sql), params, "compiled")


def raw(sql: str) -> CompiledQuery:
    return _query(sql, [], "raw_sql")


BUILDS = pytest.mark.parametrize("build", [raw, compiled], ids=["raw_sql", "compiled"])


def rejection(query: CompiledQuery, catalog: SemanticCatalog) -> tuple[str, str]:
    with pytest.raises(AnalysisError) as err:
        check_query_static(query, catalog)
    assert err.value.code == "SQL_SAFETY_REJECTED"
    assert err.value.rejection is not None
    return err.value.rejection.reason_code, err.value.rejection.layer


# MAJOR 1, verbatim: a column named "month" holding 'week' as DATE_TRUNC unit.
MAJOR_1 = """WITH a AS (
  SELECT 'week' AS month, f.txn_date AS dt, COUNT(1) AS n
  FROM fact_transactions AS f
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20
), b AS (
  SELECT DATE_TRUNC(a.month, a.dt) AS m, COUNT(1) AS cnt FROM a GROUP BY 1
), c AS (
  SELECT DATE_TRUNC('month', s.session_date) AS m, COUNT(1) AS scnt
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 1 HAVING COUNT(DISTINCT s.user_id) >= 20
)
SELECT b.m, b.cnt, c.scnt FROM b INNER JOIN c ON b.m = c.m LIMIT 10"""

# SQLGlot turns an unqualified identifier unit into the Var it builds for a
# string, so only the token stream shows that DuckDB reads a column here.
MAJOR_1_SIBLINGS = {
    "bare-identifier": MAJOR_1.replace("DATE_TRUNC(a.month,", "DATE_TRUNC(month,"),
    "quoted-identifier": MAJOR_1.replace("DATE_TRUNC(a.month,", 'DATE_TRUNC("month",'),
    "case-unit": MAJOR_1.replace(
        "DATE_TRUNC(a.month,",
        "DATE_TRUNC(CASE WHEN a.n > 1 THEN 'day' ELSE 'month' END,",
    ),
    "datetrunc-alias": MAJOR_1.replace("DATE_TRUNC(a.month,", "DATETRUNC(month,"),
    "bare-in-metric": MAJOR_1.replace(
        "COUNT(1) AS cnt FROM a", "MAX(DATE_TRUNC(month, a.dt)) AS cnt FROM a"
    ).replace("DATE_TRUNC(a.month, a.dt) AS m", "DATE_TRUNC('month', a.dt) AS m"),
    # SQLGlot reads TIMESTAMP_TRUNC unit-second, so its leading string must not
    # offset an identifier unit elsewhere in a count of literal units.
    "unit-second-offset": MAJOR_1.replace(
        "DATE_TRUNC(a.month, a.dt) AS m, COUNT(1) AS cnt",
        "DATE_TRUNC(month, a.dt) AS m, COUNT(1) AS cnt, "
        "MAX(TIMESTAMP_TRUNC('2026-04-01', CASE WHEN a.n > 0 THEN 'day' END)) AS z",
    ),
    "unit-second-in-where": MAJOR_1.replace(
        "DATE_TRUNC(a.month, a.dt) AS m, COUNT(1) AS cnt FROM a",
        "DATE_TRUNC(month, a.dt) AS m, COUNT(1) AS cnt FROM a WHERE "
        "TIMESTAMP_TRUNC('2026-04-01', CASE WHEN a.n > 0 THEN 'day' END) IS NULL",
    ),
    "timestamp-trunc": MAJOR_1.replace(
        "DATE_TRUNC(a.month, a.dt)", "TIMESTAMP_TRUNC(a.dt, month)"
    ),
}


@BUILDS
def test_major1_column_unit_is_unclassifiable(
    catalog: SemanticCatalog, build: Build
) -> None:
    # Every truncation unit must be a string literal, so L1 already refuses it.
    assert rejection(build(MAJOR_1), catalog) == ("NON_SELECT_STATEMENT", "L1")


@BUILDS
@pytest.mark.parametrize("variant", MAJOR_1_SIBLINGS)
def test_major1_identifier_units_are_rejected(
    catalog: SemanticCatalog, build: Build, variant: str
) -> None:
    code, _ = rejection(build(MAJOR_1_SIBLINGS[variant]), catalog)
    assert code in {"NON_SELECT_STATEMENT", "UNCLASSIFIABLE_GRAIN"}


def test_major1_identifier_unit_is_a_column_in_duckdb() -> None:
    # Why the token check exists: DuckDB truncates by the column's value.
    row = (
        duckdb.connect()
        .execute(
            "SELECT DATE_TRUNC(month, d) FROM "
            "(SELECT 'week' AS month, DATE '2026-04-08' AS d)"
        )
        .fetchone()
    )
    assert row is not None and row[0].day == 6


@BUILDS
def test_major1_literal_units_still_join(
    catalog: SemanticCatalog, build: Build
) -> None:
    fixed = (
        MAJOR_1.replace("DATE_TRUNC(a.month,", "DATE_TRUNC('month',")
        .replace("SELECT 'week' AS month,", "SELECT")
        .replace("GROUP BY 2 HAVING", "GROUP BY 1 HAVING")
    )
    report = check_query_static(build(fixed), catalog)
    assert [j.classification for j in report.cte_joins] == ["equal_grain"]


def test_raw_draft_builder_rejects_major1(catalog: SemanticCatalog) -> None:
    with pytest.raises(AnalysisError, match="SQL_SAFETY_REJECTED"):
        build_raw_query(RawSqlDraft(sql=MAJOR_1), catalog)


# MAJOR 2, verbatim: x and X are one alias to DuckDB but two to SQLGlot.
MAJOR_2 = """WITH a AS (
  SELECT f.channel AS ch, f.region AS rg, COUNT(1) AS n
  FROM fact_transactions AS f
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  GROUP BY 1, 2 HAVING COUNT(DISTINCT f.user_id) >= 20
), b AS (
  SELECT s.channel AS ch, s.region AS rg, COUNT(1) AS m
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 1, 2 HAVING COUNT(DISTINCT s.user_id) >= 20
)
SELECT x.ch, x.rg, x.n, X.m FROM a AS x INNER JOIN b AS X ON x.ch = X.ch LIMIT 10"""

MAJOR_2_SIBLINGS = {
    # Physical join with case-colliding aliases on the allowlisted keys.
    "physical": (
        "SELECT d.merchant_category, COUNT(1) AS n FROM fact_transactions AS d "
        "LEFT JOIN dim_merchants AS D ON d.merchant_id = D.merchant_id "
        "WHERE d.txn_date >= DATE '2026-04-01' AND d.txn_date < DATE '2026-07-01' "
        "GROUP BY 1 HAVING COUNT(DISTINCT d.user_id) >= 20 LIMIT 10"
    ),
    # A CTE alias colliding with the other CTE's name.
    "alias-vs-name": MAJOR_2.replace(
        "FROM a AS x INNER JOIN b AS X", "FROM a AS B INNER JOIN b"
    )
    .replace("x.", "B.")
    .replace("X.", "b."),
    "quoted": MAJOR_2.replace("b AS X", 'b AS "X"'),
}


@BUILDS
def test_major2_case_colliding_join_aliases_rejected(
    catalog: SemanticCatalog, build: Build
) -> None:
    assert rejection(build(MAJOR_2), catalog) == ("UNSAFE_JOIN", "L1")


@BUILDS
@pytest.mark.parametrize("variant", MAJOR_2_SIBLINGS)
def test_major2_alias_collision_siblings_rejected(
    catalog: SemanticCatalog, build: Build, variant: str
) -> None:
    code, _ = rejection(build(MAJOR_2_SIBLINGS[variant]), catalog)
    assert code in {"UNSAFE_JOIN", "UNAPPROVED_COLUMN"}


def test_major2_l2_fails_closed_on_duplicate_alias(catalog: SemanticCatalog) -> None:
    tree = sqlglot.parse_one(MAJOR_2, read="trino", into=exp.Select)
    with pytest.raises(AnalysisError) as err:
        analyze_grains(tree, catalog, [])
    assert err.value.rejection is not None
    assert (err.value.rejection.reason_code, err.value.rejection.layer) == (
        "UNSAFE_JOIN",
        "L2",
    )
    assert err.value.rejection.sub_reason == "DUPLICATE_SOURCE_ALIAS"


FORWARD_JOIN = """WITH a AS (
  SELECT b.ch AS ch, COUNT(1) AS n FROM b INNER JOIN c ON b.ch = c.ch GROUP BY 1
), b AS (
  SELECT f.channel AS ch, COUNT(1) AS n
  FROM fact_transactions AS f
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20
), c AS (
  SELECT s.channel AS ch, COUNT(1) AS m
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 1 HAVING COUNT(DISTINCT s.user_id) >= 20
)
SELECT a.ch, a.n FROM a LIMIT 10"""


def test_l2_fails_closed_on_any_unplanned_cte_join(catalog: SemanticCatalog) -> None:
    # L1 rejects the forward references first; L2 must not skip the join alone.
    assert rejection(raw(FORWARD_JOIN), catalog)[1] == "L1"
    tree = sqlglot.parse_one(FORWARD_JOIN, read="trino", into=exp.Select)
    with pytest.raises(AnalysisError) as err:
        analyze_grains(tree, catalog, [])
    assert err.value.rejection is not None
    assert (err.value.rejection.reason_code, err.value.rejection.layer) == (
        "UNCLASSIFIABLE_GRAIN",
        "L4",
    )


def test_distinct_case_insensitive_aliases_still_plan(catalog: SemanticCatalog) -> None:
    fixed = MAJOR_2.replace("b AS X", "b AS Y").replace("X.", "Y.")
    fixed = fixed.replace("ON x.ch = Y.ch", "ON x.ch = Y.ch AND x.rg = Y.rg")
    report = check_query_static(raw(fixed), catalog)
    assert [j.classification for j in report.cte_joins] == ["equal_grain"]


# MINOR 2: the review quotes the predicate; it is embedded verbatim.
MINOR_2_PREDICATE = (
    "WHERE f.txn_date BETWEEN SYMMETRIC DATE '2026-04-01' AND DATE '2026-05-01'"
)
MINOR_2 = (
    "SELECT f.channel AS channel, COUNT(1) AS n FROM fact_transactions AS f "
    f"{MINOR_2_PREDICATE} GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"
)


def test_minor2_between_symmetric_rejected_in_l1(catalog: SemanticCatalog) -> None:
    assert rejection(raw(MINOR_2), catalog) == ("NON_SELECT_STATEMENT", "L1")


def test_minor2_plain_between_still_accepted(catalog: SemanticCatalog) -> None:
    report = check_query_static(raw(MINOR_2.replace(" SYMMETRIC", "")), catalog)
    assert report.output_columns == ["channel", "n"]


@pytest.mark.parametrize("fn", ["MIN", "MAX"])
def test_list_returning_min_max_rejected_in_l1(
    catalog: SemanticCatalog, fn: str
) -> None:
    # MIN/MAX(x, n) return the top n values as a LIST, not the scalar L2 types.
    sql = MINOR_2.replace(" SYMMETRIC", "").replace(
        "COUNT(1) AS n", f"{fn}(f.amount_usd, 2) AS n"
    )
    assert rejection(raw(sql), catalog) == ("NON_SELECT_STATEMENT", "L1")
    plain = sql.replace(f"{fn}(f.amount_usd, 2)", f"{fn}(f.amount_usd)")
    assert check_query_static(raw(plain), catalog).output_columns == ["channel", "n"]


PINNED = {
    "major-1": MAJOR_1,
    **MAJOR_1_SIBLINGS,
    "major-2": MAJOR_2,
    **MAJOR_2_SIBLINGS,
    "forward-join": FORWARD_JOIN,
    "minor-2": MINOR_2,
}


@pytest.mark.parametrize("dialect", list(SqlDialect))
@pytest.mark.parametrize("sql", PINNED.values(), ids=list(PINNED))
def test_every_repro_is_refused_by_l1_in_every_dialect(
    catalog: SemanticCatalog, sql: str, dialect: SqlDialect
) -> None:
    target = replace(catalog, raw={**catalog.raw, "dialect": dialect.value})
    query = raw(sql).model_copy(update={"dialect": dialect})
    code, layer = rejection(query, target)
    assert layer == "L1"
    named = re.search(r"DATE_?TRUNC", sql) and '"' not in sql
    if dialect is SqlDialect.HIVE and named:
        assert code == "FORBIDDEN_FUNCTION"
