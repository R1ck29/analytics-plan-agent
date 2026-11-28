"""Gate v2 G1 cross-family review repros, pinned verbatim, plus their siblings.

Each repro passed the static gate before its fix. The compiled twin of a raw
repro binds the same literals as positional parameters.
"""

import re
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb
import pytest

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import CompiledQuery, SqlParameter
from analytics_plan_agent.semantic.catalog import SemanticCatalog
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
}


@BUILDS
def test_major1_column_unit_is_unclassifiable(
    catalog: SemanticCatalog, build: Build
) -> None:
    assert rejection(build(MAJOR_1), catalog) == ("UNCLASSIFIABLE_GRAIN", "L4")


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
