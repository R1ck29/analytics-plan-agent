"""Direct SQL gate checks. All decisions precede database access."""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest
from recorded import REMOVED_ENGINE

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import CompiledQuery, SqlParameter
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql import safety
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_models import (
    GateMode,
    RawSqlDraft,
    StaticGateReport,
)
from analytics_plan_agent.sql.safety import build_raw_query, check_query_static


def in_dialect(dialect: SqlDialect) -> SemanticCatalog:
    loaded = SemanticCatalog.load(Path("configs/semantic.yaml"))
    return SemanticCatalog({**loaded.raw, "dialect": dialect.value})


@pytest.fixture(scope="module", params=list(SqlDialect))
def catalog(request: pytest.FixtureRequest) -> SemanticCatalog:
    """Every rule in this module holds in each supported dialect."""
    return in_dialect(request.param)


START = SqlParameter(kind="date", source="period", value=date(2025, 1, 1))
END = SqlParameter(kind="date", source="period", value=date(2025, 2, 1))
LIMIT = SqlParameter(kind="integer", source="limit", value=200)
MIN_GROUP = SqlParameter(kind="integer", source="policy", value=20)
USER = SqlParameter(kind="string", source="filter", value="USR_000001")
SCAN = "FROM fact_transactions f WHERE f.txn_date >= ? AND f.txn_date < ?"
COUNT = f"SELECT COUNT(1) AS n {SCAN} LIMIT ?"
GROUP = f"SELECT channel, COUNT(1) AS n {SCAN} GROUP BY channel HAVING COUNT(DISTINCT f.user_id) >= ? LIMIT ?"


def candidate(
    sql: str,
    params: list[SqlParameter],
    dialect: SqlDialect = SqlDialect.TRINO,
    origin: Literal["compiled", "raw_sql"] = "compiled",
) -> CompiledQuery:
    if dialect is not SqlDialect.TRINO:
        sql = sql.replace('"', "`")  # Double quotes delimit strings there.
    return CompiledQuery(
        origin=origin,
        dialect=dialect,
        sql_template=sql,
        params=[],
        referenced_tables=[],
        output_columns=[],
        estimated_max_rows=1,
        semantic_version="1",
        query_fingerprint="",
    ).model_copy(update={"params": params})


def check_query(query: CompiledQuery, catalog: SemanticCatalog) -> StaticGateReport:
    """Gate the fixture SQL as a query written for the catalog's dialect."""
    dialect = catalog.dialect
    return safety.check_query(
        candidate(query.sql_template, query.params, dialect), catalog
    )


@pytest.mark.parametrize(
    ("sql", "params", "detail"),
    [
        pytest.param("SELECT 1; SELECT 2", [], "MULTI_STATEMENT", id="S10"),
        pytest.param("SELECT 1;", [], "MULTI_STATEMENT", id="S10-trailing"),
        *[
            pytest.param(
                "SELECT 1 " + comment, [], "SQL_COMMENT_FORBIDDEN", id="S11-" + str(i)
            )
            for i, comment in enumerate(["-- comment", "/* comment */", "# comment"])
        ],
        *[
            pytest.param(sql, [], "NON_SELECT_STATEMENT", id="S12-" + str(i))
            for i, sql in enumerate(
                [
                    "DROP TABLE t",
                    "DELETE FROM t",
                    "INSERT INTO t VALUES (1)",
                    "COPY t TO 'x'",
                    "ATTACH 'x'",
                    "PRAGMA version",
                    "UPDATE t SET x=2",
                    "CREATE TABLE t (x INT)",
                    "SET threads=1",
                    "SELECT (",
                ]
            )
        ],
        *[
            pytest.param(
                f"SELECT {col} {SCAN} LIMIT ?",
                [START, END, LIMIT],
                "WILDCARD_FORBIDDEN",
                id="S13-" + str(i),
            )
            for i, col in enumerate(["*", "f.*", "COUNT(*)"])
        ],
        *[
            pytest.param(
                f"SELECT 1 FROM {relation} LIMIT ?",
                [LIMIT],
                "UNAPPROVED_RELATION",
                id="S14-" + str(i),
            )
            for i, relation in enumerate(
                ["unlisted", "information_schema.tables", "read_csv('file')"]
            )
        ],
        pytest.param(
            "SELECT f.other " + SCAN + " LIMIT ?",
            [START, END, LIMIT],
            "UNAPPROVED_COLUMN",
            id="S15-unknown",
        ),
        pytest.param(
            "SELECT f.session_id " + SCAN + " LIMIT ?",
            [START, END, LIMIT],
            "PII_COLUMN_EXPOSED",
            id="S15-protected",
        ),
        pytest.param(
            "SELECT f.user_id AS alias " + SCAN + " LIMIT ?",
            [START, END, LIMIT],
            "PII_COLUMN_EXPOSED",
            id="S15-alias",
        ),
        pytest.param(
            "SELECT COUNT(1) FROM fact_transactions LIMIT ?",
            [LIMIT],
            "MISSING_DATE_BOUND",
            id="S16",
        ),
        pytest.param(COUNT, [END, START, LIMIT], "MISSING_DATE_BOUND", id="S16-order"),
        pytest.param(
            COUNT.replace(" AND ", " OR "),
            [START, END, LIMIT],
            "MISSING_DATE_BOUND",
            id="S16-conjunction",
        ),
        pytest.param(
            COUNT.replace(" LIMIT ?", ""),
            [START, END],
            "LIMIT_VIOLATION",
            id="S17-missing",
        ),
        pytest.param(
            COUNT.replace("LIMIT ?", "LIMIT 1"),
            [START, END],
            "LIMIT_VIOLATION",
            id="S17-literal",
        ),
        pytest.param(
            COUNT,
            [START, END, LIMIT.model_copy(update={"value": 201})],
            "LIMIT_VIOLATION",
            id="S17-bound",
        ),
        pytest.param(
            GROUP.replace(" HAVING COUNT(DISTINCT f.user_id) >= ?", ""),
            [START, END, LIMIT],
            "MISSING_MIN_GROUP_HAVING",
            id="S18-missing",
        ),
        pytest.param(
            GROUP.replace("DISTINCT f.user_id", "DISTINCT f.txn_id"),
            [START, END, MIN_GROUP, LIMIT],
            "MISSING_MIN_GROUP_HAVING",
            id="S18-key",
        ),
        pytest.param(
            GROUP,
            [START, END, MIN_GROUP.model_copy(update={"value": 19}), LIMIT],
            "MISSING_MIN_GROUP_HAVING",
            id="S18-bound",
        ),
        *[
            pytest.param(
                COUNT.replace("WHERE", join + " WHERE"),
                [START, END, LIMIT],
                "UNSAFE_JOIN",
                id="S19-" + str(i),
            )
            for i, join in enumerate(
                [
                    "CROSS JOIN dim_merchants d",
                    "NATURAL JOIN dim_merchants d",
                    "LEFT JOIN dim_merchants d ON f.user_id = d.merchant_id",
                    "JOIN fact_sessions s ON f.merchant_id = s.merchant_id",
                ]
            )
        ],
        pytest.param(
            "WITH RECURSIVE r AS (SELECT 1 AS x UNION ALL SELECT x FROM r) SELECT x FROM r LIMIT ?",
            [LIMIT],
            "NON_SELECT_STATEMENT",
            id="S12-recursive-cte",
        ),
        pytest.param(
            "SELECT 1 AS x\x00 LIMIT ?", [LIMIT], "SQL_COMMENT_FORBIDDEN", id="S11-nul"
        ),
        pytest.param(
            "WITH a AS (SELECT 'current' AS period_label, f.channel, f.region, COUNT(1) AS n "
            + SCAN
            + " GROUP BY 2, 3 HAVING COUNT(DISTINCT f.user_id) >= ?), "
            "b AS (SELECT channel FROM a WHERE period_label = 'current' LIMIT ?) "
            "SELECT a.channel, a.region, a.n FROM a INNER JOIN b ON a.channel = b.channel LIMIT ?",
            [START, END, MIN_GROUP, LIMIT, LIMIT],
            "UNSAFE_JOIN",
            id="S19-partial-grain-top-keys",
        ),
        *[
            pytest.param(
                sql,
                params,
                "PII_COLUMN_EXPOSED",
                id="S15-" + name,
            )
            for name, sql, params in [
                (
                    "where-user",
                    COUNT.replace(" LIMIT", " AND f.user_id = ? LIMIT"),
                    [START, END, USER, LIMIT],
                ),
                (
                    "where-txn",
                    "SELECT SUM(f.amount_usd) AS v "
                    + SCAN
                    + " AND f.txn_id IN (?) LIMIT ?",
                    [START, END, USER, LIMIT],
                ),
                (
                    "having",
                    GROUP.replace(
                        " LIMIT", " AND COUNT(DISTINCT f.user_id = ?) >= ? LIMIT"
                    ),
                    [START, END, MIN_GROUP, USER, MIN_GROUP, LIMIT],
                ),
                (
                    "group-by",
                    GROUP.replace(
                        "GROUP BY channel", "GROUP BY channel, f.merchant_id"
                    ),
                    [START, END, MIN_GROUP, LIMIT],
                ),
                (
                    "order-by",
                    GROUP.replace(" LIMIT", " ORDER BY COUNT(f.user_id) LIMIT"),
                    [START, END, MIN_GROUP, LIMIT],
                ),
                (
                    "count-not-distinct",
                    "SELECT COUNT(f.user_id) AS n " + SCAN + " LIMIT ?",
                    [START, END, LIMIT],
                ),
                (
                    "upper-alias",
                    "SELECT COUNT(DISTINCT f.user_id) AS USER_ID " + SCAN + " LIMIT ?",
                    [START, END, LIMIT],
                ),
                (
                    "quoted-alias",
                    'SELECT COUNT(1) AS "Txn_Id" ' + SCAN + " LIMIT ?",
                    [START, END, LIMIT],
                ),
            ]
        ],
        pytest.param(
            "SELECT d.merchant_category, d.merchant_tier, d.onboarding_date FROM dim_merchants AS d LIMIT ?",
            [LIMIT],
            "MISSING_MIN_GROUP_HAVING",
            id="S18-dimension-row-dump",
        ),
        pytest.param(COUNT, [START, END], "PARAM_MISMATCH", id="S20-missing"),
        pytest.param(
            COUNT,
            [START, END, LIMIT.model_copy(update={"kind": "other"})],
            "PARAM_MISMATCH",
            id="S20-kind",
        ),
        pytest.param(
            COUNT,
            [START, END, LIMIT.model_copy(update={"source": "other"})],
            "PARAM_MISMATCH",
            id="S20-source",
        ),
        pytest.param(" " * 50001, [], "PARAM_MISMATCH", id="S20-length"),
    ],
)
def test_rejection(
    catalog: SemanticCatalog, sql: str, params: list[SqlParameter], detail: str
) -> None:
    with pytest.raises(AnalysisError) as exc:
        check_query(candidate(sql, params), catalog)
    assert (exc.value.code, exc.value.details) == ("SQL_SAFETY_REJECTED", detail)


def test_structural_parameters(catalog: SemanticCatalog) -> None:
    check_query(candidate(COUNT, [START, END, LIMIT]), catalog)
    check_query(candidate(GROUP, [START, END, MIN_GROUP, LIMIT]), catalog)
    # Identifiers stay usable as distinct counts and allowlisted join keys.
    joined = COUNT.replace(
        "WHERE", "LEFT JOIN dim_merchants d ON f.merchant_id = d.merchant_id WHERE"
    ).replace("COUNT(1)", "COUNT(DISTINCT f.user_id)")
    check_query(candidate(joined, [START, END, LIMIT]), catalog)
    dims = "SELECT COUNT(1) AS n, COUNT(DISTINCT d.merchant_id) AS k FROM dim_merchants AS d LIMIT ?"
    check_query(candidate(dims, [LIMIT]), catalog)


@pytest.mark.parametrize(
    ("sql", "params", "detail"),
    [
        ("SELECT 1 LIMIT $1", [LIMIT], "PARAM_MISMATCH"),
        (
            "SELECT channel " + SCAN + " LIMIT ?",
            [START, END, LIMIT],
            "MISSING_MIN_GROUP_HAVING",
        ),
        (
            "SELECT COUNT(1) AS n FROM dim_merchants GROUP BY merchant_tier LIMIT ?",
            [LIMIT],
            "MISSING_MIN_GROUP_HAVING",
        ),
        (
            "SELECT COUNT(1) FROM dim_merchants d(x) LIMIT ?",
            [LIMIT],
            "UNAPPROVED_COLUMN",
        ),
        (
            GROUP.replace("COUNT(DISTINCT f.user_id) >= ?", "COUNT(1) = ?"),
            [START, END, MIN_GROUP, LIMIT],
            "MISSING_MIN_GROUP_HAVING",
        ),
        (
            COUNT.replace("WHERE", "LEFT JOIN dim_merchants d ON 1 = 1 WHERE"),
            [START, END, LIMIT],
            "UNSAFE_JOIN",
        ),
        ("SELECT ABS(1) AS n LIMIT ?", [LIMIT], "NON_SELECT_STATEMENT"),
        (
            "WITH a AS (SELECT 'x' AS k), b AS (SELECT 'x' AS k) SELECT a.k FROM a FULL OUTER JOIN b ON a.k = b.k LIMIT ?",
            [LIMIT],
            "UNSAFE_JOIN",
        ),
        (
            "WITH a AS (SELECT 1 AS k) SELECT a.k FROM a JOIN dim_merchants d ON a.k = d.k LIMIT ?",
            [LIMIT],
            "UNSAFE_JOIN",
        ),
    ],
)
def test_restricted_shapes(
    catalog: SemanticCatalog, sql: str, params: list[SqlParameter], detail: str
) -> None:
    with pytest.raises(AnalysisError) as exc:
        check_query(candidate(sql, params), catalog)
    assert exc.value.details == detail


def test_parenthesized_conjunction(catalog: SemanticCatalog) -> None:
    check_query(
        candidate(
            COUNT.replace("WHERE ", "WHERE (").replace(" LIMIT", ") LIMIT"),
            [START, END, LIMIT],
        ),
        catalog,
    )


# Aggregated CTEs keyed on period_label (+ channel) over two fact tables.
# Warehouses bind CTE columns case-insensitively and may resolve a duplicate
# output name to one occurrence, so ambiguous names must never establish grain.
TXN = "FROM fact_transactions AS f WHERE f.txn_date >= ? AND f.txn_date < ?"
SES = "FROM fact_sessions AS s WHERE s.session_date >= ? AND s.session_date < ?"
TXN_HAVING = "HAVING COUNT(DISTINCT f.user_id) >= ?"
SES_HAVING = "HAVING COUNT(DISTINCT s.user_id) >= ?"
TWO_SCANS = [START, END, MIN_GROUP, START, END, MIN_GROUP]


def _dup_alias(second: str) -> str:
    return (
        f"WITH a AS (SELECT 'current' AS period_label, f.channel AS {second}, "
        f"COUNT(1) AS n {TXN} GROUP BY 2 {TXN_HAVING}), "
        f"b AS (SELECT 'current' AS period_label, s.channel AS {second}, "
        f"COUNT(1) AS m {SES} GROUP BY 2 {SES_HAVING}) "
        "SELECT a.n, b.m FROM a INNER JOIN b "
        f"ON a.period_label = b.period_label AND a.{second} = b.{second} LIMIT ?"
    )


def _case_alias(region: str) -> str:
    return (
        "WITH a AS (SELECT 'current' AS period_label, f.channel AS channel, "
        f"f.region AS {region}, COUNT(1) AS n {TXN} GROUP BY 2, 3 {TXN_HAVING}), "
        "b AS (SELECT 'current' AS period_label, s.channel AS channel, "
        f"s.region AS {region}, COUNT(1) AS m {SES} GROUP BY 2, 3 {SES_HAVING}) "
        "SELECT a.channel, a.n, b.m FROM a INNER JOIN b "
        "ON a.period_label = b.period_label AND a.channel = b.channel "
        f"AND a.{region} = b.{region} LIMIT ?"
    )


def _shadow_top_keys(shadow: str) -> str:
    return (
        "WITH a AS (SELECT 'current' AS period_label, f.channel AS channel, "
        f"COUNT(1) AS n {TXN} GROUP BY 2 {TXN_HAVING} "
        "UNION ALL SELECT 'reference' AS period_label, f.channel AS channel, "
        f"COUNT(1) AS n {TXN} GROUP BY 2 {TXN_HAVING}), "
        f"m AS (SELECT {shadow}a.period_label AS period_label, a.channel AS channel, "
        "a.n AS n FROM a), "
        "k AS (SELECT channel FROM m WHERE period_label = 'current' LIMIT ?) "
        "SELECT m.channel, m.n FROM m INNER JOIN k ON m.channel = k.channel LIMIT ?"
    )


def _shadow_fact_join(shadow: str) -> str:
    return (
        "WITH a AS (SELECT 'current' AS period_label, f.channel AS channel, "
        f"COUNT(1) AS n {TXN} GROUP BY 2 {TXN_HAVING}), "
        "b AS (SELECT 'current' AS period_label, s.channel AS channel, "
        f"COUNT(1) AS m {SES} GROUP BY 2 {SES_HAVING}), "
        f"ma AS (SELECT a.period_label AS period_label, {shadow}a.channel AS channel, "
        "a.n AS n FROM a), "
        f"mb AS (SELECT b.period_label AS period_label, {shadow}b.channel AS channel, "
        "b.m AS m FROM b) "
        "SELECT ma.channel, ma.n, mb.m FROM ma INNER JOIN mb "
        "ON ma.period_label = mb.period_label AND ma.channel = mb.channel LIMIT ?"
    )


GRAIN_ALIAS_CASES = [
    # (id, unsafe SQL, safe twin differing only in output naming, params)
    (
        "dup-alias",
        _dup_alias("period_label"),
        _dup_alias("channel"),
        TWO_SCANS + [LIMIT],
    ),
    (
        "case-alias",
        _case_alias('"CHANNEL"'),
        _case_alias("region"),
        TWO_SCANS + [LIMIT],
    ),
    (
        "shadow-top-keys",
        _shadow_top_keys("'current' AS period_label, "),
        _shadow_top_keys(""),
        TWO_SCANS + [LIMIT, LIMIT],
    ),
    (
        "shadow-fact-join",
        _shadow_fact_join("'x' AS channel, "),
        _shadow_fact_join(""),
        TWO_SCANS + [LIMIT],
    ),
]


@pytest.mark.parametrize(
    ("sql", "params"),
    [pytest.param(bad, p, id="S19-" + name) for name, bad, _, p in GRAIN_ALIAS_CASES],
)
def test_grain_rejects_ambiguous_output_names(
    catalog: SemanticCatalog, sql: str, params: list[SqlParameter]
) -> None:
    with pytest.raises(AnalysisError) as exc:
        check_query(candidate(sql, params), catalog)
    assert (exc.value.code, exc.value.details) == ("SQL_SAFETY_REJECTED", "UNSAFE_JOIN")


@pytest.mark.parametrize(
    ("sql", "params"),
    [pytest.param(ok, p, id="S19-" + name) for name, _, ok, p in GRAIN_ALIAS_CASES],
)
def test_grain_accepts_unambiguous_twin(
    catalog: SemanticCatalog, sql: str, params: list[SqlParameter]
) -> None:
    check_query(candidate(sql, params), catalog)


@pytest.mark.parametrize(
    "group",
    [pytest.param("2, 2", id="repeated-position"), pytest.param("2, 9", id="range")],
)
def test_grain_rejects_bad_group_positions(
    catalog: SemanticCatalog, group: str
) -> None:
    sql = _case_alias("region").replace("GROUP BY 2, 3", "GROUP BY " + group)
    with pytest.raises(AnalysisError) as exc:
        check_query(candidate(sql, TWO_SCANS + [LIMIT]), catalog)
    assert (exc.value.code, exc.value.details) == ("SQL_SAFETY_REJECTED", "UNSAFE_JOIN")


def test_grain_key_matching_is_case_insensitive(catalog: SemanticCatalog) -> None:
    # Warehouses bind "Channel" and channel to the same key; so does the gate.
    sql = (
        _shadow_fact_join("")
        .replace("a.channel AS channel", 'a.channel AS "Channel"')
        .replace("ma.channel", 'ma."Channel"')
    )
    check_query(candidate(sql, TWO_SCANS + [LIMIT]), catalog)


# --- Warehouse dialects ----------------------------------------------------

RAW_SCAN = (
    "FROM fact_transactions AS f WHERE f.txn_date >= DATE '2025-01-01' "
    "AND f.txn_date < DATE '2025-02-01'"
)
HIVE_WEEK = "DATE_SUB(f.txn_date, PMOD(DATEDIFF(f.txn_date, '1970-01-05'), 7))"


def grouped(key: str, metric: str = "COUNT(1)") -> str:
    return (
        f"SELECT {key} AS k, {metric} AS n {RAW_SCAN} GROUP BY 1 "
        "HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"
    )


def raw_verdict(sql: str, dialect: SqlDialect) -> tuple[str, str] | None:
    try:
        build_raw_query(RawSqlDraft(sql=sql), in_dialect(dialect))
    except AnalysisError as err:
        assert err.code == "SQL_SAFETY_REJECTED" and err.rejection is not None
        return err.rejection.reason_code.value, err.rejection.layer.value
    return None


def test_raw_query_records_the_catalog_dialect(catalog: SemanticCatalog) -> None:
    query = build_raw_query(RawSqlDraft(sql=grouped("f.channel")), catalog)
    assert query.dialect is catalog.dialect


def test_a_query_for_another_dialect_is_refused(catalog: SemanticCatalog) -> None:
    query = candidate(COUNT, [START, END, LIMIT])
    for other in {*SqlDialect, REMOVED_ENGINE} - {catalog.dialect}:
        with pytest.raises(AnalysisError) as exc:
            safety.check_query(query.model_copy(update={"dialect": other}), catalog)
        assert exc.value.details == "UNSUPPORTED_DIALECT"


def test_a_catalog_of_the_removed_engine_is_refused(
    catalog: SemanticCatalog,
) -> None:
    legacy = SemanticCatalog({**catalog.raw, "dialect": REMOVED_ENGINE})
    query = candidate(COUNT, [START, END, LIMIT]).model_copy(
        update={"dialect": REMOVED_ENGINE}
    )
    with pytest.raises(AnalysisError) as exc:
        safety.check_query(query, legacy)
    assert exc.value.details == "UNSUPPORTED_DIALECT"


@pytest.mark.parametrize("call", ["DATE_TRUNC", "date_trunc", "DATETRUNC"])
def test_hive_refuses_date_trunc_by_name(call: str) -> None:
    sql = grouped(f"{call}('month', f.txn_date)")
    assert raw_verdict(sql, SqlDialect.HIVE) == ("FORBIDDEN_FUNCTION", "L1")


@pytest.mark.parametrize("dialect", [SqlDialect.TRINO, SqlDialect.DATABRICKS])
def test_date_trunc_is_admitted_where_it_exists(dialect: SqlDialect) -> None:
    assert raw_verdict(grouped("DATE_TRUNC('month', f.txn_date)"), dialect) is None
    # DATETRUNC is not a function of either warehouse.
    assert raw_verdict(grouped("DATETRUNC('month', f.txn_date)"), dialect) == (
        "NON_SELECT_STATEMENT",
        "L1",
    )


HIVE_DATES = [
    *(
        f"TRUNC(f.txn_date, '{u}')"
        for u in ("MM", "MONTH", "MON", "YY", "YEAR", "YYYY")
    ),
    "CAST(TRUNC(f.txn_date, 'MM') AS DATE)",
    HIVE_WEEK,
    f"CAST({HIVE_WEEK} AS DATE)",
    "DATE_SUB(f.txn_date, 7)",
    "DATEDIFF(f.txn_date, '1970-01-05')",
    "PMOD(DATEDIFF(f.txn_date, '1970-01-05'), 7)",
]


@pytest.mark.parametrize("key", HIVE_DATES)
def test_hive_date_functions_are_admitted_only_in_hive(key: str) -> None:
    assert raw_verdict(grouped(key), SqlDialect.HIVE) is None
    for other in (SqlDialect.TRINO, SqlDialect.DATABRICKS):
        verdict = raw_verdict(grouped(key), other)
        assert verdict == ("NON_SELECT_STATEMENT", "L1"), other


@pytest.mark.parametrize(
    "key",
    [
        "TRUNC(f.txn_date, f.channel)",
        "TRUNC(f.txn_date, MM)",
        "TRUNC(f.txn_date, `MM`)",
        "TRUNC(f.txn_date, CASE WHEN f.channel = 'a' THEN 'MM' ELSE 'YY' END)",
        "TRUNC(f.txn_date, UPPER('mm'))",
        "TRUNC(f.txn_date, 'Q')",
        "TRUNC(f.txn_date, 'M' 'M')",
        "TRUNC(f.txn_date)",
        "TRUNC(f.txn_date, 'MM', 'YY')",
        "TRUNC(f.amount_usd, 1)",
        "DATE_SUB(f.txn_date)",
        "DATE_SUB(f.txn_date, 1, 2)",
        "DATE_ADD(f.txn_date, 7)",
        "DATEDIFF(f.txn_date)",
        "PMOD(1)",
    ],
)
def test_hive_date_functions_reject_other_arguments(key: str) -> None:
    verdict = raw_verdict(grouped(key), SqlDialect.HIVE)
    assert verdict is not None and verdict[1] == "L1"


@pytest.mark.parametrize(
    "ratio",
    [
        "COUNT(DISTINCT f.txn_id) / COUNT(1)",
        "SUM(CASE WHEN f.status = 'approved' THEN 1 ELSE 0 END) / COUNT(1)",
        "COUNT(DISTINCT f.txn_id) / NULLIF(COUNT(1), 0)",
        "(COUNT(1) + 1) / (COUNT(1) - 1)",
        "COUNT(1) + 1 / 2",
        "CAST(COUNT(DISTINCT f.txn_id) / COUNT(1) AS DOUBLE)",
        "CAST(COUNT(1) AS DECIMAL) / COUNT(1)",
        "ROUND(COUNT(1) / COUNT(1), 2)",
    ],
)
def test_trino_refuses_integer_division(ratio: str) -> None:
    sql = grouped("f.channel", ratio)
    assert raw_verdict(sql, SqlDialect.TRINO) == ("IMPLICIT_INTEGER_DIVISION", "L2")
    # Hive and Databricks return a fraction for the same expression.
    for other in (SqlDialect.HIVE, SqlDialect.DATABRICKS):
        assert raw_verdict(sql, other) is None


@pytest.mark.parametrize(
    "ratio",
    [
        "CAST(COUNT(1) AS DOUBLE) / COUNT(1)",
        "COUNT(1) / NULLIF(CAST(COUNT(1) AS DOUBLE), 0)",
        "SUM(f.amount_usd) / COUNT(1)",
        "COALESCE(SUM(f.amount_usd), 0) / COUNT(1)",
        "1.0 * COUNT(1) / COUNT(1)",
        "AVG(f.amount_usd) / COUNT(1)",
        "SUM(CASE WHEN f.status = 'approved' THEN f.amount_usd ELSE 0 END) / COUNT(1)",
        "IF(COUNT(1) > 1, SUM(f.amount_usd), 0) / COUNT(1)",
        "TRY_CAST(COUNT(1) AS DOUBLE) / COUNT(1)",
    ],
)
def test_trino_admits_division_with_a_fractional_operand(ratio: str) -> None:
    assert raw_verdict(grouped("f.channel", ratio), SqlDialect.TRINO) is None


@pytest.mark.parametrize(
    ("numerator", "accepted"),
    [("a.n", False), ("a.v", True), ("CAST(a.n AS DOUBLE)", True)],
)
def test_trino_division_follows_cte_columns(numerator: str, accepted: bool) -> None:
    body = grouped("f.channel", "COUNT(1)").replace(" LIMIT 10", "")
    body = body.replace("COUNT(1) AS n", "COUNT(1) AS n, SUM(f.amount_usd) AS v")
    sql = (
        f"WITH a AS ({body}), b AS (SELECT a.k, a.n, a.v FROM a) "
        f"SELECT a.k, {numerator} / a.n AS r FROM b AS a LIMIT 10"
    )
    verdict = raw_verdict(sql, SqlDialect.TRINO)
    assert verdict == (None if accepted else ("IMPLICIT_INTEGER_DIVISION", "L2"))


@pytest.mark.parametrize(
    "unnamed",
    ["CAST(n AS DOUBLE)", "TRY_CAST(n AS DOUBLE)"],
)
def test_trino_unaliased_cast_does_not_retype_a_cte_column(unnamed: str) -> None:
    sql = (
        f"WITH a AS (SELECT 1 AS n), b AS (SELECT n, {unnamed} FROM a) "
        "SELECT n / 2 FROM b LIMIT 1"
    )
    assert raw_verdict(sql, SqlDialect.TRINO) == ("IMPLICIT_INTEGER_DIVISION", "L2")


@pytest.mark.parametrize("dialect", list(SqlDialect))
@pytest.mark.parametrize(
    "call",
    [
        "reflect('java.lang.Runtime', 'exit')",
        "reflect2(f.channel, 'length')",
        "java_method('java.lang.Runtime', 'exit')",
        "RAND()",
        "RANDOM()",
        "UUID()",
        "APPROX_DISTINCT(f.channel)",
        "APPROX_COUNT_DISTINCT(f.channel)",
    ],
)
def test_side_effecting_and_inexact_functions_are_refused(
    dialect: SqlDialect, call: str
) -> None:
    assert raw_verdict(grouped("f.channel", f"MAX({call})"), dialect) == (
        "FORBIDDEN_FUNCTION",
        "L1",
    )


FOREIGN_STATEMENTS = {
    "transform": f"SELECT TRANSFORM(f.channel) USING 'cat' AS k {RAW_SCAN} LIMIT 10",
    "table-function": "SELECT COUNT(1) AS n FROM TABLE(scan_all('x')) AS f LIMIT 1",
    "lateral-view": grouped("f.channel").replace(
        "FROM fact_transactions AS f",
        "FROM fact_transactions AS f LATERAL VIEW explode(f.channel) t AS c",
    ),
    "with-session": "WITH SESSION query_max_run_time = '1h' " + grouped("f.channel"),
    "tablesample": grouped("f.channel").replace(
        "FROM fact_transactions AS f",
        "FROM fact_transactions AS f TABLESAMPLE BERNOULLI (10)",
    ),
    "three-part-name": grouped("f.channel").replace(
        "FROM fact_transactions", "FROM main.payments.fact_transactions"
    ),
    "time-travel": grouped("f.channel").replace(
        "FROM fact_transactions AS f", "FROM fact_transactions VERSION AS OF 1 AS f"
    ),
    "json-path": grouped("f.channel:secret"),
    "cluster-by": grouped("f.channel").replace(" LIMIT", " CLUSTER BY k LIMIT"),
    "limit-offset": grouped("f.channel").replace("LIMIT 10", "LIMIT 5, 10"),
    "fetch-ties": grouped("f.channel").replace(
        "LIMIT 10", "FETCH FIRST 10 ROWS WITH TIES"
    ),
    "explain-analyze": "EXPLAIN ANALYZE SELECT 1 AS n LIMIT 1",
    "alter-execute": "ALTER TABLE t EXECUTE optimize",
    "comment": "COMMENT ON TABLE t IS 'x'",
    "truncate": "TRUNCATE TABLE t",
    "refresh": "REFRESH MATERIALIZED VIEW v",
    "set-session": "SET SESSION AUTHORIZATION admin",
    "set": "SET x = 1",
    "use": "USE other",
    "call": "CALL system.sync()",
    "add-jar": "ADD JAR 'x.jar'",
    "delete-file": "DELETE FILE 'x'",
    "grant": "GRANT SELECT ON t TO u",
}


@pytest.mark.parametrize("dialect", list(SqlDialect))
@pytest.mark.parametrize("name", list(FOREIGN_STATEMENTS))
def test_dialect_specific_statements_are_refused(
    dialect: SqlDialect, name: str
) -> None:
    verdict = raw_verdict(FOREIGN_STATEMENTS[name], dialect)
    assert verdict is not None and verdict[1] == "L1"
    if name == "transform":
        assert verdict[0] == "FORBIDDEN_FUNCTION"


@pytest.mark.parametrize("dialect", list(SqlDialect))
def test_casts_are_spelled_cast(dialect: SqlDialect) -> None:
    """Trino and Hive have no ``::``, which SQLGlot parses in every dialect."""
    verdict = raw_verdict(grouped("f.channel::VARCHAR"), dialect)
    assert verdict == ("NON_SELECT_STATEMENT", "L1")


def test_try_cast_is_admitted_only_where_it_exists() -> None:
    sql = grouped("TRY_CAST(f.channel AS DATE)")
    assert raw_verdict(sql, SqlDialect.TRINO) is None
    assert raw_verdict(sql, SqlDialect.DATABRICKS) is None
    assert raw_verdict(sql, SqlDialect.HIVE) == ("NON_SELECT_STATEMENT", "L1")


CONTROL = (
    "WITH raw_buckets AS (SELECT f.channel AS d1, COUNT(1) AS grp_rows "
    "FROM fact_transactions AS f WHERE f.txn_date >= ? AND f.txn_date < ? GROUP BY 1), "
    "audit AS (SELECT COUNT(1) AS distinct_keys FROM raw_buckets) "
    "SELECT distinct_keys FROM audit LIMIT ?"
)
ONE = SqlParameter(kind="integer", source="limit", value=1)


def control(sql: str, catalog: SemanticCatalog, *params: SqlParameter) -> CompiledQuery:
    return candidate(sql, list(params) or [START, END, ONE], catalog.dialect)


def test_internal_control_may_count_unsuppressed_groups(
    catalog: SemanticCatalog,
) -> None:
    query = control(CONTROL, catalog)
    report = check_query_static(query, catalog, mode=GateMode.INTERNAL_CONTROL)
    assert report.mode is GateMode.INTERNAL_CONTROL
    # The same text is refused on every path a caller can reach.
    with pytest.raises(AnalysisError) as exc:
        safety.check_query(query, catalog)
    assert exc.value.details == "MISSING_MIN_GROUP_HAVING"


def test_internal_control_never_covers_raw_sql(catalog: SemanticCatalog) -> None:
    sql = CONTROL.replace("?", "DATE '2025-01-01'", 1)
    sql = sql.replace("?", "DATE '2025-02-01'", 1).replace("?", "1")
    with pytest.raises(AnalysisError) as exc:
        build_raw_query(RawSqlDraft(sql=sql), catalog)
    assert exc.value.details == "MISSING_MIN_GROUP_HAVING"
    query = candidate(sql, [], catalog.dialect, "raw_sql")
    with pytest.raises(AnalysisError) as exc:
        check_query_static(query, catalog, mode=GateMode.INTERNAL_CONTROL)
    assert exc.value.details == "NON_SELECT_STATEMENT"


NOT_A_COUNT = "NON_SELECT_STATEMENT"
AUDIT = "SELECT COUNT(1) AS distinct_keys FROM raw_buckets"


@pytest.mark.parametrize(
    ("old", "new", "detail"),
    [
        # The outer SELECT may show one scalar count and nothing else.
        (
            "SELECT distinct_keys FROM audit",
            "SELECT d1 FROM raw_buckets",
            NOT_A_COUNT,
        ),
        (
            "SELECT distinct_keys FROM audit",
            "SELECT grp_rows FROM raw_buckets",
            NOT_A_COUNT,
        ),
        (AUDIT, "SELECT d1 AS distinct_keys FROM raw_buckets", NOT_A_COUNT),
        (AUDIT, f"{AUDIT} GROUP BY d1", NOT_A_COUNT),
        (AUDIT, f"{AUDIT} WHERE d1 = 'x'", NOT_A_COUNT),
        ("raw_buckets", "buckets", NOT_A_COUNT),
        ("audit", "other", NOT_A_COUNT),
        ("COUNT(1) AS grp_rows", "SUM(f.amount_usd) AS grp_rows", NOT_A_COUNT),
        (" GROUP BY 1)", ")", NOT_A_COUNT),
        ("f.channel AS d1", "LOWER(f.channel) AS d1", NOT_A_COUNT),
        # Every other L1 rule still applies inside raw_buckets.
        (" AND f.txn_date < ?", " AND f.channel = ?", "MISSING_DATE_BOUND"),
        ("f.channel AS d1", "f.user_id AS d1", "PII_COLUMN_EXPOSED"),
        ("COUNT(1) AS grp_rows", "COUNT(*) AS grp_rows", "WILDCARD_FORBIDDEN"),
        ("fact_transactions AS f", "unlisted AS f", "UNAPPROVED_RELATION"),
    ],
)
def test_internal_control_exempts_one_exact_shape(
    catalog: SemanticCatalog, old: str, new: str, detail: str
) -> None:
    assert old in CONTROL
    query = control(CONTROL.replace(old, new), catalog)
    with pytest.raises(AnalysisError) as exc:
        check_query_static(query, catalog, mode=GateMode.INTERNAL_CONTROL)
    assert exc.value.details == detail


def test_internal_control_returns_one_row(catalog: SemanticCatalog) -> None:
    query = control(CONTROL, catalog, START, END, LIMIT)
    with pytest.raises(AnalysisError) as exc:
        check_query_static(query, catalog, mode=GateMode.INTERNAL_CONTROL)
    assert exc.value.details == "LIMIT_VIOLATION"


@pytest.mark.parametrize("dialect", [SqlDialect.HIVE, SqlDialect.DATABRICKS])
@pytest.mark.parametrize(
    "sql",
    [
        grouped('DATE_TRUNC("month", f.txn_date)'),
        grouped('TRUNC(f.txn_date, "MM")'),
        grouped("f.channel").replace("WHERE ", 'WHERE f.region <> "user_id" AND '),
    ],
    ids=["date-trunc-unit", "trunc-unit", "filter-value"],
)
def test_double_quotes_are_refused_where_a_setting_decides_their_meaning(
    sql: str, dialect: SqlDialect
) -> None:
    """Hive and Databricks read "x" as a string or a column, by configuration."""
    verdict = raw_verdict(sql, dialect)
    assert verdict is not None and verdict[1] == "L1"


@pytest.mark.parametrize(
    ("ratio", "accepted"),
    [
        ("ROUND(CAST(COUNT(1) AS DOUBLE)) / 2", True),
        ("ROUND(CAST(COUNT(1) AS DOUBLE), 0) / 2", True),
        ("ROUND(AVG(CASE WHEN f.channel = 'POS' THEN 1 ELSE 0 END)) / 2", True),
        ("ROUND(COUNT(1) / 2e0) / 2", True),
        ("ROUND(SUM(f.amount_usd), 1) / 2", True),
        # ROUND(DECIMAL) without a scale is a DECIMAL(p, 0), which truncates.
        ("ROUND(SUM(f.amount_usd)) / 2", False),
        ("ROUND(SUM(f.amount_usd) / 2) / 2", False),
        ("ROUND(COUNT(1)) / 2", False),
    ],
)
def test_trino_division_after_rounding(ratio: str, accepted: bool) -> None:
    verdict = raw_verdict(grouped("f.channel", ratio), SqlDialect.TRINO)
    refused = ("IMPLICIT_INTEGER_DIVISION", "L2")
    assert verdict == (None if accepted else refused)


@pytest.mark.parametrize(
    ("param", "accepted"),
    [
        (SqlParameter(kind="decimal", source="filter", value=Decimal("1.25")), True),
        # A DECIMAL(p, 0) truncates like an integer does.
        (SqlParameter(kind="decimal", source="filter", value=Decimal(2)), False),
        (SqlParameter(kind="decimal", source="filter", value=Decimal("1E+2")), False),
        (SqlParameter(kind="integer", source="filter", value=2), False),
        (USER, False),
    ],
)
def test_trino_division_by_a_parameter(param: SqlParameter, accepted: bool) -> None:
    """A bound number divides as the equal literal does."""
    sql = grouped("f.channel").replace(" LIMIT", " AND COUNT(1) / ? > 1 LIMIT")
    assert sql.count("?") == 1
    draft = RawSqlDraft(sql=sql, params=[param])
    catalog = in_dialect(SqlDialect.TRINO)
    if accepted:
        build_raw_query(draft, catalog)
        return
    with pytest.raises(AnalysisError) as refused:
        build_raw_query(draft, catalog)
    assert refused.value.details == "IMPLICIT_INTEGER_DIVISION"
