"""Direct SQL gate checks. All decisions precede database access."""

from datetime import date
from pathlib import Path

import pytest

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import CompiledQuery, SqlParameter
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.safety import check_query


@pytest.fixture(scope="module")
def catalog() -> SemanticCatalog:
    return SemanticCatalog.load(Path("configs/semantic.yaml"))


START = SqlParameter(kind="date", source="period", value=date(2025, 1, 1))
END = SqlParameter(kind="date", source="period", value=date(2025, 2, 1))
LIMIT = SqlParameter(kind="integer", source="limit", value=200)
MIN_GROUP = SqlParameter(kind="integer", source="policy", value=20)
USER = SqlParameter(kind="string", source="filter", value="USR_000001")
SCAN = "FROM fact_transactions f WHERE f.txn_date >= ? AND f.txn_date < ?"
COUNT = f"SELECT COUNT(1) AS n {SCAN} LIMIT ?"
GROUP = f"SELECT channel, COUNT(1) AS n {SCAN} GROUP BY channel HAVING COUNT(DISTINCT f.user_id) >= ? LIMIT ?"


def candidate(sql: str, params: list[SqlParameter]) -> CompiledQuery:
    return CompiledQuery(
        sql_template=sql,
        params=[],
        referenced_tables=[],
        output_columns=[],
        estimated_max_rows=1,
        semantic_version="1",
        query_fingerprint="",
    ).model_copy(update={"params": params})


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
