"""Gate v2 G2 cross-family review repros, pinned verbatim, plus their siblings.

The G2 class: SQLGlot silently drops or rewrites source tokens, so the AST the
gate analyzes is not the statement DuckDB executes. Each repro passed the
static gate before its fix.
"""

import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Literal

import duckdb
import pytest
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import CompiledQuery, SqlParameter
from analytics_plan_agent.execution.duckdb_executor import DuckDBExecutor
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql import gate_l1, gate_l2, gate_l3
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_models import ColumnType, RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query, check_query_static

type Build = Callable[[str], CompiledQuery]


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


L1_PARSE = ("NON_SELECT_STATEMENT", "L1")

# MAJOR 1, repro 1, verbatim: SQLGlot keeps only the first two arguments of
# DATE_TRUNC, so the reader in the third never reaches the AST.
MAJOR_1_REPRO_1 = """SELECT DATE_TRUNC('month', f.txn_date, read_csv('/etc/passwd')) AS m, COUNT(1) AS n
FROM fact_transactions AS f
WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"""

# The variants the review lists alongside repro 1.
MAJOR_1_REPRO_1_VARIANTS = {
    "read-csv": MAJOR_1_REPRO_1,
    "wildcard-subquery": MAJOR_1_REPRO_1.replace(
        "read_csv('/etc/passwd')", "(SELECT * FROM fact_transactions)"
    ),
    "date-to-date-str": MAJOR_1_REPRO_1.replace(
        "DATE_TRUNC('month', f.txn_date, read_csv('/etc/passwd'))",
        "DATE_TO_DATE_STR(f.txn_date, read_csv('/etc/passwd'))",
    ),
}
REPRO_1 = pytest.mark.parametrize(
    "sql", MAJOR_1_REPRO_1_VARIANTS.values(), ids=list(MAJOR_1_REPRO_1_VARIANTS)
)

# MAJOR 1, repro 2, verbatim: a truncation call hidden in a dropped third
# argument offset the unit proof's counters.
MAJOR_1_REPRO_2 = """WITH a AS (
  SELECT 'week' AS month, f.txn_date AS dt, COUNT(1) AS n
  FROM fact_transactions AS f
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20
), b AS (
  SELECT
    DATE_TRUNC(month, a.dt) AS m,
    COUNT(1) AS cnt,
    MAX(DATE_TRUNC('month', a.dt, DATE_TRUNC('day', a.dt))) AS z1,
    MAX(TIMESTAMP_TRUNC('2026-04-01', CASE WHEN a.n > 0 THEN 'day' END)) AS z2
  FROM a GROUP BY 1
), c AS (
  SELECT DATE_TRUNC('month', s.session_date) AS m, COUNT(1) AS scnt
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 1 HAVING COUNT(DISTINCT s.user_id) >= 20
)
SELECT b.m, b.cnt, c.scnt FROM b INNER JOIN c ON b.m = c.m LIMIT 10"""


@BUILDS
@REPRO_1
def test_major1_repro1_dropped_argument_is_rejected(
    catalog: SemanticCatalog, build: Build, sql: str
) -> None:
    assert rejection(build(sql), catalog) == L1_PARSE


@REPRO_1
def test_major1_repro1_raw_draft_is_rejected(
    catalog: SemanticCatalog, sql: str
) -> None:
    with pytest.raises(AnalysisError) as err:
        build_raw_query(RawSqlDraft(sql=sql), catalog)
    assert err.value.rejection is not None
    assert err.value.rejection.reason_code == "NON_SELECT_STATEMENT"


@BUILDS
def test_major1_repro2_counter_offset_is_rejected(
    catalog: SemanticCatalog, build: Build
) -> None:
    assert rejection(build(MAJOR_1_REPRO_2), catalog) == L1_PARSE


def refused_in(
    catalog: SemanticCatalog, dialect: SqlDialect, sql: str
) -> tuple[str, str]:
    target = replace(catalog, raw={**catalog.raw, "dialect": dialect.value})
    return rejection(raw(sql).model_copy(update={"dialect": dialect}), target)


@pytest.mark.parametrize("dialect", [SqlDialect.HIVE, SqlDialect.DATABRICKS])
@pytest.mark.parametrize(
    "sql",
    [*MAJOR_1_REPRO_1_VARIANTS.values(), MAJOR_1_REPRO_2],
    ids=[*MAJOR_1_REPRO_1_VARIANTS, "repro-2"],
)
def test_major1_repros_are_refused_by_l1_in_every_dialect(
    catalog: SemanticCatalog, dialect: SqlDialect, sql: str
) -> None:
    code, layer = refused_in(catalog, dialect, sql)
    assert layer == "L1"
    hive_name = dialect is SqlDialect.HIVE and "DATE_TRUNC" in sql
    assert code == ("FORBIDDEN_FUNCTION" if hive_name else "NON_SELECT_STATEMENT")


# A projection slot for one call; the surrounding query is otherwise admitted.
_SLOT = """SELECT {call} AS v, COUNT(1) AS n FROM fact_transactions AS f
WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"""

# One surplus or missing top-level argument for admitted spellings, and
# spellings SQLGlot rewrites into, or reads differently from, an admitted node.
SURPLUS_OR_UNLISTED = {
    "date-trunc-3": "DATE_TRUNC('month', f.txn_date, 'x')",
    "datetrunc-3": "DATETRUNC('month', f.txn_date, 'x')",
    "date-trunc-1": "DATE_TRUNC('month')",
    "count-2": "COUNT(f.channel, f.region)",
    "nullif-3": "NULLIF(f.channel, 'a', f.region)",
    "round-3": "ROUND(f.amount_usd, 1, 2)",
    "lower-2": "LOWER(f.channel, f.region)",
    "if-4": "IF(f.channel = 'a', 1, 0, f.region)",
    "extract-2": "EXTRACT(year FROM f.txn_date, f.region)",
    "empty-call": "COALESCE()",
    "time-to-time-str": "TIME_TO_TIME_STR(f.txn_date, f.region)",
    "timestamp-trunc": "TIMESTAMP_TRUNC(f.txn_date, 'month')",
    "quoted-call-name": "\"date_trunc\"('month', f.txn_date)",
    "date-call": "DATE(f.txn_date)",
    "unlisted-reader": "read_csv('/etc/passwd')",
}


@pytest.mark.parametrize(
    "call", SURPLUS_OR_UNLISTED.values(), ids=list(SURPLUS_OR_UNLISTED)
)
def test_unlisted_spelling_or_arity_is_rejected(
    catalog: SemanticCatalog, call: str
) -> None:
    assert rejection(raw(_SLOT.format(call=call)), catalog) == L1_PARSE


@pytest.mark.parametrize("dialect", [SqlDialect.HIVE, SqlDialect.DATABRICKS])
@pytest.mark.parametrize(
    "call",
    [
        *SURPLUS_OR_UNLISTED.values(),
        "TRUNC(f.txn_date, 'MM', read_csv('/etc/passwd'))",
        "TRUNC(f.txn_date)",
        "DATE_SUB(f.txn_date, 1, 2)",
        "DATEDIFF(f.txn_date, f.txn_date, 'x')",
        "PMOD(1, 2, 3)",
    ],
)
def test_unlisted_spelling_or_arity_is_refused_by_l1_in_every_dialect(
    catalog: SemanticCatalog, dialect: SqlDialect, call: str
) -> None:
    assert refused_in(catalog, dialect, _SLOT.format(call=call))[1] == "L1"


# Admitted calls at admitted arities, which must stay accepted.
ADMITTED = {
    "extract": "EXTRACT(year FROM f.txn_date)",
    "if": "IF(f.channel = 'web', 1, 0)",
    "round-2": "ROUND(f.amount_usd, 1)",
    "greatest-2": "GREATEST(DATE_TRUNC('month', f.txn_date), DATE '2026-04-01')",
    "coalesce-3": "COALESCE(f.channel, f.region, 'x')",
}


@pytest.mark.parametrize("call", ADMITTED.values(), ids=list(ADMITTED))
def test_admitted_spelling_passes(catalog: SemanticCatalog, call: str) -> None:
    check_query_static(raw(_SLOT.format(call=call)), catalog)


def test_keyword_alias_and_nulls_ordering_pass(catalog: SemanticCatalog) -> None:
    """A keyword may name an output, and NULLS FIRST/LAST stay ordering flags."""
    sql = _SLOT.format(call="f.channel").replace(" AS v,", " AS date,")
    sql = sql.replace(
        " LIMIT 10", " ORDER BY 2 DESC NULLS LAST, 1 NULLS FIRST LIMIT 10"
    )
    check_query_static(raw(sql), catalog)


@BUILDS
def test_leaf_coverage_alone_rejects_dropped_arguments(
    catalog: SemanticCatalog, build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every spelling admitted at every arity, the dropped leaves remain."""

    class AnyArity(dict[str, range]):
        def get(self, key: str, default: object = None) -> range:  # type: ignore[override]
            return range(1 << 16)

    arity = {dialect: AnyArity() for dialect in SqlDialect}
    monkeypatch.setattr(gate_l1, "_CALL_ARITY_BY_DIALECT", arity)
    for sql in [*MAJOR_1_REPRO_1_VARIANTS.values(), MAJOR_1_REPRO_2]:
        assert rejection(build(sql), catalog) == L1_PARSE


def test_slot_in_a_dropped_argument_is_rejected(
    catalog: SemanticCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slot carries no source position; the AST must still bind every one."""

    class AnyArity(dict[str, range]):
        def get(self, key: str, default: object = None) -> range:  # type: ignore[override]
            return range(1 << 16)

    arity = {dialect: AnyArity() for dialect in SqlDialect}
    monkeypatch.setattr(gate_l1, "_CALL_ARITY_BY_DIALECT", arity)
    query = compiled(_SLOT.format(call="DATE_TRUNC('month', f.txn_date, ?)"))
    query = query.model_copy(
        update={
            "params": [
                SqlParameter(kind="integer", source="filter", value=1),
                *query.params,
            ]
        }
    )
    assert rejection(query, catalog) == L1_PARSE


@pytest.mark.parametrize("cap", ["10%", "10 PERCENT"])
def test_percent_limit_is_rejected(catalog: SemanticCatalog, cap: str) -> None:
    """SQLGlot folds the percent into a LIMIT flag; the row cap would not hold."""
    sql = _SLOT.format(call="f.channel").replace("LIMIT 10", f"LIMIT {cap}")
    assert rejection(raw(sql), catalog) == L1_PARSE


# MINOR 1, verbatim: FLOAT / FLOAT is a FLOAT in DuckDB, so the UNION casts
# one branch implicitly while L2 had typed both quotients as DOUBLE. So does
# Trino with a REAL quotient.
MINOR_1 = """WITH u AS (
  SELECT 'p1' AS tag, f.channel AS ch, CAST(COUNT(1) AS FLOAT) / CAST(1 AS FLOAT) AS r
  FROM fact_transactions AS f
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20
  UNION ALL
  SELECT 'p2' AS tag, s.channel AS ch, CAST(COUNT(1) AS DOUBLE) / CAST(1 AS DOUBLE) AS r
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 2 HAVING COUNT(DISTINCT s.user_id) >= 20
), b AS (
  SELECT 'p1' AS tag, s.channel AS ch, COUNT(1) AS m
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 2 HAVING COUNT(DISTINCT s.user_id) >= 20
)
SELECT u.tag, u.ch, u.r, b.m FROM u INNER JOIN b ON u.tag = b.tag AND u.ch = b.ch LIMIT 10"""


@BUILDS
def test_minor1_float_quotient_union_is_rejected(
    catalog: SemanticCatalog, build: Build
) -> None:
    assert rejection(build(MINOR_1), catalog) == ("UNION_TYPE_MISMATCH", "L2")


def test_minor1_average_of_timestamps_is_unclassifiable(
    catalog: SemanticCatalog,
) -> None:
    """AVG(TIMESTAMP) is a TIMESTAMP, so no static DOUBLE may be assumed."""
    sql = MINOR_1.replace(
        "CAST(COUNT(1) AS FLOAT) / CAST(1 AS FLOAT)",
        "AVG(CAST(f.txn_date AS TIMESTAMP))",
    ).replace(
        "CAST(COUNT(1) AS DOUBLE) / CAST(1 AS DOUBLE)",
        "AVG(CAST(s.session_date AS TIMESTAMP))",
    )
    assert rejection(raw(sql), catalog) == ("UNCLASSIFIABLE_GRAIN", "L4")


_TYPES = [
    "INTEGER",
    "BIGINT",
    "DOUBLE",
    "FLOAT",
    "DECIMAL(12,2)",
    "DECIMAL(38,2)",
    "VARCHAR",
    "BOOLEAN",
    "DATE",
    "TIMESTAMP",
]
_CASTS = [
    "INT", "INT4", "INT8", "INT64", "INT128", "LONG", "SIGNED", "FLOAT4",
    "FLOAT8", "REAL", "DOUBLE PRECISION", "NUMERIC", "DECIMAL", "DECIMAL(10,2)",
    "TEXT", "STRING", "CHAR", "BPCHAR", "VARCHAR(10)", "BOOL", "LOGICAL",
    "DATETIME", "TIMESTAMP_US", "TIMESTAMP_S", "TIMESTAMPTZ", "SMALLINT",
    "UBIGINT", "DECIMAL(10)", "FLOAT(30)", "HUGEINT",
]  # fmt: skip


# Type names of DuckDB alone, which the Trino parser does not read.
_UNPARSED = {
    f"CAST(x AS {target})"
    for target in ("SIGNED", "LOGICAL", "TIMESTAMP_US", "TIMESTAMP_S", "UBIGINT")
}
# Readable, but not one of the warehouse types, so L2 leaves them unclassified.
_UNCLASSIFIED = [
    "INT8", "INT128", "NUMERIC", "DECIMAL", "CHAR", "BPCHAR", "TIMESTAMPTZ",
    "SMALLINT", "DECIMAL(10)", "FLOAT(30)", "HUGEINT",
]  # fmt: skip
# How many of the 100 type pairs each supported expression has a type for.
_COVERAGE = {
    **dict.fromkeys(["x / y", "x / NULLIF(y, 0)"], 36),
    **dict.fromkeys(["(x) / 2", "AVG(x)", "SUM(x)", "COALESCE(SUM(x), 0)"], 60),
    **dict.fromkeys(["MIN(x)", "MAX(x)", "COUNT(x)"], 100),
    **{f"CAST(x AS {target})": 100 for target in _TYPES + _CASTS},
    **{f"CAST(x AS {target})": 0 for target in _UNCLASSIFIED},
    **dict.fromkeys(_UNPARSED, 0),
}


def _expressions() -> Iterator[str]:
    yield from ("x / y", "x / NULLIF(y, 0)", "(x) / 2", "AVG(x)", "SUM(x)")
    yield from ("COALESCE(SUM(x), 0)", "MIN(x)", "MAX(x)", "COUNT(x)")
    yield from (f"CAST(x AS {target})" for target in _TYPES + _CASTS)


def _static_type(sql: str, x: str, y: str, dialect: SqlDialect) -> str | None:
    """The type L2 assigns, or the reason it refuses the expression."""
    schema = {"x": ColumnType.parse(x), "y": ColumnType.parse(y)}
    sources = {"t": gate_l2._Binding(schema, None)}
    try:
        tree = sqlglot.parse_one(f"SELECT {sql} FROM t", read=dialect.value)
        static = gate_l2._output_type(tree.expressions[0], sources, dialect)
    except AnalysisError as err:
        return str(err.details)
    return static.raw if static else None


DIVISION = "IMPLICIT_INTEGER_DIVISION"
# Where Trino documents another result type than DuckDB binds: it sums integers
# as BIGINT and REAL as REAL, averages REAL and DECIMAL in their own type, and
# divides exact numerics exactly, as
# DECIMAL(min(38, p + ys + max(0, ys - xs)), max(xs, ys)).
_TRINO_UNARY = {
    ("SUM(x)", "INTEGER"): "BIGINT",
    ("SUM(x)", "BIGINT"): "BIGINT",
    ("SUM(x)", "FLOAT"): "FLOAT",
    ("COALESCE(SUM(x), 0)", "INTEGER"): "BIGINT",
    ("COALESCE(SUM(x), 0)", "BIGINT"): "BIGINT",
    ("COALESCE(SUM(x), 0)", "FLOAT"): "FLOAT",
    ("AVG(x)", "FLOAT"): "FLOAT",
    ("AVG(x)", "DECIMAL(12,2)"): "DECIMAL(12,2)",
    ("AVG(x)", "DECIMAL(38,2)"): "DECIMAL(38,2)",
    ("(x) / 2", "INTEGER"): DIVISION,
    ("(x) / 2", "BIGINT"): DIVISION,
    ("(x) / 2", "DECIMAL(12,2)"): "DECIMAL(12,2)",
    ("(x) / 2", "DECIMAL(38,2)"): "DECIMAL(38,2)",
}
_TRINO_QUOTIENTS = {
    ("INTEGER", "INTEGER"): DIVISION,
    ("INTEGER", "BIGINT"): DIVISION,
    ("INTEGER", "DECIMAL(12,2)"): "DECIMAL(14,2)",
    ("INTEGER", "DECIMAL(38,2)"): "DECIMAL(14,2)",
    ("BIGINT", "INTEGER"): DIVISION,
    ("BIGINT", "BIGINT"): DIVISION,
    ("BIGINT", "DECIMAL(12,2)"): "DECIMAL(23,2)",
    ("BIGINT", "DECIMAL(38,2)"): "DECIMAL(23,2)",
    ("DECIMAL(12,2)", "INTEGER"): "DECIMAL(12,2)",
    ("DECIMAL(12,2)", "BIGINT"): "DECIMAL(12,2)",
    ("DECIMAL(12,2)", "DECIMAL(12,2)"): "DECIMAL(14,2)",
    ("DECIMAL(12,2)", "DECIMAL(38,2)"): "DECIMAL(14,2)",
    ("DECIMAL(38,2)", "INTEGER"): "DECIMAL(38,2)",
    ("DECIMAL(38,2)", "BIGINT"): "DECIMAL(38,2)",
    ("DECIMAL(38,2)", "DECIMAL(12,2)"): "DECIMAL(38,2)",
    ("DECIMAL(38,2)", "DECIMAL(38,2)"): "DECIMAL(38,2)",
}


def _documented(sql: str, x: str, y: str) -> str | None:
    if sql in {"x / y", "x / NULLIF(y, 0)"}:
        return _TRINO_QUOTIENTS.get((x, y))
    return _TRINO_UNARY.get((sql, x))


def test_static_output_types_match_duckdb() -> None:
    """Each type L2 assigns is DuckDB's bound type or Trino's documented one."""
    con = duckdb.connect()
    checked: Counter[str] = Counter()
    for left in _TYPES:
        for right in _TYPES:
            con.execute(f"CREATE OR REPLACE TABLE t (x {left}, y {right})")
            for sql in _expressions():
                if sql in _UNPARSED:
                    with pytest.raises(ParseError):
                        _static_type(sql, left, right, SqlDialect.TRINO)
                    continue
                static = _static_type(sql, left, right, SqlDialect.TRINO)
                expected = _documented(sql, left, right)
                if static is None:
                    assert expected is None, (sql, left, right)
                    continue
                try:
                    bound = con.execute(f"DESCRIBE SELECT {sql} FROM t").fetchall()
                except duckdb.Error:
                    pytest.fail(f"{sql} on ({left}, {right}) typed {static}")
                assert static == (expected or bound[0][1]), (sql, left, right)
                checked[sql] += 1
    assert checked.total() > 500
    assert {sql: checked[sql] for sql in _expressions()} == _COVERAGE


# The same kinds of expression in all three dialects.
@pytest.mark.parametrize(
    ("sql", "x", "y", "trino", "hive", "databricks"),
    [
        ("SUM(x)", "INTEGER", "DATE", "BIGINT", "BIGINT", "BIGINT"),
        ("SUM(x)", "BIGINT", "DATE", "BIGINT", "BIGINT", "BIGINT"),
        ("SUM(x)", "FLOAT", "DATE", "FLOAT", "DOUBLE", "DOUBLE"),
        ("COALESCE(SUM(x), 0)", "INTEGER", "DATE", "BIGINT", "BIGINT", "BIGINT"),
        ("SUM(x)", "DECIMAL(12,2)", "DATE", "DECIMAL(38,2)", "DECIMAL(22,2)", "DECIMAL(22,2)"),
        ("AVG(x)", "FLOAT", "DATE", "FLOAT", "DOUBLE", "DOUBLE"),
        ("AVG(x)", "DECIMAL(12,2)", "DATE", "DECIMAL(12,2)", "DECIMAL(16,6)", "DECIMAL(16,6)"),
        ("AVG(x)", "DECIMAL(38,2)", "DATE", "DECIMAL(38,2)", None, None),
        ("x / y", "INTEGER", "INTEGER", DIVISION, "DOUBLE", "DOUBLE"),
        ("x / NULLIF(y, 0)", "BIGINT", "INTEGER", DIVISION, "DOUBLE", "DOUBLE"),
        ("(x) / 2", "BIGINT", "DATE", DIVISION, "DOUBLE", "DOUBLE"),
        ("x / y", "FLOAT", "FLOAT", "FLOAT", "DOUBLE", "DOUBLE"),
        ("x / y", "FLOAT", "DOUBLE", "DOUBLE", "DOUBLE", "DOUBLE"),
        # DECIMAL(p + ys + max(0, ys - xs), max(xs, ys)), as Trino documents.
        ("x / y", "DECIMAL(12,2)", "DECIMAL(12,2)", "DECIMAL(14,2)", None, None),
        ("x / y", "DECIMAL(12,2)", "BIGINT", "DECIMAL(12,2)", None, None),
        ("x / y", "INTEGER", "DECIMAL(12,2)", "DECIMAL(14,2)", None, None),
        ("(x) / 2", "DECIMAL(38,2)", "DATE", "DECIMAL(38,2)", None, None),
    ],
)  # fmt: skip
def test_static_output_types_follow_each_dialect(
    sql: str,
    x: str,
    y: str,
    trino: str | None,
    hive: str | None,
    databricks: str | None,
) -> None:
    for dialect, expected in zip(SqlDialect, (trino, hive, databricks), strict=True):
        assert _static_type(sql, x, y, dialect) == expected, dialect


# L3 sweep: DESCRIBE calls and probe prefixes ran SQLGlot's regeneration of
# each CTE rather than the source text DuckDB executes.
L3_UNION_JOIN = MINOR_1.replace(
    "CAST(COUNT(1) AS FLOAT) / CAST(1 AS FLOAT)",
    "CAST(COUNT(1) AS DOUBLE) / CAST(1 AS DOUBLE)",
)
DB = Path("data/generated/ci_small.duckdb")


@pytest.fixture
def db(
    request: pytest.FixtureRequest, catalog: SemanticCatalog
) -> Iterator[DuckDBExecutor]:
    path = DB if DB.exists() else request.getfixturevalue("small_db")
    executor = DuckDBExecutor(path, catalog)
    with executor.snapshot():
        yield executor


@BUILDS
def test_runtime_guard_runs_cte_source_text(
    catalog: SemanticCatalog,
    db: DuckDBExecutor,
    build: Build,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executed: list[str] = []
    probe = DuckDBExecutor._probe

    def record(
        self: DuckDBExecutor, sql: str, params: list[SqlParameter]
    ) -> list[tuple]:
        executed.append(sql)
        return probe(self, sql, params)

    def unrendered(*args: object, **kwargs: object) -> str:
        raise AssertionError("a CTE was rendered from the AST")

    monkeypatch.setattr(DuckDBExecutor, "_probe", record)
    monkeypatch.setattr(exp.CTE, "sql", unrendered)
    query = build(L3_UNION_JOIN)
    report = gate_l3.check_query_runtime(query, catalog, db)
    assert report.passed, report.rejection
    template = query.sql_template
    branches = template.split("WITH u AS (")[1].split("), b AS (")[0]
    for branch in [*branches.strip().split("\n  UNION ALL\n"), "SELECT 'p1' AS tag"]:
        assert any(branch.strip() in sql for sql in executed), branch


def test_cte_spans_disagreeing_with_the_ast_fail_closed() -> None:
    sql = compiled(L3_UNION_JOIN).sql_template
    tree = sqlglot.parse_one(sql.replace("?", "1"), read="trino")
    assert isinstance(tree, exp.Select)
    ctes = tree.ctes
    with pytest.raises(AnalysisError) as err:
        gate_l3._cte_sources(sql, ctes[::-1], SqlDialect.TRINO)
    assert err.value.rejection is not None
    assert err.value.rejection.reason_code == "TYPE_DRIFT_DETECTED"
    assert err.value.rejection.sub_reason == "SOURCE_SPAN_MISMATCH"
