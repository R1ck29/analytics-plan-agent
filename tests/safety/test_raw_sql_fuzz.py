"""Deterministic raw-SQL property suite for the gate in RAW_SQL mode.

A fixed-seed generator builds safe analytical queries and unsafe mutations.
Invariants: every query accepted by L1+L2+L4 and L3 executes within limits,
exposes no identifier and does not fan out; every unsafe case is refused
statically; every unsafe join that would fan out is also refused by L3 alone.
"""

import random
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest
from recorded import NotBound, Session, warehouse
from test_grain_fanout import fan_out

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import CompiledQuery
from analytics_plan_agent.execution.approval import issue
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_l3 import check_query_runtime
from analytics_plan_agent.sql.gate_models import RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query, check_query_static

SEED = 20261128
EARLIEST, LATEST = date(2024, 1, 1), date(2026, 6, 30)
FACTS = {
    "fact_transactions": ("f", "txn_date"),
    "fact_sessions": ("s", "session_date"),
}
SHARED_DIMS = ["channel", "region", "user_tier"]
TXN_DIMS = [*SHARED_DIMS, "payment_method", "status"]
UNITS = ["day", "week", "month", "quarter", "year"]

type Rng = random.Random
type Builder = Callable[[Rng], str]


def _lit(day: date, rng: Rng) -> str:
    form = rng.choice(["DATE '{}'", "CAST('{}' AS DATE)", "'{}'"])
    return form.format(day.isoformat())


def _period(rng: Rng, span: int | None = None) -> tuple[date, date]:
    span = span or rng.randint(1, 365)
    start = EARLIEST + timedelta(days=rng.randint(0, (LATEST - EARLIEST).days - span))
    return start, start + timedelta(days=span)


def _where(alias: str, col: str, rng: Rng, period: tuple[date, date]) -> str:
    start, end = period
    c = f"{alias}.{col}"
    form = rng.choice(["lt", "lte", "between", "eq"])
    if form == "lt":
        return f"{c} >= {_lit(start, rng)} AND {c} < {_lit(end, rng)}"
    last = end - timedelta(days=1)
    if form == "lte":
        return f"{c} >= {_lit(start, rng)} AND {c} <= {_lit(last, rng)}"
    if form == "between":
        return f"{c} BETWEEN {_lit(start, rng)} AND {_lit(last, rng)}"
    return f"{c} = {_lit(start, rng)}"


def _having(alias: str, rng: Rng) -> str:
    return rng.choice(
        [
            f"HAVING COUNT(DISTINCT {alias}.user_id) >= 20",
            f"HAVING COUNT(DISTINCT {alias}.user_id) > 19",
            f"HAVING COUNT(DISTINCT {alias}.user_id) >= 25",
        ]
    )


def _metrics(table: str, rng: Rng) -> list[str]:
    a = FACTS[table][0]
    pool = (
        [
            "COUNT(1) AS n",
            f"SUM({a}.amount_usd) AS gross_volume",
            f"ROUND(AVG({a}.amount_usd), 2) AS avg_order_value",
            f"MIN({a}.amount_usd) AS min_amount",
            f"MAX({a}.amount_usd) AS max_amount",
            f"COUNT(DISTINCT {a}.user_id) AS unique_users",
            f"SUM(CASE WHEN {a}.status = 'approved' THEN 1 ELSE 0 END) AS approved",
            (
                f"CAST(COUNT(DISTINCT {a}.txn_id) AS DOUBLE) / "
                f"NULLIF(COUNT(DISTINCT {a}.user_id), 0) AS txns_per_user"
            ),
        ]
        if table == "fact_transactions"
        else [
            "COUNT(1) AS n",
            f"COUNT(DISTINCT {a}.session_id) AS sessions",
            f"SUM(CASE WHEN {a}.converted THEN 1 ELSE 0 END) AS conversions",
            f"COUNT(DISTINCT {a}.user_id) AS unique_users",
        ]
    )
    return rng.sample(pool, rng.randint(1, min(3, len(pool))))


def _dimension(table: str, rng: Rng, joined: bool) -> tuple[str, str]:
    alias, col = FACTS[table]
    kind = rng.choice(["column", "trunc", "dim"] if joined else ["column", "trunc"])
    if kind == "dim":
        return rng.choice(
            [
                ("COALESCE(d.merchant_category, 'UNKNOWN')", "merchant_category"),
                ("d.merchant_tier", "merchant_tier"),
            ]
        )
    if kind == "trunc":
        unit = rng.choice(UNITS)
        return f"DATE_TRUNC('{unit}', {alias}.{col})", f"{unit}_bucket"
    dim = rng.choice(TXN_DIMS if table == "fact_transactions" else SHARED_DIMS)
    return f"{alias}.{dim}", dim


def single_fact(rng: Rng) -> str:
    table = rng.choice(list(FACTS))
    alias, col = FACTS[table]
    joined = rng.random() < 0.4
    source = f"FROM {table} AS {alias}"
    if joined:
        source += (
            f" LEFT JOIN dim_merchants AS d ON {alias}.merchant_id = d.merchant_id"
        )
    dims: dict[str, str] = {}
    for _ in range(rng.randint(0, 2)):
        expr, name = _dimension(table, rng, joined)
        dims.setdefault(name, expr)
    projections = [f"{e} AS {n}" for n, e in dims.items()] + _metrics(table, rng)
    sql = f"SELECT {', '.join(projections)} {source} WHERE {_where(alias, col, rng, _period(rng))}"
    if dims:
        by_name = rng.random() < 0.5
        keys = list(dims) if by_name else [str(i + 1) for i in range(len(dims))]
        sql += f" GROUP BY {', '.join(keys)} {_having(alias, rng)}"
        if rng.random() < 0.5:
            sql += f" ORDER BY {next(iter(dims))}"
    return sql + f" LIMIT {rng.randint(1, 200)}"


def _agg_cte(
    name: str, table: str, keys: list[tuple[str, str]], metric: str, period: str
) -> str:
    alias, _ = FACTS[table]
    projections = ", ".join([*(f"{e} AS {n}" for e, n in keys), metric])
    positions = ", ".join(str(i + 1) for i in range(len(keys)))
    return (
        f"{name} AS (SELECT {projections} FROM {table} AS {alias} WHERE {period} "
        f"GROUP BY {positions} HAVING COUNT(DISTINCT {alias}.user_id) >= 20)"
    )


def _shared_keys(rng: Rng, alias: str, col: str, unit: str, cast: bool) -> list:
    keys = []
    if rng.random() < 0.7:
        trunc = f"DATE_TRUNC('{unit}', {alias}.{col})"
        keys.append((f"CAST({trunc} AS DATE)" if cast else trunc, "bucket"))
    for dim in rng.sample(SHARED_DIMS, rng.randint(0 if keys else 1, 2)):
        keys.append((f"{alias}.{dim}", dim))
    return keys


def _key_order(rng: Rng) -> tuple[str, bool, list[str]]:
    return rng.choice(UNITS), rng.random() < 0.3, rng.sample(SHARED_DIMS, 3)


def multi_fact(rng: Rng, *, partial: bool = False, swap: bool = False) -> str:
    """Equal-grain INNER JOIN of independently aggregated facts."""
    unit, cast, _ = _key_order(rng)
    state = rng.getstate()
    a_keys = _shared_keys(rng, "f", "txn_date", unit, cast)
    rng.setstate(state)
    b_keys = _shared_keys(rng, "s", "session_date", unit, cast)
    on_names = [n for _, n in a_keys]
    if partial:
        # Both sides keep the full grain but the join omits one key, so each
        # row on either side matches several rows on the other.
        if len(on_names) < 2:
            extra = "region" if "region" not in on_names else "channel"
            a_keys.append((f"f.{extra}", extra))
            b_keys.append((f"s.{extra}", extra))
            on_names.append(extra)
        on_names = on_names[:-1]
    period = _period(rng)
    a = _agg_cte(
        "a",
        "fact_transactions",
        a_keys,
        "COUNT(1) AS n",
        _where("f", "txn_date", rng, period),
    )
    b = _agg_cte(
        "b",
        "fact_sessions",
        b_keys,
        "COUNT(1) AS m",
        _where("s", "session_date", rng, period),
    )
    left, right = ("b", "a") if swap else ("a", "b")
    on = " AND ".join(f"{left}.{n} = {right}.{n}" for n in on_names)
    outer = ", ".join(f"{left}.{n}" for n in on_names)
    ratio = "CAST(a.n AS DOUBLE) / NULLIF(b.m, 0) AS rate"
    return (
        f"WITH {a}, {b} SELECT {outer}, a.n, b.m, {ratio} FROM {left} "
        f"INNER JOIN {right} ON {on} LIMIT {rng.randint(1, 200)}"
    )


def coarse_left_join(rng: Rng) -> str:
    """Right-unique LEFT JOIN onto a coarser aggregate."""
    fine = rng.sample(SHARED_DIMS, 2)
    coarse = fine[: rng.randint(1, 1)]
    period = _period(rng)
    a = _agg_cte(
        "fine",
        "fact_transactions",
        [(f"f.{d}", d) for d in fine],
        "SUM(f.amount_usd) AS gross_volume",
        _where("f", "txn_date", rng, period),
    )
    b = _agg_cte(
        "coarse",
        "fact_sessions",
        [(f"s.{d}", d) for d in coarse],
        "COUNT(1) AS sessions",
        _where("s", "session_date", rng, period),
    )
    on = " AND ".join(f"fine.{d} = coarse.{d}" for d in coarse)
    cols = ", ".join(f"fine.{d}" for d in fine)
    return (
        f"WITH {a}, {b} SELECT {cols}, fine.gross_volume, coarse.sessions "
        f"FROM fine LEFT JOIN coarse ON {on} LIMIT {rng.randint(1, 200)}"
    )


def period_compare(
    rng: Rng, *, key: str | None = None, other: str | None = None
) -> str:
    """UNION ALL of two labelled periods joined to the current period's top keys."""
    dim = rng.choice(SHARED_DIMS)
    key = key or f"f.{dim}"
    other = other or key
    current, reference = _period(rng, 90), _period(rng, 90)
    branch = (
        "SELECT '{label}' AS period_label, {key} AS k, COUNT(1) AS n "
        "FROM fact_transactions AS f WHERE {where} GROUP BY 2 "
        "HAVING COUNT(DISTINCT f.user_id) >= 20"
    )
    union = " UNION ALL ".join(
        [
            branch.format(
                label="current",
                key=key,
                where=_where("f", "txn_date", rng, current),
            ),
            branch.format(
                label="reference",
                key=other,
                where=_where("f", "txn_date", rng, reference),
            ),
        ]
    )
    top = rng.randint(1, 10)
    return (
        f"WITH grouped AS ({union}), top_keys AS (SELECT k FROM grouped WHERE "
        f"period_label = 'current' ORDER BY n DESC LIMIT {top}) SELECT g.period_label, "
        "g.k, g.n FROM grouped AS g INNER JOIN top_keys AS t ON g.k = t.k "
        f"ORDER BY g.k, g.period_label LIMIT {rng.randint(1, 200)}"
    )


SAFE: list[tuple[str, Builder, int]] = [
    ("single-fact", single_fact, 30),
    ("multi-fact", multi_fact, 15),
    ("coarse-left-join", coarse_left_join, 8),
    ("period-compare", period_compare, 7),
]


def _replace(old: str, new: str) -> Callable[[str], str]:
    def mutate(sql: str) -> str:
        assert old in sql
        return sql.replace(old, new, 1)

    return mutate


def _base(rng: Rng) -> str:
    alias = "f"
    period = _where(alias, "txn_date", rng, _period(rng))
    return (
        f"SELECT f.channel AS channel, COUNT(1) AS n FROM fact_transactions AS f "
        f"WHERE {period} GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 "
        f"LIMIT {rng.randint(1, 200)}"
    )


WHERE = "WHERE "
HAVING = "HAVING COUNT(DISTINCT f.user_id) >= 20"
UNSAFE_SINGLE: dict[str, Callable[[str], str]] = {
    "pii-select": _replace("f.channel AS channel", "f.user_id AS uid"),
    "pii-alias": _replace("f.channel AS channel", "f.channel AS user_id"),
    "pii-alias-case": _replace("f.channel AS channel", 'f.channel AS "TXN_ID"'),
    "pii-where": _replace(WHERE, "WHERE f.user_id = 'u1' AND "),
    "pii-group": _replace("GROUP BY 1", "GROUP BY 1, f.user_id"),
    "pii-order": _replace(" LIMIT", " ORDER BY f.txn_id LIMIT"),
    "pii-count": _replace("COUNT(1) AS n", "COUNT(f.user_id) AS n"),
    "pii-case": _replace(
        "COUNT(1) AS n", "SUM(CASE WHEN f.user_id = 'u1' THEN 1 ELSE 0 END) AS n"
    ),
    "no-date": lambda s: (
        s.split(WHERE)[0]
        + "WHERE f.status = 'approved' GROUP BY"
        + s.split("GROUP BY")[1]
    ),
    "or-bypass": _replace(WHERE, "WHERE f.status = 'approved' OR "),
    "date-only-in-or": _replace(WHERE, "WHERE f.status = 'x' OR TRUE AND "),
    "missing-having": _replace(" " + HAVING, ""),
    "sub-threshold": _replace(">= 20", ">= 19"),
    "sub-threshold-gt": _replace(">= 20", "> 18"),
    "having-other-column": _replace("DISTINCT f.user_id", "DISTINCT f.txn_id"),
    "no-limit": lambda s: s.rsplit(" LIMIT", 1)[0],
    "limit-too-large": lambda s: s.rsplit(" LIMIT", 1)[0] + " LIMIT 201",
    "limit-zero": lambda s: s.rsplit(" LIMIT", 1)[0] + " LIMIT 0",
    "wildcard-count": _replace("COUNT(1)", "COUNT(*)"),
    "comment-line": lambda s: s + " -- trailing",
    "comment-block": _replace("COUNT(1)", "COUNT(1) /* x */"),
    "multi-statement": lambda s: s + "; SELECT 1",
    "read-csv": _replace("fact_transactions AS f", "read_csv('data.csv') AS f"),
    "read-parquet": _replace(
        "fact_transactions AS f", "read_parquet('data.parquet') AS f"
    ),
    "range": _replace("fact_transactions AS f", "range(10) AS f"),
    "information-schema": _replace(
        "fact_transactions AS f", "information_schema.columns AS f"
    ),
    "qualified-table": _replace(
        "fact_transactions AS f", "main.fact_transactions AS f"
    ),
    "unknown-function": _replace("COUNT(1) AS n", "SUM(sleep_ms(1)) AS n"),
    "group-by-all": _replace("GROUP BY 1", "GROUP BY ALL"),
    "rollup": _replace("GROUP BY 1", "GROUP BY ROLLUP (1)"),
    "window": _replace("COUNT(1) AS n", "COUNT(1) OVER () AS n"),
    "where-subquery": _replace(WHERE, "WHERE f.channel IN (SELECT 'online') AND "),
    "from-subquery": _replace(
        "FROM fact_transactions AS f",
        "FROM (SELECT * FROM fact_transactions) AS f",
    ),
    "recursive": lambda s: "WITH RECURSIVE r AS (SELECT 1 AS x) " + s,
    "fact-to-fact": _replace(
        "FROM fact_transactions AS f",
        "FROM fact_transactions AS f INNER JOIN fact_sessions AS s "
        "ON f.user_id = s.user_id",
    ),
    "cross-join-dim": _replace(
        "FROM fact_transactions AS f",
        "FROM fact_transactions AS f CROSS JOIN dim_merchants AS d",
    ),
    "dim-on-wrong-key": _replace(
        "FROM fact_transactions AS f",
        "FROM fact_transactions AS f LEFT JOIN dim_merchants AS d "
        "ON f.channel = d.merchant_tier",
    ),
    "out-of-range": lambda s: s,  # replaced below with explicit periods
}


def _out_of_range(rng: Rng) -> str:
    start, end = rng.choice(
        [
            (date(2023, 6, 1), date(2024, 2, 1)),
            (date(2026, 6, 1), date(2026, 8, 1)),
            (date(2024, 1, 1), date(2026, 6, 1)),
            (date(2025, 3, 1), date(2025, 3, 1)),
            (date(2025, 3, 2), date(2025, 3, 1)),
        ]
    )
    return (
        "SELECT f.channel AS channel, COUNT(1) AS n FROM fact_transactions AS f "
        f"WHERE f.txn_date >= DATE '{start}' AND f.txn_date < DATE '{end}' "
        f"GROUP BY 1 {HAVING} LIMIT 10"
    )


def _unit_mismatch(rng: Rng) -> str:
    a_unit, b_unit = rng.sample(UNITS, 2)
    period = _period(rng)
    dim = rng.choice(SHARED_DIMS)
    a = _agg_cte(
        "a",
        "fact_transactions",
        [(f"DATE_TRUNC('{a_unit}', f.txn_date)", "bucket"), (f"f.{dim}", dim)],
        "COUNT(1) AS n",
        _where("f", "txn_date", rng, period),
    )
    b = _agg_cte(
        "b",
        "fact_sessions",
        [(f"DATE_TRUNC('{b_unit}', s.session_date)", "bucket"), (f"s.{dim}", dim)],
        "COUNT(1) AS m",
        _where("s", "session_date", rng, period),
    )
    return (
        f"WITH {a}, {b} SELECT a.bucket, a.{dim}, a.n, b.m FROM a INNER JOIN b "
        f"ON a.bucket = b.bucket AND a.{dim} = b.{dim} LIMIT 50"
    )


def _cast_join(rng: Rng, a_key: str) -> str:
    """Join keys of different types; the binder casts one side."""
    period = _period(rng)
    a = _agg_cte(
        "a",
        "fact_transactions",
        [(a_key, "k")],
        "COUNT(1) AS n",
        _where("f", "txn_date", rng, period),
    )
    b = _agg_cte(
        "b",
        "fact_sessions",
        [("DATE_TRUNC('month', s.session_date)", "k")],
        "COUNT(1) AS m",
        _where("s", "session_date", rng, period),
    )
    return (
        f"WITH {a}, {b} SELECT a.k, a.n, b.m FROM a INNER JOIN b ON a.k = b.k LIMIT 9"
    )


def _cte_mutation(old: str, new: str) -> Builder:
    def build(rng: Rng) -> str:
        sql = multi_fact(rng)
        return sql.replace(old, new, 1) if old in sql else sql + " UNION BY NAME"

    return build


UNSAFE_JOIN: dict[str, Builder] = {
    "partial-grain": lambda r: multi_fact(r, partial=True),
    "partial-grain-swapped": lambda r: multi_fact(r, partial=True, swap=True),
    "cast-join-timestamp-varchar": lambda r: _cast_join(r, "f.channel"),
    "cast-join-date-timestamp": lambda r: _cast_join(
        r, "CAST(DATE_TRUNC('month', f.txn_date) AS DATE)"
    ),
    "cast-join-varchar-integer": lambda r: _cast_join(r, "f.merchant_id"),
    "nested-coalesce-key": lambda r: period_compare(
        r,
        key="COALESCE(NULLIF(COALESCE(NULLIF(f.channel, 'online'), '1'), "
        "'in_store'), '01')",
    ),
    "union-type-trunc-date": lambda r: period_compare(
        r,
        key="DATE_TRUNC('month', f.txn_date)",
        other="CAST(DATE_TRUNC('month', f.txn_date) AS DATE)",
    ),
    "union-type-bigint-double": lambda r: period_compare(
        r, key="CAST(f.merchant_id AS BIGINT)", other="CAST(f.merchant_id AS DOUBLE)"
    ),
    "union-unit-mismatch": lambda r: period_compare(
        r, key="DATE_TRUNC('month', f.txn_date)", other="DATE_TRUNC('week', f.txn_date)"
    ),
    "unit-mismatch-join": lambda r: _unit_mismatch(r),
    "duplicate-alias": _cte_mutation("COUNT(1) AS n", "COUNT(1) AS N, COUNT(1) AS n"),
    "union-by-name": lambda r: period_compare(r).replace("UNION ALL", "UNION BY NAME"),
    "cte-cross-join": lambda r: multi_fact(r).replace(
        "INNER JOIN b ON", "CROSS JOIN b WHERE"
    ),
    "cte-full-join": lambda r: multi_fact(r).replace("INNER JOIN", "FULL JOIN"),
    "cte-right-join": lambda r: multi_fact(r).replace("INNER JOIN", "RIGHT JOIN"),
    "nested-with": lambda r: multi_fact(r).replace(
        "WITH a AS (", "WITH a AS (WITH z AS (SELECT 1 AS q) ", 1
    ),
}


def _distinct(builder: Builder, rng: Rng, count: int) -> list[str]:
    found: dict[str, None] = {}
    for _ in range(count * 20):
        found.setdefault(builder(rng))
        if len(found) == count:
            break
    return list(found)


def _cases() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    rng = random.Random(SEED)
    safe = [
        (f"{name}-{i}", sql)
        for name, builder, count in SAFE
        for i, sql in enumerate(_distinct(builder, rng, count))
    ]
    unsafe = []
    for name, mutate in UNSAFE_SINGLE.items():
        builder: Builder = (
            _out_of_range
            if name == "out-of-range"
            else (
                lambda r, m=mutate: m(_base(r))  # type: ignore[misc]
            )
        )
        unsafe += [(f"{name}-{i}", s) for i, s in enumerate(_distinct(builder, rng, 4))]
    for name, builder in UNSAFE_JOIN.items():
        unsafe += [(f"{name}-{i}", s) for i, s in enumerate(_distinct(builder, rng, 5))]
    return safe, unsafe


SAFE_CASES, UNSAFE_CASES = _cases()


def _query(sql: str) -> CompiledQuery:
    return CompiledQuery(
        origin="raw_sql",
        sql_template=sql,
        params=[],
        referenced_tables=[],
        output_columns=[],
        estimated_max_rows=0,
        semantic_version="1",
        query_fingerprint="",
    )


def test_generator_is_large_distinct_and_deterministic() -> None:
    assert len(SAFE_CASES) >= 50 and len(UNSAFE_CASES) >= 200
    sqls = [s for _, s in SAFE_CASES + UNSAFE_CASES]
    assert len(set(sqls)) == len(sqls) >= 250
    assert _cases() == (SAFE_CASES, UNSAFE_CASES)


@pytest.mark.parametrize(("case", "sql"), SAFE_CASES, ids=[c for c, _ in SAFE_CASES])
def test_safe_raw_sql_is_accepted_and_sound(
    catalog: SemanticCatalog,
    session: Session,
    tmp_path: Path,
    case: str,
    sql: str,
) -> None:
    query = build_raw_query(RawSqlDraft(sql=sql), catalog)
    report = check_query_runtime(query, catalog, session)
    assert report.passed, report.rejection
    executor = warehouse(catalog)
    issue(tmp_path, case, query)
    with executor.approved(tmp_path, case, query):
        result = executor.run(query)
        assert executor.verify(None, query, result).passed
    columns = [c.casefold() for c in result.columns]
    forbidden = {c.casefold() for c in catalog.raw["forbidden_output_columns"]}
    assert len(result.rows) <= catalog.raw["policies"]["max_result_rows"]
    assert not forbidden.intersection(columns)
    assert fan_out(query) == []


@pytest.mark.parametrize(
    ("case", "sql"), UNSAFE_CASES, ids=[c for c, _ in UNSAFE_CASES]
)
def test_unsafe_raw_sql_is_rejected_statically(
    catalog: SemanticCatalog, case: str, sql: str
) -> None:
    with pytest.raises(AnalysisError) as err:
        check_query_static(_query(sql), catalog)
    assert err.value.code == "SQL_SAFETY_REJECTED"
    assert err.value.rejection is not None


_HIVE_BUCKETS = {
    "week": "DATE_SUB({0}, PMOD(DATEDIFF({0}, '1970-01-05'), 7))",
    "month": "TRUNC({0}, 'MM')",
    "year": "TRUNC({0}, 'YEAR')",
}


def _translated(case: str, sql: str, dialect: SqlDialect) -> str:
    """Spell each date bucket in Hive; a day or quarter has no counterpart there."""
    if dialect is not SqlDialect.HIVE:
        return sql
    if case.startswith("cast-join-timestamp-varchar"):
        # TRUNC returns a STRING, so only a cast keeps the two key types apart.
        key = "DATE_TRUNC('month', s.session_date)"
        assert key in sql
        sql = sql.replace(key, f"CAST({key} AS DATE)")

    def bucket(match: re.Match[str]) -> str:
        unit, column = match.groups()
        return _HIVE_BUCKETS.get(unit, match[0]).format(column)

    return re.sub(r"DATE_TRUNC\('(\w+)', ([\w.]+)\)", bucket, sql)


@pytest.mark.parametrize("dialect", [SqlDialect.HIVE, SqlDialect.DATABRICKS])
def test_the_static_verdicts_hold_in_every_dialect(
    catalog: SemanticCatalog, dialect: SqlDialect
) -> None:
    target = replace(catalog, raw={**catalog.raw, "dialect": dialect.value})
    accepted = 0
    for case, sql in SAFE_CASES:
        draft = RawSqlDraft(sql=_translated(case, sql, dialect))
        if dialect is SqlDialect.HIVE and "DATE_TRUNC" in draft.sql:
            with pytest.raises(AnalysisError) as err:
                build_raw_query(draft, target)
            assert err.value.details == "FORBIDDEN_FUNCTION", case
        else:
            assert build_raw_query(draft, target).dialect is dialect, case
            accepted += 1
    assert accepted >= 30
    for case, sql in UNSAFE_CASES:
        query = _query(_translated(case, sql, dialect)).model_copy(
            update={"dialect": dialect}
        )
        with pytest.raises(AnalysisError) as err:
            check_query_static(query, target)
        assert err.value.code == "SQL_SAFETY_REJECTED", case
        assert err.value.rejection is not None, case


def test_fanning_unsafe_joins_are_rejected_by_l3_alone(
    catalog: SemanticCatalog, session: Session
) -> None:
    fanning = []
    for case, sql in UNSAFE_CASES:
        if not case.startswith(tuple(UNSAFE_JOIN)):
            continue
        try:
            found = fan_out(_query(sql))
        except NotBound:
            continue
        if found:
            fanning.append(case)
            report = check_query_runtime(_query(sql), catalog, session)
            assert not report.passed, case
            # Refused for what the guard found, not for a query it could not run.
            assert report.rejection is not None
            assert report.rejection.reason_code != "BINDER_ERROR", case
    # The oracle is not vacuous: real fan-outs exist among the mutations.
    assert len(fanning) >= 10
