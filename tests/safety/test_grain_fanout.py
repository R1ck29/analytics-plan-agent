"""Differential S19 check: every query the gate accepts joins without fan-out.

Legitimate compiler output and structural mutations of it (positional swaps
across UNION branches, GROUP BY modifiers, nested WITH, aliasing, shadowing,
duplicate names, BY NAME, literal projections) are all put to the gate. Each
accepted query is then executed: every join between two CTEs must return at
most as many rows as its left relation, i.e. each left row matches at most
one row on the right. Known bypasses are pinned to their exact error codes.
"""

from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import AnalysisPlan, CompiledQuery, SqlParameter
from analytics_plan_agent.execution.duckdb_executor import DuckDBExecutor, connect
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.compiler import compile_query
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_l3 import _plan_checks, check_query_runtime
from analytics_plan_agent.sql.safety import check_query

DB = Path("data/generated/ci_small.duckdb")


@pytest.fixture(scope="module")
def db_path(request: pytest.FixtureRequest) -> Path:
    return DB if DB.exists() else request.getfixturevalue("small_db")


@pytest.fixture(scope="module")
def db(db_path: Path, catalog: SemanticCatalog) -> Iterator[duckdb.DuckDBPyConnection]:
    """The oracle's own connection, for queries the gate would refuse.

    A failed query aborts the transaction of an executor's snapshot, so the
    two never share a connection.
    """
    with connect(db_path, catalog) as connection:
        yield connection


@pytest.fixture
def executor(db_path: Path, catalog: SemanticCatalog) -> Iterator[DuckDBExecutor]:
    executor = DuckDBExecutor(db_path, catalog)
    with executor.snapshot():
        yield executor


def _literal(param: SqlParameter) -> str:
    value = param.value
    if isinstance(value, date):
        return f"DATE '{value.isoformat()}'"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, Decimal)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def _inline(query: CompiledQuery) -> exp.Select:
    parts = query.sql_template.split("?")
    assert len(parts) == len(query.params) + 1
    sql = parts[0] + "".join(
        _literal(p) + rest for p, rest in zip(query.params, parts[1:], strict=True)
    )
    return sqlglot.parse_one(sql, read="duckdb", into=exp.Select)


def _count(con: duckdb.DuckDBPyConnection, query: exp.Select) -> int:
    row = con.execute(query.sql(dialect="duckdb")).fetchone()
    assert row is not None
    return int(row[0])


def _keys(select: exp.Select, left: str) -> tuple[list[str], list[str]]:
    lhs, rhs = [], []
    on = select.args["joins"][0].args.get("on")
    for term in on.find_all(exp.EQ) if on else []:
        a, b = term.this, term.expression
        if a.table != left:
            a, b = b, a
        lhs.append(a.name)
        rhs.append(b.name)
    return lhs, rhs


def _inventory(
    con: duckdb.DuckDBPyConnection,
    relation: exp.Expression,
    keys: list[str],
    ctes: exp.With | None,
) -> tuple[int, int]:
    alias = relation.alias_or_name
    distinct = ", ".join(["1", *(f'"{alias}"."{k}"' for k in keys)])
    probe = exp.select("COUNT(1)").from_(relation.copy())
    probe.set("with_", ctes.copy() if ctes else None)
    distinct_probe = probe.copy()
    distinct_probe.set(
        "expressions", [sqlglot.parse_one(f"COUNT(DISTINCT ({distinct}))")]
    )
    return _count(con, probe), _count(con, distinct_probe)


def _right_filters_left(select: exp.Select, ctes: exp.With | None) -> bool:
    """LEFT JOIN, or the right side is a LIMITed key projection of the left."""
    join = select.args["joins"][0]
    if join.side == "LEFT":
        return True
    left = select.args["from_"].this.name
    right = join.this.name
    body = next(
        (c.this for c in (ctes.expressions if ctes else []) if c.alias == right), None
    )
    return (
        isinstance(body, exp.Select)
        and bool(body.args.get("limit"))
        and body.args["from_"].this.name == left
        and not body.args.get("joins")
    )


def fan_out(con: duckdb.DuckDBPyConnection, query: CompiledQuery) -> list[str]:
    """Return every CTE-to-CTE join that can multiply rows of either input.

    A right-filtering join (LEFT, or top keys of the left relation) may return
    at most one row per left row and needs unique right keys. An equal-grain
    INNER join must be unique on both sides and return at most min(left, right).
    """
    tree = _inline(query)
    ctes = tree.args.get("with_")
    found = []
    for scope in traverse_scope(tree):
        select = scope.expression
        if not isinstance(select, exp.Select) or not select.args.get("joins"):
            continue
        if not all(isinstance(s, Scope) for _, s in scope.selected_sources.values()):
            continue
        joined = select.copy()
        for key in ("where", "group", "having", "order", "limit", "distinct"):
            joined.set(key, None)
        joined.set("expressions", [exp.Count(this=exp.Literal.number(1))])
        joined.set("with_", ctes.copy() if ctes else None)
        left = select.args["from_"].this
        right = select.args["joins"][0].this
        lkeys, rkeys = _keys(select, left.alias_or_name)
        n_joined = _count(con, joined)
        n_left, d_left = _inventory(con, left, lkeys, ctes)
        n_right, d_right = _inventory(con, right, rkeys, ctes)
        if _right_filters_left(select, ctes):
            bad = n_joined > n_left or n_right != d_right
        else:
            bad = (
                n_joined > min(n_left, n_right)
                or n_left != d_left
                or n_right != d_right
            )
        if bad:
            found.append(
                f"{select.sql(dialect='duckdb')[:80]}: joined={n_joined} "
                f"left={n_left}/{d_left} right={n_right}/{d_right}"
            )
    return found


def _plan(intent: str, metric: str, dimensions: list[str]) -> AnalysisPlan:
    compare = intent == "period_compare"
    return AnalysisPlan.model_validate(
        {
            "schema_version": "1.0",
            "status": "ready",
            "intent": intent,
            "metrics": [metric],
            "dimensions": dimensions,
            "primary_period": {"start": "2026-04-01", "end_exclusive": "2026-07-01"},
            "comparison_period": {"start": "2025-04-01", "end_exclusive": "2025-07-01"}
            if compare
            else None,
            "filters": [
                {"dimension": "merchant_tier", "operator": "eq", "values": ["smb"]}
            ],
            "sort": {"metric": metric, "direction": "desc"} if compare else None,
            "top_n": 2 if compare else None,
            "clarification_question": None,
            "clarification_options": [],
            "unsupported_reason": None,
            "interpretation_note": "Synthetic totals.",
        }
    )


PLANS = {
    f"{intent}-{metric}-{len(dims)}": _plan(intent, metric, dims)
    for intent, dims in [
        ("summary", []),
        ("breakdown", ["channel", "region"]),
        ("trend", ["week", "channel"]),
        ("period_compare", ["channel"]),
        ("period_compare", ["channel", "region"]),
    ]
    for metric in ["conversion_rate", "transactions", "gross_volume"]
}

Mutation = Callable[[exp.Select], None]


def _unions(tree: exp.Select) -> list[exp.Union]:
    return list(tree.find_all(exp.Union))


def _branches(tree: exp.Select) -> list[exp.Select]:
    """Aggregation branches: SELECTs that are operands of a UNION."""
    return [
        s
        for u in _unions(tree)
        for s in (u.this, u.expression)
        if isinstance(s, exp.Select)
    ]


def _aggregations(tree: exp.Select) -> list[exp.Select]:
    return [
        s
        for s in tree.find_all(exp.Select)
        if any(p.find(exp.AggFunc) for p in s.expressions) and s is not tree
    ]


def _passthroughs(tree: exp.Select) -> list[exp.Select]:
    return [
        cte.this
        for cte in tree.ctes
        if isinstance(cte.this, exp.Select)
        and not any(p.find(exp.AggFunc) for p in cte.this.expressions)
    ]


def _swap(select: exp.Select, i: int, j: int, regroup: bool) -> None:
    items = list(select.expressions)
    if max(i, j) >= len(items):
        return
    items[i], items[j] = items[j], items[i]
    select.set("expressions", [p.copy() for p in items])
    group = select.args.get("group")
    if regroup and group:
        swap = {str(i + 1): str(j + 1), str(j + 1): str(i + 1)}
        group.set(
            "expressions",
            [exp.Literal.number(swap.get(k.name, k.name)) for k in group.expressions],
        )


def swap_second_branch(i: int, j: int, regroup: bool) -> Mutation:
    def mutate(tree: exp.Select) -> None:
        for union in _unions(tree):
            if isinstance(union.expression, exp.Select):
                _swap(union.expression, i, j, regroup)

    return mutate


def pad_misalign(tree: exp.Select) -> None:
    """Shift the first key one position right in the second UNION branch only.

    Each branch still groups by its own key, but DuckDB aligns by position, so
    the output key column holds the constant pad for every second-branch row.
    """
    for union in _unions(tree):
        for branch, at in ((union.this, 2), (union.expression, 1)):
            if not isinstance(branch, exp.Select) or not branch.args.get("group"):
                return
            items = list(branch.expressions)
            items.insert(at, exp.alias_(exp.Literal.string("x"), "pad"))
            branch.set("expressions", items)
            group = branch.args["group"]
            group.set(
                "expressions",
                [
                    exp.Literal.number(int(k.name) + (int(k.name) > at))
                    for k in group.expressions
                ],
            )


def swap_all_branches(tree: exp.Select) -> None:
    for select in _aggregations(tree):
        _swap(select, 1, len(select.expressions) - 1, True)


def set_group(make: Callable[[exp.Group], exp.Group]) -> Mutation:
    def mutate(tree: exp.Select) -> None:
        for group in list(tree.find_all(exp.Group)):
            group.replace(make(group.copy()))

    return mutate


def group_by_name(tree: exp.Select) -> None:
    for select in _aggregations(tree):
        group = select.args.get("group")
        if group:
            names = [p.alias_or_name for p in select.expressions]
            group.set(
                "expressions",
                [exp.column(names[int(k.name) - 1]) for k in group.expressions],
            )


def nest_with(tree: exp.Select) -> None:
    for cte in tree.ctes:
        body = cte.this
        first = body if isinstance(body, exp.Select) else body.find(exp.Select)
        if first is None or not any(p.find(exp.AggFunc) for p in first.expressions):
            continue
        names = [p.alias_or_name for p in first.expressions]
        inner = f"inner_{cte.alias}"
        wrapped = exp.select(*[f"{inner}.{n} AS {n}" for n in names]).from_(inner)
        wrapped.set(
            "with_",
            exp.With(
                expressions=[
                    exp.CTE(
                        this=body.copy(),
                        alias=exp.TableAlias(this=exp.to_identifier(inner)),
                    )
                ]
            ),
        )
        cte.set("this", wrapped)


def set_union(**args: object) -> Mutation:
    def mutate(tree: exp.Select) -> None:
        for union in _unions(tree):
            for key, value in args.items():
                union.set(key, value)

    return mutate


def replace_union(kind: type[exp.SetOperation]) -> Mutation:
    def mutate(tree: exp.Select) -> None:
        for union in _unions(tree):
            union.replace(
                kind(
                    this=union.this.copy(),
                    expression=union.expression.copy(),
                    distinct=False,
                )
            )

    return mutate


def realias_second_branch(position: int, alias: exp.Identifier) -> Mutation:
    def mutate(tree: exp.Select) -> None:
        for union in _unions(tree):
            branch = union.expression
            if isinstance(branch, exp.Select) and position < len(branch.expressions):
                item = branch.expressions[position]
                branch.expressions[position] = exp.alias_(item.unalias().copy(), alias)

    return mutate


def shadow(literal: str, position: int) -> Mutation:
    def mutate(tree: exp.Select) -> None:
        for select in _passthroughs(tree):
            names = [p.alias_or_name for p in select.expressions]
            if position < len(names):
                shadowing = exp.alias_(exp.Literal.string(literal), names[position])
                select.set("expressions", [shadowing, *select.expressions])

    return mutate


def duplicate_metric_alias(tree: exp.Select) -> None:
    for select in _aggregations(tree):
        if len(select.expressions) > 2:
            target = select.expressions[1].alias_or_name
            last = select.expressions[-1]
            select.expressions[-1] = exp.alias_(last.unalias().copy(), target)


def unaliased_label(tree: exp.Select) -> None:
    for select in _aggregations(tree):
        select.expressions[0] = exp.Literal.string("period_label")


def literal_passthrough_label(tree: exp.Select) -> None:
    for select in _passthroughs(tree):
        for i, p in enumerate(select.expressions):
            if p.alias_or_name == "period_label":
                select.expressions[i] = exp.alias_(
                    exp.Literal.string("current"), "period_label"
                )


def repeat_label(tree: exp.Select) -> None:
    for select in _branches(tree):
        select.expressions[0] = exp.alias_(
            exp.Literal.string("current"), "period_label"
        )


def column_label(tree: exp.Select) -> None:
    for select in _aggregations(tree):
        if len(select.expressions) > 2:
            dim = select.expressions[1].unalias().copy()
            select.expressions[0] = exp.alias_(dim, "period_label")


def drop_group(tree: exp.Select) -> None:
    for select in _aggregations(tree):
        select.set("group", None)


MUTATIONS: dict[str, Mutation] = {
    "identity": lambda tree: None,
    "swap-union-label-key": swap_second_branch(0, 1, False),
    "swap-union-key-metric": swap_second_branch(1, 2, False),
    "swap-union-key-metric-regroup": swap_second_branch(1, 2, True),
    "swap-all-branches-regroup": swap_all_branches,
    "pad-misalign": pad_misalign,
    "group-by-all": set_group(lambda g: exp.Group(all=True)),
    "group-by-rollup": set_group(
        lambda g: exp.Group(rollup=[exp.Rollup(expressions=g.expressions)])
    ),
    "group-by-cube": set_group(
        lambda g: exp.Group(cube=[exp.Cube(expressions=g.expressions)])
    ),
    "group-by-totals": set_group(
        lambda g: exp.Group(expressions=g.expressions, totals=True)
    ),
    "group-by-name": group_by_name,
    "drop-group": drop_group,
    "nested-with": nest_with,
    "union-by-name": set_union(by_name=True),
    "union-distinct": set_union(distinct=True),
    "intersect": replace_union(exp.Intersect),
    "except": replace_union(exp.Except),
    "alias-rename-key": realias_second_branch(1, exp.to_identifier("other")),
    "alias-upper-quoted-key": realias_second_branch(
        1, exp.to_identifier("CHANNEL", quoted=True)
    ),
    "shadow-label": shadow("current", 0),
    "shadow-key": shadow("x", 1),
    "duplicate-name": duplicate_metric_alias,
    "unaliased-literal": unaliased_label,
    "literal-passthrough-label": literal_passthrough_label,
    "repeated-label": repeat_label,
    "column-label": column_label,
}


def mutants(catalog: SemanticCatalog) -> Iterator[tuple[str, CompiledQuery]]:
    for plan_id, plan in PLANS.items():
        legit = compile_query(plan, catalog)
        original = sqlglot.parse_one(legit.sql_template, read="trino")
        for name, mutate in MUTATIONS.items():
            tree = original.copy()
            assert isinstance(tree, exp.Select)
            mutate(tree)
            if name != "identity" and tree == original:
                continue
            sql = tree.sql(dialect="trino")
            yield f"{plan_id}/{name}", legit.model_copy(update={"sql_template": sql})


def _verdict(query: CompiledQuery, catalog: SemanticCatalog) -> str | None:
    try:
        check_query(query, catalog)
    except AnalysisError as err:
        assert err.code == "SQL_SAFETY_REJECTED"
        return err.details
    return None


def test_accepted_queries_never_fan_out(
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection
) -> None:
    accepted: list[str] = []
    rejected: list[str] = []
    violations: list[str] = []
    probed = 0
    for case, query in mutants(catalog):
        if _verdict(query, catalog) is not None:
            rejected.append(case)
            continue
        accepted.append(case)
        try:
            found = fan_out(db, query)
        except duckdb.Error:
            # A query DuckDB cannot bind returns no rows at all.
            assert not case.endswith("/identity"), case
            continue
        probed += 1
        violations += [f"{case}: {f}" for f in found]
    assert violations == []
    # Every compiler output is accepted and executes; the oracle is not vacuous.
    assert {c for c in accepted if c.endswith("/identity")} == {
        f"{p}/identity" for p in PLANS
    }
    assert len(accepted) > len(PLANS) and probed >= len(PLANS)
    assert len(rejected) > len(PLANS)


JOINED_PLANS = [p for p in PLANS if p.startswith(("period_compare", "summary-conv"))]


@pytest.mark.parametrize(
    "mutation",
    [
        "swap-union-label-key",
        "swap-union-key-metric",
        "pad-misalign",
        "group-by-all",
        "group-by-rollup",
        "group-by-cube",
        "group-by-totals",
        "nested-with",
        "union-by-name",
        "intersect",
        "except",
        "shadow-label",
        "shadow-key",
        "duplicate-name",
        "unaliased-literal",
        "repeated-label",
        "column-label",
    ],
)
def test_unsafe_mutations_rejected_on_joined_grain(
    catalog: SemanticCatalog, mutation: str
) -> None:
    # Multi-fact and top-key plans join CTEs on their grain; every mutation
    # that obscures that grain must be refused before execution. Pass-through
    # shadowing only matters where the shadowed CTE feeds a join (top keys).
    plans = [
        p
        for p in JOINED_PLANS
        if not mutation.startswith("shadow") or p.startswith("period_compare")
    ]
    joined = [
        q
        for case, q in mutants(catalog)
        if case.endswith("/" + mutation) and case.split("/")[0] in plans
    ]
    assert joined
    for query in joined:
        assert _verdict(query, catalog) is not None, query.sql_template


START = SqlParameter(kind="date", source="period", value=date(2025, 1, 1))
END = SqlParameter(kind="date", source="period", value=date(2025, 2, 1))
LIMIT = SqlParameter(kind="integer", source="limit", value=200)
MIN_GROUP = SqlParameter(kind="integer", source="policy", value=20)
SCAN = [START, END, MIN_GROUP]
TXN = "FROM fact_transactions AS f WHERE f.txn_date >= ? AND f.txn_date < ?"
SES = "FROM fact_sessions AS s WHERE s.session_date >= ? AND s.session_date < ?"
TH = "HAVING COUNT(DISTINCT f.user_id) >= ?"
SH = "HAVING COUNT(DISTINCT s.user_id) >= ?"

# (id, SQL, params, exact detail, fans out when executed unchecked)
REPROS = [
    (
        "R1-partial-grain-top-keys",
        (
            "WITH a AS (SELECT 'current' AS period_label, f.channel, f.region, "
            f"COUNT(1) AS n {TXN} GROUP BY 2, 3 {TH}), b AS (SELECT channel FROM a "
            "WHERE period_label = 'current' LIMIT ?) SELECT a.channel, a.region, a.n "
            "FROM a INNER JOIN b ON a.channel = b.channel LIMIT ?"
        ),
        SCAN + [LIMIT, LIMIT],
        "UNSAFE_JOIN",
        True,
    ),
    (
        "R1-recursive",
        (
            "WITH RECURSIVE r AS (SELECT 1 AS x UNION ALL SELECT x FROM r) "
            "SELECT x FROM r LIMIT ?"
        ),
        [LIMIT],
        "NON_SELECT_STATEMENT",
        False,
    ),
    (
        "R2-dup-alias",
        (
            "WITH a AS (SELECT 'current' AS period_label, f.channel AS period_label, "
            f"COUNT(1) AS n {TXN} GROUP BY 2 {TH}), b AS (SELECT 'current' AS "
            f"period_label, s.channel AS period_label, COUNT(1) AS m {SES} GROUP BY 2 "
            f"{SH}) SELECT a.n, b.m FROM a INNER JOIN b ON a.period_label = "
            "b.period_label LIMIT ?"
        ),
        SCAN + SCAN + [LIMIT],
        "UNSAFE_JOIN",
        False,
    ),
    (
        "R2-case-alias",
        (
            "WITH a AS (SELECT 'current' AS period_label, f.channel AS channel, "
            f'f.region AS "CHANNEL", COUNT(1) AS n {TXN} GROUP BY 2, 3 {TH}), '
            "b AS (SELECT 'current' AS period_label, s.channel AS channel, "
            f's.region AS "CHANNEL", COUNT(1) AS m {SES} GROUP BY 2, 3 {SH}) '
            "SELECT a.channel, a.n, b.m FROM a INNER JOIN b ON a.period_label = "
            'b.period_label AND a.channel = b.channel AND a."CHANNEL" = b."CHANNEL" '
            "LIMIT ?"
        ),
        SCAN + SCAN + [LIMIT],
        "UNSAFE_JOIN",
        False,
    ),
    (
        "R2-shadow-top-keys",
        (
            "WITH a AS (SELECT 'current' AS period_label, f.channel AS channel, "
            f"COUNT(1) AS n {TXN} GROUP BY 2 {TH} UNION ALL SELECT 'reference' AS "
            f"period_label, f.channel AS channel, COUNT(1) AS n {TXN} GROUP BY 2 {TH}), "
            "m AS (SELECT 'current' AS period_label, a.period_label AS period_label, "
            "a.channel AS channel, a.n AS n FROM a), k AS (SELECT channel FROM m "
            "WHERE period_label = 'current' LIMIT ?) SELECT m.channel, m.n FROM m "
            "INNER JOIN k ON m.channel = k.channel LIMIT ?"
        ),
        SCAN + SCAN + [LIMIT, LIMIT],
        "UNSAFE_JOIN",
        False,
    ),
    (
        "R3-union-swap-grouped",
        (
            "WITH a AS (SELECT 'current' AS period_label, f.channel AS channel, "
            f"'x' AS pad, COUNT(1) AS n {TXN} GROUP BY 2 {TH} UNION ALL SELECT "
            f"'reference' AS period_label, 'x' AS pad, f.channel AS channel, COUNT(1) "
            f"AS n {TXN} GROUP BY 3 {TH}), b AS (SELECT 'current' AS period_label, "
            f"s.channel AS channel, 'x' AS pad, COUNT(1) AS m {SES} GROUP BY 2 {SH} "
            "UNION ALL SELECT 'reference' AS period_label, 'x' AS pad, s.channel AS "
            f"channel, COUNT(1) AS m {SES} GROUP BY 3 {SH}) SELECT a.period_label, "
            "a.channel, a.n, b.m FROM a INNER JOIN b ON a.period_label = "
            "b.period_label AND a.channel = b.channel LIMIT ?"
        ),
        SCAN * 4 + [LIMIT],
        "UNSAFE_JOIN",
        True,
    ),
    (
        "R3-union-swap-label",
        (
            "WITH a AS (SELECT 'current' AS period_label, 'x' AS pad, COUNT(1) AS n "
            f"{TXN} UNION ALL SELECT 'current' AS pad, 'reference' AS period_label, "
            f"COUNT(1) AS n {TXN}), b AS (SELECT 'current' AS period_label, 'x' AS pad, "
            f"COUNT(1) AS m {SES} UNION ALL SELECT 'current' AS pad, 'reference' AS "
            f"period_label, COUNT(1) AS m {SES}) SELECT a.period_label, a.n, b.m "
            "FROM a INNER JOIN b ON a.period_label = b.period_label LIMIT ?"
        ),
        [START, END] * 4 + [LIMIT],
        "UNSAFE_JOIN",
        True,
    ),
    (
        "R3-union-swap-top-keys",
        (
            "WITH a AS (SELECT 'reference' AS period_label, f.channel AS channel, "
            f"'x' AS pad, COUNT(1) AS n {TXN} GROUP BY 2 {TH} UNION ALL SELECT "
            "'current' AS period_label, 'x' AS pad, f.channel AS channel, COUNT(1) "
            f"AS n {TXN} GROUP BY 3 {TH}), k AS (SELECT channel FROM a WHERE "
            "period_label = 'current' LIMIT ?) SELECT a.period_label, a.channel, a.n "
            "FROM a INNER JOIN k ON a.channel = k.channel LIMIT ?"
        ),
        SCAN + SCAN + [LIMIT, LIMIT],
        "UNSAFE_JOIN",
        True,
    ),
    (
        "R3-group-by-all",
        (
            "WITH a AS (SELECT 'current' AS period_label, f.channel AS channel, "
            f"f.region AS region, COUNT(1) AS n {TXN} GROUP BY ALL {TH}), b AS "
            "(SELECT 'current' AS period_label, s.channel AS channel, s.region AS "
            f"region, COUNT(1) AS m {SES} GROUP BY ALL {SH}) SELECT a.channel, "
            "a.region, a.n, b.m FROM a INNER JOIN b ON a.period_label = "
            "b.period_label LIMIT ?"
        ),
        SCAN + SCAN + [LIMIT],
        "NON_SELECT_STATEMENT",
        True,
    ),
    (
        "R3-nested-with",
        (
            "WITH a AS (WITH inner_a AS (SELECT 'current' AS period_label, f.channel "
            f"AS channel, f.region AS region, COUNT(1) AS n {TXN} GROUP BY 2, 3 {TH}) "
            "SELECT 'current' AS period_label, inner_a.channel AS channel, inner_a.n "
            "AS n FROM inner_a), b AS (WITH inner_b AS (SELECT 'current' AS "
            f"period_label, s.channel AS channel, s.region AS region, COUNT(1) AS m "
            f"{SES} GROUP BY 2, 3 {SH}) SELECT 'current' AS period_label, "
            "inner_b.channel AS channel, inner_b.m AS m FROM inner_b) SELECT "
            "a.channel, a.n, b.m FROM a INNER JOIN b ON a.period_label = "
            "b.period_label LIMIT ?"
        ),
        SCAN + SCAN + [LIMIT],
        "NON_SELECT_STATEMENT",
        True,
    ),
    (
        "R3-unaliased-literal",
        (
            "WITH a AS (SELECT 'period_label', f.channel AS channel, COUNT(1) AS n "
            f"{TXN} GROUP BY 2 {TH}), b AS (SELECT 'period_label', s.channel AS "
            f"channel, COUNT(1) AS m {SES} GROUP BY 2 {SH}) SELECT a.channel, a.n, "
            "b.m FROM a INNER JOIN b ON a.period_label = b.period_label AND "
            "a.channel = b.channel LIMIT ?"
        ),
        SCAN + SCAN + [LIMIT],
        "UNSAFE_JOIN",
        False,
    ),
]


def _query(
    sql: str, params: list[SqlParameter], dialect: SqlDialect = SqlDialect.TRINO
) -> CompiledQuery:
    return CompiledQuery(
        dialect=dialect,
        sql_template=sql,
        params=[],
        referenced_tables=[],
        output_columns=[],
        estimated_max_rows=1,
        semantic_version="1",
        query_fingerprint="",
    ).model_copy(update={"params": params})


@pytest.mark.parametrize(
    ("sql", "params", "detail", "fans_out"),
    [pytest.param(*r[1:], id=r[0]) for r in REPROS],
)
def test_review_repros_rejected(
    catalog: SemanticCatalog,
    db: duckdb.DuckDBPyConnection,
    sql: str,
    params: list[SqlParameter],
    detail: str,
    fans_out: bool,
) -> None:
    query = _query(sql, params)
    assert _verdict(query, catalog) == detail
    if fans_out:
        # The oracle observes the multiplication the gate refused to run.
        assert fan_out(db, query)


# R4 review repros, verbatim. Each passed the v1 name-only gate and fans out.
R4_CARTESIAN = """WITH a AS (
  SELECT 'current' AS period_label,
         COALESCE(NULLIF(COALESCE(NULLIF(COALESCE(NULLIF(f.channel, 'online'), '1'), 'in_store'), '01'), 'in_app'), '001') AS k1,
         1 AS k2, COUNT(1) AS n
  FROM fact_transactions AS f WHERE f.txn_date >= ? AND f.txn_date < ?
  GROUP BY 2, 3 HAVING COUNT(DISTINCT f.user_id) >= ?
), b AS (
  SELECT 'current' AS period_label, 1 AS k1,
         COALESCE(NULLIF(COALESCE(NULLIF(COALESCE(NULLIF(s.channel, 'online'), '1'), 'in_store'), '01'), 'in_app'), '001') AS k2,
         COUNT(1) AS m
  FROM fact_sessions AS s WHERE s.session_date >= ? AND s.session_date < ?
  GROUP BY 2, 3 HAVING COUNT(DISTINCT s.user_id) >= ?
)
SELECT a.k1, b.k2, a.n, b.m FROM a INNER JOIN b
ON a.period_label = b.period_label AND a.k1 = b.k1 AND a.k2 = b.k2 LIMIT ?"""

R4_DATE_TRUNC_VARCHAR = """WITH a AS (
  SELECT 'current' AS period_label, DATE_TRUNC('month', s.session_date) AS k, COUNT(1) AS m
  FROM fact_sessions AS s WHERE s.session_date >= ? AND s.session_date < ?
  GROUP BY 2 HAVING COUNT(DISTINCT s.user_id) >= ?
), b AS (
  SELECT 'current' AS period_label,
         COALESCE(NULLIF(COALESCE(NULLIF(COALESCE(NULLIF(f.channel, 'online'), '2025-01-01'), 'in_store'), '2025-1-01'), 'in_app'), '2025-01-1') AS k,
         COUNT(1) AS n
  FROM fact_transactions AS f WHERE f.txn_date >= ? AND f.txn_date < ?
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= ?
)
SELECT a.k, a.m, b.n FROM a INNER JOIN b
ON a.period_label = b.period_label AND a.k = b.k LIMIT ?"""

R4_DATE_TRUNC_VARCHAR_SWAPPED = R4_DATE_TRUNC_VARCHAR.replace(
    "FROM a INNER JOIN b\nON a.period_label = b.period_label AND a.k = b.k LIMIT ?",
    "FROM b INNER JOIN a ON b.period_label = a.period_label AND b.k = a.k LIMIT ?",
)

R4_UNION_BIGINT_DOUBLE = """WITH a AS (
  SELECT 'current' AS period_label,
         CAST(COALESCE(NULLIF(COALESCE(NULLIF(COALESCE(NULLIF(f.channel, 'online'), '100000000000000001'), 'in_store'), '100000000000000002'), 'in_app'), '100000000000000003') AS BIGINT) AS k,
         COUNT(1) AS n
  FROM fact_transactions AS f WHERE f.txn_date >= ? AND f.txn_date < ?
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= ?
  UNION ALL
  SELECT 'reference' AS period_label, CAST(0 AS DOUBLE) AS k, COUNT(1) AS n
  FROM fact_transactions AS f WHERE f.txn_date >= ? AND f.txn_date < ?
  GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= ?
), top_keys AS (
  SELECT k FROM a WHERE period_label = 'current' LIMIT ?
)
SELECT a.period_label, a.k, a.n FROM a INNER JOIN top_keys ON a.k = top_keys.k LIMIT ?"""

# (id, SQL, params, first L3 rejection, EXPLAIN shows an implicit join cast)
R4 = [
    ("R4-cast-free-cartesian", R4_CARTESIAN, SCAN + SCAN + [LIMIT],
     "JOIN_KEY_TYPE_MISMATCH", True),
    ("R4-cast-free-date-trunc-varchar", R4_DATE_TRUNC_VARCHAR, SCAN + SCAN + [LIMIT],
     "JOIN_KEY_TYPE_MISMATCH", True),
    ("R4-cast-free-date-trunc-varchar-swapped", R4_DATE_TRUNC_VARCHAR_SWAPPED,
     SCAN + SCAN + [LIMIT], "JOIN_KEY_TYPE_MISMATCH", True),
    ("R4-union-all-bigint-double-top-keys", R4_UNION_BIGINT_DOUBLE,
     SCAN + SCAN + [LIMIT, LIMIT], "UNION_TYPE_MISMATCH", False),
]  # fmt: skip


@pytest.mark.parametrize(
    ("sql", "params", "runtime", "cast"), [pytest.param(*r[1:], id=r[0]) for r in R4]
)
def test_r4_repros_rejected_by_every_layer(
    catalog: SemanticCatalog,
    executor: DuckDBExecutor,
    db: duckdb.DuckDBPyConnection,
    sql: str,
    params: list[SqlParameter],
    runtime: str,
    cast: bool,
) -> None:
    query = _query(sql, params)
    # L1+L2+L4, zero DB calls: nested COALESCE/NULLIF keys are outside the grammar.
    with pytest.raises(AnalysisError) as static:
        check_query(query, catalog)
    assert static.value.details == "UNCLASSIFIABLE_GRAIN"
    assert static.value.rejection and static.value.rejection.layer == "L4"
    # L3 on its own, as if the static gate had been bypassed.
    report = check_query_runtime(query, catalog, executor)
    assert not report.passed and report.rejection is not None
    assert report.rejection.reason_code == runtime
    assert report.rejection.layer == "L3"
    if cast:
        summary = executor.explain_query(sql, params)
        assert summary.has_implicit_join_cast
        with pytest.raises(AnalysisError, match="IMPLICIT_JOIN_CAST"):
            _plan_checks(summary, catalog.raw["policies"])
    # The improved oracle sees the multiplication, including the swapped sides.
    assert fan_out(db, query)


def test_oracle_catches_fan_out_on_either_side(
    db: duckdb.DuckDBPyConnection,
) -> None:
    original = fan_out(db, _query(R4_DATE_TRUNC_VARCHAR, SCAN + SCAN + [LIMIT]))
    swapped = fan_out(db, _query(R4_DATE_TRUNC_VARCHAR_SWAPPED, SCAN + SCAN + [LIMIT]))
    assert "joined=3 left=1/1 right=3/3" in original[0]
    # n_joined == n_left here; only min(n_left, n_right) exposes it.
    assert "joined=3 left=3/3 right=1/1" in swapped[0]


def _pair(a_key: str, b_key: str) -> str:
    return (
        f"WITH a AS (SELECT 'current' AS period_label, {a_key} AS k, COUNT(1) AS m "
        f"{SES} GROUP BY 2 {SH}), b AS (SELECT 'current' AS period_label, {b_key} "
        f"AS k, COUNT(1) AS n {TXN} GROUP BY 2 {TH}) SELECT a.k, a.m, b.n FROM a "
        "INNER JOIN b ON a.period_label = b.period_label AND a.k = b.k LIMIT ?"
    )


UNION_DATE = (
    "WITH a AS (SELECT 'current' AS period_label, DATE_TRUNC('month', f.txn_date) "
    f"AS k, COUNT(1) AS n {TXN} GROUP BY 2 {TH} UNION ALL SELECT 'reference' AS "
    "period_label, CAST(DATE_TRUNC('month', f.txn_date) AS DATE) AS k, COUNT(1) "
    f"AS n {TXN} GROUP BY 2 {TH}), top_keys AS (SELECT k FROM a WHERE "
    "period_label = 'current' LIMIT ?) SELECT a.period_label, a.k, a.n FROM a "
    "INNER JOIN top_keys ON a.k = top_keys.k LIMIT ?"
)


DATE_VS_TRUNC = _pair(
    "CAST(DATE_TRUNC('month', s.session_date) AS DATE)",
    "DATE_TRUNC('month', f.txn_date)",
)
SAME_TYPE_IN_TRINO = {
    DATE_VS_TRUNC: ("UNSAFE_JOIN", "GRAIN_UNIT_MISMATCH"),
    UNION_DATE: ("UNSAFE_JOIN", "UNION_GRAIN_MISMATCH"),
}


# Trino's DATE_TRUNC keeps the DATE type, so a CAST to DATE shows up as another
# grain; in Databricks it returns a TIMESTAMP, so the types already differ.
@pytest.mark.parametrize("dialect", [SqlDialect.TRINO, SqlDialect.DATABRICKS])
@pytest.mark.parametrize(
    ("sql", "params", "detail", "sub_reason"),
    [
        pytest.param(
            _pair("DATE_TRUNC('month', s.session_date)", "f.channel"),
            SCAN + SCAN + [LIMIT],
            "JOIN_KEY_TYPE_MISMATCH",
            "",
            id="timestamp-vs-varchar",
        ),
        pytest.param(
            DATE_VS_TRUNC,
            SCAN + SCAN + [LIMIT],
            "JOIN_KEY_TYPE_MISMATCH",
            "",
            id="date-vs-timestamp",
        ),
        pytest.param(
            _pair(
                "DATE_TRUNC('month', s.session_date)",
                "DATE_TRUNC('week', f.txn_date)",
            ),
            SCAN + SCAN + [LIMIT],
            "UNSAFE_JOIN",
            "GRAIN_UNIT_MISMATCH",
            id="month-vs-week",
        ),
        pytest.param(
            UNION_DATE,
            SCAN + SCAN + [LIMIT, LIMIT],
            "UNION_TYPE_MISMATCH",
            "",
            id="union-timestamp-vs-date",
        ),
    ],
)
def test_clean_expression_type_mismatches_rejected_by_l2(
    catalog: SemanticCatalog,
    dialect: SqlDialect,
    sql: str,
    params: list[SqlParameter],
    detail: str,
    sub_reason: str,
) -> None:
    if dialect is SqlDialect.TRINO:
        detail, sub_reason = SAME_TYPE_IN_TRINO.get(sql, (detail, sub_reason))
    target = replace(catalog, raw={**catalog.raw, "dialect": dialect.value})
    with pytest.raises(AnalysisError) as err:
        check_query(_query(sql, params, dialect), target)
    assert err.value.details == detail
    assert err.value.rejection is not None
    assert err.value.rejection.layer == "L2"
    assert err.value.rejection.sub_reason == sub_reason
