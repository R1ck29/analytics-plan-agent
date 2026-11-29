"""Check bound types, physical operators and cardinalities on the execution snapshot."""

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from threading import Timer
from time import monotonic
from typing import Any, Never

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType

from ..domain.errors import AnalysisError
from ..domain.models import CompiledQuery, SqlParameter
from ..semantic.catalog import SemanticCatalog
from .compiler import DIM, SESS, TXN
from .fingerprint import fingerprint
from .gate_l1 import check_join_placement, number_slots, parse_query
from .gate_l2 import analyze_grains
from .gate_models import (
    ColumnType,
    GateLayer,
    GateMode,
    ProbeMeasurement,
    RuntimeGuardReport,
    StaticGateReport,
    TypedGrain,
    reject,
)

type Schema = dict[str, ColumnType]

_FORBIDDEN_OPERATORS = {
    "CROSS_PRODUCT",
    "NESTED_LOOP_JOIN",
    "BLOCKWISE_NL_JOIN",
    "PIECEWISE_MERGE_JOIN",
    "RECURSIVE_CTE",
    "REC_CTE",
}


def _fail(reason: str, scope: str | None = None, sub_reason: str = "") -> Never:
    reject(
        reason,
        layer=GateLayer.L3_RUNTIME_GUARD,
        scope_name=scope,
        sub_reason=sub_reason,
    )


def _plan_checks(nodes: list[Any], max_rows: int) -> None:
    if not isinstance(nodes, list) or not nodes:
        _fail("UNSAFE_PHYSICAL_PLAN")
    stack = list(nodes)
    while stack:
        node = stack.pop()
        name = node["name"].strip().upper()
        info = node["extra_info"]
        children = node["children"]
        if not name or not isinstance(children, list) or not isinstance(info, dict):
            _fail("UNSAFE_PHYSICAL_PLAN")
        stack.extend(children)
        if name in _FORBIDDEN_OPERATORS:
            _fail("UNSAFE_PHYSICAL_PLAN")
        if name.endswith("_JOIN"):
            conditions = info.get("Conditions")
            if not conditions or not isinstance(conditions, (str, list)):
                _fail("UNSAFE_PHYSICAL_PLAN")
            if re.search(r"\bCAST\s*\(", str(conditions), re.IGNORECASE):
                _fail("IMPLICIT_JOIN_CAST")
        if name == "SEQ_SCAN" and info["Table"].split(".")[-1] in {TXN, SESS}:
            if not info.get("Filters"):
                _fail("MISSING_DATE_BOUND")
            if int(info["Estimated Cardinality"]) > max_rows:
                _fail("SCAN_CARDINALITY_EXCEEDED")


def _branches(node: exp.Expr) -> Iterator[exp.Expr]:
    if isinstance(node, exp.Union):
        yield from _branches(node.this)
        yield from _branches(node.expression)
    else:
        yield node


def _terms(node: exp.Expr) -> Iterator[exp.Expr]:
    if isinstance(node, exp.And):
        yield from _terms(node.this)
        yield from _terms(node.expression)
    elif isinstance(node, exp.Paren):
        yield from _terms(node.this)
    else:
        yield node


@dataclass(frozen=True)
class _CteSource:
    """Source text, with numbered slots, of one CTE and of its UNION branches."""

    definition: str
    body: str
    branches: tuple[str, ...]


def _source_drift() -> Never:
    _fail("TYPE_DRIFT_DETECTED", sub_reason="SOURCE_SPAN_MISMATCH")


def _cte_sources(sql: str, ctes: list[exp.CTE]) -> dict[str, _CteSource]:
    """Slice every CTE definition and UNION branch out of the source text.

    SQLGlot regenerates SQL from its AST, which may not be the text DuckDB
    executes. DESCRIBE calls and probe prefixes therefore run the source spans,
    located by tokens; a span list that disagrees with the AST fails closed.
    """
    if not ctes:
        return {}
    numbered, _ = number_slots(sql)
    tokens = sqlglot.Dialect.get_or_raise("duckdb").tokenize(numbered)

    def text(first: int, last: int) -> str:
        return numbered[tokens[first].start : tokens[last].end + 1]

    sources = {}
    try:
        if tokens[0].token_type != TokenType.WITH:
            _source_drift()
        i = 1
        for n, cte in enumerate(ctes):
            if n:
                if tokens[i].token_type != TokenType.COMMA:
                    _source_drift()
                i += 1
            name, alias, opening = tokens[i : i + 3]
            if (
                name.token_type not in (TokenType.VAR, TokenType.IDENTIFIER)
                or name.text.casefold() != cte.alias.casefold()
                or alias.token_type != TokenType.ALIAS
                or opening.token_type != TokenType.L_PAREN
            ):
                _source_drift()
            depth, start, j = 0, i + 3, i + 2
            branches = []
            while True:
                kind = tokens[j].token_type
                depth += (kind == TokenType.L_PAREN) - (kind == TokenType.R_PAREN)
                if depth == 0:
                    break
                if depth == 1 and kind == TokenType.UNION:
                    branches.append(text(start, j - 1))
                    following = tokens[j + 1].token_type
                    start = j + 1 + (following in (TokenType.ALL, TokenType.DISTINCT))
                j += 1
            branches.append(text(start, j - 1))
            if len(branches) != len(list(_branches(cte.this))):
                _source_drift()
            sources[cte.alias.casefold()] = _CteSource(
                text(i, j), text(i + 3, j - 1), tuple(branches)
            )
            i = j + 1
    except IndexError:
        _source_drift()
    return sources


def _prefix(
    body: exp.Expr,
    ctes: list[exp.CTE],
    sources: dict[str, _CteSource],
    text: str | None = None,
) -> str:
    """Retain only transitive dependencies, in original declaration order.

    Each definition is its source text. ``text`` is the source text of
    ``body`` when it has one; a probe body the guard built is rendered.
    """
    wanted = {t.name.casefold() for t in body.find_all(exp.Table)}
    definitions: list[str] = []
    for cte in reversed(ctes):
        if cte.alias.casefold() in wanted:
            definitions.append(sources[cte.alias.casefold()].definition)
            wanted.update(t.name.casefold() for t in cte.this.find_all(exp.Table))
    prefix = "WITH " + ", ".join(reversed(definitions)) + " " if definitions else ""
    return prefix + (body.sql("duckdb") if text is None else text)


def _bindings(sql: str, params: list[SqlParameter]) -> tuple[str, list[SqlParameter]]:
    # L1 excludes all input '$' characters. Every $n in this private rendering
    # therefore identifies an original tokenized slot, including after SQLGlot
    # reorders expressions or a probe drops a predicate.
    bound = []

    def replace(match: re.Match[str]) -> str:
        bound.append(params[int(match[1]) - 1])
        return "?"

    return re.sub(r"\$(\d+)", replace, sql), bound


@dataclass
class SnapshotGuard:
    conn: duckdb.DuckDBPyConnection
    query: CompiledQuery
    catalog: SemanticCatalog
    deadline: float
    on_db_call: Callable[[], None] | None
    measurements: list[ProbeMeasurement] = field(default_factory=list)
    sources: dict[str, _CteSource] = field(default_factory=dict)
    probes: int = 0

    def execute(self, sql: str, params: list[SqlParameter]) -> list[tuple]:
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise AnalysisError("DB_TIMEOUT")
        timer = Timer(
            min(remaining, self.catalog.raw["policies"]["probe_timeout_seconds"]),
            self.conn.interrupt,
        )
        timer.start()
        try:
            if self.on_db_call:
                self.on_db_call()
            return self.conn.execute(sql, [p.value for p in params]).fetchall()
        except duckdb.InterruptException:
            raise AnalysisError("DB_TIMEOUT") from None
        except duckdb.Error:
            _fail("BINDER_ERROR")
        finally:
            timer.cancel()
            timer.join()

    def columns(
        self, sql: str, params: list[SqlParameter], scope: str
    ) -> list[tuple[str, ColumnType]]:
        rows = self.execute("DESCRIBE " + sql, params)
        if not rows:
            _fail("BINDER_ERROR", scope)
        result = []
        for name, raw, *_ in rows:
            try:
                result.append((name, ColumnType.parse(raw)))
            except ValueError:
                _fail("TYPE_DRIFT_DETECTED", scope)
        names = [name.casefold() for name, _ in result]
        if len(set(names)) != len(names):
            _fail("TYPE_DRIFT_DETECTED", scope, "DUPLICATE_CTE_ALIAS")
        return result

    def schema(self, sql: str, params: list[SqlParameter], scope: str) -> Schema:
        return {name.casefold(): t for name, t in self.columns(sql, params, scope)}

    def describe(self, tree: exp.Select) -> tuple[list[str], dict[str, Schema]]:
        outer = self.columns(self.query.sql_template, self.query.params, "<root>")
        forbidden = {c.casefold() for c in self.catalog.raw["forbidden_output_columns"]}
        names = [name for name, _ in outer]
        if {name.casefold() for name in names} & forbidden:
            _fail("PII_COLUMN_EXPOSED", "<root>")
        if len(tree.selects) != len(names):
            _fail("TYPE_DRIFT_DETECTED", "<root>", "OUTPUT_NAME_MISMATCH")
        # DuckDB generates expression labels and preserves the declared spelling
        # of a referenced column. An explicit AS supplies the exact output name.
        for projection, name in zip(tree.selects, names, strict=True):
            if isinstance(projection, exp.Alias) and projection.alias != name:
                _fail("TYPE_DRIFT_DETECTED", "<root>", "OUTPUT_NAME_MISMATCH")
            if isinstance(projection, exp.Column) and (
                projection.name.casefold() != name.casefold()
            ):
                _fail("TYPE_DRIFT_DETECTED", "<root>", "OUTPUT_NAME_MISMATCH")
        schemas = {}
        self.sources = _cte_sources(self.query.sql_template, tree.ctes)
        for i, cte in enumerate(tree.ctes):
            scope = cte.alias.casefold()
            source = self.sources[scope]
            def_schema = self.schema(
                *_bindings(
                    _prefix(cte.this, tree.ctes[:i], self.sources, source.body),
                    self.query.params,
                ),
                scope,
            )
            schemas[scope] = def_schema
            if isinstance(cte.this, exp.Union):
                for branch, text in zip(
                    _branches(cte.this), source.branches, strict=True
                ):
                    sql, params = _bindings(
                        _prefix(branch, tree.ctes[:i], self.sources, text),
                        self.query.params,
                    )
                    if list(self.schema(sql, params, scope).items()) != list(
                        def_schema.items()
                    ):
                        _fail("UNION_TYPE_MISMATCH", scope)
        return names, schemas

    def probe(self, body: exp.Expr, ctes: list[exp.CTE], width: int) -> tuple[int, ...]:
        if self.probes >= self.catalog.raw["policies"]["max_runtime_probes"]:
            _fail("QUERY_TOO_COMPLEX")
        sql, params = _bindings(_prefix(body, ctes, self.sources), self.query.params)
        sql += " LIMIT ?"
        params.append(SqlParameter(kind="integer", source="limit", value=1))
        probe = self.query.model_copy(update={"sql_template": sql, "params": params})
        # L1 only: a probe must stay valid when L2 is the layer being bypassed.
        parse_query(probe, self.catalog, GateMode(probe.origin))
        self.probes += 1
        rows = self.execute(sql, params)
        if (
            len(rows) != 1
            or len(rows[0]) != width
            or any(type(v) is not int or v < 0 for v in rows[0])
        ):
            _fail("BINDER_ERROR", sub_reason="INVALID_PROBE_RESULT")
        return rows[0]

    def measure(self, m: ProbeMeasurement, reason: str) -> None:
        self.measurements.append(m)
        if not m.passed:
            _fail(reason, m.target)

    def inventory(
        self, table: exp.Table, keys: list[str], ctes: list[exp.CTE]
    ) -> tuple[int, int]:
        # The leading non-null constant forces a tuple even for a single key.
        distinct = exp.Distinct(
            expressions=[
                exp.Tuple(
                    expressions=[
                        exp.Literal.number(1),
                        *(
                            exp.column(k, table.alias_or_name, quoted=True)
                            for k in keys
                        ),
                    ]
                )
            ]
        )
        body = exp.select(
            "COUNT(1) AS row_count", exp.Count(this=distinct).as_("distinct_keys")
        ).from_(table)
        rows, unique = self.probe(body, ctes, 2)
        return rows, unique

    def dim_pk(self) -> None:
        pk = self.catalog.raw["tables"][DIM]["primary_key"]
        body = exp.select(
            "COUNT(1) AS row_count", f"COUNT(DISTINCT d.{pk}) AS distinct_keys"
        ).from_("dim_merchants AS d")
        rows, keys = self.probe(body, [], 2)
        self.measure(
            ProbeMeasurement(
                probe_kind="dim_pk",
                target=DIM,
                n_left=rows,
                n_joined_or_distinct=keys,
                fanout_ratio=rows / max(keys, 1) if rows else 1.0,
                passed=rows == keys,
            ),
            "DIM_KEY_NOT_UNIQUE",
        )

    def physical_counts(
        self, select: exp.Select, left: exp.Table, join: exp.Join
    ) -> None:
        columns = self.catalog.raw["tables"][left.name]["allowed_columns"]
        predicates = [
            t
            for t in _terms(select.args["where"].this)
            if all(
                c.table.casefold() in ("", left.alias_or_name.casefold())
                and c.name in columns
                for c in t.find_all(exp.Column)
            )
        ]
        body = exp.select("COUNT(1) AS row_count").from_(left).where(*predicates)
        (base,) = self.probe(body, [], 1)
        body.set("joins", [join.copy()])
        (joined,) = self.probe(body, [], 1)
        self.measure(
            ProbeMeasurement(
                probe_kind="fact_dim_join",
                target=left.name,
                n_left=base,
                n_joined_or_distinct=joined,
                fanout_ratio=joined / max(base, 1) if base else 1.0,
                passed=base == joined,
            ),
            "JOIN_FANOUT_DETECTED",
        )

    def cte_counts(
        self,
        left: exp.Table,
        join: exp.Join,
        pairs: list[tuple[str, str]],
        equal: bool,
        ctes: list[exp.CTE],
    ) -> None:
        right = join.this
        left_keys, right_keys = zip(*pairs, strict=True)
        n_left, d_left = self.inventory(left, list(left_keys), ctes)
        if equal:
            self.check_unique(left.name, n_left, d_left)
        n_right, d_right = self.inventory(right, list(right_keys), ctes)
        self.check_unique(right.name, n_right, d_right)
        body = exp.select("COUNT(1) AS row_count").from_(left)
        body.set("joins", [join.copy()])
        (joined,) = self.probe(body, ctes, 1)
        bound = min(n_left, n_right) if equal else n_left
        self.measure(
            ProbeMeasurement(
                probe_kind="cte_join_cardinality",
                target=f"{left.name}/{right.name}",
                n_left=n_left,
                n_right=n_right,
                n_joined_or_distinct=joined,
                fanout_ratio=joined / max(bound, 1) if joined else 1.0,
                passed=joined <= bound,
            ),
            "JOIN_FANOUT_DETECTED",
        )

    def check_unique(self, target: str, rows: int, distinct: int) -> None:
        self.measure(
            ProbeMeasurement(
                probe_kind="cte_grain",
                target=target,
                n_left=rows,
                n_joined_or_distinct=distinct,
                fanout_ratio=rows / max(distinct, 1) if rows else 1.0,
                passed=rows == distinct,
            ),
            "CTE_GRAIN_NOT_UNIQUE",
        )


def _joins(
    tree: exp.Select,
) -> Iterator[tuple[exp.Select, exp.Table, exp.Join, list[tuple[str, str]]]]:
    # Probe every join DuckDB will run: fail closed on one this loop cannot see.
    check_join_placement(tree, GateLayer.L3_RUNTIME_GUARD)
    for select in tree.find_all(exp.Select):
        for join in select.args.get("joins", []):
            left = select.args["from_"].this
            pairs = []
            for term in _terms(join.args["on"]):
                a, b = term.this, term.expression
                if a.table.casefold() != left.alias_or_name.casefold():
                    a, b = b, a
                pairs.append((a.name.casefold(), b.name.casefold()))
            yield select, left, join, pairs


def check_query_runtime(
    query: CompiledQuery,
    catalog: SemanticCatalog,
    conn: duckdb.DuckDBPyConnection,
    *,
    static_report: StaticGateReport | None = None,
    on_db_call: Callable[[], None] | None = None,
) -> RuntimeGuardReport:
    """Prove the query on the caller's snapshot. Never trust external report metadata."""
    policy = catalog.raw["policies"]
    guard = SnapshotGuard(
        conn,
        query,
        catalog,
        monotonic() + policy["runtime_guard_timeout_seconds"],
        on_db_call,
    )
    described = explained = False
    rejection = None
    columns: list[str] = []
    try:
        tree, tables, _, _ = parse_query(query, catalog, GateMode(query.origin))
        columns, schemas = guard.describe(tree)
        joins = list(_joins(tree))
        for _, left, join, pairs in joins:
            lhs, rhs = left.name.casefold(), join.this.name.casefold()
            for name in (lhs, rhs):
                if name not in schemas:
                    schemas[name] = guard.schema(name, [], name)
            if any(schemas[lhs][a] != schemas[rhs][b] for a, b in pairs):
                _fail("JOIN_KEY_TYPE_MISMATCH", f"{lhs}/{rhs}")
        try:
            grains: dict[str, TypedGrain] | None
            grains, _ = analyze_grains(tree, catalog, query.params)
        except AnalysisError:
            # Standalone use: without a static grain, probe every INNER join
            # under the strictest (equal-grain) rules.
            grains = None
        for name, grain in (grains or {}).items():
            if any(schemas[name][k.output_name] != k.col_type for k in grain.keys):
                _fail("TYPE_DRIFT_DETECTED", name)
        described = True
        rows = guard.execute(
            "EXPLAIN (FORMAT JSON) " + query.sql_template, query.params
        )
        try:
            _plan_checks(json.loads(rows[0][1]), policy["max_estimated_scan_rows"])
        except (ValueError, TypeError, IndexError, KeyError, AttributeError) as error:
            if isinstance(error, AnalysisError):
                raise
            _fail("UNSAFE_PHYSICAL_PLAN")
        explained = True
        if DIM in tables:
            guard.dim_pk()
        for select, left, join, pairs in joins:
            name = left.name.casefold()
            if name in tables:
                guard.physical_counts(select, left, join)
            else:
                keys = (
                    {k.output_name for k in grains[name].keys}
                    if grains is not None
                    else {a for a, _ in pairs}
                )
                equal = join.kind == "INNER" and keys == {a for a, _ in pairs}
                guard.cte_counts(left, join, pairs, equal, tree.ctes)
    except AnalysisError as err:
        if err.rejection is None:
            raise
        rejection = err.rejection
    ratio = max((max(1.0, m.fanout_ratio) for m in guard.measurements), default=None)
    return RuntimeGuardReport(
        passed=rejection is None,
        describe_checked=described,
        explain_checked=explained,
        output_columns=tuple(columns) if rejection is None else (),
        query_fingerprint=fingerprint(
            query.sql_template, query.params, catalog.version
        ),
        probes_executed=guard.probes,
        measurements=guard.measurements,
        fanout_ratio=ratio,
        rejection=rejection,
    )
