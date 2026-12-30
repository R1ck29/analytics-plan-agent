"""Check bound types, physical plans and cardinalities through a warehouse executor."""

import re
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from math import inf
from time import monotonic
from typing import Any, Never

import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType

from ..domain.errors import AnalysisError
from ..domain.models import CompiledQuery, SqlParameter
from ..execution.executor import WarehouseExecutor, bounded_catalog
from ..semantic.catalog import SemanticCatalog
from .compiler import DIM
from .dialects import SqlDialect
from .fingerprint import fingerprint
from .gate_l1 import check_join_placement, number_slots, parse_query
from .gate_l2 import analyze_grains
from .gate_models import (
    ColumnType,
    ExplainPlanSummary,
    GateLayer,
    GateMode,
    ProbeMeasurement,
    RuntimeGuardReport,
    StaticGateReport,
    TypedGrain,
    reject,
)

type Schema = dict[str, ColumnType]

# When the guard that is calling an executor must be done, on the monotonic clock.
# An executor cuts its call off there, since the guard cannot interrupt one.
guard_deadline: ContextVar[float] = ContextVar("guard_deadline", default=inf)


def _fail(reason: str, scope: str | None = None, sub_reason: str = "") -> Never:
    reject(
        reason,
        layer=GateLayer.L3_RUNTIME_GUARD,
        scope_name=scope,
        sub_reason=sub_reason,
    )


def _plan_checks(summary: ExplainPlanSummary, policies: dict[str, Any]) -> None:
    if summary.has_cross_join or summary.has_nested_loop_join:
        _fail("UNSAFE_PHYSICAL_PLAN")
    if summary.has_implicit_join_cast:
        _fail("IMPLICIT_JOIN_CAST")
    if summary.unfiltered_fact_tables:
        _fail("MISSING_DATE_BOUND")
    estimates = [
        (value, limit)
        for value, limit in (
            (summary.estimated_scan_rows, policies["max_estimated_scan_rows"]),
            (summary.estimated_scan_bytes, policies["max_scan_bytes"]),
        )
        if value is not None
    ]
    # A plan without any estimate is unknown work, not free work.
    if not estimates or any(value < 0 for value, _ in estimates):
        _fail("UNSAFE_PHYSICAL_PLAN", sub_reason="MISSING_SCAN_ESTIMATE")
    if any(value > limit for value, limit in estimates):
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


def _cte_sources(
    sql: str, ctes: list[exp.CTE], dialect: SqlDialect
) -> dict[str, _CteSource]:
    """Slice every CTE definition and UNION branch out of the source text.

    SQLGlot regenerates SQL from its AST, which may not be the text the warehouse
    executes. DESCRIBE calls and probe prefixes therefore run the source spans,
    located by tokens; a span list that disagrees with the AST fails closed.
    """
    if not ctes:
        return {}
    numbered, _ = number_slots(sql, dialect)
    tokens = sqlglot.Dialect.get_or_raise(dialect.value).tokenize(numbered)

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


def _render(body: exp.Expr, dialect: SqlDialect) -> str:
    """Render a probe body the guard built, naming each slot ``$n`` again."""

    # transform() does not descend into a replacement, so each one is spelled here.
    def spell(node: exp.Expr) -> exp.Expr:
        if isinstance(node, exp.Placeholder):
            return exp.Var(this=f"${node.name}")
        if isinstance(node, exp.DateSub):  # Generated as DATE_ADD(d, n * -1).
            arguments = [
                child.transform(spell) for child in (node.this, node.expression)
            ]
            return exp.Anonymous(this="DATE_SUB", expressions=arguments)
        if isinstance(node, exp.TsOrDsToDate):  # Implied by Hive's DATEDIFF.
            return node.this.transform(spell)
        return node

    return body.transform(spell).sql(dialect.value)


def _definitions(
    body: exp.Expr, ctes: list[exp.CTE], sources: dict[str, _CteSource]
) -> list[str]:
    """Source text of the transitive dependencies, in declaration order."""
    wanted = {t.name.casefold() for t in body.find_all(exp.Table)}
    definitions: list[str] = []
    for cte in reversed(ctes):
        if cte.alias.casefold() in wanted:
            definitions.append(sources[cte.alias.casefold()].definition)
            wanted.update(t.name.casefold() for t in cte.this.find_all(exp.Table))
    return definitions[::-1]


def _statement(definitions: list[str], body: str) -> str:
    return f"WITH {', '.join(definitions)} {body}" if definitions else body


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
    executor: WarehouseExecutor
    query: CompiledQuery
    catalog: SemanticCatalog
    deadline: float
    measurements: list[ProbeMeasurement] = field(default_factory=list)
    sources: dict[str, _CteSource] = field(default_factory=dict)
    probes: int = 0

    def call[T](
        self,
        method: Callable[[str, list[SqlParameter]], T],
        sql: str,
        params: list[SqlParameter],
    ) -> T:
        """Run one executor call; the executor bounds it, the guard bounds the sum."""
        self.check_deadline()
        token = guard_deadline.set(self.deadline)
        try:
            result = method(sql, params)
        except AnalysisError as err:
            if err.code == "DB_ERROR":
                _fail("BINDER_ERROR")
            raise
        finally:
            guard_deadline.reset(token)
        self.check_deadline()
        return result

    def check_deadline(self) -> None:
        if monotonic() >= self.deadline:
            raise AnalysisError("DB_TIMEOUT")

    def columns(
        self, sql: str, params: list[SqlParameter], scope: str
    ) -> list[tuple[str, ColumnType]]:
        try:
            result = self.call(self.executor.describe_query, sql, params)
        except AnalysisError:
            raise
        except ValueError:  # A type outside the warehouse contract.
            _fail("TYPE_DRIFT_DETECTED", scope)
        if not result:
            _fail("BINDER_ERROR", scope)
        names = [name.casefold() for name, _ in result]
        if len(set(names)) != len(names):
            _fail("TYPE_DRIFT_DETECTED", scope, "DUPLICATE_CTE_ALIAS")
        return result

    def schema(self, sql: str, params: list[SqlParameter], scope: str) -> Schema:
        return {name.casefold(): t for name, t in self.columns(sql, params, scope)}

    def key_schema(self, table: str, keys: list[str]) -> Schema:
        """Bound types of a physical table's join keys."""
        return self.schema(f"SELECT {', '.join(keys)} FROM {table}", [], table)

    def describe(self, tree: exp.Select) -> tuple[list[str], dict[str, Schema]]:
        outer = self.columns(self.query.sql_template, self.query.params, "<root>")
        forbidden = {c.casefold() for c in self.catalog.raw["forbidden_output_columns"]}
        names = [name for name, _ in outer]
        if {name.casefold() for name in names} & forbidden:
            _fail("PII_COLUMN_EXPOSED", "<root>")
        if len(tree.selects) != len(names):
            _fail("TYPE_DRIFT_DETECTED", "<root>", "OUTPUT_NAME_MISMATCH")
        # The warehouse generates expression labels and may fold the spelling of a
        # referenced column. An explicit AS supplies the exact output name.
        for projection, name in zip(tree.selects, names, strict=True):
            if isinstance(projection, exp.Alias) and projection.alias != name:
                _fail("TYPE_DRIFT_DETECTED", "<root>", "OUTPUT_NAME_MISMATCH")
            if isinstance(projection, exp.Column) and (
                projection.name.casefold() != name.casefold()
            ):
                _fail("TYPE_DRIFT_DETECTED", "<root>", "OUTPUT_NAME_MISMATCH")
        schemas = {}
        self.sources = _cte_sources(
            self.query.sql_template, tree.ctes, self.catalog.dialect
        )
        for i, cte in enumerate(tree.ctes):
            scope = cte.alias.casefold()
            source = self.sources[scope]
            def_schema = self.schema(
                *_bindings(
                    self.statement(cte.this, tree.ctes[:i], source.body),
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
                        self.statement(branch, tree.ctes[:i], text),
                        self.query.params,
                    )
                    if list(self.schema(sql, params, scope).items()) != list(
                        def_schema.items()
                    ):
                        _fail("UNION_TYPE_MISMATCH", scope)
        return names, schemas

    def statement(self, body: exp.Expr, ctes: list[exp.CTE], text: str) -> str:
        """Precede the source text of ``body`` with the CTEs it depends on."""
        return _statement(_definitions(body, ctes, self.sources), text)

    def probe(
        self, body: exp.Expr, definitions: list[str], width: int
    ) -> tuple[int, ...]:
        policies = self.catalog.raw["policies"]
        if self.probes >= policies["max_runtime_probes"]:
            _fail("QUERY_TOO_COMPLEX")
        statement = _statement(definitions, _render(body, self.catalog.dialect))
        sql, params = _bindings(statement, self.query.params)
        sql += " LIMIT ?"
        params.append(SqlParameter(kind="integer", source="limit", value=1))
        probe = self.query.model_copy(update={"sql_template": sql, "params": params})
        # An inventory adds one CTE to a query that may already use all of them.
        roomier = {**policies, "max_ctes": policies["max_ctes"] + 1}
        catalog = replace(self.catalog, raw={**self.catalog.raw, "policies": roomier})
        # L1 only: a probe must stay valid when L2 is the layer being bypassed.
        parse_query(probe, catalog, GateMode(probe.origin))
        self.probes += 1
        rows = self.call(self.executor.execute_probe, sql, params)
        if (
            len(rows) != 1
            or len(rows[0]) != width
            or any(type(v) is not int or v < 0 for v in rows[0])
        ):
            _fail("BINDER_ERROR", sub_reason="INVALID_PROBE_RESULT")
        return tuple(v for v in rows[0] if type(v) is int)

    def measure(self, m: ProbeMeasurement, reason: str) -> None:
        self.measurements.append(m)
        if not m.passed:
            _fail(reason, m.target)

    def inventory(
        self, table: exp.Table, keys: list[str], ctes: list[exp.CTE]
    ) -> tuple[int, int]:
        # GROUP BY keeps NULL keys, which COUNT(DISTINCT key) would skip.
        columns = [
            exp.column(k, table.alias_or_name, quoted=True).as_(f"probe_key_{i}")
            for i, k in enumerate(dict.fromkeys(keys))
        ]
        groups = (
            exp.select(*columns, "COUNT(1) AS grp_rows")
            .from_(table)
            .group_by(*(exp.Literal.number(i + 1) for i in range(len(columns))))
        )
        name = "probe_groups"
        while name in self.sources:
            name += "_"
        definitions = [
            *_definitions(groups, ctes, self.sources),
            f"{name} AS ({_render(groups, self.catalog.dialect)})",
        ]
        body = exp.select(
            "COALESCE(SUM(grp_rows), 0) AS row_count", "COUNT(1) AS distinct_keys"
        ).from_(name)
        rows, unique = self.probe(body, definitions, 2)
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
        definitions = _definitions(body, ctes, self.sources)
        (joined,) = self.probe(body, definitions, 1)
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
    # Probe every join the warehouse will run: fail closed on one this loop cannot see.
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
    executor: WarehouseExecutor,
    *,
    static_report: StaticGateReport | None = None,
) -> RuntimeGuardReport:
    """Prove the query through ``executor``. Never trust external report metadata."""
    catalog = bounded_catalog(catalog, executor.boundary.limits)
    policy = catalog.raw["policies"]
    deadline = monotonic() + policy["runtime_guard_timeout_seconds"]
    guard = SnapshotGuard(executor, query, catalog, deadline)
    described = explained = False
    rejection = None
    columns: list[str] = []
    try:
        tree, tables, _, _ = parse_query(query, catalog, GateMode(query.origin))
        if executor.dialect != catalog.dialect:
            _fail("UNSUPPORTED_DIALECT")
        columns, schemas = guard.describe(tree)
        joins = list(_joins(tree))
        for _, left, join, pairs in joins:
            lhs, rhs = left.name.casefold(), join.this.name.casefold()
            for name, keys in (
                (lhs, [a for a, _ in pairs]),
                (rhs, [b for _, b in pairs]),
            ):
                if name in tables:
                    schemas[name] = guard.key_schema(name, keys)
                # Some warehouses label a column "table.column".
                if not schemas[name].keys() >= set(keys):
                    _fail("TYPE_DRIFT_DETECTED", name, "OUTPUT_NAME_MISMATCH")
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
            if any(schemas[name].get(k.output_name) != k.col_type for k in grain.keys):
                _fail("TYPE_DRIFT_DETECTED", name)
        described = True
        try:
            summary = guard.call(
                executor.explain_query, query.sql_template, query.params
            )
            _plan_checks(summary, policy)
        except (ValueError, TypeError, LookupError, AttributeError) as error:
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
                joined = {a for a, _ in pairs}
                grain_keys = (
                    {k.output_name for k in grains[name].keys}
                    if grains is not None
                    else joined
                )
                equal = join.kind == "INNER" and grain_keys == joined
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
