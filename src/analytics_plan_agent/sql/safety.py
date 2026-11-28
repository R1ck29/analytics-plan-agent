"""Check SQL and its positional bindings independently of compiler metadata."""

from datetime import date, timedelta
from decimal import Decimal
from typing import NoReturn

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope
from sqlglot.tokens import TokenType

from ..domain.errors import AnalysisError
from ..domain.models import CompiledQuery, SqlParameter
from ..semantic.catalog import SemanticCatalog

# A closed expression vocabulary also excludes side-effecting scalar functions.
_NODES = frozenset(
    [
        "alias",
        "and",
        "cast",
        "coalesce",
        "column",
        "count",
        "cte",
        "datatype",
        "distinct",
        "div",
        "eq",
        "from",
        "greatest",
        "group",
        "gte",
        "having",
        "identifier",
        "in",
        "join",
        "limit",
        "literal",
        "lt",
        "not",
        "nullif",
        "order",
        "ordered",
        "paren",
        "placeholder",
        "select",
        "sum",
        "table",
        "tablealias",
        "timestamptrunc",
        "tuple",
        "union",
        "var",
        "where",
        "with",
    ]
)


def _reject(reason: str) -> NoReturn:
    raise AnalysisError("SQL_SAFETY_REJECTED", reason)


def _parse(sql: str, params: list[SqlParameter]) -> exp.Select:
    if len(sql) > 50000:
        _reject("PARAM_MISMATCH")
    if ";" in sql:
        _reject("MULTI_STATEMENT")
    if any(marker in sql for marker in ("--", "/*", "#")):
        _reject("SQL_COMMENT_FORBIDDEN")
    # DuckDB reads the template as a C string and silently drops text after NUL,
    # while sqlglot parses past it, so the two would check different statements.
    if "\x00" in sql:
        _reject("SQL_COMMENT_FORBIDDEN")
    if "$" in sql:
        _reject("PARAM_MISMATCH")
    # Number positional placeholders in a private parse copy. AST traversal order
    # differs from execution order (notably in WITH ... SELECT ... LIMIT).
    tokens = sqlglot.Dialect.get_or_raise("duckdb").tokenize(sql)
    slots = [t for t in tokens if t.token_type == TokenType.PLACEHOLDER]
    if len(slots) != len(params):
        _reject("PARAM_MISMATCH")
    start = 0
    parts = []
    for number, token in enumerate(slots):
        parts.extend([sql[start : token.start], f"${number + 1}"])
        start = token.end + 1
    statements = sqlglot.parse("".join(parts) + sql[start:], read="duckdb")
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        _reject("NON_SELECT_STATEMENT")
    return statements[0]


def _bound(
    node: exp.Expression | None, params: list[SqlParameter], source: str
) -> object:
    if isinstance(node, exp.Placeholder) and node.name.isdigit():
        param = params[int(node.name) - 1]
        if param.source == source:
            return param.value
    return None


def _and_terms(node: exp.Expression | None) -> list[exp.Expression]:
    if isinstance(node, exp.And):
        return _and_terms(node.this) + _and_terms(node.expression)
    if isinstance(node, exp.Paren):
        return _and_terms(node.this)
    return [] if node is None else [node]


def _is_column(node: exp.Expression, table_alias: str, name: str) -> bool:
    return (
        isinstance(node, exp.Column)
        and node.name == name
        and node.table in ("", table_alias)
    )


def _check_population(
    select: exp.Select,
    alias: str,
    table: str,
    catalog: SemanticCatalog,
    params: list[SqlParameter],
) -> None:
    definition = catalog.raw["tables"][table]
    date_column = definition["date_column"]
    policy = catalog.raw["policies"]
    where = select.args.get("where")
    dates = {
        term.key: _bound(term.expression, params, "period")
        for term in _and_terms(where.this if where else None)
        if isinstance(term, (exp.GTE, exp.LT))
        and _is_column(term.this, alias, date_column)
    }
    start, end = dates.get("gte"), dates.get("lt")
    if not (
        isinstance(start, date)
        and isinstance(end, date)
        and 0 < (end - start).days <= policy["max_lookback_days"]
        and date.fromisoformat(policy["earliest_date"]) <= start
        and end <= date.fromisoformat(policy["latest_date"]) + timedelta(days=1)
    ):
        _reject("MISSING_DATE_BOUND")
    if select.args.get("group"):
        having = select.args.get("having")
        for condition in _and_terms(having.this if having else None):
            if not isinstance(condition, exp.GTE) or not isinstance(
                condition.this, exp.Count
            ):
                continue
            distinct = condition.this.this
            threshold = _bound(condition.expression, params, "policy")
            if (
                isinstance(distinct, exp.Distinct)
                and len(distinct.expressions) == 1
                and _is_column(
                    distinct.expressions[0], alias, definition["user_id_column"]
                )
                and type(threshold) is int
                and threshold >= policy["min_group_users"]
            ):
                return
        _reject("MISSING_MIN_GROUP_HAVING")


def _modified(node: exp.Expression, allowed: set[str]) -> bool:
    """Whether a node sets any argument outside the compiler's vocabulary."""
    return any(
        value not in (None, False, [])
        for key, value in node.args.items()
        if key not in allowed
    )


_GROUP_ARGS = {"expressions"}
_UNION_ARGS = {"this", "expression", "distinct"}


def _check_shape(tree: exp.Select) -> None:
    """Admit only the statement shapes the compiler and its controls emit.

    The only WITH is the statement's own; GROUP BY lists plain columns or
    positions; the only set operation is a plain UNION [ALL]. Modifiers such
    as GROUP BY ALL, ROLLUP, TOTALS or UNION BY NAME carry their semantics in
    flags rather than in AST nodes, so the node vocabulary alone misses them.
    """
    top = tree.args.get("with_")
    if any(w is not top for w in tree.find_all(exp.With)):
        _reject("NON_SELECT_STATEMENT")
    for group in tree.find_all(exp.Group):
        if (
            _modified(group, _GROUP_ARGS)
            or not group.expressions
            or not all(
                isinstance(key, exp.Column)
                or (isinstance(key, exp.Literal) and key.is_int)
                for key in group.expressions
            )
        ):
            _reject("NON_SELECT_STATEMENT")
    for operation in tree.find_all(exp.SetOperation):
        if type(operation) is not exp.Union or _modified(operation, _UNION_ARGS):
            _reject("NON_SELECT_STATEMENT")


def _output_names(select: exp.Select) -> list[str] | None:
    """Return a projection's output names as DuckDB binds them, if unambiguous.

    Only an explicit alias or a bare column reference has the same name in
    sqlglot and DuckDB. DuckDB resolves CTE columns case-insensitively and
    binds a reference to the first of several same-named outputs, so a key is
    identified by its casefolded name only when no other output shares it.
    """
    names = []
    for projection in select.expressions:
        if isinstance(projection, exp.Alias):
            names.append(projection.alias.casefold())
        elif isinstance(projection, exp.Column):
            names.append(projection.name.casefold())
        else:
            return None
    if not all(names) or len(names) != len(set(names)):
        return None
    return names


def _aggregates(select: exp.Select) -> bool:
    # Only the branch's own projections decide; subtrees may hold other queries.
    return any(p.find(exp.AggFunc) for p in select.expressions)


def _branches(query: exp.Expr) -> list[exp.Select] | None:
    if isinstance(query, exp.Select):
        return [query]
    if type(query) is exp.Union and not _modified(query, _UNION_ARGS):
        left, right = _branches(query.this), _branches(query.expression)
        return None if left is None or right is None else left + right
    return None


def _branch_grain(branch: exp.Select, names: list[str]) -> frozenset[str] | None:
    """Keys of one fact aggregation: ``period_label`` plus its GROUP BY positions."""
    if branch.args.get("with_") or not _aggregates(branch):
        return None
    positions = []
    if group := branch.args.get("group"):
        if _modified(group, _GROUP_ARGS) or not group.expressions:
            return None
        for key in group.expressions:
            if not isinstance(key, exp.Literal) or not key.is_int:
                return None
            positions.append(int(key.this))
    if len(positions) != len(set(positions)) or not all(
        1 <= pos <= len(names) for pos in positions
    ):
        return None
    keys = frozenset(["period_label", *(names[pos - 1] for pos in positions)])
    # Anything that is neither a key nor an aggregate is unrecognised.
    if not all(
        name in keys or p.find(exp.AggFunc)
        for name, p in zip(names, branch.expressions, strict=True)
    ):
        return None
    return keys


def _passthrough_grain(source: Scope, query: exp.Select) -> frozenset[str] | None:
    """An unaggregated projection keeps the grain its upstream CTEs share.

    Each key must be passed through unchanged; any join among the upstream
    relations is checked against that grain by ``_check_joins``.
    """
    upstream = [s for _, s in source.selected_sources.values()]
    names = _output_names(query)
    if (
        names is None
        or not upstream
        or not all(isinstance(s, Scope) for s in upstream)
        or any(query.args.get(k) for k in ("with_", "group", "having"))
    ):
        return None
    grains = {_grain(s) for s in upstream if isinstance(s, Scope)}
    grain = grains.pop() if len(grains) == 1 else None
    passed = {
        name
        for name, p in zip(names, query.expressions, strict=True)
        if isinstance(p.unalias(), exp.Column) and p.unalias().name.casefold() == name
    }
    return grain if grain is not None and grain <= passed else None


def _grain(source: Scope) -> frozenset[str] | None:
    """Recover the unique keys of a CTE built from independent fact aggregations.

    Deny by default: only the shapes the compiler emits have a grain.

    * A UNION [ALL] of aggregations whose branches have identical positional
      output names, the same keys and distinct ``period_label`` literals.
    * An unaggregated pass-through of CTEs that share one grain.

    Anything else, including projections whose names are empty, colliding or
    not an explicit alias or column, has no recoverable grain.
    """
    query = source.expression
    if isinstance(query, exp.Select) and not _aggregates(query):
        return _passthrough_grain(source, query)
    branches = _branches(query)
    if not branches:
        return None
    names = _output_names(branches[0])
    if names is None or "period_label" not in names:
        return None
    grains = set()
    labels = []
    for branch in branches:
        if _output_names(branch) != names:
            return None
        label = branch.expressions[names.index("period_label")].unalias()
        if not isinstance(label, exp.Literal) or not label.is_string:
            return None
        labels.append(label.this)
        grains.add(_branch_grain(branch, names))
    if len(labels) != len(set(labels)) or len(grains) != 1:
        return None
    return grains.pop()


def _check_joins(select: exp.Select, scope: Scope, catalog: SemanticCatalog) -> None:
    for join in select.args.get("joins", []):
        sources = scope.selected_sources
        left = select.args["from_"].this.alias_or_name
        right = join.this.alias_or_name
        if (
            len(sources) != 2
            or join.method
            or join.kind == "CROSS"
            or not join.args.get("on")
        ):
            _reject("UNSAFE_JOIN")
        keys = set()
        for eq in _and_terms(join.args["on"]):
            if (
                not isinstance(eq, exp.EQ)
                or not isinstance(eq.left, exp.Column)
                or not isinstance(eq.right, exp.Column)
            ):
                _reject("UNSAFE_JOIN")
            if {eq.left.table, eq.right.table} != {
                left,
                right,
            } or eq.left.name.casefold() != eq.right.name.casefold():
                _reject("UNSAFE_JOIN")
            keys.add(eq.left.name.casefold())
        lhs, rhs = sources[left][1], sources[right][1]
        if isinstance(lhs, exp.Table) and isinstance(rhs, exp.Table):
            if not any(
                join.side == rule["join_type"]
                and lhs.name == rule["left_table"]
                and rhs.name == rule["right_table"]
                and keys == {rule["left_key"].casefold()}
                for rule in catalog.raw["allowed_joins"]
            ):
                _reject("UNSAFE_JOIN")
        elif isinstance(lhs, Scope) and isinstance(rhs, Scope):
            # Fact aggregates combine only on their complete, shared grain, and
            # only where both sides survived small-group suppression.
            if (
                join.kind == "INNER"
                and not join.side
                and keys == _grain(lhs) == _grain(rhs)
            ):
                continue
            # Current-period top keys are a limited projection of the very
            # same pre-aggregated measures on the left.
            # They must cover the left side's complete non-period grain, so each
            # left row matches at most one ranked key.
            ranked = rhs.expression
            grain = _grain(lhs)
            if (
                join.kind == "INNER"
                and not join.side
                and grain is not None
                and keys == grain - {"period_label"}
                and isinstance(ranked, exp.Select)
                and (ranked_names := _output_names(ranked)) is not None
                and set(ranked_names) == keys
                and all(isinstance(p, exp.Column) for p in ranked.expressions)
                and len(rhs.selected_sources) == 1
                and next(iter(rhs.selected_sources.values()))[1] is lhs
                and ranked.args.get("limit")
                and ranked.args.get("where")
                == exp.Where(this=exp.column("period_label").eq("current"))
            ):
                continue
            _reject("UNSAFE_JOIN")
        else:
            _reject("UNSAFE_JOIN")


def _check_scope(
    scope: Scope, catalog: SemanticCatalog, params: list[SqlParameter]
) -> None:
    select = scope.expression
    if not isinstance(select, exp.Select):
        return
    # DuckDB identifiers are case-insensitive.
    forbidden = {name.casefold() for name in catalog.raw["forbidden_output_columns"]}
    if any(p.alias_or_name.casefold() in forbidden for p in select.expressions):
        _reject("PII_COLUMN_EXPOSED")
    # Identifiers may only be counted distinctly or used as allowlisted join keys
    # (verified by _check_joins); predicates, groups and ordering would single out
    # one user, transaction or merchant.
    for column in scope.columns:
        counted = isinstance(column.parent, exp.Distinct) and isinstance(
            column.parent.parent, exp.Count
        )
        join_key = isinstance(column.find_ancestor(exp.Join, exp.Select), exp.Join)
        if column.name.casefold() in forbidden and not (counted or join_key):
            _reject("PII_COLUMN_EXPOSED")

    columns = {}
    facts = {}
    physical = False
    for alias, (_, source) in scope.selected_sources.items():
        if isinstance(source, Scope):
            if not isinstance(source.expression, exp.Query):
                _reject("UNAPPROVED_RELATION")
            columns[alias] = set(source.expression.named_selects)
        elif (
            isinstance(source, exp.Table)
            and isinstance(source.this, exp.Identifier)
            and not source.db
            and not source.catalog
            and source.name in catalog.raw["tables"]
        ):
            config = catalog.raw["tables"][source.name]
            physical = True
            columns[alias] = set(config["allowed_columns"])
            if config["role"] == "fact":
                facts[alias] = source.name
        else:
            _reject("UNAPPROVED_RELATION")
    _check_joins(select, scope, catalog)
    for column in scope.columns:
        matches = [
            alias
            for alias, names in columns.items()
            if column.table in ("", alias) and column.name in names
        ]
        if len(matches) != 1 or column.db or column.catalog:
            _reject("UNAPPROVED_COLUMN")
    if select.args.get("group") and not facts:
        _reject("MISSING_MIN_GROUP_HAVING")
    for alias, table in facts.items():
        _check_population(select, alias, table, catalog, params)
    # Every physical scan, including a standalone dimension, returns aggregates only.
    if physical and not any(p.find(exp.AggFunc) for p in select.expressions):
        _reject("MISSING_MIN_GROUP_HAVING")


def check_query(query: CompiledQuery, catalog: SemanticCatalog) -> None:
    """Reject unsupported SQL before opening a connection or executing a control."""
    types = {
        "date": date,
        "integer": int,
        "string": str,
        "boolean": bool,
        "decimal": Decimal,
    }
    params = query.params
    if any(
        not isinstance(p, SqlParameter)
        or type(p.value) is not types.get(p.kind)
        or p.source not in {"period", "filter", "policy", "limit"}
        for p in params
    ):
        _reject("PARAM_MISMATCH")
    try:
        tree = _parse(query.sql_template, params)
        # Recursive CTEs are unbounded by construction; LIMIT does not cap work.
        if any(w.args.get("recursive") for w in tree.find_all(exp.With)):
            _reject("NON_SELECT_STATEMENT")
        _check_shape(tree)
        if tree.find(exp.Star):
            _reject("WILDCARD_FORBIDDEN")
        # Validate relations before functions so table-valued readers produce
        # the same policy verdict as other unapproved data sources.
        if any(alias.args.get("columns") for alias in tree.find_all(exp.TableAlias)):
            _reject("UNAPPROVED_COLUMN")
        for scope in traverse_scope(tree):
            _check_scope(scope, catalog, params)
        for limit in tree.find_all(exp.Limit):
            cap = _bound(limit.expression, params, "limit")
            if (
                type(cap) is not int
                or not 0 < cap <= catalog.raw["policies"]["max_result_rows"]
            ):
                _reject("LIMIT_VIOLATION")
        if not tree.args.get("limit"):
            _reject("LIMIT_VIOLATION")
        if any(node.key not in _NODES for node in tree.walk()):
            _reject("NON_SELECT_STATEMENT")
    except (SqlglotError, RecursionError, KeyError, IndexError):
        _reject("NON_SELECT_STATEMENT")
