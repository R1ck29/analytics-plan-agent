"""Check SQL and its positional bindings independently of compiler metadata."""

import re
from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise
from typing import NoReturn

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope
from sqlglot.tokens import Token, TokenType

from ..domain.errors import AnalysisError
from ..domain.models import CompiledQuery, SqlParameter
from ..semantic.catalog import SemanticCatalog
from .dialects import SqlDialect
from .gate_models import GateLayer, GateMode, reject

# A closed expression vocabulary also excludes side-effecting scalar functions.
_COMPILED_NODES = frozenset(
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


_RAW_SQL_NODES = _COMPILED_NODES | frozenset(
    [
        "add",
        "sub",
        "mul",
        "neg",
        "avg",
        "min",
        "max",
        "gt",
        "lte",
        "neq",
        "is",
        "null",
        "between",
        "or",
        "boolean",
        "case",
        "if",
        "round",
        "least",
        "extract",
        "lower",
        "upper",
    ]
)
# SQLGlot parses Hive's CAST as TryCast and its date functions into these nodes.
_HIVE_NODES = frozenset(["trycast", "datesub", "datediff", "tsordstodate", "anonymous"])


def _nodes(mode: GateMode, dialect: SqlDialect) -> frozenset[str]:
    raw = mode == GateMode.RAW_SQL
    nodes = _RAW_SQL_NODES if raw else _COMPILED_NODES
    if dialect is SqlDialect.HIVE:
        return nodes | _HIVE_NODES
    return nodes | {"trycast"} if raw else nodes


def _reject(reason: str) -> NoReturn:
    reject(reason, layer=GateLayer.L1_SYNTAX)


def is_cast(node: exp.Expr | None) -> bool:
    """Whether a node is a plain CAST; only TRY_CAST carries ``safe``."""
    return isinstance(node, exp.Cast) and not node.args.get("safe")


def number_slots(sql: str, dialect: SqlDialect) -> tuple[str, list[Token]]:
    """Number the positional ``?`` slots ``$1..$k`` in a private copy of ``sql``.

    AST traversal order differs from execution order (notably in WITH ... SELECT
    ... LIMIT), so every later stage names a slot by its source position. Also
    returns the tokens of ``sql`` itself.
    """
    tokens = sqlglot.Dialect.get_or_raise(dialect.value).tokenize(sql)
    slots = [t for t in tokens if t.token_type == TokenType.PLACEHOLDER]
    start = 0
    parts = []
    for number, token in enumerate(slots):
        parts.extend([sql[start : token.start], f"${number + 1}"])
        start = token.end + 1
    return "".join(parts) + sql[start:], tokens


def _normalize(tree: exp.Select, dialect: SqlDialect) -> None:
    """Undo two SQLGlot rewrites so that the AST mirrors the source again.

    A numbered slot parses as a column (Trino) or a session parameter (Hive,
    Databricks); L1 refuses every other ``$``, so each one is a placeholder.
    Hive's DATE_SUB(d, n) parses as an addition of ``n * -1``, where only the
    literal that SQLGlot invented has no source position.
    """
    for node in list(tree.find_all(exp.Column, exp.Parameter)):
        slot = node.name.removeprefix("$")
        if isinstance(node, exp.Parameter) or slot != node.name:
            node.replace(exp.Placeholder(this=slot))
    if dialect is not SqlDialect.HIVE:
        return
    for node in list(tree.find_all(exp.TsOrDsAdd)):
        days = node.expression
        if (
            isinstance(days, exp.Mul)
            and isinstance(days.expression, exp.Neg)
            and days.expression.this.meta.get("start") is None
        ):
            node.replace(exp.DateSub(this=node.this, expression=days.this))


def _parse(
    sql: str, params: list[SqlParameter], dialect: SqlDialect
) -> tuple[exp.Select, list[Token]]:
    if len(sql) > 50000:
        _reject("PARAM_MISMATCH")
    if ";" in sql:
        _reject("MULTI_STATEMENT")
    if any(marker in sql for marker in ("--", "/*", "#")):
        _reject("SQL_COMMENT_FORBIDDEN")
    # A C-string client silently drops text after NUL, while sqlglot parses past
    # it, so the two would check different statements.
    if "\x00" in sql:
        _reject("SQL_COMMENT_FORBIDDEN")
    if "$" in sql:
        _reject("PARAM_MISMATCH")
    # Hive and Databricks decode more backslash escapes ('\101' is 'A') than
    # sqlglot does, and a session setting decides whether "x" is a string or a
    # column there, so either could differ from what is checked here.
    if dialect is not SqlDialect.TRINO and ("\\" in sql or '"' in sql):
        _reject("NON_SELECT_STATEMENT")
    numbered, tokens = number_slots(sql, dialect)
    if sum(t.token_type == TokenType.PLACEHOLDER for t in tokens) != len(params):
        _reject("PARAM_MISMATCH")
    forbidden = _FORBIDDEN_CALLS | _DIALECT_FORBIDDEN_CALLS.get(dialect, frozenset())
    if any(
        token.text.upper() in forbidden and following.token_type == TokenType.L_PAREN
        for token, following in pairwise(tokens)
    ):
        _reject("FORBIDDEN_FUNCTION")
    statements = sqlglot.parse(numbered, read=dialect.value)
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        _reject("NON_SELECT_STATEMENT")
    _normalize(statements[0], dialect)
    return statements[0], tokens


# Functions named in the policy: code execution, non-determinism and
# approximation. The allowlist below would refuse them too, less specifically.
_FORBIDDEN_CALLS = frozenset(
    [
        "APPROX_COUNT_DISTINCT",
        "APPROX_DISTINCT",
        "APPROX_PERCENTILE",
        "JAVA_METHOD",
        "RAND",
        "RANDOM",
        "REFLECT",
        "REFLECT2",
        "TRANSFORM",
        "UUID",
    ]
)
# SQLGlot parses DATE_TRUNC in Hive, which has no such function.
_DIALECT_FORBIDDEN_CALLS = {SqlDialect.HIVE: frozenset(["DATE_TRUNC", "DATETRUNC"])}

# Every function spelling L1 admits, with the top-level argument counts that
# SQLGlot parses into one node holding all of them. SQLGlot silently drops
# extra arguments of some spellings (DATE_TRUNC(u, t, x) keeps u and t) and
# rewrites others into vocabulary nodes (DATE_TO_DATE_STR becomes CAST), so the
# AST alone cannot show what the warehouse will execute. Any other word before
# "(" is rejected; the node vocabulary then restricts which of these a mode admits.
_ANY = range(1, 1 << 16)
type _Arity = dict[str, range | tuple[int, ...]]
_COMMON_ARITY: _Arity = {
    "AVG": (1,),
    "CAST": (1,),
    "COALESCE": _ANY,
    "COUNT": (1,),
    "EXTRACT": (1,),
    "GREATEST": _ANY,
    "IF": (3,),
    "LEAST": _ANY,
    "LOWER": (1,),
    "MAX": (1,),
    "MIN": (1,),
    "NULLIF": (2,),
    "ROUND": (1, 2),
    "SUM": (1,),
    "UPPER": (1,),
}
_CALL_ARITY_BY_DIALECT: dict[SqlDialect, _Arity] = {
    SqlDialect.TRINO: {**_COMMON_ARITY, "DATE_TRUNC": (2,), "TRY_CAST": (1,)},
    SqlDialect.HIVE: {
        **_COMMON_ARITY,
        "DATEDIFF": (2,),
        "DATE_SUB": (2,),
        "PMOD": (2,),
        "TRUNC": (2,),
    },
    SqlDialect.DATABRICKS: {**_COMMON_ARITY, "DATE_TRUNC": (2,), "TRY_CAST": (1,)},
}
# Tokens that open a parenthesized expression, subquery or tuple, not a call.
_GROUPING = frozenset(
    [
        TokenType.ALIAS,
        TokenType.ALL,
        TokenType.AND,
        TokenType.BETWEEN,
        TokenType.CASE,
        TokenType.COMMA,
        TokenType.DASH,
        TokenType.DISTINCT,
        TokenType.ELSE,
        TokenType.EQ,
        TokenType.FROM,
        TokenType.GT,
        TokenType.GTE,
        TokenType.GROUP_BY,
        TokenType.HAVING,
        TokenType.IN,
        TokenType.IS,
        TokenType.JOIN,
        TokenType.LIMIT,
        TokenType.LT,
        TokenType.LTE,
        TokenType.L_PAREN,
        TokenType.NEQ,
        TokenType.NOT,
        TokenType.ON,
        TokenType.OR,
        TokenType.ORDER_BY,
        TokenType.PLUS,
        TokenType.SELECT,
        TokenType.SLASH,
        TokenType.STAR,
        TokenType.THEN,
        TokenType.UNION,
        TokenType.WHEN,
        TokenType.WHERE,
    ]
)
# Source tokens that carry a name or a value the warehouse reads.
_LEAF_TOKENS = frozenset(
    [TokenType.VAR, TokenType.IDENTIFIER, TokenType.STRING, TokenType.NUMBER]
)


def _arguments(tokens: list[Token], open_paren: int) -> list[int]:
    """Index the first token of each argument of the call opening at ``open_paren``."""
    depth = 0
    starts = [open_paren + 1]
    for i in range(open_paren, len(tokens)):
        kind = tokens[i].token_type
        if kind == TokenType.L_PAREN:
            depth += 1
        elif kind == TokenType.R_PAREN:
            depth -= 1
            if depth == 0:
                return [] if i == open_paren + 1 else starts
        elif kind == TokenType.COMMA and depth == 1:
            starts.append(i + 1)
    _reject("NON_SELECT_STATEMENT")


def _keywords(tokens: list[Token], calls: list[int]) -> set[int]:
    """Leaf-typed tokens SQLGlot reads as syntax rather than as a name or value.

    The unit of an admitted truncation call (checked by _check_trunc_units),
    the part of EXTRACT(part FROM x) and the words of NULLS FIRST / NULLS LAST.
    """
    keywords = set()
    for i in calls:
        name = tokens[i].text.upper()
        if name in _TRUNC_UNIT:
            keywords.add(_arguments(tokens, i + 1)[_TRUNC_UNIT[name]])
        elif name == "EXTRACT" and tokens[i + 3].token_type == TokenType.FROM:
            keywords.add(i + 2)
    for i, token in enumerate(tokens[:-1]):
        following = tokens[i + 1]
        if token.text.upper() == "NULLS" and following.text.upper() in (
            "FIRST",
            "LAST",
        ):
            keywords.update((i, i + 1))
    return keywords


def _check_tokens(
    tokens: list[Token], tree: exp.Select, dialect: SqlDialect
) -> list[int]:
    """Prove the AST accounts for every call and every name and value of the source.

    Returns the positions of the call names.

    L1, L2 and L4 read the AST while the warehouse runs the source text. Each call
    must be an admitted spelling with an admitted argument count. Each name or
    literal token must reappear, unchanged, as an AST leaf parsed from that
    very token, so no argument, operand or name was dropped or rewritten. The
    AST is parsed from a copy in which the ``?`` slots are numbered ``$1..$k``;
    ``shift`` maps source offsets to that copy.
    """
    # Every cast is spelled CAST: Trino and Hive have no x::type.
    if any(token.token_type == TokenType.DCOLON for token in tokens):
        _reject("NON_SELECT_STATEMENT")
    calls = []
    for i, token in enumerate(tokens[:-1]):
        if tokens[i + 1].token_type != TokenType.L_PAREN:
            continue
        if token.token_type in _GROUPING:
            continue
        arity = _CALL_ARITY_BY_DIALECT[dialect].get(token.text.upper())
        if (
            token.token_type != TokenType.VAR
            or arity is None
            or len(_arguments(tokens, i + 1)) not in arity
        ):
            _reject("NON_SELECT_STATEMENT")
        calls.append(i)
    leaves: dict[int, str] = {}
    for node in tree.find_all(exp.Identifier, exp.Literal):
        start = node.meta.get("start")
        if start is None or start in leaves:
            _reject("NON_SELECT_STATEMENT")
        leaves[start] = node.this
    skip = _keywords(tokens, calls).union(calls)
    texts = {}
    shift = slots = 0
    for i, token in enumerate(tokens):
        texts[token.start + shift] = token.text
        if token.token_type == TokenType.PLACEHOLDER:
            slots += 1
            shift += len(str(slots))  # "?" became "$<slots>"
        elif (
            token.token_type in _LEAF_TOKENS
            and i not in skip
            and leaves.get(token.start + shift) != token.text
        ):
            _reject("NON_SELECT_STATEMENT")
    # Every leaf the AST holds was read from a source token with the same text,
    # and every slot is still bound (slots carry no source position).
    placeholders = {p.name for p in tree.find_all(exp.Placeholder)}
    if any(texts.get(start) != text for start, text in leaves.items()) or (
        placeholders != {str(n) for n in range(1, slots + 1)}
    ):
        _reject("NON_SELECT_STATEMENT")
    return calls


# Which argument of each admitted truncation call is the unit.
_TRUNC_UNIT = {"DATE_TRUNC": 0, "TRUNC": 1}
_HIVE_TRUNC_UNITS = frozenset(["MM", "MONTH", "MON", "YY", "YEAR", "YYYY"])


def _check_trunc_units(
    tokens: list[Token], tree: exp.Select, calls: list[int], dialect: SqlDialect
) -> None:
    """Prove every truncation unit is one string literal.

    SQLGlot maps a bare or quoted identifier unit (``DATE_TRUNC(month, d)``,
    Hive's ``TRUNC(d, month)``) to the same Var it builds for ``'month'``, but
    the warehouse binds the identifier to a column, so only the tokens can tell
    a fixed unit from a per-row one. ``calls`` are the call names that
    _check_tokens admitted; SQLGlot parses each truncation to exactly one node.
    """
    truncations = 0
    for i in calls:
        name = tokens[i].text.upper()
        if name not in _TRUNC_UNIT:
            continue
        truncations += 1
        unit = _arguments(tokens, i + 1)[_TRUNC_UNIT[name]]
        if (
            tokens[unit].token_type != TokenType.STRING
            or tokens[unit + 1].token_type not in (TokenType.COMMA, TokenType.R_PAREN)
            or (
                dialect is SqlDialect.HIVE
                and tokens[unit].text not in _HIVE_TRUNC_UNITS
            )
        ):
            _reject("NON_SELECT_STATEMENT")
    if truncations != len(list(tree.find_all(exp.TimestampTrunc))):
        _reject("NON_SELECT_STATEMENT")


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


def _date_value(
    node: exp.Expression, params: list[SqlParameter], mode: GateMode
) -> date | None:
    value = _bound(node, params, "period")
    if type(value) is date:
        return value
    if mode == GateMode.RAW_SQL:
        if (
            isinstance(node, exp.Cast)
            and is_cast(node)
            and node.to.this == exp.DType.DATE
        ):
            node = node.this
        if (
            isinstance(node, exp.Literal)
            and node.is_string
            and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", node.this)
        ):
            try:
                return date.fromisoformat(node.this)
            except ValueError:
                pass
    return None


def _integer(
    node: exp.Expression, params: list[SqlParameter], source: str, mode: GateMode
) -> int | None:
    if mode == GateMode.RAW_SQL and isinstance(node, exp.Literal) and node.is_int:
        return int(node.this)
    value = _bound(node, params, source)
    return value if type(value) is int else None


def _check_population(
    select: exp.Select,
    alias: str,
    table: str,
    catalog: SemanticCatalog,
    params: list[SqlParameter],
    mode: GateMode,
) -> None:
    definition = catalog.raw["tables"][table]
    date_column = definition["date_column"]
    policy = catalog.raw["policies"]
    where = select.args.get("where")
    start = end = None
    for term in _and_terms(where.this if where else None):
        if not _is_column(term.this, alias, date_column):
            continue
        if isinstance(term, exp.Between) and mode == GateMode.RAW_SQL:
            start = _date_value(term.args["low"], params, mode)
            last = _date_value(term.args["high"], params, mode)
            end = last + timedelta(days=1) if last and last < date.max else None
        elif isinstance(term, (exp.GTE, exp.LT, exp.LTE, exp.EQ)):
            bound = _date_value(term.expression, params, mode)
            if isinstance(term, exp.GTE):
                start = bound
            elif isinstance(term, exp.LT):
                end = bound
            elif mode == GateMode.RAW_SQL:
                end = bound + timedelta(days=1) if bound and bound < date.max else None
                if isinstance(term, exp.EQ):
                    start = bound
    if not (
        isinstance(start, date)
        and isinstance(end, date)
        and 0 < (end - start).days <= policy["max_lookback_days"]
        and date.fromisoformat(policy["earliest_date"]) <= start
        and end <= date.fromisoformat(policy["latest_date"]) + timedelta(days=1)
    ):
        _reject("MISSING_DATE_BOUND")
    # _check_control has proved that no group of an internal control is shown.
    if select.args.get("group") and mode != GateMode.INTERNAL_CONTROL:
        having = select.args.get("having")
        for condition in _and_terms(having.this if having else None):
            strict = mode == GateMode.RAW_SQL and isinstance(condition, exp.GT)
            if not (strict or isinstance(condition, exp.GTE)) or not isinstance(
                condition.this, exp.Count
            ):
                continue
            distinct = condition.this.this
            threshold = _integer(condition.expression, params, "policy", mode)
            if (
                isinstance(distinct, exp.Distinct)
                and len(distinct.expressions) == 1
                and _is_column(
                    distinct.expressions[0], alias, definition["user_id_column"]
                )
                and type(threshold) is int
                and threshold + int(strict) >= policy["min_group_users"]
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
# Vocabulary nodes whose optional arguments change their meaning without adding
# a node: BETWEEN SYMMETRIC reorders bounds and MIN/MAX(x, n) return a list.
# A Table or Join argument outside these (a join attached to a table, a
# directed or ASOF-style flag) would hide a relation or change how rows pair.
# _check_joins reads USING and a join method itself, to report UNSAFE_JOIN.
_FLAGGED_ARGS: dict[type[exp.Expression], set[str]] = {
    exp.Between: {"this", "low", "high"},
    exp.Min: {"this"},
    exp.Max: {"this"},
    exp.Join: {"this", "on", "side", "kind", "using", "method"},
    exp.Table: {"this", "alias", "db", "catalog"},
}


def check_join_placement(tree: exp.Expression, layer: GateLayer) -> None:
    """Reject any join that is not listed in the joins of its own SELECT.

    Every join analyzer of L1, L2 and L3 reads ``select.args["joins"]``. In
    the FROM-first syntax SQLGlot accepts (``FROM a JOIN b ... SELECT``, ``FROM
    a, b SELECT``) and in a parenthesized join, it attaches the joins to the
    leading Table instead, where those analyzers would never see them.
    """
    for join in tree.find_all(exp.Join):
        if not isinstance(join.parent, exp.Select) or join.arg_key != "joins":
            reject("UNSAFE_JOIN", layer=layer, sub_reason="DETACHED_JOIN")


def _check_shape(tree: exp.Select) -> None:
    """Admit only the statement shapes the compiler and its controls emit.

    The only WITH is the statement's own. The only set operation is a
    plain UNION [ALL]. Modifiers such
    as GROUP BY ALL, ROLLUP, TOTALS or UNION BY NAME carry their semantics in
    flags rather than in AST nodes, so the node vocabulary alone misses them.
    """
    check_join_placement(tree, GateLayer.L1_SYNTAX)
    top = tree.args.get("with_")
    if any(w is not top for w in tree.find_all(exp.With)):
        _reject("NON_SELECT_STATEMENT")
    for group in tree.find_all(exp.Group):
        if _modified(group, _GROUP_ARGS) or not group.expressions:
            _reject("NON_SELECT_STATEMENT")
    for operation in tree.find_all(exp.SetOperation):
        if type(operation) is not exp.Union or _modified(operation, _UNION_ARGS):
            _reject("NON_SELECT_STATEMENT")
    for node in tree.find_all(*_FLAGGED_ARGS):
        if _modified(node, _FLAGGED_ARGS[type(node)]):
            _reject("NON_SELECT_STATEMENT")


def _row_count(projection: exp.Expr, names: tuple[str, ...]) -> bool:
    return (
        isinstance(projection, exp.Alias)
        and projection.alias in names
        and isinstance(projection.this, exp.Count)
        and projection.this.this == exp.Literal.number(1)
    )


def _reads_only(select: exp.Select, relation: str) -> bool:
    source = select.args.get("from_")
    return source is not None and source.this == exp.to_table(relation)


def _check_control(tree: exp.Select, query: CompiledQuery) -> None:
    """Admit the one compiler-built control that counts groups before suppression.

    ``WITH raw_buckets AS (SELECT dims, COUNT(1) AS grp_rows ... GROUP BY 1..),
    audit AS (SELECT COUNT(1) AS distinct_keys FROM raw_buckets) SELECT
    distinct_keys FROM audit LIMIT ?``: the result is a single count, so no
    group, and no value of a group, leaves the warehouse.
    """
    bodies = {cte.alias: cte.this for cte in tree.ctes}
    buckets, audit = bodies.get("raw_buckets"), bodies.get("audit")
    if (
        query.origin != "compiled"
        or list(bodies) != ["raw_buckets", "audit"]
        or not isinstance(buckets, exp.Select)
        or not isinstance(audit, exp.Select)
        or _modified(tree, {"with_", "expressions", "from_", "limit"})
        or _modified(audit, {"expressions", "from_"})
        or _modified(buckets, {"expressions", "from_", "joins", "where", "group"})
    ):
        _reject("NON_SELECT_STATEMENT")
    dimensions = buckets.expressions[:-1]
    group = buckets.args.get("group")
    positions = [exp.Literal.number(i + 1) for i in range(len(dimensions))]
    if not (
        dimensions
        and _row_count(buckets.expressions[-1], ("grp_rows",))
        and group
        and group.expressions == positions
        and len(audit.expressions) == 1
        and _row_count(audit.expressions[0], ("distinct_keys", "population"))
        and _reads_only(audit, "raw_buckets")
        and tree.expressions == [exp.column(audit.expressions[0].alias)]
        and _reads_only(tree, "audit")
    ):
        _reject("NON_SELECT_STATEMENT")


def _check_joins(select: exp.Select, scope: Scope, catalog: SemanticCatalog) -> None:
    for join in select.args.get("joins", []):
        sources = scope.selected_sources
        left = select.args["from_"].this.alias_or_name
        right = join.this.alias_or_name
        if (
            len(sources) != 2
            or left.casefold() == right.casefold()
            or len(select.args["joins"]) != 1
            or join.args.get("using")
            or join.method
            or join.kind == "CROSS"
            or not join.args.get("on")
        ):
            _reject("UNSAFE_JOIN")
        keys = []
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
            }:
                _reject("UNSAFE_JOIN")
            pair = (eq.left.name, eq.right.name)
            keys.append(pair if eq.left.table == left else pair[::-1])
        lhs, rhs = sources[left][1], sources[right][1]
        if isinstance(lhs, exp.Table) and isinstance(rhs, exp.Table):
            if not any(
                join.side == rule["join_type"]
                and lhs.name == rule["left_table"]
                and rhs.name == rule["right_table"]
                and join.kind in ("", "OUTER")
                and keys == [(rule["left_key"], rule["right_key"])]
                for rule in catalog.raw["allowed_joins"]
            ):
                _reject("UNSAFE_JOIN")
        elif isinstance(lhs, Scope) and isinstance(rhs, Scope):
            if not (
                (join.kind == "INNER" and not join.side)
                or (join.side == "LEFT" and join.kind in ("", "OUTER"))
            ):
                _reject("UNSAFE_JOIN")
        else:
            _reject("UNSAFE_JOIN")


def _check_scope(
    scope: Scope,
    catalog: SemanticCatalog,
    params: list[SqlParameter],
    mode: GateMode,
    tables: set[str],
) -> int:
    select = scope.expression
    if not isinstance(select, exp.Select):
        return 0
    # Unquoted warehouse identifiers are case-insensitive.
    forbidden = {name.casefold() for name in catalog.raw["forbidden_output_columns"]}
    if any(p.alias_or_name.casefold() in forbidden for p in select.expressions):
        _reject("PII_COLUMN_EXPOSED")
    # Stated names must be distinct even when this SELECT never feeds a join.
    # L3 checks the remaining, engine-generated output names after binding.
    stated = [
        p.output_name.casefold()
        for p in select.expressions
        if isinstance(p, (exp.Alias, exp.Column))
    ]
    if len(set(stated)) != len(stated):
        reject(
            "UNSAFE_JOIN", layer=GateLayer.L1_SYNTAX, sub_reason="DUPLICATE_CTE_ALIAS"
        )
    # Identifiers may only be counted distinctly or used as allowlisted join keys
    # (verified by _check_joins); predicates, groups and ordering would single out
    # one user, transaction or merchant.
    for column in scope.find_all(exp.Column):
        counted = isinstance(column.parent, exp.Distinct) and isinstance(
            column.parent.parent, exp.Count
        )
        join_key = isinstance(column.find_ancestor(exp.Join, exp.Select), exp.Join)
        if column.name.casefold() in forbidden and not (counted or join_key):
            _reject("PII_COLUMN_EXPOSED")

    # Warehouses resolve relation aliases case-insensitively, while SQLGlot keys
    # scope sources by spelling: x and X would be two sources to SQLGlot but one
    # ambiguous name to the warehouse and to the casefolded maps of L2 and L3.
    aliases = [alias.casefold() for alias in scope.selected_sources]
    if len(set(aliases)) != len(aliases):
        _reject("UNSAFE_JOIN")
    columns = {}
    facts = {}
    physical = False
    for alias, (_, source) in scope.selected_sources.items():
        if isinstance(source, Scope):
            if not isinstance(source.expression, exp.Query):
                _reject("UNAPPROVED_RELATION")
            columns[alias] = {c.casefold() for c in source.expression.named_selects}
        elif (
            isinstance(source, exp.Table)
            and isinstance(source.this, exp.Identifier)
            and not source.db
            and not source.catalog
            and source.name in catalog.raw["tables"]
        ):
            config = catalog.raw["tables"][source.name]
            tables.add(source.name)
            physical = True
            columns[alias] = set(config["allowed_columns"])
            if config["role"] == "fact":
                facts[alias] = source.name
        else:
            _reject("UNAPPROVED_RELATION")
    _check_joins(select, scope, catalog)
    for column in scope.find_all(exp.Column):
        matches = [
            alias
            for alias, names in columns.items()
            if column.table in ("", alias)
            and (
                column.name.casefold()
                if isinstance(scope.selected_sources[alias][1], Scope)
                else column.name
            )
            in names
        ]
        if (
            not matches
            and not column.table
            and column.find_ancestor(exp.Group, exp.Order)
            and column.name.casefold()
            in {p.alias.casefold() for p in select.expressions}
        ):
            continue
        if len(matches) != 1 or column.db or column.catalog:
            _reject("UNAPPROVED_COLUMN")
    if select.args.get("group") and physical and not facts:
        _reject("MISSING_MIN_GROUP_HAVING")
    for alias, table in facts.items():
        _check_population(select, alias, table, catalog, params, mode)
    # Every physical scan, including a standalone dimension, returns aggregates only.
    if physical and not any(p.find(exp.AggFunc) for p in select.expressions):
        _reject("MISSING_MIN_GROUP_HAVING")

    return int(physical and bool(select.args.get("joins")))


def cte_definitions(tree: exp.Select, catalog: SemanticCatalog) -> dict[str, exp.CTE]:
    """Index CTEs in declaration order without shadowing another relation or root."""
    ctes = tree.ctes
    if len(ctes) > catalog.raw["policies"]["max_ctes"]:
        _reject("QUERY_TOO_COMPLEX")
    definitions = {}
    for cte in ctes:
        name = cte.alias.casefold()
        if name in definitions or name == "<root>" or name in catalog.raw["tables"]:
            _reject("UNAPPROVED_RELATION")
        definitions[name] = cte
    return definitions


def parse_query(
    query: CompiledQuery, catalog: SemanticCatalog, mode: GateMode
) -> tuple[exp.Select, set[str], int, int]:
    """Reject unsupported SQL before opening a connection or executing a control."""
    try:
        dialect = catalog.dialect
    except (KeyError, ValueError):
        _reject("UNSUPPORTED_DIALECT")
    if query.dialect != dialect:
        _reject("UNSUPPORTED_DIALECT")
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
        tree, tokens = _parse(query.sql_template, params, dialect)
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
        cte_definitions(tree, catalog)
        if mode == GateMode.INTERNAL_CONTROL:
            _check_control(tree, query)
        tables: set[str] = set()
        physical_joins = sum(
            _check_scope(scope, catalog, params, mode, tables)
            for scope in traverse_scope(tree)
        )
        calls = _check_tokens(tokens, tree, dialect)
        _check_trunc_units(tokens, tree, calls, dialect)
        nodes = _nodes(mode, dialect)
        max_rows = catalog.raw["policies"]["max_result_rows"]
        if mode == GateMode.INTERNAL_CONTROL:
            max_rows = 1
        for limit in tree.find_all(exp.Limit):
            cap = _integer(limit.expression, params, "limit", mode)
            if type(cap) is not int or not 0 < cap <= max_rows:
                _reject("LIMIT_VIOLATION")
        if not tree.args.get("limit"):
            _reject("LIMIT_VIOLATION")
        if any(node.key not in nodes for node in tree.walk()):
            _reject("NON_SELECT_STATEMENT")
        outer_cap = _integer(tree.args["limit"].expression, params, "limit", mode)
        assert outer_cap is not None
        return tree, tables, physical_joins, outer_cap
    except AnalysisError:
        raise
    except (SqlglotError, RecursionError, KeyError, IndexError, ValueError):
        _reject("NON_SELECT_STATEMENT")
