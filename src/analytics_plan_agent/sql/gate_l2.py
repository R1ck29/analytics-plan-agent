"""Static uniqueness proofs for CTE inputs to joins in the L1 vocabulary."""

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, Never

from sqlglot import exp

from ..domain.models import SqlParameter
from ..semantic.catalog import SemanticCatalog
from .dialects import SqlDialect
from .gate_l1 import check_join_placement, cte_definitions, is_cast
from .gate_models import (
    ColumnType,
    CteJoinPlan,
    GateLayer,
    GrainKey,
    TypedGrain,
    WarehouseType,
    reject,
)


def _unsafe(scope: str, detail: str, column: str | None = None) -> Never:
    reject(
        "UNSAFE_JOIN",
        layer=GateLayer.L2_STATIC_GRAIN,
        sub_reason=detail,
        scope_name=scope,
        column_or_key=column,
    )


def _unknown(scope: str, column: str | None = None) -> Never:
    reject(
        "UNCLASSIFIABLE_GRAIN",
        layer=GateLayer.L4_DENY_DEFAULT,
        scope_name=scope,
        column_or_key=column,
    )


def _reject_integer_division(scope: str | None = None) -> Never:
    reject(
        "IMPLICIT_INTEGER_DIVISION",
        layer=GateLayer.L2_STATIC_GRAIN,
        scope_name=scope,
    )


def _branches(node: exp.Expression) -> list[exp.Select]:
    if isinstance(node, exp.Union):
        return [*_branches(node.this), *_branches(node.expression)]
    assert isinstance(node, exp.Select)  # L1 admits only SELECT and plain UNION.
    return [node]


def _names(branch: exp.Select, scope: str) -> list[str]:
    names = []
    for projection in branch.expressions:
        if (
            not isinstance(projection, (exp.Alias, exp.Column))
            or not projection.alias_or_name
        ):
            _unsafe(scope, "AMBIGUOUS_CTE_OUTPUT")
        name = projection.alias_or_name.casefold()
        if name in names:
            _unsafe(scope, "DUPLICATE_CTE_ALIAS", name)
        names.append(name)
    return names


def _relations(branch: exp.Select) -> list[exp.Table]:
    relations = []
    if source := branch.args.get("from_"):
        relations.append(source.this)
    relations.extend(join.this for join in branch.args.get("joins", []))
    return relations


@dataclass
class _Binding:
    schema: dict[str, ColumnType]
    grain: TypedGrain | None


type _Bindings = dict[str, _Binding]


def _resolve(col: exp.Column, sources: _Bindings) -> str | None:
    matches = [
        alias
        for alias, source in sources.items()
        if (not col.table or col.table.casefold() == alias)
        and col.name.casefold() in source.schema
    ]
    return matches[0] if len(matches) == 1 else None


def _column_key(expr: exp.Expression, sources: _Bindings, name: str) -> GrainKey | None:
    if not isinstance(expr, exp.Column) or (alias := _resolve(expr, sources)) is None:
        return None
    binding = sources[alias]
    col = expr.name.casefold()
    if binding.grain is None:
        return GrainKey(name, f"col:{col}", binding.schema[col])
    return next(
        (
            GrainKey(name, k.canonical_expr, k.col_type)
            for k in binding.grain.keys
            if k.output_name == col
        ),
        None,
    )


def _literal_matches(value: exp.Expression, typ: ColumnType) -> bool:
    if isinstance(value, exp.Boolean):
        return typ.raw == "BOOLEAN"
    if not isinstance(value, exp.Literal):
        return False
    if value.is_string:
        return typ.raw == "VARCHAR"
    if typ.raw in {"INTEGER", "BIGINT"} and value.is_int:
        bits = {"INTEGER": 32, "BIGINT": 64}[typ.raw]
        return 0 <= int(value.this) < 2 ** (bits - 1)
    return False


def _is_date_cast(expr: exp.Expression) -> bool:
    return isinstance(expr, exp.Cast) and is_cast(expr) and expr.to.is_type("date")


def _is_date_floor(expr: exp.Expression, params: list[SqlParameter]) -> bool:
    if not _is_date_cast(expr):
        return False
    val = expr.this
    if isinstance(val, exp.Placeholder) and val.name.isdigit():
        pos = int(val.name) - 1
        return (
            0 <= pos < len(params)
            and params[pos].kind == "date"
            and params[pos].source == "period"
        )
    if isinstance(val, exp.Literal) and val.is_string:
        try:
            return date.fromisoformat(val.this).isoformat() == val.this
        except ValueError:
            return False
    return False


def _is_monday_of(expr: exp.DateSub) -> bool:
    """Whether a Hive DATE_SUB subtracts the days since Monday from its own column."""
    column, days = expr.this, expr.expression
    if not isinstance(days, exp.Anonymous) or len(days.expressions) != 2:
        return False
    # 1970-01-05 is a Monday.
    monday = exp.DateDiff(
        this=exp.TsOrDsToDate(this=column.copy()),
        expression=exp.TsOrDsToDate(this=exp.Literal.string("1970-01-05")),
    )
    return days.name.upper() == "PMOD" and days.expressions == [
        monday,
        exp.Literal.number(7),
    ]


_HIVE_UNITS = {
    **dict.fromkeys(["MM", "MON", "MONTH"], "month"),
    **dict.fromkeys(["YY", "YYYY", "YEAR"], "year"),
}


def _bucket(
    expr: exp.Expression, sources: _Bindings, dialect: SqlDialect
) -> tuple[str, ColumnType] | None:
    """Name the calendar unit and the type of a date bucket."""
    if not isinstance(expr, (exp.TimestampTrunc, exp.DateSub)):
        return None
    col = _column_key(expr.this, sources, "")
    if col is None or col.col_type.kind not in _TEMPORAL:
        return None
    if isinstance(expr, exp.DateSub):
        return ("week", ColumnType.parse("DATE")) if _is_monday_of(expr) else None
    # L1 proves that a Var unit came from a string literal; any other node (a
    # column, CASE, placeholder) would be a per-row unit.
    node = expr.args.get("unit")
    unit = node.name.lower() if isinstance(node, exp.Var) else ""
    if dialect is SqlDialect.HIVE:
        unit = _HIVE_UNITS.get(unit.upper(), "")
        typ = ColumnType.parse("VARCHAR")
    elif dialect is SqlDialect.TRINO:
        typ = col.col_type
    else:
        typ = ColumnType.parse("TIMESTAMP")
    units = {"day", "week", "month", "quarter", "year"}
    return (unit, typ) if unit in units else None


def _group_key(
    expr: exp.Expression,
    sources: _Bindings,
    name: str,
    params: list[SqlParameter],
    dialect: SqlDialect,
) -> GrainKey | None:
    if isinstance(expr, exp.Column):
        return _column_key(expr, sources, name)
    if isinstance(expr, exp.Coalesce) and len(expr.expressions) == 1:
        col = _column_key(expr.this, sources, name)
        if (
            col
            and col.canonical_expr.startswith("col:")
            and _literal_matches(expr.expressions[0], col.col_type)
        ):
            return GrainKey(name, "coalesce:" + col.canonical_expr[4:], col.col_type)
        return None
    floored = (
        isinstance(expr, exp.Greatest)
        and len(expr.expressions) == 1
        and _is_date_floor(expr.expressions[0], params)
    )
    if floored:
        expr = expr.this
    cast_date = _is_date_cast(expr)
    bucket = _bucket(expr.this if cast_date else expr, sources, dialect)
    if bucket is None:
        return None
    unit, typ = bucket
    canonical = f"date_trunc:{unit}"
    if cast_date:
        # Hive's week bucket is a DATE already, so the cast changes nothing.
        if not isinstance(expr.this, exp.DateSub):
            canonical += ":date"
        typ = ColumnType.parse("DATE")
    if floored and typ.kind not in _TEMPORAL:
        return None  # GREATEST(VARCHAR, DATE) would compare across types.
    return GrainKey(name, canonical, typ)


_TEMPORAL = frozenset([WarehouseType.DATE, WarehouseType.TIMESTAMP])
_INTEGRAL = frozenset([WarehouseType.INTEGER, WarehouseType.BIGINT])
_NUMERIC = _INTEGRAL | {
    WarehouseType.DOUBLE,
    WarehouseType.FLOAT,
    WarehouseType.DECIMAL,
}


def _operand_type(
    expr: exp.Expression, sources: _Bindings, dialect: SqlDialect
) -> ColumnType | None:
    """Type a division operand, including the literals and NULLIF guards it uses."""
    if isinstance(expr, exp.Paren):
        return _operand_type(expr.this, sources, dialect)
    if isinstance(expr, exp.Literal) and expr.is_int and int(expr.this) < 2**31:
        return ColumnType.parse("INTEGER")
    if (
        isinstance(expr, exp.Nullif)
        and isinstance(guard := expr.expression, exp.Literal)
        and guard.is_int
    ):
        return _operand_type(expr.this, sources, dialect)
    return _output_type(expr, sources, dialect)


def _decimal(typ: ColumnType) -> tuple[int, int]:
    """Precision and scale of an exact numeric type, as Trino widens it."""
    if typ.kind in _INTEGRAL:
        return (10 if typ.kind is WarehouseType.INTEGER else 19), 0
    precision, scale = typ.raw.removeprefix("DECIMAL(").rstrip(")").split(",")
    return int(precision), int(scale)


def _quotient_type(
    left: ColumnType | None, right: ColumnType | None, dialect: SqlDialect
) -> ColumnType | None:
    """Type ``left / right`` as the warehouse does.

    Unknown or non-numeric operands leave the quotient unclassified rather than
    guessed; L2 then refuses to compare it across a join or UNION. So do
    DECIMAL quotients in Hive and Databricks, whose scale depends on settings.
    """
    if left is None or right is None or not {left.kind, right.kind} <= _NUMERIC:
        return None
    kinds = {left.kind, right.kind}
    if dialect is SqlDialect.TRINO:
        if kinds <= _INTEGRAL:
            _reject_integer_division()
        if WarehouseType.DOUBLE in kinds:
            return ColumnType.parse("DOUBLE")
        if WarehouseType.FLOAT in kinds:
            return ColumnType.parse("FLOAT")
        (precision, scale), (_, divisor) = _decimal(left), _decimal(right)
        precision = min(38, precision + divisor + max(0, divisor - scale))
        return ColumnType.parse(f"DECIMAL({precision},{max(scale, divisor)})")
    approximate = kinds & {WarehouseType.DOUBLE, WarehouseType.FLOAT}
    if WarehouseType.DECIMAL in kinds and not approximate:
        return None
    return ColumnType.parse("DOUBLE")


def _average_type(value: ColumnType | None, dialect: SqlDialect) -> ColumnType | None:
    # AVG(TIMESTAMP) is not numeric; only numeric inputs are classified.
    if value is None or value.kind not in _NUMERIC:
        return None
    if value.kind is WarehouseType.DECIMAL:
        if dialect is SqlDialect.TRINO:
            return value
        precision, scale = _decimal(value)
        if precision > 34:
            return None
        return ColumnType.parse(f"DECIMAL({precision + 4},{scale + 4})")
    if value.kind is WarehouseType.FLOAT and dialect is SqlDialect.TRINO:
        return value
    return ColumnType.parse("DOUBLE")


def _sum_type(value: ColumnType | None, dialect: SqlDialect) -> ColumnType | None:
    if value is None or value.kind not in _NUMERIC:
        return None
    if value.kind in _INTEGRAL:
        return ColumnType.parse("BIGINT")
    if value.kind is WarehouseType.DECIMAL:
        precision, scale = _decimal(value)
        widest = 38 if dialect is SqlDialect.TRINO else min(38, precision + 10)
        return ColumnType.parse(f"DECIMAL({widest},{scale})")
    single = value.kind is WarehouseType.FLOAT and dialect is SqlDialect.TRINO
    return ColumnType.parse("FLOAT" if single else "DOUBLE")


def _output_type(
    expr: exp.Expression, sources: _Bindings, dialect: SqlDialect
) -> ColumnType | None:
    if isinstance(expr, exp.Column) and (alias := _resolve(expr, sources)) is not None:
        return sources[alias].schema[expr.name.casefold()]
    if isinstance(expr, exp.Count):
        return ColumnType.parse("BIGINT")
    if isinstance(expr, exp.Div):
        return _quotient_type(
            _operand_type(expr.this, sources, dialect),
            _operand_type(expr.expression, sources, dialect),
            dialect,
        )
    if isinstance(expr, exp.Avg):
        return _average_type(_output_type(expr.this, sources, dialect), dialect)
    if isinstance(expr, (exp.Min, exp.Max)):
        return _output_type(expr.this, sources, dialect)
    if isinstance(expr, exp.Cast):
        try:
            return ColumnType.parse(expr.to.sql(dialect=dialect.value), dialect)
        except ValueError:
            return None
    if isinstance(expr, exp.DateDiff):
        return ColumnType.parse("INTEGER")
    if isinstance(expr, exp.DateSub):
        return ColumnType.parse("DATE")
    if isinstance(expr, exp.Anonymous):  # L1 admits only Hive's PMOD.
        types = [_operand_type(e, sources, dialect) for e in expr.expressions]
        integer = ColumnType.parse("INTEGER")
        return integer if types == [integer, integer] else None
    if (
        isinstance(expr, exp.Coalesce)
        and isinstance(expr.this, exp.Sum)
        and expr.expressions == [exp.Literal.number(0)]
    ):
        expr = expr.this
    if isinstance(expr, exp.Sum):
        return _sum_type(_output_type(expr.this, sources, dialect), dialect)
    return None


def _group_positions(
    branch: exp.Select, names: list[str], sources: _Bindings, scope: str
) -> set[int]:
    positions: set[int] = set()
    group = branch.args.get("group")
    for term in group.expressions if group else []:
        if isinstance(term, exp.Literal) and term.is_int:
            index = int(term.this) - 1
        else:
            candidates = []
            for idx, p in enumerate(branch.expressions):
                val = p.unalias()
                matches = val == term
                if isinstance(term, exp.Column):
                    # An input column is resolved before a projection alias.
                    alias = _resolve(term, sources)
                    if alias is not None:
                        matches = (
                            isinstance(val, exp.Column)
                            and _resolve(val, sources) == alias
                            and val.name.casefold() == term.name.casefold()
                        )
                    elif not term.table:
                        matches = names[idx] == term.name.casefold()
                if matches:
                    candidates.append(idx)
            if len(candidates) != 1:
                _unsafe(scope, "AMBIGUOUS_GROUP_KEY")
            index = candidates[0]
        if index in positions or not 0 <= index < len(names):
            _unsafe(scope, "INVALID_GROUP_POSITION")
        positions.add(index)
    return positions


def _aggregation(
    branch: exp.Select,
    names: list[str],
    sources: _Bindings,
    scope: str,
    params: list[SqlParameter],
    dialect: SqlDialect,
) -> tuple[TypedGrain, dict[str, str]]:
    positions = _group_positions(branch, names, sources, scope)
    keys: set[GrainKey] = set()
    types: dict[str, ColumnType] = {}
    labels: dict[str, str] = {}
    for index, projection in enumerate(branch.expressions):
        val, name = projection.unalias(), names[index]
        if index in positions:
            key = _group_key(val, sources, name, params, dialect)
            if key is None:
                _unknown(scope, name)
            keys.add(key)
            types[name] = key.col_type
        elif isinstance(val, exp.Literal) and val.is_string:
            labels[name] = val.this
            types[name] = ColumnType.parse("VARCHAR")
            keys.add(GrainKey(name, "const:varchar", types[name]))
        elif not val.find(exp.AggFunc):
            _unsafe(scope, "UNGROUPED_OUTPUT", name)
        elif typ := _output_type(val, sources, dialect):
            types[name] = typ
    return TypedGrain(frozenset(keys), types), labels


def _terms(expr: exp.Expr) -> list[exp.Expr]:
    if isinstance(expr, exp.Paren):
        return _terms(expr.this)
    if isinstance(expr, exp.And):
        return [*_terms(expr.left), *_terms(expr.right)]
    return [expr]


def _filtered_label(
    branch: exp.Select, keys: dict[str, GrainKey]
) -> tuple[str, str] | None:
    where = branch.args.get("where")
    if not where or not branch.args.get("limit"):
        return None
    for term in _terms(where.this):
        if (
            isinstance(term, exp.EQ)
            and isinstance(term.left, exp.Column)
            and isinstance(term.right, exp.Literal)
            and term.right.is_string
        ):
            name = term.left.name.casefold()
            if name in keys and keys[name].canonical_expr == "const:varchar":
                return name, term.right.this
    return None


def _pass_through(
    branch: exp.Select,
    names: list[str],
    sources: _Bindings,
    scope: str,
    dialect: SqlDialect,
) -> TypedGrain:
    if not sources or branch.args.get("group") or branch.args.get("having"):
        _unsafe(scope, "MISSING_UPSTREAM_GRAIN")
    left = next(iter(sources))
    upstream = sources[left].grain
    if not upstream:
        _unsafe(scope, "MISSING_UPSTREAM_GRAIN")
    required = {key.output_name: key for key in upstream.keys}
    filtered = _filtered_label(branch, required) if len(sources) == 1 else None
    keys = set()
    passed = set()
    types = {}
    for name, p in zip(names, branch.expressions, strict=True):
        val = p.unalias()
        if typ := _output_type(val, sources, dialect):
            types[name] = typ
        if isinstance(val, exp.Column) and _resolve(val, sources) == left:
            key = required.get(val.name.casefold())
            if key:
                if key.output_name in passed:
                    _unsafe(scope, "DUPLICATE_PASSTHROUGH_KEY", name)
                passed.add(key.output_name)
                keys.add(GrainKey(name, key.canonical_expr, key.col_type))
    missing = required.keys() - passed
    if missing and not (
        filtered and missing == {filtered[0]} and len(keys) == len(names)
    ):
        _unsafe(scope, "PARTIAL_GRAIN_JOIN")
    return TypedGrain(
        frozenset(keys),
        types,
        is_passthrough=True,
        source_cte=_relations(branch)[0].name.casefold(),
        filtered_discriminator=filtered if missing else None,
    )


def _plan_join(branch: exp.Select, scope: str, sources: _Bindings) -> CteJoinPlan:
    left_table, right_table = _relations(branch)
    left_alias, right_alias = (
        t.alias_or_name.casefold() for t in (left_table, right_table)
    )
    left, right = sources[left_alias].grain, sources[right_alias].grain
    assert left is not None and right is not None
    lkeys = {k.output_name: k for k in left.keys}
    rkeys = {k.output_name: k for k in right.keys}
    pairs = []
    join = branch.args["joins"][0]
    for term in _terms(join.args["on"]):
        assert isinstance(term, exp.EQ)  # L1 checks orientation and qualification.
        a, b = term.left, term.right
        assert isinstance(a, exp.Column) and isinstance(b, exp.Column)
        if a.table.casefold() == right_alias:
            a, b = b, a
        lhs, rhs = a.name.casefold(), b.name.casefold()
        lt, rt = left.output_types.get(lhs), right.output_types.get(rhs)
        if lt is None or rt is None:
            _unknown(scope, lhs if lt is None else rhs)
        if lt != rt:
            reject(
                "JOIN_KEY_TYPE_MISMATCH",
                layer=GateLayer.L2_STATIC_GRAIN,
                scope_name=scope,
                column_or_key=f"{lhs}={rhs}",
            )
        if lhs in lkeys and rhs in rkeys:
            lc, rc = lkeys[lhs].canonical_expr, rkeys[rhs].canonical_expr
            if (
                lc.startswith("date_trunc:")
                and rc.startswith("date_trunc:")
                and lc != rc
            ):
                _unsafe(scope, "GRAIN_UNIT_MISMATCH", lhs)
        pairs.append((lhs, rhs))
    lhs_names, rhs_names = {l for l, _ in pairs}, {r for _, r in pairs}
    if (
        len(pairs) != len(lhs_names)
        or len(pairs) != len(rhs_names)
        or rhs_names != rkeys.keys()
    ):
        _unsafe(scope, "PARTIAL_GRAIN_JOIN")
    is_left = join.side == "LEFT"
    return CteJoinPlan(
        scope_name=scope,
        left_cte=left_table.name.casefold(),
        right_cte=right_table.name.casefold(),
        join_type="LEFT" if is_left else "INNER",
        classification="equal_grain"
        if not is_left and lhs_names == lkeys.keys()
        else "right_unique",
        on_pairs=pairs,
    )


def analyze_grains(
    tree: exp.Select,
    catalog: SemanticCatalog,
    params: list[SqlParameter],
) -> tuple[dict[str, TypedGrain], list[CteJoinPlan]]:
    """Classify only join inputs and their ancestors, in definition order."""
    # _relations reads only SELECT-attached joins; never classify past others.
    check_join_placement(tree, GateLayer.L2_STATIC_GRAIN)
    dialect = catalog.dialect
    bodies = {
        name: _branches(cte.this)
        for name, cte in cte_definitions(tree, catalog).items()
    }
    bodies["<root>"] = [tree]
    parents: dict[str, set[str]] = {}
    needed = set()
    for scope, branches in bodies.items():
        parents[scope] = set()
        for branch in branches:
            relations = _relations(branch)
            refs = {t.name.casefold() for t in relations if t.name.casefold() in bodies}
            parents[scope].update(refs)
            if len(relations) == 2:
                needed.update(refs)
    for scope in reversed(bodies):
        if scope in needed:
            needed.update(parents[scope])

    grains: dict[str, TypedGrain] = {}
    joins: list[CteJoinPlan] = []
    for scope, branches in bodies.items():
        schemas = []
        labels = []
        expected_names = _names(branches[0], scope) if scope in needed else []
        for branch in branches:
            sources: _Bindings = {}
            relations = _relations(branch)
            for table in relations:
                name, alias = table.name.casefold(), table.alias_or_name.casefold()
                if alias in sources:
                    # A second binding would silently replace the first one.
                    _unsafe(scope, "DUPLICATE_SOURCE_ALIAS", alias)
                if name in grains:
                    sources[alias] = _Binding(grains[name].output_types, grains[name])
                elif name in catalog.raw["tables"] and scope in needed:
                    schema = catalog.raw["tables"][name]["column_types"]
                    sources[alias] = _Binding(
                        {c: ColumnType.parse(t, dialect) for c, t in schema.items()},
                        None,
                    )
            if len(sources) == 2 and all(s.grain is not None for s in sources.values()):
                joins.append(_plan_join(branch, scope, sources))
            elif len(relations) == 2 and any(
                t.name.casefold() in bodies for t in relations
            ):
                # Every join that reads a CTE must be planned and probed.
                _unknown(scope)
            if scope not in needed:
                continue
            names = _names(branch, scope)
            if names != expected_names:
                _unsafe(scope, "UNION_POSITIONAL_MISMATCH")
            if any(p.find(exp.AggFunc) for p in branch.expressions):
                grain, discriminators = _aggregation(
                    branch, names, sources, scope, params, dialect
                )
            else:
                grain = _pass_through(branch, names, sources, scope, dialect)
                discriminators = {}
            schemas.append(grain)
            labels.append(discriminators)
        if not schemas:
            continue
        first = schemas[0]
        if len(schemas) > 1:
            if any(s.output_types.keys() != set(expected_names) for s in schemas):
                _unknown(scope)
            if any(s.output_types != first.output_types for s in schemas):
                reject(
                    "UNION_TYPE_MISMATCH",
                    layer=GateLayer.L2_STATIC_GRAIN,
                    scope_name=scope,
                )
            if any(s.keys != first.keys for s in schemas):
                _unsafe(scope, "UNION_GRAIN_MISMATCH")
            if not any(
                all(col in lab for lab in labels)
                and len({lab[col] for lab in labels}) == len(labels)
                for col in labels[0]
            ):
                _unsafe(scope, "DUPLICATE_UNION_DISCRIMINATOR")
        grains[scope] = first
    return grains, joins


# How Trino types a number: INTEGER/BIGINT, DOUBLE/REAL, or a DECIMAL with a
# fractional part. None covers everything else, including DECIMAL(p, 0), which
# also truncates.
type _Number = Literal["integer", "approximate", "decimal"] | None
_FRACTIONAL = {"approximate", "decimal"}


def _number(typ: ColumnType | None) -> _Number:
    if typ is None or typ.kind not in _NUMERIC:
        return None
    if typ.kind in _INTEGRAL:
        return "integer"
    if typ.kind is not WarehouseType.DECIMAL:
        return "approximate"
    return "decimal" if _decimal(typ)[1] else None


def _common(numbers: list[_Number]) -> _Number:
    """The number a common supertype holds: one fraction makes it fractional."""
    if "approximate" in numbers:
        return "approximate"
    if "decimal" in numbers:
        return "decimal"
    return "integer" if numbers and set(numbers) == {"integer"} else None


def _choices(expr: exp.Expr) -> list[exp.Expression] | None:
    """Subexpressions whose common supertype is the type of ``expr``."""
    if isinstance(expr, (exp.Paren, exp.Neg, exp.Nullif, exp.Min, exp.Max, exp.Sum)):
        return [expr.this]
    if isinstance(expr, (exp.Add, exp.Sub, exp.Mul)):
        return [expr.this, expr.expression]
    if isinstance(expr, (exp.Coalesce, exp.Greatest, exp.Least)):
        return [expr.this, *expr.expressions]
    if isinstance(expr, exp.If):
        values = [expr.args["true"], expr.args.get("false")]
    elif isinstance(expr, exp.Case):
        values = [*(i.args["true"] for i in expr.args["ifs"]), expr.args.get("default")]
    else:
        return None
    return [v for v in values if v is not None and not isinstance(v, exp.Null)]


def _evaluate(expr: exp.Expr, columns: dict[str, dict[str, _Number]]) -> _Number:
    """Classify a Trino expression; an unproven one is None."""
    if (choices := _choices(expr)) is not None:
        return _common([_evaluate(c, columns) for c in choices])
    if isinstance(expr, exp.Column):
        name = expr.name.casefold()
        found = [
            schema[name]
            for alias, schema in columns.items()
            if expr.table.casefold() in ("", alias) and name in schema
        ]
        return found[0] if len(found) == 1 else None
    if isinstance(expr, exp.Literal) and not expr.is_string:
        if expr.is_int:
            return "integer"
        if "e" in expr.this.lower():
            return "approximate"
        return "decimal" if re.search(r"\.\d", expr.this) else None
    if isinstance(expr, (exp.Count, exp.Extract)):
        return "integer"
    if isinstance(expr, exp.Div):
        # check_integer_division visits this node as well.
        operands = [_evaluate(o, columns) for o in (expr.this, expr.expression)]
        return "approximate" if "approximate" in operands else "decimal"
    if isinstance(expr, exp.Avg):
        # AVG of an integer is a DOUBLE, AVG of a DECIMAL keeps its scale.
        number = _evaluate(expr.this, columns)
        return "approximate" if number == "integer" else number
    if isinstance(expr, exp.Round):
        number = _evaluate(expr.this, columns)
        # ROUND(DECIMAL) without a scale returns DECIMAL(p, 0).
        return None if number == "decimal" and not expr.args.get("decimals") else number
    if isinstance(expr, exp.Cast):
        return _number(_output_type(expr, {}, SqlDialect.TRINO))
    return None


def check_integer_division(
    tree: exp.Select, catalog: SemanticCatalog, params: list[SqlParameter]
) -> None:
    """Reject any Trino division not proven to keep its fraction.

    Trino truncates BIGINT / BIGINT, which turns every ratio of counts into 0.
    Unlike the grain analysis this covers every scope, joined or not. Hive and
    Databricks return a fraction for the same expression.
    """
    if catalog.dialect is not SqlDialect.TRINO:
        return
    # A bound number divides as the equal literal does.
    tree = tree.copy()
    for slot in list(tree.find_all(exp.Placeholder)):
        value = params[int(slot.name) - 1].value
        if type(value) in {int, Decimal}:
            text = f"{value:f}" if isinstance(value, Decimal) else str(value)
            slot.replace(exp.Literal(this=text, is_string=False))
    schemas: dict[str, dict[str, _Number]] = {
        table: {c: _number(catalog.column_type(table, c)) for c in rule["column_types"]}
        for table, rule in catalog.raw["tables"].items()
    }
    bodies = [(cte.alias.casefold(), _branches(cte.this)) for cte in tree.ctes]
    for scope, branches in [*bodies, ("<root>", [tree])]:
        outputs: list[list[_Number]] = []
        for branch in branches:
            columns = {
                t.alias_or_name.casefold(): schemas.get(t.name.casefold(), {})
                for t in _relations(branch)
            }
            for clause in branch.iter_expressions():
                if isinstance(clause, exp.With):
                    continue  # Each CTE is checked against its own sources.
                for division in clause.find_all(exp.Div):
                    operands = [division.this, division.expression]
                    if _FRACTIONAL.isdisjoint(_evaluate(o, columns) for o in operands):
                        _reject_integer_division(scope)
            outputs.append([_evaluate(p.unalias(), columns) for p in branch.selects])
        # Only an alias or a column names an output; sqlglot would call
        # CAST(n AS DOUBLE) "n" too and overwrite the real column.
        names = [
            p.alias_or_name.casefold()
            if isinstance(p, (exp.Alias, exp.Column))
            else None
            for p in branches[0].selects
        ]
        merged = [_common(list(numbers)) for numbers in zip(*outputs, strict=False)]
        schemas[scope] = {
            name: number
            for name, number in zip(names, merged, strict=False)
            if name is not None
        }
