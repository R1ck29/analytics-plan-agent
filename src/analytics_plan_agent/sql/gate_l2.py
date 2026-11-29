"""Static uniqueness proofs for CTE inputs to joins in the L1 vocabulary."""

from dataclasses import dataclass
from datetime import date
from typing import Never

from sqlglot import exp

from ..domain.models import SqlParameter
from ..semantic.catalog import SemanticCatalog
from .gate_l1 import check_join_placement, cte_definitions
from .gate_models import (
    ColumnType,
    CteJoinPlan,
    DuckDBType,
    GateLayer,
    GrainKey,
    TypedGrain,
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
    if typ.raw in {"INTEGER", "BIGINT", "HUGEINT"} and value.is_int:
        bits = {"INTEGER": 32, "BIGINT": 64, "HUGEINT": 128}[typ.raw]
        return 0 <= int(value.this) < 2 ** (bits - 1)
    return False


def _is_date_floor(expr: exp.Expression, params: list[SqlParameter]) -> bool:
    if not isinstance(expr, exp.Cast) or not expr.to.is_type("date"):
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


def _group_key(
    expr: exp.Expression, sources: _Bindings, name: str, params: list[SqlParameter]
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
    cast_date = isinstance(expr, exp.Cast) and expr.to.is_type("date")
    if cast_date or (
        isinstance(expr, exp.Greatest)
        and len(expr.expressions) == 1
        and _is_date_floor(expr.expressions[0], params)
    ):
        expr = expr.this
    if isinstance(expr, (exp.TimestampTrunc, exp.DateTrunc)):
        col = _column_key(expr.this, sources, name)
        # SQLGlot normalizes a quoted unit to Var or keeps a string Literal; any
        # other node (a column, CASE, placeholder) is a per-row unit whose name is
        # not the truncation DuckDB applies. L1 proves each Var came from a string.
        node = expr.args.get("unit")
        literal = isinstance(node, exp.Var) or (
            isinstance(node, exp.Literal) and node.is_string
        )
        unit = node.name.lower() if literal and node is not None else ""
        if (
            col
            and col.col_type.raw in {"DATE", "TIMESTAMP"}
            and unit in {"day", "week", "month", "quarter", "year"}
        ):
            suffix = ":date" if cast_date else ""
            return GrainKey(
                name,
                f"date_trunc:{unit}{suffix}",
                ColumnType.parse("DATE" if cast_date else "TIMESTAMP"),
            )
    return None


_NUMERIC = frozenset(
    [
        DuckDBType.INTEGER,
        DuckDBType.BIGINT,
        DuckDBType.HUGEINT,
        DuckDBType.DOUBLE,
        DuckDBType.FLOAT,
        DuckDBType.DECIMAL,
    ]
)


def _operand_type(expr: exp.Expression, sources: _Bindings) -> ColumnType | None:
    """Type a division operand, including the literals and NULLIF guards it uses."""
    if isinstance(expr, exp.Paren):
        return _operand_type(expr.this, sources)
    if isinstance(expr, exp.Literal) and expr.is_int and int(expr.this) < 2**31:
        return ColumnType.parse("INTEGER")
    if (
        isinstance(expr, exp.Nullif)
        and isinstance(guard := expr.expression, exp.Literal)
        and guard.is_int
    ):
        return _operand_type(expr.this, sources)
    return _output_type(expr, sources)


def _quotient_type(
    left: ColumnType | None, right: ColumnType | None
) -> ColumnType | None:
    """DuckDB's ``/`` type: FLOAT unless a DOUBLE is involved, else DOUBLE.

    Unknown or non-numeric operands leave the quotient unclassified rather than
    guessed; L2 then refuses to compare it across a join or UNION.
    """
    if left is None or right is None or not {left.kind, right.kind} <= _NUMERIC:
        return None
    kinds = {left.kind, right.kind}
    single = DuckDBType.FLOAT in kinds and DuckDBType.DOUBLE not in kinds
    return ColumnType.parse("FLOAT" if single else "DOUBLE")


def _output_type(expr: exp.Expression, sources: _Bindings) -> ColumnType | None:
    if isinstance(expr, exp.Column) and (alias := _resolve(expr, sources)) is not None:
        return sources[alias].schema[expr.name.casefold()]
    if isinstance(expr, exp.Count):
        return ColumnType.parse("BIGINT")
    if isinstance(expr, exp.Div):
        return _quotient_type(
            _operand_type(expr.this, sources), _operand_type(expr.expression, sources)
        )
    if isinstance(expr, exp.Avg):
        # AVG(TIMESTAMP) is a TIMESTAMP; only numeric inputs average to DOUBLE.
        value_type = _output_type(expr.this, sources)
        numeric = value_type is not None and value_type.kind in _NUMERIC
        return ColumnType.parse("DOUBLE") if numeric else None
    if isinstance(expr, (exp.Min, exp.Max)):
        return _output_type(expr.this, sources)
    if isinstance(expr, exp.Cast):
        try:
            raw = expr.to.sql(dialect="duckdb")
            aliases = {
                "INT": "INTEGER",
                "INT128": "HUGEINT",
                "TEXT": "VARCHAR",
                "REAL": "FLOAT",
            }
            return ColumnType.parse(aliases.get(raw, raw))
        except ValueError:
            return None
    if (
        isinstance(expr, exp.Coalesce)
        and isinstance(expr.this, exp.Sum)
        and expr.expressions == [exp.Literal.number(0)]
    ):
        expr = expr.this
    if isinstance(expr, exp.Sum) and (value_type := _output_type(expr.this, sources)):
        if value_type.raw.startswith("DECIMAL("):
            return ColumnType.parse("DECIMAL(38," + value_type.raw.split(",")[1])
        if value_type.raw in {"INTEGER", "BIGINT", "HUGEINT"}:
            return ColumnType.parse("HUGEINT")
        if value_type.raw in {"DOUBLE", "FLOAT"}:
            return ColumnType.parse("DOUBLE")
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
                    # DuckDB resolves an input column before a projection alias.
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
) -> tuple[TypedGrain, dict[str, str]]:
    positions = _group_positions(branch, names, sources, scope)
    keys: set[GrainKey] = set()
    types: dict[str, ColumnType] = {}
    labels: dict[str, str] = {}
    for index, projection in enumerate(branch.expressions):
        val, name = projection.unalias(), names[index]
        if index in positions:
            key = _group_key(val, sources, name, params)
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
        elif typ := _output_type(val, sources):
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
    branch: exp.Select, names: list[str], sources: _Bindings, scope: str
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
        if typ := _output_type(val, sources):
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
                        {c: ColumnType.parse(t) for c, t in schema.items()}, None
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
                    branch, names, sources, scope, params
                )
            else:
                grain, discriminators = _pass_through(branch, names, sources, scope), {}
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
