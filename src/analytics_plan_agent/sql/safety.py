"""Public SQL safety boundary. Static checks never open a database."""

from sqlglot.errors import SqlglotError

from ..domain.models import CompiledQuery
from ..semantic.catalog import SemanticCatalog
from .fingerprint import fingerprint
from .gate_l1 import parse_query
from .gate_l2 import analyze_grains, check_integer_division
from .gate_l3 import check_query_runtime
from .gate_models import GateLayer, GateMode, RawSqlDraft, StaticGateReport, reject


def check_query_static(
    query: CompiledQuery, catalog: SemanticCatalog, *, mode: GateMode | None = None
) -> StaticGateReport:
    mode = mode or GateMode(query.origin)
    tree, tables, physical, cap = parse_query(query, catalog, mode)
    try:
        _, joins = analyze_grains(tree, catalog, query.params)
        check_integer_division(tree, catalog, query.params)
    except (SqlglotError, RecursionError, KeyError, IndexError):
        reject("UNCLASSIFIABLE_GRAIN", layer=GateLayer.L4_DENY_DEFAULT)
    policies = catalog.raw["policies"]
    probes = int("dim_merchants" in tables) + 2 * physical + 3 * len(joins)
    if (
        len(joins) > policies["max_cte_joins"]
        or probes > policies["max_runtime_probes"]
    ):
        reject("QUERY_TOO_COMPLEX", layer=GateLayer.L1_SYNTAX)
    return StaticGateReport(
        mode=mode,
        referenced_tables=sorted(tables),
        output_columns=[
            p.output_name or p.sql(dialect=catalog.dialect.value) for p in tree.selects
        ],
        estimated_max_rows=cap,
        cte_names=[cte.alias for cte in tree.ctes],
        cte_joins=joins,
        physical_dim_joins=physical,
        planned_probes=probes,
    )


def check_query(query: CompiledQuery, catalog: SemanticCatalog) -> StaticGateReport:
    return check_query_static(query, catalog)


def build_raw_query(draft: RawSqlDraft, catalog: SemanticCatalog) -> CompiledQuery:
    candidate = CompiledQuery(
        origin="raw_sql",
        dialect=catalog.dialect,
        sql_template=draft.sql,
        params=draft.params,
        referenced_tables=[],
        output_columns=[],
        estimated_max_rows=0,
        semantic_version=catalog.version,
        query_fingerprint=fingerprint(draft.sql, draft.params, catalog.version),
    )
    report = check_query_static(candidate, catalog)
    return candidate.model_copy(
        update={
            "referenced_tables": report.referenced_tables,
            "output_columns": report.output_columns,
            "estimated_max_rows": report.estimated_max_rows,
        }
    )


__all__ = [
    "build_raw_query",
    "check_query",
    "check_query_runtime",
    "check_query_static",
]
