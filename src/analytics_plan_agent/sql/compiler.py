"""Compile a validated logical plan into bounded, positional warehouse SQL."""

from dataclasses import dataclass, field
from datetime import date

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import (
    AnalysisPlan,
    CompiledQuery,
    DateRange,
    SqlParameter,
)
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.fingerprint import fingerprint

TXN = "fact_transactions"
SESS = "fact_sessions"
DIM = "dim_merchants"


def csv(names: list[str]) -> str:
    return ", ".join(names)


def periods(plan: AnalysisPlan) -> list[tuple[str, DateRange]]:
    if plan.status != "ready" or plan.primary_period is None:
        raise AnalysisError(
            "PLAN_RULE_INVALID", "A ready plan requires a primary period."
        )
    entries = [("current", plan.primary_period)]
    if plan.comparison_period:
        entries.append(("reference", plan.comparison_period))
    return entries


def base_metrics(plan: AnalysisPlan, catalog: SemanticCatalog) -> list[str]:
    bases: list[str] = []
    for metric in plan.metrics:
        rule = catalog.raw["derived_metrics"].get(metric)
        bases.extend([rule["numerator"], rule["denominator"]] if rule else [metric])
    # Every distinct-user bound has an independent transaction count.
    if "unique_users" in bases:
        bases.append("transactions")
    return list(dict.fromkeys(bases))


@dataclass
class Bindings:
    params: list[SqlParameter] = field(default_factory=list)

    def bind(self, param: SqlParameter) -> str:
        self.params.append(param)
        return "?"

    def period(self, value: date) -> str:
        return self.bind(SqlParameter(kind="date", value=value, source="period"))

    def limit(self, value: int) -> str:
        return self.bind(SqlParameter(kind="integer", value=value, source="limit"))


@dataclass
class FactScan:
    """The shared population for metric, cardinality and reconciliation queries."""

    table: str
    plan: AnalysisPlan
    period: DateRange
    catalog: SemanticCatalog
    bindings: Bindings

    @property
    def alias(self) -> str:
        return "f" if self.table == TXN else "s"

    @property
    def date_column(self) -> str:
        return f"{self.alias}.{self.catalog.raw['tables'][self.table]['date_column']}"

    @property
    def joins_dimension(self) -> bool:
        dims = [*self.plan.dimensions, *(f.dimension for f in self.plan.filters)]
        return any(
            self.catalog.raw["dimensions"][d]["source_table"] == DIM for d in dims
        )

    def dimension(self, name: str) -> str:
        rule = self.catalog.raw["dimensions"][name]
        if rule["type"] == "date":
            template = rule["expression_templates"][self.catalog.dialect.value]
            bucket = template.format(date_col=self.date_column)
            return f"GREATEST({bucket}, CAST({self.bindings.period(self.period.start)} AS DATE))"
        expr = rule["expression"]
        return f"{self.alias}.{expr}" if expr.isidentifier() else expr

    def population(
        self, *, include_filters: bool = True, join_dim: bool | None = None
    ) -> str:
        join_dim = self.joins_dimension if join_dim is None else join_dim
        source = f"FROM {self.table} AS {self.alias}"
        if join_dim:
            source += (
                f" LEFT JOIN {DIM} AS d ON {self.alias}.merchant_id = d.merchant_id"
            )
        conditions = [
            f"{self.date_column} >= {self.bindings.period(self.period.start)}",
            f"{self.date_column} < {self.bindings.period(self.period.end_exclusive)}",
            *self.catalog.raw["tables"][self.table]["base_predicates"],
        ]
        if include_filters:
            for filt in self.plan.filters:
                expr = self.dimension(filt.dimension)
                marks = [
                    self.bindings.bind(
                        SqlParameter(kind="string", value=v, source="filter")
                    )
                    for v in filt.values
                ]
                if filt.operator == "eq":
                    conditions.append(f"{expr} = {marks[0]}")
                else:
                    op = "IN" if filt.operator == "in" else "NOT IN"
                    conditions.append(f"{expr} {op} ({csv(marks)})")
        return f"{source}\nWHERE " + " AND ".join(conditions)

    def aggregate(self, bases: list[str], label: str) -> str:
        selections = [f"'{label}' AS period_label"]
        selections += [f"{self.dimension(d)} AS {d}" for d in self.plan.dimensions]
        for m in bases:
            expr = self.catalog.raw["base_metrics"][m]["expression"]
            if m == "gross_volume":
                expr = f"COALESCE({expr}, 0)"
            selections.append(f"{expr} AS {m}")
        sql = f"SELECT {csv(selections)}\n{self.population()}"
        if self.plan.dimensions:
            threshold = self.bindings.bind(
                SqlParameter(
                    kind="integer",
                    value=self.catalog.raw["policies"]["min_group_users"],
                    source="policy",
                )
            )
            sql += f"\nGROUP BY {csv([str(i + 2) for i in range(len(self.plan.dimensions))])}"
            sql += f"\nHAVING COUNT(DISTINCT {self.alias}.user_id) >= {threshold}"
        return sql


def build_query(
    sql: str,
    bindings: Bindings,
    tables: set[str],
    columns: list[str],
    cap: int,
    catalog: SemanticCatalog,
) -> CompiledQuery:
    return CompiledQuery(
        dialect=catalog.dialect,
        sql_template=sql,
        params=bindings.params,
        referenced_tables=sorted(tables),
        output_columns=columns,
        estimated_max_rows=cap,
        semantic_version=catalog.version,
        query_fingerprint=fingerprint(sql, bindings.params, catalog.version),
    )


def _joined(facts: dict[str, list[str]], grain: list[str]) -> str:
    """Keep a grain key only when it survives suppression in every fact.

    Each fact CTE drops groups below ``min_group_users`` independently, so an
    outer join would turn a suppressed side into fabricated zeros.
    """
    keys = [f"t.{d} AS {d}" for d in grain]
    values = [
        f"{alias}.{metric} AS {metric}"
        for table, alias in [(TXN, "t"), (SESS, "s")]
        for metric in facts[table]
    ]
    on = " AND ".join(f"t.{d} = s.{d}" for d in grain)
    return f"SELECT {csv(keys + values)} FROM txn_agg AS t INNER JOIN sess_agg AS s ON {on}"


def compile_query(plan: AnalysisPlan, catalog: SemanticCatalog) -> CompiledQuery:
    from analytics_plan_agent.planning.validator import validate_plan

    plan = validate_plan(plan, catalog)
    bounds = periods(plan)
    bindings = Bindings()
    bases = base_metrics(plan, catalog)
    facts: dict[str, list[str]] = {}
    for metric in bases:
        facts.setdefault(catalog.raw["base_metrics"][metric]["table"], []).append(
            metric
        )
    tables = set(facts)
    ctes = []
    relation = "grouped"
    for table, metrics in facts.items():
        name = (
            relation if len(facts) == 1 else ("txn_agg" if table == TXN else "sess_agg")
        )
        branches = []
        for label, period in bounds:
            scan = FactScan(table, plan, period, catalog, bindings)
            if scan.joins_dimension:
                tables.add(DIM)
            branches.append(scan.aggregate(metrics, label))
        ctes.append(name + " AS (\n" + "\nUNION ALL\n".join(branches) + "\n)")
    grain = ["period_label", *plan.dimensions]
    if len(facts) == 2:
        ctes.append(f"{relation} AS (\n{_joined(facts, grain)}\n)")
    compare = plan.intent == "period_compare"
    dims: list[str] = list(plan.dimensions)
    public = (["period_label"] if compare else []) + dims + list(plan.metrics)
    proofs = [b for b in bases if b not in plan.metrics]
    columns = public + ["proof_" + b for b in proofs]
    projection = (["period_label"] if compare else []) + dims
    for m in plan.metrics:
        rule = catalog.raw["derived_metrics"].get(m)
        if rule:
            projection.append(
                f"CAST({rule['numerator']} AS DOUBLE) / NULLIF({rule['denominator']}, 0) AS {m}"
            )
        else:
            projection.append(str(m))
    projection.extend(f"{b} AS proof_{b}" for b in proofs)
    ctes.append(f"measures AS (SELECT {csv(projection)} FROM {relation})")
    order = list(dims)
    rank_metric = plan.sort.metric if plan.sort else plan.metrics[0]
    direction = plan.sort.direction.upper() if plan.sort else "DESC"
    if plan.sort or plan.top_n:
        order.insert(0, f"{rank_metric} {direction}")
    source = "measures"
    select_columns = columns.copy()
    cap = catalog.raw["policies"]["max_result_rows"]
    if plan.top_n:
        cap = min(cap, plan.top_n * (2 if compare else 1))
    if compare:
        if plan.top_n:
            ctes.append(
                f"top_keys AS (SELECT {csv(dims)} FROM measures WHERE period_label = 'current' "
                f"ORDER BY {csv(order)} LIMIT {bindings.limit(plan.top_n)})"
            )
            on = " AND ".join(f"m.{d} = k.{d}" for d in dims)
            source = f"measures AS m INNER JOIN top_keys AS k ON {on}"
            select_columns = [f"m.{c}" for c in columns]
            order = [f"m.{d}" for d in dims]
        order.append("period_label")
    sql = "WITH " + ",\n".join(ctes) + f"\nSELECT {csv(select_columns)} FROM {source}"
    if order:
        sql += f" ORDER BY {csv(order)}"
    sql += f" LIMIT {bindings.limit(cap)}"
    return build_query(sql, bindings, tables, columns, cap, catalog)
