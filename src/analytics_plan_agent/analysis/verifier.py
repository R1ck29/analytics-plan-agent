"""Verify an approved aggregate against independent controls in the same snapshot."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation

import sqlglot
from sqlglot import exp

from ..domain.errors import AnalysisError
from ..domain.models import (
    AnalysisIntent,
    AnalysisPlan,
    Cell,
    CompiledQuery,
    QueryResult,
    QueryWarning,
    VerificationCheck,
    VerificationReport,
)
from ..semantic.catalog import SemanticCatalog
from ..sql.compiler import (
    DIM,
    SESS,
    TXN,
    Bindings,
    FactScan,
    base_metrics,
    build_query,
    compile_query,
    periods,
)
from ..sql.safety import check_query

type Runner = Callable[[CompiledQuery], QueryResult]


@dataclass
class Audit:
    checks: list[VerificationCheck] = field(default_factory=list)
    warnings: dict[str, QueryWarning] = field(default_factory=dict)
    fanout: float | None = None
    coverage: float | None = None

    def check(self, name: str, ok: bool, error: str) -> None:
        self.checks.append(
            VerificationCheck(name=name, passed=ok, details="PASS" if ok else error)
        )

    def warn(self, code: str, message: str) -> None:
        self.warnings[code] = QueryWarning(code=code, message=message)

    def report(self) -> VerificationReport:
        return VerificationReport(
            passed=all(c.passed for c in self.checks),
            checks=self.checks,
            warnings=list(self.warnings.values()),
            fanout_ratio=self.fanout,
            total_coverage_ratio=self.coverage,
        )


def _decimal(value: Cell) -> Decimal:
    if not isinstance(value, (int, float, Decimal)):
        raise TypeError("Expected a numeric aggregate")
    return Decimal(str(value))


def _base(row: dict[str, Cell], name: str) -> Decimal:
    return _decimal(row[name] if name in row else row["proof_" + name])


@dataclass
class Controls:
    catalog: SemanticCatalog
    run: Runner

    def counts(
        self,
        body: str,
        bindings: Bindings,
        tables: set[str],
        distinct: str | None = None,
        ctes: str = "",
    ) -> tuple[int, int]:
        projection = "COUNT(1) AS population"
        columns = ["population"]
        if distinct:
            projection += f", COUNT(DISTINCT {distinct}) AS distinct_keys"
            columns.append("distinct_keys")
        # The gate admits only a top-level WITH, so upstream CTEs precede audit.
        prefix = f"{ctes}, " if ctes else ""
        sql = f"WITH {prefix}audit AS ({body}) SELECT {', '.join(columns)} FROM audit LIMIT {bindings.limit(1)}"
        sql = sql.replace("{projection}", projection)
        row = self.run(
            build_query(sql, bindings, tables, columns, 1, self.catalog)
        ).rows[0]
        population = int(_decimal(row["population"]))
        keys = int(_decimal(row["distinct_keys"])) if distinct else population
        return population, keys

    def fact_count(self, scan: FactScan, join: bool) -> int:
        source = scan.population(include_filters=False, join_dim=join)
        tables = {scan.table, DIM} if join else {scan.table}
        return self.counts("SELECT {projection} " + source, scan.bindings, tables)[0]

    def raw_groups(self, scan: FactScan) -> int:
        grain = ", ".join(scan.dimension(d) for d in scan.plan.dimensions)
        source = scan.population()
        tables = {scan.table, DIM} if scan.joins_dimension else {scan.table}
        return self.counts(
            "SELECT {projection} " + source, scan.bindings, tables, f"({grain})"
        )[1]


def _cardinalities(
    plan: AnalysisPlan, query: CompiledQuery, controls: Controls, audit: Audit
) -> None:
    """Measure both sides of joins and the actual pre-aggregation CTEs before their join."""
    facts = set(query.referenced_tables) & {TXN, SESS}
    ratios: list[float] = []
    if DIM in query.referenced_tables:
        rows, keys = controls.counts(
            "SELECT {projection} FROM dim_merchants AS d",
            Bindings(),
            {DIM},
            "d.merchant_id",
        )
        ratios.append(rows / max(keys, 1) if rows else 1.0)
        for table in sorted(facts):
            for _, period in periods(plan):
                counts = [
                    controls.fact_count(
                        FactScan(table, plan, period, controls.catalog, Bindings()),
                        join,
                    )
                    for join in (False, True)
                ]
                ratios.append(counts[1] / counts[0] if counts[0] else 1.0)
    if plan.dimensions or len(facts) == 2:
        ast = sqlglot.parse_one(query.sql_template, read="duckdb", into=exp.Select)
        offset = 0
        fact_rows: list[int] = []
        chain_tables: set[str] = set()
        for cte in ast.ctes:
            if cte.alias not in {"txn_agg", "sess_agg", "grouped"}:
                continue
            physical = {t.name for t in cte.this.find_all(exp.Table)} & set(
                query.referenced_tables
            )
            if not physical:
                continue
            table = next(iter(physical & facts))
            sql = cte.this.sql(dialect="duckdb")
            count = len(list(cte.this.find_all(exp.Placeholder)))
            bindings = Bindings(query.params[offset : offset + count].copy())
            offset += count
            grain_sql = ", ".join(["period_label", *plan.dimensions])
            rows, grains = controls.counts(
                "SELECT {projection} FROM buckets",
                bindings,
                physical,
                f"({grain_sql})",
                ctes=f"buckets AS ({sql})",
            )
            ratios.append(rows / max(grains, 1) if rows else 1.0)
            fact_rows.append(rows)
            chain_tables |= physical
            if plan.dimensions:
                unfiltered = sum(
                    controls.raw_groups(
                        FactScan(table, plan, period, controls.catalog, Bindings())
                    )
                    for _, period in periods(plan)
                )
                if unfiltered > rows:
                    audit.warn(
                        "SMALL_GROUP_SUPPRESSED",
                        "Groups below the distinct-user threshold were omitted.",
                    )
        if len(facts) == 2 and plan.dimensions:
            # A key that survives in one fact but not the other is suppressed
            # by the combining join; count the combined grain independently.
            chain = ", ".join(
                f"{cte.alias} AS ({cte.this.sql(dialect='duckdb')})"
                for cte in ast.ctes
                if cte.alias in {"txn_agg", "sess_agg", "grouped"}
            )
            combined = controls.counts(
                "SELECT {projection} FROM grouped",
                Bindings(query.params[:offset].copy()),
                chain_tables,
                ctes=chain,
            )[0]
            if combined < max(fact_rows, default=0):
                audit.warn(
                    "SMALL_GROUP_SUPPRESSED",
                    "Groups below the distinct-user threshold were omitted.",
                )
    audit.fanout = max(ratios, key=lambda r: abs(r - 1)) if ratios else None
    audit.check(
        "JOIN Fan-Out Check", all(r == 1 for r in ratios), "JOIN_FANOUT_DETECTED"
    )


def _validate_rows(
    plan: AnalysisPlan, result: QueryResult, catalog: SemanticCatalog, audit: Audit
) -> None:
    ranges = dict(periods(plan))
    seen: set[tuple] = set()
    valid_buckets = True
    valid_metrics = True
    for row in result.rows:
        label = str(row.get("period_label", "current"))
        period = ranges.get(label)
        key = tuple(row[d] for d in plan.dimensions)
        valid_buckets &= period is not None and (label, key) not in seen
        seen.add((label, key))
        for dimension in plan.dimensions:
            value = row[dimension]
            if dimension in {"month", "week"}:
                valid_buckets &= (
                    isinstance(value, date)
                    and period is not None
                    and period.start <= value < period.end_exclusive
                )
            elif value == "UNKNOWN":
                audit.warn(
                    "NULL_DIMENSION_NORMALIZED",
                    "Missing dimension values are shown as UNKNOWN.",
                )
        bases = {m: _base(row, m) for m in base_metrics(plan, catalog)}
        valid_metrics &= all(v.is_finite() and v >= 0 for v in bases.values())
        if "unique_users" in bases:
            valid_metrics &= bases["unique_users"] <= bases["transactions"]
            valid_buckets &= (
                not plan.dimensions
                or bases["unique_users"] >= catalog.raw["policies"]["min_group_users"]
            )
        for metric in plan.metrics:
            rule = catalog.raw["derived_metrics"].get(metric)
            if not rule:
                continue
            denom = bases[rule["denominator"]]
            actual = None if row[metric] is None else _decimal(row[metric])
            if not denom or (actual is not None and not actual.is_finite()):
                row[metric] = None
                audit.warn(
                    "ZERO_DENOMINATOR", "An undefined metric is reported as null."
                )
                continue
            expected = bases[rule["numerator"]] / denom
            tol = Decimal("0.01" if rule["unit"] == "currency_usd" else "1e-9")
            valid_metrics &= actual is not None and abs(actual - expected) <= tol
            if metric == "conversion_rate":
                valid_metrics &= actual is not None and 0 <= actual <= 1
    if plan.intent == "period_compare" and any(
        (label, key) not in seen for _, key in seen for label in ranges
    ):
        audit.warn(
            "MISSING_COMPARISON_PERIOD",
            "A segment has no value in one of the requested periods.",
        )
    audit.check("Derived Metric Check", valid_metrics, "RESULT_CONTRACT_FAILED")
    audit.check(
        "Small-Group Suppression Check", valid_buckets, "RESULT_CONTRACT_FAILED"
    )


def _reconcile(
    plan: AnalysisPlan, result: QueryResult, controls: Controls, audit: Audit
) -> None:
    ok = True
    if plan.top_n:
        audit.warn(
            "PARTIAL_TOTAL_DUE_TO_TOP_N", "Totals cover the selected top groups."
        )
    if plan.intent in {"breakdown", "trend"}:
        summary = plan.model_copy(
            update={
                "intent": AnalysisIntent.SUMMARY,
                "dimensions": [],
                "sort": None,
                "top_n": None,
            }
        )
        reference = controls.run(compile_query(summary, controls.catalog)).rows[0]
        partial = bool(plan.top_n or "SMALL_GROUP_SUPPRESSED" in audit.warnings)
        ratios = []
        for metric in base_metrics(plan, controls.catalog):
            total = _base(reference, metric)
            values = [_base(r, metric) for r in result.rows]
            aggregate = sum(values, Decimal(0))
            if metric == "unique_users":
                ok &= max(values, default=Decimal(0)) <= total and (
                    partial or total <= aggregate
                )
            else:
                tol = Decimal("0.01" if metric == "gross_volume" else 0)
                ok &= (
                    aggregate <= total + tol
                    if partial
                    else abs(aggregate - total) <= tol
                )
                ratios.append(float(aggregate / total) if total else 1.0)
        audit.coverage = min(ratios, default=1.0)
    audit.check("Total Reconciliation Check", ok, "TOTAL_RECONCILIATION_FAILED")


def verify(
    plan: AnalysisPlan,
    query: CompiledQuery,
    result: QueryResult,
    catalog: SemanticCatalog,
    run: Runner,
) -> VerificationReport:
    """Fail closed on malformed rows. The runner applies the AST gate to each control."""
    audit = Audit()
    try:
        check_query(query, catalog)
    except AnalysisError as err:
        audit.check("SQL Safety Gate", False, err.code)
        return audit.report()
    audit.check("SQL Safety Gate", True, "")
    if (
        result.columns != query.output_columns
        or result.row_count != len(result.rows)
        or any(set(row) != set(result.columns) for row in result.rows)
    ):
        audit.check("Result columns and cardinality", False, "RESULT_CONTRACT_FAILED")
        return audit.report()
    controls = Controls(catalog, run)
    try:
        _cardinalities(plan, query, controls, audit)
        if audit.checks[-1].passed:
            _validate_rows(plan, result, catalog, audit)
            _reconcile(plan, result, controls, audit)
    except AnalysisError:
        raise
    except (InvalidOperation, KeyError, TypeError, ValueError, IndexError):
        # Preserve stable executor/safety errors; only malformed aggregate values
        # and inconsistent scalar control shapes belong to the result contract.
        audit.check("Result contract", False, "RESULT_CONTRACT_FAILED")
    return audit.report()
