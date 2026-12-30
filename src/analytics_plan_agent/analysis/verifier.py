"""Verify an approved aggregate against independent controls in the same snapshot."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation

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
from ..sql.fingerprint import fingerprint
from ..sql.gate_models import RuntimeGuardReport, StaticGateReport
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
    # Runs the one control the gate admits only in GateMode.INTERNAL_CONTROL.
    run_control: Runner

    def _count_rows(
        self, run: Runner, name: str, body: str, scan: FactScan, column: str
    ) -> int:
        # The gate admits only a top-level WITH, so the counted CTE precedes audit.
        sql = (
            f"WITH {name} AS ({body}), audit AS (SELECT COUNT(1) AS {column} "
            f"FROM {name}) SELECT {column} FROM audit LIMIT {scan.bindings.limit(1)}"
        )
        tables = {scan.table, DIM} if scan.joins_dimension else {scan.table}
        query = build_query(sql, scan.bindings, tables, [column], 1, self.catalog)
        return int(_decimal(run(query).rows[0][column]))

    def surviving_groups(self, scan: FactScan, metric: str, label: str) -> int:
        body = scan.aggregate([metric], label)
        return self._count_rows(self.run, "buckets", body, scan, "population")

    def raw_groups(self, scan: FactScan) -> int:
        """Count the groups before small-group suppression; none of them is shown."""
        keys = [
            f"{scan.dimension(d)} AS d{i}"
            for i, d in enumerate(scan.plan.dimensions, start=1)
        ]
        positions = ", ".join(str(i + 1) for i in range(len(keys)))
        body = (
            f"SELECT {', '.join(keys)}, COUNT(1) AS grp_rows {scan.population()} "
            f"GROUP BY {positions}"
        )
        run = self.run_control
        return self._count_rows(run, "raw_buckets", body, scan, "distinct_keys")


def _check_suppression_warnings(
    plan: AnalysisPlan,
    query: CompiledQuery,
    controls: Controls,
    audit: Audit,
    guard: RuntimeGuardReport | None,
    static: StaticGateReport,
) -> None:
    if not plan.dimensions:
        return
    # A key absent from one input is suppressed at an equal-grain INNER JOIN.
    equal = {
        f"{j.left_cte}/{j.right_cte}"
        for j in static.cte_joins
        if j.classification == "equal_grain"
    }
    missing = guard is not None and any(
        m.probe_kind == "cte_join_cardinality"
        and m.target in equal
        and m.n_joined_or_distinct < max(m.n_left, m.n_right or 0)
        for m in guard.measurements
    )
    facts = set(query.referenced_tables) & {TXN, SESS}
    for table in sorted(facts):
        for label, period in periods(plan):
            scan = FactScan(table, plan, period, controls.catalog, Bindings())
            groups = controls.raw_groups(scan)
            scan = FactScan(table, plan, period, controls.catalog, Bindings())
            metric = "transactions" if table == TXN else "sessions"
            missing |= controls.surviving_groups(scan, metric, label) < groups
    if missing:
        audit.warn(
            "SMALL_GROUP_SUPPRESSED",
            "Groups below the distinct-user threshold were omitted.",
        )


def _record_guard(guard: RuntimeGuardReport, audit: Audit) -> None:
    audit.fanout = guard.fanout_ratio
    audit.check("JOIN Fan-Out Check", guard.passed, "JOIN_FANOUT_DETECTED")


def verify_raw_sql(
    query: CompiledQuery,
    result: QueryResult,
    catalog: SemanticCatalog,
    runtime_guard: RuntimeGuardReport,
) -> VerificationReport:
    audit = Audit()
    static = check_query(query, catalog)
    _record_guard(runtime_guard, audit)
    forbidden = {c.casefold() for c in catalog.raw["forbidden_output_columns"]}
    columns = [c.casefold() for c in result.columns]
    # The manifest records static projection labels. The cursor must match
    # the names independently bound by DESCRIBE on the approved snapshot.
    valid = (
        query.output_columns == static.output_columns
        and runtime_guard.query_fingerprint
        == fingerprint(query.sql_template, query.params, catalog.version)
        and tuple(result.columns) == runtime_guard.output_columns
        and len(result.columns) == len(query.output_columns)
        and len(columns) == len(set(columns))
        and not forbidden.intersection(columns)
        and 0
        <= result.row_count
        == len(result.rows)
        <= catalog.raw["policies"]["max_result_rows"]
        and all(row.keys() == set(result.columns) for row in result.rows)
        and all(
            not isinstance(v, (Decimal, float)) or Decimal(str(v)).is_finite()
            for row in result.rows
            for v in row.values()
        )
    )
    audit.check("Result contract", valid, "RESULT_CONTRACT_FAILED")
    return audit.report()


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
    *,
    run_control: Runner | None = None,
    runtime_guard: RuntimeGuardReport | None = None,
) -> VerificationReport:
    """Fail closed on malformed rows. The runner applies the AST gate to each control.

    ``run_control`` runs the group count before suppression, which a gate in
    COMPILED mode refuses; without it that control goes through ``run``.
    """
    audit = Audit()
    try:
        static = check_query(query, catalog)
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
    controls = Controls(catalog, run, run_control or run)
    try:
        if runtime_guard is not None:
            _record_guard(runtime_guard, audit)
        if audit.checks[-1].passed:
            _check_suppression_warnings(
                plan, query, controls, audit, runtime_guard, static
            )
            _validate_rows(plan, result, catalog, audit)
            _reconcile(plan, result, controls, audit)
    except AnalysisError:
        raise
    except (InvalidOperation, KeyError, TypeError, ValueError, IndexError):
        # Preserve stable executor/safety errors; only malformed aggregate values
        # and inconsistent scalar control shapes belong to the result contract.
        audit.check("Result contract", False, "RESULT_CONTRACT_FAILED")
    if runtime_guard is None and static.planned_probes:
        # A joined query without runtime proof is never trusted.
        audit.check("JOIN Fan-Out Check", False, "JOIN_FANOUT_DETECTED")
    return audit.report()
