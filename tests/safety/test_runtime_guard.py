"""L3: bound types, physical plans and measured cardinalities through a warehouse executor."""

import copy
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import MagicMock

import pytest
import sqlglot
from recorded import Session, warehouse
from sqlglot import exp

from analytics_plan_agent.analysis.verifier import verify, verify_raw_sql
from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import (
    AnalysisPlan,
    Cell,
    CompiledQuery,
    QueryResult,
    SqlParameter,
)
from analytics_plan_agent.execution.approval import issue
from analytics_plan_agent.execution.boundary import ExecutionMode
from analytics_plan_agent.execution.executor import PlanOnlyExecutor
from analytics_plan_agent.execution.fixtures import (
    FixtureAttestationVerifier,
    FixtureWarehouseExecutor,
    RecordedResult,
)
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.compiler import compile_query
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.exemplars import ExemplarStore
from analytics_plan_agent.sql.gate_l3 import (
    SnapshotGuard,
    _plan_checks,
    check_query_runtime,
)
from analytics_plan_agent.sql.gate_models import (
    ColumnType,
    ExplainPlanSummary,
    RawSqlDraft,
    RuntimeGuardReport,
)
from analytics_plan_agent.sql.safety import build_raw_query

CASES = [
    json.loads(line)
    for line in resource("data/evals/cases.jsonl").read_text().splitlines()
]
PLANS = {c["id"]: c["expected_plan"] for c in CASES if c["category"] == "numeric_match"}

RAW_TXN = (
    "FROM fact_transactions AS f "
    "WHERE f.txn_date >= DATE '2025-01-01' AND f.txn_date < DATE '2025-02-01'"
)
RAW_SES = (
    "FROM fact_sessions AS s "
    "WHERE s.session_date >= DATE '2025-01-01' AND s.session_date < DATE '2025-02-01'"
)
RAW_JOIN = (
    "WITH a AS (SELECT f.channel AS channel, COUNT(1) AS n "
    f"{RAW_TXN} GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20), "
    "b AS (SELECT s.channel AS channel, COUNT(1) AS m "
    f"{RAW_SES} GROUP BY 1 HAVING COUNT(DISTINCT s.user_id) >= 20) "
    "SELECT a.channel, a.n, b.m FROM a INNER JOIN b ON a.channel = b.channel "
    "LIMIT 50"
)


def _raw(sql: str, catalog: SemanticCatalog) -> CompiledQuery:
    return build_raw_query(RawSqlDraft(sql=sql), catalog)


@pytest.mark.parametrize("case_id", sorted(PLANS))
def test_compiled_plans_pass_runtime_guard(
    catalog: SemanticCatalog, session: Session, case_id: str
) -> None:
    query = compile_query(AnalysisPlan.model_validate(PLANS[case_id]), catalog)
    before = session.db_calls
    report = check_query_runtime(query, catalog, session)
    assert report.passed, report.rejection
    assert report.describe_checked and report.explain_checked
    assert session.db_calls - before >= 2 + report.probes_executed
    joined = bool(report.measurements)
    assert (report.fanout_ratio == 1.0) if joined else report.fanout_ratio is None


def test_raw_equal_grain_join_is_probed(
    catalog: SemanticCatalog, session: Session
) -> None:
    report = check_query_runtime(_raw(RAW_JOIN, catalog), catalog, session)
    assert report.passed and report.probes_executed == 3
    assert [m.probe_kind for m in report.measurements] == [
        "cte_grain",
        "cte_grain",
        "cte_join_cardinality",
    ]


def test_type_drift_between_catalog_and_binder(
    catalog: SemanticCatalog, session: Session
) -> None:
    raw = copy.deepcopy(catalog.raw)
    for table in ("fact_transactions", "fact_sessions"):
        raw["tables"][table]["column_types"]["channel"] = "INTEGER"
    drifted = SemanticCatalog(raw)
    report = check_query_runtime(_raw(RAW_JOIN, drifted), drifted, session)
    assert not report.passed and report.rejection is not None
    assert report.rejection.reason_code == "TYPE_DRIFT_DETECTED"
    assert report.rejection.layer == "L3"


def test_outer_forbidden_column_is_rejected_at_runtime(
    catalog: SemanticCatalog, session: Session
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    renamed = query.model_copy(
        update={"sql_template": query.sql_template.replace("AS n", 'AS "USER_ID"')}
    )
    report = check_query_runtime(renamed, catalog, session)
    assert report.rejection and report.rejection.reason_code == "PII_COLUMN_EXPOSED"


PLAN_LIMITS = {"max_estimated_scan_rows": 10, "max_scan_bytes": 100}


@pytest.mark.parametrize(
    ("plan", "reason"),
    [
        # What an executor raises for a plan that it cannot read in full.
        (ValueError("Empty physical plan"), "UNSAFE_PHYSICAL_PLAN"),
        (KeyError("children"), "UNSAFE_PHYSICAL_PLAN"),
        (TypeError("Malformed plan node"), "UNSAFE_PHYSICAL_PLAN"),
        (AttributeError("Malformed plan node"), "UNSAFE_PHYSICAL_PLAN"),
        (ValueError("Recursive plan"), "UNSAFE_PHYSICAL_PLAN"),
        ({"has_cross_join": True}, "UNSAFE_PHYSICAL_PLAN"),
        ({"has_nested_loop_join": True}, "UNSAFE_PHYSICAL_PLAN"),
        ({"has_implicit_join_cast": True}, "IMPLICIT_JOIN_CAST"),
        ({"unfiltered_fact_tables": ["fact_sessions"]}, "MISSING_DATE_BOUND"),
        ({"estimated_scan_rows": 11}, "SCAN_CARDINALITY_EXCEEDED"),
    ],
)
def test_physical_plan_rules(
    catalog: SemanticCatalog, plan: Exception | dict[str, Any], reason: str
) -> None:
    report = _planned(catalog, plan)
    assert report.describe_checked and not report.explain_checked
    assert report.rejection and report.rejection.reason_code == reason
    assert report.rejection.layer == "L3"


@pytest.mark.parametrize("estimate", [-1, "unknown", None])
def test_unusable_scan_estimate_is_not_a_free_scan(
    catalog: SemanticCatalog, estimate: object
) -> None:
    facts = {"estimated_scan_rows": estimate}
    try:
        plan: Exception | dict[str, Any] = _summary(**facts).model_dump()
    except ValueError as error:  # The executor cannot even build such a summary.
        plan = error
    report = _planned(catalog, plan)
    assert report.rejection, estimate
    assert report.rejection.reason_code == "UNSAFE_PHYSICAL_PLAN"


def test_physical_plan_accepts_bounded_hash_join(catalog: SemanticCatalog) -> None:
    assert _planned(catalog, {}).passed


def _summary(**facts: Any) -> ExplainPlanSummary:
    clean = {
        "has_cross_join": False,
        "has_nested_loop_join": False,
        "has_implicit_join_cast": False,
        "estimated_scan_rows": 10,
    }
    return ExplainPlanSummary.model_validate(clean | facts)


@pytest.mark.parametrize(
    ("facts", "reason", "sub_reason"),
    [
        ({"has_cross_join": True}, "UNSAFE_PHYSICAL_PLAN", ""),
        ({"has_nested_loop_join": True}, "UNSAFE_PHYSICAL_PLAN", ""),
        ({"has_implicit_join_cast": True}, "IMPLICIT_JOIN_CAST", ""),
        (
            {"unfiltered_fact_tables": ["fact_sessions"]},
            "MISSING_DATE_BOUND",
            "",
        ),
        ({"estimated_scan_rows": 11}, "SCAN_CARDINALITY_EXCEEDED", ""),
        (
            {"estimated_scan_rows": None, "estimated_scan_bytes": 101},
            "SCAN_CARDINALITY_EXCEEDED",
            "",
        ),
        # One estimate within its limit does not excuse the other.
        ({"estimated_scan_bytes": 101}, "SCAN_CARDINALITY_EXCEEDED", ""),
        (
            {"estimated_scan_rows": None},
            "UNSAFE_PHYSICAL_PLAN",
            "MISSING_SCAN_ESTIMATE",
        ),
        ({"estimated_scan_rows": -1}, "UNSAFE_PHYSICAL_PLAN", "MISSING_SCAN_ESTIMATE"),
        ({"estimated_scan_bytes": -1}, "UNSAFE_PHYSICAL_PLAN", "MISSING_SCAN_ESTIMATE"),
    ],
)
def test_plan_summary_rules(
    facts: dict[str, Any], reason: str, sub_reason: str
) -> None:
    with pytest.raises(AnalysisError) as err:
        _plan_checks(_summary(**facts), PLAN_LIMITS)
    assert err.value.rejection is not None
    assert err.value.rejection.reason_code == reason
    assert err.value.rejection.sub_reason == sub_reason


@pytest.mark.parametrize(
    "facts",
    [
        {},
        {"estimated_scan_bytes": 100},
        {"estimated_scan_rows": None, "estimated_scan_bytes": 100},
    ],
)
def test_plan_summary_accepts_bounded_estimates(facts: dict[str, Any]) -> None:
    _plan_checks(_summary(**facts), PLAN_LIMITS)


def _on(replay: Any, catalog: SemanticCatalog) -> Session:
    """The replay executor over a stand-in for its recorded answers."""
    executor = Session(catalog)
    executor._replay = replay  # type: ignore[method-assign]
    return executor


def _planned(
    catalog: SemanticCatalog, plan: Exception | dict[str, Any]
) -> RuntimeGuardReport:
    """Guard one scan whose EXPLAIN gives ``plan``, with room for 10 rows."""
    raw = copy.deepcopy(catalog.raw)
    raw["policies"]["max_estimated_scan_rows"] = 10
    strict = SemanticCatalog(raw)
    explained = plan if isinstance(plan, Exception) else _summary(**plan)
    replay = MagicMock(side_effect=[[("n", "BIGINT")], explained])
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", strict)
    return check_query_runtime(query, strict, _on(replay, strict))


def _guard(
    catalog: SemanticCatalog, replay: Any, deadline: float | None = None
) -> SnapshotGuard:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    return SnapshotGuard(
        _on(replay, catalog), query, catalog, deadline or monotonic() + 30
    )


def _call(guard: SnapshotGuard) -> object:
    return guard.call(guard.executor.execute_probe, "SELECT 1", [])


def test_guard_maps_errors_and_timeouts(catalog: SemanticCatalog) -> None:
    replay = MagicMock()
    with pytest.raises(AnalysisError, match="DB_TIMEOUT"):
        _call(_guard(catalog, replay, monotonic() - 1))
    assert replay.call_count == 0
    replay.side_effect = AnalysisError("DB_TIMEOUT")
    with pytest.raises(AnalysisError, match="DB_TIMEOUT"):
        _call(_guard(catalog, replay))
    replay.side_effect = AnalysisError("DB_ERROR")
    with pytest.raises(AnalysisError, match="BINDER_ERROR"):
        _call(_guard(catalog, replay))
    assert replay.call_count == 2


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([], "BINDER_ERROR"),
        ([("a", "BIGINT"), ("A", "BIGINT")], "TYPE_DRIFT_DETECTED"),
        ([("a", "STRUCT(x INTEGER)")], "TYPE_DRIFT_DETECTED"),
    ],
)
def test_guard_schema_fails_closed(
    catalog: SemanticCatalog, rows: list[tuple[str, str]], reason: str
) -> None:
    with pytest.raises(AnalysisError) as err:
        _guard(catalog, MagicMock(return_value=rows)).schema("SELECT 1", [], "a")
    assert err.value.details == reason


@pytest.mark.parametrize("rows", [[], [(1,)], [(-1, 1)], [("1", 1)]])
def test_guard_rejects_malformed_probe_results(
    catalog: SemanticCatalog, rows: list[tuple]
) -> None:
    guard = _guard(catalog, MagicMock(return_value=rows))
    with pytest.raises(AnalysisError, match="BINDER_ERROR"):
        guard.dim_pk()


def test_guard_probe_budget(catalog: SemanticCatalog) -> None:
    replay = MagicMock()
    guard = _guard(catalog, replay)
    guard.probes = catalog.raw["policies"]["max_runtime_probes"]
    with pytest.raises(AnalysisError, match="QUERY_TOO_COMPLEX"):
        guard.dim_pk()
    assert replay.call_count == 0


def _bounded(catalog: SemanticCatalog, **limits: int) -> Session:
    """A session whose boundary is signed for stricter limits than the catalog."""
    executor = Session(catalog)
    verifier = FixtureAttestationVerifier()
    policy = executor.boundary.limits.model_copy(update=limits)
    executor.boundary = verifier.attest(catalog, limits=policy)
    executor.attestation_verifier = verifier
    return executor


def test_guard_stops_at_the_probe_limit_of_the_boundary(
    catalog: SemanticCatalog,
) -> None:
    query = _raw(RAW_JOIN, catalog)
    for limit, passed in ((1, False), (3, True)):
        executor = _bounded(catalog, max_runtime_probes=limit)
        report = check_query_runtime(query, catalog, executor)
        assert (report.passed, report.probes_executed) == (passed, limit)
        if report.rejection:
            assert report.rejection.reason_code == "QUERY_TOO_COMPLEX"


def test_guard_applies_the_scan_limit_of_the_boundary(
    catalog: SemanticCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    for limit, passed in ((99, False), (100, True)):
        executor = _bounded(catalog, max_scan_bytes=limit)
        summary = _summary(estimated_scan_bytes=100)
        monkeypatch.setattr(executor, "explain_query", lambda *_, s=summary: s)
        report = check_query_runtime(query, catalog, executor)
        assert report.passed is passed
        if report.rejection:
            assert report.rejection.reason_code == "SCAN_CARDINALITY_EXCEEDED"


def test_unparseable_explain_fails_closed(catalog: SemanticCatalog) -> None:
    report = _planned(catalog, json.JSONDecodeError("Expecting name", "{not json", 1))
    assert report.describe_checked and not report.explain_checked
    assert report.rejection and report.rejection.reason_code == "UNSAFE_PHYSICAL_PLAN"


def test_timeout_propagates_without_report(catalog: SemanticCatalog) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    replay = MagicMock(side_effect=AnalysisError("DB_TIMEOUT"))
    with pytest.raises(AnalysisError, match="DB_TIMEOUT"):
        check_query_runtime(query, catalog, _on(replay, catalog))


def test_executor_runs_and_verifies_raw_sql(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    query = _raw(RAW_JOIN, catalog)
    executor = warehouse(catalog)
    issue(tmp_path, "raw", query)
    with executor.approved(tmp_path, "raw", query):
        first = executor.guard(query)
        assert executor.guard(query) is first
        raw = executor.run(query)
        report = executor.verify(None, query, raw)
    assert report.passed and report.fanout_ratio == 1.0
    assert executor.db_calls == first.probes_executed + 4 + 1


def test_executor_guard_requires_approval(
    catalog: SemanticCatalog,
) -> None:
    executor = warehouse(catalog)
    with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
        executor.guard(_raw(RAW_JOIN, catalog))


@pytest.mark.parametrize(
    ("sql", "bound_names"),
    [
        (
            (
                f"SELECT f.channel, COUNT(1) {RAW_TXN} GROUP BY 1 "
                "HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"
            ),
            ["channel", "count(1)"],
        ),
        (
            (
                f"WITH a AS (SELECT f.channel AS Channel, COUNT(1) AS n {RAW_TXN} "
                "GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20) "
                "SELECT a.channel, a.n FROM a LIMIT 10"
            ),
            ["Channel", "n"],
        ),
    ],
)
def test_raw_output_contract_uses_snapshot_names(
    tmp_path: Path,
    catalog: SemanticCatalog,
    sql: str,
    bound_names: list[str],
) -> None:
    query = _raw(sql, catalog)
    executor = warehouse(catalog)
    issue(tmp_path, "raw", query)
    with executor.approved(tmp_path, "raw", query):
        result = executor.run(query)
        assert result.columns == bound_names and result.rows
        assert executor.verify(None, query, result).passed
        wrong_order = result.model_copy(update={"columns": list(reversed(bound_names))})
        report = executor.verify(None, query, wrong_order)
        assert "RESULT_CONTRACT_FAILED" in [c.details for c in report.checks]


def test_raw_output_contract_requires_declared_query_columns(
    catalog: SemanticCatalog, session: Session
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    guard = check_query_runtime(query, catalog, session)
    assert guard.passed
    renamed = query.model_copy(update={"output_columns": ["different"]})
    report = verify_raw_sql(renamed, _result(query, [{"n": 1}]), catalog, guard)
    assert "RESULT_CONTRACT_FAILED" in [c.details for c in report.checks]


def test_raw_output_contract_requires_guard_for_same_sql(
    catalog: SemanticCatalog, session: Session
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    other = _raw(f"SELECT COUNT(1) AS m {RAW_TXN} LIMIT 1", catalog)
    other_guard = check_query_runtime(other, catalog, session)
    report = verify_raw_sql(query, _result(other, [{"m": 1}]), catalog, other_guard)
    assert "RESULT_CONTRACT_FAILED" in [c.details for c in report.checks]


@pytest.mark.parametrize("described", ["different", "N"])
def test_runtime_rejects_mismatch_with_stated_alias(
    catalog: SemanticCatalog, described: str
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    replay = MagicMock(return_value=[(described, "BIGINT")])
    report = check_query_runtime(query, catalog, _on(replay, catalog))
    assert report.rejection and report.rejection.sub_reason == "OUTPUT_NAME_MISMATCH"
    assert replay.call_count == 1


def test_executor_rejects_static_safe_but_runtime_unsafe_sql(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    raw = copy.deepcopy(catalog.raw)
    raw["policies"]["max_estimated_scan_rows"] = 1
    strict = SemanticCatalog(raw)
    query = _raw(RAW_JOIN, strict)
    executor = warehouse(strict)
    issue(tmp_path, "raw", query)
    with executor.approved(tmp_path, "raw", query):
        with pytest.raises(AnalysisError) as err:
            executor.run(query)
        assert err.value.code == "SQL_SAFETY_REJECTED"
        assert err.value.details == "SCAN_CARDINALITY_EXCEEDED"
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            executor.run(query)


def _result(query: CompiledQuery, rows: list[dict[str, Any]]) -> QueryResult:
    return QueryResult(columns=query.output_columns, rows=rows, row_count=len(rows))


@pytest.mark.parametrize(
    ("columns", "rows", "passed"),
    [
        (None, [{"channel": "online", "n": 30, "m": 40}], True),
        (None, [{"channel": "online", "n": float("nan"), "m": 40}], False),
        (["channel", "n", "user_id"], [], False),
        (["channel", "n"], [], False),
    ],
)
def test_raw_sql_result_contract(
    catalog: SemanticCatalog,
    session: Session,
    columns: list[str] | None,
    rows: list[dict[str, Any]],
    passed: bool,
) -> None:
    query = _raw(RAW_JOIN, catalog)
    guard = check_query_runtime(query, catalog, session)
    result = _result(query, rows)
    if columns is not None:
        result = QueryResult(columns=columns, rows=[], row_count=0)
    report = verify_raw_sql(query, result, catalog, guard)
    assert report.passed is passed


def test_joined_compiled_plan_without_runtime_proof_fails_closed(
    catalog: SemanticCatalog,
) -> None:
    plan = AnalysisPlan.model_validate(PLANS["en_mix"])
    query = compile_query(plan, catalog)
    report = verify(plan, query, _result(query, []), catalog, MagicMock())
    assert not report.passed
    assert "JOIN_FANOUT_DETECTED" in [c.details for c in report.checks]


def test_probe_bindings_follow_tokenized_slots(
    catalog: SemanticCatalog, session: Session
) -> None:
    start = SqlParameter(kind="date", source="period", value=date(2025, 1, 1))
    end = SqlParameter(kind="date", source="period", value=date(2025, 2, 1))
    limit = SqlParameter(kind="integer", source="limit", value=5)
    sql = RAW_JOIN.replace("DATE '2025-01-01'", "?").replace("DATE '2025-02-01'", "?")
    sql = sql.replace("LIMIT 50", "LIMIT ?")
    query = build_raw_query(
        RawSqlDraft(sql=sql, params=[start, end, start, end, limit]), catalog
    )
    report = check_query_runtime(query, catalog, session)
    assert report.passed and report.probes_executed == 3


@pytest.mark.parametrize("cap", ["max_cte_joins", "max_runtime_probes"])
def test_static_gate_caps_join_complexity(catalog: SemanticCatalog, cap: str) -> None:
    raw = copy.deepcopy(catalog.raw)
    raw["policies"][cap] = 0
    with pytest.raises(AnalysisError) as err:
        _raw(RAW_JOIN, SemanticCatalog(raw))
    assert err.value.details == "QUERY_TOO_COMPLEX"


def test_unexpected_grain_analysis_error_is_denied_by_default(
    catalog: SemanticCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    from analytics_plan_agent.sql import safety

    def broken(*_: object) -> None:
        raise KeyError("unexpected")

    monkeypatch.setattr(safety, "analyze_grains", broken)
    with pytest.raises(AnalysisError) as err:
        _raw(RAW_JOIN, catalog)
    assert err.value.details == "UNCLASSIFIABLE_GRAIN"
    assert err.value.rejection and err.value.rejection.layer == "L4"


def _in_dialect(catalog: SemanticCatalog, dialect: SqlDialect) -> SemanticCatalog:
    return replace(catalog, raw={**catalog.raw, "dialect": dialect.value})


class _Warehouse(PlanOnlyExecutor):
    """Answers guard calls from a script and records the SQL it was sent."""

    def __init__(
        self,
        catalog: SemanticCatalog,
        schemas: list[list[tuple[str, str]]],
        probes: list[tuple[int, ...]],
    ) -> None:
        super().__init__(catalog, dialect=catalog.dialect)
        self._schemas = iter(schemas)
        self._probes = iter(probes)
        self.described: list[str] = []
        self.probed: list[str] = []

    def describe_query(  # type: ignore[override]
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[str, ColumnType]]:
        assert sql.count("?") == len(params)
        self.described.append(sql)
        return [(n, ColumnType.parse(t, self.dialect)) for n, t in next(self._schemas)]

    def explain_query(  # type: ignore[override]
        self, sql: str, params: list[SqlParameter]
    ) -> ExplainPlanSummary:
        assert sql.count("?") == len(params)
        return _summary()

    def execute_probe(  # type: ignore[override]
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[Cell, ...]]:
        assert sql.count("?") == len(params)
        self.probed.append(sql)
        return [next(self._probes)]


GRAIN = [("month", "DATE"), ("channel", "STRING")]


@pytest.mark.parametrize(
    ("probes", "reason"),
    [
        ([(9, 9), (9, 9), (9,)], None),
        ([(9, 3)], "CTE_GRAIN_NOT_UNIQUE"),
        ([(9, 9), (9, 9), (27,)], "JOIN_FANOUT_DETECTED"),
    ],
)
def test_guard_probes_a_hive_warehouse(
    catalog: SemanticCatalog, probes: list[tuple[int, ...]], reason: str | None
) -> None:
    hive = _in_dialect(catalog, SqlDialect.HIVE)
    store = ExemplarStore.load(resource("configs/exemplars"), hive)
    (sql,) = [e.sql for e in store.exemplars if e.metadata.id == HIVE_EXEMPLAR]
    counts = [("transactions", "BIGINT"), ("sessions", "BIGINT")]
    warehouse = _Warehouse(
        hive,
        [
            [*GRAIN, *counts, ("conversion_rate", "DOUBLE")],
            [*GRAIN, counts[0]],
            [*GRAIN, counts[1]],
        ],
        probes,
    )
    report = check_query_runtime(_raw(sql, hive), hive, warehouse)
    assert report.passed is (reason is None)
    assert report.rejection is None or report.rejection.reason_code == reason
    assert report.probes_executed == len(probes) == len(warehouse.probed)
    # The CTE runs as written, not as SQLGlot would regenerate it.
    assert all("TRUNC(" in s and "DATE_TRUNC" not in s for s in warehouse.probed)
    assert "probe_groups AS (SELECT" in warehouse.probed[0]


HIVE_EXEMPLAR = "monthly_channel_conversion_hive"


# Each probe is rendered from the AST and checked by L1 again before it runs.
@pytest.mark.parametrize(
    ("dialect", "predicate"),
    [
        (SqlDialect.HIVE, "DATEDIFF(f.txn_date, ?) >= 0"),
        (SqlDialect.HIVE, "DATE_SUB(f.txn_date, ?) >= '2025-01-05'"),
        (SqlDialect.HIVE, "DATE_SUB(DATE_SUB(f.txn_date, ?), 1) >= '2025-01-05'"),
        (SqlDialect.HIVE, "DATEDIFF(f.txn_date, '2025-01-05') >= 0"),
        (SqlDialect.HIVE, "DATE_SUB(f.txn_date, 3) >= '2025-01-05'"),
        (SqlDialect.HIVE, "TRUNC(f.txn_date, 'MM') = '2025-01-01'"),
        (SqlDialect.HIVE, "PMOD(DATEDIFF(f.txn_date, '1970-01-05'), 7) = 0"),
        (SqlDialect.HIVE, "CAST(f.txn_date AS STRING) = '2025-01-05'"),
        (SqlDialect.DATABRICKS, "DATE_TRUNC('month', f.txn_date) = '2025-01-01'"),
        (SqlDialect.TRINO, "DATE_TRUNC('month', f.txn_date) = DATE '2025-01-01'"),
    ],
)
def test_probes_keep_dialect_predicates(
    catalog: SemanticCatalog, dialect: SqlDialect, predicate: str
) -> None:
    target = _in_dialect(catalog, dialect)
    sql = (
        "SELECT d.merchant_tier, COUNT(1) AS n FROM fact_transactions AS f LEFT JOIN "
        "dim_merchants AS d ON f.merchant_id = d.merchant_id WHERE f.txn_date >= "
        f"DATE '2025-01-01' AND f.txn_date < DATE '2025-02-01' AND {predicate} "
        "GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"
    )
    key = [("merchant_id", "INT")]
    warehouse = _Warehouse(
        target,
        [[("merchant_tier", "STRING"), ("n", "BIGINT")], key, key],
        [(5, 5), (8,), (8,)],
    )
    bound = [SqlParameter(kind="integer", source="filter", value=3)]
    draft = RawSqlDraft(sql=sql, params=bound * predicate.count("?"))
    query = build_raw_query(draft, target)
    report = check_query_runtime(query, target, warehouse)
    assert report.passed, report.rejection
    assert warehouse.described[1:] == [
        "SELECT merchant_id FROM fact_transactions",
        "SELECT merchant_id FROM dim_merchants",
    ]

    def meaning(text: str) -> exp.Expr:
        return sqlglot.parse_one(text, read=dialect.value)

    for probe in warehouse.probed[1:]:
        where = meaning(probe).args["where"].this
        assert meaning(predicate) in list(where.flatten())


def test_guard_refuses_an_executor_for_another_dialect(
    catalog: SemanticCatalog,
) -> None:
    hive = _in_dialect(catalog, SqlDialect.HIVE)
    warehouse = _Warehouse(hive, [], [])
    report = check_query_runtime(_raw(RAW_JOIN, catalog), catalog, warehouse)
    assert report.rejection is not None
    assert report.rejection.reason_code == "UNSUPPORTED_DIALECT"
    assert warehouse.described == warehouse.probed == []


def test_inventory_fits_a_query_that_uses_every_cte(
    catalog: SemanticCatalog, session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inventory adds a ninth CTE, whose name must not shadow another."""
    assert catalog.raw["policies"]["max_ctes"] == 8
    branch = (
        "SELECT '{}' AS period_label, f.channel AS channel, COUNT(1) AS n "
        f"{RAW_TXN} GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20"
    )
    ctes = [f"a AS ({branch.format('current')} UNION ALL {branch.format('reference')})"]
    source = "a"
    for name in ("c1", "c2", "c3", "c4", "c5", "probe_groups"):
        columns = ", ".join(f"{source}.{c}" for c in ("period_label", "channel", "n"))
        ctes.append(f"{name} AS (SELECT {columns} FROM {source})")
        source = name
    ctes.append(
        "k AS (SELECT channel FROM probe_groups WHERE period_label = 'current' LIMIT 2)"
    )
    assert len(ctes) == 8
    query = _raw(
        f"WITH {', '.join(ctes)} SELECT m.period_label, m.channel, m.n "
        "FROM probe_groups AS m INNER JOIN k ON m.channel = k.channel LIMIT 50",
        catalog,
    )
    probed: list[str] = []
    execute = session.execute_probe

    def record(sql: str, params: list[SqlParameter]) -> list[tuple[Cell, ...]]:
        probed.append(sql)
        return execute(sql, params)

    monkeypatch.setattr(session, "execute_probe", record)
    report = check_query_runtime(query, catalog, session)
    assert report.passed, report.rejection
    assert max(sql.count(" AS (SELECT") for sql in probed) == 9
    assert any("probe_groups_ AS (SELECT" in sql for sql in probed)


def test_unproven_boundary_keeps_the_approval(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    query = _raw(RAW_JOIN, catalog)
    executor = warehouse(catalog)
    proven = executor.boundary
    assert proven.attestation is not None
    forged = proven.attestation.model_copy(update={"signature": "0" * 64})
    issue(tmp_path, "raw", query)
    for boundary, unmet in (
        (proven.model_copy(update={"attestation": None}), "ATTESTATION_MISSING"),
        (
            proven.model_copy(update={"attestation": forged}),
            "ATTESTATION_UNVERIFIED",
        ),
        (
            proven.model_copy(update={"mode": ExecutionMode.PLAN_ONLY}),
            "MODE_NOT_AUTO_EXEC",
        ),
    ):
        executor.boundary = boundary
        with (
            pytest.raises(AnalysisError) as err,
            executor.approved(tmp_path, "raw", query),
        ):
            pass
        assert err.value.code == "BOUNDARY_UNVERIFIED"
        assert unmet in str(err.value.details)
    assert executor.db_calls == 0
    executor.boundary = proven
    # The single-use approval was never spent.
    with executor.approved(tmp_path, "raw", query):
        assert executor.run(query).rows


@pytest.mark.parametrize("dialect", [SqlDialect.HIVE, SqlDialect.DATABRICKS])
def test_a_trino_boundary_runs_only_trino(
    tmp_path: Path, catalog: SemanticCatalog, dialect: SqlDialect
) -> None:
    query = _raw(RAW_JOIN, catalog).model_copy(update={"dialect": dialect})
    executor = warehouse(catalog)
    issue(tmp_path, "raw", query)
    with (
        pytest.raises(AnalysisError, match="BOUNDARY_UNVERIFIED"),
        executor.approved(tmp_path, "raw", query),
    ):
        pass
    verifier = FixtureAttestationVerifier()
    foreign = FixtureWarehouseExecutor(
        _in_dialect(catalog, dialect),
        executor.recordings,
        boundary=verifier.attest(catalog),
        attestation_verifier=verifier,
    )
    with (
        pytest.raises(AnalysisError, match="BOUNDARY_UNVERIFIED"),
        foreign.approved(tmp_path, "raw", query),
    ):
        pass
    assert (tmp_path / "approval.json").exists()
    assert executor.db_calls == foreign.db_calls == 0


def test_guard_accepts_the_bounded_literal_types_of_trino(
    catalog: SemanticCatalog,
) -> None:
    """Trino types 'current' as varchar(7) and 'reference' as varchar(9)."""
    plan = AnalysisPlan.model_validate(PLANS["en_mix"])
    query = compile_query(plan, catalog)

    class Bounded(Session):
        def describe_query(
            self, sql: str, params: list[SqlParameter]
        ) -> list[tuple[str, ColumnType]]:
            return [
                (n, ColumnType.parse("varchar(7)", self.dialect))
                if n == "period_label"
                else (n, t)
                for n, t in super().describe_query(sql, params)
            ]

    report = check_query_runtime(query, catalog, Bounded(catalog))
    assert report.passed, report.rejection


def test_guard_calls_stop_at_the_shared_deadline(catalog: SemanticCatalog) -> None:
    """A call never gets more time than the guard as a whole has left."""
    raw = copy.deepcopy(catalog.raw)
    raw["policies"]["runtime_guard_timeout_seconds"] = 5
    strict = SemanticCatalog(raw)
    assert raw["policies"]["probe_timeout_seconds"] == 10
    allowed: list[float] = []
    probed: list[tuple[str, list[SqlParameter]]] = []

    class Recorded(Session):
        @contextmanager
        def _timed(self, deadline: float) -> Iterator[None]:
            allowed.append(deadline - monotonic())
            with super()._timed(deadline):
                yield

        def execute_probe(
            self, sql: str, params: list[SqlParameter]
        ) -> list[tuple[Cell, ...]]:
            probed.append((sql, params))
            return super().execute_probe(sql, params)

    executor = Recorded(strict)
    assert check_query_runtime(_raw(RAW_JOIN, strict), strict, executor).passed
    assert allowed and max(allowed) <= 5
    assert allowed == sorted(allowed, reverse=True)
    executor.execute_probe(*probed[-1])
    assert 5 < allowed[-1] <= 10  # Only the guard has a shared deadline.
    # Exemplars are proven by the same guard, without an approval.
    allowed.clear()
    ExemplarStore.load(resource("configs/exemplars"), strict, executor)
    assert len(allowed) > 5 and max(allowed) <= 5


def test_result_outside_the_cell_types_fails_with_a_stable_code(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    """A result cell holds no time of day, so such a value is not shown at all."""
    query = _raw(RAW_JOIN, catalog)
    executor = warehouse(catalog)
    recorded = executor.recordings[query.query_fingerprint]
    result = RecordedResult(
        columns=["channel", "v"],
        column_types=["VARCHAR", "TIMESTAMP"],
        rows=[{"channel": "online", "v": "2025-03-05T13:27:00"}],
        row_count=1,
    )
    executor.recordings = {
        query.query_fingerprint: recorded.model_copy(update={"result": result})
    }
    issue(tmp_path, "raw", query)
    with (
        executor.approved(tmp_path, "raw", query),
        pytest.raises(AnalysisError, match="RESULT_CONTRACT_FAILED"),
    ):
        executor.run(query)


RAW_DIM_JOIN = (
    "SELECT d.merchant_tier, COUNT(1) AS n FROM fact_transactions AS f "
    "LEFT JOIN dim_merchants AS d ON f.merchant_id = d.merchant_id "
    "WHERE f.txn_date >= DATE '2025-01-01' AND f.txn_date < DATE '2025-02-01' "
    "GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 50"
)


@pytest.mark.parametrize("sql", [RAW_JOIN, RAW_DIM_JOIN], ids=["cte", "table"])
@pytest.mark.parametrize("renamed", [0, 1, 2])
def test_unexpected_column_names_are_type_drift(
    catalog: SemanticCatalog, renamed: int, sql: str
) -> None:
    """Some warehouses label a column ``table.column``; no key may go missing."""
    query = _raw(sql, catalog)
    real = Session(catalog)

    class Renaming(_Warehouse):
        def describe_query(  # type: ignore[override]
            self, sql: str, params: list[SqlParameter]
        ) -> list[tuple[str, ColumnType]]:
            described = real.describe_query(sql, params)
            self.described.append(sql)
            if len(self.described) - 1 == renamed:
                return [(f"t.{name}", kind) for name, kind in described]
            return described

    report = check_query_runtime(query, catalog, Renaming(catalog, [], []))
    assert report.rejection and report.rejection.layer == "L3"
    assert report.rejection.reason_code == "TYPE_DRIFT_DETECTED"
