"""L3: bound types, physical plans and live cardinalities on the read-only snapshot."""

import copy
import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from time import monotonic
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pytest

from analytics_plan_agent.analysis.verifier import verify, verify_raw_sql
from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import (
    AnalysisPlan,
    CompiledQuery,
    QueryResult,
    SqlParameter,
)
from analytics_plan_agent.execution.approval import issue
from analytics_plan_agent.execution.duckdb_executor import DuckDBExecutor
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.compiler import compile_query
from analytics_plan_agent.sql.gate_l3 import (
    SnapshotGuard,
    _plan_checks,
    check_query_runtime,
)
from analytics_plan_agent.sql.gate_models import RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query

DB = Path("data/generated/ci_small.duckdb")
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


@pytest.fixture(scope="module")
def db(request: pytest.FixtureRequest) -> Iterator[duckdb.DuckDBPyConnection]:
    path = DB if DB.exists() else request.getfixturevalue("small_db")
    con = duckdb.connect(str(path), read_only=True)
    yield con
    con.close()


def _raw(sql: str, catalog: SemanticCatalog) -> CompiledQuery:
    return build_raw_query(RawSqlDraft(sql=sql), catalog)


@pytest.mark.parametrize("case_id", sorted(PLANS))
def test_compiled_plans_pass_runtime_guard(
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection, case_id: str
) -> None:
    query = compile_query(AnalysisPlan.model_validate(PLANS[case_id]), catalog)
    calls: list[int] = []
    report = check_query_runtime(query, catalog, db, on_db_call=lambda: calls.append(1))
    assert report.passed, report.rejection
    assert report.describe_checked and report.explain_checked
    assert len(calls) >= 2 + report.probes_executed
    joined = bool(report.measurements)
    assert (report.fanout_ratio == 1.0) if joined else report.fanout_ratio is None


def test_raw_equal_grain_join_is_probed(
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection
) -> None:
    report = check_query_runtime(_raw(RAW_JOIN, catalog), catalog, db)
    assert report.passed and report.probes_executed == 3
    assert [m.probe_kind for m in report.measurements] == [
        "cte_grain",
        "cte_grain",
        "cte_join_cardinality",
    ]


def test_type_drift_between_catalog_and_binder(
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection
) -> None:
    raw = copy.deepcopy(catalog.raw)
    for table in ("fact_transactions", "fact_sessions"):
        raw["tables"][table]["column_types"]["channel"] = "INTEGER"
    drifted = SemanticCatalog(raw)
    report = check_query_runtime(_raw(RAW_JOIN, drifted), drifted, db)
    assert not report.passed and report.rejection is not None
    assert report.rejection.reason_code == "TYPE_DRIFT_DETECTED"
    assert report.rejection.layer == "L3"


def test_outer_forbidden_column_is_rejected_at_runtime(
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    renamed = query.model_copy(
        update={"sql_template": query.sql_template.replace("AS n", 'AS "USER_ID"')}
    )
    report = check_query_runtime(renamed, catalog, db)
    assert report.rejection and report.rejection.reason_code == "PII_COLUMN_EXPOSED"


def _node(name: str, children: list[Any] | None = None, /, **info: Any) -> dict:
    return {"name": name, "children": children or [], "extra_info": info}


SCAN = _node(
    "SEQ_SCAN",
    Table="db.main.fact_transactions",
    Filters="txn_date>=x",
    **{"Estimated Cardinality": "10"},
)


@pytest.mark.parametrize(
    ("plan", "reason"),
    [
        ([], "UNSAFE_PHYSICAL_PLAN"),
        ({"name": "x"}, "UNSAFE_PHYSICAL_PLAN"),
        ([_node("")], "UNSAFE_PHYSICAL_PLAN"),
        ([_node("CROSS_PRODUCT", [SCAN])], "UNSAFE_PHYSICAL_PLAN"),
        ([_node("NESTED_LOOP_JOIN", Conditions="a = b")], "UNSAFE_PHYSICAL_PLAN"),
        ([_node("HASH_JOIN", [SCAN])], "UNSAFE_PHYSICAL_PLAN"),
        (
            [_node("HASH_JOIN", [SCAN], Conditions="CAST(k AS VARCHAR) = k")],
            "IMPLICIT_JOIN_CAST",
        ),
        (
            [_node("SEQ_SCAN", Table="db.main.fact_sessions")],
            "MISSING_DATE_BOUND",
        ),
        (
            [
                _node(
                    "SEQ_SCAN",
                    Table="db.main.fact_sessions",
                    Filters="session_date>=x",
                    **{"Estimated Cardinality": "11"},
                )
            ],
            "SCAN_CARDINALITY_EXCEEDED",
        ),
    ],
)
def test_physical_plan_rules(plan: Any, reason: str) -> None:
    with pytest.raises(AnalysisError) as err:
        _plan_checks(plan, 10)
    assert err.value.details == reason


def test_physical_plan_accepts_bounded_hash_join() -> None:
    _plan_checks([_node("HASH_JOIN", [SCAN], Conditions=["k = k"])], 10)


def _guard(
    catalog: SemanticCatalog, conn: Any, deadline: float | None = None
) -> SnapshotGuard:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    return SnapshotGuard(conn, query, catalog, deadline or monotonic() + 30, None)


def test_guard_maps_errors_and_timeouts(catalog: SemanticCatalog) -> None:
    conn = MagicMock()
    with pytest.raises(AnalysisError, match="DB_TIMEOUT"):
        _guard(catalog, conn, monotonic() - 1).execute("SELECT 1", [])
    conn.execute.side_effect = duckdb.InterruptException("stop")
    with pytest.raises(AnalysisError, match="DB_TIMEOUT"):
        _guard(catalog, conn).execute("SELECT 1", [])
    conn.execute.side_effect = duckdb.BinderException("bad")
    with pytest.raises(AnalysisError, match="BINDER_ERROR"):
        _guard(catalog, conn).execute("SELECT 1", [])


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
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = rows
    with pytest.raises(AnalysisError) as err:
        _guard(catalog, conn).schema("SELECT 1", [], "a")
    assert err.value.details == reason


@pytest.mark.parametrize("rows", [[], [(1,)], [(-1, 1)], [("1", 1)]])
def test_guard_rejects_malformed_probe_results(
    catalog: SemanticCatalog, rows: list[tuple]
) -> None:
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = rows
    guard = _guard(catalog, conn)
    with pytest.raises(AnalysisError, match="BINDER_ERROR"):
        guard.dim_pk()


def test_guard_probe_budget(catalog: SemanticCatalog) -> None:
    guard = _guard(catalog, MagicMock())
    guard.probes = catalog.raw["policies"]["max_runtime_probes"]
    with pytest.raises(AnalysisError, match="QUERY_TOO_COMPLEX"):
        guard.dim_pk()


def test_unparseable_explain_fails_closed(catalog: SemanticCatalog) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    conn = MagicMock()
    results = iter([[("n", "BIGINT")], [("physical_plan", "{not json")]])
    conn.execute.return_value.fetchall.side_effect = lambda: next(results)
    report = check_query_runtime(query, catalog, conn)
    assert report.describe_checked and not report.explain_checked
    assert report.rejection and report.rejection.reason_code == "UNSAFE_PHYSICAL_PLAN"


def test_timeout_propagates_without_report(catalog: SemanticCatalog) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    conn = MagicMock()
    conn.execute.side_effect = duckdb.InterruptException("stop")
    with pytest.raises(AnalysisError, match="DB_TIMEOUT"):
        check_query_runtime(query, catalog, conn)


def test_executor_runs_and_verifies_raw_sql(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog
) -> None:
    query = _raw(RAW_JOIN, catalog)
    executor = DuckDBExecutor(small_db, catalog)
    issue(tmp_path, "raw", query)
    with executor.approved(tmp_path, "raw", query):
        first = executor.guard(query)
        assert executor.guard(query) is first
        raw = executor.run(query)
        report = executor.verify(None, query, raw)
    assert report.passed and report.fanout_ratio == 1.0
    assert executor.db_calls == first.probes_executed + 4 + 1


def test_executor_guard_requires_approval(
    small_db: Path, catalog: SemanticCatalog
) -> None:
    executor = DuckDBExecutor(small_db, catalog)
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
    small_db: Path,
    catalog: SemanticCatalog,
    sql: str,
    bound_names: list[str],
) -> None:
    query = _raw(sql, catalog)
    executor = DuckDBExecutor(small_db, catalog)
    issue(tmp_path, "raw", query)
    with executor.approved(tmp_path, "raw", query):
        result = executor.run(query)
        assert result.columns == bound_names and result.rows
        assert executor.verify(None, query, result).passed
        wrong_order = result.model_copy(update={"columns": list(reversed(bound_names))})
        report = executor.verify(None, query, wrong_order)
        assert "RESULT_CONTRACT_FAILED" in [c.details for c in report.checks]


def test_raw_output_contract_requires_declared_query_columns(
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    guard = check_query_runtime(query, catalog, db)
    assert guard.passed
    renamed = query.model_copy(update={"output_columns": ["different"]})
    report = verify_raw_sql(renamed, _result(query, [{"n": 1}]), catalog, guard)
    assert "RESULT_CONTRACT_FAILED" in [c.details for c in report.checks]


def test_raw_output_contract_requires_guard_for_same_sql(
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    other = _raw(f"SELECT COUNT(1) AS m {RAW_TXN} LIMIT 1", catalog)
    other_guard = check_query_runtime(other, catalog, db)
    report = verify_raw_sql(query, _result(other, [{"m": 1}]), catalog, other_guard)
    assert "RESULT_CONTRACT_FAILED" in [c.details for c in report.checks]


@pytest.mark.parametrize("described", ["different", "N"])
def test_runtime_rejects_mismatch_with_stated_alias(
    catalog: SemanticCatalog, described: str
) -> None:
    query = _raw(f"SELECT COUNT(1) AS n {RAW_TXN} LIMIT 1", catalog)
    conn = MagicMock()
    conn.execute.return_value.fetchall.return_value = [(described, "BIGINT")]
    report = check_query_runtime(query, catalog, conn)
    assert report.rejection and report.rejection.sub_reason == "OUTPUT_NAME_MISMATCH"
    assert conn.execute.call_count == 1


def test_executor_rejects_static_safe_but_runtime_unsafe_sql(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog
) -> None:
    raw = copy.deepcopy(catalog.raw)
    raw["policies"]["max_estimated_scan_rows"] = 1
    strict = SemanticCatalog(raw)
    query = _raw(RAW_JOIN, strict)
    executor = DuckDBExecutor(small_db, strict)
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
    db: duckdb.DuckDBPyConnection,
    columns: list[str] | None,
    rows: list[dict[str, Any]],
    passed: bool,
) -> None:
    query = _raw(RAW_JOIN, catalog)
    guard = check_query_runtime(query, catalog, db)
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
    catalog: SemanticCatalog, db: duckdb.DuckDBPyConnection
) -> None:
    start = SqlParameter(kind="date", source="period", value=date(2025, 1, 1))
    end = SqlParameter(kind="date", source="period", value=date(2025, 2, 1))
    limit = SqlParameter(kind="integer", source="limit", value=5)
    sql = RAW_JOIN.replace("DATE '2025-01-01'", "?").replace("DATE '2025-02-01'", "?")
    sql = sql.replace("LIMIT 50", "LIMIT ?")
    query = build_raw_query(
        RawSqlDraft(sql=sql, params=[start, end, start, end, limit]), catalog
    )
    report = check_query_runtime(query, catalog, db)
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
