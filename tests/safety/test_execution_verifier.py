"""S21–S25 on real bounded aggregates, including intentionally corrupted results."""

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import duckdb
import pytest

from analytics_plan_agent.analysis.verifier import verify
from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import (
    AnalysisPlan,
    QueryResult,
    VerificationReport,
)
from analytics_plan_agent.execution.approval import consume, issue
from analytics_plan_agent.execution.duckdb_executor import DuckDBExecutor
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.compiler import compile_query


def case_plan(case_id: str, **changes: object) -> AnalysisPlan:
    cases = resource("data/evals/cases.jsonl").read_text(encoding="utf-8").splitlines()
    case = next(row for row in map(json.loads, cases) if row["id"] == case_id)
    return AnalysisPlan.model_validate({**case["expected_plan"], **changes})


@pytest.mark.parametrize(
    "field",
    ["expires_at", "run_id", "semantic_version", "query_fingerprint", "invalid_json"],
)
def test_s21_expired_or_mismatched_permit(
    tmp_path: Path, catalog: SemanticCatalog, field: str
) -> None:
    query = compile_query(case_plan("en_summary"), catalog)
    token = issue(tmp_path, "demo", query)
    value = (
        datetime.now(UTC) - timedelta(seconds=1)
        if field == "expires_at"
        else "different"
    )
    permit = tmp_path / "approval.json"
    permit.write_text(
        "{"
        if field == "invalid_json"
        else token.model_copy(update={field: value}).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
        consume(tmp_path, "demo", query)
    assert not permit.exists()


def test_s21_approval_is_single_use_and_read_only(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog
) -> None:
    executor = DuckDBExecutor(small_db, catalog)
    query = compile_query(case_plan("en_summary"), catalog)
    other = compile_query(case_plan("en_trend"), catalog)
    with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
        executor.run(query)
    with (
        pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"),
        executor.approved(tmp_path, "demo", query),
    ):
        pass
    assert executor.db_calls == 0
    issue(tmp_path, "demo", query)
    with executor.approved(tmp_path, "demo", query):
        assert executor.connection is not None
        assert executor.connection.execute(
            "SELECT current_setting('access_mode')"
        ).fetchall() == [("read_only",)]
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            executor.run(other)
        raw = executor.run(query)
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            executor.run(query)
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            executor.verify(case_plan("en_trend"), query, raw)
    with (
        pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"),
        executor.approved(tmp_path, "demo", query),
    ):
        pass
    assert executor.db_calls >= 1


@pytest.mark.parametrize("fault", ["rows", "bytes", "timeout"])
def test_s21_runtime_resource_limits(
    catalog: SemanticCatalog,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    # The DB-side LIMIT and the result transport cap are independent defenses.
    query = compile_query(case_plan("en_summary"), catalog)
    connection = Mock()
    cursor = connection.execute.return_value
    cursor.description = [("value",)]
    cursor.fetchmany.return_value = (
        [(i,) for i in range(201)] if fault == "rows" else [("x" * 204801,)]
    )
    if fault == "timeout":
        connection.execute.side_effect = duckdb.InterruptException("interrupted")
    timer = Mock()
    monkeypatch.setattr("analytics_plan_agent.execution.duckdb_executor.Timer", timer)
    executor = DuckDBExecutor(tmp_path / "unused", catalog)
    executor.connection = connection
    executor._approved_query = query
    with pytest.raises(
        AnalysisError, match="DB_TIMEOUT" if fault == "timeout" else "RESULT_TOO_LARGE"
    ):
        executor._read(query)
    timer.assert_called_once_with(
        catalog.raw["policies"]["query_timeout_seconds"], connection.interrupt
    )
    timer.return_value.start.assert_called_once()
    timer.return_value.cancel.assert_called_once()
    timer.return_value.join.assert_called_once()


def test_s22_duplicate_merchant_dimension_fails_closed(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    # Omit the PK deliberately to simulate a broken source dimension.
    path = tmp_path / "duplicated.duckdb"
    with duckdb.connect(str(path)) as conn:
        conn.execute(
            "CREATE TABLE dim_merchants AS SELECT 1 AS merchant_id, 'retail' AS merchant_category FROM range(2)"
        )
        conn.execute("""
            CREATE TABLE fact_transactions AS SELECT i AS txn_id, DATE '2025-10-01' AS txn_date,
            i AS user_id, 1 AS merchant_id, 9.00 AS amount_usd, 'approved' AS status
            FROM range(40) r(i)
        """)
    plan = case_plan(
        "edge_small",
        dimensions=["merchant_category"],
        filters=[],
        metrics=["gross_volume"],
        primary_period={"start": "2025-10-01", "end_exclusive": "2025-11-01"},
    )
    query = compile_query(plan, catalog)
    executor = DuckDBExecutor(path, catalog)
    issue(tmp_path, "demo", query)
    with executor.approved(tmp_path, "demo", query):
        with pytest.raises(AnalysisError, match="JOIN_FANOUT_DETECTED") as rejected:
            executor.run(query)
        assert (
            rejected.value.rejection
            and rejected.value.rejection.reason_code == "DIM_KEY_NOT_UNIQUE"
        )
        report = executor.verify(
            plan, query, QueryResult(columns=query.output_columns, rows=[], row_count=0)
        )
    assert not report.passed and report.fanout_ratio == 2
    assert [c.details for c in report.checks if not c.passed] == [
        "JOIN_FANOUT_DETECTED"
    ]


@pytest.mark.parametrize("top_n", [None, 1])
def test_s23_control_total_catches_inflation(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog, top_n: int | None
) -> None:
    plan = case_plan("en_methods", top_n=top_n, metrics=["transactions"], sort=None)
    query = compile_query(plan, catalog)
    executor = DuckDBExecutor(small_db, catalog)
    issue(tmp_path, "demo", query)
    with executor.approved(tmp_path, "demo", query):
        raw = executor.run(query)
        report = executor.verify(plan, query, raw)
        assert report.passed
        if top_n:
            assert (
                report.total_coverage_ratio is not None
                and report.total_coverage_ratio < 1
            )
            assert "PARTIAL_TOTAL_DUE_TO_TOP_N" in [w.code for w in report.warnings]
        raw.rows[0]["transactions"] = 1_000_000
        failed = executor.verify(plan, query, raw)
    assert not failed.passed
    assert "TOTAL_RECONCILIATION_FAILED" in [c.details for c in failed.checks]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("conversion_rate", Decimal("0.99")),
        ("sessions", -1),
        ("unique_users", 99),
        ("conversion_rate", None),
        ("transactions", "invalid"),
        ("transactions", Decimal("NaN")),
    ],
)
def test_s24_result_contract(
    catalog: SemanticCatalog, field: str, value: object
) -> None:
    plan = case_plan(
        "en_summary",
        metrics=["conversion_rate", "sessions", "transactions", "unique_users"],
    )
    query = compile_query(plan, catalog)
    columns = query.output_columns
    row = {
        "conversion_rate": 0.5,
        "sessions": 6,
        "transactions": 3,
        "unique_users": 2,
        field: value,
    }
    raw = QueryResult.model_validate(
        {"columns": columns, "rows": [row], "row_count": 1}
    )

    def controls(q):
        return QueryResult(
            columns=q.output_columns,
            rows=[{"population": 1, "distinct_keys": 1}],
            row_count=1,
        )

    failed = verify(plan, query, raw, catalog, controls)
    assert not failed.passed
    assert "RESULT_CONTRACT_FAILED" in [c.details for c in failed.checks]


@pytest.mark.parametrize(
    "denom,value", [(0, None), (2, float("inf")), (2, float("nan"))]
)
def test_s24_undefined_metric_normalization(
    catalog: SemanticCatalog, denom: int, value: float | None
) -> None:
    plan = case_plan("en_summary", metrics=["avg_order_value"])
    query = compile_query(plan, catalog)
    raw = QueryResult(
        columns=query.output_columns,
        rows=[
            {
                "avg_order_value": value,
                "proof_gross_volume": 0,
                "proof_transactions": denom,
            }
        ],
        row_count=1,
    )
    report = verify(plan, query, raw, catalog, Mock())
    assert report.passed and raw.rows[0]["avg_order_value"] is None
    assert [w.code for w in report.warnings] == ["ZERO_DENOMINATOR"]


@pytest.mark.parametrize(
    ("field", "value"), [("proof_unique_users", 2), ("month", date(2030, 1, 1))]
)
def test_s25_unexpected_buckets_or_group_sizes(
    tmp_path: Path,
    small_db: Path,
    catalog: SemanticCatalog,
    field: str,
    value: date | int,
) -> None:
    plan = case_plan("en_trend")
    query = compile_query(plan, catalog)
    executor = DuckDBExecutor(small_db, catalog)
    issue(tmp_path, "demo", query)
    with executor.approved(tmp_path, "demo", query):
        raw = executor.run(query)
        raw.rows[0][field] = value
        report = executor.verify(plan, query, raw)
    assert not report.passed
    assert "RESULT_CONTRACT_FAILED" in [c.details for c in report.checks]


def test_s25_missing_fields_and_period_pair(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog
) -> None:
    plan = case_plan("relative_yoy")
    query = compile_query(plan, catalog)
    executor = DuckDBExecutor(small_db, catalog)
    issue(tmp_path, "demo", query)
    with executor.approved(tmp_path, "demo", query):
        raw = executor.run(query)
        partial = raw.model_copy(update={"rows": raw.rows[:1], "row_count": 1})
        report = executor.verify(plan, query, partial)
        assert report.passed and "MISSING_COMPARISON_PERIOD" in [
            w.code for w in report.warnings
        ]
        partial.rows[0].pop("period_label")
        assert not executor.verify(plan, query, partial).passed


def test_s25_null_category_and_suppression(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog
) -> None:
    plan = case_plan("edge_unknown", filters=[])
    query = compile_query(plan, catalog)
    executor = DuckDBExecutor(small_db, catalog)
    issue(tmp_path, "demo", query)
    with executor.approved(tmp_path, "demo", query):
        raw = executor.run(query)
        report = executor.verify(plan, query, raw)
    assert report.passed and "artisan_crafts" not in {
        r["merchant_category"] for r in raw.rows
    }
    assert {"NULL_DIMENSION_NORMALIZED", "SMALL_GROUP_SUPPRESSED"} <= {
        w.code for w in report.warnings
    }


def verified_run(
    db: Path, tmp_path: Path, catalog: SemanticCatalog, plan: AnalysisPlan
) -> tuple[QueryResult, VerificationReport]:
    query = compile_query(plan, catalog)
    executor = DuckDBExecutor(db, catalog)
    issue(tmp_path, "demo", query)
    with executor.approved(tmp_path, "demo", query):
        raw = executor.run(query)
        return raw, executor.verify(plan, query, raw)


@pytest.mark.parametrize(
    "metrics",
    [
        ["sessions", "conversion_rate"],
        ["transactions", "sessions", "conversion_rate"],
        ["sessions", "unique_users", "conversion_rate"],
    ],
)
def test_s25_multi_fact_suppression_never_fabricates_zero(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog, metrics: list[str]
) -> None:
    # Cross-border category slices have >= 20 session users but < 20 approved
    # transaction users; they must be omitted, not reported as 0 conversions.
    plan = case_plan(
        "en_mix", metrics=metrics, dimensions=["merchant_category", "region"]
    )
    raw, report = verified_run(small_db, tmp_path, catalog, plan)
    assert [c.details for c in report.checks if not c.passed] == []
    assert "SMALL_GROUP_SUPPRESSED" in {w.code for w in report.warnings}
    assert ("dining", "cross_border") not in {
        (r["merchant_category"], r["region"]) for r in raw.rows
    }
    bases = ("proof_transactions", "transactions", "conversion_rate")
    assert all(Decimal(str(r[b])) > 0 for r in raw.rows for b in bases if b in r)
    assert all(
        Decimal(str(r["unique_users"])) >= 20 for r in raw.rows if "unique_users" in r
    )


def test_s25_key_absent_from_one_fact_is_reported_suppressed(
    tmp_path: Path, small_db: Path, catalog: SemanticCatalog
) -> None:
    path = tmp_path / "no_dining_txns.duckdb"
    path.write_bytes(small_db.read_bytes())
    with duckdb.connect(str(path)) as conn:
        conn.execute(
            "DELETE FROM fact_transactions WHERE merchant_id IN "
            "(SELECT merchant_id FROM dim_merchants WHERE merchant_category = 'dining')"
        )
    # Neither fact CTE drops a group here; only the combining join omits dining.
    plan = case_plan(
        "en_mix",
        dimensions=["merchant_category"],
        filters=[
            {
                "dimension": "merchant_category",
                "operator": "in",
                "values": ["dining", "grocery"],
            }
        ],
    )
    raw, report = verified_run(path, tmp_path, catalog, plan)
    assert [c.details for c in report.checks if not c.passed] == []
    assert "SMALL_GROUP_SUPPRESSED" in {w.code for w in report.warnings}
    assert "dining" not in {r["merchant_category"] for r in raw.rows}


def test_s25_direct_verify_applies_sql_gate(catalog: SemanticCatalog) -> None:
    plan = case_plan("en_summary", metrics=["transactions"])
    query = compile_query(plan, catalog)
    unsafe = query.model_copy(
        update={"sql_template": query.sql_template.replace("SELECT", "SELECT *, ", 1)}
    )
    raw = QueryResult(
        columns=query.output_columns, rows=[{"transactions": 1}], row_count=1
    )
    runner = Mock()
    report = verify(plan, unsafe, raw, catalog, runner)
    assert not report.passed
    assert [(c.name, c.details) for c in report.checks] == [
        ("SQL Safety Gate", "SQL_SAFETY_REJECTED")
    ]
    runner.assert_not_called()
