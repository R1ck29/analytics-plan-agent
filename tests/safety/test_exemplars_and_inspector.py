"""Exemplars are gate-validated at load; inspection returns only k-anonymous aggregates."""

import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from recorded import Session, warehouse

from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import DateRange
from analytics_plan_agent.execution.approval import issue
from analytics_plan_agent.execution.boundary import ExecutionMode
from analytics_plan_agent.execution.executor import PlanOnlyExecutor
from analytics_plan_agent.execution.fixtures import (
    FixtureAttestationVerifier,
    FixtureMetadataProvider,
    RecordedSchema,
)
from analytics_plan_agent.execution.inspector import WarehouseDataInspector
from analytics_plan_agent.execution.metadata import ColumnMetadata
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.exemplars import ExemplarStore
from analytics_plan_agent.sql.gate_models import RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query

EXEMPLARS = resource("configs/exemplars")
FORBIDDEN = ["user_id", "txn_id", "session_id", "merchant_id", "merchant_code"]
GOOD = "quarterly_volume_summary"


def test_checked_in_exemplars_pass_every_layer_and_execute(
    tmp_path: Path, catalog: SemanticCatalog, session: Session
) -> None:
    store = ExemplarStore.load(EXEMPLARS, catalog, session)
    assert len(store.exemplars) == 5
    # The runtime guard describes and explains each one at least.
    assert session.db_calls >= 2 * len(store.exemplars)
    executor = warehouse(catalog)
    for exemplar in store.exemplars:
        query = build_raw_query(RawSqlDraft(sql=exemplar.sql), catalog)
        assert exemplar.query_fingerprint == query.query_fingerprint
        issue(tmp_path, "run", query)
        with executor.approved(tmp_path, "run", query):
            rows = executor.run(query).rows
        assert 0 < len(rows) <= catalog.raw["policies"]["max_result_rows"]


def _in_dialect(catalog: SemanticCatalog, dialect: SqlDialect) -> SemanticCatalog:
    return replace(catalog, raw={**catalog.raw, "dialect": dialect.value})


@pytest.mark.parametrize("dialect", list(SqlDialect))
def test_each_dialect_loads_its_own_five_exemplars(
    catalog: SemanticCatalog, dialect: SqlDialect
) -> None:
    store = ExemplarStore.load(EXEMPLARS, _in_dialect(catalog, dialect))
    suffix = "_hive" if dialect is SqlDialect.HIVE else ""
    assert {e.metadata.id for e in store.exemplars} == {
        "category_breakdown_dim_join",
        "gateway_approval_rate_by_region",
        f"monthly_channel_conversion{suffix}",
        "quarterly_volume_summary",
        "yoy_top_categories_compare",
    }
    assert all(dialect in e.metadata.dialects for e in store.exemplars)


def test_an_exemplar_declared_for_the_wrong_dialect_fails_closed(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    """A Hive label does not make DATE_TRUNC valid Hive."""
    name = "monthly_channel_conversion.sql"
    text = (EXEMPLARS / name).read_text(encoding="utf-8")
    declared = "-- @dialects: trino, databricks"
    assert declared in text
    (tmp_path / name).write_text(text.replace(declared, "-- @dialects: hive"))
    with pytest.raises(AnalysisError) as err:
        ExemplarStore.load(tmp_path, _in_dialect(catalog, SqlDialect.HIVE))
    assert err.value.code == "EXEMPLAR_INVALID"
    assert "SQL_SAFETY_REJECTED" in str(err.value.__cause__)


def test_a_plan_only_executor_never_probes(catalog: SemanticCatalog) -> None:
    """Without a proven boundary the static gate alone validates exemplars."""
    executor = PlanOnlyExecutor(catalog)
    assert len(ExemplarStore.load(EXEMPLARS, catalog, executor).exemplars) == 5


def test_a_boundary_looser_than_the_catalog_never_probes(
    catalog: SemanticCatalog,
) -> None:
    executor = Session(catalog)
    verifier = FixtureAttestationVerifier()
    loose = executor.boundary.limits.model_copy(
        update={"max_scan_bytes": 100 * 1024**3}
    )
    executor.boundary = verifier.attest(catalog, limits=loose)
    executor.attestation_verifier = verifier
    assert len(ExemplarStore.load(EXEMPLARS, catalog, executor).exemplars) == 5
    assert executor.db_calls == 0


def test_select_is_deterministic_lexical_ranking(catalog: SemanticCatalog) -> None:
    store = ExemplarStore.load(EXEMPLARS, catalog)
    picks = store.select("conversion rate by channel per month", limit=2)
    assert len(picks) == 2 and picks[0].id == "monthly_channel_conversion"
    assert picks[0].sql.startswith("WITH")
    assert [p.id for p in store.select("zzz", limit=5)] == sorted(
        e.metadata.id for e in store.exemplars
    )
    assert store.select("anything", limit=0) == []


def _header(exemplar_id: str, tables: str) -> str:
    return (
        f"-- @id: {exemplar_id}\n-- @title: Poisoned\n-- @intent: custom\n"
        f"-- @metrics: n\n-- @dimensions: channel\n-- @tables: {tables}\n"
        "-- @notes: Must be refused.\n-- ---\n"
    )


TXN = (
    "FROM fact_transactions AS f WHERE f.txn_date >= DATE '2025-01-01' "
    "AND f.txn_date < DATE '2025-02-01'"
)
GROUPED = f"SELECT f.channel AS channel, COUNT(1) AS n {TXN} GROUP BY 1"
R4_CAST = (
    "WITH a AS (SELECT 'current' AS period_label, DATE_TRUNC('month', s.session_date) "
    "AS k, COUNT(1) AS m FROM fact_sessions AS s WHERE s.session_date >= DATE "
    "'2025-01-01' AND s.session_date < DATE '2025-02-01' GROUP BY 2 HAVING "
    "COUNT(DISTINCT s.user_id) >= 20), b AS (SELECT 'current' AS period_label, "
    f"f.channel AS k, COUNT(1) AS n {TXN} GROUP BY 2 HAVING COUNT(DISTINCT "
    "f.user_id) >= 20) SELECT a.k, a.m, b.n FROM a INNER JOIN b ON a.period_label "
    "= b.period_label AND a.k = b.k LIMIT 10"
)
R4_UNION = (
    "WITH a AS (SELECT 'current' AS period_label, CAST(f.merchant_id AS BIGINT) AS k, "
    f"COUNT(1) AS n {TXN} GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20 UNION ALL "
    "SELECT 'reference' AS period_label, CAST(0 AS DOUBLE) AS k, COUNT(1) AS n "
    f"{TXN} GROUP BY 2 HAVING COUNT(DISTINCT f.user_id) >= 20), top_keys AS (SELECT k "
    "FROM a WHERE period_label = 'current' LIMIT 5) SELECT a.period_label, a.k, a.n "
    "FROM a INNER JOIN top_keys ON a.k = top_keys.k LIMIT 10"
)
POISONED = {
    "pii-projection": _header("bad", "fact_transactions")
    + f"SELECT f.user_id AS who, COUNT(1) AS n {TXN} GROUP BY 1 LIMIT 5",
    "missing-date-bound": _header("bad", "fact_transactions")
    + "SELECT COUNT(1) AS n FROM fact_transactions AS f LIMIT 1",
    "missing-having": _header("bad", "fact_transactions") + GROUPED + " LIMIT 5",
    "r4-cast-join": _header("bad", "fact_sessions, fact_transactions") + R4_CAST,
    "r4-union-type": _header("bad", "fact_transactions") + R4_UNION,
    "read-csv": _header("bad", "fact_transactions")
    + "SELECT COUNT(1) AS n FROM read_csv('payments.csv') AS f LIMIT 1",
    "comment-in-body": _header("bad", "fact_transactions")
    + f"{GROUPED} -- note\nHAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 5",
    "tables-mismatch": _header("bad", "fact_transactions, dim_merchants")
    + f"{GROUPED} HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 5",
    "id-mismatch": _header("other", "fact_transactions")
    + f"{GROUPED} HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 5",
    "extra-field": "-- @owner: someone\n"
    + _header("bad", "fact_transactions")
    + f"{GROUPED} HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 5",
    "no-terminator": _header("bad", "fact_transactions").replace("-- ---\n", "")
    + f"{GROUPED} HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 5",
}


def test_the_poisoned_header_is_valid_by_itself(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    """Each case below therefore fails for its own defect."""
    body = f"{GROUPED} HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 5"
    text = _header("bad", "fact_transactions") + body
    (tmp_path / "bad.sql").write_text(text, encoding="utf-8")
    assert len(ExemplarStore.load(tmp_path, catalog).exemplars) == 1


@pytest.mark.parametrize("case", sorted(POISONED))
def test_poisoned_exemplar_fails_closed(
    tmp_path: Path, catalog: SemanticCatalog, case: str
) -> None:
    shutil.copy(EXEMPLARS / f"{GOOD}.sql", tmp_path)
    (tmp_path / "bad.sql").write_text(POISONED[case], encoding="utf-8")
    with pytest.raises(AnalysisError) as err:
        ExemplarStore.load(tmp_path, catalog)
    assert err.value.code == "EXEMPLAR_INVALID"


def test_duplicate_ids_and_empty_directory_fail_closed(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    with pytest.raises(AnalysisError, match="EXEMPLAR_INVALID"):
        ExemplarStore.load(tmp_path, catalog)
    shutil.copy(EXEMPLARS / f"{GOOD}.sql", tmp_path / f"{GOOD}.sql")
    shutil.copy(EXEMPLARS / f"{GOOD}.sql", tmp_path / "copy.sql")
    with pytest.raises(AnalysisError, match="EXEMPLAR_INVALID"):
        ExemplarStore.load(tmp_path, catalog)


def test_runtime_rejected_exemplar_fails_closed(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    raw = {**catalog.raw, "policies": {**catalog.raw["policies"]}}
    raw["policies"]["max_estimated_scan_rows"] = 1
    shutil.copy(EXEMPLARS / f"{GOOD}.sql", tmp_path)
    strict = SemanticCatalog(raw)
    assert len(ExemplarStore.load(tmp_path, strict).exemplars) == 1
    with pytest.raises(AnalysisError, match="EXEMPLAR_INVALID") as err:
        ExemplarStore.load(tmp_path, strict, Session(strict))
    assert "Runtime guard rejected query" in err.value.details


@pytest.fixture
def inspector(
    session: Session,
    fixture_metadata: FixtureMetadataProvider,
    catalog: SemanticCatalog,
) -> WarehouseDataInspector:
    return WarehouseDataInspector(session, fixture_metadata, catalog)


def test_describe_schema_lists_allowlist_with_exact_types(
    inspector: WarehouseDataInspector, catalog: SemanticCatalog
) -> None:
    snapshot = inspector.describe_schema()
    assert {t.table for t in snapshot.tables} == set(catalog.raw["tables"])
    for table in snapshot.tables:
        assert {c.name: c.sql_type for c in table.columns} == {
            c: catalog.column_type(table.table, c).raw
            for c in catalog.raw["tables"][table.table]["allowed_columns"]
        }
        for column in table.columns:
            assert column.forbidden_in_output is (column.name in FORBIDDEN)
    assert snapshot.min_group_users == 20 and inspector.calls_used == 1
    assert inspector.db_calls == 0


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("fact_transactions", "user_id"),
        ("fact_transactions", "txn_id"),
        ("fact_sessions", "session_id"),
        ("fact_transactions", "merchant_id"),
        ("dim_merchants", "merchant_code"),
    ],
)
def test_profile_rejects_forbidden_columns(
    inspector: WarehouseDataInspector, table: str, column: str
) -> None:
    with pytest.raises(AnalysisError) as err:
        inspector.profile_column(table, column)
    assert (err.value.code, err.value.details) == (
        "SQL_SAFETY_REJECTED",
        "PII_COLUMN_EXPOSED",
    )
    assert inspector.db_calls == 0


@pytest.mark.parametrize(
    ("table", "column", "detail"),
    [
        ("information_schema", "x", "UNAPPROVED_RELATION"),
        ("fact_transactions", "secret", "UNAPPROVED_COLUMN"),
    ],
)
def test_profile_rejects_unlisted_relations(
    inspector: WarehouseDataInspector, table: str, column: str, detail: str
) -> None:
    with pytest.raises(AnalysisError) as err:
        inspector.profile_column(table, column)
    assert err.value.details == detail


def test_dimension_profile_suppresses_small_categories(
    inspector: WarehouseDataInspector,
) -> None:
    profile = inspector.profile_column("dim_merchants", "merchant_category")
    values = {v.value: v for v in profile.top_values}
    assert "artisan_crafts" not in values
    assert values["UNKNOWN"].unique_users >= 25
    assert all(v.unique_users >= 20 for v in profile.top_values)
    assert profile.min_value is None and profile.max_value is None
    assert profile.row_count == profile.non_null_count + round(
        profile.null_rate * profile.row_count
    )


def test_fact_profile_defaults_to_recent_bounded_period(
    inspector: WarehouseDataInspector,
) -> None:
    profile = inspector.profile_column("fact_transactions", "channel")
    assert profile.period == DateRange(
        start=date(2026, 4, 2), end_exclusive=date(2026, 7, 1)
    )
    assert profile.min_value is not None and len(profile.top_values) <= 20
    numeric = inspector.profile_column(
        "fact_transactions",
        "amount_usd",
        DateRange(start=date(2025, 1, 1), end_exclusive=date(2025, 1, 2)),
    )
    assert numeric.top_values == [] and numeric.row_count > 0


@pytest.mark.parametrize(
    "period",
    [
        DateRange(start=date(2023, 1, 1), end_exclusive=date(2024, 2, 1)),
        DateRange(start=date(2026, 6, 1), end_exclusive=date(2026, 7, 2)),
        DateRange(start=date(2024, 1, 1), end_exclusive=date(2026, 1, 3)),
    ],
)
def test_profile_period_is_bounded(
    inspector: WarehouseDataInspector, period: DateRange
) -> None:
    with pytest.raises(AnalysisError, match="MISSING_DATE_BOUND"):
        inspector.profile_column("fact_sessions", "channel", period)


def test_sample_aggregates_never_returns_small_groups(
    inspector: WarehouseDataInspector,
) -> None:
    sample = inspector.sample_aggregates(
        "dim_merchants", ["merchant_category", "merchant_tier"], limit=20
    )
    assert 0 < len(sample.rows) <= 20
    assert all(int(str(r["unique_users"])) >= 20 for r in sample.rows)
    assert not set(sample.columns) & set(FORBIDDEN)
    assert all(r["merchant_category"] != "artisan_crafts" for r in sample.rows)
    sessions = inspector.sample_aggregates("fact_sessions", ["month", "channel"])
    assert sessions.columns == ["month", "channel", "row_count", "unique_users"]


@pytest.mark.parametrize(
    ("table", "dimensions", "limit", "detail"),
    [
        ("fact_transactions", ["channel"], 21, "LIMIT_VIOLATION"),
        ("fact_transactions", ["channel"], 0, "LIMIT_VIOLATION"),
        ("fact_transactions", [], 5, "QUERY_TOO_COMPLEX"),
        ("fact_transactions", ["channel", "region", "status"], 5, "QUERY_TOO_COMPLEX"),
        ("fact_transactions", ["user_id"], 5, "PII_COLUMN_EXPOSED"),
        ("fact_transactions", ["amount_usd"], 5, "UNAPPROVED_COLUMN"),
        ("pg_catalog", ["channel"], 5, "UNAPPROVED_RELATION"),
    ],
)
def test_sample_aggregates_rejects_unsafe_requests(
    inspector: WarehouseDataInspector,
    table: str,
    dimensions: list[str],
    limit: int,
    detail: str,
) -> None:
    with pytest.raises(AnalysisError) as err:
        inspector.sample_aggregates(table, dimensions, limit=limit)
    assert err.value.details == detail


def test_every_inspection_query_passes_l1(
    inspector: WarehouseDataInspector, monkeypatch: pytest.MonkeyPatch
) -> None:
    from analytics_plan_agent.execution import inspector as module

    checked: list[str] = []
    original = module.check_query_static

    def spy(query, catalog, *, mode=None):  # type: ignore[no-untyped-def]
        checked.append(query.sql_template)
        return original(query, catalog, mode=mode)

    monkeypatch.setattr(module, "check_query_static", spy)
    inspector.profile_column("fact_transactions", "status")
    inspector.sample_aggregates("fact_transactions", ["week"])
    # One DESCRIBE-free scalar, one top-values and one sample query.
    assert len(checked) == inspector.db_calls == 3


def test_inspection_budget_is_enforced(inspector: WarehouseDataInspector) -> None:
    for _ in range(10):
        inspector.sample_aggregates("fact_sessions", ["channel"], limit=1)
    with pytest.raises(AnalysisError, match="INSPECTION_BUDGET_EXCEEDED"):
        inspector.describe_schema()
    assert inspector.calls_used == 10


def test_probe_errors_fail_closed(
    inspector: WarehouseDataInspector, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        raise AnalysisError("DB_ERROR")

    monkeypatch.setattr(inspector.executor, "execute_probe", broken)
    with pytest.raises(AnalysisError, match="DB_ERROR"):
        inspector.sample_aggregates("fact_sessions", ["channel"])


@pytest.mark.parametrize("rows", [[], [(1, 1, 1)], [(None,) * 6], [(1,) * 6] * 2])
def test_malformed_probe_results_fail_closed(
    inspector: WarehouseDataInspector,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[tuple],
) -> None:
    monkeypatch.setattr(inspector.executor, "execute_probe", lambda *_: rows)
    with pytest.raises(AnalysisError, match="DB_ERROR"):
        inspector.profile_column("fact_transactions", "amount_usd")


def _probe(inspector: WarehouseDataInspector) -> None:
    inspector.sample_aggregates("fact_sessions", ["channel"], limit=1)


def test_an_unproven_boundary_allows_metadata_but_no_probe(
    session: Session,
    fixture_metadata: FixtureMetadataProvider,
    catalog: SemanticCatalog,
) -> None:
    plan_only = WarehouseDataInspector(
        PlanOnlyExecutor(catalog), fixture_metadata, catalog
    )
    assert plan_only.describe_schema().tables
    for call in (
        lambda: _probe(plan_only),
        lambda: plan_only.profile_column("fact_transactions", "channel"),
        lambda: plan_only.profile_column("dim_merchants", "merchant_tier"),
    ):
        with pytest.raises(AnalysisError) as err:
            call()
        assert err.value.code == "BOUNDARY_UNVERIFIED"
        assert "ATTESTATION_MISSING" in err.value.details

    proven = session.boundary
    assert proven.attestation is not None
    forged = proven.attestation.model_copy(update={"signature": "0" * 64})
    inspector = WarehouseDataInspector(session, fixture_metadata, catalog)
    for change, unmet in (
        ({"attestation": forged}, "ATTESTATION_UNVERIFIED"),
        ({"mode": ExecutionMode.PLAN_ONLY}, "MODE_NOT_AUTO_EXEC"),
        ({"dialect": SqlDialect.HIVE}, "DIALECT_MISMATCH"),
    ):
        session.boundary = proven.model_copy(update=change)
        with pytest.raises(AnalysisError, match="BOUNDARY_UNVERIFIED") as err:
            _probe(inspector)
        assert unmet in err.value.details
    assert plan_only.db_calls == inspector.db_calls == session.db_calls == 0
    session.boundary = proven
    _probe(inspector)
    assert inspector.db_calls == session.db_calls == 1


def test_inspector_refuses_a_warehouse_of_another_dialect(
    session: Session,
    fixture_metadata: FixtureMetadataProvider,
    catalog: SemanticCatalog,
) -> None:
    hive = WarehouseDataInspector(
        session, fixture_metadata, _in_dialect(catalog, SqlDialect.HIVE)
    )
    with pytest.raises(AnalysisError, match="SCHEMA_MISMATCH"):
        hive.describe_schema()
    with pytest.raises(AnalysisError, match="BOUNDARY_UNVERIFIED"):
        _probe(hive)
    assert session.db_calls == 0


@pytest.mark.parametrize("sql_type", [None, "DOUBLE", "GEOGRAPHY"])
def test_describe_schema_detects_drift(
    session: Session, catalog: SemanticCatalog, sql_type: str | None
) -> None:
    """A lost, retyped or unreadable column never reaches a planner."""
    text = resource("data/evals/schema_snapshot.json").read_text(encoding="utf-8")
    schema = RecordedSchema.model_validate_json(text)
    first, *others = schema.tables["fact_sessions"]
    changed: list[ColumnMetadata] = (
        [first.model_copy(update={"sql_type": sql_type})] if sql_type else []
    )
    tables = {**schema.tables, "fact_sessions": [*changed, *others]}
    metadata = FixtureMetadataProvider(schema.model_copy(update={"tables": tables}))
    with pytest.raises(AnalysisError, match="SCHEMA_MISMATCH"):
        WarehouseDataInspector(session, metadata, catalog).describe_schema()


HIVE_BUCKETS = {
    "day": "f.txn_date AS day",
    "week": "PMOD(DATEDIFF(f.txn_date, '1970-01-05'), 7)",
    "month": "TRUNC(f.txn_date, 'MM')",
    "year": "TRUNC(f.txn_date, 'YEAR')",
}


@pytest.mark.parametrize("dialect", list(SqlDialect))
@pytest.mark.parametrize("unit", ["day", "week", "month", "quarter", "year"])
def test_date_buckets_use_functions_of_the_dialect(
    fixture_metadata: FixtureMetadataProvider,
    catalog: SemanticCatalog,
    monkeypatch: pytest.MonkeyPatch,
    dialect: SqlDialect,
    unit: str,
) -> None:
    target = _in_dialect(catalog, dialect)
    executor = Session(target)
    probed: list[str] = []

    def answer(sql: str, params: list[object]) -> list[tuple]:
        probed.append(sql)
        return []

    monkeypatch.setattr(executor, "execute_probe", answer)
    inspector = WarehouseDataInspector(executor, fixture_metadata, target)
    if dialect is SqlDialect.HIVE and unit == "quarter":
        with pytest.raises(AnalysisError) as err:
            inspector.sample_aggregates("fact_transactions", [unit])
        assert err.value.details == "FORBIDDEN_FUNCTION"
        return
    # Every probe passed the static gate of its dialect before it got here.
    inspector.sample_aggregates("fact_transactions", [unit])
    (sql,) = probed
    if dialect is SqlDialect.HIVE:
        assert HIVE_BUCKETS[unit] in sql and "DATE_TRUNC" not in sql
    else:
        assert f"DATE_TRUNC('{unit}', f.txn_date) AS {unit}" in sql
