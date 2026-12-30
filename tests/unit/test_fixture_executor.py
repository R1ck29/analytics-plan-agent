"""Recorded executions replay every case and refuse whatever a warehouse would."""

import ast
import json
import subprocess
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Literal

import pytest
from recorded import REMOVED_ENGINE

import analytics_plan_agent
from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import AnalysisPlan, CompiledQuery, QueryResult
from analytics_plan_agent.execution import (
    ExecutionBoundary,
    SchemaMetadataProvider,
    WarehouseExecutor,
)
from analytics_plan_agent.execution.approval import consume, issue
from analytics_plan_agent.execution.fixtures import (
    FixtureAttestationVerifier,
    FixtureMetadataProvider,
    FixtureWarehouseExecutor,
    RecordedExecution,
    RecordedResult,
    RecordedSchema,
    load_recordings,
)
from analytics_plan_agent.execution.metadata import ColumnMetadata
from analytics_plan_agent.interfaces.evaluation import evaluate
from analytics_plan_agent.orchestration.workflow import Workflow
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.compiler import compile_query
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_l3 import guard_deadline

HIVE = SqlDialect.HIVE
CASES = resource("data/evals/cases.jsonl")
type Recordings = dict[str, RecordedExecution]


@pytest.fixture(scope="module")
def recordings() -> Recordings:
    return load_recordings(resource("data/evals/recorded_executions.json"))


@pytest.fixture
def schema() -> RecordedSchema:
    text = resource("data/evals/schema_snapshot.json").read_text(encoding="utf-8")
    return RecordedSchema.model_validate_json(text)


def case_plan(case_id: str) -> AnalysisPlan:
    rows = map(json.loads, CASES.read_text(encoding="utf-8").splitlines())
    return AnalysisPlan.model_validate(
        next(row for row in rows if row["id"] == case_id)["expected_plan"]
    )


def proven(
    catalog: SemanticCatalog, recordings: Recordings, **limits: int
) -> FixtureWarehouseExecutor:
    """An executor whose boundary holds, optionally under tighter limits."""
    verifier = FixtureAttestationVerifier()
    policy = verifier.attest(catalog).limits.model_copy(update=limits)
    return FixtureWarehouseExecutor(
        catalog,
        recordings,
        boundary=verifier.attest(catalog, limits=policy),
        attestation_verifier=verifier,
    )


def approve(
    executor: WarehouseExecutor, directory: Path, query: CompiledQuery
) -> AbstractContextManager[None]:
    issue(directory, "run-1", query)
    return executor.approved(directory, "run-1", query)


def replace_recording(
    recordings: Recordings, query: CompiledQuery, **changes: object
) -> Recordings:
    key = query.query_fingerprint
    return {**recordings, key: recordings[key].model_copy(update=changes)}


# Replay of the evaluation cases


@pytest.mark.parametrize("planner", ["offline", "rule"])
def test_all_forty_cases_replay_without_a_database(
    tmp_path: Path,
    catalog: SemanticCatalog,
    recordings: Recordings,
    planner: Literal["offline", "rule"],
) -> None:
    executor = proven(catalog, recordings)
    flow = Workflow(planner, tmp_path / "artifacts", executor=executor)
    report = evaluate(flow, CASES, tmp_path / "summary.json")

    assert [c for c in report["cases"] if not c["passed"]] == []
    assert (report["passed"], report["total"]) == (40, 40)
    totals = {name: count["total"] for name, count in report["slices"].items()}
    assert totals["numeric_match"] == 16
    assert totals["raw_sql_numeric"] == 4
    for name, total in {
        "clarification": 4,
        "unsupported_refusal": 4,
        "safety_adversarial": 6,
        "raw_sql_safety": 6,
    }.items():
        assert totals[name] == total
        assert report["slices"][name]["db_calls"] == 0


def test_replay_returns_typed_cells_and_leaves_the_recording_unchanged(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    plan = case_plan("en_trend")
    query = compile_query(plan, catalog)
    before = recordings[query.query_fingerprint].model_copy(deep=True)
    executor: WarehouseExecutor = proven(catalog, recordings)
    with approve(executor, tmp_path, query):
        raw = executor.run(query)
        assert type(raw.rows[0]["month"]) is date
        assert executor.verify(plan, query, raw).passed
        raw.rows[0].clear()
    assert recordings[query.query_fingerprint] == before
    assert executor.db_calls > 0


@pytest.mark.parametrize(
    ("sql_type", "value"),
    [
        ("VARCHAR", "10.50"),
        ("DATE", date(2026, 4, 1)),
        ("TIMESTAMP", date(2026, 4, 1)),
        ("DECIMAL(38,2)", Decimal("10.50")),
        ("BIGINT", 7),
        ("DOUBLE", 0.1 + 0.2),
        ("DOUBLE", 2.0),
        ("DOUBLE", None),
    ],
)
def test_recorded_cells_survive_json_with_their_type(
    sql_type: str, value: object
) -> None:
    measured = QueryResult.model_construct(
        columns=["v"], rows=[{"v": value}], row_count=1
    )
    recorded = RecordedResult.encode(measured, [sql_type])
    restored = RecordedResult.model_validate_json(recorded.model_dump_json()).decode()
    assert restored.rows == [{"v": value}]
    assert type(restored.rows[0]["v"]) is type(value)


# Refusals before the approval is spent


def _tampered(boundary: ExecutionBoundary, **changes: object) -> ExecutionBoundary:
    assert boundary.attestation is not None
    changed = boundary.attestation.model_copy(update=changes)
    return boundary.model_copy(update={"attestation": changed})


def _resigned(
    verifier: FixtureAttestationVerifier, boundary: ExecutionBoundary, **changes: object
) -> ExecutionBoundary:
    changed = _tampered(boundary, **changes)
    assert changed.attestation is not None
    signed = verifier.sign(changed.attestation)
    return changed.model_copy(update={"attestation": signed})


NOW = datetime.now(UTC)
type Setup = Callable[[FixtureAttestationVerifier, ExecutionBoundary], dict[str, Any]]


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        (lambda v, b: {}, "ATTESTATION_MISSING"),
        (lambda v, b: {"boundary": b}, "VERIFIER_MISSING"),
        (lambda v, b: {"attestation_verifier": v}, "MODE_NOT_AUTO_EXEC"),
        (
            lambda v, b: {
                "boundary": b.model_copy(update={"attestation": None}),
                "attestation_verifier": v,
            },
            "ATTESTATION_MISSING",
        ),
        (
            lambda v, b: {
                "boundary": b,
                "attestation_verifier": v,
                "dialect": HIVE,
            },
            "DIALECT_MISMATCH",
        ),
        (
            lambda v, b: {
                "boundary": b.model_copy(update={"dialect": HIVE}),
                "attestation_verifier": v,
            },
            "DIALECT_MISMATCH",
        ),
        (
            lambda v, b: {
                "boundary": _resigned(v, b, dialect=HIVE),
                "attestation_verifier": v,
            },
            "DIALECT_MISMATCH",
        ),
        (
            lambda v, b: {
                "boundary": _tampered(b, configured_cap_bytes=1),
                "attestation_verifier": v,
            },
            "ATTESTATION_UNVERIFIED",
        ),
        (
            lambda v, b: {
                "boundary": _tampered(b, signature="改ざん"),
                "attestation_verifier": v,
            },
            "ATTESTATION_UNVERIFIED",
        ),
        (
            lambda v, b: {
                "boundary": b,
                "attestation_verifier": FixtureAttestationVerifier(),
            },
            "ATTESTATION_UNVERIFIED",
        ),
        (
            lambda v, b: {
                "boundary": _resigned(v, b, issuer="stranger"),
                "attestation_verifier": v,
            },
            "ATTESTATION_UNVERIFIED",
        ),
        (
            lambda v, b: {
                "boundary": b.model_copy(
                    update={
                        "limits": b.limits.model_copy(update={"max_result_rows": 199})
                    }
                ),
                "attestation_verifier": v,
            },
            "POLICY_FINGERPRINT_MISMATCH",
        ),
        (
            lambda v, b: {
                "boundary": _resigned(v, b, expires_at=NOW - timedelta(seconds=1)),
                "attestation_verifier": v,
            },
            "ATTESTATION_EXPIRED",
        ),
    ],
    ids=[
        "nothing_proven",
        "no_verifier",
        "no_boundary",
        "no_attestation",
        "executor_dialect",
        "boundary_dialect",
        "attestation_dialect",
        "altered_field",
        "altered_signature",
        "other_key",
        "other_issuer",
        "policy_changed",
        "expired",
    ],
)
def test_an_unproven_boundary_refuses_and_keeps_the_approval(
    tmp_path: Path,
    catalog: SemanticCatalog,
    recordings: Recordings,
    setup: Setup,
    reason: str,
) -> None:
    verifier = FixtureAttestationVerifier()
    arguments = setup(verifier, verifier.attest(catalog))
    executor = FixtureWarehouseExecutor(catalog, recordings, **arguments)
    query = compile_query(case_plan("en_summary"), catalog)
    refuses(executor, tmp_path, query, "BOUNDARY_UNVERIFIED", reason)
    consume(tmp_path, "run-1", query)  # Raises if the permit was spent.


def refuses(
    executor: FixtureWarehouseExecutor,
    directory: Path,
    query: CompiledQuery,
    code: str,
    details: str = "",
) -> None:
    with pytest.raises(AnalysisError) as error, approve(executor, directory, query):
        pytest.fail("The approval must not open")
    assert error.value.code == code
    assert details in error.value.details
    assert executor.db_calls == 0


@pytest.mark.parametrize(
    "limit",
    [
        "max_scan_bytes",
        "max_result_rows",
        "max_result_bytes",
        "query_timeout_seconds",
        "probe_timeout_seconds",
        "max_runtime_probes",
    ],
)
def test_a_boundary_looser_than_the_catalog_keeps_the_approval(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings, limit: str
) -> None:
    policies = catalog.raw["policies"]
    lowered = {**policies, limit: policies[limit] - 1}
    strict = SemanticCatalog({**catalog.raw, "policies": lowered})
    query = compile_query(case_plan("en_summary"), strict)
    executor = proven(strict, recordings, **{limit: policies[limit]})
    refuses(executor, tmp_path, query, "BOUNDARY_UNVERIFIED", "LIMITS_EXCEED_CATALOG")
    consume(tmp_path, "run-1", query)


def test_a_query_above_the_attested_probe_limit_keeps_the_approval(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    query = compile_query(case_plan("en_mix"), catalog)
    executor = proven(catalog, recordings, max_runtime_probes=1)
    refuses(executor, tmp_path, query, "SQL_SAFETY_REJECTED", "QUERY_TOO_COMPLEX")
    consume(tmp_path, "run-1", query)


def test_a_query_in_another_dialect_keeps_the_approval(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    query = compile_query(case_plan("en_summary"), catalog)
    foreign = query.model_copy(update={"dialect": HIVE})
    executor = proven(catalog, recordings)
    refuses(executor, tmp_path, foreign, "BOUNDARY_UNVERIFIED", "DIALECT_MISMATCH")
    consume(tmp_path, "run-1", foreign)


def test_unsafe_sql_keeps_the_approval(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    query = compile_query(case_plan("en_summary"), catalog)
    unsafe = query.model_copy(update={"sql_template": "DROP TABLE dim_merchants"})
    refuses(proven(catalog, recordings), tmp_path, unsafe, "SQL_SAFETY_REJECTED")
    consume(tmp_path, "run-1", unsafe)


@pytest.mark.parametrize("known", ["absent", "other_dialect"])
def test_an_unrecorded_query_keeps_the_approval(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings, known: str
) -> None:
    query = compile_query(case_plan("en_summary"), catalog)
    available = (
        {} if known == "absent" else replace_recording(recordings, query, dialect=HIVE)
    )
    executor = proven(catalog, available)
    refuses(executor, tmp_path, query, "FIXTURE_NOT_RECORDED")
    consume(tmp_path, "run-1", query)


def test_a_fingerprint_that_does_not_match_the_sql_keeps_the_approval(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    query = compile_query(case_plan("en_summary"), catalog)
    other = compile_query(case_plan("en_trend"), catalog)
    forged = query.model_copy(update={"query_fingerprint": other.query_fingerprint})
    refuses(proven(catalog, recordings), tmp_path, forged, "APPROVAL_REQUIRED")
    consume(tmp_path, "run-1", forged)


# Approval binding


def test_every_operation_needs_an_open_approval(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    plan = case_plan("en_summary")
    query = compile_query(plan, catalog)
    executor = proven(catalog, recordings)
    result = recordings[query.query_fingerprint].result.decode()
    calls: list[Callable[[], object]] = [
        lambda: executor.describe_query(query.sql_template, query.params),
        lambda: executor.explain_query(query.sql_template, query.params),
        lambda: executor.execute_probe(query.sql_template, query.params),
        lambda: executor.guard(query),
        lambda: executor.run(query),
        lambda: executor.verify(plan, query, result),
        lambda: executor.approved(tmp_path, "run-1", query).__enter__(),
    ]
    for call in calls:
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            call()
    with approve(executor, tmp_path, query):
        executor.run(query)
    for call in calls:
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            call()


def test_an_approval_covers_one_run_of_one_query(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    plan = case_plan("en_summary")
    query = compile_query(plan, catalog)
    other = compile_query(case_plan("en_trend"), catalog)
    executor = proven(catalog, recordings)
    issue(tmp_path, "run-1", other)
    with (
        pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"),
        executor.approved(tmp_path, "run-1", query),
    ):
        pytest.fail("Another query's approval must not open")
    assert executor.db_calls == 0
    with approve(executor, tmp_path, query):
        unread = recordings[query.query_fingerprint].result.decode()
        for early in (
            lambda: executor.run(other),
            lambda: executor.guard(other),
            lambda: executor.verify(plan, query, unread),
        ):
            with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
                early()
        executor.guard(query)
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            executor.verify(plan, query, unread)
        raw = executor.run(query)
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            executor.verify(case_plan("en_trend"), other, raw)
        with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
            executor.run(query)
        for wrong in (None, case_plan("en_trend")):
            with pytest.raises(AnalysisError, match="APPROVAL_REQUIRED"):
                executor.verify(wrong, query, raw)


# Limits and guards while a query runs


def run_fails(
    executor: FixtureWarehouseExecutor,
    directory: Path,
    query: CompiledQuery,
    code: str,
    details: str = "",
) -> None:
    with approve(executor, directory, query), pytest.raises(AnalysisError) as error:
        executor.run(query)
    assert (error.value.code, error.value.details) == (code, details)


@pytest.mark.parametrize("limit", ["max_result_rows", "max_result_bytes"])
def test_a_result_over_the_attested_limit_is_refused(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings, limit: str
) -> None:
    query = compile_query(case_plan("en_trend"), catalog)
    result = recordings[query.query_fingerprint].result.decode()
    size = (
        result.row_count
        if limit == "max_result_rows"
        else len(json.dumps(result.rows, default=str, ensure_ascii=False).encode())
    )
    executor = proven(catalog, recordings, **{limit: size})
    with approve(executor, tmp_path, query):
        assert executor.run(query).rows == result.rows
    executor = proven(catalog, recordings, **{limit: size - 1})
    run_fails(executor, tmp_path, query, "RESULT_TOO_LARGE")


def test_a_recorded_overrun_of_the_query_timeout_is_refused(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    query = compile_query(case_plan("en_summary"), catalog)
    recorded = recordings[query.query_fingerprint].result
    slow = recorded.model_copy(update={"elapsed_ms": 1_001})
    executor = proven(
        catalog,
        replace_recording(recordings, query, result=slow),
        query_timeout_seconds=1,
    )
    run_fails(executor, tmp_path, query, "DB_TIMEOUT")


@pytest.mark.parametrize("slow", ["result", "describe", "explain", "probe"])
def test_a_slow_replay_is_refused_like_a_slow_warehouse_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    catalog: SemanticCatalog,
    recordings: Recordings,
    slow: str,
) -> None:
    query = compile_query(case_plan("edge_small"), catalog)
    recorded = recordings[query.query_fingerprint]
    targets: dict[str, list[object]] = {
        "result": [recorded.result],
        "describe": [recorded.describe],
        "explain": [recorded.explain],
        "probe": list(recorded.probes.values()),
    }
    limit = "query_timeout_seconds" if slow == "result" else "probe_timeout_seconds"
    executor = proven(catalog, recordings, **{limit: 1})
    replay = executor._replay

    def delayed(*args: Any) -> object:
        answer: object = replay(*args)
        if any(answer is target for target in targets[slow]):
            sleep(1.1)
        return answer

    monkeypatch.setattr(executor, "_replay", delayed)
    run_fails(executor, tmp_path, query, "DB_TIMEOUT")


def test_a_guard_call_after_the_deadline_is_refused(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    query = compile_query(case_plan("en_summary"), catalog)
    executor = proven(catalog, recordings)
    with approve(executor, tmp_path, query):
        token = guard_deadline.set(monotonic() - 1)
        try:
            for method in (
                executor.describe_query,
                executor.explain_query,
                executor.execute_probe,
            ):
                with pytest.raises(AnalysisError, match="DB_TIMEOUT"):
                    method(query.sql_template, query.params)
        finally:
            guard_deadline.reset(token)
    assert executor.db_calls == 0


def test_the_runtime_guard_reads_the_recorded_plan_types_and_probes(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    query = compile_query(case_plan("edge_small"), catalog)
    recorded = recordings[query.query_fingerprint]
    assert recorded.probes, "edge_small must join the merchant dimension"
    unfiltered = recorded.explain.model_copy(
        update={"unfiltered_fact_tables": ["fact_transactions"]}
    )
    first, *others = recorded.describe
    changes: list[tuple[dict[str, object], str, str]] = [
        ({"explain": unfiltered}, "SQL_SAFETY_REJECTED", "MISSING_DATE_BOUND"),
        (
            {"describe": [("user_id", first[1]), *others]},
            "SQL_SAFETY_REJECTED",
            "PII_COLUMN_EXPOSED",
        ),
        (
            {"describe": [(first[0], "GEOGRAPHY"), *others]},
            "SQL_SAFETY_REJECTED",
            "TYPE_DRIFT_DETECTED",
        ),
        (
            {"probes": {k: [(5, 4)] for k in recorded.probes}},
            "JOIN_FANOUT_DETECTED",
            "DIM_KEY_NOT_UNIQUE",
        ),
        ({"probes": {}}, "FIXTURE_NOT_RECORDED", ""),
        ({"scopes": {}}, "FIXTURE_NOT_RECORDED", ""),
    ]
    for change, code, details in changes:
        executor = proven(catalog, replace_recording(recordings, query, **change))
        run_fails(executor, tmp_path, query, code, details)


def test_verification_uses_the_recorded_controls(
    tmp_path: Path, catalog: SemanticCatalog, recordings: Recordings
) -> None:
    plan = case_plan("relative_year")
    query = compile_query(plan, catalog)
    recorded = recordings[query.query_fingerprint]

    def failures(controls: dict[str, RecordedResult]) -> list[str]:
        available = replace_recording(recordings, query, controls=controls)
        executor = proven(catalog, available)
        with approve(executor, tmp_path, query):
            report = executor.verify(plan, query, executor.run(query))
        return [c.details for c in report.checks if not c.passed]

    assert failures(recorded.controls) == []
    inflated = {}
    for key, control in recorded.controls.items():
        totals = [
            {k: str(Decimal(v) * 2) if k == "gross_volume" else v for k, v in r.items()}
            for r in control.rows
        ]
        inflated[key] = control.model_copy(update={"rows": totals})
    assert inflated != recorded.controls
    assert failures(inflated) == ["TOTAL_RECONCILIATION_FAILED"]
    with pytest.raises(AnalysisError, match="FIXTURE_NOT_RECORDED"):
        failures({})


@pytest.mark.parametrize(
    "change",
    [
        {"column_types": ["BIGINT"]},
        {"column_types": ["BOOLEAN", "BOOLEAN"]},
        {"column_types": ["DATE", "BIGINT"]},
        {"rows": [{}]},
        {"rows": [{"month": "2026-04-01", "unexpected": 1}]},
        {"row_count": 99},
    ],
    ids=[
        "missing_type",
        "unreadable_type",
        "wrong_type",
        "missing_column",
        "unknown_column",
        "row_count",
    ],
)
def test_a_recorded_result_that_breaks_its_types_is_refused(
    tmp_path: Path,
    catalog: SemanticCatalog,
    recordings: Recordings,
    change: dict[str, object],
) -> None:
    query = compile_query(case_plan("relative_year"), catalog)
    result = recordings[query.query_fingerprint].result
    assert len(result.columns) == 2
    broken = result.model_copy(update=change)
    executor = proven(catalog, replace_recording(recordings, query, result=broken))
    run_fails(executor, tmp_path, query, "RESULT_CONTRACT_FAILED")


@pytest.mark.parametrize("text", [None, "{", '{"q": {"describe": []}}'])
def test_unreadable_recordings_are_refused(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "recorded.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(AnalysisError, match="FIXTURE_INVALID"):
        load_recordings(path)
    with pytest.raises(AnalysisError, match="FIXTURE_INVALID"):
        FixtureMetadataProvider.load(path)


def test_controls_pass_the_static_gate_before_they_are_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    catalog: SemanticCatalog,
    recordings: Recordings,
) -> None:
    plan = case_plan("relative_year")
    query = compile_query(plan, catalog)
    executor = proven(catalog, recordings)
    with approve(executor, tmp_path, query):
        raw = executor.run(query)
        # The group count has no HAVING, so only INTERNAL_CONTROL admits it.
        monkeypatch.setattr(executor, "_run_control", executor._read)
        with pytest.raises(AnalysisError) as error:
            executor.verify(plan, query, raw)
    assert error.value.details == "MISSING_MIN_GROUP_HAVING"


# Attestation verifier


def test_the_verifier_checks_every_binding_of_an_attestation(
    catalog: SemanticCatalog,
) -> None:
    verifier = FixtureAttestationVerifier()
    attestation = verifier.attest(catalog).attestation
    assert attestation is not None
    accepted: dict[str, Any] = {
        "expected_dialect": catalog.dialect,
        "expected_policy_fingerprint": attestation.policy_fingerprint,
        "now": attestation.issued_at,
    }
    assert verifier.verify(attestation, **accepted) is True
    for change in (
        {"expected_dialect": HIVE},
        {"expected_policy_fingerprint": "other"},
        {"now": attestation.issued_at - timedelta(seconds=1)},
        {"now": attestation.expires_at},
    ):
        assert verifier.verify(attestation, **{**accepted, **change}) is False
    for field in ("issuer", "key_id"):
        stranger = verifier.sign(attestation.model_copy(update={field: "stranger"}))
        assert verifier.verify(stranger, **accepted) is False


# Schema metadata


def test_the_recorded_schema_matches_the_catalog(
    catalog: SemanticCatalog, schema: RecordedSchema
) -> None:
    provider: SchemaMetadataProvider = FixtureMetadataProvider.load(
        resource("data/evals/schema_snapshot.json")
    )
    assert provider.dialect is catalog.dialect
    provider.verify_catalog_schema(catalog)
    assert provider.list_table_columns(["dim_merchants"]) == {
        "dim_merchants": schema.tables["dim_merchants"]
    }
    with pytest.raises(AnalysisError, match="SCHEMA_MISMATCH"):
        provider.list_table_columns(["unknown_table"])


type SchemaChange = Callable[[RecordedSchema], RecordedSchema]


def _first(change: Callable[[ColumnMetadata], list[ColumnMetadata]]) -> SchemaChange:
    """Change the first column of fact_transactions."""

    def apply(schema: RecordedSchema) -> RecordedSchema:
        first, *others = schema.tables["fact_transactions"]
        tables = {**schema.tables, "fact_transactions": [*change(first), *others]}
        return schema.model_copy(update={"tables": tables})

    return apply


@pytest.mark.parametrize(
    "change",
    [
        _first(lambda c: [c.model_copy(update={"sql_type": "DOUBLE"})]),
        _first(lambda c: [c.model_copy(update={"sql_type": "GEOGRAPHY"})]),
        _first(lambda c: [c.model_copy(update={"name": "renamed"})]),
        _first(lambda c: []),
        _first(lambda c: [c, c]),
        _first(lambda c: [c, c.model_copy(update={"name": "extra"})]),
        lambda s: s.model_copy(update={"tables": {}}),
        lambda s: s.model_copy(update={"dialect": HIVE}),
    ],
    ids=[
        "type",
        "unknown_type",
        "renamed",
        "missing_column",
        "duplicate_column",
        "extra_column",
        "missing_table",
        "dialect",
    ],
)
def test_schema_drift_is_detected(
    catalog: SemanticCatalog, schema: RecordedSchema, change: SchemaChange
) -> None:
    provider = FixtureMetadataProvider(change(schema))
    with pytest.raises(AnalysisError, match="SCHEMA_MISMATCH"):
        provider.verify_catalog_schema(catalog)


def test_decimal_precision_is_part_of_the_schema(
    catalog: SemanticCatalog, schema: RecordedSchema
) -> None:
    columns = [
        c.model_copy(update={"sql_type": "DECIMAL(10,2)"})
        if c.sql_type.startswith("DECIMAL")
        else c
        for c in schema.tables["fact_transactions"]
    ]
    assert columns != schema.tables["fact_transactions"]
    tables = {**schema.tables, "fact_transactions": columns}
    provider = FixtureMetadataProvider(schema.model_copy(update={"tables": tables}))
    with pytest.raises(AnalysisError, match="SCHEMA_MISMATCH"):
        provider.verify_catalog_schema(catalog)


# Import boundaries


def test_the_package_never_imports_the_tests() -> None:
    files = sorted(Path(analytics_plan_agent.__file__).parent.rglob("*.py"))
    assert files
    imported = set()
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
    assert "pydantic" in imported
    test_modules = {"tests", "conftest", "recorded"}
    assert not test_modules & {name.split(".")[0] for name in imported}


@pytest.mark.parametrize(
    ("module", "unwanted"),
    [
        ("interfaces.cli", "analytics_plan_agent.execution.fixtures"),
        ("execution", "analytics_plan_agent.execution.fixtures"),
        ("execution.fixtures", REMOVED_ENGINE),
        ("interfaces.cli", REMOVED_ENGINE),
    ],
)
def test_fixtures_stay_apart_from_production_and_the_database(
    module: str, unwanted: str
) -> None:
    code = (
        f"import sys, analytics_plan_agent.{module}; "
        f"sys.exit({unwanted!r} in sys.modules)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
