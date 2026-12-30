"""The execution boundary opens only when all eight conditions hold."""

import hashlib
import hmac
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from pathlib import Path

import pytest
from pydantic import ValidationError
from recorded import REMOVED_ENGINE

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import CompiledQuery, QueryResult
from analytics_plan_agent.execution import (
    AttestationVerifier,
    BoundaryAttestation,
    ExecutionBoundary,
    ExecutionLimits,
    ExecutionMode,
    PlanOnlyExecutor,
    SchemaMetadataProvider,
    WarehouseExecutor,
)
from analytics_plan_agent.execution.approval import consume, issue
from analytics_plan_agent.execution.metadata import ColumnMetadata
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.dialects import SqlDialect

TRINO, HIVE = SqlDialect.TRINO, SqlDialect.HIVE
NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)
LIMITS = ExecutionLimits(
    max_scan_bytes=1_000,
    max_result_rows=200,
    max_result_bytes=204_800,
    query_timeout_seconds=60,
    probe_timeout_seconds=10,
    max_runtime_probes=16,
)
POLICY = LIMITS.policy_fingerprint(TRINO, "catalog-1")
KEYS = {("unit-issuer", "key-1"): b"unit-test-only"}


def sign(attestation: BoundaryAttestation, key: bytes) -> str:
    fields = attestation.model_dump(mode="json", exclude={"signature"})
    payload = json.dumps(fields, sort_keys=True).encode()
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


class HmacVerifier:
    """Checks the signature only, so other conditions are tested on their own."""

    def verify(
        self,
        attestation: BoundaryAttestation,
        *,
        expected_dialect: SqlDialect,
        expected_policy_fingerprint: str,
        now: datetime,
    ) -> bool:
        key = KEYS.get((attestation.issuer, attestation.key_id))
        return key is not None and hmac.compare_digest(
            sign(attestation, key), attestation.signature
        )


class StubVerifier:
    def __init__(self, answer: Callable[..., object]) -> None:
        self.answer = answer

    def verify(self, attestation: BoundaryAttestation, **expected: object) -> bool:
        return self.answer(attestation, **expected)  # type: ignore[return-value]


def _raise(*_: object, **__: object) -> bool:
    raise RuntimeError("key store detail that must not leak")


def attest(**changes: object) -> BoundaryAttestation:
    fields: dict[str, object] = {
        "attestation_id": "att-1",
        "dialect": TRINO,
        "issuer": "unit-issuer",
        "key_id": "key-1",
        "signature": "unsigned",
        "read_only_enforced": True,
        "principal_scoped": True,
        "configured_cap_bytes": 900,
        "overshoot_bound_bytes": 100,
        "guaranteed_worst_case_bytes": 1_000,
        "policy_fingerprint": POLICY,
        "issued_at": NOW - timedelta(minutes=5),
        "expires_at": NOW + timedelta(minutes=5),
    }
    unsigned = BoundaryAttestation.model_validate(fields | changes)
    signature = sign(unsigned, KEYS["unit-issuer", "key-1"])
    return unsigned.model_copy(update={"signature": signature})


def boundary(**changes: object) -> ExecutionBoundary:
    fields: dict[str, object] = {
        "dialect": TRINO,
        "mode": ExecutionMode.AUTO_EXEC_ENABLED,
        "limits": LIMITS,
        "attestation": attest(),
    }
    return ExecutionBoundary.model_validate(fields | changes)


def reasons(target: ExecutionBoundary, **changes: object) -> list[str]:
    arguments: dict = {
        "catalog_dialect": TRINO,
        "executor_dialect": TRINO,
        "query_dialect": TRINO,
        "current_policy_fingerprint": POLICY,
        "verifier": HmacVerifier(),
        "now": NOW,
    } | changes
    found = target.verify_or_reasons(**arguments)
    assert target.can_auto_execute(**arguments) is (not found)
    return found


@pytest.mark.parametrize("dialect", list(SqlDialect))
@pytest.mark.parametrize("with_query", [True, False], ids=["execute", "plan"])
def test_boundary_opens_when_all_conditions_hold(
    dialect: SqlDialect, with_query: bool
) -> None:
    policy = LIMITS.policy_fingerprint(dialect, "catalog-1")
    target = boundary(
        dialect=dialect,
        attestation=attest(dialect=dialect, policy_fingerprint=policy),
    )
    assert (
        reasons(
            target,
            catalog_dialect=dialect,
            executor_dialect=dialect,
            query_dialect=dialect if with_query else None,
            current_policy_fingerprint=policy,
        )
        == []
    )


@pytest.mark.parametrize(
    ("target", "overrides", "reason"),
    [
        # 1. automatic execution is enabled
        (boundary(mode=ExecutionMode.PLAN_ONLY), {}, "MODE_NOT_AUTO_EXEC"),
        # 2. the limits are read-only
        (
            boundary(limits=LIMITS.model_copy(update={"read_only": False})),
            {},
            "LIMITS_NOT_READ_ONLY",
        ),
        # 3. all five dialects agree
        (boundary(), {"query_dialect": HIVE}, "DIALECT_MISMATCH"),
        (boundary(), {"query_dialect": REMOVED_ENGINE}, "DIALECT_MISMATCH"),
        (boundary(), {"catalog_dialect": HIVE}, "DIALECT_MISMATCH"),
        (boundary(), {"executor_dialect": HIVE}, "DIALECT_MISMATCH"),
        (boundary(dialect=HIVE), {}, "DIALECT_MISMATCH"),
        (boundary(attestation=attest(dialect=HIVE)), {}, "DIALECT_MISMATCH"),
        # 4. an attestation proves read-only, scoped access
        (boundary(attestation=None), {}, "ATTESTATION_MISSING"),
        (
            boundary(attestation=attest(read_only_enforced=False)),
            {},
            "READ_ONLY_NOT_ENFORCED",
        ),
        (
            boundary(attestation=attest(principal_scoped=False)),
            {},
            "PRINCIPAL_NOT_SCOPED",
        ),
        # 5. now is inside [issued_at, expires_at)
        (boundary(), {"now": NOW - timedelta(minutes=6)}, "ATTESTATION_NOT_YET_VALID"),
        (boundary(), {"now": NOW + timedelta(minutes=5)}, "ATTESTATION_EXPIRED"),
        (
            boundary(),
            {"now": NOW.replace(tzinfo=None)},
            "TIMESTAMP_NOT_TIMEZONE_AWARE",
        ),
        (
            boundary(attestation=attest(issued_at=datetime(2026, 7, 1))),
            {},
            "TIMESTAMP_NOT_TIMEZONE_AWARE",
        ),
        (
            boundary(attestation=attest(expires_at=datetime(2026, 7, 2))),
            {},
            "TIMESTAMP_NOT_TIMEZONE_AWARE",
        ),
        # 6. the guaranteed scan stays within the limit and covers the overshoot
        (
            boundary(attestation=attest(guaranteed_worst_case_bytes=1_001)),
            {},
            "SCAN_BOUND_EXCEEDS_LIMIT",
        ),
        (
            boundary(attestation=attest(overshoot_bound_bytes=101)),
            {},
            "SCAN_BOUND_INCONSISTENT",
        ),
        # 7. the attestation was issued for the current policy
        (
            boundary(),
            {"current_policy_fingerprint": LIMITS.policy_fingerprint(TRINO, "new")},
            "POLICY_FINGERPRINT_MISMATCH",
        ),
        # 8. a trusted verifier accepts the attestation
        (boundary(), {"verifier": None}, "VERIFIER_MISSING"),
        (boundary(), {"verifier": StubVerifier(_raise)}, "VERIFIER_ERROR"),
        (boundary(), {"verifier": object()}, "VERIFIER_ERROR"),
        (
            boundary(),
            {"verifier": StubVerifier(lambda *_, **__: "yes")},
            "ATTESTATION_UNVERIFIED",
        ),
        (
            boundary(attestation=attest().model_copy(update={"signature": "0" * 64})),
            {},
            "ATTESTATION_UNVERIFIED",
        ),
        (
            boundary(attestation=attest(issuer="stranger")),
            {},
            "ATTESTATION_UNVERIFIED",
        ),
        (boundary(attestation=attest(key_id="key-2")), {}, "ATTESTATION_UNVERIFIED"),
    ],
)
def test_one_missing_condition_closes_the_boundary(
    target: ExecutionBoundary, overrides: dict, reason: str
) -> None:
    assert reasons(target, **overrides) == [reason]


def test_every_missing_condition_is_reported() -> None:
    target = ExecutionBoundary(dialect=HIVE, limits=LIMITS)
    assert target.mode is ExecutionMode.PLAN_ONLY
    assert reasons(target, verifier=None) == [
        "MODE_NOT_AUTO_EXEC",
        "DIALECT_MISMATCH",
        "ATTESTATION_MISSING",
        "VERIFIER_MISSING",
    ]


def test_verifier_receives_the_boundary_dialect_policy_and_clock() -> None:
    seen: list[object] = []

    def answer(attestation: BoundaryAttestation, **expected: object) -> bool:
        seen.append((attestation, expected))
        return True

    target = boundary()
    assert reasons(target, verifier=StubVerifier(answer)) == []
    expected = {
        "expected_dialect": TRINO,
        "expected_policy_fingerprint": POLICY,
        "now": NOW,
    }
    assert seen[0] == (target.attestation, expected)


def test_the_current_time_is_used_when_no_clock_is_given() -> None:
    old = attest(
        issued_at=datetime(2020, 1, 1, tzinfo=UTC),
        expires_at=datetime(2020, 1, 2, tzinfo=UTC),
    )
    assert reasons(boundary(attestation=old), now=None) == ["ATTESTATION_EXPIRED"]


class RepeatedHour(tzinfo):
    """UTC-4 at fold=0 and UTC-5 at fold=1, without needing the OS tz database."""

    def utcoffset(self, dt: datetime | None) -> timedelta:
        return timedelta(hours=-5 if dt is not None and dt.fold else -4)

    def dst(self, dt: datetime | None) -> None:
        return None

    def tzname(self, dt: datetime | None) -> None:
        return None


@pytest.mark.parametrize(
    ("issued", "now", "expires", "expected"),
    [
        # Clocks fall back at 02:00, so fold=1 is one hour after the same fold=0 time.
        ((0, 30, 0), (1, 15, 1), (1, 45, 0), ["ATTESTATION_EXPIRED"]),
        ((1, 15, 1), (1, 45, 0), (3, 0, 0), ["ATTESTATION_NOT_YET_VALID"]),
        ((1, 45, 0), (1, 15, 1), (1, 30, 1), []),
    ],
    ids=["expired", "not_yet_valid", "valid"],
)
def test_validity_uses_absolute_time_across_a_repeated_hour(
    issued: tuple[int, int, int],
    now: tuple[int, int, int],
    expires: tuple[int, int, int],
    expected: list[str],
) -> None:
    zone = RepeatedHour()

    def local(clock: tuple[int, int, int]) -> datetime:
        hour, minute, fold = clock
        return datetime(2026, 11, 1, hour, minute, tzinfo=zone, fold=fold)

    target = boundary(
        attestation=attest(issued_at=local(issued), expires_at=local(expires))
    )
    assert reasons(target, now=local(now)) == expected


def test_a_timestamp_without_a_utc_equivalent_closes_the_boundary() -> None:
    far = datetime.max.replace(tzinfo=timezone(timedelta(hours=-5)))
    target = boundary(attestation=attest(expires_at=far))
    assert reasons(target) == ["TIMESTAMP_OUT_OF_RANGE"]


def test_policy_fingerprint_covers_dialect_catalog_and_every_limit() -> None:
    variants = [
        LIMITS.model_copy(update={name: value - 1}).policy_fingerprint(
            TRINO, "catalog-1"
        )
        for name, value in LIMITS.model_dump(exclude={"read_only"}).items()
    ]
    variants += [
        LIMITS.model_copy(update={"read_only": False}).policy_fingerprint(
            TRINO, "catalog-1"
        ),
        LIMITS.policy_fingerprint(HIVE, "catalog-1"),
        LIMITS.policy_fingerprint(TRINO, "catalog-2"),
        POLICY,
    ]
    assert len(variants) == len(ExecutionLimits.model_fields) + 3
    assert len(set(variants)) == len(variants)
    assert POLICY == LIMITS.model_copy().policy_fingerprint(TRINO, "catalog-1")
    assert len(POLICY) == 64


@pytest.mark.parametrize(
    ("name", "ceiling"),
    [
        ("max_scan_bytes", None),
        ("max_result_rows", 200),
        ("max_result_bytes", 204_800),
        ("query_timeout_seconds", 120),
        ("probe_timeout_seconds", 30),
        ("max_runtime_probes", 16),
    ],
)
def test_limits_stay_within_their_ceilings(name: str, ceiling: int | None) -> None:
    rejected = [0, -1] if ceiling is None else [0, -1, ceiling + 1]
    for value in rejected:
        with pytest.raises(ValidationError):
            ExecutionLimits.model_validate(LIMITS.model_dump() | {name: value})
    if ceiling is not None:
        ExecutionLimits.model_validate(LIMITS.model_dump() | {name: ceiling})


@pytest.mark.parametrize(
    "change",
    [
        {"configured_cap_bytes": 0},
        {"overshoot_bound_bytes": -1},
        {"guaranteed_worst_case_bytes": 0},
        {"dialect": REMOVED_ENGINE},
        {"unexpected": 1},
    ],
)
def test_malformed_attestations_are_rejected(change: dict) -> None:
    with pytest.raises(ValidationError):
        BoundaryAttestation.model_validate(attest().model_dump() | change)


def test_boundary_survives_serialization_with_its_signature() -> None:
    target = boundary(unverified_reasons=["noted"])
    restored = ExecutionBoundary.model_validate_json(target.model_dump_json())
    assert restored == target
    assert reasons(restored) == []


def compiled_query(dialect: SqlDialect = TRINO) -> CompiledQuery:
    return CompiledQuery(
        dialect=dialect,
        sql_template="SELECT 1",
        params=[],
        referenced_tables=[],
        output_columns=["one"],
        estimated_max_rows=1,
        semantic_version="v1",
        query_fingerprint="q1",
    )


def test_plan_only_executor_never_opens(catalog: SemanticCatalog) -> None:
    executor: WarehouseExecutor = PlanOnlyExecutor(catalog, dialect=HIVE)
    verifier: AttestationVerifier | None = executor.attestation_verifier
    assert verifier is None
    assert executor.dialect is executor.boundary.dialect is HIVE
    assert executor.boundary.mode is ExecutionMode.PLAN_ONLY
    policies = catalog.raw["policies"]
    assert executor.boundary.limits.max_result_rows == policies["max_result_rows"]
    assert executor.boundary.verify_or_reasons(
        catalog_dialect=HIVE,
        executor_dialect=HIVE,
        current_policy_fingerprint=POLICY,
        verifier=verifier,
    ) == ["MODE_NOT_AUTO_EXEC", "ATTESTATION_MISSING", "VERIFIER_MISSING"]


def test_plan_only_executor_uses_the_catalog_scan_limit(
    catalog: SemanticCatalog,
) -> None:
    policies = catalog.raw["policies"] | {"max_scan_bytes": 123}
    limited = SemanticCatalog(catalog.raw | {"policies": policies})
    assert PlanOnlyExecutor(limited).boundary.limits.max_scan_bytes == 123
    assert PlanOnlyExecutor(limited).dialect is TRINO


RESULT = QueryResult(columns=[], rows=[], row_count=0)


@pytest.mark.parametrize(
    "call",
    [
        lambda e, d: e.approved(d, "run-1", compiled_query()),
        lambda e, d: e.describe_query("SELECT 1", []),
        lambda e, d: e.explain_query("SELECT 1", []),
        lambda e, d: e.execute_probe("SELECT 1", []),
        lambda e, d: e.guard(compiled_query()),
        lambda e, d: e.run(compiled_query()),
        lambda e, d: e.verify(None, compiled_query(), RESULT),
    ],
    ids=["approved", "describe", "explain", "probe", "guard", "run", "verify"],
)
def test_plan_only_executor_refuses_without_spending_the_approval(
    catalog: SemanticCatalog,
    tmp_path: Path,
    call: Callable[[WarehouseExecutor, Path], object],
) -> None:
    executor = PlanOnlyExecutor(catalog)
    issue(tmp_path, "run-1", compiled_query())
    with pytest.raises(AnalysisError) as error:
        call(executor, tmp_path)
    assert error.value.code == "BOUNDARY_UNVERIFIED"
    assert executor.db_calls == 0
    consume(tmp_path, "run-1", compiled_query())  # Raises if the permit was spent.


def test_metadata_provider_contract_needs_no_driver(catalog: SemanticCatalog) -> None:
    class FixedMetadata:
        @property
        def dialect(self) -> SqlDialect:
            return TRINO

        def list_table_columns(
            self, tables: Sequence[str]
        ) -> dict[str, list[ColumnMetadata]]:
            column = ColumnMetadata(name="id", sql_type="BIGINT", nullable=False)
            return {table: [column] for table in tables}

        def verify_catalog_schema(self, catalog: SemanticCatalog) -> None:
            if set(self.list_table_columns(["events"])) != set(catalog.raw["tables"]):
                raise AnalysisError("SCHEMA_MISMATCH")

    provider: SchemaMetadataProvider = FixedMetadata()
    assert provider.list_table_columns(["events"])["events"][0].sql_type == "BIGINT"
    with pytest.raises(AnalysisError):
        provider.verify_catalog_schema(catalog)


@pytest.mark.parametrize(
    "module",
    ["domain.models", "execution", "execution.executor", "sql.gate_models"],
)
def test_contract_modules_import_first_without_a_cycle(module: str) -> None:
    command = [sys.executable, "-c", f"import analytics_plan_agent.{module}"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
