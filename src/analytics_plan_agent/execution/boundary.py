"""Decide whether a warehouse query may run; any missing proof means plan only."""

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from pydantic import Field

from ..domain.parameters import StrictModel
from ..sql.dialects import SqlDialect


class ExecutionMode(StrEnum):
    AUTO_EXEC_ENABLED = "auto_exec_enabled"
    PLAN_ONLY = "plan_only"


class ExecutionLimits(StrictModel):
    read_only: bool = True
    max_scan_bytes: int = Field(gt=0)
    max_result_rows: int = Field(gt=0, le=200)
    max_result_bytes: int = Field(gt=0, le=204_800)
    query_timeout_seconds: int = Field(gt=0, le=120)
    probe_timeout_seconds: int = Field(gt=0, le=30)
    max_runtime_probes: int = Field(gt=0, le=16)

    def exceeds(self, other: "ExecutionLimits") -> bool:
        """Whether any numeric limit here is looser than the same one in ``other``."""
        bounds = other.model_dump(exclude={"read_only"})
        return any(getattr(self, name) > bound for name, bound in bounds.items())

    def policy_fingerprint(self, dialect: SqlDialect, catalog_fingerprint: str) -> str:
        payload = {
            "dialect": dialect,
            "limits": self.model_dump(mode="json"),
            "catalog_fingerprint": catalog_fingerprint,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class BoundaryAttestation(StrictModel):
    """A signed statement about the warehouse connection, issued outside the agent."""

    attestation_id: str
    dialect: SqlDialect
    issuer: str
    key_id: str
    signature: str
    read_only_enforced: bool
    principal_scoped: bool
    configured_cap_bytes: int = Field(gt=0)
    overshoot_bound_bytes: int = Field(ge=0)
    guaranteed_worst_case_bytes: int = Field(gt=0)
    policy_fingerprint: str
    issued_at: datetime
    expires_at: datetime


class AttestationVerifier(Protocol):
    def verify(
        self,
        attestation: BoundaryAttestation,
        *,
        expected_dialect: SqlDialect,
        expected_policy_fingerprint: str,
        now: datetime,
    ) -> bool: ...


class ExecutionBoundary(StrictModel):
    dialect: SqlDialect
    mode: ExecutionMode = ExecutionMode.PLAN_ONLY
    limits: ExecutionLimits
    attestation: BoundaryAttestation | None = None
    # Informational record; the checks below never read it and always start afresh.
    unverified_reasons: list[str] = Field(default_factory=list)

    def verify_or_reasons(
        self,
        *,
        catalog_dialect: SqlDialect,
        executor_dialect: SqlDialect,
        current_policy_fingerprint: str,
        verifier: AttestationVerifier | None,
        query_dialect: SqlDialect | None = None,
        now: datetime | None = None,
    ) -> list[str]:
        """Return every unmet condition; an empty list allows automatic execution."""
        now = now or datetime.now(UTC)
        attestation = self.attestation
        dialects = {self.dialect, catalog_dialect, executor_dialect}
        if query_dialect is not None:
            dialects.add(query_dialect)
        if attestation is not None:
            dialects.add(attestation.dialect)

        reasons = []
        if self.mode is not ExecutionMode.AUTO_EXEC_ENABLED:
            reasons.append("MODE_NOT_AUTO_EXEC")
        if self.limits.read_only is not True:
            reasons.append("LIMITS_NOT_READ_ONLY")
        if len(dialects) != 1:
            reasons.append("DIALECT_MISMATCH")
        if attestation is None:
            reasons.append("ATTESTATION_MISSING")
        else:
            reasons += _access_reasons(attestation)
            reasons += _validity_reasons(attestation, now)
            reasons += _scan_reasons(attestation, self.limits)
            if attestation.policy_fingerprint != current_policy_fingerprint:
                reasons.append("POLICY_FINGERPRINT_MISMATCH")
        if verifier is None:
            reasons.append("VERIFIER_MISSING")
        elif attestation is not None:
            reasons += _authenticity_reasons(
                attestation, verifier, self.dialect, current_policy_fingerprint, now
            )
        return reasons

    def can_auto_execute(
        self,
        *,
        catalog_dialect: SqlDialect,
        executor_dialect: SqlDialect,
        current_policy_fingerprint: str,
        verifier: AttestationVerifier | None,
        query_dialect: SqlDialect | None = None,
        now: datetime | None = None,
    ) -> bool:
        return not self.verify_or_reasons(
            catalog_dialect=catalog_dialect,
            executor_dialect=executor_dialect,
            current_policy_fingerprint=current_policy_fingerprint,
            verifier=verifier,
            query_dialect=query_dialect,
            now=now,
        )


def _access_reasons(attestation: BoundaryAttestation) -> list[str]:
    reasons = []
    if attestation.read_only_enforced is not True:
        reasons.append("READ_ONLY_NOT_ENFORCED")
    if attestation.principal_scoped is not True:
        reasons.append("PRINCIPAL_NOT_SCOPED")
    return reasons


def _validity_reasons(attestation: BoundaryAttestation, now: datetime) -> list[str]:
    times = (attestation.issued_at, now, attestation.expires_at)
    if any(value.utcoffset() is None for value in times):
        return ["TIMESTAMP_NOT_TIMEZONE_AWARE"]
    # Values sharing one tzinfo compare by wall clock, which repeats when DST ends.
    try:
        issued_at, current, expires_at = (value.astimezone(UTC) for value in times)
    except OverflowError:
        return ["TIMESTAMP_OUT_OF_RANGE"]
    if current < issued_at:
        return ["ATTESTATION_NOT_YET_VALID"]
    return ["ATTESTATION_EXPIRED"] if current >= expires_at else []


def _scan_reasons(
    attestation: BoundaryAttestation, limits: ExecutionLimits
) -> list[str]:
    worst_case = attestation.guaranteed_worst_case_bytes
    reasons = []
    if worst_case > limits.max_scan_bytes:
        reasons.append("SCAN_BOUND_EXCEEDS_LIMIT")
    if (
        attestation.configured_cap_bytes + attestation.overshoot_bound_bytes
        > worst_case
    ):
        reasons.append("SCAN_BOUND_INCONSISTENT")
    return reasons


def _authenticity_reasons(
    attestation: BoundaryAttestation,
    verifier: AttestationVerifier,
    dialect: SqlDialect,
    policy_fingerprint: str,
    now: datetime,
) -> list[str]:
    try:
        verified = verifier.verify(
            attestation,
            expected_dialect=dialect,
            expected_policy_fingerprint=policy_fingerprint,
            now=now,
        )
    # Whatever an injected verifier raises must keep the boundary shut.
    except Exception:  # noqa: BLE001
        return ["VERIFIER_ERROR"]
    return [] if verified is True else ["ATTESTATION_UNVERIFIED"]
