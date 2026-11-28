"""Issue and claim a short-lived, fingerprint-bound execution permit."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from ..domain.errors import AnalysisError
from ..domain.models import ApprovalToken, CompiledQuery


def issue(directory: Path, run_id: str, query: CompiledQuery) -> ApprovalToken:
    now = datetime.now(UTC)
    token = ApprovalToken(
        token_id=uuid4().hex,
        run_id=run_id,
        query_fingerprint=query.query_fingerprint,
        semantic_version=query.semantic_version,
        issued_at=now,
        expires_at=now + timedelta(minutes=10),
    )
    pending = directory / f"{token.token_id}.tmp"
    pending.write_text(token.model_dump_json(), encoding="utf-8")
    pending.replace(directory / "approval.json")
    return token


def consume(directory: Path, run_id: str, query: CompiledQuery) -> None:
    # A rename claims the permit atomically across processes and OSes.
    claimed = directory / f"{uuid4().hex}.claimed"
    try:
        (directory / "approval.json").rename(claimed)
    except FileNotFoundError:
        raise AnalysisError("APPROVAL_REQUIRED") from None
    try:
        token = ApprovalToken.model_validate_json(claimed.read_bytes())
        if not (
            token.run_id == run_id
            and token.semantic_version == query.semantic_version
            and token.query_fingerprint == query.query_fingerprint
            and token.issued_at <= datetime.now(UTC) < token.expires_at
        ):
            raise AnalysisError("APPROVAL_REQUIRED")
    except (ValidationError, TypeError):
        raise AnalysisError("APPROVAL_REQUIRED") from None
    finally:
        claimed.unlink(missing_ok=True)
