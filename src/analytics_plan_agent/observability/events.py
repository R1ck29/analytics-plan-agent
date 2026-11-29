"""Append a metadata-only audit record per state transition."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from ..domain.models import AnalysisArtifact


def record(directory: Path, artifact: AnalysisArtifact) -> None:
    data: dict[str, object] = {
        "run_id": artifact.run_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "planner_id": artifact.planner_id,
        "status": artifact.status,
        "semantic_version": artifact.query.semantic_version if artifact.query else None,
        "plan_hash": hashlib.sha256(
            artifact.plan.model_dump_json().encode()
        ).hexdigest()
        if artifact.plan
        else None,
        "sql_hash": artifact.query.query_fingerprint if artifact.query else None,
        "error_code": artifact.error_code,
        "db_calls": artifact.db_calls,
        "row_count": artifact.result.row_count if artifact.result else 0,
        "elapsed_ms": artifact.elapsed_ms,
        "warning_codes": [w.code for w in artifact.warnings],
    }
    if artifact.context_trace is not None:
        data["context_trace"] = artifact.context_trace.model_dump(mode="json")
    with (directory / "events.jsonl").open(
        "a", encoding="utf-8", newline="\n"
    ) as stream:
        stream.write(json.dumps(data, separators=(",", ":")) + "\n")
