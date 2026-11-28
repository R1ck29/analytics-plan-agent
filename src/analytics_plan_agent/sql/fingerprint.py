"""Stable identity for the SQL, typed bindings and semantic contract."""

import hashlib
import json

from analytics_plan_agent.domain.models import SqlParameter


def fingerprint(sql: str, params: list[SqlParameter], semantic_version: str) -> str:
    payload = [
        semantic_version,
        sql.replace("\r\n", "\n").replace("\r", "\n"),
        [p.model_dump(mode="json") for p in params],
    ]
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
