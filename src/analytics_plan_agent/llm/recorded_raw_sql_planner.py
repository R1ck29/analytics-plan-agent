"""Replay raw-SQL drafts by question, locale and as-of date (offline, no LLM)."""

import json
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from ..domain.errors import AnalysisError
from ..domain.models import StrictModel
from ..execution.inspector import DataInspectorProtocol
from ..sql.gate_models import RawSqlDraft
from .base import RawSqlPlannerInput, RawSqlPlannerResult, normalize


class RawSqlRecording(StrictModel):
    normalized_question: str
    locale: str
    as_of_date: date
    draft: RawSqlDraft


class RecordedRawSqlPlanner:
    planner_id = "recorded_raw_sql"

    def __init__(self, path: Path):
        self._drafts: dict[tuple[str, str, date], RawSqlDraft] = {}
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                record = RawSqlRecording.model_validate(json.loads(line))
                key = (
                    normalize(record.normalized_question),
                    record.locale,
                    record.as_of_date,
                )
                if key in self._drafts:
                    raise ValueError("Duplicate recording")
                self._drafts[key] = record.draft
        except (ValueError, ValidationError, OSError):
            raise AnalysisError("RECORDINGS_INVALID") from None

    def generate_sql(
        self,
        request: RawSqlPlannerInput,
        inspector: DataInspectorProtocol | None = None,
    ) -> RawSqlPlannerResult:
        key = (
            normalize(request.sanitized_question),
            request.locale,
            request.as_of_date,
        )
        draft = self._drafts.get(key)
        if draft is None:
            raise AnalysisError("RECORDING_NOT_FOUND")
        return RawSqlPlannerResult(
            draft=draft, planner_id=self.planner_id, prompt_version="1.0", latency_ms=0
        )
