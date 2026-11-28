"""Typed contracts exchanged between planning, execution and presentation."""

from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PlanStatus(StrEnum):
    READY = "ready"
    NEEDS_CLARIFICATION = "needs_clarification"
    UNSUPPORTED = "unsupported"


class AnalysisIntent(StrEnum):
    SUMMARY = "summary"
    TREND = "trend"
    BREAKDOWN = "breakdown"
    PERIOD_COMPARE = "period_compare"


class MetricId(StrEnum):
    # Base metrics
    GROSS_VOLUME = "gross_volume"  # SUM(amount_usd) on approved txns
    TRANSACTIONS = "transactions"  # COUNT(DISTINCT txn_id) on approved txns
    UNIQUE_USERS = "unique_users"  # COUNT(DISTINCT user_id) on approved txns
    SESSIONS = "sessions"  # COUNT(session_id) on traffic sessions
    # Derived metrics (computed from base metrics using NULLIF(denom, 0))
    AVG_ORDER_VALUE = "avg_order_value"  # gross_volume / transactions
    SPEND_PER_USER = "spend_per_user"  # gross_volume / unique_users
    TXNS_PER_USER = "txns_per_user"  # transactions / unique_users
    CONVERSION_RATE = "conversion_rate"  # transactions / sessions


class DimensionId(StrEnum):
    MONTH = "month"
    WEEK = "week"
    CHANNEL = "channel"
    MERCHANT_CATEGORY = "merchant_category"
    MERCHANT_TIER = "merchant_tier"
    USER_TIER = "user_tier"
    PAYMENT_METHOD = "payment_method"
    REGION = "region"


class DateRange(StrictModel):
    start: date  # Inclusive
    end_exclusive: date  # Exclusive: [start, end_exclusive)


class PlanFilter(StrictModel):
    dimension: DimensionId
    operator: Literal["eq", "in", "not_in"]
    values: list[str] = Field(min_length=1, max_length=20)


class SortSpec(StrictModel):
    metric: MetricId
    direction: Literal["asc", "desc"]


class AnalysisPlan(StrictModel):
    schema_version: Literal["1.0"]
    status: PlanStatus
    intent: AnalysisIntent | None
    metrics: list[MetricId]
    dimensions: list[DimensionId]
    primary_period: DateRange | None
    comparison_period: DateRange | None
    filters: list[PlanFilter]
    sort: SortSpec | None
    top_n: int | None = Field(strict=True)
    clarification_question: str | None
    clarification_options: list[str]
    unsupported_reason: str | None
    interpretation_note: str


class AnalysisRequest(StrictModel):
    question: str
    locale: Literal["en", "ja"] = "en"
    as_of_date: date
    planner_mode: Literal["offline", "rule", "recorded"] = "offline"


class SqlParameter(StrictModel):
    kind: Literal["date", "string", "integer", "decimal", "boolean"]
    value: date | str | int | Decimal | bool
    source: Literal["period", "filter", "limit", "policy"]

    @model_validator(mode="after")
    def match_kind(self) -> "SqlParameter":
        expected = {
            "date": date,
            "string": str,
            "integer": int,
            "decimal": Decimal,
            "boolean": bool,
        }
        if type(self.value) is not expected[self.kind]:
            raise ValueError("Parameter kind and value must agree")
        return self

    @model_validator(mode="before")
    @classmethod
    def restore_serialized_value(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(data.get("value"), str):
            if data.get("kind") == "date":
                return {**data, "value": date.fromisoformat(data["value"])}
            if data.get("kind") == "decimal":
                try:
                    value = Decimal(data["value"])
                except InvalidOperation:
                    raise ValueError("Invalid decimal parameter") from None
                return {**data, "value": value}
        return data


class CompiledQuery(StrictModel):
    dialect: Literal["duckdb"] = "duckdb"
    sql_template: str
    params: list[SqlParameter]
    referenced_tables: list[str]
    output_columns: list[str]
    estimated_max_rows: int
    semantic_version: str
    query_fingerprint: str


class ApprovalToken(StrictModel):
    token_id: str
    run_id: str
    query_fingerprint: str
    semantic_version: str
    issued_at: datetime
    expires_at: datetime


class QueryWarning(StrictModel):
    code: str
    message: str


class VerificationCheck(StrictModel):
    name: str
    passed: bool
    details: str


class VerificationReport(StrictModel):
    passed: bool
    checks: list[VerificationCheck]
    warnings: list[QueryWarning] = Field(default_factory=list)
    fanout_ratio: float | None = None
    total_coverage_ratio: float | None = None


type Cell = date | Decimal | int | float | str | None


class QueryResult(StrictModel):
    columns: list[str]
    rows: list[dict[str, Cell]]
    row_count: int
    elapsed_ms: int = 0
    warnings: list[QueryWarning] = Field(default_factory=list)


class ComparisonRow(StrictModel):
    dimension_values: dict[str, str | date | None]
    metric: MetricId
    current_value: Decimal | None
    reference_value: Decimal | None
    absolute_change: Decimal | None
    growth_rate: Decimal | None


class ChartSpec(StrictModel):
    chart_type: str
    reason: str
    vega_lite_spec: dict[str, object] | None = None


class AnalysisArtifact(StrictModel):
    run_id: str
    status: str
    error_code: str | None = None
    request: AnalysisRequest
    plan: AnalysisPlan | None = None
    query: CompiledQuery | None = None
    result: QueryResult | None = None
    verification: VerificationReport | None = None
    comparisons: list[ComparisonRow] = Field(default_factory=list)
    chart_spec: ChartSpec | None = None
    deterministic_summary: str = ""
    narrative: str | None = None
    warnings: list[QueryWarning] = Field(default_factory=list)
    db_calls: int = 0
    planner_id: str = ""
    elapsed_ms: int = 0
