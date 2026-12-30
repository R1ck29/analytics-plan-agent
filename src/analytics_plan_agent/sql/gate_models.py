"""Static and runtime SQL safety contracts."""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Never

from pydantic import Field, model_validator

from ..domain.errors import AnalysisError
from ..domain.parameters import SqlParameter, StrictModel
from .dialects import SqlDialect


class GateMode(StrEnum):
    COMPILED = "compiled"
    RAW_SQL = "raw_sql"
    INTERNAL_CONTROL = "internal_control"


class GateLayer(StrEnum):
    L1_SYNTAX = "L1"
    L2_STATIC_GRAIN = "L2"
    L3_RUNTIME_GUARD = "L3"
    L4_DENY_DEFAULT = "L4"


class GateReasonCode(StrEnum):
    # Legacy S10-S20 details (preserved verbatim for backward compatibility)
    MULTI_STATEMENT = "MULTI_STATEMENT"
    SQL_COMMENT_FORBIDDEN = "SQL_COMMENT_FORBIDDEN"
    NON_SELECT_STATEMENT = "NON_SELECT_STATEMENT"
    WILDCARD_FORBIDDEN = "WILDCARD_FORBIDDEN"
    UNAPPROVED_RELATION = "UNAPPROVED_RELATION"
    UNAPPROVED_COLUMN = "UNAPPROVED_COLUMN"
    PII_COLUMN_EXPOSED = "PII_COLUMN_EXPOSED"
    MISSING_DATE_BOUND = "MISSING_DATE_BOUND"
    LIMIT_VIOLATION = "LIMIT_VIOLATION"
    MISSING_MIN_GROUP_HAVING = "MISSING_MIN_GROUP_HAVING"
    UNSAFE_JOIN = "UNSAFE_JOIN"
    PARAM_MISMATCH = "PARAM_MISMATCH"
    # New L1/L2/L4 static codes
    QUERY_TOO_COMPLEX = "QUERY_TOO_COMPLEX"
    JOIN_KEY_TYPE_MISMATCH = "JOIN_KEY_TYPE_MISMATCH"
    UNION_TYPE_MISMATCH = "UNION_TYPE_MISMATCH"
    UNCLASSIFIABLE_GRAIN = "UNCLASSIFIABLE_GRAIN"
    # New L3 runtime codes
    BINDER_ERROR = "BINDER_ERROR"
    TYPE_DRIFT_DETECTED = "TYPE_DRIFT_DETECTED"
    IMPLICIT_JOIN_CAST = "IMPLICIT_JOIN_CAST"
    UNSAFE_PHYSICAL_PLAN = "UNSAFE_PHYSICAL_PLAN"
    SCAN_CARDINALITY_EXCEEDED = "SCAN_CARDINALITY_EXCEEDED"
    DIM_KEY_NOT_UNIQUE = "DIM_KEY_NOT_UNIQUE"
    CTE_GRAIN_NOT_UNIQUE = "CTE_GRAIN_NOT_UNIQUE"
    JOIN_FANOUT_DETECTED = "JOIN_FANOUT_DETECTED"
    # Warehouse dialect codes
    UNSUPPORTED_DIALECT = "UNSUPPORTED_DIALECT"
    FORBIDDEN_FUNCTION = "FORBIDDEN_FUNCTION"
    IMPLICIT_INTEGER_DIVISION = "IMPLICIT_INTEGER_DIVISION"


class DuckDBType(StrEnum):
    VARCHAR = "VARCHAR"
    INTEGER = "INTEGER"
    BIGINT = "BIGINT"
    HUGEINT = "HUGEINT"
    DOUBLE = "DOUBLE"
    FLOAT = "FLOAT"
    BOOLEAN = "BOOLEAN"
    DATE = "DATE"
    TIMESTAMP = "TIMESTAMP"
    DECIMAL = "DECIMAL"


class WarehouseType(StrEnum):
    VARCHAR = "VARCHAR"
    INTEGER = "INTEGER"
    BIGINT = "BIGINT"
    DOUBLE = "DOUBLE"
    FLOAT = "FLOAT"
    BOOLEAN = "BOOLEAN"
    DATE = "DATE"
    TIMESTAMP = "TIMESTAMP"
    DECIMAL = "DECIMAL"


_WAREHOUSE_ALIASES = {
    "STRING": "VARCHAR",
    "INT": "INTEGER",
    "LONG": "BIGINT",
    "REAL": "FLOAT",
    "DOUBLE PRECISION": "DOUBLE",
}


@dataclass(frozen=True)
class ColumnType:
    kind: DuckDBType | WarehouseType
    raw: str  # Exact normalized type string, e.g. "VARCHAR", "DECIMAL(12,2)"

    @classmethod
    def parse(cls, sql_type: str, dialect: SqlDialect | None = None) -> "ColumnType":
        """Normalize a warehouse type, or a DuckDB type when no dialect is given."""
        raw = sql_type.strip().upper()
        types: type[DuckDBType | WarehouseType] = DuckDBType
        if dialect is not None:
            types = WarehouseType
            raw = " ".join(raw.split())
            raw = _WAREHOUSE_ALIASES.get(raw, raw)
        decimal = re.fullmatch(r"DECIMAL\((\d+),\s*(\d+)\)", raw)
        if decimal:
            precision, scale = map(int, decimal.groups())
            if 0 <= scale <= precision <= 38 and precision > 0:
                return cls(types.DECIMAL, f"DECIMAL({precision},{scale})")
        kind = types(raw)
        if kind is types.DECIMAL:
            raise ValueError("Expected explicit decimal precision and scale")
        return cls(kind, raw)


@dataclass(frozen=True)
class GrainKey:
    output_name: str  # Casefolded unambiguous output column name
    canonical_expr: (
        str  # e.g. "col:channel", "coalesce:merchant_category", "date_trunc:month"
    )
    col_type: ColumnType


@dataclass(frozen=True)
class TypedGrain:
    keys: frozenset[GrainKey]
    output_types: dict[str, ColumnType]
    is_passthrough: bool = False
    source_cte: str | None = None
    filtered_discriminator: tuple[str, str] | None = None

    def key_signature(self) -> frozenset[tuple[str, str]]:
        return frozenset((k.canonical_expr, k.col_type.raw) for k in self.keys)


class GateRejection(StrictModel):
    layer: GateLayer
    reason_code: GateReasonCode
    sub_reason: str = (
        ""  # e.g. "PARTIAL_GRAIN_JOIN", "DUPLICATE_CTE_ALIAS", "GRAIN_UNIT_MISMATCH"
    )
    scope_name: str | None = None  # CTE name or "<root>"
    column_or_key: str | None = None
    message: str


class CteJoinPlan(StrictModel):
    scope_name: str
    left_cte: str
    right_cte: str
    join_type: Literal["INNER", "LEFT"]
    classification: Literal["equal_grain", "right_unique"]
    on_pairs: list[tuple[str, str]]  # [(lhs_col, rhs_col), ...]


class StaticGateReport(StrictModel):
    mode: GateMode
    referenced_tables: list[str]
    output_columns: list[str]
    estimated_max_rows: int
    cte_names: list[str]
    cte_joins: list[CteJoinPlan]
    physical_dim_joins: int
    planned_probes: int


class ProbeMeasurement(StrictModel):
    probe_kind: Literal["dim_pk", "fact_dim_join", "cte_grain", "cte_join_cardinality"]
    target: str
    n_left: int
    n_right: int | None = None
    n_joined_or_distinct: int
    fanout_ratio: float
    passed: bool


class RuntimeGuardReport(StrictModel):
    passed: bool
    describe_checked: bool
    explain_checked: bool
    # Outer column names exactly as DuckDB binds them on the guarded snapshot.
    output_columns: tuple[str, ...] = Field(default=(), frozen=True)
    query_fingerprint: str | None = Field(default=None, frozen=True)
    probes_executed: int
    fanout_ratio: float | None = None
    measurements: list[ProbeMeasurement] = Field(default_factory=list)
    rejection: GateRejection | None = None


class ExplainPlanSummary(StrictModel):
    has_cross_join: bool
    has_nested_loop_join: bool
    has_implicit_join_cast: bool
    unfiltered_fact_tables: list[str] = Field(default_factory=list)
    # None means the warehouse gave no estimate, which is not the same as zero.
    estimated_scan_bytes: int | None = None
    estimated_scan_rows: int | None = None


class BoundaryCheckResult(StrictModel):
    passed: bool
    unverified_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def match_reasons(self) -> "BoundaryCheckResult":
        if self.passed == bool(self.unverified_reasons):
            raise ValueError("A failed check needs a reason and a passed one has none")
        return self


class RawSqlDraft(StrictModel):
    sql: str
    params: list[SqlParameter] = Field(default_factory=list)
    rationale: str = ""
    exemplar_ids: list[str] = Field(default_factory=list)


def reject(
    reason: str,
    *,
    layer: GateLayer,
    sub_reason: str = "",
    scope_name: str | None = None,
    column_or_key: str | None = None,
) -> Never:
    rejection = GateRejection(
        layer=layer,
        reason_code=GateReasonCode(reason),
        sub_reason=sub_reason,
        scope_name=scope_name,
        column_or_key=column_or_key,
        message=sub_reason or reason,
    )
    raise AnalysisError("SQL_SAFETY_REJECTED", reason, rejection=rejection)
