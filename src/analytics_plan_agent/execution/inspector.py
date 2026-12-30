"""Read-only schema and aggregate inspection for raw-SQL planners.

Every data probe is an L1-checked aggregate with small-group suppression, so
no user-level or merchant-level row can be returned.
"""

from datetime import date, timedelta
from decimal import Decimal
from typing import Literal, NoReturn, Protocol

from pydantic import Field

from ..domain.errors import AnalysisError
from ..domain.models import Cell, CompiledQuery, DateRange, SqlParameter, StrictModel
from ..semantic.catalog import SemanticCatalog
from ..sql.dialects import SqlDialect
from ..sql.fingerprint import fingerprint
from ..sql.gate_models import ColumnType, GateLayer, GateMode, reject
from ..sql.safety import check_query_static
from .executor import WarehouseExecutor, unmet_boundary
from .metadata import SchemaMetadataProvider

_ALIAS = {"fact_transactions": "f", "fact_sessions": "s", "dim_merchants": "d"}
_BUCKETS = ("day", "week", "month", "quarter", "year")
_CATEGORICAL = {"VARCHAR", "BOOLEAN"}
_MAX_TOP_VALUES = 20
_MAX_SAMPLE_ROWS = 20
_DEFAULT_DAYS = 90


class ColumnSchema(StrictModel):
    name: str
    sql_type: str
    nullable: bool
    forbidden_in_output: bool


class TableSchema(StrictModel):
    table: str
    role: Literal["fact", "dimension"]
    date_column: str | None = None
    columns: list[ColumnSchema]


class SchemaSnapshot(StrictModel):
    semantic_version: str
    earliest_date: date
    latest_date: date
    min_group_users: int
    max_result_rows: int
    tables: list[TableSchema]
    allowed_joins: list[dict[str, str]]


class ValueFrequency(StrictModel):
    value: str
    row_count: int
    unique_users: int


class ColumnProfile(StrictModel):
    table: str
    column: str
    sql_type: str
    period: DateRange | None
    row_count: int
    non_null_count: int
    null_rate: Decimal
    distinct_count: int
    min_value: str | None = None
    max_value: str | None = None
    top_values: list[ValueFrequency] = Field(default_factory=list)


class AggregateSample(StrictModel):
    table: str
    dimensions: list[str]
    period: DateRange
    columns: list[str]
    rows: list[dict[str, Cell]]
    suppressed_note: str


class DataInspectorProtocol(Protocol):
    @property
    def calls_used(self) -> int: ...
    def describe_schema(self) -> SchemaSnapshot: ...
    def profile_column(
        self, table: str, column: str, period: DateRange | None = None
    ) -> ColumnProfile: ...
    def sample_aggregates(
        self,
        table: str,
        dimensions: list[str],
        period: DateRange | None = None,
        limit: int = 10,
    ) -> AggregateSample: ...


def _deny(reason: str) -> NoReturn:
    reject(reason, layer=GateLayer.L1_SYNTAX)


class WarehouseDataInspector:
    """Budgeted inspector; it probes only through a proven execution boundary."""

    def __init__(
        self,
        executor: WarehouseExecutor,
        metadata: SchemaMetadataProvider,
        catalog: SemanticCatalog,
    ) -> None:
        self.executor = executor
        self.metadata = metadata
        self.catalog = catalog
        self.db_calls = 0
        self._calls = 0
        self._policy = catalog.raw["policies"]

    @property
    def calls_used(self) -> int:
        return self._calls

    def _spend(self) -> None:
        if self._calls >= self._policy["max_inspection_calls"]:
            raise AnalysisError("INSPECTION_BUDGET_EXCEEDED")
        self._calls += 1

    def _query(
        self,
        sql: str,
        params: list[SqlParameter],
        columns: list[str],
    ) -> list[dict[str, Cell]]:
        version = self.catalog.version
        query = CompiledQuery(
            origin="compiled",
            dialect=self.catalog.dialect,
            sql_template=sql,
            params=params,
            referenced_tables=[],
            output_columns=columns,
            estimated_max_rows=0,
            semantic_version=version,
            query_fingerprint=fingerprint(sql, params, version),
        )
        # RAW_SQL vocabulary for MIN/MAX; all values are still bound parameters.
        check_query_static(query, self.catalog, mode=GateMode.RAW_SQL)
        reasons = unmet_boundary(self.executor, self.catalog, query.dialect)
        if reasons:
            raise AnalysisError("BOUNDARY_UNVERIFIED", ", ".join(reasons))
        self.db_calls += 1
        rows = self.executor.execute_probe(sql, params)
        if any(len(row) != len(columns) for row in rows):
            raise AnalysisError("DB_ERROR")
        return [dict(zip(columns, row, strict=True)) for row in rows]

    def _scalar(
        self, sql: str, params: list[SqlParameter], columns: list[str]
    ) -> dict[str, Cell]:
        rows = self._query(sql, params, columns)
        if len(rows) != 1:
            raise AnalysisError("DB_ERROR")
        return rows[0]

    def _bucket(self, unit: str, column: str) -> str:
        """Round a DATE column down with functions that the dialect really has."""
        rule = self.catalog.raw["dimensions"].get(unit)
        if rule:
            template = rule["expression_templates"][self.catalog.dialect.value]
            return template.format(date_col=column)
        if self.catalog.dialect is not SqlDialect.HIVE:
            return f"DATE_TRUNC('{unit}', {column})"
        if unit == "day":
            return column
        if unit == "year":
            return f"CAST(TRUNC({column}, 'YEAR') AS DATE)"
        _deny("FORBIDDEN_FUNCTION")

    def _column(self, table: str, column: str) -> str:
        tables = self.catalog.raw["tables"]
        if table not in tables:
            _deny("UNAPPROVED_RELATION")
        if column not in tables[table]["allowed_columns"]:
            _deny("UNAPPROVED_COLUMN")
        forbidden = {c.casefold() for c in self.catalog.raw["forbidden_output_columns"]}
        if column.casefold() in forbidden:
            _deny("PII_COLUMN_EXPOSED")
        return self.catalog.column_type(table, column).raw

    def _period(self, period: DateRange | None) -> DateRange:
        latest = date.fromisoformat(self._policy["latest_date"]) + timedelta(days=1)
        earliest = date.fromisoformat(self._policy["earliest_date"])
        if period is None:
            start = max(earliest, latest - timedelta(days=_DEFAULT_DAYS))
            return DateRange(start=start, end_exclusive=latest)
        if not (
            earliest <= period.start < period.end_exclusive <= latest
            and (period.end_exclusive - period.start).days
            <= self._policy["max_lookback_days"]
        ):
            _deny("MISSING_DATE_BOUND")
        return period

    def _scan(self, table: str, period: DateRange) -> tuple[str, list[SqlParameter]]:
        """FROM/WHERE over a fact table, or over transactions joined to merchants."""
        fact = "fact_transactions" if table == "dim_merchants" else table
        alias = _ALIAS[fact]
        date_column = self.catalog.raw["tables"][fact]["date_column"]
        sql = f"FROM {fact} AS {alias}"
        if table == "dim_merchants":
            sql += " LEFT JOIN dim_merchants AS d ON f.merchant_id = d.merchant_id"
        sql += f" WHERE {alias}.{date_column} >= ? AND {alias}.{date_column} < ?"
        params = [
            SqlParameter(kind="date", source="period", value=period.start),
            SqlParameter(kind="date", source="period", value=period.end_exclusive),
        ]
        return sql, params

    def _threshold(self) -> SqlParameter:
        return SqlParameter(
            kind="integer", source="policy", value=self._policy["min_group_users"]
        )

    def _limit(self, value: int) -> SqlParameter:
        return SqlParameter(kind="integer", source="limit", value=value)

    def _type(self, sql_type: str) -> ColumnType | None:
        try:
            return ColumnType.parse(sql_type, self.catalog.dialect)
        except ValueError:  # A type outside the warehouse contract.
            return None

    def describe_schema(self) -> SchemaSnapshot:
        self._spend()
        forbidden = set(self.catalog.raw["forbidden_output_columns"])
        tables = []
        # Metadata only: no probe runs, so this needs no execution boundary.
        if self.metadata.dialect != self.catalog.dialect:
            raise AnalysisError("SCHEMA_MISMATCH", "dialect")
        rules = self.catalog.raw["tables"]
        described = self.metadata.list_table_columns(list(rules))
        for table, rule in rules.items():
            actual = {column.name: column for column in described.get(table, [])}
            columns = []
            for name in rule["allowed_columns"]:
                expected = self.catalog.column_type(table, name)
                column = actual.get(name)
                if column is None or self._type(column.sql_type) != expected:
                    raise AnalysisError("SCHEMA_MISMATCH", f"{table}.{name}")
                columns.append(
                    ColumnSchema(
                        name=name,
                        sql_type=expected.raw,
                        nullable=column.nullable,
                        forbidden_in_output=name in forbidden,
                    )
                )
            tables.append(
                TableSchema(
                    table=table,
                    role=rule["role"],
                    date_column=rule.get("date_column"),
                    columns=columns,
                )
            )
        return SchemaSnapshot(
            semantic_version=self.catalog.version,
            earliest_date=date.fromisoformat(self._policy["earliest_date"]),
            latest_date=date.fromisoformat(self._policy["latest_date"]),
            min_group_users=self._policy["min_group_users"],
            max_result_rows=self._policy["max_result_rows"],
            tables=tables,
            allowed_joins=self.catalog.raw["allowed_joins"],
        )

    def profile_column(
        self, table: str, column: str, period: DateRange | None = None
    ) -> ColumnProfile:
        self._spend()
        typ = self._column(table, column)
        is_dim = table == "dim_merchants"
        window = None if is_dim else self._period(period)
        ref = f"{_ALIAS[table]}.{column}"
        counts = ["row_count", "non_null_count", "distinct_count"]
        select = (
            f"SELECT COUNT(1) AS row_count, COUNT({ref}) AS non_null_count, "
            f"COUNT(DISTINCT {ref}) AS distinct_count"
        )
        if window is None:
            # Merchant attributes: counts only, no single-merchant value.
            scalar = self._scalar(
                f"{select} FROM dim_merchants AS d LIMIT ?", [self._limit(1)], counts
            )
            visible = False
        else:
            source, params = self._scan(table, window)
            users = f"COUNT(DISTINCT {_ALIAS[table]}.user_id) AS unique_users"
            scalar = self._scalar(
                f"{select}, MIN({ref}) AS min_value, MAX({ref}) AS max_value, "
                f"{users} {source} LIMIT ?",
                [*params, self._limit(1)],
                [*counts, "min_value", "max_value", "unique_users"],
            )
            visible = _count(scalar["unique_users"]) >= self._policy["min_group_users"]
        top: list[ValueFrequency] = []
        if typ in _CATEGORICAL:
            top = self._top_values(table, column, window or self._period(None))
        rows = _count(scalar["row_count"])
        non_null = _count(scalar["non_null_count"])
        return ColumnProfile(
            table=table,
            column=column,
            sql_type=typ,
            period=window,
            row_count=rows,
            non_null_count=non_null,
            null_rate=(
                (Decimal(rows - non_null) / rows).quantize(Decimal("0.0001"))
                if rows
                else Decimal(0)
            ),
            distinct_count=_count(scalar["distinct_count"]),
            min_value=_text(scalar.get("min_value")) if visible else None,
            max_value=_text(scalar.get("max_value")) if visible else None,
            top_values=top,
        )

    def _top_values(
        self,
        table: str,
        column: str,
        period: DateRange,
    ) -> list[ValueFrequency]:
        source, params = self._scan(table, period)
        value = f"{_ALIAS[table]}.{column}"
        if table == "dim_merchants":
            value = f"COALESCE({value}, 'UNKNOWN')"
        users = "f" if table == "dim_merchants" else _ALIAS[table]
        rows = self._query(
            f"SELECT {value} AS value, COUNT(1) AS row_count, "
            f"COUNT(DISTINCT {users}.user_id) AS unique_users {source} GROUP BY 1 "
            f"HAVING COUNT(DISTINCT {users}.user_id) >= ? "
            "ORDER BY row_count DESC, value LIMIT ?",
            [*params, self._threshold(), self._limit(_MAX_TOP_VALUES)],
            ["value", "row_count", "unique_users"],
        )
        return [
            ValueFrequency(
                value=_text(r["value"]) or "NULL",
                row_count=_count(r["row_count"]),
                unique_users=_count(r["unique_users"]),
            )
            for r in rows
        ]

    def sample_aggregates(
        self,
        table: str,
        dimensions: list[str],
        period: DateRange | None = None,
        limit: int = 10,
    ) -> AggregateSample:
        self._spend()
        if not 1 <= limit <= _MAX_SAMPLE_ROWS:
            _deny("LIMIT_VIOLATION")
        if not 1 <= len(dimensions) <= 2 or len(set(dimensions)) != len(dimensions):
            _deny("QUERY_TOO_COMPLEX")
        if table not in self.catalog.raw["tables"]:
            _deny("UNAPPROVED_RELATION")
        window = self._period(period)
        fact = "fact_transactions" if table == "dim_merchants" else table
        alias = _ALIAS[fact]
        date_column = self.catalog.raw["tables"][fact]["date_column"]
        projections = []
        for name in dimensions:
            if name in _BUCKETS:
                projections.append(
                    f"{self._bucket(name, f'{alias}.{date_column}')} AS {name}"
                )
                continue
            if self._column(table, name) not in _CATEGORICAL:
                _deny("UNAPPROVED_COLUMN")
            ref = f"{_ALIAS[table]}.{name}"
            if table == "dim_merchants":
                ref = f"COALESCE({ref}, 'UNKNOWN')"
            projections.append(f"{ref} AS {name}")
        metrics = ["row_count", "unique_users"]
        projections += [
            "COUNT(1) AS row_count",
            f"COUNT(DISTINCT {alias}.user_id) AS unique_users",
        ]
        if fact == "fact_transactions":
            metrics.append("gross_volume")
            projections.append("SUM(f.amount_usd) AS gross_volume")
        source, params = self._scan(table, window)
        keys = ", ".join(str(i + 1) for i in range(len(dimensions)))
        columns = [*dimensions, *metrics]
        rows = self._query(
            f"SELECT {', '.join(projections)} {source} GROUP BY {keys} "
            f"HAVING COUNT(DISTINCT {alias}.user_id) >= ? ORDER BY {keys} LIMIT ?",
            [*params, self._threshold(), self._limit(limit)],
            columns,
        )
        return AggregateSample(
            table=table,
            dimensions=dimensions,
            period=window,
            columns=columns,
            rows=rows,
            suppressed_note=(
                "Groups with fewer than "
                f"{self._policy['min_group_users']} distinct users are omitted."
            ),
        )


def _count(value: Cell) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AnalysisError("DB_ERROR")
    return value


def _text(value: Cell | bool) -> str | None:
    return None if value is None else str(value)
