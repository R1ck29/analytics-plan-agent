"""Read-only schema and aggregate inspection for raw-SQL planners.

Every data probe is an L1-checked aggregate with small-group suppression, so
no user-level or merchant-level row can be returned.
"""

from collections.abc import Callable
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Timer
from typing import Literal, NoReturn, Protocol

import duckdb
from pydantic import Field

from ..domain.errors import AnalysisError
from ..domain.models import Cell, CompiledQuery, DateRange, SqlParameter, StrictModel
from ..semantic.catalog import SemanticCatalog
from ..sql.fingerprint import fingerprint
from ..sql.gate_models import GateLayer, GateMode, reject
from ..sql.safety import check_query_static

_ALIAS = {"fact_transactions": "f", "fact_sessions": "s", "dim_merchants": "d"}
_BUCKETS = ("day", "week", "month", "quarter", "year")
_CATEGORICAL = {"VARCHAR", "BOOLEAN"}
_MAX_TOP_VALUES = 20
_MAX_SAMPLE_ROWS = 20
_DEFAULT_DAYS = 90


class ColumnSchema(StrictModel):
    name: str
    duckdb_type: str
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
    duckdb_type: str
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


class DuckDBDataInspector:
    """Budgeted inspector; each public call opens its own read-only snapshot."""

    def __init__(
        self,
        db: Path,
        catalog: SemanticCatalog,
        *,
        on_db_call: Callable[[], None] | None = None,
    ) -> None:
        self.db = db
        self.catalog = catalog
        self.on_db_call = on_db_call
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

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(
            str(self.db),
            read_only=True,
            config={
                "enable_external_access": "false",
                "memory_limit": f"{self._policy['runtime_memory_limit_mb']}MB",
                "threads": "1",
            },
        )

    def _execute(
        self, conn: duckdb.DuckDBPyConnection, sql: str, params: list[object]
    ) -> list[tuple]:
        timer = Timer(self._policy["probe_timeout_seconds"], conn.interrupt)
        timer.start()
        try:
            self.db_calls += 1
            if self.on_db_call:
                self.on_db_call()
            return conn.execute(sql, params).fetchall()
        except duckdb.InterruptException:
            raise AnalysisError("DB_TIMEOUT") from None
        except duckdb.Error:
            raise AnalysisError("DB_ERROR") from None
        finally:
            timer.cancel()
            timer.join()

    def _query(
        self,
        conn: duckdb.DuckDBPyConnection,
        sql: str,
        params: list[SqlParameter],
        columns: list[str],
    ) -> list[dict[str, Cell]]:
        version = self.catalog.version
        query = CompiledQuery(
            origin="compiled",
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
        rows = self._execute(conn, sql, [p.value for p in params])
        return [dict(zip(columns, row, strict=True)) for row in rows]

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

    def describe_schema(self) -> SchemaSnapshot:
        self._spend()
        forbidden = set(self.catalog.raw["forbidden_output_columns"])
        tables = []
        with self._connect() as conn:
            for table, rule in self.catalog.raw["tables"].items():
                # Metadata only: DESCRIBE of an allowlisted table scans no rows.
                described = {
                    row[0]: row
                    for row in self._execute(conn, f'DESCRIBE "{table}"', [])
                }
                columns = []
                for name in rule["allowed_columns"]:
                    row = described.get(name)
                    expected = self.catalog.column_type(table, name).raw
                    if row is None or row[1] != expected:
                        raise AnalysisError("SCHEMA_MISMATCH")
                    columns.append(
                        ColumnSchema(
                            name=name,
                            duckdb_type=expected,
                            nullable=row[2] == "YES",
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
        with self._connect() as conn:
            if window is None:
                # Merchant attributes: counts only, no single-merchant value.
                (scalar,) = self._query(
                    conn,
                    f"{select} FROM dim_merchants AS d LIMIT ?",
                    [self._limit(1)],
                    counts,
                )
                visible = False
            else:
                source, params = self._scan(table, window)
                users = f"COUNT(DISTINCT {_ALIAS[table]}.user_id) AS unique_users"
                (scalar,) = self._query(
                    conn,
                    f"{select}, MIN({ref}) AS min_value, MAX({ref}) AS max_value, "
                    f"{users} {source} LIMIT ?",
                    [*params, self._limit(1)],
                    [*counts, "min_value", "max_value", "unique_users"],
                )
                visible = (
                    _count(scalar["unique_users"]) >= self._policy["min_group_users"]
                )
            top: list[ValueFrequency] = []
            if typ in _CATEGORICAL:
                top = self._top_values(
                    conn, table, column, window or self._period(None)
                )
        rows = _count(scalar["row_count"])
        non_null = _count(scalar["non_null_count"])
        return ColumnProfile(
            table=table,
            column=column,
            duckdb_type=typ,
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
        conn: duckdb.DuckDBPyConnection,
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
            conn,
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
                    f"DATE_TRUNC('{name}', {alias}.{date_column}) AS {name}"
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
        with self._connect() as conn:
            rows = self._query(
                conn,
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
