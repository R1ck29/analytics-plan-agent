"""Record the evaluation fixtures once by measuring the fixed-seed DuckDB file.

Temporary: it goes away together with DuckDB. Every value is what the live
executor returned while all evaluation cases ran and passed against the
reviewed snapshots; nothing is derived from the snapshots.
"""

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar, Literal

from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.models import CompiledQuery, QueryResult, SqlParameter
from analytics_plan_agent.execution.duckdb_executor import DuckDBExecutor, connect
from analytics_plan_agent.execution.fixtures import (
    FixtureMetadataProvider,
    RecordedExecution,
    RecordedResult,
    RecordedSchema,
)
from analytics_plan_agent.execution.metadata import ColumnMetadata
from analytics_plan_agent.interfaces.evaluation import evaluate
from analytics_plan_agent.orchestration import workflow
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.fingerprint import fingerprint
from analytics_plan_agent.sql.gate_models import (
    ColumnType,
    ExplainPlanSummary,
    GateMode,
)
from analytics_plan_agent.synthetic import generate_database

SEED = 20260802
PLANNERS: tuple[Literal["offline", "rule"], ...] = ("offline", "rule")
EVALS = Path("data/evals")


def _typed(result: QueryResult) -> list[dict]:
    """Cells with their types, since 1, 1.0 and Decimal(1) compare equal."""
    return [{k: (type(v), v) for k, v in row.items()} for row in result.rows]


class RecordingExecutor(DuckDBExecutor):
    """The live executor, keeping a copy of every answer it returns."""

    recordings: ClassVar[dict[str, RecordedExecution]] = {}

    @contextmanager
    def approved(
        self, directory: Path, run_id: str, query: CompiledQuery
    ) -> Iterator[None]:
        self._main = query.query_fingerprint
        self._answers: dict[str, Any] = {"scopes": {}, "probes": {}, "controls": {}}
        with super().approved(directory, run_id, query):
            yield
        recorded = RecordedExecution(dialect=query.dialect, **self._answers)
        if self.recordings.setdefault(self._main, recorded) != recorded:
            raise SystemExit(f"Unstable measurement: {self._main}")

    def _key(self, sql: str, params: list[SqlParameter]) -> str:
        return fingerprint(sql, params, self.catalog.version)

    def describe_query(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[str, ColumnType]]:
        columns = super().describe_query(sql, params)
        answer = [(name, column.raw) for name, column in columns]
        key = self._key(sql, params)
        if key == self._main:
            self._answers["describe"] = answer
        else:
            self._answers["scopes"][key] = answer
        return columns

    def explain_query(self, sql: str, params: list[SqlParameter]) -> ExplainPlanSummary:
        summary = super().explain_query(sql, params)
        self._answers["explain"] = summary
        return summary

    def execute_probe(self, sql: str, params: list[SqlParameter]) -> list[tuple]:
        rows = super().execute_probe(sql, params)
        self._answers["probes"][self._key(sql, params)] = rows
        return rows

    def _read(self, query: CompiledQuery, mode: GateMode | None = None) -> QueryResult:
        result = super()._read(query, mode)
        # The base method, so that this extra call is not itself recorded.
        columns = super().describe_query(query.sql_template, query.params)
        recorded = RecordedResult.encode(result, [t.raw for _, t in columns])
        if _typed(recorded.decode()) != _typed(result):
            raise SystemExit(f"Lossy recording: {query.query_fingerprint}")
        key = self._key(query.sql_template, query.params)
        if key == self._main:
            self._answers["result"] = recorded
        else:
            self._answers["controls"][key] = recorded
        return result


def record_executions(db: Path) -> dict[str, RecordedExecution]:
    """Run every case with both planners; all must match the reviewed snapshots."""
    workflow.DuckDBExecutor = RecordingExecutor  # type: ignore[misc]
    for planner in PLANNERS:
        with TemporaryDirectory() as root:
            flow = workflow.Workflow(db=db, planner=planner, root=Path(root))
            report = evaluate(flow, EVALS / "cases.jsonl", Path(root) / "summary.json")
        failed = [c["id"] for c in report["cases"] if not c["passed"]]
        if failed or report["total"] != 40:
            raise SystemExit(f"{planner}: {report['total']} cases, failed {failed}")
        slices = report["slices"]
        print(
            f"{planner}: numeric_match {slices['numeric_match']['passed']} and "
            f"raw_sql_numeric {slices['raw_sql_numeric']['passed']} match the snapshots"
        )
    return RecordingExecutor.recordings


def record_schema(db: Path, catalog: SemanticCatalog) -> RecordedSchema:
    tables = {}
    with connect(db, catalog) as connection:
        for table in catalog.raw["tables"]:
            described = connection.execute(f'DESCRIBE "{table}"').fetchall()
            tables[table] = [
                ColumnMetadata(name=name, sql_type=sql_type, nullable=null == "YES")
                for name, sql_type, null, *_ in described
            ]
    schema = RecordedSchema(dialect=catalog.dialect, tables=tables)
    FixtureMetadataProvider(schema).verify_catalog_schema(catalog)
    return schema


def write(path: Path, content: object) -> None:
    text = json.dumps(content, ensure_ascii=False, indent=1, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, default=Path("data/generated/ci_small.duckdb")
    )
    parser.add_argument("--out", type=Path, default=EVALS)
    args = parser.parse_args()
    if not args.db.exists():
        generate_database(args.db, "small", SEED)
    schema = record_schema(
        args.db, SemanticCatalog.load(resource("configs/semantic.yaml"))
    )
    # Wall-clock times would differ in every recording, so none is written.
    untimed: Any = {
        "result": {"elapsed_ms"},
        "controls": {"__all__": {"elapsed_ms"}},
    }
    executions = {
        key: recorded.model_dump(mode="json", exclude=untimed)
        for key, recorded in record_executions(args.db).items()
    }
    write(args.out / "recorded_executions.json", executions)
    write(args.out / "schema_snapshot.json", schema.model_dump(mode="json"))


if __name__ == "__main__":
    main()
