"""Warehouse answers, measured once, for the SQL that only the tests run.

Each file in ``fixtures/answers`` holds what one fixed-seed synthetic dataset
returned while the project could still open it. Nothing here derives an answer:
a statement that was never measured raises, so a changed test query fails.
"""

import hashlib
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path

from pydantic import Field

from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.models import Cell, SqlParameter, StrictModel
from analytics_plan_agent.execution.fixtures import (
    FixtureAttestationVerifier,
    FixtureWarehouseExecutor,
    RecordedExecution,
    RecordedResult,
    load_recordings,
)
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_models import ColumnType, ExplainPlanSummary

DIRECTORY = Path(__file__).parent / "fixtures" / "answers"
SMALL = "small"  # The dataset behind the evaluation cases.
# The removed engine, which no dialect, catalog or import may name again.
REMOVED_ENGINE = "duck" + "db"


class Answers(StrictModel):
    """Measured answers of one dataset, keyed by statement fingerprint."""

    describe: dict[str, list[tuple[str, str]]] = Field(default_factory=dict)
    explain: dict[str, ExplainPlanSummary] = Field(default_factory=dict)
    probes: dict[str, list[tuple[int, ...]]] = Field(default_factory=dict)
    results: dict[str, RecordedResult] = Field(default_factory=dict)
    # Row counts the fan-out oracle asked for; None where the SQL did not bind.
    counts: dict[str, int | None] = Field(default_factory=dict)
    # Result types that the reference engine bound for single expressions.
    bound_types: dict[str, str] = Field(default_factory=dict)


@cache
def load(dataset: str) -> Answers:
    text = (DIRECTORY / f"{dataset}.json").read_text(encoding="utf-8")
    answers = Answers.model_validate_json(text)
    if dataset == SMALL:
        cases = load_recordings(resource("data/evals/recorded_executions.json"))
        for key, case in cases.items():
            answers.describe.update({**case.scopes, key: case.describe})
            answers.explain[key] = case.explain
            for probe, rows in case.probes.items():
                answers.probes[probe] = [
                    tuple(v for v in row if isinstance(v, int)) for row in rows
                ]
            answers.results.update({**case.controls, key: case.result})
    return answers


class Executions(Mapping[str, RecordedExecution]):
    """The answers as recorded executions, assembled when a query is looked up."""

    def __init__(self, answers: Answers) -> None:
        self.answers = answers

    def __getitem__(self, key: str) -> RecordedExecution:
        found = self.answers
        return RecordedExecution.model_construct(
            dialect=SqlDialect.TRINO,
            describe=found.describe[key],
            scopes=found.describe,
            explain=found.explain[key],
            probes=found.probes,
            result=found.results[key],
            controls=found.results,
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self.answers.results)

    def __len__(self) -> int:
        return len(self.answers.results)


def warehouse(
    catalog: SemanticCatalog, dataset: str = SMALL
) -> FixtureWarehouseExecutor:
    """The evaluation executor over the measured answers, with a proven boundary."""
    verifier = FixtureAttestationVerifier()
    return FixtureWarehouseExecutor(
        catalog,
        Executions(load(dataset)),
        boundary=verifier.attest(catalog),
        attestation_verifier=verifier,
    )


class Session(FixtureWarehouseExecutor):
    """Also answers the guard and inspector before any approval, as a warehouse does.

    Running a query still takes an approval: only the three calls that a planner
    or a standalone guard makes are open.
    """

    def __init__(self, catalog: SemanticCatalog, dataset: str = SMALL) -> None:
        verifier = FixtureAttestationVerifier()
        self.answers = load(dataset)
        super().__init__(
            catalog,
            Executions(self.answers),
            boundary=verifier.attest(catalog),
            attestation_verifier=verifier,
        )

    def describe_query(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[str, ColumnType]]:
        with self._probe_call():
            columns = self._replay(self.answers.describe, sql, params)
        return [(name, ColumnType.parse(raw, self.dialect)) for name, raw in columns]

    def explain_query(self, sql: str, params: list[SqlParameter]) -> ExplainPlanSummary:
        with self._probe_call():
            return self._replay(self.answers.explain, sql, params)

    def execute_probe(
        self, sql: str, params: list[SqlParameter]
    ) -> list[tuple[Cell, ...]]:
        with self._probe_call():
            if self._fingerprint(sql, params) not in self.answers.results:
                return list(self._replay(self.answers.probes, sql, params))
            result = self._replay(self.answers.results, sql, params).decode()
        return [tuple(row[c] for c in result.columns) for row in result.rows]


class NotBound(Exception):
    """The reference engine could not bind the statement, so it returned no rows."""


def count(sql: str) -> int:
    """The measured row count of a statement that the gate may well refuse."""
    value = load(SMALL).counts[hashlib.sha256(sql.encode()).hexdigest()[:16]]
    if value is None:
        raise NotBound(sql)
    return value


def type_key(sql: str, x: str, y: str) -> str:
    return f"{sql} | {x}" + (f" | {y}" if "y" in sql else "")


def bound_type(sql: str, x: str, y: str) -> str:
    """The type bound for an expression over columns of type ``x`` and ``y``."""
    return load(SMALL).bound_types[type_key(sql, x, y)]
