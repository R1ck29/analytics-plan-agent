"""Local command-line entry points for synthetic descriptive analytics."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import duckdb
import typer

from ..config import Settings, resource
from ..domain.errors import AnalysisError
from ..domain.models import AnalysisArtifact
from ..orchestration.workflow import Workflow
from ..semantic.catalog import SemanticCatalog
from ..sql.exemplars import ExemplarStore
from ..synthetic import generate_database
from .evaluation import evaluate
from .reports import terminal, write_report

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
type Planner = Literal["offline", "recorded", "rule"]
type Locale = Literal["en", "ja"]
Question = Annotated[str, typer.Option("--question")]
RunID = Annotated[str, typer.Option("--run-id")]
DB = Annotated[Path | None, typer.Option("--db")]


@contextmanager
def errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, KeyError, OSError, duckdb.Error) as err:
        message = (
            err.code
            if isinstance(err, AnalysisError)
            else "Invalid arguments, configuration, or local file."
        )
        typer.echo(message, err=True)
        raise typer.Exit(1) from None


def finish(
    a: AnalysisArtifact,
    flow: Workflow,
    as_json: bool = False,
    report: Path | None = None,
) -> None:
    if as_json:
        typer.echo(a.model_dump_json(indent=2))
    else:
        terminal(a, flow.catalog)
        if report:
            typer.echo(f"Report saved to {report}")
    if a.status in {"failed", "rejected", "unsupported"}:
        raise typer.Exit(1)


@app.command("init-db")
def init_db(
    scale: Literal["small", "full"] = "small",
    seed: int = 20260802,
    out: Path | None = None,
) -> None:
    """Build a fixed-seed local database."""
    with errors():
        path = out or Settings().db
        generate_database(path, scale, seed)
        typer.echo(f"Built {scale} dataset at {path}")


@app.command()
def plan(
    question: Question,
    as_of: str = "2026-06-30",
    locale: Locale = "en",
    planner: Planner = "offline",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Prepare and display a bounded query."""
    with errors():
        flow = Workflow(planner=planner)
        finish(flow.plan(question, date.fromisoformat(as_of), locale), flow, as_json)


@app.command()
def ask(
    question: Question,
    as_of: str = "2026-06-30",
    locale: Locale = "en",
    planner: Planner = "offline",
    auto_approve: bool = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    report: Path | None = None,
    db: DB = None,
) -> None:
    """Interpret a question and request approval before querying."""
    with errors():
        flow = Workflow(db=db, planner=planner)
        a = flow.plan(question, date.fromisoformat(as_of), locale)
        while a.status == "clarification" and not as_json:
            terminal(a, flow.catalog)
            try:
                answer = typer.prompt(
                    "Clarification answer", default="", show_default=False
                )
            except (EOFError, typer.Abort):
                break
            if not answer:
                break
            if (
                a.plan
                and answer.isdigit()
                and 1 <= int(answer) <= len(a.plan.clarification_options)
            ):
                answer = a.plan.clarification_options[int(answer) - 1]
            a = flow.clarify(a.run_id, answer)
        if a.status == "awaiting_approval":
            if not auto_approve:
                # Keep interactive evidence and prompts separate from JSON stdout.
                if as_json:
                    typer.echo(a.model_dump_json(indent=2), err=True)
                else:
                    terminal(a, flow.catalog)
            if auto_approve or typer.confirm(
                "Execute read-only query?", default=False, err=as_json
            ):
                flow.approve(a.run_id)
                a = flow.execute(a.run_id)
            else:
                a = flow.cancel(a.run_id)
        if report:
            write_report(a, flow.catalog, report.suffix.lstrip(".").lower(), report)
        finish(a, flow, as_json, report)


@app.command()
def clarify(run_id: RunID, answer: Annotated[str, typer.Option("--answer")]) -> None:
    """Answer a pending clarification (max 2 rounds, no DB calls)."""
    with errors():
        flow = Workflow()
        finish(flow.clarify(run_id, answer), flow)


@app.command()
def show(
    run_id: RunID, as_json: Annotated[bool, typer.Option("--json")] = False
) -> None:
    """Display a persisted run without querying."""
    with errors():
        flow = Workflow()
        finish(flow.show(run_id), flow, as_json)


@app.command()
def approve(run_id: RunID) -> None:
    """Issue a single-use approval for a run's exact query."""
    with errors():
        flow = Workflow()
        finish(flow.approve(run_id), flow)


@app.command()
def execute(
    run_id: RunID,
    db: DB = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run an approved query read-only and verify the result."""
    with errors():
        flow = Workflow(db=db)
        finish(flow.execute(run_id), flow, as_json)


@app.command()
def report(
    run_id: RunID,
    out: Annotated[Path, typer.Option("--out")],
    fmt: Annotated[Literal["md", "html", "json"], typer.Option("--format")] = "md",
) -> None:
    """Export a persisted run as Markdown, HTML, or JSON."""
    with errors():
        flow = Workflow()
        write_report(flow.show(run_id), flow.catalog, fmt, out)
        typer.echo(f"Report saved to {out}")


@app.command("eval")
def eval_cases(
    cases: Path | None = None,
    db: DB = None,
    planner: Planner = "offline",
    out: Path | None = None,
) -> None:
    """Run the offline golden evaluation and enforce its gates."""
    with errors():
        scores = evaluate(
            Workflow(db=db, planner=planner),
            cases or resource("data/evals/cases.jsonl"),
            out,
        )
        for name, counts in scores["slices"].items():
            typer.echo(
                f"{name}: {counts['passed']}/{counts['total']} ({counts['db_calls']} DB calls)"
            )
        fields = scores["plan_fields"]
        typer.echo(f"Plan fields: {fields['matched']}/{fields['total']}")
        typer.echo(f"Overall: {scores['passed']}/{scores['total']}")
        if scores["passed"] != scores["total"]:
            for case in scores["cases"]:
                if not case["passed"]:
                    typer.echo(
                        f"{case['id']}: {case['error'] or ', '.join(case['failures'])}"
                    )
            raise typer.Exit(1)


@app.command()
def doctor(db: DB = None, config: Path | None = None) -> None:
    """Check local schema and configuration identity."""
    with errors():
        catalog = SemanticCatalog.load(config or resource("configs/semantic.yaml"))
        with duckdb.connect(
            str(db or Settings().db),
            read_only=True,
            config={
                "enable_external_access": "false",
                "memory_limit": f"{catalog.raw['policies']['runtime_memory_limit_mb']}MB",
                "threads": "1",
            },
        ) as conn:
            conn.begin()
            columns = conn.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema='main'"
            ).fetchall()
            for table, rule in catalog.raw["tables"].items():
                expected = {
                    name: catalog.column_type(table, name).raw
                    for name in rule["allowed_columns"]
                }
                if {c: typ for t, c, typ in columns if t == table} != expected:
                    raise AnalysisError("SCHEMA_MISMATCH")
            examples = ExemplarStore.load(resource("configs/exemplars"), catalog, conn)
        typer.echo(
            f"Schema OK. Catalog {catalog.version} SHA-256 {catalog.fingerprint}. "
            f"Validated {len(examples.exemplars)} SQL exemplars."
        )
