"""Command-line entry points for verified descriptive analytics."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import typer

from ..config import Settings, resource
from ..domain.errors import AnalysisError
from ..domain.models import AnalysisArtifact
from ..execution.executor import PlanOnlyExecutor, unmet_boundary
from ..orchestration.workflow import Workflow
from ..semantic.catalog import SemanticCatalog
from ..sql.exemplars import ExemplarStore
from .evaluation import evaluate
from .reports import terminal, write_report

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
type Planner = Literal["offline", "recorded", "rule"]
type Locale = Literal["en", "ja"]
Question = Annotated[str, typer.Option("--question")]
RunID = Annotated[str, typer.Option("--run-id")]


@contextmanager
def errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, KeyError, OSError) as err:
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
    # A plan-only answer is complete, unless the run was approved to execute.
    withheld = a.status == "plan_only" and a.error_code
    if withheld or a.status in {"failed", "rejected", "unsupported"}:
        raise typer.Exit(1)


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
) -> None:
    """Interpret a question; query only with approval and a proven boundary."""
    with errors():
        flow = Workflow(planner=planner)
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
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run an approved query read-only, if the boundary is proven."""
    with errors():
        flow = Workflow()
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
    fixtures: Path | None = None,
    planner: Planner = "offline",
    out: Path | None = None,
) -> None:
    """Replay recorded executions over the golden cases and enforce the gates."""
    # Imported here, so that ask and execute never load recorded answers.
    from ..execution.fixtures import FixtureWarehouseExecutor

    with errors():
        executor = FixtureWarehouseExecutor.load(
            fixtures or resource("data/evals/recorded_executions.json"),
            SemanticCatalog.load(resource("configs/semantic.yaml")),
        )
        scores = evaluate(
            Workflow(planner=planner, executor=executor),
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
def doctor(config: Path | None = None, schema_fixture: Path | None = None) -> None:
    """Check the catalog, recorded schema, SQL exemplars and execution boundary."""
    from ..execution.fixtures import FixtureMetadataProvider

    with errors():
        catalog = SemanticCatalog.load(config or resource("configs/semantic.yaml"))
        FixtureMetadataProvider.load(
            schema_fixture or resource("data/evals/schema_snapshot.json")
        ).verify_catalog_schema(catalog)
        examples = ExemplarStore.load(resource("configs/exemplars"), catalog)
        typer.echo(
            f"Schema OK. Catalog {catalog.version} SHA-256 {catalog.fingerprint}. "
            f"Validated {len(examples.exemplars)} SQL exemplars."
        )
        executor = PlanOnlyExecutor(catalog, dialect=Settings().dialect)
        unmet = ", ".join(unmet_boundary(executor, catalog))
        typer.echo(f"Boundary {executor.boundary.mode} for {catalog.dialect}: {unmet}.")
