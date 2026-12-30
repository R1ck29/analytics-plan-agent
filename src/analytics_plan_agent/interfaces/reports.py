"""Present the same persisted evidence in the terminal and standalone reports."""

import html
import json
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from ..domain.errors import AnalysisError
from ..domain.models import AnalysisArtifact
from ..semantic.catalog import SemanticCatalog


@dataclass
class Section:
    title: str
    text: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    code: str = ""


def display(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (Decimal, float)):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    return str(value)


def sections(a: AnalysisArtifact, catalog: SemanticCatalog) -> list[Section]:
    policy = catalog.raw["policies"]
    blocks = [
        Section(
            "Run",
            [
                "Use fictional data only. Keep personal information out of questions.",
                f"Run ID: {a.run_id}",
                f"Status: {a.status}",
                f"As of: {a.request.as_of_date}",
                f"Dataset: {policy['earliest_date']} to {policy['latest_date']}",
                f"Semantic version: {a.query.semantic_version if a.query else catalog.version}",
                f"Planner: {a.planner_id}",
            ],
        )
    ]
    p = a.plan
    if p:
        interpreted = Section(
            "Interpreted plan",
            [
                f"Intent: {p.intent or p.status}",
                f"Metrics: {', '.join(p.metrics)}",
                f"Dimensions: {', '.join(p.dimensions)}",
            ],
        )
        for name, period in (
            ("Primary", p.primary_period),
            ("Reference", p.comparison_period),
        ):
            if period:
                interpreted.text.append(
                    f"{name}: {period.start} to {period.end_exclusive - timedelta(days=1)} inclusive [{period.start}, {period.end_exclusive})"
                )
        interpreted.text.extend(
            [
                "Filters: "
                + (
                    ", ".join(
                        f"{f.dimension} {f.operator} {f.values}" for f in p.filters
                    )
                    or "none"
                ),
                f"Sort: {p.sort.metric + ' ' + p.sort.direction if p.sort else 'default'}",
                f"Top N: {p.top_n}",
                p.interpretation_note,
            ]
        )
        blocks.append(interpreted)
    if a.status == "clarification" and p:
        blocks.append(
            Section(
                "Clarification",
                [
                    p.clarification_question or "",
                    *[
                        f"{i}. {option}"
                        for i, option in enumerate(p.clarification_options, 1)
                    ],
                    "Answer with a choice or a more specific question.",
                    f"DB calls: {a.db_calls}",
                ],
            )
        )
        return blocks
    if a.error_code:
        blocks.append(
            Section(
                "Request outcome",
                [
                    a.error_code,
                    (p.unsupported_reason if p else None)
                    or "The requested analysis could not be completed.",
                    "Example: Show transactions in Q2 2026 by channel.",
                ],
            )
        )
    if a.query:
        q = a.query
        blocks.append(
            Section(
                "SQL preview",
                [
                    "SQL safety gate: PASS",
                    f"Tables: {', '.join(q.referenced_tables)}",
                    f"Maximum rows: {q.estimated_max_rows}",
                    f"Fingerprint: {q.query_fingerprint}",
                ],
                ["Source", "Kind", "Value"],
                [[v.source, v.kind, str(v.value)] for v in q.params],
                q.sql_template,
            )
        )
    if a.query and not a.result:
        bounds = a.execution_limits
        limits = (
            [
                f"Maximum scanned bytes: {bounds.max_scan_bytes}",
                f"Maximum result rows: {bounds.max_result_rows}",
                f"Maximum result bytes: {bounds.max_result_bytes}",
                f"Query timeout (seconds): {bounds.query_timeout_seconds}",
            ]
            if bounds
            else ["Limits: not recorded"]  # A run saved by an earlier version.
        )
        unmet = ", ".join(a.boundary_unverified_reasons) or "none"
        blocks.append(
            Section(
                "Execution boundary",
                [f"Mode: {a.execution_mode}", *limits, f"Unproven: {unmet}"],
            )
        )
    if a.result:
        r = a.result
        blocks.append(
            Section(
                "Result",
                columns=r.columns,
                rows=[[display(row[k]) for k in r.columns] for row in r.rows],
            )
        )
    if a.comparisons:
        blocks.append(
            Section(
                "Period changes",
                columns=[
                    "Segment",
                    "Metric",
                    "Current",
                    "Reference",
                    "Absolute change",
                    "Growth (%)",
                ],
                rows=[
                    [
                        ", ".join(map(str, c.dimension_values.values())) or "overall",
                        c.metric,
                        display(c.current_value),
                        display(c.reference_value),
                        display(c.absolute_change),
                        display(
                            100 * c.growth_rate if c.growth_rate is not None else None
                        ),
                    ]
                    for c in a.comparisons
                ],
            )
        )
    if a.deterministic_summary:
        blocks.append(Section("Summary", [a.deterministic_summary]))
    if a.verification:
        blocks.append(
            Section(
                "Verification",
                columns=["Check", "Verdict", "Evidence"],
                rows=[
                    [c.name, "PASS" if c.passed else "FAIL", c.details]
                    for c in a.verification.checks
                ],
            )
        )
    if a.warnings:
        blocks.append(
            Section("Caveats", [f"{w.code}: {w.message}" for w in a.warnings])
        )
    if a.chart_spec:
        blocks.append(Section("Chart", [a.chart_spec.chart_type, a.chart_spec.reason]))
    blocks.append(
        Section(
            "Audit",
            [
                f"Elapsed: {a.elapsed_ms} ms",
                f"Rows: {a.result.row_count if a.result else 0}",
                f"DB calls: {a.db_calls}",
            ],
        )
    )
    return blocks


def terminal(a: AnalysisArtifact, catalog: SemanticCatalog) -> None:
    console = Console(markup=False, highlight=False)
    for block in sections(a, catalog):
        console.print(block.title, style="bold")
        for line in block.text:
            console.print(line)
        if block.code:
            console.print(block.code)
        if block.columns:
            table = Table()
            for col in block.columns:
                table.add_column(
                    col,
                    justify="right"
                    if col in {"Current", "Reference", "Absolute change", "Growth (%)"}
                    or a.plan
                    and col in a.plan.metrics
                    else "left",
                )
            for row in block.rows:
                table.add_row(*row)
            console.print(table)


def _markdown(b: Section) -> str:
    def escape(text: str) -> str:
        return html.escape(text).replace("|", r"\|").replace("\n", " ")

    parts = [f"## {b.title}", *(escape(line) for line in b.text)]
    if b.code:
        parts.append(f"```sql\n{b.code}\n```")
    if b.columns:
        parts.append(
            "\n".join(
                "| " + " | ".join(map(escape, row)) + " |"
                for row in [b.columns, ["---"] * len(b.columns), *b.rows]
            )
        )
    return "\n\n".join(parts)


def _html(b: Section) -> str:
    content = f"<h2>{html.escape(b.title)}</h2>" + "".join(
        f"<p>{html.escape(line)}</p>" for line in b.text
    )
    if b.code:
        content += f"<pre>{html.escape(b.code)}</pre>"
    if b.columns:
        content += (
            "<table><thead><tr>"
            + "".join(f'<th scope="col">{html.escape(c)}</th>' for c in b.columns)
            + "</tr></thead><tbody>"
        )
        for row in b.rows:
            content += (
                "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
            )
        content += "</tbody></table>"
    return content


def write_report(
    a: AnalysisArtifact, catalog: SemanticCatalog, fmt: str, path: Path
) -> None:
    if fmt == "json":
        body = a.model_dump_json(indent=2)
    elif fmt in ("md", "html"):
        blocks = sections(a, catalog)
        if a.chart_spec and a.chart_spec.vega_lite_spec:
            blocks.append(
                Section(
                    "Vega-Lite specification",
                    code=json.dumps(
                        a.chart_spec.vega_lite_spec, indent=2, ensure_ascii=False
                    ),
                )
            )
        if fmt == "md":
            body = "# Analysis report\n\n" + "\n\n".join(map(_markdown, blocks))
        else:
            body = (
                '<!doctype html><html lang="en"><meta charset="utf-8"><title>Analysis report</title>'
                "<style>body{font:1rem system-ui;max-width:72rem;margin:2rem auto;padding:1rem}table{border-collapse:collapse}td,th{border:1px solid;padding:.4rem}pre{overflow:auto}</style>"
                "<main><h1>Analysis report</h1>"
                + "".join(map(_html, blocks))
                + "</main></html>"
            )
    else:
        raise AnalysisError("INVALID_REPORT_FORMAT")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body + "\n", encoding="utf-8", newline="\n")
