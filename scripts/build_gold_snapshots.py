"""Check the golden snapshots against the recorded executions, without a database.

The snapshots were aggregated from the raw fictional rows in plain Python, and the
executions were measured on the same rows, before the project dropped its database.
This script recomputes every derived metric and comparison with ``Decimal``. The
package only finds and reads a recording; no verifier or comparison engine is used.
"""

import argparse
import json
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

from analytics_plan_agent.config import resource
from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import AnalysisPlan, CompiledQuery
from analytics_plan_agent.execution.fixtures import RecordedExecution, load_recordings
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.compiler import compile_query
from analytics_plan_agent.sql.gate_models import RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query

EVALS = Path("data/evals")
COUNTS = {"numeric_match": 16, "raw_sql_numeric": 4}
DERIVED = {
    "avg_order_value": ("gross_volume", "transactions"),
    "spend_per_user": ("gross_volume", "unique_users"),
    "txns_per_user": ("transactions", "unique_users"),
    "conversion_rate": ("transactions", "sessions"),
    "approval_rate": ("approved", "attempts"),
}
CURRENCY = {"avg_order_value", "spend_per_user"}


def number(value: object) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def read_lines(name: str) -> list[dict[str, Any]]:
    text = (EVALS / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def find_query(case: dict, drafts: dict, catalog: SemanticCatalog) -> CompiledQuery:
    """The approved statement of a case; its fingerprint keys the recording."""
    if case["category"] == "numeric_match":
        plan = AnalysisPlan.model_validate(case["expected_plan"])
        return compile_query(plan, catalog)
    draft = drafts[case["question"], case["locale"], case["as_of_date"]]
    return build_raw_query(RawSqlDraft.model_validate(draft), catalog)


def exact_ratio(metric: str, row: dict[str, Any], gold: object) -> Decimal | None:
    """Recompute a derived metric from its bases, which may be ``proof_`` columns."""
    bases = [
        number(row.get(name, row.get(f"proof_{name}"))) for name in DERIVED[metric]
    ]
    top, bottom = bases
    if top is None:
        raise ValueError(f"{metric} has no recorded numerator")
    if bottom is None:
        # The drafted SQL shows no count, but the gold average implies a whole one.
        average = number(gold)
        bottom = Decimal(round(top / average)) if average else Decimal(0)
    return top / bottom if bottom else None


def check_rows(gold: dict, execution: RecordedExecution) -> Iterator[str]:
    result = execution.result.decode()
    shown = [c for c in result.columns if not c.startswith("proof_")]
    if gold["columns"] != shown or len(gold["rows"]) != result.row_count:
        yield "columns or row count"
        return
    for i, (row, expected) in enumerate(zip(result.rows, gold["rows"], strict=True)):
        if list(expected) != shown:
            yield f"row {i} columns"
            continue
        for name in shown:
            value, target = row[name], expected[name]
            if name not in DERIVED:
                same = (
                    str(value) == str(target)
                    if isinstance(target, str) and not isinstance(value, Decimal)
                    else number(value) == number(target)
                )
                if not same:
                    yield f"row {i} {name}"
                continue
            exact, measured = exact_ratio(name, row, target), number(value)
            if exact is None or measured is None:
                if not exact == measured == target:
                    yield f"row {i} {name}"
                continue
            # Snapshots of drafted SQL hold floats, all others the exact quotient.
            wanted = float(exact) if isinstance(target, float) else str(exact)
            tolerance = Decimal("0.01" if name in CURRENCY else "1e-9")
            if target != wanted or abs(measured - exact) > tolerance:
                yield f"row {i} {name}"


def compare(rows: list[dict], plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Rebuild the period comparisons from the rows of a snapshot."""
    groups: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        key = tuple(row[d] for d in plan["dimensions"])
        groups.setdefault(key, {})[row["period_label"]] = row
    found = []
    for key, periods in groups.items():
        for metric in plan["metrics"]:
            current, reference = (
                number(periods.get(label, {}).get(metric))
                for label in ("current", "reference")
            )
            change = (
                None if current is None or reference is None else current - reference
            )
            growth = change / reference if change is not None and reference else None
            found.append(
                {
                    "dimension_values": dict(zip(plan["dimensions"], key, strict=True)),
                    "metric": metric,
                    "current_value": current,
                    "reference_value": reference,
                    "absolute_change": change,
                    "growth_rate": growth,
                }
            )
    return found


def check_comparisons(gold: dict, plan: dict[str, Any] | None) -> Iterator[str]:
    compared = plan is not None and plan["intent"] == "period_compare"
    expected = compare(gold["rows"], plan) if plan and compared else []
    texts = {"dimension_values", "metric"}
    actual = [
        {k: v if k in texts else number(v) for k, v in item.items()}
        for item in gold["comparisons"]
    ]
    if actual != expected:
        yield "comparisons"


def check_records(
    case: dict, query: CompiledQuery, execution: RecordedExecution
) -> Iterator[str]:
    """Require the probes and controls that the guard and the verifier read."""
    if execution.dialect != query.dialect:
        yield "dialect"
    if bool(execution.probes) != (" JOIN " in query.sql_template):
        yield "probes"
    controls = 0
    plan = case["expected_plan"]
    if plan and plan["dimensions"]:
        facts = sum(t.startswith("fact_") for t in query.referenced_tables)
        periods = 2 if plan["comparison_period"] else 1
        # Groups before and after suppression, then the ungrouped total.
        controls = 2 * facts * periods + (plan["intent"] in {"breakdown", "trend"})
    if len(execution.controls) != controls:
        yield "controls"


def check(fixtures: Path) -> list[str]:
    """Every inconsistency between the cases, snapshots and recorded executions."""
    catalog = SemanticCatalog.load(resource("configs/semantic.yaml"))
    recordings = load_recordings(fixtures)
    cases = [c for c in read_lines("cases.jsonl") if c["category"] in COUNTS]
    drafts = {
        (d["normalized_question"], d["locale"], d["as_of_date"]): d["draft"]
        for d in read_lines("recorded_raw_sql.jsonl")
    }
    problems = [
        f"{category}: expected {total} cases"
        for category, total in COUNTS.items()
        if sum(c["category"] == category for c in cases) != total
    ]
    used, targets = set(), set()
    for case in cases:
        target = Path(case["expected_result_snapshot"])
        targets.add(target.name)
        query = find_query(case, drafts, catalog)
        used.add(query.query_fingerprint)
        execution = recordings.get(query.query_fingerprint)
        if execution is None or not target.is_file():
            problems.append(f"{case['id']}: no recorded execution or no snapshot")
            continue
        gold = json.loads(target.read_text(encoding="utf-8"))
        problems += [
            f"{case['id']}: {problem}"
            for problem in (
                *check_rows(gold, execution),
                *check_comparisons(gold, case["expected_plan"]),
                *check_records(case, query, execution),
            )
        ]
    files = {p.name for p in (EVALS / "snapshots").glob("*.json")}
    problems += [f"{name}: unused snapshot" for name in sorted(files - targets)]
    problems += [f"{key}: unused recording" for key in sorted(set(recordings) - used)]
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures", type=Path, default=EVALS / "recorded_executions.json"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        required=True,
        help="required: without the raw rows, snapshots can only be checked",
    )
    args = parser.parse_args()
    try:
        problems = check(args.fixtures)
    except (AnalysisError, ValueError, KeyError, OSError) as err:
        raise SystemExit(f"Gold data is unreadable: {err!r}") from None
    if problems:
        raise SystemExit("Snapshot mismatch: " + "; ".join(problems))
    print(f"Checked {sum(COUNTS.values())} snapshots against recorded executions.")


if __name__ == "__main__":
    main()
