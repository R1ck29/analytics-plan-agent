# analytics-plan-agent

A deterministic, evaluation-driven analytics agent over a **fully synthetic**
payment dataset (fictional merchants and users). It answers English or
Japanese questions with verified descriptive aggregates.

The planner only produces a typed `AnalysisPlan`. It never writes SQL, never
sees physical table or column names, and never computes numbers. A
deterministic Python core does all of that:

```
question -> preflight -> planner -> plan validator -> SQL compiler
         -> SQLGlot safety gate -> approval token -> read-only DuckDB
         -> result verifier (fan-out, control totals, derived metrics)
         -> Decimal comparisons, chart choice, non-causal summary
```

Clarification, refusal, and safety-rejection paths make zero database calls.
Everything runs offline, with no API keys and no network access.

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen --dev
uv run analytics-agent init-db --scale small --seed 20260802 --out data/generated/small.duckdb
uv run analytics-agent ask --question "Compare Q2 2026 gross volume versus Q2 2025 by channel"
```

`ask` shows the interpreted plan and the parameterized SQL preview, then
prompts `Execute read-only query? [y/N]`. The step-by-step flow is
`plan` -> `approve` -> `execute` -> `report`; see `analytics-agent --help`.

## Verification

```bash
make verify   # lint, format check, mypy, repo hygiene, tests + coverage, golden eval, doctor
```

`analytics-agent eval` runs the 30-case golden suite against the fixed-seed
`small` database. It exits non-zero if any gate fails. The gates are safety
6/6, numeric match 16/16, clarification 4/4, and refusal 4/4, with zero DB
calls on the non-executing slices.

## Scope

This is a personal learning portfolio project, released under the MIT License.
All data is generated locally from a fixed seed. Any resemblance to real
organizations is coincidental.
