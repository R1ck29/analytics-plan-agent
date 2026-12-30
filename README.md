# analytics-plan-agent

A deterministic, evaluation-driven analytics agent for a **fully synthetic**
payment dataset (fictional merchants and users). It turns English or Japanese
questions into statically verified SQL for Trino, Hive or Databricks.

The planner only produces a typed `AnalysisPlan`. It never writes SQL, never
sees physical table or column names, and never computes numbers. A
deterministic Python core does all of that:

```
question -> preflight -> planner -> plan validator -> SQL compiler
         -> SQLGlot safety gate -> execution boundary -> approval token
         -> runtime guard -> read-only query -> result verifier
            (fan-out, control totals, derived metrics)
         -> Decimal comparisons, chart choice, non-causal summary
```

Clarification, refusal, and safety-rejection paths make zero database calls.
Everything runs offline, with no API keys and no network access.

## Execution boundary

The default mode is `plan_only`: the agent shows the verified SQL and the limits
it would run under, and lists what is unproven. An approved query runs only when
an executor proves its boundary, which means a signed, unexpired attestation of
read-only access and of the worst-case scan, for this dialect and policy. If any
part is unproven, the run is withheld as `BOUNDARY_UNVERIFIED` and the
single-use approval stays unspent.

This repository contains no warehouse driver, endpoint or credential, so the CLI
always answers `plan_only`. Only the evaluation and the tests execute, and they
replay recorded answers behind the same boundary, approval, gate and verifier.

| Dialect | `dialect` in `configs/semantic.yaml` | Date buckets |
| --- | --- | --- |
| Trino (default) | `trino` | `DATE_TRUNC` |
| Hive | `hive` | `TRUNC`, `DATE_SUB` |
| Databricks | `databricks` | `DATE_TRUNC` |

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen --dev
uv run analytics-agent ask --question "Compare Q2 2026 gross volume versus Q2 2025 by channel"
```

`ask` shows the interpreted plan, the parameterized SQL preview and the unproven
parts of the boundary. With a proven boundary it would then prompt
`Execute read-only query? [y/N]`, and the step-by-step flow would be
`plan` -> `approve` -> `execute` -> `report`; see `analytics-agent --help`.
`.env.example` lists the settings.

## Verification

```bash
make verify   # lint, format check, mypy, repo hygiene, tests + coverage, gold, golden eval, doctor
```

No step needs a database engine. `analytics-agent eval` replays the 40-case
golden suite against `data/evals/recorded_executions.json`, which was measured
once on a fixed-seed synthetic dataset. It exits non-zero if any gate fails. The
gates are safety 6/6, raw SQL safety 6/6, numeric match 16/16, raw SQL numeric
4/4, clarification 4/4, and refusal 4/4, with zero DB calls on the non-executing
slices. A query that was never recorded fails; no answer is made up.

## Scope

This is a personal learning portfolio project, released under the MIT License.
All data was generated from a fixed seed. Any resemblance to real
organizations is coincidental.
