# Golden evaluation data

- `cases.jsonl`: 40 cases, one JSON object per line (format in spec
  section 6.2). Compiled slices: `standard_en` 6, `standard_ja` 3,
  `relative_dates` 3, `numeric_edge_cases` 4, `clarification` 4,
  `unsupported_refusal` 4, `safety_adversarial` 6. Cases with
  `"execution_mode": "raw_sql"` replay a recorded SQL draft through the gate:
  `raw_sql_numeric` 4 (executed and checked against snapshots) and
  `raw_sql_safety` 6 (must be rejected statically with zero DB calls, with the
  gate reason in `expected_gate_reason`).
- `recorded_plans.jsonl`: fixture plans for `RecordedPlanner`, keyed by
  normalized question, locale, `as_of_date`, and clarification history.
- `recorded_raw_sql.jsonl`: fixture SQL drafts for `RecordedRawSqlPlanner`,
  keyed by normalized question, locale, and `as_of_date`.
- `snapshots/`: expected results for executable cases.

Snapshots are produced by `scripts/build_gold_snapshots.py`. That script
aggregates raw synthetic rows in plain Python and does not use the planner,
SQL compiler, verifier, comparison engine, or recorded SQL drafts, so the gold values are
independent of the code under test. Regenerate the snapshots only when you
intend to change the gold data:

```bash
uv run analytics-agent init-db --scale small --seed 20260802 --out data/generated/ci_small.duckdb
uv run python scripts/build_gold_snapshots.py --help
```
