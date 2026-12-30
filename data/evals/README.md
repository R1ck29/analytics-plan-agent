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
- `recorded_executions.json`: what each of the 20 executable cases returned,
  keyed by query fingerprint: bound types, plan summary, guard probes, result
  (with its `proof_*` columns) and verifier controls. Values were measured on a
  fixed-seed synthetic dataset before the project removed its database engine.
- `schema_snapshot.json`: the column types of that dataset, for `doctor`.
- `snapshots/`: expected results for executable cases.

The snapshots were aggregated from the raw synthetic rows in plain Python,
without the planner, SQL compiler, verifier, comparison engine, or recorded SQL
drafts, so the gold values are independent of the code under test. Those rows
are gone, so the snapshots and recordings are fixed: they can be checked but not
regenerated. The check opens no database. It recomputes every derived metric and
comparison with `Decimal`, and requires a recording, with its probes and
controls, for every executable case and nothing else:

```bash
uv run python scripts/build_gold_snapshots.py --fixtures data/evals/recorded_executions.json --check
```
