UV = uv run --frozen --offline
FIXTURES = data/evals/recorded_executions.json
SCHEMA_FIXTURE = data/evals/schema_snapshot.json
.PHONY: setup lint format typecheck test test-safety eval eval-rule gold doctor hygiene verify

setup:
	uv sync --frozen --dev

lint:
	$(UV) ruff check .
	$(UV) ruff format --check .

format:
	$(UV) ruff format .

typecheck:
	$(UV) mypy src tests

hygiene:
	$(UV) python scripts/check_repo_hygiene.py

test:
	$(UV) pytest --cov=analytics_plan_agent --cov-report=term-missing --cov-fail-under=90
	$(UV) python scripts/check_core_coverage.py

test-safety:
	$(UV) pytest tests/safety tests/unit

eval:
	$(UV) analytics-agent eval --cases data/evals/cases.jsonl --fixtures $(FIXTURES) --planner offline

eval-rule:
	$(UV) analytics-agent eval --cases data/evals/cases.jsonl --fixtures $(FIXTURES) --planner rule

gold:
	$(UV) python scripts/build_gold_snapshots.py --fixtures $(FIXTURES) --check

doctor:
	$(UV) analytics-agent doctor --config configs/semantic.yaml --schema-fixture $(SCHEMA_FIXTURE)

verify: lint typecheck hygiene test gold eval eval-rule doctor
