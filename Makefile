UV = uv run --frozen --offline
DB = data/generated/ci_small.duckdb
.PHONY: setup init-db lint format typecheck test test-safety eval eval-rule gold doctor hygiene verify

setup:
	uv sync --frozen --dev

init-db:
	$(UV) analytics-agent init-db --scale small --seed 20260802 --out $(DB)

lint:
	$(UV) ruff check .
	$(UV) ruff format --check .

format:
	$(UV) ruff format .

typecheck:
	$(UV) mypy src tests

hygiene:
	$(UV) python scripts/check_repo_hygiene.py

test: init-db
	$(UV) pytest --cov=analytics_plan_agent --cov-report=term-missing --cov-fail-under=90
	$(UV) python scripts/check_core_coverage.py

test-safety: init-db
	$(UV) pytest tests/safety tests/unit

eval: init-db
	$(UV) analytics-agent eval --cases data/evals/cases.jsonl --db $(DB) --planner offline

eval-rule: init-db
	$(UV) analytics-agent eval --cases data/evals/cases.jsonl --db $(DB) --planner rule

gold: init-db
	$(UV) python scripts/build_gold_snapshots.py --db $(DB) --check

doctor:
	$(UV) analytics-agent doctor --db $(DB)

verify: lint typecheck hygiene test gold eval eval-rule doctor
