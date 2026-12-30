"""Apply the specification's per-module line coverage minimum to pytest's data."""

from pathlib import Path

from coverage import Coverage

CORE = (
    "domain/models.py",
    "planning/validator.py",
    "sql/safety.py",
    "sql/gate_models.py",
    "sql/gate_l1.py",
    "sql/gate_l2.py",
    "sql/gate_l3.py",
    "sql/exemplars.py",
    "execution/inspector.py",
    "execution/boundary.py",
    "execution/executor.py",
    "execution/metadata.py",
    "analysis/verifier.py",
)


def main() -> int:
    cov = Coverage()
    cov.load()
    failed = False
    for module in CORE:
        _, executable, _, missing, _ = cov.analysis2(
            str(Path("src/analytics_plan_agent") / module)
        )
        ratio = (len(executable) - len(missing)) / len(executable)
        print(f"{module}: {ratio:.2%}")
        failed |= ratio < 0.95
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
