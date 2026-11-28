"""Generate the fixed-seed fictional DuckDB fixture."""

import argparse
from pathlib import Path

from analytics_plan_agent.synthetic import PRESETS, generate_database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=PRESETS, default="small")
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--out", type=Path, default=Path("data/generated/small.duckdb"))
    args = parser.parse_args()
    generate_database(args.out, args.scale, args.seed)


if __name__ == "__main__":
    main()
