"""CI runs the same verification commands as `make verify`."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "uv run "


def makefile_commands() -> list[str]:
    """Expand the commands behind `verify`, prerequisites first."""
    variables: dict[str, str] = {}
    prerequisites: dict[str, list[str]] = {}
    recipes: dict[str, list[str]] = {}
    target = ""
    for line in (ROOT / "Makefile").read_text(encoding="utf-8").splitlines():
        if line.startswith("\t"):
            recipes[target].append(line.strip())
        elif match := re.fullmatch(r"(\w+) = (.*)", line):
            variables[match[1]] = match[2]
        elif match := re.fullmatch(r"([\w-]+):(.*)", line):
            target = match[1]
            prerequisites[target] = match[2].split()
            recipes[target] = []

    ordered: list[str] = []

    def visit(name: str) -> None:
        for dependency in prerequisites[name]:
            visit(dependency)
        for recipe in recipes[name]:
            command = re.sub(r"\$\((\w+)\)", lambda m: variables[m[1]], recipe)
            if command not in ordered:
                ordered.append(command)

    visit("verify")
    return [command for command in ordered if command.startswith(PREFIX)]


def workflow_commands() -> list[str]:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["verify"]["steps"]
    return [
        step["run"] for step in steps if str(step.get("run", "")).startswith(PREFIX)
    ]


def test_ci_runs_exactly_the_commands_make_verify_runs() -> None:
    make, ci = set(makefile_commands()), set(workflow_commands())
    assert (sorted(make - ci), sorted(ci - make)) == ([], [])


def test_the_makefile_parser_found_the_verify_commands() -> None:
    commands = makefile_commands()
    assert len(commands) >= 10
    assert all("$(" not in command for command in commands)
