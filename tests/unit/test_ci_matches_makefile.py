"""CI runs the same verification commands as `make verify`, in the same order."""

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
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        for dependency in prerequisites[name]:
            visit(dependency)
        for recipe in recipes[name]:
            command = re.sub(r"\$\((\w+)\)", lambda m: variables[m[1]], recipe)
            if not command.startswith(PREFIX):
                raise ValueError(f"{name}: {command!r} is not a '{PREFIX}' command")
            ordered.append(command)

    visit("verify")
    return ordered


def workflow_commands() -> list[str]:
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["verify"]
    # `if` or `continue-on-error` would let a job or step be skipped or ignored.
    assert not {"if", "continue-on-error"} & set(job), job
    commands = []
    for step in job["steps"]:
        if str(step.get("run", "")).startswith(PREFIX):
            assert set(step) <= {"name", "run"}, step
            commands.append(step["run"])
    return commands


def test_ci_runs_the_commands_make_verify_runs_in_order() -> None:
    assert workflow_commands() == makefile_commands()
