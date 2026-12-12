"""Workflow actions are pinned to a commit and checkout drops its token."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = sorted(
    (Path(__file__).resolve().parents[2] / ".github" / "workflows").glob("*.yml")
)
PINNED = re.compile(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}")


def steps(path: Path) -> list[dict[str, Any]]:
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def test_workflows_are_found() -> None:
    assert [path.name for path in WORKFLOWS] == ["ci.yml"]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_every_action_is_pinned_to_a_commit_sha(path: Path) -> None:
    uses = [step["uses"] for step in steps(path) if "uses" in step]
    assert [ref for ref in uses if not PINNED.fullmatch(ref)] == []


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_every_checkout_sets_persist_credentials_false(path: Path) -> None:
    checkouts = [
        step
        for step in steps(path)
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkouts, f"{path.name} has no actions/checkout step"
    assert [step.get("with", {}).get("persist-credentials") for step in checkouts] == [
        False
    ] * len(checkouts)
