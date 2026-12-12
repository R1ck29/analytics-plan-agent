"""Workflow actions are pinned to a commit and checkout drops its token."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOW_DIR = Path(__file__).resolve().parents[2] / ".github" / "workflows"
WORKFLOWS = sorted([*WORKFLOW_DIR.glob("*.yml"), *WORKFLOW_DIR.glob("*.yaml")])
PINNED = re.compile(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}")


def steps(path: Path) -> list[dict[str, Any]]:
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def test_workflows_are_found() -> None:
    assert WORKFLOWS


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_every_action_is_pinned_to_a_commit_sha(path: Path) -> None:
    uses = [step["uses"] for step in steps(path) if "uses" in step]
    remote = [ref for ref in uses if not ref.startswith("./")]
    assert [ref for ref in remote if not PINNED.fullmatch(ref)] == []


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_every_checkout_sets_persist_credentials_false(path: Path) -> None:
    persisted = [
        step["uses"]
        for step in steps(path)
        if str(step.get("uses", "")).casefold().startswith("actions/checkout@")
        and step.get("with", {}).get("persist-credentials") is not False
    ]
    assert persisted == []
