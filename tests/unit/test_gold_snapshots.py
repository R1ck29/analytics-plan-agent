"""The gold check notices any change to a snapshot, case or recorded execution."""

import importlib.util
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVALS = Path("data/evals")
FIXTURES = EVALS / "recorded_executions.json"


@pytest.fixture(scope="module")
def gold() -> ModuleType:
    path = ROOT / "scripts" / "build_gold_snapshots.py"
    spec = importlib.util.spec_from_file_location("build_gold_snapshots", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copytree(ROOT / EVALS, tmp_path / EVALS)
    monkeypatch.chdir(tmp_path)


def change(path: Path, edit: Callable[[Any], object]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_the_checked_in_gold_data_is_consistent(gold: ModuleType) -> None:
    assert gold.check(FIXTURES) == []


def _set(row: int, column: str, value: object) -> Callable[[Any], object]:
    return lambda data: data["rows"][row].update({column: value})


@pytest.mark.parametrize(
    ("name", "edit", "problem"),
    [
        ("en_summary", _set(0, "transactions", 1), "row 0 transactions"),
        ("en_mix", _set(0, "conversion_rate", "0.22"), "row 0 conversion_rate"),
        ("en_mix", _set(1, "region", "elsewhere"), "row 1 region"),
        ("raw_gateway_approval", _set(0, "approval_rate", 0.5), "row 0 approval_rate"),
        (
            "raw_dim_category_aov",
            _set(0, "avg_order_value", "62.09"),
            "row 0 avg_order_value",
        ),
        ("en_mix", lambda data: data["rows"].pop(), "columns or row count"),
        ("en_mix", lambda data: data["columns"].reverse(), "columns or row count"),
        ("en_mix", lambda data: data["rows"][2].pop("region"), "row 2 columns"),
        (
            "en_compare",
            lambda data: data["comparisons"][0].update(growth_rate="0.5"),
            "comparisons",
        ),
        ("edge_zero", lambda data: data["comparisons"].clear(), "comparisons"),
        ("en_mix", lambda data: data["comparisons"].append({}), "comparisons"),
    ],
)
def test_a_changed_snapshot_is_reported(
    gold: ModuleType, name: str, edit: Callable[[Any], object], problem: str
) -> None:
    change(EVALS / "snapshots" / f"{name}.json", edit)
    assert f"{name}: {problem}" in gold.check(FIXTURES)


def _recorded(columns: set[str], edit: Callable[[Any], object]) -> Callable:
    """Edit the one recording that returned exactly these columns."""

    def apply(data: Any) -> None:
        (found,) = [r for r in data.values() if set(r["result"]["columns"]) == columns]
        edit(found)

    return apply


MIX = {"channel", "region", "sessions", "conversion_rate", "proof_transactions"}


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (lambda r: r["result"]["rows"][0].update(sessions=1), "row 0 sessions"),
        (
            lambda r: r["result"]["rows"][0].update(conversion_rate=0.9),
            "row 0 conversion_rate",
        ),
        (
            lambda r: r["result"]["rows"][0].update(proof_transactions=1),
            "row 0 conversion_rate",
        ),
        (lambda r: r["probes"].clear(), "probes"),
        (lambda r: r["controls"].popitem(), "controls"),
        (lambda r: r.update(dialect="hive"), "dialect"),
    ],
)
def test_a_changed_recording_is_reported(
    gold: ModuleType, edit: Callable[[Any], object], problem: str
) -> None:
    change(FIXTURES, _recorded(MIX, edit))
    assert f"en_mix: {problem}" in gold.check(FIXTURES)


def test_missing_and_unused_files_are_reported(gold: ModuleType) -> None:
    (EVALS / "snapshots" / "en_mix.json").rename(EVALS / "snapshots" / "other.json")
    change(FIXTURES, lambda data: data.update({"0" * 16: data.popitem()[1]}))
    problems = gold.check(FIXTURES)
    assert "en_mix: no recorded execution or no snapshot" in problems
    assert "other.json: unused snapshot" in problems
    assert f"{'0' * 16}: unused recording" in problems
    assert len(problems) == 4  # The renamed recording is also missing.


def test_a_dropped_case_is_reported(gold: ModuleType) -> None:
    path = EVALS / "cases.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if json.loads(line)["id"] != "en_mix"]
    path.write_text("\n".join(kept), encoding="utf-8")
    problems = gold.check(FIXTURES)
    assert "numeric_match: expected 16 cases" in problems
    assert "en_mix.json: unused snapshot" in problems


def test_the_command_fails_on_a_mismatch(
    gold: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    command = ["build_gold_snapshots.py", "--fixtures", str(FIXTURES)]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit):  # Nothing can be rebuilt, only checked.
        gold.main()
    monkeypatch.setattr("sys.argv", [*command, "--check"])
    gold.main()
    assert "Checked 20 snapshots" in capsys.readouterr().out
    change(EVALS / "snapshots" / "en_summary.json", _set(0, "transactions", 1))
    with pytest.raises(SystemExit, match="Snapshot mismatch: en_summary"):
        gold.main()
    FIXTURES.write_text("{", encoding="utf-8")
    with pytest.raises(SystemExit, match="unreadable"):
        gold.main()
