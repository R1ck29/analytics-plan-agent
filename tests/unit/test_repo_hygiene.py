"""The hygiene gate flags any home-directory path without naming a real host."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_repo_hygiene.py"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")


def hygiene(tmp_path: Path, files: dict[str, str]) -> subprocess.CompletedProcess[str]:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


# Fixtures are assembled at runtime so this file itself stays hygiene-clean.
HOME, MAC, WIN = "home", "Users", "C:"


@needs_git
@pytest.mark.parametrize(
    "leak",
    [
        f"/{HOME}/user1/project/notes.md",
        f"/{HOME}/ci-runner",
        f"file:///{HOME}/dev/report.md",
        f"/{MAC}/user.two/Desktop/x.csv",
        f"{WIN}\\{MAC}\\user3\\data.csv",
        f"{WIN}\\\\{MAC}\\\\user3\\\\data.csv",
    ],
)
def test_any_home_directory_is_flagged(tmp_path: Path, leak: str) -> None:
    result = hygiene(tmp_path, {"clean.md": "Synthetic.\n", "leak.md": leak + "\n"})
    assert (result.returncode, result.stdout.strip()) == (
        1,
        "Repository hygiene failed for leak.md",
    )


@needs_git
def test_clean_index_and_the_script_itself_pass(tmp_path: Path) -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    result = hygiene(
        tmp_path,
        {"check_repo_hygiene.py": source, "readme.md": "Run from ./data/home/.\n"},
    )
    assert (result.returncode, result.stdout.strip()) == (
        0,
        "Repository hygiene passed.",
    )
