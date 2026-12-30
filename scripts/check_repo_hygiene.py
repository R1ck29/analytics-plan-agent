"""Check the git index, including staged file content."""

import os
import re
import subprocess
from pathlib import PurePosixPath


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


SECRET = re.compile(
    rb"(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[A-Z0-9]{16})"
)
# Generic absolute home directories on Linux, macOS and Windows.
PRIVATE_PATH = re.compile(
    rb"(?:(?<![\w.-])/(?:home|Users)/[A-Za-z0-9._-]+|\b[A-Za-z]:\\{1,2}Users\\{1,2})"
)
PRIVATE_HOST = re.compile(
    rb"https?://(?:[^/\s]+\.(?:internal|corp|local)(?=[:/\s])|localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+)"
)


def main() -> int:
    failures = []
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        metadata, raw_name = entry.split(b"\t", 1)
        mode, oid, stage = metadata.decode().split()
        path = PurePosixPath(os.fsdecode(raw_name))
        if (
            mode not in {"100644", "100755"}
            or stage != "0"
            or path.name.startswith(".env")
            and path.name != ".env.example"
            or any(
                part in {"__pycache__", ".venv", "artifacts", "tasks"}
                for part in path.parts
            )
            or path.name in {"task-graph.json"}
            or any(
                ext in path.suffixes
                for ext in (f".{'duck' + 'db'}", ".db", ".parquet", ".pyc", ".log")
            )
        ):
            failures.append(str(path))
            continue
        blob = git("cat-file", "blob", oid)
        if b"\0" in blob or any(
            pattern.search(blob) for pattern in (SECRET, PRIVATE_PATH, PRIVATE_HOST)
        ):
            failures.append(str(path))
    if failures:
        print("Repository hygiene failed for", ", ".join(failures))
        return 1
    print("Repository hygiene passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
