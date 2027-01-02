"""Check the git index, including staged file content."""

import ast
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

# Banned names are assembled at runtime so this file passes its own scan.
_DUCK, _SQLITE, _BRICKS = "duck" + "db", "sqlite" + "3", "data" + "bricks"
FORBIDDEN_ENGINE_TEXT = re.compile(
    "|".join(
        map(
            re.escape,
            (
                _DUCK,
                "sqlglot" + ".executor",
                _SQLITE,
                "pysq" + "lite",
                "ap" + "sw",
                "pol" + "ars",
                "data" + "fusion",
                "ch" + "db",
            ),
        )
    ).encode(),
    re.IGNORECASE,
)
WAREHOUSE_ENDPOINT = re.compile(
    (
        "jd" + rf"bc:(?:hive2|trino|spark|{_BRICKS})://"
        rf"|[\w-]\.(?:(?:cloud|gcp)\.{_BRICKS}\.com|azure{_BRICKS}\.net)"
    ).encode(),
    re.IGNORECASE,
)
FORBIDDEN_SUFFIXES = {
    f".{_DUCK}",
    ".db",
    ".parquet",
    ".csv",
    ".pyc",
    ".log",
}


def forbidden_python(source: bytes) -> bool:
    """Find banned imports and transpile references that a text scan can miss."""
    try:
        nodes = list(ast.walk(ast.parse(source)))
    except (SyntaxError, ValueError):
        return True  # What cannot be parsed cannot be cleared.
    imported: list[str] = []
    sqlglot_names = {"sqlglot"}
    for node in nodes:
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
            sqlglot_names |= {
                alias.asname
                for alias in node.names
                if alias.name == "sqlglot" and alias.asname
            }
        elif isinstance(node, ast.ImportFrom):
            imported += [f"{node.module or ''}.{alias.name}" for alias in node.names]
    if any(
        FORBIDDEN_ENGINE_TEXT.search(name.encode())
        or name in {"sqlglot.transpile", "sqlglot.*"}
        for name in imported
    ):
        return True
    return any(
        isinstance(node, ast.Attribute)
        and node.attr == "transpile"
        and isinstance(node.value, ast.Name)
        and node.value.id in sqlglot_names
        for node in nodes
    )


# The one place where tests retarget a catalog to another dialect.
DIALECT_HELPER = PurePosixPath("tests/dialects.py")


def _swaps_dialect(node: ast.AST) -> bool:
    """Whether the node holds ``{**catalog.raw, "dialect": ...}``."""
    return any(
        isinstance(item, ast.Dict)
        and any(
            key is None and isinstance(value, ast.Attribute) and value.attr == "raw"
            for key, value in zip(item.keys, item.values)
        )
        and any(
            isinstance(key, ast.Constant) and key.value == "dialect"
            for key in item.keys
        )
        for item in ast.walk(node)
    )


def duplicates_dialect_helper(source: bytes) -> bool:
    """Find functions that hand back a retargeted catalog, as the shared helper does.

    Fixtures and swaps that stay inside one test are not helpers.
    """
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if node.name.strip("_") == "in_dialect":
            return True
        if any("fixture" in ast.unparse(item) for item in node.decorator_list):
            continue
        returns_catalog = node.returns is not None and (
            "SemanticCatalog" in ast.unparse(node.returns)
        )
        if (returns_catalog and _swaps_dialect(node)) or any(
            isinstance(item, ast.Return) and _swaps_dialect(item)
            for item in ast.walk(node)
        ):
            return True
    return False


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
            or any(suffix.lower() in FORBIDDEN_SUFFIXES for suffix in path.suffixes)
            or ".sqlite" in path.name.lower()  # *.sqlite*, sidecar files included
        ):
            failures.append(str(path))
            continue
        blob = git("cat-file", "blob", oid)
        if (
            b"\0" in blob
            or any(
                pattern.search(blob)
                for pattern in (
                    SECRET,
                    PRIVATE_PATH,
                    PRIVATE_HOST,
                    FORBIDDEN_ENGINE_TEXT,
                    WAREHOUSE_ENDPOINT,
                )
            )
            or (path.suffix.lower() == ".py" and forbidden_python(blob))
            or (
                path.suffix.lower() == ".py"
                and path.parts[0] == "tests"
                and path != DIALECT_HELPER
                and duplicates_dialect_helper(blob)
            )
        ):
            failures.append(str(path))
    if failures:
        print("Repository hygiene failed for", ", ".join(failures))
        return 1
    print("Repository hygiene passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
