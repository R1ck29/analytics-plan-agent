"""The hygiene gate rejects private paths, local engines and internal endpoints."""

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
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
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
        {
            "check_repo_hygiene.py": source,
            "test_repo_hygiene.py": Path(__file__).read_text(encoding="utf-8"),
            "readme.md": "Run from ./data/home/.\n",
        },
    )
    assert (result.returncode, result.stdout.strip()) == (
        0,
        "Repository hygiene passed.",
    )


def assert_rejected(tmp_path: Path, name: str, text: str) -> None:
    result = hygiene(tmp_path, {"clean.md": "Synthetic.\n", name: text})
    assert (result.returncode, result.stdout.strip()) == (
        1,
        f"Repository hygiene failed for {name}",
    )


DUCK = "duck" + "db"
SQLITE = "sqlite" + "3"
PYSQ = "pysq" + "lite"
WRAPPER = "ap" + "sw"
FRAMES = "pol" + "ars"
FUSION = "data" + "fusion"
EMBEDDED = "ch" + "db"
EXECUTOR = "sqlglot" + ".executor"
WORDS = [DUCK, EXECUTOR, SQLITE, PYSQ, WRAPPER, FRAMES, FUSION, EMBEDDED]


@needs_git
@pytest.mark.parametrize("word", WORDS + [word.upper() for word in WORDS])
def test_forbidden_engine_text_is_flagged(tmp_path: Path, word: str) -> None:
    assert_rejected(tmp_path, "leak.toml", f'dependency = "{word}>=1"\n')


@needs_git
@pytest.mark.parametrize(
    "suffix",
    [
        f".{DUCK}",
        ".db",
        ".sqlite",
        f".{SQLITE}",
        ".parquet",
        ".csv",
        ".pyc",
        ".log",
        ".CSV",
        ".csv.gz",
    ],
)
def test_forbidden_extension_is_flagged(tmp_path: Path, suffix: str) -> None:
    assert_rejected(tmp_path, f"sample{suffix}", "Synthetic.\n")


@needs_git
@pytest.mark.parametrize(
    "name",
    [
        "sample.sqlite-wal",
        "sample.sqlite-shm",
        f"sample.{SQLITE}-journal",
        "sample.SQLite-WAL",
        "sample.sqlite.bak",
        ".sqlite-wal",
    ],
)
def test_any_sqlite_extension_is_flagged(tmp_path: Path, name: str) -> None:
    assert_rejected(tmp_path, name, "")


def wide(name: str) -> str:
    """Full-width spelling: Python reads it as `name`, a byte scan does not."""
    return "".join(chr(ord(char) + 0xFEE0) for char in name)


@needs_git
@pytest.mark.parametrize(
    "source",
    [
        *(
            f"import {wide(name)}\n"
            for name in (DUCK, WRAPPER, FRAMES, FUSION, EMBEDDED)
        ),
        *(f"import {wide(PYSQ)}{tail}\n" for tail in ("", "3")),
        f"import {wide('sqlite')}3 as engine\n",
        f"import {wide(FRAMES)}.io\n",
        f"from {wide(FUSION)}.common import Table\n",
        f"from . import {wide(DUCK)}\n",
        f"from .{wide(EMBEDDED)} import session\n",
        f"def load():\n    from ..vendor.{wide(FRAMES)} import frame\n",
        "from sqlglot import executor\n",
        "from sqlglot import (\n    executor as runner,\n)\n",
        "from .vendor.sqlglot import executor\n",
        f"import sqlglot.{wide('executor')}\n",
    ],
)
def test_forbidden_import_is_flagged(tmp_path: Path, source: str) -> None:
    assert_rejected(tmp_path, "module.py", source)


@needs_git
@pytest.mark.parametrize(
    "source",
    [
        'import sqlglot\nsqlglot.transpile("select 1")\n',
        'import sqlglot as sg\nsg.transpile("select 1")\n',
        'import sqlglot.expressions\nsqlglot.transpile("select 1")\n',
        'from sqlglot import transpile\ntranspile("select 1")\n',
        'from sqlglot import transpile as convert\nconvert("select 1")\n',
        'from sqlglot import *\ntranspile("select 1")\n',
        'import sqlglot\nconvert = sqlglot.transpile\nconvert("select 1")\n',
        'import sqlglot as sg\nrun(sg.transpile, "select 1")\n',
    ],
)
def test_sqlglot_transpile_is_flagged(tmp_path: Path, source: str) -> None:
    assert_rejected(tmp_path, "module.py", source)


@needs_git
def test_unparsable_python_fails_closed(tmp_path: Path) -> None:
    assert_rejected(tmp_path, "module.py", "def broken(:\n")


JDBC, BRICKS = "jd" + "bc:", "data" + "bricks"


@needs_git
@pytest.mark.parametrize(
    "url",
    [
        f"{JDBC}hive2://warehouse.example:10000/default",
        f"{JDBC}trino://warehouse.example:443/hive",
        f"{JDBC.upper()}TRINO://warehouse.example",
        f"{JDBC}{BRICKS}://warehouse.example",
        f"{JDBC}spark://warehouse.example",
        f"https://dbc-a1b2.cloud.{BRICKS}.com/sql/1.0",
        f"host: team.gcp.{BRICKS}.com",
        f"host: adb-123.4.azure{BRICKS}.net",
    ],
)
def test_warehouse_endpoint_url_is_flagged(tmp_path: Path, url: str) -> None:
    assert_rejected(tmp_path, "leak.yaml", url + "\n")


@needs_git
def test_permitted_lookalikes_pass(tmp_path: Path) -> None:
    result = hygiene(
        tmp_path,
        {
            "ignore.txt": "*.sqlite*\n",
            "module.py": (
                "import sqlglot\n"
                "from .executor import run\n"
                "from package.execution.executor import Executor\n"
                'sqlglot.parse_one("select 1")\n'
            ),
        },
    )
    assert (result.returncode, result.stdout.strip()) == (
        0,
        "Repository hygiene passed.",
    )


SWAP = '{**catalog.raw, "dialect": dialect.value}'
HELPER = f"def in_dialect(catalog, dialect):\n    return replace(catalog, raw={SWAP})\n"


@needs_git
@pytest.mark.parametrize(
    "source",
    [
        HELPER,
        HELPER.replace("in_dialect", "_in_dialect"),
        HELPER.replace("in_dialect", "retarget"),
        "def in_dialect(catalog, dialect):\n    return swap(catalog, dialect)\n",
        f"def retarget(catalog, dialect):\n    return SemanticCatalog({SWAP})\n",
        (
            "def retarget(catalog, dialect) -> SemanticCatalog:\n"
            f"    target = SemanticCatalog({SWAP})\n    return target\n"
        ),
    ],
)
def test_duplicate_dialect_helper_is_flagged(tmp_path: Path, source: str) -> None:
    assert_rejected(tmp_path, "tests/unit/test_module.py", source)


@needs_git
@pytest.mark.parametrize(
    "swap",
    [
        "dict(catalog.raw, dialect=dialect.value)",
        "dict(**catalog.raw, dialect=dialect.value)",
        'dict(catalog.raw, **{"dialect": dialect.value})',
        'catalog.raw | {"dialect": dialect.value}',
        "catalog.raw | dict(dialect=dialect.value)",
    ],
)
def test_equivalent_dialect_swap_is_flagged(tmp_path: Path, swap: str) -> None:
    source = (
        f"def retarget(catalog, dialect):\n    return replace(catalog, raw={swap})\n"
    )
    assert_rejected(tmp_path, "tests/unit/test_module.py", source)


@needs_git
@pytest.mark.parametrize(
    "body",
    [
        f"target = replace(catalog, raw={SWAP})\n    return target",
        f"target: Any = SemanticCatalog({SWAP})\n    return target",
        f"raw = {SWAP}\n    return replace(catalog, raw=raw)",
        f"raw = {SWAP}\n    target = SemanticCatalog(raw)\n    return target",
        (
            'raw = dict(catalog.raw)\n    raw["dialect"] = dialect.value\n'
            "    return dataclasses.replace(catalog, raw=raw)"
        ),
    ],
)
def test_dialect_swap_returned_through_a_local_is_flagged(
    tmp_path: Path, body: str
) -> None:
    source = f"def retarget(catalog, dialect):\n    {body}\n"
    assert_rejected(tmp_path, "tests/unit/test_module.py", source)


@needs_git
def test_shared_dialect_helper_and_its_uses_pass(tmp_path: Path) -> None:
    result = hygiene(
        tmp_path,
        {
            "tests/dialects.py": HELPER,
            "tests/test_module.py": (
                "from dialects import in_dialect\n"
                "@pytest.fixture(params=list(SqlDialect))\n"
                "def target(request, catalog) -> SemanticCatalog:\n"
                "    return in_dialect(catalog, request.param)\n"
                "def test_inline(catalog, dialect) -> None:\n"
                f"    target = replace(catalog, raw={SWAP})\n"
                "def tables(catalog) -> SemanticCatalog:\n"
                '    return replace(catalog, raw={**catalog.raw, "tables": {}})\n'
                "def limited(catalog, policies):\n"
                "    target = replace(catalog, raw=dict(catalog.raw, policies=policies))\n"
                "    return target\n"
                "def verdict(catalog, dialect, sql):\n"
                f"    target = replace(catalog, raw={SWAP})\n"
                "    outcome = rejection(sql, target)\n"
                "    return outcome or rejection(sql.lower(), target)\n"
                "def draft(dialect):\n"
                "    options = dict(dialect=dialect.value)\n"
                "    return options\n"
            ),
        },
    )
    assert (result.returncode, result.stdout.strip()) == (
        0,
        "Repository hygiene passed.",
    )


@needs_git
@pytest.mark.parametrize(
    "source",
    [
        "@pytest.fixture\ndef catalog(): ...\n",
        '@pytest.fixture(scope="module")\ndef catalog(): ...\n',
        "@fixture\ndef catalog(): ...\n",
        '@pytest.fixture(name="catalog")\ndef load(): ...\n',
        "@pytest.fixture(params=None)\ndef catalog(): ...\n",
        "@pytest.fixture(name=None)\ndef catalog(): ...\n",
        "class TestPlans:\n    @pytest.fixture\n    def catalog(self): ...\n",
    ],
)
@pytest.mark.parametrize("name", ["tests/unit/test_x.py", "tests/unit/conftest.py"])
def test_duplicate_catalog_fixture_is_flagged(
    tmp_path: Path, name: str, source: str
) -> None:
    assert_rejected(tmp_path, name, source)


@needs_git
def test_shared_and_parametrized_catalog_fixtures_pass(tmp_path: Path) -> None:
    result = hygiene(
        tmp_path,
        {
            "tests/conftest.py": "@pytest.fixture\ndef catalog(): ...\n",
            "tests/test_dialects.py": (
                "@pytest.fixture(params=DIALECTS)\ndef catalog(request): ...\n"
            ),
            "tests/test_other.py": (
                "@pytest.fixture\ndef hive_catalog(catalog): ...\ndef catalog(): ...\n"
            ),
        },
    )
    assert (result.returncode, result.stdout.strip()) == (
        0,
        "Repository hygiene passed.",
    )
