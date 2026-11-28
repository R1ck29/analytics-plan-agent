from pathlib import Path

import pytest

from analytics_plan_agent.config import resource
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.synthetic import generate_database


@pytest.fixture(scope="session")
def small_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("dataset") / "small.duckdb"
    generate_database(path)
    return path


@pytest.fixture(scope="session")
def catalog() -> SemanticCatalog:
    return SemanticCatalog.load(resource("configs/semantic.yaml"))
