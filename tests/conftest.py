import pytest
from recorded import Session, warehouse

from analytics_plan_agent.config import resource
from analytics_plan_agent.execution.fixtures import (
    FixtureMetadataProvider,
    FixtureWarehouseExecutor,
)
from analytics_plan_agent.semantic.catalog import SemanticCatalog


@pytest.fixture(scope="session")
def catalog() -> SemanticCatalog:
    return SemanticCatalog.load(resource("configs/semantic.yaml"))


@pytest.fixture
def fixture_executor(catalog: SemanticCatalog) -> FixtureWarehouseExecutor:
    """Replays approved queries only, like the evaluation."""
    return warehouse(catalog)


@pytest.fixture
def session(catalog: SemanticCatalog) -> Session:
    """Also answers the guard and the inspector without an approval."""
    return Session(catalog)


@pytest.fixture(scope="session")
def fixture_metadata() -> FixtureMetadataProvider:
    return FixtureMetadataProvider.load(resource("data/evals/schema_snapshot.json"))
