"""The one helper that retargets a catalog to another dialect for the tests."""

from dataclasses import replace

from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.dialects import SqlDialect


def in_dialect(catalog: SemanticCatalog, dialect: SqlDialect) -> SemanticCatalog:
    """Copy the catalog with only its dialect changed."""
    return replace(catalog, raw={**catalog.raw, "dialect": dialect.value})
