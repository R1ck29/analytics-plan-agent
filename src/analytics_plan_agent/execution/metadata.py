"""Warehouse schema metadata contract, independent of any database driver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from ..domain.parameters import StrictModel
from ..sql.dialects import SqlDialect

# The catalog imports domain.models, which imports this package.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..semantic.catalog import SemanticCatalog


class ColumnMetadata(StrictModel):
    name: str
    sql_type: str
    nullable: bool


class SchemaMetadataProvider(Protocol):
    @property
    def dialect(self) -> SqlDialect: ...
    def list_table_columns(
        self, tables: Sequence[str]
    ) -> dict[str, list[ColumnMetadata]]: ...
    def verify_catalog_schema(self, catalog: SemanticCatalog) -> None: ...
