"""SQL dialects of the supported warehouses."""

from enum import StrEnum


class SqlDialect(StrEnum):
    TRINO = "trino"
    HIVE = "hive"
    DATABRICKS = "databricks"
