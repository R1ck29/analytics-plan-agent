"""Local paths for a source checkout or an installed application."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from .execution.boundary import ExecutionMode
from .sql.dialects import SqlDialect


def resource(relative: str) -> Path:
    package = Path(__file__).resolve().parent
    for base in (package / "resources", package.parents[1], Path.cwd()):
        path = base / relative
        if path.exists():
            return path
    return Path(relative)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ANALYTICS_")
    # The warehouse that plans are written for; it must match the catalog.
    dialect: SqlDialect = SqlDialect.TRINO
    root: Path = Path("artifacts")
    # No setting can enable execution: that takes an executor with a proven boundary.
    execution_mode: Literal[ExecutionMode.PLAN_ONLY] = ExecutionMode.PLAN_ONLY
