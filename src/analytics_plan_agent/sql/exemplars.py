"""Load validated, local SQL examples for an offline planner."""

import re
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..domain.errors import AnalysisError
from ..domain.models import StrictModel
from ..execution.executor import WarehouseExecutor
from ..semantic.catalog import SemanticCatalog
from .dialects import SqlDialect
from .gate_models import RawSqlDraft
from .safety import build_raw_query, check_query_runtime


class ExemplarMetadata(StrictModel):
    id: str
    title: str
    intent: Literal["summary", "trend", "breakdown", "period_compare", "custom"]
    metrics: list[str]
    dimensions: list[str]
    tables: list[str]
    dialects: list[SqlDialect] = Field(default=list(SqlDialect), min_length=1)
    notes: str


class Exemplar(StrictModel):
    metadata: ExemplarMetadata
    sql: str
    source_path: str
    query_fingerprint: str


class ExemplarSummary(ExemplarMetadata):
    sql: str


def _read(path: Path) -> tuple[ExemplarMetadata, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    end = lines.index("-- ---")
    fields: dict[str, str | list[str]] = {}
    for line in lines[:end]:
        field = re.fullmatch(r"-- @([a-z]+):[ ]*(.*)", line)
        if not field or field[1] in fields:
            raise ValueError("Invalid metadata field")
        key, value = field.groups()
        if key in {"tables", "metrics", "dimensions", "dialects"}:
            fields[key] = [item.strip() for item in value.split(",")] if value else []
        else:
            fields[key] = value.strip()
    metadata = ExemplarMetadata.model_validate(fields)
    if metadata.id != path.stem or not re.fullmatch(r"[a-z0-9_]+", metadata.id):
        raise ValueError("Invalid exemplar id")
    return metadata, "\n".join(lines[end + 1 :]).strip()


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


def _may_probe(executor: WarehouseExecutor, catalog: SemanticCatalog) -> bool:
    """Whether the boundary proves that automatic execution is safe right now."""
    boundary = executor.boundary
    return boundary.can_auto_execute(
        catalog_dialect=catalog.dialect,
        executor_dialect=executor.dialect,
        current_policy_fingerprint=boundary.limits.policy_fingerprint(
            catalog.dialect, catalog.fingerprint
        ),
        verifier=executor.attestation_verifier,
    )


class ExemplarStore:
    def __init__(self, exemplars: list[Exemplar]) -> None:
        self.exemplars = tuple(exemplars)

    @classmethod
    def load(
        cls,
        directory: Path,
        catalog: SemanticCatalog,
        executor: WarehouseExecutor | None = None,
    ) -> "ExemplarStore":
        """Validate the exemplars written for the catalog's dialect.

        The static gate checks all of them. The runtime guard needs an executor
        whose boundary allows automatic execution; without one it is skipped.
        """
        result = []
        try:
            probed = executor if executor and _may_probe(executor, catalog) else None
            for path in sorted(directory.glob("*.sql")):
                metadata, sql = _read(path)
                if catalog.dialect not in metadata.dialects:
                    continue
                query = build_raw_query(RawSqlDraft(sql=sql), catalog)
                if set(metadata.tables) != set(query.referenced_tables):
                    raise ValueError("Declared tables disagree with query")
                if (
                    probed is not None
                    and not check_query_runtime(query, catalog, probed).passed
                ):
                    raise ValueError("Runtime guard rejected query")
                result.append(
                    Exemplar(
                        metadata=metadata,
                        sql=sql,
                        source_path=path.name,
                        query_fingerprint=query.query_fingerprint,
                    )
                )
            # ID equality with the filename makes duplicates in one directory impossible.
            if not result:
                raise ValueError("No SQL exemplars found")
        except (ValueError, OSError) as error:
            raise AnalysisError("EXEMPLAR_INVALID", str(error)) from error
        return cls(result)

    def select(self, question: str, *, limit: int = 3) -> list[ExemplarSummary]:
        terms = _tokens(question)

        def rank(example: Exemplar) -> tuple[int, str]:
            item = example.metadata
            content = " ".join(
                [item.title, *item.metrics, *item.dimensions, item.notes]
            )
            return -len(terms & _tokens(content)), item.id

        return [
            ExemplarSummary(**entry.metadata.model_dump(), sql=entry.sql)
            for entry in sorted(self.exemplars, key=rank)[: max(0, limit)]
        ]
