"""Load validated, local SQL examples for an offline planner."""

import re
from pathlib import Path
from typing import Literal

import duckdb

from ..domain.errors import AnalysisError
from ..domain.models import StrictModel
from ..semantic.catalog import SemanticCatalog
from .gate_models import RawSqlDraft
from .safety import build_raw_query, check_query_runtime


class ExemplarMetadata(StrictModel):
    id: str
    title: str
    intent: Literal["summary", "trend", "breakdown", "period_compare", "custom"]
    metrics: list[str]
    dimensions: list[str]
    tables: list[str]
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
        if key in {"tables", "metrics", "dimensions"}:
            fields[key] = [item.strip() for item in value.split(",")] if value else []
        else:
            fields[key] = value.strip()
    metadata = ExemplarMetadata.model_validate(fields)
    if metadata.id != path.stem or not re.fullmatch(r"[a-z0-9_]+", metadata.id):
        raise ValueError("Invalid exemplar id")
    return metadata, "\n".join(lines[end + 1 :]).strip()


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


class ExemplarStore:
    def __init__(self, exemplars: list[Exemplar]) -> None:
        self.exemplars = tuple(exemplars)

    @classmethod
    def load(
        cls,
        directory: Path,
        catalog: SemanticCatalog,
        conn: duckdb.DuckDBPyConnection | None = None,
    ) -> "ExemplarStore":
        result = []
        try:
            for path in sorted(directory.glob("*.sql")):
                metadata, sql = _read(path)
                query = build_raw_query(RawSqlDraft(sql=sql), catalog)
                if set(metadata.tables) != set(query.referenced_tables):
                    raise ValueError("Declared tables disagree with query")
                if (
                    conn is not None
                    and not check_query_runtime(query, catalog, conn).passed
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
        except (ValueError, OSError, duckdb.Error) as error:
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
