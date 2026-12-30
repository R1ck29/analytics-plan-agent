import copy
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from recorded import REMOVED_ENGINE

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import (
    AnalysisArtifact,
    AnalysisRequest,
    CompiledQuery,
)
from analytics_plan_agent.execution import ExecutionMode
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_models import (
    BoundaryCheckResult,
    ColumnType,
    ExplainPlanSummary,
    GateLayer,
    GateMode,
    GateReasonCode,
    GateRejection,
    GrainKey,
    TypedGrain,
    WarehouseType,
)


def test_exact_types_and_grain(catalog: SemanticCatalog) -> None:
    amount = catalog.column_type("fact_transactions", "amount_usd")
    assert ColumnType.parse("decimal(12, 2)") == amount
    assert amount.kind == WarehouseType.DECIMAL
    grain = TypedGrain(
        frozenset({GrainKey("k", "col:amount_usd", amount)}), {"k": amount}
    )
    assert grain.key_signature() == {("col:amount_usd", "DECIMAL(12,2)")}


@pytest.mark.parametrize("name", ["DECIMAL", "DECIMAL(2,3)", "DECIMAL(39,0)", "STRUCT"])
def test_invalid_types(name: str) -> None:
    with pytest.raises(ValueError):
        ColumnType.parse(name)


def test_artifact_round_trip() -> None:
    rejection = GateRejection(
        layer=GateLayer.L4_DENY_DEFAULT,
        reason_code=GateReasonCode.UNCLASSIFIABLE_GRAIN,
        message="Unsupported key",
    )
    artifact = AnalysisArtifact(
        run_id="sample",
        status="failed",
        gate_rejection=rejection,
        request=AnalysisRequest(
            question="Payment totals", as_of_date=date(2026, 6, 30)
        ),
    )
    assert AnalysisArtifact.model_validate_json(artifact.model_dump_json()) == artifact


def test_warehouse_enums_have_only_the_contract_values() -> None:
    assert {d.value for d in SqlDialect} == {"trino", "hive", "databricks"}
    assert {t.value for t in WarehouseType} == {
        "INTEGER",
        "BIGINT",
        "DOUBLE",
        "FLOAT",
        "DECIMAL",
        "VARCHAR",
        "BOOLEAN",
        "DATE",
        "TIMESTAMP",
    }
    assert GateMode("internal_control") is GateMode.INTERNAL_CONTROL
    assert {
        "UNSUPPORTED_DIALECT",
        "FORBIDDEN_FUNCTION",
        "IMPLICIT_INTEGER_DIVISION",
    } <= set(GateReasonCode)


@pytest.mark.parametrize("dialect", list(SqlDialect))
@pytest.mark.parametrize(
    ("name", "kind", "raw"),
    [
        ("STRING", WarehouseType.VARCHAR, "VARCHAR"),
        ("INT", WarehouseType.INTEGER, "INTEGER"),
        ("LONG", WarehouseType.BIGINT, "BIGINT"),
        ("REAL", WarehouseType.FLOAT, "FLOAT"),
        (" double  precision ", WarehouseType.DOUBLE, "DOUBLE"),
        ("decimal(12, 2)", WarehouseType.DECIMAL, "DECIMAL(12,2)"),
        ("DECIMAL(38,38)", WarehouseType.DECIMAL, "DECIMAL(38,38)"),
        *((t.value, t, t.value) for t in WarehouseType if t != "DECIMAL"),
    ],
)
def test_warehouse_type_normalization(
    dialect: SqlDialect, name: str, kind: WarehouseType, raw: str
) -> None:
    parsed = ColumnType.parse(name, dialect=dialect)
    assert parsed.kind is kind
    assert parsed.raw == raw


@pytest.mark.parametrize("dialect", list(SqlDialect))
@pytest.mark.parametrize(
    "name",
    [
        "",
        "HUGEINT",
        "DECIMAL",
        "DECIMAL(2,3)",
        "DECIMAL(39,0)",
        "DECIMAL(0,0)",
        "ARRAY<INT>",
        "TIMESTAMP WITH TIME ZONE",
        "VARCHAR()",
        "VARCHAR(MAX)",
        "CHAR(3)",
    ],
)
def test_unsupported_warehouse_types(dialect: SqlDialect, name: str) -> None:
    with pytest.raises(ValueError):
        ColumnType.parse(name, dialect=dialect)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("STRING", "VARCHAR"),
        ("INT", "INTEGER"),
        ("LONG", "BIGINT"),
        ("REAL", "FLOAT"),
        # Trino types a string literal by its length; the bound changes no value.
        ("varchar(7)", "VARCHAR"),
        ("VARCHAR( 9 )", "VARCHAR"),
    ],
)
def test_aliases_are_normalized_without_a_dialect(name: str, raw: str) -> None:
    assert ColumnType.parse(name).raw == raw


def test_the_removed_engine_is_not_a_warehouse() -> None:
    with pytest.raises(ValueError):
        ColumnType.parse("HUGEINT")
    with pytest.raises(ValueError):
        ColumnType.parse("INTEGER", dialect=REMOVED_ENGINE)  # type: ignore[arg-type]


def test_explain_summary_requires_the_plan_flags() -> None:
    summary = ExplainPlanSummary(
        has_cross_join=False, has_nested_loop_join=False, has_implicit_join_cast=False
    )
    assert summary.unfiltered_fact_tables == []
    assert summary.estimated_scan_bytes is None
    assert summary.estimated_scan_rows is None
    with pytest.raises(ValidationError):
        ExplainPlanSummary.model_validate({"has_cross_join": False})


@pytest.mark.parametrize(("passed", "reasons"), [(True, ["EXPIRED"]), (False, [])])
def test_boundary_result_cannot_contradict_itself(
    passed: bool, reasons: list[str]
) -> None:
    with pytest.raises(ValidationError):
        BoundaryCheckResult(passed=passed, unverified_reasons=reasons)
    assert BoundaryCheckResult(passed=not passed, unverified_reasons=reasons)


def test_artifact_records_the_boundary_and_reads_older_manifests() -> None:
    request = AnalysisRequest(question="Payment totals", as_of_date=date(2026, 6, 30))
    artifact = AnalysisArtifact(run_id="sample", status="planned", request=request)
    assert artifact.execution_mode is ExecutionMode.PLAN_ONLY
    assert artifact.boundary_unverified_reasons == []
    older = artifact.model_dump(
        mode="json", exclude={"execution_mode", "boundary_unverified_reasons"}
    )
    assert AnalysisArtifact.model_validate(older) == artifact
    noted = artifact.model_copy(
        update={"boundary_unverified_reasons": ["ATTESTATION_MISSING"]}
    )
    assert AnalysisArtifact.model_validate_json(noted.model_dump_json()) == noted


def test_compiled_query_accepts_only_warehouse_dialects() -> None:
    fields = {
        "sql_template": "SELECT 1",
        "params": [],
        "referenced_tables": [],
        "output_columns": ["one"],
        "estimated_max_rows": 1,
        "semantic_version": "v1",
        "query_fingerprint": "q1",
    }
    assert CompiledQuery.model_validate(fields).dialect is SqlDialect.TRINO
    hive = CompiledQuery.model_validate(fields | {"dialect": "hive"})
    assert hive.dialect is SqlDialect.HIVE
    for unsupported in (REMOVED_ENGINE, "postgres"):
        with pytest.raises(ValidationError):
            CompiledQuery.model_validate(fields | {"dialect": unsupported})


def _load(tmp_path: Path, raw: dict[str, Any]) -> SemanticCatalog:
    path = tmp_path / "semantic.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return SemanticCatalog.load(path)


@pytest.mark.parametrize("dialect", list(SqlDialect))
def test_catalog_loads_in_every_dialect(
    tmp_path: Path, catalog: SemanticCatalog, dialect: SqlDialect
) -> None:
    loaded = _load(tmp_path, {**catalog.raw, "dialect": dialect.value})
    assert loaded.dialect is dialect


def test_checked_in_catalog_defaults(catalog: SemanticCatalog) -> None:
    policies = catalog.raw["policies"]
    assert catalog.dialect is SqlDialect.TRINO
    assert policies["max_scan_bytes"] == 50 * 1024**3
    assert policies["default_execution_mode"] == "plan_only"
    assert "runtime_memory_limit_mb" not in policies


def _set_template(
    raw: dict[str, Any], dialect: str, template: str, unit: str = "month"
) -> None:
    raw["dimensions"][unit]["expression_templates"][dialect] = template


INVALID_CATALOGS: dict[str, Callable[[dict[str, Any]], object]] = {
    "removed-engine": lambda raw: raw.update(dialect=REMOVED_ENGINE),
    "no-dialect": lambda raw: raw.pop("dialect"),
    "missing-template": lambda raw: raw["dimensions"]["month"][
        "expression_templates"
    ].pop("hive"),
    "extra-template": lambda raw: _set_template(
        raw, REMOVED_ENGINE, "DATE_TRUNC('month', {date_col})"
    ),
    # SQLGlot parses DATE_TRUNC in Hive, which has no such function.
    "hive-date-trunc": lambda raw: _set_template(
        raw, "hive", "CAST(DATE_TRUNC('month', {date_col}) AS DATE)"
    ),
    "trino-trunc": lambda raw: _set_template(raw, "trino", "TRUNC({date_col}, 'MM')"),
    "side-effect": lambda raw: _set_template(
        raw, "hive", "CAST(REFLECT('java.lang.System', 'exit', {date_col}) AS DATE)"
    ),
    # Each of these is valid SQL that would silently aggregate by another period.
    "daily-week": lambda raw: _set_template(
        raw, "trino", "CAST({date_col} AS DATE)", "week"
    ),
    "month-as-week": lambda raw: _set_template(
        raw, "databricks", "DATE_TRUNC('month', {date_col})", "week"
    ),
    "tuesday-week": lambda raw: _set_template(
        raw,
        "hive",
        raw["dimensions"]["week"]["expression_templates"]["hive"].replace(
            "1970-01-05", "1970-01-06"
        ),
        "week",
    ),
    "string-month": lambda raw: _set_template(raw, "hive", "TRUNC({date_col}, 'MM')"),
    "positional-field": lambda raw: _set_template(
        raw, "trino", "DATE_TRUNC('month', {})"
    ),
    "unknown-field": lambda raw: _set_template(
        raw, "trino", "DATE_TRUNC('month', {other})"
    ),
    "scan-cap": lambda raw: raw["policies"].update(max_scan_bytes=50 * 1024**3 + 1),
    "no-scan-cap": lambda raw: raw["policies"].pop("max_scan_bytes"),
    "auto-execution": lambda raw: raw["policies"].update(
        default_execution_mode="auto_exec_enabled"
    ),
}


@pytest.mark.parametrize("case", INVALID_CATALOGS)
def test_invalid_catalogs_fail_closed(
    tmp_path: Path, catalog: SemanticCatalog, case: str
) -> None:
    raw = copy.deepcopy(catalog.raw)
    INVALID_CATALOGS[case](raw)
    with pytest.raises(AnalysisError, match="CATALOG_INVALID"):
        _load(tmp_path, raw)


def test_a_template_may_cast_its_bucket_to_a_date(
    tmp_path: Path, catalog: SemanticCatalog
) -> None:
    raw = copy.deepcopy(catalog.raw)
    template = "CAST(DATE_TRUNC('month', {date_col}) AS DATE)"
    _set_template(raw, "databricks", template)
    assert _load(tmp_path, raw).raw == raw
