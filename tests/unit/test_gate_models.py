from datetime import date

import pytest
from pydantic import ValidationError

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
    DuckDBType,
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
    assert amount.kind == DuckDBType.DECIMAL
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
        t.value for t in DuckDBType if t is not DuckDBType.HUGEINT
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
    ],
)
def test_unsupported_warehouse_types(dialect: SqlDialect, name: str) -> None:
    with pytest.raises(ValueError):
        ColumnType.parse(name, dialect=dialect)


@pytest.mark.parametrize("name", ["STRING", "INT", "LONG", "REAL"])
def test_warehouse_aliases_do_not_change_duckdb_parsing(name: str) -> None:
    with pytest.raises(ValueError):
        ColumnType.parse(name)
    assert ColumnType.parse("HUGEINT").kind is DuckDBType.HUGEINT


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


def test_compiled_query_keeps_duckdb_until_the_dialect_switch() -> None:
    fields = {
        "sql_template": "SELECT 1",
        "params": [],
        "referenced_tables": [],
        "output_columns": ["one"],
        "estimated_max_rows": 1,
        "semantic_version": "v1",
        "query_fingerprint": "q1",
    }
    assert CompiledQuery.model_validate(fields).dialect == "duckdb"
    hive = CompiledQuery.model_validate(fields | {"dialect": "hive"})
    assert hive.dialect is SqlDialect.HIVE
    with pytest.raises(ValidationError):
        CompiledQuery.model_validate(fields | {"dialect": "postgres"})
