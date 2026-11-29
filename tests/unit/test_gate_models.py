from datetime import date

import pytest

from analytics_plan_agent.domain.models import AnalysisArtifact, AnalysisRequest
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.gate_models import (
    ColumnType,
    DuckDBType,
    GateLayer,
    GateReasonCode,
    GateRejection,
    GrainKey,
    TypedGrain,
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
