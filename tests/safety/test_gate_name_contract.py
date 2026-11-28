"""Case-insensitive names must stay unambiguous before building schema maps."""

import pytest
from sqlglot import exp

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql.gate_l2 import analyze_grains
from analytics_plan_agent.sql.gate_models import RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query


@pytest.mark.parametrize("nested", [False, True], ids=["outer", "unjoined_cte"])
def test_duplicate_stated_outputs_rejected(
    catalog: SemanticCatalog, nested: bool
) -> None:
    outputs = "SELECT 1 AS Metric, 2 AS METRIC"
    sql = f"WITH a AS ({outputs}) SELECT a.Metric FROM a" if nested else outputs
    with pytest.raises(AnalysisError) as err:
        build_raw_query(RawSqlDraft(sql=sql + " LIMIT 1"), catalog)
    assert err.value.rejection
    assert err.value.rejection.sub_reason == "DUPLICATE_CTE_ALIAS"


@pytest.mark.parametrize("name", ["TOTALS", "<ROOT>", "DIM_MERCHANTS"])
def test_grain_scope_names_cannot_overwrite_bindings(
    catalog: SemanticCatalog, name: str
) -> None:
    tree = exp.select("1").with_("totals", as_=exp.select("1"))
    tree = tree.with_(exp.to_identifier(name, quoted=True), as_=exp.select("2"))
    with pytest.raises(AnalysisError) as err:
        analyze_grains(tree, catalog, [])
    assert err.value.details == "UNAPPROVED_RELATION"


def test_distinct_cte_and_output_names_preserve_spelling(
    catalog: SemanticCatalog,
) -> None:
    query = build_raw_query(
        RawSqlDraft(
            sql="WITH a AS (SELECT 1 AS Metric, 2 AS Other), "
            "b AS (SELECT a.Metric, a.Other FROM a) SELECT b.Metric, b.Other FROM b LIMIT 1"
        ),
        catalog,
    )
    assert query.output_columns == ["Metric", "Other"]
