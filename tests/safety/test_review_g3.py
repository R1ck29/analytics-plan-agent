"""Gate v2 G3 cross-family review repros, pinned verbatim, plus their siblings.

The G3 class: in DuckDB's FROM-first syntax SQLGlot attaches every join to the
leading Table rather than to the SELECT, so each analyzer reading
``select.args["joins"]`` saw no join at all. Each repro passed the static and
runtime gates and executed before its fix.
"""

import pytest
import sqlglot
from sqlglot import exp
from test_review_g2 import BUILDS, Build, compiled, db, refused_in, rejection

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.execution.duckdb_executor import DuckDBExecutor
from analytics_plan_agent.semantic.catalog import SemanticCatalog
from analytics_plan_agent.sql import gate_l2, gate_l3
from analytics_plan_agent.sql.dialects import SqlDialect
from analytics_plan_agent.sql.gate_models import GateRejection, RawSqlDraft
from analytics_plan_agent.sql.safety import build_raw_query, check_query_static

__all__ = ["db"]  # The snapshot fixture, shared with the G2 suite.

DETACHED = ("UNSAFE_JOIN", "L1")

# BLOCKER, repro 1, verbatim: a FROM-first CTE x CTE join on half the grain
# doubled every count.
REPRO_1 = """WITH a AS (
  SELECT f.channel AS ch, f.region AS reg, COUNT(1) AS n
  FROM fact_transactions AS f
  WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  GROUP BY 1, 2 HAVING COUNT(DISTINCT f.user_id) >= 20
), b AS (
  SELECT s.channel AS ch, s.region AS reg, COUNT(1) AS m
  FROM fact_sessions AS s
  WHERE s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
  GROUP BY 1, 2 HAVING COUNT(DISTINCT s.user_id) >= 20
)
FROM a INNER JOIN b ON a.ch = b.ch
SELECT a.ch, SUM(a.n) AS exploded_n
GROUP BY 1 LIMIT 10"""

# BLOCKER, repro 2, verbatim: an unapproved fact x fact join.
REPRO_2 = """FROM fact_transactions AS f INNER JOIN fact_sessions AS s ON f.channel = s.channel
SELECT f.channel, COUNT(1) AS n
WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
  AND s.session_date >= DATE '2026-04-01' AND s.session_date < DATE '2026-07-01'
GROUP BY 1
HAVING COUNT(DISTINCT f.user_id) >= 20 AND COUNT(DISTINCT s.user_id) >= 20
LIMIT 10"""

# BLOCKER, repro 3, verbatim: a join key on user_id singles out one user.
REPRO_3 = """WITH target AS (
  SELECT 'USR_001432' AS target_uid, COUNT(1) AS n
  FROM dim_merchants AS d
)
FROM fact_transactions AS f
LEFT JOIN target AS t ON f.user_id = t.target_uid
SELECT f.channel, COUNT(t.target_uid) AS target_user_txns, COUNT(1) AS total_txns
WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"""

REPROS = {"repro-1": REPRO_1, "repro-2": REPRO_2, "repro-3": REPRO_3}

_JOIN = "FROM a INNER JOIN b ON a.ch = b.ch"
_OUTER = _JOIN + "\nSELECT a.ch, SUM(a.n) AS exploded_n\nGROUP BY 1"

# The siblings the review lists alongside repro 1, plus a parenthesized join,
# which SQLGlot also attaches to its leading Table.
SIBLINGS = {
    "full-outer": REPRO_1.replace(_JOIN, "FROM a FULL OUTER JOIN b ON a.ch = b.ch"),
    "right": REPRO_1.replace(_JOIN, "FROM a RIGHT JOIN b ON a.ch = b.ch"),
    "natural": REPRO_1.replace(_JOIN, "FROM a NATURAL JOIN b"),
    "comma": REPRO_1.replace(
        _OUTER,
        "FROM a, b\nSELECT a.ch, SUM(a.n) AS exploded_n\nWHERE a.ch = b.ch\nGROUP BY 1",
    ),
    "three-way": REPRO_1.replace(_JOIN, _JOIN + " INNER JOIN a AS c ON a.ch = c.ch"),
    "in-cte": REPRO_1.replace(
        "\n)\n" + _OUTER,
        "\n), j AS (" + _JOIN + " SELECT a.ch, a.n)\n"
        "SELECT j.ch, SUM(j.n) AS exploded_n FROM j GROUP BY 1",
    ),
    "fact-fact-left": REPRO_2.replace("INNER JOIN", "LEFT JOIN"),
    "parenthesized": REPRO_1.replace(
        _OUTER,
        "SELECT a.ch, SUM(a.n) AS exploded_n\nFROM (a INNER JOIN b ON a.ch = b.ch)\n"
        "GROUP BY 1",
    ),
}
ALL = {**REPROS, **SIBLINGS}
CASES = pytest.mark.parametrize("sql", ALL.values(), ids=list(ALL))


@pytest.mark.parametrize("sql", SIBLINGS.values(), ids=list(SIBLINGS))
def test_siblings_attach_a_join_outside_their_select(sql: str) -> None:
    assert sql not in REPROS.values()
    tree = sqlglot.parse_one(sql, read="trino")
    assert any(not isinstance(j.parent, exp.Select) for j in tree.find_all(exp.Join))


@BUILDS
@CASES
def test_detached_joins_are_rejected(
    catalog: SemanticCatalog, build: Build, sql: str
) -> None:
    assert rejection(build(sql), catalog) == DETACHED


@pytest.mark.parametrize("dialect", [SqlDialect.HIVE, SqlDialect.DATABRICKS])
@CASES
def test_detached_joins_are_rejected_in_every_dialect(
    catalog: SemanticCatalog, dialect: SqlDialect, sql: str
) -> None:
    assert refused_in(catalog, dialect, sql) == DETACHED


@CASES
def test_detached_joins_in_raw_drafts_are_rejected(
    catalog: SemanticCatalog, sql: str
) -> None:
    with pytest.raises(AnalysisError) as err:
        build_raw_query(RawSqlDraft(sql=sql), catalog)
    assert err.value.rejection is not None
    assert err.value.rejection.sub_reason == "DETACHED_JOIN"


@BUILDS
@pytest.mark.parametrize("sql", REPROS.values(), ids=list(REPROS))
def test_runtime_guard_rejects_detached_joins(
    catalog: SemanticCatalog, db: DuckDBExecutor, build: Build, sql: str
) -> None:
    report = gate_l3.check_query_runtime(build(sql), catalog, db)
    assert not report.passed
    assert report.probes_executed == 0
    assert report.rejection is not None
    assert (report.rejection.reason_code, report.rejection.layer) == DETACHED


def _unchecked_tree(sql: str) -> exp.Select:
    tree = sqlglot.parse_one(compiled(sql).sql_template, read="trino")
    assert isinstance(tree, exp.Select)
    return tree


def _found(err: pytest.ExceptionInfo[AnalysisError]) -> GateRejection:
    assert err.value.rejection is not None
    return err.value.rejection


@CASES
def test_grain_analysis_fails_closed_on_detached_joins(
    catalog: SemanticCatalog, sql: str
) -> None:
    """L2 never classifies a tree whose joins it cannot see, even without L1."""
    with pytest.raises(AnalysisError) as err:
        gate_l2.analyze_grains(_unchecked_tree(sql), catalog, compiled(sql).params)
    found = _found(err)
    assert (found.layer, found.sub_reason) == ("L2", "DETACHED_JOIN")


@CASES
def test_runtime_join_planner_fails_closed_on_detached_joins(sql: str) -> None:
    """L3 never plans probes for a tree whose joins it cannot see, even without L1."""
    with pytest.raises(AnalysisError) as err:
        list(gate_l3._joins(_unchecked_tree(sql)))
    found = _found(err)
    assert (found.layer, found.sub_reason) == ("L3", "DETACHED_JOIN")


@BUILDS
def test_from_first_without_a_join_still_passes(
    catalog: SemanticCatalog, db: DuckDBExecutor, build: Build
) -> None:
    sql = """FROM fact_transactions AS f
SELECT f.channel, COUNT(1) AS n
WHERE f.txn_date >= DATE '2026-04-01' AND f.txn_date < DATE '2026-07-01'
GROUP BY 1 HAVING COUNT(DISTINCT f.user_id) >= 20 LIMIT 10"""
    assert check_query_static(build(sql), catalog).physical_dim_joins == 0
    report = gate_l3.check_query_runtime(build(sql), catalog, db)
    assert report.passed, report.rejection


def test_select_first_join_reaches_the_allowlist(catalog: SemanticCatalog) -> None:
    """The repro-2 join, attached to its SELECT, fails the join allowlist."""
    head = (
        "FROM fact_transactions AS f INNER JOIN fact_sessions AS s "
        "ON f.channel = s.channel\nSELECT f.channel, COUNT(1) AS n"
    )
    select, source = head.split("\n")[1], head.split("\n")[0]
    sql = REPRO_2.replace(head, select + "\n" + source)
    assert sql != REPRO_2
    with pytest.raises(AnalysisError) as err:
        build_raw_query(RawSqlDraft(sql=sql), catalog)
    found = _found(err)
    assert (found.reason_code, found.sub_reason) == ("UNSAFE_JOIN", "")
