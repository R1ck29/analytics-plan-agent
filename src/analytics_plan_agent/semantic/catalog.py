"""Validate the semantic configuration before it is used by a compiler."""

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import sqlglot
import yaml
from sqlglot import exp
from sqlglot.errors import SqlglotError

from analytics_plan_agent.domain.errors import AnalysisError
from analytics_plan_agent.domain.models import DimensionId, MetricId


from ..sql.gate_models import ColumnType


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("Invalid catalog definition")


ALIASES = {"fact_transactions": "f", "fact_sessions": "s", "dim_merchants": "d"}


def _expression(sql: str, table: str, columns: list[str], roots: set[str]) -> None:
    _require(not any(marker in sql for marker in (";", "--", "/*", "#")))
    statements = sqlglot.parse(sql, read="duckdb")
    _require(len(statements) == 1)
    tree = statements[0]
    if tree is None or tree.key not in roots:
        raise ValueError("Invalid catalog expression")
    allowed = roots | {"column", "identifier", "distinct", "literal", "var"}
    _require(all(n.key in allowed for n in tree.walk()))
    refs = list(tree.find_all(exp.Column))
    _require(refs)
    for col in refs:
        _require(col.name in columns and col.table in ("", ALIASES[table]))


def _check_config(raw: dict[str, Any]) -> None:
    _require(
        raw["version"]
        and raw["dataset_id"]
        and raw["dialect"] == "duckdb"
        and raw["timezone"] == "UTC"
    )
    tables = raw["tables"]
    _require(set(tables) == set(ALIASES))
    facts = ["fact_transactions", "fact_sessions"]
    for table, config in tables.items():
        columns = config["allowed_columns"]
        _require(columns and len(columns) == len(set(columns)))
        _require(all(re.fullmatch(r"[a-z][a-z0-9_]*", col) for col in columns))
        _require(set(config["column_types"]) == set(columns))
        for value in config["column_types"].values():
            ColumnType.parse(value)
        if table in facts:
            _require(
                config["role"] == "fact"
                and config["date_column"] in columns
                and config["user_id_column"] in columns
            )
            for pred in config["base_predicates"]:
                _expression(pred, table, columns, {"eq"})
        else:
            _require(config["role"] == "dimension" and config["primary_key"] in columns)
    joins = raw["allowed_joins"]
    _require(len(joins) == 2 and {j["left_table"] for j in joins} == set(facts))
    for join in joins:
        _require(join["right_table"] == "dim_merchants" and join["join_type"] == "LEFT")
        _require(
            join["right_key"]
            == join["left_key"]
            == tables["dim_merchants"]["primary_key"]
        )
        _require(join["left_key"] in tables[join["left_table"]]["allowed_columns"])
    _require(
        {"user_id", "txn_id", "session_id", "merchant_id", "merchant_code"}
        <= set(raw["forbidden_output_columns"])
    )
    base, derived = raw["base_metrics"], raw["derived_metrics"]
    _require(
        set(base) == {"gross_volume", "transactions", "unique_users", "sessions"}
        and set(base) | set(derived) == set(MetricId)
    )
    for metric in base.values():
        table = metric["table"]
        _require(
            table in facts
            and metric["unit"]
            and metric["format"]
            and type(metric["additive"]) is bool
        )
        _expression(
            metric["expression"],
            table,
            tables[table]["allowed_columns"],
            {"count", "sum"},
        )
    for metric in derived.values():
        _require(
            metric["numerator"] in base
            and metric["denominator"] in base
            and metric["unit"]
            and metric["format"]
        )
    _require(set(raw["dimensions"]) == set(DimensionId))
    for name, dim in raw["dimensions"].items():
        targets = facts if dim["source_table"] == "fact" else [dim["source_table"]]
        for table in targets:
            if name in {"week", "month"}:
                _require(dim["type"] == "date" and dim["filterable"] is False)
                expr = dim["expression_template"].format(
                    date_col=tables[table]["date_column"]
                )
                roots = {"timestamptrunc"}
            else:
                _require(dim["type"] == "enum" and dim["filterable"] is True)
                expr, roots = dim["expression"], {"column", "coalesce"}
                vals = dim["allowed_values"]
                _require(vals and len(vals) == len({v.casefold() for v in vals}))
            _expression(expr, table, tables[table]["allowed_columns"], roots)
    policy = raw["policies"]
    _require(policy["require_date_filter"] is True)
    _require(
        date.fromisoformat(policy["earliest_date"])
        <= date.fromisoformat(policy["latest_date"])
    )
    caps = {
        "max_lookback_days": 731,
        "max_dimensions": 2,
        "max_filters": 5,
        "max_filter_values": 20,
        "max_result_rows": 200,
        "max_result_bytes": 204800,
        "max_top_n": 50,
        "query_timeout_seconds": 60,
        "max_ctes": 8,
        "max_cte_joins": 4,
        "max_runtime_probes": 16,
        "probe_timeout_seconds": 10,
        "runtime_guard_timeout_seconds": 30,
        "runtime_memory_limit_mb": 256,
        "max_estimated_scan_rows": 5000000,
        "max_inspection_calls": 10,
    }
    _require(
        all(type(policy[k]) is int and 0 < policy[k] <= v for k, v in caps.items())
    )
    _require(type(policy["min_group_users"]) is int and policy["min_group_users"] >= 20)


@dataclass(frozen=True)
class SemanticCatalog:
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: Path = Path("configs/semantic.yaml")) -> "SemanticCatalog":
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            _check_config(raw)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            SqlglotError,
            yaml.YAMLError,
        ) as error:
            raise AnalysisError(
                "CATALOG_INVALID", "Check the semantic configuration."
            ) from error
        return cls(raw)

    def column_type(self, table: str, column: str) -> ColumnType:
        return ColumnType.parse(self.raw["tables"][table]["column_types"][column])

    @property
    def version(self) -> str:
        return str(self.raw["version"])

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
