"""Build reviewed golden fixtures using raw fictional records and Python aggregation.

This reference calculation is independent of the planner, SQL compiler, verifier,
comparison engine, and the recorded raw-SQL drafts. Run only when intentionally updating the gold dataset.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb


@dataclass
class Population:
    count: int = 0
    users: set[str] = field(default_factory=set)
    volume: Decimal = Decimal(0)


def load_records(db: Path) -> dict[str, list[dict[str, Any]]]:
    with duckdb.connect(str(db), read_only=True) as conn:
        merchants = {
            mid: (category or "UNKNOWN", tier)
            for mid, category, tier in conn.sql(
                "SELECT merchant_id, merchant_category, merchant_tier FROM dim_merchants"
            ).fetchall()
        }
        records = {}
        for fact, query in {
            "tx": "SELECT txn_date, user_id, merchant_id, channel, user_tier, region, amount_usd, payment_method FROM fact_transactions WHERE status = 'approved'",
            "visits": "SELECT session_date, user_id, merchant_id, channel, user_tier, region FROM fact_sessions",
        }.items():
            rows = []
            for day, user, mid, channel, tier, region, *payment in conn.sql(
                query
            ).fetchall():
                category, merchant_tier = merchants[mid]
                rows.append(
                    {
                        "day": day,
                        "user": user,
                        "channel": channel,
                        "user_tier": tier,
                        "region": region,
                        "merchant_category": category,
                        "merchant_tier": merchant_tier,
                        "amount": payment[0] if payment else 0,
                        "payment_method": payment[1] if payment else None,
                    }
                )
            records[fact] = rows
        # Every payment attempt, regardless of status, for approval-rate gold.
        records["attempts"] = [
            {"day": day, "user": user, "region": region, "payment_method": method,
             "approved": status == "approved"}
            for day, user, region, method, status in conn.sql(
                "SELECT txn_date, user_id, region, payment_method, status "
                "FROM fact_transactions"
            ).fetchall()
        ]  # fmt: skip
        return records


def _groups(
    rows: list[dict], start: date, end: date, key: Any
) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if start <= row["day"] < end:
            groups[key(row)].append(row)
    # Groups below the distinct-user threshold are suppressed.
    return {k: v for k, v in groups.items() if len({r["user"] for r in v}) >= 20}


Q2_2026 = (date(2026, 4, 1), date(2026, 7, 1))
Q2_2025 = (date(2025, 4, 1), date(2025, 7, 1))


def raw_gateway_approval(records: dict) -> dict:
    groups = _groups(
        records["attempts"],
        date(2025, 11, 1),
        date(2025, 12, 1),
        lambda r: (r["region"], r["payment_method"]),
    )
    rows = []
    for (region, method), members in sorted(groups.items()):
        approved = sum(r["approved"] for r in members)
        rows.append(
            {
                "region": region,
                "payment_method": method,
                "attempts": len(members),
                "approved": approved,
                "approval_rate": approved / len(members),
            }
        )
    columns = ["region", "payment_method", "attempts", "approved", "approval_rate"]
    return {"columns": columns, "rows": rows, "comparisons": []}


def raw_channel_conversion(records: dict) -> dict:
    def key(r: dict) -> tuple:
        return (r["day"].replace(day=1), r["channel"])

    tx = _groups(records["tx"], *Q2_2026, key)
    visits = _groups(records["visits"], *Q2_2026, key)
    rows = []
    for month, channel in sorted(tx.keys() & visits.keys()):
        t, v = len(tx[month, channel]), len(visits[month, channel])
        rows.append(
            {
                # QueryResult cells hold midnight TIMESTAMP buckets as dates.
                "month": str(month),
                "channel": channel,
                "transactions": t,
                "sessions": v,
                "conversion_rate": t / v,
            }
        )
    columns = ["month", "channel", "transactions", "sessions", "conversion_rate"]
    return {"columns": columns, "rows": rows, "comparisons": []}


def _volume_by_category(records: dict, period: tuple[date, date]) -> dict:
    groups = _groups(records["tx"], *period, lambda r: (r["merchant_category"],))
    return {
        k[0]: (sum((r["amount"] for r in v), Decimal(0)), len(v))
        for k, v in groups.items()
    }


def raw_dim_category_aov(records: dict) -> dict:
    rows = [
        {
            "merchant_category": category,
            "gross_volume": volume,
            "avg_order_value": volume / count,
        }
        for category, (volume, count) in sorted(
            _volume_by_category(records, Q2_2026).items()
        )
    ]
    columns = ["merchant_category", "gross_volume", "avg_order_value"]
    return {"columns": columns, "rows": rows, "comparisons": []}


def raw_yoy_top_categories(records: dict) -> dict:
    current = _volume_by_category(records, Q2_2026)
    reference = _volume_by_category(records, Q2_2025)
    top = sorted(current, key=lambda c: (-current[c][0], c))[:5]
    rows = [
        {"period_label": label, "merchant_category": c, "gross_volume": values[c][0]}
        for c in sorted(top)
        for label, values in (("current", current), ("reference", reference))
        if c in values
    ]
    columns = ["period_label", "merchant_category", "gross_volume"]
    return {"columns": columns, "rows": rows, "comparisons": []}


RAW_SNAPSHOTS = {
    "raw_gateway_approval": raw_gateway_approval,
    "raw_channel_conversion": raw_channel_conversion,
    "raw_dim_category_aov": raw_dim_category_aov,
    "raw_yoy_top_categories": raw_yoy_top_categories,
}


def aggregate(records: list[dict], plan: dict, period: dict) -> dict[tuple, Population]:
    groups: dict[tuple, Population] = defaultdict(Population)
    if not plan["dimensions"]:
        groups[()] = Population()
    start, end = map(date.fromisoformat, (period["start"], period["end_exclusive"]))
    for row in records:
        day = row["day"]
        if not start <= day < end:
            continue
        if any(
            (row[f["dimension"]] in f["values"]) == (f["operator"] == "not_in")
            for f in plan["filters"]
        ):
            continue
        key = []
        for dim in plan["dimensions"]:
            if dim == "week":
                key.append(str(max(start, day - timedelta(days=day.weekday()))))
            elif dim == "month":
                key.append(str(max(start, day.replace(day=1))))
            else:
                key.append(row[dim])
        group = groups[tuple(key)]
        group.count += 1
        group.users.add(row["user"])
        group.volume += row["amount"]
    return {k: g for k, g in groups.items() if not k or len(g.users) >= 20}


def ratio(a: Decimal | int, b: int) -> Decimal | None:
    return Decimal(a) / b if b else None


def snapshot(records: dict, p: dict) -> dict:
    dims, metrics = p["dimensions"], p["metrics"]
    compare = p["intent"] == "period_compare"
    pairs: dict = defaultdict(dict)
    for label, period in (
        ("current", p["primary_period"]),
        ("reference", p["comparison_period"]),
    ):
        if not period:
            continue
        uses_tx = bool(set(metrics) - {"sessions"})
        uses_visits = bool(set(metrics) & {"sessions", "conversion_rate"})
        tx = aggregate(records["tx"], p, period) if uses_tx else {}
        visits = aggregate(records["visits"], p, period) if uses_visits else {}
        # A group suppressed in either combined population is omitted, never zeroed.
        keys = (
            tx.keys() & visits.keys()
            if uses_tx and uses_visits
            else tx.keys() | visits.keys()
        )
        for key in keys:
            t, s = tx.get(key, Population()), visits.get(key, Population())
            uu = len(t.users)
            values = {
                "gross_volume": t.volume,
                "transactions": t.count,
                "unique_users": uu,
                "sessions": s.count,
                "avg_order_value": ratio(t.volume, t.count),
                "spend_per_user": ratio(t.volume, uu),
                "txns_per_user": ratio(t.count, uu),
                "conversion_rate": ratio(t.count, s.count),
            }
            pairs[key][label] = {m: values[m] for m in metrics}
    keys = sorted(pairs)
    if p["sort"] or p["top_n"]:
        order = p["sort"] or {"metric": metrics[0], "direction": "desc"}
        keys = sorted(
            (k for k in keys if "current" in pairs[k]),
            key=lambda k: pairs[k]["current"][order["metric"]],
            reverse=order["direction"] == "desc",
        )
        keys = keys[: p["top_n"]]
        if compare:
            keys.sort()
    columns = (["period_label"] if compare else []) + dims + metrics
    rows, changes = [], []
    for key in keys:
        group = dict(zip(dims, key, strict=True))
        for label, values in pairs[key].items():
            rows.append(
                {**({"period_label": label} if compare else {}), **group, **values}
            )
        if compare:
            for m in metrics:
                a, b = (
                    pairs[key].get(label, {}).get(m)
                    for label in ("current", "reference")
                )
                diff = a - b if a is not None and b is not None else None
                changes.append(
                    {
                        "dimension_values": group,
                        "metric": m,
                        "current_value": a,
                        "reference_value": b,
                        "absolute_change": diff,
                        "growth_rate": Decimal(diff) / b
                        if diff is not None and b
                        else None,
                    }
                )
    return {"columns": columns, "rows": rows, "comparisons": changes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    records = load_records(args.db)
    for line in Path("data/evals/cases.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        if case["category"] == "raw_sql_numeric":
            expected = RAW_SNAPSHOTS[case["id"]](records)
        elif case["category"] == "numeric_match":
            expected = snapshot(records, case["expected_plan"])
        else:
            continue
        target = Path(case["expected_result_snapshot"])
        contents = (
            json.dumps(expected, default=str, indent=2, ensure_ascii=False) + "\n"
        )
        if args.check:
            if target.read_text(encoding="utf-8") != contents:
                raise SystemExit(f"Snapshot mismatch: {target.name}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(contents, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
