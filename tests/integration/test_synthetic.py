"""Regression checks for the fixed-seed cohort sizes and all nine planted patterns."""

import hashlib
from itertools import pairwise
from pathlib import Path

import duckdb
import pytest

from analytics_plan_agent.synthetic import generate_database


def aggregate_digest(path: Path) -> str:
    with duckdb.connect(str(path), read_only=True) as conn:
        monthly = conn.execute("""
            SELECT date_trunc('month',txn_date), channel, user_tier, status,
                   COUNT(*), COUNT(DISTINCT user_id), SUM(amount_usd)
            FROM fact_transactions GROUP BY ALL ORDER BY ALL
        """).fetchall()
    return hashlib.sha256(str(monthly).encode()).hexdigest()


def test_reproducible_aggregates_and_atomic_replacement(
    small_db: Path, tmp_path: Path
) -> None:
    other = tmp_path / "replica.duckdb"
    generate_database(other)
    assert aggregate_digest(other) == aggregate_digest(small_db)
    with pytest.raises(ValueError, match="Scale"):
        generate_database(other, "invalid")
    assert aggregate_digest(other) == aggregate_digest(small_db)


def test_seasonality_and_quarterly_channel_shift(small_db: Path) -> None:
    with duckdb.connect(str(small_db), read_only=True) as conn:
        holiday, travel = conn.execute("""
            WITH months AS (
                SELECT date_trunc('month', txn_date) AS bucket, SUM(amount_usd) AS volume,
                    SUM(amount_usd) FILTER (WHERE merchant_category = 'travel') AS travel
                FROM fact_transactions JOIN dim_merchants USING (merchant_id)
                WHERE status = 'approved' GROUP BY 1
            )
            SELECT avg(volume) FILTER (WHERE month(bucket) = 12)
                      / avg(volume) FILTER (WHERE month(bucket) <> 12),
                   avg(travel) FILTER (WHERE month(bucket) IN (6,7,8))
                      / avg(travel) FILTER (WHERE month(bucket) NOT IN (6,7,8)) FROM months
        """).fetchall()[0]
        shares = [
            r[0]
            for r in conn.execute("""
            SELECT AVG((channel IN ('online','in_app'))::INTEGER)
            FROM fact_transactions WHERE status = 'approved'
            GROUP BY date_trunc('quarter', txn_date) ORDER BY date_trunc('quarter', txn_date)
        """).fetchall()
        ]
    assert holiday == pytest.approx(1.35, rel=0.08)
    assert travel == pytest.approx(1.70, rel=0.11)
    assert len(shares) == 10 and all(a < b for a, b in pairwise(shares))
    assert shares[0] == pytest.approx(0.52, abs=0.02)
    assert shares[-1] == pytest.approx(0.68, abs=0.02)


@pytest.mark.parametrize(
    ("scale", "expected"),
    [("small", (120, 50000, 150000)), ("full", (500, 500000, 1500000))],
)
def test_preset_size_and_user_tier_order(
    scale: str, expected: tuple[int, int, int], small_db: Path, tmp_path: Path
) -> None:
    path = small_db
    if scale == "full":
        path = tmp_path / "full.duckdb"
        generate_database(path, "full")
    with duckdb.connect(str(path), read_only=True) as conn:
        sizes = conn.execute("""
            SELECT (SELECT count(*) FROM dim_merchants), (SELECT count(*) FROM fact_transactions),
                   (SELECT count(*) FROM fact_sessions)
        """).fetchall()[0]
        tiers = conn.execute("""
            SELECT user_tier, SUM(amount_usd)/COUNT(DISTINCT user_id) AS spend
            FROM fact_transactions WHERE status = 'approved' GROUP BY 1 ORDER BY spend
        """).fetchall()
    assert sizes == expected
    assert [r[0] for r in tiers] == ["standard", "plus", "premium"]


def test_gateway_incident_reduces_conversions_at_steady_traffic(small_db: Path) -> None:
    with duckdb.connect(str(small_db), read_only=True) as conn:
        months = conn.execute("""
            WITH txns AS (
                SELECT month(txn_date) AS m, avg((status = 'approved')::INTEGER)
                           FILTER (WHERE payment_method = 'card') AS card_approval,
                       count(*) FILTER (WHERE status = 'approved') AS approved
                FROM fact_transactions
                WHERE region = 'cross_border' AND txn_date >= '2025-10-01' AND txn_date < '2026-01-01'
                GROUP BY 1
            ), sessions AS (
                SELECT month(session_date) AS m, count(*) AS traffic FROM fact_sessions
                WHERE region = 'cross_border' AND session_date >= '2025-10-01' AND session_date < '2026-01-01'
                GROUP BY 1
            ) SELECT card_approval, approved, traffic, approved/traffic FROM txns JOIN sessions USING (m) ORDER BY m
        """).fetchall()
    before, incident, after = months
    assert [r[0] for r in months] == pytest.approx([0.92, 0.68, 0.92], abs=0.02)
    assert incident[1] < min(before[1], after[1])
    assert incident[3] < min(before[3], after[3])
    assert max(r[2] for r in months) / min(r[2] for r in months) < 1.02


def test_fixture_cohorts_and_leap_day(small_db: Path) -> None:
    with duckdb.connect(str(small_db), read_only=True) as conn:
        fraction, bad_dates = conn.execute("""
            SELECT avg((merchant_category IS NULL)::INTEGER),
                   count(*) FILTER (WHERE merchant_category = 'subscriptions' AND onboarding_date <> '2025-07-01')
            FROM dim_merchants
        """).fetchall()[0]
        assert fraction == pytest.approx(0.015, abs=0.003) and bad_dates == 0
        for fact, day in [
            ("fact_transactions", "txn_date"),
            ("fact_sessions", "session_date"),
        ]:
            artisans, unknowns, early, active, leap = conn.execute(f"""
                SELECT count(DISTINCT user_id) FILTER (WHERE merchant_category = 'artisan_crafts'),
                    count(DISTINCT user_id) FILTER (WHERE merchant_category IS NULL),
                    count(*) FILTER (WHERE merchant_category = 'subscriptions' AND {day} < '2025-07-01'),
                    count(*) FILTER (WHERE merchant_category = 'subscriptions' AND {day} >= '2025-07-01'),
                    count(*) FILTER (WHERE {day} = '2024-02-29')
                FROM {fact} JOIN dim_merchants USING (merchant_id)
            """).fetchall()[0]
            assert artisans == 12 and unknowns >= 25
            assert early == 0 and active > 0 and leap > 0
