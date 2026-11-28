"""Build the fictional payment dataset locally, with deterministic row ordering."""

from __future__ import annotations

import calendar
import csv
import math
import random
import tempfile
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path

import duckdb

PRESETS = {"small": (120, 5_000, 50_000), "full": (500, 50_000, 500_000)}
CATEGORIES = (
    "retail",
    "dining",
    "grocery",
    "travel",
    "digital_goods",
    "utilities",
    "healthcare",
    "entertainment",
    "electronics",
    "transport",
    "subscriptions",
    "artisan_crafts",
)
SCHEMA = {
    "dim_merchants": """
        merchant_id INTEGER PRIMARY KEY, merchant_code VARCHAR UNIQUE NOT NULL,
        merchant_category VARCHAR, merchant_tier VARCHAR NOT NULL,
        onboarding_date DATE NOT NULL""",
    "fact_transactions": """
        txn_id VARCHAR PRIMARY KEY, txn_date DATE NOT NULL, user_id VARCHAR NOT NULL,
        merchant_id INTEGER NOT NULL REFERENCES dim_merchants(merchant_id),
        amount_usd DECIMAL(12,2) NOT NULL CHECK (amount_usd > 0), status VARCHAR NOT NULL,
        channel VARCHAR NOT NULL, payment_method VARCHAR NOT NULL,
        user_tier VARCHAR NOT NULL, region VARCHAR NOT NULL""",
    "fact_sessions": """
        session_id VARCHAR PRIMARY KEY, session_date DATE NOT NULL, user_id VARCHAR NOT NULL,
        merchant_id INTEGER NOT NULL REFERENCES dim_merchants(merchant_id),
        channel VARCHAR NOT NULL, user_tier VARCHAR NOT NULL, region VARCHAR NOT NULL,
        converted BOOLEAN NOT NULL""",
}


def _write_data(directory: Path, scale: str, seed: int) -> None:
    merchants, users, transactions = PRESETS[scale]
    rng = random.Random(seed)
    tiers = ("standard", "plus", "premium")
    # A stable user tier makes spend-per-user comparisons meaningful.
    user_ids = [f"USR_{i:06}" for i in range(1, users + 1)]
    categories = [CATEGORIES[i % len(CATEGORIES)] for i in range(merchants)]
    for i in range(round(merchants * 0.015)):
        categories[i * 13] = "UNKNOWN"
    before_launch = [i for i, cat in enumerate(categories) if cat != "subscriptions"]
    with ExitStack() as stack:
        dim, txn, sess = [
            csv.writer(
                stack.enter_context(
                    (directory / name).open("w", encoding="utf-8", newline="")
                )
            )
            for name in SCHEMA
        ]
        for i, category in enumerate(categories):
            onboarding = (
                date(2025, 7, 1)
                if category == "subscriptions"
                else date(2022, 1, 1) + timedelta(days=rng.randrange(730))
            )
            tier = ("smb", "mid_market", "enterprise")[
                int(i % 100 >= 65) + int(i % 100 >= 90)
            ]
            dim.writerow(
                (
                    i + 1,
                    f"MCH_{i + 1:04}",
                    None if category == "UNKNOWN" else category,
                    tier,
                    onboarding,
                )
            )
        txn_number = 0
        for month_index in range(30):
            year = 2024 + month_index // 12
            month = month_index % 12 + 1
            month_size = (month_index + 1) * transactions // 30 - txn_number
            days = [
                date(year, month, d).isoformat()
                for d in range(1, calendar.monthrange(year, month)[1] + 1)
            ]
            digital_count = round(month_size * (0.52 + (month_index // 3) * 0.16 / 9))
            digital = [True] * digital_count + [False] * (month_size - digital_count)
            rng.shuffle(digital)
            # Stratify geography and method to keep incident traffic comparable by month.
            strata = list(range(month_size))
            rng.shuffle(strata)
            incident_sequence = 0
            for j in range(month_size):
                txn_number += 1
                merchant = (
                    rng.choice(before_launch)
                    if month_index < 18
                    else rng.randrange(merchants)
                )
                category = categories[merchant]
                user = rng.randrange(12 if category == "artisan_crafts" else users)
                tier_index = int(user % 100 >= 65) + int(user % 100 >= 90)
                channel = rng.choice(("online", "in_app")) if digital[j] else "in_store"
                cross_border = strata[j] % 100 < 18
                # Coprime periods keep method and geography approximately independent.
                method_rank = strata[j] % 97
                method = (
                    "card"
                    if method_rank < 58
                    else "wallet"
                    if method_rank < 85
                    else "bank_transfer"
                )
                region = "cross_border" if cross_border else "domestic"
                approval = rng.random()
                if cross_border and method == "card":
                    incident_sequence += 1
                    approval = (incident_sequence * 37 % 100 + 0.5) / 100
                threshold = (
                    0.68
                    if (year, month, cross_border, method) == (2025, 11, True, "card")
                    else 0.92
                )
                status = (
                    "approved"
                    if approval < threshold
                    else "declined"
                    if approval < 0.98
                    else "reversed"
                )
                day = days[j % len(days)]
                center = (34, 73, 155)[tier_index] * (1 + (merchant % 7) * 0.025)
                season = 1.7 if category == "travel" and month in (6, 7, 8) else 1.0
                amount = min(
                    850,
                    max(
                        8,
                        rng.lognormvariate(math.log(center), 0.37)
                        * season
                        * (1.35 if month == 12 else 1.0),
                    ),
                )
                uid, mid, tier = user_ids[user], merchant + 1, tiers[tier_index]
                txn.writerow(
                    (
                        f"TXN_{txn_number:08}",
                        day,
                        uid,
                        mid,
                        f"{amount:.2f}",
                        status,
                        channel,
                        method,
                        tier,
                        region,
                    )
                )
                # A matched checkout and two browsing sessions at the same grain.
                for k in range(3):
                    sess.writerow(
                        (
                            f"SES_{3 * (txn_number - 1) + k + 1:08}",
                            day,
                            uid,
                            mid,
                            channel,
                            tier,
                            region,
                            k == 0,
                        )
                    )


def generate_database(out: Path, scale: str = "small", seed: int = 20260802) -> None:
    """Build into a sibling temporary database so a failed build preserves the old one."""
    if scale not in PRESETS:
        raise ValueError("Scale must be small or full")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as name:
        directory = Path(name)
        _write_data(directory, scale, seed)
        staged = directory / "fixture.duckdb"
        with duckdb.connect(str(staged), config={"threads": 1}) as conn:
            for table, columns in SCHEMA.items():
                conn.execute(f"CREATE TABLE {table} ({columns})")
                conn.execute(
                    f"COPY {table} FROM ? (FORMAT CSV, HEADER FALSE)",
                    [str(directory / table)],
                )
        staged.replace(out)
