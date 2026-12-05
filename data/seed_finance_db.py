"""Idempotent SQLite seeder for Finance SKUs (list price, COGS, floor margin) and Accounts."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "finance.db"

SKUS: list[tuple[str, str, str, str, float, float, float, int]] = [
    # (sku_code, name, category, unit, list_price, cogs, floor_margin_pct, min_qty)
    ("ENT-PRO", "Enterprise Platform Pro", "SaaS Core", "seat/year", 1200.0, 240.0, 70.0, 1),
    ("AI-COPILOT", "AI Copilot Add-On", "SaaS Add-On", "seat/year", 600.0, 90.0, 75.0, 1),
    ("DATA-PIPE", "Data Sync Pipeline", "Data Platform", "cluster/year", 24000.0, 6000.0, 65.0, 1),
    ("MGD-SEC", "Managed Security Ops", "Managed Services", "package/year", 50000.0, 22500.0, 45.0, 1),
    ("SUPPORT-PREM", "Premier 24/7 Support", "Support", "package/year", 18000.0, 4500.0, 65.0, 1),
]

ACCOUNTS: list[tuple[str, str, str, float, str, str, float, str]] = [
    # (account_id, name, tier, current_arr, payment_terms, credit_status, existing_discount_pct, renewal_date)
    ("ACC-101", "Acme Robotics", "Enterprise", 420000.0, "Net 30", "Good", 12.0, "2027-06-30"),
    ("ACC-102", "Brightleaf Health", "Mid-Market", 85000.0, "Net 30", "Good", 5.0, "2027-03-31"),
    ("ACC-103", "Cobblestone Retail", "SMB", 18000.0, "Net 30", "Good", 0.0, "2027-09-30"),
    ("ACC-104", "Titan Global Financial", "Strategic", 1250000.0, "Net 45", "Good", 15.0, "2027-12-31"),
    ("ACC-105", "Vektor Logistics", "Mid-Market", 110000.0, "Net 60", "Watch", 10.0, "2027-04-30"),
    ("ACC-106", "Redline Manufacturing", "Enterprise", 310000.0, "Net 30", "Hold", 8.0, "2027-05-31"),
]


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the Finance SQLite DB path from explicit arg, env var, or default."""
    if db_path is not None:
        return Path(db_path).resolve()
    env_path = os.getenv("FINANCE_DB_PATH")
    if env_path:
        p = Path(env_path)
        return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    return DEFAULT_DB_PATH.resolve()


def seed_database(db_path: str | Path | None = None) -> Path:
    """Create and seed the Finance SQLite database idempotently."""
    target = resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS skus (
                    sku_code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    unit TEXT NOT NULL,
                    list_price REAL NOT NULL,
                    cogs REAL NOT NULL,
                    floor_margin_pct REAL NOT NULL,
                    min_qty INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    current_arr REAL NOT NULL,
                    payment_terms TEXT NOT NULL,
                    credit_status TEXT NOT NULL,
                    existing_discount_pct REAL NOT NULL DEFAULT 0.0,
                    renewal_date TEXT NOT NULL
                );
                """
            )
            conn.execute("DELETE FROM skus")
            conn.execute("DELETE FROM accounts")
            conn.executemany(
                """
                INSERT INTO skus (
                    sku_code, name, category, unit, list_price, cogs, floor_margin_pct, min_qty
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                SKUS,
            )
            conn.executemany(
                """
                INSERT INTO accounts (
                    account_id, name, tier, current_arr, payment_terms,
                    credit_status, existing_discount_pct, renewal_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ACCOUNTS,
            )
    finally:
        conn.close()

    return target


if __name__ == "__main__":
    seeded = seed_database()
    print(f"Seeded Finance SQLite database at {seeded} ({len(SKUS)} SKUs, {len(ACCOUNTS)} accounts).")
