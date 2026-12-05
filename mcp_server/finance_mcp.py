"""FastMCP read-only server exposing Finance pricing, COGS, account, and margin tools."""

from __future__ import annotations

import math
import os
import sqlite3
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "finance.db"

AUTO_APPROVE_MARGIN_BUFFER_PCT = 5.0
LARGE_DEAL_THRESHOLD_USD = 250_000.0
TIER_AUTO_DISCOUNT_CAP_PCT: dict[str, float] = {
    "SMB": 15.0,
    "Mid-Market": 15.0,
    "Enterprise": 20.0,
    "Strategic": 20.0,
}

mcp = FastMCP("finance-pricing-mcp")


def _resolve_db_path() -> Path:
    env_path = os.getenv("FINANCE_DB_PATH")
    if env_path:
        p = Path(env_path)
        return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    return DEFAULT_DB_PATH.resolve()


def _get_ro_connection() -> sqlite3.Connection:
    """Open SQLite strictly in read-only URI mode with query_only PRAGMA enforced."""
    db_path = _resolve_db_path()
    if not db_path.exists():
        raise FileNotFoundError(
            f"Finance database not found at {db_path}. Run `python data/seed_finance_db.py` first."
        )
    uri = f"{db_path.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _find_sku(conn: sqlite3.Connection, sku_query: str) -> sqlite3.Row | None:
    cleaned = sku_query.strip()
    row = conn.execute(
        "SELECT * FROM skus WHERE UPPER(sku_code) = UPPER(?)",
        (cleaned,),
    ).fetchone()
    if row is not None:
        return row
    return conn.execute(
        "SELECT * FROM skus WHERE LOWER(name) LIKE LOWER(?)",
        (f"%{cleaned}%",),
    ).fetchone()


def _find_account(conn: sqlite3.Connection, account_query: str) -> sqlite3.Row | None:
    cleaned = account_query.strip()
    row = conn.execute(
        "SELECT * FROM accounts WHERE UPPER(account_id) = UPPER(?) OR LOWER(name) = LOWER(?)",
        (cleaned, cleaned),
    ).fetchone()
    if row is not None:
        return row
    return conn.execute(
        "SELECT * FROM accounts WHERE LOWER(name) LIKE LOWER(?)",
        (f"%{cleaned}%",),
    ).fetchone()


@mcp.tool()
def list_skus() -> list[dict[str, Any]]:
    """List available product SKUs with list price, unit, and floor margin (excludes COGS)."""
    conn = _get_ro_connection()
    try:
        rows = conn.execute(
            "SELECT sku_code, name, category, unit, list_price, floor_margin_pct, min_qty "
            "FROM skus ORDER BY sku_code"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


@mcp.tool()
def get_sku_pricing(sku_code: str) -> dict[str, Any]:
    """Fetch full internal pricing details for a SKU, including list price, COGS, and floor margin."""
    conn = _get_ro_connection()
    try:
        row = _find_sku(conn, sku_code)
        if row is None:
            return {"error": f"SKU '{sku_code}' not found."}
        return dict(row)
    finally:
        conn.close()


@mcp.tool()
def get_account_profile(account_query: str) -> dict[str, Any]:
    """Look up an account by account_id or company name to inspect tier, ARR, terms, and credit status."""
    conn = _get_ro_connection()
    try:
        row = _find_account(conn, account_query)
        if row is None:
            return {"error": f"Account '{account_query}' not found."}
        return dict(row)
    finally:
        conn.close()


@mcp.tool()
def calculate_deal_margin(
    sku_code: str,
    quantity: int,
    discount_pct: float,
    account_query: str | None = None,
) -> dict[str, Any]:
    """Compute exact deal net value, gross margin %, floor compliance, and Finance deal-desk policy verdict."""
    if quantity <= 0:
        return {"error": "Quantity must be a positive integer."}
    if discount_pct < 0.0 or discount_pct >= 100.0:
        return {"error": "Discount percentage must be between 0.0 and 99.99."}

    conn = _get_ro_connection()
    try:
        sku = _find_sku(conn, sku_code)
        if sku is None:
            return {"error": f"SKU '{sku_code}' not found."}

        account = _find_account(conn, account_query) if account_query else None
        if account_query and account is None:
            return {"error": f"Account '{account_query}' not found."}

        list_price = float(sku["list_price"])
        cogs = float(sku["cogs"])
        floor_margin_pct = float(sku["floor_margin_pct"])

        raw_net_unit_price = list_price * (1.0 - discount_pct / 100.0)
        net_unit_price = round(raw_net_unit_price, 2)
        total_list_price = round(list_price * quantity, 2)
        total_net_price = round(raw_net_unit_price * quantity, 2)
        total_cogs = round(cogs * quantity, 2)
        gross_margin_dollars = round(total_net_price - total_cogs, 2)
        gross_margin_pct = round(((raw_net_unit_price - cogs) / raw_net_unit_price) * 100.0, 2)
        margin_buffer_pct = round(gross_margin_pct - floor_margin_pct, 2)

        floor_net_price = cogs / (1.0 - floor_margin_pct / 100.0)
        max_discount_at_floor_pct = round(max(0.0, (1.0 - floor_net_price / list_price) * 100.0), 2)

        tier = str(account["tier"]) if account else "Mid-Market"
        credit_status = str(account["credit_status"]) if account else "Good"
        tier_cap = TIER_AUTO_DISCOUNT_CAP_PCT.get(tier, 15.0)

        escalation_reasons: list[str] = []
        suggested_counter_discount_pct: float | None = None

        if gross_margin_pct < floor_margin_pct:
            policy_decision = "FLOOR_VIOLATION"
            approver_required = "Finance Deal Desk (Rejected - Reprice Required)"
            escalation_reasons.append(
                f"Gross margin ({gross_margin_pct:.2f}%) is below SKU floor margin ({floor_margin_pct:.2f}%)."
            )
            if raw_net_unit_price <= cogs:
                escalation_reasons.append("Requested net unit price is at or below internal unit cost.")
            # Floor down to nearest 0.5% so counter-offer strictly preserves margin >= floor
            suggested_counter_discount_pct = math.floor(max_discount_at_floor_pct * 2.0) / 2.0
        else:
            if gross_margin_pct < floor_margin_pct + AUTO_APPROVE_MARGIN_BUFFER_PCT:
                escalation_reasons.append(
                    f"Tight margin buffer: gross margin ({gross_margin_pct:.2f}%) is within "
                    f"{AUTO_APPROVE_MARGIN_BUFFER_PCT:.0f} percentage points of floor ({floor_margin_pct:.2f}%)."
                )
            if discount_pct > tier_cap:
                escalation_reasons.append(
                    f"Requested discount ({discount_pct:.2f}%) exceeds {tier} tier auto-approve cap ({tier_cap:.0f}%)."
                )
            if total_net_price >= LARGE_DEAL_THRESHOLD_USD:
                escalation_reasons.append(
                    f"Total net deal value (${total_net_price:,.2f}) meets or exceeds the "
                    f"${LARGE_DEAL_THRESHOLD_USD:,.0f} VP review threshold."
                )
            if credit_status in ("Watch", "Hold"):
                escalation_reasons.append(
                    f"Account credit status is '{credit_status}', requiring Finance VP / Credit review."
                )

            if escalation_reasons:
                policy_decision = "VP_ESCALATION"
                approver_required = (
                    "VP of Finance & Credit Committee"
                    if credit_status in ("Watch", "Hold")
                    else "VP of Finance"
                )
            else:
                policy_decision = "AUTO_APPROVE"
                approver_required = "Auto-Approved (Deal Desk Policy)"

        return {
            "sku_code": str(sku["sku_code"]),
            "sku_name": str(sku["name"]),
            "unit": str(sku["unit"]),
            "account_id": str(account["account_id"]) if account else None,
            "account_name": str(account["name"]) if account else (account_query or "Unspecified Account"),
            "account_tier": tier,
            "credit_status": credit_status,
            "payment_terms": str(account["payment_terms"]) if account else "Net 30",
            "quantity": quantity,
            "requested_discount_pct": round(float(discount_pct), 2),
            "list_unit_price": list_price,
            "net_unit_price": net_unit_price,
            "total_list_price": total_list_price,
            "total_net_price": total_net_price,
            "internal_cogs_unit": cogs,
            "internal_total_cogs": total_cogs,
            "gross_margin_dollars": gross_margin_dollars,
            "gross_margin_pct": gross_margin_pct,
            "floor_margin_pct": floor_margin_pct,
            "margin_buffer_pct": margin_buffer_pct,
            "max_discount_at_floor_pct": max_discount_at_floor_pct,
            "suggested_counter_discount_pct": suggested_counter_discount_pct,
            "policy_decision": policy_decision,
            "approver_required": approver_required,
            "escalation_reasons": escalation_reasons,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    mcp.run(show_banner=False)
