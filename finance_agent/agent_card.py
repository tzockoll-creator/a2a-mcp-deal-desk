"""A2A v1.0 AgentCard definition for the Finance Deal-Desk Agent."""

from __future__ import annotations

import os

from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill


def build_finance_agent_card(base_url: str | None = None) -> AgentCard:
    """Build the A2A v1.0 AgentCard exposed at /.well-known/agent-card.json."""
    resolved_url = (base_url or os.getenv("FINANCE_AGENT_URL", "http://127.0.0.1:8001")).rstrip("/")

    return AgentCard(
        name="Finance Deal-Desk Agent",
        description=(
            "Evaluates B2B sales discount requests against internal Finance SKU pricing, "
            "confidential COGS, floor margins, and account credit profiles via a read-only "
            "MCP pricing server. Returns structured auto-approve, VP escalation, or floor "
            "violation decisions (with net pricing, approver, sanitized reasons, and rounded "
            "counter-offers) without exposing raw COGS or internal margin percentages."
        ),
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=f"{resolved_url}/",
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(
            streaming=False,
            push_notifications=False,
            extended_agent_card=False,
        ),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["application/json", "text/plain"],
        skills=[
            AgentSkill(
                id="deal_desk_margin_review",
                name="Deal Desk Margin & Discount Review",
                description=(
                    "Computes net deal pricing, policy approval status, VP escalation "
                    "triggers, and rounded floor-compliant counter-offers for a requested SKU, "
                    "quantity, discount %, and identified customer account without exposing "
                    "COGS or internal margin percentages."
                ),
                tags=["finance", "deal-desk", "pricing", "margin", "discount-approval"],
                examples=[
                    "Review an 18% discount for Acme Robotics on 100 seats of ENT-PRO.",
                    '{"account_name": "Cobblestone Retail", "sku_code": "ENT-PRO", "quantity": 50, "discount_pct": 38}',
                ],
                input_modes=["text/plain", "application/json"],
                output_modes=["application/json", "text/plain"],
            )
        ],
    )
