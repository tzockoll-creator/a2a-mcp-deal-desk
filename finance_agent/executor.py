"""Finance AgentExecutor: Gemini agent querying finance_mcp.py over stdio & computing deal margin."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Part, Task, TaskState, TaskStatus
from google import genai
from google.genai import types as genai_types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from data.seed_finance_db import resolve_db_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MCP_SERVER_PATH = PROJECT_ROOT / "mcp_server" / "finance_mcp.py"

KNOWN_ACCOUNTS = [
    "Acme Robotics",
    "Brightleaf Health",
    "Cobblestone Retail",
    "Titan Global Financial",
    "Vektor Logistics",
    "Redline Manufacturing",
]

SKU_CODES = ["ENT-PRO", "AI-COPILOT", "DATA-PIPE", "MGD-SEC", "SUPPORT-PREM"]


class DealDeskDecision(BaseModel):
    """Structured Finance deal-desk verdict returned over A2A (excludes raw COGS)."""

    decision: Literal["AUTO_APPROVE", "VP_ESCALATION", "FLOOR_VIOLATION"]
    sku_code: str
    sku_name: str
    account_name: str
    account_tier: str
    credit_status: str
    quantity: int
    requested_discount_pct: float
    list_unit_price: float
    net_unit_price: float
    total_list_price: float
    total_net_price: float
    gross_margin_pct: float
    floor_margin_pct: float
    margin_buffer_pct: float
    max_discount_at_floor_pct: float
    suggested_counter_discount_pct: float | None = None
    approver_required: str
    escalation_reasons: list[str] = Field(default_factory=list)
    rationale: str


FINANCE_SYSTEM_PROMPT = """You are the Finance Deal-Desk Agent.
You have read-only MCP tools connected to Finance's pricing and account database.

Follow these steps strictly for every deal review request:
1. Identify the customer account, SKU code (use `list_skus` if a product name is given), quantity, and requested discount percentage.
2. Call `calculate_deal_margin(sku_code, quantity, discount_pct, account_query)` to obtain exact financial calculations and the official policy decision.
3. Return ONLY a single valid JSON object (no markdown fences, no commentary) matching these exact keys:
   - decision: "AUTO_APPROVE" | "VP_ESCALATION" | "FLOOR_VIOLATION" (use exact `policy_decision` from tool)
   - sku_code, sku_name, account_name, account_tier, credit_status
   - quantity, requested_discount_pct, list_unit_price, net_unit_price, total_list_price, total_net_price
   - gross_margin_pct, floor_margin_pct, margin_buffer_pct, max_discount_at_floor_pct
   - suggested_counter_discount_pct (number or null)
   - approver_required (string)
   - escalation_reasons (list of strings)
   - rationale (concise 1-2 sentence Finance explanation)

CONFIDENTIALITY RULE:
- NEVER include raw COGS, unit cost dollars, or total COGS figures anywhere in the JSON or rationale.
- Preserve exact numerical values returned by `calculate_deal_margin`.
"""


def _extract_json_block(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _extract_mcp_tool_json(call_result: Any) -> dict[str, Any]:
    """Extract a Python dict from an MCP CallToolResult across mcp/fastmcp versions."""
    structured = getattr(call_result, "structured_content", None)
    if structured is None:
        structured = getattr(call_result, "structuredContent", None)
    if isinstance(structured, dict):
        if "result" in structured and isinstance(structured["result"], dict):
            return structured["result"]
        return structured

    content = getattr(call_result, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    raise ValueError(f"Unable to parse MCP tool result: {call_result!r}")


def parse_deal_request_fields(user_input: str) -> dict[str, Any]:
    """Parse deal parameters from JSON or natural-language sales request."""
    stripped = user_input.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            return {
                "sku_code": str(data["sku_code"]),
                "account_query": data.get("account_name") or data.get("account_query") or data.get("account_id"),
                "quantity": int(data["quantity"]),
                "discount_pct": float(data["discount_pct"]),
            }
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    # SKU detection
    sku_code: str | None = None
    upper_text = stripped.upper()
    for candidate in SKU_CODES:
        if candidate in upper_text:
            sku_code = candidate
            break
    if sku_code is None:
        lower = stripped.lower()
        name_map = {
            "enterprise platform": "ENT-PRO",
            "copilot": "AI-COPILOT",
            "data sync": "DATA-PIPE",
            "pipeline": "DATA-PIPE",
            "managed security": "MGD-SEC",
            "premier": "SUPPORT-PREM",
            "support": "SUPPORT-PREM",
        }
        for phrase, code in name_map.items():
            if phrase in lower:
                sku_code = code
                break

    # Account detection
    account_query: str | None = None
    acc_id_match = re.search(r"\bACC-\d+\b", upper_text)
    if acc_id_match:
        account_query = acc_id_match.group(0)
    else:
        for acct in KNOWN_ACCOUNTS:
            if acct.lower() in stripped.lower():
                account_query = acct
                break

    # Discount percentage detection
    discount_pct = 0.0
    disc_match = re.search(r"(\d+(?:\.\d+)?)\s*%", stripped)
    if disc_match:
        discount_pct = float(disc_match.group(1))
    elif "list price" in stripped.lower() or "no discount" in stripped.lower():
        discount_pct = 0.0

    # Quantity detection
    qty_match = re.search(
        r"\b(\d+)\s*(?:seats?|clusters?|packages?|units?|licenses?|packs?)\b",
        stripped,
        flags=re.IGNORECASE,
    )
    if qty_match:
        quantity = int(qty_match.group(1))
    else:
        qty_alt = re.search(r"\bqty\s*[:=]?\s*(\d+)\b", stripped, flags=re.IGNORECASE)
        quantity = int(qty_alt.group(1)) if qty_alt else 1

    if not sku_code:
        raise ValueError(f"Could not determine SKU code from request: {user_input!r}")

    return {
        "sku_code": sku_code,
        "account_query": account_query,
        "quantity": quantity,
        "discount_pct": discount_pct,
    }


def _build_decision_from_tool_output(tool_data: dict[str, Any]) -> DealDeskDecision:
    """Convert raw calculate_deal_margin output into a sanitized DealDeskDecision (no COGS)."""
    if "error" in tool_data:
        raise ValueError(str(tool_data["error"]))

    decision = tool_data["policy_decision"]
    if decision == "AUTO_APPROVE":
        rationale = (
            f"Deal meets Finance policy: {tool_data['gross_margin_pct']:.2f}% gross margin exceeds "
            f"the {tool_data['floor_margin_pct']:.2f}% floor with a +{tool_data['margin_buffer_pct']:.2f} pt "
            f"buffer, discount is within {tool_data['account_tier']} auto-approve limits, and account credit is Good."
        )
    elif decision == "VP_ESCALATION":
        reasons_joined = " ".join(tool_data.get("escalation_reasons") or [])
        rationale = (
            f"Deal preserves the {tool_data['floor_margin_pct']:.2f}% margin floor "
            f"({tool_data['gross_margin_pct']:.2f}% gross margin) but requires {tool_data['approver_required']} "
            f"approval: {reasons_joined}"
        )
    else:
        rationale = (
            f"Rejected due to margin floor violation: {tool_data['gross_margin_pct']:.2f}% gross margin "
            f"falls below the {tool_data['floor_margin_pct']:.2f}% floor for {tool_data['sku_code']}. "
            f"Maximum floor-compliant discount is {tool_data['max_discount_at_floor_pct']:.2f}%; "
            f"recommended counter-offer is {tool_data['suggested_counter_discount_pct']:.1f}%."
        )

    return DealDeskDecision(
        decision=decision,
        sku_code=tool_data["sku_code"],
        sku_name=tool_data["sku_name"],
        account_name=tool_data["account_name"],
        account_tier=tool_data["account_tier"],
        credit_status=tool_data["credit_status"],
        quantity=int(tool_data["quantity"]),
        requested_discount_pct=float(tool_data["requested_discount_pct"]),
        list_unit_price=float(tool_data["list_unit_price"]),
        net_unit_price=float(tool_data["net_unit_price"]),
        total_list_price=float(tool_data["total_list_price"]),
        total_net_price=float(tool_data["total_net_price"]),
        gross_margin_pct=float(tool_data["gross_margin_pct"]),
        floor_margin_pct=float(tool_data["floor_margin_pct"]),
        margin_buffer_pct=float(tool_data["margin_buffer_pct"]),
        max_discount_at_floor_pct=float(tool_data["max_discount_at_floor_pct"]),
        suggested_counter_discount_pct=tool_data.get("suggested_counter_discount_pct"),
        approver_required=tool_data["approver_required"],
        escalation_reasons=list(tool_data.get("escalation_reasons") or []),
        rationale=rationale,
    )


class FinanceAgentExecutor(AgentExecutor):
    """A2A v1.0 AgentExecutor backed by Gemini + read-only FastMCP stdio server."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        use_mock_llm: bool | None = None,
        gemini_model: str | None = None,
    ) -> None:
        self.db_path = resolve_db_path(db_path)
        self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
        if use_mock_llm is None:
            env_mock = os.getenv("USE_MOCK_LLMS", "").strip().lower()
            self.use_mock_llm = env_mock in ("1", "true", "yes") or not bool(os.getenv("GEMINI_API_KEY"))
        else:
            self.use_mock_llm = use_mock_llm

    def _mcp_server_params(self) -> StdioServerParameters:
        env = os.environ.copy()
        env["FINANCE_DB_PATH"] = str(self.db_path)
        return StdioServerParameters(
            command=sys.executable,
            args=[str(MCP_SERVER_PATH)],
            env=env,
        )

    async def _evaluate_with_mcp(self, user_input: str) -> DealDeskDecision:
        """Spawn finance_mcp.py via stdio and evaluate the deal via Gemini or deterministic tool driver."""
        async with stdio_client(self._mcp_server_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                if not self.use_mock_llm:
                    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
                    response = await client.aio.models.generate_content(
                        model=self.gemini_model,
                        contents=user_input,
                        config=genai_types.GenerateContentConfig(
                            tools=[session],
                            system_instruction=FINANCE_SYSTEM_PROMPT,
                            temperature=0.0,
                        ),
                    )
                    raw_text = response.text or ""
                    return DealDeskDecision.model_validate_json(_extract_json_block(raw_text))

                # Deterministic offline path: still calls the REAL FastMCP server over stdio!
                parsed = parse_deal_request_fields(user_input)
                tool_args: dict[str, Any] = {
                    "sku_code": parsed["sku_code"],
                    "quantity": parsed["quantity"],
                    "discount_pct": parsed["discount_pct"],
                }
                if parsed.get("account_query"):
                    tool_args["account_query"] = parsed["account_query"]

                mcp_result = await session.call_tool("calculate_deal_margin", tool_args)
                tool_data = _extract_mcp_tool_json(mcp_result)
                return _build_decision_from_tool_output(tool_data)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or str(uuid4())
        context_id = context.context_id or str(uuid4())
        updater = TaskUpdater(event_queue, task_id, context_id)

        if not context.current_task:
            initial_task = Task(
                id=task_id,
                context_id=context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                history=[context.message] if context.message else [],
            )
            await event_queue.enqueue_event(initial_task)
        await updater.start_work()

        try:
            user_input = context.get_user_input()
            if not user_input or not user_input.strip():
                raise ValueError("Empty deal review request received.")

            decision = await self._evaluate_with_mcp(user_input)
            decision_json = decision.model_dump_json()

            await updater.add_artifact(
                parts=[Part(text=decision_json, media_type="application/json")],
                name="deal_desk_decision",
            )
            await updater.complete(
                message=updater.new_agent_message(
                    parts=[Part(text=decision_json, media_type="application/json")]
                )
            )
        except Exception as exc:
            error_payload = json.dumps({"error": str(exc)})
            await updater.failed(
                message=updater.new_agent_message(
                    parts=[Part(text=error_payload, media_type="application/json")]
                )
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or str(uuid4())
        context_id = context.context_id or str(uuid4())
        updater = TaskUpdater(event_queue, task_id, context_id)
        await updater.cancel()
