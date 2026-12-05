"""Sales Agent (Claude orchestrator): discovers Finance A2A card -> sends A2A Task -> drafts rep reply."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import anthropic
import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.types import AgentCard, Message, Part, Role, SendMessageRequest, TaskState
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from finance_agent.executor import DealDeskDecision, _extract_json_block

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class SalesOrchestrationResult(BaseModel):
    """End-to-end result from Sales Agent discovering Finance Agent, running A2A Task, and drafting reply."""

    agent_card_name: str
    agent_card_version: str
    agent_card_url: str
    discovered_skills: list[str] = Field(default_factory=list)
    a2a_task_id: str | None = None
    a2a_task_state: str
    finance_decision: DealDeskDecision | None = None
    rejection_reason: str | None = None
    rejection_code: str | None = None
    rep_reply: str


SALES_SYSTEM_PROMPT = """You are the Sales Deal-Desk Assistant helping B2B account executives get fast pricing approvals.
You have discovered the Finance Deal-Desk Agent over A2A and can submit deal reviews using the `request_finance_deal_review` tool.

Rules:
1. Always call `request_finance_deal_review` with the exact account name/ID (empty string if none was provided), SKU code (or product name), quantity, and requested discount % before answering. Do NOT invent or substitute an account name if the rep omitted it.
2. Once Finance returns its structured decision, draft a clear, concise, actionable reply to the sales rep:
   - Clearly state the outcome: Auto-Approved, VP Escalation Required, Rejected (Below Pricing Floor), or Rejected (Unidentified/Invalid Request).
   - For evaluated deals, summarize net unit price, total net deal value, and required approver.
   - If VP Escalation: list the exact escalation triggers and next approval step.
   - If Floor Violation: state the recommended counter-offer discount returned by Finance.
   - If Finance rejects the request due to an unknown, missing, or invalid account/SKU: clearly report Finance's rejection and ask the rep to verify the exact CRM account name (or account ID) and SKU before resubmitting.
   - NEVER mention, estimate, or speculate about internal COGS, unit cost, gross margin %, or floor margin % figures.
"""


def _extract_decision_text_from_parts(parts: Any) -> str | None:
    for part in parts or []:
        text = getattr(part, "text", None)
        if text and text.strip():
            return text.strip()
    return None


def _format_offline_rep_reply(decision: DealDeskDecision) -> str:
    """Format a deterministic, rep-ready reply from Finance's sanitized A2A decision."""
    header_map = {
        "AUTO_APPROVE": "STATUS: AUTO-APPROVED",
        "VP_ESCALATION": "STATUS: VP ESCALATION REQUIRED",
        "FLOOR_VIOLATION": "STATUS: REJECTED — PRICING FLOOR VIOLATION",
    }
    lines = [
        header_map[decision.decision],
        (
            f"Deal: {decision.account_name} ({decision.account_tier}, Credit: {decision.credit_status}) — "
            f"{decision.quantity}x {decision.sku_code} ({decision.sku_name}) at "
            f"{decision.requested_discount_pct:.1f}% discount"
        ),
        (
            f"Pricing: Net unit price ${decision.net_unit_price:,.2f} "
            f"(list ${decision.list_unit_price:,.2f}) | Total net value: ${decision.total_net_price:,.2f}"
        ),
        f"Approver: {decision.approver_required}",
    ]

    if decision.decision == "AUTO_APPROVE":
        lines.append("Next Step: You are cleared to send this quote directly to the customer.")
    elif decision.decision == "VP_ESCALATION":
        reasons = "; ".join(decision.escalation_reasons)
        lines.append(f"Escalation Triggers: {reasons}")
        lines.append(
            f"Next Step: Route this quote to {decision.approver_required} with deal justification before sending."
        )
    else:
        counter_line = (
            f"Recommended counter-offer: reprice at up to {decision.suggested_counter_discount_pct:.0f}% discount."
            if decision.suggested_counter_discount_pct is not None
            else "Reprice to meet Finance pricing thresholds."
        )
        lines.append(
            f"Next Step: Cannot approve at {decision.requested_discount_pct:.1f}% off. {counter_line}"
        )

    return "\n".join(lines)


def _format_offline_rejection_reply(rejection_code: str | None, rejection_reason: str) -> str:
    """Format a deterministic rep-ready reply when Finance rejects an unidentified/invalid request."""
    code_label = rejection_code or "REJECTED"
    return "\n".join(
        [
            f"STATUS: REJECTED — {code_label}",
            f"Reason: {rejection_reason}",
            "Next Step: Verify the exact CRM account name (or account ID) and product SKU, then resubmit.",
        ]
    )


def _parse_rejection_payload(raw_text: str | None) -> dict[str, str]:
    if raw_text:
        try:
            parsed = json.loads(_extract_json_block(raw_text))
            if isinstance(parsed, dict):
                return {
                    "error": str(parsed.get("error") or raw_text),
                    "error_code": str(parsed.get("error_code") or "REJECTED"),
                }
        except json.JSONDecodeError:
            pass
        return {"error": raw_text, "error_code": "REJECTED"}
    return {"error": "Deal request rejected by Finance.", "error_code": "REJECTED"}


class SalesDealDeskOrchestrator:
    """Discovers the Finance A2A AgentCard, dispatches A2A Tasks, and uses Claude to draft rep replies."""

    def __init__(
        self,
        finance_agent_url: str | None = None,
        anthropic_model: str | None = None,
        use_mock_llm: bool | None = None,
    ) -> None:
        self.finance_agent_url = (
            finance_agent_url or os.getenv("FINANCE_AGENT_URL", "http://127.0.0.1:8001")
        ).rstrip("/")
        self.anthropic_model = anthropic_model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
        if use_mock_llm is None:
            env_mock = os.getenv("USE_MOCK_LLMS", "").strip().lower()
            self.use_mock_llm = env_mock in ("1", "true", "yes") or not bool(os.getenv("ANTHROPIC_API_KEY"))
        else:
            self.use_mock_llm = use_mock_llm

    async def discover_finance_agent(self, httpx_client: httpx.AsyncClient) -> AgentCard:
        """Fetch and validate the Finance Agent's A2A v1.0 AgentCard from /.well-known/agent-card.json."""
        resolver = A2ACardResolver(httpx_client, self.finance_agent_url)
        return await resolver.get_agent_card()

    async def send_a2a_deal_review(
        self,
        httpx_client: httpx.AsyncClient,
        agent_card: AgentCard,
        deal_payload: str,
    ) -> tuple[str | None, str, DealDeskDecision | None, dict[str, str] | None]:
        """Submit an A2A v1.0 SendMessageRequest task to Finance and return decision or structured rejection."""
        config = ClientConfig(httpx_client=httpx_client, streaming=False)
        client = ClientFactory(config).create(agent_card)

        request = SendMessageRequest(
            message=Message(
                message_id=str(uuid4()),
                role=Role.ROLE_USER,
                parts=[Part(text=deal_payload)],
            )
        )

        task_id: str | None = None
        task_state = "TASK_STATE_UNSPECIFIED"
        raw_decision_text: str | None = None

        async for event in client.send_message(request):
            which = event.WhichOneof("payload")
            if which == "task":
                task = event.task
                task_id = task.id or task_id
                task_state = TaskState.Name(task.status.state)
                for artifact in task.artifacts:
                    candidate = _extract_decision_text_from_parts(artifact.parts)
                    if candidate:
                        raw_decision_text = candidate
                if raw_decision_text is None and task.status.HasField("message"):
                    raw_decision_text = _extract_decision_text_from_parts(task.status.message.parts)
            elif which == "artifact_update":
                task_id = event.artifact_update.task_id or task_id
                candidate = _extract_decision_text_from_parts(event.artifact_update.artifact.parts)
                if candidate:
                    raw_decision_text = candidate
            elif which == "status_update":
                task_id = event.status_update.task_id or task_id
                task_state = TaskState.Name(event.status_update.status.state)
                if raw_decision_text is None and event.status_update.status.HasField("message"):
                    raw_decision_text = _extract_decision_text_from_parts(
                        event.status_update.status.message.parts
                    )
            elif which == "message":
                candidate = _extract_decision_text_from_parts(event.message.parts)
                if candidate:
                    raw_decision_text = candidate
                    if task_state == "TASK_STATE_UNSPECIFIED":
                        task_state = "TASK_STATE_COMPLETED"

        if task_state == "TASK_STATE_REJECTED":
            return task_id, task_state, None, _parse_rejection_payload(raw_decision_text)
        if task_state == "TASK_STATE_FAILED":
            raise RuntimeError(f"Finance A2A task failed: {raw_decision_text}")
        if not raw_decision_text:
            raise RuntimeError(f"Finance A2A task returned no decision payload (state={task_state})")

        decision = DealDeskDecision.model_validate_json(_extract_json_block(raw_decision_text))
        return task_id, task_state, decision, None

    async def handle_rep_request(self, rep_request: str) -> SalesOrchestrationResult:
        """Full Sales Agent flow: A2A discovery -> A2A Task to Finance -> rep reply."""
        async with httpx.AsyncClient(timeout=60.0) as httpx_client:
            agent_card = await self.discover_finance_agent(httpx_client)
            discovered_skills = [skill.id for skill in agent_card.skills]
            card_url = (
                agent_card.supported_interfaces[0].url
                if agent_card.supported_interfaces
                else self.finance_agent_url
            )

            if self.use_mock_llm:
                task_id, task_state, decision, rejection = await self.send_a2a_deal_review(
                    httpx_client, agent_card, rep_request
                )
                if rejection is not None:
                    rep_reply = _format_offline_rejection_reply(
                        rejection.get("error_code"), rejection["error"]
                    )
                    return SalesOrchestrationResult(
                        agent_card_name=agent_card.name,
                        agent_card_version=agent_card.version,
                        agent_card_url=card_url,
                        discovered_skills=discovered_skills,
                        a2a_task_id=task_id,
                        a2a_task_state=task_state,
                        finance_decision=None,
                        rejection_reason=rejection["error"],
                        rejection_code=rejection.get("error_code"),
                        rep_reply=rep_reply,
                    )

                assert decision is not None
                rep_reply = _format_offline_rep_reply(decision)
                return SalesOrchestrationResult(
                    agent_card_name=agent_card.name,
                    agent_card_version=agent_card.version,
                    agent_card_url=card_url,
                    discovered_skills=discovered_skills,
                    a2a_task_id=task_id,
                    a2a_task_state=task_state,
                    finance_decision=decision,
                    rep_reply=rep_reply,
                )

            # Live Claude orchestration using native tool-calling backed by A2A v1.0
            claude = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            skill_summary = "; ".join(f"{s.id}: {s.description}" for s in agent_card.skills)
            tools = [
                {
                    "name": "request_finance_deal_review",
                    "description": (
                        f"Send an A2A Task to {agent_card.name} ({card_url}). "
                        f"Discovered capabilities: {skill_summary}"
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "account_name": {
                                "type": "string",
                                "description": "Exact customer company name or CRM account ID (empty string if omitted)",
                            },
                            "sku_code": {"type": "string", "description": "Product SKU code or exact product name"},
                            "quantity": {"type": "integer", "description": "Number of units/seats/clusters/packages"},
                            "discount_pct": {"type": "number", "description": "Requested discount percentage (0-99)"},
                        },
                        "required": ["account_name", "sku_code", "quantity", "discount_pct"],
                    },
                }
            ]

            messages: list[dict[str, Any]] = [{"role": "user", "content": rep_request}]
            captured_task_id: str | None = None
            captured_task_state = "TASK_STATE_UNSPECIFIED"
            captured_decision: DealDeskDecision | None = None
            captured_rejection: dict[str, str] | None = None
            final_reply_chunks: list[str] = []

            for _ in range(4):
                response = await claude.messages.create(
                    model=self.anthropic_model,
                    max_tokens=1024,
                    temperature=0.0,
                    system=SALES_SYSTEM_PROMPT,
                    tools=tools,
                    messages=messages,
                )

                assistant_blocks = response.content
                messages.append({"role": "assistant", "content": assistant_blocks})

                tool_uses = [block for block in assistant_blocks if block.type == "tool_use"]
                if not tool_uses:
                    final_reply_chunks = [
                        block.text for block in assistant_blocks if getattr(block, "type", None) == "text"
                    ]
                    break

                tool_results = []
                for tool_use in tool_uses:
                    a2a_payload = json.dumps(tool_use.input)
                    (
                        captured_task_id,
                        captured_task_state,
                        captured_decision,
                        captured_rejection,
                    ) = await self.send_a2a_deal_review(httpx_client, agent_card, a2a_payload)
                    if captured_rejection is not None:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use.id,
                                "is_error": True,
                                "content": json.dumps(captured_rejection),
                            }
                        )
                    else:
                        assert captured_decision is not None
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use.id,
                                "content": captured_decision.model_dump_json(),
                            }
                        )
                messages.append({"role": "user", "content": tool_results})

            if captured_decision is None and captured_rejection is None:
                # Fallback safety: ensure A2A review always runs if Claude didn't invoke tool
                (
                    captured_task_id,
                    captured_task_state,
                    captured_decision,
                    captured_rejection,
                ) = await self.send_a2a_deal_review(httpx_client, agent_card, rep_request)

            if captured_rejection is not None:
                rep_reply = "\n".join(final_reply_chunks).strip() or _format_offline_rejection_reply(
                    captured_rejection.get("error_code"), captured_rejection["error"]
                )
                return SalesOrchestrationResult(
                    agent_card_name=agent_card.name,
                    agent_card_version=agent_card.version,
                    agent_card_url=card_url,
                    discovered_skills=discovered_skills,
                    a2a_task_id=captured_task_id,
                    a2a_task_state=captured_task_state,
                    finance_decision=None,
                    rejection_reason=captured_rejection["error"],
                    rejection_code=captured_rejection.get("error_code"),
                    rep_reply=rep_reply,
                )

            assert captured_decision is not None
            rep_reply = "\n".join(final_reply_chunks).strip() or _format_offline_rep_reply(captured_decision)
            return SalesOrchestrationResult(
                agent_card_name=agent_card.name,
                agent_card_version=agent_card.version,
                agent_card_url=card_url,
                discovered_skills=discovered_skills,
                a2a_task_id=captured_task_id,
                a2a_task_state=captured_task_state,
                finance_decision=captured_decision,
                rep_reply=rep_reply,
            )


async def run_deal_desk_request(
    rep_request: str,
    finance_agent_url: str | None = None,
    use_mock_llm: bool | None = None,
) -> SalesOrchestrationResult:
    """Convenience entry point to execute a full Sales -> Finance A2A deal review."""
    orchestrator = SalesDealDeskOrchestrator(
        finance_agent_url=finance_agent_url,
        use_mock_llm=use_mock_llm,
    )
    return await orchestrator.handle_rep_request(rep_request)


def main() -> None:
    if len(sys.argv) < 2:
        prompt = "Please review an 18% discount for Acme Robotics on 100 seats of ENT-PRO."
    else:
        prompt = " ".join(sys.argv[1:])

    result = asyncio.run(run_deal_desk_request(prompt))
    print(f"Discovered A2A Agent: {result.agent_card_name} v{result.agent_card_version} ({result.agent_card_url})")
    print(f"A2A Task: {result.a2a_task_id} [{result.a2a_task_state}]")
    print("-" * 60)
    print(result.rep_reply)


if __name__ == "__main__":
    main()
