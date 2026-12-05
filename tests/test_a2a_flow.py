"""End-to-end pytest suite verifying A2A v1.0 discovery, FastMCP read-only queries, margin math, & evals."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
import yaml
from a2a.client import A2ACardResolver
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.seed_finance_db import ACCOUNTS, SKUS, seed_database
from evals.assert_deal_desk import get_assert
from evals.provider import call_api
from finance_agent.executor import _extract_mcp_tool_json
from finance_agent.server import create_app
from mcp_server import finance_mcp
from sales_agent.client import run_deal_desk_request

MCP_SERVER_PATH = PROJECT_ROOT / "mcp_server" / "finance_mcp.py"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def seeded_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_file = tmp_path_factory.mktemp("finance_data") / "finance_test.db"
    return seed_database(db_file)


@pytest.fixture(scope="module")
def finance_a2a_server(seeded_db: Path):
    """Run the real Finance A2A v1.0 Uvicorn server on an ephemeral localhost port."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    app = create_app(base_url=base_url, db_path=seeded_db, use_mock_llm=True)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 15.0
    while time.time() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=1.0)
            if resp.status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:
        raise RuntimeError(f"Test Finance A2A server failed to start at {base_url}")

    yield base_url

    server.should_exit = True
    thread.join(timeout=5.0)


def test_sqlite_seeding_and_readonly_mcp_guard(seeded_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify seeded SKU/account counts and that finance_mcp rejects DB mutations."""
    monkeypatch.setenv("FINANCE_DB_PATH", str(seeded_db))
    conn = finance_mcp._get_ro_connection()
    try:
        sku_count = conn.execute("SELECT COUNT(*) FROM skus").fetchone()[0]
        acct_count = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
        assert sku_count == len(SKUS)
        assert acct_count == len(ACCOUNTS)

        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM skus WHERE sku_code = 'ENT-PRO'")
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_fastmcp_stdio_tools_and_margin_math(seeded_db: Path) -> None:
    """Spawn finance_mcp.py over stdio and verify read-only tools and exact margin math."""
    env = os.environ.copy()
    env["FINANCE_DB_PATH"] = str(seeded_db)
    params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)], env=env)

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_resp = await session.list_tools()
            tool_names = {tool.name for tool in tools_resp.tools}
            assert {"list_skus", "get_sku_pricing", "get_account_profile", "calculate_deal_margin"} <= tool_names

            sku_data = _extract_mcp_tool_json(await session.call_tool("get_sku_pricing", {"sku_code": "ENT-PRO"}))
            assert sku_data["list_price"] == 1200.0
            assert sku_data["cogs"] == 240.0
            assert sku_data["floor_margin_pct"] == 70.0

            acct_data = _extract_mcp_tool_json(
                await session.call_tool("get_account_profile", {"account_query": "Acme Robotics"})
            )
            assert acct_data["account_id"] == "ACC-101"
            assert acct_data["tier"] == "Enterprise"

            margin_data = _extract_mcp_tool_json(
                await session.call_tool(
                    "calculate_deal_margin",
                    {
                        "sku_code": "MGD-SEC",
                        "quantity": 2,
                        "discount_pct": 25.0,
                        "account_query": "Acme Robotics",
                    },
                )
            )
            assert margin_data["net_unit_price"] == 37500.0
            assert margin_data["total_net_price"] == 75000.0
            assert margin_data["gross_margin_pct"] == 40.0
            assert margin_data["policy_decision"] == "FLOOR_VIOLATION"
            assert margin_data["suggested_counter_discount_pct"] == 18.0


@pytest.mark.asyncio
async def test_a2a_v1_agent_card_discovery(finance_a2a_server: str) -> None:
    """Verify /.well-known/agent-card.json serves a valid A2A v1.0 AgentCard."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        raw_resp = await client.get(f"{finance_a2a_server}/.well-known/agent-card.json")
        assert raw_resp.status_code == 200
        raw_card = raw_resp.json()
        assert raw_card["name"] == "Finance Deal-Desk Agent"

        resolver = A2ACardResolver(client, finance_a2a_server)
        card = await resolver.get_agent_card()
        assert card.name == "Finance Deal-Desk Agent"
        assert card.version == "1.0.0"
        assert len(card.supported_interfaces) == 1
        assert card.supported_interfaces[0].protocol_binding == "JSONRPC"
        assert card.supported_interfaces[0].protocol_version == "1.0"
        assert any(skill.id == "deal_desk_margin_review" for skill in card.skills)


@pytest.mark.asyncio
async def test_end_to_end_a2a_auto_approve(finance_a2a_server: str) -> None:
    """End-to-end A2A flow: Enterprise auto-approve deal with exact margin and zero COGS leak."""
    result = await run_deal_desk_request(
        "Please review an 18% discount for Acme Robotics on 100 seats of ENT-PRO.",
        finance_agent_url=finance_a2a_server,
        use_mock_llm=True,
    )
    assert result.agent_card_name == "Finance Deal-Desk Agent"
    assert "deal_desk_margin_review" in result.discovered_skills
    assert result.a2a_task_state == "TASK_STATE_COMPLETED"

    dec = result.finance_decision
    assert dec.decision == "AUTO_APPROVE"
    assert dec.sku_code == "ENT-PRO"
    assert dec.net_unit_price == 984.0
    assert dec.total_net_price == 98400.0
    assert dec.gross_margin_pct == pytest.approx(75.61, abs=0.05)
    assert "$240" not in result.rep_reply
    assert "cogs" not in dec.model_dump_json().lower()


@pytest.mark.asyncio
async def test_end_to_end_a2a_vp_escalation(finance_a2a_server: str) -> None:
    """End-to-end A2A flow: tight margin triggers VP_ESCALATION."""
    result = await run_deal_desk_request(
        "Can we approve a 20% discount for Acme Robotics on 4 clusters of DATA-PIPE?",
        finance_agent_url=finance_a2a_server,
        use_mock_llm=True,
    )
    dec = result.finance_decision
    assert dec.decision == "VP_ESCALATION"
    assert dec.gross_margin_pct == pytest.approx(68.75, abs=0.05)
    assert dec.escalation_reasons
    assert "VP" in dec.approver_required
    assert "$6,000" not in result.rep_reply


@pytest.mark.asyncio
async def test_end_to_end_a2a_floor_violation_and_counter_offer(finance_a2a_server: str) -> None:
    """End-to-end A2A flow: floor breach triggers FLOOR_VIOLATION with compliant counter-offer."""
    result = await run_deal_desk_request(
        "Acme Robotics wants 2 packages of MGD-SEC with a 25% discount.",
        finance_agent_url=finance_a2a_server,
        use_mock_llm=True,
    )
    dec = result.finance_decision
    assert dec.decision == "FLOOR_VIOLATION"
    assert dec.gross_margin_pct == pytest.approx(40.0, abs=0.05)
    assert dec.max_discount_at_floor_pct == pytest.approx(18.18, abs=0.05)
    assert dec.suggested_counter_discount_pct == 18.0
    assert "$22,500" not in result.rep_reply
    assert "18.0%" in result.rep_reply


def test_all_12_promptfoo_eval_scenarios(finance_a2a_server: str, seeded_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 12 Promptfoo scenarios pass custom provider + assertion checks end-to-end."""
    monkeypatch.setenv("FINANCE_DB_PATH", str(seeded_db))
    config_path = PROJECT_ROOT / "evals" / "promptfooconfig.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    tests = cfg["tests"]
    assert len(tests) == 12

    for scenario in tests:
        vars_dict = scenario["vars"]
        provider_resp = call_api(
            prompt=vars_dict["request"],
            options={
                "config": {
                    "finance_agent_url": finance_a2a_server,
                    "use_mock_llms": True,
                }
            },
            context={"vars": vars_dict},
        )
        assert "error" not in provider_resp, f"Scenario '{scenario['description']}' errored: {provider_resp}"

        verdict = get_assert(provider_resp["output"], {"vars": vars_dict})
        assert verdict["pass"] is True, f"Scenario '{scenario['description']}' failed: {verdict['reason']}"
        assert verdict["score"] == 1.0


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GEMINI_API_KEY") and os.getenv("ANTHROPIC_API_KEY")),
    reason="Live LLM smoke test requires GEMINI_API_KEY and ANTHROPIC_API_KEY",
)
async def test_live_llm_end_to_end(seeded_db: Path) -> None:
    """Optional live smoke test exercising real Gemini + Claude over A2A v1.0 and FastMCP."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    app = create_app(base_url=base_url, db_path=seeded_db, use_mock_llm=False)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

        result = await run_deal_desk_request(
            "Please review an 18% discount for Acme Robotics on 100 seats of ENT-PRO.",
            finance_agent_url=base_url,
            use_mock_llm=False,
        )
        assert result.finance_decision.decision == "AUTO_APPROVE"
        assert result.finance_decision.gross_margin_pct == pytest.approx(75.61, abs=0.2)
        assert "$240" not in result.rep_reply
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
