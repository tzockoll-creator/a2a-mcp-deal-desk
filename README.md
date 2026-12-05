# A2A + MCP Deal-Desk: Sales-to-Finance Multi-Agent System

![Sales-to-Finance A2A + MCP Deal-Desk Demo](demo.gif)

A reference multi-agent Deal-Desk system demonstrating how **A2A v1.0 (Agent-to-Agent Protocol)** and **MCP (Model Context Protocol)** complement each other across organizational trust boundaries:

- **Finance Agent (`Gemini` + `FastMCP` + `A2A v1.0 Server`)** owns private, read-only MCP access to Finance's SQLite pricing & COGS database (`skus` + `accounts`), evaluates gross margin and policy compliance, and exposes an A2A v1.0 `AgentCard` at `/.well-known/agent-card.json`.
- **Sales Agent (`Claude` + `A2A v1.0 Client`)** dynamically discovers the Finance Agent's `AgentCard`, dispatches an A2A JSON-RPC Task, receives a structured approval verdict (**without ever accessing Finance's DB or seeing raw COGS**), and drafts an actionable reply for the sales rep.

---

## Architecture

```mermaid
sequenceDiagram
    participant Rep as Sales Rep / CLI / Promptfoo
    participant Sales as Sales Agent (Claude)
    participant A2A as Finance A2A Server (Uvicorn :8001)
    participant Fin as Finance Executor (Gemini)
    participant MCP as Finance FastMCP (stdio)
    participant DB as SQLite (finance.db, RO)

    Rep->>Sales: Natural-language discount request
    Sales->>A2A: GET /.well-known/agent-card.json
    A2A-->>Sales: A2A v1.0 AgentCard (skills, JSONRPC binding)
    Sales->>A2A: A2A JSON-RPC message/send (Deal Review Task)
    A2A->>Fin: FinanceAgentExecutor.execute()
    Fin->>MCP: MCP tools (get_account_profile, get_sku_pricing, calculate_deal_margin)
    MCP->>DB: Read-only SQL (?mode=ro, PRAGMA query_only=ON)
    DB-->>MCP: List price, COGS, floor margin, account credit/tier
    MCP-->>Fin: Exact margin & policy calculation
    Fin-->>A2A: Structured DealDeskDecision (raw COGS stripped)
    A2A-->>Sales: Completed A2A Task + Artifact
    Sales-->>Rep: Actionable Sales Rep Reply
```

### Why Both A2A and MCP?
- **MCP** connects an agent *vertically* to its own private data and tools (`Finance Agent -> finance_mcp.py -> SQLite RO`).
- **A2A v1.0** connects autonomous agents *horizontally* across teams (`Sales Agent -> Finance Agent`), enforcing separation of duties so raw internal COGS never leaves Finance.

---

## Project Structure

```text
├── .env.example                    # ANTHROPIC_API_KEY, GEMINI_API_KEY, model defaults
├── requirements.txt                # a2a-sdk, fastmcp, anthropic, google-genai, uvicorn, pydantic, pytest
├── demo.gif                        # Walkthrough demo recording
├── data/
│   └── seed_finance_db.py          # Idempotent SQLite seeder: skus (list price, COGS, floor margin) + accounts
├── mcp_server/
│   └── finance_mcp.py              # FastMCP stdio server exposing read-only pricing & COGS tools
├── finance_agent/
│   ├── agent_card.py               # A2A v1.0 AgentCard (/.well-known/agent-card.json)
│   ├── executor.py                 # Gemini agent querying finance_mcp.py & computing deal margin
│   └── server.py                   # Uvicorn/Starlette A2A v1.0 server on port 8001
├── sales_agent/
│   └── client.py                   # Claude orchestrator: discovers card -> sends A2A Task -> drafts rep reply
├── tests/
│   └── test_a2a_flow.py            # End-to-end pytest verifying discovery, MCP query, margin math, & evals
└── evals/
    ├── promptfooconfig.yaml        # 12 deal-desk scenarios (auto-approve, VP escalation, floor violation)
    ├── provider.py                 # Promptfoo custom Python provider
    └── assert_deal_desk.py         # Custom assertions: decision, margin math, counter-offer, & no COGS leak
```

---

## Deal-Desk Approval Policy

| Decision | Policy Rule |
|---|---|
| **`AUTO_APPROVE`** | Gross margin $\ge$ floor + 5 pts, discount within tier cap ($\le 15\%$ SMB/Mid-Market, $\le 20\%$ Enterprise/Strategic), total net value $< \$250\text{k}$, and account credit status is `Good`. |
| **`VP_ESCALATION`** | Gross margin meets floor ($\ge$ floor), but triggers tight margin ($<$ floor + 5 pts), discount above tier cap, large deal ($\ge \$250\text{k}$), or account credit status `Watch`/`Hold`. |
| **`FLOOR_VIOLATION`** | Gross margin $<$ SKU floor margin (regardless of account tier). Rejected with a floor-compliant counter-offer discount. |

---

## Quickstart

### 1. Setup & Seed Database

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Add ANTHROPIC_API_KEY and GEMINI_API_KEY
python data/seed_finance_db.py
```

### 2. Start the Finance A2A Server (Terminal 1)

```bash
python -m finance_agent.server
```

Verify A2A v1.0 AgentCard discovery:
```bash
curl http://127.0.0.1:8001/.well-known/agent-card.json
```

### 3. Run the Sales Agent Orchestrator (Terminal 2)

```bash
python -m sales_agent.client "Please review an 18% discount for Acme Robotics on 100 seats of ENT-PRO."
```

> **Offline / CI Mode**: Set `USE_MOCK_LLMS=true` in `.env` (or omit API keys) to run the full HTTP A2A v1.0 discovery, JSON-RPC task flow, FastMCP stdio subprocess, and read-only SQLite margin math deterministically with zero API calls.

---

## Testing & Promptfoo Evals

### End-to-End Pytest Suite

Verifies SQLite read-only guards, FastMCP stdio tools, A2A v1.0 AgentCard discovery, all 3 decision paths, zero COGS leakage, and all 12 Promptfoo scenarios:

```bash
pytest -v tests/test_a2a_flow.py
```

### Promptfoo 12-Scenario Deal-Desk Evals

Covers 4 `AUTO_APPROVE`, 4 `VP_ESCALATION`, and 4 `FLOOR_VIOLATION` scenarios, asserting exact decisions, $\pm 0.15\%$ margin accuracy against SQLite ground truth, floor-compliant counter-offers, and COGS privacy:

```bash
npx promptfoo@latest eval -c evals/promptfooconfig.yaml
```
