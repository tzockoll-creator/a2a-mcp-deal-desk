# A2A + MCP Deal-Desk: Sales-to-Finance Multi-Agent System

![Sales-to-Finance A2A + MCP Deal-Desk Demo](demo.gif)

A reference multi-agent Deal-Desk system demonstrating how **A2A v1.0 (Agent-to-Agent Protocol)** and **MCP (Model Context Protocol)** complement each other across organizational trust boundaries:

- **Finance Agent (`Gemini` + `FastMCP` + `A2A v1.0 Server`)** owns private, read-only MCP access to Finance's SQLite pricing & COGS database (`skus` + `accounts`). In live mode, Gemini is restricted strictly to **structured parameter extraction** (using only the public SKU code/name list—never seeing COGS or margins). Python code invokes `calculate_deal_margin` over FastMCP and builds the sanitized `DealDeskDecision`, returning only net pricing, verdict, approver, sanitized reasons, and a whole-percent counter-offer (**no COGS, no gross margin %, no floor %, no max-discount-at-floor %**).
- **Sales Agent (`Claude` + `A2A v1.0 Client`)** dynamically discovers the Finance Agent's `AgentCard`, dispatches an A2A JSON-RPC Task, receives either a sanitized approval verdict or a native A2A `TASK_STATE_REJECTED` response for unidentified accounts/SKUs, and drafts an actionable reply for the sales rep.

---

## Architecture

```mermaid
sequenceDiagram
    participant Rep as Sales Rep / CLI / Promptfoo
    participant Sales as Sales Agent (Claude)
    participant A2A as Finance A2A Server (Uvicorn :8001)
    participant Fin as Finance Executor
    participant LLM as Gemini (Extraction Only)
    participant MCP as Finance FastMCP (stdio, RO)
    participant DB as SQLite (finance.db, RO)

    Rep->>Sales: Natural-language discount request
    Sales->>A2A: GET /.well-known/agent-card.json
    A2A-->>Sales: A2A v1.0 AgentCard (skills, JSONRPC binding)
    Sales->>A2A: A2A JSON-RPC message/send (Deal Review Task)
    A2A->>Fin: FinanceAgentExecutor.execute()
    Fin->>MCP: list_skus() (public catalog only)
    Fin->>LLM: Structured extraction (account, SKU, qty, discount %)
    LLM-->>Fin: ExtractedDealRequest (never sees COGS/margins)
    Fin->>MCP: calculate_deal_margin() in code
    MCP->>DB: Strict exact-match read-only SQL (?mode=ro, PRAGMA query_only=ON)
    DB-->>MCP: List price, COGS, floor margin, account credit/tier
    MCP-->>Fin: Internal math & policy verdict (or unknown/missing error)
    Fin-->>A2A: DealDeskDecision (COGS & margin/floor % stripped) or TASK_STATE_REJECTED
    A2A-->>Sales: Completed or Rejected A2A Task
    Sales-->>Rep: Actionable Sales Rep Reply
```

### Why Both A2A and MCP?
- **MCP** connects an agent *vertically* to its own private data and tools (`Finance Agent -> finance_mcp.py -> SQLite RO`).
- **A2A v1.0** connects autonomous agents *horizontally* across teams (`Sales Agent -> Finance Agent`), enforcing separation of duties so neither raw COGS nor algebraically derivable margin/floor percentages ever leave Finance.

---

## Project Structure

```text
├── .env.example                      # ANTHROPIC_API_KEY, GEMINI_API_KEY, model defaults
├── requirements.txt                  # a2a-sdk, fastmcp, anthropic, google-genai, uvicorn, pydantic, pytest
├── demo.gif                          # Walkthrough demo recording
├── data/
│   └── seed_finance_db.py            # Idempotent SQLite seeder: skus (list price, COGS, floor margin) + accounts
├── mcp_server/
│   └── finance_mcp.py                # FastMCP stdio server exposing read-only pricing & COGS tools
├── finance_agent/
│   ├── agent_card.py                 # A2A v1.0 AgentCard (/.well-known/agent-card.json)
│   ├── executor.py                   # Extraction-only Gemini + code-owned MCP evaluation & sanitized decisions
│   └── server.py                     # Uvicorn/Starlette A2A v1.0 server on port 8001
├── sales_agent/
│   └── client.py                     # Claude orchestrator: discovers card -> sends A2A Task -> drafts rep reply
├── tests/
│   └── test_a2a_flow.py              # End-to-end pytest verifying discovery, MCP math, fail-closed rejections, & evals
└── evals/
    ├── scenarios.yaml                # 16 deal-desk scenarios (approve, escalate, floor violation, rejections, privacy)
    ├── promptfooconfig.yaml          # Live LLM Promptfoo config (fails fast without API keys)
    ├── promptfooconfig.offline.yaml  # Explicit offline CI Promptfoo config (deterministic parser + real A2A/MCP)
    ├── provider.py                   # Promptfoo custom Python provider
    └── assert_deal_desk.py           # Assertions: decisions, net pricing, rejections, & COGS/margin non-leakage
```

---

## Deal-Desk Approval Policy

| Outcome | Policy Rule |
|---|---|
| **`AUTO_APPROVE`** | Identified account with `Good` credit, gross margin $\ge$ floor + 5 pts, discount within tier cap ($\le 15\%$ SMB/Mid-Market, $\le 20\%$ Enterprise/Strategic), and total net value $< \$250\text{k}$. |
| **`VP_ESCALATION`** | Identified account meeting the SKU floor, but triggering tight margin buffer ($<$ floor + 5 pts), discount above tier cap, large deal ($\ge \$250\text{k}$), or account credit status `Watch`/`Hold`. |
| **`FLOOR_VIOLATION`** | Gross margin $<$ SKU floor margin (regardless of account tier). Rejected with a whole-percent floor-compliant counter-offer discount. |
| **`TASK_STATE_REJECTED`** | Fails closed when the customer account or SKU is missing, unknown, or not an exact match (never defaults to Mid-Market / Good or silently picks a fuzzy `LIKE` row). |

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

> **Offline / CI Mode**: Set `USE_MOCK_LLMS=true` in `.env` (or omit API keys for the CLI) to run the full HTTP A2A v1.0 discovery, JSON-RPC task flow, FastMCP stdio subprocess, and read-only SQLite margin math deterministically with zero API calls.

---

## Testing & Promptfoo Evals

### End-to-End Pytest Suite

Verifies SQLite read-only guards, FastMCP internal margin math, strict entity lookups, A2A v1.0 AgentCard discovery, all 3 decision paths + `TASK_STATE_REJECTED` fail-closed flows, mocked live-Gemini extraction isolation, zero COGS/margin leakage, and all 16 Promptfoo scenarios:

```bash
pytest -v tests/test_a2a_flow.py
```

### Promptfoo 16-Scenario Deal-Desk Evals

**Live LLM Evals** (default config; fails fast if `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` is missing):
```bash
npx promptfoo@latest eval -c evals/promptfooconfig.yaml
```

**Explicit Offline CI Evals** (real A2A + real FastMCP + deterministic parser):
```bash
npx promptfoo@latest eval -c evals/promptfooconfig.offline.yaml
```
