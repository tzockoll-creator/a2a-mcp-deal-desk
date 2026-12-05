"""Uvicorn ASGI server exposing the Finance Agent over A2A v1.0 on port 8001."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from data.seed_finance_db import resolve_db_path, seed_database
from finance_agent.agent_card import build_finance_agent_card
from finance_agent.executor import FinanceAgentExecutor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def create_app(
    base_url: str | None = None,
    db_path: str | Path | None = None,
    use_mock_llm: bool | None = None,
) -> Starlette:
    """Build the A2A v1.0 Starlette application with /.well-known/agent-card.json and JSON-RPC."""
    resolved_db = resolve_db_path(db_path)
    if not resolved_db.exists():
        seed_database(resolved_db)

    agent_card = build_finance_agent_card(base_url=base_url)
    executor = FinanceAgentExecutor(db_path=resolved_db, use_mock_llm=use_mock_llm)
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "agent": agent_card.name,
                "version": agent_card.version,
                "protocol_version": "1.0",
            }
        )

    routes = [
        Route("/health", health, methods=["GET"]),
        *create_agent_card_routes(agent_card),
        *create_jsonrpc_routes(request_handler=request_handler, rpc_url="/"),
    ]
    return Starlette(routes=routes)


app = create_app()


def main() -> None:
    host = os.getenv("FINANCE_AGENT_HOST", "127.0.0.1")
    port = int(os.getenv("FINANCE_AGENT_PORT", "8001"))
    base_url = os.getenv("FINANCE_AGENT_URL", f"http://{host}:{port}")
    uvicorn.run(create_app(base_url=base_url), host=host, port=port)


if __name__ == "__main__":
    main()
