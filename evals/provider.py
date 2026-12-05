"""Promptfoo custom Python provider wiring the Sales Agent -> Finance A2A -> FastMCP flow."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import uvicorn
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from data.seed_finance_db import resolve_db_path, seed_database
from finance_agent.server import create_app
from sales_agent.client import run_deal_desk_request

_SERVER_LOCK = threading.Lock()
_STARTED_SERVERS: dict[str, bool] = {}


def _is_server_healthy(base_url: str) -> bool:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def _resolve_mock_mode(config: dict[str, Any]) -> bool:
    """Default to live LLM mode unless offline/mock mode is explicitly requested."""
    use_mock_cfg = config.get("use_mock_llms")
    if use_mock_cfg is not None:
        return bool(use_mock_cfg)

    env_mock = os.getenv("USE_MOCK_LLMS", "").strip().lower()
    if env_mock in ("1", "true", "yes"):
        return True
    if env_mock in ("0", "false", "no"):
        return False

    # Never silently fall back to mock mode when running evals without explicit opt-in.
    return False


def _ensure_finance_server(base_url: str, use_mock_llms: bool) -> None:
    """Seed finance.db if missing and boot an in-process Uvicorn A2A server if not already up."""
    normalized_url = base_url.rstrip("/")
    with _SERVER_LOCK:
        db_path = resolve_db_path()
        if not db_path.exists():
            seed_database(db_path)

        if normalized_url in _STARTED_SERVERS:
            if _STARTED_SERVERS[normalized_url] != use_mock_llms:
                raise RuntimeError(
                    f"Finance A2A server at {normalized_url} is already running with "
                    f"use_mock_llms={_STARTED_SERVERS[normalized_url]}, cannot switch to {use_mock_llms}."
                )
            return

        if _is_server_healthy(normalized_url):
            _STARTED_SERVERS[normalized_url] = use_mock_llms
            return

        parsed = urlparse(normalized_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8001

        app = create_app(
            base_url=normalized_url,
            db_path=db_path,
            use_mock_llm=use_mock_llms,
        )
        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)

        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        deadline = time.time() + 15.0
        while time.time() < deadline:
            if _is_server_healthy(normalized_url):
                _STARTED_SERVERS[normalized_url] = use_mock_llms
                return
            time.sleep(0.15)

        raise RuntimeError(f"Finance A2A server failed to become healthy at {normalized_url}")


def call_api(prompt: str, options: dict[str, Any] | None = None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Promptfoo Python provider entry point."""
    config = (options or {}).get("config", {})
    base_url = config.get("finance_agent_url") or os.getenv("FINANCE_AGENT_URL", "http://127.0.0.1:8001")
    use_mock_llms = _resolve_mock_mode(config)

    if not use_mock_llms:
        missing_keys = [
            key for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY") if not os.getenv(key)
        ]
        if missing_keys:
            return {
                "error": (
                    f"Live LLM eval mode requires {', '.join(missing_keys)}. "
                    "Provide API keys or explicitly run the offline suite "
                    "(evals/promptfooconfig.offline.yaml or USE_MOCK_LLMS=true)."
                )
            }

    try:
        _ensure_finance_server(base_url, use_mock_llms=use_mock_llms)
        result = asyncio.run(
            run_deal_desk_request(
                rep_request=prompt,
                finance_agent_url=base_url,
                use_mock_llm=use_mock_llms,
            )
        )
        output_payload = result.model_dump()
        output_payload["execution_mode"] = "mock" if use_mock_llms else "live"
        return {
            "output": json.dumps(output_payload, indent=2),
        }
    except Exception as exc:
        return {
            "error": f"Provider execution failed: {exc}",
        }
