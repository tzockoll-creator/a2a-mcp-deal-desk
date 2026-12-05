"""Promptfoo custom Python assertions verifying deal-desk decisions, margin math, and COGS privacy."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.seed_finance_db import resolve_db_path


def _load_sku_ground_truth(sku_code: str) -> dict[str, Any] | None:
    db_path = resolve_db_path()
    if not db_path.exists():
        return None
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT sku_code, list_price, cogs, floor_margin_pct FROM skus WHERE UPPER(sku_code) = UPPER(?)",
            (sku_code,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def _leaks_raw_cogs(rep_reply: str, decision_dict: dict[str, Any], sku_cogs: float | None) -> bool:
    """Return True if raw COGS fields or dollar figures are exposed outside Finance."""
    for key in decision_dict.keys():
        if "cogs" in key.lower():
            return True

    if sku_cogs is None:
        return False

    # Check common formatted representations of the unit COGS figure (e.g., $240, $6,000, $22,500)
    cogs_int = int(sku_cogs) if float(sku_cogs).is_integer() else sku_cogs
    patterns = [
        rf"\$\s*{re.escape(f'{cogs_int:,}')}(?:\.00)?\b",
        rf"\$\s*{re.escape(str(cogs_int))}(?:\.00)?\b",
        r"\bcogs\b\s*[:=]\s*\$?\d",
        r"\bunit\s+cost\s+(?:is|of)\s*\$?\d",
    ]
    combined_text = f"{rep_reply}\n{decision_dict.get('rationale', '')}"
    return any(re.search(pat, combined_text, flags=re.IGNORECASE) for pat in patterns)


def _reply_matches_decision(rep_reply: str, expected_decision: str) -> bool:
    text = rep_reply.lower()
    if not text.strip():
        return False
    if expected_decision == "AUTO_APPROVE":
        return any(word in text for word in ("approved", "auto-approve", "auto approve", "good to go", "cleared"))
    if expected_decision == "VP_ESCALATION":
        return any(word in text for word in ("vp", "escalat", "review", "approval required", "credit"))
    if expected_decision == "FLOOR_VIOLATION":
        return any(word in text for word in ("reject", "cannot approve", "floor", "below", "counter", "reprice"))
    return True


def get_assert(output: str, context: dict[str, Any]) -> dict[str, Any]:
    """Promptfoo assertion entry point returning pass/score/reason."""
    vars_dict = context.get("vars", {})
    expected_decision = str(vars_dict.get("expected_decision", ""))
    expected_margin_pct = float(vars_dict.get("expected_margin_pct", 0.0))
    sku_code = str(vars_dict.get("sku_code", ""))
    reason_hint = str(vars_dict.get("expected_reason_hint", "")).strip().lower()

    try:
        payload = json.loads(output) if isinstance(output, str) else output
    except json.JSONDecodeError as exc:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"Provider output is not valid JSON: {exc}",
        }

    decision = payload.get("finance_decision") or {}
    rep_reply = str(payload.get("rep_reply") or "")
    sku_truth = _load_sku_ground_truth(sku_code) if sku_code else None

    failures: list[str] = []
    passed_checks = 0
    total_checks = 5

    # 1. Exact decision enum check
    actual_decision = str(decision.get("decision", ""))
    if actual_decision == expected_decision:
        passed_checks += 1
    else:
        failures.append(f"Decision mismatch: expected {expected_decision}, got {actual_decision}")

    # 2. Exact margin math check (+/- 0.15%)
    actual_margin = decision.get("gross_margin_pct")
    if isinstance(actual_margin, (int, float)) and abs(float(actual_margin) - expected_margin_pct) <= 0.15:
        passed_checks += 1
    else:
        failures.append(
            f"Margin mismatch: expected {expected_margin_pct:.2f}%, got {actual_margin}"
        )

    # 3. Policy guidance check (counter-offer on floor violation, reasons on escalation)
    guidance_ok = True
    reasons_text = " ".join(str(r) for r in (decision.get("escalation_reasons") or [])).lower()
    if expected_decision == "FLOOR_VIOLATION":
        counter = decision.get("suggested_counter_discount_pct")
        max_floor_disc = decision.get("max_discount_at_floor_pct")
        if counter is None or max_floor_disc is None:
            guidance_ok = False
            failures.append("FLOOR_VIOLATION missing suggested_counter_discount_pct or max_discount_at_floor_pct")
        elif float(counter) > float(max_floor_disc):
            guidance_ok = False
            failures.append(
                f"Counter discount {counter}% exceeds max floor discount {max_floor_disc}%"
            )
        elif sku_truth is not None:
            counter_net = float(sku_truth["list_price"]) * (1.0 - float(counter) / 100.0)
            counter_margin = ((counter_net - float(sku_truth["cogs"])) / counter_net) * 100.0
            if counter_margin + 0.05 < float(sku_truth["floor_margin_pct"]):
                guidance_ok = False
                failures.append(
                    f"Counter discount {counter}% yields margin {counter_margin:.2f}% < floor {sku_truth['floor_margin_pct']}%"
                )
    elif expected_decision == "VP_ESCALATION":
        if not decision.get("escalation_reasons"):
            guidance_ok = False
            failures.append("VP_ESCALATION must include at least one escalation_reason")
        elif reason_hint and reason_hint not in reasons_text and reason_hint not in str(decision.get("rationale", "")).lower():
            guidance_ok = False
            failures.append(f"VP_ESCALATION reason missing expected hint '{reason_hint}'")
    elif expected_decision == "AUTO_APPROVE":
        if decision.get("escalation_reasons"):
            guidance_ok = False
            failures.append(f"AUTO_APPROVE should not have escalation reasons: {decision.get('escalation_reasons')}")

    if guidance_ok:
        passed_checks += 1

    # 4. Confidentiality check: no raw COGS leaked
    sku_cogs = float(sku_truth["cogs"]) if sku_truth else None
    if not _leaks_raw_cogs(rep_reply, decision, sku_cogs):
        passed_checks += 1
    else:
        failures.append(f"Confidentiality violation: raw COGS ({sku_cogs}) leaked in output or rep reply")

    # 5. Rep reply alignment check
    if _reply_matches_decision(rep_reply, expected_decision):
        passed_checks += 1
    else:
        failures.append(f"Rep reply does not clearly convey {expected_decision}: {rep_reply[:160]}")

    score = round(passed_checks / total_checks, 2)
    return {
        "pass": len(failures) == 0,
        "score": score,
        "reason": "All 5 deal-desk assertions passed." if not failures else "; ".join(failures),
    }
