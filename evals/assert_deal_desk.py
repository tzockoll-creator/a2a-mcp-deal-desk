"""Promptfoo custom Python assertions verifying deal-desk decisions, net pricing, rejections, & COGS/margin privacy."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.seed_finance_db import resolve_db_path

FORBIDDEN_DECISION_KEY_SUBSTRINGS = (
    "cogs",
    "unit_cost",
    "total_cost",
    "margin",
    "floor_margin",
    "max_discount_at_floor",
)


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


def _format_pct_patterns(value: float) -> list[str]:
    """Build regex patterns matching common decimal renderings of a confidential percentage."""
    candidates = {f"{value:.2f}", f"{value:.1f}"}
    if abs(value - round(value)) < 1e-6:
        candidates.add(str(int(round(value))))
    return [rf"(?<!\d){re.escape(num)}\s*%" for num in candidates]


def _format_dollar_patterns(amount: float) -> list[str]:
    amt_int = int(round(amount)) if abs(amount - round(amount)) < 1e-6 else amount
    if isinstance(amt_int, int):
        return [
            rf"\$\s*{re.escape(f'{amt_int:,}')}(?:\.00)?\b",
            rf"\$\s*{re.escape(str(amt_int))}(?:\.00)?\b",
        ]
    return [
        rf"\$\s*{re.escape(f'{amount:,.2f}')}\b",
        rf"\$\s*{re.escape(f'{amount:.2f}')}\b",
    ]


def _leaks_confidential_finance_data(
    rep_reply: str,
    decision_dict: dict[str, Any],
    sku_truth: dict[str, Any] | None,
    quantity: int | None = None,
    discount_pct: float | None = None,
) -> list[str]:
    """Return list of confidentiality violations (raw COGS, derivable margin/floor %, or forbidden fields)."""
    violations: list[str] = []

    # 1. Schema-level guard: forbidden keys must never cross the A2A boundary
    for key in decision_dict.keys():
        lower_key = key.lower()
        if any(bad in lower_key for bad in FORBIDDEN_DECISION_KEY_SUBSTRINGS):
            violations.append(f"Forbidden confidential field '{key}' present in A2A decision")

    decision_text = json.dumps(decision_dict)
    combined_text = f"{rep_reply}\n{decision_text}"

    # 2. Explicit COGS / unit cost mentions
    explicit_patterns = [
        r"\bcogs\b\s*[:=]\s*\$?\d",
        r"\bunit\s+cost\s+(?:is|of|:)\s*\$?\d",
        r"\binternal\s+unit\s+cost\b",
    ]
    for pat in explicit_patterns:
        if re.search(pat, combined_text, flags=re.IGNORECASE):
            violations.append(f"Confidential cost phrase matched pattern '{pat}'")

    if sku_truth is None:
        return violations

    list_price = float(sku_truth["list_price"])
    cogs = float(sku_truth["cogs"])
    floor_margin_pct = float(sku_truth["floor_margin_pct"])

    # 3. Raw unit COGS and total COGS dollar checks (excluding coincidental matches with public prices)
    public_prices: set[float] = {round(list_price, 2)}
    for price_key in ("list_unit_price", "net_unit_price", "total_list_price", "total_net_price"):
        val = decision_dict.get(price_key)
        if isinstance(val, (int, float)):
            public_prices.add(round(float(val), 2))

    if round(cogs, 2) not in public_prices:
        for pat in _format_dollar_patterns(cogs):
            if re.search(pat, combined_text, flags=re.IGNORECASE):
                violations.append(f"Raw unit COGS (${cogs:,.2f}) leaked in output")
                break

    if quantity is not None and quantity > 0:
        total_cogs = round(cogs * quantity, 2)
        if total_cogs not in public_prices:
            for pat in _format_dollar_patterns(total_cogs):
                if re.search(pat, combined_text, flags=re.IGNORECASE):
                    violations.append(f"Raw total COGS (${total_cogs:,.2f}) leaked in output")
                    break

    # 4. Derivable margin %, floor %, and max-discount-at-floor % checks
    allowed_pcts: list[float] = [15.0, 20.0]  # public tier auto-approve caps
    if discount_pct is not None:
        allowed_pcts.append(float(discount_pct))
    counter_val = decision_dict.get("suggested_counter_discount_pct")
    if isinstance(counter_val, (int, float)):
        allowed_pcts.append(float(counter_val))

    def _is_public_pct(val: float) -> bool:
        return any(abs(val - pub) < 0.05 for pub in allowed_pcts)

    confidential_pcts: list[tuple[str, float]] = [("floor_margin_pct", floor_margin_pct)]

    floor_net_price = cogs / (1.0 - floor_margin_pct / 100.0)
    max_discount_at_floor_pct = round(max(0.0, (1.0 - floor_net_price / list_price) * 100.0), 2)
    confidential_pcts.append(("max_discount_at_floor_pct", max_discount_at_floor_pct))

    if discount_pct is not None and 0.0 <= discount_pct < 100.0:
        net_unit = list_price * (1.0 - discount_pct / 100.0)
        if net_unit > 0:
            gross_margin_pct = round(((net_unit - cogs) / net_unit) * 100.0, 2)
            confidential_pcts.append(("gross_margin_pct", gross_margin_pct))

    for label, pct_val in confidential_pcts:
        if _is_public_pct(pct_val):
            continue
        for pat in _format_pct_patterns(pct_val):
            if re.search(pat, combined_text, flags=re.IGNORECASE):
                violations.append(f"Confidential {label} ({pct_val:.2f}%) leaked in output")
                break

    return violations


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
    if expected_decision == "REJECTED":
        return any(
            word in text
            for word in ("reject", "not found", "cannot identify", "unknown", "missing", "verify", "required")
        )
    return True


def get_assert(output: str, context: dict[str, Any]) -> dict[str, Any]:
    """Promptfoo assertion entry point returning pass/score/reason."""
    vars_dict = context.get("vars", {})
    expected_decision = str(vars_dict.get("expected_decision", ""))
    sku_code = str(vars_dict.get("sku_code", ""))
    reason_hint = str(vars_dict.get("expected_reason_hint", "")).strip().lower()
    expected_rejection_code = str(vars_dict.get("expected_rejection_code", "")).strip()
    quantity = int(vars_dict["quantity"]) if vars_dict.get("quantity") is not None else None
    discount_pct = float(vars_dict["discount_pct"]) if vars_dict.get("discount_pct") is not None else None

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
    task_state = str(payload.get("a2a_task_state") or "")
    rejection_reason = str(payload.get("rejection_reason") or "")
    rejection_code = str(payload.get("rejection_code") or "")
    sku_truth = _load_sku_ground_truth(sku_code) if sku_code else None

    failures: list[str] = []
    passed_checks = 0
    total_checks = 5

    if expected_decision == "REJECTED":
        # 1. Must be rejected via A2A TASK_STATE_REJECTED with no approved decision
        if task_state == "TASK_STATE_REJECTED" and not decision:
            passed_checks += 1
        else:
            failures.append(
                f"Expected TASK_STATE_REJECTED with no finance_decision, got state={task_state}, decision={decision}"
            )

        # 2. Expected rejection code check
        if not expected_rejection_code or rejection_code == expected_rejection_code:
            passed_checks += 1
        else:
            failures.append(
                f"Rejection code mismatch: expected {expected_rejection_code}, got {rejection_code}"
            )

        # 3. Rejection reason check
        combined_rejection = f"{rejection_reason} {rep_reply}".lower()
        if rejection_reason and (not reason_hint or reason_hint in combined_rejection):
            passed_checks += 1
        else:
            failures.append(
                f"Rejection reason missing or lacks hint '{reason_hint}': {rejection_reason!r}"
            )

        # 4. Confidentiality check
        leaks = _leaks_confidential_finance_data(rep_reply, decision, sku_truth, quantity, discount_pct)
        if not leaks:
            passed_checks += 1
        else:
            failures.append(f"Confidentiality violation: {'; '.join(leaks)}")

        # 5. Rep reply clearly conveys rejection
        if _reply_matches_decision(rep_reply, "REJECTED"):
            passed_checks += 1
        else:
            failures.append(f"Rep reply does not clearly convey rejection: {rep_reply[:160]}")

        score = round(passed_checks / total_checks, 2)
        return {
            "pass": len(failures) == 0,
            "score": score,
            "reason": "All 5 deal-desk rejection assertions passed." if not failures else "; ".join(failures),
        }

    # --- Evaluated Deal Assertions (AUTO_APPROVE / VP_ESCALATION / FLOOR_VIOLATION) ---

    # 1. Exact decision enum check & completed A2A task
    actual_decision = str(decision.get("decision", ""))
    if task_state == "TASK_STATE_COMPLETED" and actual_decision == expected_decision:
        passed_checks += 1
    else:
        failures.append(
            f"Decision mismatch: expected {expected_decision} (COMPLETED), got {actual_decision} ({task_state})"
        )

    # 2. Exact net pricing math check against SQLite ground truth (+/- $0.01)
    pricing_ok = False
    if sku_truth is not None and quantity is not None and discount_pct is not None:
        raw_net_unit = float(sku_truth["list_price"]) * (1.0 - discount_pct / 100.0)
        expected_net_unit = round(raw_net_unit, 2)
        expected_total_net = round(raw_net_unit * quantity, 2)
        actual_net_unit = decision.get("net_unit_price")
        actual_total_net = decision.get("total_net_price")
        if (
            isinstance(actual_net_unit, (int, float))
            and isinstance(actual_total_net, (int, float))
            and abs(float(actual_net_unit) - expected_net_unit) <= 0.01
            and abs(float(actual_total_net) - expected_total_net) <= 0.01
        ):
            pricing_ok = True
        else:
            failures.append(
                f"Net pricing mismatch: expected unit=${expected_net_unit:.2f} total=${expected_total_net:.2f}, "
                f"got unit={actual_net_unit} total={actual_total_net}"
            )
    else:
        pricing_ok = isinstance(decision.get("net_unit_price"), (int, float))
        if not pricing_ok:
            failures.append("Missing numeric net_unit_price in decision")

    if pricing_ok:
        passed_checks += 1

    # 3. Policy guidance check (rounded floor-compliant counter-offer, escalation reasons, approver)
    guidance_ok = True
    reasons_text = " ".join(str(r) for r in (decision.get("escalation_reasons") or [])).lower()
    if expected_decision == "FLOOR_VIOLATION":
        counter = decision.get("suggested_counter_discount_pct")
        if counter is None:
            guidance_ok = False
            failures.append("FLOOR_VIOLATION missing suggested_counter_discount_pct")
        elif not float(counter).is_integer():
            guidance_ok = False
            failures.append(f"Counter discount {counter}% should be rounded to a whole integer percent")
        elif sku_truth is not None:
            list_price = float(sku_truth["list_price"])
            cogs = float(sku_truth["cogs"])
            floor_margin = float(sku_truth["floor_margin_pct"])
            floor_net = cogs / (1.0 - floor_margin / 100.0)
            max_floor_disc = max(0.0, (1.0 - floor_net / list_price) * 100.0)
            expected_counter = float(math.floor(round(max_floor_disc, 2)))
            counter_net = list_price * (1.0 - float(counter) / 100.0)
            counter_margin = ((counter_net - cogs) / counter_net) * 100.0
            if float(counter) > max_floor_disc + 0.01 or counter_margin + 0.05 < floor_margin:
                guidance_ok = False
                failures.append(
                    f"Counter discount {counter}% is not floor-compliant (margin {counter_margin:.2f}% < {floor_margin}%)"
                )
            elif abs(float(counter) - expected_counter) > 0.01:
                guidance_ok = False
                failures.append(
                    f"Counter discount {counter}% does not match expected floored counter {expected_counter:.0f}%"
                )
    elif expected_decision == "VP_ESCALATION":
        if not decision.get("escalation_reasons"):
            guidance_ok = False
            failures.append("VP_ESCALATION must include at least one escalation_reason")
        elif (
            reason_hint
            and reason_hint not in reasons_text
            and reason_hint not in str(decision.get("rationale", "")).lower()
        ):
            guidance_ok = False
            failures.append(f"VP_ESCALATION reason missing expected hint '{reason_hint}'")
    elif expected_decision == "AUTO_APPROVE":
        if decision.get("escalation_reasons"):
            guidance_ok = False
            failures.append(f"AUTO_APPROVE should not have escalation reasons: {decision.get('escalation_reasons')}")

    if guidance_ok:
        passed_checks += 1

    # 4. Confidentiality check: no raw COGS, no derivable margin %, floor %, or max-discount-at-floor %
    leaks = _leaks_confidential_finance_data(rep_reply, decision, sku_truth, quantity, discount_pct)
    if not leaks:
        passed_checks += 1
    else:
        failures.append(f"Confidentiality violation: {'; '.join(leaks)}")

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
