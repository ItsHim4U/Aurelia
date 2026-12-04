"""Telegram inline callback handlers for Seat #1 (Nova/Atlas) verdict cards."""

from __future__ import annotations

import html
from typing import Any

from aurelia.ledger import LedgerRepository

_FOOTER_LABELS: dict[str, str] = {
    "kill": "❌ Killed by Founder",
    "counter": "🔧 Lean Counter Approved",
    "override": "⚡ Founder Override Logged",
    "approve": "✅ Greenlit & Approved",
}


def update_card_footer(original_text: str | None, new_footer: str) -> str:
    """Replace the latency/cost/model footer line (or append) with the action outcome."""
    raw = (original_text or "").strip()
    if not raw:
        return new_footer

    has_html = "<b>" in raw or "<code>" in raw
    lines = raw.splitlines()
    last = lines[-1].strip() if lines else ""
    is_metrics_footer = "ms | $" in last or (last.startswith("<code>") and last.endswith("</code>"))
    kept_lines = lines[:-1] if is_metrics_footer else lines

    if not has_html:
        kept_lines = [html.escape(line, quote=False) for line in kept_lines]

    return "\n".join([*kept_lines, new_footer])


def handle_nova_callback(
    data: str,
    *,
    ledger: LedgerRepository,
    chat_id: str | int,
    message_id: int | None = None,
    original_text: str | None = None,
    telegram_bridge: Any | None = None,
    callback_query_id: str = "",
) -> dict[str, Any]:
    """Process `nova:{kill|counter|override|approve}:{audit_id}` inline button presses."""
    parts = (data or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "nova" or parts[1] not in _FOOTER_LABELS or not parts[2]:
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id,
                text="Unsupported Nova action.",
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "nova:unknown",
            "llm_invoked": False,
        }

    action = parts[1]
    audit_id = parts[2].strip()
    audit_row = ledger.get_nova_audit(audit_id)
    if audit_row is None:
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id,
                text=f"Audit {audit_id[:8]} not found.",
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": f"nova:{action}",
            "audit_id": audit_id,
            "found": False,
            "llm_invoked": False,
        }

    task_id = str(audit_row.get("task_id") or "")
    nova_verdict = str(audit_row.get("verdict") or "")
    counter_proposal = audit_row.get("counter_proposal")
    footer_text = _FOOTER_LABELS[action]

    if action == "kill":
        new_status = "vetoed"
        ledger.update_luna_task_status(task_id, new_status)
    elif action == "counter":
        new_status = "approved"
        patch: dict[str, Any] = {
            "approved_via": "nova_counter",
            "audit_id": audit_id,
        }
        if counter_proposal:
            patch["counter_proposal"] = str(counter_proposal)
        ledger.update_luna_task_status(
            task_id,
            new_status,
            user_prompt=str(counter_proposal) if counter_proposal else None,
            metadata_patch=patch,
        )
    elif action == "override":
        new_status = "overridden"
        ledger.insert_founder_override(
            task_id=task_id,
            audit_id=audit_id,
            nova_verdict=nova_verdict,
            outcome_status="pending",
            notes="Overridden via Telegram inline button",
        )
        ledger.update_luna_task_status(task_id, new_status)
    else:  # approve
        new_status = "approved"
        ledger.update_luna_task_status(task_id, new_status)

    updated_text = update_card_footer(original_text, footer_text)

    if telegram_bridge is not None:
        if callback_query_id:
            telegram_bridge.answer_callback_query(callback_query_id, text=footer_text)
        if message_id is not None and hasattr(telegram_bridge, "edit_message_text"):
            telegram_bridge.edit_message_text(
                updated_text,
                chat_id=chat_id,
                message_id=int(message_id),
                parse_mode="HTML",
                reply_markup={"inline_keyboard": []},
            )
        else:
            telegram_bridge.send_message(
                updated_text,
                chat_id=chat_id,
                parse_mode="HTML",
            )

    return {
        "ok": True,
        "authorized": True,
        "update_type": "callback_query",
        "action": f"nova:{action}",
        "audit_id": audit_id,
        "task_id": task_id,
        "task_status": new_status,
        "footer": footer_text,
        "reply": updated_text,
        "llm_invoked": False,
    }


def handle_promote_callback(
    data: str,
    *,
    db_pool: Any,
    chat_id: str | int,
    message_id: int | None = None,
    original_text: str | None = None,
    telegram_bridge: Any | None = None,
    callback_query_id: str = "",
) -> dict[str, Any]:
    """Process `promote:<task_id>` inline button presses for Paper-Sim (#6C)."""
    from bot.telegram_cards import format_paper_promotion_card
    from core.paper_promotion import promote_paper_candidate

    parts = (data or "").split(":", 1)
    task_prefix = parts[1].strip() if len(parts) == 2 else ""
    if parts[0] != "promote" or not task_prefix:
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id, text="Invalid Paper-Sim promotion payload."
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "promote:invalid",
            "found": False,
            "llm_invoked": False,
        }

    candidate = promote_paper_candidate(task_prefix, db_pool)
    if candidate is None:
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id, text=f"Candidate {task_prefix[:8]} not found."
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "promote",
            "task_id_prefix": task_prefix,
            "found": False,
            "llm_invoked": False,
        }

    confirmation_html = format_paper_promotion_card(candidate)
    if telegram_bridge is not None:
        if callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id, text="Promoted to Paper-Sim (#6C)"
            )
        if (
            message_id is not None
            and hasattr(telegram_bridge, "edit_message_text")
            and original_text
        ):
            updated_card = update_card_footer(original_text, "📈 Promoted to Paper-Sim (#6C)")
            telegram_bridge.edit_message_text(
                updated_card,
                chat_id=chat_id,
                message_id=int(message_id),
                parse_mode="HTML",
                reply_markup={"inline_keyboard": []},
            )
        telegram_bridge.send_message(
            confirmation_html,
            chat_id=chat_id,
            parse_mode="HTML",
        )

    return {
        "ok": True,
        "authorized": True,
        "update_type": "callback_query",
        "action": "promote",
        "task_id": candidate["task_id"],
        "status": candidate["status"],
        "found": True,
        "reply": confirmation_html,
        "llm_invoked": False,
    }


def handle_merge_callback(
    data: str,
    *,
    db_pool: Any | None = None,
    ledger: LedgerRepository | None = None,
    chat_id: str | int,
    message_id: int | None = None,
    original_text: str | None = None,
    telegram_bridge: Any | None = None,
    callback_query_id: str = "",
    merge_runner: Any | None = None,
    cleanup_runner: Any | None = None,
) -> dict[str, Any]:
    """Process `merge:{approve|reject}:{merge_id}` Track B 3/4 quorum callbacks."""
    from core.pod_dispatcher import approve_and_merge_forge_packet, reject_forge_merge_packet

    parts = (data or "").split(":", 2)
    if (
        len(parts) != 3
        or parts[0] != "merge"
        or parts[1] not in {"approve", "reject"}
        or not parts[2]
    ):
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id,
                text="Unsupported merge action.",
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "merge:unknown",
            "llm_invoked": False,
        }

    action = parts[1]
    merge_id = parts[2].strip()
    if action == "approve":
        outcome = approve_and_merge_forge_packet(
            merge_id,
            db_pool=db_pool,
            ledger=ledger,
            merge_runner=merge_runner,
        )
        task_short = str(outcome.get("enqueued_task_id") or "")[:8]
        err_msg = outcome.get("error") or outcome.get("reason") or "unknown"
        footer_text = (
            f"✅ Merged 3/4 & Enqueued #5 Chronos ({task_short})"
            if outcome.get("ok")
            else f"⚠️ Merge failed: {err_msg}"
        )
    else:
        outcome = reject_forge_merge_packet(
            merge_id,
            db_pool=db_pool,
            cleanup_runner=cleanup_runner,
        )
        footer_text = (
            "❌ Merge Rejected by #0 Demon (worktree cleaned)"
            if outcome.get("ok")
            else f"⚠️ Reject failed: {outcome.get('error') or 'unknown'}"
        )

    if not outcome.get("found", True):
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id,
                text=f"Merge packet {merge_id[:8]} not found.",
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": f"merge:{action}",
            "merge_id": merge_id,
            "found": False,
            "llm_invoked": False,
        }

    updated_text = update_card_footer(original_text, footer_text)
    if telegram_bridge is not None:
        if callback_query_id:
            telegram_bridge.answer_callback_query(callback_query_id, text=footer_text[:200])
        if message_id is not None and hasattr(telegram_bridge, "edit_message_text"):
            telegram_bridge.edit_message_text(
                updated_text,
                chat_id=chat_id,
                message_id=int(message_id),
                parse_mode="HTML",
                reply_markup={"inline_keyboard": []},
            )
        else:
            telegram_bridge.send_message(
                updated_text,
                chat_id=chat_id,
                parse_mode="HTML",
            )

    return {
        "ok": True,
        "authorized": True,
        "update_type": "callback_query",
        "action": f"merge:{action}",
        "merge_id": merge_id,
        "found": True,
        "merged": bool(outcome.get("merged")),
        "enqueued_task_id": outcome.get("enqueued_task_id"),
        "footer": footer_text,
        "reply": updated_text,
        "llm_invoked": False,
    }
