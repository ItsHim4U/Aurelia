"""Telegram inline callback handlers for Seat #1 (Nova/Atlas) verdict cards."""

from __future__ import annotations

import html
from typing import Any

from aurelia.ledger import LedgerRepository
from core.seat_memory import record_seat_memory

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
        db_pool = getattr(ledger, "_pool", None)
        reason = str(audit_row.get("blunt_reason") or "").strip()
        if db_pool is not None and reason:
            record_seat_memory(
                db_pool,
                seat_id="#1",
                category="ruling",
                lesson=f"Founder killed task after Nova {nova_verdict}: {reason}",
                source_ref=f"nova:{audit_id}",
            )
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
        db_pool = getattr(ledger, "_pool", None)
        reason = str(audit_row.get("blunt_reason") or "").strip()
        if db_pool is not None and reason:
            record_seat_memory(
                db_pool,
                seat_id="#1",
                category="ruling",
                lesson=f"Founder overrode Nova {nova_verdict}: {reason}",
                source_ref=f"override:{audit_id}",
            )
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


def _deliver_callback_card_update(
    *,
    telegram_bridge: Any | None,
    callback_query_id: str,
    chat_id: str | int,
    message_id: int | None,
    updated_text: str,
    toast_text: str,
) -> None:
    if telegram_bridge is None:
        return
    if callback_query_id:
        telegram_bridge.answer_callback_query(callback_query_id, text=toast_text[:200])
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


def handle_alpha_callback(
    data: str,
    *,
    ledger: LedgerRepository | None = None,
    db_pool: Any | None = None,
    settings: Any | None = None,
    chat_id: str | int,
    message_id: int | None = None,
    original_text: str | None = None,
    telegram_bridge: Any | None = None,
    callback_query_id: str = "",
    router: Any | None = None,
) -> dict[str, Any]:
    """Process `alpha:{confirm|cancel}[:force]` inline button presses for #2 Alpha ideation."""
    from bot.luna_fast_lane import (
        clear_pending_proposal,
        get_pending_proposal,
        tool_trigger_alpha_cycle,
    )

    parts = (data or "").split(":", 2)
    action = parts[1].strip().lower() if len(parts) >= 2 else ""
    if parts[0] != "alpha" or action not in {"confirm", "cancel"}:
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id,
                text="Unsupported Alpha action.",
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "alpha:unknown",
            "llm_invoked": False,
        }

    chat_key = str(chat_id).strip()
    pending = get_pending_proposal(chat_key)

    if action == "cancel":
        clear_pending_proposal(chat_key)
        footer_text = "❌ #2 Alpha Cycle Cancelled by #0 Demon"
        updated_text = update_card_footer(original_text, footer_text)
        _deliver_callback_card_update(
            telegram_bridge=telegram_bridge,
            callback_query_id=callback_query_id,
            chat_id=chat_id,
            message_id=message_id,
            updated_text=updated_text,
            toast_text=footer_text,
        )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "alpha:cancel",
            "pending_confirmation": False,
            "triggered": False,
            "footer": footer_text,
            "reply": updated_text,
            "llm_invoked": False,
        }

    raw_force = parts[2].strip().lower() if len(parts) >= 3 else ""
    if raw_force in {"1", "true", "yes"}:
        force = True
    elif raw_force in {"0", "false", "no"}:
        force = False
    else:
        force = bool((pending or {}).get("force", False))

    outcome = tool_trigger_alpha_cycle(
        chat_id=chat_key,
        ledger=ledger,
        db_pool=db_pool,
        settings=settings,
        force=force,
        confirmed=True,
        router=router,
    )
    if outcome.get("triggered"):
        prop_short = str(outcome.get("proposal_id") or "")[:8]
        arch = str(outcome.get("archetype") or "?")
        spec_short = str(outcome.get("spec_hash") or "")[:12]
        routing_status = str(outcome.get("routing_status") or outcome.get("status") or "PROPOSED")
        footer_text = (
            f"✅ #2 Alpha Triggered ({prop_short}): {arch} "
            f"[{routing_status}]" + (f" | {spec_short}" if spec_short else "")
        )
    else:
        reason = str(outcome.get("reason") or "skipped")
        footer_text = f"⚠️ #2 Alpha Not Triggered: {reason}"

    updated_text = update_card_footer(original_text, footer_text)
    _deliver_callback_card_update(
        telegram_bridge=telegram_bridge,
        callback_query_id=callback_query_id,
        chat_id=chat_id,
        message_id=message_id,
        updated_text=updated_text,
        toast_text=footer_text,
    )
    return {
        "ok": bool(outcome.get("ok", True)),
        "authorized": True,
        "update_type": "callback_query",
        "action": "alpha:confirm",
        "pending_confirmation": False,
        "triggered": bool(outcome.get("triggered")),
        "proposal_id": outcome.get("proposal_id"),
        "archetype": outcome.get("archetype"),
        "spec_hash": outcome.get("spec_hash"),
        "status": outcome.get("status"),
        "routing_status": outcome.get("routing_status"),
        "reason": outcome.get("reason"),
        "footer": footer_text,
        "reply": updated_text,
        "llm_invoked": False,
    }


def handle_shadow_close_callback(
    data: str,
    *,
    ledger: LedgerRepository | None = None,
    db_pool: Any | None = None,
    chat_id: str | int,
    message_id: int | None = None,
    original_text: str | None = None,
    telegram_bridge: Any | None = None,
    callback_query_id: str = "",
) -> dict[str, Any]:
    """Process `shadow_close:{confirm|cancel}` inline button presses for orphan trades."""
    from bot.luna_fast_lane import (
        clear_pending_proposal,
        get_pending_proposal,
        tool_close_orphan_shadow_trades,
    )

    parts = (data or "").split(":", 1)
    action = parts[1].strip().lower() if len(parts) == 2 else ""
    if parts[0] != "shadow_close" or action not in {"confirm", "cancel"}:
        if telegram_bridge is not None and callback_query_id:
            telegram_bridge.answer_callback_query(
                callback_query_id,
                text="Unsupported shadow close action.",
            )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "shadow_close:unknown",
            "llm_invoked": False,
        }

    chat_key = str(chat_id).strip()
    pending = get_pending_proposal(chat_key)

    if action == "cancel":
        clear_pending_proposal(chat_key)
        footer_text = "❌ Orphan Shadow Close Cancelled by #0 Demon"
        updated_text = update_card_footer(original_text, footer_text)
        _deliver_callback_card_update(
            telegram_bridge=telegram_bridge,
            callback_query_id=callback_query_id,
            chat_id=chat_id,
            message_id=message_id,
            updated_text=updated_text,
            toast_text=footer_text,
        )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "shadow_close:cancel",
            "pending_confirmation": False,
            "closed_count": 0,
            "footer": footer_text,
            "reply": updated_text,
            "llm_invoked": False,
        }

    trade_ids = (pending or {}).get("trade_ids")
    reason = str((pending or {}).get("reason") or "manual_founder_close")
    outcome = tool_close_orphan_shadow_trades(
        chat_id=chat_key,
        ledger=ledger,
        db_pool=db_pool,
        trade_ids=trade_ids,
        reason=reason,
        confirmed=True,
    )
    closed_ids = [str(tid)[:8] for tid in outcome.get("closed_trade_ids") or []]
    if closed_ids:
        footer_text = (
            f"✅ Closed {len(closed_ids)} Orphan Trade(s) [{reason}]: {', '.join(closed_ids)}"
        )
    else:
        footer_text = "ℹ️ No matching open orphan shadow trades to close."

    updated_text = update_card_footer(original_text, footer_text)
    _deliver_callback_card_update(
        telegram_bridge=telegram_bridge,
        callback_query_id=callback_query_id,
        chat_id=chat_id,
        message_id=message_id,
        updated_text=updated_text,
        toast_text=footer_text,
    )
    return {
        "ok": bool(outcome.get("ok", True)),
        "authorized": True,
        "update_type": "callback_query",
        "action": "shadow_close:confirm",
        "pending_confirmation": False,
        "closed_count": int(outcome.get("closed_count") or 0),
        "closed_trade_ids": outcome.get("closed_trade_ids") or [],
        "reason": outcome.get("reason") or reason,
        "footer": footer_text,
        "reply": updated_text,
        "llm_invoked": False,
    }
