"""Luna < 1.5s Fast-Lane deterministic intent router for Telegram free-text messages."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from aurelia.config import Settings, get_settings
from aurelia.ledger import IST_TZ, LedgerRepository, LunaTelegramSession
from aurelia.models import SeatModelRouter, SpendGateBlockedError
from aurelia.nodes import response_text
from bot.telegram_cards import (
    build_luna_card_keyboard,
    format_luna_card,
)
from core.seat_router import SeatResponse, SeatRouter

IntentKind = Literal["chat", "status", "task_intake"]

_QUESTION_START_RE = re.compile(
    r"^(why|what|how|explain|which)\b",
    re.IGNORECASE,
)
_STATUS_INTENT_RE = re.compile(
    r"\b(spend|budget|status|tasks?|queue|seats?|online|health|shadow)\b",
    re.IGNORECASE,
)
_STRATEGY_INTAKE_RE = re.compile(
    r"\b(?:xau|xauusd|backtest|fvg|ifvg|po3|breakout|atr|ema|vwap|r:r|"
    r"pass\s+this\s+to\s+nova|ask\s+nova\s+to\s+evaluate|new\s+strategy|new\s+hypothesis)\b"
    r"|\bstrat_",
    re.IGNORECASE,
)
_TASK_INTAKE_RE = re.compile(
    r"\b(test|build|fix|check|add|deploy|prep|run)\b",
    re.IGNORECASE,
)

_SEAT_4_RE = re.compile(
    r"\b(xau|xauusd|backtest|fvg|ifvg|po3|gold|spread|slippage)\b",
    re.IGNORECASE,
)
_SEAT_2_RE = re.compile(
    r"\b(drill|interview|prep|job|jobs|career|resume|ml|ds)\b",
    re.IGNORECASE,
)
_SEAT_1_RE = re.compile(
    r"\b(architecture|multi-pod|multipod|charter|ceo|governance)\b",
    re.IGNORECASE,
)
_SEAT_3_RE = re.compile(
    r"\b(repo|ci|code|github|pr|pipeline|deploy|build|fix|test|check|run|ruff|pytest)\b",
    re.IGNORECASE,
)

FAST_LANE_CHAT_SYSTEM_PROMPT = (
    "You are Seat +1 (Luna, Founder's Board Liaison & Chief of Staff) for Aurelia, "
    "replying to Aditya on Telegram.\n"
    "Rules:\n"
    "- Never trigger or suggest automatic web searches.\n"
    "- Reply in at most 3-4 concise bullet lines suitable for a mobile card.\n"
    "- Ground every figure, clause, and status strictly in the provided Aurelia context, "
    "chat history, and memory rows.\n"
    "- XAU/USD pip definition: 1 pip = $0.10 (100 pips = $10.00).\n"
    "- You CAN queue strategy evaluations, backtests, and pod tasks for Seat #1 (Nova) and "
    "Seat #4 (Quant) directly from Telegram chat; never claim you cannot message Nova or "
    "launch tests from chat.\n"
    "- Only if a PENDING Board packet exists, remind Aditya they can tap Approve / Reject "
    "or use /approve [notes] / /reject <reason>."
)


@dataclass(frozen=True, slots=True)
class FastLaneResult:
    """Result of routing a Telegram free-text message through Luna's fast lane."""

    intent: IntentKind
    html_text: str
    reply_markup: dict[str, Any]
    seat_response: SeatResponse
    llm_invoked: bool
    action: str
    active_run_id: str | None = None
    target_seat: str | None = None
    task_id: str | None = None


def classify_intent(text: str) -> IntentKind:
    """Deterministic pre-LLM classifier: status | task_intake | chat."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "chat"
    if _STRATEGY_INTAKE_RE.search(cleaned):
        return "task_intake"
    if _QUESTION_START_RE.match(cleaned) or cleaned.endswith("?"):
        return "chat"
    word_count = len(cleaned.split())
    if word_count <= 8 and _STATUS_INTENT_RE.search(cleaned):
        return "status"
    if _TASK_INTAKE_RE.search(cleaned):
        return "task_intake"
    return "chat"


def infer_target_seat(text: str) -> str:
    """Infer target Aurelia seat (#1-#4) for queued task intake."""
    cleaned = (text or "").strip()
    if _SEAT_4_RE.search(cleaned):
        return "#4"
    if _SEAT_2_RE.search(cleaned):
        return "#2"
    if _SEAT_1_RE.search(cleaned):
        return "#1"
    if _SEAT_3_RE.search(cleaned):
        return "#3"
    return "#3"


def _build_status_card(
    *,
    chat_id: str,
    ledger: LedgerRepository,
    settings: Settings,
) -> FastLaneResult:
    start = time.perf_counter()
    ist_tz = ZoneInfo(settings.ist_timezone) if settings.ist_timezone else IST_TZ
    now_ist = datetime.now(ist_tz)
    daily_spend = ledger.get_daily_spend_ist(now_ist.date())
    is_frozen = bool(ledger.is_system_frozen() or settings.system_frozen)
    task_counts = ledger.get_luna_task_counts()
    pending_packets = ledger.list_pending_board_packets(limit=5)
    session = ledger.get_luna_session(chat_id)
    active_run_id = session.active_run_id if session else (
        pending_packets[0].run_id if pending_packets else None
    )

    health_label = "FROZEN" if is_frozen else (
        "THROTTLED" if daily_spend >= settings.daily_soft_cap_usd else "NOMINAL"
    )
    body = "\n".join(
        [
            f"• Spend: ${daily_spend:.4f} / ${settings.daily_hard_cap_usd:.2f} ({health_label})",
            (
                f"• Tasks: {task_counts.get('queued', 0)} queued | "
                f"{task_counts.get('running', 0)} active | {task_counts.get('done', 0)} done"
            ),
            f"• Board Queue: {len(pending_packets)} pending | Seats: #1-#7 online",
        ]
    )
    latency_ms = max(1, int((time.perf_counter() - start) * 1000))
    seat_resp = SeatResponse(
        text=body,
        seat_id="+1",
        persona_name="Luna",
        model_id="deterministic",
        is_standby=False,
        badge="",
        latency_ms=latency_ms,
        cost_usd=0.0,
    )
    html_text = format_luna_card(seat_resp, body, "status | 0 tokens")
    return FastLaneResult(
        intent="status",
        html_text=html_text,
        reply_markup=build_luna_card_keyboard(active_run_id),
        seat_response=seat_resp,
        llm_invoked=False,
        action="fast_lane:status",
        active_run_id=active_run_id,
    )


def _handle_task_intake(
    *,
    chat_id: str,
    text: str,
    ledger: LedgerRepository,
    settings: Settings,
    nova_dispatch_hook: Callable[[dict[str, Any]], Any] | None = None,
) -> FastLaneResult:
    start = time.perf_counter()
    ist_tz = ZoneInfo(settings.ist_timezone) if settings.ist_timezone else IST_TZ
    ist_date_str = datetime.now(ist_tz).date().isoformat()
    target_seat = infer_target_seat(text)
    task_row = ledger.insert_luna_task(
        user_prompt=text,
        intent_lane="task_intake",
        target_seat=target_seat,
        status="queued",
        metadata={"source": "telegram_fast_lane", "chat_id": chat_id, "ist_date": ist_date_str},
    )
    if nova_dispatch_hook is not None:
        try:
            nova_dispatch_hook(task_row)
        except Exception as exc:  # pragma: no cover - defensive non-blocking hook
            logging.getLogger(__name__).warning("Non-blocking Nova dispatch hook failed: %s", exc)
    task_id = str(task_row.get("task_id") or "")
    snippet = text.strip()
    if len(snippet) > 72:
        snippet = snippet[:69] + "..."

    short_id = task_id[:8] if task_id else "queued"
    body = "\n".join(
        [
            f"• [Queued for Phase 2 Nova Handoff] ({short_id})",
            f"• Target Seat: {target_seat}",
            f"• Task: {snippet}",
        ]
    )
    latency_ms = max(1, int((time.perf_counter() - start) * 1000))
    seat_resp = SeatResponse(
        text=body,
        seat_id="+1",
        persona_name="Luna",
        model_id="deterministic",
        is_standby=False,
        badge="",
        latency_ms=latency_ms,
        cost_usd=0.0,
    )
    html_text = format_luna_card(seat_resp, body, f"intake -> {target_seat}")
    return FastLaneResult(
        intent="task_intake",
        html_text=html_text,
        reply_markup=build_luna_card_keyboard(None),
        seat_response=seat_resp,
        llm_invoked=False,
        action="fast_lane:task_intake",
        target_seat=target_seat,
        task_id=task_id,
    )


def _to_chat_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Convert LangChain or mapping messages into OpenAI-compatible role/content dicts."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, Mapping):
            converted.append(
                {
                    "role": str(msg.get("role") or "user"),
                    "content": str(msg.get("content") or ""),
                }
            )
        elif isinstance(msg, SystemMessage):
            converted.append({"role": "system", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            converted.append({"role": "assistant", "content": str(msg.content)})
        else:
            converted.append({"role": "user", "content": str(getattr(msg, "content", msg))})
    return converted


def _run_awaitable_sync(coro: Any) -> Any:
    """Execute an awaitable from synchronous code, even if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _invoke_seat_router(
    router: SeatRouter | SeatModelRouter | Any,
    messages: list[Any],
    run_id: str,
) -> SeatResponse:
    """Invoke Seat +1 via `core.seat_router.SeatRouter` or `SeatModelRouter`."""
    if hasattr(router, "invoke_seat_with_attribution"):
        start = time.perf_counter()
        response, model_name, used_fallback = router.invoke_seat_with_attribution(
            "+1",
            messages,
            run_id=run_id,
        )
        latency_ms = max(1, int((time.perf_counter() - start) * 1000))
        usage_entries = (
            router.get_run_usage(run_id) if hasattr(router, "get_run_usage") else []
        )
        cost_usd = float(usage_entries[-1].get("cost_usd", 0.0)) if usage_entries else 0.0
        standby = bool(used_fallback)
        return SeatResponse(
            text=response_text(response),
            seat_id="+1",
            persona_name="Pixie" if standby else "Luna",
            model_id=str(model_name),
            is_standby=standby,
            badge="[Standby: Pixie]" if standby else "",
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

    chat_messages = _to_chat_messages(messages)
    result = router.invoke_seat("+1", chat_messages)
    if inspect.isawaitable(result):
        result = _run_awaitable_sync(result)
    if isinstance(result, SeatResponse):
        return result
    return SeatResponse(
        text=response_text(result),
        seat_id="+1",
        persona_name=str(getattr(result, "persona_name", "Luna")),
        model_id=str(getattr(result, "model_id", "")),
        is_standby=bool(getattr(result, "is_standby", False)),
        badge=str(getattr(result, "badge", "")),
        latency_ms=int(getattr(result, "latency_ms", 1)),
        cost_usd=float(getattr(result, "cost_usd", 0.0)),
    )


def route_luna_message(
    *,
    chat_id: str,
    text: str,
    ledger: LedgerRepository,
    router: SeatModelRouter | Any,
    settings: Settings | None = None,
    live_context: str | None = None,
    reply_to_text: str | None = None,
    active_run_id: str | None = None,
    nova_dispatch_hook: Callable[[dict[str, Any]], Any] | None = None,
) -> FastLaneResult:
    """Route a free-text Telegram message through Luna's < 1.5s Fast-Lane Router."""
    active_settings = settings or get_settings()
    intent = classify_intent(text)

    if intent == "status":
        return _build_status_card(
            chat_id=chat_id,
            ledger=ledger,
            settings=active_settings,
        )

    if intent == "task_intake":
        return _handle_task_intake(
            chat_id=chat_id,
            text=text,
            ledger=ledger,
            settings=active_settings,
            nova_dispatch_hook=nova_dispatch_hook,
        )

    # Chat / memory recall path
    ist_tz = ZoneInfo(active_settings.ist_timezone) if active_settings.ist_timezone else IST_TZ
    ist_date_str = datetime.now(ist_tz).date().isoformat()
    session = ledger.get_luna_session(chat_id)
    resolved_run_id = active_run_id or (session.active_run_id if session else None)
    if resolved_run_id is None:
        pending = ledger.list_pending_board_packets(limit=1)
        if pending:
            resolved_run_id = pending[0].run_id

    # Load last 6 turns (12 messages) from luna_chat_log + luna_memory rows
    recent_logs = ledger.get_recent_luna_chat_log(chat_id, limit=12)
    memories = ledger.get_luna_memories(limit=10)

    messages: list[Any] = [SystemMessage(content=FAST_LANE_CHAT_SYSTEM_PROMPT)]

    if memories:
        mem_lines = [
            f"- [{m.get('category', 'constraint')}] {m.get('key')}: {m.get('value')}"
            for m in memories
            if m.get("key")
        ]
        if mem_lines:
            messages.append(
                SystemMessage(content="Persisted Luna Memory:\n" + "\n".join(mem_lines))
            )

    if hasattr(ledger, "list_open_luna_tasks"):
        open_tasks = ledger.list_open_luna_tasks(limit=5)
        if open_tasks:
            task_lines = [
                f"- [{str(t.get('task_id') or '')[:8]}] status={t.get('status')} "
                f"| seat={t.get('target_seat')} | prompt={t.get('user_prompt')}"
                for t in open_tasks
            ]
            messages.append(
                SystemMessage(content="Open Luna Tasks (luna_tasks):\n" + "\n".join(task_lines))
            )

    max_messages = min(12, max(1, int(active_settings.luna_max_history_turns)) * 2)
    history_source: list[Mapping[str, Any]] = recent_logs
    if not history_source and session and session.history:
        history_source = session.history

    for turn in history_source[-max_messages:]:
        role = str(turn.get("role") or "user").lower()
        content = str(turn.get("content") or "")
        if not content:
            continue
        if role == "assistant":
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))

    context_block = f"Live Aurelia Context:\n{live_context}\n\n" if live_context else ""
    reply_quote = f"Replying to message:\n{reply_to_text}\n\n" if reply_to_text else ""
    messages.append(
        HumanMessage(content=f"{context_block}{reply_quote}Founder Message:\n{text}")
    )

    invoke_run_id = resolved_run_id or f"luna-chat-{ist_date_str}"
    try:
        seat_resp = _invoke_seat_router(
            router,
            messages,
            invoke_run_id,
        )
    except SpendGateBlockedError:
        raise

    reply_body = seat_resp.text

    has_pending_packets = bool(ledger.list_pending_board_packets(limit=1))
    lowered = reply_body.lower()
    if has_pending_packets and "/approve" not in lowered and "/reject" not in lowered:
        reply_body = (
            f"{reply_body}\n"
            "Tap ✅ Approve / ❌ Reject or reply /approve [notes] or /reject <reason>."
        )
        seat_resp = replace(seat_resp, text=reply_body)

    # Save turn metrics to luna_chat_log
    normalized_chat_id: int | str = (
        int(chat_id) if str(chat_id).lstrip("-").isdigit() else str(chat_id)
    )
    ledger.append_luna_chat_log(
        chat_id=normalized_chat_id,
        role="user",
        persona_used=seat_resp.persona_name,
        is_standby=seat_resp.is_standby,
        content=text,
        latency_ms=0,
        cost_usd=0.0,
    )
    ledger.append_luna_chat_log(
        chat_id=normalized_chat_id,
        role="assistant",
        persona_used=seat_resp.persona_name,
        is_standby=seat_resp.is_standby,
        content=reply_body,
        latency_ms=seat_resp.latency_ms,
        cost_usd=seat_resp.cost_usd,
    )

    # Keep luna_telegram_sessions in sync for backward compatibility
    prior_session_history = list(session.history[-max_messages:]) if session else []
    updated_session_history = [
        *prior_session_history,
        {"role": "user", "content": text, "timestamp": datetime.now(UTC).isoformat()},
        {
            "role": "assistant",
            "content": reply_body,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    ][-max_messages:]
    ledger.upsert_luna_session(
        LunaTelegramSession(
            chat_id=chat_id,
            active_run_id=resolved_run_id,
            history=updated_session_history,
            updated_at=datetime.now(UTC),
        )
    )

    footer_meta = f"{seat_resp.persona_name.lower()} | {seat_resp.model_id}"
    html_text = format_luna_card(seat_resp, reply_body, footer_meta)

    return FastLaneResult(
        intent="chat",
        html_text=html_text,
        reply_markup=build_luna_card_keyboard(resolved_run_id),
        seat_response=seat_resp,
        llm_invoked=True,
        action="luna_chat",
        active_run_id=resolved_run_id,
    )
