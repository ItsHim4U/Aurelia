"""Luna Fast-Lane deterministic router, org-state builder, and Chief-of-Staff gate."""

from __future__ import annotations

import asyncio
import html
import inspect
import logging
import re
import threading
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
from aurelia.xau_backtester import DEFAULT_ARCHETYPE, STRATEGY_ARCHETYPES, TIMEFRAME_PROFILES
from bot.telegram_cards import (
    build_luna_card_keyboard,
    format_luna_card,
)
from core.seat_router import SeatResponse, SeatRouter

IntentKind = Literal["chat", "status", "task_intake"]

PROPOSAL_TTL_SECONDS = 300.0

_PROPOSALS_LOCK = threading.Lock()
_PENDING_PROPOSALS: dict[str, dict[str, Any]] = {}

_QUESTION_START_RE = re.compile(
    r"^(why|what|how|explain|which)\b",
    re.IGNORECASE,
)
_CASUAL_ACK_RE = re.compile(
    r"^(?:"
    r"hi|hello|hey|yo|sup|gm|gn|morning|evening|"
    r"great|ok|okay|k|cool|nice|thanks|thank\s+you|ty|thx|"
    r"got\s+it|roger|sounds\s+good|noted|np|perfect|awesome|alright|fine"
    r")[\s!.,?👍🙏👌✅]*$",
    re.IGNORECASE,
)
_CONFIRM_RE = re.compile(
    r"^(?:confirm|yes|run\s+it|proceed|approved)[\s!.]*$",
    re.IGNORECASE,
)
_CANCEL_RE = re.compile(
    r"^(?:cancel|no|abort|stop|nevermind|never\s+mind)[\s!.]*$",
    re.IGNORECASE,
)
_STATUS_INTENT_RE = re.compile(
    r"\b(spend|budget|status|tasks?|queue|seats?|online|health|shadow|bench)\b",
    re.IGNORECASE,
)
_STRATEGY_INTAKE_RE = re.compile(
    r"\b(?:xau|xauusd|backtest|fvg|ifvg|po3|breakout|atr|ema|vwap|r:r|"
    r"asian_breakout|london_breakout|ny_po3_ifvg|three_candle_breakout|volume_profile_va|"
    r"pass\s+this\s+to\s+nova|ask\s+nova\s+to\s+evaluate|new\s+strategy|new\s+hypothesis)\b"
    r"|\bstrat_",
    re.IGNORECASE,
)
_TASK_INTAKE_RE = re.compile(
    r"\b(test|build|fix|check|add|deploy|prep|run|rerun|re-run)\b",
    re.IGNORECASE,
)
_SHADOW_MUTATE_RE = re.compile(
    r"\b(pause|resume)\b.*\b(?:shadow|paper|#?6c|candidate)\b"
    r"|\b(?:shadow|paper|#?6c|candidate)\b.*\b(pause|resume)\b",
    re.IGNORECASE,
)
_RERUN_SEAT_RE = re.compile(
    r"\b(?:re-?run|retry)\b.*(?:#?\b[1-7]\b|\bnova\b|\bquant\b|\bengine-?5\b|\bveritas\b|\bred-?team\b)",
    re.IGNORECASE,
)
_SEAT_PING_RE = re.compile(
    r"\b(?:ping|check\s+(?:with|on)|update\s+from|status\s+of|ask)\b"
    r".*(?:#\s*(?:1|2|3|3b|4|5|6|6b|6c|7)\b|\bnova\b|\bsage\b|\bkoda\b|"
    r"\bquant\b|\bengine-?5\b|\bveritas\b|\bred-?team\b|\bshadowtracker\b|\bledger-?7\b)",
    re.IGNORECASE,
)

_SEAT_4_RE = re.compile(
    r"\b(xau|xauusd|backtest|fvg|ifvg|po3|gold|spread|slippage|"
    r"asian_breakout|london_breakout|ny_po3_ifvg|three_candle_breakout|volume_profile_va)\b",
    re.IGNORECASE,
)
_SEAT_2_RE = re.compile(
    r"\b(drill|interview|prep|job|jobs|career|resume|ml|ds)\b",
    re.IGNORECASE,
)
_SEAT_1_RE = re.compile(
    r"\b(architecture|multi-pod|multipod|charter|ceo|governance|nova)\b",
    re.IGNORECASE,
)
_SEAT_3_RE = re.compile(
    r"\b(repo|ci|code|github|pr|pipeline|deploy|build|fix|test|check|run|ruff|pytest)\b",
    re.IGNORECASE,
)

_ARCHETYPE_ALIASES: dict[str, str] = {
    "asian_breakout": "asian_breakout",
    "asian breakout": "asian_breakout",
    "asia breakout": "asian_breakout",
    "london_breakout": "london_breakout",
    "london breakout": "london_breakout",
    "ny_po3_ifvg": "ny_po3_ifvg",
    "ny po3 ifvg": "ny_po3_ifvg",
    "ny po3": "ny_po3_ifvg",
    "po3 ifvg": "ny_po3_ifvg",
    "po3": "ny_po3_ifvg",
    "ifvg": "ny_po3_ifvg",
    "three_candle_breakout": "three_candle_breakout",
    "three candle breakout": "three_candle_breakout",
    "3 candle breakout": "three_candle_breakout",
    "3-candle breakout": "three_candle_breakout",
    "volume_profile_va": "volume_profile_va",
    "volume profile va": "volume_profile_va",
    "volume profile": "volume_profile_va",
}

_GENERIC_BACKTEST_PHRASES_RE = re.compile(
    r"^\s*(?:please\s+)?(?:run|queue|start|launch|execute|test)\s+"
    r"(?:a\s+|an\s+|the\s+)?(?:xau(?:usd)?\s+)?backtest(?:\s+with\s+.*)?$",
    re.IGNORECASE,
)
_UNCODED_HINT_RE = re.compile(
    r"\b(ict|silver\s+bullet|rsi|macd|bollinger|supertrend|ichimoku|"
    r"fibonacci|fib|elliott|harmonic|turtle|mean\s+reversion|grid|martingale|"
    r"scalp|smc|order\s+block|liquidity\s+sweep|fair\s+value\s+gap|fvg|wyckoff)\b",
    re.IGNORECASE,
)

FAST_LANE_CHAT_SYSTEM_PROMPT = (
    "You are Seat +1 (Luna, Founder's Board Liaison & Chief of Staff) for Aurelia, "
    "replying to Aditya on Telegram.\n"
    "Chief-of-Staff Governance Contract:\n"
    "- Read-Only Default: Casual messages and open-ended questions NEVER queue jobs or "
    "mutate DB state.\n"
    "- Never trigger or suggest automatic web searches.\n"
    "- Reply in at most 3-4 concise bullet lines suitable for a mobile card.\n"
    "- Ground every figure, clause, candidate ID, and status strictly in the <org_state> block, "
    "Aurelia context, chat history, and memory rows.\n"
    "- Exact Seat Fault Attribution: When asked why a run stalled, fell back, or failed QA, "
    "inspect <org_state> and name the exact responsible seat (#1 Nova, #4 Quant, #5 Engine-5, "
    "#6 Veritas, or Red-Team) and root cause concisely—no lecturing or generic disclaimers.\n"
    "- Direct Seat Pinging: When asked about any seat's queue or state, report directly from "
    "<org_state>.\n"
    "- Propose-First, Confirm-to-Write: You CAN propose and queue strategy evaluations, "
    "backtests, and pod tasks for Seat #1 (Nova) and Seat #4 (Quant) from Telegram chat "
    "(never claim you cannot message Nova or launch tests from chat), but state-mutating "
    "actions require explicit confirmation; never claim a job was queued unless confirmed.\n"
    "- XAU/USD pip definition: 1 pip = $0.10 (100 pips = $10.00).\n"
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


def get_pending_proposal(chat_id: str) -> dict[str, Any] | None:
    """Return the active (non-expired) pending proposal for `chat_id`, if any."""
    key = str(chat_id).strip()
    with _PROPOSALS_LOCK:
        proposal = _PENDING_PROPOSALS.get(key)
        if proposal is None:
            return None
        if time.time() > float(proposal.get("expires_at", 0.0)):
            _PENDING_PROPOSALS.pop(key, None)
            return None
        return dict(proposal)


def clear_pending_proposal(chat_id: str) -> None:
    """Clear any pending proposal for `chat_id`."""
    key = str(chat_id).strip()
    with _PROPOSALS_LOCK:
        _PENDING_PROPOSALS.pop(key, None)


def _set_pending_proposal(chat_id: str, proposal: dict[str, Any]) -> None:
    key = str(chat_id).strip()
    payload = dict(proposal)
    payload["expires_at"] = time.time() + PROPOSAL_TTL_SECONDS
    with _PROPOSALS_LOCK:
        _PENDING_PROPOSALS[key] = payload


def is_casual_greeting_or_ack(text: str) -> bool:
    """Return True if `text` is a pure greeting or casual acknowledgment."""
    return bool(_CASUAL_ACK_RE.match((text or "").strip()))


def classify_intent(text: str) -> IntentKind:
    """Deterministic pre-LLM classifier: status | task_intake | chat."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "chat"
    if _CASUAL_ACK_RE.match(cleaned):
        return "chat"
    if _QUESTION_START_RE.match(cleaned) or cleaned.endswith("?"):
        return "chat"
    if _SHADOW_MUTATE_RE.search(cleaned):
        return "task_intake"
    if _STRATEGY_INTAKE_RE.search(cleaned):
        return "task_intake"
    word_count = len(cleaned.split())
    if word_count <= 8 and _STATUS_INTENT_RE.search(cleaned):
        return "status"
    if _SEAT_PING_RE.search(cleaned):
        return "status"
    if _TASK_INTAKE_RE.search(cleaned):
        return "task_intake"
    return "chat"


def infer_target_seat(text: str) -> str:
    """Infer target Aurelia seat (#1-#6C) for queued task intake."""
    cleaned = (text or "").strip()
    if _SHADOW_MUTATE_RE.search(cleaned):
        return "#6C"
    if _SEAT_4_RE.search(cleaned):
        return "#4"
    if _SEAT_2_RE.search(cleaned):
        return "#2"
    if _SEAT_1_RE.search(cleaned):
        return "#1"
    if _SEAT_3_RE.search(cleaned):
        return "#3"
    return "#3"


def _deterministic_card(
    *,
    intent: IntentKind,
    body: str,
    footer: str,
    action: str,
    start_ts: float,
    active_run_id: str | None = None,
    target_seat: str | None = None,
    task_id: str | None = None,
) -> FastLaneResult:
    latency_ms = max(1, int((time.perf_counter() - start_ts) * 1000))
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
    html_text = format_luna_card(seat_resp, body, footer)
    return FastLaneResult(
        intent=intent,
        html_text=html_text,
        reply_markup=build_luna_card_keyboard(active_run_id),
        seat_response=seat_resp,
        llm_invoked=False,
        action=action,
        active_run_id=active_run_id,
        target_seat=target_seat,
        task_id=task_id,
    )


def _fetch_shadow_snapshot(
    ledger: LedgerRepository,
    settings: Settings,
    shadow_tracker: Any | None = None,
) -> dict[str, Any] | None:
    """Safely fetch ShadowTracker status and paused candidates from Postgres."""
    db_pool = getattr(ledger, "_pool", None)
    tracker = shadow_tracker
    if tracker is None and db_pool is not None:
        try:
            from aurelia.shadow_tracker import ShadowTracker

            tracker = ShadowTracker(db_pool=db_pool, settings=settings)
        except Exception:
            tracker = None
    if tracker is None:
        return None
    try:
        status = dict(tracker.get_shadow_status())
    except Exception:
        return None

    paused_candidates: list[dict[str, Any]] = []
    if db_pool is not None:
        try:
            with db_pool.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT candidate_id::text, task_id::text, strategy_name, timeframe,
                           metrics_json, shadow_paused
                    FROM paper_candidates
                    WHERE status = 'promoted' AND shadow_paused = TRUE
                    ORDER BY created_at DESC
                    LIMIT 10
                    """
                ).fetchall()
            for r in rows:
                paused_candidates.append(
                    {
                        "candidate_id": r[0],
                        "task_id": r[1],
                        "strategy_name": r[2],
                        "timeframe": r[3],
                        "metrics_json": r[4] if isinstance(r[4], dict) else {},
                        "shadow_paused": bool(r[5]),
                    }
                )
        except Exception:
            pass
    status["paused_candidates"] = paused_candidates
    return status


def _fetch_recent_pod_runs(ledger: LedgerRepository, limit: int = 5) -> list[dict[str, Any]]:
    """Query the last `limit` pod runs (task + Nova + Engine-5 + Veritas/Red-Team) read-only."""
    db_pool = getattr(ledger, "_pool", None)
    if db_pool is None:
        return []
    try:
        with db_pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    t.task_id::text,
                    t.target_seat,
                    t.status,
                    t.user_prompt,
                    t.counter_proposal,
                    na.verdict AS nova_verdict,
                    na.blunt_reason AS nova_reason,
                    pe.seat_id AS exec_seat,
                    pe.effective_spec,
                    pe.summary_text AS exec_summary,
                    pe.artifact_json,
                    qv.passed AS qa_passed,
                    qv.defects AS qa_defects,
                    qv.red_team_notes
                FROM luna_tasks t
                LEFT JOIN LATERAL (
                    SELECT verdict, blunt_reason
                    FROM nova_audits
                    WHERE task_id = t.task_id
                    ORDER BY created_at DESC
                    LIMIT 1
                ) na ON TRUE
                LEFT JOIN LATERAL (
                    SELECT seat_id, effective_spec, summary_text, artifact_json
                    FROM pod_executions
                    WHERE task_id = t.task_id
                    ORDER BY created_at DESC
                    LIMIT 1
                ) pe ON TRUE
                LEFT JOIN LATERAL (
                    SELECT passed, defects, red_team_notes
                    FROM qa_verdicts
                    WHERE task_id = t.task_id
                    ORDER BY created_at DESC
                    LIMIT 1
                ) qv ON TRUE
                ORDER BY t.created_at DESC
                LIMIT %s
                """,
                (int(limit),),
            ).fetchall()
    except Exception:
        return []

    runs: list[dict[str, Any]] = []
    for r in rows:
        runs.append(
            {
                "task_id": r[0],
                "target_seat": r[1],
                "status": r[2],
                "user_prompt": r[3],
                "counter_proposal": r[4],
                "nova_verdict": r[5],
                "nova_reason": r[6],
                "exec_seat": r[7],
                "effective_spec": r[8],
                "exec_summary": r[9],
                "artifact_json": r[10] if isinstance(r[10], dict) else {},
                "qa_passed": r[11],
                "qa_defects": r[12] if isinstance(r[12], list) else [],
                "red_team_notes": r[13],
            }
        )
    return runs


def build_luna_org_context(
    ledger: LedgerRepository,
    settings: Settings | None = None,
    *,
    shadow_tracker: Any | None = None,
) -> str:
    """Build compact <org_state> block with timestamps, seats, archetypes, #6C, and pod runs."""
    active_settings = settings or get_settings()
    ist_tz = ZoneInfo(active_settings.ist_timezone) if active_settings.ist_timezone else IST_TZ
    now_utc = datetime.now(UTC)
    now_ist = now_utc.astimezone(ist_tz)

    arch_summaries = [
        f"{name} ({cfg['session_window']}, R:R {cfg['default_rr']}, min {cfg['min_rr']})"
        for name, cfg in STRATEGY_ARCHETYPES.items()
    ]

    lines = [
        "<org_state>",
        f"Timestamps: UTC={now_utc:%Y-%m-%d %H:%M:%S} | IST={now_ist:%Y-%m-%d %H:%M:%S}",
        (
            "Pipeline: #1 Nova (intake/audit) -> #4 Quant (spec/strategy mapping) -> "
            "#5 Engine-5 (backtest execution) -> #6 Veritas (QA gate) -> "
            "Red-Team (adversarial critique) -> #6C ShadowTracker (live forward paper-sim)"
        ),
        "Coded Archetypes (xau_backtester.py): " + "; ".join(arch_summaries),
        (
            "Guardrails: XAU/USD | 1 pip = $0.10 | 20:45 UTC daily flat cutoff | "
            ">= 100 trades | 6-month 5m window"
        ),
    ]

    # Live #6C ShadowTracker state
    shadow_snap = _fetch_shadow_snapshot(ledger, active_settings, shadow_tracker=shadow_tracker)
    if shadow_snap is not None:
        active_cands = shadow_snap.get("active_candidates") or []
        paused_cands = shadow_snap.get("paused_candidates") or []
        open_trades = shadow_snap.get("open_trades") or []
        stats = shadow_snap.get("stats") or {}
        cand_strs: list[str] = []
        for c in [*active_cands, *paused_cands]:
            cid = str(c.get("candidate_id") or c.get("task_id") or "")[:8]
            sname = c.get("strategy_name") or "unknown"
            metrics = c.get("metrics_json") if isinstance(c.get("metrics_json"), dict) else {}
            arch = metrics.get("archetype") or sname
            arch_cfg = STRATEGY_ARCHETYPES.get(str(arch), {})
            win = metrics.get("session_window") or arch_cfg.get("session_window", "?")
            rr = metrics.get("rr_target") or arch_cfg.get("default_rr", "?")
            state_lbl = "shadow_paused" if c.get("shadow_paused") else "active"
            cand_strs.append(f"{cid}:{arch}[{state_lbl}, {win}, R:R {rr}]")
        lines.append(
            "Shadow #6C Candidates: " + (", ".join(cand_strs) if cand_strs else "none")
        )
        lines.append(
            f"Shadow #6C Trades: open={len(open_trades)}, closed={stats.get('closed_count', 0)}, "
            f"win_rate={stats.get('win_rate_pct', 0.0)}%, "
            f"net_pnl=${stats.get('net_pnl_usd', 0.0):.2f}"
        )
    else:
        lines.append("Shadow #6C: unavailable (no DB pool or tracker offline)")

    # Last 5 pod_runs (Postgres) or open tasks (InMemory fallback)
    pod_runs = _fetch_recent_pod_runs(ledger, limit=5)
    if pod_runs:
        lines.append("Recent Pod Runs (last 5):")
        for run in pod_runs:
            tid = str(run.get("task_id") or "")[:8]
            seat = run.get("target_seat") or "?"
            status = run.get("status") or "?"
            parts = [f"{tid} seat={seat} status={status}"]
            if run.get("nova_verdict"):
                reason = str(run.get("nova_reason") or "")[:80]
                parts.append(f"#1 Nova={run['nova_verdict']}" + (f"({reason})" if reason else ""))
            if run.get("exec_seat"):
                art = run.get("artifact_json") or {}
                fallback_note = art.get("fallback_reason") or art.get("error") or ""
                exec_info = f"#4/#5={run.get('exec_seat')}"
                if fallback_note:
                    exec_info += f"(err:{str(fallback_note)[:60]})"
                parts.append(exec_info)
            if run.get("qa_passed") is not None:
                veritas = "PASS" if run["qa_passed"] else "FAIL"
                defects = run.get("qa_defects") or []
                defect_str = "; ".join(str(d) for d in defects[:2]) if defects else ""
                suffix = f"({defect_str[:80]})" if defect_str else ""
                parts.append(f"#6 Veritas={veritas}{suffix}")
            if run.get("red_team_notes"):
                parts.append(f"Red-Team={str(run['red_team_notes'])[:70]}")
            lines.append("  - " + " | ".join(parts))
    elif hasattr(ledger, "list_open_luna_tasks"):
        open_tasks = ledger.list_open_luna_tasks(limit=5)
        if open_tasks:
            lines.append("Open Pod Tasks:")
            for t in open_tasks:
                tid = str(t.get("task_id") or "")[:8]
                lines.append(
                    f"  - {tid} seat={t.get('target_seat')} status={t.get('status')} "
                    f"prompt={str(t.get('user_prompt') or '')[:60]}"
                )

    lines.append("</org_state>")
    return "\n".join(lines)


def format_queue_card(
    *,
    ledger: LedgerRepository,
    settings: Settings | None = None,
) -> FastLaneResult:
    """Render deterministic zero-LLM queue card from ledger/Postgres."""
    start = time.perf_counter()
    active_settings = settings or get_settings()
    task_counts = ledger.get_luna_task_counts()
    open_tasks = (
        ledger.list_open_luna_tasks(limit=5) if hasattr(ledger, "list_open_luna_tasks") else []
    )
    lines = [
        (
            f"• Queue: {task_counts.get('queued', 0)} queued | "
            f"{task_counts.get('running', 0)} running | "
            f"{task_counts.get('blocked', 0)} blocked | {task_counts.get('done', 0)} done"
        )
    ]
    for t in open_tasks[:3]:
        tid = str(t.get("task_id") or "")[:8]
        seat = t.get("target_seat") or "?"
        prompt = str(t.get("user_prompt") or "")[:48]
        lines.append(f"• [{tid}] {seat} ({t.get('status')}): {prompt}")
    if not open_tasks:
        lines.append("• No open tasks in queue.")
    del active_settings
    return _deterministic_card(
        intent="status",
        body="\n".join(lines),
        footer="queue | 0 tokens",
        action="fast_lane:queue",
        start_ts=start,
    )


def _build_status_card(
    *,
    chat_id: str,
    ledger: LedgerRepository,
    settings: Settings,
    text: str = "",
) -> FastLaneResult:
    start = time.perf_counter()
    lowered = text.lower()
    if "queue" in lowered:
        return format_queue_card(ledger=ledger, settings=settings)

    if "shadow" in lowered or "bench" in lowered:
        snap = _fetch_shadow_snapshot(ledger, settings)
        if snap is None:
            body = "• #6C ShadowTracker: No database pool configured or offline."
        else:
            active_c = snap.get("active_candidates") or []
            paused_c = snap.get("paused_candidates") or []
            open_t = snap.get("open_trades") or []
            stats = snap.get("stats") or {}
            body = "\n".join(
                [
                    (
                        f"• #6C Bench: {len(active_c)} active | {len(paused_c)} paused | "
                        f"{len(open_t)} open trades"
                    ),
                    (
                        f"• Closed: {stats.get('closed_count', 0)} | "
                        f"Win Rate: {stats.get('win_rate_pct', 0.0)}% | "
                        f"PF: {stats.get('profit_factor', 0.0)}"
                    ),
                    (
                        f"• Net PnL: ${stats.get('net_pnl_usd', 0.0):.2f} "
                        f"({stats.get('net_pnl_pips', 0.0):+.1f} pips)"
                    ),
                ]
            )
        return _deterministic_card(
            intent="status",
            body=body,
            footer="shadow | 0 tokens",
            action="fast_lane:shadow",
            start_ts=start,
        )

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
    return _deterministic_card(
        intent="status",
        body=body,
        footer="status | 0 tokens",
        action="fast_lane:status",
        start_ts=start,
        active_run_id=active_run_id,
    )


def _resolve_pinged_seat(text: str) -> str | None:
    lowered = text.lower()
    mapping = [
        (r"(?:#\s*1\b|\bnova\b)", "#1"),
        (r"(?:#\s*2\b|\bsage\b)", "#2"),
        (r"(?:#\s*3b\b|\bsentinel\b)", "#3B"),
        (r"(?:#\s*3\b|\bkoda\b)", "#3"),
        (r"(?:#\s*4\b|\bquant\b)", "#4"),
        (r"(?:#\s*5\b|\bengine-?5\b)", "#5"),
        (r"(?:#\s*6b\b|\bred-?team\b)", "#6B"),
        (r"(?:#\s*6c\b|\bshadowtracker\b|\bpaper-?sim\b)", "#6C"),
        (r"(?:#\s*6\b|\bveritas\b)", "#6"),
        (r"(?:#\s*7\b|\bledger-?7\b)", "#7"),
    ]
    for pattern, seat in mapping:
        if re.search(pattern, lowered):
            return seat
    return None


def _build_seat_ping_card(
    *,
    seat_id: str,
    ledger: LedgerRepository,
    settings: Settings,
) -> FastLaneResult:
    start = time.perf_counter()
    if seat_id == "#6C":
        return _build_status_card(chat_id="", ledger=ledger, settings=settings, text="shadow")

    open_tasks = (
        ledger.list_open_luna_tasks(limit=20) if hasattr(ledger, "list_open_luna_tasks") else []
    )
    seat_tasks = [
        t for t in open_tasks if str(t.get("target_seat") or "").upper() == seat_id.upper()
    ]
    pod_runs = _fetch_recent_pod_runs(ledger, limit=5)

    lines = [f"• Seat {seat_id} Ping (read-only):"]
    if seat_tasks:
        top = seat_tasks[0]
        short_tid = str(top.get("task_id") or "")[:8]
        lines.append(
            f"• Open Queue: {len(seat_tasks)} task(s) — latest [{short_tid}] "
            f"status={top.get('status')}: {str(top.get('user_prompt') or '')[:50]}"
        )
    else:
        lines.append(f"• Open Queue: 0 open tasks assigned to {seat_id}.")

    if pod_runs:
        latest = pod_runs[0]
        tid = str(latest.get("task_id") or "")[:8]
        if seat_id == "#1" and latest.get("nova_verdict"):
            reason = str(latest.get("nova_reason") or "")[:60]
            lines.append(f"• Latest Audit [{tid}]: {latest['nova_verdict']} — {reason}")
        elif seat_id in {"#4", "#5"} and latest.get("exec_seat"):
            lines.append(f"• Latest Exec [{tid}]: {str(latest.get('exec_summary') or '')[:60]}")
        elif seat_id == "#6" and latest.get("qa_passed") is not None:
            veritas = "PASS" if latest["qa_passed"] else "FAIL"
            lines.append(f"• Latest QA [{tid}]: {veritas} {latest.get('qa_defects') or ''}")
        elif seat_id == "#6B" and latest.get("red_team_notes"):
            lines.append(f"• Latest Red-Team [{tid}]: {str(latest['red_team_notes'])[:60]}")

    return _deterministic_card(
        intent="status",
        body="\n".join(lines),
        footer=f"ping {seat_id} | 0 tokens",
        action="fast_lane:seat_ping",
        start_ts=start,
        target_seat=seat_id,
    )


def _extract_backtest_params(text: str) -> tuple[str | None, str, str, float, str | None]:
    """Parse (archetype, timeframe, session_window, rr_target, uncoded_reason)."""
    lowered = text.lower()
    matched_arch: str | None = None
    for alias, canonical in _ARCHETYPE_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            matched_arch = canonical
            break

    is_backtest_req = bool(_STRATEGY_INTAKE_RE.search(text))
    if matched_arch is None and is_backtest_req:
        if _UNCODED_HINT_RE.search(lowered) or not _GENERIC_BACKTEST_PHRASES_RE.match(text):
            # Check if they explicitly asked for generic xau backtest with params
            if not re.search(r"\bxau(?:usd)?\s+backtest\b", lowered):
                return None, "5m", "", 0.0, (
                    "Strategy/mechanic is not in the coded archetype registry (xau_backtester.py). "
                    "Provide exact rule spec: entry trigger, invalidation/SL, session_window UTC, "
                    "R:R target, and confirmation filter."
                )
            if _UNCODED_HINT_RE.search(lowered):
                return None, "5m", "", 0.0, (
                    "Requested mechanic is uncoded in xau_backtester.py. "
                    "Provide exact rule spec: entry trigger, invalidation/SL, session_window UTC, "
                    "R:R target, and confirmation filter."
                )
        matched_arch = DEFAULT_ARCHETYPE

    if matched_arch is None:
        matched_arch = DEFAULT_ARCHETYPE

    cfg = STRATEGY_ARCHETYPES[matched_arch]
    tf_match = re.search(r"\b(1m|5m|15m|30m|1h)\b", lowered)
    timeframe = tf_match.group(1) if tf_match else "5m"
    if timeframe not in TIMEFRAME_PROFILES:
        timeframe = "5m"

    rr_match = re.search(r"\b1\s*:\s*(\d+(?:\.\d+)?)\b|\b(\d+(?:\.\d+)?)\s*(?:r:r|rr)\b", lowered)
    if rr_match:
        rr_val = float(rr_match.group(1) or rr_match.group(2))
    else:
        rr_val = float(cfg["default_rr"])

    return matched_arch, timeframe, str(cfg["session_window"]), rr_val, None


def _execute_proposal(
    *,
    chat_id: str,
    proposal: dict[str, Any],
    ledger: LedgerRepository,
    settings: Settings,
    nova_dispatch_hook: Callable[[dict[str, Any]], Any] | None = None,
) -> FastLaneResult:
    start = time.perf_counter()
    action_type = str(proposal.get("action_type") or "queue_backtest")

    if action_type in {"shadow_pause", "shadow_resume"}:
        target_id = str(proposal.get("target_id") or "")
        db_pool = getattr(ledger, "_pool", None)
        if db_pool is None:
            return _deterministic_card(
                intent="task_intake",
                body="• #6C ShadowTracker unavailable (no database pool configured).",
                footer="shadow | 0 tokens",
                action="fast_lane:shadow_unavailable",
                start_ts=start,
                target_seat="#6C",
            )
        from aurelia.shadow_tracker import ShadowTracker

        tracker = ShadowTracker(db_pool=db_pool, settings=settings)
        updated = (
            tracker.pause_candidate(target_id)
            if action_type == "shadow_pause"
            else tracker.resume_candidate(target_id)
        )
        if updated is None:
            return _deterministic_card(
                intent="task_intake",
                body=f"• No active #6C candidate found matching `{target_id}`.",
                footer="shadow | 0 tokens",
                action="fast_lane:shadow_not_found",
                start_ts=start,
                target_seat="#6C",
            )
        verb = "PAUSED" if action_type == "shadow_pause" else "RESUMED"
        cid = str(updated.get("task_id") or updated.get("candidate_id") or "")[:8]
        return _deterministic_card(
            intent="task_intake",
            body=f"• #6C Candidate {verb}: `{cid}` — {updated.get('strategy_name')}",
            footer=f"shadow {verb.lower()} | 0 tokens",
            action=f"fast_lane:{action_type}",
            start_ts=start,
            target_seat="#6C",
        )

    ist_tz = ZoneInfo(settings.ist_timezone) if settings.ist_timezone else IST_TZ
    ist_date_str = datetime.now(ist_tz).date().isoformat()
    target_seat = str(proposal.get("target_seat") or "#4")
    user_prompt = str(proposal.get("user_prompt") or "")
    task_row = ledger.insert_luna_task(
        user_prompt=user_prompt,
        intent_lane="task_intake",
        target_seat=target_seat,
        status="queued",
        metadata={
            "source": "telegram_fast_lane",
            "chat_id": chat_id,
            "ist_date": ist_date_str,
            "confirmed": True,
            "archetype": proposal.get("archetype"),
            "timeframe": proposal.get("timeframe"),
            "rr_target": proposal.get("rr_target"),
        },
    )
    if nova_dispatch_hook is not None:
        try:
            nova_dispatch_hook(task_row)
        except Exception as exc:  # pragma: no cover - defensive non-blocking hook
            logging.getLogger(__name__).warning("Non-blocking Nova dispatch hook failed: %s", exc)

    task_id = str(task_row.get("task_id") or "")
    snippet = user_prompt.strip()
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
    return _deterministic_card(
        intent="task_intake",
        body=body,
        footer=f"intake -> {target_seat}",
        action="fast_lane:task_intake",
        start_ts=start,
        target_seat=target_seat,
        task_id=task_id,
    )


def _handle_task_intake_proposal(
    *,
    chat_id: str,
    text: str,
    settings: Settings,
) -> FastLaneResult:
    start = time.perf_counter()
    del settings
    target_seat = infer_target_seat(text)

    if _SHADOW_MUTATE_RE.search(text):
        is_pause = bool(re.search(r"\bpause\b", text, re.IGNORECASE))
        action_type = "shadow_pause" if is_pause else "shadow_resume"
        id_match = re.search(r"\b([0-9a-f]{6,36})\b", text, re.IGNORECASE)
        target_id = id_match.group(1) if id_match else text.split()[-1]
        _set_pending_proposal(
            chat_id,
            {
                "action_type": action_type,
                "target_seat": "#6C",
                "target_id": target_id,
                "user_prompt": text,
            },
        )
        body = "\n".join(
            [
                f"• Proposed Action: `{action_type}` on #6C ShadowTracker",
                f"• Candidate ID: `{target_id}` | 1 pip = $0.10",
                "• Reply `confirm` / `yes` / `run it` to execute, or `cancel`.",
            ]
        )
        return _deterministic_card(
            intent="task_intake",
            body=body,
            footer="propose -> #6C",
            action="fast_lane:proposed_action",
            start_ts=start,
            target_seat="#6C",
        )

    if target_seat == "#4" or _STRATEGY_INTAKE_RE.search(text):
        archetype, timeframe, session_window, rr_target, uncoded_err = (
            _extract_backtest_params(text)
        )
        if uncoded_err or archetype is None:
            coded_list = ", ".join(STRATEGY_ARCHETYPES.keys())
            body = "\n".join(
                [
                    f"• Blocked (Uncoded Strategy): {uncoded_err}",
                    f"• Coded Archetypes: `{coded_list}`",
                    "• No job queued and no silent fallback performed.",
                ]
            )
            return _deterministic_card(
                intent="task_intake",
                body=body,
                footer="blocked | uncoded",
                action="fast_lane:uncoded_blocked",
                start_ts=start,
                target_seat="#4",
            )
        min_rr = float(STRATEGY_ARCHETYPES[archetype]["min_rr"])
        if rr_target < min_rr:
            body = (
                f"• Blocked (Guardrail): R:R `{rr_target}` is below minimum `{min_rr}` "
                f"for `{archetype}` (`{session_window}`, 1 pip = $0.10)."
            )
            return _deterministic_card(
                intent="task_intake",
                body=body,
                footer="blocked | guardrail",
                action="fast_lane:guardrail_blocked",
                start_ts=start,
                target_seat="#4",
            )

        action_type = "rerun_seat" if _RERUN_SEAT_RE.search(text) else "queue_backtest"
        _set_pending_proposal(
            chat_id,
            {
                "action_type": action_type,
                "target_seat": "#4",
                "archetype": archetype,
                "timeframe": timeframe,
                "session_window": session_window,
                "rr_target": rr_target,
                "user_prompt": text,
            },
        )
        body = "\n".join(
            [
                f"• Proposed Action: `{action_type}` -> Seat #4 (Quant)",
                f"• Archetype: `{archetype}` | TF: `{timeframe}` | Window: `{session_window}`",
                f"• R:R: `{rr_target}` | 1 pip = $0.10 | Cutoff: 20:45 UTC",
                "• Reply `confirm` / `yes` / `run it` to execute, or `cancel`.",
            ]
        )
        return _deterministic_card(
            intent="task_intake",
            body=body,
            footer="propose -> #4",
            action="fast_lane:proposed_action",
            start_ts=start,
            target_seat="#4",
        )

    action_type = "rerun_seat" if _RERUN_SEAT_RE.search(text) else "queue_task"
    _set_pending_proposal(
        chat_id,
        {
            "action_type": action_type,
            "target_seat": target_seat,
            "user_prompt": text,
        },
    )
    snippet = text.strip()[:64]
    body = "\n".join(
        [
            f"• Proposed Action: `{action_type}` -> Seat {target_seat}",
            f"• Task: {html.escape(snippet, quote=False)}",
            "• Reply `confirm` / `yes` / `run it` to execute, or `cancel`.",
        ]
    )
    return _deterministic_card(
        intent="task_intake",
        body=body,
        footer=f"propose -> {target_seat}",
        action="fast_lane:proposed_action",
        start_ts=start,
        target_seat=target_seat,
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
    live_context_loader: Callable[[], str] | None = None,
    reply_to_text: str | None = None,
    active_run_id: str | None = None,
    nova_dispatch_hook: Callable[[dict[str, Any]], Any] | None = None,
) -> FastLaneResult:
    """Route a free-text Telegram message through Luna's Fast-Lane Router & Confirm Gate."""
    start = time.perf_counter()
    active_settings = settings or get_settings()
    cleaned = (text or "").strip()

    # 0. Check pending_proposal state machine first
    with _PROPOSALS_LOCK:
        raw_proposal = _PENDING_PROPOSALS.get(str(chat_id).strip())
    if raw_proposal is not None:
        is_expired = time.time() > float(raw_proposal.get("expires_at", 0.0))
        if is_expired:
            clear_pending_proposal(chat_id)
            if _CONFIRM_RE.match(cleaned):
                return _deterministic_card(
                    intent="task_intake",
                    body="• Pending proposal expired (5m TTL). Please re-state your request.",
                    footer="expired | 0 tokens",
                    action="fast_lane:proposal_expired",
                    start_ts=start,
                )
        else:
            if _CONFIRM_RE.match(cleaned):
                clear_pending_proposal(chat_id)
                return _execute_proposal(
                    chat_id=chat_id,
                    proposal=raw_proposal,
                    ledger=ledger,
                    settings=active_settings,
                    nova_dispatch_hook=nova_dispatch_hook,
                )
            clear_pending_proposal(chat_id)
            if _CANCEL_RE.match(cleaned):
                return _deterministic_card(
                    intent="chat",
                    body="• Proposed action cancelled. No DB write or job queued.",
                    footer="cancelled | 0 tokens",
                    action="fast_lane:proposal_cancelled",
                    start_ts=start,
                )

    # 1. Pure greeting / casual acknowledgment deterministic <50ms fast-path (zero DB/LLM)
    if is_casual_greeting_or_ack(cleaned):
        return _deterministic_card(
            intent="chat",
            body=(
                "• Standing by, Aditya. Say /status, /queue, /shadow, "
                "or ask about any seat/strategy."
            ),
            footer="fast-path | 0 tokens",
            action="fast_lane:casual_ack",
            start_ts=start,
        )

    # 2. Direct seat ping (read-only)
    if _SEAT_PING_RE.search(cleaned) and not _QUESTION_START_RE.match(cleaned):
        pinged_seat = _resolve_pinged_seat(cleaned)
        if pinged_seat is not None:
            return _build_seat_ping_card(
                seat_id=pinged_seat,
                ledger=ledger,
                settings=active_settings,
            )

    intent = classify_intent(cleaned)

    if intent == "status":
        return _build_status_card(
            chat_id=chat_id,
            ledger=ledger,
            settings=active_settings,
            text=cleaned,
        )

    if intent == "task_intake":
        return _handle_task_intake_proposal(
            chat_id=chat_id,
            text=cleaned,
            settings=active_settings,
        )

    # 3. Chat / memory / org-state LLM path
    ist_tz = ZoneInfo(active_settings.ist_timezone) if active_settings.ist_timezone else IST_TZ
    ist_date_str = datetime.now(ist_tz).date().isoformat()
    session = ledger.get_luna_session(chat_id)
    resolved_run_id = active_run_id or (session.active_run_id if session else None)
    if resolved_run_id is None:
        pending = ledger.list_pending_board_packets(limit=1)
        if pending:
            resolved_run_id = pending[0].run_id

    recent_logs = ledger.get_recent_luna_chat_log(chat_id, limit=12)
    memories = ledger.get_luna_memories(limit=10)
    org_state_block = build_luna_org_context(ledger, active_settings)

    messages: list[Any] = [
        SystemMessage(content=FAST_LANE_CHAT_SYSTEM_PROMPT),
        SystemMessage(content=org_state_block),
    ]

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

    effective_live_context = (
        live_context
        if live_context is not None
        else (live_context_loader() if live_context_loader is not None else "")
    )
    context_block = (
        f"Live Aurelia Context:\n{effective_live_context}\n\n"
        if effective_live_context
        else ""
    )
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
