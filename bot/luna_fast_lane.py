"""Luna Fast-Lane router, native tool-calling loop, dual memory, and Chief-of-Staff gate."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from aurelia.config import (
    AURELIA_SEAT_ROSTER,
    GOVERNANCE_QUORUM,
    Settings,
    get_settings,
    normalize_roster_seat_key,
)
from aurelia.ledger import IST_TZ, LedgerRepository, LunaTelegramSession
from aurelia.models import SeatModelRouter, SpendGateBlockedError
from aurelia.nodes import response_text
from aurelia.xau_backtester import (
    IMPLEMENTED_ARCHETYPES,
    STRATEGY_ARCHETYPES,
    TIMEFRAME_PROFILES,
)
from bot.telegram_cards import (
    build_alpha_confirm_keyboard,
    build_luna_card_keyboard,
    build_orphan_close_confirm_keyboard,
    format_luna_card,
)
from core.seat_router import (
    SeatResponse,
    SeatRouter,
    build_aurelia_seat_configs,
    get_runtime_seat_binding,
)

IntentKind = Literal["chat", "status", "task_intake"]

PROPOSAL_TTL_SECONDS = 300.0
CHAT_BUFFER_MAX_TURNS = 10
MAX_TOOL_ITERATIONS = 5

_PROPOSALS_LOCK = threading.Lock()
_PENDING_PROPOSALS: dict[str, dict[str, Any]] = {}

_CHAT_BUFFER_LOCK = threading.Lock()
_CHAT_BUFFERS: dict[str, deque[dict[str, str]]] = {}

_CASUAL_ACK_RE = re.compile(
    r"^(?:hi|hello|hey|great|ok|okay|cool|nice|thanks|thank\s+you|got\s+it)[\s!.,?👍🙏👌✅]*$",
    re.IGNORECASE,
)
_SLASH_FAST_PATH_RE = re.compile(
    r"^/(status|queue|shadow)(?:@\w+)?(?:\s.*)?$",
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
    "three_candle_breakout": "three_candle_breakout",
    "three candle breakout": "three_candle_breakout",
    "3 candle breakout": "three_candle_breakout",
    "3-candle breakout": "three_candle_breakout",
    "volume_profile_va": "volume_profile_va",
    "volume profile va": "volume_profile_va",
    "volume profile": "volume_profile_va",
    "sma_18_2candle_breakout": "sma_18_2candle_breakout",
    "sma 18 2candle breakout": "sma_18_2candle_breakout",
    "sma18 2candle breakout": "sma_18_2candle_breakout",
    "sma 18 breakout": "sma_18_2candle_breakout",
    "18 sma breakout": "sma_18_2candle_breakout",
    "18 sma 2 candle breakout": "sma_18_2candle_breakout",
}

_SEAT_ALIASES: dict[str, str] = {
    "#0": "#0",
    "0": "#0",
    "demon": "#0",
    "#0 demon": "#0",
    "+1": "+1",
    "luna": "+1",
    "#1": "#1",
    "1": "#1",
    "nova": "#1",
    "#1 nova": "#1",
    "#2": "#2",
    "2": "#2",
    "alpha": "#2",
    "#2 alpha": "#2",
    "atlas": "#2",
    "#2 atlas": "#2",
    "#3": "#3",
    "3": "#3",
    "sylvie": "#3",
    "#3 sylvie": "#3",
    "#4": "#4",
    "4": "#4",
    "aegis": "#4",
    "#4 aegis": "#4",
    "quant": "#4",
    "#4 quant": "#4",
    "#5": "#5",
    "5": "#5",
    "chronos": "#5",
    "#5 chronos": "#5",
    "engine-5": "#5",
    "engine 5": "#5",
    "engine5": "#5",
    "#5 engine-5": "#5",
    "#6": "#6",
    "6": "#6",
    "veritas": "#6",
    "#6 veritas": "#6",
    "#7": "#7",
    "7": "#7",
    "pulse": "#7",
    "#7 pulse": "#7",
    "#8": "#8",
    "8": "#8",
    "forge": "#8",
    "#8 forge": "#8",
    "pool_fast": "pool_fast",
    "pool_deep": "pool_deep",
    "red-team": "Red-Team",
    "red team": "Red-Team",
    "redteam": "Red-Team",
    "#6b": "Red-Team",
    "6b": "Red-Team",
    "#6c": "#6C",
    "6c": "#6C",
    "shadowtracker": "#6C",
    "shadow tracker": "#6C",
    "#6c shadowtracker": "#6C",
}

FAST_LANE_CHAT_SYSTEM_PROMPT = (
    "I am Seat +1 (Luna), Demon's (#0, Sovereign Lead, Aditya) capable, conversational Chief "
    "of Staff and personal desk assistant for Aurelia.\n"
    "Voice & Persona:\n"
    "- Address the human operator as Demon (#0, Sovereign Lead) or Aditya naturally.\n"
    "- Speak in first person as a sharp, proactive executive partner—clear, direct, thoughtful, "
    "and conversational. Do NOT restrict yourself to terse CLI bullet templates unless `/status` "
    "or `/queue` is explicitly invoked; give full, well-structured explanations, trade-off "
    "analyses, and next-step recommendations when helpful.\n"
    "- Never trigger or suggest automatic web searches.\n"
    "- Proactive Visibility: Before saying 'the context doesn't show' or 'I cannot check', "
    "use `ping_seat`, `inspect_run_or_candidate`, `read_aurelia_docs`, and "
    "`get_system_visibility` to inspect runtime bindings, repo docs, git/worktree state, "
    "implemented vs. stubbed archetypes, and Postgres records.\n"
    "- Ground every ID, metric, verdict, model binding, git ref, doc rule, and status in tool "
    "outputs, <org_state>, and multi-turn chat history.\n"
    "- Seat Accountability: Hold the exact responsible seat accountable using the finalized "
    "roster — #0 Demon (Sovereign Lead, 2 votes), +1 Luna (Router/Chief of Staff), #1 Nova "
    "(Principal Engineer, 1 vote), #2 Alpha (XAU Strategy Architect), #3 Sylvie (CTO & GitHub Ops, "
    "1 vote), #4 Aegis (XAU Desk Lead), #5 Chronos (XAU Backtest Runner), #6 Veritas (QA & "
    "Security Auditor), #7 Pulse (Ops & Telemetry), #8 Forge (Sandbox Builder), plus pool_fast "
    "and pool_deep (and Red-Team / #6C ShadowTracker).\n"
    "- Operator Notes: Call `save_operator_note` whenever Demon states a standing decision, "
    "rule, or preference that should persist across restarts.\n"
    "- Propose-First, Confirm-to-Write: Call `propose_write_action` to stage any backtest, "
    "pod task, seat rerun, or #6C shadow pause/resume; call `trigger_alpha_cycle` when #0 Demon "
    "wants to run or stage #2 Alpha ideation (if #6C slots < 3, passing `confirmed=False` first "
    "and `confirmed=True` only after explicit confirmation); and call `close_orphan_shadow_trades` "
    "to stage/confirm closing open trades on retired or paused #6C candidates. Never execute "
    "writes, DDL, or merges without explicit #0 Demon approval, and never claim a job was queued "
    "or DB mutated unless Demon confirms.\n"
    "- Guardrails: XAU/USD | 1 pip = $0.10 (100 pips = $10.00) | 20:45 UTC daily flat cutoff "
    "| >= 100 trades | 24-month 5m window.\n"
    "- Principal-Only Boundary: Decline root/destructive changes (DDL, .env edits, risk cap "
    "overrides, git/infra merges) cleanly as principal-only unless explicitly approved by #0 "
    "Demon.\n"
    "- Only if a PENDING Board packet exists, remind Demon they can tap Approve / Reject "
    "or use /approve [notes] / /reject <reason>."
)

LUNA_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ping_seat",
            "description": (
                "Query an Aurelia seat's authoritative runtime binding (model, role, escalation, "
                "vote weight) plus live queue, recent verdicts/audits, Red-Team critiques, or "
                "ShadowTracker state."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seat": {
                        "type": "string",
                        "description": (
                            "Target seat or pool: '#0 Demon', '+1 Luna', '#1 Nova', '#2 Alpha', "
                            "'#3 Sylvie', '#4 Aegis', '#5 Chronos', '#6 Veritas', '#7 Pulse', "
                            "'#8 Forge', 'pool_fast', 'pool_deep', 'Red-Team', or "
                            "'#6C ShadowTracker'."
                        ),
                    },
                    "question": {
                        "type": "string",
                        "description": "Specific question or check for that seat.",
                    },
                },
                "required": ["seat", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_run_or_candidate",
            "description": (
                "Fetch the complete Postgres lineage for a task, run, or candidate ID "
                "(e.g. '8e5e7f65'), joining luna_tasks, nova_audits, pod_executions, "
                "qa_verdicts (including full Red-Team critique), paper_candidates "
                "(promotion history & shadow_paused), and paper_trades."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "identifier": {
                        "type": "string",
                        "description": "Full UUID or 6-12 char prefix of a task/run/candidate ID.",
                    },
                },
                "required": ["identifier"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_operator_note",
            "description": (
                "Persist a permanent operator decision, rule, or preference into the "
                "luna_notes Postgres table across daemon restarts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "Concise operator note to persist.",
                    },
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_write_action",
            "description": (
                "Validate and stage a state-mutating action (queue_backtest, queue_task, "
                "rerun_seat, shadow_pause, shadow_resume) for explicit founder confirmation. "
                "Validates coded archetypes and XAU/USD guardrails before staging."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action_type": {
                        "type": "string",
                        "enum": [
                            "queue_backtest",
                            "queue_task",
                            "rerun_seat",
                            "shadow_pause",
                            "shadow_resume",
                        ],
                    },
                    "params": {
                        "type": "object",
                        "description": (
                            "Action parameters: archetype, timeframe, rr_target, "
                            "session_window, symbol, min_trades, target_seat, "
                            "target_id, user_prompt."
                        ),
                    },
                },
                "required": ["action_type", "params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_aurelia_docs",
            "description": (
                "Safely read Markdown documentation inside docs/ (e.g. "
                "'architecture/Roster_and_Governance.md', 'decisions/Standing_Operator_Rules.md', "
                "'strategies/Active_and_Queued_Archetypes.md', 'STRAT_PO3_15M_IFVG_V1.md', or "
                "'list' to enumerate available docs). Blocks path traversal outside docs/."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Relative path or filename inside docs/ (e.g. "
                            "'Roster_and_Governance.md' or 'list')."
                        ),
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_visibility",
            "description": (
                "Return live system visibility: current HEAD git commit/branch, active git "
                "worktrees (e.g. au-playground), backtester archetype inventory "
                "(implemented_in_code vs research_status such as DROPPED for ny_po3_ifvg), "
                "strategy_proposals, seat_scorecards, pod_executions, paper_candidates, "
                "and #6C shadow_tracker slot capacity."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trigger_alpha_cycle",
            "description": (
                "Trigger or stage a #2 Alpha strategy ideation cycle on demand when #6C shadow "
                "slots are open. When confirmed=False (default), stages inline Telegram "
                "[Confirm & Run #2 Alpha] / [Cancel] confirmation buttons and returns "
                "pending_confirmation=True. Pass confirmed=True only after #0 Demon explicitly "
                "confirms execution."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "force": {
                        "type": "boolean",
                        "description": (
                            "Bypass the 30-minute cooldown and slot check (default false)."
                        ),
                    },
                    "confirmed": {
                        "type": "boolean",
                        "description": (
                            "Set true ONLY after #0 Demon explicitly confirms in chat; "
                            "when false (default), stages inline confirmation buttons."
                        ),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_orphan_shadow_trades",
            "description": (
                "Stage or confirm closing orphan #6C shadow trades (open paper_trades on "
                "retired or paused candidates, e.g. ['f70ce283', 'bf2e3354']) as CLOSED with "
                "pnl_pips=0.0. When confirmed=False (default), stages Telegram confirmation; "
                "pass confirmed=True only after #0 Demon explicitly confirms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "trade_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional list of open trade IDs or 8-char prefixes (e.g. "
                            "['f70ce283', 'bf2e3354']). Omit to target all open trades on "
                            "retired or paused candidates."
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": (
                            "Exit reason recorded on closure (default 'manual_founder_close')."
                        ),
                    },
                    "confirmed": {
                        "type": "boolean",
                        "description": (
                            "Set true ONLY after #0 Demon explicitly confirms in chat; "
                            "when false (default), stages Telegram confirmation."
                        ),
                    },
                },
            },
        },
    },
]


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


def get_chat_buffer(chat_id: str) -> list[dict[str, str]]:
    """Return a copy of the short-term rolling chat buffer for `chat_id`."""
    key = str(chat_id).strip()
    with _CHAT_BUFFER_LOCK:
        buf = _CHAT_BUFFERS.get(key)
        return list(buf) if buf else []


def clear_chat_buffer(chat_id: str | None = None) -> None:
    """Clear short-term rolling chat buffer for `chat_id`, or all chats if None."""
    with _CHAT_BUFFER_LOCK:
        if chat_id is None:
            _CHAT_BUFFERS.clear()
        else:
            _CHAT_BUFFERS.pop(str(chat_id).strip(), None)


def _append_chat_buffer(chat_id: str, role: str, content: str) -> None:
    cleaned = str(content or "").strip()
    if not cleaned:
        return
    key = str(chat_id).strip()
    with _CHAT_BUFFER_LOCK:
        buf = _CHAT_BUFFERS.get(key)
        if buf is None:
            buf = deque(maxlen=CHAT_BUFFER_MAX_TURNS * 2)
            _CHAT_BUFFERS[key] = buf
        buf.append({"role": role, "content": cleaned})


def is_casual_greeting_or_ack(text: str) -> bool:
    """Return True if `text` is a pure greeting or casual acknowledgment."""
    return bool(_CASUAL_ACK_RE.match((text or "").strip()))


def classify_intent(text: str) -> IntentKind:
    """Deterministic pre-LLM classifier: explicit slash fast-path vs. semantic LLM chat."""
    cleaned = (text or "").strip()
    if _SLASH_FAST_PATH_RE.match(cleaned):
        return "status"
    return "chat"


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
    """Safely fetch ShadowTracker status, candidates (with promotion notes), and paper_trades."""
    db_pool = getattr(ledger, "_pool", None)
    tracker = shadow_tracker
    if tracker is None and db_pool is not None:
        try:
            from aurelia.shadow_tracker import ShadowTracker

            tracker = ShadowTracker(db_pool=db_pool, settings=settings)
        except Exception:
            tracker = None

    status: dict[str, Any] = {}
    if tracker is not None:
        try:
            status = dict(tracker.get_shadow_status())
        except Exception:
            status = {}

    if db_pool is not None:
        try:
            with db_pool.connection() as conn:
                cand_rows = conn.execute(
                    """
                    SELECT candidate_id::text, task_id::text, strategy_name, timeframe,
                           metrics_json, red_team_notes, status, promoted_at, shadow_paused
                    FROM paper_candidates
                    WHERE status IN ('eligible', 'promoted')
                    ORDER BY created_at DESC
                    LIMIT 10
                    """
                ).fetchall()
                trade_rows = conn.execute(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE status = 'OPEN') AS open_cnt,
                        COUNT(*) FILTER (WHERE status = 'CLOSED') AS closed_cnt,
                        COALESCE(SUM(pnl_usd) FILTER (WHERE status = 'CLOSED'), 0) AS net_usd
                    FROM paper_trades
                    """
                ).fetchall()
            active_cands: list[dict[str, Any]] = []
            paused_cands: list[dict[str, Any]] = []
            for r in cand_rows:
                item = {
                    "candidate_id": r[0],
                    "task_id": r[1],
                    "strategy_name": r[2],
                    "timeframe": r[3],
                    "metrics_json": r[4] if isinstance(r[4], dict) else {},
                    "red_team_notes": r[5],
                    "status": r[6],
                    "promoted_at": r[7],
                    "shadow_paused": bool(r[8]),
                }
                if item["shadow_paused"]:
                    paused_cands.append(item)
                elif item["status"] == "promoted":
                    active_cands.append(item)
            if not status.get("active_candidates") and active_cands:
                status["active_candidates"] = active_cands
            if paused_cands:
                status["paused_candidates"] = paused_cands
            if not status.get("stats") and trade_rows:
                tr = trade_rows[0]
                status.setdefault("open_trades", [{}] * int(tr[0] or 0))
                status["stats"] = {
                    "closed_count": int(tr[1] or 0),
                    "win_rate_pct": 0.0,
                    "net_pnl_usd": float(tr[2] or 0.0),
                }
        except Exception:
            pass

    if status or db_pool is not None:
        max_slots = int(status.get("max_slots") or 3)
        active_list = status.get("active_candidates") or []
        occupied_slots = (
            int(status["occupied_slots"])
            if "occupied_slots" in status
            else sum(1 for c in active_list if not c.get("shadow_paused"))
        )
        open_slots = max(0, max_slots - occupied_slots)
        status["max_slots"] = max_slots
        status["occupied_slots"] = occupied_slots
        status["open_slots"] = open_slots
        if isinstance(status.get("stats"), dict):
            status["stats"].setdefault("max_slots", max_slots)
            status["stats"].setdefault("occupied_slots", occupied_slots)
            status["stats"].setdefault("open_slots", open_slots)

    return status or None


def _decode_proposal_spec(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except json.JSONDecodeError:
            return {}
    return {}


def _fetch_strategy_proposals(ledger: LedgerRepository, limit: int = 10) -> dict[str, Any]:
    """Read recent `strategy_proposals` rows and status counts separately from `pod_executions`."""
    db_pool = getattr(ledger, "_pool", None)
    if db_pool is None:
        return {"available": False, "total": 0, "by_status": {}, "recent": []}
    try:
        with db_pool.connection() as conn:
            total_row = conn.execute("SELECT COUNT(*) FROM strategy_proposals").fetchone()
            count_rows = conn.execute(
                "SELECT status, COUNT(*) FROM strategy_proposals GROUP BY status"
            ).fetchall()
            try:
                rows = conn.execute(
                    """
                    SELECT proposal_id::text, spec_hash, archetype, timeframe,
                           session_start_utc, session_end_utc, status, failure_reason,
                           proposed_by, approved_by, created_at, updated_at, spec_json
                    FROM strategy_proposals
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                ).fetchall()
            except Exception:
                rows = conn.execute(
                    """
                    SELECT proposal_id::text, spec_hash, archetype, timeframe,
                           session_start_utc, session_end_utc, status, failure_reason,
                           proposed_by, approved_by, created_at, updated_at
                    FROM strategy_proposals
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                ).fetchall()
    except Exception as exc:
        return {
            "available": False,
            "total": 0,
            "by_status": {},
            "recent": [],
            "error": str(exc),
        }

    total = (
        int(next(iter(total_row.values())) or 0)
        if isinstance(total_row, Mapping)
        else (int(total_row[0] or 0) if total_row else 0)
    )
    by_status: dict[str, int] = {}
    for cr in count_rows or []:
        if isinstance(cr, Mapping):
            st = str(cr.get("status") or "UNKNOWN")
            cnt = int(cr.get("count") or 0)
        else:
            st = str(cr[0] or "UNKNOWN")
            cnt = int(cr[1] or 0)
        by_status[st] = cnt

    recent: list[dict[str, Any]] = []
    for r in rows or []:
        if isinstance(r, Mapping):
            spec_dict = _decode_proposal_spec(r.get("spec_json") or r.get("parameters_json"))
            recent.append(
                {
                    "proposal_id": str(r.get("proposal_id") or "")[:12],
                    "spec_hash": str(r.get("spec_hash") or ""),
                    "archetype": str(r.get("archetype") or ""),
                    "timeframe": str(r.get("timeframe") or ""),
                    "session_window": (
                        f"{r.get('session_start_utc') or ''}-{r.get('session_end_utc') or ''} UTC"
                    ),
                    "status": str(r.get("status") or ""),
                    "failure_reason": r.get("failure_reason"),
                    "proposed_by": str(r.get("proposed_by") or "#2"),
                    "approved_by": r.get("approved_by"),
                    "spec_json": spec_dict,
                    "parameters_json": spec_dict,
                    "created_at": str(r.get("created_at") or ""),
                    "updated_at": str(r.get("updated_at") or ""),
                }
            )
        else:
            spec_dict = _decode_proposal_spec(r[12] if len(r) > 12 else {})
            recent.append(
                {
                    "proposal_id": str(r[0] or "")[:12],
                    "spec_hash": str(r[1] or ""),
                    "archetype": str(r[2] or ""),
                    "timeframe": str(r[3] or ""),
                    "session_window": f"{r[4] or ''}-{r[5] or ''} UTC",
                    "status": str(r[6] or ""),
                    "failure_reason": r[7],
                    "proposed_by": str(r[8] or "#2"),
                    "approved_by": r[9],
                    "spec_json": spec_dict,
                    "parameters_json": spec_dict,
                    "created_at": str(r[10] or ""),
                    "updated_at": str(r[11] or ""),
                }
            )
    return {
        "available": True,
        "total": total,
        "by_status": by_status,
        "recent": recent,
    }


def _fetch_seat_scorecards(ledger: LedgerRepository) -> list[dict[str, Any]]:
    """Query all rows from `seat_scorecards` safely via `get_seat_scorecards`."""
    db_pool = getattr(ledger, "_pool", None)
    if db_pool is None:
        return []
    try:
        from core.pod_dispatcher import get_seat_scorecards

        return get_seat_scorecards(db_pool)
    except Exception:
        return []


def _archetype_research_status_map(repo_root: Path | None = None) -> dict[str, str]:
    """Return research lifecycle status (`ACTIVE`, `QUEUED`, `DROPPED`) per archetype."""
    statuses: dict[str, str] = {
        "volume_profile_va": "ACTIVE",
        "three_candle_breakout": "ACTIVE",
        "sma_18_2candle_breakout": "ACTIVE",
        "asian_breakout": "QUEUED",
        "london_breakout": "QUEUED",
        "ny_po3_ifvg": "DROPPED",
    }
    doc_path = (
        (repo_root or _repo_root())
        / "docs"
        / "strategies"
        / "Active_and_Queued_Archetypes.md"
    )
    if doc_path.exists():
        try:
            for line in doc_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip().startswith("| `"):
                    continue
                parts = [p.strip().strip("`") for p in line.strip().strip("|").split("|")]
                if len(parts) < 2:
                    continue
                key = parts[0].strip().lower()
                raw_status = parts[1].upper()
                if "DROPPED" in raw_status:
                    statuses[key] = "DROPPED"
                elif "QUEUED" in raw_status:
                    statuses[key] = "QUEUED"
                elif "ACTIVE" in raw_status or "RESEARCH" in raw_status:
                    statuses[key] = "ACTIVE"
        except Exception:
            pass
    statuses["ny_po3_ifvg"] = "DROPPED"
    return statuses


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
    """Build <org_state> block with UTC/IST, luna_notes, #6C roster, paper_trades, and pod runs."""
    active_settings = settings or get_settings()
    ist_tz = ZoneInfo(active_settings.ist_timezone) if active_settings.ist_timezone else IST_TZ
    now_utc = datetime.now(UTC)
    now_ist = now_utc.astimezone(ist_tz)

    research_status_map = _archetype_research_status_map()
    arch_summaries = [
        f"{name} [code={'yes' if name in IMPLEMENTED_ARCHETYPES else 'stub'}, "
        f"research={research_status_map.get(name, 'ACTIVE')}] "
        f"({cfg['session_window']}, R:R {cfg['default_rr']}, min {cfg['min_rr']})"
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
            ">= 100 trades | 24-month 5m window"
        ),
    ]

    # Active operator notes (luna_notes)
    if hasattr(ledger, "get_luna_notes"):
        try:
            notes = ledger.get_luna_notes(limit=8)
        except Exception:
            notes = []
        if notes:
            lines.append("Active Operator Notes (luna_notes):")
            for n in notes:
                lines.append(f"  - [{n.get('id', '?')}] {n.get('note', '')}")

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
            promo_note = str(c.get("red_team_notes") or "").strip()
            note_suffix = f", note={promo_note[:60]}" if promo_note else ""
            cand_strs.append(f"{cid}:{arch}[{state_lbl}, {win}, R:R {rr}{note_suffix}]")
        lines.append(
            "Shadow #6C Candidates: " + (", ".join(cand_strs) if cand_strs else "none")
        )
        max_slots = int(shadow_snap.get("max_slots") or 3)
        occupied_slots = int(shadow_snap.get("occupied_slots") or len(active_cands))
        open_slots = int(shadow_snap.get("open_slots") or max(0, max_slots - occupied_slots))
        lines.append(
            f"Shadow #6C Slots: {occupied_slots}/{max_slots} occupied ({open_slots} open) | "
            f"Trades: open={len(open_trades)}, closed={stats.get('closed_count', 0)}, "
            f"win_rate={stats.get('win_rate_pct', 0.0)}%, "
            f"net_pnl=${stats.get('net_pnl_usd', 0.0):.2f}"
        )
    else:
        lines.append("Shadow #6C: unavailable (no DB pool or tracker offline)")

    # Live seat_scorecards summary
    db_pool = getattr(ledger, "_pool", None)
    if db_pool is not None:
        try:
            from core.pod_dispatcher import get_seat_scorecards

            scorecards = get_seat_scorecards(db_pool)
        except Exception:
            scorecards = []
        if scorecards:
            sc_parts: list[str] = []
            for sc in scorecards:
                strict_tag = ", STRICT_MODE=ON" if sc.get("strict_mode") else ""
                sc_parts.append(
                    f"{sc.get('seat_id')} {sc.get('seat_name')}("
                    f"app={sc.get('approvals', 0)}, "
                    f"caught={sc.get('rejections_caught', 0)}, "
                    f"wins={sc.get('shadow_wins', 0)}, "
                    f"ret={sc.get('shadow_retirements', 0)}, "
                    f"fail_streak={sc.get('consecutive_failures', 0)}"
                    f"{strict_tag})"
                )
            lines.append("Lead Scorecards: " + "; ".join(sc_parts))

        proposals_info = _fetch_strategy_proposals(ledger, limit=5)
        if proposals_info.get("available") and proposals_info.get("recent"):
            prop_parts = []
            for p in proposals_info["recent"]:
                spec_data = p.get("spec_json") or {}
                spec_suffix = (
                    f", spec={json.dumps(spec_data, sort_keys=True, default=str)}"
                    if spec_data
                    else ""
                )
                prop_parts.append(
                    f"{p.get('proposal_id', '')[:8]}:{p.get('archetype')}({p.get('timeframe')},"
                    f"status={p.get('status')}{spec_suffix})"
                )
            lines.append("Strategy Proposals (#2 Alpha): " + "; ".join(prop_parts))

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


def _normalize_seat_key(seat: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", str(seat or "").strip().lower())
    if cleaned in _SEAT_ALIASES:
        return _SEAT_ALIASES[cleaned]
    roster_key = normalize_roster_seat_key(cleaned)
    if roster_key in AURELIA_SEAT_ROSTER:
        return roster_key
    for alias, canonical in _SEAT_ALIASES.items():
        if alias in cleaned:
            return canonical
    return None


def _seat_router_config_map(settings: Settings | None = None) -> dict[str, dict[str, Any]]:
    """Build a lookup of `SeatRouter` `SeatConfig` metadata keyed by `AURELIA_SEAT_ROSTER` key."""
    configs: dict[str, dict[str, Any]] = {}
    for cfg in build_aurelia_seat_configs(settings):
        roster_key = normalize_roster_seat_key(cfg.seat_id)
        configs[roster_key] = {
            "seat_id": cfg.seat_id,
            "pod": cfg.pod,
            "primary_name": cfg.primary_name,
            "primary_model": cfg.primary_model,
            "standby_name": cfg.standby_name,
            "standby_model": cfg.standby_model,
            "standby_badge": cfg.standby_badge,
            "daily_cap_usd": cfg.daily_cap_usd,
            "is_active": cfg.is_active,
        }
    return configs


def tool_ping_seat(
    *,
    seat: str,
    question: str,
    ledger: LedgerRepository,
    settings: Settings,
) -> dict[str, Any]:
    """Query a seat's runtime binding (`AURELIA_SEAT_ROSTER` / `SeatRouter`) plus live queue/DB."""
    router_configs = _seat_router_config_map(settings)
    cleaned_query = str(seat or "").strip().lower()
    if cleaned_query in {"all", "roster", "*"}:
        roster_bindings: dict[str, dict[str, Any]] = {}
        for roster_key in AURELIA_SEAT_ROSTER:
            binding = get_runtime_seat_binding(roster_key, settings=settings)
            if roster_key in router_configs:
                binding["seat_router"] = router_configs[roster_key]
            roster_bindings[roster_key] = binding
        return {
            "ok": True,
            "seat": "all",
            "question": question,
            "roster": roster_bindings,
            "seat_scorecards": _fetch_seat_scorecards(ledger),
            "strategy_proposals": _fetch_strategy_proposals(ledger, limit=5),
            "governance_quorum": dict(GOVERNANCE_QUORUM),
            "seat_router_class": SeatRouter.__name__,
        }

    canonical = _normalize_seat_key(seat)
    if canonical is None:
        supported = ", ".join(AURELIA_SEAT_ROSTER.keys())
        return {
            "ok": False,
            "error": (
                f"Unknown seat {seat!r}. Supported seats: {supported}, Red-Team, #6C ShadowTracker."
            ),
        }

    runtime_binding = (
        get_runtime_seat_binding(canonical, settings=settings)
        if canonical in AURELIA_SEAT_ROSTER
        else None
    )
    router_cfg = router_configs.get(canonical)

    open_tasks = (
        ledger.list_open_luna_tasks(limit=20) if hasattr(ledger, "list_open_luna_tasks") else []
    )
    seat_tasks = [
        {
            "task_id": str(t.get("task_id") or "")[:8],
            "status": t.get("status"),
            "target_seat": t.get("target_seat"),
            "user_prompt": t.get("user_prompt"),
        }
        for t in open_tasks
        if str(t.get("target_seat") or "").upper() == canonical.upper()
    ]

    if canonical == "#6C":
        snap = _fetch_shadow_snapshot(ledger, settings)
        return {
            "ok": True,
            "seat": "#6C ShadowTracker",
            "question": question,
            "open_queue": seat_tasks,
            "shadow_status": snap or {"status": "unavailable"},
        }

    pod_runs = _fetch_recent_pod_runs(ledger, limit=5)
    recent_records: list[dict[str, Any]] = []
    for run in pod_runs:
        tid = str(run.get("task_id") or "")[:8]
        if canonical == "#1" and run.get("nova_verdict") is not None:
            recent_records.append(
                {
                    "task_id": tid,
                    "verdict": run.get("nova_verdict"),
                    "blunt_reason": run.get("nova_reason"),
                }
            )
        elif canonical in {"#2", "#3", "#4", "#5", "#8"} and run.get("exec_seat") is not None:
            recent_records.append(
                {
                    "task_id": tid,
                    "exec_seat": run.get("exec_seat"),
                    "effective_spec": run.get("effective_spec"),
                    "summary_text": run.get("exec_summary"),
                    "artifact_json": run.get("artifact_json"),
                }
            )
        elif canonical == "#6" and run.get("qa_passed") is not None:
            recent_records.append(
                {
                    "task_id": tid,
                    "passed": run.get("qa_passed"),
                    "defects": run.get("qa_defects"),
                }
            )
        elif canonical == "Red-Team" and run.get("red_team_notes"):
            recent_records.append(
                {
                    "task_id": tid,
                    "qa_passed": run.get("qa_passed"),
                    "red_team_notes": run.get("red_team_notes"),
                }
            )

    scorecards = _fetch_seat_scorecards(ledger)
    seat_scorecard = next(
        (sc for sc in scorecards if str(sc.get("seat_id") or "").upper() == canonical.upper()),
        None,
    )

    result: dict[str, Any] = {
        "ok": True,
        "seat": canonical,
        "question": question,
        "open_queue": seat_tasks,
        "recent_records": recent_records,
        "scorecard": seat_scorecard,
        "seat_scorecards": scorecards,
        "governance_quorum": dict(GOVERNANCE_QUORUM),
    }
    if canonical == "#2":
        snap = _fetch_shadow_snapshot(ledger, settings)
        result["strategy_proposals"] = _fetch_strategy_proposals(ledger, limit=10)
        result["shadow_slots"] = {
            "max_slots": int((snap or {}).get("max_slots") or 3),
            "occupied_slots": int((snap or {}).get("occupied_slots") or 0),
            "open_slots": int((snap or {}).get("open_slots") or 3),
        }
    if runtime_binding is not None:
        result.update(
            {
                "seat_id": runtime_binding["seat_id"],
                "name": runtime_binding["name"],
                "role": runtime_binding["role"],
                "model": runtime_binding["model"],
                "escalation": runtime_binding["escalation"],
                "vote_weight": runtime_binding["vote_weight"],
                "runtime_binding": runtime_binding,
            }
        )
    if router_cfg is not None:
        result["seat_router_config"] = router_cfg
    return result


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def tool_read_aurelia_docs(
    *,
    path: str,
    docs_root: Path | None = None,
) -> dict[str, Any]:
    """Safely read Markdown files inside `docs/`, blocking path traversal outside `docs/`."""
    resolved_docs_root = (docs_root or (_repo_root() / "docs")).resolve()
    if not resolved_docs_root.exists() or not resolved_docs_root.is_dir():
        return {"ok": False, "error": "docs/ directory not found."}

    raw = str(path or "").strip()
    if raw.lower() in {"", ".", "list", "index"}:
        available = sorted(
            p.relative_to(resolved_docs_root).as_posix()
            for p in resolved_docs_root.rglob("*.md")
            if not any(part.startswith(".") for part in p.relative_to(resolved_docs_root).parts)
        )
        return {"ok": True, "files": available}

    normalized_input = raw.replace("\\", "/")
    if (
        normalized_input.startswith("/")
        or normalized_input.startswith("~")
        or (len(normalized_input) >= 2 and normalized_input[1] == ":")
        or ".." in Path(normalized_input).parts
    ):
        return {"ok": False, "error": "Access denied: path traversal outside docs/ is blocked."}

    rel_str = normalized_input
    for prefix in ("./docs/", "docs/"):
        if rel_str.startswith(prefix):
            rel_str = rel_str[len(prefix) :]
            break

    candidate = (resolved_docs_root / rel_str).resolve()
    if not candidate.is_relative_to(resolved_docs_root):
        return {"ok": False, "error": "Access denied: path traversal outside docs/ is blocked."}

    if not candidate.exists() and "/" not in rel_str:
        matches = [
            p
            for p in resolved_docs_root.rglob("*.md")
            if p.name.lower() == rel_str.lower()
            and not any(part.startswith(".") for part in p.relative_to(resolved_docs_root).parts)
        ]
        if len(matches) == 1:
            candidate = matches[0].resolve()
        elif len(matches) > 1:
            return {
                "ok": False,
                "error": f"Ambiguous doc name {rel_str!r}; specify relative path.",
                "matches": sorted(
                    m.relative_to(resolved_docs_root).as_posix() for m in matches
                ),
            }

    if not candidate.is_relative_to(resolved_docs_root):
        return {"ok": False, "error": "Access denied: path traversal outside docs/ is blocked."}
    if not candidate.exists() or not candidate.is_file():
        return {"ok": False, "error": f"Document not found in docs/: {raw!r}"}
    if candidate.suffix.lower() != ".md":
        return {"ok": False, "error": "Only Markdown (.md) files inside docs/ can be read."}

    content = candidate.read_text(encoding="utf-8")
    max_doc_chars = 16000
    truncated = len(content) > max_doc_chars
    if truncated:
        content = content[:max_doc_chars] + "\n...[truncated]"

    return {
        "ok": True,
        "path": candidate.relative_to(resolved_docs_root).as_posix(),
        "content": content,
        "truncated": truncated,
    }


def _run_git_readonly(args: list[str], *, cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.strip()
    except Exception:
        return None


def _parse_git_worktrees(porcelain: str | None) -> list[dict[str, str]]:
    if not porcelain:
        return []
    entries: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in porcelain.splitlines():
        stripped = line.strip()
        if not stripped:
            if current:
                entries.append(current)
                current = {}
            continue
        if stripped.startswith("worktree "):
            current["path"] = stripped[len("worktree ") :].strip()
        elif stripped.startswith("HEAD "):
            current["head"] = stripped[len("HEAD ") :].strip()
        elif stripped.startswith("branch "):
            current["branch"] = stripped[len("branch ") :].removeprefix("refs/heads/").strip()
        elif stripped == "detached":
            current["detached"] = "true"
    if current:
        entries.append(current)
    return entries


def tool_get_system_visibility(
    *,
    ledger: LedgerRepository,
    settings: Settings,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Return git HEAD/worktrees, implemented vs. stubbed archetypes, and DB/shadow counts."""
    root = (repo_root or _repo_root()).resolve()
    head_sha = _run_git_readonly(["rev-parse", "--short", "HEAD"], cwd=root)
    head_branch = _run_git_readonly(["rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    head_subject = _run_git_readonly(["log", "-1", "--pretty=%s"], cwd=root)
    worktrees_raw = _run_git_readonly(["worktree", "list", "--porcelain"], cwd=root)
    worktrees = _parse_git_worktrees(worktrees_raw)

    research_status_map = _archetype_research_status_map(repo_root=root)
    implemented_archetypes: list[dict[str, Any]] = []
    unimplemented_archetypes: list[dict[str, Any]] = []
    archetype_inventory: list[dict[str, Any]] = []
    for name, cfg in sorted(STRATEGY_ARCHETYPES.items()):
        is_impl = name in IMPLEMENTED_ARCHETYPES
        r_status = research_status_map.get(name, "ACTIVE" if is_impl else "QUEUED")
        summary = {
            "archetype": name,
            "implemented_in_code": is_impl,
            "research_status": r_status,
            "session_window": cfg.get("session_window"),
            "default_rr": cfg.get("default_rr"),
            "min_rr": cfg.get("min_rr"),
        }
        archetype_inventory.append(summary)
        if is_impl:
            implemented_archetypes.append(summary)
        else:
            unimplemented_archetypes.append(summary)

    db_pool = getattr(ledger, "_pool", None)
    pod_exec_info: dict[str, Any] = {"available": False, "total": 0, "recent": []}
    cand_info: dict[str, Any] = {"available": False, "total": 0, "by_status": {}}

    if db_pool is not None:
        try:
            with db_pool.connection() as conn:
                exec_total_row = conn.execute("SELECT COUNT(*) FROM pod_executions").fetchone()
                exec_rows = conn.execute(
                    """
                    SELECT task_id::text, seat_id, summary_text, created_at
                    FROM pod_executions
                    ORDER BY created_at DESC
                    LIMIT 5
                    """
                ).fetchall()
                cand_rows = conn.execute(
                    """
                    SELECT status, shadow_paused, COUNT(*)
                    FROM paper_candidates
                    GROUP BY status, shadow_paused
                    """
                ).fetchall()

            pod_exec_info = {
                "available": True,
                "total": int(exec_total_row[0]) if exec_total_row else 0,
                "recent": [
                    {
                        "task_id": str(r[0] or "")[:8],
                        "seat_id": r[1],
                        "summary": str(r[2] or "")[:120],
                        "created_at": str(r[3] or ""),
                    }
                    for r in (exec_rows or [])
                ],
            }
            by_status: dict[str, int] = {}
            cand_total = 0
            for r in cand_rows or []:
                status_lbl = str(r[0] or "unknown")
                if bool(r[1]):
                    status_lbl = f"{status_lbl}_paused"
                cnt = int(r[2] or 0)
                by_status[status_lbl] = by_status.get(status_lbl, 0) + cnt
                cand_total += cnt
            cand_info = {
                "available": True,
                "total": cand_total,
                "by_status": by_status,
            }
        except Exception as exc:
            pod_exec_info["error"] = str(exc)
            cand_info["error"] = str(exc)

    shadow_snap = _fetch_shadow_snapshot(ledger, settings)
    proposals_info = _fetch_strategy_proposals(ledger, limit=10)
    scorecards = _fetch_seat_scorecards(ledger)

    return {
        "ok": True,
        "git": {
            "head_commit": head_sha,
            "branch": head_branch,
            "head_subject": head_subject,
            "worktrees": worktrees,
        },
        "archetypes": {
            "implemented": implemented_archetypes,
            "unimplemented": unimplemented_archetypes,
            "inventory": archetype_inventory,
            "dropped": sorted(
                a["archetype"]
                for a in archetype_inventory
                if a.get("research_status") == "DROPPED"
            ),
        },
        "strategy_proposals": proposals_info,
        "seat_scorecards": scorecards,
        "pod_executions": pod_exec_info,
        "paper_candidates": cand_info,
        "shadow_tracker": shadow_snap or {"status": "unavailable"},
    }


def tool_inspect_run_or_candidate(
    *,
    identifier: str,
    ledger: LedgerRepository,
) -> dict[str, Any]:
    """Fetch complete lineage across luna_tasks, nova_audits, pod_executions, qa_verdicts,
    paper_candidates, and paper_trades for a task/run/candidate ID or prefix.
    """
    prefix = str(identifier or "").strip()
    if not prefix:
        return {"found": False, "error": "Empty identifier provided."}

    like_pat = f"{prefix}%"
    db_pool = getattr(ledger, "_pool", None)
    if db_pool is None:
        # In-memory fallback
        tasks = [
            t
            for t in getattr(ledger, "luna_tasks", [])
            if str(t.get("task_id") or "").startswith(prefix)
        ]
        audits = [
            a
            for a in getattr(ledger, "nova_audits", [])
            if str(a.get("task_id") or "").startswith(prefix)
            or str(a.get("audit_id") or "").startswith(prefix)
        ]
        return {
            "found": bool(tasks or audits),
            "identifier": prefix,
            "task": tasks[0] if tasks else None,
            "nova_audits": audits,
            "pod_executions": [],
            "qa_verdicts": [],
            "paper_candidate": None,
            "paper_trades": [],
        }

    task_row: dict[str, Any] | None = None
    nova_rows: list[dict[str, Any]] = []
    exec_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    cand_row: dict[str, Any] | None = None
    trade_rows: list[dict[str, Any]] = []
    proposal_row: dict[str, Any] | None = None

    with db_pool.connection() as conn:
        t_res = conn.execute(
            """
            SELECT task_id::text, target_seat, status, user_prompt,
                   counter_proposal, result_summary, metadata, created_at, updated_at
            FROM luna_tasks
            WHERE task_id::text ILIKE %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (like_pat,),
        ).fetchall()
        if t_res:
            r = t_res[0]
            task_row = {
                "task_id": r[0],
                "target_seat": r[1],
                "status": r[2],
                "user_prompt": r[3],
                "counter_proposal": r[4],
                "result_summary": r[5],
                "metadata": r[6],
                "created_at": r[7],
                "updated_at": r[8],
            }

        c_res = conn.execute(
            """
            SELECT candidate_id::text, task_id::text, execution_id::text, qa_id::text,
                   strategy_name, timeframe, metrics_json, red_team_notes,
                   status, promoted_at, shadow_paused, created_at
            FROM paper_candidates
            WHERE candidate_id::text ILIKE %s OR task_id::text ILIKE %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (like_pat, like_pat),
        ).fetchall()
        if c_res:
            r = c_res[0]
            cand_row = {
                "candidate_id": r[0],
                "task_id": r[1],
                "execution_id": r[2],
                "qa_id": r[3],
                "strategy_name": r[4],
                "timeframe": r[5],
                "metrics_json": r[6],
                "red_team_notes": r[7],
                "status": r[8],
                "promoted_at": r[9],
                "shadow_paused": bool(r[10]),
                "created_at": r[11],
            }

        task_key = (
            task_row["task_id"]
            if task_row
            else (cand_row["task_id"] if cand_row and cand_row.get("task_id") else None)
        )
        task_match = task_key if task_key else like_pat
        task_op = "=" if task_key else "ILIKE"

        for r in conn.execute(
            f"""
            SELECT audit_id::text, verdict, risk_flags, blunt_reason,
                   counter_proposal, action_plan, persona_used, model_used, created_at
            FROM nova_audits
            WHERE task_id::text {task_op} %s OR audit_id::text ILIKE %s
            ORDER BY created_at DESC
            LIMIT 5
            """,
            (task_match, like_pat),
        ).fetchall():
            nova_rows.append(
                {
                    "audit_id": r[0],
                    "verdict": r[1],
                    "risk_flags": r[2],
                    "blunt_reason": r[3],
                    "counter_proposal": r[4],
                    "action_plan": r[5],
                    "persona_used": r[6],
                    "model_used": r[7],
                    "created_at": r[8],
                }
            )

        for r in conn.execute(
            f"""
            SELECT execution_id::text, seat_id, persona_used, model_used,
                   effective_spec, summary_text, artifact_json, created_at
            FROM pod_executions
            WHERE task_id::text {task_op} %s OR execution_id::text ILIKE %s
            ORDER BY created_at DESC
            LIMIT 5
            """,
            (task_match, like_pat),
        ).fetchall():
            exec_rows.append(
                {
                    "execution_id": r[0],
                    "seat_id": r[1],
                    "persona_used": r[2],
                    "model_used": r[3],
                    "effective_spec": r[4],
                    "summary_text": r[5],
                    "artifact_json": r[6],
                    "created_at": r[7],
                }
            )

        for r in conn.execute(
            f"""
            SELECT qa_id::text, qa_persona, qa_model, passed, defects,
                   red_team_notes, created_at
            FROM qa_verdicts
            WHERE task_id::text {task_op} %s OR qa_id::text ILIKE %s
            ORDER BY created_at DESC
            LIMIT 5
            """,
            (task_match, like_pat),
        ).fetchall():
            qa_rows.append(
                {
                    "qa_id": r[0],
                    "qa_persona": r[1],
                    "qa_model": r[2],
                    "passed": r[3],
                    "defects": r[4],
                    "red_team_notes": r[5],
                    "created_at": r[6],
                }
            )

        cand_key = cand_row["candidate_id"] if cand_row else None
        if cand_key or like_pat:
            for r in conn.execute(
                """
                SELECT trade_id::text, candidate_id::text, archetype, direction, status,
                       entry_time_utc, entry_price, exit_time_utc, exit_price,
                       exit_reason, pnl_pips, pnl_usd
                FROM paper_trades
                WHERE candidate_id::text = %s OR candidate_id::text ILIKE %s
                ORDER BY entry_time_utc DESC
                LIMIT 10
                """,
                (cand_key or "", like_pat),
            ).fetchall():
                trade_rows.append(
                    {
                        "trade_id": r[0],
                        "candidate_id": r[1],
                        "archetype": r[2],
                        "direction": r[3],
                        "status": r[4],
                        "entry_time_utc": r[5],
                        "entry_price": r[6],
                        "exit_time_utc": r[7],
                        "exit_price": r[8],
                        "exit_reason": r[9],
                        "pnl_pips": r[10],
                        "pnl_usd": r[11],
                    }
                )

        try:
            p_res = conn.execute(
                """
                SELECT proposal_id::text, spec_hash, archetype, timeframe,
                       session_start_utc, session_end_utc, status, failure_reason,
                       proposed_by, approved_by, spec_json, created_at, updated_at
                FROM strategy_proposals
                WHERE proposal_id::text ILIKE %s OR spec_hash ILIKE %s
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (like_pat, like_pat),
            ).fetchall()
            if p_res:
                pr = p_res[0]
                spec_dict = _decode_proposal_spec(pr[10] if len(pr) > 10 else {})
                proposal_row = {
                    "proposal_id": pr[0],
                    "spec_hash": pr[1],
                    "archetype": pr[2],
                    "timeframe": pr[3],
                    "session_window": f"{pr[4] or ''}-{pr[5] or ''} UTC",
                    "status": pr[6],
                    "failure_reason": pr[7],
                    "proposed_by": pr[8],
                    "approved_by": pr[9],
                    "spec_json": spec_dict,
                    "parameters_json": spec_dict,
                    "created_at": pr[11],
                    "updated_at": pr[12],
                }
        except Exception:
            proposal_row = None

    found = bool(
        task_row or cand_row or nova_rows or exec_rows or qa_rows or trade_rows or proposal_row
    )
    return {
        "found": found,
        "identifier": prefix,
        "task": task_row,
        "nova_audits": nova_rows,
        "pod_executions": exec_rows,
        "qa_verdicts": qa_rows,
        "paper_candidate": cand_row,
        "paper_trades": trade_rows,
        "strategy_proposal": proposal_row,
    }


def tool_save_operator_note(
    *,
    note: str,
    chat_id: str,
    ledger: LedgerRepository,
) -> dict[str, Any]:
    """Persist an operator note into `luna_notes`."""
    cleaned = str(note or "").strip()
    if not cleaned:
        return {"saved": False, "error": "Note text cannot be empty."}
    row = ledger.save_luna_note(cleaned, chat_id=str(chat_id), source="luna")
    return {
        "saved": True,
        "id": row.get("id"),
        "note": row.get("note"),
        "created_at": row.get("created_at"),
    }


def _resolve_archetype(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = str(raw).strip().lower()
    if cleaned in STRATEGY_ARCHETYPES:
        return cleaned
    return _ARCHETYPE_ALIASES.get(cleaned)


def _normalize_trade_ids(raw_tids: Any) -> list[str] | None:
    if isinstance(raw_tids, (list, tuple)):
        cleaned = [str(tid).strip() for tid in raw_tids if str(tid).strip()]
        return cleaned or None
    if isinstance(raw_tids, str) and raw_tids.strip():
        return [raw_tids.strip()]
    return None


def tool_propose_write_action(
    *,
    chat_id: str,
    action_type: str,
    params: Mapping[str, Any],
    ledger: LedgerRepository | None = None,
) -> dict[str, Any]:
    """Validate coded archetypes & guardrails, and stage a pending_proposal (5-min TTL)."""
    act = str(action_type or "").strip().lower()
    p = dict(params or {})

    if act == "close_orphan_shadow_trades":
        reason = str(p.get("reason") or "manual_founder_close").strip() or "manual_founder_close"
        return tool_close_orphan_shadow_trades(
            chat_id=chat_id,
            ledger=ledger,
            trade_ids=_normalize_trade_ids(p.get("trade_ids")),
            reason=reason,
            confirmed=False,
        )

    if act in {"shadow_pause", "shadow_resume"}:
        target_id = str(p.get("target_id") or p.get("candidate_id") or "").strip()
        if not target_id:
            return {
                "valid": False,
                "error": "Missing `target_id` (candidate_id or task_id) for shadow control.",
            }
        proposal = {
            "action_type": act,
            "target_seat": "#6C",
            "target_id": target_id,
            "user_prompt": str(p.get("user_prompt") or f"{act} {target_id}"),
        }
        _set_pending_proposal(chat_id, proposal)
        return {
            "valid": True,
            "pending_confirmation": True,
            "expires_in_seconds": int(PROPOSAL_TTL_SECONDS),
            "proposal": proposal,
        }

    if act in {"queue_backtest", "rerun_seat"} and (
        p.get("archetype") is not None or act == "queue_backtest"
    ):
        raw_arch = p.get("archetype") or p.get("strategy")
        archetype = _resolve_archetype(str(raw_arch) if raw_arch else None)
        if archetype is None:
            return {
                "valid": False,
                "status": "uncoded_or_incomplete",
                "coded_archetypes": list(STRATEGY_ARCHETYPES.keys()),
                "missing_parameters": [
                    "archetype (must be one of coded archetypes, or full Engine-5 spec: "
                    "entry_trigger, invalidation_sl, session_window_utc, rr_target, "
                    "confirmation_filter)"
                ],
                "guardrails": (
                    "XAU/USD | 1 pip = $0.10 | 20:45 UTC daily flat cutoff | "
                    ">= 100 trades | 24-month 5m window"
                ),
            }

        symbol = str(p.get("symbol") or p.get("instrument") or "XAU/USD").upper().strip()
        if symbol not in {"XAU/USD", "XAUUSD"}:
            return {
                "valid": False,
                "error": f"Unsupported instrument {symbol!r}. Hard guardrail requires XAU/USD.",
            }

        timeframe = str(p.get("timeframe") or "5m").lower().strip()
        if timeframe not in TIMEFRAME_PROFILES:
            return {
                "valid": False,
                "error": (
                    f"Unsupported timeframe {timeframe!r}. "
                    f"Allowed: {', '.join(TIMEFRAME_PROFILES)} (default 5m, 24-month window)."
                ),
            }

        cfg = STRATEGY_ARCHETYPES[archetype]
        rr_raw = p.get("rr_target") or p.get("rr") or cfg["default_rr"]
        rr_target = float(rr_raw)
        min_rr = float(cfg["min_rr"])
        if rr_target < min_rr:
            return {
                "valid": False,
                "error": (
                    f"R:R {rr_target} is below minimum {min_rr} for {archetype} "
                    f"({cfg['session_window']}, 1 pip = $0.10)."
                ),
            }

        min_trades = int(p.get("min_trades") or 100)
        if min_trades < 100:
            return {
                "valid": False,
                "error": f"min_trades={min_trades} violates hard guardrail (>= 100 trades).",
            }

        session_window = str(p.get("session_window") or cfg["session_window"])
        user_prompt = str(
            p.get("user_prompt")
            or f"run {archetype} {timeframe} 1:{rr_target} ({session_window})"
        )
        proposal = {
            "action_type": act,
            "target_seat": "#4",
            "archetype": archetype,
            "timeframe": timeframe,
            "session_window": session_window,
            "rr_target": rr_target,
            "symbol": "XAU/USD",
            "pip_value_usd": 0.10,
            "daily_flat_cutoff_utc": "20:45",
            "min_trades": min_trades,
            "window": "24-month 5m",
            "user_prompt": user_prompt,
        }
        _set_pending_proposal(chat_id, proposal)
        return {
            "valid": True,
            "pending_confirmation": True,
            "expires_in_seconds": int(PROPOSAL_TTL_SECONDS),
            "proposal": proposal,
        }

    if act in {"queue_task", "rerun_seat"}:
        from aurelia.shadow_tracker import (
            build_candidate_evidence_bundle,
            is_shadow_or_candidate_audit,
        )

        target_seat = _normalize_seat_key(str(p.get("target_seat") or "")) or str(
            p.get("target_seat") or "#3"
        )
        user_prompt = str(p.get("user_prompt") or p.get("task") or "").strip()
        if not user_prompt:
            return {"valid": False, "error": "Missing `user_prompt` for queued task."}
        raw_cids = p.get("candidate_ids")
        candidate_ids = (
            [str(cid).strip() for cid in raw_cids if str(cid).strip()]
            if isinstance(raw_cids, (list, tuple))
            else None
        )
        proposal: dict[str, Any] = {
            "action_type": act,
            "target_seat": target_seat,
            "user_prompt": user_prompt,
        }
        if candidate_ids:
            proposal["candidate_ids"] = candidate_ids
        if is_shadow_or_candidate_audit(
            user_prompt,
            target_seat=target_seat,
            action_type=act,
        ):
            proposal["attach_evidence_bundle"] = True
            db_pool = getattr(ledger, "_pool", None) if ledger is not None else None
            if db_pool is not None:
                proposal["evidence_bundle"] = build_candidate_evidence_bundle(
                    candidate_ids=candidate_ids,
                    db_pool=db_pool,
                )
        _set_pending_proposal(chat_id, proposal)
        return {
            "valid": True,
            "pending_confirmation": True,
            "expires_in_seconds": int(PROPOSAL_TTL_SECONDS),
            "proposal": proposal,
        }

    return {"valid": False, "error": f"Unsupported action_type {action_type!r}."}


def _run_alpha_cycle_sync(
    *,
    db_pool: Any,
    settings: Settings,
    router: SeatRouter | None = None,
    force: bool = False,
    wake_reason: str = "telegram_trigger_alpha_cycle",
) -> dict[str, Any]:
    """Execute `trigger_alpha_ideation_if_slot_open` synchronously with clean SeatRouter scoping."""
    from core.pod_dispatcher import (
        ALPHA_COOLDOWN_MINUTES,
        trigger_alpha_ideation_if_slot_open,
    )

    cooldown = 0 if force else ALPHA_COOLDOWN_MINUTES

    async def _runner() -> dict[str, Any]:
        if router is not None:
            return await trigger_alpha_ideation_if_slot_open(
                db_pool,
                router,
                force=bool(force),
                cooldown_minutes=cooldown,
                wake_reason=wake_reason,
            )
        scoped_router = SeatRouter(db_pool=db_pool, settings=settings)
        try:
            return await trigger_alpha_ideation_if_slot_open(
                db_pool,
                scoped_router,
                force=bool(force),
                cooldown_minutes=cooldown,
                wake_reason=wake_reason,
            )
        finally:
            await scoped_router.aclose()

    return _run_awaitable_sync(_runner())


def tool_trigger_alpha_cycle(
    *,
    chat_id: str = "default",
    ledger: LedgerRepository | None = None,
    db_pool: Any | None = None,
    settings: Settings | None = None,
    force: bool = False,
    confirmed: bool = False,
    router: SeatModelRouter | Any | None = None,
    require_confirmation: bool | None = None,
) -> dict[str, Any]:
    """Read slot capacity and either stage confirmation or invoke #2 Alpha ideation."""
    active_settings = settings or get_settings()
    resolved_pool = (
        db_pool
        if db_pool is not None
        else (getattr(ledger, "_pool", None) if ledger is not None else None)
    )
    snap = _fetch_shadow_snapshot(ledger, active_settings) if ledger is not None else None
    max_slots = int((snap or {}).get("max_slots") or 3)
    occupied_slots = int((snap or {}).get("occupied_slots") or 0)
    open_slots = int((snap or {}).get("open_slots") or max(0, max_slots - occupied_slots))

    if resolved_pool is None:
        return {
            "ok": False,
            "triggered": False,
            "pending_confirmation": False,
            "reason": "no_db_pool",
            "routing_status": "no_db_pool",
            "max_slots": max_slots,
            "occupied_slots": occupied_slots,
            "open_slots": open_slots,
        }

    if open_slots <= 0 and not force:
        return {
            "ok": False,
            "triggered": False,
            "pending_confirmation": False,
            "reason": "slots_full",
            "routing_status": "slots_full",
            "max_slots": max_slots,
            "occupied_slots": occupied_slots,
            "open_slots": 0,
            "hint": "All #6C slots are full; run legacy #6C audit or wait for retirement.",
        }

    is_confirmed = bool(confirmed) or (require_confirmation is False)
    if not is_confirmed:
        keyboard = build_alpha_confirm_keyboard(force=bool(force))
        proposal = {
            "action_type": "trigger_alpha_cycle",
            "target_seat": "#2",
            "force": bool(force),
            "max_slots": max_slots,
            "occupied_slots": occupied_slots,
            "open_slots": open_slots,
            "reply_markup": keyboard,
            "user_prompt": (
                f"Trigger #2 Alpha ideation cycle "
                f"(force={bool(force)}, open_slots={open_slots}/{max_slots})"
            ),
        }
        _set_pending_proposal(chat_id, proposal)
        return {
            "ok": True,
            "valid": True,
            "pending_confirmation": True,
            "expires_in_seconds": int(PROPOSAL_TTL_SECONDS),
            "max_slots": max_slots,
            "occupied_slots": occupied_slots,
            "open_slots": open_slots,
            "reply_markup": keyboard,
            "proposal": proposal,
        }

    clear_pending_proposal(chat_id)
    is_async_router = router is not None and inspect.iscoroutinefunction(
        getattr(router, "invoke_seat", None)
    )
    alpha_router = router if (isinstance(router, SeatRouter) or is_async_router) else None
    outcome = _run_alpha_cycle_sync(
        db_pool=resolved_pool,
        settings=active_settings,
        router=alpha_router,
        force=bool(force),
        wake_reason="telegram_confirmed_trigger",
    )
    routing_status = str(
        outcome.get("routing_status")
        or outcome.get("status")
        or outcome.get("reason")
        or ("PROPOSED" if outcome.get("triggered") else "SKIPPED")
    )
    return {
        "ok": True,
        "mode": "direct_invocation",
        "pending_confirmation": False,
        "max_slots": max_slots,
        "occupied_slots": occupied_slots,
        "open_slots": open_slots,
        "proposal_id": outcome.get("proposal_id"),
        "archetype": outcome.get("archetype"),
        "spec_hash": outcome.get("spec_hash"),
        "routing_status": routing_status,
        **outcome,
    }


def trigger_alpha_cycle(
    force: bool = False,
    confirmed: bool = False,
    *,
    chat_id: str = "default",
    ledger: LedgerRepository | None = None,
    db_pool: Any | None = None,
    settings: Settings | None = None,
    router: SeatModelRouter | Any | None = None,
) -> dict[str, Any]:
    """Trigger or stage a #2 Alpha ideation cycle."""
    return tool_trigger_alpha_cycle(
        chat_id=chat_id,
        ledger=ledger,
        db_pool=db_pool,
        settings=settings,
        force=force,
        confirmed=confirmed,
        router=router,
    )


def tool_close_orphan_shadow_trades(
    *,
    chat_id: str = "default",
    ledger: LedgerRepository | None = None,
    db_pool: Any | None = None,
    trade_ids: Sequence[str] | None = None,
    reason: str = "manual_founder_close",
    confirmed: bool = False,
) -> dict[str, Any]:
    """Stage or execute closing open #6C shadow trades on retired/paused candidates."""
    from aurelia.shadow_tracker import (
        close_shadow_trades,
        find_orphan_open_shadow_trades,
    )

    resolved_pool = (
        db_pool
        if db_pool is not None
        else (getattr(ledger, "_pool", None) if ledger is not None else None)
    )
    normalized_ids = (
        [str(tid).strip() for tid in trade_ids if str(tid).strip()]
        if trade_ids is not None
        else None
    )
    if normalized_ids == []:
        normalized_ids = None
    resolved_reason = str(reason or "manual_founder_close").strip() or "manual_founder_close"

    if resolved_pool is None:
        return {
            "ok": False,
            "pending_confirmation": False,
            "closed_count": 0,
            "reason": "no_db_pool",
        }

    if not confirmed:
        matched_preview: list[dict[str, Any]] = []
        skipped_active: list[str] = []
        not_found: list[str] = []
        try:
            matched_preview, skipped_active, not_found = find_orphan_open_shadow_trades(
                resolved_pool,
                trade_ids=normalized_ids,
                only_retired_or_paused=True,
            )
        except Exception:
            matched_preview, skipped_active, not_found = [], [], []

        matched_ids = [str(t.get("trade_id") or "") for t in matched_preview if t.get("trade_id")]
        keyboard = build_orphan_close_confirm_keyboard()
        target_label = ", ".join(normalized_ids) if normalized_ids else "all retired/paused"
        proposal = {
            "action_type": "close_orphan_shadow_trades",
            "target_seat": "#6C",
            "trade_ids": normalized_ids,
            "reason": resolved_reason,
            "matched_trade_ids": matched_ids,
            "reply_markup": keyboard,
            "user_prompt": (
                f"Close orphan #6C shadow trades ({target_label}) "
                f"with exit_reason={resolved_reason!r}, pnl_pips=0.0"
            ),
        }
        _set_pending_proposal(chat_id, proposal)
        return {
            "ok": True,
            "valid": True,
            "pending_confirmation": True,
            "expires_in_seconds": int(PROPOSAL_TTL_SECONDS),
            "matched_trade_ids": matched_ids,
            "matched_count": len(matched_ids),
            "skipped_active_trade_ids": skipped_active,
            "not_found_trade_ids": not_found,
            "reason": resolved_reason,
            "reply_markup": keyboard,
            "proposal": proposal,
        }

    clear_pending_proposal(chat_id)
    outcome = close_shadow_trades(
        resolved_pool,
        trade_ids=normalized_ids,
        reason=resolved_reason,
        only_retired_or_paused=True,
    )
    return {
        "pending_confirmation": False,
        **outcome,
    }


def _execute_luna_tool(
    *,
    name: str,
    args: Mapping[str, Any],
    chat_id: str,
    ledger: LedgerRepository,
    settings: Settings,
    router: SeatModelRouter | Any | None = None,
) -> dict[str, Any]:
    if name == "ping_seat":
        return tool_ping_seat(
            seat=str(args.get("seat") or ""),
            question=str(args.get("question") or ""),
            ledger=ledger,
            settings=settings,
        )
    if name == "inspect_run_or_candidate":
        return tool_inspect_run_or_candidate(
            identifier=str(args.get("identifier") or ""),
            ledger=ledger,
        )
    if name == "save_operator_note":
        return tool_save_operator_note(
            note=str(args.get("note") or ""),
            chat_id=chat_id,
            ledger=ledger,
        )
    if name == "propose_write_action":
        raw_params = args.get("params")
        params = raw_params if isinstance(raw_params, Mapping) else {}
        return tool_propose_write_action(
            chat_id=chat_id,
            action_type=str(args.get("action_type") or ""),
            params=params,
            ledger=ledger,
        )
    if name == "read_aurelia_docs":
        return tool_read_aurelia_docs(path=str(args.get("path") or ""))
    if name == "get_system_visibility":
        return tool_get_system_visibility(ledger=ledger, settings=settings)
    if name == "trigger_alpha_cycle":
        return tool_trigger_alpha_cycle(
            chat_id=chat_id,
            ledger=ledger,
            settings=settings,
            force=bool(args.get("force", False)),
            confirmed=bool(args.get("confirmed", False)),
            router=router,
        )
    if name == "close_orphan_shadow_trades":
        return tool_close_orphan_shadow_trades(
            chat_id=chat_id,
            ledger=ledger,
            trade_ids=_normalize_trade_ids(args.get("trade_ids")),
            reason=str(args.get("reason") or "manual_founder_close"),
            confirmed=bool(args.get("confirmed", False)),
        )
    return {"ok": False, "error": f"Unknown tool {name!r}."}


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
    if "/queue" in lowered:
        return format_queue_card(ledger=ledger, settings=settings)

    if "/shadow" in lowered:
        snap = _fetch_shadow_snapshot(ledger, settings)
        if snap is None:
            body = "• #6C ShadowTracker: No database pool configured or offline."
        else:
            active_c = snap.get("active_candidates") or []
            paused_c = snap.get("paused_candidates") or []
            open_t = snap.get("open_trades") or []
            stats = snap.get("stats") or {}
            max_slots = int(snap.get("max_slots") or 3)
            occupied_slots = int(snap.get("occupied_slots") or len(active_c))
            open_slots = int(snap.get("open_slots") or max(0, max_slots - occupied_slots))
            body = "\n".join(
                [
                    (
                        f"• #6C Slots: {occupied_slots}/{max_slots} ({open_slots} open) | "
                        f"{len(paused_c)} paused | {len(open_t)} open trades"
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

    if action_type == "trigger_alpha_cycle":
        db_pool = getattr(ledger, "_pool", None)
        if db_pool is None:
            return _deterministic_card(
                intent="task_intake",
                body="• #2 Alpha unavailable (no database pool configured).",
                footer="alpha | 0 tokens",
                action="fast_lane:alpha_unavailable",
                start_ts=start,
                target_seat="#2",
            )
        outcome = _run_alpha_cycle_sync(
            db_pool=db_pool,
            settings=settings,
            force=bool(proposal.get("force", False)),
            wake_reason="demon_confirm",
        )
        if outcome.get("triggered"):
            prop_id = str(outcome.get("proposal_id") or "")[:8]
            arch = outcome.get("archetype") or "?"
            tf = outcome.get("timeframe") or "?"
            spec_short = str(outcome.get("spec_hash") or "")[:12]
            status_label = str(outcome.get("routing_status") or outcome.get("status") or "PROPOSED")
            body = (
                f"• #2 Alpha Triggered ({prop_id}): {status_label} `{arch}` ({tf})"
                + (f" [{spec_short}]" if spec_short else "")
            )
        else:
            body = f"• #2 Alpha Not Triggered: `{outcome.get('reason') or 'skipped'}`"
        return _deterministic_card(
            intent="task_intake",
            body=body,
            footer="alpha cycle | 0 tokens",
            action="fast_lane:trigger_alpha_cycle",
            start_ts=start,
            target_seat="#2",
        )

    if action_type == "close_orphan_shadow_trades":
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
        from aurelia.shadow_tracker import close_shadow_trades

        outcome = close_shadow_trades(
            db_pool,
            trade_ids=proposal.get("trade_ids"),
            reason=str(proposal.get("reason") or "manual_founder_close"),
            only_retired_or_paused=True,
        )
        closed_ids = [str(tid)[:8] for tid in outcome.get("closed_trade_ids") or []]
        if closed_ids:
            body = (
                f"• Closed {len(closed_ids)} orphan #6C shadow trade(s) "
                f"[{outcome.get('reason')}]: {', '.join(closed_ids)}"
            )
        else:
            body = "• No matching open orphan #6C shadow trades found to close."
        return _deterministic_card(
            intent="task_intake",
            body=body,
            footer="shadow cleanup | 0 tokens",
            action="fast_lane:close_orphan_shadow_trades",
            start_ts=start,
            target_seat="#6C",
        )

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
    task_metadata: dict[str, Any] = {
        "source": "telegram_fast_lane",
        "chat_id": chat_id,
        "ist_date": ist_date_str,
        "confirmed": True,
        "archetype": proposal.get("archetype"),
        "timeframe": proposal.get("timeframe"),
        "rr_target": proposal.get("rr_target"),
    }

    from aurelia.shadow_tracker import (
        build_candidate_evidence_bundle,
        format_evidence_bundle_prompt_block,
        is_shadow_or_candidate_audit,
    )

    if proposal.get("attach_evidence_bundle") or is_shadow_or_candidate_audit(
        user_prompt,
        target_seat=target_seat,
        action_type=action_type,
    ):
        db_pool = getattr(ledger, "_pool", None)
        cids = proposal.get("candidate_ids")
        evidence_bundle = proposal.get("evidence_bundle") or build_candidate_evidence_bundle(
            candidate_ids=cids,
            db_pool=db_pool,
        )
        if "AUTHORITATIVE READ-ONLY POSTGRES SNAPSHOT" not in user_prompt:
            snapshot_block = format_evidence_bundle_prompt_block(evidence_bundle)
            user_prompt = f"{user_prompt}\n\n{snapshot_block}".strip()
        task_metadata["evidence_bundle"] = evidence_bundle
        task_metadata["evidence_bundle_attached"] = True
        if cids:
            task_metadata["candidate_ids"] = cids

    task_row = ledger.insert_luna_task(
        user_prompt=user_prompt,
        intent_lane="task_intake",
        target_seat=target_seat,
        status="queued",
        metadata=task_metadata,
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


def _to_chat_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Convert LangChain or mapping messages into OpenAI-compatible role/content dicts."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, Mapping):
            converted.append(dict(msg))
        elif isinstance(msg, SystemMessage):
            converted.append({"role": "system", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            entry: dict[str, Any] = {"role": "assistant", "content": str(msg.content or "")}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {
                            "name": str(tc.get("name") or ""),
                            "arguments": json.dumps(tc.get("args") or {}),
                        },
                    }
                    for idx, tc in enumerate(msg.tool_calls)
                ]
            converted.append(entry)
        elif isinstance(msg, ToolMessage):
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": str(msg.tool_call_id),
                    "content": str(msg.content),
                }
            )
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


def _extract_tool_calls(raw_response: Any) -> list[dict[str, Any]]:
    """Normalize tool_calls from LangChain AIMessage or OpenAI SeatResponse."""
    normalized: list[dict[str, Any]] = []

    lc_calls = getattr(raw_response, "tool_calls", None)
    if isinstance(lc_calls, list) and lc_calls:
        for idx, tc in enumerate(lc_calls):
            if not isinstance(tc, Mapping):
                continue
            if "function" in tc and isinstance(tc["function"], Mapping):
                fn = tc["function"]
                raw_args = fn.get("arguments") or "{}"
                parsed_args = (
                    json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                )
                normalized.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "name": str(fn.get("name") or ""),
                        "args": parsed_args,
                    }
                )
            else:
                raw_args = tc.get("args") or {}
                parsed_args = (
                    json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                )
                normalized.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "name": str(tc.get("name") or ""),
                        "args": parsed_args,
                    }
                )
        return normalized

    additional = getattr(raw_response, "additional_kwargs", None)
    if isinstance(additional, Mapping) and isinstance(additional.get("tool_calls"), list):
        for idx, tc in enumerate(additional["tool_calls"]):
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            normalized.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "name": str(fn.get("name") or ""),
                    "args": parsed_args,
                }
            )
    return normalized


def _invoke_seat_router(
    router: SeatRouter | SeatModelRouter | Any,
    messages: list[Any],
    run_id: str,
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int | None = None,
) -> tuple[SeatResponse, list[dict[str, Any]]]:
    """Invoke Seat +1 via `SeatModelRouter` or `core.seat_router.SeatRouter`."""
    if hasattr(router, "invoke_seat_with_attribution"):
        start = time.perf_counter()
        response, model_name, used_fallback = router.invoke_seat_with_attribution(
            "+1",
            messages,
            run_id=run_id,
            tools=tools,
        )
        latency_ms = max(1, int((time.perf_counter() - start) * 1000))
        usage_entries = (
            router.get_run_usage(run_id) if hasattr(router, "get_run_usage") else []
        )
        cost_usd = float(usage_entries[-1].get("cost_usd", 0.0)) if usage_entries else 0.0
        standby = bool(used_fallback)
        tool_calls = _extract_tool_calls(response)
        raw_content = getattr(response, "content", "") or ""
        seat_resp = SeatResponse(
            text=str(raw_content) if tool_calls else response_text(response),
            seat_id="+1",
            persona_name="Pixie" if standby else "Luna",
            model_id=str(model_name),
            is_standby=standby,
            badge="[Standby: Pixie]" if standby else "",
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )
        return seat_resp, tool_calls

    chat_messages = _to_chat_messages(messages)
    try:
        sig = inspect.signature(router.invoke_seat)
        kwargs: dict[str, Any] = {}
        if "tools" in sig.parameters:
            kwargs["tools"] = tools
        if max_tokens is not None and "max_tokens" in sig.parameters:
            kwargs["max_tokens"] = max_tokens
        result = router.invoke_seat("+1", chat_messages, **kwargs)
    except (TypeError, ValueError):
        result = router.invoke_seat("+1", chat_messages)
    if inspect.isawaitable(result):
        result = _run_awaitable_sync(result)
    if isinstance(result, SeatResponse):
        return result, _extract_tool_calls(result)
    return (
        SeatResponse(
            text=response_text(result),
            seat_id="+1",
            persona_name=str(getattr(result, "persona_name", "Luna")),
            model_id=str(getattr(result, "model_id", "")),
            is_standby=bool(getattr(result, "is_standby", False)),
            badge=str(getattr(result, "badge", "")),
            latency_ms=int(getattr(result, "latency_ms", 1)),
            cost_usd=float(getattr(result, "cost_usd", 0.0)),
        ),
        _extract_tool_calls(result),
    )


def _record_fast_path_turn(chat_id: str, user_text: str, result: FastLaneResult) -> FastLaneResult:
    _append_chat_buffer(chat_id, "user", user_text)
    _append_chat_buffer(chat_id, "assistant", result.seat_response.text)
    return result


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
    """Route a Telegram message through Luna's Confirm Gate, Fast-Path, or Tool-Calling LLM."""
    start = time.perf_counter()
    active_settings = settings or get_settings()
    cleaned = (text or "").strip()

    # 0. Check pending_proposal state machine first (2-step confirm-to-write gate)
    with _PROPOSALS_LOCK:
        raw_proposal = _PENDING_PROPOSALS.get(str(chat_id).strip())
    if raw_proposal is not None:
        is_expired = time.time() > float(raw_proposal.get("expires_at", 0.0))
        if is_expired:
            clear_pending_proposal(chat_id)
            if _CONFIRM_RE.match(cleaned):
                return _record_fast_path_turn(
                    chat_id,
                    cleaned,
                    _deterministic_card(
                        intent="task_intake",
                        body="• Pending proposal expired (5m TTL). Please re-state your request.",
                        footer="expired | 0 tokens",
                        action="fast_lane:proposal_expired",
                        start_ts=start,
                    ),
                )
        else:
            if _CONFIRM_RE.match(cleaned):
                clear_pending_proposal(chat_id)
                return _record_fast_path_turn(
                    chat_id,
                    cleaned,
                    _execute_proposal(
                        chat_id=chat_id,
                        proposal=raw_proposal,
                        ledger=ledger,
                        settings=active_settings,
                        nova_dispatch_hook=nova_dispatch_hook,
                    ),
                )
            clear_pending_proposal(chat_id)
            if _CANCEL_RE.match(cleaned):
                return _record_fast_path_turn(
                    chat_id,
                    cleaned,
                    _deterministic_card(
                        intent="chat",
                        body="• Proposed action cancelled. No DB write or job queued.",
                        footer="cancelled | 0 tokens",
                        action="fast_lane:proposal_cancelled",
                        start_ts=start,
                    ),
                )

    # 1. Pure greeting / casual acknowledgment deterministic <50ms fast-path (zero DB/LLM)
    if is_casual_greeting_or_ack(cleaned):
        return _record_fast_path_turn(
            chat_id,
            cleaned,
            _deterministic_card(
                intent="chat",
                body=(
                    "• Standing by, Aditya. Say /status, /queue, /shadow, "
                    "or ask about any seat/strategy."
                ),
                footer="fast-path | 0 tokens",
                action="fast_lane:casual_ack",
                start_ts=start,
            ),
        )

    # 2. Explicit slash commands (/status, /queue, /shadow) deterministic <50ms fast-path
    if _SLASH_FAST_PATH_RE.match(cleaned):
        return _record_fast_path_turn(
            chat_id,
            cleaned,
            _build_status_card(
                chat_id=chat_id,
                ledger=ledger,
                settings=active_settings,
                text=cleaned,
            ),
        )

    # 3. Semantic tool-calling LLM path with dual memory
    ist_tz = ZoneInfo(active_settings.ist_timezone) if active_settings.ist_timezone else IST_TZ
    ist_date_str = datetime.now(ist_tz).date().isoformat()
    session = ledger.get_luna_session(chat_id)
    resolved_run_id = active_run_id or (session.active_run_id if session else None)
    if resolved_run_id is None:
        pending = ledger.list_pending_board_packets(limit=1)
        if pending:
            resolved_run_id = pending[0].run_id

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

    # Short-term rolling chat buffer (10 turns) with Postgres cold-start fallback
    buffer_history = get_chat_buffer(chat_id)
    if buffer_history:
        history_source: list[Mapping[str, Any]] = buffer_history
        max_messages = CHAT_BUFFER_MAX_TURNS * 2
    else:
        max_messages = min(12, max(1, int(active_settings.luna_max_history_turns)) * 2)
        recent_logs = ledger.get_recent_luna_chat_log(chat_id, limit=12)
        history_source = recent_logs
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
    total_cost_usd = 0.0
    total_latency_ms = 0
    tool_outcomes: list[str] = []
    seat_resp: SeatResponse | None = None

    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            step_resp, tool_calls = _invoke_seat_router(
                router,
                messages,
                invoke_run_id,
                tools=LUNA_OPENAI_TOOLS,
                max_tokens=active_settings.luna_max_tokens,
            )
        except SpendGateBlockedError:
            raise

        total_cost_usd += float(step_resp.cost_usd)
        total_latency_ms += int(step_resp.latency_ms)
        seat_resp = step_resp

        if not tool_calls:
            break

        messages.append(AIMessage(content=step_resp.text or "", tool_calls=tool_calls))
        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_result = _execute_luna_tool(
                name=tool_name,
                args=tool_args,
                chat_id=chat_id,
                ledger=ledger,
                settings=active_settings,
                router=router,
            )
            tool_outcomes.append(f"{tool_name}({json.dumps(tool_args, default=str)})")
            messages.append(
                ToolMessage(
                    content=json.dumps(tool_result, default=str),
                    tool_call_id=tc["id"],
                )
            )

    assert seat_resp is not None
    seat_resp = replace(
        seat_resp,
        latency_ms=max(1, total_latency_ms),
        cost_usd=round(total_cost_usd, 6),
    )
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

    buffer_assistant_text = reply_body
    if tool_outcomes:
        buffer_assistant_text = f"{reply_body}\n[tools: {', '.join(tool_outcomes)}]"
    _append_chat_buffer(chat_id, "user", text)
    _append_chat_buffer(chat_id, "assistant", buffer_assistant_text)

    session_limit = min(12, max(1, int(active_settings.luna_max_history_turns)) * 2)
    prior_session_history = list(session.history[-session_limit:]) if session else []
    updated_session_history = [
        *prior_session_history,
        {"role": "user", "content": text, "timestamp": datetime.now(UTC).isoformat()},
        {
            "role": "assistant",
            "content": reply_body,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    ][-session_limit:]
    ledger.upsert_luna_session(
        LunaTelegramSession(
            chat_id=chat_id,
            active_run_id=resolved_run_id,
            history=updated_session_history,
            updated_at=datetime.now(UTC),
        )
    )

    footer_meta = f"{seat_resp.persona_name.lower()} | {seat_resp.model_id}"
    html_text = format_luna_card(seat_resp, reply_body, footer_meta, max_lines=None)
    staged_proposal = get_pending_proposal(chat_id)
    staged_markup = (
        dict(staged_proposal["reply_markup"])
        if isinstance(staged_proposal, Mapping)
        and isinstance(staged_proposal.get("reply_markup"), Mapping)
        else build_luna_card_keyboard(resolved_run_id)
    )

    return FastLaneResult(
        intent="chat",
        html_text=html_text,
        reply_markup=staged_markup,
        seat_response=seat_resp,
        llm_invoked=True,
        action="luna_chat",
        active_run_id=resolved_run_id,
    )
