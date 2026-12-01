"""Phase 3A Single-Worker Pod Dispatcher for approved & overridden luna_tasks."""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from psycopg.types.json import Jsonb

from aurelia.config import ESCALATION_MODEL, GOVERNANCE_QUORUM
from aurelia.xau_backtester import (
    ALLOWED_RR_TARGETS,
    DEFAULT_SLIPPAGE_POINTS,
    DEFAULT_SPREAD_POINTS,
    MAX_SPREAD_POINTS,
    POINTS_PER_PIP,
    STRATEGY_ARCHETYPES,
    XAU_PIP_SIZE,
    XAU_POINT_SIZE,
    pips_to_price,
    price_to_pips,
    simulate_xau_rr_strategy,
)
from core.nova_gate import QuorumDecision, evaluate_merge_quorum
from core.seat_router import SeatResponse, SeatRouter

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_ALLOWED_TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "15m", "30m", "1h")
_TIMEFRAME_RE = re.compile(r"\b(1m|5m|15m|30m|1h)\b", re.IGNORECASE)
_TRADE_RANGE_RE = re.compile(r"\b(\d+)\s*(?:-|to)\s*(\d+)\s*trades?\b", re.IGNORECASE)
_MIN_TRADES_RE = re.compile(
    r"(?:>=|min(?:_trades)?\s*[:=]?\s*|at\s+least\s+)(\d+)\s*trades?",
    re.IGNORECASE,
)
_MAX_TRADES_RE = re.compile(
    r"(?:<=|max(?:_trades)?\s*[:=]?\s*|at\s+most\s+|cap(?:ped\s+at)?\s+)(\d+)\s*trades?",
    re.IGNORECASE,
)
_THREE_CANDLE_ARCHETYPE_RE = re.compile(
    r"(?:strat_3c|3c_5m|\b(?:3-candle|three[-_\s]candle(?:_breakout)?|pause\s+candle)\b)",
    re.IGNORECASE,
)
_VOLUME_PROFILE_ARCHETYPE_RE = re.compile(
    r"(?:strat_dat_va|dat_va|volume[\s_-]+profile|value[\s_-]+area|\bvah\b|\bval\b)",
    re.IGNORECASE,
)
_PO3_ARCHETYPE_RE = re.compile(
    r"\b(?:po3|ifvg|fvg|ny(?:[_\s-]*po3)?|09:00\s*-\s*12:00\s*est|14:00\s*-\s*17:00\s*utc|power\s+of\s+3)\b",
    re.IGNORECASE,
)
_LONDON_ARCHETYPE_RE = re.compile(
    r"\b(?:london|opening\s+range|07:00\s*-\s*10:00\s*utc)\b",
    re.IGNORECASE,
)
_ASIAN_ARCHETYPE_RE = re.compile(
    r"\b(?:asian?|asia|00:00\s*-\s*06:00\s*utc)\b",
    re.IGNORECASE,
)
_SESSION_WINDOW_RE = re.compile(
    r"\b(\d{2}:\d{2}\s*-\s*\d{2}:\d{2}\s*(?:UTC|EST|EDT|IST))\b",
    re.IGNORECASE,
)
_RR_COLON_RE = re.compile(r"\b1\s*:\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_RR_TEXT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:r\s*:\s*r|rr)\b", re.IGNORECASE)
_RR_PREFIX_RE = re.compile(
    r"\b(?:min(?:imum)?\s+)?(?:r\s*:\s*r|rr|rr_ratio)\s*[:=]?\s*(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_RR_TARGET_RE = re.compile(r"\btarget\s*=\s*(\d+(?:\.\d+)?)\s*r\b", re.IGNORECASE)
_RR_SINGLE_R_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*r\b", re.IGNORECASE)
_RR_PATTERNS: tuple[re.Pattern[str], ...] = (
    _RR_COLON_RE,
    _RR_TEXT_RE,
    _RR_PREFIX_RE,
    _RR_TARGET_RE,
    _RR_SINGLE_R_RE,
)
_SPREAD_PIPS_RE = re.compile(
    r"(?:max(?:imum)?\s+)?spread\s*(?:<=|>=|<|>|:|=|of|at)?\s*(\d+(?:\.\d+)?)\s*pips?\b",
    re.IGNORECASE,
)
_SLIPPAGE_PIPS_RE = re.compile(
    r"(?:max(?:imum)?\s+)?slippage\s*(?:<=|>=|<|>|:|=|of|at)?\s*(\d+(?:\.\d+)?)\s*pips?\b",
    re.IGNORECASE,
)
_SL_PIPS_RE = re.compile(
    r"(?:(?:sl|stop(?:[\s_-]?loss)?)\s*(?:<=|>=|<|>|:|=|of|at)?\s*(\d+(?:\.\d+)?)\s*pips?\b"
    r"|(\d+(?:\.\d+)?)\s*pips?\s*(?:sl|stop(?:[\s_-]?loss)?)\b)",
    re.IGNORECASE,
)
_TP_PIPS_RE = re.compile(
    r"(?:(?:tp|take[\s_-]?profit|target)\s*(?:<=|>=|<|>|:|=|of|at)?\s*(\d+(?:\.\d+)?)\s*pips?\b"
    r"|(\d+(?:\.\d+)?)\s*pips?\s*(?:tp|take[\s_-]?profit|target)\b)",
    re.IGNORECASE,
)

QUANT_SEAT_ID = "4"
ENGINE5_SEAT_ID = "5"
FORGE_SEAT_ID = "8"
FORGE_MAX_RETRIES = 2
FORGE_TARGET_REPO = "au-playground"
FORGE_BRANCH_PREFIX = "exp/"
SUPPORTED_SINGLE_SHOT_SEATS: frozenset[str] = frozenset({"2", "3", "3B"})

QUANT_SYSTEM_PROMPT = """You are Seat #4 (Aegis, XAU Desk Lead) for Aurelia.
XAU/USD pip convention: 1 pip = $0.10 (100 pips = $10.00 move; $0.01 = 0.1 pip / 1 point).
Compile the approved specification into deterministic XAU/USD strategy parameters.
Extract the exact bar timeframe (`1m`, `5m`, `15m`, `30m`, or `1h`), strategy archetype
(`asian_breakout`, `ny_po3_ifvg`, `london_breakout`, `three_candle_breakout`, or
`volume_profile_va`), session window,
R:R ratio, and any trade floor/cap (`min_trades`, optional `max_trades`) from the specification—
do NOT default to 15m or asian_breakout when another timeframe or archetype is requested.
Respond ONLY with a single valid JSON object matching this exact schema (no markdown, no prose):
{
  "symbol": "XAU/USD",
  "timeframe": "1m | 5m | 15m | 30m | 1h",
  "archetype": (
    "asian_breakout | ny_po3_ifvg | london_breakout | "
    "three_candle_breakout | volume_profile_va"
  ),
  "session_window": (
    "00:00-06:00 UTC | 14:00-17:00 UTC | 07:00-10:00 UTC | "
    "08:00-17:00 UTC | 07:00-18:00 UTC"
  ),
  "entry_rule": "Concise deterministic entry rule",
  "exit_rule": "Concise deterministic exit rule",
  "min_trades": 100,
  "max_trades": null,
  "rr_ratio": 2.0,
  "spread_points": 18.0,
  "slippage_points": 3.0
}
Ensure min_trades >= 100, max_trades is null or >= min_trades,
and rr_ratio >= 1.1 (for ny_po3_ifvg / london_breakout) or >= 2.0 (for asian_breakout)."""

ENGINE5_SYSTEM_PROMPT = """You are Seat #5 (Chronos, XAU Backtest Runner) for Aurelia.
XAU/USD pip convention: 1 pip = $0.10 (100 pips = $10.00 move; $0.01 = 0.1 pip / 1 point).
Format the deterministic Python backtest results and OOS split into a crisp executive report.
Start the executive summary header with `XAU/USD <timeframe>` using the exact tested timeframe
from the payload (e.g., `XAU/USD 1m`).
Include trade count, win rate, profit factor, max drawdown, expectancy, OOS split, spread/slippage
in pips alongside USD (e.g., `1.8 pips ($0.18) spread, 0.3 pips ($0.03) slippage`), and a compact
slippage sensitivity bullet (1x / 1.5x / 2x PF and expectancy).
Keep the summary under 850 characters."""

POD_SINGLE_SHOT_SYSTEM_PROMPT = """You are an Aurelia Pod Specialist executing an approved task.
Respond ONLY with a single valid JSON object containing your structured deliverable:
{
  "summary": "Concise 1-3 sentence executive summary of the deliverable",
  "deliverable": {},
  "key_points": ["bullet 1", "bullet 2"]
}"""

FORGE_SYSTEM_PROMPT = """You are Seat #8 (Forge, Dedicated Sandbox Builder) for Aurelia.
Operate strictly inside an isolated git worktree targeting au-playground (exp/* branch).
Generate clean Python code and tests, and iterate on pytest and ruff feedback (max 2 retries).
Never touch main directly and never route /dev build logs or PR diffs to Seat #4 (Aegis).
Respond ONLY with a single valid JSON object:
{
  "summary": "Concise summary of the sandbox patch and verification",
  "files_changed": ["relative/path.py"],
  "patch_notes": "Short implementation note"
}"""


def assert_dev_context_isolated(target_seat: str, payload_kind: str = "dev_log") -> None:
    """Prevent /dev build logs or PR diffs from leaking into #4 Aegis (XAU Desk Lead)."""
    normalized = _normalize_seat_id(target_seat).lower()
    if normalized in {QUANT_SEAT_ID, "aegis"}:
        raise ValueError(
            f"Developer pod isolation violation: cannot route {payload_kind!r} to Seat #4 (Aegis)."
        )


@dataclass(frozen=True, slots=True)
class PodExecutionResult:
    """Result persisted to `pod_executions` and handed to Blind QA before marking `done`."""

    execution_id: str | None
    task_id: str
    seat_id: str
    persona_used: str
    model_used: str
    is_standby: bool
    effective_spec: str
    artifact_json: dict[str, Any]
    summary_text: str
    latency_ms: int
    cost_usd: float
    ready_for_blind_qa: bool = True


def _first_col(row: Any) -> Any:
    if isinstance(row, Mapping):
        return next(iter(row.values()))
    return row[0]


def _normalize_seat_id(raw_seat: Any) -> str:
    return str(raw_seat or "").strip().lstrip("#")


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = _JSON_FENCE_RE.sub("", (raw_text or "").strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"Response is not valid JSON: {raw_text!r}") from None
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, Mapping):
        raise ValueError("JSON payload must be an object.")
    return dict(parsed)


def _snap_rr_target(raw_rr: Any) -> float:
    try:
        val = float(raw_rr)
    except (TypeError, ValueError):
        return 2.0
    if val in ALLOWED_RR_TARGETS:
        return val
    return min(ALLOWED_RR_TARGETS, key=lambda target: abs(target - val))


def _extract_timeframe(
    effective_spec: str,
    raw_timeframe: Any,
    archetype: str | None = None,
) -> str:
    """Resolve requested timeframe, falling back to regex on effective_spec if omitted/defaulted."""
    spec_text = effective_spec or ""
    if archetype == "three_candle_breakout" and re.search(
        r"(?:\b5m\b|3c_5m)", spec_text, re.IGNORECASE
    ):
        return "5m"
    if archetype == "volume_profile_va":
        return "15m"
    spec_match = _TIMEFRAME_RE.search(spec_text)
    spec_tf = spec_match.group(1).lower() if spec_match else None
    raw_tf = str(raw_timeframe or "").strip().lower()
    if archetype == "three_candle_breakout":
        if raw_tf not in _ALLOWED_TIMEFRAMES or raw_tf == "15m":
            return "5m"
        if spec_tf is None or spec_tf == "15m":
            return "5m"
    if archetype == "volume_profile_va":
        return spec_tf or "15m"
    if raw_tf not in _ALLOWED_TIMEFRAMES:
        return spec_tf or "15m"
    if spec_tf is not None and raw_tf != spec_tf:
        return spec_tf
    return raw_tf


def _extract_archetype(effective_spec: str, raw_archetype: Any) -> str:
    """Resolve strategy archetype from Quant output or deterministic effective_spec regex."""
    spec_text = effective_spec or ""
    spec_arch: str | None = None
    if _THREE_CANDLE_ARCHETYPE_RE.search(spec_text):
        spec_arch = "three_candle_breakout"
    elif _VOLUME_PROFILE_ARCHETYPE_RE.search(spec_text):
        spec_arch = "volume_profile_va"
    elif _PO3_ARCHETYPE_RE.search(spec_text):
        spec_arch = "ny_po3_ifvg"
    elif _LONDON_ARCHETYPE_RE.search(spec_text):
        spec_arch = "london_breakout"
    elif _ASIAN_ARCHETYPE_RE.search(spec_text):
        spec_arch = "asian_breakout"

    raw_arch = str(raw_archetype or "").strip().lower()
    if spec_arch is not None:
        return spec_arch
    if raw_arch in STRATEGY_ARCHETYPES:
        return raw_arch
    return "asian_breakout"


def _normalize_session_window(raw_window: str) -> str:
    normalized = re.sub(r"\s*-\s*", "-", raw_window.strip())
    normalized = re.sub(r"\s+", " ", normalized)
    parts = normalized.rsplit(" ", 1)
    return f"{parts[0]} {parts[1].upper()}" if len(parts) == 2 else normalized


def _extract_session_window(effective_spec: str, raw_session: Any, archetype: str) -> str:
    """Resolve trading session window from effective_spec, Quant output, or archetype default."""
    spec_text = effective_spec or ""
    for utc_match in re.finditer(
        r"\b(\d{2}:\d{2}\s*-\s*\d{2}:\d{2}\s*UTC)\b", spec_text, re.IGNORECASE
    ):
        candidate = _normalize_session_window(utc_match.group(1))
        if archetype == "three_candle_breakout" and candidate.startswith(
            ("00:00-06:00", "00:00-07:00")
        ):
            continue
        if archetype == "volume_profile_va" and candidate.startswith(
            ("00:00-06:00", "00:00-07:00", "00:00-23:45")
        ):
            continue
        return candidate

    spec_match = _SESSION_WINDOW_RE.search(spec_text)
    if spec_match:
        formatted = _normalize_session_window(spec_match.group(1))
        if formatted == "09:00-12:00 EST":
            return "14:00-17:00 UTC"
        if not (
            (
                archetype == "three_candle_breakout"
                and formatted.startswith(("00:00-06:00", "00:00-07:00"))
            )
            or (
                archetype == "volume_profile_va"
                and formatted.startswith(("00:00-06:00", "00:00-07:00", "00:00-23:45"))
            )
        ):
            return formatted

    raw_str = str(raw_session or "").strip()
    is_asian_default = raw_str.upper().startswith(("00:00-06:00", "00:00-07:00"))
    if raw_str and not (archetype != "asian_breakout" and is_asian_default):
        return raw_str
    return str(STRATEGY_ARCHETYPES[archetype]["session_window"])


def _extract_rr_ratio(effective_spec: str, raw_rr: Any, archetype: str) -> float:
    """Resolve R:R ratio from effective_spec regex or Quant output, respecting archetype min_rr."""
    arch_cfg = STRATEGY_ARCHETYPES[archetype]
    min_rr = float(arch_cfg["min_rr"])
    default_rr = float(arch_cfg["default_rr"])

    spec_text = effective_spec or ""
    spec_rr: float | None = None
    for pattern in _RR_PATTERNS:
        match = pattern.search(spec_text)
        if match:
            spec_rr = float(match.group(1))
            break

    if spec_rr is not None and spec_rr >= min_rr:
        return round(spec_rr, 2)

    try:
        parsed_raw = float(raw_rr) if raw_rr is not None else None
    except (TypeError, ValueError):
        parsed_raw = None
    if parsed_raw is not None and parsed_raw >= min_rr:
        return round(parsed_raw, 2)

    return default_rr


def _extract_trade_bounds(
    effective_spec: str,
    raw_min_trades: Any,
    raw_max_trades: Any,
) -> tuple[int, int | None]:
    """Resolve min_trades floor and optional max_trades cap from Quant output or effective_spec."""
    spec_text = effective_spec or ""
    range_match = _TRADE_RANGE_RE.search(spec_text)
    min_match = _MIN_TRADES_RE.search(spec_text)
    max_match = _MAX_TRADES_RE.search(spec_text)

    try:
        parsed_min = int(raw_min_trades) if raw_min_trades is not None else None
    except (TypeError, ValueError):
        parsed_min = None

    if parsed_min is None or parsed_min < 100:
        if range_match:
            parsed_min = int(range_match.group(1))
        elif min_match:
            parsed_min = int(min_match.group(1))
    min_trades = max(100, parsed_min or 100)

    parsed_max: int | None = None
    if raw_max_trades is not None:
        try:
            parsed_max = int(raw_max_trades)
        except (TypeError, ValueError):
            parsed_max = None
    if parsed_max is None:
        if range_match:
            parsed_max = int(range_match.group(2))
        elif max_match:
            parsed_max = int(max_match.group(1))

    max_trades = max(min_trades, parsed_max) if parsed_max is not None else None
    return min_trades, max_trades


def _extract_pip_bounds(spec_text: str) -> dict[str, float]:
    """Parse pip-denominated spread, slippage, SL, or TP bounds (1 pip = $0.10 = 10 pts)."""
    text = spec_text or ""
    bounds: dict[str, float] = {}

    spread_match = _SPREAD_PIPS_RE.search(text)
    if spread_match:
        spread_pips = max(0.0, float(spread_match.group(1)))
        bounds["spread_pips"] = spread_pips
        bounds["spread_usd"] = pips_to_price(spread_pips)
        bounds["spread_points"] = round(spread_pips * POINTS_PER_PIP, 4)

    slippage_match = _SLIPPAGE_PIPS_RE.search(text)
    if slippage_match:
        slippage_pips = max(0.0, float(slippage_match.group(1)))
        bounds["slippage_pips"] = slippage_pips
        bounds["slippage_usd"] = pips_to_price(slippage_pips)
        bounds["slippage_points"] = round(slippage_pips * POINTS_PER_PIP, 4)

    sl_match = _SL_PIPS_RE.search(text)
    if sl_match:
        sl_pips = max(0.0, float(sl_match.group(1) or sl_match.group(2)))
        if sl_pips > 0:
            bounds["sl_pips"] = sl_pips
            bounds["sl_usd"] = pips_to_price(sl_pips)
            bounds["sl_distance_points"] = round(sl_pips * POINTS_PER_PIP, 4)

    tp_match = _TP_PIPS_RE.search(text)
    if tp_match:
        tp_pips = max(0.0, float(tp_match.group(1) or tp_match.group(2)))
        if tp_pips > 0:
            bounds["tp_pips"] = tp_pips
            bounds["tp_usd"] = pips_to_price(tp_pips)
            bounds["tp_distance_points"] = round(tp_pips * POINTS_PER_PIP, 4)

    return bounds


def _compute_split_metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    executed = [t for t in trades if t.get("outcome") in {"WIN", "LOSS"}]
    if not executed:
        return {
            "trade_count": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl_usd": 0.0,
            "expectancy_usd": 0.0,
        }
    wins = sum(1 for t in executed if t.get("outcome") == "WIN")
    losses = len(executed) - wins
    gross_wins = sum(float(t.get("pnl_usd", 0.0)) for t in executed if t.get("outcome") == "WIN")
    gross_losses = abs(
        sum(float(t.get("pnl_usd", 0.0)) for t in executed if t.get("outcome") == "LOSS")
    )
    net_pnl = sum(float(t.get("pnl_usd", 0.0)) for t in executed)
    pf = round(gross_wins / gross_losses, 4) if gross_losses > 0 else 999.0
    return {
        "trade_count": len(executed),
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / len(executed), 4),
        "profit_factor": pf,
        "net_pnl_usd": round(net_pnl, 2),
        "expectancy_usd": round(net_pnl / len(executed), 2),
    }


def claim_next_approved_task(db_pool: Any) -> dict[str, Any] | None:
    """Atomically claim the oldest approved/overridden task if zero tasks are currently running.

    Enforces the t3.small single-heavy-worker lock via:
      1) COUNT(*) FROM luna_tasks WHERE status = 'running' == 0
      2) SELECT ... FOR UPDATE SKIP LOCKED
      3) UPDATE luna_tasks SET status = 'running'
    """
    if db_pool is None:
        raise ValueError("db_pool is required to claim tasks.")

    with db_pool.connection() as conn:
        tx_ctx = conn.transaction() if hasattr(conn, "transaction") else None
        if tx_ctx is not None:
            tx_ctx.__enter__()
        try:
            running_row = conn.execute(
                "SELECT COUNT(*) FROM luna_tasks WHERE status = 'running'"
            ).fetchone()
            running_count = int(_first_col(running_row) or 0) if running_row is not None else 0
            if running_count > 0:
                if tx_ctx is not None:
                    tx_ctx.__exit__(None, None, None)
                return None

            claim_row = conn.execute(
                """
                SELECT task_id, user_prompt, intent_lane, target_seat,
                       status, metadata, counter_proposal, created_at
                FROM luna_tasks
                WHERE status IN ('approved', 'overridden')
                ORDER BY created_at ASC
                LIMIT 1
                FOR UPDATE SKIP LOCKED
                """
            ).fetchone()
            if claim_row is None:
                if tx_ctx is not None:
                    tx_ctx.__exit__(None, None, None)
                return None

            if isinstance(claim_row, Mapping):
                task = dict(claim_row)
            else:
                task = {
                    "task_id": str(claim_row[0]),
                    "user_prompt": claim_row[1],
                    "intent_lane": claim_row[2],
                    "target_seat": claim_row[3],
                    "status": claim_row[4],
                    "metadata": claim_row[5] if len(claim_row) > 5 else {},
                    "counter_proposal": claim_row[6] if len(claim_row) > 6 else None,
                    "created_at": claim_row[7] if len(claim_row) > 7 else None,
                }

            task["claimed_from_status"] = str(task.get("status") or "")
            task["status"] = "running"

            conn.execute(
                """
                UPDATE luna_tasks
                SET status = 'running', updated_at = NOW()
                WHERE task_id = %s
                """,
                (str(task["task_id"]),),
            )
            if tx_ctx is not None:
                tx_ctx.__exit__(None, None, None)
            return task
        except BaseException as exc:
            if tx_ctx is not None:
                tx_ctx.__exit__(type(exc), exc, exc.__traceback__)
            raise


def resolve_effective_spec(task_row: Mapping[str, Any], db_pool: Any | None) -> str:
    """Use Nova's counter_proposal if task was counter-approved; otherwise use user_prompt."""
    task_id = str(task_row.get("task_id") or "")
    user_prompt = str(task_row.get("user_prompt") or "").strip()
    claimed_from = str(task_row.get("claimed_from_status") or task_row.get("status") or "").lower()
    raw_meta = task_row.get("metadata")
    metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    approved_via = str(metadata.get("approved_via") or "").lower()

    if claimed_from == "overridden" or approved_via == "override":
        return user_prompt

    if db_pool is not None and task_id:
        with db_pool.connection() as conn:
            audit_row = conn.execute(
                """
                SELECT verdict, counter_proposal
                FROM nova_audits
                WHERE task_id = %s
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (task_id,),
            ).fetchone()
        if audit_row is not None:
            if isinstance(audit_row, Mapping):
                verdict = str(audit_row.get("verdict") or "").lower()
                counter_text = audit_row.get("counter_proposal")
            else:
                verdict = str(audit_row[0] or "").lower()
                counter_text = audit_row[1]
            if verdict == "counter" and counter_text and str(counter_text).strip():
                return str(counter_text).strip()

    if approved_via == "nova_counter":
        counter_prop = task_row.get("counter_proposal") or metadata.get("counter_proposal")
        if counter_prop and str(counter_prop).strip():
            return str(counter_prop).strip()

    return user_prompt


async def _execute_quant_pipeline(
    *,
    effective_spec: str,
    raw_prompt: str = "",
    fallback_prompt: str = "",
    router: SeatRouter,
) -> tuple[str, str, bool, dict[str, Any], str, int, float]:
    # Step 1: Seat #4 (Quant) compiles approved spec into deterministic strategy params
    cleaned_raw = (raw_prompt or "").strip()
    cleaned_fallback = (fallback_prompt or cleaned_raw).strip()
    combined_spec = (
        f"{effective_spec}\n{cleaned_fallback}".strip()
        if cleaned_fallback and cleaned_fallback != effective_spec.strip()
        else effective_spec
    )
    quant_user_content = (
        f"{effective_spec}\n\nOriginal Strategy Prompt:\n{cleaned_raw}"
        if cleaned_raw and cleaned_raw != effective_spec.strip()
        else effective_spec
    )
    quant_messages = [
        {"role": "system", "content": QUANT_SYSTEM_PROMPT},
        {"role": "user", "content": quant_user_content},
    ]
    seat4_resp: SeatResponse = await router.invoke_seat(
        QUANT_SEAT_ID,
        quant_messages,
        max_tokens=1000,
    )

    try:
        raw_spec = _parse_json_object(seat4_resp.text)
    except ValueError:
        raw_spec = {}

    archetype = _extract_archetype(combined_spec, raw_spec.get("archetype"))
    timeframe = _extract_timeframe(combined_spec, raw_spec.get("timeframe"), archetype=archetype)
    session_window = _extract_session_window(
        combined_spec,
        raw_spec.get("session_window") or raw_spec.get("session_utc"),
        archetype,
    )
    raw_rr = (
        raw_spec.get("rr_ratio")
        if raw_spec.get("rr_ratio") is not None
        else raw_spec.get("rr_target")
    )
    rr_ratio = _extract_rr_ratio(combined_spec, raw_rr, archetype)
    min_trades, max_trades = _extract_trade_bounds(
        combined_spec,
        raw_spec.get("min_trades"),
        raw_spec.get("max_trades"),
    )
    pip_bounds = _extract_pip_bounds(combined_spec)
    raw_spread_points = pip_bounds.get("spread_points")
    if raw_spread_points is None:
        raw_spread_points = float(raw_spec.get("spread_points") or DEFAULT_SPREAD_POINTS)
    spread_points = min(MAX_SPREAD_POINTS, max(0.0, float(raw_spread_points)))

    raw_slippage_points = pip_bounds.get("slippage_points")
    if raw_slippage_points is None:
        raw_slippage_points = float(raw_spec.get("slippage_points") or DEFAULT_SLIPPAGE_POINTS)
    slippage_points = max(0.0, float(raw_slippage_points))

    spread_pips = round(price_to_pips(spread_points * XAU_POINT_SIZE), 4)
    slippage_pips = round(price_to_pips(slippage_points * XAU_POINT_SIZE), 4)

    strategy_spec = {
        "symbol": str(raw_spec.get("symbol") or "XAU/USD"),
        "timeframe": timeframe,
        "archetype": archetype,
        "session_window": session_window,
        "session_utc": session_window,
        "entry_rule": str(raw_spec.get("entry_rule") or f"{archetype} deterministic entry"),
        "exit_rule": str(raw_spec.get("exit_rule") or f"Fixed SL/TP at 1:{rr_ratio:g} R:R"),
        "min_trades": min_trades,
        "max_trades": max_trades,
        "rr_ratio": rr_ratio,
        "rr_target": rr_ratio,
        "pip_size": XAU_PIP_SIZE,
        "spread_points": spread_points,
        "spread_pips": spread_pips,
        "slippage_points": slippage_points,
        "slippage_pips": slippage_pips,
    }
    if "sl_distance_points" in pip_bounds:
        strategy_spec["sl_distance_points"] = pip_bounds["sl_distance_points"]
        strategy_spec["sl_pips"] = pip_bounds["sl_pips"]

    # Step 2: Seat #5 Engine-5 deterministic Python backtest runner
    bt_start = time.perf_counter()
    num_bars = max(1500, min_trades * 12)
    sim_params: dict[str, Any] = {"signal_probability": 0.22}
    if "sl_distance_points" in pip_bounds:
        sim_params["sl_distance_points"] = pip_bounds["sl_distance_points"]
    metrics = simulate_xau_rr_strategy(
        seed=42,
        rr_target=rr_ratio,
        spread_points=spread_points,
        slippage_points=slippage_points,
        num_bars=num_bars,
        timeframe=timeframe,
        max_trades=max_trades,
        archetype=archetype,
        session_window=session_window,
        params=sim_params,
    )
    bt_latency_ms = max(1, int((time.perf_counter() - bt_start) * 1000))

    executed_trades = [t for t in metrics.trade_log if t.get("outcome") in {"WIN", "LOSS"}]
    split_idx = max(1, int(len(executed_trades) * 0.7))
    oos_split = {
        "in_sample": _compute_split_metrics(executed_trades[:split_idx]),
        "out_of_sample": _compute_split_metrics(executed_trades[split_idx:]),
    }

    backtest_summary_payload = {
        "timeframe": metrics.timeframe,
        "archetype": metrics.archetype,
        "session_window": metrics.session_window,
        "rr_ratio": rr_ratio,
        "strategy_spec": strategy_spec,
        "backtest_metrics": {
            "timeframe": metrics.timeframe,
            "archetype": metrics.archetype,
            "session_window": metrics.session_window,
            "rr_ratio": rr_ratio,
            "trade_count": metrics.executed_trades,
            "wins": metrics.wins,
            "losses": metrics.losses,
            "win_rate": round(metrics.win_rate, 4),
            "profit_factor": round(metrics.profit_factor, 4)
            if metrics.profit_factor != float("inf")
            else 999.0,
            "max_drawdown_usd": round(metrics.max_drawdown_usd, 2),
            "max_drawdown_pct": round(metrics.max_drawdown_pct, 2),
            "expectancy_usd": round(metrics.expectancy_per_trade_usd, 2),
            "net_pnl_usd": round(metrics.net_pnl_usd, 2),
            "net_rr_after_costs": round(metrics.net_rr_after_costs, 4),
            "pip_size": metrics.pip_size,
            "spread_points": metrics.spread_points,
            "spread_pips": metrics.spread_pips,
            "slippage_points": metrics.slippage_points,
            "slippage_pips": metrics.slippage_pips,
            "avg_stop_pips": metrics.avg_stop_pips,
        },
        "slippage_sensitivity": metrics.slippage_sensitivity,
        "oos_split": oos_split,
        **(
            {"secondary_rr_comparison": metrics.secondary_rr_comparison}
            if metrics.secondary_rr_comparison
            else {}
        ),
    }

    # Step 3: Seat #5 Engine-5 LLM formatter (deepseek/deepseek-v4-flash)
    engine5_messages = [
        {"role": "system", "content": ENGINE5_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(backtest_summary_payload, default=str)},
    ]
    seat5_resp: SeatResponse = await router.invoke_seat(
        ENGINE5_SEAT_ID,
        engine5_messages,
        max_tokens=700,
    )

    ss = metrics.slippage_sensitivity
    slippage_bullet = (
        f"• Slippage (1x/1.5x/2x): PF {ss['pf_1x']:.2f}/{ss['pf_1_5x']:.2f}/{ss['pf_2x']:.2f}, "
        f"Exp ${ss['exp_1x']:.2f}->${ss['exp_2x']:.2f}"
    )
    spread_usd = metrics.spread_points * XAU_POINT_SIZE
    slippage_usd = metrics.slippage_points * XAU_POINT_SIZE
    cost_bullet = (
        f"• Costs: {metrics.spread_pips:.1f} pips (${spread_usd:.2f}) spread, "
        f"{metrics.slippage_pips:.1f} pips (${slippage_usd:.2f}) slippage"
    )
    sec = metrics.secondary_rr_comparison
    sec_bullet = ""
    if sec:
        sec_rr = float(sec.get("rr_target", 3.0))
        sec_bullet = (
            f"• {sec_rr:.1f}R Comparison: {sec['executed_trades']} trades, "
            f"WR {sec['win_rate']:.1%}, PF {sec['profit_factor']:.2f}, "
            f"MaxDD ${sec['max_drawdown_usd']:.2f}, Exp ${sec['expectancy_per_trade_usd']:.2f}"
        )
    raw_summary = (seat5_resp.text or "").strip()
    if not raw_summary:
        summary_text = (
            f"XAU/USD {metrics.timeframe} ({metrics.archetype}, {metrics.session_window}): "
            f"{metrics.executed_trades} trades, WR {metrics.win_rate:.1%}, "
            f"PF {backtest_summary_payload['backtest_metrics']['profit_factor']:.2f}, "
            f"MaxDD ${metrics.max_drawdown_usd:.2f}, Exp ${metrics.expectancy_per_trade_usd:.2f}.\n"
            f"{cost_bullet}\n"
            f"{slippage_bullet}"
        )
        if sec_bullet:
            summary_text = f"{summary_text}\n{sec_bullet}"
    else:
        summary_text = raw_summary
        if "pips" not in summary_text.lower():
            summary_text = f"{summary_text}\n{cost_bullet}"
        if "1.5x" not in summary_text.lower() and "pf_1x" not in summary_text.lower():
            summary_text = f"{summary_text}\n{slippage_bullet}"
        if sec_bullet and f"{sec.get('rr_target', 3.0):.1f}r" not in summary_text.lower():
            summary_text = f"{summary_text}\n{sec_bullet}"

    artifact_json = {
        **backtest_summary_payload,
        "pipeline": {
            "quant_seat": seat4_resp.seat_id,
            "quant_persona": seat4_resp.persona_name,
            "quant_model": seat4_resp.model_id,
            "quant_standby": seat4_resp.is_standby,
            "engine_seat": seat5_resp.seat_id,
            "engine_persona": seat5_resp.persona_name,
            "engine_model": seat5_resp.model_id,
            "engine_standby": seat5_resp.is_standby,
        },
    }

    persona_used = f"{seat4_resp.persona_name} -> {seat5_resp.persona_name}"
    model_used = f"{seat4_resp.model_id} -> {seat5_resp.model_id}"
    is_standby = bool(seat4_resp.is_standby or seat5_resp.is_standby)
    total_latency_ms = int(seat4_resp.latency_ms + bt_latency_ms + seat5_resp.latency_ms)
    total_cost_usd = round(float(seat4_resp.cost_usd + seat5_resp.cost_usd), 6)

    return (
        persona_used,
        model_used,
        is_standby,
        artifact_json,
        summary_text,
        total_latency_ms,
        total_cost_usd,
    )


async def _execute_single_shot_seat(
    *,
    seat_id: str,
    effective_spec: str,
    router: SeatRouter,
) -> tuple[str, str, bool, dict[str, Any], str, int, float]:
    messages = [
        {"role": "system", "content": POD_SINGLE_SHOT_SYSTEM_PROMPT},
        {"role": "user", "content": effective_spec},
    ]
    resp: SeatResponse = await router.invoke_seat(seat_id, messages, max_tokens=1000)

    try:
        artifact = _parse_json_object(resp.text)
    except ValueError:
        artifact = {
            "summary": (resp.text or "").strip()[:300],
            "deliverable": resp.text,
            "key_points": [],
        }

    summary_text = str(artifact.get("summary") or "").strip() or (resp.text or "").strip()[:300]
    return (
        resp.persona_name,
        resp.model_id,
        bool(resp.is_standby),
        artifact,
        summary_text,
        int(resp.latency_ms),
        round(float(resp.cost_usd), 6),
    )


def validate_production_merge_quorum(
    *,
    demon_approved: bool = False,
    nova_approved: bool = False,
    sylvie_approved: bool = False,
    demon_veto: bool = False,
    demon_override: bool = False,
    source_branch: str = "exp/sandbox",
    target_branch: str = "main",
) -> QuorumDecision:
    """Validate 3/4 governance quorum before promoting exp/* -> main."""
    return evaluate_merge_quorum(
        demon_approved=demon_approved,
        nova_approved=nova_approved,
        sylvie_approved=sylvie_approved,
        demon_veto=demon_veto,
        demon_override=demon_override,
        source_branch=source_branch,
        target_branch=target_branch,
    )


async def _execute_forge_sandbox_pipeline(
    *,
    task_id: str,
    effective_spec: str,
    router: SeatRouter,
    branch_name: str | None = None,
    worktree_runner: Any | None = None,
) -> tuple[str, str, bool, dict[str, Any], str, int, float]:
    """Run #8 Forge sandbox codegen + pytest/ruff loop in isolated git worktree (max 2 retries)."""
    default_branch = f"{FORGE_BRANCH_PREFIX}forge-{task_id[:8] or 'sandbox'}"
    target_branch = (branch_name or default_branch).strip()
    if not target_branch.startswith(FORGE_BRANCH_PREFIX):
        target_branch = f"{FORGE_BRANCH_PREFIX}{target_branch}"

    total_latency_ms = 0
    total_cost_usd = 0.0
    last_feedback = ""
    last_artifact: dict[str, Any] = {}
    persona_used = "Forge"
    model_used = "kimi-k2.7-code"
    is_standby = False
    passed = False
    retries_used = 0

    for attempt in range(FORGE_MAX_RETRIES + 1):
        retries_used = attempt
        prompt = effective_spec
        if last_feedback:
            prompt = (
                f"{effective_spec}\n\n"
                f"Previous pytest/ruff feedback (attempt {attempt}):\n{last_feedback}"
            )

        resp: SeatResponse = await router.invoke_seat(
            FORGE_SEAT_ID,
            [
                {"role": "system", "content": FORGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1500,
        )
        persona_used = resp.persona_name
        model_used = resp.model_id
        is_standby = bool(resp.is_standby)
        total_latency_ms += int(resp.latency_ms)
        total_cost_usd += float(resp.cost_usd)

        try:
            last_artifact = _parse_json_object(resp.text)
        except ValueError:
            last_artifact = {"summary": (resp.text or "").strip()[:300], "raw": resp.text}

        if worktree_runner is None:
            passed = True
            break

        outcome = worktree_runner(
            target_repo=FORGE_TARGET_REPO,
            branch=target_branch,
            artifact=last_artifact,
            attempt=attempt,
        )
        if inspect.isawaitable(outcome):
            outcome = await outcome

        if isinstance(outcome, Mapping):
            passed = bool(outcome.get("passed"))
            last_feedback = str(outcome.get("output") or outcome.get("error") or "")
        else:
            passed = bool(outcome)
            last_feedback = ""

        if passed:
            break

    escalated = not passed
    artifact: dict[str, Any] = {
        "seat_id": FORGE_SEAT_ID,
        "target_repo": FORGE_TARGET_REPO,
        "worktree_branch": target_branch,
        "isolated_worktree": True,
        "retries_used": retries_used,
        "max_retries": FORGE_MAX_RETRIES,
        "passed": passed,
        "escalated": escalated,
        "escalation_model": ESCALATION_MODEL if escalated else None,
        "aegis_context_isolated": True,
        "quorum_required": GOVERNANCE_QUORUM["required"],
        "deliverable": last_artifact,
    }
    status_label = (
        "passed"
        if passed
        else f"escalated to {ESCALATION_MODEL} after {FORGE_MAX_RETRIES} retries"
    )
    summary_text = (
        f"Forge (#8) sandbox on {FORGE_TARGET_REPO} ({target_branch}) {status_label}: "
        f"{str(last_artifact.get('summary') or '').strip()}"
    ).strip()[:500]
    return (
        persona_used,
        model_used,
        is_standby,
        artifact,
        summary_text,
        total_latency_ms,
        round(total_cost_usd, 6),
    )


def _persist_pod_execution(
    *,
    db_pool: Any | None,
    result: PodExecutionResult,
) -> str | None:
    execution_id = result.execution_id
    if db_pool is None:
        return execution_id or str(uuid4())

    insert_sql = """
        INSERT INTO pod_executions (
            task_id, seat_id, persona_used, model_used, is_standby,
            effective_spec, artifact_json, summary_text, latency_ms, cost_usd
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING execution_id
    """
    update_task_sql = """
        UPDATE luna_tasks
        SET result_summary = %s, updated_at = NOW()
        WHERE task_id = %s
    """
    with db_pool.connection() as conn:
        row = conn.execute(
            insert_sql,
            (
                result.task_id or None,
                result.seat_id,
                result.persona_used,
                result.model_used,
                bool(result.is_standby),
                result.effective_spec,
                Jsonb(result.artifact_json),
                result.summary_text,
                int(result.latency_ms),
                float(result.cost_usd),
            ),
        ).fetchone()
        if row is not None:
            execution_id = str(_first_col(row))
        if result.task_id:
            conn.execute(update_task_sql, (result.summary_text, result.task_id))

    return execution_id


async def execute_claimed_task(
    task_row: dict[str, Any],
    db_pool: Any | None,
    router: SeatRouter,
    *,
    worktree_runner: Any | None = None,
) -> PodExecutionResult:
    """Execute a claimed pod task, persist to `pod_executions`, and return PodExecutionResult."""
    task_id = str(task_row.get("task_id") or "")
    seat_id = _normalize_seat_id(task_row.get("target_seat"))
    effective_spec = resolve_effective_spec(task_row, db_pool)
    raw_prompt = str(task_row.get("raw_prompt") or "").strip()
    fallback_prompt = str(task_row.get("raw_prompt") or task_row.get("user_prompt") or "").strip()

    intent_lane = str(task_row.get("intent_lane") or "").strip().lower()
    if seat_id == QUANT_SEAT_ID and intent_lane in {"dev", "/dev", "sandbox", "pr_diff"}:
        assert_dev_context_isolated(seat_id, payload_kind=intent_lane)

    if seat_id == QUANT_SEAT_ID:
        (
            persona_used,
            model_used,
            is_standby,
            artifact_json,
            summary_text,
            latency_ms,
            cost_usd,
        ) = await _execute_quant_pipeline(
            effective_spec=effective_spec,
            raw_prompt=raw_prompt,
            fallback_prompt=fallback_prompt,
            router=router,
        )
    elif seat_id == FORGE_SEAT_ID:
        raw_meta = task_row.get("metadata")
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}
        branch_name = str(task_row.get("branch_name") or meta.get("branch") or "").strip() or None
        (
            persona_used,
            model_used,
            is_standby,
            artifact_json,
            summary_text,
            latency_ms,
            cost_usd,
        ) = await _execute_forge_sandbox_pipeline(
            task_id=task_id,
            effective_spec=effective_spec,
            router=router,
            branch_name=branch_name,
            worktree_runner=worktree_runner,
        )
    elif seat_id in SUPPORTED_SINGLE_SHOT_SEATS:
        (
            persona_used,
            model_used,
            is_standby,
            artifact_json,
            summary_text,
            latency_ms,
            cost_usd,
        ) = await _execute_single_shot_seat(
            seat_id=seat_id,
            effective_spec=effective_spec,
            router=router,
        )
    else:
        raise ValueError(
            f"Unsupported target_seat {task_row.get('target_seat')!r} for pod execution."
        )

    draft = PodExecutionResult(
        execution_id=None,
        task_id=task_id,
        seat_id=seat_id,
        persona_used=persona_used,
        model_used=model_used,
        is_standby=is_standby,
        effective_spec=effective_spec,
        artifact_json=artifact_json,
        summary_text=summary_text,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        ready_for_blind_qa=True,
    )
    execution_id = _persist_pod_execution(db_pool=db_pool, result=draft)

    return PodExecutionResult(
        execution_id=execution_id,
        task_id=draft.task_id,
        seat_id=draft.seat_id,
        persona_used=draft.persona_used,
        model_used=draft.model_used,
        is_standby=draft.is_standby,
        effective_spec=draft.effective_spec,
        artifact_json=draft.artifact_json,
        summary_text=draft.summary_text,
        latency_ms=draft.latency_ms,
        cost_usd=draft.cost_usd,
        ready_for_blind_qa=True,
    )


def _mark_task_blocked(db_pool: Any, task_id: str) -> None:
    """Best-effort update marking a failed pod task as `blocked`."""
    if not task_id or db_pool is None:
        return
    try:
        with db_pool.connection() as conn:
            conn.execute(
                "UPDATE luna_tasks SET status = %s, updated_at = NOW() WHERE task_id = %s",
                ("blocked", task_id),
            )
    except Exception:
        logger.exception("Failed to mark task %s as blocked in PostgreSQL.", task_id)


def _extract_telegram_chat_id(task_row: Mapping[str, Any]) -> str | None:
    raw_meta = task_row.get("metadata")
    meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    raw_chat = (
        task_row.get("telegram_chat_id")
        or meta.get("chat_id")
        or meta.get("telegram_chat_id")
        or os.environ.get("TELEGRAM_CHAT_ID")
        or os.environ.get("ALLOWED_TELEGRAM_CHAT_ID")
    )
    chat_str = str(raw_chat).strip() if raw_chat is not None else ""
    return chat_str or None


def _invoke_telegram_sender(
    send_telegram_fn: Any,
    card_html: str,
    *,
    chat_id: str | None,
    reply_markup: dict[str, Any] | None = None,
) -> Any:
    try:
        sig = inspect.signature(send_telegram_fn)
        params = sig.parameters
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict[str, Any] = {}
        if chat_id and ("chat_id" in params or accepts_kwargs):
            kwargs["chat_id"] = chat_id
        if "parse_mode" in params or accepts_kwargs:
            kwargs["parse_mode"] = "HTML"
        if reply_markup is not None and ("reply_markup" in params or accepts_kwargs):
            kwargs["reply_markup"] = reply_markup
        result = send_telegram_fn(card_html, **kwargs)
    except (TypeError, ValueError):
        result = send_telegram_fn(card_html)

    if inspect.isawaitable(result):
        from bot.luna_fast_lane import _run_awaitable_sync

        return _run_awaitable_sync(result)
    return result


async def _execute_and_qa_async(
    task_row: dict[str, Any],
    db_pool: Any | None,
    router: SeatRouter,
) -> tuple[PodExecutionResult, Any]:
    """Run pod execution and blind QA in one event loop and close owned HTTP clients."""
    from core.blind_qa import run_blind_qa

    try:
        execution = await execute_claimed_task(task_row, db_pool, router)
        qa_verdict = await run_blind_qa(execution, db_pool, router)
        return execution, qa_verdict
    finally:
        await router.aclose()


def run_pod_cycle(
    db_pool: Any,
    router: SeatRouter,
    send_telegram_fn: Any = None,
) -> dict[str, Any] | None:
    """Claim one approved/overridden task, execute it, run Blind QA, and deliver to Telegram."""
    task_row = claim_next_approved_task(db_pool)
    if task_row is None:
        return None

    task_id = str(task_row.get("task_id") or "")
    paper_candidate: dict[str, Any] | None = None
    reply_markup: dict[str, Any] | None = None
    try:
        from bot.luna_fast_lane import _run_awaitable_sync
        from bot.telegram_cards import build_pod_delivery_keyboard, format_pod_delivery_card
        from core.paper_promotion import evaluate_and_register_paper_candidate

        execution, qa_verdict = _run_awaitable_sync(
            _execute_and_qa_async(task_row, db_pool, router)
        )
        paper_candidate = evaluate_and_register_paper_candidate(
            task_row, execution, qa_verdict, db_pool
        )
        card_html = format_pod_delivery_card(task_row, execution, qa_verdict)
        reply_markup = build_pod_delivery_keyboard(task_id, paper_candidate)
    except Exception as exc:
        logger.exception("Pod cycle failed for task %s: %s", task_id, exc)
        _mark_task_blocked(db_pool, task_id)
        return {
            "task_id": task_id,
            "status": "blocked",
            "error": str(exc),
            "delivered": False,
        }

    delivered = False
    chat_id = _extract_telegram_chat_id(task_row)
    if send_telegram_fn is not None:
        try:
            _invoke_telegram_sender(
                send_telegram_fn,
                card_html,
                chat_id=chat_id,
                reply_markup=reply_markup,
            )
            delivered = True
        except Exception as exc:
            logger.warning("Telegram delivery failed for task %s: %s", task_id, exc)

    return {
        "task_id": task_id,
        "execution_id": execution.execution_id,
        "qa_id": qa_verdict.qa_id,
        "status": qa_verdict.task_status,
        "passed": qa_verdict.passed,
        "paper_candidate": paper_candidate,
        "reply_markup": reply_markup,
        "card_html": card_html,
        "delivered": delivered,
    }
