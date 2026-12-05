"""Phase 3A Single-Worker Pod Dispatcher for approved & overridden luna_tasks."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from psycopg.types.json import Jsonb

from aurelia.config import (
    AURELIA_SEAT_ROSTER,
    ESCALATION_MODEL,
    GOVERNANCE_QUORUM,
    normalize_roster_seat_key,
)
from aurelia.xau_backtester import (
    ALLOWED_RR_TARGETS,
    DEFAULT_SLIPPAGE_POINTS,
    DEFAULT_SPREAD_POINTS,
    MAX_SPREAD_POINTS,
    POINTS_PER_PIP,
    STRATEGY_ARCHETYPES,
    XAU_PIP_SIZE,
    XAU_POINT_SIZE,
    is_archetype_implemented,
    pips_to_price,
    price_to_pips,
    simulate_xau_rr_strategy,
)
from core.nova_gate import QuorumDecision, evaluate_merge_quorum
from core.seat_memory import (
    DEPARTMENT_HEADS,
    normalize_department,
    record_seat_memory,
    resolve_seat_department,
)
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
ALPHA_SEAT_ID = "2"
FORGE_SEAT_ID = "8"
FORGE_MAX_RETRIES = 2
FORGE_MAX_TOOL_ITERATIONS = 36
FORGE_FINAL_ITERATIONS_WARNING = 4
DEFAULT_XAU_REPO = "au-playground"
WORKTREES_DIR_NAME = "worktrees"
FORGE_TARGET_REPO = DEFAULT_XAU_REPO
FORGE_BRANCH_PREFIX = "exp/"
ALPHA_MAX_ACTIVE_CANDIDATES = 3
ALPHA_COOLDOWN_MINUTES = 30
ALPHA_DAILY_CAP = 6
SUPPORTED_SINGLE_SHOT_SEATS: frozenset[str] = frozenset({"1", "2", "3", "3B", "6", "7"})

DEPARTMENT_ALLOWED_SEATS: dict[str, frozenset[str]] = {
    "xau": frozenset({"2", "4", "5", "8"}),
    "engineering": frozenset({"1", "3", "3B", "8", "pool_fast", "pool_deep"}),
    "assurance": frozenset({"6", "6B", "7", "+1"}),
}

DEPARTMENT_DAILY_CAPS_USD: dict[str, float] = {
    "xau": 2.00,
    "engineering": 1.50,
    "assurance": 0.50,
}

_SYNTHETIC_RNG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bnp\.random\b"),
    re.compile(r"\bnumpy\.random\b"),
    re.compile(r"\brandom\.seed\b"),
    re.compile(r"\bRandom\s*\("),
)

_CANDIDATE_AUDIT_SYSTEM_PROMPT = """You are auditing Aurelia #6C Paper-Sim candidates.
The user prompt contains the COMPLETE, authoritative read-only snapshot from Postgres
(paper_candidates, pod_executions/backtests, blind_qa/audit_hash, red_team_critique,
closed shadow trade stats, open positions, and xau_backtester.is_archetype_implemented).
Do NOT return COUNTER requesting missing artifacts.
Issue a definitive verdict (APPROVE, RETIRE, or PAUSE per candidate) grounded in the snapshot.
Respond ONLY with a single valid JSON object:
{
  "summary": "Concise 1-3 sentence executive audit summary with exact candidate IDs & verdicts",
  "verdicts": [{"candidate_id": "...", "verdict": "APPROVE | RETIRE | PAUSE", "reason": "..."}],
  "key_points": ["bullet 1", "bullet 2"]
}"""

ALPHA_SYSTEM_PROMPT = """You are Seat #2 (Alpha, XAU Strategy Architect) for Aurelia.
Propose ONE novel, testable XAU/USD trading strategy specification as strict JSON.
Mandatory Guardrails:
- Symbol: XAU/USD | 1 pip = $0.10 (100 pips = $10.00)
- Hard daily flat cutoff: 20:45 UTC (session_end_utc MUST be <= 20:45)
- Minimum sample size: >= 100 trades over 24-month Dukascopy 5m/15m data
- NEVER propose `ny_po3_ifvg` (permanently DROPPED) or repeat any DROPPED/RETIRED spec.

Respond ONLY with a single valid JSON object (no markdown, no prose):
{
  "archetype": "snake_case_archetype_name",
  "timeframe": "1m | 5m | 15m | 30m | 1h",
  "session_start_utc": "HH:MM",
  "session_end_utc": "HH:MM",
  "rr_ratio": 2.0,
  "min_trades": 100,
  "entry_rule": "Deterministic entry trigger",
  "exit_rule": "Deterministic SL/TP and 20:45 UTC flat cutoff",
  "rationale": "Concise structural edge hypothesis"
}"""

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
Operate strictly inside an isolated git worktree (`../au-playground` for XAU,
`../worktrees/<repo_target>` for engineering) on an `exp/*` branch.
You have working repository and shell tools scoped to that worktree:
`list_files`, `read_file`, `write_file`, `edit_file`, and `run_command`.
Use `list_files` and `read_file` first to inspect existing code and test conventions,
then apply your changes with `write_file` / `edit_file` (or return `"files"` / `"edits"` in
JSON) and verify with `run_command` (`ruff check .` and targeted `pytest -q
tests/test_xau_backtester.py <changed_tests>`) before finishing; do NOT fail or block on
unrelated repo-wide DB or integration suites.
STRICT SPEC-DRIVEN RULES:
- Implement entry windows, flat cutoff times, timeframes, and R:R rules strictly from
  the task's `spec_json` and approved Nova counter-constraints (parse `session_window`
  dynamically via `_parse_session_window_minutes` and honor the exact `flat_cutoff`).
- NEVER copy hardcoded session hours (e.g. `00:00-06:00`, `07:00-10:00`, `07:00-17:00`,
  `07:00-18:00`, `08:00-17:00`, `14:00-17:00`) or hardcoded exit cutoffs (e.g. `20:45` /
  `FLAT_CUTOFF_2045`) from other existing strategies in `src/aurelia/xau_backtester.py`.
For any XAU/USD backtest or strategy code, you MUST load real 24-month Dukascopy
Parquet bars via `load_xau_bars` (`data/xauusd_5m.parquet` / `data/xauusd_15m.parquet`).
NEVER generate synthetic bars or call synthetic RNG (`np.random`, `random.seed`,
`Random(`) in `src/`.
Never touch main directly and never route /dev build logs or PR diffs to Seat #4 (Aegis).
Respond ONLY with a single valid JSON object:
{
  "summary": "Concise summary of the sandbox patch and verification",
  "files_changed": ["relative/path.py"],
  "files": {},
  "patch_notes": "Short implementation note"
}"""

FORGE_SANDBOX_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files inside the isolated sandbox worktree (ignores .git, .venv, caches)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {
                        "type": "string",
                        "description": "Optional relative subdirectory (e.g. 'src' or 'tests').",
                    },
                    "glob_pattern": {
                        "type": "string",
                        "description": "Optional filename glob filter (e.g. '*.py').",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max files to return (default 300, max 500).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text file inside the isolated sandbox worktree (up to 500 lines per call)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the worktree.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": (
                            "1-based inclusive end line (default start_line + 499; max 500 lines)."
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
            "name": "write_file",
            "description": "Create or overwrite a file inside the isolated sandbox worktree.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the worktree.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace an exact existing text block inside a worktree file with new text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the worktree.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace (must match uniquely).",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a verification or inspection command (e.g. pytest, ruff, git status) "
                "inside the isolated sandbox worktree."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute inside the worktree.",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Optional timeout in seconds (5..120, default 120).",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


def resolve_forge_worktree(
    *,
    department: str | None = None,
    repo_target: str | None = None,
    repo_root: Path | None = None,
) -> tuple[str, Path]:
    """Resolve `(target_repo_label, worktree_path)` dynamically by department and repo_target.

    - `xau` (or `repo_target == "au-playground"`) -> `../au-playground`
    - `engineering` with `<repo_target>` -> `../worktrees/<repo_target>`
    """
    root = (repo_root or _repo_root()).resolve()
    parent_dir = root.parent.resolve()
    dept = normalize_department(department)

    raw_repo = str(repo_target or "").strip()
    if raw_repo:
        if (
            ".." in Path(raw_repo).parts
            or "/" in raw_repo
            or "\\" in raw_repo
            or raw_repo.startswith(".")
        ):
            raise ValueError(f"Unsafe repo_target path: {repo_target!r}")

    if dept == "xau" or raw_repo == DEFAULT_XAU_REPO:
        resolved_repo = DEFAULT_XAU_REPO
        wt_path = (parent_dir / DEFAULT_XAU_REPO).resolve()
    elif dept == "engineering":
        resolved_repo = raw_repo or "sandbox"
        wt_path = (parent_dir / WORKTREES_DIR_NAME / resolved_repo).resolve()
    elif raw_repo:
        resolved_repo = raw_repo
        wt_path = (parent_dir / WORKTREES_DIR_NAME / resolved_repo).resolve()
    else:
        resolved_repo = DEFAULT_XAU_REPO
        wt_path = (parent_dir / DEFAULT_XAU_REPO).resolve()

    if not wt_path.is_relative_to(parent_dir):
        raise ValueError(f"Resolved worktree path escapes parent directory: {wt_path}")
    return resolved_repo, wt_path


def check_department_spend_cap(
    db_pool: Any | None,
    department: str,
    *,
    caps: Mapping[str, float] | None = None,
) -> tuple[bool, float, float]:
    """Check #6/#7 assurance daily IST spend cap for a department."""
    dept = resolve_seat_department("#1", explicit_department=department)
    cap_map = caps if caps is not None else DEPARTMENT_DAILY_CAPS_USD
    cap_usd = float(cap_map.get(dept, 2.00))
    if db_pool is None:
        return True, 0.0, cap_usd
    try:
        with db_pool.connection() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(cost_usd), 0)
                FROM spend_ledger
                WHERE department = %s
                  AND (created_at AT TIME ZONE 'Asia/Kolkata')::date
                      = (NOW() AT TIME ZONE 'Asia/Kolkata')::date
                """,
                (dept,),
            ).fetchone()
        val = _first_col(row)
        spent = float(val or 0.0) if isinstance(val, (int, float)) else 0.0
    except Exception:
        spent = 0.0
    return spent < cap_usd, round(spent, 6), cap_usd


def enforce_department_ownership(
    task_row: Mapping[str, Any],
    db_pool: Any | None = None,
    *,
    department_caps: Mapping[str, float] | None = None,
) -> str:
    """Enforce 3-department ownership (#4 xau, #1 engineering + MVPs, #6/#7 assurance) & caps."""
    seat_id = _normalize_seat_id(task_row.get("target_seat"))
    raw_meta = task_row.get("metadata")
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    intent_lane = str(task_row.get("intent_lane") or "").strip().lower()

    explicit_dept_raw = task_row.get("department") or meta.get("department")
    if explicit_dept_raw is not None and str(explicit_dept_raw).strip():
        dept = normalize_department(str(explicit_dept_raw))
        assert dept is not None
        allowed = DEPARTMENT_ALLOWED_SEATS[dept]
        if seat_id not in allowed:
            head = DEPARTMENT_HEADS[dept]
            raise ValueError(
                f"Department ownership violation: seat #{seat_id} cannot execute "
                f"{dept!r} task (owned by {head})."
            )
    elif intent_lane in {"venture_lab", "mvp", "engineering", "dev", "/dev"}:
        dept = "engineering"
        if seat_id not in DEPARTMENT_ALLOWED_SEATS[dept]:
            raise ValueError(
                f"Department ownership violation: seat #{seat_id} cannot execute "
                f"{intent_lane!r} task (owned by #1 Nova)."
            )
    elif intent_lane in {"assurance", "qa", "audit", "telemetry"}:
        dept = "assurance"
        if seat_id not in DEPARTMENT_ALLOWED_SEATS[dept]:
            raise ValueError(
                f"Department ownership violation: seat #{seat_id} cannot execute "
                f"{intent_lane!r} task (owned by #6 Veritas / #7 Pulse)."
            )
    else:
        dept = resolve_seat_department(seat_id)

    if seat_id == QUANT_SEAT_ID and (
        intent_lane in {"dev", "/dev", "sandbox", "pr_diff"} or dept == "engineering"
    ):
        assert_dev_context_isolated(seat_id, payload_kind=intent_lane or dept)

    within_cap, spent, cap_usd = check_department_spend_cap(
        db_pool, dept, caps=department_caps
    )
    if not within_cap:
        msg = (
            f"Assurance spend cap reached for department {dept!r} "
            f"(${spent:.4f} >= ${cap_usd:.2f})."
        )
        record_seat_memory(
            db_pool,
            seat_id="#6",
            department="assurance",
            category="ruling",
            lesson=msg,
            source_ref=f"spend_cap:{dept}",
        )
        raise ValueError(msg)

    return dept


def assert_dev_context_isolated(target_seat: str, payload_kind: str = "dev_log") -> None:
    """Prevent /dev build logs or PR diffs from leaking into #4 Aegis (XAU Desk Lead)."""
    normalized = _normalize_seat_id(target_seat).lower()
    if normalized in {QUANT_SEAT_ID, "aegis"}:
        raise ValueError(
            f"Developer pod isolation violation: cannot route {payload_kind!r} to Seat #4 (Aegis)."
        )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_git_head_sha(repo_root: Path | None = None) -> str:
    """Return current git HEAD SHA (or 'unknown' if unavailable)."""
    cwd = (repo_root or _repo_root()).resolve()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        sha = (proc.stdout or "").strip()
        if proc.returncode == 0 and sha:
            return sha
    except Exception:
        logger.debug("git rev-parse HEAD failed", exc_info=True)
    return "unknown"


def parse_session_window_bounds(session_window: str) -> tuple[str, str]:
    """Parse 'HH:MM-HH:MM UTC' into ('HH:MM', 'HH:MM')."""
    cleaned = str(session_window or "").upper().replace("UTC", "").strip()
    if "-" in cleaned:
        left, right = [part.strip() for part in cleaned.split("-", 1)]
        if re.fullmatch(r"\d{2}:\d{2}", left) and re.fullmatch(r"\d{2}:\d{2}", right):
            return left, right
    return "00:00", "20:45"


def compute_canonical_spec_hash(spec: Mapping[str, Any]) -> str:
    """Compute a deterministic canonical SHA-256 hash of a strategy specification."""
    start_utc = str(spec.get("session_start_utc") or "").strip()
    end_utc = str(spec.get("session_end_utc") or "").strip()
    if not start_utc or not end_utc:
        start_utc, end_utc = parse_session_window_bounds(
            str(spec.get("session_window") or spec.get("session_utc") or "")
        )
    try:
        rr_val = round(float(spec.get("rr_ratio") or spec.get("rr_target") or 2.0), 4)
    except (TypeError, ValueError):
        rr_val = 2.0
    try:
        min_trades = max(1, int(spec.get("min_trades") or 100))
    except (TypeError, ValueError):
        min_trades = 100

    canonical = {
        "archetype": str(spec.get("archetype") or "").strip().lower(),
        "timeframe": str(spec.get("timeframe") or "").strip().lower(),
        "session_start_utc": start_utc,
        "session_end_utc": end_utc,
        "rr_ratio": rr_val,
        "min_trades": min_trades,
        "entry_rule": " ".join(str(spec.get("entry_rule") or "").split()).lower(),
        "exit_rule": " ".join(str(spec.get("exit_rule") or "").split()).lower(),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _timeframes_compatible(tf_a: str, tf_b: str, archetype: str | None) -> bool:
    a = tf_a.strip().lower()
    b = tf_b.strip().lower()
    if a == b:
        return True
    if (archetype or "").strip().lower() == "ny_po3_ifvg" and "5m+15m" in {a, b}:
        return a in {"5m", "15m", "5m+15m"} and b in {"5m", "15m", "5m+15m"}
    return False


def validate_lineage_equality(
    artifact_json: Mapping[str, Any] | None,
    *,
    task_row: Mapping[str, Any] | None = None,
    qa_verdict: Any | None = None,
    expected_git_head: str | None = None,
) -> tuple[bool, str | None]:
    """Enforce spec_hash, archetype, timeframe, and git_head equality across pipeline stages."""
    if not isinstance(artifact_json, Mapping):
        return False, "Missing artifact_json for lineage check."

    lineage = artifact_json.get("lineage")
    lineage_map = lineage if isinstance(lineage, Mapping) else {}
    spec = artifact_json.get("strategy_spec")
    spec_map = spec if isinstance(spec, Mapping) else {}
    metrics = artifact_json.get("backtest_metrics")
    metrics_map = metrics if isinstance(metrics, Mapping) else {}

    task_meta_raw = task_row.get("metadata") if isinstance(task_row, Mapping) else None
    task_meta = task_meta_raw if isinstance(task_meta_raw, Mapping) else {}

    qa_lineage_raw = getattr(qa_verdict, "lineage", None) if qa_verdict is not None else None
    qa_lineage = qa_lineage_raw if isinstance(qa_lineage_raw, Mapping) else {}

    has_lineage = bool(
        lineage_map
        or artifact_json.get("spec_hash")
        or spec_map.get("spec_hash")
        or metrics_map.get("spec_hash")
        or qa_lineage
    )

    # Check archetype equality
    arch_vals = [
        str(v).strip().lower()
        for v in (
            lineage_map.get("archetype"),
            artifact_json.get("archetype"),
            spec_map.get("archetype"),
            metrics_map.get("archetype"),
            qa_lineage.get("archetype"),
            task_meta.get("archetype"),
        )
        if v is not None and str(v).strip()
    ]
    if len(set(arch_vals)) > 1:
        return False, f"Lineage archetype mismatch: {sorted(set(arch_vals))}"
    resolved_arch = arch_vals[0] if arch_vals else None

    # Check timeframe equality
    tf_vals = [
        str(v).strip().lower()
        for v in (
            lineage_map.get("timeframe"),
            artifact_json.get("timeframe"),
            spec_map.get("timeframe"),
            metrics_map.get("timeframe"),
            qa_lineage.get("timeframe"),
            task_meta.get("timeframe"),
        )
        if v is not None and str(v).strip()
    ]
    if len(tf_vals) > 1:
        anchor_tf = tf_vals[0]
        for other_tf in tf_vals[1:]:
            if not _timeframes_compatible(anchor_tf, other_tf, resolved_arch):
                return False, f"Lineage timeframe mismatch: {tf_vals}"

    if not has_lineage:
        return True, None

    # Check spec_hash equality
    hash_vals = [
        str(v).strip()
        for v in (
            lineage_map.get("spec_hash"),
            artifact_json.get("spec_hash"),
            spec_map.get("spec_hash"),
            metrics_map.get("spec_hash"),
            qa_lineage.get("spec_hash"),
            task_meta.get("spec_hash"),
        )
        if v is not None and str(v).strip()
    ]
    if not hash_vals:
        return False, "Missing spec_hash in lineage payload."
    if len(set(hash_vals)) > 1:
        return False, f"Lineage spec_hash mismatch: {sorted(set(hash_vals))}"

    # Check git_head equality
    head_vals = [
        str(v).strip()
        for v in (
            lineage_map.get("git_head"),
            artifact_json.get("git_head"),
            spec_map.get("git_head"),
            metrics_map.get("git_head"),
            qa_lineage.get("git_head"),
            task_meta.get("git_head"),
            expected_git_head,
        )
        if v is not None and str(v).strip()
    ]
    if len(set(head_vals)) > 1:
        return False, f"Lineage git_head mismatch: {sorted(set(head_vals))}"

    return True, None


def _row_to_scorecard(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    if isinstance(row, Mapping):
        return {
            "seat_id": str(row.get("seat_id") or ""),
            "seat_name": str(row.get("seat_name") or ""),
            "approvals": int(row.get("approvals") or 0),
            "rejections_caught": int(row.get("rejections_caught") or 0),
            "shadow_wins": int(row.get("shadow_wins") or 0),
            "shadow_retirements": int(row.get("shadow_retirements") or 0),
            "consecutive_failures": int(row.get("consecutive_failures") or 0),
            "strict_mode": bool(row.get("strict_mode")),
            "updated_at": row.get("updated_at"),
        }
    return {
        "seat_id": str(row[0]),
        "seat_name": str(row[1]),
        "approvals": int(row[2] or 0),
        "rejections_caught": int(row[3] or 0),
        "shadow_wins": int(row[4] or 0),
        "shadow_retirements": int(row[5] or 0),
        "consecutive_failures": int(row[6] or 0),
        "strict_mode": bool(row[7]),
        "updated_at": row[8] if len(row) > 8 else None,
    }


def update_seat_scorecard(
    db_pool: Any,
    seat_id: str,
    event: str,
    *,
    seat_name: str | None = None,
) -> dict[str, Any] | None:
    """Update `seat_scorecards` and toggle `strict_mode` on >= 3 consecutive failures."""
    if db_pool is None:
        return None
    normalized_id = normalize_roster_seat_key(seat_id)
    resolved_name = seat_name or str(
        AURELIA_SEAT_ROSTER.get(normalized_id, {}).get("name") or normalized_id
    )
    ev = (event or "").strip().lower()

    app_inc = 1 if ev in {"approval", "forge_pass"} else 0
    rej_inc = 1 if ev == "rejection_caught" else 0
    win_inc = 1 if ev == "shadow_win" else 0
    ret_inc = 1 if ev == "shadow_retirement" else 0
    is_failure = ev in {"qa_rejection", "shadow_retirement", "forge_fail"}
    is_success = ev in {"approval", "shadow_win", "forge_pass"}

    if is_failure:
        consec_expr = "seat_scorecards.consecutive_failures + 1"
        strict_expr = "(seat_scorecards.consecutive_failures + 1) >= 3"
        init_consec = 1
    elif is_success:
        consec_expr = "0"
        strict_expr = "FALSE"
        init_consec = 0
    else:
        consec_expr = "seat_scorecards.consecutive_failures"
        strict_expr = "seat_scorecards.strict_mode"
        init_consec = 0

    sql = f"""
        INSERT INTO seat_scorecards (
            seat_id, seat_name, approvals, rejections_caught,
            shadow_wins, shadow_retirements, consecutive_failures, strict_mode, updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, FALSE, NOW())
        ON CONFLICT (seat_id) DO UPDATE SET
            seat_name = EXCLUDED.seat_name,
            approvals = seat_scorecards.approvals + EXCLUDED.approvals,
            rejections_caught = seat_scorecards.rejections_caught + EXCLUDED.rejections_caught,
            shadow_wins = seat_scorecards.shadow_wins + EXCLUDED.shadow_wins,
            shadow_retirements = seat_scorecards.shadow_retirements + EXCLUDED.shadow_retirements,
            consecutive_failures = {consec_expr},
            strict_mode = {strict_expr},
            updated_at = NOW()
        RETURNING seat_id, seat_name, approvals, rejections_caught,
                  shadow_wins, shadow_retirements, consecutive_failures, strict_mode, updated_at
    """
    try:
        with db_pool.connection() as conn:
            row = conn.execute(
                sql,
                (
                    normalized_id,
                    resolved_name,
                    app_inc,
                    rej_inc,
                    win_inc,
                    ret_inc,
                    init_consec,
                ),
            ).fetchone()
        return _row_to_scorecard(row)
    except Exception:
        logger.debug(
            "Skipping seat_scorecards update for %s (%s)", normalized_id, ev, exc_info=True
        )
        return None


def get_seat_scorecards(db_pool: Any) -> list[dict[str, Any]]:
    """Return all rows from `seat_scorecards` ordered by `seat_id`."""
    if db_pool is None:
        return []
    sql = """
        SELECT seat_id, seat_name, approvals, rejections_caught,
               shadow_wins, shadow_retirements, consecutive_failures, strict_mode, updated_at
        FROM seat_scorecards
        ORDER BY seat_id ASC
    """
    try:
        with db_pool.connection() as conn:
            rows = conn.execute(sql).fetchall()
    except Exception:
        return []
    cards: list[dict[str, Any]] = []
    for row in rows or []:
        parsed = _row_to_scorecard(row)
        if parsed is not None:
            cards.append(parsed)
    return cards


def is_seat_in_strict_mode(db_pool: Any, seat_id: str) -> bool:
    """Return True if `seat_id` currently has `strict_mode = TRUE` in `seat_scorecards`."""
    if db_pool is None:
        return False
    normalized_id = normalize_roster_seat_key(seat_id)
    try:
        with db_pool.connection() as conn:
            row = conn.execute(
                "SELECT strict_mode FROM seat_scorecards WHERE seat_id = %s LIMIT 1",
                (normalized_id,),
            ).fetchone()
        if row is None:
            return False
        return bool(_first_col(row))
    except Exception:
        return False


def _load_strategy_docs_context(docs_dir: Path | None = None) -> tuple[str, set[str]]:
    """Load rules and DROPPED archetypes from `docs/strategies/`."""
    resolved_dir = (docs_dir or (_repo_root() / "docs" / "strategies")).resolve()
    dropped_archetypes: set[str] = {"ny_po3_ifvg"}
    snippets: list[str] = [
        "Guardrails: XAU/USD | 1 pip = $0.10 | 20:45 UTC daily flat cutoff | >= 100 trades.",
        "Banned/DROPPED archetype: ny_po3_ifvg (permanently retired — never re-propose).",
    ]
    if resolved_dir.exists() and resolved_dir.is_dir():
        for md_path in sorted(resolved_dir.glob("*.md")):
            try:
                content = md_path.read_text(encoding="utf-8")
            except Exception:
                continue
            if "DROPPED" in content.upper():
                for match in re.finditer(r"`([a-z0-9_]+)`", content):
                    token = match.group(1).strip().lower()
                    if token == "ny_po3_ifvg" or "po3" in token:
                        dropped_archetypes.add(token)
            snippets.append(f"[{md_path.name}]\n{content[:1200]}")
    return "\n\n".join(snippets), dropped_archetypes


def _parse_hhmm(raw: str) -> int | None:
    m = re.fullmatch(r"(\d{2}):(\d{2})", (raw or "").strip())
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60 + minute


def _decode_proposal_spec_json(raw: Any) -> dict[str, Any]:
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


def _parse_proposal_row(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    if isinstance(row, Mapping):
        return {
            "proposal_id": str(row.get("proposal_id") or ""),
            "spec_hash": str(row.get("spec_hash") or ""),
            "archetype": str(row.get("archetype") or ""),
            "timeframe": str(row.get("timeframe") or "15m"),
            "session_start_utc": str(row.get("session_start_utc") or ""),
            "session_end_utc": str(row.get("session_end_utc") or ""),
            "spec_json": _decode_proposal_spec_json(row.get("spec_json")),
            "status": str(row.get("status") or ""),
            "proposed_by": str(row.get("proposed_by") or "#2"),
        }
    return {
        "proposal_id": str(row[0] or ""),
        "spec_hash": str(row[1] or ""),
        "archetype": str(row[2] or ""),
        "timeframe": str(row[3] or "15m"),
        "session_start_utc": str(row[4] or ""),
        "session_end_utc": str(row[5] or ""),
        "spec_json": _decode_proposal_spec_json(row[6] if len(row) > 6 else {}),
        "status": str(row[7] or "") if len(row) > 7 else "PROPOSED",
        "proposed_by": str(row[8] or "#2") if len(row) > 8 else "#2",
    }


def route_strategy_proposal(
    proposal_or_id: Mapping[str, Any] | str,
    db_pool: Any,
    *,
    now_utc: datetime | None = None,
    docs_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate PROPOSED `strategy_proposals` row as #4 Aegis and route to #5 or #8."""
    if db_pool is None:
        return {"routed": False, "reason": "no_db_pool"}

    utc_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    proposal: dict[str, Any] | None
    if isinstance(proposal_or_id, Mapping):
        proposal = dict(proposal_or_id)
        proposal["spec_json"] = _decode_proposal_spec_json(proposal.get("spec_json"))
    else:
        pid_str = str(proposal_or_id or "").strip()
        with db_pool.connection() as conn:
            row = conn.execute(
                """
                SELECT proposal_id::text, spec_hash, archetype, timeframe,
                       session_start_utc, session_end_utc, spec_json, status, proposed_by
                FROM strategy_proposals
                WHERE proposal_id::text = %s
                LIMIT 1
                """,
                (pid_str,),
            ).fetchone()
        proposal = _parse_proposal_row(row)

    if proposal is None:
        return {"routed": False, "reason": "proposal_not_found"}

    proposal_id = str(proposal.get("proposal_id") or "")
    current_status = str(proposal.get("status") or "").strip().upper()
    if current_status != "PROPOSED":
        return {
            "routed": False,
            "proposal_id": proposal_id,
            "status": current_status,
            "reason": "already_processed",
        }

    spec_json = _decode_proposal_spec_json(proposal.get("spec_json"))
    archetype = str(proposal.get("archetype") or spec_json.get("archetype") or "").strip().lower()
    raw_tf = proposal.get("timeframe") or spec_json.get("timeframe") or "15m"
    timeframe = str(raw_tf).strip().lower()
    session_start_utc = str(
        proposal.get("session_start_utc") or spec_json.get("session_start_utc") or ""
    ).strip()
    session_end_utc = str(
        proposal.get("session_end_utc") or spec_json.get("session_end_utc") or ""
    ).strip()
    if not session_start_utc or not session_end_utc:
        session_start_utc, session_end_utc = parse_session_window_bounds(
            str(spec_json.get("session_window") or spec_json.get("session_utc") or "")
        )
    spec_hash = str(proposal.get("spec_hash") or spec_json.get("spec_hash") or "").strip()
    if not spec_hash:
        spec_hash = compute_canonical_spec_hash(
            {
                **spec_json,
                "archetype": archetype,
                "timeframe": timeframe,
                "session_start_utc": session_start_utc,
                "session_end_utc": session_end_utc,
            }
        )

    _, dropped_archetypes = _load_strategy_docs_context(docs_dir)
    failure_reason: str | None = None
    if not archetype or archetype in dropped_archetypes or archetype == "ny_po3_ifvg":
        failure_reason = f"dropped_archetype_rejected: {archetype or 'missing'}"
    elif timeframe not in _ALLOWED_TIMEFRAMES:
        failure_reason = f"invalid_timeframe: {timeframe}"
    else:
        start_m = _parse_hhmm(session_start_utc)
        end_m = _parse_hhmm(session_end_utc)
        cutoff_m = 20 * 60 + 45
        if start_m is None or end_m is None or end_m > cutoff_m or start_m == end_m:
            failure_reason = f"invalid_session_cutoff: {session_start_utc}-{session_end_utc}"
        else:
            try:
                min_trades = int(spec_json.get("min_trades") or 100)
            except (TypeError, ValueError):
                min_trades = 0
            if min_trades < 100:
                failure_reason = f"min_trades_below_100: {min_trades}"

    if failure_reason is not None:
        with db_pool.connection() as conn:
            conn.execute(
                """
                UPDATE strategy_proposals
                SET status = 'DROPPED',
                    failure_reason = %s,
                    approved_by = '#4',
                    updated_at = %s
                WHERE proposal_id = %s
                """,
                (failure_reason, utc_now, proposal_id),
            )
        return {
            "routed": False,
            "proposal_id": proposal_id,
            "spec_hash": spec_hash,
            "archetype": archetype,
            "timeframe": timeframe,
            "status": "DROPPED",
            "routing_status": "DROPPED",
            "failure_reason": failure_reason,
        }

    implemented = is_archetype_implemented(archetype)
    track = "A" if implemented else "B"
    target_executor = "#5 Chronos" if implemented else "#8 Forge (au-playground)"
    routing_status = "ROUTED_TRACK_A" if implemented else "ROUTED_TRACK_B"
    try:
        rr_ratio = round(float(spec_json.get("rr_ratio") or spec_json.get("rr_target") or 2.0), 2)
    except (TypeError, ValueError):
        rr_ratio = 2.0
    try:
        min_trades = max(100, int(spec_json.get("min_trades") or 100))
    except (TypeError, ValueError):
        min_trades = 100

    session_window = f"{session_start_utc}-{session_end_utc} UTC"
    entry_rule = str(spec_json.get("entry_rule") or "").strip()
    exit_rule = str(spec_json.get("exit_rule") or "").strip()
    spec_payload = json.dumps(spec_json, sort_keys=True, default=str)
    user_prompt = "\n".join(
        [
            (
                f"Run {archetype} {timeframe} 1:{rr_ratio:g} ({session_window}) "
                f"min_trades={min_trades}"
            ),
            (
                f"Proposal ID: {proposal_id} | spec_hash={spec_hash} | "
                f"Track {track} -> {target_executor}"
            ),
            *([f"Entry: {entry_rule}"] if entry_rule else []),
            *([f"Exit: {exit_rule}"] if exit_rule else []),
            f"Spec JSON: {spec_payload}",
        ]
    )
    slug = re.sub(r"[^a-z0-9_-]+", "-", archetype).strip("-") or "custom"
    branch_name = f"{FORGE_BRANCH_PREFIX}strat-{slug}" if track == "B" else None
    task_metadata: dict[str, Any] = {
        "source": "alpha_proposal_handoff",
        "proposal_id": proposal_id,
        "spec_hash": spec_hash,
        "archetype": archetype,
        "timeframe": timeframe,
        "session_window": session_window,
        "rr_ratio": rr_ratio,
        "min_trades": min_trades,
        "spec_json": spec_json,
        "track": track,
        "department": "xau",
        "repo_target": DEFAULT_XAU_REPO if track == "B" else None,
        "branch_name": branch_name,
        "routed_by": "#4",
        "target_executor": target_executor,
    }

    enqueued_task_id: str | None = None
    with db_pool.connection() as conn:
        existing_row = None
        try:
            existing_row = conn.execute(
                """
                SELECT task_id::text
                FROM luna_tasks
                WHERE metadata->>'proposal_id' = %s
                LIMIT 1
                """,
                (proposal_id,),
            ).fetchone()
        except Exception:
            existing_row = None

        if existing_row is not None and _first_col(existing_row):
            enqueued_task_id = str(_first_col(existing_row))
        else:
            enqueued_task_id = str(uuid4())
            conn.execute(
                """
                INSERT INTO luna_tasks (
                    task_id, user_prompt, intent_lane, target_seat, status, metadata,
                    department, repo_target, branch_name
                )
                VALUES (%s, %s, 'task_intake', '#4', 'approved', %s, 'xau', %s, %s)
                """,
                (
                    enqueued_task_id,
                    user_prompt,
                    Jsonb(task_metadata),
                    DEFAULT_XAU_REPO if track == "B" else None,
                    branch_name,
                ),
            )

        conn.execute(
            """
            UPDATE strategy_proposals
            SET status = 'ROUTED',
                approved_by = '#4',
                updated_at = %s
            WHERE proposal_id = %s
            """,
            (utc_now, proposal_id),
        )

    return {
        "routed": True,
        "proposal_id": proposal_id,
        "spec_hash": spec_hash,
        "archetype": archetype,
        "timeframe": timeframe,
        "status": "ROUTED",
        "routing_status": routing_status,
        "track": track,
        "routed_by": "#4",
        "target_seat": "#4",
        "target_executor": target_executor,
        "task_id": enqueued_task_id,
    }


def sweep_proposed_strategy_proposals(
    db_pool: Any,
    *,
    limit: int = 10,
    now_utc: datetime | None = None,
    docs_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Pick up any `status = 'PROPOSED'` strategy_proposals and route them via #4 Aegis."""
    if db_pool is None:
        return []
    with db_pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT proposal_id::text, spec_hash, archetype, timeframe,
                   session_start_utc, session_end_utc, spec_json, status, proposed_by
            FROM strategy_proposals
            WHERE status = 'PROPOSED'
            ORDER BY created_at ASC
            LIMIT %s
            """,
            (max(1, int(limit)),),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for raw in rows or []:
        parsed = _parse_proposal_row(raw)
        if parsed is None:
            continue
        results.append(
            route_strategy_proposal(
                parsed,
                db_pool,
                now_utc=now_utc,
                docs_dir=docs_dir,
            )
        )
    return results


async def trigger_alpha_ideation_if_slot_open(
    db_pool: Any,
    router: SeatRouter | None = None,
    *,
    now_utc: datetime | None = None,
    docs_dir: Path | None = None,
    max_active_candidates: int = ALPHA_MAX_ACTIVE_CANDIDATES,
    cooldown_minutes: int = ALPHA_COOLDOWN_MINUTES,
    daily_cap: int = ALPHA_DAILY_CAP,
    wake_reason: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Wake #2 Alpha to propose a new XAU strategy iff active #6C < 3, cooldown/cap allow."""
    if db_pool is None:
        return {"triggered": False, "reason": "no_db_pool"}

    utc_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    utc_day_start = utc_now.replace(hour=0, minute=0, second=0, microsecond=0)

    with db_pool.connection() as conn:
        active_row = conn.execute(
            """
            SELECT COUNT(*)
            FROM paper_candidates
            WHERE LOWER(status) IN ('promoted', 'active')
              AND NOT COALESCE(shadow_paused, FALSE)
            """
        ).fetchone()
        active_count = int(_first_col(active_row) or 0) if active_row is not None else 0
        if active_count >= max_active_candidates and not force:
            return {
                "triggered": False,
                "reason": "slots_full",
                "active_count": active_count,
            }

        latest_row = conn.execute(
            "SELECT created_at FROM strategy_proposals ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if not force and latest_row is not None and _first_col(latest_row) is not None:
            latest_ts = _first_col(latest_row)
            if isinstance(latest_ts, str):
                latest_ts = datetime.fromisoformat(latest_ts)
            if latest_ts.tzinfo is None:
                latest_ts = latest_ts.replace(tzinfo=UTC)
            else:
                latest_ts = latest_ts.astimezone(UTC)
            elapsed_sec = (utc_now - latest_ts).total_seconds()
            if elapsed_sec < cooldown_minutes * 60:
                return {
                    "triggered": False,
                    "reason": "cooldown_active",
                    "seconds_remaining": int(cooldown_minutes * 60 - elapsed_sec),
                }

        daily_row = conn.execute(
            "SELECT COUNT(*) FROM strategy_proposals WHERE created_at >= %s",
            (utc_day_start,),
        ).fetchone()
        daily_count = int(_first_col(daily_row) or 0) if daily_row is not None else 0
        if daily_count >= daily_cap:
            return {
                "triggered": False,
                "reason": "daily_cap_reached",
                "daily_count": daily_count,
            }

        failure_rows = conn.execute(
            """
            SELECT archetype, status, failure_reason
            FROM strategy_proposals
            WHERE status IN ('DROPPED', 'RETIRED')
              AND failure_reason IS NOT NULL
            ORDER BY updated_at DESC
            LIMIT 8
            """
        ).fetchall()

    docs_context, dropped_archetypes = _load_strategy_docs_context(docs_dir)
    failure_lines: list[str] = []
    for f_row in failure_rows or []:
        if isinstance(f_row, Mapping):
            f_arch = f_row.get("archetype")
            f_status = f_row.get("status")
            f_reason = f_row.get("failure_reason")
        else:
            f_arch, f_status, f_reason = f_row[0], f_row[1], f_row[2]
        if f_reason:
            failure_lines.append(f"- {f_arch} [{f_status}]: {f_reason}")

    if router is None:
        return {"triggered": False, "reason": "no_router"}

    user_prompt = "\n".join(
        [
            f"Active #6C candidates: {active_count}/{max_active_candidates} (slot open).",
            f"Wake reason: {wake_reason or 'scheduled_slot_check'}",
            "Recent DROPPED/RETIRED failure reasons (DO NOT repeat):",
            *(failure_lines or ["- None logged yet beyond STRAT_PO3_15M_IFVG_V1 (ny_po3_ifvg)."]),
            "",
            "docs/strategies/ rules:",
            docs_context,
        ]
    )
    resp: SeatResponse = await router.invoke_seat(
        ALPHA_SEAT_ID,
        [
            {"role": "system", "content": ALPHA_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=4096,
    )

    try:
        spec = _parse_json_object(resp.text)
    except ValueError as exc:
        return {"triggered": False, "reason": f"invalid_alpha_json: {exc}"}

    archetype = str(spec.get("archetype") or "").strip().lower()
    if not archetype or archetype in dropped_archetypes or archetype == "ny_po3_ifvg":
        return {
            "triggered": False,
            "reason": "dropped_archetype_rejected",
            "archetype": archetype,
        }

    timeframe = str(spec.get("timeframe") or "15m").strip().lower()
    if timeframe not in _ALLOWED_TIMEFRAMES:
        return {"triggered": False, "reason": f"invalid_timeframe: {timeframe}"}

    session_start_utc = str(spec.get("session_start_utc") or "").strip()
    session_end_utc = str(spec.get("session_end_utc") or "").strip()
    if not session_start_utc or not session_end_utc:
        session_start_utc, session_end_utc = parse_session_window_bounds(
            str(spec.get("session_window") or spec.get("session_utc") or "")
        )
    start_m = _parse_hhmm(session_start_utc)
    end_m = _parse_hhmm(session_end_utc)
    cutoff_m = 20 * 60 + 45
    if start_m is None or end_m is None or end_m > cutoff_m or start_m == end_m:
        return {
            "triggered": False,
            "reason": f"invalid_session_cutoff: {session_start_utc}-{session_end_utc}",
        }

    try:
        min_trades = int(spec.get("min_trades") or 100)
    except (TypeError, ValueError):
        min_trades = 0
    if min_trades < 100:
        return {"triggered": False, "reason": f"min_trades_below_100: {min_trades}"}

    normalized_spec = {
        **spec,
        "archetype": archetype,
        "timeframe": timeframe,
        "session_start_utc": session_start_utc,
        "session_end_utc": session_end_utc,
        "session_window": f"{session_start_utc}-{session_end_utc} UTC",
        "flat_cutoff_utc": "20:45",
        "pip_size": XAU_PIP_SIZE,
        "min_trades": min_trades,
        "rr_ratio": round(float(spec.get("rr_ratio") or spec.get("rr_target") or 2.0), 2),
    }
    spec_hash = compute_canonical_spec_hash(normalized_spec)
    normalized_spec["spec_hash"] = spec_hash

    with db_pool.connection() as conn:
        dup = conn.execute(
            "SELECT proposal_id, status FROM strategy_proposals WHERE spec_hash = %s LIMIT 1",
            (spec_hash,),
        ).fetchone()
        if dup is not None:
            return {
                "triggered": False,
                "reason": "duplicate_spec_hash",
                "spec_hash": spec_hash,
            }

        proposal_id = str(uuid4())
        conn.execute(
            """
            INSERT INTO strategy_proposals (
                proposal_id, spec_hash, archetype, timeframe,
                session_start_utc, session_end_utc, spec_json,
                status, proposed_by, created_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'PROPOSED', '#2', %s, %s)
            """,
            (
                proposal_id,
                spec_hash,
                archetype,
                timeframe,
                session_start_utc,
                session_end_utc,
                Jsonb(normalized_spec),
                utc_now,
                utc_now,
            ),
        )

    inserted_proposal = {
        "proposal_id": proposal_id,
        "spec_hash": spec_hash,
        "archetype": archetype,
        "timeframe": timeframe,
        "session_start_utc": session_start_utc,
        "session_end_utc": session_end_utc,
        "spec_json": normalized_spec,
        "status": "PROPOSED",
        "proposed_by": "#2",
    }
    routing = route_strategy_proposal(
        inserted_proposal,
        db_pool,
        now_utc=utc_now,
        docs_dir=docs_dir,
    )

    return {
        "triggered": True,
        "proposal_id": proposal_id,
        "spec_hash": spec_hash,
        "archetype": archetype,
        "timeframe": timeframe,
        "session_start_utc": session_start_utc,
        "session_end_utc": session_end_utc,
        "status": str(routing.get("status") or "ROUTED"),
        "routing_status": str(routing.get("routing_status") or "ROUTED"),
        "routed": bool(routing.get("routed")),
        "track": routing.get("track"),
        "target_executor": routing.get("target_executor"),
        "task_id": routing.get("task_id"),
        "cost_usd": float(resp.cost_usd),
    }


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


_SMA18_ARCHETYPE_RE = re.compile(
    r"(?:sma_18_2candle_breakout|\bsma[\s_-]*18\b|\b18[\s_-]*sma\b)",
    re.IGNORECASE,
)


def _extract_archetype(effective_spec: str, raw_archetype: Any) -> str:
    """Resolve strategy archetype from Quant output or deterministic effective_spec regex."""
    spec_text = effective_spec or ""
    spec_arch: str | None = None
    if _THREE_CANDLE_ARCHETYPE_RE.search(spec_text):
        spec_arch = "three_candle_breakout"
    elif _VOLUME_PROFILE_ARCHETYPE_RE.search(spec_text):
        spec_arch = "volume_profile_va"
    elif _SMA18_ARCHETYPE_RE.search(spec_text):
        spec_arch = "sma_18_2candle_breakout"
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
    if raw_arch and re.fullmatch(r"[a-z][a-z0-9_]{2,64}", raw_arch):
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
    return str(
        STRATEGY_ARCHETYPES.get(archetype, {}).get("session_window") or "07:00-17:00 UTC"
    )


def _extract_rr_ratio(effective_spec: str, raw_rr: Any, archetype: str) -> float:
    """Resolve R:R ratio from effective_spec regex or Quant output, respecting archetype min_rr."""
    arch_cfg = STRATEGY_ARCHETYPES.get(archetype, {"min_rr": 1.1, "default_rr": 2.0})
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
                       status, metadata, counter_proposal, created_at,
                       department, repo_target, branch_name, verify_cmd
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
                    "department": claim_row[8] if len(claim_row) > 8 else None,
                    "repo_target": claim_row[9] if len(claim_row) > 9 else None,
                    "branch_name": claim_row[10] if len(claim_row) > 10 else None,
                    "verify_cmd": claim_row[11] if len(claim_row) > 11 else None,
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


async def _compile_aegis_strategy_spec(
    *,
    effective_spec: str,
    raw_prompt: str = "",
    fallback_prompt: str = "",
    router: SeatRouter,
    task_metadata: Mapping[str, Any] | None = None,
) -> tuple[SeatResponse, dict[str, Any], dict[str, float]]:
    """Step 1: Seat #4 (Aegis) compiles approved spec into deterministic strategy params."""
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
        max_tokens=4096,
    )

    try:
        raw_spec = _parse_json_object(seat4_resp.text)
    except ValueError:
        raw_spec = {}

    meta = task_metadata if isinstance(task_metadata, Mapping) else {}
    raw_arch_hint = raw_spec.get("archetype") or meta.get("archetype")
    archetype = _extract_archetype(combined_spec, raw_arch_hint)
    meta_arch = str(meta.get("archetype") or "").strip().lower()
    if meta_arch and meta_arch not in STRATEGY_ARCHETYPES:
        archetype = meta_arch
    timeframe = _extract_timeframe(
        combined_spec,
        raw_spec.get("timeframe") or meta.get("timeframe"),
        archetype=archetype,
    )
    session_window = _extract_session_window(
        combined_spec,
        raw_spec.get("session_window") or raw_spec.get("session_utc") or meta.get("session_window"),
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
    session_start_utc, session_end_utc = parse_session_window_bounds(session_window)

    strategy_spec: dict[str, Any] = {
        "symbol": str(raw_spec.get("symbol") or "XAU/USD"),
        "timeframe": timeframe,
        "archetype": archetype,
        "session_window": session_window,
        "session_utc": session_window,
        "session_start_utc": session_start_utc,
        "session_end_utc": session_end_utc,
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

    spec_hash = (
        str(meta.get("spec_hash") or "").strip() or compute_canonical_spec_hash(strategy_spec)
    )
    git_head = str(meta.get("git_head") or "").strip() or get_git_head_sha()
    strategy_spec["spec_hash"] = spec_hash
    strategy_spec["git_head"] = git_head
    return seat4_resp, strategy_spec, pip_bounds


async def _execute_quant_pipeline(
    *,
    effective_spec: str,
    raw_prompt: str = "",
    fallback_prompt: str = "",
    router: SeatRouter,
    seat4_resp: SeatResponse | None = None,
    strategy_spec: dict[str, Any] | None = None,
    pip_bounds: dict[str, float] | None = None,
    task_row: Mapping[str, Any] | None = None,
) -> tuple[str, str, bool, dict[str, Any], str, int, float]:
    if seat4_resp is None or strategy_spec is None or pip_bounds is None:
        meta = task_row.get("metadata") if isinstance(task_row, Mapping) else None
        seat4_resp, strategy_spec, pip_bounds = await _compile_aegis_strategy_spec(
            effective_spec=effective_spec,
            raw_prompt=raw_prompt,
            fallback_prompt=fallback_prompt,
            router=router,
            task_metadata=meta if isinstance(meta, Mapping) else None,
        )

    archetype = str(strategy_spec["archetype"])
    timeframe = str(strategy_spec["timeframe"])
    session_window = str(strategy_spec["session_window"])
    rr_ratio = float(strategy_spec["rr_ratio"])
    min_trades = int(strategy_spec["min_trades"])
    max_trades = strategy_spec.get("max_trades")
    spread_points = float(strategy_spec["spread_points"])
    slippage_points = float(strategy_spec["slippage_points"])
    spec_hash = str(strategy_spec["spec_hash"])
    git_head = str(strategy_spec["git_head"])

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

    lineage = {
        "spec_hash": spec_hash,
        "archetype": archetype,
        "timeframe": timeframe,
        "git_head": git_head,
    }
    backtest_summary_payload = {
        "timeframe": metrics.timeframe,
        "archetype": metrics.archetype,
        "session_window": metrics.session_window,
        "rr_ratio": rr_ratio,
        "spec_hash": spec_hash,
        "git_head": git_head,
        "lineage": lineage,
        "strategy_spec": strategy_spec,
        "backtest_metrics": {
            "timeframe": metrics.timeframe,
            "archetype": metrics.archetype,
            "session_window": metrics.session_window,
            "rr_ratio": rr_ratio,
            "spec_hash": spec_hash,
            "git_head": git_head,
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

    lineage_ok, lineage_err = validate_lineage_equality(
        backtest_summary_payload,
        task_row=task_row,
    )
    if not lineage_ok:
        raise ValueError(f"Track A lineage violation (#4 -> #5): {lineage_err}")

    # Step 3: Seat #5 Engine-5 LLM formatter (deepseek/deepseek-v4-flash)
    engine5_messages = [
        {"role": "system", "content": ENGINE5_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(backtest_summary_payload, default=str)},
    ]
    seat5_resp: SeatResponse = await router.invoke_seat(
        ENGINE5_SEAT_ID,
        engine5_messages,
        max_tokens=4096,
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
    system_prompt: str = POD_SINGLE_SHOT_SYSTEM_PROMPT,
    department: str | None = None,
) -> tuple[str, str, bool, dict[str, Any], str, int, float]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": effective_spec},
    ]
    resp: SeatResponse = await router.invoke_seat(
        seat_id,
        messages,
        max_tokens=4096,
        department=department,
    )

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


_MERGE_PACKETS_LOCK = threading.Lock()
_STAGED_MERGE_PACKETS: dict[str, dict[str, Any]] = {}


def _resolve_venv_tool(worktree_path: Path, repo_root: Path, tool_name: str) -> list[str]:
    """Prefer .venv/bin/<tool> (Linux EC2), then .venv/Scripts/<tool>.exe, else python -m."""
    for base in (worktree_path, repo_root):
        linux_bin = base / ".venv" / "bin" / tool_name
        if linux_bin.exists():
            return [str(linux_bin)]
        win_bin = base / ".venv" / "Scripts" / f"{tool_name}.exe"
        if win_bin.exists():
            return [str(win_bin)]
    return [sys.executable, "-m", tool_name]


def _concise_output(stdout: str, stderr: str, *, max_chars: int = 1500) -> str:
    """Return concise stderr/stdout tail for Forge retry feedback."""
    err = (stderr or "").strip()
    out = (stdout or "").strip()
    combined = "\n".join(part for part in (err, out) if part)
    if len(combined) > max_chars:
        return combined[-max_chars:]
    return combined


def check_no_synthetic_rng(
    worktree_path: Path,
    touched_files: Sequence[str] | None = None,
) -> tuple[bool, str | None]:
    """Reject synthetic RNG calls (`np.random`, `random.seed`, `Random(`) in `src/` via AST/diff."""
    candidate_rel_paths: set[str] = set()
    for item in touched_files or ():
        rel = str(item or "").strip().replace("\\", "/").lstrip("/")
        if rel.startswith("src/") and rel.endswith(".py"):
            candidate_rel_paths.add(rel)

    for git_cmd in (
        ["git", "diff", "--name-only", "HEAD", "--", "src"],
        ["git", "ls-files", "--others", "--exclude-standard", "--", "src"],
    ):
        try:
            proc = subprocess.run(
                git_cmd,
                cwd=str(worktree_path),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    rel = line.strip().replace("\\", "/").lstrip("/")
                    if rel.startswith("src/") and rel.endswith(".py"):
                        candidate_rel_paths.add(rel)
        except Exception:
            pass

    for rel in sorted(candidate_rel_paths):
        fpath = (worktree_path / rel).resolve()
        if not fpath.exists() or not fpath.is_file() or not fpath.is_relative_to(worktree_path):
            continue
        source = fpath.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            return False, f"SyntaxError in {rel}: {exc}"

        numpy_aliases: set[str] = {"np", "numpy"}
        random_aliases: set[str] = {"random"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "numpy":
                        numpy_aliases.add(alias.asname or "numpy")
                    elif alias.name == "numpy.random":
                        return (
                            False,
                            f"Forbidden synthetic RNG import `numpy.random` in {rel}:{node.lineno}",
                        )
                    elif alias.name == "random":
                        random_aliases.add(alias.asname or "random")
            elif isinstance(node, ast.ImportFrom):
                if node.module in {"numpy.random", "numpy"}:
                    for alias in node.names:
                        if node.module == "numpy.random" or alias.name == "random":
                            return (
                                False,
                                f"Forbidden synthetic RNG import `{node.module}` "
                                f"in {rel}:{node.lineno}",
                            )
                elif node.module == "random":
                    for alias in node.names:
                        if alias.name in {"Random", "seed"}:
                            return (
                                False,
                                f"Forbidden synthetic RNG import `random.{alias.name}` "
                                f"in {rel}:{node.lineno}",
                            )
            elif isinstance(node, ast.Attribute):
                if (
                    node.attr == "random"
                    and isinstance(node.value, ast.Name)
                    and node.value.id in numpy_aliases
                ):
                    return (
                        False,
                        f"Forbidden synthetic RNG call `{node.value.id}.random` "
                        f"in {rel}:{node.lineno}",
                    )
                if (
                    node.attr == "seed"
                    and isinstance(node.value, ast.Name)
                    and node.value.id in random_aliases
                ):
                    return (
                        False,
                        f"Forbidden synthetic RNG call `{node.value.id}.seed` "
                        f"in {rel}:{node.lineno}",
                    )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "Random":
                    return (
                        False,
                        f"Forbidden synthetic RNG call `Random(...)` in {rel}:{node.lineno}",
                    )
                if isinstance(node.func, ast.Attribute) and node.func.attr == "Random":
                    return (
                        False,
                        f"Forbidden synthetic RNG call `*.Random(...)` in {rel}:{node.lineno}",
                    )

    # Diff check on added lines under src/
    try:
        diff_proc = subprocess.run(
            ["git", "diff", "-U0", "HEAD", "--", "src"],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if diff_proc.returncode == 0 and diff_proc.stdout:
            for line in diff_proc.stdout.splitlines():
                if line.startswith("+") and not line.startswith("+++"):
                    for pat in _SYNTHETIC_RNG_PATTERNS:
                        if pat.search(line):
                            snippet = line[1:].strip()[:120]
                            return False, f"Forbidden synthetic RNG in src/ diff: {snippet}"
    except Exception:
        pass

    return True, None


_FORGE_IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
)
_FORGE_BLOCKED_CMD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgit\s+(?:push|remote|merge)\b", re.IGNORECASE),
    re.compile(r"\bgit\s+(?:checkout|switch)\s+main\b", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\s+/($|\s)", re.IGNORECASE),
    re.compile(r"\b(?:sudo|curl|wget)\b", re.IGNORECASE),
)
_SHELL_META_CHARS = ("|", ";", "&&", "||", ">", "<", "$(", "`")


def _resolve_worktree_file_path(worktree_path: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `worktree_path`, rejecting escapes and `.git`."""
    wt_root = worktree_path.resolve()
    rel_str = str(rel_path or "").strip().replace("\\", "/").lstrip("/")
    if not rel_str:
        raise ValueError("Empty path is not allowed.")
    dest = (wt_root / rel_str).resolve()
    if not dest.is_relative_to(wt_root):
        raise ValueError(f"Blocked unsafe path outside worktree: {rel_path}")
    rel_parts = dest.relative_to(wt_root).parts
    if not rel_parts or ".git" in rel_parts:
        raise ValueError(f"Blocked unsafe .git or root path: {rel_path}")
    return dest


def prepare_forge_worktree(
    *,
    worktree_path: Path,
    branch: str,
    repo_root: Path | None = None,
    reset_worktree: bool = True,
) -> tuple[bool, str, str]:
    """Create or reset the isolated git worktree on `branch` branched from `main`/`HEAD`."""
    root = (repo_root or _repo_root()).resolve()
    base_ref = "main"
    chk = subprocess.run(
        ["git", "rev-parse", "--verify", "main"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    if chk.returncode != 0:
        base_ref = "HEAD"

    if not worktree_path.exists():
        worktree_path.parent.mkdir(parents=True, exist_ok=True)
        wt_add = subprocess.run(
            ["git", "worktree", "add", "-B", branch, str(worktree_path), base_ref],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if wt_add.returncode != 0:
            err_tail = _concise_output(wt_add.stdout, wt_add.stderr)
            return False, base_ref, f"git worktree add failed: {err_tail}"
        return True, base_ref, ""

    if reset_worktree:
        wt_chk = subprocess.run(
            ["git", "rev-parse", "--verify", base_ref],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        wt_base = base_ref if wt_chk.returncode == 0 else "HEAD"
        for prep_cmd in (
            ["git", "reset", "--hard", "HEAD"],
            ["git", "clean", "-fd"],
            ["git", "checkout", "-B", branch, wt_base],
        ):
            prep_proc = subprocess.run(
                prep_cmd,
                cwd=str(worktree_path),
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if prep_proc.returncode != 0:
                return (
                    False,
                    wt_base,
                    f"{' '.join(prep_cmd)} failed: "
                    f"{_concise_output(prep_proc.stdout, prep_proc.stderr)}",
                )
        return True, wt_base, ""

    wt_chk = subprocess.run(
        ["git", "rev-parse", "--verify", base_ref],
        cwd=str(worktree_path),
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    return True, (base_ref if wt_chk.returncode == 0 else "HEAD"), ""


def _apply_forge_structured_edits(
    worktree_path: Path,
    artifact: Mapping[str, Any],
) -> tuple[list[str], str | None]:
    """Deterministically apply structured `files` and `edits` from Forge JSON into worktree."""
    touched_files: list[str] = []
    if not isinstance(artifact, Mapping):
        return touched_files, None

    files_val = artifact.get("files")
    if isinstance(files_val, Mapping):
        for rel_path, content in files_val.items():
            rel_str = str(rel_path or "").strip().replace("\\", "/").lstrip("/")
            if not rel_str:
                continue
            try:
                dest = _resolve_worktree_file_path(worktree_path, rel_str)
            except ValueError as exc:
                return touched_files, str(exc)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")
            touched_files.append(rel_str)
    elif isinstance(files_val, Sequence) and not isinstance(files_val, (str, bytes)):
        for entry in files_val:
            if not isinstance(entry, Mapping):
                continue
            rel_str = str(entry.get("path") or "").strip().replace("\\", "/").lstrip("/")
            if not rel_str or "content" not in entry:
                continue
            try:
                dest = _resolve_worktree_file_path(worktree_path, rel_str)
            except ValueError as exc:
                return touched_files, str(exc)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(entry["content"]), encoding="utf-8")
            touched_files.append(rel_str)

    edits_val = artifact.get("edits")
    if isinstance(edits_val, Sequence) and not isinstance(edits_val, (str, bytes)):
        for idx, edit in enumerate(edits_val):
            if not isinstance(edit, Mapping):
                continue
            rel_str = (
                str(edit.get("path") or edit.get("file") or "")
                .strip()
                .replace("\\", "/")
                .lstrip("/")
            )
            if not rel_str:
                continue
            try:
                dest = _resolve_worktree_file_path(worktree_path, rel_str)
            except ValueError as exc:
                return touched_files, str(exc)
            if "content" in edit and edit.get("old_text") is None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(str(edit["content"]), encoding="utf-8")
                touched_files.append(rel_str)
                continue
            old_text = edit.get("old_text")
            if old_text is None:
                old_text = edit.get("old")
            if old_text is None:
                old_text = edit.get("search")
            if old_text is None:
                old_text = edit.get("target")
            new_text = edit.get("new_text")
            if new_text is None:
                new_text = edit.get("new")
            if new_text is None:
                new_text = edit.get("replace")
            if new_text is None:
                new_text = edit.get("replacement")
            if old_text is None or new_text is None:
                return (
                    touched_files,
                    f"Invalid edit entry #{idx} for {rel_str}: missing old_text/new_text.",
                )
            if not dest.exists() or not dest.is_file():
                return touched_files, f"Edit target does not exist: {rel_str}"
            current = dest.read_text(encoding="utf-8")
            old_str = str(old_text)
            occurrences = current.count(old_str)
            if occurrences == 0:
                return touched_files, f"Edit old_text not found in {rel_str} (edit #{idx})."
            if occurrences > 1 and not bool(edit.get("replace_all")):
                return (
                    touched_files,
                    f"Edit old_text matched {occurrences} times in {rel_str} (edit #{idx}); "
                    "provide more context.",
                )
            updated = current.replace(old_str, str(new_text), -1 if edit.get("replace_all") else 1)
            dest.write_text(updated, encoding="utf-8")
            touched_files.append(rel_str)

    return touched_files, None


def _collect_worktree_touched_py(worktree_path: Path, explicit_files: Sequence[str]) -> list[str]:
    """Collect modified/untracked `.py` paths in `worktree_path` for ruff formatting."""
    seen: dict[str, None] = {}
    for rel in explicit_files:
        norm = str(rel or "").strip().replace("\\", "/").lstrip("/")
        if norm.endswith(".py") and (worktree_path / norm).exists():
            seen[norm] = None
    for git_cmd in (
        ["git", "diff", "--name-only", "HEAD"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ):
        try:
            proc = subprocess.run(
                git_cmd,
                cwd=str(worktree_path),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    norm = line.strip().replace("\\", "/").lstrip("/")
                    if norm.endswith(".py") and (worktree_path / norm).exists():
                        seen[norm] = None
        except Exception:
            pass
    return list(seen.keys())


def _execute_forge_sandbox_tool(
    *,
    name: str,
    args: Mapping[str, Any],
    worktree_path: Path,
    repo_root: Path,
    touched_files: list[str],
) -> dict[str, Any]:
    """Execute one #8 Forge sandbox tool call scoped strictly to `worktree_path`."""
    wt_root = worktree_path.resolve()
    tool = (name or "").strip()

    if tool == "list_files":
        subdir = str(args.get("subdir") or "").strip().replace("\\", "/").lstrip("/")
        glob_pat = str(args.get("glob_pattern") or "").strip()
        max_items = max(1, min(500, int(args.get("limit") or 300)))
        try:
            base_dir = _resolve_worktree_file_path(wt_root, subdir) if subdir else wt_root
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not base_dir.exists() or not base_dir.is_dir():
            return {"ok": False, "error": f"Directory not found: {subdir or '.'}"}
        results: list[str] = []
        total_matched = 0
        for dirpath, dirnames, filenames in os.walk(base_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in _FORGE_IGNORED_DIRS)
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                rel = fpath.relative_to(wt_root).as_posix()
                if glob_pat and not Path(fname).match(glob_pat) and not Path(rel).match(glob_pat):
                    continue
                total_matched += 1
                if len(results) < max_items:
                    results.append(rel)
        return {
            "ok": True,
            "files": results,
            "count": len(results),
            "total_matched": total_matched,
            "truncated": total_matched > len(results),
        }

    if tool == "read_file":
        rel_path = str(args.get("path") or "")
        try:
            fpath = _resolve_worktree_file_path(wt_root, rel_path)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not fpath.exists() or not fpath.is_file():
            return {"ok": False, "error": f"File not found: {rel_path}"}
        all_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(all_lines)
        start_line = max(1, int(args.get("start_line") or 1))
        requested_end = int(args.get("end_line") or (start_line + 499))
        end_line = max(start_line, min(start_line + 499, requested_end))
        selected = all_lines[start_line - 1 : end_line]
        actual_end = min(end_line, total_lines)
        content = "\n".join(f"{start_line + idx}: {line}" for idx, line in enumerate(selected))
        char_truncated = False
        if len(content) > 32_000:
            content = content[:32_000] + "\n...[truncated]"
            char_truncated = True
        has_more = actual_end < total_lines
        return {
            "ok": True,
            "path": fpath.relative_to(wt_root).as_posix(),
            "total_lines": total_lines,
            "start_line": start_line,
            "end_line": actual_end,
            "lines_returned": len(selected),
            "has_more": has_more,
            "next_start_line": actual_end + 1 if has_more else None,
            "truncated": char_truncated,
            "content": content,
        }

    if tool == "write_file":
        rel_path = str(args.get("path") or "")
        if "content" not in args:
            return {"ok": False, "error": "Missing required parameter: content"}
        try:
            fpath = _resolve_worktree_file_path(wt_root, rel_path)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(str(args["content"]), encoding="utf-8")
        norm_rel = fpath.relative_to(wt_root).as_posix()
        if norm_rel not in touched_files:
            touched_files.append(norm_rel)
        return {"ok": True, "path": norm_rel, "bytes_written": fpath.stat().st_size}

    if tool == "edit_file":
        rel_path = str(args.get("path") or "")
        if "old_text" not in args or "new_text" not in args:
            return {"ok": False, "error": "Missing required parameters: old_text and new_text"}
        try:
            fpath = _resolve_worktree_file_path(wt_root, rel_path)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if not fpath.exists() or not fpath.is_file():
            return {"ok": False, "error": f"File not found: {rel_path}"}
        current = fpath.read_text(encoding="utf-8")
        old_text = str(args["old_text"])
        new_text = str(args["new_text"])
        count = current.count(old_text)
        if count == 0:
            return {"ok": False, "error": f"old_text not found in {rel_path}"}
        if count > 1:
            return {
                "ok": False,
                "error": f"old_text matched {count} times in {rel_path}; provide more context.",
            }
        fpath.write_text(current.replace(old_text, new_text, 1), encoding="utf-8")
        norm_rel = fpath.relative_to(wt_root).as_posix()
        if norm_rel not in touched_files:
            touched_files.append(norm_rel)
        return {"ok": True, "path": norm_rel}

    if tool == "run_command":
        raw_cmd = str(args.get("command") or "").strip()
        if not raw_cmd:
            return {"ok": False, "error": "Empty command."}
        for pat in _FORGE_BLOCKED_CMD_PATTERNS:
            if pat.search(raw_cmd):
                return {"ok": False, "error": f"Blocked unsafe command in Forge sandbox: {raw_cmd}"}
        timeout_s = max(5, min(120, int(args.get("timeout_seconds") or 120)))
        env = dict(os.environ)
        venv_paths = [
            str(p)
            for base in (wt_root, repo_root.resolve())
            for p in (base / ".venv" / "bin", base / ".venv" / "Scripts")
            if p.exists()
        ]
        if venv_paths:
            env["PATH"] = os.pathsep.join([*venv_paths, env.get("PATH", "")])
        try:
            use_shell = any(tok in raw_cmd for tok in _SHELL_META_CHARS)
            if not use_shell:
                argv = shlex.split(raw_cmd)
                if not argv:
                    return {"ok": False, "error": "Empty command."}
                head = argv[0].lower()
                if head in {"pytest", "ruff"}:
                    argv = [*_resolve_venv_tool(wt_root, repo_root, head), *argv[1:]]
                elif head in {"python", "python3"}:
                    argv = [*_resolve_venv_tool(wt_root, repo_root, "python"), *argv[1:]]
                    if argv[0:2] == [sys.executable, "-m"]:
                        argv = [sys.executable, *argv[3:]]
                proc = subprocess.run(
                    argv,
                    cwd=str(wt_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_s),
                    check=False,
                )
            else:
                proc = subprocess.run(
                    raw_cmd,
                    cwd=str(wt_root),
                    env=env,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_s),
                    check=False,
                )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "output": _concise_output(proc.stdout, proc.stderr, max_chars=4000),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Command timed out after {timeout_s}s: {raw_cmd}"}
        except Exception as exc:
            return {"ok": False, "error": f"Command execution failed: {exc}"}

    return {"ok": False, "error": f"Unknown Forge sandbox tool: {tool!r}"}


_DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_DIFF_SESSION_STR_RE = re.compile(r"\b(\d{2}:\d{2}\s*-\s*\d{2}:\d{2})\b")
_HARDCODED_MINUTE_RANGE_RE = re.compile(
    r"\b(\d{1,2})\s*\*\s*60(?:\s*\+\s*(\d{1,2}))?\s*<=\s*\w+\s*<\s*"
    r"(\d{1,2})\s*\*\s*60(?:\s*\+\s*(\d{1,2}))?\b"
)
_HARDCODED_TS_HOUR_RE = re.compile(r"\.ts\.hour\s*(?:<|<=|>|>=)\s*(\d{1,2})\b")
_FLAT_CUTOFF_TEXT_RE = re.compile(
    r"(?:\b(?:flat(?:[\s_-]*(?:cutoff|utc))?|flatten|cutoff)\b[^.\n]{0,30}?\b(\d{2}:\d{2})\b"
    r"|\b(\d{2}:\d{2})\s*(?:UTC\s*)?(?:flat(?:[\s_-]*(?:cutoff|utc))?|flatten|cutoff)\b)",
    re.IGNORECASE,
)
_FLAT_CUTOFF_REASON_RE = re.compile(r"FLAT_CUTOFF_(\d{2})(\d{2})\b")


def _extract_flat_cutoff_str(
    strategy_spec: Mapping[str, Any],
    effective_spec: str = "",
) -> str | None:
    """Resolve explicit flat cutoff HH:MM, prioritizing counter_proposal over raw spec_json."""
    counter_blob = str(strategy_spec.get("counter_proposal") or "")
    if counter_blob:
        for match in _FLAT_CUTOFF_TEXT_RE.finditer(counter_blob):
            candidate = (match.group(1) or match.group(2) or "").strip()
            if _parse_hhmm(candidate) is not None:
                return candidate
    for key in ("flat_cutoff_utc", "flat_cutoff"):
        raw = str(strategy_spec.get(key) or "").upper().replace("UTC", "").strip()
        if _parse_hhmm(raw) is not None:
            return raw
    for blob in (
        str(strategy_spec.get("exit_rule") or ""),
        str(effective_spec or ""),
    ):
        for match in _FLAT_CUTOFF_TEXT_RE.finditer(blob):
            candidate = (match.group(1) or match.group(2) or "").strip()
            if _parse_hhmm(candidate) is not None:
                return candidate
    return None


def _apply_counter_proposal_overrides(
    spec: dict[str, Any],
    counter_text: str,
) -> dict[str, Any]:
    """Overwrite conflicting spec_json fields with explicit Nova counter_proposal constraints."""
    text = (counter_text or "").strip()
    if not text:
        return spec

    spec["counter_proposal"] = text

    for match in _FLAT_CUTOFF_TEXT_RE.finditer(text):
        candidate = (match.group(1) or match.group(2) or "").strip()
        if _parse_hhmm(candidate) is not None:
            spec["flat_cutoff_utc"] = candidate
            spec["flat_cutoff"] = f"{candidate} UTC"
            break

    sess_match = _SESSION_WINDOW_RE.search(text)
    if sess_match:
        normalized_sess = _normalize_session_window(sess_match.group(1))
        s_utc, e_utc = parse_session_window_bounds(normalized_sess)
        if _parse_hhmm(s_utc) is not None and _parse_hhmm(e_utc) is not None:
            spec["session_window"] = normalized_sess
            spec["session_utc"] = normalized_sess
            spec["session_start_utc"] = s_utc
            spec["session_end_utc"] = e_utc
    elif re.search(r"\b(?:session|entry|window)\b", text, re.IGNORECASE):
        bare_sess = _DIFF_SESSION_STR_RE.search(text)
        if bare_sess:
            normalized_sess = _normalize_session_window(bare_sess.group(1))
            s_utc, e_utc = parse_session_window_bounds(normalized_sess)
            if _parse_hhmm(s_utc) is not None and _parse_hhmm(e_utc) is not None:
                spec["session_window"] = normalized_sess
                spec["session_utc"] = normalized_sess
                spec["session_start_utc"] = s_utc
                spec["session_end_utc"] = e_utc

    tf_match = _TIMEFRAME_RE.search(text)
    if tf_match:
        spec["timeframe"] = tf_match.group(1).lower()

    for rr_pat in _RR_PATTERNS:
        rr_match = rr_pat.search(text)
        if rr_match:
            try:
                rr_val = round(float(rr_match.group(1)), 2)
            except (TypeError, ValueError):
                continue
            if rr_val > 0:
                spec["rr_ratio"] = rr_val
                spec["rr_target"] = rr_val
            break

    return spec


def _collect_added_src_diff(
    worktree_path: Path,
    base_ref: str,
    touched_files: Sequence[str] | None = None,
) -> tuple[dict[str, list[tuple[int, str]]], set[str]]:
    """Collect added `(line_no, text)` lines and modified/untracked file paths under `src/`."""
    added_lines: dict[str, list[tuple[int, str]]] = {}
    candidate_files: set[str] = set()

    for item in touched_files or ():
        rel = str(item or "").strip().replace("\\", "/").lstrip("/")
        if rel.startswith("src/") and rel.endswith(".py"):
            candidate_files.add(rel)

    diff_cmds: list[list[str]] = [["git", "diff", "-U0", "HEAD", "--", "src"]]
    if base_ref and base_ref != "HEAD":
        diff_cmds.insert(0, ["git", "diff", "-U0", base_ref, "--", "src"])

    seen_lines: set[tuple[str, int, str]] = set()
    for diff_cmd in diff_cmds:
        try:
            proc = subprocess.run(
                diff_cmd,
                cwd=str(worktree_path),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout:
                continue
            cur_file: str | None = None
            cur_line = 0
            for raw_line in proc.stdout.splitlines():
                if raw_line.startswith("+++ b/"):
                    rel = raw_line[6:].strip().replace("\\", "/")
                    cur_file = rel if rel.startswith("src/") and rel.endswith(".py") else None
                    if cur_file:
                        candidate_files.add(cur_file)
                elif raw_line.startswith("@@ "):
                    m = _DIFF_HUNK_RE.match(raw_line)
                    if m:
                        cur_line = int(m.group(1))
                elif raw_line.startswith("+") and not raw_line.startswith("+++"):
                    if cur_file:
                        text = raw_line[1:]
                        key = (cur_file, cur_line, text)
                        if key not in seen_lines:
                            seen_lines.add(key)
                            added_lines.setdefault(cur_file, []).append((cur_line, text))
                    cur_line += 1
        except Exception:
            pass

    try:
        untracked_proc = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "src"],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if untracked_proc.returncode == 0:
            for line in (untracked_proc.stdout or "").splitlines():
                rel = line.strip().replace("\\", "/").lstrip("/")
                if rel.startswith("src/") and rel.endswith(".py"):
                    candidate_files.add(rel)
    except Exception:
        pass

    for rel in sorted(candidate_files):
        if rel not in added_lines:
            fpath = (worktree_path / rel).resolve()
            if fpath.exists() and fpath.is_file() and fpath.is_relative_to(worktree_path):
                if rel in {
                    str(x or "").strip().replace("\\", "/").lstrip("/")
                    for x in (touched_files or ())
                }:
                    lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
                    added_lines[rel] = [(idx + 1, ln) for idx, ln in enumerate(lines)]

    return added_lines, candidate_files


def _ast_literal_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    return None


def _load_base_src_ast(
    worktree_path: Path,
    base_ref: str,
    rel: str,
) -> ast.Module | None:
    """Load and parse `rel` from `base_ref` in `worktree_path`, returning None for new files."""
    if not base_ref:
        return None
    try:
        proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return ast.parse(proc.stdout, filename=rel)
    except Exception:
        pass
    return None


def _extract_archetype_dict_entries(
    tree: ast.Module,
) -> dict[str, ast.Dict]:
    """Return mapping `{archetype_key: value_dict_node}` from `STRATEGY_ARCHETYPES`."""
    entries: dict[str, ast.Dict] = {}
    for node in tree.body:
        dict_node: ast.AST | None = None
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "STRATEGY_ARCHETYPES"
        ):
            dict_node = node.value
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "STRATEGY_ARCHETYPES"
        ):
            dict_node = node.value
        if isinstance(dict_node, ast.Dict):
            for k_node, v_node in zip(dict_node.keys, dict_node.values, strict=False):
                key_val = _ast_literal_value(k_node)
                if isinstance(key_val, str) and isinstance(v_node, ast.Dict):
                    entries[key_val] = v_node
    return entries


def _collect_new_stmt_lines(
    stmt: ast.stmt,
    base_stmt_dumps: set[str],
    added_line_nums: set[int],
    *,
    other_archetypes: set[str],
) -> set[int]:
    """Collect added line numbers belonging only to semantically new/changed AST statements."""
    if ast.dump(stmt) in base_stmt_dumps:
        return set()

    if isinstance(stmt, ast.If):
        test_literals = {
            val
            for n in ast.walk(stmt.test)
            if isinstance(val := _ast_literal_value(n), str)
        }
        if test_literals & other_archetypes:
            # Skip pre-existing/unrelated archetype branches (check only orelse chain).
            collected: set[int] = set()
            for child in stmt.orelse:
                collected |= _collect_new_stmt_lines(
                    child,
                    base_stmt_dumps,
                    added_line_nums,
                    other_archetypes=other_archetypes,
                )
            return collected

    compound_children: list[ast.stmt] = []
    if isinstance(stmt, ast.If):
        compound_children = [*stmt.body, *stmt.orelse]
    elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        compound_children = [*stmt.body, *stmt.orelse]
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        compound_children = list(stmt.body)
    elif isinstance(stmt, ast.Try):
        compound_children = [
            *stmt.body,
            *[s for h in stmt.handlers for s in h.body],
            *stmt.orelse,
            *stmt.finalbody,
        ]

    if compound_children:
        first_child_ln = min(c.lineno for c in compound_children)
        header_lines = {
            ln for ln in range(stmt.lineno, first_child_ln) if ln in added_line_nums
        }
        for child in compound_children:
            header_lines |= _collect_new_stmt_lines(
                child,
                base_stmt_dumps,
                added_line_nums,
                other_archetypes=other_archetypes,
            )
        return header_lines

    end_ln = getattr(stmt, "end_lineno", stmt.lineno)
    return {ln for ln in range(stmt.lineno, end_ln + 1) if ln in added_line_nums}


def check_spec_driven_strategy_compliance(
    worktree_path: Path,
    *,
    strategy_spec: Mapping[str, Any] | None = None,
    base_ref: str = "HEAD",
    touched_files: Sequence[str] | None = None,
) -> tuple[bool, str | None]:
    """Verify #8 Forge diff/AST honors `spec_json` & counter-constraints for target archetype."""
    if not strategy_spec:
        return True, None

    archetype = str(strategy_spec.get("archetype") or "").strip().lower()
    expected_tf = str(strategy_spec.get("timeframe") or "").strip().lower()
    expected_session = str(strategy_spec.get("session_window") or "").strip()
    start_str = str(strategy_spec.get("session_start_utc") or "").strip()
    end_str = str(strategy_spec.get("session_end_utc") or "").strip()
    if (not start_str or not end_str) and expected_session:
        start_str, end_str = parse_session_window_bounds(expected_session)
    exp_start_min = _parse_hhmm(start_str)
    exp_end_min = _parse_hhmm(end_str)
    exp_cutoff_str = _extract_flat_cutoff_str(strategy_spec)
    exp_cutoff_min = _parse_hhmm(exp_cutoff_str) if exp_cutoff_str else None
    try:
        exp_rr = float(strategy_spec.get("rr_ratio") or strategy_spec.get("rr_target") or 0.0)
    except (TypeError, ValueError):
        exp_rr = 0.0

    added_lines, candidate_files = _collect_added_src_diff(
        worktree_path,
        base_ref=base_ref,
        touched_files=touched_files,
    )
    if not added_lines and not candidate_files:
        return True, None

    for rel in sorted(candidate_files):
        fpath = (worktree_path / rel).resolve()
        if not fpath.exists() or not fpath.is_file() or not fpath.is_relative_to(worktree_path):
            continue
        source = fpath.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            return False, f"SyntaxError in {rel}: {exc}"

        base_tree = _load_base_src_ast(worktree_path, base_ref, rel)
        added_line_map = dict(added_lines.get(rel, ()))
        added_line_nums = set(added_line_map.keys())
        all_lines = source.splitlines()

        arch_entries = _extract_archetype_dict_entries(tree)
        base_arch_entries = _extract_archetype_dict_entries(base_tree) if base_tree else {}
        other_archetypes = {
            k for k in (set(arch_entries) | set(base_arch_entries)) if k != archetype
        }

        # 1. Inspect target archetype entry in STRATEGY_ARCHETYPES (ignore all other entries)
        scoped_line_nums: set[int] = set()
        if archetype and archetype in arch_entries:
            v_node = arch_entries[archetype]
            entry_map = {
                _ast_literal_value(ek): _ast_literal_value(ev)
                for ek, ev in zip(v_node.keys, v_node.values, strict=False)
            }
            sw = entry_map.get("session_window")
            if isinstance(sw, str) and exp_start_min is not None and exp_end_min is not None:
                s_str, e_str = parse_session_window_bounds(sw)
                if (_parse_hhmm(s_str), _parse_hhmm(e_str)) != (exp_start_min, exp_end_min):
                    return (
                        False,
                        f"Spec compliance failed in {rel}: STRATEGY_ARCHETYPES"
                        f"[{archetype!r}]['session_window']={sw!r} != {expected_session!r}.",
                    )
            fc = entry_map.get("flat_cutoff")
            if isinstance(fc, str) and exp_cutoff_min is not None:
                fc_clean = fc.upper().replace("UTC", "").strip()
                if _parse_hhmm(fc_clean) != exp_cutoff_min:
                    return (
                        False,
                        f"Spec compliance failed in {rel}: STRATEGY_ARCHETYPES"
                        f"[{archetype!r}]['flat_cutoff']={fc!r} != {exp_cutoff_str!r}.",
                    )
            tf = entry_map.get("timeframe")
            if isinstance(tf, str) and expected_tf and tf.strip().lower() != expected_tf:
                return (
                    False,
                    f"Spec compliance failed in {rel}: STRATEGY_ARCHETYPES"
                    f"[{archetype!r}]['timeframe']={tf!r} != {expected_tf!r}.",
                )
            min_rr = entry_map.get("min_rr")
            if (
                isinstance(min_rr, (int, float))
                and exp_rr > 0
                and float(min_rr) > exp_rr + 1e-9
            ):
                return (
                    False,
                    f"Spec compliance failed in {rel}: STRATEGY_ARCHETYPES"
                    f"[{archetype!r}]['min_rr']={min_rr} > spec rr={exp_rr}.",
                )
            v_end = getattr(v_node, "end_lineno", v_node.lineno)
            scoped_line_nums |= {
                ln for ln in range(v_node.lineno, v_end + 1) if ln in added_line_nums
            }

        # 2. Scope function and statement checks strictly to target archetype / new code
        scoped_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        if base_tree is None:
            scoped_line_nums |= added_line_nums or set(range(1, len(all_lines) + 1))
            scoped_funcs = [
                n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
        else:
            base_funcs = {
                n.name: n
                for n in base_tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            base_top_dumps = {ast.dump(n) for n in base_tree.body}
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_end = getattr(node, "end_lineno", node.lineno)
                    if node.name not in base_funcs:
                        scoped_funcs.append(node)
                        scoped_line_nums |= {
                            ln for ln in range(node.lineno, fn_end + 1) if ln in added_line_nums
                        }
                    else:
                        base_fn = base_funcs[node.name]
                        if ast.dump(node) == ast.dump(base_fn):
                            continue
                        base_stmt_dumps = {
                            ast.dump(s) for s in ast.walk(base_fn) if isinstance(s, ast.stmt)
                        }
                        for child_stmt in node.body:
                            scoped_line_nums |= _collect_new_stmt_lines(
                                child_stmt,
                                base_stmt_dumps,
                                added_line_nums,
                                other_archetypes=other_archetypes,
                            )
                        scoped_funcs.append(node)
                elif ast.dump(node) not in base_top_dumps:
                    # Top-level changed non-STRATEGY_ARCHETYPES statement (e.g. new constants)
                    is_arch_assign = (
                        isinstance(node, ast.AnnAssign)
                        and isinstance(node.target, ast.Name)
                        and node.target.id == "STRATEGY_ARCHETYPES"
                    ) or (
                        isinstance(node, ast.Assign)
                        and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)
                        and node.targets[0].id == "STRATEGY_ARCHETYPES"
                    )
                    if not is_arch_assign:
                        n_end = getattr(node, "end_lineno", node.lineno)
                        scoped_line_nums |= {
                            ln for ln in range(node.lineno, n_end + 1) if ln in added_line_nums
                        }

        # 3. Check scoped added lines for copied hardcoded session windows / cutoffs
        for line_no in sorted(scoped_line_nums):
            raw_text = added_line_map.get(line_no)
            if raw_text is None and 1 <= line_no <= len(all_lines):
                raw_text = all_lines[line_no - 1]
            if not raw_text:
                continue
            stripped = raw_text.strip()
            if not stripped or stripped.startswith("#"):
                continue

            if exp_start_min is not None and exp_end_min is not None:
                for m in _DIFF_SESSION_STR_RE.finditer(raw_text):
                    s_raw, e_raw = [p.strip() for p in m.group(1).split("-", 1)]
                    s_min = _parse_hhmm(s_raw)
                    e_min = _parse_hhmm(e_raw)
                    if (
                        s_min is not None
                        and e_min is not None
                        and (s_min, e_min) != (exp_start_min, exp_end_min)
                    ):
                        return (
                            False,
                            f"Spec compliance failed in {rel}:{line_no}: added session window "
                            f"{m.group(1)!r} does not match spec session {expected_session!r}.",
                        )

                for m in _HARDCODED_MINUTE_RANGE_RE.finditer(raw_text):
                    s_min = int(m.group(1)) * 60 + int(m.group(2) or 0)
                    e_min = int(m.group(3)) * 60 + int(m.group(4) or 0)
                    if (s_min, e_min) != (exp_start_min, exp_end_min):
                        return (
                            False,
                            f"Spec compliance failed in {rel}:{line_no}: hardcoded session bounds "
                            f"{s_min // 60:02d}:{s_min % 60:02d}-"
                            f"{e_min // 60:02d}:{e_min % 60:02d} do not match spec session "
                            f"{expected_session!r}; parse session_window dynamically.",
                        )

                allowed_hours = {exp_start_min // 60, exp_end_min // 60}
                if exp_cutoff_min is not None:
                    allowed_hours.add(exp_cutoff_min // 60)
                for m in _HARDCODED_TS_HOUR_RE.finditer(raw_text):
                    hr = int(m.group(1))
                    if hr not in allowed_hours:
                        return (
                            False,
                            f"Spec compliance failed in {rel}:{line_no}: hardcoded `.ts.hour` "
                            f"threshold {hr} is outside spec session {expected_session!r}.",
                        )

            if exp_cutoff_min is not None:
                for m in _FLAT_CUTOFF_REASON_RE.finditer(raw_text):
                    found_min = int(m.group(1)) * 60 + int(m.group(2))
                    if found_min != exp_cutoff_min:
                        return (
                            False,
                            f"Spec compliance failed in {rel}:{line_no}: hardcoded cutoff "
                            f"FLAT_CUTOFF_{m.group(1)}{m.group(2)} conflicts with spec flat "
                            f"cutoff {exp_cutoff_str} UTC.",
                        )
                if "flat_cutoff" in raw_text.lower():
                    for hhmm in re.findall(r"\b(\d{2}:\d{2})\b", raw_text):
                        found_min = _parse_hhmm(hhmm)
                        if found_min is not None and found_min != exp_cutoff_min:
                            return (
                                False,
                                f"Spec compliance failed in {rel}:{line_no}: flat_cutoff {hhmm!r} "
                                f"conflicts with spec flat cutoff {exp_cutoff_str!r}.",
                            )
                if exp_cutoff_min != (20 * 60 + 45) and (
                    re.search(r"\b20\s*\*\s*60\s*\+\s*45\b", raw_text)
                    or '"20:45' in raw_text
                    or "'20:45" in raw_text
                    or re.search(r"\b1245\b", raw_text)
                ):
                    return (
                        False,
                        f"Spec compliance failed in {rel}:{line_no}: hardcoded 20:45 cutoff "
                        f"conflicts with spec flat cutoff {exp_cutoff_str} UTC.",
                    )

        # 4. AST signature & load_xau_bars checks scoped strictly to new/changed calls
        for node in scoped_funcs:
            is_new_fn = base_tree is None or node.name not in {
                n.name
                for n in base_tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if is_new_fn and node.name.startswith(("_simulate_", "simulate_")):
                arg_names = {
                    a.arg
                    for a in (
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    )
                }
                if "rr_target" in arg_names and not ({"session_window", "params"} & arg_names):
                    return (
                        False,
                        f"Spec compliance failed in {rel}:{node.lineno}: simulator "
                        f"`{node.name}` must accept `session_window` or `params`.",
                    )
            if expected_tf in {"5m", "15m"}:
                for inner in ast.walk(node):
                    if (
                        isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Name)
                        and inner.func.id == "load_xau_bars"
                        and (is_new_fn or inner.lineno in scoped_line_nums)
                    ):
                        tf_arg: Any = None
                        if inner.args:
                            tf_arg = _ast_literal_value(inner.args[0])
                        for kw in inner.keywords:
                            if kw.arg == "timeframe":
                                tf_arg = _ast_literal_value(kw.value)
                        if isinstance(tf_arg, str) and tf_arg.strip().lower() != expected_tf:
                            return (
                                False,
                                f"Spec compliance failed in {rel}:{inner.lineno}: "
                                f"load_xau_bars({tf_arg!r}) contradicts spec timeframe "
                                f"{expected_tf!r}.",
                            )

    return True, None


def _resolve_forge_targeted_tests(
    worktree_path: Path,
    base_ref: str,
    explicit_files: Sequence[str] = (),
) -> list[str]:
    """Return targeted pytest targets: tests/test_xau_backtester.py + branch-changed tests."""
    targets: list[str] = []
    seen: set[str] = set()

    def _add_if_exists(rel: str) -> None:
        norm = str(rel or "").strip().replace("\\", "/").lstrip("/")
        if not norm or norm in seen:
            return
        candidate = (worktree_path / norm).resolve()
        if candidate.exists() and candidate.is_file() and candidate.is_relative_to(worktree_path):
            seen.add(norm)
            targets.append(norm)

    _add_if_exists("tests/test_xau_backtester.py")

    changed_tests: list[str] = []
    for item in explicit_files:
        norm = str(item or "").strip().replace("\\", "/").lstrip("/")
        if (
            norm.startswith("tests/")
            and Path(norm).name.startswith("test_")
            and norm.endswith(".py")
        ):
            changed_tests.append(norm)

    for git_cmd in (
        ["git", "diff", "--name-only", f"{base_ref}..HEAD", "--", "tests"],
        ["git", "diff", "--name-only", "HEAD", "--", "tests"],
        ["git", "ls-files", "--others", "--exclude-standard", "--", "tests"],
    ):
        try:
            proc = subprocess.run(
                git_cmd,
                cwd=str(worktree_path),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0:
                for line in (proc.stdout or "").splitlines():
                    norm = line.strip().replace("\\", "/").lstrip("/")
                    if (
                        norm.startswith("tests/")
                        and Path(norm).name.startswith("test_")
                        and norm.endswith(".py")
                    ):
                        changed_tests.append(norm)
        except Exception:
            pass

    for rel in sorted(set(changed_tests)):
        _add_if_exists(rel)

    return targets


def run_forge_worktree_checks(
    *,
    target_repo: str | None = None,
    branch: str,
    artifact: Mapping[str, Any],
    attempt: int,
    repo_root: Path | None = None,
    department: str | None = None,
    repo_target: str | None = None,
    verify_cmd: str | None = None,
    reset_worktree: bool = True,
    strategy_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute #8 Forge sandbox guardrails, ruff, targeted pytest, and commit inside worktree."""
    del attempt
    root = (repo_root or _repo_root()).resolve()
    resolved_repo, worktree_path = resolve_forge_worktree(
        department=department,
        repo_target=repo_target or target_repo,
        repo_root=root,
    )

    prep_ok, base_ref, prep_err = prepare_forge_worktree(
        worktree_path=worktree_path,
        branch=branch,
        repo_root=root,
        reset_worktree=reset_worktree,
    )
    if not prep_ok:
        return {
            "passed": False,
            "output": prep_err,
            "worktree_path": str(worktree_path),
            "target_repo": resolved_repo,
            "branch": branch,
            "diff": "",
        }

    touched_files, edit_err = _apply_forge_structured_edits(worktree_path, artifact)
    if edit_err:
        return {
            "passed": False,
            "output": edit_err,
            "worktree_path": str(worktree_path),
            "target_repo": resolved_repo,
            "branch": branch,
            "diff": "",
        }

    rng_ok, rng_err = check_no_synthetic_rng(worktree_path, touched_files=touched_files)
    if not rng_ok:
        return {
            "passed": False,
            "output": rng_err or "Synthetic RNG blocked in src/.",
            "worktree_path": str(worktree_path),
            "target_repo": resolved_repo,
            "branch": branch,
            "diff": "",
        }

    spec_ok, spec_err = check_spec_driven_strategy_compliance(
        worktree_path,
        strategy_spec=strategy_spec,
        base_ref=base_ref,
        touched_files=touched_files,
    )
    if not spec_ok:
        return {
            "passed": False,
            "output": spec_err or "Spec-driven strategy compliance check failed.",
            "worktree_path": str(worktree_path),
            "target_repo": resolved_repo,
            "branch": branch,
            "diff": "",
        }

    ruff_bin = _resolve_venv_tool(worktree_path, root, "ruff")
    touched_py = _collect_worktree_touched_py(worktree_path, touched_files)
    if touched_py:
        subprocess.run(
            [*ruff_bin, "check", "--fix", *touched_py],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
        subprocess.run(
            [*ruff_bin, "format", *touched_py],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )

    ruff_cmd = [*ruff_bin, "check", "."]
    ruff_proc = subprocess.run(
        ruff_cmd,
        cwd=str(worktree_path),
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    if ruff_proc.returncode != 0:
        return {
            "passed": False,
            "output": f"ruff failed:\n{_concise_output(ruff_proc.stdout, ruff_proc.stderr)}",
            "worktree_path": str(worktree_path),
            "target_repo": resolved_repo,
            "branch": branch,
            "diff": "",
        }

    if verify_cmd and str(verify_cmd).strip():
        test_cmd = shlex.split(str(verify_cmd).strip())
    else:
        pytest_bin = _resolve_venv_tool(worktree_path, root, "pytest")
        targeted_tests = _resolve_forge_targeted_tests(
            worktree_path,
            base_ref=base_ref,
            explicit_files=touched_files,
        )
        test_cmd = [*pytest_bin, "-q", *targeted_tests] if targeted_tests else [*pytest_bin, "-q"]
    pytest_proc = subprocess.run(
        test_cmd,
        cwd=str(worktree_path),
        capture_output=True,
        text=True,
        timeout=180.0,
        check=False,
    )
    if pytest_proc.returncode != 0:
        return {
            "passed": False,
            "output": (
                f"verify rc={pytest_proc.returncode}\n"
                f"{_concise_output(pytest_proc.stdout, pytest_proc.stderr)}"
            ).strip(),
            "worktree_path": str(worktree_path),
            "target_repo": resolved_repo,
            "branch": branch,
            "diff": "",
        }

    # Commit inside worktree and assert git rev-list --count main..HEAD >= 1
    subprocess.run(
        ["git", "add", "-A"],
        cwd=str(worktree_path),
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    status_proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(worktree_path),
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    if (status_proc.stdout or "").strip():
        commit_proc = subprocess.run(
            ["git", "commit", "-m", f"feat(forge): implement {branch}"],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if commit_proc.returncode != 0:
            return {
                "passed": False,
                "output": (
                    f"git commit failed: "
                    f"{_concise_output(commit_proc.stdout, commit_proc.stderr)}"
                ),
                "worktree_path": str(worktree_path),
                "target_repo": resolved_repo,
                "branch": branch,
                "diff": "",
            }

    rev_count_proc = subprocess.run(
        ["git", "rev-list", "--count", f"{base_ref}..HEAD"],
        cwd=str(worktree_path),
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    try:
        commit_count = int((rev_count_proc.stdout or "").strip() or 0)
    except ValueError:
        commit_count = 0
    if rev_count_proc.returncode != 0 or commit_count < 1:
        return {
            "passed": False,
            "output": (
                f"Commit guard failed: no file changes committed in worktree "
                f"(git rev-list --count {base_ref}..HEAD = {commit_count} < 1). "
                "Use write_file/edit_file tools or return 'files': {'path': 'content'} in JSON."
            ),
            "worktree_path": str(worktree_path),
            "target_repo": resolved_repo,
            "branch": branch,
            "diff": "",
        }

    diff_proc = subprocess.run(
        ["git", "diff", f"{base_ref}..HEAD"],
        cwd=str(worktree_path),
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return {
        "passed": True,
        "output": (
            f"verify rc={pytest_proc.returncode} | commits_ahead={commit_count}\n"
            f"{_concise_output(pytest_proc.stdout, pytest_proc.stderr)}"
        ).strip(),
        "worktree_path": str(worktree_path),
        "target_repo": resolved_repo,
        "branch": branch,
        "commits_ahead": commit_count,
        "diff": (diff_proc.stdout or "")[:8000],
    }


_ORIGINAL_RUN_FORGE_WORKTREE_CHECKS = run_forge_worktree_checks


def stage_forge_merge_packet(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Store a staged Track B 3/4 merge packet for #0 Demon approval."""
    merge_id = str(packet.get("merge_id") or uuid4().hex[:12])
    stored = {**dict(packet), "merge_id": merge_id, "status": "PENDING_DEMON"}
    with _MERGE_PACKETS_LOCK:
        _STAGED_MERGE_PACKETS[merge_id] = stored
    return dict(stored)


def get_staged_forge_merge_packet(merge_id: str) -> dict[str, Any] | None:
    """Retrieve a staged Track B merge packet by merge_id."""
    key = (merge_id or "").strip()
    if not key:
        return None
    with _MERGE_PACKETS_LOCK:
        pkt = _STAGED_MERGE_PACKETS.get(key)
        return dict(pkt) if pkt is not None else None


def _default_merge_and_cleanup(
    *,
    branch_name: str,
    worktree_path: str | None,
    repo_root: Path | None = None,
    department: str | None = None,
    repo_target: str | None = None,
) -> tuple[bool, str, str]:
    root = (repo_root or _repo_root()).resolve()
    if worktree_path:
        wt = Path(worktree_path).resolve()
    else:
        _, wt = resolve_forge_worktree(
            department=department,
            repo_target=repo_target,
            repo_root=root,
        )

    if wt.exists():
        subprocess.run(
            ["git", "add", "-A"],
            cwd=str(wt),
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(wt),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if (status_proc.stdout or "").strip():
            subprocess.run(
                ["git", "commit", "-m", f"feat(forge): implement {branch_name}"],
                cwd=str(wt),
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )

    merge_proc = subprocess.run(
        ["git", "merge", "--no-ff", branch_name],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    if merge_proc.returncode != 0:
        err_msg = f"git merge failed: {merge_proc.stderr or merge_proc.stdout}"
        return False, err_msg, get_git_head_sha(root)

    if wt.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(wt)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    subprocess.run(
        ["git", "branch", "-D", branch_name],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return True, "Merged and cleaned up worktree.", get_git_head_sha(root)


def approve_and_merge_forge_packet(
    merge_id: str,
    *,
    db_pool: Any | None = None,
    ledger: Any | None = None,
    repo_root: Path | None = None,
    merge_runner: Any | None = None,
) -> dict[str, Any]:
    """Apply #0 Demon approval (3/4 quorum), merge exp/strat-* -> main, cleanup, enqueue #5."""
    pkt = get_staged_forge_merge_packet(merge_id)
    if pkt is None:
        return {"ok": False, "found": False, "error": f"Merge packet {merge_id!r} not found."}

    branch_name = str(pkt.get("branch_name") or "exp/sandbox")
    quorum = evaluate_merge_quorum(
        demon_approved=True,
        nova_approved=bool(pkt.get("nova_approved")),
        sylvie_approved=bool(pkt.get("sylvie_approved")),
        source_branch=branch_name,
        target_branch="main",
    )
    if not quorum.approved:
        return {
            "ok": False,
            "found": True,
            "approved": False,
            "reason": quorum.reason,
        }

    worktree_path = pkt.get("worktree_path")
    department = pkt.get("department")
    repo_target = pkt.get("repo_target")
    if merge_runner is not None:
        res = merge_runner(branch_name=branch_name, worktree_path=worktree_path)
        if isinstance(res, Mapping):
            merged = bool(res.get("merged", True))
            msg = str(res.get("message") or "Merged.")
            new_head = str(res.get("git_head") or get_git_head_sha(repo_root))
        else:
            merged = bool(res)
            msg = "Merged." if merged else "Merge failed."
            new_head = get_git_head_sha(repo_root)
    else:
        merged, msg, new_head = _default_merge_and_cleanup(
            branch_name=branch_name,
            worktree_path=str(worktree_path) if worktree_path else None,
            repo_root=repo_root,
            department=str(department) if department else None,
            repo_target=str(repo_target) if repo_target else None,
        )

    if not merged:
        return {"ok": False, "found": True, "merged": False, "error": msg}

    # Enqueue #5 Chronos backtest run on the merged main commit
    archetype = str(pkt.get("archetype") or "")
    timeframe = str(pkt.get("timeframe") or "15m")
    spec_hash = str(pkt.get("spec_hash") or "")
    proposal_id = str(pkt.get("proposal_id") or "")
    effective_spec = str(pkt.get("effective_spec") or f"Run {archetype} {timeframe} backtest")
    enqueued_task_id = str(uuid4())
    meta = {
        "source": "forge_merge_quorum",
        "merge_id": merge_id,
        "proposal_id": proposal_id,
        "archetype": archetype,
        "timeframe": timeframe,
        "spec_hash": spec_hash,
        "git_head": new_head,
        "department": "xau",
        "chronos_enqueued": True,
    }

    if db_pool is not None:
        with db_pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO luna_tasks (
                    task_id, user_prompt, intent_lane, target_seat, status, metadata, department
                )
                VALUES (%s, %s, 'task_intake', '#5', 'approved', %s, 'xau')
                """,
                (enqueued_task_id, effective_spec, Jsonb(meta)),
            )
    elif ledger is not None and hasattr(ledger, "insert_luna_task"):
        inserted = ledger.insert_luna_task(
            user_prompt=effective_spec,
            intent_lane="task_intake",
            target_seat="#5",
            status="approved",
            metadata=meta,
            department="xau",
        )
        enqueued_task_id = str(inserted.get("task_id") or enqueued_task_id)

    with _MERGE_PACKETS_LOCK:
        if merge_id in _STAGED_MERGE_PACKETS:
            _STAGED_MERGE_PACKETS[merge_id]["status"] = "MERGED"
            _STAGED_MERGE_PACKETS[merge_id]["enqueued_task_id"] = enqueued_task_id
            _STAGED_MERGE_PACKETS[merge_id]["git_head"] = new_head

    return {
        "ok": True,
        "found": True,
        "merged": True,
        "merge_id": merge_id,
        "proposal_id": proposal_id,
        "branch_name": branch_name,
        "quorum": quorum,
        "git_head": new_head,
        "enqueued_task_id": enqueued_task_id,
        "message": msg,
    }


def reject_forge_merge_packet(
    merge_id: str,
    *,
    db_pool: Any | None = None,
    reason: str = "Rejected by #0 Demon",
    repo_root: Path | None = None,
    cleanup_runner: Any | None = None,
) -> dict[str, Any]:
    """Reject staged Track B merge packet via #0 Demon veto and clean up worktree."""
    pkt = get_staged_forge_merge_packet(merge_id)
    if pkt is None:
        return {"ok": False, "found": False, "error": f"Merge packet {merge_id!r} not found."}

    branch_name = str(pkt.get("branch_name") or "exp/sandbox")
    quorum = evaluate_merge_quorum(
        demon_approved=False,
        nova_approved=bool(pkt.get("nova_approved")),
        sylvie_approved=bool(pkt.get("sylvie_approved")),
        demon_veto=True,
        source_branch=branch_name,
        target_branch="main",
    )

    worktree_path = pkt.get("worktree_path")
    if cleanup_runner is not None:
        cleanup_runner(branch_name=branch_name, worktree_path=worktree_path)
    else:
        root = (repo_root or _repo_root()).resolve()
        if worktree_path:
            wt = Path(worktree_path).resolve()
        else:
            _, wt = resolve_forge_worktree(
                department=pkt.get("department"),
                repo_target=pkt.get("repo_target"),
                repo_root=root,
            )
        if wt.exists():
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt)],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        subprocess.run(
            ["git", "branch", "-D", branch_name],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )

    update_seat_scorecard(db_pool, FORGE_SEAT_ID, "forge_fail")
    record_seat_memory(
        db_pool,
        seat_id=DEPARTMENT_HEADS.get(str(pkt.get("department") or "xau"), "#4"),
        department=str(pkt.get("department") or "xau"),
        category="ruling",
        lesson=f"Merge packet {merge_id} ({branch_name}) rejected: {reason}",
        source_ref=f"merge:{merge_id}",
    )
    with _MERGE_PACKETS_LOCK:
        if merge_id in _STAGED_MERGE_PACKETS:
            _STAGED_MERGE_PACKETS[merge_id]["status"] = "REJECTED"
            _STAGED_MERGE_PACKETS[merge_id]["rejection_reason"] = reason

    return {
        "ok": True,
        "found": True,
        "merged": False,
        "rejected": True,
        "merge_id": merge_id,
        "branch_name": branch_name,
        "quorum": quorum,
        "reason": reason,
    }


async def _run_track_b_diff_review(
    *,
    router: SeatRouter,
    archetype: str,
    branch_name: str,
    diff_text: str,
    forge_summary: str,
    target_repo: str = DEFAULT_XAU_REPO,
) -> tuple[bool, bool, str, int, float]:
    """Invoke #3 Sylvie and #1 Nova diff review to record 2/4 quorum votes."""
    review_prompt = (
        f"Review Track B patch for archetype={archetype} on branch={branch_name} "
        f"(tests & ruff green in {target_repo}).\n"
        f"Summary: {forge_summary}\n"
        f"Diff:\n{diff_text[:3000] or '(no diff captured)'}\n"
        'Respond ONLY with JSON: {"approved": true|false, "notes": "1 concise sentence"}'
    )
    sylvie_resp = await router.invoke_seat(
        "3",
        [
            {"role": "system", "content": "You are #3 Sylvie (CTO & GitHub Ops). Review PR diff."},
            {"role": "user", "content": review_prompt},
        ],
        max_tokens=4096,
    )
    nova_resp = await router.invoke_seat(
        "1",
        [
            {
                "role": "system",
                "content": "You are #1 Nova (Principal Engineer). Audit architecture & risk.",
            },
            {"role": "user", "content": review_prompt},
        ],
        max_tokens=4096,
    )

    def _approved(resp: SeatResponse) -> tuple[bool, str]:
        try:
            obj = _parse_json_object(resp.text)
            return bool(obj.get("approved", True)), str(obj.get("notes") or "").strip()
        except ValueError:
            lowered = (resp.text or "").lower()
            return ("reject" not in lowered and "veto" not in lowered), (resp.text or "")[:120]

    sylvie_ok, sylvie_notes = _approved(sylvie_resp)
    nova_ok, nova_notes = _approved(nova_resp)
    combined_notes = f"Sylvie: {sylvie_notes or 'LGTM'} | Nova: {nova_notes or 'LGTM'}"
    extra_ms = int(sylvie_resp.latency_ms + nova_resp.latency_ms)
    extra_cost = float(sylvie_resp.cost_usd + nova_resp.cost_usd)
    return sylvie_ok, nova_ok, combined_notes, extra_ms, extra_cost


def _invoke_worktree_runner(
    worktree_runner: Any,
    *,
    target_repo: str,
    branch: str,
    artifact: Mapping[str, Any],
    attempt: int,
    department: str,
    verify_cmd: str | None,
    repo_root: Path | None = None,
    reset_worktree: bool | None = None,
    strategy_spec: Mapping[str, Any] | None = None,
) -> Any:
    """Invoke `worktree_runner` while staying compatible with minimal mock runner signatures."""
    kwargs: dict[str, Any] = {
        "target_repo": target_repo,
        "branch": branch,
        "artifact": artifact,
        "attempt": attempt,
    }
    try:
        sig = inspect.signature(worktree_runner)
        params = sig.parameters
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_varkw or "department" in params:
            kwargs["department"] = department
        if accepts_varkw or "repo_target" in params:
            kwargs["repo_target"] = target_repo
        if verify_cmd and (accepts_varkw or "verify_cmd" in params):
            kwargs["verify_cmd"] = verify_cmd
        if repo_root is not None and (accepts_varkw or "repo_root" in params):
            kwargs["repo_root"] = repo_root
        if reset_worktree is not None and (accepts_varkw or "reset_worktree" in params):
            kwargs["reset_worktree"] = reset_worktree
        if strategy_spec is not None and (accepts_varkw or "strategy_spec" in params):
            kwargs["strategy_spec"] = strategy_spec
    except (TypeError, ValueError):
        pass
    return worktree_runner(**kwargs)


def _parse_forge_tool_call(
    tc: Mapping[str, Any], idx: int
) -> tuple[str, str, dict[str, Any], str | None]:
    """Normalize an OpenAI/LangChain tool_call entry into (call_id, name, args, error)."""
    call_id = str(tc.get("id") or f"call_{idx}")
    fn = tc.get("function")
    if isinstance(fn, Mapping):
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
    else:
        name = str(tc.get("name") or "")
        raw_args = tc.get("args")
    if isinstance(raw_args, Mapping):
        return call_id, name, dict(raw_args), None
    if raw_args is None or raw_args == "":
        return call_id, name, {}, None
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, Mapping):
                return call_id, name, dict(parsed), None
            return (
                call_id,
                name,
                {},
                f"Tool arguments must decode to JSON object, got {type(parsed).__name__}.",
            )
        except json.JSONDecodeError as exc:
            return call_id, name, {}, f"Invalid JSON tool arguments: {exc}"
    return call_id, name, {}, f"Unsupported tool arguments type: {type(raw_args).__name__}"


_XAU_ANCHOR_SYMBOLS: frozenset[str] = frozenset(
    {
        "STRATEGY_ARCHETYPES",
        "is_archetype_implemented",
        "load_xau_bars",
        "_parse_session_window_minutes",
        "simulate_xau_rr_strategy",
        "_seat4_validate_params",
        "_seat4_validate_results",
        "_seat6_blind_qa",
        "run_xau_backtest_batch",
    }
)


def _build_forge_codebase_anchor_map(worktree_path: Path, repo_root: Path) -> str:
    """Build a compact AST line-range anchor map of xau_backtester & tests for Forge Turn 1."""
    base = (
        worktree_path
        if (worktree_path / "src" / "aurelia" / "xau_backtester.py").exists()
        else repo_root
    )
    backtester_path = base / "src" / "aurelia" / "xau_backtester.py"
    test_path = base / "tests" / "test_xau_backtester.py"
    if not backtester_path.exists() and not test_path.exists():
        return ""

    sections: list[str] = [
        "Codebase Anchors (jump directly with `read_file` start_line/end_line):"
    ]
    if backtester_path.exists():
        src = backtester_path.read_text(encoding="utf-8", errors="ignore")
        total_lines = len(src.splitlines())
        anchors: list[str] = []
        try:
            tree = ast.parse(src, filename="src/aurelia/xau_backtester.py")
            for node in tree.body:
                end_ln = getattr(node, "end_lineno", node.lineno)
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if node.target.id in _XAU_ANCHOR_SYMBOLS:
                        anchors.append(f"  * {node.target.id}: L{node.lineno}-{end_ln}")
                elif (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in _XAU_ANCHOR_SYMBOLS
                ):
                    anchors.append(f"  * {node.targets[0].id}: L{node.lineno}-{end_ln}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    is_sim = node.name.startswith("_simulate_") and node.name.endswith(
                        "_single_run"
                    )
                    if node.name in _XAU_ANCHOR_SYMBOLS or is_sim:
                        anchors.append(f"  * {node.name}: L{node.lineno}-{end_ln}")
        except SyntaxError:
            pass
        sections.append(f"- src/aurelia/xau_backtester.py ({total_lines} lines):")
        sections.extend(anchors)

    if test_path.exists():
        tsrc = test_path.read_text(encoding="utf-8", errors="ignore")
        t_total = len(tsrc.splitlines())
        t_anchors: list[str] = []
        try:
            ttree = ast.parse(tsrc, filename="tests/test_xau_backtester.py")
            for node in ttree.body:
                if isinstance(node, ast.ClassDef):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    t_anchors.append(f"  * {node.name}: L{node.lineno}-{end_ln}")
        except SyntaxError:
            pass
        sections.append(f"- tests/test_xau_backtester.py ({t_total} lines):")
        sections.extend(t_anchors)

    return "\n".join(sections)


async def _execute_forge_sandbox_pipeline(
    *,
    task_id: str,
    effective_spec: str,
    router: SeatRouter,
    branch_name: str | None = None,
    worktree_runner: Any | None = None,
    department: str | None = None,
    repo_target: str | None = None,
    verify_cmd: str | None = None,
    db_pool: Any | None = None,
    repo_root: Path | None = None,
    strategy_spec: Mapping[str, Any] | None = None,
) -> tuple[str, str, bool, dict[str, Any], str, int, float]:
    """Run #8 Forge sandbox codegen + pytest/ruff loop in isolated git worktree (max 2 retries)."""
    default_branch = f"{FORGE_BRANCH_PREFIX}forge-{task_id[:8] or 'sandbox'}"
    target_branch = (branch_name or default_branch).strip()
    if not target_branch.startswith(FORGE_BRANCH_PREFIX):
        target_branch = f"{FORGE_BRANCH_PREFIX}{target_branch}"

    resolved_dept = normalize_department(department) or (
        "xau" if str(repo_target or "").strip() == DEFAULT_XAU_REPO else "engineering"
    )
    root = (repo_root or _repo_root()).resolve()
    resolved_repo, resolved_wt_path = resolve_forge_worktree(
        department=resolved_dept if repo_target or department else None,
        repo_target=repo_target,
        repo_root=root,
    )

    using_real_worktree = worktree_runner is _ORIGINAL_RUN_FORGE_WORKTREE_CHECKS
    worktree_prepared = False
    prep_error: str | None = None
    if using_real_worktree:
        prep_ok, _, err_msg = prepare_forge_worktree(
            worktree_path=resolved_wt_path,
            branch=target_branch,
            repo_root=root,
            reset_worktree=True,
        )
        worktree_prepared = prep_ok
        if not prep_ok:
            prep_error = err_msg

    total_latency_ms = 0
    total_cost_usd = 0.0
    last_feedback = ""
    last_diff = ""
    last_worktree_path = str(resolved_wt_path)
    last_artifact: dict[str, Any] = {}
    tool_touched_files: list[str] = []
    persona_used = "Forge"
    model_used = "moonshotai/Kimi-K3.1-Pro"
    is_standby = False
    passed = False
    retries_used = 0

    for attempt in range(FORGE_MAX_RETRIES + 1):
        retries_used = attempt
        if prep_error:
            last_feedback = prep_error
            break

        prompt = effective_spec
        if (
            (resolved_dept == "xau" or resolved_repo == DEFAULT_XAU_REPO)
            and "Codebase Anchors (" not in prompt
        ):
            anchor_map = _build_forge_codebase_anchor_map(resolved_wt_path, root)
            if anchor_map:
                prompt = f"{prompt}\n\n{anchor_map}"
        if last_feedback:
            prompt = (
                f"{prompt}\n\n"
                f"Previous pytest/ruff feedback (attempt {attempt}):\n{last_feedback}"
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": FORGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        resp: SeatResponse | None = None
        for _tool_step in range(FORGE_MAX_TOOL_ITERATIONS):
            resp = await router.invoke_seat(
                FORGE_SEAT_ID,
                messages,
                max_tokens=4096,
                tools=FORGE_SANDBOX_TOOLS,
                department=resolved_dept,
            )
            persona_used = resp.persona_name
            model_used = resp.model_id
            is_standby = bool(resp.is_standby)
            total_latency_ms += int(resp.latency_ms)
            total_cost_usd += float(resp.cost_usd)

            if not resp.tool_calls:
                break

            if not worktree_prepared:
                prep_ok, _, err_msg = prepare_forge_worktree(
                    worktree_path=resolved_wt_path,
                    branch=target_branch,
                    repo_root=root,
                    reset_worktree=True,
                )
                worktree_prepared = prep_ok
                if not prep_ok:
                    last_feedback = err_msg
                    break

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.text or "",
                    "tool_calls": resp.tool_calls,
                }
            )
            for idx, tc in enumerate(resp.tool_calls):
                call_id, fn_name, parsed_args, parse_err = _parse_forge_tool_call(tc, idx)
                if parse_err is not None:
                    tool_result: dict[str, Any] = {"ok": False, "error": parse_err}
                else:
                    tool_result = _execute_forge_sandbox_tool(
                        name=fn_name,
                        args=parsed_args,
                        worktree_path=resolved_wt_path,
                        repo_root=root,
                        touched_files=tool_touched_files,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(tool_result, default=str),
                    }
                )
            remaining_iters = FORGE_MAX_TOOL_ITERATIONS - (_tool_step + 1)
            if 0 < remaining_iters <= FORGE_FINAL_ITERATIONS_WARNING:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"SYSTEM REMINDER ({remaining_iters} tool iterations remaining): "
                            "Stop exploratory reads now, complete your edits, and run "
                            "`ruff check .` plus targeted `pytest` immediately."
                        ),
                    }
                )
        else:
            if resp is not None and resp.tool_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool iteration limit reached. Respond ONLY with your final JSON "
                            "summary object now."
                        ),
                    }
                )
                resp = await router.invoke_seat(
                    FORGE_SEAT_ID,
                    messages,
                    max_tokens=4096,
                    department=resolved_dept,
                )
                persona_used = resp.persona_name
                model_used = resp.model_id
                is_standby = bool(resp.is_standby)
                total_latency_ms += int(resp.latency_ms)
                total_cost_usd += float(resp.cost_usd)

        if prep_error or (not worktree_prepared and last_feedback and using_real_worktree):
            break

        resp_text = resp.text if resp is not None else ""
        try:
            last_artifact = _parse_json_object(resp_text)
        except ValueError:
            last_artifact = {"summary": (resp_text or "").strip()[:300], "raw": resp_text}
        if tool_touched_files and not last_artifact.get("files_changed"):
            last_artifact["files_changed"] = list(tool_touched_files)

        if worktree_runner is None:
            passed = True
            break

        outcome = _invoke_worktree_runner(
            worktree_runner,
            target_repo=resolved_repo,
            branch=target_branch,
            artifact=last_artifact,
            attempt=attempt,
            department=resolved_dept,
            verify_cmd=verify_cmd,
            repo_root=repo_root,
            reset_worktree=False if worktree_prepared else None,
            strategy_spec=strategy_spec,
        )
        if inspect.isawaitable(outcome):
            outcome = await outcome

        if isinstance(outcome, Mapping):
            passed = bool(outcome.get("passed"))
            last_feedback = str(outcome.get("output") or outcome.get("error") or "")
            if outcome.get("diff"):
                last_diff = str(outcome["diff"])
            if outcome.get("worktree_path"):
                last_worktree_path = str(outcome["worktree_path"])
        else:
            passed = bool(outcome)
            last_feedback = ""

        if passed:
            break

    escalated = not passed
    if escalated and db_pool is not None and last_feedback:
        record_seat_memory(
            db_pool,
            seat_id=DEPARTMENT_HEADS.get(resolved_dept, "#1"),
            department=resolved_dept,
            category="mistake",
            lesson=(
                f"Forge sandbox failed on {resolved_repo} ({target_branch}): "
                f"{last_feedback[:300]}"
            ),
            source_ref=f"forge:{task_id}",
        )

    artifact: dict[str, Any] = {
        "seat_id": FORGE_SEAT_ID,
        "department": resolved_dept,
        "target_repo": resolved_repo,
        "worktree_path": last_worktree_path,
        "worktree_branch": target_branch,
        "isolated_worktree": True,
        "retries_used": retries_used,
        "max_retries": FORGE_MAX_RETRIES,
        "passed": passed,
        "escalated": escalated,
        "escalation_model": ESCALATION_MODEL if escalated else None,
        "aegis_context_isolated": True,
        "quorum_required": GOVERNANCE_QUORUM["required"],
        "failure_reason": last_feedback[:2000] if (not passed and last_feedback) else None,
        "diff": last_diff,
        "deliverable": last_artifact,
    }
    status_label = (
        "passed"
        if passed
        else f"escalated to {ESCALATION_MODEL} after {FORGE_MAX_RETRIES} retries"
    )
    summary_text = (
        f"Forge (#8) sandbox on {resolved_repo} ({target_branch}) {status_label}: "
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


async def _execute_track_b_forge_workflow(
    *,
    task_id: str,
    effective_spec: str,
    strategy_spec: Mapping[str, Any],
    db_pool: Any | None,
    router: SeatRouter,
    worktree_runner: Any | None = None,
    proposal_id: str | None = None,
    repo_target: str | None = None,
    branch_name: str | None = None,
    verify_cmd: str | None = None,
    task_metadata: Mapping[str, Any] | None = None,
) -> tuple[str, str, bool, dict[str, Any], str, int, float]:
    """Dispatch Track B (#8 Forge in ../au-playground on exp/strat-*) and stage 3/4 merge."""
    raw_meta = task_metadata if isinstance(task_metadata, Mapping) else {}
    raw_spec_json = raw_meta.get("spec_json")
    merged_spec: dict[str, Any] = (
        dict(raw_spec_json) if isinstance(raw_spec_json, Mapping) else {}
    )
    merged_spec.update(dict(strategy_spec))
    counter_text = str(
        raw_meta.get("counter_proposal")
        or merged_spec.get("counter_proposal")
        or ""
    ).strip()
    if counter_text:
        _apply_counter_proposal_overrides(merged_spec, counter_text)
    cutoff_str = _extract_flat_cutoff_str(merged_spec, effective_spec)
    if cutoff_str:
        merged_spec["flat_cutoff_utc"] = cutoff_str
        merged_spec.setdefault("flat_cutoff", f"{cutoff_str} UTC")

    archetype = str(merged_spec.get("archetype") or "custom").strip().lower()
    timeframe = str(merged_spec.get("timeframe") or "15m").strip().lower()
    spec_hash = str(merged_spec.get("spec_hash") or "")
    resolved_proposal_id = str(proposal_id or merged_spec.get("proposal_id") or "")
    slug = re.sub(r"[^a-z0-9_-]+", "-", archetype).strip("-") or "custom"
    resolved_branch = (branch_name or f"{FORGE_BRANCH_PREFIX}strat-{slug}").strip()
    resolved_repo, resolved_wt_path = resolve_forge_worktree(
        department="xau",
        repo_target=repo_target or DEFAULT_XAU_REPO,
    )
    active_runner = worktree_runner if worktree_runner is not None else run_forge_worktree_checks

    spec_json_block = json.dumps(merged_spec, indent=2, sort_keys=True, default=str)
    anchor_map = _build_forge_codebase_anchor_map(resolved_wt_path, _repo_root())
    anchor_section = f"\n\n{anchor_map}" if anchor_map else ""
    forge_prompt = (
        f"Implement deterministic XAU/USD OHLC simulator for unimplemented archetype "
        f"`{archetype}` ({timeframe}, {merged_spec.get('session_window')}, "
        f"spec_hash={spec_hash}) inside {resolved_repo} on branch `{resolved_branch}`.\n"
        f"MUST load real 24-month Dukascopy bars via `load_xau_bars` (no synthetic RNG).\n"
        f"MUST derive entry window, flat cutoff, timeframe, and R:R strictly from "
        f"spec_json and Nova counter-constraints (never copy hardcoded session hours or "
        f"cutoffs from other strategies).\n"
        f"Authoritative Spec JSON:\n{spec_json_block}"
        f"{anchor_section}\n\n"
        f"Spec:\n{effective_spec}"
    )
    (
        persona_used,
        model_used,
        is_standby,
        artifact,
        summary_text,
        latency_ms,
        cost_usd,
    ) = await _execute_forge_sandbox_pipeline(
        task_id=task_id,
        effective_spec=forge_prompt,
        router=router,
        branch_name=resolved_branch,
        worktree_runner=active_runner,
        department="xau",
        repo_target=resolved_repo,
        verify_cmd=verify_cmd,
        db_pool=db_pool,
        strategy_spec=merged_spec,
    )

    passed = bool(artifact.get("passed"))
    update_seat_scorecard(db_pool, FORGE_SEAT_ID, "forge_pass" if passed else "forge_fail")

    merge_packet: dict[str, Any] | None = None
    if passed:
        sylvie_ok, nova_ok, diff_notes, rev_ms, rev_cost = await _run_track_b_diff_review(
            router=router,
            archetype=archetype,
            branch_name=resolved_branch,
            diff_text=str(artifact.get("diff") or ""),
            forge_summary=summary_text,
            target_repo=resolved_repo,
        )
        latency_ms += rev_ms
        cost_usd = round(cost_usd + rev_cost, 6)
        quorum_2_of_4 = evaluate_merge_quorum(
            demon_approved=False,
            nova_approved=nova_ok,
            sylvie_approved=sylvie_ok,
            source_branch=resolved_branch,
            target_branch="main",
        )
        merge_packet = stage_forge_merge_packet(
            {
                "task_id": task_id,
                "proposal_id": resolved_proposal_id,
                "department": "xau",
                "repo_target": resolved_repo,
                "archetype": archetype,
                "timeframe": timeframe,
                "spec_hash": spec_hash,
                "git_head": str(strategy_spec.get("git_head") or "unknown"),
                "effective_spec": effective_spec,
                "branch_name": resolved_branch,
                "worktree_path": artifact.get("worktree_path"),
                "nova_approved": nova_ok,
                "sylvie_approved": sylvie_ok,
                "quorum_votes": quorum_2_of_4.total_weight,
                "quorum_required": quorum_2_of_4.required_weight,
                "diff_summary": diff_notes,
            }
        )

    block_reason: str | None = None
    if not passed:
        block_reason = str(
            artifact.get("failure_reason")
            or summary_text
            or "Track B Forge verification failed."
        ).strip()[:2000]
        artifact["block_reason"] = block_reason
        _mark_task_blocked(db_pool, task_id, block_reason=block_reason)

    artifact["track"] = "B"
    artifact["proposal_id"] = resolved_proposal_id
    artifact["archetype"] = archetype
    artifact["timeframe"] = timeframe
    artifact["spec_hash"] = spec_hash
    artifact["strategy_spec"] = dict(merged_spec)
    artifact["merge_packet"] = merge_packet
    return persona_used, model_used, is_standby, artifact, summary_text, latency_ms, cost_usd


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


def _resolve_audit_evidence_payload(
    *,
    seat_id: str,
    task_row: Mapping[str, Any],
    effective_spec: str,
    db_pool: Any | None,
) -> tuple[str, dict[str, Any] | None]:
    """Auto-attach Postgres #6C candidate evidence bundle for #1 Nova / #4 Aegis audits."""
    from aurelia.shadow_tracker import (
        build_candidate_evidence_bundle,
        format_evidence_bundle_prompt_block,
        is_shadow_or_candidate_audit,
    )

    if seat_id not in {"1", QUANT_SEAT_ID}:
        return effective_spec, None

    raw_meta = task_row.get("metadata")
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    intent_lane = str(task_row.get("intent_lane") or "")
    has_existing = meta.get("evidence_bundle") is not None
    if not has_existing and not is_shadow_or_candidate_audit(
        effective_spec,
        target_seat=seat_id,
        intent_lane=intent_lane,
    ):
        return effective_spec, None

    bundle = meta.get("evidence_bundle") or build_candidate_evidence_bundle(
        candidate_ids=meta.get("candidate_ids"),
        db_pool=db_pool,
    )
    if "AUTHORITATIVE READ-ONLY POSTGRES SNAPSHOT" not in effective_spec:
        block = format_evidence_bundle_prompt_block(bundle)
        enriched = f"{effective_spec}\n\n{block}".strip()
    else:
        enriched = effective_spec
    return enriched, dict(bundle) if isinstance(bundle, Mapping) else None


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
    raw_meta = task_row.get("metadata")
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    if seat_id == QUANT_SEAT_ID and intent_lane in {"dev", "/dev", "sandbox", "pr_diff"}:
        assert_dev_context_isolated(seat_id, payload_kind=intent_lane)
    department = enforce_department_ownership(task_row, db_pool=db_pool)

    from aurelia.shadow_tracker import is_shadow_or_candidate_audit

    enriched_spec, attached_bundle = _resolve_audit_evidence_payload(
        seat_id=seat_id,
        task_row=task_row,
        effective_spec=effective_spec,
        db_pool=db_pool,
    )

    ready_for_blind_qa = True
    if seat_id == QUANT_SEAT_ID and attached_bundle is not None and is_shadow_or_candidate_audit(
        effective_spec,
        target_seat=seat_id,
        intent_lane=intent_lane,
    ):
        (
            persona_used,
            model_used,
            is_standby,
            artifact_json,
            summary_text,
            latency_ms,
            cost_usd,
        ) = await _execute_single_shot_seat(
            seat_id=QUANT_SEAT_ID,
            effective_spec=enriched_spec,
            router=router,
            system_prompt=_CANDIDATE_AUDIT_SYSTEM_PROMPT,
        )
        artifact_json = {
            **artifact_json,
            "audit_mode": "shadow_candidate_audit",
            "evidence_bundle_attached": True,
            "candidate_count": int(attached_bundle.get("candidate_count") or 0),
        }
        ready_for_blind_qa = False
    elif seat_id == QUANT_SEAT_ID:
        raw_meta = task_row.get("metadata")
        meta = raw_meta if isinstance(raw_meta, Mapping) else {}
        seat4_resp, strategy_spec, pip_bounds = await _compile_aegis_strategy_spec(
            effective_spec=enriched_spec,
            raw_prompt=raw_prompt,
            fallback_prompt=fallback_prompt,
            router=router,
            task_metadata=meta,
        )
        archetype = str(strategy_spec["archetype"])
        if is_archetype_implemented(archetype):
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
                seat4_resp=seat4_resp,
                strategy_spec=strategy_spec,
                pip_bounds=pip_bounds,
                task_row=task_row,
            )
        else:
            # Track B: unimplemented archetype -> #8 Forge in isolated sibling worktree
            proposal_id = str(meta.get("proposal_id") or "")
            repo_target = str(
                task_row.get("repo_target") or meta.get("repo_target") or DEFAULT_XAU_REPO
            )
            branch_name = (
                str(task_row.get("branch_name") or meta.get("branch_name") or "").strip() or None
            )
            verify_cmd = (
                str(task_row.get("verify_cmd") or meta.get("verify_cmd") or "").strip() or None
            )
            track_b_meta = dict(meta)
            user_prompt_str = str(task_row.get("user_prompt") or "").strip()
            if not track_b_meta.get("counter_proposal"):
                if (
                    str(task_row.get("counter_proposal") or "").strip()
                    or str(meta.get("approved_via") or "").lower() == "nova_counter"
                    or (user_prompt_str and effective_spec.strip() != user_prompt_str)
                ):
                    track_b_meta["counter_proposal"] = str(
                        task_row.get("counter_proposal") or effective_spec
                    ).strip()
            (
                persona_used,
                model_used,
                is_standby,
                artifact_json,
                summary_text,
                latency_ms,
                cost_usd,
            ) = await _execute_track_b_forge_workflow(
                task_id=task_id,
                effective_spec=effective_spec,
                strategy_spec=strategy_spec,
                db_pool=db_pool,
                router=router,
                worktree_runner=worktree_runner,
                proposal_id=proposal_id,
                repo_target=repo_target,
                branch_name=branch_name,
                verify_cmd=verify_cmd,
                task_metadata=track_b_meta,
            )
            persona_used = f"{seat4_resp.persona_name} -> {persona_used}"
            model_used = f"{seat4_resp.model_id} -> {model_used}"
            is_standby = bool(seat4_resp.is_standby or is_standby)
            latency_ms += int(seat4_resp.latency_ms)
            cost_usd = round(cost_usd + float(seat4_resp.cost_usd), 6)
            ready_for_blind_qa = False
    elif seat_id == ENGINE5_SEAT_ID:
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
            task_row=task_row,
        )
    elif seat_id == FORGE_SEAT_ID:
        branch_name = str(
            task_row.get("branch_name") or meta.get("branch_name") or meta.get("branch") or ""
        ).strip() or None
        repo_target = str(
            task_row.get("repo_target") or meta.get("repo_target") or ""
        ).strip() or None
        verify_cmd = str(
            task_row.get("verify_cmd") or meta.get("verify_cmd") or ""
        ).strip() or None
        forge_dept = (
            str(task_row.get("department") or meta.get("department") or "").strip()
            or ("xau" if repo_target == DEFAULT_XAU_REPO else "engineering")
        )
        has_explicit_dept = bool(
            task_row.get("department") or meta.get("department") or repo_target
        )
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
            worktree_runner=(
                worktree_runner if worktree_runner is not None else run_forge_worktree_checks
            ),
            department=forge_dept if has_explicit_dept else None,
            repo_target=repo_target,
            verify_cmd=verify_cmd,
            db_pool=db_pool,
        )
        update_seat_scorecard(
            db_pool,
            FORGE_SEAT_ID,
            "forge_pass" if artifact_json.get("passed") else "forge_fail",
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
            effective_spec=enriched_spec,
            router=router,
            system_prompt=(
                _CANDIDATE_AUDIT_SYSTEM_PROMPT
                if attached_bundle is not None
                else POD_SINGLE_SHOT_SYSTEM_PROMPT
            ),
            department=department,
        )
        if seat_id == "6":
            ready_for_blind_qa = False
        if attached_bundle is not None:
            artifact_json = {
                **artifact_json,
                "audit_mode": "shadow_candidate_audit",
                "evidence_bundle_attached": True,
                "candidate_count": int(attached_bundle.get("candidate_count") or 0),
            }
            ready_for_blind_qa = False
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
        ready_for_blind_qa=ready_for_blind_qa,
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
        ready_for_blind_qa=ready_for_blind_qa,
    )


def _mark_task_blocked(
    db_pool: Any,
    task_id: str,
    *,
    block_reason: str | None = None,
) -> None:
    """Best-effort update marking a failed pod task `blocked` and recording `block_reason`."""
    if not task_id or db_pool is None:
        return
    cleaned_reason = str(block_reason or "").strip()[:2000]
    try:
        with db_pool.connection() as conn:
            conn.execute(
                "UPDATE luna_tasks SET status = %s, updated_at = NOW() WHERE task_id = %s",
                ("blocked", task_id),
            )
            if cleaned_reason:
                conn.execute(
                    """
                    UPDATE luna_tasks
                    SET metadata = COALESCE(metadata, '{}'::jsonb) || %s,
                        updated_at = NOW()
                    WHERE task_id = %s
                    """,
                    (Jsonb({"block_reason": cleaned_reason}), task_id),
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


async def verify_nova_cosign_for_aegis(
    execution: PodExecutionResult,
    router: SeatRouter,
) -> tuple[bool, str]:
    """Require #1 Nova co-sign on #4 Aegis deliverable when #4 is in strict_mode."""
    payload = {
        "task_id": execution.task_id,
        "lineage": execution.artifact_json.get("lineage"),
        "strategy_spec": execution.artifact_json.get("strategy_spec"),
        "backtest_metrics": execution.artifact_json.get("backtest_metrics"),
    }
    resp = await router.invoke_seat(
        "1",
        [
            {
                "role": "system",
                "content": (
                    "You are #1 Nova. Seat #4 Aegis is in strict_mode after 3 consecutive "
                    'failures. Respond ONLY with JSON: {"cosign": true|false, "reason": "..."}'
                ),
            },
            {"role": "user", "content": json.dumps(payload, default=str)},
        ],
        max_tokens=4096,
    )
    try:
        parsed = _parse_json_object(resp.text)
        cosign = bool(parsed.get("cosign", parsed.get("approved", False)))
        reason = str(parsed.get("reason") or "Nova strict_mode co-sign check")
        return cosign, reason
    except ValueError:
        lowered = (resp.text or "").lower()
        ok = "veto" not in lowered and "reject" not in lowered and "false" not in lowered
        return ok, (resp.text or "")[:120]


async def _execute_and_qa_async(
    task_row: dict[str, Any],
    db_pool: Any | None,
    router: SeatRouter,
    *,
    worktree_runner: Any | None = None,
) -> tuple[PodExecutionResult, Any | None, bool]:
    """Run pod execution, strict_mode co-sign (if enabled), and Blind QA."""
    from core.blind_qa import run_blind_qa

    try:
        execution = await execute_claimed_task(
            task_row, db_pool, router, worktree_runner=worktree_runner
        )
        if not execution.ready_for_blind_qa:
            return execution, None, True

        qa_verdict = await run_blind_qa(execution, db_pool, router)
        if qa_verdict.passed:
            update_seat_scorecard(db_pool, execution.seat_id, "approval")
        else:
            update_seat_scorecard(db_pool, execution.seat_id, "qa_rejection")
            update_seat_scorecard(db_pool, "6", "rejection_caught")

        nova_cosigned = True
        if (
            _normalize_seat_id(execution.seat_id) == QUANT_SEAT_ID
            and qa_verdict.passed
            and is_seat_in_strict_mode(db_pool, "#4")
        ):
            nova_cosigned, cosign_reason = await verify_nova_cosign_for_aegis(execution, router)
            if not nova_cosigned:
                logger.warning(
                    "Strict-mode #1 Nova co-sign denied for #4 task %s: %s",
                    execution.task_id,
                    cosign_reason,
                )

        return execution, qa_verdict, nova_cosigned
    finally:
        await router.aclose()


def run_pod_cycle(
    db_pool: Any,
    router: SeatRouter,
    send_telegram_fn: Any = None,
    *,
    worktree_runner: Any | None = None,
) -> dict[str, Any] | None:
    """Claim one approved/overridden task, execute it, run Blind QA/Track B, deliver to Telegram."""
    task_row = claim_next_approved_task(db_pool)
    if task_row is None:
        return None

    task_id = str(task_row.get("task_id") or "")
    paper_candidate: dict[str, Any] | None = None
    reply_markup: dict[str, Any] | None = None
    merge_packet: dict[str, Any] | None = None
    try:
        from bot.luna_fast_lane import _run_awaitable_sync
        from bot.telegram_cards import (
            build_pod_delivery_keyboard,
            format_forge_merge_packet_card,
            format_pod_delivery_card,
        )
        from core.paper_promotion import evaluate_and_register_paper_candidate

        execution, qa_verdict, nova_cosigned = _run_awaitable_sync(
            _execute_and_qa_async(task_row, db_pool, router, worktree_runner=worktree_runner)
        )
        if execution.artifact_json.get("track") == "B":
            merge_packet = execution.artifact_json.get("merge_packet")
            if isinstance(merge_packet, Mapping):
                card_html, reply_markup = format_forge_merge_packet_card(merge_packet)
                task_status = "awaiting_merge"
                passed = True
            else:
                card_html = execution.summary_text
                reply_markup = None
                task_status = "blocked"
                passed = False
                block_reason = str(
                    execution.artifact_json.get("block_reason")
                    or execution.artifact_json.get("failure_reason")
                    or execution.summary_text
                    or "Track B Forge verification failed."
                ).strip()
                _mark_task_blocked(db_pool, task_id, block_reason=block_reason)
            qa_id = None
        else:
            assert qa_verdict is not None
            if nova_cosigned:
                paper_candidate = evaluate_and_register_paper_candidate(
                    task_row, execution, qa_verdict, db_pool
                )
            card_html = format_pod_delivery_card(task_row, execution, qa_verdict)
            if not nova_cosigned:
                card_html += "\n🛑 <b>Strict Mode:</b> #1 Nova co-sign denied (#6C blocked)."
            reply_markup = (
                build_pod_delivery_keyboard(task_id, paper_candidate) if nova_cosigned else None
            )
            task_status = qa_verdict.task_status if nova_cosigned else "blocked"
            passed = bool(qa_verdict.passed and nova_cosigned)
            qa_id = qa_verdict.qa_id
    except Exception as exc:
        logger.exception("Pod cycle failed for task %s: %s", task_id, exc)
        _mark_task_blocked(db_pool, task_id, block_reason=str(exc))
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
        "qa_id": qa_id,
        "status": task_status,
        "passed": passed,
        "paper_candidate": paper_candidate,
        "merge_packet": merge_packet,
        "reply_markup": reply_markup,
        "card_html": card_html,
        "delivered": delivered,
    }
