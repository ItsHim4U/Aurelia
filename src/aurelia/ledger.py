"""Deterministic spend math, governance gates, and ledger persistence."""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, Protocol, TypeVar
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from aurelia.config import LOCKED_ROSTER, SeatSpec, Settings, get_settings

logger = logging.getLogger(__name__)

IST_TZ = ZoneInfo("Asia/Kolkata")
CACHED_TOKEN_RATE_MULTIPLIER = 0.1
POOL_MAX_IDLE_SECONDS = 60.0
POOL_MAX_LIFETIME_SECONDS = 300.0
POOL_KEEPALIVE_KWARGS: dict[str, int] = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 5,
}
_DEFAULT_POOL_CHECK = ConnectionPool.check_connection
_T = TypeVar("_T")

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS spend_ledger (
        id BIGSERIAL PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        seat_id TEXT NOT NULL,
        role_name TEXT NOT NULL,
        model_name TEXT NOT NULL,
        run_id TEXT NOT NULL,
        input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
        output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
        cached_tokens INTEGER NOT NULL DEFAULT 0 CHECK (cached_tokens >= 0),
        cost_usd NUMERIC(12, 6) NOT NULL CHECK (cost_usd >= 0),
        is_batch BOOLEAN NOT NULL DEFAULT FALSE,
        department TEXT NULL CHECK (department IN ('xau', 'engineering', 'assurance'))
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_spend_ledger_ist_date
        ON spend_ledger (((created_at AT TIME ZONE 'Asia/Kolkata')::date))
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_spend_ledger_seat_id
        ON spend_ledger (seat_id)
    """,
    """
    ALTER TABLE spend_ledger
        ADD COLUMN IF NOT EXISTS department TEXT NULL
            CHECK (department IN ('xau', 'engineering', 'assurance'))
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_spend_ledger_department_ist_date
        ON spend_ledger (department, ((created_at AT TIME ZONE 'Asia/Kolkata')::date))
    """,
    """
    CREATE TABLE IF NOT EXISTS board_packets (
        id BIGSERIAL PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        run_id TEXT NOT NULL UNIQUE,
        origin_seat TEXT NOT NULL,
        title TEXT NOT NULL,
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        qa_status TEXT NOT NULL DEFAULT 'PENDING',
        ceo_status TEXT NOT NULL DEFAULT 'PENDING',
        founder_verdict TEXT NOT NULL DEFAULT 'PENDING',
        founder_feedback TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS scrum_rollups (
        id BIGSERIAL PRIMARY KEY,
        scrum_date DATE NOT NULL UNIQUE,
        seat_updates JSONB NOT NULL DEFAULT '{}'::jsonb,
        blockers JSONB NOT NULL DEFAULT '[]'::jsonb,
        eod_ceo_brief TEXT NOT NULL DEFAULT '',
        escalated BOOLEAN NOT NULL DEFAULT FALSE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS system_state (
        key VARCHAR(64) PRIMARY KEY,
        value JSONB NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    INSERT INTO system_state (key, value)
    VALUES ('system_frozen', 'false'::jsonb)
    ON CONFLICT (key) DO NOTHING
    """,
    """
    CREATE TABLE IF NOT EXISTS institutional_charters (
        id BIGSERIAL PRIMARY KEY,
        version INTEGER NOT NULL,
        run_id UUID NOT NULL UNIQUE,
        charter_json JSONB NOT NULL,
        status VARCHAR(16) NOT NULL DEFAULT 'DRAFT',
        approved_at TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telegram_alerts_sent (
        ist_date TEXT NOT NULL,
        alert_level TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (ist_date, alert_level)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS luna_telegram_sessions (
        chat_id TEXT PRIMARY KEY,
        active_run_id TEXT NULL,
        history JSONB NOT NULL DEFAULT '[]'::jsonb,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS governance_rollups (
        id BIGSERIAL PRIMARY KEY,
        ist_date TEXT NOT NULL,
        rollup_type TEXT NOT NULL,
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_governance_rollups_ist_date_type
        ON governance_rollups (ist_date, rollup_type)
    """,
    """
    CREATE TABLE IF NOT EXISTS ds_drill_sessions (
        id BIGSERIAL PRIMARY KEY,
        run_id TEXT NOT NULL,
        ist_date TEXT NOT NULL,
        topic TEXT NOT NULL,
        difficulty TEXT NOT NULL,
        question_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        founder_response TEXT NULL,
        seat6_score NUMERIC(5, 2) NULL,
        seat6_feedback JSONB NULL,
        status TEXT NOT NULL DEFAULT 'AWAITING_ANSWER',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        graded_at TIMESTAMPTZ NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ds_drill_sessions_status_created
        ON ds_drill_sessions (status, created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ds_drill_sessions_ist_date
        ON ds_drill_sessions (ist_date)
    """,
    """
    CREATE TABLE IF NOT EXISTS job_hunt_targets (
        id BIGSERIAL PRIMARY KEY,
        run_id TEXT NOT NULL,
        ist_date TEXT NOT NULL,
        company_tier TEXT NOT NULL,
        role_title TEXT NOT NULL,
        target_company TEXT NOT NULL,
        mapped_repo TEXT NOT NULL,
        pitch_brief JSONB NOT NULL DEFAULT '{}'::jsonb,
        qa_status TEXT NOT NULL DEFAULT 'PENDING',
        application_status TEXT NOT NULL DEFAULT 'SHORTLISTED',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_job_hunt_targets_ist_date
        ON job_hunt_targets (ist_date)
    """,
    """
    CREATE TABLE IF NOT EXISTS xau_backtest_runs (
        id BIGSERIAL PRIMARY KEY,
        run_id TEXT NOT NULL,
        ist_date TEXT NOT NULL,
        seed INTEGER NOT NULL,
        rr_target NUMERIC(4, 2) NOT NULL,
        max_spread_points NUMERIC(6, 2) NOT NULL DEFAULT 30.0,
        slippage_points NUMERIC(6, 2) NOT NULL,
        params_payload JSONB,
        metrics_payload JSONB,
        seat4_validation JSONB NULL,
        qa_status TEXT NOT NULL DEFAULT 'PENDING',
        qa_notes TEXT NULL,
        promoted BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_xau_backtest_runs_run_id
        ON xau_backtest_runs (run_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_xau_backtest_runs_ist_date
        ON xau_backtest_runs (ist_date)
    """,
    """
    CREATE TABLE IF NOT EXISTS luna_tasks (
        task_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        user_prompt TEXT NOT NULL,
        intent_lane TEXT NOT NULL,
        target_seat TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued'
            CHECK (status IN ('queued', 'running', 'blocked', 'done')),
        department TEXT NULL CHECK (department IN ('xau', 'engineering', 'assurance')),
        repo_target TEXT NULL,
        branch_name TEXT NULL,
        verify_cmd TEXT NULL,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    ALTER TABLE luna_tasks
        ADD COLUMN IF NOT EXISTS department TEXT NULL
            CHECK (department IN ('xau', 'engineering', 'assurance'))
    """,
    """
    ALTER TABLE luna_tasks
        ADD COLUMN IF NOT EXISTS repo_target TEXT NULL
    """,
    """
    ALTER TABLE luna_tasks
        ADD COLUMN IF NOT EXISTS branch_name TEXT NULL
    """,
    """
    ALTER TABLE luna_tasks
        ADD COLUMN IF NOT EXISTS verify_cmd TEXT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS luna_chat_log (
        id BIGSERIAL PRIMARY KEY,
        chat_id BIGINT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        persona_used TEXT NOT NULL,
        is_standby BOOLEAN NOT NULL DEFAULT FALSE,
        content TEXT NOT NULL,
        latency_ms INT NOT NULL DEFAULT 0,
        cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_luna_chat_log_chat_id_created_at
        ON luna_chat_log (chat_id, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS luna_memory (
        id SERIAL PRIMARY KEY,
        category TEXT NOT NULL
            CHECK (category IN ('preference', 'hardware', 'constraint', 'focus')),
        key TEXT UNIQUE NOT NULL,
        value TEXT NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS paper_trades (
        trade_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        candidate_id UUID NOT NULL,
        archetype TEXT NOT NULL,
        direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
        status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'CLOSED')),
        entry_time_utc TIMESTAMPTZ NOT NULL,
        entry_price DOUBLE PRECISION NOT NULL,
        stop_loss DOUBLE PRECISION NOT NULL,
        take_profit DOUBLE PRECISION NOT NULL,
        stop_pips DOUBLE PRECISION NOT NULL,
        rr_target DOUBLE PRECISION NOT NULL,
        exit_time_utc TIMESTAMPTZ NULL,
        exit_price DOUBLE PRECISION NULL,
        exit_reason TEXT NULL,
        pnl_pips DOUBLE PRECISION NULL,
        pnl_usd DOUBLE PRECISION NULL,
        bar_timestamp_utc TIMESTAMPTZ NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        UNIQUE (candidate_id, entry_time_utc)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_paper_trades_status_entry
        ON paper_trades (status, entry_time_utc DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_paper_trades_candidate_status
        ON paper_trades (candidate_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS seat_memory (
        memory_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        seat_id TEXT NOT NULL,
        department TEXT NOT NULL CHECK (department IN ('xau', 'engineering', 'assurance')),
        category TEXT NOT NULL CHECK (category IN ('mistake', 'ruling', 'invariant')),
        lesson TEXT NOT NULL,
        source_ref TEXT NULL,
        hit_count INTEGER NOT NULL DEFAULT 0 CHECK (hit_count >= 0),
        is_active BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_seat_memory_seat_dept_active
        ON seat_memory (seat_id, department, is_active, hit_count DESC, created_at DESC)
    """,
)


def build_pool_options(
    *,
    conn_kwargs: Mapping[str, Any] | None = None,
    check: Any = None,
) -> dict[str, Any]:
    """Build Supabase-resilient psycopg_pool.ConnectionPool configuration kwargs."""
    merged_kwargs: dict[str, Any] = dict(POOL_KEEPALIVE_KWARGS)
    if conn_kwargs:
        merged_kwargs.update(conn_kwargs)
    return {
        "check": check if check is not None else _DEFAULT_POOL_CHECK,
        "max_idle": POOL_MAX_IDLE_SECONDS,
        "max_lifetime": POOL_MAX_LIFETIME_SECONDS,
        "kwargs": merged_kwargs,
    }

SpendGateDecision = Literal["ALLOW", "THROTTLE_POOL", "BLOCK"]


def calculate_call_cost(
    seat_key: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    roster: Mapping[str, SeatSpec] | None = None,
    used_fallback: bool = False,
) -> float:
    """Calculate USD cost for a single model invocation using the active roster rates.

    When `used_fallback=True`, bills against the seat's fallback pricing rates.
    `cached_tokens` represents the cached subset of `input_tokens` and is billed
    at 10% of the active input rate.
    """
    active_roster = roster if roster is not None else LOCKED_ROSTER
    if seat_key not in active_roster:
        raise KeyError(f"Unknown seat key: {seat_key!r}")
    if input_tokens < 0 or output_tokens < 0 or cached_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if cached_tokens > input_tokens:
        raise ValueError("cached_tokens cannot exceed input_tokens")

    spec = active_roster[seat_key]
    if used_fallback:
        if spec.fallback_input_per_1m is None or spec.fallback_output_per_1m is None:
            raise ValueError(f"Seat {seat_key!r} does not define fallback pricing rates.")
        input_rate = spec.fallback_input_per_1m
        output_rate = spec.fallback_output_per_1m
    else:
        input_rate = spec.input_cost_per_1m
        output_rate = spec.output_cost_per_1m

    uncached_input_tokens = input_tokens - cached_tokens
    input_cost = (uncached_input_tokens / 1_000_000) * input_rate
    cached_cost = (cached_tokens / 1_000_000) * input_rate * CACHED_TOKEN_RATE_MULTIPLIER
    output_cost = (output_tokens / 1_000_000) * output_rate
    return round(input_cost + cached_cost + output_cost, 8)


def check_spend_gate(
    daily_spend_usd: float,
    soft_cap: float,
    hard_cap: float,
    seat_key: str,
    system_frozen: bool,
    roster: Mapping[str, SeatSpec] | None = None,
) -> SpendGateDecision:
    """Evaluate the deterministic spend & freeze gate for a target seat."""
    active_roster = roster if roster is not None else LOCKED_ROSTER
    if seat_key not in active_roster:
        raise KeyError(f"Unknown seat key: {seat_key!r}")
    if daily_spend_usd < 0 or soft_cap < 0 or hard_cap < 0:
        raise ValueError("Spend and cap values must be non-negative")
    if soft_cap > hard_cap:
        raise ValueError("soft_cap cannot exceed hard_cap")

    if system_frozen or daily_spend_usd >= hard_cap:
        return "BLOCK"

    spec = active_roster[seat_key]
    if daily_spend_usd >= soft_cap:
        return "THROTTLE_POOL" if spec.essential else "BLOCK"

    return "ALLOW"


def compute_founder_escape_rate(total_board_packets: int, rejected_packets: int) -> float:
    """Compute empirical Founder rejection/escape rate as a percentage (0.0 - 100.0)."""
    if total_board_packets < 0 or rejected_packets < 0:
        raise ValueError("Packet counts must be non-negative")
    if rejected_packets > total_board_packets:
        raise ValueError("rejected_packets cannot exceed total_board_packets")
    if total_board_packets == 0:
        return 0.0
    return round((rejected_packets / total_board_packets) * 100.0, 4)


def should_auto_freeze(
    escape_rate_pct: float,
    ceiling_pct: float,
    sample_size: int,
    min_samples: int = 10,
) -> bool:
    """Trigger system auto-freeze only after reaching minimum baseline sample size."""
    if sample_size < 0 or min_samples < 1:
        raise ValueError("Invalid sample_size or min_samples")
    if sample_size < min_samples:
        return False
    return escape_rate_pct > ceiling_pct


@dataclass(frozen=True, slots=True)
class SpendEntry:
    """Telemetry record for a single LLM call."""

    seat_id: str
    role_name: str
    model_name: str
    run_id: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    is_batch: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    department: str | None = None


@dataclass(frozen=True, slots=True)
class BoardPacketRecord:
    """Board escalation packet submitted after QA and CEO review."""

    run_id: str
    origin_seat: str
    title: str
    payload: dict[str, Any]
    qa_status: str = "PENDING"
    ceo_status: str = "PENDING"
    founder_verdict: str = "PENDING"
    founder_feedback: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class ScrumRollupRecord:
    """Daily Scrum rollup owned by Seat #7 (Ops & Telemetry Clerk)."""

    scrum_date: date
    seat_updates: dict[str, Any]
    blockers: list[Any]
    eod_ceo_brief: str
    escalated: bool = False


@dataclass(frozen=True, slots=True)
class CharterRecord:
    """Versioned institutional charter persisted in `institutional_charters`."""

    version: int
    run_id: UUID
    charter_json: dict[str, Any]
    status: str = "DRAFT"
    approved_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class LunaTelegramSession:
    """Persisted Telegram session tracking active run under review and Luna history."""

    chat_id: str
    active_run_id: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class GovernanceRollupRecord:
    """Persisted IST governance rollup (midnight reset, daily scrum, or EOD rollup)."""

    ist_date: str
    rollup_type: str
    payload: dict[str, Any]
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    id: int | None = None


@dataclass(frozen=True, slots=True)
class DSDrillSessionRecord:
    """Persisted DS/AI active-recall drill session and optional Seat #6 blind grade."""

    run_id: str
    ist_date: str
    topic: str
    difficulty: str
    question_payload: dict[str, Any]
    founder_response: str | None = None
    seat6_score: float | None = None
    seat6_feedback: dict[str, Any] | None = None
    status: str = "AWAITING_ANSWER"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    graded_at: datetime | None = None
    id: int | None = None


@dataclass(frozen=True, slots=True)
class JobHuntTargetRecord:
    """Persisted xdityx repository-mapped job-hunt target package."""

    run_id: str
    ist_date: str
    company_tier: str
    role_title: str
    target_company: str
    mapped_repo: str
    pitch_brief: dict[str, Any]
    qa_status: str = "PENDING"
    application_status: str = "SHORTLISTED"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    id: int | None = None


@dataclass(frozen=True, slots=True)
class BacktestRunRecord:
    """Persisted XAU/USD R:R batch backtest run record."""

    run_id: str
    ist_date: str
    seed: int
    rr_target: float
    max_spread_points: float
    slippage_points: float
    params_payload: dict[str, Any]
    metrics_payload: dict[str, Any]
    seat4_validation: dict[str, Any] | None = None
    qa_status: str = "PENDING"
    qa_notes: str | None = None
    promoted: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    id: int | None = None


class SpendAlertSender(Protocol):
    """Callback interface for dispatching zero-spend Telegram spend-cap alerts."""

    def send_spend_alert(
        self,
        level: str,
        daily_spend_usd: float,
        ist_date: str,
        details: str = "",
    ) -> Any: ...


class LedgerRepository(Protocol):
    """Storage interface for spend telemetry, board packets, and governance state."""

    def ensure_schema(self) -> None: ...

    def set_telegram_bridge(self, bridge: SpendAlertSender | None) -> None: ...

    def record_spend(self, entry: SpendEntry) -> None: ...

    def get_daily_spend_ist(self, target_date: date | None = None) -> float: ...

    def get_daily_spend_breakdown_ist(
        self, target_date: date | None = None
    ) -> dict[str, float]: ...

    def upsert_board_packet(self, packet: BoardPacketRecord) -> None: ...

    def get_board_packet(self, run_id: str) -> BoardPacketRecord | None: ...

    def list_pending_board_packets(self, limit: int = 10) -> list[BoardPacketRecord]: ...

    def get_founder_escape_stats(self) -> tuple[int, int]:
        """Return (total_reviewed_packets, rejected_packets)."""
        ...

    def upsert_scrum_rollup(self, rollup: ScrumRollupRecord) -> None: ...

    def is_system_frozen(self) -> bool: ...

    def set_system_frozen(self, frozen: bool, reason: str = "") -> None: ...

    def save_charter(self, run_id: UUID, charter_json: dict[str, Any], status: str) -> None: ...

    def claim_telegram_alert(self, ist_date: str, alert_level: str) -> bool: ...

    def get_luna_session(self, chat_id: str) -> LunaTelegramSession | None: ...

    def upsert_luna_session(self, session: LunaTelegramSession) -> None: ...

    def save_governance_rollup(self, rollup: GovernanceRollupRecord) -> None: ...

    def list_governance_rollups(
        self,
        ist_date: str | None = None,
        rollup_type: str | None = None,
        limit: int = 20,
    ) -> list[GovernanceRollupRecord]: ...

    def get_latest_governance_rollup(
        self,
        rollup_type: str | None = None,
        ist_date: str | None = None,
    ) -> GovernanceRollupRecord | None: ...

    def get_latest_approved_charter(self) -> CharterRecord | None: ...

    def create_drill_session(self, session: DSDrillSessionRecord) -> DSDrillSessionRecord: ...

    def get_drill_session(self, drill_id: int) -> DSDrillSessionRecord | None: ...

    def get_latest_open_drill(self) -> DSDrillSessionRecord | None: ...

    def update_drill_grade(
        self,
        drill_id: int,
        *,
        founder_response: str,
        seat6_score: float,
        seat6_feedback: dict[str, Any],
        status: str = "GRADED",
        graded_at: datetime | None = None,
    ) -> DSDrillSessionRecord | None: ...

    def list_drill_sessions(
        self,
        limit: int = 20,
        status: str | None = None,
    ) -> list[DSDrillSessionRecord]: ...

    def get_drill_accuracy_stats(self, days: int = 7) -> dict[str, Any]: ...

    def save_job_hunt_target(self, target: JobHuntTargetRecord) -> JobHuntTargetRecord: ...

    def list_job_hunt_targets(
        self,
        limit: int = 20,
        ist_date: str | None = None,
    ) -> list[JobHuntTargetRecord]: ...

    def get_weekly_job_hunt_stats(self, days: int = 7) -> dict[str, Any]: ...

    def save_backtest_run(
        self,
        *,
        run_id: str,
        ist_date: str,
        seed: int,
        rr_target: float,
        max_spread_points: float,
        slippage_points: float,
        params_payload: dict[str, Any] | None = None,
        metrics_payload: dict[str, Any] | None = None,
        seat4_validation: dict[str, Any] | None = None,
        qa_status: str = "PENDING",
        qa_notes: str | None = None,
        promoted: bool = False,
    ) -> BacktestRunRecord: ...

    def get_backtest_run(self, backtest_id: int) -> BacktestRunRecord | None: ...

    def list_backtest_runs(
        self,
        limit: int = 20,
        run_id: str | None = None,
    ) -> list[BacktestRunRecord]: ...

    def update_backtest_qa_and_promotion(
        self,
        backtest_id: int,
        *,
        qa_status: str,
        qa_notes: str | None = None,
        promoted: bool,
    ) -> BacktestRunRecord | None: ...

    def insert_luna_task(
        self,
        user_prompt: str,
        intent_lane: str,
        target_seat: str,
        *,
        status: str = "queued",
        metadata: Mapping[str, Any] | None = None,
        department: str | None = None,
        repo_target: str | None = None,
        branch_name: str | None = None,
        verify_cmd: str | None = None,
    ) -> dict[str, Any]: ...

    def get_luna_task_counts(self) -> dict[str, int]: ...

    def list_open_luna_tasks(self, limit: int = 5) -> list[dict[str, Any]]: ...

    def get_nova_audit(self, audit_id: str) -> dict[str, Any] | None: ...

    def update_luna_task_status(
        self,
        task_id: str,
        status: str,
        *,
        user_prompt: str | None = None,
        metadata_patch: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None: ...

    def insert_founder_override(
        self,
        *,
        task_id: str,
        audit_id: str,
        nova_verdict: str,
        outcome_status: str = "pending",
        notes: str | None = None,
    ) -> dict[str, Any]: ...

    def append_luna_chat_log(
        self,
        chat_id: int | str,
        role: str,
        content: str,
        *,
        persona_used: str = "Luna",
        is_standby: bool = False,
        latency_ms: int = 0,
        cost_usd: float = 0.0,
    ) -> None: ...

    def get_recent_luna_chat_log(
        self,
        chat_id: int | str,
        limit: int = 12,
    ) -> list[dict[str, Any]]: ...

    def get_luna_memories(
        self,
        limit: int = 10,
        *,
        category: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def upsert_luna_memory(
        self,
        category: str,
        key: str,
        value: str,
    ) -> None: ...

    def save_luna_note(
        self,
        note: str,
        *,
        chat_id: str | None = None,
        source: str = "luna",
    ) -> dict[str, Any]: ...

    def get_luna_notes(self, limit: int = 10) -> list[dict[str, Any]]: ...


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _coerce_json_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if isinstance(value, list):
        return [
            dict(item) if isinstance(item, Mapping) else {"content": str(item)}
            for item in value
        ]
    return []


def _coerce_json_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    if isinstance(value, Mapping):
        return dict(value)
    return {}


class InMemoryLedgerRepository:
    """Deterministic in-memory ledger repository for offline tests."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        telegram_bridge: SpendAlertSender | None = None,
    ) -> None:
        self._settings = settings
        self._telegram_bridge = telegram_bridge
        self.spend_entries: list[SpendEntry] = []
        self.board_packets: dict[str, BoardPacketRecord] = {}
        self.scrum_rollups: dict[date, ScrumRollupRecord] = {}
        self.system_state: dict[str, Any] = {"system_frozen": False}
        self.freeze_reason: str = ""
        self.charters: dict[UUID, CharterRecord] = {}
        self.telegram_alerts_sent: dict[tuple[str, str], datetime] = {}
        self.luna_sessions: dict[str, LunaTelegramSession] = {}
        self.governance_rollups: list[GovernanceRollupRecord] = []
        self.drill_sessions: dict[int, DSDrillSessionRecord] = {}
        self._next_drill_id: int = 1
        self.job_hunt_targets: dict[int, JobHuntTargetRecord] = {}
        self._next_job_target_id: int = 1
        self.backtest_runs: dict[int, BacktestRunRecord] = {}
        self._next_backtest_id: int = 1
        self.luna_tasks: list[dict[str, Any]] = []
        self.nova_audits: list[dict[str, Any]] = []
        self.founder_overrides: list[dict[str, Any]] = []
        self.luna_chat_logs: list[dict[str, Any]] = []
        self.luna_memories: dict[str, dict[str, Any]] = {}
        self._next_luna_memory_id: int = 1
        self.luna_notes: list[dict[str, Any]] = []
        self._next_luna_note_id: int = 1

    def ensure_schema(self) -> None:
        return None

    def set_telegram_bridge(self, bridge: SpendAlertSender | None) -> None:
        self._telegram_bridge = bridge

    def _ist_tz(self) -> ZoneInfo:
        if self._settings is not None:
            return ZoneInfo(self._settings.ist_timezone)
        return IST_TZ

    def record_spend(self, entry: SpendEntry) -> None:
        self.spend_entries.append(entry)
        ist_tz = self._ist_tz()
        ist_date_obj = _ensure_utc(entry.created_at).astimezone(ist_tz).date()
        ist_date_str = ist_date_obj.isoformat()
        daily_spend = self.get_daily_spend_ist(ist_date_obj)

        soft_cap = self._settings.daily_soft_cap_usd if self._settings is not None else 2.50
        hard_cap = self._settings.daily_hard_cap_usd if self._settings is not None else 4.00

        alert_to_send: tuple[str, float, str] | None = None
        if daily_spend >= hard_cap:
            if self.claim_telegram_alert(ist_date_str, "HARD_CAP"):
                alert_to_send = (
                    "HARD_CAP",
                    daily_spend,
                    f"Daily IST spend ${daily_spend:.4f} reached ${hard_cap:.2f} hard cap.",
                )
            if ist_date_obj == datetime.now(ist_tz).date():
                self.set_system_frozen(
                    True,
                    reason=(
                        f"Daily IST spend ${daily_spend:.4f} reached "
                        f"${hard_cap:.2f} hard cap."
                    ),
                )
        elif daily_spend >= soft_cap:
            if self.claim_telegram_alert(ist_date_str, "SOFT_CAP"):
                alert_to_send = (
                    "SOFT_CAP",
                    daily_spend,
                    f"Daily IST spend ${daily_spend:.4f} reached ${soft_cap:.2f} soft cap.",
                )

        if alert_to_send is not None:
            bridge = self._telegram_bridge
            if bridge is None and self._settings is not None:
                from aurelia.telegram_bridge import TelegramBridge

                bridge = TelegramBridge(settings=self._settings, ledger=self)
            if bridge is not None:
                level, total_spend, details = alert_to_send
                try:
                    bridge.send_spend_alert(level, total_spend, ist_date_str, details)
                except Exception:
                    logger.warning(
                        "Failed to dispatch Telegram spend alert level=%s date=%s",
                        level,
                        ist_date_str,
                        exc_info=True,
                    )

    def get_daily_spend_ist(self, target_date: date | None = None) -> float:
        ist_tz = self._ist_tz()
        day = target_date or datetime.now(ist_tz).date()
        total = sum(
            entry.cost_usd
            for entry in self.spend_entries
            if _ensure_utc(entry.created_at).astimezone(ist_tz).date() == day
        )
        return round(total, 8)

    def get_daily_spend_breakdown_ist(self, target_date: date | None = None) -> dict[str, float]:
        ist_tz = self._ist_tz()
        day = target_date or datetime.now(ist_tz).date()
        totals: dict[str, float] = {}
        for entry in self.spend_entries:
            if _ensure_utc(entry.created_at).astimezone(ist_tz).date() == day:
                totals[entry.seat_id] = round(totals.get(entry.seat_id, 0.0) + entry.cost_usd, 8)
        return totals

    def upsert_board_packet(self, packet: BoardPacketRecord) -> None:
        self.board_packets[packet.run_id] = packet

    def get_board_packet(self, run_id: str) -> BoardPacketRecord | None:
        return self.board_packets.get(run_id)

    def list_pending_board_packets(self, limit: int = 10) -> list[BoardPacketRecord]:
        pending = [
            packet
            for packet in reversed(list(self.board_packets.values()))
            if packet.founder_verdict == "PENDING"
        ]
        pending.sort(key=lambda p: _ensure_utc(p.created_at), reverse=True)
        return pending[:limit]

    def get_founder_escape_stats(self) -> tuple[int, int]:
        reviewed = [
            p
            for p in self.board_packets.values()
            if p.founder_verdict in {"ACCEPTED", "APPROVED", "REJECTED"}
        ]
        rejected = sum(1 for p in reviewed if p.founder_verdict == "REJECTED")
        return len(reviewed), rejected

    def upsert_scrum_rollup(self, rollup: ScrumRollupRecord) -> None:
        self.scrum_rollups[rollup.scrum_date] = rollup

    def is_system_frozen(self) -> bool:
        return bool(self.system_state.get("system_frozen", False))

    def set_system_frozen(self, frozen: bool, reason: str = "") -> None:
        self.system_state["system_frozen"] = bool(frozen)
        self.freeze_reason = reason
        if reason or not frozen:
            self.system_state["system_frozen_reason"] = {
                "frozen": bool(frozen),
                "reason": reason,
            }

    def save_charter(self, run_id: UUID, charter_json: dict[str, Any], status: str) -> None:
        run_uuid = run_id if isinstance(run_id, UUID) else UUID(str(run_id))
        existing = self.charters.get(run_uuid)
        version = (
            existing.version
            if existing is not None
            else (max((c.version for c in self.charters.values()), default=0) + 1)
        )
        approved_at = (
            datetime.now(UTC)
            if status.upper() in {"APPROVED", "ACCEPTED"}
            else (existing.approved_at if existing is not None else None)
        )
        self.charters[run_uuid] = CharterRecord(
            version=version,
            run_id=run_uuid,
            charter_json=dict(charter_json),
            status=status,
            approved_at=approved_at,
        )

    def get_charter(self, run_id: UUID) -> CharterRecord | None:
        run_uuid = run_id if isinstance(run_id, UUID) else UUID(str(run_id))
        return self.charters.get(run_uuid)

    def claim_telegram_alert(self, ist_date: str, alert_level: str) -> bool:
        key = (str(ist_date), str(alert_level).upper())
        if key in self.telegram_alerts_sent:
            return False
        self.telegram_alerts_sent[key] = datetime.now(UTC)
        return True

    def get_luna_session(self, chat_id: str) -> LunaTelegramSession | None:
        return self.luna_sessions.get(str(chat_id))

    def upsert_luna_session(self, session: LunaTelegramSession) -> None:
        self.luna_sessions[str(session.chat_id)] = LunaTelegramSession(
            chat_id=str(session.chat_id),
            active_run_id=session.active_run_id,
            history=list(session.history),
            updated_at=session.updated_at,
        )

    def save_governance_rollup(self, rollup: GovernanceRollupRecord) -> None:
        next_id = len(self.governance_rollups) + 1
        self.governance_rollups.append(
            GovernanceRollupRecord(
                id=rollup.id if rollup.id is not None else next_id,
                ist_date=rollup.ist_date,
                rollup_type=rollup.rollup_type,
                payload=dict(rollup.payload),
                created_at=rollup.created_at,
            )
        )

    def list_governance_rollups(
        self,
        ist_date: str | None = None,
        rollup_type: str | None = None,
        limit: int = 20,
    ) -> list[GovernanceRollupRecord]:
        items = [
            r
            for r in reversed(self.governance_rollups)
            if (ist_date is None or r.ist_date == ist_date)
            and (rollup_type is None or r.rollup_type == rollup_type)
        ]
        return items[:limit]

    def get_latest_governance_rollup(
        self,
        rollup_type: str | None = None,
        ist_date: str | None = None,
    ) -> GovernanceRollupRecord | None:
        matches = self.list_governance_rollups(
            ist_date=ist_date,
            rollup_type=rollup_type,
            limit=1,
        )
        return matches[0] if matches else None

    def get_latest_approved_charter(self) -> CharterRecord | None:
        approved = [
            c
            for c in self.charters.values()
            if c.status.upper() in {"APPROVED", "ACCEPTED"}
        ]
        if not approved:
            return None
        approved.sort(
            key=lambda c: (
                _ensure_utc(c.approved_at)
                if c.approved_at is not None
                else datetime.min.replace(tzinfo=UTC),
                c.version,
            ),
            reverse=True,
        )
        return approved[0]

    def create_drill_session(self, session: DSDrillSessionRecord) -> DSDrillSessionRecord:
        drill_id = session.id if session.id is not None else self._next_drill_id
        self._next_drill_id = max(self._next_drill_id + 1, drill_id + 1)
        stored = DSDrillSessionRecord(
            id=drill_id,
            run_id=session.run_id,
            ist_date=session.ist_date,
            topic=session.topic,
            difficulty=session.difficulty,
            question_payload=dict(session.question_payload),
            founder_response=session.founder_response,
            seat6_score=session.seat6_score,
            seat6_feedback=(
                dict(session.seat6_feedback) if session.seat6_feedback is not None else None
            ),
            status=session.status,
            created_at=session.created_at,
            graded_at=session.graded_at,
        )
        self.drill_sessions[drill_id] = stored
        return stored

    def get_drill_session(self, drill_id: int) -> DSDrillSessionRecord | None:
        return self.drill_sessions.get(int(drill_id))

    def get_latest_open_drill(self) -> DSDrillSessionRecord | None:
        open_drills = [
            d for d in self.drill_sessions.values() if d.status == "AWAITING_ANSWER"
        ]
        if not open_drills:
            return None
        open_drills.sort(key=lambda d: (_ensure_utc(d.created_at), d.id or 0), reverse=True)
        return open_drills[0]

    def update_drill_grade(
        self,
        drill_id: int,
        *,
        founder_response: str,
        seat6_score: float,
        seat6_feedback: dict[str, Any],
        status: str = "GRADED",
        graded_at: datetime | None = None,
    ) -> DSDrillSessionRecord | None:
        existing = self.drill_sessions.get(int(drill_id))
        if existing is None:
            return None
        updated = DSDrillSessionRecord(
            id=existing.id,
            run_id=existing.run_id,
            ist_date=existing.ist_date,
            topic=existing.topic,
            difficulty=existing.difficulty,
            question_payload=dict(existing.question_payload),
            founder_response=founder_response,
            seat6_score=round(float(seat6_score), 2),
            seat6_feedback=dict(seat6_feedback),
            status=status,
            created_at=existing.created_at,
            graded_at=graded_at or datetime.now(UTC),
        )
        self.drill_sessions[int(drill_id)] = updated
        return updated

    def list_drill_sessions(
        self,
        limit: int = 20,
        status: str | None = None,
    ) -> list[DSDrillSessionRecord]:
        items = [
            d
            for d in self.drill_sessions.values()
            if status is None or d.status == status
        ]
        items.sort(key=lambda d: (_ensure_utc(d.created_at), d.id or 0), reverse=True)
        return items[:limit]

    def get_drill_accuracy_stats(self, days: int = 7) -> dict[str, Any]:
        ist_tz = self._ist_tz()
        cutoff = datetime.now(ist_tz).date() - timedelta(days=max(0, days - 1))
        graded = [
            d
            for d in self.drill_sessions.values()
            if d.status == "GRADED"
            and d.seat6_score is not None
            and _ensure_utc(d.graded_at or d.created_at).astimezone(ist_tz).date() >= cutoff
        ]
        open_count = sum(
            1 for d in self.drill_sessions.values() if d.status == "AWAITING_ANSWER"
        )
        graded_count = len(graded)
        avg_score = (
            round(sum(float(d.seat6_score or 0.0) for d in graded) / graded_count, 2)
            if graded_count > 0
            else 0.0
        )
        passing_count = sum(1 for d in graded if float(d.seat6_score or 0.0) >= 80.0)
        return {
            "window_days": days,
            "graded_count": graded_count,
            "passing_count": passing_count,
            "accuracy_pct": avg_score,
            "charter_kpi_target_pct": 80.0,
            "meets_kpi": graded_count > 0 and avg_score >= 80.0,
            "open_drills_count": open_count,
        }

    def save_job_hunt_target(self, target: JobHuntTargetRecord) -> JobHuntTargetRecord:
        target_id = target.id if target.id is not None else self._next_job_target_id
        self._next_job_target_id = max(self._next_job_target_id + 1, target_id + 1)
        stored = JobHuntTargetRecord(
            id=target_id,
            run_id=target.run_id,
            ist_date=target.ist_date,
            company_tier=target.company_tier,
            role_title=target.role_title,
            target_company=target.target_company,
            mapped_repo=target.mapped_repo,
            pitch_brief=dict(target.pitch_brief),
            qa_status=target.qa_status,
            application_status=target.application_status,
            created_at=target.created_at,
        )
        self.job_hunt_targets[target_id] = stored
        return stored

    def list_job_hunt_targets(
        self,
        limit: int = 20,
        ist_date: str | None = None,
    ) -> list[JobHuntTargetRecord]:
        items = [
            t
            for t in self.job_hunt_targets.values()
            if ist_date is None or t.ist_date == ist_date
        ]
        items.sort(key=lambda t: (_ensure_utc(t.created_at), t.id or 0), reverse=True)
        return items[:limit]

    def get_weekly_job_hunt_stats(self, days: int = 7) -> dict[str, Any]:
        ist_tz = self._ist_tz()
        cutoff = datetime.now(ist_tz).date() - timedelta(days=max(0, days - 1))
        recent = [
            t
            for t in self.job_hunt_targets.values()
            if _ensure_utc(t.created_at).astimezone(ist_tz).date() >= cutoff
        ]
        qa_passed = sum(1 for t in recent if t.qa_status.upper() == "PASSED")
        return {
            "window_days": days,
            "total_targets": len(recent),
            "qa_passed_count": qa_passed,
            "charter_kpi_target": 3,
            "meets_kpi": len(recent) >= 3,
        }

    def save_backtest_run(
        self,
        *,
        run_id: str,
        ist_date: str,
        seed: int,
        rr_target: float,
        max_spread_points: float,
        slippage_points: float,
        params_payload: dict[str, Any] | None = None,
        metrics_payload: dict[str, Any] | None = None,
        seat4_validation: dict[str, Any] | None = None,
        qa_status: str = "PENDING",
        qa_notes: str | None = None,
        promoted: bool = False,
    ) -> BacktestRunRecord:
        bt_id = self._next_backtest_id
        self._next_backtest_id += 1
        record = BacktestRunRecord(
            id=bt_id,
            run_id=run_id,
            ist_date=ist_date,
            seed=seed,
            rr_target=rr_target,
            max_spread_points=max_spread_points,
            slippage_points=slippage_points,
            params_payload=dict(params_payload) if params_payload else {},
            metrics_payload=dict(metrics_payload) if metrics_payload else {},
            seat4_validation=dict(seat4_validation) if seat4_validation else None,
            qa_status=qa_status,
            qa_notes=qa_notes,
            promoted=promoted,
        )
        self.backtest_runs[bt_id] = record
        return record

    def get_backtest_run(self, backtest_id: int) -> BacktestRunRecord | None:
        return self.backtest_runs.get(int(backtest_id))

    def list_backtest_runs(
        self,
        limit: int = 20,
        run_id: str | None = None,
    ) -> list[BacktestRunRecord]:
        items = [
            r
            for r in self.backtest_runs.values()
            if run_id is None or r.run_id == run_id
        ]
        items.sort(key=lambda r: (_ensure_utc(r.created_at), r.id or 0), reverse=True)
        return items[:limit]

    def update_backtest_qa_and_promotion(
        self,
        backtest_id: int,
        *,
        qa_status: str,
        qa_notes: str | None = None,
        promoted: bool,
    ) -> BacktestRunRecord | None:
        existing = self.backtest_runs.get(int(backtest_id))
        if existing is None:
            return None
        updated = BacktestRunRecord(
            id=existing.id,
            run_id=existing.run_id,
            ist_date=existing.ist_date,
            seed=existing.seed,
            rr_target=existing.rr_target,
            max_spread_points=existing.max_spread_points,
            slippage_points=existing.slippage_points,
            params_payload=dict(existing.params_payload),
            metrics_payload=dict(existing.metrics_payload),
            seat4_validation=(
                dict(existing.seat4_validation) if existing.seat4_validation else None
            ),
            qa_status=qa_status,
            qa_notes=qa_notes,
            promoted=promoted,
            created_at=existing.created_at,
        )
        self.backtest_runs[int(backtest_id)] = updated
        return updated

    def insert_luna_task(
        self,
        user_prompt: str,
        intent_lane: str,
        target_seat: str,
        *,
        status: str = "queued",
        metadata: Mapping[str, Any] | None = None,
        department: str | None = None,
        repo_target: str | None = None,
        branch_name: str | None = None,
        verify_cmd: str | None = None,
    ) -> dict[str, Any]:
        from core.seat_memory import resolve_seat_department

        task_id = str(uuid4())
        now = datetime.now(UTC)
        resolved_dept = resolve_seat_department(target_seat, explicit_department=department)
        row: dict[str, Any] = {
            "task_id": task_id,
            "user_prompt": user_prompt,
            "intent_lane": intent_lane,
            "target_seat": target_seat,
            "status": status,
            "department": resolved_dept,
            "repo_target": repo_target,
            "branch_name": branch_name,
            "verify_cmd": verify_cmd,
            "metadata": dict(metadata) if metadata else {},
            "created_at": now,
            "updated_at": now,
        }
        self.luna_tasks.append(row)
        return dict(row)

    def get_luna_task_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {
            "queued": 0,
            "running": 0,
            "blocked": 0,
            "done": 0,
            "total": 0,
        }
        for task in self.luna_tasks:
            st = str(task.get("status") or "queued").lower()
            counts[st] = counts.get(st, 0) + 1
            counts["total"] += 1
        return counts

    def list_open_luna_tasks(self, limit: int = 5) -> list[dict[str, Any]]:
        open_rows = [
            dict(task)
            for task in reversed(self.luna_tasks)
            if str(task.get("status") or "").lower() not in {"done", "vetoed"}
        ]
        return open_rows[: max(1, int(limit))]

    def get_nova_audit(self, audit_id: str) -> dict[str, Any] | None:
        target = str(audit_id).strip()
        for audit in self.nova_audits:
            if str(audit.get("audit_id") or "") == target:
                return dict(audit)
        return None

    def update_luna_task_status(
        self,
        task_id: str,
        status: str,
        *,
        user_prompt: str | None = None,
        metadata_patch: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        target = str(task_id).strip()
        for task in self.luna_tasks:
            if str(task.get("task_id") or "") == target:
                task["status"] = status
                if user_prompt is not None:
                    task["user_prompt"] = user_prompt
                if metadata_patch:
                    meta = dict(task.get("metadata") or {})
                    meta.update(metadata_patch)
                    task["metadata"] = meta
                task["updated_at"] = datetime.now(UTC)
                return dict(task)
        return None

    def insert_founder_override(
        self,
        *,
        task_id: str,
        audit_id: str,
        nova_verdict: str,
        outcome_status: str = "pending",
        notes: str | None = None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "override_id": str(uuid4()),
            "task_id": str(task_id),
            "audit_id": str(audit_id),
            "nova_verdict": nova_verdict,
            "outcome_status": outcome_status,
            "notes": notes,
            "created_at": datetime.now(UTC),
        }
        self.founder_overrides.append(row)
        return dict(row)

    def append_luna_chat_log(
        self,
        chat_id: int | str,
        role: str,
        content: str,
        *,
        persona_used: str = "Luna",
        is_standby: bool = False,
        latency_ms: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        normalized_chat_id = (
            int(chat_id) if str(chat_id).lstrip("-").isdigit() else str(chat_id)
        )
        self.luna_chat_logs.append(
            {
                "id": len(self.luna_chat_logs) + 1,
                "chat_id": normalized_chat_id,
                "role": role,
                "persona_used": persona_used,
                "is_standby": bool(is_standby),
                "content": content,
                "latency_ms": int(latency_ms),
                "cost_usd": float(cost_usd),
                "created_at": datetime.now(UTC),
            }
        )

    def get_recent_luna_chat_log(
        self,
        chat_id: int | str,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        target = str(chat_id)
        filtered = [row for row in self.luna_chat_logs if str(row["chat_id"]) == target]
        return [dict(row) for row in filtered[-max(1, limit) :]]

    def get_luna_memories(
        self,
        limit: int = 10,
        *,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = [
            dict(row)
            for row in self.luna_memories.values()
            if category is None or row.get("category") == category
        ]
        rows.sort(
            key=lambda r: r.get("updated_at") or datetime.min.replace(tzinfo=UTC),
            reverse=True,
        )
        return rows[: max(1, limit)]

    def upsert_luna_memory(
        self,
        category: str,
        key: str,
        value: str,
    ) -> None:
        now = datetime.now(UTC)
        existing = self.luna_memories.get(key)
        mem_id = existing["id"] if existing else self._next_luna_memory_id
        if not existing:
            self._next_luna_memory_id += 1
        self.luna_memories[key] = {
            "id": mem_id,
            "category": category,
            "key": key,
            "value": value,
            "updated_at": now,
        }

    def save_luna_note(
        self,
        note: str,
        *,
        chat_id: str | None = None,
        source: str = "luna",
    ) -> dict[str, Any]:
        cleaned = str(note or "").strip()
        row = {
            "id": self._next_luna_note_id,
            "chat_id": str(chat_id) if chat_id is not None else None,
            "note": cleaned,
            "source": str(source or "luna"),
            "created_at": datetime.now(UTC),
        }
        self._next_luna_note_id += 1
        self.luna_notes.append(row)
        return dict(row)

    def get_luna_notes(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = list(reversed(self.luna_notes))
        return [dict(r) for r in rows[: max(1, int(limit))]]


class PostgresLedgerRepository:
    """PostgreSQL-backed ledger repository using psycopg v3 ConnectionPool."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        settings: Settings | None = None,
        telegram_bridge: SpendAlertSender | None = None,
    ) -> None:
        self._pool = pool
        self._settings = settings
        self._telegram_bridge = telegram_bridge

    @classmethod
    def from_dsn(
        cls,
        dsn: str,
        min_size: int = 1,
        max_size: int = 5,
        *,
        settings: Settings | None = None,
        telegram_bridge: SpendAlertSender | None = None,
    ) -> "PostgresLedgerRepository":
        pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            open=True,
            **build_pool_options(check=getattr(ConnectionPool, "check_connection", None)),
        )
        return cls(pool=pool, settings=settings, telegram_bridge=telegram_bridge)

    def close(self) -> None:
        self._pool.close()

    def set_telegram_bridge(self, bridge: SpendAlertSender | None) -> None:
        self._telegram_bridge = bridge

    def _ist_tz(self) -> ZoneInfo:
        if self._settings is not None:
            return ZoneInfo(self._settings.ist_timezone)
        return IST_TZ

    def _run_with_retry(self, operation: Callable[[Any], _T]) -> _T:
        """Execute a database operation, retrying once on a fresh pooled connection."""
        for attempt in range(2):
            try:
                with self._pool.connection() as conn:
                    return operation(conn)
            except (psycopg.OperationalError, psycopg.InterfaceError):
                if attempt == 1:
                    raise
        raise AssertionError("Unreachable retry termination")

    def ensure_schema(self) -> None:
        """Create all required Aurelia tables and indexes idempotently."""

        def _op(conn: Any) -> None:
            for statement in SCHEMA_STATEMENTS:
                conn.execute(statement)

        self._run_with_retry(_op)

    def record_spend(self, entry: SpendEntry) -> None:
        from core.seat_memory import resolve_seat_department

        resolved_dept = resolve_seat_department(
            entry.seat_id, explicit_department=entry.department
        )
        insert_sql = """
            INSERT INTO spend_ledger (
                created_at, seat_id, role_name, model_name, run_id,
                input_tokens, output_tokens, cached_tokens, cost_usd, is_batch, department
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        daily_sql = """
            SELECT COALESCE(SUM(cost_usd), 0)::double precision
            FROM spend_ledger
            WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date = %s
        """
        claim_alert_sql = """
            INSERT INTO telegram_alerts_sent (ist_date, alert_level)
            VALUES (%s, %s)
            ON CONFLICT (ist_date, alert_level) DO NOTHING
            RETURNING ist_date
        """
        freeze_sql = """
            INSERT INTO system_state (key, value, updated_at)
            VALUES (%s, %s, NOW())
            ON CONFLICT (key) DO UPDATE SET
                value = EXCLUDED.value,
                updated_at = NOW()
        """

        created_at = _ensure_utc(entry.created_at)
        ist_tz = self._ist_tz()
        ist_date_obj = created_at.astimezone(ist_tz).date()
        ist_date_str = ist_date_obj.isoformat()
        soft_cap = self._settings.daily_soft_cap_usd if self._settings is not None else 2.50
        hard_cap = self._settings.daily_hard_cap_usd if self._settings is not None else 4.00

        params = (
            created_at,
            entry.seat_id,
            entry.role_name,
            entry.model_name,
            entry.run_id,
            entry.input_tokens,
            entry.output_tokens,
            entry.cached_tokens,
            entry.cost_usd,
            entry.is_batch,
            resolved_dept,
        )

        def _op(conn: Any) -> tuple[str, float, str] | None:
            conn.execute(insert_sql, params)
            row = conn.execute(daily_sql, (ist_date_obj,)).fetchone()
            daily_spend = float(row[0]) if row and row[0] is not None else 0.0

            if daily_spend >= hard_cap:
                if ist_date_obj == datetime.now(ist_tz).date():
                    conn.execute(freeze_sql, ("system_frozen", Jsonb(True)))
                    conn.execute(
                        freeze_sql,
                        (
                            "system_frozen_reason",
                            Jsonb(
                                {
                                    "frozen": True,
                                    "reason": (
                                        f"Daily IST spend ${daily_spend:.4f} reached "
                                        f"${hard_cap:.2f} hard cap."
                                    ),
                                }
                            ),
                        ),
                    )
                claimed = conn.execute(claim_alert_sql, (ist_date_str, "HARD_CAP")).fetchone()
                if claimed is not None:
                    return (
                        "HARD_CAP",
                        daily_spend,
                        f"Daily IST spend ${daily_spend:.4f} reached ${hard_cap:.2f} hard cap.",
                    )
            elif daily_spend >= soft_cap:
                claimed = conn.execute(claim_alert_sql, (ist_date_str, "SOFT_CAP")).fetchone()
                if claimed is not None:
                    return (
                        "SOFT_CAP",
                        daily_spend,
                        f"Daily IST spend ${daily_spend:.4f} reached ${soft_cap:.2f} soft cap.",
                    )
            return None

        alert_to_send = self._run_with_retry(_op)
        if alert_to_send is not None:
            bridge = self._telegram_bridge
            if bridge is None:
                from aurelia.telegram_bridge import TelegramBridge

                active_settings = self._settings or get_settings()
                bridge = TelegramBridge(settings=active_settings, ledger=self)
            level, total_spend, details = alert_to_send
            try:
                bridge.send_spend_alert(level, total_spend, ist_date_str, details)
            except Exception:
                logger.warning(
                    "Failed to dispatch Telegram spend alert level=%s date=%s",
                    level,
                    ist_date_str,
                    exc_info=True,
                )

    def get_daily_spend_ist(self, target_date: date | None = None) -> float:
        day = target_date or datetime.now(self._ist_tz()).date()
        sql = """
            SELECT COALESCE(SUM(cost_usd), 0)::double precision
            FROM spend_ledger
            WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (day,)).fetchone())
        return float(row[0]) if row else 0.0

    def get_daily_spend_breakdown_ist(self, target_date: date | None = None) -> dict[str, float]:
        day = target_date or datetime.now(self._ist_tz()).date()
        sql = """
            SELECT seat_id, COALESCE(SUM(cost_usd), 0)::double precision
            FROM spend_ledger
            WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date = %s
            GROUP BY seat_id
            ORDER BY seat_id
        """
        rows = self._run_with_retry(lambda conn: conn.execute(sql, (day,)).fetchall())
        return {str(row[0]): round(float(row[1]), 8) for row in (rows or [])}

    def upsert_board_packet(self, packet: BoardPacketRecord) -> None:
        sql = """
            INSERT INTO board_packets (
                created_at, run_id, origin_seat, title, payload,
                qa_status, ceo_status, founder_verdict, founder_feedback
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id) DO UPDATE SET
                origin_seat = EXCLUDED.origin_seat,
                title = EXCLUDED.title,
                payload = EXCLUDED.payload,
                qa_status = EXCLUDED.qa_status,
                ceo_status = EXCLUDED.ceo_status,
                founder_verdict = EXCLUDED.founder_verdict,
                founder_feedback = EXCLUDED.founder_feedback
        """
        params = (
            packet.created_at,
            packet.run_id,
            packet.origin_seat,
            packet.title,
            Jsonb(packet.payload),
            packet.qa_status,
            packet.ceo_status,
            packet.founder_verdict,
            packet.founder_feedback,
        )
        self._run_with_retry(lambda conn: conn.execute(sql, params))

    def get_board_packet(self, run_id: str) -> BoardPacketRecord | None:
        sql = """
            SELECT
                created_at, run_id, origin_seat, title, payload,
                qa_status, ceo_status, founder_verdict, founder_feedback
            FROM board_packets
            WHERE run_id = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (run_id,)).fetchone())
        if not row:
            return None
        return BoardPacketRecord(
            created_at=row[0],
            run_id=row[1],
            origin_seat=row[2],
            title=row[3],
            payload=_coerce_json_dict(row[4]),
            qa_status=row[5],
            ceo_status=row[6],
            founder_verdict=row[7],
            founder_feedback=row[8],
        )

    def list_pending_board_packets(self, limit: int = 10) -> list[BoardPacketRecord]:
        sql = """
            SELECT
                created_at, run_id, origin_seat, title, payload,
                qa_status, ceo_status, founder_verdict, founder_feedback
            FROM board_packets
            WHERE founder_verdict = 'PENDING'
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        rows = self._run_with_retry(lambda conn: conn.execute(sql, (limit,)).fetchall())
        return [
            BoardPacketRecord(
                created_at=row[0],
                run_id=row[1],
                origin_seat=row[2],
                title=row[3],
                payload=_coerce_json_dict(row[4]),
                qa_status=row[5],
                ceo_status=row[6],
                founder_verdict=row[7],
                founder_feedback=row[8],
            )
            for row in (rows or [])
        ]

    def get_founder_escape_stats(self) -> tuple[int, int]:
        sql = """
            SELECT
                COUNT(*) FILTER (
                    WHERE founder_verdict IN ('ACCEPTED', 'APPROVED', 'REJECTED')
                ) AS total_reviewed,
                COUNT(*) FILTER (WHERE founder_verdict = 'REJECTED') AS rejected_count
            FROM board_packets
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql).fetchone())
        if not row:
            return 0, 0
        return int(row[0]), int(row[1])

    def upsert_scrum_rollup(self, rollup: ScrumRollupRecord) -> None:
        sql = """
            INSERT INTO scrum_rollups (
                scrum_date, seat_updates, blockers, eod_ceo_brief, escalated
            ) VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (scrum_date) DO UPDATE SET
                seat_updates = EXCLUDED.seat_updates,
                blockers = EXCLUDED.blockers,
                eod_ceo_brief = EXCLUDED.eod_ceo_brief,
                escalated = EXCLUDED.escalated
        """
        params = (
            rollup.scrum_date,
            Jsonb(rollup.seat_updates),
            Jsonb(rollup.blockers),
            rollup.eod_ceo_brief,
            rollup.escalated,
        )
        self._run_with_retry(lambda conn: conn.execute(sql, params))

    def is_system_frozen(self) -> bool:
        sql = "SELECT value FROM system_state WHERE key = 'system_frozen'"
        row = self._run_with_retry(lambda conn: conn.execute(sql).fetchone())
        if not row or row[0] is None:
            return False
        value = row[0]
        if isinstance(value, bool):
            return value
        if isinstance(value, dict):
            return bool(value.get("frozen", False))
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)

    def set_system_frozen(self, frozen: bool, reason: str = "") -> None:
        sql = """
            INSERT INTO system_state (key, value, updated_at)
            VALUES (%s, %s, NOW())
            ON CONFLICT (key) DO UPDATE SET
                value = EXCLUDED.value,
                updated_at = NOW()
        """

        def _op(conn: Any) -> None:
            conn.execute(sql, ("system_frozen", Jsonb(bool(frozen))))
            if reason or not frozen:
                conn.execute(
                    sql,
                    (
                        "system_frozen_reason",
                        Jsonb({"frozen": bool(frozen), "reason": reason}),
                    ),
                )

        self._run_with_retry(_op)

    def save_charter(self, run_id: UUID, charter_json: dict[str, Any], status: str) -> None:
        run_uuid = run_id if isinstance(run_id, UUID) else UUID(str(run_id))
        approved_at = datetime.now(UTC) if status.upper() in {"APPROVED", "ACCEPTED"} else None
        sql = """
            INSERT INTO institutional_charters (
                version, run_id, charter_json, status, approved_at
            ) VALUES (
                COALESCE((SELECT MAX(version) FROM institutional_charters), 0) + 1,
                %s,
                %s,
                %s,
                %s
            )
            ON CONFLICT (run_id) DO UPDATE SET
                charter_json = EXCLUDED.charter_json,
                status = EXCLUDED.status,
                approved_at = COALESCE(EXCLUDED.approved_at, institutional_charters.approved_at)
        """
        params = (run_uuid, Jsonb(dict(charter_json)), status, approved_at)
        self._run_with_retry(lambda conn: conn.execute(sql, params))

    def get_charter(self, run_id: UUID) -> CharterRecord | None:
        run_uuid = run_id if isinstance(run_id, UUID) else UUID(str(run_id))
        sql = """
            SELECT version, run_id, charter_json, status, approved_at
            FROM institutional_charters
            WHERE run_id = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (run_uuid,)).fetchone())
        if not row:
            return None
        return CharterRecord(
            version=int(row[0]),
            run_id=row[1] if isinstance(row[1], UUID) else UUID(str(row[1])),
            charter_json=dict(row[2]) if row[2] is not None else {},
            status=str(row[3]),
            approved_at=row[4],
        )

    def claim_telegram_alert(self, ist_date: str, alert_level: str) -> bool:
        sql = """
            INSERT INTO telegram_alerts_sent (ist_date, alert_level)
            VALUES (%s, %s)
            ON CONFLICT (ist_date, alert_level) DO NOTHING
            RETURNING ist_date
        """
        row = self._run_with_retry(
            lambda conn: conn.execute(sql, (str(ist_date), str(alert_level).upper())).fetchone()
        )
        return row is not None

    def get_luna_session(self, chat_id: str) -> LunaTelegramSession | None:
        sql = """
            SELECT chat_id, active_run_id, history, updated_at
            FROM luna_telegram_sessions
            WHERE chat_id = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (str(chat_id),)).fetchone())
        if not row:
            return None
        return LunaTelegramSession(
            chat_id=str(row[0]),
            active_run_id=str(row[1]) if row[1] is not None else None,
            history=_coerce_json_list(row[2]),
            updated_at=row[3] or datetime.now(UTC),
        )

    def upsert_luna_session(self, session: LunaTelegramSession) -> None:
        sql = """
            INSERT INTO luna_telegram_sessions (chat_id, active_run_id, history, updated_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (chat_id) DO UPDATE SET
                active_run_id = EXCLUDED.active_run_id,
                history = EXCLUDED.history,
                updated_at = EXCLUDED.updated_at
        """
        params = (
            str(session.chat_id),
            session.active_run_id,
            Jsonb(list(session.history)),
            _ensure_utc(session.updated_at),
        )
        self._run_with_retry(lambda conn: conn.execute(sql, params))

    def save_governance_rollup(self, rollup: GovernanceRollupRecord) -> None:
        sql = """
            INSERT INTO governance_rollups (ist_date, rollup_type, payload, created_at)
            VALUES (%s, %s, %s, %s)
        """
        params = (
            rollup.ist_date,
            rollup.rollup_type,
            Jsonb(dict(rollup.payload)),
            _ensure_utc(rollup.created_at),
        )
        self._run_with_retry(lambda conn: conn.execute(sql, params))

    def list_governance_rollups(
        self,
        ist_date: str | None = None,
        rollup_type: str | None = None,
        limit: int = 20,
    ) -> list[GovernanceRollupRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if ist_date is not None:
            clauses.append("ist_date = %s")
            params.append(ist_date)
        if rollup_type is not None:
            clauses.append("rollup_type = %s")
            params.append(rollup_type)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, ist_date, rollup_type, payload, created_at
            FROM governance_rollups
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        params.append(limit)
        rows = self._run_with_retry(lambda conn: conn.execute(sql, tuple(params)).fetchall())
        return [
            GovernanceRollupRecord(
                id=int(row[0]),
                ist_date=str(row[1]),
                rollup_type=str(row[2]),
                payload=_coerce_json_dict(row[3]),
                created_at=row[4] or datetime.now(UTC),
            )
            for row in (rows or [])
        ]

    def get_latest_governance_rollup(
        self,
        rollup_type: str | None = None,
        ist_date: str | None = None,
    ) -> GovernanceRollupRecord | None:
        matches = self.list_governance_rollups(
            ist_date=ist_date,
            rollup_type=rollup_type,
            limit=1,
        )
        return matches[0] if matches else None


    def get_latest_approved_charter(self) -> CharterRecord | None:
        sql = """
            SELECT version, run_id, charter_json, status, approved_at
            FROM institutional_charters
            WHERE UPPER(status) IN ('APPROVED', 'ACCEPTED')
            ORDER BY approved_at DESC NULLS LAST, version DESC, id DESC
            LIMIT 1
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql).fetchone())
        if not row:
            return None
        return CharterRecord(
            version=int(row[0]),
            run_id=row[1] if isinstance(row[1], UUID) else UUID(str(row[1])),
            charter_json=_coerce_json_dict(row[2]),
            status=str(row[3]),
            approved_at=row[4],
        )

    @staticmethod
    def _row_to_drill_session(row: Any) -> DSDrillSessionRecord:
        return DSDrillSessionRecord(
            id=int(row[0]),
            run_id=str(row[1]),
            ist_date=str(row[2]),
            topic=str(row[3]),
            difficulty=str(row[4]),
            question_payload=_coerce_json_dict(row[5]),
            founder_response=str(row[6]) if row[6] is not None else None,
            seat6_score=float(row[7]) if row[7] is not None else None,
            seat6_feedback=_coerce_json_dict(row[8]) if row[8] is not None else None,
            status=str(row[9]),
            created_at=row[10] or datetime.now(UTC),
            graded_at=row[11],
        )

    def create_drill_session(self, session: DSDrillSessionRecord) -> DSDrillSessionRecord:
        sql = """
            INSERT INTO ds_drill_sessions (
                run_id, ist_date, topic, difficulty, question_payload,
                founder_response, seat6_score, seat6_feedback, status, created_at, graded_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING
                id, run_id, ist_date, topic, difficulty, question_payload,
                founder_response, seat6_score, seat6_feedback, status, created_at, graded_at
        """
        params = (
            session.run_id,
            session.ist_date,
            session.topic,
            session.difficulty,
            Jsonb(dict(session.question_payload)),
            session.founder_response,
            session.seat6_score,
            Jsonb(dict(session.seat6_feedback)) if session.seat6_feedback is not None else None,
            session.status,
            _ensure_utc(session.created_at),
            _ensure_utc(session.graded_at) if session.graded_at is not None else None,
        )
        row = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchone())
        if not row:
            raise RuntimeError("Failed to insert ds_drill_sessions record.")
        return self._row_to_drill_session(row)

    def get_drill_session(self, drill_id: int) -> DSDrillSessionRecord | None:
        sql = """
            SELECT
                id, run_id, ist_date, topic, difficulty, question_payload,
                founder_response, seat6_score, seat6_feedback, status, created_at, graded_at
            FROM ds_drill_sessions
            WHERE id = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (int(drill_id),)).fetchone())
        return self._row_to_drill_session(row) if row else None

    def get_latest_open_drill(self) -> DSDrillSessionRecord | None:
        sql = """
            SELECT
                id, run_id, ist_date, topic, difficulty, question_payload,
                founder_response, seat6_score, seat6_feedback, status, created_at, graded_at
            FROM ds_drill_sessions
            WHERE status = 'AWAITING_ANSWER'
            ORDER BY created_at DESC, id DESC
            LIMIT 1
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql).fetchone())
        return self._row_to_drill_session(row) if row else None

    def update_drill_grade(
        self,
        drill_id: int,
        *,
        founder_response: str,
        seat6_score: float,
        seat6_feedback: dict[str, Any],
        status: str = "GRADED",
        graded_at: datetime | None = None,
    ) -> DSDrillSessionRecord | None:
        sql = """
            UPDATE ds_drill_sessions
            SET founder_response = %s,
                seat6_score = %s,
                seat6_feedback = %s,
                status = %s,
                graded_at = %s
            WHERE id = %s
            RETURNING
                id, run_id, ist_date, topic, difficulty, question_payload,
                founder_response, seat6_score, seat6_feedback, status, created_at, graded_at
        """
        params = (
            founder_response,
            round(float(seat6_score), 2),
            Jsonb(dict(seat6_feedback)),
            status,
            _ensure_utc(graded_at or datetime.now(UTC)),
            int(drill_id),
        )
        row = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchone())
        return self._row_to_drill_session(row) if row else None

    def list_drill_sessions(
        self,
        limit: int = 20,
        status: str | None = None,
    ) -> list[DSDrillSessionRecord]:
        where_sql = "WHERE status = %s" if status is not None else ""
        sql = f"""
            SELECT
                id, run_id, ist_date, topic, difficulty, question_payload,
                founder_response, seat6_score, seat6_feedback, status, created_at, graded_at
            FROM ds_drill_sessions
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        params: tuple[Any, ...] = (status, limit) if status is not None else (limit,)
        rows = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchall())
        return [self._row_to_drill_session(row) for row in (rows or [])]

    def get_drill_accuracy_stats(self, days: int = 7) -> dict[str, Any]:
        cutoff = datetime.now(self._ist_tz()).date() - timedelta(days=max(0, days - 1))
        sql = """
            SELECT
                COUNT(*) FILTER (
                    WHERE status = 'GRADED'
                      AND seat6_score IS NOT NULL
                      AND (COALESCE(graded_at, created_at) AT TIME ZONE 'Asia/Kolkata')::date >= %s
                ) AS graded_count,
                COUNT(*) FILTER (
                    WHERE status = 'GRADED'
                      AND seat6_score >= 80
                      AND (COALESCE(graded_at, created_at) AT TIME ZONE 'Asia/Kolkata')::date >= %s
                ) AS passing_count,
                COALESCE(
                    AVG(seat6_score) FILTER (
                        WHERE status = 'GRADED'
                          AND seat6_score IS NOT NULL
                          AND (
                              COALESCE(graded_at, created_at) AT TIME ZONE 'Asia/Kolkata'
                          )::date >= %s
                    ),
                    0
                )::double precision AS avg_score,
                COUNT(*) FILTER (WHERE status = 'AWAITING_ANSWER') AS open_drills_count
            FROM ds_drill_sessions
        """
        row = self._run_with_retry(
            lambda conn: conn.execute(sql, (cutoff, cutoff, cutoff)).fetchone()
        )
        if not row:
            return {
                "window_days": days,
                "graded_count": 0,
                "passing_count": 0,
                "accuracy_pct": 0.0,
                "charter_kpi_target_pct": 80.0,
                "meets_kpi": False,
                "open_drills_count": 0,
            }
        graded_count = int(row[0] or 0)
        passing_count = int(row[1] or 0)
        avg_score = round(float(row[2] or 0.0), 2)
        open_count = int(row[3] or 0)
        return {
            "window_days": days,
            "graded_count": graded_count,
            "passing_count": passing_count,
            "accuracy_pct": avg_score,
            "charter_kpi_target_pct": 80.0,
            "meets_kpi": graded_count > 0 and avg_score >= 80.0,
            "open_drills_count": open_count,
        }

    @staticmethod
    def _row_to_job_hunt_target(row: Any) -> JobHuntTargetRecord:
        return JobHuntTargetRecord(
            id=int(row[0]),
            run_id=str(row[1]),
            ist_date=str(row[2]),
            company_tier=str(row[3]),
            role_title=str(row[4]),
            target_company=str(row[5]),
            mapped_repo=str(row[6]),
            pitch_brief=_coerce_json_dict(row[7]),
            qa_status=str(row[8]),
            application_status=str(row[9]),
            created_at=row[10] or datetime.now(UTC),
        )

    def save_job_hunt_target(self, target: JobHuntTargetRecord) -> JobHuntTargetRecord:
        sql = """
            INSERT INTO job_hunt_targets (
                run_id, ist_date, company_tier, role_title, target_company,
                mapped_repo, pitch_brief, qa_status, application_status, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING
                id, run_id, ist_date, company_tier, role_title, target_company,
                mapped_repo, pitch_brief, qa_status, application_status, created_at
        """
        params = (
            target.run_id,
            target.ist_date,
            target.company_tier,
            target.role_title,
            target.target_company,
            target.mapped_repo,
            Jsonb(dict(target.pitch_brief)),
            target.qa_status,
            target.application_status,
            _ensure_utc(target.created_at),
        )
        row = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchone())
        if not row:
            raise RuntimeError("Failed to insert job_hunt_targets record.")
        return self._row_to_job_hunt_target(row)

    def list_job_hunt_targets(
        self,
        limit: int = 20,
        ist_date: str | None = None,
    ) -> list[JobHuntTargetRecord]:
        where_sql = "WHERE ist_date = %s" if ist_date is not None else ""
        sql = f"""
            SELECT
                id, run_id, ist_date, company_tier, role_title, target_company,
                mapped_repo, pitch_brief, qa_status, application_status, created_at
            FROM job_hunt_targets
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        params: tuple[Any, ...] = (ist_date, limit) if ist_date is not None else (limit,)
        rows = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchall())
        return [self._row_to_job_hunt_target(row) for row in (rows or [])]

    def get_weekly_job_hunt_stats(self, days: int = 7) -> dict[str, Any]:
        cutoff = datetime.now(self._ist_tz()).date() - timedelta(days=max(0, days - 1))
        sql = """
            SELECT
                COUNT(*) FILTER (
                    WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date >= %s
                ) AS total_targets,
                COUNT(*) FILTER (
                    WHERE UPPER(qa_status) = 'PASSED'
                      AND (created_at AT TIME ZONE 'Asia/Kolkata')::date >= %s
                ) AS qa_passed_count
            FROM job_hunt_targets
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (cutoff, cutoff)).fetchone())
        if not row:
            return {
                "window_days": days,
                "total_targets": 0,
                "qa_passed_count": 0,
                "charter_kpi_target": 3,
                "meets_kpi": False,
            }
        total_targets = int(row[0] or 0)
        qa_passed = int(row[1] or 0)
        return {
            "window_days": days,
            "total_targets": total_targets,
            "qa_passed_count": qa_passed,
            "charter_kpi_target": 3,
            "meets_kpi": total_targets >= 3,
        }

    @staticmethod
    def _row_to_backtest_run(row: Any) -> BacktestRunRecord:
        return BacktestRunRecord(
            id=int(row[0]),
            run_id=str(row[1]),
            ist_date=str(row[2]),
            seed=int(row[3]),
            rr_target=float(row[4]),
            max_spread_points=float(row[5]),
            slippage_points=float(row[6]),
            params_payload=_coerce_json_dict(row[7]),
            metrics_payload=_coerce_json_dict(row[8]),
            seat4_validation=_coerce_json_dict(row[9]) if row[9] is not None else None,
            qa_status=str(row[10]),
            qa_notes=str(row[11]) if row[11] is not None else None,
            promoted=bool(row[12]),
            created_at=row[13] or datetime.now(UTC),
        )

    def save_backtest_run(
        self,
        *,
        run_id: str,
        ist_date: str,
        seed: int,
        rr_target: float,
        max_spread_points: float,
        slippage_points: float,
        params_payload: dict[str, Any] | None = None,
        metrics_payload: dict[str, Any] | None = None,
        seat4_validation: dict[str, Any] | None = None,
        qa_status: str = "PENDING",
        qa_notes: str | None = None,
        promoted: bool = False,
    ) -> BacktestRunRecord:
        sql = """
            INSERT INTO xau_backtest_runs (
                run_id, ist_date, seed, rr_target, max_spread_points, slippage_points,
                params_payload, metrics_payload, seat4_validation, qa_status, qa_notes, promoted
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING
                id, run_id, ist_date, seed, rr_target, max_spread_points, slippage_points,
                params_payload, metrics_payload, seat4_validation, qa_status, qa_notes,
                promoted, created_at
        """
        params = (
            run_id,
            ist_date,
            int(seed),
            float(rr_target),
            float(max_spread_points),
            float(slippage_points),
            Jsonb(dict(params_payload or {})),
            Jsonb(dict(metrics_payload or {})),
            Jsonb(dict(seat4_validation)) if seat4_validation is not None else None,
            qa_status,
            qa_notes,
            bool(promoted),
        )
        row = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchone())
        if not row:
            raise RuntimeError("Failed to insert xau_backtest_runs record.")
        return self._row_to_backtest_run(row)

    def get_backtest_run(self, backtest_id: int) -> BacktestRunRecord | None:
        sql = """
            SELECT
                id, run_id, ist_date, seed, rr_target, max_spread_points, slippage_points,
                params_payload, metrics_payload, seat4_validation, qa_status, qa_notes,
                promoted, created_at
            FROM xau_backtest_runs
            WHERE id = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (int(backtest_id),)).fetchone())
        return self._row_to_backtest_run(row) if row else None

    def list_backtest_runs(
        self,
        limit: int = 20,
        run_id: str | None = None,
    ) -> list[BacktestRunRecord]:
        where_sql = "WHERE run_id = %s" if run_id is not None else ""
        sql = f"""
            SELECT
                id, run_id, ist_date, seed, rr_target, max_spread_points, slippage_points,
                params_payload, metrics_payload, seat4_validation, qa_status, qa_notes,
                promoted, created_at
            FROM xau_backtest_runs
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        params: tuple[Any, ...] = (run_id, limit) if run_id is not None else (limit,)
        rows = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchall())
        return [self._row_to_backtest_run(row) for row in (rows or [])]

    def update_backtest_qa_and_promotion(
        self,
        backtest_id: int,
        *,
        qa_status: str,
        qa_notes: str | None = None,
        promoted: bool,
    ) -> BacktestRunRecord | None:
        sql = """
            UPDATE xau_backtest_runs
            SET qa_status = %s,
                qa_notes = %s,
                promoted = %s
            WHERE id = %s
            RETURNING
                id, run_id, ist_date, seed, rr_target, max_spread_points, slippage_points,
                params_payload, metrics_payload, seat4_validation, qa_status, qa_notes,
                promoted, created_at
        """
        params = (qa_status, qa_notes, bool(promoted), int(backtest_id))
        row = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchone())
        return self._row_to_backtest_run(row) if row else None

    def insert_luna_task(
        self,
        user_prompt: str,
        intent_lane: str,
        target_seat: str,
        *,
        status: str = "queued",
        metadata: Mapping[str, Any] | None = None,
        department: str | None = None,
        repo_target: str | None = None,
        branch_name: str | None = None,
        verify_cmd: str | None = None,
    ) -> dict[str, Any]:
        from core.seat_memory import resolve_seat_department

        resolved_dept = resolve_seat_department(target_seat, explicit_department=department)
        sql = """
            INSERT INTO luna_tasks (
                user_prompt, intent_lane, target_seat, status, metadata,
                department, repo_target, branch_name, verify_cmd
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING task_id, user_prompt, intent_lane, target_seat,
                      status, metadata, created_at, updated_at,
                      department, repo_target, branch_name, verify_cmd
        """
        params = (
            user_prompt,
            intent_lane,
            target_seat,
            status,
            Jsonb(dict(metadata) if metadata else {}),
            resolved_dept,
            repo_target,
            branch_name,
            verify_cmd,
        )
        row = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchone())
        if not row:
            return {
                "task_id": "",
                "user_prompt": user_prompt,
                "intent_lane": intent_lane,
                "target_seat": target_seat,
                "status": status,
                "department": resolved_dept,
                "repo_target": repo_target,
                "branch_name": branch_name,
                "verify_cmd": verify_cmd,
                "metadata": dict(metadata) if metadata else {},
            }
        return {
            "task_id": str(row[0]),
            "user_prompt": str(row[1]),
            "intent_lane": str(row[2]),
            "target_seat": str(row[3]),
            "status": str(row[4]),
            "metadata": _coerce_json_dict(row[5]),
            "created_at": row[6],
            "updated_at": row[7],
            "department": str(row[8]) if len(row) > 8 and row[8] is not None else resolved_dept,
            "repo_target": str(row[9]) if len(row) > 9 and row[9] is not None else repo_target,
            "branch_name": str(row[10]) if len(row) > 10 and row[10] is not None else branch_name,
            "verify_cmd": str(row[11]) if len(row) > 11 and row[11] is not None else verify_cmd,
        }

    def get_luna_task_counts(self) -> dict[str, int]:
        sql = """
            SELECT status, COUNT(*)
            FROM luna_tasks
            GROUP BY status
        """
        rows = self._run_with_retry(lambda conn: conn.execute(sql).fetchall())
        counts: dict[str, int] = {
            "queued": 0,
            "running": 0,
            "blocked": 0,
            "done": 0,
            "total": 0,
        }
        for row in rows or []:
            st = str(row[0] or "queued").lower()
            cnt = int(row[1] or 0)
            counts[st] = counts.get(st, 0) + cnt
            counts["total"] += cnt
        return counts

    def list_open_luna_tasks(self, limit: int = 5) -> list[dict[str, Any]]:
        sql = """
            SELECT task_id, user_prompt, intent_lane, target_seat,
                   status, metadata, created_at, updated_at
            FROM luna_tasks
            WHERE status NOT IN ('done', 'vetoed')
            ORDER BY created_at DESC
            LIMIT %s
        """
        rows = self._run_with_retry(
            lambda conn: conn.execute(sql, (max(1, int(limit)),)).fetchall()
        )
        return [
            {
                "task_id": str(row[0]),
                "user_prompt": str(row[1]),
                "intent_lane": str(row[2]),
                "target_seat": str(row[3]),
                "status": str(row[4]),
                "metadata": _coerce_json_dict(row[5]),
                "created_at": row[6],
                "updated_at": row[7],
            }
            for row in (rows or [])
        ]

    def get_nova_audit(self, audit_id: str) -> dict[str, Any] | None:
        sql = """
            SELECT audit_id, task_id, persona_used, model_used, is_standby,
                   verdict, risk_flags, blunt_reason, counter_proposal,
                   action_plan, latency_ms, cost_usd, created_at
            FROM nova_audits
            WHERE audit_id = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (audit_id,)).fetchone())
        if not row:
            return None
        return {
            "audit_id": str(row[0]),
            "task_id": str(row[1]) if row[1] is not None else "",
            "persona_used": str(row[2] or "Nova"),
            "model_used": str(row[3] or ""),
            "is_standby": bool(row[4]),
            "verdict": str(row[5] or ""),
            "risk_flags": list(row[6]) if isinstance(row[6], list) else [],
            "blunt_reason": str(row[7] or ""),
            "counter_proposal": str(row[8]) if row[8] is not None else None,
            "action_plan": list(row[9]) if isinstance(row[9], list) else [],
            "latency_ms": int(row[10] or 0),
            "cost_usd": float(row[11] or 0.0),
            "created_at": row[12],
        }

    def update_luna_task_status(
        self,
        task_id: str,
        status: str,
        *,
        user_prompt: str | None = None,
        metadata_patch: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        set_clauses = ["status = %s", "updated_at = NOW()"]
        params: list[Any] = [status]
        if user_prompt is not None:
            set_clauses.append("user_prompt = %s")
            params.append(user_prompt)
        if metadata_patch:
            set_clauses.append("metadata = COALESCE(metadata, '{}'::jsonb) || %s")
            params.append(Jsonb(dict(metadata_patch)))
        params.append(task_id)
        sql = f"""
            UPDATE luna_tasks
            SET {", ".join(set_clauses)}
            WHERE task_id = %s
            RETURNING task_id, user_prompt, intent_lane, target_seat,
                      status, metadata, created_at, updated_at
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, tuple(params)).fetchone())
        if not row:
            return None
        return {
            "task_id": str(row[0]),
            "user_prompt": str(row[1]),
            "intent_lane": str(row[2]),
            "target_seat": str(row[3]),
            "status": str(row[4]),
            "metadata": _coerce_json_dict(row[5]),
            "created_at": row[6],
            "updated_at": row[7],
        }

    def insert_founder_override(
        self,
        *,
        task_id: str,
        audit_id: str,
        nova_verdict: str,
        outcome_status: str = "pending",
        notes: str | None = None,
    ) -> dict[str, Any]:
        sql = """
            INSERT INTO founder_overrides (task_id, audit_id, nova_verdict, outcome_status, notes)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING override_id, task_id, audit_id, nova_verdict,
                      outcome_status, notes, created_at
        """
        params = (task_id, audit_id, nova_verdict, outcome_status, notes)
        row = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchone())
        if not row:
            return {
                "override_id": "",
                "task_id": task_id,
                "audit_id": audit_id,
                "nova_verdict": nova_verdict,
                "outcome_status": outcome_status,
                "notes": notes,
            }
        return {
            "override_id": str(row[0]),
            "task_id": str(row[1]),
            "audit_id": str(row[2]),
            "nova_verdict": str(row[3]),
            "outcome_status": str(row[4]),
            "notes": row[5],
            "created_at": row[6],
        }

    def append_luna_chat_log(
        self,
        chat_id: int | str,
        role: str,
        content: str,
        *,
        persona_used: str = "Luna",
        is_standby: bool = False,
        latency_ms: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        sql = """
            INSERT INTO luna_chat_log (
                chat_id, role, persona_used, is_standby, content, latency_ms, cost_usd
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        normalized_chat_id = (
            int(chat_id) if str(chat_id).lstrip("-").isdigit() else str(chat_id)
        )
        params = (
            normalized_chat_id,
            role,
            persona_used,
            bool(is_standby),
            content,
            int(latency_ms),
            float(cost_usd),
        )
        self._run_with_retry(lambda conn: conn.execute(sql, params))

    def get_recent_luna_chat_log(
        self,
        chat_id: int | str,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT id, chat_id, role, persona_used, is_standby, content,
                   latency_ms, cost_usd, created_at
            FROM luna_chat_log
            WHERE chat_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        normalized_chat_id = (
            int(chat_id) if str(chat_id).lstrip("-").isdigit() else str(chat_id)
        )
        rows = self._run_with_retry(
            lambda conn: conn.execute(sql, (normalized_chat_id, max(1, int(limit)))).fetchall()
        )
        results = [
            {
                "id": int(row[0]),
                "chat_id": int(row[1]) if str(row[1]).lstrip("-").isdigit() else str(row[1]),
                "role": str(row[2]),
                "persona_used": str(row[3]),
                "is_standby": bool(row[4]),
                "content": str(row[5]),
                "latency_ms": int(row[6] or 0),
                "cost_usd": float(row[7] or 0.0),
                "created_at": row[8],
            }
            for row in (rows or [])
        ]
        results.reverse()
        return results

    def get_luna_memories(
        self,
        limit: int = 10,
        *,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        if category is not None:
            sql = """
                SELECT id, category, key, value, updated_at
                FROM luna_memory
                WHERE category = %s
                ORDER BY updated_at DESC, id DESC
                LIMIT %s
            """
            params: tuple[Any, ...] = (category, max(1, int(limit)))
        else:
            sql = """
                SELECT id, category, key, value, updated_at
                FROM luna_memory
                ORDER BY updated_at DESC, id DESC
                LIMIT %s
            """
            params = (max(1, int(limit)),)
        rows = self._run_with_retry(lambda conn: conn.execute(sql, params).fetchall())
        return [
            {
                "id": int(row[0]),
                "category": str(row[1]),
                "key": str(row[2]),
                "value": str(row[3]),
                "updated_at": row[4],
            }
            for row in (rows or [])
        ]

    def upsert_luna_memory(
        self,
        category: str,
        key: str,
        value: str,
    ) -> None:
        sql = """
            INSERT INTO luna_memory (category, key, value, updated_at)
            VALUES (%s, %s, %s, NOW())
            ON CONFLICT (key) DO UPDATE SET
                category = EXCLUDED.category,
                value = EXCLUDED.value,
                updated_at = NOW()
        """
        self._run_with_retry(lambda conn: conn.execute(sql, (category, key, value)))

    def _ensure_luna_notes_table(self) -> None:
        ddl = """
            CREATE TABLE IF NOT EXISTS luna_notes (
                id SERIAL PRIMARY KEY,
                chat_id TEXT NULL,
                note TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'luna',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """
        self._run_with_retry(lambda conn: conn.execute(ddl))

    def save_luna_note(
        self,
        note: str,
        *,
        chat_id: str | None = None,
        source: str = "luna",
    ) -> dict[str, Any]:
        self._ensure_luna_notes_table()
        cleaned = str(note or "").strip()
        sql = """
            INSERT INTO luna_notes (chat_id, note, source)
            VALUES (%s, %s, %s)
            RETURNING id, chat_id, note, source, created_at
        """
        row = self._run_with_retry(
            lambda conn: conn.execute(sql, (chat_id, cleaned, source)).fetchone()
        )
        if not row:
            return {
                "id": 0,
                "chat_id": chat_id,
                "note": cleaned,
                "source": source,
                "created_at": datetime.now(UTC),
            }
        return {
            "id": int(row[0]),
            "chat_id": row[1],
            "note": str(row[2]),
            "source": str(row[3]),
            "created_at": row[4],
        }

    def get_luna_notes(self, limit: int = 10) -> list[dict[str, Any]]:
        self._ensure_luna_notes_table()
        sql = """
            SELECT id, chat_id, note, source, created_at
            FROM luna_notes
            ORDER BY created_at DESC, id DESC
            LIMIT %s
        """
        rows = self._run_with_retry(
            lambda conn: conn.execute(sql, (max(1, int(limit)),)).fetchall()
        )
        return [
            {
                "id": int(row[0]),
                "chat_id": row[1],
                "note": str(row[2]),
                "source": str(row[3]),
                "created_at": row[4],
            }
            for row in (rows or [])
        ]
