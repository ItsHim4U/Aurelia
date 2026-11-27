"""Deterministic spend math, governance gates, and ledger persistence."""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol, TypeVar
from uuid import UUID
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
        is_batch BOOLEAN NOT NULL DEFAULT FALSE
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
        insert_sql = """
            INSERT INTO spend_ledger (
                created_at, seat_id, role_name, model_name, run_id,
                input_tokens, output_tokens, cached_tokens, cost_usd, is_batch
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
