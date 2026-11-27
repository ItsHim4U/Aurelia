"""Deterministic spend math, governance gates, and ledger persistence."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol, TypeVar
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from aurelia.config import LOCKED_ROSTER, SeatSpec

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


class LedgerRepository(Protocol):
    """Storage interface for spend telemetry, board packets, and governance state."""

    def record_spend(self, entry: SpendEntry) -> None: ...

    def get_daily_spend_ist(self, target_date: date | None = None) -> float: ...

    def upsert_board_packet(self, packet: BoardPacketRecord) -> None: ...

    def get_board_packet(self, run_id: str) -> BoardPacketRecord | None: ...

    def get_founder_escape_stats(self) -> tuple[int, int]:
        """Return (total_reviewed_packets, rejected_packets)."""
        ...

    def upsert_scrum_rollup(self, rollup: ScrumRollupRecord) -> None: ...

    def is_system_frozen(self) -> bool: ...

    def set_system_frozen(self, frozen: bool, reason: str = "") -> None: ...

    def save_charter(self, run_id: UUID, charter_json: dict[str, Any], status: str) -> None: ...


class InMemoryLedgerRepository:
    """Deterministic in-memory ledger repository for offline tests."""

    def __init__(self) -> None:
        self.spend_entries: list[SpendEntry] = []
        self.board_packets: dict[str, BoardPacketRecord] = {}
        self.scrum_rollups: dict[date, ScrumRollupRecord] = {}
        self.system_state: dict[str, Any] = {"system_frozen": False}
        self.freeze_reason: str = ""
        self.charters: dict[UUID, CharterRecord] = {}

    def record_spend(self, entry: SpendEntry) -> None:
        self.spend_entries.append(entry)

    def get_daily_spend_ist(self, target_date: date | None = None) -> float:
        day = target_date or datetime.now(IST_TZ).date()
        total = sum(
            entry.cost_usd
            for entry in self.spend_entries
            if entry.created_at.astimezone(IST_TZ).date() == day
        )
        return round(total, 8)

    def upsert_board_packet(self, packet: BoardPacketRecord) -> None:
        self.board_packets[packet.run_id] = packet

    def get_board_packet(self, run_id: str) -> BoardPacketRecord | None:
        return self.board_packets.get(run_id)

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


class PostgresLedgerRepository:
    """PostgreSQL-backed ledger repository using psycopg v3 ConnectionPool."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @classmethod
    def from_dsn(cls, dsn: str, min_size: int = 1, max_size: int = 5) -> "PostgresLedgerRepository":
        pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            open=True,
            **build_pool_options(check=getattr(ConnectionPool, "check_connection", None)),
        )
        return cls(pool=pool)

    def close(self) -> None:
        self._pool.close()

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

    def record_spend(self, entry: SpendEntry) -> None:
        sql = """
            INSERT INTO spend_ledger (
                created_at, seat_id, role_name, model_name, run_id,
                input_tokens, output_tokens, cached_tokens, cost_usd, is_batch
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        params = (
            entry.created_at,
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
        self._run_with_retry(lambda conn: conn.execute(sql, params))

    def get_daily_spend_ist(self, target_date: date | None = None) -> float:
        day = target_date or datetime.now(IST_TZ).date()
        sql = """
            SELECT COALESCE(SUM(cost_usd), 0)::double precision
            FROM spend_ledger
            WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date = %s
        """
        row = self._run_with_retry(lambda conn: conn.execute(sql, (day,)).fetchone())
        return float(row[0]) if row else 0.0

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
            payload=dict(row[4]) if row[4] is not None else {},
            qa_status=row[5],
            ceo_status=row[6],
            founder_verdict=row[7],
            founder_feedback=row[8],
        )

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
