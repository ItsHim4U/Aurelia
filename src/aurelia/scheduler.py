"""Deterministic IST Governance Scheduler (Seat #7): 00:00 reset, 09:30 Scrum, 18:00 EOD."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage

from aurelia.config import Settings, get_active_roster, get_settings
from aurelia.ledger import (
    GovernanceRollupRecord,
    InMemoryLedgerRepository,
    LedgerRepository,
    ScrumRollupRecord,
    check_spend_gate,
)
from aurelia.models import SeatModelRouter, SpendGateBlockedError
from aurelia.nodes import extract_json_dict, response_text
from aurelia.telegram_bridge import TelegramBridge

DAILY_SCRUM_INCLUDED_SEATS: tuple[str, ...] = (
    "2",
    "3",
    "4",
    "5",
    "6",
    "pool_fast",
    "pool_deep",
)
DAILY_SCRUM_EXCLUDED_SEATS: tuple[str, ...] = ("1",)


class ISTGovernanceScheduler:
    """IST (Asia/Kolkata) governance loop owned by Seat #7 (Ops & Telemetry Clerk)."""

    def __init__(
        self,
        *,
        ledger: LedgerRepository | None = None,
        router: SeatModelRouter | None = None,
        telegram_bridge: TelegramBridge | None = None,
        settings: Settings | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ist_tz = ZoneInfo(self.settings.ist_timezone)
        self.ledger: LedgerRepository = ledger or InMemoryLedgerRepository(settings=self.settings)
        self.router = router or SeatModelRouter(ledger=self.ledger, settings=self.settings)
        self.telegram_bridge = telegram_bridge or TelegramBridge(
            settings=self.settings,
            ledger=self.ledger,
            router=self.router,
        )
        self._now_fn = now_fn or (lambda: datetime.now(self.ist_tz))

    def _current_ist_datetime(self) -> datetime:
        current = self._now_fn()
        if current.tzinfo is None:
            return current.replace(tzinfo=self.ist_tz)
        return current.astimezone(self.ist_tz)

    def _resolve_target_date(self, ist_date: str | date | None = None) -> tuple[date, str]:
        if ist_date is None:
            day = self._current_ist_datetime().date()
            return day, day.isoformat()
        if isinstance(ist_date, date):
            return ist_date, ist_date.isoformat()
        parsed = date.fromisoformat(ist_date)
        return parsed, parsed.isoformat()

    def run_midnight_reset(self, ist_date: str | date | None = None) -> dict[str, Any]:
        """00:00 IST: Clear prior-day freeze state, verify new IST day ledger, log attestation."""
        target_date, ist_date_str = self._resolve_target_date(ist_date)
        now_ist = self._current_ist_datetime()
        was_frozen = bool(self.ledger.is_system_frozen() or self.settings.system_frozen)

        self.ledger.set_system_frozen(
            False,
            reason=f"00:00 IST daily governance reset for {ist_date_str}",
        )
        self.settings.system_frozen = False

        daily_spend = self.ledger.get_daily_spend_ist(target_date)
        gate_status = check_spend_gate(
            daily_spend_usd=daily_spend,
            soft_cap=self.settings.daily_soft_cap_usd,
            hard_cap=self.settings.daily_hard_cap_usd,
            seat_key="1",
            system_frozen=False,
            roster=get_active_roster(self.settings),
        )
        payload = {
            "event": "midnight_reset",
            "ist_date": ist_date_str,
            "prior_frozen_cleared": was_frozen,
            "daily_spend_usd": daily_spend,
            "gate_status": gate_status,
            "system_frozen": False,
            "zero_spend": True,
            "attested_at": now_ist.isoformat(),
        }
        self.ledger.save_governance_rollup(
            GovernanceRollupRecord(
                ist_date=ist_date_str,
                rollup_type="MIDNIGHT_RESET",
                payload=payload,
            )
        )
        return {
            "status": "RESET_COMPLETE",
            "ist_date": ist_date_str,
            "rollup_type": "MIDNIGHT_RESET",
            "prior_frozen_cleared": was_frozen,
            "daily_spend_usd": daily_spend,
            "gate_status": gate_status,
            "system_frozen": False,
            "zero_spend": True,
        }

    def run_daily_scrum(self, ist_date: str | date | None = None) -> dict[str, Any]:
        """09:30 IST: Seat #7 facilitates Scrum for #2-#6 + pool; CEO (#1) excluded."""
        target_date, ist_date_str = self._resolve_target_date(ist_date)
        now_ist = self._current_ist_datetime()
        daily_spend = self.ledger.get_daily_spend_ist(target_date)
        is_frozen = bool(
            self.ledger.is_system_frozen()
            or self.settings.system_frozen
            or daily_spend >= self.settings.daily_hard_cap_usd
        )

        if is_frozen:
            halt_payload = {
                "event": "daily_scrum_halted",
                "ist_date": ist_date_str,
                "halted": True,
                "zero_spend": True,
                "reason": "System frozen or $4.00 hard-cap halt active.",
                "daily_spend_usd": daily_spend,
                "included_seats": list(DAILY_SCRUM_INCLUDED_SEATS),
                "excluded_seats": list(DAILY_SCRUM_EXCLUDED_SEATS),
                "attested_at": now_ist.isoformat(),
            }
            self.ledger.save_governance_rollup(
                GovernanceRollupRecord(
                    ist_date=ist_date_str,
                    rollup_type="DAILY_SCRUM",
                    payload=halt_payload,
                )
            )
            return {
                "ist_date": ist_date_str,
                "rollup_type": "DAILY_SCRUM",
                "halted": True,
                "zero_spend": True,
                "seat_updates": {},
                "blockers": [halt_payload["reason"]],
                "summary": f"09:30 IST Daily Scrum halted (zero-spend): {halt_payload['reason']}",
                "excluded_seats": list(DAILY_SCRUM_EXCLUDED_SEATS),
            }

        per_seat_spend = self.ledger.get_daily_spend_breakdown_ist(target_date)
        scoped_spend = {
            seat: per_seat_spend.get(seat, 0.0)
            for seat in (*DAILY_SCRUM_INCLUDED_SEATS, "7")
        }
        pending_packets = self.ledger.list_pending_board_packets(limit=5)
        soft_cap_active = daily_spend >= self.settings.daily_soft_cap_usd

        messages = [
            SystemMessage(
                content=(
                    "You are Seat #7 (Ops & Telemetry Clerk) facilitating Aurelia's 09:30 IST "
                    "Daily Scrum.\n"
                    "STRICT BI-MANAGEMENT GOVERNANCE: Seat #1 (CEO) is strictly excluded from "
                    "the Daily Scrum and must NEVER be included or addressed.\n"
                    "Cover ONLY Seats #2, #3, #4, #5 (batch-only), #6, pool_fast, and pool_deep.\n"
                    "Respond with raw JSON containing:\n"
                    "- seat_updates: object mapping keys '2', '3', '4', '5', '6', 'pool_fast', "
                    "'pool_deep' to concise status strings\n"
                    "- blockers: list of blocker strings\n"
                    "- summary: concise Daily Scrum summary string\n"
                    "- escalated: boolean"
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "ist_date": ist_date_str,
                        "scrum_time_ist": now_ist.strftime("%H:%M IST"),
                        "facilitator_seat": "7",
                        "included_seats": list(DAILY_SCRUM_INCLUDED_SEATS),
                        "excluded_seats": list(DAILY_SCRUM_EXCLUDED_SEATS),
                        "daily_spend_usd": daily_spend,
                        "soft_cap_usd": self.settings.daily_soft_cap_usd,
                        "soft_cap_throttled": soft_cap_active,
                        "scoped_seat_spend_usd": scoped_spend,
                        "pending_board_packets": [
                            {
                                "run_id": p.run_id,
                                "origin_seat": p.origin_seat,
                                "title": p.title,
                                "qa_status": p.qa_status,
                            }
                            for p in pending_packets
                            if p.origin_seat != "1"
                        ],
                    },
                    indent=2,
                )
            ),
        ]

        try:
            response, _, _ = self.router.invoke_seat_with_attribution(
                "7",
                messages,
                run_id=f"daily-scrum-{ist_date_str}",
            )
        except SpendGateBlockedError:
            return self.run_daily_scrum(ist_date=target_date)

        parsed = extract_json_dict(response)
        raw_text = response_text(response)

        raw_updates = parsed.get("seat_updates") if isinstance(parsed, Mapping) else None
        seat_updates: dict[str, Any] = {}
        if isinstance(raw_updates, Mapping):
            for key, value in raw_updates.items():
                normalized = str(key).strip().lstrip("#").lower()
                if normalized in {"1", "ceo"}:
                    continue
                seat_updates[str(key)] = value
        for seat in DAILY_SCRUM_INCLUDED_SEATS:
            if seat not in seat_updates:
                seat_updates[seat] = (
                    "Throttled ($2.50 soft cap active)"
                    if soft_cap_active and seat in {"5", "pool_fast", "pool_deep"}
                    else "Nominal"
                )

        raw_blockers = parsed.get("blockers") if isinstance(parsed, Mapping) else None
        blockers = (
            [str(b) for b in raw_blockers]
            if isinstance(raw_blockers, list)
            else []
        )
        summary = (
            str(parsed.get("summary") or raw_text)
            if isinstance(parsed, Mapping)
            else raw_text
        )
        escalated = (
            bool(parsed.get("escalated", False))
            if isinstance(parsed, Mapping)
            else bool(blockers)
        )

        scrum_payload = {
            "event": "daily_scrum",
            "ist_date": ist_date_str,
            "facilitator_seat": "7",
            "included_seats": list(DAILY_SCRUM_INCLUDED_SEATS),
            "excluded_seats": list(DAILY_SCRUM_EXCLUDED_SEATS),
            "seat_updates": seat_updates,
            "blockers": blockers,
            "summary": summary,
            "escalated": escalated,
            "halted": False,
            "zero_spend": False,
            "attested_at": now_ist.isoformat(),
        }
        self.ledger.save_governance_rollup(
            GovernanceRollupRecord(
                ist_date=ist_date_str,
                rollup_type="DAILY_SCRUM",
                payload=scrum_payload,
            )
        )
        self.ledger.upsert_scrum_rollup(
            ScrumRollupRecord(
                scrum_date=target_date,
                seat_updates=seat_updates,
                blockers=blockers,
                eod_ceo_brief="",
                escalated=escalated,
            )
        )
        return {
            "ist_date": ist_date_str,
            "rollup_type": "DAILY_SCRUM",
            "halted": False,
            "zero_spend": False,
            "seat_updates": seat_updates,
            "blockers": blockers,
            "summary": summary,
            "excluded_seats": list(DAILY_SCRUM_EXCLUDED_SEATS),
        }

    def _build_deterministic_halt_eod(
        self,
        *,
        ist_date_str: str,
        daily_spend: float,
        per_seat_spend: dict[str, float],
        pending_packets: list[Any],
    ) -> str:
        seat_lines = (
            ", ".join(f"{seat}: ${amt:.4f}" for seat, amt in sorted(per_seat_spend.items()))
            or "None"
        )
        pending_lines = (
            ", ".join(f"{p.run_id} ({p.title})" for p in pending_packets)
            or "None"
        )
        return "\n".join(
            [
                f"EOD Halt Report ({ist_date_str} 18:00 IST) [ZERO-SPEND LEDGER REPORT]",
                "Status: HARD_CAP / SYSTEM_FROZEN HALT ACTIVE until 00:00 IST.",
                (
                    f"Daily IST Spend: ${daily_spend:.4f} / "
                    f"${self.settings.daily_hard_cap_usd:.2f} hard cap "
                    f"(soft cap: ${self.settings.daily_soft_cap_usd:.2f})"
                ),
                f"Per-Seat Spend: {seat_lines}",
                f"Pending Board Packets: {pending_lines}",
                "LLM Calls Incurred: 0 (zero new compute or spend).",
            ]
        )

    def run_eod_rollup(self, ist_date: str | date | None = None) -> dict[str, Any]:
        """18:00 IST: Seat #7 compiles EOD rollup for CEO (#1) & Luna (+1) and pushes Telegram."""
        target_date, ist_date_str = self._resolve_target_date(ist_date)
        now_ist = self._current_ist_datetime()
        daily_spend = self.ledger.get_daily_spend_ist(target_date)
        per_seat_spend = self.ledger.get_daily_spend_breakdown_ist(target_date)
        pending_packets = self.ledger.list_pending_board_packets(limit=10)
        latest_scrum = self.ledger.get_latest_governance_rollup(
            rollup_type="DAILY_SCRUM",
            ist_date=ist_date_str,
        )
        is_frozen = bool(
            self.ledger.is_system_frozen()
            or self.settings.system_frozen
            or daily_spend >= self.settings.daily_hard_cap_usd
        )

        if is_frozen:
            summary = self._build_deterministic_halt_eod(
                ist_date_str=ist_date_str,
                daily_spend=daily_spend,
                per_seat_spend=per_seat_spend,
                pending_packets=pending_packets,
            )
            payload = {
                "event": "eod_rollup_halted",
                "ist_date": ist_date_str,
                "halted": True,
                "zero_spend": True,
                "daily_spend_usd": daily_spend,
                "per_seat_spend_usd": per_seat_spend,
                "cap_state": "HARD_CAP_HALT",
                "open_blockers": [
                    f"Pending Board packet {p.run_id}: {p.title}" for p in pending_packets
                ],
                "summary": summary,
                "target_recipients": ["1", "+1"],
                "attested_at": now_ist.isoformat(),
            }
            self.ledger.save_governance_rollup(
                GovernanceRollupRecord(
                    ist_date=ist_date_str,
                    rollup_type="EOD_ROLLUP",
                    payload=payload,
                )
            )
            sent = self.telegram_bridge.send_eod_rollup(ist_date_str, summary)
            return {
                "ist_date": ist_date_str,
                "rollup_type": "EOD_ROLLUP",
                "halted": True,
                "zero_spend": True,
                "daily_spend_usd": daily_spend,
                "summary": summary,
                "telegram_sent": sent is not None,
            }

        cap_state = (
            "SOFT_CAP_THROTTLED"
            if daily_spend >= self.settings.daily_soft_cap_usd
            else "WITHIN_BUDGET"
        )
        open_blockers: list[str] = []
        if latest_scrum and isinstance(latest_scrum.payload, Mapping):
            scrum_blockers = latest_scrum.payload.get("blockers")
            if isinstance(scrum_blockers, list):
                open_blockers.extend(str(b) for b in scrum_blockers)
        for pkt in pending_packets:
            open_blockers.append(f"Awaiting Founder verdict: {pkt.run_id} ({pkt.title})")

        messages = [
            SystemMessage(
                content=(
                    "You are Seat #7 (Ops & Telemetry Clerk) compiling Aurelia's 18:00 IST "
                    "End-of-Day (EOD) executive rollup for Seat #1 (CEO) and Seat +1 (Luna).\n"
                    "Include per-seat status, daily IST spend total, cap state ($2.50 soft / $4.00 "
                    "hard), and open blockers.\n"
                    "Respond with raw JSON containing: summary (string), seat_statuses (object), "
                    "and open_blockers (list of strings)."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "ist_date": ist_date_str,
                        "time_ist": now_ist.strftime("%H:%M IST"),
                        "daily_spend_usd": daily_spend,
                        "soft_cap_usd": self.settings.daily_soft_cap_usd,
                        "hard_cap_usd": self.settings.daily_hard_cap_usd,
                        "cap_state": cap_state,
                        "per_seat_spend_usd": per_seat_spend,
                        "open_blockers": open_blockers,
                        "latest_scrum_summary": (
                            latest_scrum.payload.get("summary")
                            if latest_scrum and isinstance(latest_scrum.payload, Mapping)
                            else None
                        ),
                    },
                    indent=2,
                )
            ),
        ]

        try:
            response, _, _ = self.router.invoke_seat_with_attribution(
                "7",
                messages,
                run_id=f"eod-rollup-{ist_date_str}",
            )
        except SpendGateBlockedError:
            summary = self._build_deterministic_halt_eod(
                ist_date_str=ist_date_str,
                daily_spend=daily_spend,
                per_seat_spend=per_seat_spend,
                pending_packets=pending_packets,
            )
            self.ledger.save_governance_rollup(
                GovernanceRollupRecord(
                    ist_date=ist_date_str,
                    rollup_type="EOD_ROLLUP",
                    payload={
                        "event": "eod_rollup_halted",
                        "ist_date": ist_date_str,
                        "halted": True,
                        "zero_spend": True,
                        "daily_spend_usd": daily_spend,
                        "summary": summary,
                    },
                )
            )
            sent = self.telegram_bridge.send_eod_rollup(ist_date_str, summary)
            return {
                "ist_date": ist_date_str,
                "rollup_type": "EOD_ROLLUP",
                "halted": True,
                "zero_spend": True,
                "daily_spend_usd": daily_spend,
                "summary": summary,
                "telegram_sent": sent is not None,
            }

        parsed = extract_json_dict(response)
        raw_text = response_text(response)
        summary = (
            str(parsed.get("summary") or raw_text)
            if isinstance(parsed, Mapping)
            else raw_text
        )
        updated_daily_spend = self.ledger.get_daily_spend_ist(target_date)
        updated_per_seat = self.ledger.get_daily_spend_breakdown_ist(target_date)
        seat_statuses = (
            dict(parsed["seat_statuses"])
            if isinstance(parsed, Mapping) and isinstance(parsed.get("seat_statuses"), Mapping)
            else {}
        )
        final_blockers = (
            [str(b) for b in parsed["open_blockers"]]
            if isinstance(parsed, Mapping) and isinstance(parsed.get("open_blockers"), list)
            else open_blockers
        )

        payload = {
            "event": "eod_rollup",
            "ist_date": ist_date_str,
            "halted": False,
            "zero_spend": False,
            "daily_spend_usd": updated_daily_spend,
            "per_seat_spend_usd": updated_per_seat,
            "cap_state": cap_state,
            "seat_statuses": seat_statuses,
            "open_blockers": final_blockers,
            "summary": summary,
            "target_recipients": ["1", "+1"],
            "attested_at": now_ist.isoformat(),
        }
        self.ledger.save_governance_rollup(
            GovernanceRollupRecord(
                ist_date=ist_date_str,
                rollup_type="EOD_ROLLUP",
                payload=payload,
            )
        )
        sent = self.telegram_bridge.send_eod_rollup(ist_date_str, summary)
        return {
            "ist_date": ist_date_str,
            "rollup_type": "EOD_ROLLUP",
            "halted": False,
            "zero_spend": False,
            "daily_spend_usd": updated_daily_spend,
            "summary": summary,
            "telegram_sent": sent is not None,
        }


def run_midnight_reset(
    *,
    ledger: LedgerRepository,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
    settings: Settings | None = None,
    ist_date: str | date | None = None,
) -> dict[str, Any]:
    """Run 00:00 IST reset attestation using an ephemeral ISTGovernanceScheduler."""
    return ISTGovernanceScheduler(
        ledger=ledger,
        router=router,
        telegram_bridge=telegram_bridge,
        settings=settings,
    ).run_midnight_reset(ist_date=ist_date)


def run_daily_scrum(
    *,
    ledger: LedgerRepository,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
    settings: Settings | None = None,
    ist_date: str | date | None = None,
) -> dict[str, Any]:
    """Run 09:30 IST Daily Scrum using an ephemeral ISTGovernanceScheduler."""
    return ISTGovernanceScheduler(
        ledger=ledger,
        router=router,
        telegram_bridge=telegram_bridge,
        settings=settings,
    ).run_daily_scrum(ist_date=ist_date)


def run_eod_rollup(
    *,
    ledger: LedgerRepository,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
    settings: Settings | None = None,
    ist_date: str | date | None = None,
) -> dict[str, Any]:
    """Run 18:00 IST EOD rollup using an ephemeral ISTGovernanceScheduler."""
    return ISTGovernanceScheduler(
        ledger=ledger,
        router=router,
        telegram_bridge=telegram_bridge,
        settings=settings,
    ).run_eod_rollup(ist_date=ist_date)
