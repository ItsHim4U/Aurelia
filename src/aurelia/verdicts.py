"""Shared Founder verdict persistence, escape-rate freeze check, and graph resumption."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from aurelia.charter import extract_charter_from_payload
from aurelia.config import Settings
from aurelia.ledger import (
    BoardPacketRecord,
    LedgerRepository,
    compute_founder_escape_rate,
    should_auto_freeze,
)
from core.seat_memory import record_seat_memory


class RunNotFoundError(LookupError):
    """Raised when a run_id has neither a board packet nor checkpoint state."""


class RunNotAwaitingVerdictError(RuntimeError):
    """Raised when a run_id is not currently paused at a Board interrupt."""


@dataclass(frozen=True, slots=True)
class FounderVerdictOutcome:
    """Result returned after recording a Founder verdict and resuming the workflow."""

    run_id: str
    verdict: Literal["ACCEPTED", "REJECTED"]
    feedback: str | None
    status: str
    founder_escape_rate: float
    auto_frozen: bool
    system_frozen: bool


def _record_verdict_and_escape_gate(
    *,
    run_id: str,
    packet: BoardPacketRecord,
    verdict: Literal["ACCEPTED", "REJECTED"],
    feedback: str | None,
    settings: Settings,
    ledger: LedgerRepository,
) -> tuple[float, bool]:
    updated_packet = BoardPacketRecord(
        run_id=packet.run_id,
        origin_seat=packet.origin_seat,
        title=packet.title,
        payload=packet.payload,
        qa_status=packet.qa_status,
        ceo_status=packet.ceo_status,
        founder_verdict=verdict,
        founder_feedback=feedback,
        created_at=packet.created_at,
    )
    ledger.upsert_board_packet(updated_packet)

    total_reviewed, rejected = ledger.get_founder_escape_stats()
    escape_rate = compute_founder_escape_rate(total_reviewed, rejected)
    auto_frozen = should_auto_freeze(
        escape_rate_pct=escape_rate,
        ceiling_pct=settings.founder_error_ceiling_pct,
        sample_size=total_reviewed,
    )
    if auto_frozen:
        settings.system_frozen = True
        ledger.set_system_frozen(
            True,
            reason=(
                f"Auto-frozen: Founder escape rate {escape_rate:.2f}% "
                f"> {settings.founder_error_ceiling_pct:.2f}% "
                f"(samples={total_reviewed})"
            ),
        )
    db_pool = getattr(ledger, "_pool", None)
    if db_pool is not None and (verdict == "REJECTED" or (feedback and str(feedback).strip())):
        ruling_text = str(feedback).strip() if feedback and str(feedback).strip() else (
            f"Board {verdict} on packet '{packet.title}'"
        )
        record_seat_memory(
            db_pool,
            seat_id=str(packet.origin_seat or "#1"),
            category="ruling",
            lesson=f"Board {verdict}: {ruling_text}",
            source_ref=f"board:{run_id}",
        )
    return escape_rate, auto_frozen


def _update_charter_status(
    *,
    run_id: str,
    payload_source: dict[str, Any],
    verdict: Literal["ACCEPTED", "REJECTED"],
    ledger: LedgerRepository,
) -> None:
    charter = extract_charter_from_payload(payload_source)
    if charter is None:
        return
    try:
        run_uuid = UUID(run_id)
    except ValueError:
        return
    charter_status = "APPROVED" if verdict == "ACCEPTED" else "REJECTED"
    ledger.save_charter(run_uuid, charter.model_dump(), status=charter_status)


def apply_founder_verdict(
    *,
    run_id: str,
    verdict: Literal["ACCEPTED", "REJECTED"],
    feedback: str | None,
    settings: Settings,
    ledger: LedgerRepository,
    graph: CompiledStateGraph[Any] | None = None,
    allow_ledger_only_when_untracked: bool = False,
) -> FounderVerdictOutcome:
    """Persist Founder verdict, evaluate escape ceiling, update charter, and resume graph."""
    existing_packet = ledger.get_board_packet(run_id)

    if graph is not None:
        config = {"configurable": {"thread_id": run_id}}
        snapshot = graph.get_state(config)
        has_snapshot_values = bool(snapshot and snapshot.values)

        if existing_packet is None and not has_snapshot_values:
            raise RunNotFoundError(f"Run {run_id!r} not found.")

        has_pending_interrupt = bool(
            snapshot
            and snapshot.tasks
            and any(getattr(task, "interrupts", None) for task in snapshot.tasks)
        )
        if has_pending_interrupt:
            values = dict(snapshot.values)
            packet = existing_packet or BoardPacketRecord(
                run_id=run_id,
                origin_seat=str(values.get("origin_seat") or "7"),
                title=str(values.get("task_title") or run_id),
                payload={
                    "task_brief": values.get("task_brief") or "",
                    "draft_payload": values.get("draft_payload") or {},
                    "qa_notes": values.get("qa_notes") or "",
                    "ceo_notes": values.get("ceo_notes") or "",
                    "luna_briefing": values.get("luna_briefing") or "",
                    "revision_count": int(values.get("revision_count") or 0),
                },
                qa_status=str(values.get("qa_status") or "PASSED"),
                ceo_status=str(values.get("ceo_status") or "APPROVED"),
            )
            escape_rate, auto_frozen = _record_verdict_and_escape_gate(
                run_id=run_id,
                packet=packet,
                verdict=verdict,
                feedback=feedback,
                settings=settings,
                ledger=ledger,
            )
            resumed_state = graph.invoke(
                Command(resume={"verdict": verdict, "feedback": feedback}),
                config=config,
            )
            _update_charter_status(
                run_id=run_id,
                payload_source=values,
                verdict=verdict,
                ledger=ledger,
            )
            system_frozen = bool(ledger.is_system_frozen() or settings.system_frozen)
            return FounderVerdictOutcome(
                run_id=run_id,
                verdict=verdict,
                feedback=feedback,
                status=str(resumed_state.get("status") or verdict),
                founder_escape_rate=escape_rate,
                auto_frozen=auto_frozen,
                system_frozen=system_frozen,
            )

        if not (
            allow_ledger_only_when_untracked
            and not has_snapshot_values
            and existing_packet is not None
            and existing_packet.founder_verdict == "PENDING"
        ):
            raise RunNotAwaitingVerdictError(
                f"Run {run_id!r} is not awaiting a Board interrupt verdict."
            )

    if existing_packet is None:
        raise RunNotFoundError(f"Run {run_id!r} not found.")
    if existing_packet.founder_verdict != "PENDING":
        raise RunNotAwaitingVerdictError(
            f"Run {run_id!r} is not awaiting a Board verdict "
            f"(current={existing_packet.founder_verdict!r})."
        )

    escape_rate, auto_frozen = _record_verdict_and_escape_gate(
        run_id=run_id,
        packet=existing_packet,
        verdict=verdict,
        feedback=feedback,
        settings=settings,
        ledger=ledger,
    )
    _update_charter_status(
        run_id=run_id,
        payload_source=existing_packet.payload,
        verdict=verdict,
        ledger=ledger,
    )
    system_frozen = bool(ledger.is_system_frozen() or settings.system_frozen)
    return FounderVerdictOutcome(
        run_id=run_id,
        verdict=verdict,
        feedback=feedback,
        status=verdict,
        founder_escape_rate=escape_rate,
        auto_frozen=auto_frozen,
        system_frozen=system_frozen,
    )
