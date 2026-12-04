"""IST Governance Scheduler (Seat #7) & Telegram long-polling daemon CLI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from aurelia.config import Settings, get_settings
from aurelia.graph import compile_founding_core
from aurelia.ledger import LedgerRepository, PostgresLedgerRepository, build_pool_options
from aurelia.models import SeatModelRouter
from aurelia.scheduler import ISTGovernanceScheduler
from aurelia.telegram_bridge import TelegramBridge

logger = logging.getLogger(__name__)

OnceAction = Literal["reset", "scrum", "eod", "poll", "audit-legacy-shadow"]


def _coerce_strict_msgpack(settings: Settings) -> None:
    if settings.langgraph_strict_msgpack and os.getenv("LANGGRAPH_STRICT_MSGPACK") is None:
        os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"


def build_runtime_components(
    *,
    settings: Settings | None = None,
    ledger: LedgerRepository | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
    scheduler: ISTGovernanceScheduler | None = None,
    now_fn: Callable[[], datetime] | None = None,
    stack: ExitStack,
) -> tuple[Settings, LedgerRepository, TelegramBridge, ISTGovernanceScheduler]:
    """Construct or bind governance runtime dependencies with deterministic cleanup."""
    active_settings = settings or get_settings()
    _coerce_strict_msgpack(active_settings)

    active_ledger = ledger
    if active_ledger is None:
        pg_ledger = PostgresLedgerRepository.from_dsn(
            active_settings.database_url,
            settings=active_settings,
        )
        stack.callback(pg_ledger.close)
        pg_ledger.ensure_schema()
        active_ledger = pg_ledger

    active_checkpointer = checkpointer
    if active_checkpointer is None:
        pg_pool = ConnectionPool(
            conninfo=active_settings.database_url,
            min_size=1,
            max_size=5,
            open=True,
            **build_pool_options(
                conn_kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                },
                check=getattr(ConnectionPool, "check_connection", None),
            ),
        )
        stack.callback(pg_pool.close)
        saver = PostgresSaver(pg_pool)
        saver.setup()
        active_checkpointer = saver

    active_router = router or SeatModelRouter(
        ledger=active_ledger,
        settings=active_settings,
    )
    compiled_graph = compile_founding_core(
        checkpointer=active_checkpointer,
        router=active_router,
        settings=active_settings,
    )

    active_bridge = telegram_bridge
    if active_bridge is None:
        active_bridge = TelegramBridge(
            settings=active_settings,
            ledger=active_ledger,
            router=active_router,
            graph=compiled_graph,
        )
        stack.callback(active_bridge.close)

    if hasattr(active_ledger, "set_telegram_bridge"):
        active_ledger.set_telegram_bridge(active_bridge)

    active_scheduler = scheduler or ISTGovernanceScheduler(
        ledger=active_ledger,
        router=active_router,
        telegram_bridge=active_bridge,
        settings=active_settings,
        now_fn=now_fn,
    )
    return active_settings, active_ledger, active_bridge, active_scheduler


def run_once(
    action: OnceAction,
    *,
    settings: Settings | None = None,
    ledger: LedgerRepository | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
    scheduler: ISTGovernanceScheduler | None = None,
    poll_timeout: int = 25,
) -> dict[str, Any]:
    """Execute a single governance step or Telegram poll iteration."""
    with ExitStack() as stack:
        _, active_ledger, active_bridge, active_scheduler = build_runtime_components(
            settings=settings,
            ledger=ledger,
            checkpointer=checkpointer,
            router=router,
            telegram_bridge=telegram_bridge,
            scheduler=scheduler,
            stack=stack,
        )
        if action == "reset":
            return active_scheduler.run_midnight_reset()
        if action == "scrum":
            return active_scheduler.run_daily_scrum()
        if action == "eod":
            return active_scheduler.run_eod_rollup()
        if action == "poll":
            updates = active_bridge.poll_once(timeout=poll_timeout)
            return {"action": "poll", "processed_count": len(updates), "results": updates}
        if action == "audit-legacy-shadow":
            from aurelia.shadow_tracker import audit_legacy_shadow_candidates

            db_pool = getattr(active_ledger, "_pool", None)
            audit_res = audit_legacy_shadow_candidates(db_pool, retire=True)
            return {"action": "audit-legacy-shadow", **audit_res}
        raise ValueError(f"Unsupported --once action: {action!r}")


def _should_trigger_slot(
    now_ist: datetime,
    target_hour: int,
    target_minute: int,
    *,
    window_minutes: int = 5,
) -> bool:
    current_minutes = now_ist.hour * 60 + now_ist.minute
    target_total = target_hour * 60 + target_minute
    return target_total <= current_minutes < (target_total + window_minutes)


def run_daemon_tick(
    *,
    scheduler: ISTGovernanceScheduler,
    ledger: LedgerRepository,
    bridge: TelegramBridge,
    now_ist: datetime,
    completed_slots: set[tuple[str, str]],
    poll_timeout: int = 25,
    nova_worker_hook: Callable[[], Any] | None = None,
    pod_worker_hook: Callable[[], Any] | None = None,
    daily_report_hook: Callable[[datetime], Any] | None = None,
    shadow_tracker_hook: Callable[[datetime], Any] | None = None,
    shadow_health_hook: Callable[[datetime], Any] | None = None,
    alpha_ideation_hook: Callable[[datetime], Any] | None = None,
    proposal_sweep_hook: Callable[[datetime], Any] | None = None,
) -> dict[str, Any]:
    """Execute one IST schedule evaluation + Telegram poll tick."""
    ist_date_str = now_ist.date().isoformat()
    executed_jobs: list[str] = []

    schedule_slots: tuple[tuple[str, int, int, Callable[[], dict[str, Any]]], ...] = (
        ("MIDNIGHT_RESET", 0, 0, scheduler.run_midnight_reset),
        ("DAILY_SCRUM", 9, 30, scheduler.run_daily_scrum),
        ("EOD_ROLLUP", 18, 0, scheduler.run_eod_rollup),
    )

    for rollup_type, hour, minute, fn in schedule_slots:
        key = (ist_date_str, rollup_type)
        if key in completed_slots:
            continue
        if not _should_trigger_slot(now_ist, hour, minute):
            continue
        existing = ledger.get_latest_governance_rollup(
            rollup_type=rollup_type,
            ist_date=ist_date_str,
        )
        if existing is not None:
            completed_slots.add(key)
            continue
        fn()
        completed_slots.add(key)
        executed_jobs.append(rollup_type)

    poll_results = bridge.poll_once(timeout=poll_timeout)
    if nova_worker_hook is not None:
        try:
            nova_worker_hook()
        except Exception as exc:  # pragma: no cover - defensive background sweep
            logger.warning("Nova background worker hook failed: %s", exc)
    proposal_sweep_result: Any = None
    if proposal_sweep_hook is not None:
        try:
            proposal_sweep_result = proposal_sweep_hook(now_ist)
        except Exception as exc:  # pragma: no cover - defensive background sweep
            logger.warning("Proposal sweep hook failed: %s", exc)
    pod_cycle_result: Any = None
    if pod_worker_hook is not None:
        try:
            pod_cycle_result = pod_worker_hook()
        except Exception as exc:  # pragma: no cover - defensive background sweep
            logger.warning("Pod background worker hook failed: %s", exc)
    daily_report_result: Any = None
    if daily_report_hook is not None:
        try:
            daily_report_result = daily_report_hook(now_ist)
        except Exception as exc:  # pragma: no cover - defensive background sweep
            logger.warning("Daily Ledger-7 report hook failed: %s", exc)
    shadow_tick_result: Any = None
    if shadow_tracker_hook is not None:
        try:
            shadow_tick_result = shadow_tracker_hook(now_ist)
        except Exception as exc:  # pragma: no cover - defensive background sweep
            logger.warning("ShadowTracker tick hook failed: %s", exc)
    shadow_health_result: Any = None
    if shadow_health_hook is not None:
        try:
            shadow_health_result = shadow_health_hook(now_ist)
        except Exception as exc:  # pragma: no cover - defensive background sweep
            logger.warning("Shadow health evaluation hook failed: %s", exc)
    alpha_ideation_result: Any = None
    if alpha_ideation_hook is not None:
        try:
            alpha_ideation_result = alpha_ideation_hook(now_ist)
        except Exception as exc:  # pragma: no cover - defensive background sweep
            logger.warning("Alpha ideation hook failed: %s", exc)
    return {
        "ist_date": ist_date_str,
        "executed_jobs": executed_jobs,
        "polled_updates": len(poll_results),
        "pod_cycle": pod_cycle_result,
        "daily_report": daily_report_result,
        "shadow_tick": shadow_tick_result,
        "shadow_health": shadow_health_result,
        "alpha_ideation": alpha_ideation_result,
        "proposal_sweep": proposal_sweep_result,
    }


def run_daemon(
    *,
    settings: Settings | None = None,
    ledger: LedgerRepository | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
    scheduler: ISTGovernanceScheduler | None = None,
    now_fn: Callable[[], datetime] | None = None,
    poll_timeout: int = 25,
    idle_sleep_seconds: float = 5.0,
    max_iterations: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Run the continuous Asia/Kolkata schedule loop and Telegram getUpdates polling loop."""
    with ExitStack() as stack:
        active_settings, active_ledger, active_bridge, active_scheduler = build_runtime_components(
            settings=settings,
            ledger=ledger,
            checkpointer=checkpointer,
            router=router,
            telegram_bridge=telegram_bridge,
            scheduler=scheduler,
            now_fn=now_fn,
            stack=stack,
        )
        ist_tz = ZoneInfo(active_settings.ist_timezone)
        clock = now_fn or (lambda: datetime.now(ist_tz))
        completed_slots: set[tuple[str, str]] = set()
        tick_summaries: list[dict[str, Any]] = []
        iteration = 0

        db_pool = getattr(active_ledger, "_pool", None)
        nova_worker_hook: Callable[[], Any] | None = None
        pod_worker_hook: Callable[[], Any] | None = None
        daily_report_hook: Callable[[datetime], Any] | None = None
        shadow_tracker_hook: Callable[[datetime], Any] | None = None
        shadow_health_hook: Callable[[datetime], Any] | None = None
        alpha_ideation_hook: Callable[[datetime], Any] | None = None
        proposal_sweep_hook: Callable[[datetime], Any] | None = None
        if db_pool is not None:
            from aurelia.shadow_tracker import (
                ShadowTracker,
                evaluate_shadow_candidate_health,
            )
            from bot.luna_fast_lane import _run_awaitable_sync
            from core.daily_ledger_report import run_scheduled_daily_report
            from core.nova_gate import process_queued_luna_tasks
            from core.pod_dispatcher import (
                run_pod_cycle,
                sweep_proposed_strategy_proposals,
                trigger_alpha_ideation_if_slot_open,
            )
            from core.seat_router import SeatRouter

            pod_seat_router = SeatRouter(db_pool=db_pool, settings=active_settings)

            async def _alpha_wake_async(
                *,
                wake_reason: str | None = None,
                now_utc: datetime | None = None,
            ) -> Any:
                alpha_router = SeatRouter(db_pool=db_pool, settings=active_settings)
                try:
                    return await trigger_alpha_ideation_if_slot_open(
                        db_pool,
                        alpha_router,
                        now_utc=now_utc,
                        wake_reason=wake_reason,
                    )
                finally:
                    await alpha_router.aclose()

            def _wake_alpha(**kwargs: Any) -> Any:
                return _run_awaitable_sync(
                    _alpha_wake_async(
                        wake_reason=kwargs.get("reason"),
                        now_utc=kwargs.get("now_utc"),
                    )
                )

            shadow_tracker = ShadowTracker(
                db_pool=db_pool,
                settings=active_settings,
                send_telegram_fn=active_bridge.send_message,
                wake_alpha_fn=_wake_alpha,
            )
            last_shadow_tick_utc: datetime | None = None
            last_shadow_health_utc: datetime | None = None
            last_alpha_check_utc: datetime | None = None

            async def _nova_sweep_async() -> Any:
                nova_router = SeatRouter(db_pool=db_pool, settings=active_settings)
                try:
                    return await process_queued_luna_tasks(
                        db_pool=db_pool,
                        seat_router=nova_router,
                        limit=10,
                    )
                finally:
                    await nova_router.aclose()

            def _run_nova_sweep() -> Any:
                verdicts = _run_awaitable_sync(_nova_sweep_async())
                for verdict in verdicts:
                    active_bridge.send_nova_verdict_card(verdict)
                return verdicts

            def _run_pod_sweep() -> Any:
                return run_pod_cycle(
                    db_pool,
                    pod_seat_router,
                    send_telegram_fn=active_bridge.send_message,
                )

            def _run_daily_report(current_ist: datetime) -> Any:
                return run_scheduled_daily_report(
                    db_pool,
                    send_telegram_fn=active_bridge.send_message,
                    now_ist=current_ist,
                    force=False,
                )

            def _run_shadow_tick(current_ist: datetime) -> Any:
                nonlocal last_shadow_tick_utc
                current_utc = current_ist.astimezone(UTC)
                if (
                    last_shadow_tick_utc is not None
                    and (current_utc - last_shadow_tick_utc).total_seconds() < 60.0
                ):
                    return None
                last_shadow_tick_utc = current_utc
                return shadow_tracker.tick(now_utc=current_utc)

            def _run_shadow_health(current_ist: datetime) -> Any:
                nonlocal last_shadow_health_utc
                current_utc = current_ist.astimezone(UTC)
                if (
                    last_shadow_health_utc is not None
                    and (current_utc - last_shadow_health_utc).total_seconds() < 60.0
                ):
                    return None
                last_shadow_health_utc = current_utc
                reports: list[dict[str, Any]] = []
                for cand in shadow_tracker._list_active_candidates():
                    reports.append(
                        evaluate_shadow_candidate_health(
                            db_pool,
                            cand,
                            now_utc=current_utc,
                            send_telegram_fn=active_bridge.send_message,
                            wake_alpha_fn=_wake_alpha,
                        )
                    )
                return reports

            def _run_alpha_ideation(current_ist: datetime) -> Any:
                nonlocal last_alpha_check_utc
                current_utc = current_ist.astimezone(UTC)
                if (
                    last_alpha_check_utc is not None
                    and (current_utc - last_alpha_check_utc).total_seconds() < 60.0
                ):
                    return None
                last_alpha_check_utc = current_utc
                return _run_awaitable_sync(
                    _alpha_wake_async(
                        wake_reason="daemon_slot_check",
                        now_utc=current_utc,
                    )
                )

            def _run_proposal_sweep(current_ist: datetime) -> Any:
                return sweep_proposed_strategy_proposals(
                    db_pool,
                    now_utc=current_ist.astimezone(UTC),
                )

            nova_worker_hook = _run_nova_sweep
            pod_worker_hook = _run_pod_sweep
            daily_report_hook = _run_daily_report
            shadow_tracker_hook = _run_shadow_tick
            shadow_health_hook = _run_shadow_health
            alpha_ideation_hook = _run_alpha_ideation
            proposal_sweep_hook = _run_proposal_sweep

        try:
            while max_iterations is None or iteration < max_iterations:
                iteration += 1
                current = clock()
                if current.tzinfo is None:
                    current = current.replace(tzinfo=ist_tz)
                else:
                    current = current.astimezone(ist_tz)

                tick_result = run_daemon_tick(
                    scheduler=active_scheduler,
                    ledger=active_ledger,
                    bridge=active_bridge,
                    now_ist=current,
                    completed_slots=completed_slots,
                    poll_timeout=poll_timeout,
                    nova_worker_hook=nova_worker_hook,
                    pod_worker_hook=pod_worker_hook,
                    daily_report_hook=daily_report_hook,
                    shadow_tracker_hook=shadow_tracker_hook,
                    shadow_health_hook=shadow_health_hook,
                    alpha_ideation_hook=alpha_ideation_hook,
                    proposal_sweep_hook=proposal_sweep_hook,
                )
                tick_summaries.append(tick_result)

                if max_iterations is not None and iteration >= max_iterations:
                    break
                if not active_bridge.is_enabled and idle_sleep_seconds > 0:
                    sleep_fn(idle_sleep_seconds)
        except KeyboardInterrupt:
            logger.info("IST Governance daemon interrupted; shutting down cleanly.")

        return tick_summaries


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m scripts.run_ist_daemon`."""
    parser = argparse.ArgumentParser(
        description="Run Aurelia IST Governance Loop (Seat #7) & Telegram Board Liaison.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--once",
        choices=("reset", "scrum", "eod", "poll", "audit-legacy-shadow"),
        help="Run a single IST governance routine, legacy #6C audit, or Telegram poll and exit.",
    )
    mode_group.add_argument(
        "--daemon",
        action="store_true",
        help="Run continuous Asia/Kolkata schedule loop + Telegram getUpdates long-polling loop.",
    )
    parser.add_argument(
        "--poll-timeout",
        type=int,
        default=25,
        help="Telegram getUpdates long-polling timeout in seconds (default: 25).",
    )
    parser.add_argument(
        "--idle-sleep",
        type=float,
        default=5.0,
        help="Sleep seconds between loop ticks when Telegram polling is disabled.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Optional iteration cap for bounded daemon runs.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.once:
        result = run_once(args.once, poll_timeout=args.poll_timeout)
        print(json.dumps(result, indent=2, default=str))
        return 0

    run_daemon(
        poll_timeout=args.poll_timeout,
        idle_sleep_seconds=args.idle_sleep,
        max_iterations=args.max_iterations,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
