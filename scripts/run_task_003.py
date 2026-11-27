"""CLI entrypoint to run Task #003 (DS/AI Active-Recall Drill & xdityx Job-Hunt Engine)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from aurelia.config import Settings, get_settings
from aurelia.drills import DrillGenerationResult, generate_daily_drill
from aurelia.job_hunt import JobHuntBatchResult, generate_job_hunt_batch
from aurelia.ledger import LedgerRepository, PostgresLedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.telegram_bridge import TelegramBridge

Task003Mode = Literal["drill", "jobs", "both"]


@dataclass(frozen=True, slots=True)
class Task003Result:
    """Combined CLI execution result for Task #003."""

    mode: Task003Mode
    drill_result: DrillGenerationResult | None = None
    job_hunt_result: JobHuntBatchResult | None = None


def execute_task_003(
    *,
    mode: Task003Mode = "both",
    topic: str | None = None,
    count: int = 3,
    dispatch_telegram: bool = True,
    settings: Settings | None = None,
    ledger: LedgerRepository | None = None,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
) -> Task003Result:
    """Execute Task #003 Seat #2 + Seat #6 workflows using injected or live Postgres deps."""
    active_settings = settings or get_settings()
    pg_ledger: PostgresLedgerRepository | None = None
    owned_bridge: TelegramBridge | None = None

    try:
        active_ledger = ledger
        if active_ledger is None:
            pg_ledger = PostgresLedgerRepository.from_dsn(
                active_settings.database_url,
                settings=active_settings,
            )
            pg_ledger.ensure_schema()
            active_ledger = pg_ledger

        active_router = router or SeatModelRouter(
            ledger=active_ledger,
            settings=active_settings,
        )

        active_bridge = telegram_bridge
        if active_bridge is None and dispatch_telegram:
            owned_bridge = TelegramBridge(
                settings=active_settings,
                ledger=active_ledger,
                router=active_router,
            )
            active_bridge = owned_bridge

        if hasattr(active_ledger, "set_telegram_bridge") and active_bridge is not None:
            active_ledger.set_telegram_bridge(active_bridge)

        drill_result: DrillGenerationResult | None = None
        job_hunt_result: JobHuntBatchResult | None = None

        if mode in {"drill", "both"}:
            drill_result = generate_daily_drill(
                topic=topic,
                ledger=active_ledger,
                router=active_router,
                telegram_bridge=active_bridge if dispatch_telegram else None,
                settings=active_settings,
            )

        if mode in {"jobs", "both"}:
            job_hunt_result = generate_job_hunt_batch(
                count=count,
                ledger=active_ledger,
                router=active_router,
                telegram_bridge=active_bridge if dispatch_telegram else None,
                settings=active_settings,
            )

        return Task003Result(
            mode=mode,
            drill_result=drill_result,
            job_hunt_result=job_hunt_result,
        )
    finally:
        if owned_bridge is not None:
            owned_bridge.close()
        if pg_ledger is not None:
            pg_ledger.close()


def _format_summary(result: Task003Result) -> str:
    sections: list[str] = [f"Task #003 Mode: {result.mode}"]
    if result.drill_result is not None:
        sections.append("")
        sections.append(result.drill_result.prompt_message)
    if result.job_hunt_result is not None:
        sections.append("")
        sections.append(result.job_hunt_result.summary_message)
    return "\n".join(sections)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m scripts.run_task_003`."""
    parser = argparse.ArgumentParser(
        description="Execute Task #003: DS/AI Active-Recall Drill & xdityx Job-Hunt Engine.",
    )
    parser.add_argument(
        "--mode",
        choices=("drill", "jobs", "both"),
        default="both",
        help="Workflow mode to run.",
    )
    parser.add_argument(
        "--topic",
        default=None,
        help="Optional DS/AI drill track when --mode includes drill.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=3,
        help="Number of xdityx job-hunt targets to generate when --mode includes jobs.",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Disable Telegram dispatch during this CLI run.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = execute_task_003(
        mode=args.mode,
        topic=args.topic,
        count=args.count,
        dispatch_telegram=not args.no_telegram,
    )
    print(_format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
