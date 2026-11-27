"""CLI entrypoint to run Task #004 (XAU/USD R:R Batch Backtester)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from aurelia.config import Settings, get_settings
from aurelia.ledger import LedgerRepository, PostgresLedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.telegram_bridge import TelegramBridge
from aurelia.xau_backtester import BatchBacktestResult, run_xau_backtest_batch


def execute_task_004(
    *,
    rr_targets: list[float] | None = None,
    seed: int = 42,
    spread_points: float = 18.0,
    slippage_points: float = 3.0,
    is_essential: bool = False,
    dispatch_telegram: bool = True,
    settings: Settings | None = None,
    ledger: LedgerRepository | None = None,
    router: SeatModelRouter | None = None,
    telegram_bridge: TelegramBridge | None = None,
) -> BatchBacktestResult:
    """Execute Task #004 XAU/USD batch backtest using injected or live Postgres deps."""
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

        return run_xau_backtest_batch(
            rr_targets=rr_targets,
            seed=seed,
            spread_points=spread_points,
            slippage_points=slippage_points,
            is_essential=is_essential,
            dispatch_telegram=dispatch_telegram,
            ledger=active_ledger,
            router=active_router,
            settings=active_settings,
            telegram_bridge=active_bridge,
        )
    finally:
        if owned_bridge is not None:
            owned_bridge.close()
        if pg_ledger is not None:
            pg_ledger.close()


def _format_summary(result: BatchBacktestResult) -> str:
    sections = [
        "Task #004 XAU/USD R:R Batch Backtest",
        f"Run ID: {result.run_id}",
        f"Status: {result.status}",
        f"Seed: {result.seed} | Spread: {result.spread_points}pts "
        f"| Slippage: {result.slippage_points}pts",
        f"Promoted: {result.promoted}",
    ]
    if result.comparison_table:
        sections.append("")
        sections.append(result.comparison_table)
    if result.seat4_validation:
        sections.append(f"\nSeat #4 Validation Passed: {result.seat4_validation.get('passed')}")
    if result.seat6_qa:
        sections.append(f"Seat #6 QA Passed: {result.seat6_qa.get('passed')}")
    return "\n".join(sections)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m scripts.run_task_004`."""
    parser = argparse.ArgumentParser(
        description="Execute Task #004: XAU/USD R:R Batch Backtester.",
    )
    parser.add_argument(
        "--rr",
        default="2.0,3.0,4.0,5.0",
        help="Comma-separated R:R targets (default: 2.0,3.0,4.0,5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic simulation.",
    )
    parser.add_argument(
        "--spread",
        type=float,
        default=18.0,
        help="Spread in points (default: 18.0).",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=3.0,
        help="Slippage in points (default: 3.0).",
    )
    parser.add_argument(
        "--essential",
        action="store_true",
        help="Mark as essential (bypasses $2.50 soft-cap throttle).",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="Disable Telegram dispatch during this CLI run.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    rr_targets = [float(x.strip()) for x in args.rr.split(",")]

    result = execute_task_004(
        rr_targets=rr_targets,
        seed=args.seed,
        spread_points=args.spread,
        slippage_points=args.slippage,
        is_essential=args.essential,
        dispatch_telegram=not args.no_telegram,
    )
    print(_format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
