"""CLI entrypoint to bootstrap CEO Task #001 through the Founding Core against Postgres."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from aurelia.charter import Task001Result, run_task_001
from aurelia.config import Settings, get_settings
from aurelia.ledger import LedgerRepository, PostgresLedgerRepository, build_pool_options
from aurelia.models import SeatModelRouter


def _coerce_strict_msgpack(settings: Settings) -> None:
    if settings.langgraph_strict_msgpack and os.getenv("LANGGRAPH_STRICT_MSGPACK") is None:
        os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"


def _format_summary(result: Task001Result) -> str:
    lines = [
        f"Run ID: {result.run_id}",
        f"Status: {result.status}",
        f"QA Gate: {result.qa_status or 'UNKNOWN'}",
        f"CEO Gate: {result.ceo_status or 'UNKNOWN'}",
        f"Charter Valid: {len(result.violations) == 0}",
    ]
    if result.violations:
        lines.append("Charter Violations:")
        lines.extend(f"  - {violation}" for violation in result.violations)
    lines.append("")
    lines.append("Luna Board Briefing:")
    lines.append(result.luna_briefing or "(none)")
    if result.status == "AWAITING_FOUNDER_VERDICT":
        lines.append("")
        lines.append(
            f"Pending Founder verdict saved for run_id={result.run_id}. "
            f"Submit via POST /runs/{result.run_id}/verdict."
        )
    return "\n".join(lines)


def execute_task_001(
    *,
    settings: Settings | None = None,
    ledger: LedgerRepository | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    router: SeatModelRouter | None = None,
    run_id: str | None = None,
    run_id_file: Path | None = None,
) -> Task001Result:
    """Execute Task #001 using injected dependencies or live Postgres connections."""
    active_settings = settings or get_settings()
    _coerce_strict_msgpack(active_settings)

    pg_ledger: PostgresLedgerRepository | None = None
    pg_pool: ConnectionPool[Any] | None = None

    try:
        active_ledger = ledger
        if active_ledger is None:
            pg_ledger = PostgresLedgerRepository.from_dsn(active_settings.database_url)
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
            saver = PostgresSaver(pg_pool)
            saver.setup()
            active_checkpointer = saver

        active_router = router or SeatModelRouter(
            ledger=active_ledger,
            settings=active_settings,
        )

        result = run_task_001(
            ledger=active_ledger,
            checkpointer=active_checkpointer,
            router=active_router,
            settings=active_settings,
            run_id=run_id,
        )

        if run_id_file is not None:
            run_id_file.parent.mkdir(parents=True, exist_ok=True)
            run_id_file.write_text(result.run_id, encoding="utf-8")

        return result
    finally:
        if pg_pool is not None:
            pg_pool.close()
        if pg_ledger is not None:
            pg_ledger.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m scripts.run_task_001`."""
    parser = argparse.ArgumentParser(
        description="Execute CEO Task #001 (Aurelia Operational Charter) via Founding Core.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit UUID run_id for the Task #001 Founding Core thread.",
    )
    parser.add_argument(
        "--run-id-file",
        type=Path,
        default=None,
        help="Optional file path to persist the pending run_id awaiting Founder verdict.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = execute_task_001(run_id=args.run_id, run_id_file=args.run_id_file)
    print(_format_summary(result))

    if result.status == "AWAITING_FOUNDER_VERDICT":
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
