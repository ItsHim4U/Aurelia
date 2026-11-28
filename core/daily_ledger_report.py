"""Phase 4A (Ledger-7, Seat #7) Daily IST Governance Scorecard & Idempotent Scheduler."""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from bot.telegram_cards import format_daily_governance_card

logger = logging.getLogger(__name__)

IST_TZ = ZoneInfo("Asia/Kolkata")
DAILY_HARD_CAP_USD = 4.00
SCHEDULED_HOUR_IST = 23
SCHEDULED_MINUTE_IST = 30


def _normalize_ist_datetime(now_ist: datetime | None) -> datetime:
    if now_ist is None:
        return datetime.now(IST_TZ)
    if now_ist.tzinfo is None:
        return now_ist.replace(tzinfo=IST_TZ)
    return now_ist.astimezone(IST_TZ)


def _row_values(row: Any, keys: tuple[str, ...]) -> tuple[Any, ...]:
    if row is None:
        return tuple(0 for _ in keys)
    if isinstance(row, Mapping):
        return tuple(row.get(k, 0) for k in keys)
    return tuple(row[i] if i < len(row) else 0 for i in range(len(keys)))


def _first_col(row: Any) -> Any:
    if row is None:
        return None
    if isinstance(row, Mapping):
        return next(iter(row.values()), None)
    return row[0] if len(row) > 0 else None


def _resolve_telegram_chat_id() -> str | None:
    raw = (
        os.environ.get("TELEGRAM_CHAT_ID")
        or os.environ.get("ALLOWED_TELEGRAM_CHAT_ID")
        or ""
    ).strip()
    return raw or None


def _invoke_telegram_sender(
    send_telegram_fn: Any,
    card_html: str,
    *,
    chat_id: str | None,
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
        result = send_telegram_fn(card_html, **kwargs)
    except (TypeError, ValueError):
        result = send_telegram_fn(card_html)

    if inspect.isawaitable(result):
        from bot.luna_fast_lane import _run_awaitable_sync

        return _run_awaitable_sync(result)
    return result


def build_daily_governance_metrics(
    db_pool: Any,
    ist_date: date | None = None,
) -> dict[str, Any]:
    """Aggregate daily governance metrics for an Asia/Kolkata calendar date."""
    target_date = ist_date or datetime.now(IST_TZ).date()
    start_ist = datetime(
        target_date.year, target_date.month, target_date.day, 0, 0, 0, tzinfo=IST_TZ
    )
    end_ist = start_ist + timedelta(days=1)

    with db_pool.connection() as conn:
        tasks_row = conn.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE status = 'done') AS tasks_completed,
                COUNT(*) FILTER (WHERE status = 'blocked') AS tasks_blocked
            FROM luna_tasks
            WHERE COALESCE(updated_at, created_at) >= %s
              AND COALESCE(updated_at, created_at) < %s
            """,
            (start_ist, end_ist),
        ).fetchone()
        tasks_completed, tasks_blocked = _row_values(
            tasks_row, ("tasks_completed", "tasks_blocked")
        )

        audits_row = conn.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE verdict = 'veto') AS nova_vetoes,
                COUNT(*) FILTER (WHERE verdict = 'counter') AS nova_counters,
                COALESCE(SUM(cost_usd), 0) AS audit_spend_usd
            FROM nova_audits
            WHERE created_at >= %s
              AND created_at < %s
            """,
            (start_ist, end_ist),
        ).fetchone()
        nova_vetoes, nova_counters, audit_spend = _row_values(
            audits_row, ("nova_vetoes", "nova_counters", "audit_spend_usd")
        )

        exec_row = conn.execute(
            """
            SELECT
                COALESCE(SUM(cost_usd), 0) AS exec_spend_usd
            FROM pod_executions
            WHERE created_at >= %s
              AND created_at < %s
            """,
            (start_ist, end_ist),
        ).fetchone()
        (exec_spend,) = _row_values(exec_row, ("exec_spend_usd",))

        qa_row = conn.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE passed IS TRUE) AS qa_passed,
                COUNT(*) FILTER (WHERE passed IS FALSE) AS qa_flagged,
                COALESCE(SUM(cost_usd), 0) AS qa_spend_usd
            FROM qa_verdicts
            WHERE created_at >= %s
              AND created_at < %s
            """,
            (start_ist, end_ist),
        ).fetchone()
        qa_passed, qa_flagged, qa_spend = _row_values(
            qa_row, ("qa_passed", "qa_flagged", "qa_spend_usd")
        )

        overrides_row = conn.execute(
            """
            SELECT
                COUNT(*) FILTER (
                    WHERE LOWER(COALESCE(outcome_status, '')) = 'validated'
                ) AS overrides_validated,
                COUNT(*) FILTER (
                    WHERE LOWER(COALESCE(outcome_status, '')) = 'regressed'
                ) AS overrides_regressed
            FROM founder_overrides
            WHERE created_at >= %s
              AND created_at < %s
            """,
            (start_ist, end_ist),
        ).fetchone()
        overrides_validated, overrides_regressed = _row_values(
            overrides_row, ("overrides_validated", "overrides_regressed")
        )

    total_spend_usd = round(
        float(audit_spend or 0) + float(exec_spend or 0) + float(qa_spend or 0),
        6,
    )
    budget_pct = (
        (total_spend_usd / DAILY_HARD_CAP_USD) * 100.0
        if DAILY_HARD_CAP_USD > 0
        else 0.0
    )

    return {
        "ist_date": target_date.isoformat(),
        "total_spend_usd": total_spend_usd,
        "daily_cap_usd": DAILY_HARD_CAP_USD,
        "budget_pct": budget_pct,
        "tasks_completed": int(tasks_completed or 0),
        "tasks_blocked": int(tasks_blocked or 0),
        "nova_vetoes": int(nova_vetoes or 0),
        "nova_counters": int(nova_counters or 0),
        "qa_passed": int(qa_passed or 0),
        "qa_flagged": int(qa_flagged or 0),
        "overrides_validated": int(overrides_validated or 0),
        "overrides_regressed": int(overrides_regressed or 0),
    }


def run_scheduled_daily_report(
    db_pool: Any,
    send_telegram_fn: Any,
    now_ist: datetime | None = None,
    force: bool = False,
) -> dict[str, Any] | None:
    """Run the 23:30 IST Ledger-7 scorecard once per IST date (or immediately when force=True)."""
    current_ist = _normalize_ist_datetime(now_ist)
    today_ist = current_ist.date()

    if not force:
        if (current_ist.hour, current_ist.minute) < (SCHEDULED_HOUR_IST, SCHEDULED_MINUTE_IST):
            return None
        with db_pool.connection() as conn:
            existing = conn.execute(
                "SELECT report_id FROM daily_governance_reports WHERE ist_date = %s LIMIT 1",
                (today_ist,),
            ).fetchone()
        if existing is not None:
            return None

    metrics = build_daily_governance_metrics(db_pool, ist_date=today_ist)
    card_html = format_daily_governance_card(metrics)

    report_id: str | None = None
    with db_pool.connection() as conn:
        inserted = conn.execute(
            """
            INSERT INTO daily_governance_reports (
                ist_date,
                total_spend_usd,
                tasks_completed,
                tasks_blocked,
                nova_vetoes,
                nova_counters,
                qa_passed,
                qa_flagged,
                overrides_validated,
                overrides_regressed,
                summary_card
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (ist_date) DO NOTHING
            RETURNING report_id
            """,
            (
                today_ist,
                metrics["total_spend_usd"],
                metrics["tasks_completed"],
                metrics["tasks_blocked"],
                metrics["nova_vetoes"],
                metrics["nova_counters"],
                metrics["qa_passed"],
                metrics["qa_flagged"],
                metrics["overrides_validated"],
                metrics["overrides_regressed"],
                card_html,
            ),
        ).fetchone()
        raw_id = _first_col(inserted)
        if raw_id is not None:
            report_id = str(raw_id)

    if not force and report_id is None:
        return None

    delivered = False
    if send_telegram_fn is not None:
        chat_id = _resolve_telegram_chat_id()
        try:
            _invoke_telegram_sender(send_telegram_fn, card_html, chat_id=chat_id)
            delivered = True
        except Exception as exc:
            logger.warning("Failed to deliver Ledger-7 daily scorecard: %s", exc)

    return {
        **metrics,
        "report_id": report_id,
        "summary_card": card_html,
        "delivered": delivered,
        "forced": force,
    }
