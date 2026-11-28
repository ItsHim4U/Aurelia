"""Tests for Phase 4A Ledger-7 daily IST governance scorecard."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx

from aurelia.config import Settings
from aurelia.ledger import InMemoryLedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.scheduler import ISTGovernanceScheduler
from aurelia.telegram_bridge import TelegramBridge
from bot.telegram_cards import format_daily_governance_card
from core.daily_ledger_report import (
    build_daily_governance_metrics,
    run_scheduled_daily_report,
)
from scripts.run_ist_daemon import run_daemon_tick

IST = ZoneInfo("Asia/Kolkata")
MIGRATION_007_PATH = (
    Path(__file__).resolve().parents[1] / "migrations" / "007_phase4_governance_reports.sql"
)


class _FakeResult:
    def __init__(self, *, one: Any = None, all_rows: list[Any] | None = None) -> None:
        self._one = one
        self._all = all_rows or []

    def fetchone(self) -> Any:
        return self._one

    def fetchall(self) -> list[Any]:
        return list(self._all)


class _FakeConn:
    def __init__(self, pool: _FakeLedgerPool) -> None:
        self._pool = pool

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeResult:
        normalized = " ".join(sql.split()).lower()
        self._pool.queries.append((normalized, params))

        if "from luna_tasks" in normalized:
            return _FakeResult(
                one={
                    "tasks_completed": self._pool.tasks_completed,
                    "tasks_blocked": self._pool.tasks_blocked,
                }
            )
        if "from nova_audits" in normalized:
            return _FakeResult(
                one={
                    "nova_vetoes": self._pool.nova_vetoes,
                    "nova_counters": self._pool.nova_counters,
                    "audit_spend_usd": self._pool.audit_spend_usd,
                }
            )
        if "from pod_executions" in normalized:
            return _FakeResult(one={"exec_spend_usd": self._pool.exec_spend_usd})
        if "from qa_verdicts" in normalized:
            return _FakeResult(
                one={
                    "qa_passed": self._pool.qa_passed,
                    "qa_flagged": self._pool.qa_flagged,
                    "qa_spend_usd": self._pool.qa_spend_usd,
                }
            )
        if "from founder_overrides" in normalized:
            return _FakeResult(
                one={
                    "overrides_validated": self._pool.overrides_validated,
                    "overrides_regressed": self._pool.overrides_regressed,
                }
            )
        if "select report_id from daily_governance_reports" in normalized:
            target_date = params[0]
            existing = self._pool.reports.get(target_date)
            return _FakeResult(one={"report_id": existing["report_id"]} if existing else None)
        if "insert into daily_governance_reports" in normalized:
            target_date = params[0]
            if target_date in self._pool.reports:
                return _FakeResult(one=None)
            report_id = str(uuid4())
            self._pool.reports[target_date] = {
                "report_id": report_id,
                "ist_date": target_date,
                "total_spend_usd": params[1],
                "tasks_completed": params[2],
                "tasks_blocked": params[3],
                "nova_vetoes": params[4],
                "nova_counters": params[5],
                "qa_passed": params[6],
                "qa_flagged": params[7],
                "overrides_validated": params[8],
                "overrides_regressed": params[9],
                "summary_card": params[10],
            }
            return _FakeResult(one={"report_id": report_id})
        raise AssertionError(f"Unexpected SQL in test: {sql}")


class _FakeLedgerPool:
    def __init__(self) -> None:
        self.tasks_completed = 4
        self.tasks_blocked = 1
        self.nova_vetoes = 2
        self.nova_counters = 3
        self.audit_spend_usd = 0.0125
        self.exec_spend_usd = 0.2500
        self.qa_passed = 3
        self.qa_flagged = 1
        self.qa_spend_usd = 0.0450
        self.overrides_validated = 1
        self.overrides_regressed = 0
        self.reports: dict[date, dict[str, Any]] = {}
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self):
        yield _FakeConn(self)


def test_migration_007_is_additive_and_has_required_columns() -> None:
    sql = MIGRATION_007_PATH.read_text(encoding="utf-8")
    non_comment = "\n".join(
        line for line in sql.splitlines() if not line.lstrip().startswith("--")
    )
    lower = non_comment.lower()
    assert "drop table" not in lower
    assert "truncate" not in lower
    assert "create table if not exists daily_governance_reports" in lower
    for col in (
        "report_id",
        "ist_date",
        "total_spend_usd",
        "tasks_completed",
        "tasks_blocked",
        "nova_vetoes",
        "nova_counters",
        "qa_passed",
        "qa_flagged",
        "overrides_validated",
        "overrides_regressed",
        "summary_card",
        "delivered_at",
    ):
        assert col in lower


def test_build_daily_governance_metrics_uses_ist_boundaries_and_sums_costs() -> None:
    pool = _FakeLedgerPool()
    target_date = date(2026, 11, 29)
    metrics = build_daily_governance_metrics(pool, ist_date=target_date)

    assert metrics["ist_date"] == "2026-11-29"
    assert metrics["total_spend_usd"] == 0.3075
    assert abs(metrics["budget_pct"] - 7.6875) < 1e-6
    assert metrics["tasks_completed"] == 4
    assert metrics["tasks_blocked"] == 1
    assert metrics["nova_vetoes"] == 2
    assert metrics["nova_counters"] == 3
    assert metrics["qa_passed"] == 3
    assert metrics["qa_flagged"] == 1
    assert metrics["overrides_validated"] == 1
    assert metrics["overrides_regressed"] == 0

    expected_start = datetime(2026, 11, 29, 0, 0, 0, tzinfo=IST)
    expected_end = datetime(2026, 11, 30, 0, 0, 0, tzinfo=IST)
    assert len(pool.queries) == 5
    for _, params in pool.queries:
        assert params == (expected_start, expected_end)


def test_format_daily_governance_card_is_compact_html() -> None:
    card = format_daily_governance_card(
        {
            "ist_date": "2026-11-29",
            "total_spend_usd": 0.3075,
            "budget_pct": 7.6875,
            "tasks_completed": 4,
            "tasks_blocked": 1,
            "nova_vetoes": 2,
            "nova_counters": 3,
            "qa_passed": 3,
            "qa_flagged": 1,
            "overrides_validated": 1,
            "overrides_regressed": 0,
        }
    )
    lines = card.splitlines()
    assert len(lines) == 6
    assert lines[0] == "<b>🌙 Luna → 📊 Ledger-7 Daily Scorecard (2026-11-29 IST)</b>"
    assert "💰 <b>Spend:</b> $0.3075 / $4.00 (7.7%)" in lines[1]
    assert "📦 <b>Tasks:</b> 4 done | 1 blocked" in lines[2]
    assert "🛠️ <b>Nova Gate:</b> 2 vetoes | 3 counters" in lines[3]
    assert "🔍 <b>Blind QA:</b> 3 passed | 1 flagged" in lines[4]
    assert "⚡ <b>Overrides:</b> 1 validated | 0 regressed" in lines[5]


def test_run_scheduled_daily_report_gating_and_idempotency(monkeypatch: Any) -> None:
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999001")
    pool = _FakeLedgerPool()
    sent: list[tuple[str, dict[str, Any]]] = []

    def _fake_send(text: str, *, chat_id: str | None = None, parse_mode: str = "HTML") -> None:
        sent.append((text, {"chat_id": chat_id, "parse_mode": parse_mode}))

    # 1. Before 23:30 IST -> no-op
    early = run_scheduled_daily_report(
        pool,
        _fake_send,
        now_ist=datetime(2026, 11, 29, 23, 29, tzinfo=IST),
        force=False,
    )
    assert early is None
    assert sent == []
    assert pool.reports == {}

    # 2. At 23:30 IST -> persists & sends once
    first = run_scheduled_daily_report(
        pool,
        _fake_send,
        now_ist=datetime(2026, 11, 29, 23, 30, tzinfo=IST),
        force=False,
    )
    assert first is not None
    assert first["delivered"] is True
    assert first["report_id"] is not None
    assert len(sent) == 1
    assert sent[0][1] == {"chat_id": "999001", "parse_mode": "HTML"}
    assert "Ledger-7 Daily Scorecard (2026-11-29 IST)" in sent[0][0]

    # 3. Restart / subsequent tick at 23:45 IST -> idempotent skip
    second = run_scheduled_daily_report(
        pool,
        _fake_send,
        now_ist=datetime(2026, 11, 29, 23, 45, tzinfo=IST),
        force=False,
    )
    assert second is None
    assert len(sent) == 1

    # 4. On-demand force=True -> delivers card without overwriting existing scheduled row
    existing_report_id = pool.reports[date(2026, 11, 29)]["report_id"]
    forced = run_scheduled_daily_report(
        pool,
        _fake_send,
        now_ist=datetime(2026, 11, 29, 23, 50, tzinfo=IST),
        force=True,
    )
    assert forced is not None
    assert forced["delivered"] is True
    assert forced["forced"] is True
    assert len(sent) == 2
    assert pool.reports[date(2026, 11, 29)]["report_id"] == existing_report_id


def test_run_daemon_tick_invokes_daily_report_hook() -> None:
    ledger = InMemoryLedgerRepository()
    settings = Settings(
        telegram_enabled=False,
        telegram_bot_token=None,
        telegram_founder_chat_id=None,
    )
    router = SeatModelRouter(ledger=ledger, settings=settings)
    bridge = TelegramBridge(settings=settings, ledger=ledger, router=router)
    scheduler = ISTGovernanceScheduler(
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )

    seen_times: list[datetime] = []
    now_ist = datetime(2026, 11, 29, 23, 31, tzinfo=IST)
    result = run_daemon_tick(
        scheduler=scheduler,
        ledger=ledger,
        bridge=bridge,
        now_ist=now_ist,
        completed_slots=set(),
        daily_report_hook=lambda dt: seen_times.append(dt) or {"ist_date": dt.date().isoformat()},
    )
    assert seen_times == [now_ist]
    assert result["daily_report"] == {"ist_date": "2026-11-29"}


def test_telegram_bridge_daily_report_command() -> None:
    pool = _FakeLedgerPool()
    ledger = InMemoryLedgerRepository()
    ledger._pool = pool  # type: ignore[attr-defined]
    settings = Settings(
        telegram_enabled=True,
        telegram_bot_token="123:ABC",
        telegram_founder_chat_id="777888",
    )
    router = SeatModelRouter(ledger=ledger, settings=settings)
    sent_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sendMessage"):
            sent_payloads.append(dict(httpx.QueryParams(request.content.decode("utf-8"))))
            import json

            sent_payloads[-1] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=client,
    )
    bridge._now_ist = lambda: datetime(2026, 11, 29, 14, 15, tzinfo=IST)  # type: ignore[method-assign]

    res = bridge.handle_update(
        {
            "update_id": 101,
            "message": {
                "message_id": 5,
                "chat": {"id": 777888},
                "text": "/daily_report",
            },
        }
    )
    assert res["ok"] is True
    assert res["action"] == "command:/daily_report"
    assert res["delivered"] is True
    assert res["ist_date"] == "2026-11-29"
    assert res["llm_invoked"] is False
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["chat_id"] == "777888"
    assert sent_payloads[0]["parse_mode"] == "HTML"
    assert "Ledger-7 Daily Scorecard (2026-11-29 IST)" in sent_payloads[0]["text"]
