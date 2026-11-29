"""Tests for Phase 5 Live Forward Shadow-Tracking (Paper-Sim #6C)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx

from aurelia.config import Settings
from aurelia.ledger import InMemoryLedgerRepository
from aurelia.shadow_tracker import (
    SHADOW_TOTAL_COST_PIPS,
    OhlcBar,
    ShadowTracker,
    compute_shadow_pnl_usd,
    fetch_twelvedata_bars,
    is_market_closed_utc,
)
from aurelia.telegram_bridge import TelegramBridge
from aurelia.xau_backtester import pips_to_price


class _FakeResult:
    def __init__(self, *, one: Any = None, all_rows: list[Any] | None = None) -> None:
        self._one = one
        self._all = all_rows or []

    def fetchone(self) -> Any:
        return self._one

    def fetchall(self) -> list[Any]:
        return list(self._all)


def _trade_tuple(t: dict[str, Any]) -> tuple[Any, ...]:
    return (
        t["trade_id"],
        t["candidate_id"],
        t["archetype"],
        t["direction"],
        t["status"],
        t["entry_time_utc"],
        t["entry_price"],
        t["stop_loss"],
        t["take_profit"],
        t["stop_pips"],
        t["rr_target"],
        t["exit_time_utc"],
        t["exit_price"],
        t["exit_reason"],
        t["pnl_pips"],
        t["pnl_usd"],
        t["bar_timestamp_utc"],
    )


def _cand_tuple(c: dict[str, Any]) -> tuple[Any, ...]:
    return (
        c["candidate_id"],
        c["task_id"],
        c.get("execution_id"),
        c.get("qa_id"),
        c["strategy_name"],
        c["timeframe"],
        c["metrics_json"],
        c.get("red_team_notes"),
        c["status"],
        c.get("promoted_at"),
        c["created_at"],
        c.get("shadow_paused", False),
    )


class _FakeConn:
    def __init__(self, db: _FakeShadowDbPool) -> None:
        self.db = db

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeResult:
        norm = " ".join(sql.split())
        self.db.queries.append((norm, params))

        if norm.startswith("CREATE TABLE") or norm.startswith("CREATE INDEX"):
            return _FakeResult()
        if norm.startswith("ALTER TABLE paper_candidates"):
            return _FakeResult()

        if "FROM paper_candidates" in norm and "WHERE LOWER(status) IN" in norm:
            rows = [
                _cand_tuple(c)
                for c in self.db.paper_candidates.values()
                if str(c.get("status", "")).lower() in {"promoted", "active"}
                and not c.get("shadow_paused", False)
            ]
            return _FakeResult(all_rows=rows)

        if "UPDATE paper_candidates SET shadow_paused =" in norm:
            paused = bool(params[0])
            exact = str(params[1]).lower()
            for cid, c in self.db.paper_candidates.items():
                tid = str(c["task_id"]).lower()
                cid_l = cid.lower()
                if (
                    cid_l == exact
                    or cid_l.startswith(exact)
                    or tid == exact
                    or tid.startswith(exact)
                ) and str(c.get("status", "")).lower() in {"promoted", "active"}:
                    c["shadow_paused"] = paused
                    return _FakeResult(
                        one=(
                            c["candidate_id"],
                            c["task_id"],
                            c["strategy_name"],
                            c["timeframe"],
                            c["status"],
                            c["shadow_paused"],
                        )
                    )
            return _FakeResult(one=None)

        if "FROM paper_trades WHERE status = 'OPEN'" in norm:
            rows = [_trade_tuple(t) for t in self.db.paper_trades if t["status"] == "OPEN"]
            return _FakeResult(all_rows=rows)

        if "FROM paper_trades WHERE status = 'CLOSED'" in norm:
            limit = int(params[0]) if params else 200
            closed = [t for t in self.db.paper_trades if t["status"] == "CLOSED"]
            closed.sort(key=lambda t: t["exit_time_utc"], reverse=True)
            return _FakeResult(all_rows=[_trade_tuple(t) for t in closed[:limit]])

        if "INSERT INTO paper_trades" in norm:
            cid = str(params[1])
            entry_ts = params[4]
            for existing in self.db.paper_trades:
                if existing["candidate_id"] == cid and existing["entry_time_utc"] == entry_ts:
                    return _FakeResult(one=None)
            trade = {
                "trade_id": str(params[0]),
                "candidate_id": cid,
                "archetype": params[2],
                "direction": params[3],
                "status": "OPEN",
                "entry_time_utc": entry_ts,
                "entry_price": float(params[5]),
                "stop_loss": float(params[6]),
                "take_profit": float(params[7]),
                "stop_pips": float(params[8]),
                "rr_target": float(params[9]),
                "exit_time_utc": None,
                "exit_price": None,
                "exit_reason": None,
                "pnl_pips": None,
                "pnl_usd": None,
                "bar_timestamp_utc": params[10],
            }
            self.db.paper_trades.append(trade)
            return _FakeResult(one=_trade_tuple(trade))

        if "UPDATE paper_trades SET status = 'CLOSED'" in norm:
            trade_id = str(params[5])
            for t in self.db.paper_trades:
                if t["trade_id"] == trade_id and t["status"] == "OPEN":
                    t["status"] = "CLOSED"
                    t["exit_time_utc"] = params[0]
                    t["exit_price"] = float(params[1])
                    t["exit_reason"] = params[2]
                    t["pnl_pips"] = float(params[3])
                    t["pnl_usd"] = float(params[4])
                    return _FakeResult(one=_trade_tuple(t))
            return _FakeResult(one=None)

        return _FakeResult()


class _FakeShadowDbPool:
    def __init__(self) -> None:
        self.paper_candidates: dict[str, dict[str, Any]] = {}
        self.paper_trades: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self):
        yield _FakeConn(self)

    def add_candidate(
        self,
        *,
        strategy_name: str,
        archetype: str,
        timeframe: str = "15m",
        rr_target: float = 2.0,
        status: str = "promoted",
    ) -> dict[str, Any]:
        cid = str(uuid4())
        tid = str(uuid4())
        cand = {
            "candidate_id": cid,
            "task_id": tid,
            "execution_id": str(uuid4()),
            "qa_id": str(uuid4()),
            "strategy_name": strategy_name,
            "timeframe": timeframe,
            "metrics_json": {
                "archetype": archetype,
                "rr_target": rr_target,
                "trade_count": 120,
                "profit_factor": 1.65,
                "win_rate": 0.48,
                "net_pnl_usd": 1850.0,
                "max_dd_pct": 8.5,
            },
            "red_team_notes": "Passed blind QA.",
            "status": status,
            "promoted_at": datetime.now(UTC),
            "created_at": datetime.now(UTC),
            "shadow_paused": False,
        }
        self.paper_candidates[cid] = cand
        return cand


def _make_15m_range_bars(
    start_ts: datetime,
    count: int,
    *,
    open_p: float = 3500.0,
    high_p: float = 3502.0,
    low_p: float = 3498.0,
    close_p: float = 3500.0,
) -> list[OhlcBar]:
    return [
        OhlcBar(
            ts=start_ts + timedelta(minutes=15 * i),
            open=open_p,
            high=high_p,
            low=low_p,
            close=close_p,
            timeframe="15m",
        )
        for i in range(count)
    ]


def test_idempotent_bar_processing_prevents_duplicate_fills() -> None:
    db = _FakeShadowDbPool()
    db.add_candidate(
        strategy_name="Asian Breakout 15m",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    day = datetime(2026, 11, 25, 0, 0, tzinfo=UTC)  # Wednesday
    asian_bars = _make_15m_range_bars(day, 24, high_p=3502.0, low_p=3498.0, close_p=3500.0)
    breakout_bar = OhlcBar(
        ts=datetime(2026, 11, 25, 6, 15, tzinfo=UTC),
        open=3500.5,
        high=3504.0,
        low=3500.0,
        close=3503.0,
        timeframe="15m",
    )
    bars_15m = [*asian_bars, breakout_bar]

    def fetcher(tf: str, _now: datetime) -> list[OhlcBar]:
        return bars_15m if tf == "15m" else []

    alerts: list[str] = []
    tracker1 = ShadowTracker(
        db_pool=db,
        bar_fetcher=fetcher,
        send_telegram_fn=lambda txt, **_kw: alerts.append(txt),
    )
    res1 = tracker1.tick(now_utc=datetime(2026, 11, 25, 6, 31, tzinfo=UTC))
    assert len(res1["opened"]) == 1
    assert len(db.paper_trades) == 1

    # Re-run same bars on same tracker -> no duplicates
    res2 = tracker1.tick(now_utc=datetime(2026, 11, 25, 6, 32, tzinfo=UTC))
    assert len(res2["opened"]) == 0
    assert len(db.paper_trades) == 1

    # Simulate daemon restart with fresh ShadowTracker instance -> UNIQUE constraint prevents dup
    tracker2 = ShadowTracker(
        db_pool=db,
        bar_fetcher=fetcher,
        send_telegram_fn=lambda txt, **_kw: alerts.append(txt),
    )
    res3 = tracker2.tick(now_utc=datetime(2026, 11, 25, 6, 33, tzinfo=UTC))
    assert len(res3["opened"]) == 0
    assert len(db.paper_trades) == 1


def test_asian_breakout_cost_deduction_and_sl_before_tp() -> None:
    db = _FakeShadowDbPool()
    db.add_candidate(
        strategy_name="Asian Breakout 15m",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    day = datetime(2026, 11, 25, 0, 0, tzinfo=UTC)
    bars_15m = _make_15m_range_bars(day, 24, high_p=3502.0, low_p=3498.0, close_p=3500.0)
    breakout_bar = OhlcBar(
        ts=datetime(2026, 11, 25, 6, 15, tzinfo=UTC),
        open=3500.0,
        high=3504.0,
        low=3500.0,
        close=3503.0,
        timeframe="15m",
    )
    bars_15m.append(breakout_bar)

    alerts: list[str] = []
    tracker = ShadowTracker(
        db_pool=db,
        bar_fetcher=lambda tf, _now: bars_15m if tf == "15m" else [],
        send_telegram_fn=lambda txt, **_kw: alerts.append(txt),
    )
    res_open = tracker.tick(now_utc=datetime(2026, 11, 25, 6, 31, tzinfo=UTC))
    assert len(res_open["opened"]) == 1
    trade = res_open["opened"][0]
    assert trade["direction"] == "LONG"
    # Entry price includes 1.8 pips spread + 0.3 pips slippage = 2.1 pips = $0.21
    expected_entry = round(3503.0 + pips_to_price(SHADOW_TOTAL_COST_PIPS), 2)
    assert trade["entry_price"] == expected_entry

    # Next bar hits TP cleanly
    tp_bar = OhlcBar(
        ts=datetime(2026, 11, 25, 6, 30, tzinfo=UTC),
        open=3503.0,
        high=trade["take_profit"] + 1.0,
        low=3502.5,
        close=trade["take_profit"] + 0.5,
        timeframe="15m",
    )
    bars_15m.append(tp_bar)
    res_close = tracker.tick(now_utc=datetime(2026, 11, 25, 6, 46, tzinfo=UTC))
    assert len(res_close["closed"]) == 1
    closed = res_close["closed"][0]
    assert closed["exit_reason"] == "TP"
    expected_pnl_pips = round(trade["stop_pips"] * 2.0 - SHADOW_TOTAL_COST_PIPS, 2)
    assert closed["pnl_pips"] == expected_pnl_pips
    assert closed["pnl_usd"] == compute_shadow_pnl_usd(expected_pnl_pips, trade["stop_pips"])
    assert len(alerts) == 2

    # Verify SL is checked before TP on ambiguous bar
    db2 = _FakeShadowDbPool()
    db2.add_candidate(
        strategy_name="Asian Breakout 15m",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    bars_ambig = [*_make_15m_range_bars(day, 24, high_p=3502.0, low_p=3498.0), breakout_bar]
    tracker_ambig = ShadowTracker(
        db_pool=db2,
        bar_fetcher=lambda tf, _now: bars_ambig if tf == "15m" else [],
    )
    res_ambig_open = tracker_ambig.tick(now_utc=datetime(2026, 11, 25, 6, 31, tzinfo=UTC))
    opened_ambig = res_ambig_open["opened"][0]
    bars_ambig.append(
        OhlcBar(
            ts=datetime(2026, 11, 25, 6, 30, tzinfo=UTC),
            open=3503.0,
            high=opened_ambig["take_profit"] + 2.0,
            low=opened_ambig["stop_loss"] - 2.0,
            close=3503.0,
            timeframe="15m",
        )
    )
    res_ambig_close = tracker_ambig.tick(now_utc=datetime(2026, 11, 25, 6, 46, tzinfo=UTC))
    closed_ambig = res_ambig_close["closed"][0]
    assert closed_ambig["exit_reason"] == "SL"


def test_london_breakout_and_2045_flat_cutoff_and_daily_summary() -> None:
    db = _FakeShadowDbPool()
    db.add_candidate(
        strategy_name="London Breakout 15m",
        archetype="london_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    london_start = datetime(2026, 11, 25, 7, 0, tzinfo=UTC)
    bars_15m = _make_15m_range_bars(london_start, 12, high_p=3510.0, low_p=3504.0, close_p=3506.0)
    # 10:15 UTC SHORT breakout below 3504.0
    bars_15m.append(
        OhlcBar(
            ts=datetime(2026, 11, 25, 10, 15, tzinfo=UTC),
            open=3505.0,
            high=3505.5,
            low=3501.0,
            close=3502.0,
            timeframe="15m",
        )
    )

    alerts: list[str] = []
    tracker = ShadowTracker(
        db_pool=db,
        bar_fetcher=lambda tf, _now: bars_15m if tf == "15m" else [],
        send_telegram_fn=lambda txt, **_kw: alerts.append(txt),
    )
    res_open = tracker.tick(now_utc=datetime(2026, 11, 25, 10, 31, tzinfo=UTC))
    assert len(res_open["opened"]) == 1
    trade = res_open["opened"][0]
    assert trade["archetype"] == "london_breakout"
    assert trade["direction"] == "SHORT"
    assert trade["entry_price"] == round(3502.0 - pips_to_price(SHADOW_TOTAL_COST_PIPS), 2)

    # 20:45 UTC bar triggers FLAT_CUTOFF
    bars_15m.append(
        OhlcBar(
            ts=datetime(2026, 11, 25, 20, 45, tzinfo=UTC),
            open=3501.0,
            high=3502.0,
            low=3500.5,
            close=3501.2,
            timeframe="15m",
        )
    )
    res_flat = tracker.tick(now_utc=datetime(2026, 11, 25, 20, 50, tzinfo=UTC))
    assert len(res_flat["closed"]) == 1
    assert res_flat["closed"][0]["exit_reason"] == "FLAT_CUTOFF"
    assert res_flat["closed"][0]["exit_price"] == 3501.2
    assert res_flat["daily_summary_sent"] is True
    assert any("Daily Summary" in a for a in alerts)

    # Running again at 20:51 UTC does not duplicate the daily summary
    res_again = tracker.tick(now_utc=datetime(2026, 11, 25, 20, 51, tzinfo=UTC))
    assert res_again["daily_summary_sent"] is False


def test_weekend_market_closure_and_twelvedata_fetcher() -> None:
    assert is_market_closed_utc(datetime(2026, 11, 28, 12, 0, tzinfo=UTC)) is True  # Saturday
    assert is_market_closed_utc(datetime(2026, 11, 29, 10, 0, tzinfo=UTC)) is True  # Sun < 22:00
    assert is_market_closed_utc(datetime(2026, 11, 29, 22, 0, tzinfo=UTC)) is False  # Sun 22:00

    db = _FakeShadowDbPool()
    tracker = ShadowTracker(db_pool=db)
    sat_res = tracker.tick(now_utc=datetime(2026, 11, 28, 12, 0, tzinfo=UTC))
    assert sat_res["skipped"] is True
    assert sat_res["reason"] == "market_closed"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["symbol"] == "XAU/USD"
        assert request.url.params["interval"] == "5min"
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "values": [
                    {
                        "datetime": "2026-11-25 10:05:00",
                        "open": "3501.0",
                        "high": "3502.0",
                        "low": "3500.0",
                        "close": "3501.5",
                    },
                    {
                        "datetime": "2026-11-25 10:00:00",
                        "open": "3500.0",
                        "high": "3501.2",
                        "low": "3499.5",
                        "close": "3501.0",
                    },
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    bars = fetch_twelvedata_bars(
        "5m",
        "demo-key",
        now_utc=datetime(2026, 11, 25, 10, 6, tzinfo=UTC),
        http_client=client,
    )
    # 10:05:00 bar is incomplete at 10:06:00 (closes at 10:10:00), only 10:00:00 is completed
    assert len(bars) == 1
    assert bars[0].ts == datetime(2026, 11, 25, 10, 0, tzinfo=UTC)
    assert bars[0].close == 3501.0


def test_telegram_shadow_commands_status_pause_and_resume() -> None:
    db = _FakeShadowDbPool()
    cand = db.add_candidate(
        strategy_name="Asian Breakout 15m",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    short_task = cand["task_id"][:8]

    settings = Settings(
        telegram_enabled=True,
        telegram_bot_token="test-token",
        telegram_founder_chat_id="555000111",
    )
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger._pool = db  # type: ignore[attr-defined]
    sent_messages: list[dict[str, Any]] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        if request.url.path.endswith("/sendMessage"):
            sent_messages.append(_json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    client = httpx.Client(transport=httpx.MockTransport(tg_handler))
    bridge = TelegramBridge(settings=settings, ledger=ledger, http_client=client)

    res_status = bridge.handle_update(
        {
            "update_id": 1,
            "message": {"chat": {"id": 555000111}, "text": "/shadow"},
        }
    )
    assert res_status["action"] == "command:/shadow"
    assert "Shadow #6C Live Bench" in res_status["reply"]
    assert short_task in res_status["reply"]
    assert "Closed Stats:" in res_status["reply"]

    res_pause = bridge.handle_update(
        {
            "update_id": 2,
            "message": {"chat": {"id": 555000111}, "text": f"/shadow pause {short_task}"},
        }
    )
    assert res_pause["action"] == "command:/shadow_pause"
    assert res_pause["updated"] is True
    assert res_pause["shadow_paused"] is True

    res_resume = bridge.handle_update(
        {
            "update_id": 3,
            "message": {"chat": {"id": 555000111}, "text": f"/shadow resume {short_task}"},
        }
    )
    assert res_resume["action"] == "command:/shadow_resume"
    assert res_resume["updated"] is True
    assert res_resume["shadow_paused"] is False
