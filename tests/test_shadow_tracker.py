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
    evaluate_shadow_candidate_health,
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
        if norm.startswith("ALTER TABLE paper_candidates") or norm.startswith(
            "ALTER TABLE paper_trades"
        ):
            return _FakeResult()

        if "FROM paper_candidates" in norm and "WHERE LOWER(status) IN" in norm:
            rows = [
                _cand_tuple(c)
                for c in self.db.paper_candidates.values()
                if str(c.get("status", "")).lower() in {"promoted", "active"}
                and not c.get("shadow_paused", False)
            ]
            return _FakeResult(all_rows=rows)

        if "FROM paper_candidates" in norm:
            rows = [_cand_tuple(c) for c in self.db.paper_candidates.values()]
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

        if "FROM paper_trades WHERE candidate_id = %s AND status = 'CLOSED'" in norm:
            cid = str(params[0])
            closed = [
                t
                for t in self.db.paper_trades
                if str(t["candidate_id"]) == cid and t["status"] == "CLOSED"
            ]
            closed.sort(key=lambda t: (t["exit_time_utc"], t["entry_time_utc"]))
            return _FakeResult(all_rows=[_trade_tuple(t) for t in closed])

        if "FROM paper_trades WHERE status = 'CLOSED'" in norm:
            limit = int(params[0]) if params else 200
            closed = [t for t in self.db.paper_trades if t["status"] == "CLOSED"]
            closed.sort(key=lambda t: t["exit_time_utc"], reverse=True)
            return _FakeResult(all_rows=[_trade_tuple(t) for t in closed[:limit]])

        if "FROM paper_trades WHERE entry_time_utc = %s" in norm:
            entry_ts, direction, entry_p, sl, tp = params[:5]
            for t in self.db.paper_trades:
                if (
                    t["entry_time_utc"] == entry_ts
                    and str(t["direction"]).upper() == str(direction).upper()
                    and float(t["entry_price"]) == float(entry_p)
                    and float(t["stop_loss"]) == float(sl)
                    and float(t["take_profit"]) == float(tp)
                ):
                    return _FakeResult(one=(t["trade_id"],))
            return _FakeResult(one=None)

        if "UPDATE paper_candidates SET status = 'RETIRED'" in norm:
            reason = params[0] if len(params) == 2 else None
            cid = str(params[-1])
            if cid in self.db.paper_candidates:
                self.db.paper_candidates[cid]["status"] = "RETIRED"
                self.db.paper_candidates[cid]["shadow_paused"] = True
                if reason is not None:
                    self.db.paper_candidates[cid]["failure_reason"] = reason
            return _FakeResult()

        if "UPDATE paper_candidates SET status = 'WINNER_CANDIDATE'" in norm:
            cid = str(params[0])
            if cid in self.db.paper_candidates:
                self.db.paper_candidates[cid]["status"] = "WINNER_CANDIDATE"
            return _FakeResult()

        if "UPDATE strategy_proposals SET status = 'RETIRED'" in norm:
            post_mortem, spec_hash = params[0], str(params[1])
            for prop in self.db.strategy_proposals:
                if prop.get("spec_hash") == spec_hash:
                    prop["status"] = "RETIRED"
                    prop["failure_reason"] = post_mortem
            return _FakeResult()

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
        self.strategy_proposals: list[dict[str, Any]] = []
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
    # Per-trade Telegram alerts are disabled; trades log silently to Postgres only
    assert len(alerts) == 0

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


def test_shadow_session_boundary_and_signal_deduplication() -> None:
    db = _FakeShadowDbPool()
    c1 = db.add_candidate(
        strategy_name="Asian Breakout 15m A",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    c1["metrics_json"]["session_start_utc"] = "08:00"
    c1["metrics_json"]["session_end_utc"] = "12:00"

    c2 = db.add_candidate(
        strategy_name="Asian Breakout 15m B",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    c2["metrics_json"]["session_start_utc"] = "08:00"
    c2["metrics_json"]["session_end_utc"] = "12:00"

    day = datetime(2026, 11, 25, 0, 0, tzinfo=UTC)
    asian_bars = _make_15m_range_bars(day, 24, high_p=3502.0, low_p=3498.0, close_p=3500.0)
    # 06:15 UTC breakout is outside [08:00, 12:00) -> MUST be rejected
    outside_bar = OhlcBar(
        ts=datetime(2026, 11, 25, 6, 15, tzinfo=UTC),
        open=3500.5,
        high=3504.0,
        low=3500.0,
        close=3503.0,
        timeframe="15m",
    )
    tracker = ShadowTracker(
        db_pool=db,
        bar_fetcher=lambda tf, _now: [*asian_bars, outside_bar] if tf == "15m" else [],
    )
    res_outside = tracker.tick(now_utc=datetime(2026, 11, 25, 6, 31, tzinfo=UTC))
    assert len(res_outside["opened"]) == 0
    assert len(db.paper_trades) == 0

    # 08:15 UTC breakout is inside [08:00, 12:00), but two identical candidates must dedup to 1
    inside_bar = OhlcBar(
        ts=datetime(2026, 11, 25, 8, 15, tzinfo=UTC),
        open=3500.5,
        high=3504.0,
        low=3500.0,
        close=3503.0,
        timeframe="15m",
    )
    tracker2 = ShadowTracker(
        db_pool=db,
        bar_fetcher=lambda tf, _now: [*asian_bars, inside_bar] if tf == "15m" else [],
    )
    res_inside = tracker2.tick(now_utc=datetime(2026, 11, 25, 8, 31, tzinfo=UTC))
    assert len(res_inside["opened"]) == 1
    assert len(db.paper_trades) == 1


def test_shadow_candidate_health_auto_retire_and_winner_dossier() -> None:
    db = _FakeShadowDbPool()
    cand_loss = db.add_candidate(
        strategy_name="Bad Strat",
        archetype="three_candle_breakout",
        timeframe="5m",
        rr_target=2.0,
    )
    cand_loss["metrics_json"]["spec_hash"] = "hash-bad-1"
    db.strategy_proposals.append({"spec_hash": "hash-bad-1", "status": "APPROVED"})

    base_ts = datetime(2026, 11, 25, 8, 0, tzinfo=UTC)
    for idx in range(5):
        db.paper_trades.append(
            {
                "trade_id": str(uuid4()),
                "candidate_id": cand_loss["candidate_id"],
                "archetype": "three_candle_breakout",
                "direction": "LONG",
                "status": "CLOSED",
                "entry_time_utc": base_ts + timedelta(minutes=15 * idx),
                "entry_price": 3500.0,
                "stop_loss": 3495.0,
                "take_profit": 3510.0,
                "stop_pips": 50.0,
                "rr_target": 2.0,
                "exit_time_utc": base_ts + timedelta(minutes=15 * idx + 5),
                "exit_price": 3496.5,
                "exit_reason": "SL",
                "pnl_pips": -35.0,
                "pnl_usd": -70.0,
                "bar_timestamp_utc": base_ts + timedelta(minutes=15 * idx),
            }
        )

    woke: list[dict[str, Any]] = []
    retire_res = evaluate_shadow_candidate_health(
        db,
        cand_loss,
        wake_alpha_fn=lambda **kw: woke.append(kw),
    )
    assert retire_res["action"] == "RETIRED"
    assert cand_loss["status"] == "RETIRED"
    assert cand_loss["shadow_paused"] is True
    assert db.strategy_proposals[0]["status"] == "RETIRED"
    assert len(woke) == 1

    # Winner candidate (>= 30 trades, PF >= 1.25, max_dd_pips < 100) -> single +1 Luna dossier
    cand_win = db.add_candidate(
        strategy_name="Good Strat",
        archetype="volume_profile_va",
        timeframe="15m",
        rr_target=2.0,
    )
    for idx in range(30):
        is_win = idx % 2 == 0
        db.paper_trades.append(
            {
                "trade_id": str(uuid4()),
                "candidate_id": cand_win["candidate_id"],
                "archetype": "volume_profile_va",
                "direction": "LONG",
                "status": "CLOSED",
                "entry_time_utc": base_ts + timedelta(hours=idx + 1),
                "entry_price": 3500.0,
                "stop_loss": 3496.0,
                "take_profit": 3508.0,
                "stop_pips": 40.0,
                "rr_target": 2.0,
                "exit_time_utc": base_ts + timedelta(hours=idx + 1, minutes=10),
                "exit_price": 3508.0 if is_win else 3496.0,
                "exit_reason": "TP" if is_win else "SL",
                "pnl_pips": 60.0 if is_win else -40.0,
                "pnl_usd": 150.0 if is_win else -100.0,
                "bar_timestamp_utc": base_ts + timedelta(hours=idx + 1),
            }
        )

    dossiers: list[str] = []
    win_res = evaluate_shadow_candidate_health(
        db,
        cand_win,
        send_telegram_fn=lambda html_txt, **_kw: dossiers.append(html_txt),
    )
    assert win_res["action"] == "WINNER_CANDIDATE"
    assert cand_win["status"] == "WINNER_CANDIDATE"
    assert len(dossiers) == 1
    assert "WINNER_CANDIDATE" in dossiers[0]

    # Re-evaluating does NOT send a duplicate dossier
    win_res2 = evaluate_shadow_candidate_health(
        db,
        cand_win,
        send_telegram_fn=lambda html_txt, **_kw: dossiers.append(html_txt),
    )
    assert win_res2["dossier_sent"] is False
    assert len(dossiers) == 1


def test_shadow_status_slot_capacity_and_legacy_audit() -> None:
    from aurelia.config import Settings
    from aurelia.shadow_tracker import audit_legacy_shadow_candidates

    db = _FakeShadowDbPool()
    # 1. Valid implemented candidate in session (07:00-18:00 UTC) with open trade at 09:00 UTC
    cand_valid = db.add_candidate(
        strategy_name="Valid VA",
        archetype="volume_profile_va",
        timeframe="15m",
        rr_target=2.0,
    )
    cand_valid["metrics_json"]["session_window"] = "07:00-18:00 UTC"
    db.paper_trades.append(
        {
            "trade_id": str(uuid4()),
            "candidate_id": cand_valid["candidate_id"],
            "archetype": "volume_profile_va",
            "direction": "LONG",
            "status": "OPEN",
            "entry_time_utc": datetime(2026, 6, 15, 9, 0, tzinfo=UTC),
            "entry_price": 3500.0,
            "stop_loss": 3495.0,
            "take_profit": 3510.0,
            "stop_pips": 50.0,
            "rr_target": 2.0,
            "exit_time_utc": None,
            "exit_price": None,
            "exit_reason": None,
            "pnl_pips": None,
            "pnl_usd": None,
            "bar_timestamp_utc": datetime(2026, 6, 15, 9, 0, tzinfo=UTC),
        }
    )

    # 2. Legacy unimplemented candidate (asian_breakout) + off-session open trade at 07:00 UTC
    cand_legacy_arch = db.add_candidate(
        strategy_name="Legacy Asian",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    cand_legacy_arch["metrics_json"]["session_window"] = "00:00-06:00 UTC"
    db.paper_trades.append(
        {
            "trade_id": str(uuid4()),
            "candidate_id": cand_legacy_arch["candidate_id"],
            "archetype": "asian_breakout",
            "direction": "LONG",
            "status": "OPEN",
            "entry_time_utc": datetime(2026, 6, 15, 7, 0, tzinfo=UTC),
            "entry_price": 3505.0,
            "stop_loss": 3500.0,
            "take_profit": 3515.0,
            "stop_pips": 50.0,
            "rr_target": 2.0,
            "exit_time_utc": None,
            "exit_price": None,
            "exit_reason": None,
            "pnl_pips": None,
            "pnl_usd": None,
            "bar_timestamp_utc": datetime(2026, 6, 15, 7, 0, tzinfo=UTC),
        }
    )

    # 3. Implemented candidate with an open trade violating its session window
    cand_bad_session = db.add_candidate(
        strategy_name="Three Candle Off-Session",
        archetype="three_candle_breakout",
        timeframe="5m",
        rr_target=2.3,
    )
    cand_bad_session["metrics_json"]["session_window"] = "08:00-17:00 UTC"
    db.paper_trades.append(
        {
            "trade_id": str(uuid4()),
            "candidate_id": cand_bad_session["candidate_id"],
            "archetype": "three_candle_breakout",
            "direction": "SHORT",
            "status": "OPEN",
            "entry_time_utc": datetime(2026, 6, 15, 19, 0, tzinfo=UTC),
            "entry_price": 3510.0,
            "stop_loss": 3515.0,
            "take_profit": 3498.5,
            "stop_pips": 50.0,
            "rr_target": 2.3,
            "exit_time_utc": None,
            "exit_price": None,
            "exit_reason": None,
            "pnl_pips": None,
            "pnl_usd": None,
            "bar_timestamp_utc": datetime(2026, 6, 15, 19, 0, tzinfo=UTC),
        }
    )

    tracker = ShadowTracker(
        db_pool=db,
        settings=Settings(_env_file=None),
        bar_fetcher=lambda _tf, _now: [],
    )
    status_before = tracker.get_shadow_status()
    assert status_before["max_slots"] == 3
    assert status_before["occupied_slots"] == 3
    assert status_before["open_slots"] == 0

    woke_calls: list[dict[str, Any]] = []
    audit_res = audit_legacy_shadow_candidates(
        db,
        retire=True,
        wake_alpha_fn=lambda **kw: woke_calls.append(kw),
    )
    assert audit_res["audited"] == 3
    assert audit_res["retired_count"] == 2
    assert set(audit_res["retired_ids"]) == {
        cand_legacy_arch["candidate_id"],
        cand_bad_session["candidate_id"],
    }
    assert cand_legacy_arch["status"] == "RETIRED"
    assert cand_bad_session["status"] == "RETIRED"
    assert cand_valid["status"] == "promoted"
    assert audit_res["occupied_slots"] == 1
    assert audit_res["open_slots"] == 2
    assert audit_res["woke_alpha"] is True
    assert len(woke_calls) == 1

    status_after = tracker.get_shadow_status()
    assert status_after["occupied_slots"] == 1
    assert status_after["open_slots"] == 2
    assert "evidence_bundle" in audit_res
    assert audit_res["evidence_bundle"]["snapshot_type"] == "postgres_candidate_evidence_bundle"


def test_build_candidate_evidence_bundle_full_snapshot_and_duplicates() -> None:
    import json as _json

    from aurelia.shadow_tracker import build_candidate_evidence_bundle

    db = _FakeShadowDbPool()
    cand_a = db.add_candidate(
        strategy_name="VA Active",
        archetype="volume_profile_va",
        timeframe="15m",
        rr_target=2.0,
    )
    cand_b = db.add_candidate(
        strategy_name="Asian Duplicate",
        archetype="asian_breakout",
        timeframe="15m",
        rr_target=2.0,
    )
    cand_b["metrics_json"]["session_window"] = "00:00-06:00 UTC"
    cand_a["metrics_json"]["audit_hash"] = "audit_hash_va_001"
    cand_a["red_team_notes"] = "Red-Team: spread sensitivity healthy"
    dup_ts = datetime(2026, 6, 15, 9, 0, tzinfo=UTC)
    db.paper_trades.extend(
        [
            {
                "trade_id": str(uuid4()),
                "candidate_id": cand_a["candidate_id"],
                "archetype": "volume_profile_va",
                "direction": "LONG",
                "status": "CLOSED",
                "entry_time_utc": datetime(2026, 6, 14, 9, 0, tzinfo=UTC),
                "entry_price": 3490.0,
                "stop_loss": 3485.0,
                "take_profit": 3500.0,
                "stop_pips": 50.0,
                "rr_target": 2.0,
                "exit_time_utc": datetime(2026, 6, 14, 9, 30, tzinfo=UTC),
                "exit_price": 3500.0,
                "exit_reason": "TP",
                "pnl_pips": 75.0,
                "pnl_usd": 150.0,
                "bar_timestamp_utc": datetime(2026, 6, 14, 9, 0, tzinfo=UTC),
            },
            {
                "trade_id": str(uuid4()),
                "candidate_id": cand_a["candidate_id"],
                "archetype": "volume_profile_va",
                "direction": "LONG",
                "status": "OPEN",
                "entry_time_utc": dup_ts,
                "entry_price": 3500.0,
                "stop_loss": 3495.0,
                "take_profit": 3510.0,
                "stop_pips": 50.0,
                "rr_target": 2.0,
                "exit_time_utc": None,
                "exit_price": None,
                "exit_reason": None,
                "pnl_pips": None,
                "pnl_usd": None,
                "bar_timestamp_utc": dup_ts,
            },
            {
                "trade_id": str(uuid4()),
                "candidate_id": cand_b["candidate_id"],
                "archetype": "asian_breakout",
                "direction": "LONG",
                "status": "OPEN",
                "entry_time_utc": dup_ts,
                "entry_price": 3500.0,
                "stop_loss": 3495.0,
                "take_profit": 3510.0,
                "stop_pips": 50.0,
                "rr_target": 2.0,
                "exit_time_utc": None,
                "exit_price": None,
                "exit_reason": None,
                "pnl_pips": None,
                "pnl_usd": None,
                "bar_timestamp_utc": dup_ts,
            },
        ]
    )

    bundle = build_candidate_evidence_bundle(db_pool=db)
    serialized = _json.dumps(bundle)
    assert bundle["read_only_complete"] is True
    assert bundle["candidate_count"] == 2
    by_id = {c["candidate_id"]: c for c in bundle["candidates"]}

    va = by_id[cand_a["candidate_id"]]
    assert va["is_archetype_implemented"] is True
    assert va["blind_qa"]["audit_hash"] == "audit_hash_va_001"
    assert "spread sensitivity healthy" in str(va["blind_qa"]["red_team_critique"])
    assert va["shadow_stats"]["closed_trades"] == 1
    assert va["shadow_stats"]["net_pnl_pips"] == 75.0
    assert va["open_count"] == 1
    assert va["duplicate_signals"] == 1
    assert cand_b["candidate_id"] in va["open_positions"][0]["duplicate_with_candidates"]

    asian = by_id[cand_b["candidate_id"]]
    assert asian["is_archetype_implemented"] is False
    assert "unimplemented_archetype" in asian["hygiene_flags"]
    assert "duplicate_open_position" in asian["hygiene_flags"]
    assert "open_trade_outside_session_utc" in asian["hygiene_flags"]
    assert "audit_hash_va_001" in serialized


def test_close_shadow_trades_marks_orphan_trades_closed_and_preserves_active() -> None:
    from aurelia.shadow_tracker import close_shadow_trades

    db = _FakeShadowDbPool()
    cand_active = db.add_candidate(
        strategy_name="Active VA",
        archetype="volume_profile_va",
        timeframe="15m",
        status="promoted",
    )
    cand_retired = db.add_candidate(
        strategy_name="Retired Asian",
        archetype="asian_breakout",
        timeframe="15m",
        status="RETIRED",
    )
    cand_paused = db.add_candidate(
        strategy_name="Paused Three Candle",
        archetype="three_candle_breakout",
        timeframe="5m",
        status="promoted",
    )
    cand_paused["shadow_paused"] = True

    t_active_id = f"11112222-{str(uuid4())[9:]}"
    t_retired_id = f"f70ce283-{str(uuid4())[9:]}"
    t_paused_id = f"bf2e3354-{str(uuid4())[9:]}"
    now = datetime(2026, 6, 15, 10, 0, tzinfo=UTC)

    for tid, cid, arch, entry in (
        (t_active_id, cand_active["candidate_id"], "volume_profile_va", 3500.0),
        (t_retired_id, cand_retired["candidate_id"], "asian_breakout", 3505.0),
        (t_paused_id, cand_paused["candidate_id"], "three_candle_breakout", 3510.0),
    ):
        db.paper_trades.append(
            {
                "trade_id": tid,
                "candidate_id": cid,
                "archetype": arch,
                "direction": "LONG",
                "status": "OPEN",
                "entry_time_utc": now,
                "entry_price": entry,
                "stop_loss": entry - 5.0,
                "take_profit": entry + 10.0,
                "stop_pips": 50.0,
                "rr_target": 2.0,
                "exit_time_utc": None,
                "exit_price": None,
                "exit_reason": None,
                "pnl_pips": None,
                "pnl_usd": None,
                "bar_timestamp_utc": now,
            }
        )

    # 1. Explicit short prefixes target only the specified orphan trades
    res_pref = close_shadow_trades(
        db,
        trade_ids=["f70ce283", t_active_id[:8]],
        reason="manual_founder_close",
        now_utc=now + timedelta(hours=1),
    )
    assert res_pref["ok"] is True
    assert res_pref["closed_count"] == 1
    assert res_pref["closed_trade_ids"] == [t_retired_id]
    assert res_pref["skipped_active_trade_ids"] == [t_active_id]
    closed_ret = next(t for t in db.paper_trades if t["trade_id"] == t_retired_id)
    assert closed_ret["status"] == "CLOSED"
    assert closed_ret["exit_reason"] == "manual_founder_close"
    assert closed_ret["pnl_pips"] == 0.0
    assert closed_ret["pnl_usd"] == 0.0

    # Active trade remains OPEN, paused trade still OPEN
    assert next(t for t in db.paper_trades if t["trade_id"] == t_active_id)["status"] == "OPEN"
    assert next(t for t in db.paper_trades if t["trade_id"] == t_paused_id)["status"] == "OPEN"

    # 2. trade_ids=None via ShadowTracker method closes remaining orphan (paused) trade
    tracker = ShadowTracker(
        db_pool=db,
        settings=Settings(_env_file=None),
        bar_fetcher=lambda _tf, _now: [],
    )
    res_all = tracker.close_shadow_trades()
    assert res_all["ok"] is True
    assert res_all["closed_count"] == 1
    assert res_all["closed_trade_ids"] == [t_paused_id]
    closed_paused = next(t for t in db.paper_trades if t["trade_id"] == t_paused_id)
    assert closed_paused["status"] == "CLOSED"
    assert closed_paused["exit_reason"] == "manual_founder_close"
    assert closed_paused["pnl_pips"] == 0.0
    assert next(t for t in db.paper_trades if t["trade_id"] == t_active_id)["status"] == "OPEN"


def test_fetch_completed_bars_caches_5m_and_resamples_15m_locally() -> None:
    from aurelia.shadow_tracker import clear_5m_bar_cache, fetch_completed_bars

    clear_5m_bar_cache()
    td_calls: list[str] = []

    raw_5m_values = [
        {
            "datetime": "2026-06-15 10:10:00",
            "open": "2324.0",
            "high": "2326.0",
            "low": "2323.5",
            "close": "2325.5",
            "volume": "12",
        },
        {
            "datetime": "2026-06-15 10:05:00",
            "open": "2322.0",
            "high": "2324.5",
            "low": "2321.0",
            "close": "2324.0",
            "volume": "15",
        },
        {
            "datetime": "2026-06-15 10:00:00",
            "open": "2320.0",
            "high": "2323.0",
            "low": "2319.5",
            "close": "2322.0",
            "volume": "10",
        },
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        interval = str(request.url.params.get("interval") or "")
        td_calls.append(interval)
        return httpx.Response(200, json={"status": "ok", "values": raw_5m_values})

    settings = Settings(_env_file=None, twelvedata_api_key="test-td-key")
    now_same_window = datetime(2026, 6, 15, 10, 16, 10, tzinfo=UTC)
    now_second_tick_same_5m = datetime(2026, 6, 15, 10, 19, 45, tzinfo=UTC)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        bars_5m_first = fetch_completed_bars(
            "5m", settings=settings, now_utc=now_same_window, http_client=client
        )
        bars_5m_cached = fetch_completed_bars(
            "5m", settings=settings, now_utc=now_second_tick_same_5m, http_client=client
        )
        bars_15m_resampled = fetch_completed_bars(
            "15m", settings=settings, now_utc=now_second_tick_same_5m, http_client=client
        )

    assert td_calls == ["5min"]
    assert len(bars_5m_first) == 3
    assert len(bars_5m_cached) == 3
    assert len(bars_15m_resampled) == 1
    bar_15 = bars_15m_resampled[0]
    assert bar_15.ts == datetime(2026, 6, 15, 10, 0, tzinfo=UTC)
    assert bar_15.open == 2320.0
    assert bar_15.high == 2326.0
    assert bar_15.low == 2319.5
    assert bar_15.close == 2325.5
    assert bar_15.volume == 37.0
    clear_5m_bar_cache()
