"""Tests for core/indicators.py, scripts/fetch_xau_history.py, sma_18_2candle_breakout, and Luna."""

from __future__ import annotations

import lzma
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aurelia.ledger import InMemoryLedgerRepository
from aurelia.xau_backtester import (
    STRATEGY_ARCHETYPES,
    XAU_PIP_SIZE,
    load_xau_bars,
    simulate_xau_rr_strategy,
)
from bot.luna_fast_lane import build_luna_org_context, tool_propose_write_action
from core.indicators import (
    atr,
    bollinger_bands,
    ema,
    rsi,
    session_vwap,
    sma,
    swing_highs_lows,
)
from scripts.fetch_xau_history import (
    BI5_RECORD_STRUCT,
    decode_bi5_ticks,
    resample_5m_to_15m,
    ticks_to_5m_bars,
    verify_weekday_continuity,
)


def _make_ohlcv_df(n: int = 60, start_utc: datetime | None = None) -> pd.DataFrame:
    base = start_utc or datetime(2025, 1, 6, 0, 0, tzinfo=UTC)
    rows = []
    price = 2650.0
    for i in range(n):
        wave = np.sin(i * 0.35) * 2.5
        o = price
        c = 2650.0 + wave + i * 0.05
        h = max(o, c) + 0.8 + (i % 3) * 0.2
        lo = min(o, c) - 0.7 - (i % 2) * 0.2
        rows.append(
            {
                "ts": base + timedelta(minutes=5 * i),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(lo, 2),
                "close": round(c, 2),
                "volume": 100.0 + (i % 5) * 25.0,
            }
        )
        price = c
    return pd.DataFrame(rows)


class TestIndicators:
    def test_sma_and_ema_accuracy_and_zero_lookahead(self) -> None:
        df = _make_ohlcv_df(50)
        s_full = sma(df["close"], 10)
        e_full = ema(df["close"], 10)

        assert s_full.iloc[:9].isna().all()
        expected_sma_9 = df["close"].iloc[:10].mean()
        assert s_full.iloc[9] == pytest.approx(expected_sma_9, abs=1e-9)

        # Prefix property: zero lookahead
        k = 30
        pd.testing.assert_series_equal(sma(df["close"].iloc[:k], 10), s_full.iloc[:k])
        pd.testing.assert_series_equal(ema(df["close"].iloc[:k], 10), e_full.iloc[:k])

    def test_atr_and_rsi_accuracy_and_zero_lookahead(self) -> None:
        df = _make_ohlcv_df(50)
        a_full = atr(df, period=14)
        r_full = rsi(df["close"], period=14)

        assert a_full.iloc[:13].isna().all()
        assert (a_full.iloc[13:] > 0).all()
        assert r_full.iloc[:14].isna().all()
        assert ((r_full.iloc[14:] >= 0.0) & (r_full.iloc[14:] <= 100.0)).all()

        # Monotonic rising series -> RSI = 100
        up = pd.Series(np.linspace(100.0, 130.0, 30))
        assert rsi(up, period=14).iloc[-1] == pytest.approx(100.0, abs=1e-6)

        k = 32
        pd.testing.assert_series_equal(atr(df.iloc[:k], period=14), a_full.iloc[:k])
        pd.testing.assert_series_equal(rsi(df["close"].iloc[:k], period=14), r_full.iloc[:k])

    def test_session_vwap_resets_at_0000_utc(self) -> None:
        day1 = datetime(2025, 1, 6, 23, 50, tzinfo=UTC)
        df = pd.DataFrame(
            [
                {"ts": day1, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 10.0},
                {
                    "ts": day1 + timedelta(minutes=5),
                    "high": 104.0,
                    "low": 100.0,
                    "close": 102.0,
                    "volume": 10.0,
                },
                {
                    "ts": day1 + timedelta(minutes=10),  # 00:00 UTC next day
                    "high": 203.0,
                    "low": 197.0,
                    "close": 200.0,
                    "volume": 5.0,
                },
            ]
        )
        vwap = session_vwap(df)
        assert vwap.iloc[0] == pytest.approx(100.0, abs=1e-9)
        assert vwap.iloc[1] == pytest.approx(101.0, abs=1e-9)
        # Resets cleanly at 00:00 UTC
        assert vwap.iloc[2] == pytest.approx(200.0, abs=1e-9)

        # Prefix property
        pd.testing.assert_series_equal(session_vwap(df.iloc[:2]), vwap.iloc[:2])

    def test_bollinger_bands_and_zero_lookahead(self) -> None:
        df = _make_ohlcv_df(45)
        bb = bollinger_bands(df["close"], period=20, std_dev=2.0)
        assert list(bb.columns) == ["middle", "upper", "lower"]
        valid = bb.dropna()
        assert (valid["upper"] >= valid["middle"]).all()
        assert (valid["middle"] >= valid["lower"]).all()

        k = 28
        pd.testing.assert_frame_equal(
            bollinger_bands(df["close"].iloc[:k], period=20, std_dev=2.0),
            bb.iloc[:k],
        )

    def test_swing_highs_lows_confirmed_pivots_only_no_lookahead(self) -> None:
        # Construct explicit pivot high at bar 5 (value 120) and pivot low at bar 10 (value 80)
        highs = [100, 102, 104, 106, 108, 120, 107, 105, 103, 101, 90, 95, 97, 99, 101, 103]
        lows = [95, 97, 99, 101, 103, 110, 102, 100, 98, 96, 80, 91, 93, 95, 97, 99]
        df = pd.DataFrame({"high": highs, "low": lows})

        sw = swing_highs_lows(df, lookback=3)
        # Pivot high at index 5 is only confirmed at index 5 + 3 = 8
        assert sw["swing_high"].iloc[:8].isna().all()
        assert sw["swing_high"].iloc[8] == pytest.approx(120.0)
        # Pivot low at index 10 is only confirmed at index 10 + 3 = 13
        assert sw["swing_low"].iloc[:13].isna().all()
        assert sw["swing_low"].iloc[13] == pytest.approx(80.0)

        # Zero lookahead: truncating future bars cannot alter past confirmations
        for k in (7, 8, 12, 13):
            pd.testing.assert_frame_equal(swing_highs_lows(df.iloc[:k], lookback=3), sw.iloc[:k])


class TestDukascopyBackfillAndParquetLoader:
    def test_bi5_decode_resample_and_continuity(self) -> None:
        hour_ts = datetime(2025, 1, 6, 8, 0, tzinfo=UTC)  # Monday
        raw_records = b"".join(
            [
                BI5_RECORD_STRUCT.pack(0, 2650200, 2650000, 1.5, 1.5),
                BI5_RECORD_STRUCT.pack(300_000, 2651200, 2651000, 2.0, 2.0),
                BI5_RECORD_STRUCT.pack(600_000, 2652200, 2652000, 1.0, 1.0),
            ]
        )
        payload = lzma.compress(raw_records)
        ticks = decode_bi5_ticks(payload, hour_ts)
        assert len(ticks) == 3
        assert ticks["bid"].iloc[0] == pytest.approx(2650.0)
        assert ticks["ask"].iloc[0] == pytest.approx(2650.2)

        bars_5m = ticks_to_5m_bars(ticks)
        assert len(bars_5m) == 3
        bars_15m = resample_5m_to_15m(bars_5m)
        assert len(bars_15m) == 1
        assert bars_15m["open"].iloc[0] == pytest.approx(2650.1)
        assert bars_15m["close"].iloc[0] == pytest.approx(2652.1)

        cont = verify_weekday_continuity(bars_5m, freq_minutes=5)
        assert cont["is_continuous"] is True

        # Introduce a 3-hour weekday gap -> flagged
        gapped = pd.concat(
            [
                bars_5m.iloc[[0]],
                bars_5m.iloc[[0]].assign(ts=hour_ts + timedelta(hours=3)),
            ],
            ignore_index=True,
        )
        cont_bad = verify_weekday_continuity(gapped, freq_minutes=5)
        assert cont_bad["is_continuous"] is False
        assert len(cont_bad["weekday_gaps"]) == 1

    def test_load_xau_bars_reads_parquet_and_falls_back(self, tmp_path: Path) -> None:
        df = _make_ohlcv_df(30, start_utc=datetime(2024, 1, 1, 0, 0, tzinfo=UTC))
        df["spread"] = 15.0
        pq_path = tmp_path / "xauusd_5m.parquet"
        df.to_parquet(pq_path, index=False)

        loaded = load_xau_bars(timeframe="5m", lookback_months=24, parquet_path=pq_path)
        assert len(loaded) == 30
        assert loaded[0].spread == pytest.approx(15.0)

        # Missing cache falls back gracefully to seeded bars
        fallback = load_xau_bars(
            timeframe="5m",
            parquet_path=tmp_path / "missing.parquet",
            trading_days=2,
            seed=42,
        )
        assert len(fallback) == 2 * 288


class TestSma18BreakoutAndLuna:
    @staticmethod
    def _bar(ts: datetime, o: float, h: float, lo: float, c: float, spread: float = 10.0) -> dict:
        return {"ts": ts.isoformat(), "open": o, "high": h, "low": lo, "close": c, "spread": spread}

    def test_sma18_long_entry_swing_sl_and_sma_cross_exit(self) -> None:
        base = datetime(2025, 1, 6, 5, 0, tzinfo=UTC)
        bars: list[dict] = []
        # Build 25 warmup bars around 2650 with a single confirmed swing low at bar 10 (2640.0)
        for i in range(25):
            ts = base + timedelta(minutes=5 * i)
            lo = 2640.0 if i == 10 else round(2648.0 + 0.3 * ((i - 10) % 5 != 0) + 0.1 * (i % 3), 2)
            c = 2649.0
            bars.append(self._bar(ts, 2649.0, 2650.0, lo, c))

        # Bar 25 (07:05 UTC) & Bar 26 (07:10 UTC): 2 consecutive closes strictly above SMA18 (~2649)
        bars.append(self._bar(base + timedelta(minutes=5 * 25), 2649.5, 2652.0, 2649.0, 2651.5))
        bars.append(self._bar(base + timedelta(minutes=5 * 26), 2651.5, 2654.0, 2651.0, 2653.5))
        # Bar 27 (07:15 UTC): breaks Candle 2's high (2654.0) -> enters LONG at 2654.0
        bars.append(self._bar(base + timedelta(minutes=5 * 27), 2653.5, 2656.0, 2653.0, 2655.5))
        # Bar 28 (07:20 UTC): closes back below SMA18 -> exits via SMA18_CROSS
        bars.append(self._bar(base + timedelta(minutes=5 * 28), 2655.5, 2655.6, 2645.0, 2646.0))

        m = simulate_xau_rr_strategy(
            seed=42,
            archetype="sma_18_2candle_breakout",
            spread_points=10.0,
            slippage_points=2.0,
            params={"bars_5m": bars},
        )
        assert m.archetype == "sma_18_2candle_breakout"
        assert m.pip_size == pytest.approx(XAU_PIP_SIZE)
        assert m.executed_trades == 1
        trade = m.trade_log[0]
        assert trade["direction"] == "LONG"
        assert trade["entry_price"] == pytest.approx(2654.0)
        assert trade["stop_loss"] == pytest.approx(2640.0)
        assert trade["exit_reason"] == "SMA18_CROSS"

    def test_sma18_short_entry_and_2045_flat_cutoff(self) -> None:
        base = datetime(2025, 1, 6, 14, 0, tzinfo=UTC)
        bars: list[dict] = []
        # Warmup 24 bars around 2660 with a single confirmed swing high at bar 10 (2672.0)
        for i in range(24):
            ts = base + timedelta(minutes=5 * i)
            hi = 2672.0 if i == 10 else round(2662.0 - 0.3 * ((i - 10) % 5 != 0) - 0.1 * (i % 3), 2)
            bars.append(self._bar(ts, 2660.0, hi, 2659.0, 2660.0))

        # Bar 24 (16:00) & Bar 25 (16:05): 2 consecutive closes strictly below SMA18 (~2660)
        bars.append(self._bar(base + timedelta(minutes=5 * 24), 2659.5, 2660.0, 2657.0, 2657.5))
        bars.append(self._bar(base + timedelta(minutes=5 * 25), 2657.5, 2658.0, 2655.0, 2655.5))
        # Bar 26 (16:10): breaks Candle 2's low (2655.0) -> enters SHORT at 2655.0
        bars.append(self._bar(base + timedelta(minutes=5 * 26), 2655.5, 2656.0, 2653.0, 2654.0))
        # Bar 27 (20:45 UTC): mandatory flat cutoff
        bars.append(
            self._bar(
                datetime(2025, 1, 6, 20, 45, tzinfo=UTC),
                2654.0,
                2655.0,
                2652.0,
                2653.0,
            )
        )

        m = simulate_xau_rr_strategy(
            seed=42,
            archetype="sma_18_2candle_breakout",
            spread_points=10.0,
            slippage_points=2.0,
            params={"bars_5m": bars},
        )
        assert m.executed_trades == 1
        trade = m.trade_log[0]
        assert trade["direction"] == "SHORT"
        assert trade["entry_price"] == pytest.approx(2655.0)
        assert trade["stop_loss"] == pytest.approx(2672.0)
        assert trade["exit_reason"] == "FLAT_CUTOFF_2045"

    def test_luna_registry_and_propose_write_action_for_sma18(self) -> None:
        assert "sma_18_2candle_breakout" in STRATEGY_ARCHETYPES
        ledger = InMemoryLedgerRepository()
        org_state = build_luna_org_context(ledger=ledger)
        assert "sma_18_2candle_breakout" in org_state
        assert "24-month 5m window" in org_state

        res = tool_propose_write_action(
            chat_id="chat-sma18",
            action_type="queue_backtest",
            params={"archetype": "sma_18_2candle_breakout"},
        )
        assert res["valid"] is True
        assert res["proposal"]["archetype"] == "sma_18_2candle_breakout"
        assert res["proposal"]["session_window"] == "07:00-17:00 UTC"
        assert res["proposal"]["window"] == "24-month 5m"
        assert res["proposal"]["pip_value_usd"] == 0.10
        assert res["proposal"]["daily_flat_cutoff_utc"] == "20:45"
