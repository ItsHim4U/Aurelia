"""Unit tests for the deterministic real-bar NY Po3 + IFVG (STRAT_PO3_15M_IFVG_V1) strategy."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from aurelia.xau_backtester import (
    XAU_POINT_SIZE,
    _seat6_blind_qa,
    simulate_xau_rr_strategy,
)


def _bar(
    ts: datetime,
    open_: float,
    high: float,
    low: float,
    close: float,
    spread: float = 18.0,
) -> dict[str, Any]:
    return {
        "ts": ts.isoformat(),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "spread": spread,
    }


def _build_synthetic_long_po3_bars(
    *,
    accum_range_wide: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build synthetic 5m and 15m bars for a full LONG NY Po3 + IFVG lifecycle.

    July 2025 is EDT (UTC-4):
      09:00 NY = 13:00 UTC
      10:00 NY = 14:00 UTC
      12:00 NY = 16:00 UTC
    """
    bars_15m: list[dict[str, Any]] = []
    # 16 warmup 15m bars from 09:00 UTC to 12:45 UTC establishing ATR_15m(14) ~ 10.0
    # and placing an unmitigated 15m Bullish FVG at [3496.0, 3498.0] on bars 11, 12, 13.
    t0_15 = datetime(2025, 7, 2, 9, 0, tzinfo=UTC)
    for idx in range(16):
        ts = t0_15 + timedelta(minutes=15 * idx)
        if idx == 11:
            # c0: high = 3496.0
            bars_15m.append(_bar(ts, 3490.0, 3496.0, 3488.0, 3495.0))
        elif idx == 12:
            # c1: expansion candle
            bars_15m.append(_bar(ts, 3495.0, 3502.0, 3494.0, 3500.0))
        elif idx == 13:
            # c2: low = 3498.0 -> Bullish 15m FVG [3496.0, 3498.0]
            bars_15m.append(_bar(ts, 3500.0, 3505.0, 3498.0, 3501.0))
        else:
            bars_15m.append(_bar(ts, 3498.0, 3504.0, 3494.0, 3500.0))

    bars_5m: list[dict[str, Any]] = []
    # 09:00-10:00 NY = 13:00-13:55 UTC (12 bars)
    # 09:00 open = 3500.0, 10:00 close = 3502.0 -> LONG bias
    t_accum = datetime(2025, 7, 2, 13, 0, tzinfo=UTC)
    for idx in range(12):
        ts = t_accum + timedelta(minutes=5 * idx)
        if accum_range_wide:
            # Range = 9.0 > 0.60 * 10.0 = 6.0 -> rejected at 0.60, admitted at 2.5
            o = 3500.0 if idx == 0 else 3501.0
            c = 3502.0 if idx == 11 else 3501.0
            bars_5m.append(_bar(ts, o, 3508.5, 3499.5, c))
        else:
            # Range = 3502.5 - 3499.5 = 3.0 <= 0.60 * 10.0 -> valid
            o = 3500.0 if idx == 0 else 3500.5
            c = 3502.0 if idx == 11 else 3501.0
            bars_5m.append(_bar(ts, o, 3502.5, 3499.5, c))

    # 10:00-12:00 NY = 14:00-15:55 UTC:
    # Sweep below accum_low (3499.5) into 15m Bullish FVG [3496.0, 3498.0]
    # while forming a 5m Bearish FVG [3498.0, 3499.0]
    t_manip = datetime(2025, 7, 2, 14, 0, tzinfo=UTC)
    # b0: low=3499.0
    bars_5m.append(_bar(t_manip + timedelta(minutes=0), 3501.5, 3501.8, 3499.0, 3499.2))
    # b1: sweeps into 15m FVG
    bars_5m.append(_bar(t_manip + timedelta(minutes=5), 3499.2, 3499.3, 3497.5, 3497.8))
    # b2: high=3498.0 -> 5m Bear FVG [3498.0, 3499.0], sweep_extreme=3497.0
    bars_5m.append(_bar(t_manip + timedelta(minutes=10), 3497.8, 3498.0, 3497.0, 3497.6))
    # Bullish 5m IFVG close > 3499.0 -> LONG entry at 3499.5
    bars_5m.append(_bar(t_manip + timedelta(minutes=15), 3497.6, 3499.8, 3497.4, 3499.5))
    # Follow-through bar hitting 1.5R TP
    # (SL = 3497.0 - 0.05 = 3496.95 -> risk=2.55 -> TP = 3499.5 + 3.825 = 3503.325)
    bars_5m.append(_bar(t_manip + timedelta(minutes=20), 3499.5, 3504.0, 3499.0, 3503.8))
    # Second potential IFVG on same day -> must be ignored (max 1 trade/day)
    bars_5m.append(_bar(t_manip + timedelta(minutes=25), 3503.8, 3504.0, 3498.5, 3499.0))
    bars_5m.append(_bar(t_manip + timedelta(minutes=30), 3499.0, 3505.0, 3498.8, 3504.5))

    return bars_5m, bars_15m


class TestNyPo3Ifvg:
    def test_real_bar_dispatch_and_determinism(self) -> None:
        m1 = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            params={"lookback_months": 3},
        )
        m2 = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            params={"lookback_months": 3},
        )

        assert m1.archetype == "ny_po3_ifvg"
        assert m1.timeframe == "5m+15m"
        assert m1.session_window == "14:00-17:00 UTC"
        assert m1.rr_target == 1.5
        assert len(m1.audit_hash) == 64
        assert m1.audit_hash == m2.audit_hash
        assert m1.trade_log == m2.trade_log

        ss = m1.slippage_sensitivity
        for key in ("pf_1x", "pf_1_5x", "pf_2x", "exp_1x", "exp_1_5x", "exp_2x"):
            assert key in ss
        assert ss["pf_1x"] >= ss["pf_1_5x"] >= ss["pf_2x"]
        assert ss["exp_1x"] >= ss["exp_2x"]

    def test_full_synthetic_long_po3_ifvg_lifecycle(self) -> None:
        bars_5m, bars_15m = _build_synthetic_long_po3_bars(accum_range_wide=False)
        m = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            rr_target=1.5,
            spread_points=18.0,
            slippage_points=3.0,
            params={"bars_5m": bars_5m, "bars_15m": bars_15m},
        )

        assert m.timeframe == "5m+15m"
        assert m.executed_trades == 1
        assert m.wins == 1
        assert m.losses == 0
        assert len(m.audit_hash) == 64

        trade = m.trade_log[0]
        assert trade["direction"] == "LONG"
        assert trade["entry_price"] == pytest.approx(3499.5, abs=0.01)
        # SL = sweep_extreme (3497.0) - 5 points (0.05) = 3496.95
        assert trade["stop_loss"] == pytest.approx(3496.95, abs=0.01)
        assert trade["take_profit"] == pytest.approx(3503.33, abs=0.02)
        assert trade["exit_reason"] == "TP"
        assert trade["outcome"] == "WIN"

        qa = _seat6_blind_qa({"1.5": m}, {"passed": True})
        assert qa["schema_completeness"]["passed"] is True
        assert qa["spread_slippage_accounting"]["passed"] is True
        assert qa["expectancy_check"]["passed"] is True

    def test_rejects_wide_accumulation_range(self) -> None:
        bars_5m, bars_15m = _build_synthetic_long_po3_bars(accum_range_wide=True)
        m_rejected = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            params={"bars_5m": bars_5m, "bars_15m": bars_15m, "accum_atr_mult": 0.60},
        )
        assert m_rejected.executed_trades == 0

        m_admitted = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            params={"bars_5m": bars_5m, "bars_15m": bars_15m, "accum_atr_mult": 2.5},
        )
        assert m_admitted.executed_trades == 1

    def test_short_min_30_points_sl_and_2045_utc_flatten(self) -> None:
        bars_15m: list[dict[str, Any]] = []
        t0_15 = datetime(2025, 7, 3, 9, 0, tzinfo=UTC)
        for idx in range(16):
            ts = t0_15 + timedelta(minutes=15 * idx)
            if idx == 11:
                # c0: low = 3504.0
                bars_15m.append(_bar(ts, 3508.0, 3510.0, 3504.0, 3505.0))
            elif idx == 12:
                bars_15m.append(_bar(ts, 3505.0, 3506.0, 3498.0, 3499.0))
            elif idx == 13:
                # c2: high = 3502.0 -> Bearish 15m FVG [3502.0, 3504.0]
                bars_15m.append(_bar(ts, 3499.0, 3502.0, 3496.0, 3498.0))
            else:
                bars_15m.append(_bar(ts, 3500.0, 3504.0, 3494.0, 3500.0))

        bars_5m: list[dict[str, Any]] = []
        # 09:00-10:00 NY (13:00-13:55 UTC): 09:00 open = 3501.0, 10:00 close = 3499.0 -> SHORT bias
        t_accum = datetime(2025, 7, 3, 13, 0, tzinfo=UTC)
        for idx in range(12):
            ts = t_accum + timedelta(minutes=5 * idx)
            o = 3501.0 if idx == 0 else 3500.0
            c = 3499.0 if idx == 11 else 3500.0
            bars_5m.append(_bar(ts, o, 3501.5, 3498.5, c))

        # 10:00-12:00 NY (14:00-15:55 UTC):
        # Sweep above accum_high (3501.5) into 15m Bearish FVG [3502.0, 3504.0],
        # with sweep_extreme = 3502.10, forming 5m Bullish FVG [3501.7, 3502.0],
        # then bearish close at 3501.95 (FVG bottom=3502.0 -> dist=0.20 < 0.30 -> min 30 pts)
        t_manip = datetime(2025, 7, 3, 14, 0, tzinfo=UTC)
        # b0: high=3501.9
        bars_5m.append(_bar(t_manip + timedelta(minutes=0), 3499.5, 3501.9, 3499.2, 3501.8))
        # b1: sweeps 3501.5 & tags [3502.0, 3504.0]
        bars_5m.append(_bar(t_manip + timedelta(minutes=5), 3501.8, 3502.1, 3501.7, 3502.05))
        # b2: low=3502.0 -> 5m Bull FVG [3501.9, 3502.0]
        bars_5m.append(_bar(t_manip + timedelta(minutes=10), 3502.05, 3502.1, 3502.0, 3502.05))
        # Bearish IFVG close < 3501.9 -> SHORT entry at 3501.88
        # (raw_sl = 3502.1 + 0.05 = 3502.15 -> dist=0.27 < 0.30 -> clamped to 30 pts = 0.30)
        bars_5m.append(_bar(t_manip + timedelta(minutes=15), 3502.05, 3502.08, 3501.85, 3501.88))
        # Flat until 20:45 UTC flatten
        bars_5m.append(
            _bar(datetime(2025, 7, 3, 20, 45, tzinfo=UTC), 3501.88, 3501.95, 3501.70, 3501.80)
        )

        m = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            rr_target=1.5,
            params={"bars_5m": bars_5m, "bars_15m": bars_15m},
        )

        assert m.executed_trades == 1
        trade = m.trade_log[0]
        assert trade["direction"] == "SHORT"
        assert trade["sl_distance_points"] == pytest.approx(30.0, abs=0.01)
        assert trade["stop_loss"] == pytest.approx(3501.88 + 30.0 * XAU_POINT_SIZE, abs=0.01)
        assert trade["exit_reason"] == "FLAT_CUTOFF_2045"
