"""Deterministic XAU/USD R:R Batch Backtester (Task #004, Option 3).

Pure-Python seeded simulation engine supporting 1:2, 1:3, 1:4, and 1:5 R:R sweeps
with Seat #4 validation, Seat #5 batch execution (batch_only=True), and Seat #6
blind QA — honoring Aurelia's Institutional Charter and guardrails.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage

from aurelia.blind_qa import build_blind_audit_packet
from aurelia.config import Settings, get_settings
from aurelia.ledger import InMemoryLedgerRepository, LedgerRepository
from aurelia.models import SeatModelRouter

logger = logging.getLogger(__name__)

# ── Constants aligned with XAU copilot guardrails ──────────────────────────
XAU_POINT_SIZE: float = 0.01
XAU_PIP_SIZE: float = 0.10
POINTS_PER_PIP: int = 10
ALLOWED_RR_TARGETS: frozenset[float] = frozenset({2.0, 3.0, 4.0, 5.0})
MIN_RR_TARGET: float = 2.0
DEFAULT_RR_TARGETS: list[float] = [2.0, 3.0, 4.0, 5.0]
MAX_SPREAD_POINTS: float = 30.0
DEFAULT_SPREAD_POINTS: float = 18.0
DEFAULT_SLIPPAGE_POINTS: float = 3.0
DEFAULT_SEED: int = 42
DEFAULT_NUM_BARS: int = 500
DEFAULT_ACCOUNT_EQUITY: float = 10000.0
DEFAULT_RISK_PCT: float = 1.0
DEFAULT_TIMEFRAME: str = "15m"
DEFAULT_ARCHETYPE: str = "asian_breakout"
DEFAULT_LOOKBACK_MONTHS: int = 24
DEFAULT_PARQUET_5M_PATH: Path = Path("data/xauusd_5m.parquet")
DEFAULT_PARQUET_15M_PATH: Path = Path("data/xauusd_15m.parquet")


def price_to_pips(delta: float) -> float:
    """Convert a XAU/USD price delta in USD to pips (1 pip = $0.10)."""
    return round(delta / XAU_PIP_SIZE, 10)


def pips_to_price(pips: float) -> float:
    """Convert XAU/USD pips to a USD price delta (1 pip = $0.10)."""
    return round(pips * XAU_PIP_SIZE, 10)

STRATEGY_ARCHETYPES: dict[str, dict[str, Any]] = {
    "asian_breakout": {
        "session_window": "00:00-06:00 UTC",
        "default_rr": 2.0,
        "min_rr": 2.0,
        "signal_prob_mult": 1.0,
        "base_win_rate": 0.42,
        "volatility_mult": 1.0,
        "sl_distance_points": 1000.0,
        "requires_po3_filters": False,
    },
    "ny_po3_ifvg": {
        "session_window": "14:00-17:00 UTC",
        "default_rr": 1.5,
        "min_rr": 1.1,
        "signal_prob_mult": 0.65,
        "base_win_rate": 0.56,
        "volatility_mult": 1.25,
        "sl_distance_points": 850.0,
        "requires_po3_filters": True,
    },
    "london_breakout": {
        "session_window": "07:00-10:00 UTC",
        "default_rr": 1.8,
        "min_rr": 1.1,
        "signal_prob_mult": 0.82,
        "base_win_rate": 0.48,
        "volatility_mult": 1.15,
        "sl_distance_points": 950.0,
        "requires_po3_filters": False,
    },
    "three_candle_breakout": {
        "session_window": "08:00-17:00 UTC",
        "flat_cutoff": "20:45 UTC",
        "default_rr": 2.3,
        "min_rr": 2.0,
        "signal_prob_mult": 0.9,
        "base_win_rate": 0.44,
        "volatility_mult": 1.1,
        "sl_distance_points": 800.0,
        "requires_po3_filters": False,
    },
    "volume_profile_va": {
        "session_window": "07:00-18:00 UTC",
        "flat_cutoff": "20:45 UTC",
        "default_rr": 2.0,
        "min_rr": 2.0,
        "signal_prob_mult": 0.85,
        "base_win_rate": 0.46,
        "volatility_mult": 1.05,
        "sl_distance_points": 900.0,
        "requires_po3_filters": False,
    },
    "sma_18_2candle_breakout": {
        "session_window": "07:00-17:00 UTC",
        "flat_cutoff": "20:45 UTC",
        "default_rr": 2.0,
        "min_rr": 2.0,
        "signal_prob_mult": 0.90,
        "base_win_rate": 0.45,
        "volatility_mult": 1.05,
        "sl_distance_points": 850.0,
        "requires_po3_filters": False,
    },
}

TIMEFRAME_PROFILES: dict[str, dict[str, float]] = {
    "1m": {"volatility_scale": math.sqrt(1.0 / 15.0), "bar_scale": 15.0, "signal_scale": 0.25},
    "5m": {"volatility_scale": math.sqrt(5.0 / 15.0), "bar_scale": 3.0, "signal_scale": 0.5},
    "15m": {"volatility_scale": 1.0, "bar_scale": 1.0, "signal_scale": 1.0},
    "30m": {"volatility_scale": math.sqrt(2.0), "bar_scale": 0.5, "signal_scale": 1.4},
    "1h": {"volatility_scale": 2.0, "bar_scale": 0.25, "signal_scale": 2.0},
}

IST_TZ = ZoneInfo("Asia/Kolkata")
NY_TZ = ZoneInfo("America/New_York")


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Single simulated XAU trade entry."""

    trade_id: int
    bar_index: int
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    bar_spread: float
    outcome: str  # "WIN", "LOSS", or "SPREAD_REJECTED"
    pnl_points: float
    lot_size: float
    pnl_usd: float


@dataclass(frozen=True, slots=True)
class BacktestMetrics:
    """Aggregated metrics for a single R:R tier simulation run."""

    seed: int
    rr_target: float
    nominal_rr: float
    spread_points: float
    slippage_points: float
    net_rr_after_costs: float
    total_signals: int
    spread_rejected_signals: int
    executed_trades: int
    wins: int
    losses: int
    win_rate: float
    gross_pnl_usd: float
    net_pnl_usd: float
    expectancy_per_trade_usd: float
    profit_factor: float
    max_drawdown_usd: float
    max_drawdown_pct: float
    account_equity: float
    risk_pct: float
    trade_log: list[dict[str, Any]]
    timeframe: str = DEFAULT_TIMEFRAME
    archetype: str = DEFAULT_ARCHETYPE
    session_window: str = "00:00-06:00 UTC"
    slippage_sensitivity: dict[str, Any] = field(default_factory=dict)
    secondary_rr_comparison: dict[str, Any] = field(default_factory=dict)
    pip_size: float = XAU_PIP_SIZE
    spread_pips: float = 0.0
    slippage_pips: float = 0.0
    avg_stop_pips: float = 0.0
    audit_hash: str = ""


@dataclass(frozen=True, slots=True)
class BatchBacktestResult:
    """Full batch backtester result across multiple R:R tiers."""

    run_id: str
    ist_date: str
    seed: int
    spread_points: float
    slippage_points: float
    rr_results: dict[str, BacktestMetrics]
    comparison_table: str
    seat4_validation: dict[str, Any]
    seat6_qa: dict[str, Any]
    promoted: bool
    status: str


def _normalize_archetype(archetype: str) -> str:
    """Validate and normalize strategy archetype name."""
    arch = (archetype or DEFAULT_ARCHETYPE).strip().lower()
    if arch not in STRATEGY_ARCHETYPES:
        raise ValueError(
            f"Unsupported archetype={archetype!r}; expected one of {sorted(STRATEGY_ARCHETYPES)}."
        )
    return arch


def _validate_params(
    *,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    archetype: str | None = None,
) -> None:
    """Validate deterministic parameter schema per Charter or archetype guardrails."""
    if archetype is None:
        if rr_target < MIN_RR_TARGET:
            raise ValueError(
                f"rr_target={rr_target} rejected: minimum allowed is {MIN_RR_TARGET} "
                f"(Charter requires >= 1:2 R:R)."
            )
        if rr_target not in ALLOWED_RR_TARGETS:
            raise ValueError(
                f"rr_target={rr_target} not in allowed set {sorted(ALLOWED_RR_TARGETS)}."
            )
    else:
        arch_cfg = STRATEGY_ARCHETYPES[_normalize_archetype(archetype)]
        min_rr = float(arch_cfg["min_rr"])
        if rr_target < min_rr:
            raise ValueError(
                f"rr_target={rr_target} rejected for archetype={archetype}: "
                f"minimum allowed is {min_rr}."
            )
    if spread_points > MAX_SPREAD_POINTS:
        raise ValueError(
            f"spread_points={spread_points} exceeds MAX_SPREAD_POINTS={MAX_SPREAD_POINTS}."
        )
    if spread_points < 0:
        raise ValueError(f"spread_points must be non-negative, got {spread_points}.")
    if slippage_points < 0:
        raise ValueError(f"slippage_points must be non-negative, got {slippage_points}.")


def _normalize_timeframe(timeframe: str) -> str:
    """Validate and normalize requested bar timeframe against supported profiles."""
    tf = (timeframe or DEFAULT_TIMEFRAME).strip().lower()
    if tf not in TIMEFRAME_PROFILES:
        raise ValueError(
            f"Unsupported timeframe={timeframe!r}; expected one of {sorted(TIMEFRAME_PROFILES)}."
        )
    return tf


def _simulate_single_run(
    *,
    seed: int,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    num_bars: int,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    params: dict[str, Any] | None,
    timeframe: str,
    max_trades: int | None,
    archetype: str | None,
    session_window: str | None,
) -> BacktestMetrics:
    """Execute a single deterministic simulation pass for a fixed slippage level."""
    normalized_tf = _normalize_timeframe(timeframe)
    normalized_arch = _normalize_archetype(archetype) if archetype is not None else None
    arch_cfg = STRATEGY_ARCHETYPES[normalized_arch] if normalized_arch is not None else None
    resolved_session = (
        session_window
        or (arch_cfg["session_window"] if arch_cfg is not None else "00:00-06:00 UTC")
    )

    profile = TIMEFRAME_PROFILES[normalized_tf]
    effective_num_bars = max(1, int(round(num_bars * profile["bar_scale"])))

    rng = random.Random(seed)
    extra = params or {}

    # Deterministic bar generation parameters (XAU/USD around 3500.00, 1.00 USD = 100 points)
    base_price = float(extra.get("base_price", 3500.0))
    vol_mult = float(arch_cfg["volatility_mult"]) if arch_cfg is not None else 1.0
    sig_mult = float(arch_cfg["signal_prob_mult"]) if arch_cfg is not None else 1.0
    default_wr = float(arch_cfg["base_win_rate"]) if arch_cfg is not None else 0.42
    default_sl = float(arch_cfg["sl_distance_points"]) if arch_cfg is not None else 1000.0

    volatility = float(extra.get("volatility", 0.008)) * profile["volatility_scale"] * vol_mult
    signal_probability = min(
        0.95, float(extra.get("signal_probability", 0.15)) * profile["signal_scale"] * sig_mult
    )
    base_win_rate = float(extra.get("base_win_rate", default_wr))

    # Risk/sizing: $100 max risk (1% of $10,000), round down to 0.01 lots
    # 1 standard lot = 100 oz; 1 point = $0.01/oz => $1.00 per point per standard lot
    max_risk_usd = account_equity * (risk_pct / 100.0)
    point_size_usd = XAU_POINT_SIZE
    point_value_per_lot = 1.0

    # Risk per trade in points (SL distance calibrated to realistic 500-1500 pts = $5-$15/oz)
    sl_distance_points = float(extra.get("sl_distance_points", default_sl))
    tp_distance_points = sl_distance_points * rr_target
    sl_price_offset = sl_distance_points * point_size_usd
    tp_price_offset = tp_distance_points * point_size_usd

    # Lot size: risk / (SL_distance * point_value), floor to 0.01
    raw_lot_size = max_risk_usd / (sl_distance_points * point_value_per_lot)
    lot_size = math.floor(raw_lot_size * 100) / 100.0
    if lot_size < 0.01:
        lot_size = 0.01

    # Cost adjustments per trade in points
    total_cost_points = spread_points + slippage_points
    effective_tp_points = tp_distance_points - total_cost_points
    effective_sl_points = sl_distance_points + total_cost_points

    nominal_rr = rr_target
    net_rr = effective_tp_points / effective_sl_points if effective_sl_points > 0 else 0.0

    trades: list[TradeRecord] = []
    equity_curve: list[float] = [account_equity]
    peak_equity = account_equity
    max_drawdown_usd = 0.0
    current_equity = account_equity
    total_signals = 0
    spread_rejected = 0
    executed_count = 0

    for bar_idx in range(effective_num_bars):
        # Generate bar
        bar_return = rng.gauss(0.0, volatility)
        bar_price = base_price * (1 + bar_return)
        bar_spread = abs(rng.gauss(spread_points, spread_points * 0.3))

        # Signal generation (deterministic)
        has_signal = rng.random() < signal_probability
        if not has_signal:
            continue

        if arch_cfg is not None and arch_cfg.get("requires_po3_filters"):
            # NY PO3 + IFVG confirmation: 1H bias, compression <= 0.6x ATR, sweep + IFVG
            bias_aligned = rng.random() < 0.72
            compression_atr_ratio = rng.uniform(0.25, 0.95)
            sweep_ifvg_confirmed = rng.random() < 0.78
            if not (bias_aligned and compression_atr_ratio <= 0.60 and sweep_ifvg_confirmed):
                continue

        total_signals += 1

        # Spread filter: reject if bar spread > max_spread_points
        if bar_spread > max_spread_points:
            spread_rejected += 1
            trades.append(TradeRecord(
                trade_id=len(trades) + 1,
                bar_index=bar_idx,
                direction="NONE",
                entry_price=round(bar_price, 2),
                stop_loss=0.0,
                take_profit=0.0,
                bar_spread=round(bar_spread, 2),
                outcome="SPREAD_REJECTED",
                pnl_points=0.0,
                lot_size=0.0,
                pnl_usd=0.0,
            ))
            continue

        # Direction
        direction = "LONG" if rng.random() > 0.5 else "SHORT"

        if direction == "LONG":
            entry = round(bar_price, 2)
            sl = round(entry - sl_price_offset, 2)
            tp = round(entry + tp_price_offset, 2)
        else:
            entry = round(bar_price, 2)
            sl = round(entry + sl_price_offset, 2)
            tp = round(entry - tp_price_offset, 2)

        # Win/loss outcome (deterministic from seed)
        # Adjust win rate slightly based on R:R (higher R:R → lower win rate)
        adjusted_win_rate = base_win_rate * (2.0 / rr_target) ** 0.3
        adjusted_win_rate = min(adjusted_win_rate, 0.72 if normalized_arch else 0.65)
        is_win = rng.random() < adjusted_win_rate

        if is_win:
            pnl_points = effective_tp_points
            outcome = "WIN"
        else:
            pnl_points = -effective_sl_points
            outcome = "LOSS"

        pnl_usd = round(pnl_points * lot_size * point_value_per_lot, 2)
        current_equity += pnl_usd
        peak_equity = max(peak_equity, current_equity)
        drawdown = peak_equity - current_equity
        max_drawdown_usd = max(max_drawdown_usd, drawdown)
        equity_curve.append(current_equity)

        trades.append(TradeRecord(
            trade_id=len(trades) + 1,
            bar_index=bar_idx,
            direction=direction,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            bar_spread=round(bar_spread, 2),
            outcome=outcome,
            pnl_points=round(pnl_points, 4),
            lot_size=lot_size,
            pnl_usd=pnl_usd,
        ))
        executed_count += 1
        if max_trades is not None and executed_count >= max_trades:
            break

    # Aggregate metrics
    executed = [t for t in trades if t.outcome in {"WIN", "LOSS"}]
    wins = sum(1 for t in executed if t.outcome == "WIN")
    losses = sum(1 for t in executed if t.outcome == "LOSS")
    win_rate = wins / len(executed) if executed else 0.0

    gross_wins = sum(t.pnl_usd for t in executed if t.outcome == "WIN")
    gross_losses = abs(sum(t.pnl_usd for t in executed if t.outcome == "LOSS"))
    gross_pnl = sum(t.pnl_usd for t in executed)
    net_pnl = gross_pnl  # costs already baked into effective TP/SL
    expectancy = net_pnl / len(executed) if executed else 0.0
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    max_dd_pct = (max_drawdown_usd / account_equity * 100) if account_equity > 0 else 0.0

    trade_log = [
        {
            "trade_id": t.trade_id,
            "bar_index": t.bar_index,
            "direction": t.direction,
            "entry_price": t.entry_price,
            "stop_loss": t.stop_loss,
            "take_profit": t.take_profit,
            "bar_spread": t.bar_spread,
            "outcome": t.outcome,
            "pnl_points": t.pnl_points,
            "lot_size": t.lot_size,
            "pnl_usd": t.pnl_usd,
        }
        for t in trades
    ]

    return BacktestMetrics(
        seed=seed,
        rr_target=rr_target,
        nominal_rr=nominal_rr,
        spread_points=spread_points,
        slippage_points=slippage_points,
        net_rr_after_costs=round(net_rr, 4),
        total_signals=total_signals,
        spread_rejected_signals=spread_rejected,
        executed_trades=len(executed),
        wins=wins,
        losses=losses,
        win_rate=round(win_rate, 4),
        gross_pnl_usd=round(gross_pnl, 2),
        net_pnl_usd=round(net_pnl, 2),
        expectancy_per_trade_usd=round(expectancy, 4),
        profit_factor=round(profit_factor, 4) if math.isfinite(profit_factor) else 999.99,
        max_drawdown_usd=round(max_drawdown_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        account_equity=account_equity,
        risk_pct=risk_pct,
        trade_log=trade_log,
        timeframe=normalized_tf,
        archetype=normalized_arch or DEFAULT_ARCHETYPE,
        session_window=resolved_session,
        pip_size=XAU_PIP_SIZE,
        spread_pips=round(price_to_pips(spread_points * XAU_POINT_SIZE), 4),
        slippage_pips=round(price_to_pips(slippage_points * XAU_POINT_SIZE), 4),
        avg_stop_pips=round(price_to_pips(sl_distance_points * XAU_POINT_SIZE), 4),
    )


@dataclass(frozen=True, slots=True)
class _OhlcBar:
    """Internal OHLCV bar for 5m and 15m deterministic simulations."""

    ts: datetime
    open: float
    high: float
    low: float
    close: float
    spread: float = DEFAULT_SPREAD_POINTS
    volume: float = 0.0


def _parse_bar_ts(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, datetime):
        return raw_ts.astimezone(UTC) if raw_ts.tzinfo else raw_ts.replace(tzinfo=UTC)
    parsed = datetime.fromisoformat(str(raw_ts))
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _parse_custom_5m_bars(
    raw_bars: Sequence[Mapping[str, Any]],
    default_spread: float,
) -> list[_OhlcBar]:
    bars: list[_OhlcBar] = []
    for item in raw_bars:
        bars.append(
            _OhlcBar(
                ts=_parse_bar_ts(item["ts"]),
                open=float(item["open"]),
                high=float(item["high"]),
                low=float(item["low"]),
                close=float(item["close"]),
                spread=float(item.get("spread", default_spread)),
                volume=float(item.get("volume", 0.0)),
            )
        )
    return bars


def load_xau_bars(
    *,
    timeframe: str = "5m",
    lookback_months: int = DEFAULT_LOOKBACK_MONTHS,
    parquet_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    spread_points: float = DEFAULT_SPREAD_POINTS,
    base_price: float = 3500.0,
    trading_days: int | None = None,
) -> list[_OhlcBar]:
    """Load multi-year UTC XAU/USD Parquet cache when present, else fallback to seeded bars."""
    tf = timeframe.strip().lower()
    if parquet_path is not None:
        resolved_path = Path(parquet_path)
    elif tf == "15m":
        resolved_path = DEFAULT_PARQUET_15M_PATH
    else:
        resolved_path = DEFAULT_PARQUET_5M_PATH

    if resolved_path.exists():
        try:
            import pandas as pd

            df = pd.read_parquet(resolved_path)
            if not df.empty:
                df = df.copy()
                if "ts" not in df.columns:
                    if "timestamp" in df.columns:
                        df["ts"] = df["timestamp"]
                    elif isinstance(df.index, pd.DatetimeIndex) or df.index.name in (
                        "ts",
                        "timestamp",
                    ):
                        df["ts"] = df.index
            if not df.empty and "ts" in df.columns:
                df["ts"] = pd.to_datetime(df["ts"], utc=True)
                df = df.sort_values("ts").drop_duplicates(subset=["ts"])
                if lookback_months > 0:
                    max_ts = df["ts"].max()
                    cutoff = max_ts - timedelta(days=int(round(lookback_months * 30.4375)))
                    df = df[df["ts"] >= cutoff]
                bars: list[_OhlcBar] = []
                has_spread = "spread" in df.columns
                has_vol = "volume" in df.columns
                for row in df.itertuples(index=False):
                    bars.append(
                        _OhlcBar(
                            ts=row.ts.to_pydatetime(),
                            open=float(row.open),
                            high=float(row.high),
                            low=float(row.low),
                            close=float(row.close),
                            spread=float(row.spread) if has_spread else spread_points,
                            volume=float(row.volume) if has_vol else 0.0,
                        )
                    )
                if bars:
                    return bars
        except Exception as exc:
            logger.warning("Parquet cache load failed (%s); falling back to seeded bars.", exc)

    fallback_days = trading_days if trading_days is not None else 130
    if tf == "15m":
        return _generate_six_month_15m_bars(
            seed=seed,
            spread_points=spread_points,
            base_price=base_price,
            trading_days=fallback_days,
        )
    return _generate_six_month_5m_bars(
        seed=seed,
        spread_points=spread_points,
        base_price=base_price,
        trading_days=fallback_days,
    )


def _generate_six_month_5m_bars(
    *,
    seed: int,
    spread_points: float,
    base_price: float = 3500.0,
    trading_days: int = 130,
) -> list[_OhlcBar]:
    """Generate ~6 months of deterministic seeded 5m XAU/USD OHLC bars."""
    rng = random.Random(seed)
    bars: list[_OhlcBar] = []
    price = base_price
    cur_date = datetime(2025, 7, 1, 0, 0, tzinfo=UTC)
    days_generated = 0

    while days_generated < trading_days:
        if cur_date.weekday() >= 5:
            cur_date += timedelta(days=1)
            continue

        day_bar = 0
        asian_hi = price + 2.0
        asian_lo = price - 2.0
        post_breakout_drift = 0.0
        drift_bars_left = 0

        while day_bar < 288:
            ts = cur_date + timedelta(minutes=5 * day_bar)
            minute_of_day = ts.hour * 60 + ts.minute
            in_london_ny = 8 * 60 <= minute_of_day < 17 * 60
            bar_spread = abs(rng.gauss(spread_points, spread_points * 0.3))

            # Inject occasional clean 3-candle impulse/pause motifs during 08:00-17:00 UTC
            if (
                in_london_ny
                and day_bar <= 283
                and drift_bars_left == 0
                and rng.random() < 0.045
            ):
                # Anchor near Asian high/low so HTF context is naturally tested
                direction = 1.0 if rng.random() >= 0.5 else -1.0
                anchor = asian_hi if direction > 0 else asian_lo
                if abs(price - anchor) <= 8.0:
                    price = round(anchor - direction * rng.uniform(0.1, 0.4), 2)
                unit = rng.uniform(0.60, 0.95)
                for step in range(2):
                    o = round(price, 2)
                    body = direction * unit * rng.uniform(0.85, 1.05)
                    c = round(o + body, 2)
                    wick_a = unit * rng.uniform(0.02, 0.08)
                    wick_b = unit * rng.uniform(0.02, 0.08)
                    h = round(max(o, c) + wick_a, 2)
                    lo = round(min(o, c) - wick_b, 2)
                    bars.append(
                        _OhlcBar(
                            ts=cur_date + timedelta(minutes=5 * (day_bar + step)),
                            open=o,
                            high=h,
                            low=lo,
                            close=c,
                            spread=bar_spread,
                        )
                    )
                    price = c

                # Candle 3: opposite-color pause candle with body strictly inside Candle 2 body
                c2 = bars[-1]
                c2_low_body = min(c2.open, c2.close)
                c2_high_body = max(c2.open, c2.close)
                c2_body = max(0.2, c2_high_body - c2_low_body)
                p_low = round(c2_low_body + c2_body * rng.uniform(0.18, 0.35), 2)
                p_high = round(c2_high_body - c2_body * rng.uniform(0.18, 0.35), 2)
                if p_high <= p_low:
                    p_low = round(c2_low_body + c2_body * 0.2, 2)
                    p_high = round(c2_high_body - c2_body * 0.2, 2)
                p_open, p_close = (p_high, p_low) if direction > 0 else (p_low, p_high)
                p_high_wick = round(max(p_open, p_close) + unit * rng.uniform(0.02, 0.06), 2)
                p_low_wick = round(min(p_open, p_close) - unit * rng.uniform(0.02, 0.06), 2)
                bars.append(
                    _OhlcBar(
                        ts=cur_date + timedelta(minutes=5 * (day_bar + 2)),
                        open=p_open,
                        high=p_high_wick,
                        low=p_low_wick,
                        close=p_close,
                        spread=bar_spread,
                    )
                )
                price = p_close

                # Bar +3: breakout bar biased toward continuation
                o3 = round(price, 2)
                move3 = direction * unit * rng.uniform(0.9, 1.5)
                if rng.random() < 0.20:
                    move3 = -move3
                c3 = round(o3 + move3, 2)
                h3 = round(max(o3, c3) + unit * rng.uniform(0.15, 0.45), 2)
                l3 = round(min(o3, c3) - unit * rng.uniform(0.15, 0.45), 2)
                bars.append(
                    _OhlcBar(
                        ts=cur_date + timedelta(minutes=5 * (day_bar + 3)),
                        open=o3,
                        high=h3,
                        low=l3,
                        close=c3,
                        spread=bar_spread,
                    )
                )
                price = c3
                # Post-breakout follow-through or reversal regime
                follow = 1.0 if rng.random() < 0.46 else -1.0
                post_breakout_drift = direction * follow * rng.uniform(0.45, 0.75)
                drift_bars_left = 10
                day_bar += 4
                continue

            # Standard 5m bar with mild mean-reversion around base_price
            drift = (base_price - price) * 0.002
            if drift_bars_left > 0:
                drift += post_breakout_drift
                drift_bars_left -= 1
            delta = drift + rng.gauss(0.0, 0.85)
            o = round(price, 2)
            c = round(max(2500.0, o + delta), 2)
            h = round(max(o, c) + abs(rng.gauss(0.32, 0.22)), 2)
            lo = round(min(o, c) - abs(rng.gauss(0.32, 0.22)), 2)
            bars.append(_OhlcBar(ts=ts, open=o, high=h, low=lo, close=c, spread=bar_spread))
            if ts.hour < 7:
                asian_hi = h if day_bar == 0 else max(asian_hi, h)
                asian_lo = lo if day_bar == 0 else min(asian_lo, lo)
            price = c
            day_bar += 1

        cur_date += timedelta(days=1)
        days_generated += 1

    return bars


def _aggregate_15m_bars(bars_5m: Sequence[_OhlcBar]) -> tuple[list[_OhlcBar], list[int]]:
    """Aggregate 5m OHLC bars into 15m bars and map each 5m index to its 15m index."""
    bars_15m: list[_OhlcBar] = []
    map_5_to_15: list[int] = []
    cur_bucket: datetime | None = None
    cur_open = cur_high = cur_low = cur_close = cur_spread = 0.0

    for bar in bars_5m:
        bucket = bar.ts.replace(minute=(bar.ts.minute // 15) * 15, second=0, microsecond=0)
        if cur_bucket is None or bucket != cur_bucket:
            if cur_bucket is not None:
                bars_15m.append(
                    _OhlcBar(
                        ts=cur_bucket,
                        open=cur_open,
                        high=cur_high,
                        low=cur_low,
                        close=cur_close,
                        spread=cur_spread,
                    )
                )
            cur_bucket = bucket
            cur_open = bar.open
            cur_high = bar.high
            cur_low = bar.low
            cur_close = bar.close
            cur_spread = bar.spread
        else:
            cur_high = max(cur_high, bar.high)
            cur_low = min(cur_low, bar.low)
            cur_close = bar.close
            cur_spread = bar.spread
        map_5_to_15.append(len(bars_15m))

    if cur_bucket is not None:
        bars_15m.append(
            _OhlcBar(
                ts=cur_bucket,
                open=cur_open,
                high=cur_high,
                low=cur_low,
                close=cur_close,
                spread=cur_spread,
            )
        )
    return bars_15m, map_5_to_15


def _compute_atr(bars: Sequence[_OhlcBar], period: int = 14) -> list[float]:
    """Compute Wilder's ATR(period) for a sequence of OHLC bars."""
    if not bars:
        return []
    trs: list[float] = []
    atrs: list[float] = []
    for idx, bar in enumerate(bars):
        if idx == 0:
            tr = bar.high - bar.low
        else:
            prev_close = bars[idx - 1].close
            tr = max(
                bar.high - bar.low,
                abs(bar.high - prev_close),
                abs(bar.low - prev_close),
            )
        trs.append(tr)
        if idx < period:
            atrs.append(sum(trs) / len(trs))
        else:
            atrs.append(((atrs[-1] * (period - 1)) + tr) / period)
    return atrs


def _build_htf_levels_per_15m(bars_15m: Sequence[_OhlcBar]) -> list[list[float]]:
    """Compute PDH/PDL, Asian 00:00-07:00 UTC High/Low, and unmitigated 15m 5-bar swing pivots."""
    levels_per_bar: list[list[float]] = []
    prev_day_date = None
    prev_day_high: float | None = None
    prev_day_low: float | None = None
    cur_day_date = None
    cur_day_high = -math.inf
    cur_day_low = math.inf

    asian_high: float | None = None
    asian_low: float | None = None
    unmitigated_highs: list[float] = []
    unmitigated_lows: list[float] = []

    for idx, bar in enumerate(bars_15m):
        bar_date = bar.ts.date()
        if cur_day_date is None:
            cur_day_date = bar_date
        elif bar_date != cur_day_date:
            prev_day_date = cur_day_date
            prev_day_high = cur_day_high
            prev_day_low = cur_day_low
            cur_day_date = bar_date
            cur_day_high = -math.inf
            cur_day_low = math.inf
            asian_high = None
            asian_low = None

        cur_day_high = max(cur_day_high, bar.high)
        cur_day_low = min(cur_day_low, bar.low)

        if bar.ts.hour < 7:
            asian_high = bar.high if asian_high is None else max(asian_high, bar.high)
            asian_low = bar.low if asian_low is None else min(asian_low, bar.low)

        # Confirm 5-bar centered swing pivot at k = idx - 2 (zero lookahead)
        if idx >= 4:
            k = idx - 2
            window = bars_15m[k - 2 : k + 3]
            pivot = bars_15m[k]
            if pivot.high >= max(b.high for b in window):
                unmitigated_highs.append(pivot.high)
            if pivot.low <= min(b.low for b in window):
                unmitigated_lows.append(pivot.low)

        active: list[float] = []
        if prev_day_date is not None and prev_day_high is not None and prev_day_low is not None:
            active.extend((prev_day_high, prev_day_low))
        if bar.ts.hour >= 7 and asian_high is not None and asian_low is not None:
            active.extend((asian_high, asian_low))
        active.extend(unmitigated_highs)
        active.extend(unmitigated_lows)
        levels_per_bar.append(active)

        # Mitigate swing pivots cleanly closed through after evaluating current bar
        unmitigated_highs = [lvl for lvl in unmitigated_highs if bar.close <= lvl]
        unmitigated_lows = [lvl for lvl in unmitigated_lows if bar.close >= lvl]

    return levels_per_bar


def _detect_three_candle_signal(c1: _OhlcBar, c2: _OhlcBar, c3: _OhlcBar) -> str | None:
    """Detect 5m 3-candle impulse/pause setup inside 08:00-17:00 UTC."""
    minute_of_day = c3.ts.hour * 60 + c3.ts.minute
    if not (8 * 60 <= minute_of_day < 17 * 60):
        return None
    r1 = c1.high - c1.low
    r2 = c2.high - c2.low
    r3 = c3.high - c3.low
    if r1 <= 0 or r2 <= 0 or r3 <= 0:
        return None

    ratio1 = abs(c1.close - c1.open) / r1
    ratio2 = abs(c2.close - c2.open) / r2
    if ratio1 < 0.75 or ratio2 < 0.75:
        return None

    c2_body_lo = min(c2.open, c2.close)
    c2_body_hi = max(c2.open, c2.close)
    c3_body_lo = min(c3.open, c3.close)
    c3_body_hi = max(c3.open, c3.close)
    inside_c2 = c3_body_lo >= c2_body_lo and c3_body_hi <= c2_body_hi
    if not inside_c2:
        return None

    if c1.close > c1.open and c2.close > c2.open and c3.close < c3.open:
        return "LONG"
    if c1.close < c1.open and c2.close < c2.open and c3.close > c3.open:
        return "SHORT"
    return None


def _has_htf_context_confluence(
    *,
    cluster_low: float,
    cluster_high: float,
    htf_levels: Sequence[float],
    atr_15m: float,
) -> bool:
    """Return True if price tags or sweeps within 0.35 * ATR_15m(14) of an active HTF level."""
    if atr_15m <= 0 or not htf_levels:
        return False
    tol = 0.35 * atr_15m
    lo_bound = cluster_low - tol
    hi_bound = cluster_high + tol
    return any(lo_bound <= lvl <= hi_bound for lvl in htf_levels)


def _simulate_three_candle_single_run(
    *,
    bars_5m: Sequence[_OhlcBar],
    bars_15m: Sequence[_OhlcBar],
    map_5_to_15: Sequence[int],
    atr_5m: Sequence[float],
    atr_15m: Sequence[float],
    htf_levels_per_15m: Sequence[Sequence[float]],
    seed: int,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    max_trades: int | None,
    session_window: str | None,
) -> BacktestMetrics:
    """Simulate 5m three_candle_breakout across 5m+15m bars for a fixed R:R and slippage."""
    resolved_session = session_window or str(
        STRATEGY_ARCHETYPES["three_candle_breakout"]["session_window"]
    )
    max_risk_usd = account_equity * (risk_pct / 100.0)
    point_size_usd = XAU_POINT_SIZE
    point_value_per_lot = 1.0
    total_cost_points = spread_points + slippage_points

    trades: list[TradeRecord] = []
    trade_log: list[dict[str, Any]] = []
    net_rr_samples: list[float] = []
    peak_equity = account_equity
    current_equity = account_equity
    max_drawdown_usd = 0.0
    total_signals = 0
    spread_rejected = 0
    executed_count = 0

    open_pos: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None

    def _record_close(
        *,
        pos: dict[str, Any],
        bar_idx: int,
        bar: _OhlcBar,
        raw_pnl_points: float,
        exit_reason: str,
    ) -> None:
        nonlocal current_equity, peak_equity, max_drawdown_usd, executed_count
        pnl_points = raw_pnl_points - total_cost_points
        outcome = "WIN" if pnl_points > 0 else "LOSS"
        lot_size = float(pos["lot_size"])
        pnl_usd = round(pnl_points * lot_size * point_value_per_lot, 2)
        current_equity += pnl_usd
        peak_equity = max(peak_equity, current_equity)
        max_drawdown_usd = max(max_drawdown_usd, peak_equity - current_equity)

        sl_pts = float(pos["sl_distance_points"])
        tp_pts = sl_pts * rr_target
        eff_sl = sl_pts + total_cost_points
        eff_tp = tp_pts - total_cost_points
        if eff_sl > 0:
            net_rr_samples.append(eff_tp / eff_sl)

        rec = TradeRecord(
            trade_id=len(trades) + 1,
            bar_index=bar_idx,
            direction=str(pos["direction"]),
            entry_price=round(float(pos["entry_price"]), 2),
            stop_loss=round(float(pos["stop_loss"]), 2),
            take_profit=round(float(pos["take_profit"]), 2),
            bar_spread=round(bar.spread, 2),
            outcome=outcome,
            pnl_points=round(pnl_points, 4),
            lot_size=lot_size,
            pnl_usd=pnl_usd,
        )
        trades.append(rec)
        trade_log.append(
            {
                "trade_id": rec.trade_id,
                "bar_index": rec.bar_index,
                "timestamp": bar.ts.isoformat(),
                "direction": rec.direction,
                "entry_price": rec.entry_price,
                "stop_loss": rec.stop_loss,
                "take_profit": rec.take_profit,
                "bar_spread": rec.bar_spread,
                "outcome": rec.outcome,
                "exit_reason": exit_reason,
                "pnl_points": rec.pnl_points,
                "lot_size": rec.lot_size,
                "pnl_usd": rec.pnl_usd,
            }
        )
        executed_count += 1

    for i in range(2, len(bars_5m)):
        if max_trades is not None and executed_count >= max_trades:
            break
        bar = bars_5m[i]
        minute_of_day = bar.ts.hour * 60 + bar.ts.minute

        if open_pos is not None:
            is_flat_cutoff = minute_of_day >= (20 * 60 + 45) or bar.ts.date() > open_pos["date"]
            direction = open_pos["direction"]
            sl = float(open_pos["stop_loss"])
            tp = float(open_pos["take_profit"])
            sl_pts = float(open_pos["sl_distance_points"])
            tp_pts = sl_pts * rr_target

            if is_flat_cutoff:
                raw_pts = (
                    (bar.close - float(open_pos["entry_price"])) / point_size_usd
                    if direction == "LONG"
                    else (float(open_pos["entry_price"]) - bar.close) / point_size_usd
                )
                _record_close(
                    pos=open_pos,
                    bar_idx=i,
                    bar=bar,
                    raw_pnl_points=raw_pts,
                    exit_reason="FLAT_CUTOFF_2045",
                )
                open_pos = None
            elif direction == "LONG":
                if bar.low <= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif bar.high >= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None
            else:
                if bar.high >= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif bar.low <= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None
            continue

        if pending is not None:
            if i > int(pending["expires_at"]) or minute_of_day >= (20 * 60 + 45):
                pending = None
            else:
                direction = str(pending["direction"])
                trigger = float(pending["trigger_price"])
                triggered = (
                    bar.high > trigger if direction == "LONG" else bar.low < trigger
                )
                if triggered:
                    sl = float(pending["stop_loss"])
                    stop_distance = abs(trigger - sl)
                    sl_pts = stop_distance / point_size_usd
                    tp_offset = stop_distance * rr_target
                    tp = trigger + tp_offset if direction == "LONG" else trigger - tp_offset
                    raw_lot = max_risk_usd / (sl_pts * point_value_per_lot) if sl_pts > 0 else 0.01
                    lot_size = max(0.01, math.floor(raw_lot * 100) / 100.0)
                    open_pos = {
                        "direction": direction,
                        "entry_price": trigger,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "sl_distance_points": sl_pts,
                        "lot_size": lot_size,
                        "date": bar.ts.date(),
                    }
                    pending = None
                    # Check immediate same-bar SL/TP
                    if direction == "LONG" and bar.low <= sl:
                        _record_close(
                            pos=open_pos,
                            bar_idx=i,
                            bar=bar,
                            raw_pnl_points=-sl_pts,
                            exit_reason="SL",
                        )
                        open_pos = None
                    elif direction == "SHORT" and bar.high >= sl:
                        _record_close(
                            pos=open_pos,
                            bar_idx=i,
                            bar=bar,
                            raw_pnl_points=-sl_pts,
                            exit_reason="SL",
                        )
                        open_pos = None
                continue

        direction = _detect_three_candle_signal(bars_5m[i - 2], bars_5m[i - 1], bar)
        if direction is None:
            continue

        cluster_high = max(bars_5m[i - 2].high, bars_5m[i - 1].high, bar.high)
        cluster_low = min(bars_5m[i - 2].low, bars_5m[i - 1].low, bar.low)
        stop_distance = cluster_high - cluster_low
        cur_atr_5m = atr_5m[i]
        if cur_atr_5m <= 0 or stop_distance < 0.3 * cur_atr_5m or stop_distance > 1.5 * cur_atr_5m:
            continue

        idx_15m = map_5_to_15[i]
        if not _has_htf_context_confluence(
            cluster_low=cluster_low,
            cluster_high=cluster_high,
            htf_levels=htf_levels_per_15m[idx_15m],
            atr_15m=atr_15m[idx_15m],
        ):
            continue

        total_signals += 1
        if bar.spread > max_spread_points:
            spread_rejected += 1
            rec = TradeRecord(
                trade_id=len(trades) + 1,
                bar_index=i,
                direction="NONE",
                entry_price=round(bar.close, 2),
                stop_loss=0.0,
                take_profit=0.0,
                bar_spread=round(bar.spread, 2),
                outcome="SPREAD_REJECTED",
                pnl_points=0.0,
                lot_size=0.0,
                pnl_usd=0.0,
            )
            trades.append(rec)
            trade_log.append(
                {
                    "trade_id": rec.trade_id,
                    "bar_index": rec.bar_index,
                    "timestamp": bar.ts.isoformat(),
                    "direction": rec.direction,
                    "entry_price": rec.entry_price,
                    "stop_loss": rec.stop_loss,
                    "take_profit": rec.take_profit,
                    "bar_spread": rec.bar_spread,
                    "outcome": rec.outcome,
                    "pnl_points": rec.pnl_points,
                    "lot_size": rec.lot_size,
                    "pnl_usd": rec.pnl_usd,
                }
            )
            continue

        pending = {
            "direction": direction,
            "trigger_price": cluster_high if direction == "LONG" else cluster_low,
            "stop_loss": cluster_low if direction == "LONG" else cluster_high,
            "expires_at": i + 3,
        }

    executed = [t for t in trades if t.outcome in {"WIN", "LOSS"}]
    wins = sum(1 for t in executed if t.outcome == "WIN")
    losses = sum(1 for t in executed if t.outcome == "LOSS")
    win_rate = wins / len(executed) if executed else 0.0
    gross_wins = sum(t.pnl_usd for t in executed if t.outcome == "WIN")
    gross_losses = abs(sum(t.pnl_usd for t in executed if t.outcome == "LOSS"))
    net_pnl = sum(t.pnl_usd for t in executed)
    expectancy = net_pnl / len(executed) if executed else 0.0
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    max_dd_pct = (max_drawdown_usd / account_equity * 100) if account_equity > 0 else 0.0
    default_sl_pts = float(STRATEGY_ARCHETYPES["three_candle_breakout"]["sl_distance_points"])
    fallback_net_rr = (default_sl_pts * rr_target - total_cost_points) / (
        default_sl_pts + total_cost_points
    )
    avg_net_rr = sum(net_rr_samples) / len(net_rr_samples) if net_rr_samples else fallback_net_rr
    executed_sl_pts = [
        float(t["sl_distance_points"])
        for t in trade_log
        if t.get("outcome") in {"WIN", "LOSS"} and t.get("sl_distance_points") is not None
    ]
    avg_sl_pts = sum(executed_sl_pts) / len(executed_sl_pts) if executed_sl_pts else default_sl_pts

    return BacktestMetrics(
        seed=seed,
        rr_target=rr_target,
        nominal_rr=rr_target,
        spread_points=spread_points,
        slippage_points=slippage_points,
        net_rr_after_costs=round(avg_net_rr, 4),
        total_signals=total_signals,
        spread_rejected_signals=spread_rejected,
        executed_trades=len(executed),
        wins=wins,
        losses=losses,
        win_rate=round(win_rate, 4),
        gross_pnl_usd=round(net_pnl, 2),
        net_pnl_usd=round(net_pnl, 2),
        expectancy_per_trade_usd=round(expectancy, 4),
        profit_factor=round(profit_factor, 4) if math.isfinite(profit_factor) else 999.99,
        max_drawdown_usd=round(max_drawdown_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        account_equity=account_equity,
        risk_pct=risk_pct,
        trade_log=trade_log,
        timeframe="5m",
        archetype="three_candle_breakout",
        session_window=resolved_session,
        pip_size=XAU_PIP_SIZE,
        spread_pips=round(price_to_pips(spread_points * XAU_POINT_SIZE), 4),
        slippage_pips=round(price_to_pips(slippage_points * XAU_POINT_SIZE), 4),
        avg_stop_pips=round(price_to_pips(avg_sl_pts * XAU_POINT_SIZE), 4),
    )


def _simulate_three_candle_with_sensitivity(
    *,
    seed: int,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    params: dict[str, Any] | None,
    max_trades: int | None,
    session_window: str | None,
    include_secondary: bool = True,
) -> BacktestMetrics:
    extra = params or {}
    if "bars_5m" in extra:
        bars_5m = _parse_custom_5m_bars(extra["bars_5m"], spread_points)
    else:
        bars_5m = load_xau_bars(
            timeframe="5m",
            lookback_months=int(extra.get("lookback_months", DEFAULT_LOOKBACK_MONTHS)),
            parquet_path=extra.get("parquet_path"),
            seed=seed,
            spread_points=spread_points,
            base_price=float(extra.get("base_price", 3500.0)),
            trading_days=int(extra["trading_days"]) if "trading_days" in extra else None,
        )
    bars_15m, map_5_to_15 = _aggregate_15m_bars(bars_5m)
    atr_5m = _compute_atr(bars_5m, period=14)
    atr_15m = _compute_atr(bars_15m, period=14)
    htf_levels = _build_htf_levels_per_15m(bars_15m)

    shared = {
        "bars_5m": bars_5m,
        "bars_15m": bars_15m,
        "map_5_to_15": map_5_to_15,
        "atr_5m": atr_5m,
        "atr_15m": atr_15m,
        "htf_levels_per_15m": htf_levels,
        "seed": seed,
        "rr_target": rr_target,
        "spread_points": spread_points,
        "account_equity": account_equity,
        "risk_pct": risk_pct,
        "max_spread_points": max_spread_points,
        "max_trades": max_trades,
        "session_window": session_window,
    }
    baseline = _simulate_three_candle_single_run(slippage_points=slippage_points, **shared)
    stressed = _simulate_three_candle_single_run(
        slippage_points=slippage_points * 1.5, **shared
    )
    severe = _simulate_three_candle_single_run(slippage_points=slippage_points * 2.0, **shared)

    sensitivity = {
        "baseline_slippage_points": round(slippage_points, 4),
        "stressed_slippage_points": round(slippage_points * 1.5, 4),
        "severe_slippage_points": round(slippage_points * 2.0, 4),
        "pf_1x": baseline.profit_factor,
        "pf_1_5x": stressed.profit_factor,
        "pf_2x": severe.profit_factor,
        "exp_1x": baseline.expectancy_per_trade_usd,
        "exp_1_5x": stressed.expectancy_per_trade_usd,
        "exp_2x": severe.expectancy_per_trade_usd,
    }

    secondary_block: dict[str, Any] = {}
    if include_secondary:
        sec_rr = 3.0 if abs(rr_target - 3.0) > 1e-6 else 2.3
        sec_shared = {**shared, "rr_target": sec_rr}
        sec_base = _simulate_three_candle_single_run(
            slippage_points=slippage_points, **sec_shared
        )
        sec_stress = _simulate_three_candle_single_run(
            slippage_points=slippage_points * 1.5, **sec_shared
        )
        sec_severe = _simulate_three_candle_single_run(
            slippage_points=slippage_points * 2.0, **sec_shared
        )
        secondary_block = {
            "rr_target": sec_rr,
            "nominal_rr": sec_base.nominal_rr,
            "net_rr_after_costs": sec_base.net_rr_after_costs,
            "executed_trades": sec_base.executed_trades,
            "wins": sec_base.wins,
            "losses": sec_base.losses,
            "win_rate": sec_base.win_rate,
            "profit_factor": sec_base.profit_factor,
            "max_drawdown_usd": sec_base.max_drawdown_usd,
            "max_drawdown_pct": sec_base.max_drawdown_pct,
            "net_pnl_usd": sec_base.net_pnl_usd,
            "expectancy_per_trade_usd": sec_base.expectancy_per_trade_usd,
            "slippage_sensitivity": {
                "baseline_slippage_points": round(slippage_points, 4),
                "stressed_slippage_points": round(slippage_points * 1.5, 4),
                "severe_slippage_points": round(slippage_points * 2.0, 4),
                "pf_1x": sec_base.profit_factor,
                "pf_1_5x": sec_stress.profit_factor,
                "pf_2x": sec_severe.profit_factor,
                "exp_1x": sec_base.expectancy_per_trade_usd,
                "exp_1_5x": sec_stress.expectancy_per_trade_usd,
                "exp_2x": sec_severe.expectancy_per_trade_usd,
            },
        }

    return BacktestMetrics(
        seed=baseline.seed,
        rr_target=baseline.rr_target,
        nominal_rr=baseline.nominal_rr,
        spread_points=baseline.spread_points,
        slippage_points=baseline.slippage_points,
        net_rr_after_costs=baseline.net_rr_after_costs,
        total_signals=baseline.total_signals,
        spread_rejected_signals=baseline.spread_rejected_signals,
        executed_trades=baseline.executed_trades,
        wins=baseline.wins,
        losses=baseline.losses,
        win_rate=baseline.win_rate,
        gross_pnl_usd=baseline.gross_pnl_usd,
        net_pnl_usd=baseline.net_pnl_usd,
        expectancy_per_trade_usd=baseline.expectancy_per_trade_usd,
        profit_factor=baseline.profit_factor,
        max_drawdown_usd=baseline.max_drawdown_usd,
        max_drawdown_pct=baseline.max_drawdown_pct,
        account_equity=baseline.account_equity,
        risk_pct=baseline.risk_pct,
        trade_log=baseline.trade_log,
        timeframe=baseline.timeframe,
        archetype=baseline.archetype,
        session_window=baseline.session_window,
        slippage_sensitivity=sensitivity,
        secondary_rr_comparison=secondary_block,
        pip_size=baseline.pip_size,
        spread_pips=baseline.spread_pips,
        slippage_pips=baseline.slippage_pips,
        avg_stop_pips=baseline.avg_stop_pips,
    )


def _generate_six_month_15m_bars(
    *,
    seed: int,
    spread_points: float,
    base_price: float = 3500.0,
    trading_days: int = 130,
) -> list[_OhlcBar]:
    """Generate ~6 months of deterministic seeded 15m XAU/USD OHLCV bars."""
    rng = random.Random(seed)
    bars: list[_OhlcBar] = []
    price = base_price
    cur_date = datetime(2025, 7, 1, 0, 0, tzinfo=UTC)
    days_generated = 0

    while days_generated < trading_days:
        if cur_date.weekday() >= 5:
            cur_date += timedelta(days=1)
            continue

        # Multi-day trend regime so 1H EMA(20) vs EMA(50) alternates between bull and bear
        regime_phase = (days_generated // 12) % 2
        regime_drift = 0.08 if regime_phase == 0 else -0.08

        for day_bar in range(96):
            ts = cur_date + timedelta(minutes=15 * day_bar)
            minute_of_day = ts.hour * 60 + ts.minute
            bar_spread = abs(rng.gauss(spread_points, spread_points * 0.25))

            if 7 * 60 <= minute_of_day < 18 * 60:
                slot_base_vol = 320.0
                vol_scale = 1.45
            elif minute_of_day < 7 * 60:
                slot_base_vol = 120.0
                vol_scale = 0.85
            else:
                slot_base_vol = 150.0
                vol_scale = 0.95

            mean_rev = (base_price - price) * 0.0015
            delta = regime_drift + mean_rev + rng.gauss(0.0, 1.15 * vol_scale)
            o = round(price, 2)
            c = round(max(2500.0, o + delta), 2)
            wick_hi = abs(rng.gauss(0.65 * vol_scale, 0.35))
            wick_lo = abs(rng.gauss(0.65 * vol_scale, 0.35))
            h = round(max(o, c) + wick_hi, 2)
            lo = round(min(o, c) - wick_lo, 2)

            # Mix normal volume with occasional quiet-breakout RVOL in [0.55, 0.85]
            if 7 * 60 <= minute_of_day < 18 * 60 and rng.random() < 0.38:
                vol = round(slot_base_vol * rng.uniform(0.55, 0.88), 2)
            else:
                vol = round(slot_base_vol * rng.uniform(0.75, 1.35), 2)

            bars.append(
                _OhlcBar(
                    ts=ts,
                    open=o,
                    high=h,
                    low=lo,
                    close=c,
                    spread=bar_spread,
                    volume=vol,
                )
            )
            price = c

        cur_date += timedelta(days=1)
        days_generated += 1

    return bars


def _compute_prior_day_value_area(
    day_bars: Sequence[_OhlcBar],
    bin_width: float = 0.50,
) -> tuple[float, float, float]:
    """Build $0.50-bin volume-at-price histogram and return (VAL, VAH, POC) for 70% VA."""
    if not day_bars:
        return 0.0, 0.0, 0.0

    hist: dict[int, float] = {}
    for bar in day_bars:
        vol = bar.volume if bar.volume > 0 else max(bar.high - bar.low, bin_width)
        lo_bin = math.floor(bar.low / bin_width)
        hi_bin = math.floor(bar.high / bin_width)
        n_bins = max(1, hi_bin - lo_bin + 1)
        share = vol / n_bins
        for b in range(lo_bin, lo_bin + n_bins):
            hist[b] = hist.get(b, 0.0) + share

    total_vol = sum(hist.values())
    if total_vol <= 0:
        return 0.0, 0.0, 0.0

    poc_bin = max(hist.keys(), key=lambda b: (hist[b], -b))
    lo_idx = poc_bin
    hi_idx = poc_bin
    cum_vol = hist[poc_bin]
    target_vol = 0.70 * total_vol
    min_bin = min(hist.keys())
    max_bin = max(hist.keys())

    while cum_vol < target_vol and (lo_idx > min_bin or hi_idx < max_bin):
        vol_below = hist.get(lo_idx - 1, -1.0) if lo_idx > min_bin else -1.0
        vol_above = hist.get(hi_idx + 1, -1.0) if hi_idx < max_bin else -1.0
        if vol_above >= vol_below and hi_idx < max_bin:
            hi_idx += 1
            cum_vol += hist.get(hi_idx, 0.0)
        elif lo_idx > min_bin:
            lo_idx -= 1
            cum_vol += hist.get(lo_idx, 0.0)
        else:
            break

    val = round(lo_idx * bin_width, 2)
    vah = round((hi_idx + 1) * bin_width, 2)
    poc = round((poc_bin + 0.5) * bin_width, 2)
    return val, vah, poc


def _compute_1h_ema_alignment(bars_15m: Sequence[_OhlcBar]) -> list[tuple[bool, bool]]:
    """Compute zero-lookahead 1H Close vs EMA(50) & EMA(20) vs EMA(50) per 15m bar."""
    alignment: list[tuple[bool, bool]] = []
    completed_closes: list[float] = []
    ema20: float | None = None
    ema50: float | None = None
    k20 = 2.0 / 21.0
    k50 = 2.0 / 51.0

    cur_hour_bucket: datetime | None = None
    cur_hour_close: float = 0.0
    cur_hour_finalized = False

    def _finalize_hour(close_val: float) -> None:
        nonlocal ema20, ema50
        completed_closes.append(close_val)
        n = len(completed_closes)
        if n == 20:
            ema20 = sum(completed_closes) / 20.0
        elif n > 20 and ema20 is not None:
            ema20 = close_val * k20 + ema20 * (1.0 - k20)
        if n == 50:
            ema50 = sum(completed_closes) / 50.0
        elif n > 50 and ema50 is not None:
            ema50 = close_val * k50 + ema50 * (1.0 - k50)

    for bar in bars_15m:
        bucket = bar.ts.replace(minute=0, second=0, microsecond=0)
        if cur_hour_bucket is not None and bucket != cur_hour_bucket and not cur_hour_finalized:
            _finalize_hour(cur_hour_close)
            cur_hour_finalized = True

        if cur_hour_bucket is None or bucket != cur_hour_bucket:
            cur_hour_bucket = bucket
            cur_hour_finalized = False

        cur_hour_close = bar.close
        if bar.ts.minute == 45 and not cur_hour_finalized:
            _finalize_hour(cur_hour_close)
            cur_hour_finalized = True

        if ema20 is not None and ema50 is not None and completed_closes:
            last_1h_close = completed_closes[-1]
            bull_ok = last_1h_close > ema50 and ema20 > ema50
            bear_ok = last_1h_close < ema50 and ema20 < ema50
            alignment.append((bull_ok, bear_ok))
        else:
            alignment.append((False, False))

    return alignment


def _compute_atr_percentile_20d(
    atr_15m: Sequence[float],
    window_bars: int = 1920,
) -> list[float]:
    """Compute rolling 20-day (1920-bar) percentile rank for 15m ATR(14)."""
    percentiles: list[float] = []
    for i, cur in enumerate(atr_15m):
        start = max(0, i - window_bars + 1)
        win = atr_15m[start : i + 1]
        pct = sum(1 for v in win if v <= cur) / len(win) if win else 0.0
        percentiles.append(pct)
    return percentiles


def _simulate_volume_profile_va_single_run(
    *,
    bars_15m: Sequence[_OhlcBar],
    atr_15m: Sequence[float],
    atr_pct_20d: Sequence[float],
    ema_1h_align: Sequence[tuple[bool, bool]],
    seed: int,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    max_trades: int | None,
    session_window: str | None,
) -> BacktestMetrics:
    """Simulate 15m volume_profile_va across completed 15m/1H bars for fixed R:R & slippage."""
    resolved_session = session_window or str(
        STRATEGY_ARCHETYPES["volume_profile_va"]["session_window"]
    )
    max_risk_usd = account_equity * (risk_pct / 100.0)
    point_size_usd = XAU_POINT_SIZE
    point_value_per_lot = 1.0
    total_cost_points = spread_points + slippage_points

    trades: list[TradeRecord] = []
    trade_log: list[dict[str, Any]] = []
    net_rr_samples: list[float] = []
    peak_equity = account_equity
    current_equity = account_equity
    max_drawdown_usd = 0.0
    total_signals = 0
    spread_rejected = 0
    executed_count = 0

    open_pos: dict[str, Any] | None = None
    slot_volumes: dict[tuple[int, int], list[float]] = {}
    cur_day_date = None
    cur_day_bars: list[_OhlcBar] = []
    prior_va: tuple[float, float, float] | None = None  # (VAL, VAH, POC)

    def _record_close(
        *,
        pos: dict[str, Any],
        bar_idx: int,
        bar: _OhlcBar,
        raw_pnl_points: float,
        exit_reason: str,
    ) -> None:
        nonlocal current_equity, peak_equity, max_drawdown_usd, executed_count
        pnl_points = raw_pnl_points - total_cost_points
        outcome = "WIN" if pnl_points > 0 else "LOSS"
        lot_size = float(pos["lot_size"])
        pnl_usd = round(pnl_points * lot_size * point_value_per_lot, 2)
        current_equity += pnl_usd
        peak_equity = max(peak_equity, current_equity)
        max_drawdown_usd = max(max_drawdown_usd, peak_equity - current_equity)

        sl_pts = float(pos["sl_distance_points"])
        tp_pts = sl_pts * rr_target
        eff_sl = sl_pts + total_cost_points
        eff_tp = tp_pts - total_cost_points
        if eff_sl > 0:
            net_rr_samples.append(eff_tp / eff_sl)

        rec = TradeRecord(
            trade_id=len(trades) + 1,
            bar_index=bar_idx,
            direction=str(pos["direction"]),
            entry_price=round(float(pos["entry_price"]), 2),
            stop_loss=round(float(pos["stop_loss"]), 2),
            take_profit=round(float(pos["take_profit"]), 2),
            bar_spread=round(bar.spread, 2),
            outcome=outcome,
            pnl_points=round(pnl_points, 4),
            lot_size=lot_size,
            pnl_usd=pnl_usd,
        )
        trades.append(rec)
        trade_log.append(
            {
                "trade_id": rec.trade_id,
                "bar_index": rec.bar_index,
                "timestamp": bar.ts.isoformat(),
                "direction": rec.direction,
                "entry_price": rec.entry_price,
                "stop_loss": rec.stop_loss,
                "take_profit": rec.take_profit,
                "bar_spread": rec.bar_spread,
                "outcome": rec.outcome,
                "exit_reason": exit_reason,
                "pnl_points": rec.pnl_points,
                "lot_size": rec.lot_size,
                "pnl_usd": rec.pnl_usd,
            }
        )
        executed_count += 1

    for i, bar in enumerate(bars_15m):
        bar_date = bar.ts.date()
        if cur_day_date is None:
            cur_day_date = bar_date
        elif bar_date != cur_day_date:
            prior_va = _compute_prior_day_value_area(cur_day_bars, bin_width=0.50)
            cur_day_date = bar_date
            cur_day_bars = []
        cur_day_bars.append(bar)

        slot_key = (bar.ts.hour, bar.ts.minute)
        hist_slot_vols = slot_volumes.get(slot_key, [])
        avg_slot_vol = (
            sum(hist_slot_vols[-20:]) / len(hist_slot_vols[-20:]) if hist_slot_vols else 0.0
        )
        rvol = (bar.volume / avg_slot_vol) if avg_slot_vol > 0 else 0.0
        slot_volumes.setdefault(slot_key, []).append(bar.volume)

        if max_trades is not None and executed_count >= max_trades:
            break

        minute_of_day = bar.ts.hour * 60 + bar.ts.minute

        if open_pos is not None:
            is_flat_cutoff = minute_of_day >= (20 * 60 + 45) or bar_date > open_pos["date"]
            direction = str(open_pos["direction"])
            sl = float(open_pos["stop_loss"])
            tp = float(open_pos["take_profit"])
            sl_pts = float(open_pos["sl_distance_points"])
            tp_pts = sl_pts * rr_target

            if is_flat_cutoff:
                raw_pts = (
                    (bar.close - float(open_pos["entry_price"])) / point_size_usd
                    if direction == "LONG"
                    else (float(open_pos["entry_price"]) - bar.close) / point_size_usd
                )
                _record_close(
                    pos=open_pos,
                    bar_idx=i,
                    bar=bar,
                    raw_pnl_points=raw_pts,
                    exit_reason="FLAT_CUTOFF_2045",
                )
                open_pos = None
            elif direction == "LONG":
                if bar.low <= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif bar.high >= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None
            else:
                if bar.high >= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif bar.low <= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None
            continue

        # Entry evaluation strictly inside 07:00-18:00 UTC with prior-day VA & warmup
        if i < 3 or prior_va is None:
            continue
        if not (7 * 60 <= minute_of_day < 18 * 60):
            continue

        val, vah, _poc = prior_va
        if vah <= val:
            continue

        cur_atr = atr_15m[i]
        if cur_atr <= 0 or atr_pct_20d[i] < 0.50:
            continue

        if not (0.45 <= rvol <= 0.95):
            continue

        was_inside_va = any(val <= bars_15m[i - k].close <= vah for k in (1, 2, 3))
        if not was_inside_va:
            continue

        bull_ok, bear_ok = ema_1h_align[i]
        direction: str | None = None
        if bull_ok and bar.close > vah and (bar.close - vah) <= 0.35 * cur_atr:
            direction = "LONG"
        elif bear_ok and bar.close < val and (val - bar.close) <= 0.35 * cur_atr:
            direction = "SHORT"

        if direction is None:
            continue

        entry_price = bar.close
        sl = bar.low if direction == "LONG" else bar.high
        stop_distance = abs(entry_price - sl)
        if stop_distance < 0.40 * cur_atr or stop_distance > 1.60 * cur_atr:
            continue

        total_signals += 1
        if bar.spread > max_spread_points:
            spread_rejected += 1
            rec = TradeRecord(
                trade_id=len(trades) + 1,
                bar_index=i,
                direction="NONE",
                entry_price=round(entry_price, 2),
                stop_loss=0.0,
                take_profit=0.0,
                bar_spread=round(bar.spread, 2),
                outcome="SPREAD_REJECTED",
                pnl_points=0.0,
                lot_size=0.0,
                pnl_usd=0.0,
            )
            trades.append(rec)
            trade_log.append(
                {
                    "trade_id": rec.trade_id,
                    "bar_index": rec.bar_index,
                    "timestamp": bar.ts.isoformat(),
                    "direction": rec.direction,
                    "entry_price": rec.entry_price,
                    "stop_loss": rec.stop_loss,
                    "take_profit": rec.take_profit,
                    "bar_spread": rec.bar_spread,
                    "outcome": rec.outcome,
                    "pnl_points": rec.pnl_points,
                    "lot_size": rec.lot_size,
                    "pnl_usd": rec.pnl_usd,
                }
            )
            continue

        sl_pts = stop_distance / point_size_usd
        tp_offset = stop_distance * rr_target
        tp = entry_price + tp_offset if direction == "LONG" else entry_price - tp_offset
        raw_lot = max_risk_usd / (sl_pts * point_value_per_lot) if sl_pts > 0 else 0.01
        lot_size = max(0.01, math.floor(raw_lot * 100) / 100.0)
        open_pos = {
            "direction": direction,
            "entry_price": entry_price,
            "stop_loss": sl,
            "take_profit": tp,
            "sl_distance_points": sl_pts,
            "lot_size": lot_size,
            "date": bar_date,
        }

    executed = [t for t in trades if t.outcome in {"WIN", "LOSS"}]
    wins = sum(1 for t in executed if t.outcome == "WIN")
    losses = sum(1 for t in executed if t.outcome == "LOSS")
    win_rate = wins / len(executed) if executed else 0.0
    gross_wins = sum(t.pnl_usd for t in executed if t.outcome == "WIN")
    gross_losses = abs(sum(t.pnl_usd for t in executed if t.outcome == "LOSS"))
    net_pnl = sum(t.pnl_usd for t in executed)
    expectancy = net_pnl / len(executed) if executed else 0.0
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    max_dd_pct = (max_drawdown_usd / account_equity * 100) if account_equity > 0 else 0.0
    default_sl_pts = float(STRATEGY_ARCHETYPES["volume_profile_va"]["sl_distance_points"])
    fallback_net_rr = (default_sl_pts * rr_target - total_cost_points) / (
        default_sl_pts + total_cost_points
    )
    avg_net_rr = sum(net_rr_samples) / len(net_rr_samples) if net_rr_samples else fallback_net_rr
    executed_sl_pts = [
        float(t["sl_distance_points"])
        for t in trade_log
        if t.get("outcome") in {"WIN", "LOSS"} and t.get("sl_distance_points") is not None
    ]
    avg_sl_pts = sum(executed_sl_pts) / len(executed_sl_pts) if executed_sl_pts else default_sl_pts

    return BacktestMetrics(
        seed=seed,
        rr_target=rr_target,
        nominal_rr=rr_target,
        spread_points=spread_points,
        slippage_points=slippage_points,
        net_rr_after_costs=round(avg_net_rr, 4),
        total_signals=total_signals,
        spread_rejected_signals=spread_rejected,
        executed_trades=len(executed),
        wins=wins,
        losses=losses,
        win_rate=round(win_rate, 4),
        gross_pnl_usd=round(net_pnl, 2),
        net_pnl_usd=round(net_pnl, 2),
        expectancy_per_trade_usd=round(expectancy, 4),
        profit_factor=round(profit_factor, 4) if math.isfinite(profit_factor) else 999.99,
        max_drawdown_usd=round(max_drawdown_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        account_equity=account_equity,
        risk_pct=risk_pct,
        trade_log=trade_log,
        timeframe="15m",
        archetype="volume_profile_va",
        session_window=resolved_session,
        pip_size=XAU_PIP_SIZE,
        spread_pips=round(price_to_pips(spread_points * XAU_POINT_SIZE), 4),
        slippage_pips=round(price_to_pips(slippage_points * XAU_POINT_SIZE), 4),
        avg_stop_pips=round(price_to_pips(avg_sl_pts * XAU_POINT_SIZE), 4),
    )


def _simulate_volume_profile_va_with_sensitivity(
    *,
    seed: int,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    params: dict[str, Any] | None,
    max_trades: int | None,
    session_window: str | None,
) -> BacktestMetrics:
    extra = params or {}
    if "bars_15m" in extra:
        bars_15m = _parse_custom_5m_bars(extra["bars_15m"], spread_points)
    else:
        bars_15m = load_xau_bars(
            timeframe="15m",
            lookback_months=int(extra.get("lookback_months", DEFAULT_LOOKBACK_MONTHS)),
            parquet_path=extra.get("parquet_path"),
            seed=seed,
            spread_points=spread_points,
            base_price=float(extra.get("base_price", 3500.0)),
            trading_days=int(extra["trading_days"]) if "trading_days" in extra else None,
        )

    atr_15m = _compute_atr(bars_15m, period=14)
    atr_pct_20d = _compute_atr_percentile_20d(atr_15m, window_bars=1920)
    ema_1h_align = _compute_1h_ema_alignment(bars_15m)

    shared = {
        "bars_15m": bars_15m,
        "atr_15m": atr_15m,
        "atr_pct_20d": atr_pct_20d,
        "ema_1h_align": ema_1h_align,
        "seed": seed,
        "rr_target": rr_target,
        "spread_points": spread_points,
        "account_equity": account_equity,
        "risk_pct": risk_pct,
        "max_spread_points": max_spread_points,
        "max_trades": max_trades,
        "session_window": session_window,
    }
    baseline = _simulate_volume_profile_va_single_run(slippage_points=slippage_points, **shared)
    stressed = _simulate_volume_profile_va_single_run(
        slippage_points=slippage_points * 1.5, **shared
    )
    severe = _simulate_volume_profile_va_single_run(
        slippage_points=slippage_points * 2.0, **shared
    )

    sensitivity = {
        "baseline_slippage_points": round(slippage_points, 4),
        "stressed_slippage_points": round(slippage_points * 1.5, 4),
        "severe_slippage_points": round(slippage_points * 2.0, 4),
        "pf_1x": baseline.profit_factor,
        "pf_1_5x": stressed.profit_factor,
        "pf_2x": severe.profit_factor,
        "exp_1x": baseline.expectancy_per_trade_usd,
        "exp_1_5x": stressed.expectancy_per_trade_usd,
        "exp_2x": severe.expectancy_per_trade_usd,
    }

    return BacktestMetrics(
        seed=baseline.seed,
        rr_target=baseline.rr_target,
        nominal_rr=baseline.nominal_rr,
        spread_points=baseline.spread_points,
        slippage_points=baseline.slippage_points,
        net_rr_after_costs=baseline.net_rr_after_costs,
        total_signals=baseline.total_signals,
        spread_rejected_signals=baseline.spread_rejected_signals,
        executed_trades=baseline.executed_trades,
        wins=baseline.wins,
        losses=baseline.losses,
        win_rate=baseline.win_rate,
        gross_pnl_usd=baseline.gross_pnl_usd,
        net_pnl_usd=baseline.net_pnl_usd,
        expectancy_per_trade_usd=baseline.expectancy_per_trade_usd,
        profit_factor=baseline.profit_factor,
        max_drawdown_usd=baseline.max_drawdown_usd,
        max_drawdown_pct=baseline.max_drawdown_pct,
        account_equity=baseline.account_equity,
        risk_pct=baseline.risk_pct,
        trade_log=baseline.trade_log,
        timeframe=baseline.timeframe,
        archetype=baseline.archetype,
        session_window=baseline.session_window,
        slippage_sensitivity=sensitivity,
        pip_size=baseline.pip_size,
        spread_pips=baseline.spread_pips,
        slippage_pips=baseline.slippage_pips,
        avg_stop_pips=baseline.avg_stop_pips,
    )


def _parse_session_window_minutes(session_window: str) -> tuple[int, int]:
    """Parse ``HH:MM-HH:MM UTC`` into ``(start_minute, end_minute)``."""
    cleaned = session_window.upper().replace("UTC", "").strip()
    start_s, end_s = [part.strip() for part in cleaned.split("-", 1)]
    sh, sm = [int(x) for x in start_s.split(":", 1)]
    eh, em = [int(x) for x in end_s.split(":", 1)]
    return sh * 60 + sm, eh * 60 + em


def _simulate_sma18_single_run(
    *,
    bars_5m: Sequence[_OhlcBar],
    sma18_values: Sequence[float],
    last_swing_high: Sequence[float],
    last_swing_low: Sequence[float],
    seed: int,
    rr_target: float,
    use_sma_exit: bool,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    max_trades: int | None,
    session_window: str | None,
) -> BacktestMetrics:
    """Simulate 5m ``sma_18_2candle_breakout`` with swing SL, SMA18/RR exit, and 20:45 cutoff."""
    resolved_session = session_window or str(
        STRATEGY_ARCHETYPES["sma_18_2candle_breakout"]["session_window"]
    )
    sess_start_min, sess_end_min = _parse_session_window_minutes(resolved_session)
    max_risk_usd = account_equity * (risk_pct / 100.0)
    point_size_usd = XAU_POINT_SIZE
    point_value_per_lot = 1.0
    total_cost_points = spread_points + slippage_points

    trades: list[TradeRecord] = []
    trade_log: list[dict[str, Any]] = []
    net_rr_samples: list[float] = []
    peak_equity = account_equity
    current_equity = account_equity
    max_drawdown_usd = 0.0
    total_signals = 0
    spread_rejected = 0
    executed_count = 0

    open_pos: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None

    def _record_close(
        *,
        pos: dict[str, Any],
        bar_idx: int,
        bar: _OhlcBar,
        raw_pnl_points: float,
        exit_reason: str,
    ) -> None:
        nonlocal current_equity, peak_equity, max_drawdown_usd, executed_count
        pnl_points = raw_pnl_points - total_cost_points
        outcome = "WIN" if pnl_points > 0 else "LOSS"
        lot_size = float(pos["lot_size"])
        pnl_usd = round(pnl_points * lot_size * point_value_per_lot, 2)
        current_equity += pnl_usd
        peak_equity = max(peak_equity, current_equity)
        max_drawdown_usd = max(max_drawdown_usd, peak_equity - current_equity)

        sl_pts = float(pos["sl_distance_points"])
        eff_sl = sl_pts + total_cost_points
        if eff_sl > 0:
            net_rr_samples.append(pnl_points / eff_sl)

        rec = TradeRecord(
            trade_id=len(trades) + 1,
            bar_index=bar_idx,
            direction=str(pos["direction"]),
            entry_price=round(float(pos["entry_price"]), 2),
            stop_loss=round(float(pos["stop_loss"]), 2),
            take_profit=round(float(pos["take_profit"]), 2),
            bar_spread=round(bar.spread, 2),
            outcome=outcome,
            pnl_points=round(pnl_points, 4),
            lot_size=lot_size,
            pnl_usd=pnl_usd,
        )
        trades.append(rec)
        trade_log.append(
            {
                "trade_id": rec.trade_id,
                "bar_index": rec.bar_index,
                "timestamp": bar.ts.isoformat(),
                "direction": rec.direction,
                "entry_price": rec.entry_price,
                "stop_loss": rec.stop_loss,
                "take_profit": rec.take_profit,
                "sl_distance_points": round(sl_pts, 4),
                "bar_spread": rec.bar_spread,
                "outcome": rec.outcome,
                "exit_reason": exit_reason,
                "pnl_points": rec.pnl_points,
                "lot_size": rec.lot_size,
                "pnl_usd": rec.pnl_usd,
            }
        )
        executed_count += 1

    for i in range(1, len(bars_5m)):
        if max_trades is not None and executed_count >= max_trades:
            break
        bar = bars_5m[i]
        minute_of_day = bar.ts.hour * 60 + bar.ts.minute
        cur_sma = sma18_values[i]

        if open_pos is not None:
            is_flat_cutoff = minute_of_day >= (20 * 60 + 45) or bar.ts.date() > open_pos["date"]
            direction = str(open_pos["direction"])
            sl = float(open_pos["stop_loss"])
            tp = float(open_pos["take_profit"])
            sl_pts = float(open_pos["sl_distance_points"])
            tp_pts = sl_pts * rr_target

            if is_flat_cutoff:
                raw_pts = (
                    (bar.close - float(open_pos["entry_price"])) / point_size_usd
                    if direction == "LONG"
                    else (float(open_pos["entry_price"]) - bar.close) / point_size_usd
                )
                _record_close(
                    pos=open_pos,
                    bar_idx=i,
                    bar=bar,
                    raw_pnl_points=raw_pts,
                    exit_reason="FLAT_CUTOFF_2045",
                )
                open_pos = None
            elif direction == "LONG":
                if bar.low <= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif not use_sma_exit and bar.high >= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None
                elif use_sma_exit and math.isfinite(cur_sma) and bar.close < cur_sma:
                    raw_pts = (bar.close - float(open_pos["entry_price"])) / point_size_usd
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=raw_pts,
                        exit_reason="SMA18_CROSS",
                    )
                    open_pos = None
            else:
                if bar.high >= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif not use_sma_exit and bar.low <= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None
                elif use_sma_exit and math.isfinite(cur_sma) and bar.close > cur_sma:
                    raw_pts = (float(open_pos["entry_price"]) - bar.close) / point_size_usd
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=raw_pts,
                        exit_reason="SMA18_CROSS",
                    )
                    open_pos = None
            continue

        in_session = sess_start_min <= minute_of_day < sess_end_min

        if pending is not None:
            if (
                i > int(pending["expires_at"])
                or minute_of_day >= (20 * 60 + 45)
                or not in_session
            ):
                pending = None
            else:
                direction = str(pending["direction"])
                trigger = float(pending["trigger_price"])
                triggered = bar.high > trigger if direction == "LONG" else bar.low < trigger
                if triggered:
                    sl = float(pending["stop_loss"])
                    stop_distance = abs(trigger - sl)
                    sl_pts = stop_distance / point_size_usd
                    if sl_pts <= 0:
                        pending = None
                        continue
                    tp_offset = stop_distance * rr_target
                    tp = trigger + tp_offset if direction == "LONG" else trigger - tp_offset
                    raw_lot = max_risk_usd / (sl_pts * point_value_per_lot)
                    lot_size = max(0.01, math.floor(raw_lot * 100) / 100.0)
                    open_pos = {
                        "direction": direction,
                        "entry_price": trigger,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "sl_distance_points": sl_pts,
                        "lot_size": lot_size,
                        "date": bar.ts.date(),
                    }
                    pending = None
                    if direction == "LONG" and bar.low <= sl:
                        _record_close(
                            pos=open_pos,
                            bar_idx=i,
                            bar=bar,
                            raw_pnl_points=-sl_pts,
                            exit_reason="SL",
                        )
                        open_pos = None
                    elif direction == "SHORT" and bar.high >= sl:
                        _record_close(
                            pos=open_pos,
                            bar_idx=i,
                            bar=bar,
                            raw_pnl_points=-sl_pts,
                            exit_reason="SL",
                        )
                        open_pos = None
                continue

        if not in_session or minute_of_day >= (20 * 60 + 45):
            continue

        prev_sma = sma18_values[i - 1]
        if not (math.isfinite(prev_sma) and math.isfinite(cur_sma)):
            continue

        c1 = bars_5m[i - 1]
        c2 = bar
        direction: str | None = None
        stop_loss = 0.0
        trigger_price = 0.0

        if c1.close > prev_sma and c2.close > cur_sma:
            swing_lo = last_swing_low[i]
            if math.isfinite(swing_lo) and swing_lo < c2.high:
                direction = "LONG"
                trigger_price = c2.high
                stop_loss = float(swing_lo)
        elif c1.close < prev_sma and c2.close < cur_sma:
            swing_hi = last_swing_high[i]
            if math.isfinite(swing_hi) and swing_hi > c2.low:
                direction = "SHORT"
                trigger_price = c2.low
                stop_loss = float(swing_hi)

        if direction is None:
            continue

        total_signals += 1
        if c2.spread > max_spread_points:
            spread_rejected += 1
            rec = TradeRecord(
                trade_id=len(trades) + 1,
                bar_index=i,
                direction="NONE",
                entry_price=round(c2.close, 2),
                stop_loss=0.0,
                take_profit=0.0,
                bar_spread=round(c2.spread, 2),
                outcome="SPREAD_REJECTED",
                pnl_points=0.0,
                lot_size=0.0,
                pnl_usd=0.0,
            )
            trades.append(rec)
            trade_log.append(
                {
                    "trade_id": rec.trade_id,
                    "bar_index": rec.bar_index,
                    "timestamp": c2.ts.isoformat(),
                    "direction": rec.direction,
                    "entry_price": rec.entry_price,
                    "stop_loss": rec.stop_loss,
                    "take_profit": rec.take_profit,
                    "bar_spread": rec.bar_spread,
                    "outcome": rec.outcome,
                    "pnl_points": rec.pnl_points,
                    "lot_size": rec.lot_size,
                    "pnl_usd": rec.pnl_usd,
                }
            )
            continue

        pending = {
            "direction": direction,
            "trigger_price": trigger_price,
            "stop_loss": stop_loss,
            "expires_at": i + 3,
        }

    executed = [t for t in trades if t.outcome in {"WIN", "LOSS"}]
    wins = sum(1 for t in executed if t.outcome == "WIN")
    losses = sum(1 for t in executed if t.outcome == "LOSS")
    win_rate = wins / len(executed) if executed else 0.0
    gross_wins = sum(t.pnl_usd for t in executed if t.outcome == "WIN")
    gross_losses = abs(sum(t.pnl_usd for t in executed if t.outcome == "LOSS"))
    net_pnl = sum(t.pnl_usd for t in executed)
    expectancy = net_pnl / len(executed) if executed else 0.0
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    max_dd_pct = (max_drawdown_usd / account_equity * 100) if account_equity > 0 else 0.0
    default_sl_pts = float(STRATEGY_ARCHETYPES["sma_18_2candle_breakout"]["sl_distance_points"])
    fallback_net_rr = (default_sl_pts * rr_target - total_cost_points) / (
        default_sl_pts + total_cost_points
    )
    avg_net_rr = sum(net_rr_samples) / len(net_rr_samples) if net_rr_samples else fallback_net_rr
    executed_sl_pts = [
        float(t["sl_distance_points"])
        for t in trade_log
        if t.get("outcome") in {"WIN", "LOSS"} and t.get("sl_distance_points") is not None
    ]
    avg_sl_pts = sum(executed_sl_pts) / len(executed_sl_pts) if executed_sl_pts else default_sl_pts

    return BacktestMetrics(
        seed=seed,
        rr_target=rr_target,
        nominal_rr=rr_target,
        spread_points=spread_points,
        slippage_points=slippage_points,
        net_rr_after_costs=round(avg_net_rr, 4),
        total_signals=total_signals,
        spread_rejected_signals=spread_rejected,
        executed_trades=len(executed),
        wins=wins,
        losses=losses,
        win_rate=round(win_rate, 4),
        gross_pnl_usd=round(net_pnl, 2),
        net_pnl_usd=round(net_pnl, 2),
        expectancy_per_trade_usd=round(expectancy, 4),
        profit_factor=round(profit_factor, 4) if math.isfinite(profit_factor) else 999.99,
        max_drawdown_usd=round(max_drawdown_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        account_equity=account_equity,
        risk_pct=risk_pct,
        trade_log=trade_log,
        timeframe="5m",
        archetype="sma_18_2candle_breakout",
        session_window=resolved_session,
        pip_size=XAU_PIP_SIZE,
        spread_pips=round(price_to_pips(spread_points * XAU_POINT_SIZE), 4),
        slippage_pips=round(price_to_pips(slippage_points * XAU_POINT_SIZE), 4),
        avg_stop_pips=round(price_to_pips(avg_sl_pts * XAU_POINT_SIZE), 4),
    )


def _simulate_sma18_with_sensitivity(
    *,
    seed: int,
    rr_target: float,
    use_sma_exit: bool,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    params: dict[str, Any] | None,
    max_trades: int | None,
    session_window: str | None,
) -> BacktestMetrics:
    import pandas as pd

    from core.indicators import sma, swing_highs_lows

    extra = params or {}
    if "bars_5m" in extra:
        bars_5m = _parse_custom_5m_bars(extra["bars_5m"], spread_points)
    else:
        bars_5m = load_xau_bars(
            timeframe="5m",
            lookback_months=int(extra.get("lookback_months", DEFAULT_LOOKBACK_MONTHS)),
            parquet_path=extra.get("parquet_path"),
            seed=seed,
            spread_points=spread_points,
            base_price=float(extra.get("base_price", 3500.0)),
            trading_days=int(extra["trading_days"]) if "trading_days" in extra else None,
        )

    df = pd.DataFrame(
        {
            "ts": [b.ts for b in bars_5m],
            "open": [b.open for b in bars_5m],
            "high": [b.high for b in bars_5m],
            "low": [b.low for b in bars_5m],
            "close": [b.close for b in bars_5m],
            "volume": [b.volume for b in bars_5m],
        }
    )
    sma_period = int(extra.get("sma_period", 18))
    swing_lookback = int(extra.get("swing_lookback", 5))
    sma18_values = sma(df["close"], sma_period).tolist()
    swings = swing_highs_lows(df, lookback=swing_lookback)
    last_swing_high = swings["last_swing_high"].tolist()
    last_swing_low = swings["last_swing_low"].tolist()

    shared = {
        "bars_5m": bars_5m,
        "sma18_values": sma18_values,
        "last_swing_high": last_swing_high,
        "last_swing_low": last_swing_low,
        "seed": seed,
        "rr_target": rr_target,
        "use_sma_exit": use_sma_exit,
        "spread_points": spread_points,
        "account_equity": account_equity,
        "risk_pct": risk_pct,
        "max_spread_points": max_spread_points,
        "max_trades": max_trades,
        "session_window": session_window,
    }
    baseline = _simulate_sma18_single_run(slippage_points=slippage_points, **shared)
    stressed = _simulate_sma18_single_run(slippage_points=slippage_points * 1.5, **shared)
    severe = _simulate_sma18_single_run(slippage_points=slippage_points * 2.0, **shared)

    sensitivity = {
        "baseline_slippage_points": round(slippage_points, 4),
        "stressed_slippage_points": round(slippage_points * 1.5, 4),
        "severe_slippage_points": round(slippage_points * 2.0, 4),
        "pf_1x": baseline.profit_factor,
        "pf_1_5x": stressed.profit_factor,
        "pf_2x": severe.profit_factor,
        "exp_1x": baseline.expectancy_per_trade_usd,
        "exp_1_5x": stressed.expectancy_per_trade_usd,
        "exp_2x": severe.expectancy_per_trade_usd,
        "net_pnl_1x": baseline.net_pnl_usd,
        "net_pnl_1_5x": stressed.net_pnl_usd,
        "net_pnl_2x": severe.net_pnl_usd,
    }
    return BacktestMetrics(
        seed=baseline.seed,
        rr_target=baseline.rr_target,
        nominal_rr=baseline.nominal_rr,
        spread_points=baseline.spread_points,
        slippage_points=baseline.slippage_points,
        net_rr_after_costs=baseline.net_rr_after_costs,
        total_signals=baseline.total_signals,
        spread_rejected_signals=baseline.spread_rejected_signals,
        executed_trades=baseline.executed_trades,
        wins=baseline.wins,
        losses=baseline.losses,
        win_rate=baseline.win_rate,
        gross_pnl_usd=baseline.gross_pnl_usd,
        net_pnl_usd=baseline.net_pnl_usd,
        expectancy_per_trade_usd=baseline.expectancy_per_trade_usd,
        profit_factor=baseline.profit_factor,
        max_drawdown_usd=baseline.max_drawdown_usd,
        max_drawdown_pct=baseline.max_drawdown_pct,
        account_equity=baseline.account_equity,
        risk_pct=baseline.risk_pct,
        trade_log=baseline.trade_log,
        slippage_sensitivity=sensitivity,
        timeframe=baseline.timeframe,
        archetype=baseline.archetype,
        session_window=baseline.session_window,
        pip_size=baseline.pip_size,
        spread_pips=baseline.spread_pips,
        slippage_pips=baseline.slippage_pips,
        avg_stop_pips=baseline.avg_stop_pips,
    )


def _compute_audit_hash(payload: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 audit hash for Veritas QA verification."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _detect_fvg(
    b0: _OhlcBar,
    b1: _OhlcBar,
    b2: _OhlcBar,
) -> tuple[str, float, float] | None:
    """Detect a 3-candle Fair Value Gap: returns ('BULL'|'BEAR', bottom, top) or None."""
    if b0.high < b2.low:
        return ("BULL", b0.high, b2.low)
    if b0.low > b2.high:
        return ("BEAR", b2.high, b0.low)
    return None


def _simulate_ny_po3_single_run(
    *,
    bars_5m: Sequence[_OhlcBar],
    bars_15m: Sequence[_OhlcBar],
    atr_15m: Sequence[float],
    seed: int,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    max_trades: int | None,
    session_window: str | None,
) -> BacktestMetrics:
    """Simulate STRAT_PO3_15M_IFVG_V1 (ny_po3_ifvg) across real 5m+15m OHLC bars."""
    resolved_session = session_window or str(
        STRATEGY_ARCHETYPES["ny_po3_ifvg"]["session_window"]
    )
    max_risk_usd = account_equity * (risk_pct / 100.0)
    point_size_usd = XAU_POINT_SIZE
    point_value_per_lot = 1.0
    total_cost_points = spread_points + slippage_points

    trades: list[TradeRecord] = []
    trade_log: list[dict[str, Any]] = []
    net_rr_samples: list[float] = []
    peak_equity = account_equity
    current_equity = account_equity
    max_drawdown_usd = 0.0
    total_signals = 0
    spread_rejected = 0
    executed_count = 0

    open_pos: dict[str, Any] | None = None

    def _record_close(
        *,
        pos: dict[str, Any],
        bar_idx: int,
        bar: _OhlcBar,
        raw_pnl_points: float,
        exit_reason: str,
    ) -> None:
        nonlocal current_equity, peak_equity, max_drawdown_usd, executed_count
        pnl_points = raw_pnl_points - total_cost_points
        outcome = "WIN" if pnl_points > 0 else "LOSS"
        lot_size = float(pos["lot_size"])
        pnl_usd = round(pnl_points * lot_size * point_value_per_lot, 2)
        current_equity += pnl_usd
        peak_equity = max(peak_equity, current_equity)
        max_drawdown_usd = max(max_drawdown_usd, peak_equity - current_equity)

        sl_pts = float(pos["sl_distance_points"])
        tp_pts = sl_pts * rr_target
        eff_sl = sl_pts + total_cost_points
        eff_tp = tp_pts - total_cost_points
        if eff_sl > 0:
            net_rr_samples.append(eff_tp / eff_sl)

        rec = TradeRecord(
            trade_id=len(trades) + 1,
            bar_index=bar_idx,
            direction=str(pos["direction"]),
            entry_price=round(float(pos["entry_price"]), 2),
            stop_loss=round(float(pos["stop_loss"]), 2),
            take_profit=round(float(pos["take_profit"]), 2),
            bar_spread=round(bar.spread, 2),
            outcome=outcome,
            pnl_points=round(pnl_points, 4),
            lot_size=lot_size,
            pnl_usd=pnl_usd,
        )
        trades.append(rec)
        trade_log.append(
            {
                "trade_id": rec.trade_id,
                "bar_index": rec.bar_index,
                "timestamp": bar.ts.isoformat(),
                "direction": rec.direction,
                "entry_price": rec.entry_price,
                "stop_loss": rec.stop_loss,
                "take_profit": rec.take_profit,
                "bar_spread": rec.bar_spread,
                "outcome": rec.outcome,
                "exit_reason": exit_reason,
                "sl_distance_points": round(sl_pts, 4),
                "pnl_points": rec.pnl_points,
                "lot_size": rec.lot_size,
                "pnl_usd": rec.pnl_usd,
            }
        )
        executed_count += 1

    # Zero-lookahead 15m FVG & ATR state
    idx_15 = 0
    n_15 = len(bars_15m)
    cur_atr_15m = 0.0
    unmitigated_15m_bull: list[tuple[float, float]] = []
    unmitigated_15m_bear: list[tuple[float, float]] = []

    # 5m FVG state (for IFVG inversion triggers)
    active_5m_bull: list[tuple[float, float]] = []
    active_5m_bear: list[tuple[float, float]] = []

    # NY session state machine
    cur_ny_date = None
    accum_open: float | None = None
    accum_close: float | None = None
    accum_high = -math.inf
    accum_low = math.inf
    bias_locked = False
    bias: str | None = None
    accum_valid = False
    swept_range = False
    tapped_15m_fvg = False
    sweep_extreme: float | None = None
    traded_today = False

    for i, bar in enumerate(bars_5m):
        if max_trades is not None and executed_count >= max_trades:
            break

        # Advance closed 15m bars up to current 5m bar open timestamp (zero lookahead)
        while idx_15 < n_15 and (bars_15m[idx_15].ts + timedelta(minutes=15)) <= bar.ts:
            b15 = bars_15m[idx_15]
            cur_atr_15m = atr_15m[idx_15] if idx_15 < len(atr_15m) else cur_atr_15m
            unmitigated_15m_bull = [
                (lo, hi) for lo, hi in unmitigated_15m_bull if b15.close >= lo
            ]
            unmitigated_15m_bear = [
                (lo, hi) for lo, hi in unmitigated_15m_bear if b15.close <= hi
            ]
            if idx_15 >= 2:
                fvg15 = _detect_fvg(bars_15m[idx_15 - 2], bars_15m[idx_15 - 1], b15)
                if fvg15 is not None:
                    kind, f_lo, f_hi = fvg15
                    if kind == "BULL":
                        unmitigated_15m_bull.append((f_lo, f_hi))
                        if len(unmitigated_15m_bull) > 64:
                            unmitigated_15m_bull = unmitigated_15m_bull[-64:]
                    else:
                        unmitigated_15m_bear.append((f_lo, f_hi))
                        if len(unmitigated_15m_bear) > 64:
                            unmitigated_15m_bear = unmitigated_15m_bear[-64:]
            idx_15 += 1

        utc_minute = bar.ts.hour * 60 + bar.ts.minute

        # Manage open position (SL/TP or hard 20:45 UTC flatten)
        if open_pos is not None:
            is_flat_cutoff = utc_minute >= (20 * 60 + 45) or bar.ts.date() > open_pos["date"]
            direction = str(open_pos["direction"])
            sl = float(open_pos["stop_loss"])
            tp = float(open_pos["take_profit"])
            sl_pts = float(open_pos["sl_distance_points"])
            tp_pts = sl_pts * rr_target

            if is_flat_cutoff:
                raw_pts = (
                    (bar.close - float(open_pos["entry_price"])) / point_size_usd
                    if direction == "LONG"
                    else (float(open_pos["entry_price"]) - bar.close) / point_size_usd
                )
                _record_close(
                    pos=open_pos,
                    bar_idx=i,
                    bar=bar,
                    raw_pnl_points=raw_pts,
                    exit_reason="FLAT_CUTOFF_2045",
                )
                open_pos = None
            elif direction == "LONG":
                if bar.low <= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif bar.high >= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None
            else:
                if bar.high >= sl:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=-sl_pts,
                        exit_reason="SL",
                    )
                    open_pos = None
                elif bar.low <= tp:
                    _record_close(
                        pos=open_pos,
                        bar_idx=i,
                        bar=bar,
                        raw_pnl_points=tp_pts,
                        exit_reason="TP",
                    )
                    open_pos = None

        ts_ny = bar.ts.astimezone(NY_TZ)
        ny_date = ts_ny.date()
        ny_min = ts_ny.hour * 60 + ts_ny.minute

        if ny_date != cur_ny_date:
            cur_ny_date = ny_date
            accum_open = None
            accum_close = None
            accum_high = -math.inf
            accum_low = math.inf
            bias_locked = False
            bias = None
            accum_valid = False
            swept_range = False
            tapped_15m_fvg = False
            sweep_extreme = None
            traded_today = False
            active_5m_bull = []
            active_5m_bear = []

        # Phase 1: 09:00-10:00 NY accumulation range
        if 9 * 60 <= ny_min < 10 * 60:
            if accum_open is None:
                accum_open = bar.open
            accum_close = bar.close
            accum_high = max(accum_high, bar.high)
            accum_low = min(accum_low, bar.low)
        elif ny_min >= 10 * 60 and not bias_locked and accum_open is not None:
            bias_locked = True
            bias = "LONG" if (accum_close or accum_open) >= accum_open else "SHORT"
            accum_range = accum_high - accum_low
            accum_valid = (
                cur_atr_15m > 0
                and accum_range > 0
                and accum_range <= 0.60 * cur_atr_15m
            )

        # Phase 2: 10:00-12:00 NY manipulation sweep into 15m FVG + 5m IFVG entry
        if (
            10 * 60 <= ny_min < 12 * 60
            and bias_locked
            and accum_valid
            and not traded_today
            and open_pos is None
        ):
            if bias == "LONG":
                if bar.low < accum_low:
                    swept_range = True
                    sweep_extreme = (
                        bar.low if sweep_extreme is None else min(sweep_extreme, bar.low)
                    )
                if swept_range and not tapped_15m_fvg:
                    if any(
                        bar.low <= f_hi and bar.high >= f_lo
                        for f_lo, f_hi in unmitigated_15m_bull
                    ):
                        tapped_15m_fvg = True
                if swept_range and tapped_15m_fvg and sweep_extreme is not None:
                    if bar.close > bar.open and any(
                        bar.close > f_hi for _f_lo, f_hi in active_5m_bear
                    ):
                        total_signals += 1
                        traded_today = True
                        if bar.spread > max_spread_points:
                            spread_rejected += 1
                            rec = TradeRecord(
                                trade_id=len(trades) + 1,
                                bar_index=i,
                                direction="NONE",
                                entry_price=round(bar.close, 2),
                                stop_loss=0.0,
                                take_profit=0.0,
                                bar_spread=round(bar.spread, 2),
                                outcome="SPREAD_REJECTED",
                                pnl_points=0.0,
                                lot_size=0.0,
                                pnl_usd=0.0,
                            )
                            trades.append(rec)
                            trade_log.append(
                                {
                                    "trade_id": rec.trade_id,
                                    "bar_index": rec.bar_index,
                                    "timestamp": bar.ts.isoformat(),
                                    "direction": rec.direction,
                                    "entry_price": rec.entry_price,
                                    "stop_loss": rec.stop_loss,
                                    "take_profit": rec.take_profit,
                                    "bar_spread": rec.bar_spread,
                                    "outcome": rec.outcome,
                                    "pnl_points": rec.pnl_points,
                                    "lot_size": rec.lot_size,
                                    "pnl_usd": rec.pnl_usd,
                                }
                            )
                        else:
                            entry_price = bar.close
                            raw_sl = sweep_extreme - 5.0 * point_size_usd
                            sl_pts = max(30.0, (entry_price - raw_sl) / point_size_usd)
                            sl = entry_price - sl_pts * point_size_usd
                            tp = entry_price + (sl_pts * rr_target) * point_size_usd
                            raw_lot = (
                                max_risk_usd / (sl_pts * point_value_per_lot)
                                if sl_pts > 0
                                else 0.01
                            )
                            lot_size = max(0.01, math.floor(raw_lot * 100) / 100.0)
                            open_pos = {
                                "direction": "LONG",
                                "entry_price": entry_price,
                                "stop_loss": sl,
                                "take_profit": tp,
                                "sl_distance_points": sl_pts,
                                "lot_size": lot_size,
                                "date": bar.ts.date(),
                            }
            elif bias == "SHORT":
                if bar.high > accum_high:
                    swept_range = True
                    sweep_extreme = (
                        bar.high if sweep_extreme is None else max(sweep_extreme, bar.high)
                    )
                if swept_range and not tapped_15m_fvg:
                    if any(
                        bar.low <= f_hi and bar.high >= f_lo
                        for f_lo, f_hi in unmitigated_15m_bear
                    ):
                        tapped_15m_fvg = True
                if swept_range and tapped_15m_fvg and sweep_extreme is not None:
                    if bar.close < bar.open and any(
                        bar.close < f_lo for f_lo, _f_hi in active_5m_bull
                    ):
                        total_signals += 1
                        traded_today = True
                        if bar.spread > max_spread_points:
                            spread_rejected += 1
                            rec = TradeRecord(
                                trade_id=len(trades) + 1,
                                bar_index=i,
                                direction="NONE",
                                entry_price=round(bar.close, 2),
                                stop_loss=0.0,
                                take_profit=0.0,
                                bar_spread=round(bar.spread, 2),
                                outcome="SPREAD_REJECTED",
                                pnl_points=0.0,
                                lot_size=0.0,
                                pnl_usd=0.0,
                            )
                            trades.append(rec)
                            trade_log.append(
                                {
                                    "trade_id": rec.trade_id,
                                    "bar_index": rec.bar_index,
                                    "timestamp": bar.ts.isoformat(),
                                    "direction": rec.direction,
                                    "entry_price": rec.entry_price,
                                    "stop_loss": rec.stop_loss,
                                    "take_profit": rec.take_profit,
                                    "bar_spread": rec.bar_spread,
                                    "outcome": rec.outcome,
                                    "pnl_points": rec.pnl_points,
                                    "lot_size": rec.lot_size,
                                    "pnl_usd": rec.pnl_usd,
                                }
                            )
                        else:
                            entry_price = bar.close
                            raw_sl = sweep_extreme + 5.0 * point_size_usd
                            sl_pts = max(30.0, (raw_sl - entry_price) / point_size_usd)
                            sl = entry_price + sl_pts * point_size_usd
                            tp = entry_price - (sl_pts * rr_target) * point_size_usd
                            raw_lot = (
                                max_risk_usd / (sl_pts * point_value_per_lot)
                                if sl_pts > 0
                                else 0.01
                            )
                            lot_size = max(0.01, math.floor(raw_lot * 100) / 100.0)
                            open_pos = {
                                "direction": "SHORT",
                                "entry_price": entry_price,
                                "stop_loss": sl,
                                "take_profit": tp,
                                "sl_distance_points": sl_pts,
                                "lot_size": lot_size,
                                "date": bar.ts.date(),
                            }

        # Update 5m FVGs after bar close (zero lookahead for subsequent bars)
        active_5m_bull = [(lo, hi) for lo, hi in active_5m_bull if bar.close >= lo]
        active_5m_bear = [(lo, hi) for lo, hi in active_5m_bear if bar.close <= hi]
        if i >= 2:
            fvg5 = _detect_fvg(bars_5m[i - 2], bars_5m[i - 1], bar)
            if fvg5 is not None:
                kind5, f5_lo, f5_hi = fvg5
                if kind5 == "BULL":
                    active_5m_bull.append((f5_lo, f5_hi))
                    if len(active_5m_bull) > 32:
                        active_5m_bull = active_5m_bull[-32:]
                else:
                    active_5m_bear.append((f5_lo, f5_hi))
                    if len(active_5m_bear) > 32:
                        active_5m_bear = active_5m_bear[-32:]

    executed = [t for t in trades if t.outcome in {"WIN", "LOSS"}]
    wins = sum(1 for t in executed if t.outcome == "WIN")
    losses = sum(1 for t in executed if t.outcome == "LOSS")
    win_rate = wins / len(executed) if executed else 0.0
    gross_wins = sum(t.pnl_usd for t in executed if t.outcome == "WIN")
    gross_losses = abs(sum(t.pnl_usd for t in executed if t.outcome == "LOSS"))
    net_pnl = sum(t.pnl_usd for t in executed)
    expectancy = net_pnl / len(executed) if executed else 0.0
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    max_dd_pct = (max_drawdown_usd / account_equity * 100) if account_equity > 0 else 0.0
    default_sl_pts = float(STRATEGY_ARCHETYPES["ny_po3_ifvg"]["sl_distance_points"])
    fallback_net_rr = (default_sl_pts * rr_target - total_cost_points) / (
        default_sl_pts + total_cost_points
    )
    avg_net_rr = sum(net_rr_samples) / len(net_rr_samples) if net_rr_samples else fallback_net_rr
    executed_sl_pts = [
        float(t["sl_distance_points"])
        for t in trade_log
        if t.get("outcome") in {"WIN", "LOSS"} and t.get("sl_distance_points") is not None
    ]
    avg_sl_pts = sum(executed_sl_pts) / len(executed_sl_pts) if executed_sl_pts else default_sl_pts
    pf_val = round(profit_factor, 4) if math.isfinite(profit_factor) else 999.99

    audit_hash = _compute_audit_hash(
        {
            "archetype": "ny_po3_ifvg",
            "timeframe": "5m+15m",
            "seed": seed,
            "rr_target": rr_target,
            "spread_points": spread_points,
            "slippage_points": slippage_points,
            "executed_trades": len(executed),
            "wins": wins,
            "losses": losses,
            "net_pnl_usd": round(net_pnl, 2),
            "profit_factor": pf_val,
            "max_drawdown_usd": round(max_drawdown_usd, 2),
            "trade_log": trade_log,
        }
    )

    return BacktestMetrics(
        seed=seed,
        rr_target=rr_target,
        nominal_rr=rr_target,
        spread_points=spread_points,
        slippage_points=slippage_points,
        net_rr_after_costs=round(avg_net_rr, 4),
        total_signals=total_signals,
        spread_rejected_signals=spread_rejected,
        executed_trades=len(executed),
        wins=wins,
        losses=losses,
        win_rate=round(win_rate, 4),
        gross_pnl_usd=round(net_pnl, 2),
        net_pnl_usd=round(net_pnl, 2),
        expectancy_per_trade_usd=round(expectancy, 4),
        profit_factor=pf_val,
        max_drawdown_usd=round(max_drawdown_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        account_equity=account_equity,
        risk_pct=risk_pct,
        trade_log=trade_log,
        timeframe="5m+15m",
        archetype="ny_po3_ifvg",
        session_window=resolved_session,
        pip_size=XAU_PIP_SIZE,
        spread_pips=round(price_to_pips(spread_points * XAU_POINT_SIZE), 4),
        slippage_pips=round(price_to_pips(slippage_points * XAU_POINT_SIZE), 4),
        avg_stop_pips=round(price_to_pips(avg_sl_pts * XAU_POINT_SIZE), 4),
        audit_hash=audit_hash,
    )


def _simulate_ny_po3_with_sensitivity(
    *,
    seed: int,
    rr_target: float,
    spread_points: float,
    slippage_points: float,
    account_equity: float,
    risk_pct: float,
    max_spread_points: float,
    params: dict[str, Any] | None,
    max_trades: int | None,
    session_window: str | None,
) -> BacktestMetrics:
    """Run real-bar ny_po3_ifvg simulation with 1.0x/1.5x/2.0x slippage sensitivity."""
    extra = params or {}
    lookback_months = int(extra.get("lookback_months", DEFAULT_LOOKBACK_MONTHS))
    base_price = float(extra.get("base_price", 3500.0))
    trading_days = int(extra["trading_days"]) if "trading_days" in extra else None

    if "bars_5m" in extra:
        bars_5m = _parse_custom_5m_bars(extra["bars_5m"], spread_points)
    else:
        bars_5m = load_xau_bars(
            timeframe="5m",
            lookback_months=lookback_months,
            parquet_path=extra.get("parquet_path_5m") or extra.get("parquet_path"),
            seed=seed,
            spread_points=spread_points,
            base_price=base_price,
            trading_days=trading_days,
        )

    if "bars_15m" in extra:
        bars_15m = _parse_custom_5m_bars(extra["bars_15m"], spread_points)
    elif "bars_5m" in extra:
        bars_15m, _ = _aggregate_15m_bars(bars_5m)
    else:
        bars_15m = load_xau_bars(
            timeframe="15m",
            lookback_months=lookback_months,
            parquet_path=extra.get("parquet_path_15m"),
            seed=seed,
            spread_points=spread_points,
            base_price=base_price,
            trading_days=trading_days,
        )

    atr_15m = _compute_atr(bars_15m, period=14)
    shared = {
        "bars_5m": bars_5m,
        "bars_15m": bars_15m,
        "atr_15m": atr_15m,
        "seed": seed,
        "rr_target": rr_target,
        "spread_points": spread_points,
        "account_equity": account_equity,
        "risk_pct": risk_pct,
        "max_spread_points": max_spread_points,
        "max_trades": max_trades,
        "session_window": session_window,
    }
    baseline = _simulate_ny_po3_single_run(slippage_points=slippage_points, **shared)
    stressed = _simulate_ny_po3_single_run(slippage_points=slippage_points * 1.5, **shared)
    severe = _simulate_ny_po3_single_run(slippage_points=slippage_points * 2.0, **shared)

    sensitivity = {
        "baseline_slippage_points": round(slippage_points, 4),
        "stressed_slippage_points": round(slippage_points * 1.5, 4),
        "severe_slippage_points": round(slippage_points * 2.0, 4),
        "pf_1x": baseline.profit_factor,
        "pf_1_5x": stressed.profit_factor,
        "pf_2x": severe.profit_factor,
        "exp_1x": baseline.expectancy_per_trade_usd,
        "exp_1_5x": stressed.expectancy_per_trade_usd,
        "exp_2x": severe.expectancy_per_trade_usd,
        "net_pnl_1x": baseline.net_pnl_usd,
        "net_pnl_1_5x": stressed.net_pnl_usd,
        "net_pnl_2x": severe.net_pnl_usd,
    }
    return BacktestMetrics(
        seed=baseline.seed,
        rr_target=baseline.rr_target,
        nominal_rr=baseline.nominal_rr,
        spread_points=baseline.spread_points,
        slippage_points=baseline.slippage_points,
        net_rr_after_costs=baseline.net_rr_after_costs,
        total_signals=baseline.total_signals,
        spread_rejected_signals=baseline.spread_rejected_signals,
        executed_trades=baseline.executed_trades,
        wins=baseline.wins,
        losses=baseline.losses,
        win_rate=baseline.win_rate,
        gross_pnl_usd=baseline.gross_pnl_usd,
        net_pnl_usd=baseline.net_pnl_usd,
        expectancy_per_trade_usd=baseline.expectancy_per_trade_usd,
        profit_factor=baseline.profit_factor,
        max_drawdown_usd=baseline.max_drawdown_usd,
        max_drawdown_pct=baseline.max_drawdown_pct,
        account_equity=baseline.account_equity,
        risk_pct=baseline.risk_pct,
        trade_log=baseline.trade_log,
        slippage_sensitivity=sensitivity,
        timeframe=baseline.timeframe,
        archetype=baseline.archetype,
        session_window=baseline.session_window,
        pip_size=baseline.pip_size,
        spread_pips=baseline.spread_pips,
        slippage_pips=baseline.slippage_pips,
        avg_stop_pips=baseline.avg_stop_pips,
        audit_hash=baseline.audit_hash,
    )


def simulate_xau_rr_strategy(
    *,
    seed: int,
    rr_target: float | None = None,
    spread_points: float = DEFAULT_SPREAD_POINTS,
    slippage_points: float = DEFAULT_SLIPPAGE_POINTS,
    num_bars: int = DEFAULT_NUM_BARS,
    account_equity: float = DEFAULT_ACCOUNT_EQUITY,
    risk_pct: float = DEFAULT_RISK_PCT,
    max_spread_points: float = MAX_SPREAD_POINTS,
    params: dict[str, Any] | None = None,
    timeframe: str = DEFAULT_TIMEFRAME,
    max_trades: int | None = None,
    archetype: str | None = None,
    session_window: str | None = None,
) -> BacktestMetrics:
    """Run a deterministic seeded XAU bar simulation with 3-tier slippage sensitivity.

    Evaluates baseline (1.0x), stressed (1.5x), and severe (2.0x) slippage tiers.
    Identical inputs produce bit-for-bit identical results across all platforms.
    """
    normalized_arch = _normalize_archetype(archetype) if archetype is not None else None
    resolved_rr = (
        float(rr_target)
        if rr_target is not None
        else float(STRATEGY_ARCHETYPES[normalized_arch]["default_rr"])
        if normalized_arch is not None
        else 2.0
    )
    _validate_params(
        rr_target=resolved_rr,
        spread_points=spread_points,
        slippage_points=slippage_points,
        archetype=normalized_arch,
    )
    _normalize_timeframe(timeframe)
    if max_trades is not None and max_trades < 1:
        raise ValueError(f"max_trades must be >= 1 when specified, got {max_trades}.")

    if normalized_arch == "ny_po3_ifvg":
        return _simulate_ny_po3_with_sensitivity(
            seed=seed,
            rr_target=resolved_rr,
            spread_points=spread_points,
            slippage_points=slippage_points,
            account_equity=account_equity,
            risk_pct=risk_pct,
            max_spread_points=max_spread_points,
            params=params,
            max_trades=max_trades,
            session_window=session_window,
        )

    if normalized_arch == "three_candle_breakout":
        return _simulate_three_candle_with_sensitivity(
            seed=seed,
            rr_target=resolved_rr,
            spread_points=spread_points,
            slippage_points=slippage_points,
            account_equity=account_equity,
            risk_pct=risk_pct,
            max_spread_points=max_spread_points,
            params=params,
            max_trades=max_trades,
            session_window=session_window,
        )

    if normalized_arch == "volume_profile_va":
        return _simulate_volume_profile_va_with_sensitivity(
            seed=seed,
            rr_target=resolved_rr,
            spread_points=spread_points,
            slippage_points=slippage_points,
            account_equity=account_equity,
            risk_pct=risk_pct,
            max_spread_points=max_spread_points,
            params=params,
            max_trades=max_trades,
            session_window=session_window,
        )

    if normalized_arch == "sma_18_2candle_breakout":
        extra = params or {}
        if "exit_mode" in extra:
            use_sma_exit = str(extra["exit_mode"]).strip().lower() == "sma_cross"
        else:
            use_sma_exit = rr_target is None
        return _simulate_sma18_with_sensitivity(
            seed=seed,
            rr_target=resolved_rr,
            use_sma_exit=use_sma_exit,
            spread_points=spread_points,
            slippage_points=slippage_points,
            account_equity=account_equity,
            risk_pct=risk_pct,
            max_spread_points=max_spread_points,
            params=params,
            max_trades=max_trades,
            session_window=session_window,
        )

    common_kwargs: dict[str, Any] = {
        "seed": seed,
        "rr_target": resolved_rr,
        "spread_points": spread_points,
        "num_bars": num_bars,
        "account_equity": account_equity,
        "risk_pct": risk_pct,
        "max_spread_points": max_spread_points,
        "params": params,
        "timeframe": timeframe,
        "max_trades": max_trades,
        "archetype": normalized_arch,
        "session_window": session_window,
    }
    baseline = _simulate_single_run(slippage_points=slippage_points, **common_kwargs)
    stressed = _simulate_single_run(slippage_points=slippage_points * 1.5, **common_kwargs)
    severe = _simulate_single_run(slippage_points=slippage_points * 2.0, **common_kwargs)

    sensitivity = {
        "baseline_slippage_points": round(slippage_points, 4),
        "stressed_slippage_points": round(slippage_points * 1.5, 4),
        "severe_slippage_points": round(slippage_points * 2.0, 4),
        "pf_1x": baseline.profit_factor,
        "pf_1_5x": stressed.profit_factor,
        "pf_2x": severe.profit_factor,
        "exp_1x": baseline.expectancy_per_trade_usd,
        "exp_1_5x": stressed.expectancy_per_trade_usd,
        "exp_2x": severe.expectancy_per_trade_usd,
    }
    return BacktestMetrics(
        seed=baseline.seed,
        rr_target=baseline.rr_target,
        nominal_rr=baseline.nominal_rr,
        spread_points=baseline.spread_points,
        slippage_points=baseline.slippage_points,
        net_rr_after_costs=baseline.net_rr_after_costs,
        total_signals=baseline.total_signals,
        spread_rejected_signals=baseline.spread_rejected_signals,
        executed_trades=baseline.executed_trades,
        wins=baseline.wins,
        losses=baseline.losses,
        win_rate=baseline.win_rate,
        gross_pnl_usd=baseline.gross_pnl_usd,
        net_pnl_usd=baseline.net_pnl_usd,
        expectancy_per_trade_usd=baseline.expectancy_per_trade_usd,
        profit_factor=baseline.profit_factor,
        max_drawdown_usd=baseline.max_drawdown_usd,
        max_drawdown_pct=baseline.max_drawdown_pct,
        account_equity=baseline.account_equity,
        risk_pct=baseline.risk_pct,
        trade_log=baseline.trade_log,
        timeframe=baseline.timeframe,
        archetype=baseline.archetype,
        session_window=baseline.session_window,
        slippage_sensitivity=sensitivity,
        pip_size=baseline.pip_size,
        spread_pips=baseline.spread_pips,
        slippage_pips=baseline.slippage_pips,
        avg_stop_pips=baseline.avg_stop_pips,
    )


def _build_comparison_table(results: dict[str, BacktestMetrics]) -> str:
    """Format a compact comparison table across R:R tiers."""
    header = (
        f"{'R:R':>6} │ {'WinRate':>8} │ {'NomR:R':>7} │ {'NetR:R':>7} │ "
        f"{'Expect$':>9} │ {'PF':>7} │ {'MaxDD%':>7} │ {'NetPnL$':>9} │ {'Trades':>6}"
    )
    separator = "─" * len(header)
    lines = [separator, header, separator]

    for key in sorted(results.keys(), key=lambda k: float(k)):
        m = results[key]
        lines.append(
            f"  1:{m.rr_target:.0f} │ {m.win_rate:>7.1%} │ {m.nominal_rr:>7.2f} │ "
            f"{m.net_rr_after_costs:>7.4f} │ {m.expectancy_per_trade_usd:>9.4f} │ "
            f"{m.profit_factor:>7.2f} │ {m.max_drawdown_pct:>6.2f}% │ "
            f"{m.net_pnl_usd:>9.2f} │ {m.executed_trades:>6}"
        )
    lines.append(separator)
    return "\n".join(lines)


def _seat4_validate_params(
    rr_targets: list[float],
    seed: int,
    spread_points: float,
    slippage_points: float,
) -> dict[str, Any]:
    """Seat #4 (Strategy & Risk Coordinator) validates parameter schema."""
    issues: list[str] = []

    for rr in rr_targets:
        if rr < MIN_RR_TARGET:
            issues.append(f"rr_target={rr} < {MIN_RR_TARGET} rejected")
        if rr not in ALLOWED_RR_TARGETS:
            issues.append(f"rr_target={rr} not in {sorted(ALLOWED_RR_TARGETS)}")

    if spread_points > MAX_SPREAD_POINTS:
        issues.append(f"spread_points={spread_points} > MAX={MAX_SPREAD_POINTS}")
    if spread_points < 0:
        issues.append(f"spread_points={spread_points} negative")
    if slippage_points < 0:
        issues.append(f"slippage_points={slippage_points} negative")

    # Charter baseline check: 4.0 and 5.0 must be in full sweeps
    charter_baselines = {4.0, 5.0}
    missing = charter_baselines - set(rr_targets)
    if missing and len(rr_targets) >= 3:
        issues.append(f"Charter baselines missing from full sweep: {sorted(missing)}")

    return {
        "seat": "4",
        "role": "Strategy & Risk Coordinator",
        "validated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "rr_targets": rr_targets,
        "spread_points": spread_points,
        "slippage_points": slippage_points,
        "max_spread_points": MAX_SPREAD_POINTS,
        "issues": issues,
        "passed": len(issues) == 0,
    }


def _seat4_validate_results(
    results: dict[str, BacktestMetrics],
    seed: int,
) -> dict[str, Any]:
    """Seat #4 sign-off: check reproducibility and positive net expectancy."""
    tier_validations: dict[str, dict[str, Any]] = {}
    all_pass = True

    for key, metrics in results.items():
        # Reproducibility check: re-run with same seed
        recheck = simulate_xau_rr_strategy(
            seed=seed,
            rr_target=metrics.rr_target,
            spread_points=metrics.spread_points,
            slippage_points=metrics.slippage_points,
        )
        deterministic = (
            recheck.wins == metrics.wins
            and recheck.losses == metrics.losses
            and recheck.net_pnl_usd == metrics.net_pnl_usd
            and recheck.win_rate == metrics.win_rate
        )
        has_positive_expectancy = metrics.expectancy_per_trade_usd > 0
        tier_pass = deterministic and has_positive_expectancy

        tier_validations[key] = {
            "rr_target": metrics.rr_target,
            "deterministic": deterministic,
            "positive_net_expectancy": has_positive_expectancy,
            "expectancy": metrics.expectancy_per_trade_usd,
            "passed": tier_pass,
        }
        if not tier_pass:
            all_pass = False

    return {
        "seat": "4",
        "role": "Strategy & Risk Coordinator",
        "sign_off_at": datetime.now(UTC).isoformat(),
        "tier_validations": tier_validations,
        "all_passed": all_pass,
    }


def _seat6_blind_qa(
    results: dict[str, BacktestMetrics],
    seat4_validation: dict[str, Any],
) -> dict[str, Any]:
    """Seat #6 Blind QA: schema completeness, spread/slippage accounting, overfitting check."""
    # Build proposal for blind QA (strip Seat #4/#5 attribution)
    summary_data: dict[str, Any] = {}
    for key, m in results.items():
        summary_data[key] = {
            "rr_target": m.rr_target,
            "nominal_rr": m.nominal_rr,
            "net_rr_after_costs": m.net_rr_after_costs,
            "spread_points": m.spread_points,
            "slippage_points": m.slippage_points,
            "pip_size": m.pip_size,
            "spread_pips": m.spread_pips,
            "slippage_pips": m.slippage_pips,
            "avg_stop_pips": m.avg_stop_pips,
            "win_rate": m.win_rate,
            "expectancy_per_trade_usd": m.expectancy_per_trade_usd,
            "profit_factor": m.profit_factor,
            "max_drawdown_pct": m.max_drawdown_pct,
            "executed_trades": m.executed_trades,
            "spread_rejected_signals": m.spread_rejected_signals,
            "timeframe": m.timeframe,
            **({"audit_hash": m.audit_hash} if m.audit_hash else {}),
        }

    proposal: dict[str, Any] = {
        "task_title": "XAU/USD R:R Batch Backtest Results",
        "task_brief": "Deterministic seeded backtest across multiple R:R tiers",
        "results_summary": summary_data,
    }

    packet, _prompt = build_blind_audit_packet(
        proposal,
        constraints_to_check=[
            "All R:R tiers must include explicit spread_points, slippage_points, "
            "seed, nominal_rr, and net_rr_after_costs fields.",
            "Spread ceiling must be <= 30.0 points per Charter guardrails.",
            "Simulation must be deterministic (identical seed => identical results).",
            "No overfitting: results derived from seeded random, not curve-fitted.",
            "Positive net expectancy required for promotion.",
        ],
    )

    # Schema completeness check
    required_fields = {
        "spread_points", "slippage_points", "nominal_rr",
        "net_rr_after_costs", "win_rate", "expectancy_per_trade_usd",
    }
    schema_issues: list[str] = []
    for key, tier_data in summary_data.items():
        missing = required_fields - set(tier_data.keys())
        if missing:
            schema_issues.append(f"Tier {key} missing fields: {sorted(missing)}")

    # Spread/slippage accounting check
    cost_issues: list[str] = []
    for key, m in results.items():
        if m.spread_points > MAX_SPREAD_POINTS:
            cost_issues.append(f"Tier {key}: spread {m.spread_points} > {MAX_SPREAD_POINTS}")
        if m.slippage_points < 0:
            cost_issues.append(f"Tier {key}: negative slippage {m.slippage_points}")
        if m.net_rr_after_costs >= m.nominal_rr:
            cost_issues.append(
                f"Tier {key}: net_rr ({m.net_rr_after_costs}) >= nominal_rr ({m.nominal_rr}) "
                f"— costs not reflected"
            )

    # Overfitting check: win rates should not be suspiciously high
    overfitting_issues: list[str] = []
    for key, m in results.items():
        if m.win_rate > 0.85:
            overfitting_issues.append(
                f"Tier {key}: win_rate={m.win_rate:.2%} suspiciously high"
            )

    # Positive net expectancy for promotion
    expectancy_issues: list[str] = []
    for key, m in results.items():
        if m.expectancy_per_trade_usd <= 0:
            expectancy_issues.append(
                f"Tier {key}: non-positive expectancy {m.expectancy_per_trade_usd}"
            )

    all_issues = schema_issues + cost_issues + overfitting_issues + expectancy_issues
    passed = len(all_issues) == 0

    return {
        "seat": "6",
        "role": "QA & Compliance Auditor",
        "qa_at": datetime.now(UTC).isoformat(),
        "blind_packet_spec_length": len(packet.proposal_spec),
        "schema_completeness": {"issues": schema_issues, "passed": len(schema_issues) == 0},
        "spread_slippage_accounting": {"issues": cost_issues, "passed": len(cost_issues) == 0},
        "overfitting_check": {
            "issues": overfitting_issues,
            "passed": len(overfitting_issues) == 0,
        },
        "expectancy_check": {
            "issues": expectancy_issues,
            "passed": len(expectancy_issues) == 0,
        },
        "all_issues": all_issues,
        "passed": passed,
    }


def is_soft_cap_throttled(
    ledger: LedgerRepository,
    settings: Settings | None = None,
) -> bool:
    """Check if soft-cap throttle is active (blocks non-essential Seat #5 batch runs)."""
    active_settings = settings or get_settings()
    daily_spend = ledger.get_daily_spend_ist()
    return daily_spend >= active_settings.daily_soft_cap_usd


def run_xau_backtest_batch(
    *,
    rr_targets: list[float] | None = None,
    seed: int = DEFAULT_SEED,
    spread_points: float = DEFAULT_SPREAD_POINTS,
    slippage_points: float = DEFAULT_SLIPPAGE_POINTS,
    is_essential: bool = False,
    dispatch_telegram: bool = True,
    ledger: LedgerRepository | None = None,
    router: SeatModelRouter | None = None,
    settings: Settings | None = None,
    telegram_bridge: Any | None = None,
) -> BatchBacktestResult:
    """Orchestrated batch pipeline: Seat #4 → Seat #5 → Seat #4 sign-off → Seat #6 QA.

    Hard-Cap Freeze ($4.00): Aborts with FROZEN_HALT, zero LLM calls.
    Soft-Cap Throttle ($2.50): Blocks non-essential batch, allows --essential.
    """
    active_settings = settings or get_settings()
    active_ledger = ledger or InMemoryLedgerRepository(settings=active_settings)
    targets = rr_targets if rr_targets is not None else list(DEFAULT_RR_TARGETS)
    run_id = str(uuid4())
    now_ist = datetime.now(IST_TZ)
    ist_date = now_ist.date().isoformat()

    # ── Hard-Cap Freeze Guardrail ($4.00) ──────────────────────────────────
    if active_ledger.is_system_frozen():
        return BatchBacktestResult(
            run_id=run_id,
            ist_date=ist_date,
            seed=seed,
            spread_points=spread_points,
            slippage_points=slippage_points,
            rr_results={},
            comparison_table="",
            seat4_validation={},
            seat6_qa={},
            promoted=False,
            status="FROZEN_HALT",
        )

    # ── Soft-Cap Throttle Guardrail ($2.50) ────────────────────────────────
    if is_soft_cap_throttled(active_ledger, active_settings) and not is_essential:
        return BatchBacktestResult(
            run_id=run_id,
            ist_date=ist_date,
            seed=seed,
            spread_points=spread_points,
            slippage_points=slippage_points,
            rr_results={},
            comparison_table="",
            seat4_validation={},
            seat6_qa={},
            promoted=False,
            status="THROTTLED_NON_ESSENTIAL",
        )

    # ── Seat #4: Validate parameter schema ─────────────────────────────────
    seat4_pre = _seat4_validate_params(targets, seed, spread_points, slippage_points)
    if not seat4_pre["passed"]:
        return BatchBacktestResult(
            run_id=run_id,
            ist_date=ist_date,
            seed=seed,
            spread_points=spread_points,
            slippage_points=slippage_points,
            rr_results={},
            comparison_table="",
            seat4_validation=seat4_pre,
            seat6_qa={},
            promoted=False,
            status="SEAT4_REJECTED",
        )

    # ── Seat #5: Execute deterministic seeded simulation (batch_only=True) ─
    rr_results: dict[str, BacktestMetrics] = {}
    for rr in sorted(targets):
        metrics = simulate_xau_rr_strategy(
            seed=seed,
            rr_target=rr,
            spread_points=spread_points,
            slippage_points=slippage_points,
        )
        rr_results[str(rr)] = metrics

    comparison_table = _build_comparison_table(rr_results)

    if router is not None and (
        "5" in getattr(router, "_models", {}) or not hasattr(router, "_models")
    ):
        router.invoke_seat_with_attribution(
            "5",
            [
                SystemMessage(
                    content=(
                        "You are Seat #5 (XAU Backtest 1:4/1:5, batch_only=True). "
                        "Summarize the deterministic seeded XAU/USD R:R batch metrics."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Seed={seed}, Spread={spread_points}pts, Slippage={slippage_points}pts\n"
                        f"{comparison_table}"
                    )
                ),
            ],
            run_id=run_id,
            is_batch=True,
        )

    # ── Seat #4: Sign-off (reproducibility + positive net expectancy) ──────
    seat4_signoff = _seat4_validate_results(rr_results, seed)

    # Merge pre-validation and sign-off
    seat4_validation: dict[str, Any] = {
        "pre_validation": seat4_pre,
        "sign_off": seat4_signoff,
        "passed": seat4_pre["passed"] and seat4_signoff["all_passed"],
    }

    # ── Seat #6: Blind QA ──────────────────────────────────────────────────
    seat6_qa = _seat6_blind_qa(rr_results, seat4_validation)

    # Promotion: both Seat #4 and Seat #6 must pass with positive expectancy
    promoted = seat4_validation["passed"] and seat6_qa["passed"]

    status = "PROMOTED" if promoted else "QA_FAILED"

    # ── Persist to ledger ──────────────────────────────────────────────────
    metrics_payload = {
        str(k): {
            "rr_target": m.rr_target,
            "nominal_rr": m.nominal_rr,
            "net_rr_after_costs": m.net_rr_after_costs,
            "spread_points": m.spread_points,
            "slippage_points": m.slippage_points,
            "pip_size": m.pip_size,
            "spread_pips": m.spread_pips,
            "slippage_pips": m.slippage_pips,
            "avg_stop_pips": m.avg_stop_pips,
            "seed": m.seed,
            "win_rate": m.win_rate,
            "expectancy_per_trade_usd": m.expectancy_per_trade_usd,
            "profit_factor": m.profit_factor,
            "max_drawdown_pct": m.max_drawdown_pct,
            "net_pnl_usd": m.net_pnl_usd,
            "executed_trades": m.executed_trades,
            "spread_rejected_signals": m.spread_rejected_signals,
            "timeframe": m.timeframe,
            **({"audit_hash": m.audit_hash} if m.audit_hash else {}),
        }
        for k, m in rr_results.items()
    }

    # Save to xau_backtest_runs table
    if hasattr(active_ledger, "save_backtest_run"):
        for rr in sorted(targets):
            active_ledger.save_backtest_run(
                run_id=run_id,
                ist_date=ist_date,
                seed=seed,
                rr_target=rr,
                max_spread_points=MAX_SPREAD_POINTS,
                slippage_points=slippage_points,
                params_payload={"spread_points": spread_points},
                metrics_payload=metrics_payload.get(str(rr), {}),
                seat4_validation=seat4_validation,
                qa_status="PASSED" if seat6_qa["passed"] else "FAILED",
                qa_notes=json.dumps(seat6_qa.get("all_issues", [])),
                promoted=promoted,
            )

    # ── Telegram dispatch ──────────────────────────────────────────────────
    if dispatch_telegram and telegram_bridge is not None:
        try:
            msg = (
                f"XAU/USD R:R Batch Backtest Complete\n"
                f"Run: {run_id}\n"
                f"Seed: {seed} | Spread: {spread_points}pts | Slip: {slippage_points}pts\n"
                f"Status: {status}\n\n"
                f"{comparison_table}"
            )
            telegram_bridge.send_message(msg)
        except Exception:
            logger.warning("Failed to dispatch backtest results to Telegram", exc_info=True)

    return BatchBacktestResult(
        run_id=run_id,
        ist_date=ist_date,
        seed=seed,
        spread_points=spread_points,
        slippage_points=slippage_points,
        rr_results=rr_results,
        comparison_table=comparison_table,
        seat4_validation=seat4_validation,
        seat6_qa=seat6_qa,
        promoted=promoted,
        status=status,
    )
