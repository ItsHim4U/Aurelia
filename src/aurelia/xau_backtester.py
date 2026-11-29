"""Deterministic XAU/USD R:R Batch Backtester (Task #004, Option 3).

Pure-Python seeded simulation engine supporting 1:2, 1:3, 1:4, and 1:5 R:R sweeps
with Seat #4 validation, Seat #5 batch execution (batch_only=True), and Seat #6
blind QA — honoring Aurelia's Institutional Charter and guardrails.
"""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
}

TIMEFRAME_PROFILES: dict[str, dict[str, float]] = {
    "1m": {"volatility_scale": math.sqrt(1.0 / 15.0), "bar_scale": 15.0, "signal_scale": 0.25},
    "5m": {"volatility_scale": math.sqrt(5.0 / 15.0), "bar_scale": 3.0, "signal_scale": 0.5},
    "15m": {"volatility_scale": 1.0, "bar_scale": 1.0, "signal_scale": 1.0},
    "30m": {"volatility_scale": math.sqrt(2.0), "bar_scale": 0.5, "signal_scale": 1.4},
    "1h": {"volatility_scale": 2.0, "bar_scale": 0.25, "signal_scale": 2.0},
}

IST_TZ = ZoneInfo("Asia/Kolkata")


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
    point_size_usd = 0.01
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
            "win_rate": m.win_rate,
            "expectancy_per_trade_usd": m.expectancy_per_trade_usd,
            "profit_factor": m.profit_factor,
            "max_drawdown_pct": m.max_drawdown_pct,
            "executed_trades": m.executed_trades,
            "spread_rejected_signals": m.spread_rejected_signals,
            "timeframe": m.timeframe,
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
            "seed": m.seed,
            "win_rate": m.win_rate,
            "expectancy_per_trade_usd": m.expectancy_per_trade_usd,
            "profit_factor": m.profit_factor,
            "max_drawdown_pct": m.max_drawdown_pct,
            "net_pnl_usd": m.net_pnl_usd,
            "executed_trades": m.executed_trades,
            "spread_rejected_signals": m.spread_rejected_signals,
            "timeframe": m.timeframe,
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
