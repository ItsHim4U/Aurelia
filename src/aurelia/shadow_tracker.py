"""Phase 5 Live Forward Shadow-Tracking (Paper-Sim #6C) for XAU/USD (1 pip = $0.10)."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx

from aurelia.config import Settings, get_settings
from aurelia.xau_backtester import (
    DEFAULT_ACCOUNT_EQUITY,
    DEFAULT_RISK_PCT,
    STRATEGY_ARCHETYPES,
    _build_htf_levels_per_15m,
    _compute_1h_ema_alignment,
    _compute_atr,
    _compute_atr_percentile_20d,
    _compute_prior_day_value_area,
    _detect_three_candle_signal,
    _has_htf_context_confluence,
    _OhlcBar,
    is_archetype_implemented,
    pips_to_price,
    price_to_pips,
)

logger = logging.getLogger(__name__)

SHADOW_MAX_SLOTS: int = 3
MAX_BUFFER_BARS: int = 300
SHADOW_SPREAD_PIPS: float = 1.8
SHADOW_SLIPPAGE_PIPS: float = 0.3
SHADOW_TOTAL_COST_PIPS: float = SHADOW_SPREAD_PIPS + SHADOW_SLIPPAGE_PIPS  # 2.1 pips = $0.21
FLAT_CUTOFF_HOUR_UTC: int = 20
FLAT_CUTOFF_MINUTE_UTC: int = 45
DAILY_SUMMARY_HOUR_UTC: int = 20
DAILY_SUMMARY_MINUTE_UTC: int = 50
MIN_STOP_PIPS: float = 25.0
MAX_STOP_PIPS: float = 150.0
DEFAULT_STOP_PIPS: float = 80.0
RETIRE_CUM_LOSS_PIPS: float = -150.0
RETIRE_CONSECUTIVE_LOSSES: int = 5
RETIRE_MIN_TRADES_PF: int = 20
RETIRE_MIN_PF: float = 1.05
WINNER_MIN_TRADES: int = 30
WINNER_MIN_PF: float = 1.25
WINNER_MAX_DD_PIPS: float = 100.0

_PAPER_TRADE_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "candidate_id",
    "archetype",
    "direction",
    "status",
    "entry_time_utc",
    "entry_price",
    "stop_loss",
    "take_profit",
    "stop_pips",
    "rr_target",
    "exit_time_utc",
    "exit_price",
    "exit_reason",
    "pnl_pips",
    "pnl_usd",
    "bar_timestamp_utc",
)


@dataclass(frozen=True, slots=True)
class OhlcBar:
    """Completed XAU/USD OHLCV bar normalized to UTC."""

    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    timeframe: str = "5m"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def is_market_closed_utc(now_utc: datetime) -> bool:
    """Return True during XAU/USD weekend closure (Fri 22:00 UTC - Sun 22:00 UTC)."""
    utc_dt = _ensure_utc(now_utc)
    weekday = utc_dt.weekday()
    if weekday == 5:  # Saturday
        return True
    if weekday == 6 and utc_dt.hour < 22:  # Sunday before 22:00 UTC
        return True
    if weekday == 4 and utc_dt.hour >= 22:  # Friday from 22:00 UTC
        return True
    return False


def is_flat_cutoff_utc(ts_utc: datetime) -> bool:
    """Return True when bar timestamp is at or past the 20:45 UTC daily flat cutoff."""
    utc_dt = _ensure_utc(ts_utc)
    minute_of_day = utc_dt.hour * 60 + utc_dt.minute
    return minute_of_day >= (FLAT_CUTOFF_HOUR_UTC * 60 + FLAT_CUTOFF_MINUTE_UTC)


def _parse_hhmm_minutes(raw_hhmm: str) -> int | None:
    parts = str(raw_hhmm or "").strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour * 60 + minute


def resolve_candidate_session_bounds(candidate: Mapping[str, Any]) -> tuple[str, str]:
    """Resolve [session_start_utc, session_end_utc) HH:MM bounds for a paper candidate."""
    metrics = candidate.get("metrics_json")
    metrics_map = metrics if isinstance(metrics, Mapping) else {}

    explicit_start = str(
        candidate.get("session_start_utc") or metrics_map.get("session_start_utc") or ""
    ).strip()
    explicit_end = str(
        candidate.get("session_end_utc") or metrics_map.get("session_end_utc") or ""
    ).strip()
    if (
        _parse_hhmm_minutes(explicit_start) is not None
        and _parse_hhmm_minutes(explicit_end) is not None
    ):
        return explicit_start, explicit_end

    raw_window = str(metrics_map.get("session_window") or "").strip()
    if raw_window:
        cleaned = raw_window.upper().replace("UTC", "").strip()
        if "-" in cleaned:
            start_part, end_part = [p.strip() for p in cleaned.split("-", 1)]
            if (
                _parse_hhmm_minutes(start_part) is not None
                and _parse_hhmm_minutes(end_part) is not None
            ):
                return start_part, end_part

    archetype, _, _ = resolve_candidate_config(candidate)
    if archetype == "asian_breakout":
        # Asian range builds 00:00-06:00 UTC; breakout entries occur 06:00-20:45 UTC.
        return "06:00", "20:45"
    if archetype == "london_breakout":
        # London range builds 07:00-10:00 UTC; breakout entries occur 10:00-20:45 UTC.
        return "10:00", "20:45"

    arch_window = str(STRATEGY_ARCHETYPES[archetype].get("session_window") or "00:00-20:45 UTC")
    cleaned_arch = arch_window.upper().replace("UTC", "").strip()
    if "-" in cleaned_arch:
        start_part, end_part = [p.strip() for p in cleaned_arch.split("-", 1)]
        if (
            _parse_hhmm_minutes(start_part) is not None
            and _parse_hhmm_minutes(end_part) is not None
        ):
            return start_part, end_part
    return "00:00", "20:45"


def is_within_session_utc(ts_utc: datetime, session_start_utc: str, session_end_utc: str) -> bool:
    """Return True iff `ts_utc` lies in [session_start_utc, session_end_utc) before 20:45 UTC."""
    utc_dt = _ensure_utc(ts_utc)
    if is_flat_cutoff_utc(utc_dt):
        return False
    start_m = _parse_hhmm_minutes(session_start_utc)
    end_m = _parse_hhmm_minutes(session_end_utc)
    if start_m is None or end_m is None:
        return True
    cur_m = utc_dt.hour * 60 + utc_dt.minute
    if start_m <= end_m:
        return start_m <= cur_m < end_m
    return cur_m >= start_m or cur_m < end_m


def compute_risk_normalized_lot_size(
    stop_pips: float,
    *,
    account_equity: float = DEFAULT_ACCOUNT_EQUITY,
    risk_pct: float = DEFAULT_RISK_PCT,
) -> float:
    """Compute 1% risk-normalized lot size matching xau_backtester.py (floor to 0.01)."""
    if stop_pips <= 0:
        return 0.01
    max_risk_usd = account_equity * (risk_pct / 100.0)
    # 1 standard lot = 100 oz; 1 pip ($0.10/oz) = $10.00/pip/lot
    raw_lots = max_risk_usd / (stop_pips * 10.0)
    return max(0.01, math.floor(raw_lots * 100.0) / 100.0)


def compute_shadow_pnl_usd(
    pnl_pips: float,
    stop_pips: float,
    *,
    account_equity: float = DEFAULT_ACCOUNT_EQUITY,
    risk_pct: float = DEFAULT_RISK_PCT,
) -> float:
    """Compute USD PnL using risk-normalized lot sizing (1 pip = $0.10 price move)."""
    lot_size = compute_risk_normalized_lot_size(
        stop_pips,
        account_equity=account_equity,
        risk_pct=risk_pct,
    )
    return round(pnl_pips * 10.0 * lot_size, 2)


def _timeframe_minutes(timeframe: str) -> int:
    tf = (timeframe or "5m").strip().lower()
    if tf in {"5m", "5min"}:
        return 5
    if tf in {"15m", "15min"}:
        return 15
    raise ValueError(f"Unsupported shadow timeframe: {timeframe!r}")


def _twelvedata_interval(timeframe: str) -> str:
    return "5min" if _timeframe_minutes(timeframe) == 5 else "15min"


def fetch_twelvedata_bars(
    timeframe: str,
    api_key: str,
    *,
    outputsize: int = MAX_BUFFER_BARS,
    now_utc: datetime | None = None,
    http_client: httpx.Client | None = None,
) -> list[OhlcBar]:
    """Fetch completed XAU/USD bars in UTC from Twelve Data /time_series."""
    tf_minutes = _timeframe_minutes(timeframe)
    interval = _twelvedata_interval(timeframe)
    cutoff = _ensure_utc(now_utc or datetime.now(UTC))
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=15.0)
    try:
        resp = client.get(
            "https://api.twelvedata.com/time_series",
            params={
                "symbol": "XAU/USD",
                "interval": interval,
                "outputsize": min(MAX_BUFFER_BARS, max(10, int(outputsize))),
                "timezone": "UTC",
                "apikey": api_key,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
    finally:
        if owns_client:
            client.close()

    values = payload.get("values") if isinstance(payload, Mapping) else None
    if not isinstance(values, list):
        return []

    bars: list[OhlcBar] = []
    for row in values:
        if not isinstance(row, Mapping):
            continue
        raw_dt = row.get("datetime")
        if not raw_dt:
            continue
        ts = _ensure_utc(datetime.fromisoformat(str(raw_dt).replace("Z", "+00:00")))
        if ts + timedelta(minutes=tf_minutes) > cutoff:
            continue
        bars.append(
            OhlcBar(
                ts=ts,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row.get("volume") or 0.0),
                timeframe="5m" if tf_minutes == 5 else "15m",
            )
        )
    bars.sort(key=lambda b: b.ts)
    return bars[-MAX_BUFFER_BARS:]


def fetch_yfinance_bars(
    timeframe: str,
    *,
    now_utc: datetime | None = None,
) -> list[OhlcBar]:
    """Fallback bar fetcher using yfinance (XAUUSD=X / GC=F) normalized to UTC."""
    try:
        import yfinance as yf  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("yfinance not installed; cannot fetch fallback XAU/USD bars.")
        return []

    tf_minutes = _timeframe_minutes(timeframe)
    tf_label = "5m" if tf_minutes == 5 else "15m"
    cutoff = _ensure_utc(now_utc or datetime.now(UTC))

    df = None
    for symbol in ("XAUUSD=X", "GC=F"):
        try:
            hist = yf.Ticker(symbol).history(period="5d", interval=tf_label, auto_adjust=False)
            if hist is not None and not hist.empty:
                df = hist
                break
        except Exception:
            logger.debug("yfinance fetch failed for %s", symbol, exc_info=True)
            continue

    if df is None or df.empty:
        return []

    idx = df.index
    if getattr(idx, "tz", None) is None:
        df.index = idx.tz_localize("UTC")
    else:
        df.index = idx.tz_convert("UTC")

    bars: list[OhlcBar] = []
    for ts_raw, row in df.iterrows():
        ts = _ensure_utc(ts_raw.to_pydatetime())
        if ts + timedelta(minutes=tf_minutes) > cutoff:
            continue
        bars.append(
            OhlcBar(
                ts=ts,
                open=float(row["Open"]),
                high=float(row["High"]),
                low=float(row["Low"]),
                close=float(row["Close"]),
                volume=float(row.get("Volume") or 0.0),
                timeframe=tf_label,
            )
        )
    bars.sort(key=lambda b: b.ts)
    return bars[-MAX_BUFFER_BARS:]


_BAR_CACHE_5M_LOCK = threading.Lock()
_BAR_CACHE_5M: dict[tuple[str, datetime, int], list[OhlcBar]] = {}


def bar_boundary_5m(ts_utc: datetime) -> datetime:
    """Floor a UTC timestamp to its 5-minute bar boundary."""
    utc_dt = _ensure_utc(ts_utc)
    return utc_dt.replace(minute=(utc_dt.minute // 5) * 5, second=0, microsecond=0)


def clear_5m_bar_cache() -> None:
    """Clear the module-level 5m XAU/USD bar cache."""
    with _BAR_CACHE_5M_LOCK:
        _BAR_CACHE_5M.clear()


def resample_5m_to_15m_bars(
    bars_5m: Sequence[OhlcBar],
    *,
    now_utc: datetime | None = None,
) -> list[OhlcBar]:
    """Resample completed 5m XAU/USD bars into completed 15m OHLCV bars locally."""
    if not bars_5m:
        return []
    cutoff = _ensure_utc(now_utc) if now_utc is not None else None
    buckets: dict[datetime, list[OhlcBar]] = {}
    for bar in bars_5m:
        b_ts = _ensure_utc(bar.ts)
        bucket_ts = b_ts.replace(minute=(b_ts.minute // 15) * 15, second=0, microsecond=0)
        if cutoff is not None and bucket_ts + timedelta(minutes=15) > cutoff:
            continue
        buckets.setdefault(bucket_ts, []).append(bar)

    resampled: list[OhlcBar] = []
    for bucket_ts in sorted(buckets):
        group = sorted(buckets[bucket_ts], key=lambda b: _ensure_utc(b.ts))
        if cutoff is None:
            latest_ts = _ensure_utc(group[-1].ts)
            if len(group) < 3 and latest_ts < bucket_ts + timedelta(minutes=10):
                continue
        resampled.append(
            OhlcBar(
                ts=bucket_ts,
                open=float(group[0].open),
                high=max(float(b.high) for b in group),
                low=min(float(b.low) for b in group),
                close=float(group[-1].close),
                volume=sum(float(b.volume) for b in group),
                timeframe="15m",
            )
        )
    return resampled[-MAX_BUFFER_BARS:]


def fetch_completed_bars(
    timeframe: str,
    *,
    settings: Settings | None = None,
    now_utc: datetime | None = None,
    http_client: httpx.Client | None = None,
) -> list[OhlcBar]:
    """Fetch completed 5m bars (cached per 5m boundary) and resample 15m locally."""
    tf_minutes = _timeframe_minutes(timeframe)
    active_settings = settings or get_settings()
    api_key = (active_settings.twelvedata_api_key or "").strip()
    cutoff = _ensure_utc(now_utc or datetime.now(UTC))
    boundary = bar_boundary_5m(cutoff)
    cache_key = (api_key, boundary, id(http_client) if http_client is not None else 0)

    bars_5m: list[OhlcBar] | None = None
    with _BAR_CACHE_5M_LOCK:
        cached = _BAR_CACHE_5M.get(cache_key)
        if cached is not None:
            bars_5m = list(cached)

    if bars_5m is None:
        fetched: list[OhlcBar] = []
        if api_key:
            try:
                fetched = fetch_twelvedata_bars(
                    "5m",
                    api_key,
                    now_utc=cutoff,
                    http_client=http_client,
                )
            except Exception:
                logger.warning(
                    "Twelve Data fetch failed for 5m; falling back to yfinance",
                    exc_info=True,
                )
        if not fetched:
            fetched = fetch_yfinance_bars("5m", now_utc=cutoff)
        bars_5m = list(fetched)
        if bars_5m:
            with _BAR_CACHE_5M_LOCK:
                if len(_BAR_CACHE_5M) >= 16:
                    oldest_key = next(iter(_BAR_CACHE_5M))
                    _BAR_CACHE_5M.pop(oldest_key, None)
                _BAR_CACHE_5M[cache_key] = list(bars_5m)

    if tf_minutes == 5:
        return bars_5m

    resampled_15m = resample_5m_to_15m_bars(bars_5m, now_utc=cutoff)
    if resampled_15m:
        return resampled_15m
    return fetch_yfinance_bars("15m", now_utc=cutoff)


def compute_session_range(
    bars: Sequence[OhlcBar],
    target_date: date,
    start_hour_utc: int,
    end_hour_utc: int,
) -> tuple[float, float] | None:
    """Compute (high, low) for a UTC hour window [start_hour_utc, end_hour_utc) on target_date."""
    session_bars = [
        b
        for b in bars
        if _ensure_utc(b.ts).date() == target_date
        and start_hour_utc <= _ensure_utc(b.ts).hour < end_hour_utc
    ]
    if not session_bars:
        return None
    hi = max(b.high for b in session_bars)
    lo = min(b.low for b in session_bars)
    if hi <= lo:
        return None
    return hi, lo


def resolve_candidate_config(candidate: Mapping[str, Any]) -> tuple[str, str, float]:
    """Resolve (archetype, timeframe, rr_target) for a paper_candidates row."""
    metrics = candidate.get("metrics_json")
    metrics_map = metrics if isinstance(metrics, Mapping) else {}

    raw_arch = str(metrics_map.get("archetype") or "").strip().lower()
    if raw_arch in STRATEGY_ARCHETYPES:
        archetype = raw_arch
    else:
        name = str(candidate.get("strategy_name") or "").lower()
        if "london" in name:
            archetype = "london_breakout"
        elif "three_candle" in name or "3-candle" in name or "three candle" in name:
            archetype = "three_candle_breakout"
        elif "volume_profile" in name or "value_area" in name or "va" in name.split():
            archetype = "volume_profile_va"
        elif "po3" in name or "ifvg" in name:
            archetype = "ny_po3_ifvg"
        else:
            archetype = "asian_breakout"

    raw_tf = str(
        candidate.get("timeframe") or metrics_map.get("timeframe") or "15m"
    ).strip().lower()
    timeframe = "5m" if raw_tf in {"5m", "5min"} else "15m"

    default_rr = float(STRATEGY_ARCHETYPES[archetype]["default_rr"])
    raw_rr = metrics_map.get("rr_target", metrics_map.get("best_rr", default_rr))
    try:
        rr_target = max(1.1, float(raw_rr))
    except (TypeError, ValueError):
        rr_target = default_rr

    return archetype, timeframe, rr_target


def _to_internal_bars(bars: Sequence[OhlcBar]) -> list[_OhlcBar]:
    return [
        _OhlcBar(
            ts=_ensure_utc(b.ts),
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
        )
        for b in bars
    ]


def _clamp_stop_pips(raw_pips: float) -> float:
    return round(max(MIN_STOP_PIPS, min(MAX_STOP_PIPS, raw_pips)), 2)


def _signal_payload(
    archetype: str,
    direction: str,
    stop_pips: float,
    rr_target: float,
) -> dict[str, Any]:
    return {
        "archetype": archetype,
        "direction": direction,
        "stop_pips": stop_pips,
        "rr_target": rr_target,
    }


def evaluate_candidate_signal(
    candidate: Mapping[str, Any],
    bars_5m: Sequence[OhlcBar],
    bars_15m: Sequence[OhlcBar],
    current_bar: OhlcBar,
) -> dict[str, Any] | None:
    """Evaluate deterministic entry signal on a newly closed bar."""
    bar_ts = _ensure_utc(current_bar.ts)
    if is_flat_cutoff_utc(bar_ts):
        return None
    session_start_utc, session_end_utc = resolve_candidate_session_bounds(candidate)
    if not is_within_session_utc(bar_ts, session_start_utc, session_end_utc):
        return None

    archetype, timeframe, rr_target = resolve_candidate_config(candidate)
    tf_bars = bars_5m if timeframe == "5m" else bars_15m
    if not tf_bars:
        return None

    prev_bar = tf_bars[-2] if len(tf_bars) >= 2 else None
    internal_tf = _to_internal_bars(tf_bars)
    atr_series = _compute_atr(internal_tf, period=14)
    cur_atr = atr_series[-1] if atr_series else 0.0
    atr_pips = price_to_pips(cur_atr) if cur_atr > 0 else DEFAULT_STOP_PIPS

    if archetype == "asian_breakout":
        # Session range 00:00-06:00 UTC; breakout evaluated 06:00-20:45 UTC
        if bar_ts.hour < 6:
            return None
        rng = compute_session_range(tf_bars, bar_ts.date(), 0, 6)
        if rng is None:
            return None
        asian_hi, asian_lo = rng
        stop_pips = _clamp_stop_pips(max(price_to_pips(asian_hi - asian_lo) * 0.5, atr_pips * 1.5))
        if current_bar.close > asian_hi and (prev_bar is None or prev_bar.close <= asian_hi):
            return _signal_payload(archetype, "LONG", stop_pips, rr_target)
        if current_bar.close < asian_lo and (prev_bar is None or prev_bar.close >= asian_lo):
            return _signal_payload(archetype, "SHORT", stop_pips, rr_target)
        return None

    if archetype == "london_breakout":
        # Session range 07:00-10:00 UTC; breakout evaluated 10:00-20:45 UTC
        if bar_ts.hour < 10:
            return None
        rng = compute_session_range(tf_bars, bar_ts.date(), 7, 10)
        if rng is None:
            return None
        lon_hi, lon_lo = rng
        stop_pips = _clamp_stop_pips(max(price_to_pips(lon_hi - lon_lo) * 0.5, atr_pips * 1.5))
        if current_bar.close > lon_hi and (prev_bar is None or prev_bar.close <= lon_hi):
            return _signal_payload(archetype, "LONG", stop_pips, rr_target)
        if current_bar.close < lon_lo and (prev_bar is None or prev_bar.close >= lon_lo):
            return _signal_payload(archetype, "SHORT", stop_pips, rr_target)
        return None

    if archetype == "three_candle_breakout":
        if len(internal_tf) < 3 or len(bars_15m) < 5:
            return None
        c1, c2, c3 = internal_tf[-3], internal_tf[-2], internal_tf[-1]
        direction = _detect_three_candle_signal(c1, c2, c3)
        if direction is None:
            return None
        internal_15m = _to_internal_bars(bars_15m)
        atr_15m_series = _compute_atr(internal_15m, period=14)
        htf_levels = _build_htf_levels_per_15m(internal_15m)
        cur_15m_atr = atr_15m_series[-1] if atr_15m_series else cur_atr
        cur_levels = htf_levels[-1] if htf_levels else []
        cluster_lo = min(c1.low, c2.low, c3.low)
        cluster_hi = max(c1.high, c2.high, c3.high)
        if cur_levels and not _has_htf_context_confluence(
            cluster_low=cluster_lo,
            cluster_high=cluster_hi,
            htf_levels=cur_levels,
            atr_15m=cur_15m_atr,
        ):
            return None
        stop_pips = _clamp_stop_pips(atr_pips * 1.5)
        return _signal_payload(archetype, direction, stop_pips, rr_target)

    if archetype == "volume_profile_va":
        if not (7 <= bar_ts.hour < 18) or len(bars_15m) < 20:
            return None
        internal_15m = _to_internal_bars(bars_15m)
        atr_15m_series = _compute_atr(internal_15m, period=14)
        atr_pct = _compute_atr_percentile_20d(atr_15m_series)
        if atr_pct and atr_pct[-1] < 0.20:
            return None
        ema_align = _compute_1h_ema_alignment(internal_15m)
        bull_ok, bear_ok = ema_align[-1] if ema_align else (False, False)
        prior_bars = [b for b in internal_15m if b.ts.date() < bar_ts.date()]
        if not prior_bars:
            return None
        prev_day = prior_bars[-1].ts.date()
        prev_day_bars = [b for b in prior_bars if b.ts.date() == prev_day]
        val, vah, _ = _compute_prior_day_value_area(prev_day_bars)
        atr_val = atr_15m_series[-1] if atr_15m_series else 0.0
        raw_stop = price_to_pips(atr_val * 1.5) if atr_val > 0 else DEFAULT_STOP_PIPS
        stop_pips = _clamp_stop_pips(raw_stop)
        if bull_ok and current_bar.close > vah and (prev_bar is None or prev_bar.close <= vah):
            return _signal_payload(archetype, "LONG", stop_pips, rr_target)
        if bear_ok and current_bar.close < val and (prev_bar is None or prev_bar.close >= val):
            return _signal_payload(archetype, "SHORT", stop_pips, rr_target)
        return None

    if archetype == "ny_po3_ifvg":
        if not (14 <= bar_ts.hour < 17):
            return None
        rng = compute_session_range(tf_bars, bar_ts.date(), 0, 6)
        if rng is None:
            return None
        asian_hi, asian_lo = rng
        stop_pips = _clamp_stop_pips(atr_pips * 1.5)
        if current_bar.low < asian_lo and current_bar.close > asian_lo:
            return _signal_payload(archetype, "LONG", stop_pips, rr_target)
        if current_bar.high > asian_hi and current_bar.close < asian_hi:
            return _signal_payload(archetype, "SHORT", stop_pips, rr_target)
        return None

    return None


def _compute_trade_levels(
    *,
    direction: str,
    raw_price: float,
    stop_pips: float,
    rr_target: float,
) -> tuple[float, float, float]:
    cost_delta = pips_to_price(SHADOW_TOTAL_COST_PIPS)
    stop_delta = pips_to_price(stop_pips)
    tp_delta = pips_to_price(stop_pips * rr_target)
    if direction == "LONG":
        return (
            round(raw_price + cost_delta, 2),
            round(raw_price - stop_delta, 2),
            round(raw_price + tp_delta, 2),
        )
    return (
        round(raw_price - cost_delta, 2),
        round(raw_price + stop_delta, 2),
        round(raw_price - tp_delta, 2),
    )


def _compute_candidate_trade_stats(closed_trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute cumulative pips, consecutive losses, PF, win rate, and max DD pips."""
    ordered = sorted(
        closed_trades,
        key=lambda t: (
            (
                _ensure_utc(t["exit_time_utc"])
                if t.get("exit_time_utc")
                else datetime.min.replace(tzinfo=UTC)
            ),
            (
                _ensure_utc(t["entry_time_utc"])
                if t.get("entry_time_utc")
                else datetime.min.replace(tzinfo=UTC)
            ),
        ),
    )
    closed_count = len(ordered)
    if closed_count == 0:
        return {
            "closed_trades": 0,
            "cumulative_pnl_pips": 0.0,
            "consecutive_losses": 0,
            "profit_factor": 0.0,
            "win_rate_pct": 0.0,
            "max_dd_pips": 0.0,
        }

    cum_pips = 0.0
    peak_pips = 0.0
    max_dd_pips = 0.0
    wins = 0
    gross_profit_usd = 0.0
    gross_loss_usd = 0.0
    gross_profit_pips = 0.0
    gross_loss_pips = 0.0

    for trade in ordered:
        pips = float(trade.get("pnl_pips") or 0.0)
        usd = float(trade.get("pnl_usd") or 0.0)
        cum_pips += pips
        if cum_pips > peak_pips:
            peak_pips = cum_pips
        dd = peak_pips - cum_pips
        if dd > max_dd_pips:
            max_dd_pips = dd

        if pips > 0 or (pips == 0 and usd > 0):
            wins += 1
        if usd > 0:
            gross_profit_usd += usd
        elif usd < 0:
            gross_loss_usd += abs(usd)
        if pips > 0:
            gross_profit_pips += pips
        elif pips < 0:
            gross_loss_pips += abs(pips)

    consecutive_losses = 0
    for trade in reversed(ordered):
        pips = float(trade.get("pnl_pips") or 0.0)
        usd = float(trade.get("pnl_usd") or 0.0)
        if pips < 0 or (pips == 0 and usd < 0):
            consecutive_losses += 1
        else:
            break

    if gross_loss_usd > 0:
        profit_factor = round(gross_profit_usd / gross_loss_usd, 4)
    elif gross_profit_usd > 0:
        profit_factor = 99.99
    elif gross_loss_pips > 0:
        profit_factor = round(gross_profit_pips / gross_loss_pips, 4)
    elif gross_profit_pips > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    return {
        "closed_trades": closed_count,
        "cumulative_pnl_pips": round(cum_pips, 2),
        "consecutive_losses": consecutive_losses,
        "profit_factor": profit_factor,
        "win_rate_pct": round((wins / closed_count) * 100.0, 1),
        "max_dd_pips": round(max_dd_pips, 2),
    }


def _load_candidate_and_closed_trades(
    db_pool: Any,
    candidate_or_id: Mapping[str, Any] | str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if isinstance(candidate_or_id, Mapping):
        cand = dict(candidate_or_id)
        cid = str(cand.get("candidate_id") or "")
    else:
        cid = str(candidate_or_id or "").strip()
        cand = None
        if db_pool is not None and cid:
            with db_pool.connection() as conn:
                row = conn.execute(
                    """
                    SELECT candidate_id, task_id, execution_id, qa_id, strategy_name,
                           timeframe, metrics_json, red_team_notes, status, promoted_at,
                           created_at, COALESCE(shadow_paused, FALSE) AS shadow_paused
                    FROM paper_candidates
                    WHERE candidate_id::text = %s
                    LIMIT 1
                    """,
                    (cid,),
                ).fetchone()
            if row is not None:
                if isinstance(row, Mapping):
                    cand = dict(row)
                else:
                    cand = {
                        "candidate_id": str(row[0]),
                        "task_id": str(row[1]),
                        "execution_id": str(row[2]) if row[2] else None,
                        "qa_id": str(row[3]) if row[3] else None,
                        "strategy_name": str(row[4] or ""),
                        "timeframe": str(row[5] or "15m"),
                        "metrics_json": row[6] if isinstance(row[6], Mapping) else {},
                        "red_team_notes": row[7],
                        "status": str(row[8] or ""),
                        "promoted_at": row[9],
                        "created_at": row[10],
                        "shadow_paused": bool(row[11]) if len(row) > 11 else False,
                    }

    if not cid or db_pool is None:
        return cand, []

    sql = f"""
        SELECT {", ".join(_PAPER_TRADE_COLUMNS)}
        FROM paper_trades
        WHERE candidate_id = %s
          AND status = 'CLOSED'
        ORDER BY exit_time_utc ASC, entry_time_utc ASC
    """
    with db_pool.connection() as conn:
        rows = conn.execute(sql, (cid,)).fetchall()
    closed: list[dict[str, Any]] = []
    for row in rows or []:
        t = _row_to_trade(row)
        if t is not None:
            closed.append(t)
    return cand, closed


def evaluate_shadow_candidate_health(
    db_pool: Any,
    candidate_or_id: Mapping[str, Any] | str,
    *,
    now_utc: datetime | None = None,
    send_telegram_fn: Callable[..., Any] | None = None,
    wake_alpha_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run #4 Aegis health check on a #6C candidate (on trade close or 20:45 UTC cutoff).

    Auto-retires (`status='RETIRED'`) when:
      - cumulative loss <= -150 pips
      - >= 5 consecutive losses
      - closed_trades >= 20 and profit_factor < 1.05
    Marks `WINNER_CANDIDATE` and sends a single +1 Luna Telegram dossier when:
      - closed_trades >= 30, profit_factor >= 1.25, and max_dd_pips < 100
    """
    cand, closed_trades = _load_candidate_and_closed_trades(db_pool, candidate_or_id)
    if cand is None:
        return {"evaluated": False, "reason": "candidate_not_found", "status": None}

    cid = str(cand.get("candidate_id") or "")
    prev_status = str(cand.get("status") or "promoted").strip()
    stats = _compute_candidate_trade_stats(closed_trades)
    closed_count = int(stats["closed_trades"])
    cum_pips = float(stats["cumulative_pnl_pips"])
    consec_losses = int(stats["consecutive_losses"])
    pf = float(stats["profit_factor"])
    max_dd_pips = float(stats["max_dd_pips"])

    retire_reasons: list[str] = []
    if closed_count > 0 and cum_pips <= RETIRE_CUM_LOSS_PIPS:
        retire_reasons.append(f"cumulative_loss={cum_pips:.1f}p <= {RETIRE_CUM_LOSS_PIPS:.1f}p")
    if consec_losses >= RETIRE_CONSECUTIVE_LOSSES:
        retire_reasons.append(f"consecutive_losses={consec_losses} >= {RETIRE_CONSECUTIVE_LOSSES}")
    if closed_count >= RETIRE_MIN_TRADES_PF and pf < RETIRE_MIN_PF:
        retire_reasons.append(
            f"closed_trades={closed_count} >= {RETIRE_MIN_TRADES_PF} "
            f"with PF={pf:.2f} < {RETIRE_MIN_PF:.2f}"
        )

    if retire_reasons:
        post_mortem = "; ".join(retire_reasons)
        if db_pool is not None and cid:
            with db_pool.connection() as conn:
                try:
                    conn.execute(
                        """
                        UPDATE paper_candidates
                        SET status = 'RETIRED',
                            shadow_paused = TRUE,
                            failure_reason = %s
                        WHERE candidate_id = %s
                        """,
                        (post_mortem, cid),
                    )
                except Exception:
                    conn.execute(
                        """
                        UPDATE paper_candidates
                        SET status = 'RETIRED',
                            shadow_paused = TRUE
                        WHERE candidate_id = %s
                        """,
                        (cid,),
                    )

                metrics = cand.get("metrics_json")
                spec_hash = metrics.get("spec_hash") if isinstance(metrics, Mapping) else None
                if spec_hash:
                    try:
                        conn.execute(
                            """
                            UPDATE strategy_proposals
                            SET status = 'RETIRED',
                                failure_reason = %s,
                                updated_at = NOW()
                            WHERE spec_hash = %s
                            """,
                            (post_mortem, str(spec_hash)),
                        )
                    except Exception:
                        logger.debug(
                            "Skipping strategy_proposals post-mortem update",
                            exc_info=True,
                        )

        try:
            from core.pod_dispatcher import update_seat_scorecard
            from core.seat_memory import record_seat_memory

            update_seat_scorecard(db_pool, "#4", "shadow_retirement")
            strat_label = str(cand.get("strategy_name") or cid[:8])
            for scoped_seat in ("#2", "#4"):
                record_seat_memory(
                    db_pool,
                    seat_id=scoped_seat,
                    department="xau",
                    category="mistake",
                    lesson=f"Shadow #6C retirement ({strat_label}): {post_mortem}",
                    source_ref=f"shadow:{cid}",
                )
        except Exception:
            logger.debug("Skipping #4 scorecard/memory update on shadow retirement", exc_info=True)

        woke_alpha = False
        if wake_alpha_fn is not None:
            try:
                wake_alpha_fn(candidate=cand, reason=post_mortem, now_utc=now_utc)
                woke_alpha = True
            except Exception:
                logger.warning("Failed to wake #2 Alpha on candidate retirement", exc_info=True)

        return {
            "evaluated": True,
            "candidate_id": cid,
            "action": "RETIRED",
            "status": "RETIRED",
            "post_mortem": post_mortem,
            "woke_alpha": woke_alpha,
            "dossier_sent": False,
            **stats,
        }

    if (
        closed_count >= WINNER_MIN_TRADES
        and pf >= WINNER_MIN_PF
        and max_dd_pips < WINNER_MAX_DD_PIPS
    ):
        already_winner = prev_status.upper() == "WINNER_CANDIDATE"
        if not already_winner and db_pool is not None and cid:
            with db_pool.connection() as conn:
                conn.execute(
                    """
                    UPDATE paper_candidates
                    SET status = 'WINNER_CANDIDATE'
                    WHERE candidate_id = %s
                    """,
                    (cid,),
                )
            try:
                from core.pod_dispatcher import update_seat_scorecard

                update_seat_scorecard(db_pool, "#4", "shadow_win")
            except Exception:
                logger.debug("Skipping #4 scorecard update on shadow win", exc_info=True)

        dossier_sent = False
        if not already_winner and send_telegram_fn is not None:
            from bot.telegram_cards import format_shadow_winner_dossier_card

            dossier_html = format_shadow_winner_dossier_card(cand, stats)
            try:
                send_telegram_fn(dossier_html, parse_mode="HTML")
            except TypeError:
                send_telegram_fn(dossier_html)
            dossier_sent = True

        return {
            "evaluated": True,
            "candidate_id": cid,
            "action": "WINNER_CANDIDATE",
            "status": "WINNER_CANDIDATE",
            "dossier_sent": dossier_sent,
            "woke_alpha": False,
            **stats,
        }

    return {
        "evaluated": True,
        "candidate_id": cid,
        "action": "HOLD",
        "status": prev_status,
        "dossier_sent": False,
        "woke_alpha": False,
        **stats,
    }


def audit_legacy_shadow_candidates(
    db_pool: Any,
    *,
    retire: bool = True,
    now_utc: datetime | None = None,
    wake_alpha_fn: Callable[..., Any] | None = None,
    max_slots: int = SHADOW_MAX_SLOTS,
) -> dict[str, Any]:
    """One-time/on-demand #4 Aegis hygiene audit of active #6C candidates.

    Flags or retires active #6C candidates whose:
      1. `archetype` has no real simulator (`not is_archetype_implemented(archetype)` ->
         raises `NotImplementedError` in `xau_backtester.py`), or
      2. any `OPEN` trade in `paper_trades` has an `entry_time_utc` outside the
         candidate's declared `[session_start_utc, session_end_utc)` window.
    """
    if db_pool is None:
        return {
            "audited": 0,
            "flagged": [],
            "retired_count": 0,
            "retired_ids": [],
            "max_slots": max_slots,
            "occupied_slots": 0,
            "open_slots": max_slots,
            "woke_alpha": False,
        }

    with db_pool.connection() as conn:
        cand_rows = conn.execute(
            """
            SELECT candidate_id, task_id, execution_id, qa_id, strategy_name,
                   timeframe, metrics_json, red_team_notes, status, promoted_at, created_at,
                   COALESCE(shadow_paused, FALSE) AS shadow_paused
            FROM paper_candidates
            WHERE LOWER(status) IN ('promoted', 'active')
              AND NOT COALESCE(shadow_paused, FALSE)
            ORDER BY created_at DESC
            """
        ).fetchall()
        open_rows = conn.execute(
            f"""
            SELECT {", ".join(_PAPER_TRADE_COLUMNS)}
            FROM paper_trades
            WHERE status = 'OPEN'
            ORDER BY entry_time_utc ASC
            """
        ).fetchall()

    candidates: list[dict[str, Any]] = []
    for row in cand_rows or []:
        if isinstance(row, Mapping):
            candidates.append(dict(row))
        else:
            candidates.append(
                {
                    "candidate_id": str(row[0]),
                    "task_id": str(row[1]),
                    "execution_id": str(row[2]) if row[2] else None,
                    "qa_id": str(row[3]) if row[3] else None,
                    "strategy_name": str(row[4] or ""),
                    "timeframe": str(row[5] or "15m"),
                    "metrics_json": row[6] if isinstance(row[6], Mapping) else {},
                    "red_team_notes": row[7],
                    "status": str(row[8] or "promoted"),
                    "promoted_at": row[9],
                    "created_at": row[10],
                    "shadow_paused": bool(row[11]) if len(row) > 11 else False,
                }
            )

    open_by_cid: dict[str, list[dict[str, Any]]] = {}
    for raw_trade in open_rows or []:
        parsed = _row_to_trade(raw_trade)
        if parsed is not None:
            open_by_cid.setdefault(str(parsed["candidate_id"]), []).append(parsed)

    flagged: list[dict[str, Any]] = []
    retired_ids: list[str] = []
    utc_now = _ensure_utc(now_utc or datetime.now(UTC))

    for cand in candidates:
        cid = str(cand.get("candidate_id") or "")
        archetype, _, _ = resolve_candidate_config(cand)
        sess_start, sess_end = resolve_candidate_session_bounds(cand)
        reasons: list[str] = []

        if not is_archetype_implemented(archetype):
            reasons.append(
                f"unimplemented_archetype:{archetype} "
                f"(NotImplementedError in xau_backtester.py)"
            )

        for trade in open_by_cid.get(cid, []):
            entry_raw = trade.get("entry_time_utc")
            if entry_raw is None:
                continue
            entry_ts = _ensure_utc(entry_raw)
            if not is_within_session_utc(entry_ts, sess_start, sess_end):
                reasons.append(
                    f"session_utc_violation: open trade at {entry_ts:%H:%M} UTC "
                    f"outside [{sess_start}, {sess_end}) UTC"
                )

        if not reasons:
            continue

        reason_text = "Legacy #6C audit: " + "; ".join(reasons)
        item: dict[str, Any] = {
            "candidate_id": cid,
            "strategy_name": cand.get("strategy_name"),
            "archetype": archetype,
            "session_window": f"{sess_start}-{sess_end} UTC",
            "reasons": reasons,
            "failure_reason": reason_text,
            "retired": False,
        }

        if retire and cid:
            with db_pool.connection() as conn:
                try:
                    conn.execute(
                        """
                        UPDATE paper_candidates
                        SET status = 'RETIRED',
                            shadow_paused = TRUE,
                            failure_reason = %s
                        WHERE candidate_id = %s
                        """,
                        (reason_text, cid),
                    )
                except Exception:
                    conn.execute(
                        """
                        UPDATE paper_candidates
                        SET status = 'RETIRED',
                            shadow_paused = TRUE
                        WHERE candidate_id = %s
                        """,
                        (cid,),
                    )

                metrics = cand.get("metrics_json")
                spec_hash = metrics.get("spec_hash") if isinstance(metrics, Mapping) else None
                if spec_hash:
                    try:
                        conn.execute(
                            """
                            UPDATE strategy_proposals
                            SET status = 'RETIRED',
                                failure_reason = %s,
                                updated_at = NOW()
                            WHERE spec_hash = %s
                            """,
                            (reason_text, str(spec_hash)),
                        )
                    except Exception:
                        logger.debug(
                            "Skipping strategy_proposals update in legacy #6C audit",
                            exc_info=True,
                        )
            try:
                from core.pod_dispatcher import update_seat_scorecard

                update_seat_scorecard(db_pool, "#4", "shadow_retirement")
            except Exception:
                logger.debug("Skipping #4 scorecard update in legacy #6C audit", exc_info=True)
            item["retired"] = True
            retired_ids.append(cid)

        flagged.append(item)

    occupied_after = max(0, len(candidates) - len(retired_ids))
    open_after = max(0, max_slots - occupied_after)
    woke_alpha = False
    if retire and retired_ids and open_after > 0 and wake_alpha_fn is not None:
        try:
            wake_alpha_fn(
                reason=f"legacy_audit_retired:{len(retired_ids)}",
                now_utc=utc_now,
            )
            woke_alpha = True
        except Exception:
            logger.warning("Failed to wake #2 Alpha after legacy #6C audit", exc_info=True)

    return {
        "audited": len(candidates),
        "flagged": flagged,
        "retired_count": len(retired_ids),
        "retired_ids": retired_ids,
        "max_slots": max_slots,
        "occupied_slots": occupied_after,
        "open_slots": open_after,
        "woke_alpha": woke_alpha,
        "evidence_bundle": build_candidate_evidence_bundle(
            candidate_ids=[str(c.get("candidate_id") or "") for c in candidates] or None,
            db_pool=db_pool,
        ),
    }


def _json_safe(value: Any) -> Any:
    """Recursively convert Python/DB values into deterministic JSON-serializable types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, datetime):
        return _ensure_utc(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def _decode_json_field(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except json.JSONDecodeError:
            return {}
    return {}


def _decode_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, tuple):
        return list(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return list(parsed)
        except json.JSONDecodeError:
            return []
    return []


def build_candidate_evidence_bundle(
    candidate_ids: Sequence[str] | str | None = None,
    *,
    db_pool: Any | None = None,
    include_paused: bool = True,
) -> dict[str, Any]:
    """Build a complete, read-only Postgres evidence bundle for #6C candidates.

    Joins `paper_candidates`, linked `pod_executions` / backtest artifacts,
    `qa_verdicts` / `audit_hash` & Red-Team notes, closed shadow stats,
    open positions (with duplicate-signal & session-boundary checks), and
    `is_archetype_implemented(archetype)` from `xau_backtester.py`.
    """
    if isinstance(candidate_ids, str):
        id_filters = [candidate_ids.strip().lower()] if candidate_ids.strip() else []
    else:
        id_filters = [
            str(cid).strip().lower()
            for cid in (candidate_ids or [])
            if str(cid).strip()
        ]

    if db_pool is None:
        return {
            "snapshot_type": "postgres_candidate_evidence_bundle",
            "read_only_complete": True,
            "db_available": False,
            "max_slots": SHADOW_MAX_SLOTS,
            "occupied_slots": 0,
            "open_slots": SHADOW_MAX_SLOTS,
            "candidate_count": 0,
            "candidates": [],
        }

    with db_pool.connection() as conn:
        status_clause = (
            "WHERE LOWER(status) IN "
            "('promoted', 'active', 'eligible', 'retired', 'winner_candidate', 'archived')"
            if id_filters
            else "WHERE LOWER(status) IN ('promoted', 'active', 'eligible')"
        )
        try:
            cand_rows = conn.execute(
                f"""
                SELECT candidate_id, task_id, execution_id, qa_id, strategy_name,
                       timeframe, metrics_json, red_team_notes, status, promoted_at,
                       created_at, COALESCE(shadow_paused, FALSE) AS shadow_paused
                FROM paper_candidates
                {status_clause}
                ORDER BY created_at DESC
                """
            ).fetchall()
        except Exception:
            cand_rows = conn.execute(
                f"""
                SELECT candidate_id, task_id, execution_id, qa_id, strategy_name,
                       timeframe, metrics_json, red_team_notes, status, promoted_at,
                       created_at
                FROM paper_candidates
                {status_clause}
                ORDER BY created_at DESC
                """
            ).fetchall()

        try:
            open_rows = conn.execute(
                f"""
                SELECT {", ".join(_PAPER_TRADE_COLUMNS)}
                FROM paper_trades
                WHERE status = 'OPEN'
                ORDER BY entry_time_utc ASC
                """
            ).fetchall()
        except Exception:
            open_rows = []

    all_candidates: list[dict[str, Any]] = []
    for row in cand_rows or []:
        if isinstance(row, Mapping):
            item = dict(row)
        else:
            item = {
                "candidate_id": str(row[0]),
                "task_id": str(row[1]) if len(row) > 1 and row[1] else "",
                "execution_id": str(row[2]) if len(row) > 2 and row[2] else None,
                "qa_id": str(row[3]) if len(row) > 3 and row[3] else None,
                "strategy_name": str(row[4] or "") if len(row) > 4 else "",
                "timeframe": str(row[5] or "15m") if len(row) > 5 else "15m",
                "metrics_json": _decode_json_field(row[6] if len(row) > 6 else {}),
                "red_team_notes": row[7] if len(row) > 7 else None,
                "status": str(row[8] or "promoted") if len(row) > 8 else "promoted",
                "promoted_at": row[9] if len(row) > 9 else None,
                "created_at": row[10] if len(row) > 10 else None,
                "shadow_paused": bool(row[11]) if len(row) > 11 else False,
            }
        item["metrics_json"] = _decode_json_field(item.get("metrics_json"))
        all_candidates.append(item)

    occupied_slots = sum(
        1
        for c in all_candidates
        if str(c.get("status") or "").lower() in {"promoted", "active"}
        and not bool(c.get("shadow_paused"))
    )

    selected: list[dict[str, Any]] = []
    for cand in all_candidates:
        cid_l = str(cand.get("candidate_id") or "").lower()
        tid_l = str(cand.get("task_id") or "").lower()
        if id_filters:
            if any(
                cid_l == f or cid_l.startswith(f) or tid_l == f or tid_l.startswith(f)
                for f in id_filters
            ):
                selected.append(cand)
        else:
            if str(cand.get("status") or "").lower() in {"promoted", "active", "eligible"}:
                if include_paused or not bool(cand.get("shadow_paused")):
                    selected.append(cand)

    open_trades_all: list[dict[str, Any]] = []
    sig_to_cids: dict[tuple[str, str, float, float, float], set[str]] = {}
    for raw_trade in open_rows or []:
        parsed_trade = _row_to_trade(raw_trade)
        if parsed_trade is None:
            continue
        open_trades_all.append(parsed_trade)
        entry_ts = _ensure_utc(parsed_trade["entry_time_utc"])
        sig = (
            entry_ts.isoformat(),
            str(parsed_trade.get("direction") or "").upper(),
            round(float(parsed_trade.get("entry_price") or 0.0), 4),
            round(float(parsed_trade.get("stop_loss") or 0.0), 4),
            round(float(parsed_trade.get("take_profit") or 0.0), 4),
        )
        sig_to_cids.setdefault(sig, set()).add(str(parsed_trade["candidate_id"]))

    bundles: list[dict[str, Any]] = []
    for cand in selected:
        cid = str(cand.get("candidate_id") or "")
        tid = str(cand.get("task_id") or "")
        archetype, resolved_tf, rr_target = resolve_candidate_config(cand)
        sess_start, sess_end = resolve_candidate_session_bounds(cand)
        arch_impl = is_archetype_implemented(archetype)

        exec_record: dict[str, Any] = {}
        qa_record: dict[str, Any] = {}
        closed_trades: list[dict[str, Any]] = []
        with db_pool.connection() as conn:
            if tid:
                try:
                    ex_row = conn.execute(
                        """
                        SELECT execution_id::text, task_id::text, seat_id, persona_used,
                               model_used, effective_spec, summary_text, artifact_json,
                               latency_ms, cost_usd, created_at
                        FROM pod_executions
                        WHERE task_id::text = %s
                        ORDER BY created_at DESC
                        LIMIT 1
                        """,
                        (tid,),
                    ).fetchone()
                    if ex_row is not None:
                        if isinstance(ex_row, Mapping):
                            exec_record = dict(ex_row)
                        else:
                            exec_record = {
                                "execution_id": ex_row[0],
                                "task_id": ex_row[1],
                                "seat_id": ex_row[2],
                                "persona_used": ex_row[3],
                                "model_used": ex_row[4],
                                "effective_spec": ex_row[5],
                                "summary_text": ex_row[6],
                                "artifact_json": _decode_json_field(ex_row[7]),
                                "latency_ms": ex_row[8],
                                "cost_usd": ex_row[9],
                                "created_at": ex_row[10],
                            }
                except Exception:
                    exec_record = {}

                try:
                    qa_row = conn.execute(
                        """
                        SELECT qa_id::text, execution_id::text, qa_persona, qa_model,
                               passed, defects, red_team_notes, latency_ms, cost_usd,
                               created_at
                        FROM qa_verdicts
                        WHERE task_id::text = %s
                        ORDER BY created_at DESC
                        LIMIT 1
                        """,
                        (tid,),
                    ).fetchone()
                    if qa_row is not None:
                        if isinstance(qa_row, Mapping):
                            qa_record = dict(qa_row)
                        else:
                            qa_record = {
                                "qa_id": qa_row[0],
                                "execution_id": qa_row[1],
                                "qa_persona": qa_row[2],
                                "qa_model": qa_row[3],
                                "passed": qa_row[4],
                                "defects": _decode_json_list(qa_row[5]),
                                "red_team_notes": qa_row[6],
                                "latency_ms": qa_row[7],
                                "cost_usd": qa_row[8],
                                "created_at": qa_row[9],
                            }
                except Exception:
                    qa_record = {}

            if cid:
                try:
                    closed_rows = conn.execute(
                        f"""
                        SELECT {", ".join(_PAPER_TRADE_COLUMNS)}
                        FROM paper_trades
                        WHERE candidate_id = %s
                          AND status = 'CLOSED'
                        ORDER BY exit_time_utc ASC, entry_time_utc ASC
                        """,
                        (cid,),
                    ).fetchall()
                    for tr in closed_rows or []:
                        parsed_c = _row_to_trade(tr)
                        if parsed_c is not None:
                            closed_trades.append(parsed_c)
                except Exception:
                    closed_trades = []

        artifact_json = _decode_json_field(exec_record.get("artifact_json"))
        cand_metrics = _decode_json_field(cand.get("metrics_json"))
        bt_metrics = _decode_json_field(artifact_json.get("backtest_metrics")) or cand_metrics
        audit_hash = (
            bt_metrics.get("audit_hash")
            or artifact_json.get("audit_hash")
            or cand_metrics.get("audit_hash")
            or bt_metrics.get("spec_hash")
            or cand_metrics.get("spec_hash")
        )
        red_team_text = str(
            qa_record.get("red_team_notes") or cand.get("red_team_notes") or ""
        ).strip()

        trade_stats = _compute_candidate_trade_stats(closed_trades)
        net_usd = round(sum(float(t.get("pnl_usd") or 0.0) for t in closed_trades), 2)
        closed_count = int(trade_stats["closed_trades"])
        wins_count = sum(
            1
            for t in closed_trades
            if float(t.get("pnl_pips") or 0.0) > 0 or float(t.get("pnl_usd") or 0.0) > 0
        )
        losses_count = max(0, closed_count - wins_count)
        win_rate_pct = round((wins_count / closed_count) * 100.0, 1) if closed_count else 0.0

        cand_open_positions: list[dict[str, Any]] = []
        session_violations = 0
        duplicate_count = 0
        for ot in open_trades_all:
            if str(ot.get("candidate_id") or "") != cid:
                continue
            entry_ts = _ensure_utc(ot["entry_time_utc"])
            in_session = is_within_session_utc(entry_ts, sess_start, sess_end)
            if not in_session:
                session_violations += 1
            sig = (
                entry_ts.isoformat(),
                str(ot.get("direction") or "").upper(),
                round(float(ot.get("entry_price") or 0.0), 4),
                round(float(ot.get("stop_loss") or 0.0), 4),
                round(float(ot.get("take_profit") or 0.0), 4),
            )
            peers = sorted(other for other in sig_to_cids.get(sig, set()) if other != cid)
            if peers:
                duplicate_count += 1
            cand_open_positions.append(
                {
                    "trade_id": ot.get("trade_id"),
                    "archetype": ot.get("archetype"),
                    "direction": ot.get("direction"),
                    "entry_time_utc": entry_ts.isoformat(),
                    "entry_price": float(ot.get("entry_price") or 0.0),
                    "stop_loss": float(ot.get("stop_loss") or 0.0),
                    "take_profit": float(ot.get("take_profit") or 0.0),
                    "stop_pips": float(ot.get("stop_pips") or 0.0),
                    "rr_target": float(ot.get("rr_target") or rr_target),
                    "in_session_utc": in_session,
                    "duplicate_with_candidates": peers,
                }
            )

        hygiene_flags: list[str] = []
        if not arch_impl:
            hygiene_flags.append("unimplemented_archetype")
        if session_violations > 0:
            hygiene_flags.append("open_trade_outside_session_utc")
        if duplicate_count > 0:
            hygiene_flags.append("duplicate_open_position")
        if archetype == "ny_po3_ifvg":
            hygiene_flags.append("dropped_archetype_ny_po3_ifvg")

        bundles.append(
            _json_safe(
                {
                    "candidate_id": cid,
                    "task_id": tid,
                    "execution_id": cand.get("execution_id") or exec_record.get("execution_id"),
                    "qa_id": cand.get("qa_id") or qa_record.get("qa_id"),
                    "strategy_name": cand.get("strategy_name"),
                    "archetype": archetype,
                    "is_archetype_implemented": arch_impl,
                    "timeframe": resolved_tf,
                    "rr_target": rr_target,
                    "declared_session_utc": f"{sess_start}-{sess_end} UTC",
                    "status": cand.get("status"),
                    "shadow_paused": bool(cand.get("shadow_paused")),
                    "promoted_at": cand.get("promoted_at"),
                    "created_at": cand.get("created_at"),
                    "backtest": {
                        "has_execution_record": bool(exec_record),
                        "persona_used": exec_record.get("persona_used"),
                        "model_used": exec_record.get("model_used"),
                        "effective_spec": exec_record.get("effective_spec"),
                        "summary_text": exec_record.get("summary_text"),
                        "audit_hash": audit_hash,
                        "spec_hash": bt_metrics.get("spec_hash") or cand_metrics.get("spec_hash"),
                        "git_head": bt_metrics.get("git_head") or cand_metrics.get("git_head"),
                        "lineage": artifact_json.get("lineage") or {},
                        "metrics": bt_metrics,
                        "oos_split": artifact_json.get("oos_split") or {},
                        "slippage_sensitivity": artifact_json.get("slippage_sensitivity") or {},
                    },
                    "blind_qa": {
                        "has_qa_verdict": bool(qa_record),
                        "passed": qa_record.get("passed"),
                        "qa_persona": qa_record.get("qa_persona"),
                        "qa_model": qa_record.get("qa_model"),
                        "defects": qa_record.get("defects") or [],
                        "audit_hash": audit_hash,
                        "red_team_critique": red_team_text or None,
                    },
                    "shadow_stats": {
                        "closed_trades": closed_count,
                        "wins": wins_count,
                        "losses": losses_count,
                        "win_rate_pct": win_rate_pct,
                        "profit_factor": float(trade_stats["profit_factor"]),
                        "net_pnl_pips": float(trade_stats["cumulative_pnl_pips"]),
                        "net_pnl_usd": net_usd,
                        "max_dd_pips": float(trade_stats["max_dd_pips"]),
                        "consecutive_losses": int(trade_stats["consecutive_losses"]),
                    },
                    "open_positions": cand_open_positions,
                    "open_count": len(cand_open_positions),
                    "duplicate_signals": duplicate_count,
                    "session_violations": session_violations,
                    "hygiene_flags": hygiene_flags,
                }
            )
        )

    return _json_safe(
        {
            "snapshot_type": "postgres_candidate_evidence_bundle",
            "read_only_complete": True,
            "db_available": True,
            "max_slots": SHADOW_MAX_SLOTS,
            "occupied_slots": occupied_slots,
            "open_slots": max(0, SHADOW_MAX_SLOTS - occupied_slots),
            "candidate_count": len(bundles),
            "candidates": bundles,
        }
    )


_AUDIT_VERB_RE = re.compile(
    r"\b(?:audit|evaluate|review|inspect|hygiene|retire|pause|verify)\b",
    re.IGNORECASE,
)
_AUDIT_SUBJECT_RE = re.compile(
    r"(?:#6c|shadow(?:[\s_-]?tracker)?|paper[\s_-]?candidates?|paper[\s_-]?trades?|candidate)",
    re.IGNORECASE,
)


def is_shadow_or_candidate_audit(
    text: str | None,
    *,
    target_seat: str | None = None,
    intent_lane: str | None = None,
    action_type: str | None = None,
) -> bool:
    """Return True when a delegation to #1 Nova or #4 Aegis audits #6C/shadow candidates."""
    normalized_seat = str(target_seat or "").strip().lstrip("#").upper()
    if normalized_seat and normalized_seat not in {"1", "4", "NOVA", "AEGIS"}:
        return False
    lane = str(intent_lane or "").strip().lower()
    if lane in {"shadow_audit", "candidate_audit", "legacy_audit"}:
        return True
    act = str(action_type or "").strip().lower()
    if act in {"shadow_audit", "audit_legacy_shadow"}:
        return True
    blob = str(text or "").strip()
    if not blob:
        return False
    if _AUDIT_SUBJECT_RE.search(blob):
        return bool(
            _AUDIT_VERB_RE.search(blob)
            or "legacy" in blob.lower()
            or "slot" in blob.lower()
        )
    return bool(
        _AUDIT_VERB_RE.search(blob)
        and "strateg" in blob.lower()
        and "backtest" not in blob.lower()
    )


def format_evidence_bundle_prompt_block(bundle: Mapping[str, Any]) -> str:
    """Serialize the Postgres candidate evidence bundle with strict verdict instructions."""
    serialized = json.dumps(_json_safe(dict(bundle)), indent=2, sort_keys=True)
    return "\n".join(
        [
            "AUTHORITATIVE READ-ONLY POSTGRES SNAPSHOT (COMPLETE EVIDENCE BUNDLE):",
            (
                "This attached JSON bundle is the COMPLETE read-only snapshot from Postgres "
                "(paper_candidates, pod_executions, qa_verdicts/audit_hash, red_team_notes, "
                "closed shadow trade stats, open positions, and "
                "xau_backtester.is_archetype_implemented)."
            ),
            (
                "Do NOT return COUNTER requesting missing artifacts. Issue a definitive verdict "
                "(APPROVE, RETIRE, or PAUSE per candidate; map to greenlit/veto when using "
                "Nova's gate schema) directly from this snapshot."
            ),
            "",
            "Candidate Evidence Bundle JSON:",
            serialized,
        ]
    )


def _row_to_trade(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    if isinstance(row, Mapping):
        data = dict(row)
    else:
        data = {
            col: (row[idx] if idx < len(row) else None)
            for idx, col in enumerate(_PAPER_TRADE_COLUMNS)
        }
    return {
        "trade_id": str(data.get("trade_id") or ""),
        "candidate_id": str(data.get("candidate_id") or ""),
        "archetype": str(data.get("archetype") or ""),
        "direction": str(data.get("direction") or ""),
        "status": str(data.get("status") or "OPEN"),
        "entry_time_utc": data.get("entry_time_utc"),
        "entry_price": float(data["entry_price"]) if data.get("entry_price") is not None else 0.0,
        "stop_loss": float(data["stop_loss"]) if data.get("stop_loss") is not None else 0.0,
        "take_profit": float(data["take_profit"]) if data.get("take_profit") is not None else 0.0,
        "stop_pips": float(data["stop_pips"]) if data.get("stop_pips") is not None else 0.0,
        "rr_target": float(data["rr_target"]) if data.get("rr_target") is not None else 0.0,
        "exit_time_utc": data.get("exit_time_utc"),
        "exit_price": float(data["exit_price"]) if data.get("exit_price") is not None else None,
        "exit_reason": data.get("exit_reason"),
        "pnl_pips": float(data["pnl_pips"]) if data.get("pnl_pips") is not None else None,
        "pnl_usd": float(data["pnl_usd"]) if data.get("pnl_usd") is not None else None,
        "bar_timestamp_utc": data.get("bar_timestamp_utc"),
    }


def ensure_shadow_schema(db_pool: Any) -> None:
    """Create paper_trades table & indexes idempotently."""
    if db_pool is None:
        return
    statements = (
        """
        CREATE TABLE IF NOT EXISTS paper_trades (
            trade_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            candidate_id UUID NOT NULL,
            archetype TEXT NOT NULL,
            direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
            status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'CLOSED')),
            entry_time_utc TIMESTAMPTZ NOT NULL,
            entry_price DOUBLE PRECISION NOT NULL,
            stop_loss DOUBLE PRECISION NOT NULL,
            take_profit DOUBLE PRECISION NOT NULL,
            stop_pips DOUBLE PRECISION NOT NULL,
            rr_target DOUBLE PRECISION NOT NULL,
            exit_time_utc TIMESTAMPTZ NULL,
            exit_price DOUBLE PRECISION NULL,
            exit_reason TEXT NULL,
            pnl_pips DOUBLE PRECISION NULL,
            pnl_usd DOUBLE PRECISION NULL,
            bar_timestamp_utc TIMESTAMPTZ NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (candidate_id, entry_time_utc)
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_paper_trades_status_entry
            ON paper_trades (status, entry_time_utc DESC)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_paper_trades_candidate_status
            ON paper_trades (candidate_id, status)
        """,
    )
    with db_pool.connection() as conn:
        for stmt in statements:
            conn.execute(stmt)
        try:
            conn.execute(
                "ALTER TABLE paper_candidates "
                "ADD COLUMN IF NOT EXISTS shadow_paused BOOLEAN NOT NULL DEFAULT FALSE"
            )
        except Exception:
            logger.debug("Skipping shadow_paused alter on paper_candidates", exc_info=True)
        try:
            conn.execute(
                "ALTER TABLE paper_trades "
                "DROP CONSTRAINT IF EXISTS paper_trades_exit_reason_check"
            )
        except Exception:
            logger.debug("Skipping paper_trades_exit_reason_check drop", exc_info=True)


def _load_candidate_status_map(conn: Any) -> dict[str, tuple[str, bool]]:
    """Load `{candidate_id: (status_lower, shadow_paused)}` across all candidates."""
    try:
        rows = conn.execute(
            """
            SELECT candidate_id::text, task_id::text, execution_id::text, qa_id::text,
                   strategy_name, timeframe, metrics_json, red_team_notes,
                   status, promoted_at, created_at,
                   COALESCE(shadow_paused, FALSE) AS shadow_paused
            FROM paper_candidates
            ORDER BY created_at DESC
            """
        ).fetchall()
    except Exception:
        try:
            rows = conn.execute(
                """
                SELECT candidate_id::text, status, FALSE AS shadow_paused
                FROM paper_candidates
                """
            ).fetchall()
        except Exception:
            return {}

    status_map: dict[str, tuple[str, bool]] = {}
    for row in rows or []:
        if isinstance(row, Mapping):
            cid = str(row.get("candidate_id") or "")
            st = str(row.get("status") or "").strip().lower()
            paused = bool(row.get("shadow_paused"))
        elif len(row) >= 12:
            cid = str(row[0] or "")
            st = str(row[8] or "").strip().lower()
            paused = bool(row[11])
        elif len(row) >= 9:
            cid = str(row[0] or "")
            st = str(row[6] or "").strip().lower()
            paused = bool(row[8])
        elif len(row) >= 3:
            cid = str(row[0] or "")
            st = str(row[1] or "").strip().lower()
            paused = bool(row[2])
        else:
            continue
        if cid:
            status_map[cid] = (st, paused)
    return status_map


def _is_orphan_candidate(cand_info: tuple[str, bool] | None) -> bool:
    if cand_info is None:
        return True
    c_status, c_paused = cand_info
    if c_paused:
        return True
    return c_status not in {"promoted", "active", "winner_candidate"}


def find_orphan_open_shadow_trades(
    db_pool: Any,
    *,
    trade_ids: Sequence[str] | None = None,
    only_retired_or_paused: bool = True,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Find OPEN shadow trades matching `trade_ids` (prefix/exact) and orphan/retired rules."""
    if db_pool is None:
        return [], [], [str(tid).strip() for tid in (trade_ids or []) if str(tid).strip()]

    id_filters = (
        [str(tid).strip().lower() for tid in trade_ids if str(tid).strip()]
        if trade_ids is not None
        else None
    )

    with db_pool.connection() as conn:
        open_rows = conn.execute(
            f"""
            SELECT {", ".join(_PAPER_TRADE_COLUMNS)}
            FROM paper_trades
            WHERE status = 'OPEN'
            ORDER BY entry_time_utc ASC
            """
        ).fetchall()
        cand_map = _load_candidate_status_map(conn)

    open_trades: list[dict[str, Any]] = []
    for raw in open_rows or []:
        parsed = _row_to_trade(raw)
        if parsed is not None:
            open_trades.append(parsed)

    matched: list[dict[str, Any]] = []
    skipped_active: list[str] = []
    matched_filters: set[str] = set()

    for trade in open_trades:
        tid = str(trade.get("trade_id") or "")
        tid_l = tid.lower()
        if id_filters is not None:
            hits = [f for f in id_filters if tid_l == f or tid_l.startswith(f)]
            if not hits:
                continue
            matched_filters.update(hits)

        cid = str(trade.get("candidate_id") or "")
        is_orphan = _is_orphan_candidate(cand_map.get(cid))
        if only_retired_or_paused and not is_orphan:
            skipped_active.append(tid)
            continue
        matched.append(trade)

    not_found = (
        [f for f in id_filters if f not in matched_filters]
        if id_filters is not None
        else []
    )
    return matched, skipped_active, not_found


def close_shadow_trades(
    db_pool: Any,
    trade_ids: Sequence[str] | None = None,
    reason: str = "manual_founder_close",
    *,
    now_utc: datetime | None = None,
    only_retired_or_paused: bool = True,
) -> dict[str, Any]:
    """Mark open shadow trades on retired/paused candidates as CLOSED."""
    resolved_reason = str(reason or "manual_founder_close").strip() or "manual_founder_close"
    if db_pool is None:
        return {
            "ok": False,
            "reason": "no_db_pool",
            "closed_count": 0,
            "closed_trade_ids": [],
            "closed_trades": [],
            "skipped_active_trade_ids": [],
            "not_found_trade_ids": [str(t).strip() for t in (trade_ids or []) if str(t).strip()],
        }

    with db_pool.connection() as conn:
        try:
            conn.execute(
                "ALTER TABLE paper_trades DROP CONSTRAINT IF EXISTS paper_trades_exit_reason_check"
            )
        except Exception:
            logger.debug("Skipping paper_trades_exit_reason_check drop", exc_info=True)

    targets, skipped_active, not_found = find_orphan_open_shadow_trades(
        db_pool,
        trade_ids=trade_ids,
        only_retired_or_paused=only_retired_or_paused,
    )

    utc_now = _ensure_utc(now_utc or datetime.now(UTC))
    reason_upper = resolved_reason.upper()
    is_void_or_manual = reason_upper not in {"TP", "SL", "FLAT_CUTOFF"} or any(
        tok in resolved_reason.lower() for tok in ("manual", "void", "orphan", "founder")
    )

    sql_close = f"""
        UPDATE paper_trades
        SET status = 'CLOSED',
            exit_time_utc = %s,
            exit_price = %s,
            exit_reason = %s,
            pnl_pips = %s,
            pnl_usd = %s
        WHERE trade_id = %s
          AND status = 'OPEN'
        RETURNING {", ".join(_PAPER_TRADE_COLUMNS)}
    """

    closed_trades: list[dict[str, Any]] = []
    with db_pool.connection() as conn:
        for trade in targets:
            entry_price = float(trade.get("entry_price") or 0.0)
            stop_pips = float(trade.get("stop_pips") or 0.0)
            direction = str(trade.get("direction") or "LONG").upper()
            if is_void_or_manual:
                exit_price = round(entry_price, 2)
                pnl_pips = 0.0
                pnl_usd = 0.0
            else:
                if reason_upper == "TP":
                    exit_price = round(float(trade.get("take_profit") or entry_price), 2)
                elif reason_upper == "SL":
                    exit_price = round(float(trade.get("stop_loss") or entry_price), 2)
                else:
                    exit_price = round(entry_price, 2)
                delta = (
                    exit_price - entry_price
                    if direction == "LONG"
                    else entry_price - exit_price
                )
                pnl_pips = round(price_to_pips(delta), 2)
                pnl_usd = compute_shadow_pnl_usd(pnl_pips, stop_pips)

            row = conn.execute(
                sql_close,
                (
                    utc_now,
                    exit_price,
                    resolved_reason,
                    pnl_pips,
                    pnl_usd,
                    trade["trade_id"],
                ),
            ).fetchone()
            parsed = _row_to_trade(row)
            if parsed is not None:
                closed_trades.append(parsed)

    return {
        "ok": True,
        "closed_count": len(closed_trades),
        "closed_trade_ids": [t["trade_id"] for t in closed_trades],
        "closed_trades": closed_trades,
        "skipped_active_trade_ids": skipped_active,
        "not_found_trade_ids": not_found,
        "reason": resolved_reason,
    }


class ShadowTracker:
    """Live forward shadow-tracking engine for promoted Paper-Sim (#6C) strategies."""

    def __init__(
        self,
        db_pool: Any,
        *,
        settings: Settings | None = None,
        send_telegram_fn: Callable[..., Any] | None = None,
        bar_fetcher: Callable[[str, datetime], Sequence[OhlcBar]] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        http_client: httpx.Client | None = None,
        wake_alpha_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.db_pool = db_pool
        self.settings = settings or get_settings()
        self.send_telegram_fn = send_telegram_fn
        self.bar_fetcher = bar_fetcher
        self.now_fn = now_fn or (lambda: datetime.now(UTC))
        self.http_client = http_client
        self.wake_alpha_fn = wake_alpha_fn

        self._bars_5m: deque[OhlcBar] = deque(maxlen=MAX_BUFFER_BARS)
        self._bars_15m: deque[OhlcBar] = deque(maxlen=MAX_BUFFER_BARS)
        self._last_processed_ts: dict[str, datetime | None] = {"5m": None, "15m": None}
        self._cached_5m_boundary: datetime | None = None
        self._cached_5m_bars: list[OhlcBar] = []
        self._last_daily_summary_date: date | None = None
        self._last_cutoff_eval_date: date | None = None

    def _emit_telegram(self, html_text: str) -> None:
        if self.send_telegram_fn is None:
            return
        try:
            self.send_telegram_fn(html_text, parse_mode="HTML")
        except TypeError:
            self.send_telegram_fn(html_text)
        except Exception:
            logger.warning("Failed to send shadow tracker Telegram alert", exc_info=True)

    def _fetch_bars(self, timeframe: str, now_utc: datetime) -> list[OhlcBar]:
        if self.bar_fetcher is not None:
            raw = list(self.bar_fetcher(timeframe, now_utc))
            normalized = [
                OhlcBar(
                    ts=_ensure_utc(b.ts),
                    open=float(b.open),
                    high=float(b.high),
                    low=float(b.low),
                    close=float(b.close),
                    volume=float(b.volume),
                    timeframe=timeframe,
                )
                for b in raw
            ]
            normalized.sort(key=lambda b: b.ts)
            return normalized[-MAX_BUFFER_BARS:]

        boundary = bar_boundary_5m(now_utc)
        if self._cached_5m_boundary != boundary or not self._cached_5m_bars:
            raw_5m = fetch_completed_bars(
                "5m",
                settings=self.settings,
                now_utc=now_utc,
                http_client=self.http_client,
            )
            normalized_5m = [
                OhlcBar(
                    ts=_ensure_utc(b.ts),
                    open=float(b.open),
                    high=float(b.high),
                    low=float(b.low),
                    close=float(b.close),
                    volume=float(b.volume),
                    timeframe="5m",
                )
                for b in raw_5m
            ]
            normalized_5m.sort(key=lambda b: b.ts)
            self._cached_5m_boundary = boundary
            self._cached_5m_bars = normalized_5m[-MAX_BUFFER_BARS:]

        if _timeframe_minutes(timeframe) == 5:
            return list(self._cached_5m_bars)
        return resample_5m_to_15m_bars(self._cached_5m_bars, now_utc=now_utc)

    def _ingest_bars(self, timeframe: str, bars: Sequence[OhlcBar]) -> list[OhlcBar]:
        buf = self._bars_5m if timeframe == "5m" else self._bars_15m
        seen = {b.ts for b in buf}
        last_ts = self._last_processed_ts.get(timeframe)
        newly_closed: list[OhlcBar] = []
        for bar in bars:
            if bar.ts not in seen:
                buf.append(bar)
                seen.add(bar.ts)
            if last_ts is None or bar.ts > last_ts:
                newly_closed.append(bar)
        if newly_closed:
            self._last_processed_ts[timeframe] = newly_closed[-1].ts
        return newly_closed

    def _list_active_candidates(self) -> list[dict[str, Any]]:
        if self.db_pool is None:
            return []
        sql = """
            SELECT candidate_id, task_id, execution_id, qa_id, strategy_name,
                   timeframe, metrics_json, red_team_notes, status, promoted_at, created_at,
                   COALESCE(shadow_paused, FALSE) AS shadow_paused
            FROM paper_candidates
            WHERE LOWER(status) IN ('promoted', 'active')
              AND NOT COALESCE(shadow_paused, FALSE)
            ORDER BY created_at DESC
        """
        with self.db_pool.connection() as conn:
            rows = conn.execute(sql).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows or []:
            if isinstance(row, Mapping):
                results.append(dict(row))
            else:
                results.append(
                    {
                        "candidate_id": str(row[0]),
                        "task_id": str(row[1]),
                        "execution_id": str(row[2]) if row[2] else None,
                        "qa_id": str(row[3]) if row[3] else None,
                        "strategy_name": str(row[4] or ""),
                        "timeframe": str(row[5] or "15m"),
                        "metrics_json": row[6] if isinstance(row[6], Mapping) else {},
                        "red_team_notes": row[7],
                        "status": str(row[8] or "promoted"),
                        "promoted_at": row[9],
                        "created_at": row[10],
                        "shadow_paused": bool(row[11]) if len(row) > 11 else False,
                    }
                )
        return results

    def _list_open_trades(self) -> list[dict[str, Any]]:
        if self.db_pool is None:
            return []
        sql = f"""
            SELECT {", ".join(_PAPER_TRADE_COLUMNS)}
            FROM paper_trades
            WHERE status = 'OPEN'
            ORDER BY entry_time_utc ASC
        """
        with self.db_pool.connection() as conn:
            rows = conn.execute(sql).fetchall()
        trades: list[dict[str, Any]] = []
        for row in rows or []:
            t = _row_to_trade(row)
            if t is not None:
                trades.append(t)
        return trades

    def _list_closed_trades(self, limit: int = 200) -> list[dict[str, Any]]:
        if self.db_pool is None:
            return []
        sql = f"""
            SELECT {", ".join(_PAPER_TRADE_COLUMNS)}
            FROM paper_trades
            WHERE status = 'CLOSED'
            ORDER BY exit_time_utc DESC
            LIMIT %s
        """
        with self.db_pool.connection() as conn:
            rows = conn.execute(sql, (max(1, int(limit)),)).fetchall()
        trades: list[dict[str, Any]] = []
        for row in rows or []:
            t = _row_to_trade(row)
            if t is not None:
                trades.append(t)
        return trades

    def _close_trade(
        self,
        trade: Mapping[str, Any],
        *,
        exit_time_utc: datetime,
        exit_price: float,
        exit_reason: str,
    ) -> dict[str, Any] | None:
        entry_price = float(trade["entry_price"])
        stop_pips = float(trade["stop_pips"])
        direction = str(trade["direction"]).upper()
        if direction == "LONG":
            pnl_pips = round(price_to_pips(exit_price - entry_price), 2)
        else:
            pnl_pips = round(price_to_pips(entry_price - exit_price), 2)
        pnl_usd = compute_shadow_pnl_usd(pnl_pips, stop_pips)

        sql = f"""
            UPDATE paper_trades
            SET status = 'CLOSED',
                exit_time_utc = %s,
                exit_price = %s,
                exit_reason = %s,
                pnl_pips = %s,
                pnl_usd = %s
            WHERE trade_id = %s
              AND status = 'OPEN'
            RETURNING {", ".join(_PAPER_TRADE_COLUMNS)}
        """
        with self.db_pool.connection() as conn:
            row = conn.execute(
                sql,
                (
                    _ensure_utc(exit_time_utc),
                    round(exit_price, 2),
                    exit_reason,
                    pnl_pips,
                    pnl_usd,
                    trade["trade_id"],
                ),
            ).fetchone()
        return _row_to_trade(row)

    def _has_duplicate_trade_signal(
        self,
        *,
        entry_time_utc: datetime,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
    ) -> bool:
        """Block two candidates from opening identical timestamp+side+entry+sl+tp trades."""
        if self.db_pool is None:
            return False
        sql = """
            SELECT trade_id
            FROM paper_trades
            WHERE entry_time_utc = %s
              AND direction = %s
              AND entry_price = %s
              AND stop_loss = %s
              AND take_profit = %s
            LIMIT 1
        """
        with self.db_pool.connection() as conn:
            row = conn.execute(
                sql,
                (
                    _ensure_utc(entry_time_utc),
                    direction.upper(),
                    round(entry_price, 2),
                    round(stop_loss, 2),
                    round(take_profit, 2),
                ),
            ).fetchone()
        return row is not None

    def _open_trade(
        self,
        *,
        candidate_id: str,
        archetype: str,
        direction: str,
        bar: OhlcBar,
        stop_pips: float,
        rr_target: float,
        candidate: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        bar_ts = _ensure_utc(bar.ts)
        if candidate is not None:
            session_start_utc, session_end_utc = resolve_candidate_session_bounds(candidate)
            if not is_within_session_utc(bar_ts, session_start_utc, session_end_utc):
                return None

        entry_price, stop_loss, take_profit = _compute_trade_levels(
            direction=direction,
            raw_price=float(bar.close),
            stop_pips=stop_pips,
            rr_target=rr_target,
        )
        if self._has_duplicate_trade_signal(
            entry_time_utc=bar_ts,
            direction=direction,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
        ):
            logger.info(
                "Blocked duplicate #6C signal for candidate %s (%s %s @ %.2f)",
                candidate_id[:8],
                direction,
                bar_ts.isoformat(),
                entry_price,
            )
            return None

        trade_id = str(uuid4())
        sql = f"""
            INSERT INTO paper_trades (
                trade_id, candidate_id, archetype, direction, status,
                entry_time_utc, entry_price, stop_loss, take_profit,
                stop_pips, rr_target, bar_timestamp_utc
            )
            VALUES (%s, %s, %s, %s, 'OPEN', %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (candidate_id, entry_time_utc) DO NOTHING
            RETURNING {", ".join(_PAPER_TRADE_COLUMNS)}
        """
        with self.db_pool.connection() as conn:
            row = conn.execute(
                sql,
                (
                    trade_id,
                    candidate_id,
                    archetype,
                    direction,
                    bar_ts,
                    entry_price,
                    stop_loss,
                    take_profit,
                    round(stop_pips, 2),
                    round(rr_target, 2),
                    bar_ts,
                ),
            ).fetchone()
        return _row_to_trade(row)

    def _evaluate_open_trade_against_bar(
        self,
        trade: Mapping[str, Any],
        bar: OhlcBar,
    ) -> dict[str, Any] | None:
        bar_ts = _ensure_utc(bar.ts)
        entry_ts = _ensure_utc(trade["entry_time_utc"])
        if bar_ts <= entry_ts:
            return None

        direction = str(trade["direction"]).upper()
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])

        # Always check SL before TP on ambiguous bars
        if direction == "LONG":
            if bar.low <= sl:
                return self._close_trade(
                    trade, exit_time_utc=bar_ts, exit_price=sl, exit_reason="SL"
                )
            if bar.high >= tp:
                return self._close_trade(
                    trade, exit_time_utc=bar_ts, exit_price=tp, exit_reason="TP"
                )
        else:
            if bar.high >= sl:
                return self._close_trade(
                    trade, exit_time_utc=bar_ts, exit_price=sl, exit_reason="SL"
                )
            if bar.low <= tp:
                return self._close_trade(
                    trade, exit_time_utc=bar_ts, exit_price=tp, exit_reason="TP"
                )

        if is_flat_cutoff_utc(bar_ts) or bar_ts.date() > entry_ts.date():
            return self._close_trade(
                trade,
                exit_time_utc=bar_ts,
                exit_price=float(bar.close),
                exit_reason="FLAT_CUTOFF",
            )
        return None

    def _process_closed_bar(
        self,
        bar: OhlcBar,
        candidates: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        opened: list[dict[str, Any]] = []
        closed: list[dict[str, Any]] = []

        cand_map: dict[str, Mapping[str, Any]] = {
            str(cand["candidate_id"]): cand for cand in candidates
        }
        cand_tf_map: dict[str, str] = {}
        for cand in candidates:
            _, tf, _ = resolve_candidate_config(cand)
            cand_tf_map[str(cand["candidate_id"])] = tf

        # 1. Update OPEN trades first (silent to Postgres; no per-trade Telegram alerts)
        open_trades = self._list_open_trades()
        open_candidate_ids: set[str] = set()
        for trade in open_trades:
            cid = str(trade["candidate_id"])
            trade_tf = cand_tf_map.get(cid, bar.timeframe)
            if trade_tf == bar.timeframe:
                closed_trade = self._evaluate_open_trade_against_bar(trade, bar)
                if closed_trade is not None:
                    closed.append(closed_trade)
                    if cid in cand_map:
                        evaluate_shadow_candidate_health(
                            self.db_pool,
                            cand_map[cid],
                            now_utc=_ensure_utc(bar.ts),
                            send_telegram_fn=self.send_telegram_fn,
                            wake_alpha_fn=self.wake_alpha_fn,
                        )
                    continue
            open_candidate_ids.add(cid)

        # 2. Evaluate ACTIVE candidates for new entries on this bar's timeframe
        bars_5m_list = list(self._bars_5m)
        bars_15m_list = list(self._bars_15m)
        seen_signals: set[tuple[str, str, float, float, float]] = set()
        for cand in candidates:
            cid = str(cand["candidate_id"])
            if cid in open_candidate_ids:
                continue
            _, cand_tf, _ = resolve_candidate_config(cand)
            if cand_tf != bar.timeframe:
                continue
            signal = evaluate_candidate_signal(cand, bars_5m_list, bars_15m_list, bar)
            if signal is None:
                continue
            direction = str(signal["direction"])
            stop_pips = float(signal["stop_pips"])
            rr_target = float(signal["rr_target"])
            entry_price, stop_loss, take_profit = _compute_trade_levels(
                direction=direction,
                raw_price=float(bar.close),
                stop_pips=stop_pips,
                rr_target=rr_target,
            )
            sig_key = (
                _ensure_utc(bar.ts).isoformat(),
                direction.upper(),
                entry_price,
                stop_loss,
                take_profit,
            )
            if sig_key in seen_signals:
                continue
            new_trade = self._open_trade(
                candidate_id=cid,
                archetype=str(signal["archetype"]),
                direction=direction,
                bar=bar,
                stop_pips=stop_pips,
                rr_target=rr_target,
                candidate=cand,
            )
            if new_trade is not None:
                seen_signals.add(sig_key)
                opened.append(new_trade)
                open_candidate_ids.add(cid)

        return opened, closed

    def maybe_send_daily_summary(
        self,
        now_utc: datetime,
        *,
        force: bool = False,
    ) -> bool:
        """Emit 20:50 UTC daily shadow summary card once per UTC day."""
        utc_dt = _ensure_utc(now_utc)
        if not force:
            minute_of_day = utc_dt.hour * 60 + utc_dt.minute
            if minute_of_day < (DAILY_SUMMARY_HOUR_UTC * 60 + DAILY_SUMMARY_MINUTE_UTC):
                return False
        if self._last_daily_summary_date == utc_dt.date() and not force:
            return False

        from bot.telegram_cards import format_shadow_daily_summary_card

        status_data = self.get_shadow_status()
        card = format_shadow_daily_summary_card(status_data, utc_date=utc_dt.date().isoformat())
        self._emit_telegram(card)
        self._last_daily_summary_date = utc_dt.date()
        return True

    def tick(self, *, now_utc: datetime | None = None, force: bool = False) -> dict[str, Any]:
        """Run one shadow-tracker tick: fetch completed bars, update positions, evaluate entries."""
        utc_now = _ensure_utc(now_utc or self.now_fn())
        if not force and is_market_closed_utc(utc_now):
            return {
                "skipped": True,
                "reason": "market_closed",
                "utc_now": utc_now.isoformat(),
                "opened": [],
                "closed": [],
                "daily_summary_sent": False,
            }

        ensure_shadow_schema(self.db_pool)

        bars_5m = self._fetch_bars("5m", utc_now)
        bars_15m = self._fetch_bars("15m", utc_now)
        new_5m = self._ingest_bars("5m", bars_5m)
        new_15m = self._ingest_bars("15m", bars_15m)

        candidates = self._list_active_candidates()
        opened_all: list[dict[str, Any]] = []
        closed_all: list[dict[str, Any]] = []

        # Process newly closed bars in chronological order
        combined = sorted(
            [*new_5m, *new_15m],
            key=lambda b: (b.ts, 0 if b.timeframe == "5m" else 1),
        )
        for bar in combined:
            opened, closed = self._process_closed_bar(bar, candidates)
            opened_all.extend(opened)
            closed_all.extend(closed)

        health_reports: list[dict[str, Any]] = []
        if is_flat_cutoff_utc(utc_now) and self._last_cutoff_eval_date != utc_now.date():
            self._last_cutoff_eval_date = utc_now.date()
            closed_cids = {str(t.get("candidate_id") or "") for t in closed_all}
            for cand in candidates:
                if str(cand.get("candidate_id") or "") not in closed_cids:
                    health_reports.append(
                        evaluate_shadow_candidate_health(
                            self.db_pool,
                            cand,
                            now_utc=utc_now,
                            send_telegram_fn=self.send_telegram_fn,
                            wake_alpha_fn=self.wake_alpha_fn,
                        )
                    )

        summary_sent = self.maybe_send_daily_summary(utc_now, force=False)
        return {
            "skipped": False,
            "utc_now": utc_now.isoformat(),
            "new_bars_5m": len(new_5m),
            "new_bars_15m": len(new_15m),
            "opened": opened_all,
            "closed": closed_all,
            "health_reports": health_reports,
            "daily_summary_sent": summary_sent,
        }

    def pause_candidate(self, id_prefix: str) -> dict[str, Any] | None:
        """Pause live shadow tracking for a candidate matching candidate_id or task_id prefix."""
        return self._set_candidate_paused(id_prefix, paused=True)

    def resume_candidate(self, id_prefix: str) -> dict[str, Any] | None:
        """Resume live shadow tracking for a paused candidate."""
        return self._set_candidate_paused(id_prefix, paused=False)

    def close_shadow_trades(
        self,
        trade_ids: Sequence[str] | None = None,
        reason: str = "manual_founder_close",
        *,
        now_utc: datetime | None = None,
        only_retired_or_paused: bool = True,
    ) -> dict[str, Any]:
        """Mark open shadow trades on retired/paused candidates as CLOSED."""
        return close_shadow_trades(
            self.db_pool,
            trade_ids=trade_ids,
            reason=reason,
            now_utc=now_utc or self.now_fn(),
            only_retired_or_paused=only_retired_or_paused,
        )

    def _set_candidate_paused(self, id_prefix: str, *, paused: bool) -> dict[str, Any] | None:
        prefix = (id_prefix or "").strip().lower()
        if not prefix or self.db_pool is None:
            return None
        sql = """
            UPDATE paper_candidates
            SET shadow_paused = %s
            WHERE (
                candidate_id::text = %s OR candidate_id::text LIKE %s
                OR task_id::text = %s OR task_id::text LIKE %s
            )
              AND LOWER(status) IN ('promoted', 'active')
            RETURNING candidate_id, task_id, strategy_name, timeframe, status, shadow_paused
        """
        like_pat = f"{prefix}%"
        with self.db_pool.connection() as conn:
            row = conn.execute(sql, (paused, prefix, like_pat, prefix, like_pat)).fetchone()
        if row is None:
            return None
        if isinstance(row, Mapping):
            return dict(row)
        return {
            "candidate_id": str(row[0]),
            "task_id": str(row[1]),
            "strategy_name": str(row[2] or ""),
            "timeframe": str(row[3] or "15m"),
            "status": str(row[4] or "promoted"),
            "shadow_paused": bool(row[5]),
        }

    def get_shadow_status(self) -> dict[str, Any]:
        """Return active #6C bench, open positions, and closed shadow performance stats."""
        active_candidates = self._list_active_candidates()
        open_trades = self._list_open_trades()
        closed_trades = self._list_closed_trades(limit=500)

        wins = sum(1 for t in closed_trades if (t.get("pnl_usd") or 0.0) > 0)
        total_closed = len(closed_trades)
        win_rate = round((wins / total_closed) * 100.0, 1) if total_closed else 0.0
        gross_profit = sum(
            float(t["pnl_usd"]) for t in closed_trades if (t.get("pnl_usd") or 0.0) > 0
        )
        gross_loss = abs(
            sum(float(t["pnl_usd"]) for t in closed_trades if (t.get("pnl_usd") or 0.0) < 0)
        )
        profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (
            99.99 if gross_profit > 0 else 0.0
        )
        net_pnl_usd = round(sum(float(t.get("pnl_usd") or 0.0) for t in closed_trades), 2)
        net_pnl_pips = round(sum(float(t.get("pnl_pips") or 0.0) for t in closed_trades), 2)
        occupied_slots = sum(1 for c in active_candidates if not c.get("shadow_paused"))
        max_slots = SHADOW_MAX_SLOTS
        open_slots = max(0, max_slots - occupied_slots)

        return {
            "active_candidates": active_candidates,
            "open_trades": open_trades,
            "closed_trades": closed_trades,
            "max_slots": max_slots,
            "occupied_slots": occupied_slots,
            "open_slots": open_slots,
            "stats": {
                "closed_count": total_closed,
                "wins": wins,
                "losses": total_closed - wins,
                "win_rate_pct": win_rate,
                "profit_factor": profit_factor,
                "net_pnl_usd": net_pnl_usd,
                "net_pnl_pips": net_pnl_pips,
                "max_slots": max_slots,
                "occupied_slots": occupied_slots,
                "open_slots": open_slots,
            },
        }
