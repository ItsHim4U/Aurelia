"""Reusable, vectorized technical indicators with zero lookahead bias.

All functions operate strictly causally on historical bars up to and including
bar ``i`` so that ``fn(df.iloc[:k])`` equals ``fn(df).iloc[:k]`` for every
prefix ``k``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_period(period: int, name: str = "period") -> None:
    if period < 1:
        raise ValueError(f"{name} must be >= 1, got {period}.")


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average over ``period`` bars (causal rolling window)."""
    _validate_period(period)
    s = pd.Series(series, dtype="float64")
    return s.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average with ``span=period`` (causal)."""
    _validate_period(period)
    s = pd.Series(series, dtype="float64")
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range using Wilder's smoothing (causal)."""
    _validate_period(period)
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    prev_close = df["close"].astype("float64").shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (0-100) using Wilder's smoothing (causal)."""
    _validate_period(period)
    s = pd.Series(series, dtype="float64")
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # Where avg_loss == 0 and avg_gain > 0 -> 100.0; both 0 -> 50.0
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_loss_zero = (avg_loss == 0.0) & (avg_gain > 0.0)
    out = out.where(~only_loss_zero, 100.0)
    out = out.where(~both_zero, 50.0)
    return out


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Intraday Volume-Weighted Average Price resetting daily at ``00:00 UTC``."""
    if df.empty:
        return pd.Series([], index=df.index, dtype="float64")

    if "ts" in df.columns:
        ts = pd.to_datetime(df["ts"], utc=True)
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    else:
        raise ValueError("DataFrame must have a 'ts' column or DatetimeIndex for session_vwap.")

    typical_price = (
        df["high"].astype("float64") + df["low"].astype("float64") + df["close"].astype("float64")
    ) / 3.0
    if "volume" in df.columns:
        vol = df["volume"].astype("float64").clip(lower=0.0)
    else:
        vol = pd.Series(1.0, index=df.index, dtype="float64")

    utc_day = pd.Series(ts.dt.floor("D").values, index=df.index)
    pv = typical_price * vol
    cum_pv = pv.groupby(utc_day, sort=False).cumsum()
    cum_vol = vol.groupby(utc_day, sort=False).cumsum()
    return cum_pv / cum_vol.replace(0.0, np.nan)


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> pd.DataFrame:
    """Bollinger Bands returning DataFrame with ``middle``, ``upper``, ``lower`` columns."""
    _validate_period(period)
    if std_dev <= 0:
        raise ValueError(f"std_dev must be > 0, got {std_dev}.")

    s = pd.Series(series, dtype="float64")
    middle = sma(s, period)
    rolling_std = s.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + std_dev * rolling_std
    lower = middle - std_dev * rolling_std
    return pd.DataFrame({"middle": middle, "upper": upper, "lower": lower}, index=s.index)


def swing_highs_lows(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Detect confirmed swing highs and swing lows with zero future bar leakage.

    A pivot at bar ``p = i - lookback`` is only confirmed at bar ``i`` once
    ``lookback`` subsequent bars have closed. Therefore, ``swing_high`` and
    ``swing_low`` are populated at the confirmation bar ``i`` (not at ``p``),
    and ``last_swing_high`` / ``last_swing_low`` forward-fill the most recent
    confirmed pivot available at or before bar ``i``.
    """
    _validate_period(lookback, name="lookback")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")

    window = 2 * lookback + 1
    rolling_max = high.rolling(window=window, min_periods=window).max()
    rolling_min = low.rolling(window=window, min_periods=window).min()

    candidate_high = high.shift(lookback)
    candidate_low = low.shift(lookback)

    is_swing_high = candidate_high.notna() & (candidate_high == rolling_max)
    is_swing_low = candidate_low.notna() & (candidate_low == rolling_min)

    swing_high = candidate_high.where(is_swing_high, np.nan)
    swing_low = candidate_low.where(is_swing_low, np.nan)

    return pd.DataFrame(
        {
            "swing_high": swing_high,
            "swing_low": swing_low,
            "last_swing_high": swing_high.ffill(),
            "last_swing_low": swing_low.ffill(),
        },
        index=df.index,
    )
