"""Dukascopy XAU/USD 24-36 month historical 5m/15m Parquet backfill script.

Supports ``dukascopy-python`` when installed, with a built-in resumable
Dukascopy ``.bi5`` hourly tick-feed downloader (LZMA-compressed 20-byte
big-endian records) as a zero-dependency fallback.

Outputs:
    - ``data/xauusd_5m.parquet`` (UTC OHLCV + spread)
    - ``data/xauusd_15m.parquet`` (UTC OHLCV + spread, resampled from 5m)
"""

from __future__ import annotations

import argparse
import logging
import lzma
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DUKASCOPY_BI5_URL = (
    "https://datafeed.dukascopy.com/datafeed/{symbol}/{year:04d}/{month0:02d}/"
    "{day:02d}/{hour:02d}h_ticks.bi5"
)
XAUUSD_POINT_DIVISOR = 1000.0  # Dukascopy stores XAU/USD prices as integer * 1000
XAU_POINT_SIZE = 0.01
BI5_RECORD_STRUCT = struct.Struct(">IIIff")  # ms_offset, ask_int, bid_int, ask_vol, bid_vol

DEFAULT_MONTHS = 30
MIN_MONTHS = 24
MAX_MONTHS = 36


def decode_bi5_ticks(
    payload: bytes,
    hour_start_utc: datetime,
    *,
    point_divisor: float = XAUUSD_POINT_DIVISOR,
) -> pd.DataFrame:
    """Decode an LZMA-compressed Dukascopy ``.bi5`` hourly tick payload into a DataFrame."""
    if not payload:
        return pd.DataFrame(columns=["ts", "bid", "ask", "volume", "spread_points"])

    raw = lzma.decompress(payload)
    if not raw:
        return pd.DataFrame(columns=["ts", "bid", "ask", "volume", "spread_points"])

    record_size = BI5_RECORD_STRUCT.size
    usable = (len(raw) // record_size) * record_size
    if usable == 0:
        return pd.DataFrame(columns=["ts", "bid", "ask", "volume", "spread_points"])

    base_ts = (
        hour_start_utc.astimezone(UTC)
        if hour_start_utc.tzinfo
        else hour_start_utc.replace(tzinfo=UTC)
    )
    rows: list[dict[str, Any]] = []
    for ms_offset, ask_int, bid_int, ask_vol, bid_vol in BI5_RECORD_STRUCT.iter_unpack(
        raw[:usable]
    ):
        ask = ask_int / point_divisor
        bid = bid_int / point_divisor
        spread_pts = max(0.0, round((ask - bid) / XAU_POINT_SIZE, 2))
        rows.append(
            {
                "ts": base_ts + timedelta(milliseconds=int(ms_offset)),
                "bid": bid,
                "ask": ask,
                "volume": float(ask_vol + bid_vol),
                "spread_points": spread_pts,
            }
        )
    return pd.DataFrame(rows)


def ticks_to_5m_bars(ticks_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tick DataFrame (UTC ``ts``, ``bid``, ``ask``, ``volume``) into 5m OHLCV bars."""
    cols = ["ts", "open", "high", "low", "close", "volume", "spread"]
    if ticks_df.empty:
        return pd.DataFrame(columns=cols)

    df = ticks_df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts")
    mid = (df["bid"] + df["ask"]) / 2.0
    df["mid"] = mid
    if "spread_points" not in df.columns:
        df["spread_points"] = ((df["ask"] - df["bid"]) / XAU_POINT_SIZE).clip(lower=0.0)

    df = df.set_index("ts")
    ohlc = df["mid"].resample("5min", label="left", closed="left").ohlc()
    vol = df["volume"].resample("5min", label="left", closed="left").sum()
    spr = df["spread_points"].resample("5min", label="left", closed="left").mean()

    bars = ohlc.copy()
    bars["volume"] = vol
    bars["spread"] = spr.round(2)
    bars = bars.dropna(subset=["open", "high", "low", "close"]).reset_index()
    return bars[cols]


def resample_5m_to_15m(bars_5m: pd.DataFrame) -> pd.DataFrame:
    """Resample UTC 5m OHLCV bars into 15m OHLCV bars."""
    cols = ["ts", "open", "high", "low", "close", "volume", "spread"]
    if bars_5m.empty:
        return pd.DataFrame(columns=cols)

    df = bars_5m.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts").drop_duplicates(subset=["ts"]).set_index("ts")

    agg_spec: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "spread" in df.columns:
        agg_spec["spread"] = "mean"

    out = df.resample("15min", label="left", closed="left").agg(agg_spec)
    out = out.dropna(subset=["open", "high", "low", "close"]).reset_index()
    if "spread" not in out.columns:
        out["spread"] = 18.0
    else:
        out["spread"] = out["spread"].round(2)
    return out[cols]


def _is_market_closed_utc(ts: datetime) -> bool:
    """Return True during standard FX/XAU weekend closure (Fri 22:00 - Sun 22:00 UTC)."""
    wd = ts.weekday()  # Mon=0 .. Sun=6
    if wd == 5:  # Saturday
        return True
    if wd == 4 and ts.hour >= 22:  # Friday >= 22:00 UTC
        return True
    if wd == 6 and ts.hour < 22:  # Sunday < 22:00 UTC
        return True
    return False


def verify_weekday_continuity(
    bars_df: pd.DataFrame,
    *,
    freq_minutes: int = 5,
    max_allowed_gap_minutes: int = 60,
) -> dict[str, Any]:
    """Verify UTC timestamp monotonicity and check for unexpected weekday gaps."""
    if bars_df.empty:
        return {
            "total_bars": 0,
            "start_utc": None,
            "end_utc": None,
            "weekday_gaps": [],
            "is_continuous": False,
        }

    ts_series = pd.to_datetime(bars_df["ts"], utc=True).sort_values().reset_index(drop=True)
    diffs = ts_series.diff().dropna()
    threshold = timedelta(minutes=max_allowed_gap_minutes)
    weekday_gaps: list[dict[str, Any]] = []

    for idx, delta in diffs.items():
        if delta <= threshold:
            continue
        gap_start = ts_series.iloc[idx - 1].to_pydatetime()
        gap_end = ts_series.iloc[idx].to_pydatetime()
        # Sample midpoint(s) to distinguish weekend rollover from true weekday outage
        cursor = gap_start + timedelta(minutes=freq_minutes)
        has_open_weekday = False
        while cursor < gap_end:
            if not _is_market_closed_utc(cursor):
                has_open_weekday = True
                break
            cursor += timedelta(minutes=freq_minutes)
        if has_open_weekday:
            weekday_gaps.append(
                {
                    "gap_start_utc": gap_start.isoformat(),
                    "gap_end_utc": gap_end.isoformat(),
                    "gap_minutes": int(delta.total_seconds() // 60),
                }
            )

    return {
        "total_bars": int(len(ts_series)),
        "start_utc": ts_series.iloc[0].isoformat(),
        "end_utc": ts_series.iloc[-1].isoformat(),
        "weekday_gaps": weekday_gaps,
        "is_continuous": len(weekday_gaps) == 0,
    }


def _fetch_via_dukascopy_python(
    start_utc: datetime,
    end_utc: datetime,
) -> pd.DataFrame | None:
    """Attempt download using ``dukascopy-python`` if installed; return None if unavailable."""
    try:
        import dukascopy_python  # type: ignore[import-not-found]
        from dukascopy_python.instruments import (  # type: ignore[import-not-found]
            INSTRUMENT_FX_METALS_XAU_USD,
        )
    except ImportError:
        return None

    df = dukascopy_python.fetch(
        INSTRUMENT_FX_METALS_XAU_USD,
        dukascopy_python.INTERVAL_MIN_5,
        dukascopy_python.OFFER_SIDE_BID,
        start_utc,
        end_utc,
    )
    if df is None or df.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "spread"])

    out = df.reset_index().rename(columns={"timestamp": "ts"})
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    if "spread" not in out.columns:
        out["spread"] = 18.0
    if "volume" not in out.columns:
        out["volume"] = 0.0
    return out[["ts", "open", "high", "low", "close", "volume", "spread"]]


def _fetch_via_bi5(
    start_utc: datetime,
    end_utc: datetime,
    *,
    cache_dir: Path,
    symbol: str = "XAUUSD",
    resume: bool = True,
    timeout_s: float = 15.0,
) -> pd.DataFrame:
    """Download hourly ``.bi5`` feeds from Dukascopy with local chunk resume support."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    monthly_frames: list[pd.DataFrame] = []

    cursor = start_utc.replace(minute=0, second=0, microsecond=0)
    current_month_key: str | None = None
    month_bars: list[pd.DataFrame] = []

    def _flush_month(key: str | None, frames: list[pd.DataFrame]) -> None:
        if key is None or not frames:
            return
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values("ts").drop_duplicates(subset=["ts"])
        chunk_path = cache_dir / f"{symbol.lower()}_5m_{key}.parquet"
        combined.to_parquet(chunk_path, index=False)
        monthly_frames.append(combined)

    while cursor < end_utc:
        month_key = f"{cursor.year:04d}_{cursor.month:02d}"
        if month_key != current_month_key:
            _flush_month(current_month_key, month_bars)
            current_month_key = month_key
            month_bars = []
            chunk_path = cache_dir / f"{symbol.lower()}_5m_{month_key}.parquet"
            if resume and chunk_path.exists():
                cached = pd.read_parquet(chunk_path)
                monthly_frames.append(cached)
                # Advance cursor to end of this month
                if cursor.month == 12:
                    cursor = cursor.replace(year=cursor.year + 1, month=1, day=1, hour=0)
                else:
                    cursor = cursor.replace(month=cursor.month + 1, day=1, hour=0)
                continue

        if not _is_market_closed_utc(cursor):
            url = DUKASCOPY_BI5_URL.format(
                symbol=symbol,
                year=cursor.year,
                month0=cursor.month - 1,
                day=cursor.day,
                hour=cursor.hour,
            )
            try:
                resp = session.get(url, timeout=timeout_s)
                if resp.status_code == 200 and resp.content:
                    ticks = decode_bi5_ticks(resp.content, cursor)
                    if not ticks.empty:
                        month_bars.append(ticks_to_5m_bars(ticks))
            except requests.RequestException as exc:
                logger.warning("Failed fetching %s: %s", url, exc)

        cursor += timedelta(hours=1)

    _flush_month(current_month_key, month_bars)

    if not monthly_frames:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "spread"])

    full = pd.concat(monthly_frames, ignore_index=True)
    full["ts"] = pd.to_datetime(full["ts"], utc=True)
    full = full.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    return full


def fetch_and_save_xau_history(
    *,
    months: int = DEFAULT_MONTHS,
    output_dir: str | Path = "data",
    end_utc: datetime | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Download 24-36 months of XAU/USD 5m bars, verify continuity, and save 5m + 15m Parquet."""
    if not (MIN_MONTHS <= months <= MAX_MONTHS):
        raise ValueError(f"months must be between {MIN_MONTHS} and {MAX_MONTHS}, got {months}.")

    resolved_end = (end_utc or datetime.now(UTC)).astimezone(UTC)
    resolved_start = resolved_end - timedelta(days=int(round(months * 30.4375)))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".bi5_cache"

    bars_5m = _fetch_via_dukascopy_python(resolved_start, resolved_end)
    source = "dukascopy-python"
    if bars_5m is None:
        source = "dukascopy-bi5"
        bars_5m = _fetch_via_bi5(
            resolved_start,
            resolved_end,
            cache_dir=cache_dir,
            resume=resume,
        )

    bars_15m = resample_5m_to_15m(bars_5m)
    continuity_5m = verify_weekday_continuity(bars_5m, freq_minutes=5)
    continuity_15m = verify_weekday_continuity(bars_15m, freq_minutes=15)

    path_5m = out_dir / "xauusd_5m.parquet"
    path_15m = out_dir / "xauusd_15m.parquet"
    bars_5m.to_parquet(path_5m, index=False)
    bars_15m.to_parquet(path_15m, index=False)

    return {
        "source": source,
        "months": months,
        "path_5m": str(path_5m),
        "path_15m": str(path_15m),
        "continuity_5m": continuity_5m,
        "continuity_15m": continuity_15m,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for XAU/USD Dukascopy Parquet backfill."""
    parser = argparse.ArgumentParser(
        description="Backfill 24-36 months of XAU/USD 5m/15m Parquet."
    )
    parser.add_argument(
        "--months", type=int, default=DEFAULT_MONTHS, help="Lookback months (24-36)"
    )
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory")
    parser.add_argument("--no-resume", action="store_true", help="Disable monthly cache resume")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = fetch_and_save_xau_history(
        months=args.months,
        output_dir=args.output_dir,
        resume=not args.no_resume,
    )
    logger.info("Backfill complete: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
