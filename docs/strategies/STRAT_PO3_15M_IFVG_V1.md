---
title: STRAT_PO3_15M_IFVG_V1 (ny_po3_ifvg)
status: DROPPED
archetype: ny_po3_ifvg
timeframe: 5m + 15m
session_window: "14:00-17:00 UTC"
flat_cutoff: "20:45 UTC"
tags:
  - strategy
  - dropped
  - post-mortem
  - xauusd
---

# STRAT_PO3_15M_IFVG_V1 (`ny_po3_ifvg`)

> [!WARNING]
> **Status: `DROPPED` — Do Not Re-Propose.**
> `ny_po3_ifvg` has been permanently retired following the 24-month `accum_atr_mult` out-of-sample evaluation. Agents must not re-propose or re-queue this archetype.

Back to [[00_Index]] | [[Active_and_Queued_Archetypes]] | [[Standing_Operator_Rules]]

## Metadata Summary
- **Status**: `DROPPED`
- **Timeframe**: `5m` execution + `15m` PO3 / ATR context (`src/aurelia/xau_backtester.py`)
- **Session Window**: `14:00-17:00 UTC` (NY session), with hard `20:45 UTC` daily flat cutoff
- **Default Parameters**: `default_rr = 1.5`, `min_rr = 1.1`, `sl_distance_points = 850.0`, `requires_po3_filters = True`, `accum_atr_mult = 2.0`

## Entry / Exit Rules
- **Accumulation Filter**: Evaluated 15m accumulation range against `accum_atr_mult * cur_atr_15m`.
- **Manipulation & IFVG Entry**: Sought NY-session Power-of-Three (PO3) sweep followed by 5m/15m Inverse Fair Value Gap (IFVG) confirmation.
- **Exit**: Fixed R:R target, stop-loss, or hard `20:45 UTC` daily flatten, evaluated under `1.0x / 1.5x / 2.0x` slippage sensitivity.

## Sweep Results (24-Month Out-of-Sample Evaluation)
- Evaluated across the 24-month Dukascopy `data/xauusd_5m.parquet` + `data/xauusd_15m.parquet` dataset sweeping `accum_atr_mult` and slippage stress (`1.0x`, `1.5x`, `2.0x`).
- Failed to produce a durable, statistically robust out-of-sample edge meeting Aurelia's promotion bar (`>= 100` trades with positive expectancy under stressed slippage).

## Failure Mode / Post-Mortem
- **Why it was retired**:
  1. **Tight `accum_atr_mult` filtering** severely starved trade frequency, falling short of reliable `>= 100`-trade statistical significance in out-of-sample windows.
  2. **Loosening `accum_atr_mult`** admitted noisy NY-open chop where PO3/IFVG signals degraded rapidly under realistic spread + `1.5x`/`2.0x` slippage stress.
  3. **Outcome**: Retired as `DROPPED` so research capacity (`#4 Aegis`, `#5 Chronos`) focuses on active archetypes in [[Active_and_Queued_Archetypes]].
