---
title: Active and Queued Strategy Archetypes
tags:
  - strategy
  - index
  - xauusd
---

# Active and Queued Archetypes

Back to [[00_Index]]. Template: [[_Template_Strategy]]. Guardrails: [[Standing_Operator_Rules]].

All archetypes below are registered in `STRATEGY_ARCHETYPES` inside `src/aurelia/xau_backtester.py` and follow the `1 pip = $0.10` and `20:45 UTC` daily flat cutoff rules.

## Archetype Status Index

| Archetype Key | Status | Timeframe | Session Window | Simulator Status in `src/aurelia/xau_backtester.py` |
| --- | --- | --- | --- | --- |
| `volume_profile_va` | `RESEARCH` / `ACTIVE` | `15m` + `1H` context | `07:00-18:00 UTC` | Implemented (`_simulate_volume_profile_va_single_run`, 1.0x/1.5x/2.0x slippage sensitivity, `default_rr=2.0`) |
| `three_candle_breakout` | `RESEARCH` / `ACTIVE` | `5m` + `15m` context | `08:00-17:00 UTC` | Implemented (real-bar 5m+15m simulator, `default_rr=2.3`, `min_rr=2.0`) |
| `sma_18_2candle_breakout` | `RESEARCH` / `ACTIVE` | `5m` | `07:00-17:00 UTC` | Implemented (swing SL, SMA18/RR exit, `default_rr=2.0`, `min_rr=2.0`) |
| `asian_breakout` | `QUEUED` (Stub) | — | `00:00-06:00 UTC` | **Unimplemented** — raises `NotImplementedError` in `_simulate_single_run` |
| `london_breakout` | `QUEUED` (Stub) | — | `07:00-10:00 UTC` | **Unimplemented** — raises `NotImplementedError` in `_simulate_single_run` |
| `ny_po3_ifvg` | `DROPPED` | `5m` + `15m` | `14:00-17:00 UTC` | Retired — see [[STRAT_PO3_15M_IFVG_V1]] |

## Notes on Unimplemented Stubs (`NotImplementedError`)
- `asian_breakout` and `london_breakout` are listed in `STRATEGY_ARCHETYPES` (`src/aurelia/xau_backtester.py`) and have signal-generation hooks in `src/aurelia/shadow_tracker.py`, **but** their historical real-OHLC backtest simulators are not yet implemented.
- Calling the backtester on either archetype hits `_simulate_single_run(...)`, which intentionally raises `NotImplementedError("Real OHLC simulator not implemented for archetype: ...")` rather than generating synthetic Monte Carlo metrics.
- Before promoting either stub to `RESEARCH`, `#8 Forge` (via `au-playground` `exp/*` worktree) must implement a deterministic real-bar simulator and pass `pytest -v` + `ruff check .` plus the `>= 100` trades 24-month Dukascopy evaluation.
