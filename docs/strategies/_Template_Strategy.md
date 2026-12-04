---
title: Strategy Template
status: RESEARCH # ACTIVE | RESEARCH | DROPPED
archetype: template_archetype
timeframe: 5m / 15m
session_window: "00:00-20:45 UTC"
flat_cutoff: "20:45 UTC"
tags:
  - strategy
  - template
---

# Strategy Name (`archetype_key`)

Back to [[00_Index]] | [[Active_and_Queued_Archetypes]]

## Metadata Summary
- **Status**: `RESEARCH` *(Allowed: `ACTIVE` | `RESEARCH` | `DROPPED`)*
- **Timeframe**: `<e.g., 5m entry / 15m context>`
- **Session Window**: `<e.g., 07:00-17:00 UTC>` (hard flat cutoff: `20:45 UTC`)
- **Minimum Sample**: `>= 100` trades across `24-month` Dukascopy XAU/USD window (`1 pip = $0.10`)

## Entry / Exit Rules
- **Setup / Bias**: Describe market structure, session range, or indicator conditions.
- **Entry Trigger**: Exact bar-close or breakout condition.
- **Stop Loss**: Swing / ATR / fixed-point stop definition and risk normalization (`risk_pct`).
- **Take Profit / Exit**: Fixed R:R target, indicator exit, and mandatory `20:45 UTC` daily flat cutoff.

## Sweep Results
- **Dataset**: `data/xauusd_5m.parquet` / `data/xauusd_15m.parquet` (24-month Dukascopy)
- **Parameter Grid**: List swept parameters and ranges.
- **Baseline & Slippage Stress (1.0x / 1.5x / 2.0x)**:
  - Total Trades: `<N>`
  - Win Rate: `<%>`
  - Profit Factor / Net R: `<PF / Net R>`
  - Max Drawdown: `<%>`

## Failure Mode / Post-Mortem
- Document regime sensitivities, spread/slippage degradation, sample-size shortfalls, or why the strategy was `DROPPED` (if applicable).
