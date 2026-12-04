---
title: Aurelia Knowledge Base Index
tags:
  - index
  - obsidian
  - aurelia
---

# Aurelia Knowledge Base

Welcome to the Aurelia Markdown knowledge base (`docs/`). This vault is designed for Obsidian and plain-Markdown consumption by both human operators and autonomous agents.

## Vault Map

### Architecture & Governance
- [[Roster_and_Governance]] — Finalized 9-seat + 2-pool roster (`src/aurelia/config.py`), `ESCALATION_MODEL`, >250K token overflow routing, `#8 Forge` `au-playground` `git worktree` isolation, and the 3/4 `exp/*` → `main` merge quorum.

### Decisions & Guardrails
- [[Standing_Operator_Rules]] — XAU/USD trading guardrails (`1 pip = $0.10`, `20:45 UTC` daily flat cutoff, `>= 100` trades minimum sample, `24-month` 5m Dukascopy window), `#4 Aegis` context isolation from `/dev` logs, and `Demon #0` override/veto rules.

### Runbooks & Operations
- [[EC2_Deployment_and_Ops]] — EC2 host `13.239.119.13` (`~/Aurelia`), fast-forward Git pulls, `data/xauusd_5m.parquet` / `data/xauusd_15m.parquet` sync handling, `scripts.run_ist_daemon` restart steps, and Telegram `+1 Luna` verification.

### Strategies & Research
- [[_Template_Strategy]] — Standard strategy specification template (frontmatter + required evaluation sections).
- [[Active_and_Queued_Archetypes]] — Current status index for `volume_profile_va`, `three_candle_breakout`, `sma_18_2candle_breakout`, and unimplemented `NotImplementedError` stubs (`asian_breakout`, `london_breakout`).
- [[STRAT_PO3_15M_IFVG_V1]] — **`DROPPED`** post-mortem for `ny_po3_ifvg` after the 24-month `accum_atr_mult` out-of-sample evaluation (do not re-propose).
