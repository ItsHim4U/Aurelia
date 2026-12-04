---
title: Standing Operator Rules
tags:
  - decisions
  - guardrails
  - xauusd
  - governance
---

# Standing Operator Rules

Back to [[00_Index]]. Related: [[Roster_and_Governance]], [[Active_and_Queued_Archetypes]], [[STRAT_PO3_15M_IFVG_V1]].

## 1. XAU/USD Backtesting & Trading Guardrails

Enforced across `src/aurelia/xau_backtester.py`, `src/aurelia/shadow_tracker.py`, `core/nova_gate.py`, and `core/paper_promotion.py`:

| Rule | Value / Threshold | Enforcement Location |
| --- | --- | --- |
| **Pip Definition** | `1 pip = $0.10` (`XAU_PIP_SIZE = 0.10`, `POINTS_PER_PIP = 10`) | `src/aurelia/xau_backtester.py`, `src/aurelia/shadow_tracker.py` |
| **Daily Flat Cutoff** | `20:45 UTC` hard intraday flatten | `src/aurelia/xau_backtester.py`, `src/aurelia/shadow_tracker.py` |
| **Minimum Sample Size** | `>= 100` trades (`MIN_PAPER_TRADES = 100`) | `core/nova_gate.py` (vetoes `< 100` trades), `core/paper_promotion.py` |
| **Historical Data Window** | `24-month` 5m Dukascopy window (`data/xauusd_5m.parquet`, `data/xauusd_15m.parquet`) | `scripts/fetch_xau_history.py` |
| **Deterministic Gate** | `pytest -v` and `ruff check .` must exit `0` | `.agent/rules/aurelia-guardrails.md` |

### Why These Guardrails Exist
- **Pip consistency (`1 pip = $0.10`)**: Prevents 10x lot-sizing and stop-distance errors between point-quoted feeds (`XAU_POINT_SIZE`) and pip-quoted risk models (`1 standard lot = 100 oz`, so `1 pip = $10.00/pip/lot`).
- **`20:45 UTC` flat cutoff**: Eliminates overnight rollover spread spikes and illiquid Asian-open gaps.
- **`>= 100` trades minimum**: Rejects small-sample / high-R:R overfit claims during Nova Gate (`#1`) and paper-promotion checks.
- **24-month Dukascopy 5m/15m window**: Ensures strategies are tested out-of-sample across multiple volatility regimes rather than short cherry-picked windows.

## 2. `#4 Aegis` Context Isolation from `/dev` Logs

Defined in `core/pod_dispatcher.py`:
- **Rule**: Never route `/dev` build logs, sandbox traces, or PR diffs (`intent_lane in {"dev", "/dev", "sandbox", "pr_diff"}`) to Seat `#4` (**Aegis**, XAU Desk Lead).
- **Enforcement**: `core/pod_dispatcher.py` raises an explicit isolation violation if `/dev` build logs or PR diffs are routed to `#4` / `aegis`. Quantitative strategy reasoning must remain strictly separated from developer tooling noise.

## 3. `Demon #0` Override & Veto Rules

Defined in `src/aurelia/config.py` (`GOVERNANCE_QUORUM`) and `core/nova_gate.py` (`evaluate_merge_quorum`):
- **Veto Authority**: `demon_veto=True` immediately blocks any `exp/*` → `main` merge or proposal, regardless of `#1 Nova` and `#3 Sylvie` votes.
- **Override / Tie-Break Authority**: `#0 Demon` carries `vote_weight = 2` in the `3/4` merge quorum, meaning no production merge can pass without Demon's participation (`Nova + Sylvie = 2/4 < 3/4`), and Demon + either `#1 Nova` or `#3 Sylvie` reaches `3/4`.
- **Scope**: `#0 Demon` is the Sovereign Lead and Final Decision Authority across both engineering (`exp/*` → `main`) and XAU strategy promotion.
