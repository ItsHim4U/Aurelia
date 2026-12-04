---
title: Roster and Governance
tags:
  - architecture
  - governance
  - roster
---

# Roster and Governance

Back to [[00_Index]]. See also [[Standing_Operator_Rules]].

## 1. Finalized 9-Seat + 2-Pool Roster

Authoritative definitions live in `src/aurelia/config.py` (`AURELIA_SEAT_ROSTER`, `LOCKED_ROSTER`, and `GOAT_M1_ROSTER`). Only the two Founder-approved roster profiles (`canonical` and `goat_m1`) are permitted.

| Seat ID | Name | Role | Canonical Model | Escalation Model | Vote Weight | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `#0` | **Demon** | Sovereign Lead / Final Decision Authority | `human` | — | `2` | Retains explicit veto & override |
| `+1` | **Luna** | Front-Desk Router / Intake | `gpt-6-luna` | — | `0` | Telegram intake & routing |
| `#1` | **Nova** | Principal Engineer | `qwen4-max` | `claude-sonnet-5.5` | `1` | Excluded from Daily Scrum; reviews EOD & pre-Board |
| `#2` | **Alpha** | XAU Strategy Architect | `glm-5.3` | `claude-sonnet-5.5` | `0` | Ideates XAU strategy proposals into `strategy_proposals` |
| `#3` | **Sylvie** | CTO & GitHub Ops | `gpt-5.6-sol` | `claude-sonnet-5.5` | `1` | >250K token overflow triggers escalation |
| `#4` | **Aegis** | XAU Desk Lead | `deepseek-v4-pro` | — | `0` | Context-isolated from `/dev` logs & PR diffs |
| `#5` | **Chronos** | XAU Backtest Runner | `gemini-3.8-flash` | — | `0` | Strictly `batch_only=True` |
| `#6` | **Veritas** | QA, Security & Compliance Auditor | `glm-5.3` | — | `0` | Structurally blind `BlindAuditPacket` |
| `#7` | **Pulse** | Ops & Telemetry | `claude-haiku-5.5` | — | `0` | Runs IST Governance Loop & Daily Scrum |
| `#8` | **Forge** | Dedicated Sandbox Builder | `kimi-k2.7-code` | `claude-sonnet-5.5` | `0` | Isolated `git worktree` in `au-playground` |
| `pool_fast` | — | Contract Worker Data | `deepseek-v4.1-flash` | — | `0` | Fast data/worker pool |
| `pool_deep` | — | Research Scout | `gemini-3.8-flash` | `claude-sonnet-5.5` | `0` | Fact-only `ResearchBrief` / `CitationItem` |

## 2. Escalation & Context Overflow Rule

- **`ESCALATION_MODEL`**: `"claude-sonnet-5.5"` (`src/aurelia/config.py`).
- **Eligible Seats (`ESCALATION_ELIGIBLE_SEATS`)**: `#1` (Nova), `#3` (Sylvie), `#8` (Forge), and `pool_deep` (Research Scout).
- **>250K Token Overflow Rule**: `CONTEXT_OVERFLOW_THRESHOLD_TOKENS = 250_000`. When `resolve_seat_model(seat_id, estimated_tokens=...)` is called for `#3` (Sylvie) with `estimated_tokens > 250_000`, the router automatically escalates from `gpt-5.6-sol` to `ESCALATION_MODEL` (`claude-sonnet-5.5`).

## 3. `#8 Forge` Sandbox & `git worktree` Isolation

Defined in `core/pod_dispatcher.py`:
- **Target Repo (`FORGE_TARGET_REPO`)**: `"au-playground"`
- **Branch & Worktree Isolation**: `#8 Forge` operates strictly inside an isolated `git worktree` targeting `au-playground` on an `exp/*` branch. It must never touch `main` directly.
- **Retry & Escalation Loop (`FORGE_MAX_RETRIES = 2`)**: `run_forge_sandbox_loop` runs codegen + deterministic `pytest` / `ruff` checks up to `FORGE_MAX_RETRIES` retries (`3` total attempts: initial + 2 retries). If failures persist after `FORGE_MAX_RETRIES = 2`, execution escalates to `ESCALATION_MODEL` (`claude-sonnet-5.5`).

## 4. 3/4 Production Merge Quorum (`exp/*` → `main`)

Defined in `GOVERNANCE_QUORUM` (`src/aurelia/config.py`) and enforced by `evaluate_merge_quorum` (`core/nova_gate.py`) and `validate_production_merge_quorum` (`core/pod_dispatcher.py`):

- **Vote Weights**:
  - `#0` **Demon** (`demon`): `2`
  - `#1` **Nova** (`nova`): `1`
  - `#3` **Sylvie** (`sylvie`): `1`
- **Required Threshold (`required`)**: **`3` out of `4`** (`3/4` majority).
- **Practical Effect**:
  - Demon (`2`) + Nova (`1`) = `3/4` → **Approved**
  - Demon (`2`) + Sylvie (`1`) = `3/4` → **Approved**
  - Nova (`1`) + Sylvie (`1`) = `2/4` → **Rejected** (cannot merge without Demon `#0`)
  - Explicit `demon_veto=True` → **Blocked immediately**, regardless of other votes.
