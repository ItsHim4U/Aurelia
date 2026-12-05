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

| Seat ID | Name | Role | Canonical Model | Escalation / Fallback Model | Vote Weight | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `#0` | **Demon** | Sovereign Lead / Final Decision Authority | `human` | — | `2` | Retains explicit veto & override |
| `+1` | **Luna** | Front-Desk Router / Intake | `gpt-6-luna` | — | `0` | Telegram intake & routing |
| `#1` | **Nova** | Principal Engineer | `qwen4-max` | `claude-sonnet-5.5` | `1` | Engineering dept head; reviews EOD & pre-Board |
| `#2` | **Alpha** | XAU Strategy Architect | `deepseek/deepseek-v4-pro` | `zai-org/GLM-5.3` / `claude-sonnet-5.5` | `0` | Ideates XAU strategy proposals into `strategy_proposals` |
| `#3` | **Sylvie** | CTO & GitHub Ops | `gpt-5.6-sol` | `claude-sonnet-5.5` | `1` | >250K token overflow triggers escalation |
| `#4` | **Aegis** | XAU Desk Lead | `deepseek-v4-pro` | — | `0` | XAU dept head; context-isolated from `/dev` logs & PR diffs |
| `#5` | **Chronos** | XAU Backtest Runner | `gemini-3.8-flash` | — | `0` | Strictly `batch_only=True` |
| `#6` | **Veritas** | QA, Security & Compliance Auditor | `glm-5.3` | — | `0` | Assurance co-head; structurally blind `BlindAuditPacket` |
| `#7` | **Pulse** | Ops & Telemetry | `claude-haiku-5.5` | — | `0` | Assurance co-head; IST Governance Loop & dept spend caps |
| `#8` | **Forge** | Dedicated Sandbox Builder | `moonshotai/Kimi-K2.7-Code` | `zai-org/GLM-5.3` / `claude-sonnet-5.5` | `0` | Isolated `git worktree` (`../au-playground` or `../worktrees/<repo_target>`) |
| `pool_fast` | — | Contract Worker Data | `deepseek-v4.1-flash` | — | `0` | Fast data/worker pool |
| `pool_deep` | — | Research Scout | `gemini-3.8-flash` | `claude-sonnet-5.5` | `0` | Fact-only `ResearchBrief` / `CitationItem` |

### `goat_m1` Profile Overrides (`ROSTER_PROFILE=goat_m1`)

When `ROSTER_PROFILE=goat_m1` is active (`GOAT_M1_ROSTER` in `src/aurelia/config.py`), `SeatRouter` resolves primary and fallback models strictly from `get_active_roster()`:
- **`#8` Forge**: `Kimi K3.1 Pro` (fallback `GLM-5.4`)
- **`#6` Veritas**: `GLM-5.4` (fallback `Grok 4.7`)
- **`#7` Pulse**: `Glyph Cluster` (fallback `Flint 1.1`)
- **`pool_deep`**: `SubQ Savant 1.4` (plus `gemini-3.8-flash`, fallback `claude-sonnet-5.5`)
- **`pool_fast`**: `MiMo V2.6 Pro` (plus `deepseek-v4.1-flash`)

### 3-Department Hierarchy

- **`xau`** (`#4 Aegis` Head): `#2 Alpha`, `#4 Aegis`, `#5 Chronos`, `#6C Paper-Sim` -> worktree `../au-playground`
- **`engineering`** (`#1 Nova` Head): `#1 Nova`, `#3 Sylvie`, `#3B`, `#8 Forge`, `pool_fast`, `pool_deep` (plus Venture Lab MVPs) -> worktree `../worktrees/<repo_target>`
- **`assurance`** (`#6 Veritas` / `#7 Pulse` Heads): `#6 Veritas`, `#6B Red-Team`, `#7 Pulse`, `+1 Luna` -> blind QA audits & per-department spend caps

## 2. Escalation & Context Overflow Rule

- **`ESCALATION_MODEL`**: `"claude-sonnet-5.5"` (`src/aurelia/config.py`).
- **Eligible Seats (`ESCALATION_ELIGIBLE_SEATS`)**: `#1` (Nova), `#3` (Sylvie), `#8` (Forge), and `pool_deep` (Research Scout).
- **>250K Token Overflow Rule**: `CONTEXT_OVERFLOW_THRESHOLD_TOKENS = 250_000`. When `resolve_seat_model(seat_id, estimated_tokens=...)` is called for `#3` (Sylvie) with `estimated_tokens > 250_000`, the router automatically escalates from `gpt-5.6-sol` to `ESCALATION_MODEL` (`claude-sonnet-5.5`).

## 3. `#8 Forge` Sandbox & `git worktree` Isolation

Defined in `core/pod_dispatcher.py`:
- **Dynamic Worktree Resolution**: `resolve_forge_worktree(department, repo_target)` resolves `../au-playground` for `xau` (`DEFAULT_XAU_REPO = "au-playground"`) and `../worktrees/<repo_target>` for `engineering`.
- **Branch & Worktree Isolation**: `#8 Forge` operates strictly inside an isolated `git worktree` on an `exp/*` branch, resetting/cleaning before edits, checking `src/` via AST/diff to block synthetic RNG (`np.random`, `random.seed`, `Random(`), running `ruff check --fix` + `ruff format` + `ruff check` + `pytest`, and committing (`git rev-list --count main..HEAD >= 1`) before passing. It must never touch `main` directly.
- **Retry & Escalation Loop (`FORGE_MAX_RETRIES = 2`)**: `_execute_forge_sandbox_pipeline` runs codegen + deterministic `pytest` / `ruff` checks up to `FORGE_MAX_RETRIES` retries (`3` total attempts: initial + 2 retries). If failures persist after `FORGE_MAX_RETRIES = 2`, execution escalates to `ESCALATION_MODEL` (`claude-sonnet-5.5`).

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
