---
title: EC2 Deployment and Ops Runbook
tags:
  - runbook
  - ec2
  - ops
  - telegram
---

# EC2 Deployment and Ops

Back to [[00_Index]]. Related: [[Roster_and_Governance]], [[Standing_Operator_Rules]].

## 1. Host & Repository Coordinates

- **EC2 Host**: `13.239.119.13`
- **Workspace Path**: `~/Aurelia`
- **Daemon Entrypoint**: `python -m scripts.run_ist_daemon` (`scripts/run_ist_daemon.py`)

## 2. Standard Code Sync (`main`)

Always pull with fast-forward only to avoid accidental merge commits on the production host:

```bash
cd ~/Aurelia
git fetch origin
git pull --ff-only origin main
```

If local changes block `--ff-only`, inspect `git status` and `git diff` before taking action; do not force-overwrite untracked runtime artifacts without checking.

## 3. Parquet Market Data Sync (`data/*.parquet`)

The XAU/USD 24-month historical datasets are stored locally in `data/` and are not intended to be bloated into Git history:
- `data/xauusd_5m.parquet`
- `data/xauusd_15m.parquet`

### Sync / Backfill Options
1. **Regenerate directly on EC2** using the Dukascopy backfill script (`scripts/fetch_xau_history.py`):
   ```bash
   cd ~/Aurelia
   .venv/bin/python -m scripts.fetch_xau_history
   ```
2. **Copy from local workstation** via `scp` / `rsync` if Dukascopy rate-limits or a pre-built Parquet snapshot is needed:
   ```bash
   scp data/xauusd_5m.parquet data/xauusd_15m.parquet <user>@13.239.119.13:~/Aurelia/data/
   ```

Verify both files exist and are non-empty before running backtests or shadow-tracking ticks.

## 4. Restarting `scripts.run_ist_daemon`

`scripts/run_ist_daemon.py` runs Seat `#7` (Pulse) IST Governance Scheduler (`Asia/Kolkata`) and the Telegram `getUpdates` long-polling loop for `+1` (Luna).

### Restart Steps
1. Stop any running daemon process:
   ```bash
   pkill -f "scripts.run_ist_daemon" || true
   ```
2. Start the daemon in the background (or restart its systemd/supervisor unit if configured):
   ```bash
   cd ~/Aurelia
   nohup .venv/bin/python -m scripts.run_ist_daemon --daemon --poll-timeout 25 > logs/ist_daemon.log 2>&1 &
   ```
3. Confirm the process is running:
   ```bash
   pgrep -af "scripts.run_ist_daemon"
   tail -n 30 logs/ist_daemon.log
   ```

## 5. Telegram `+1 Luna` Verification Commands

Use single-iteration `--once` mode from `scripts/run_ist_daemon.py` to verify Telegram connectivity and IST governance hooks without leaving a duplicate daemon running:

```bash
cd ~/Aurelia
# Poll Telegram getUpdates once (verifies bot token, chat ID, and +1 Luna intake)
.venv/bin/python -m scripts.run_ist_daemon --once poll --poll-timeout 5

# Optional: verify single-shot governance slots
.venv/bin/python -m scripts.run_ist_daemon --once scrum
.venv/bin/python -m scripts.run_ist_daemon --once eod
```

Then send a test message (e.g., `/status` or a short routing prompt) to the Aurelia Telegram bot and confirm `+1 Luna` responds cleanly in the Founder chat.
