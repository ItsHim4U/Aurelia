-- Aurelia Phase 5: Live Forward Shadow-Tracking (Paper-Sim #6C) (Additive-Only Migration)
-- Target environment: PostgreSQL / Supabase
-- Constraint: Additive-only; never drops or truncates existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

ALTER TABLE paper_candidates
    ADD COLUMN IF NOT EXISTS shadow_paused BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS paper_trades (
    trade_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID NOT NULL REFERENCES paper_candidates(candidate_id),
    archetype TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'CLOSED')),
    entry_time_utc TIMESTAMPTZ NOT NULL,
    entry_price DOUBLE PRECISION NOT NULL,
    stop_loss DOUBLE PRECISION NOT NULL,
    take_profit DOUBLE PRECISION NOT NULL,
    stop_pips DOUBLE PRECISION NOT NULL,
    rr_target DOUBLE PRECISION NOT NULL,
    exit_time_utc TIMESTAMPTZ NULL,
    exit_price DOUBLE PRECISION NULL,
    exit_reason TEXT NULL CHECK (exit_reason IN ('TP', 'SL', 'FLAT_CUTOFF')),
    pnl_pips DOUBLE PRECISION NULL,
    pnl_usd DOUBLE PRECISION NULL,
    bar_timestamp_utc TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (candidate_id, entry_time_utc)
);

CREATE INDEX IF NOT EXISTS idx_paper_trades_status_entry
    ON paper_trades (status, entry_time_utc DESC);

CREATE INDEX IF NOT EXISTS idx_paper_trades_candidate_status
    ON paper_trades (candidate_id, status);
