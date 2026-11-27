-- Aurelia Core PostgreSQL Schema
-- All daily spend aggregations use IST (Asia/Kolkata).

CREATE TABLE IF NOT EXISTS spend_ledger (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    seat_id TEXT NOT NULL,
    role_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    run_id TEXT NOT NULL,
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    cached_tokens INTEGER NOT NULL DEFAULT 0 CHECK (cached_tokens >= 0),
    cost_usd NUMERIC(12, 6) NOT NULL CHECK (cost_usd >= 0),
    is_batch BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_spend_ledger_ist_date
    ON spend_ledger (((created_at AT TIME ZONE 'Asia/Kolkata')::date));

CREATE INDEX IF NOT EXISTS idx_spend_ledger_seat_id
    ON spend_ledger (seat_id);

CREATE TABLE IF NOT EXISTS board_packets (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    run_id TEXT NOT NULL UNIQUE,
    origin_seat TEXT NOT NULL,
    title TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    qa_status TEXT NOT NULL DEFAULT 'PENDING',
    ceo_status TEXT NOT NULL DEFAULT 'PENDING',
    founder_verdict TEXT NOT NULL DEFAULT 'PENDING',
    founder_feedback TEXT
);

CREATE TABLE IF NOT EXISTS scrum_rollups (
    id BIGSERIAL PRIMARY KEY,
    scrum_date DATE NOT NULL UNIQUE,
    seat_updates JSONB NOT NULL DEFAULT '{}'::jsonb,
    blockers JSONB NOT NULL DEFAULT '[]'::jsonb,
    eod_ceo_brief TEXT NOT NULL DEFAULT '',
    escalated BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS system_state (
    key VARCHAR(64) PRIMARY KEY,
    value JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO system_state (key, value)
VALUES ('system_frozen', 'false'::jsonb)
ON CONFLICT (key) DO NOTHING;

CREATE TABLE IF NOT EXISTS institutional_charters (
    id BIGSERIAL PRIMARY KEY,
    version INTEGER NOT NULL,
    run_id UUID NOT NULL UNIQUE,
    charter_json JSONB NOT NULL,
    status VARCHAR(16) NOT NULL DEFAULT 'DRAFT',
    approved_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS telegram_alerts_sent (
    ist_date TEXT NOT NULL,
    alert_level TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (ist_date, alert_level)
);

CREATE TABLE IF NOT EXISTS luna_telegram_sessions (
    chat_id TEXT PRIMARY KEY,
    active_run_id TEXT NULL,
    history JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS governance_rollups (
    id BIGSERIAL PRIMARY KEY,
    ist_date TEXT NOT NULL,
    rollup_type TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_governance_rollups_ist_date_type
    ON governance_rollups (ist_date, rollup_type);
