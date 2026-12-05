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
    is_batch BOOLEAN NOT NULL DEFAULT FALSE,
    department TEXT NULL CHECK (department IN ('xau', 'engineering', 'assurance'))
);

CREATE INDEX IF NOT EXISTS idx_spend_ledger_ist_date
    ON spend_ledger (((created_at AT TIME ZONE 'Asia/Kolkata')::date));

CREATE INDEX IF NOT EXISTS idx_spend_ledger_seat_id
    ON spend_ledger (seat_id);

CREATE INDEX IF NOT EXISTS idx_spend_ledger_department_ist_date
    ON spend_ledger (department, ((created_at AT TIME ZONE 'Asia/Kolkata')::date));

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

CREATE TABLE IF NOT EXISTS ds_drill_sessions (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    ist_date TEXT NOT NULL,
    topic TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    question_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    founder_response TEXT NULL,
    seat6_score NUMERIC(5, 2) NULL,
    seat6_feedback JSONB NULL,
    status TEXT NOT NULL DEFAULT 'AWAITING_ANSWER',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    graded_at TIMESTAMPTZ NULL
);

CREATE INDEX IF NOT EXISTS idx_ds_drill_sessions_status_created
    ON ds_drill_sessions (status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_ds_drill_sessions_ist_date
    ON ds_drill_sessions (ist_date);

CREATE TABLE IF NOT EXISTS job_hunt_targets (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    ist_date TEXT NOT NULL,
    company_tier TEXT NOT NULL,
    role_title TEXT NOT NULL,
    target_company TEXT NOT NULL,
    mapped_repo TEXT NOT NULL,
    pitch_brief JSONB NOT NULL DEFAULT '{}'::jsonb,
    qa_status TEXT NOT NULL DEFAULT 'PENDING',
    application_status TEXT NOT NULL DEFAULT 'SHORTLISTED',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_job_hunt_targets_ist_date
    ON job_hunt_targets (ist_date);

CREATE TABLE IF NOT EXISTS xau_backtest_runs (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    ist_date TEXT NOT NULL,
    seed INTEGER NOT NULL,
    rr_target NUMERIC(4, 2) NOT NULL,
    max_spread_points NUMERIC(6, 2) NOT NULL DEFAULT 30.0,
    slippage_points NUMERIC(6, 2) NOT NULL,
    params_payload JSONB,
    metrics_payload JSONB,
    seat4_validation JSONB NULL,
    qa_status TEXT NOT NULL DEFAULT 'PENDING',
    qa_notes TEXT NULL,
    promoted BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_xau_backtest_runs_run_id
    ON xau_backtest_runs (run_id);

CREATE INDEX IF NOT EXISTS idx_xau_backtest_runs_ist_date
    ON xau_backtest_runs (ist_date);

CREATE TABLE IF NOT EXISTS luna_tasks (
    task_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_prompt TEXT NOT NULL,
    intent_lane TEXT NOT NULL,
    target_seat TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'blocked', 'done')),
    department TEXT NULL CHECK (department IN ('xau', 'engineering', 'assurance')),
    repo_target TEXT NULL,
    branch_name TEXT NULL,
    verify_cmd TEXT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS luna_chat_log (
    id BIGSERIAL PRIMARY KEY,
    chat_id BIGINT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    persona_used TEXT NOT NULL,
    is_standby BOOLEAN NOT NULL DEFAULT FALSE,
    content TEXT NOT NULL,
    latency_ms INT NOT NULL DEFAULT 0,
    cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_luna_chat_log_chat_id_created_at
    ON luna_chat_log (chat_id, created_at DESC);

CREATE TABLE IF NOT EXISTS luna_memory (
    id SERIAL PRIMARY KEY,
    category TEXT NOT NULL CHECK (category IN ('preference', 'hardware', 'constraint', 'focus')),
    key TEXT UNIQUE NOT NULL,
    value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS paper_trades (
    trade_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id UUID NOT NULL,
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
    exit_reason TEXT NULL,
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

CREATE TABLE IF NOT EXISTS seat_memory (
    memory_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    seat_id TEXT NOT NULL,
    department TEXT NOT NULL CHECK (department IN ('xau', 'engineering', 'assurance')),
    category TEXT NOT NULL CHECK (category IN ('mistake', 'ruling', 'invariant')),
    lesson TEXT NOT NULL,
    source_ref TEXT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0 CHECK (hit_count >= 0),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_seat_memory_seat_dept_active
    ON seat_memory (seat_id, department, is_active, hit_count DESC, created_at DESC);
