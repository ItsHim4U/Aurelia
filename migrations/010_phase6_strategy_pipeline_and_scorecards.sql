-- Aurelia Phase 6: Closed-Loop Strategy Proposals, Lead Scorecards & #6C Hardening (Additive-Only)
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; never drops or truncates existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Strategy Proposals (#2 Alpha ideation -> #4 Aegis -> #5 Chronos -> #6C)
CREATE TABLE IF NOT EXISTS strategy_proposals (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    proposal_id UUID NOT NULL UNIQUE DEFAULT gen_random_uuid(),
    spec_hash TEXT NOT NULL UNIQUE,
    archetype TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    session_start_utc TEXT NOT NULL,
    session_end_utc TEXT NOT NULL,
    spec_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'PROPOSED',
    failure_reason TEXT NULL,
    proposed_by TEXT NOT NULL DEFAULT '#2',
    approved_by TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_strategy_proposals_status_created_at
    ON strategy_proposals (status, created_at DESC);

-- 2. Lead Scorecards (#1 Nova, #2 Alpha, #3 Sylvie, #4 Aegis, #5 Chronos, #6 Veritas, #8 Forge)
CREATE TABLE IF NOT EXISTS seat_scorecards (
    seat_id TEXT PRIMARY KEY,
    seat_name TEXT NOT NULL,
    approvals INTEGER NOT NULL DEFAULT 0,
    rejections_caught INTEGER NOT NULL DEFAULT 0,
    shadow_wins INTEGER NOT NULL DEFAULT 0,
    shadow_retirements INTEGER NOT NULL DEFAULT 0,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    strict_mode BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO seat_scorecards (
    seat_id,
    seat_name,
    approvals,
    rejections_caught,
    shadow_wins,
    shadow_retirements,
    consecutive_failures,
    strict_mode
)
VALUES
    ('#4', 'Aegis', 0, 0, 0, 0, 0, FALSE),
    ('#1', 'Nova', 0, 0, 0, 0, 0, FALSE),
    ('#3', 'Sylvie', 0, 0, 0, 0, 0, FALSE),
    ('#6', 'Veritas', 0, 0, 0, 0, 0, FALSE),
    ('#2', 'Alpha', 0, 0, 0, 0, 0, FALSE),
    ('#5', 'Chronos', 0, 0, 0, 0, 0, FALSE),
    ('#8', 'Forge', 0, 0, 0, 0, 0, FALSE)
ON CONFLICT (seat_id) DO NOTHING;

-- 3. Repurpose Seat #2 -> #2 Alpha (XAU Strategy Architect, deepseek/deepseek-v4-pro) in seats_registry
INSERT INTO seats_registry (
    seat_id,
    role,
    pod,
    primary_name,
    primary_model,
    standby_name,
    standby_model,
    standby_badge,
    daily_cap_usd,
    is_active,
    updated_at
)
VALUES
    (
        '2',
        'XAU Strategy Architect',
        'quant',
        'Alpha',
        'deepseek/deepseek-v4-pro',
        'Standby',
        'zai-org/GLM-5.3',
        '[Standby: zai-org/GLM-5.3]',
        0.4000,
        TRUE,
        NOW()
    ),
    (
        '8',
        'Dedicated Sandbox Builder',
        'engineering',
        'Forge',
        'moonshotai/Kimi-K2.7-Code',
        'Cipher',
        'zai-org/GLM-5.3',
        '[Standby: Cipher]',
        1.3000,
        TRUE,
        NOW()
    )
ON CONFLICT (seat_id) DO UPDATE SET
    role = EXCLUDED.role,
    pod = EXCLUDED.pod,
    primary_name = EXCLUDED.primary_name,
    primary_model = EXCLUDED.primary_model,
    standby_name = EXCLUDED.standby_name,
    standby_model = EXCLUDED.standby_model,
    standby_badge = EXCLUDED.standby_badge,
    daily_cap_usd = EXCLUDED.daily_cap_usd,
    is_active = TRUE,
    updated_at = NOW();

-- 4. Additive lineage & lifecycle columns on paper_candidates
ALTER TABLE paper_candidates
    ADD COLUMN IF NOT EXISTS spec_hash TEXT NULL;

ALTER TABLE paper_candidates
    ADD COLUMN IF NOT EXISTS archetype TEXT NULL;

ALTER TABLE paper_candidates
    ADD COLUMN IF NOT EXISTS git_head TEXT NULL;

ALTER TABLE paper_candidates
    ADD COLUMN IF NOT EXISTS session_start_utc TEXT NULL;

ALTER TABLE paper_candidates
    ADD COLUMN IF NOT EXISTS session_end_utc TEXT NULL;

ALTER TABLE paper_candidates
    ADD COLUMN IF NOT EXISTS failure_reason TEXT NULL;

DO $$
DECLARE
    constraint_name TEXT;
BEGIN
    FOR constraint_name IN
        SELECT conname
        FROM pg_constraint
        WHERE conrelid = 'paper_candidates'::regclass
          AND contype = 'c'
          AND pg_get_constraintdef(oid) ILIKE '%status%'
    LOOP
        EXECUTE format('ALTER TABLE paper_candidates DROP CONSTRAINT IF EXISTS %I', constraint_name);
    END LOOP;
END $$;

ALTER TABLE paper_candidates
    ADD CONSTRAINT paper_candidates_status_check
    CHECK (
        status IN (
            'eligible',
            'promoted',
            'active',
            'archived',
            'RETIRED',
            'WINNER_CANDIDATE'
        )
    );
