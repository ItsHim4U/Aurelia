-- Aurelia Phase 7: 3-Department Hierarchy, Multi-Repo Worktrees & Scoped Seat Memory
-- Constraint: Additive-only; never drops or truncates existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Sync seats_registry to match src/aurelia/config.py canonical bindings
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
    ('0', 'Sovereign Lead / Final Decision Authority', 'sovereign', 'Demon', 'human', NULL, NULL, NULL, 0.0000, TRUE, NOW()),
    ('+1', 'Front-Desk Router / Intake', 'front_office', 'Luna', 'gpt-6-luna', NULL, NULL, NULL, 0.2500, TRUE, NOW()),
    ('1', 'Principal Engineer', 'engineering', 'Nova', 'qwen4-max', 'Escalation', 'claude-sonnet-5.5', '[Escalation: claude-sonnet-5.5]', 0.5000, TRUE, NOW()),
    ('2', 'XAU Strategy Architect', 'xau', 'Alpha', 'deepseek/deepseek-v4-pro', 'Standby', 'zai-org/GLM-5.3', '[Standby: zai-org/GLM-5.3]', 0.4000, TRUE, NOW()),
    ('3', 'CTO & GitHub Ops', 'engineering', 'Sylvie', 'gpt-5.6-sol', 'Escalation', 'claude-sonnet-5.5', '[Escalation: claude-sonnet-5.5]', 1.3000, TRUE, NOW()),
    ('4', 'XAU Desk Lead', 'xau', 'Aegis', 'deepseek-v4-pro', NULL, NULL, NULL, 1.3000, TRUE, NOW()),
    ('5', 'XAU Backtest Runner', 'xau', 'Chronos', 'gemini-3.8-flash', NULL, NULL, NULL, 1.3000, TRUE, NOW()),
    ('6', 'QA, Security & Compliance Auditor', 'assurance', 'Veritas', 'glm-5.3', NULL, NULL, NULL, 0.4000, TRUE, NOW()),
    ('7', 'Ops & Telemetry', 'assurance', 'Pulse', 'claude-haiku-5.5', NULL, NULL, NULL, 0.1000, TRUE, NOW()),
    ('8', 'Dedicated Sandbox Builder', 'engineering', 'Forge', 'moonshotai/Kimi-K2.7-Code', 'Cipher', 'zai-org/GLM-5.3', '[Standby: Cipher]', 1.3000, TRUE, NOW()),
    ('pool_fast', 'Contract Worker Data', 'engineering', 'pool_fast', 'deepseek-v4.1-flash', NULL, NULL, NULL, 0.2500, TRUE, NOW()),
    ('pool_deep', 'Research Scout', 'engineering', 'pool_deep', 'gemini-3.8-flash', 'Escalation', 'claude-sonnet-5.5', '[Escalation: claude-sonnet-5.5]', 0.5000, TRUE, NOW())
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

-- 2. 3-Department Hierarchy & Dynamic Multi-Repo Worktree columns on luna_tasks
ALTER TABLE luna_tasks
    ADD COLUMN IF NOT EXISTS department TEXT NULL
        CHECK (department IN ('xau', 'engineering', 'assurance'));

ALTER TABLE luna_tasks
    ADD COLUMN IF NOT EXISTS repo_target TEXT NULL;

ALTER TABLE luna_tasks
    ADD COLUMN IF NOT EXISTS branch_name TEXT NULL;

ALTER TABLE luna_tasks
    ADD COLUMN IF NOT EXISTS verify_cmd TEXT NULL;

CREATE INDEX IF NOT EXISTS idx_luna_tasks_department_status
    ON luna_tasks (department, status, created_at ASC);

-- 3. Per-department spend attribution on spend_ledger
ALTER TABLE spend_ledger
    ADD COLUMN IF NOT EXISTS department TEXT NULL
        CHECK (department IN ('xau', 'engineering', 'assurance'));

CREATE INDEX IF NOT EXISTS idx_spend_ledger_department_ist_date
    ON spend_ledger (department, ((created_at AT TIME ZONE 'Asia/Kolkata')::date));

-- 4. Scoped Institutional Memory (Department Heads #1/#4/#6 and Seats #1-#3)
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
