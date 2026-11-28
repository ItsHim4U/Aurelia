-- Aurelia Phase 2: 11-Seat Model Registry Sync, Nova Audits & Founder Overrides
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; never drops or alters existing data in luna_* or ledger tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Sync exact 11-seat model registry (seats_registry is single source of truth)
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
    ('+1', 'Chief of Staff', 'front_office', 'Luna', 'gpt-6-luna', 'Pixie', 'deepseek/deepseek-v4-flash', '[Standby: Pixie]', 0.2500, TRUE, NOW()),
    ('1', 'Principal Engineer', 'architecture', 'Nova', 'Qwen/Qwen3.8-Max-Prime', 'Atlas', 'deepseek/deepseek-v4-pro', '[Standby: Atlas]', 0.5000, TRUE, NOW()),
    ('2', 'Career & DS/AI Coach', 'career', 'Sage', 'deepseek/deepseek-v4-pro', 'Echo', 'Qwen/Qwen3.8-Max', '[Standby: Echo]', 0.4000, TRUE, NOW()),
    ('3', 'Software Engineer', 'engineering', 'Koda', 'moonshotai/Kimi-K3', 'Forge', 'moonshotai/Kimi-K2.7-Code', '[Standby: Forge]', 1.3000, TRUE, NOW()),
    ('3B', 'DevOps & Pipeline Watcher', 'engineering', 'Sentinel', 'python+MiniMaxAI/MiniMax-M3', 'Forge', 'z-ai/glm-5.3-flash', '[Standby: Forge]', 1.3000, TRUE, NOW()),
    ('4', 'XAU/USD Strategist', 'quant', 'Quant', 'deepseek/deepseek-v4-pro', 'Cipher', 'zai-org/GLM-5.3', '[Standby: Cipher]', 1.3000, TRUE, NOW()),
    ('5', 'XAU Batch Backtester', 'quant', 'Engine-5', 'python+deepseek/deepseek-v4-flash', 'Cipher', 'z-ai/glm-5.3-flash', '[Standby: Cipher]', 1.3000, TRUE, NOW()),
    ('6', 'Blind QA & Auditor', 'qa', 'Veritas', 'google/gemini-3.8-flash', 'Aegis', 'zai-org/GLM-5.3', '[Standby: Aegis]', 0.4000, TRUE, NOW()),
    ('6B', 'Ephemeral Adversarial Auditor', 'qa', 'Temp Red-Team', 'xai/grok-4.5', NULL, NULL, NULL, 0.3000, TRUE, NOW()),
    ('6C', 'Dummy-Balance Paper Worker', 'qa', 'Paper-Sim', 'deterministic-python', NULL, NULL, NULL, 0.0000, TRUE, NOW()),
    ('7', 'Operations & Ledger Clerk', 'ops', 'Ledger-7', 'python+z-ai/glm-5.3-flash', 'Pixie', 'deepseek/deepseek-v4-flash', '[Standby: Pixie]', 0.1000, TRUE, NOW())
ON CONFLICT (seat_id) DO UPDATE SET
    role = EXCLUDED.role,
    pod = EXCLUDED.pod,
    primary_name = EXCLUDED.primary_name,
    primary_model = EXCLUDED.primary_model,
    standby_name = EXCLUDED.standby_name,
    standby_model = EXCLUDED.standby_model,
    standby_badge = EXCLUDED.standby_badge,
    daily_cap_usd = EXCLUDED.daily_cap_usd,
    is_active = EXCLUDED.is_active,
    updated_at = NOW();

-- 2. Expand luna_tasks.status CHECK constraint idempotently without altering existing rows
DO $$
DECLARE
    constraint_name TEXT;
BEGIN
    FOR constraint_name IN
        SELECT conname
        FROM pg_constraint
        WHERE conrelid = 'luna_tasks'::regclass
          AND contype = 'c'
          AND pg_get_constraintdef(oid) ILIKE '%status%'
    LOOP
        EXECUTE format('ALTER TABLE luna_tasks DROP CONSTRAINT IF EXISTS %I', constraint_name);
    END LOOP;
END $$;

ALTER TABLE luna_tasks
    ADD CONSTRAINT luna_tasks_status_check
    CHECK (status IN ('queued', 'awaiting_approval', 'vetoed', 'overridden', 'approved', 'running', 'blocked', 'done'));

-- 3. Nova Audits (Phase 2 Seat #1 architectural & veto audit trail)
CREATE TABLE IF NOT EXISTS nova_audits (
    audit_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id UUID REFERENCES luna_tasks(task_id),
    persona_used TEXT,
    model_used TEXT,
    is_standby BOOLEAN DEFAULT FALSE,
    verdict TEXT CHECK (verdict IN ('greenlit', 'counter', 'veto', 'clarify')),
    risk_flags JSONB DEFAULT '[]'::jsonb,
    blunt_reason TEXT,
    counter_proposal TEXT NULL,
    action_plan JSONB DEFAULT '[]'::jsonb,
    latency_ms INT,
    cost_usd NUMERIC(10, 6),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_nova_audits_task_id_created_at
    ON nova_audits (task_id, created_at DESC);

-- 4. Founder Overrides (tracks Founder decisions overriding Nova verdicts)
CREATE TABLE IF NOT EXISTS founder_overrides (
    override_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id UUID REFERENCES luna_tasks(task_id),
    audit_id UUID REFERENCES nova_audits(audit_id),
    nova_verdict TEXT,
    outcome_status TEXT DEFAULT 'pending',
    notes TEXT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_founder_overrides_task_id_created_at
    ON founder_overrides (task_id, created_at DESC);
