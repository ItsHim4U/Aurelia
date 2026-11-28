-- Aurelia Phase 1: Luna Fast Lane & Seat Registry (Additive-Only Migration)
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; never alters, drops, or renames existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Seat Registry (11 production seats across pods)
CREATE TABLE IF NOT EXISTS seats_registry (
    seat_id TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    pod TEXT NOT NULL,
    primary_name TEXT NOT NULL,
    primary_model TEXT NOT NULL,
    standby_name TEXT NULL,
    standby_model TEXT NULL,
    standby_badge TEXT NULL,
    daily_cap_usd NUMERIC(10, 4) NOT NULL CHECK (daily_cap_usd >= 0),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Luna Memory (Strictly isolated from Seat #6 Veritas blind-QA queries)
CREATE TABLE IF NOT EXISTS luna_memory (
    id SERIAL PRIMARY KEY,
    category TEXT NOT NULL CHECK (category IN ('preference', 'hardware', 'constraint', 'focus')),
    key TEXT UNIQUE NOT NULL,
    value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Luna Tasks (Fast-Lane task intake queue for Phase 2 Nova handoff)
CREATE TABLE IF NOT EXISTS luna_tasks (
    task_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_prompt TEXT NOT NULL,
    intent_lane TEXT NOT NULL,
    target_seat TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'blocked', 'done')),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Luna Chat Log (Turn-level telemetry, persona, standby flag, latency & cost)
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

-- Seed 11 production seats idempotently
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
    ('+1', 'Chief of Staff', 'front_office', 'Luna', 'gpt-5.6-luna', 'Pixie', 'deepseek-v4-flash', '[Standby: Pixie]', 0.2500, TRUE, NOW()),
    ('1', 'Principal Engineer', 'architecture', 'Nova', 'qwen-3.8-max', 'Atlas', 'glm-5.3', '[Standby: Atlas]', 0.5000, TRUE, NOW()),
    ('2', 'Career & DS/AI Coach', 'career', 'Sage', 'deepseek-v4-pro', 'Echo', 'deepseek-v4-flash', '[Standby: Echo]', 0.4000, TRUE, NOW()),
    ('3', 'Software Engineer', 'engineering', 'Koda', 'kimi-k3', 'Forge', 'minimax-m3', '[Standby: Forge]', 1.3000, TRUE, NOW()),
    ('3B', 'DevOps & Pipeline Watcher', 'engineering', 'Sentinel', 'python+minimax-m3', 'Forge', 'glm-5.3-flash', '[Standby: Forge]', 1.3000, TRUE, NOW()),
    ('4', 'XAU/USD Strategist', 'quant', 'Quant', 'deepseek-v4-pro', 'Cipher', 'glm-5.3', '[Standby: Cipher]', 1.3000, TRUE, NOW()),
    ('5', 'XAU Batch Backtester', 'quant', 'Engine-5', 'python+deepseek-v4-flash', 'Cipher', 'glm-5.3-flash', '[Standby: Cipher]', 1.3000, TRUE, NOW()),
    ('6', 'Blind QA & Auditor', 'qa', 'Veritas', 'gemini-3.8-flash', 'Aegis', 'grok-4.5', '[Standby: Aegis]', 0.4000, TRUE, NOW()),
    ('6B', 'Ephemeral Adversarial Auditor', 'qa', 'Temp Red-Team', 'ephemeral-cross-family', NULL, NULL, NULL, 0.3000, TRUE, NOW()),
    ('6C', 'Dummy-Balance Paper Worker', 'qa', 'Paper-Sim', 'deterministic-python', NULL, NULL, NULL, 0.0000, TRUE, NOW()),
    ('7', 'Operations & Ledger Clerk', 'ops', 'Ledger-7', 'python+glm-5.3-flash', 'Pixie', 'deepseek-v4-flash', '[Standby: Pixie]', 0.1000, TRUE, NOW())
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

-- Seed initial hardware constraint in luna_memory idempotently
INSERT INTO luna_memory (category, key, value, updated_at)
VALUES (
    'hardware',
    'hardware_limit',
    't3.small (2 vCPU, 2 GiB RAM) - max 1 heavy worker process',
    NOW()
)
ON CONFLICT (key) DO UPDATE SET
    category = EXCLUDED.category,
    value = EXCLUDED.value,
    updated_at = NOW();
