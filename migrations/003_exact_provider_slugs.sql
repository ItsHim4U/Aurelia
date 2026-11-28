-- Aurelia Phase 2/3 Hotfix: Exact Case-Sensitive CommandCode Provider Model IDs
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; upserts seats_registry without dropping or altering data.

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
