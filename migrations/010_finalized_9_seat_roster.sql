-- Aurelia Finalized 9-Seat + 2-Pool Roster & 3/4 Governance Quorum Sync
-- Constraint: Additive-only, idempotent upsert into seats_registry.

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
    ('1', 'Principal Engineer', 'architecture', 'Nova', 'qwen4-max', 'Escalation', 'claude-sonnet-5.5', '[Escalation: claude-sonnet-5.5]', 0.5000, TRUE, NOW()),
    ('2', 'XAU Strategy Architect', 'quant', 'Alpha', 'deepseek/deepseek-v4-pro', 'Standby', 'zai-org/GLM-5.3', '[Standby: zai-org/GLM-5.3]', 0.4000, TRUE, NOW()),
    ('3', 'CTO & GitHub Ops', 'engineering', 'Sylvie', 'gpt-5.6-sol', 'Escalation', 'claude-sonnet-5.5', '[Escalation: claude-sonnet-5.5]', 1.3000, TRUE, NOW()),
    ('4', 'XAU Desk Lead', 'quant', 'Aegis', 'deepseek-v4-pro', NULL, NULL, NULL, 1.3000, TRUE, NOW()),
    ('5', 'XAU Backtest Runner', 'quant', 'Chronos', 'gemini-3.8-flash', NULL, NULL, NULL, 1.3000, TRUE, NOW()),
    ('6', 'QA, Security & Compliance Auditor', 'qa', 'Veritas', 'glm-5.3', NULL, NULL, NULL, 0.4000, TRUE, NOW()),
    ('7', 'Ops & Telemetry', 'ops', 'Pulse', 'claude-haiku-5.5', NULL, NULL, NULL, 0.1000, TRUE, NOW()),
    ('8', 'Dedicated Sandbox Builder', 'engineering', 'Forge', 'moonshotai/Kimi-K2.7-Code', 'Cipher', 'zai-org/GLM-5.3', '[Standby: Cipher]', 1.3000, TRUE, NOW()),
    ('pool_fast', 'Contract Worker Data', 'pool', 'pool_fast', 'deepseek-v4.1-flash', NULL, NULL, NULL, 0.2500, TRUE, NOW()),
    ('pool_deep', 'Research Scout', 'pool', 'pool_deep', 'gemini-3.8-flash', 'Escalation', 'claude-sonnet-5.5', '[Escalation: claude-sonnet-5.5]', 0.5000, TRUE, NOW())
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
