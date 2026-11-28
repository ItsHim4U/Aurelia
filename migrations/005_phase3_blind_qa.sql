-- Aurelia Phase 3B: Cross-Family Blind QA & Conditional Red-Team Verdicts (Additive-Only Migration)
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; never drops or truncates existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. QA Verdicts (Stores Seat #6 Veritas blind QA & Seat #6B Red-Team adversarial notes)
CREATE TABLE IF NOT EXISTS qa_verdicts (
    qa_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id UUID REFERENCES luna_tasks(task_id),
    execution_id UUID REFERENCES pod_executions(execution_id),
    qa_persona TEXT NOT NULL,
    qa_model TEXT NOT NULL,
    is_standby BOOLEAN DEFAULT FALSE,
    passed BOOLEAN NOT NULL,
    defects JSONB NOT NULL DEFAULT '[]'::jsonb,
    red_team_notes TEXT NULL,
    latency_ms INT NOT NULL DEFAULT 0,
    cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_qa_verdicts_task_id_created_at
    ON qa_verdicts (task_id, created_at DESC);
