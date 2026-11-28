-- Aurelia Phase 3A: Pod Execution Persistence & Task Spec Columns (Additive-Only Migration)
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; never drops or truncates existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Pod Executions (Stores deterministic & LLM deliverables for Blind QA before marking done)
CREATE TABLE IF NOT EXISTS pod_executions (
    execution_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id UUID REFERENCES luna_tasks(task_id),
    seat_id TEXT NOT NULL,
    persona_used TEXT NOT NULL,
    model_used TEXT NOT NULL,
    is_standby BOOLEAN DEFAULT FALSE,
    effective_spec TEXT NOT NULL,
    artifact_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary_text TEXT NOT NULL,
    latency_ms INT NOT NULL DEFAULT 0,
    cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pod_executions_task_id_created_at
    ON pod_executions (task_id, created_at DESC);

-- 2. Additive columns on luna_tasks for counter-proposals and execution summaries
ALTER TABLE luna_tasks
    ADD COLUMN IF NOT EXISTS counter_proposal TEXT NULL;

ALTER TABLE luna_tasks
    ADD COLUMN IF NOT EXISTS result_summary TEXT NULL;
