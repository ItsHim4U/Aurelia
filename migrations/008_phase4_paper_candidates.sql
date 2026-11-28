-- Aurelia Phase 4B: Paper-Sim (#6C) Strategy Promotion Gate (Additive-Only Migration)
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; never drops or truncates existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Paper Candidates (Qualified Seat #4 XAU strategies eligible/promoted to Paper-Sim #6C)
CREATE TABLE IF NOT EXISTS paper_candidates (
    candidate_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id UUID UNIQUE REFERENCES luna_tasks(task_id),
    execution_id UUID REFERENCES pod_executions(execution_id),
    qa_id UUID REFERENCES qa_verdicts(qa_id),
    strategy_name TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    red_team_notes TEXT NULL,
    status TEXT NOT NULL DEFAULT 'eligible' CHECK (status IN ('eligible', 'promoted', 'archived')),
    promoted_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_paper_candidates_status_created_at
    ON paper_candidates (status, created_at DESC);
