-- Aurelia Phase 4A: Ledger-7 Daily IST Governance Scorecard (Additive-Only Migration)
-- Target environment: PostgreSQL / Supabase (AWS EC2 t3.small, 2 vCPU / 2 GiB RAM)
-- Constraint: Additive-only; never drops or truncates existing tables.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Daily Governance Reports (Idempotent 23:30 IST Ledger-7 scorecard persistence)
CREATE TABLE IF NOT EXISTS daily_governance_reports (
    report_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ist_date DATE UNIQUE NOT NULL,
    total_spend_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    tasks_completed INT NOT NULL DEFAULT 0,
    tasks_blocked INT NOT NULL DEFAULT 0,
    nova_vetoes INT NOT NULL DEFAULT 0,
    nova_counters INT NOT NULL DEFAULT 0,
    qa_passed INT NOT NULL DEFAULT 0,
    qa_flagged INT NOT NULL DEFAULT 0,
    overrides_validated INT NOT NULL DEFAULT 0,
    overrides_regressed INT NOT NULL DEFAULT 0,
    summary_card TEXT NOT NULL,
    delivered_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_daily_governance_reports_ist_date
    ON daily_governance_reports (ist_date DESC);
