-- Phase 3C: Add 'auditing' to luna_tasks.status CHECK constraint for atomic Nova claim.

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
    CHECK (
        status IN (
            'queued',
            'auditing',
            'awaiting_approval',
            'vetoed',
            'overridden',
            'approved',
            'running',
            'blocked',
            'done'
        )
    );
