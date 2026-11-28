"""Verification tests for Phase 2 additive-only PostgreSQL migration & SeatRouter truth."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.seat_router import SeatRouter

MIGRATION_PATH = Path(__file__).resolve().parents[1] / "migrations" / "002_phase2_nova_veto.sql"
MIGRATION_003_PATH = (
    Path(__file__).resolve().parents[1] / "migrations" / "003_exact_provider_slugs.sql"
)

EXPECTED_PHASE2_SEATS: dict[
    str, tuple[str, str, str, str, str | None, str | None, str | None, str]
] = {
    "+1": (
        "Chief of Staff",
        "front_office",
        "Luna",
        "gpt-6-luna",
        "Pixie",
        "deepseek/deepseek-v4-flash",
        "[Standby: Pixie]",
        "0.2500",
    ),
    "1": (
        "Principal Engineer",
        "architecture",
        "Nova",
        "Qwen/Qwen3.8-Max-Prime",
        "Atlas",
        "deepseek/deepseek-v4-pro",
        "[Standby: Atlas]",
        "0.5000",
    ),
    "2": (
        "Career & DS/AI Coach",
        "career",
        "Sage",
        "deepseek/deepseek-v4-pro",
        "Echo",
        "Qwen/Qwen3.8-Max",
        "[Standby: Echo]",
        "0.4000",
    ),
    "3": (
        "Software Engineer",
        "engineering",
        "Koda",
        "moonshotai/Kimi-K3",
        "Forge",
        "moonshotai/Kimi-K2.7-Code",
        "[Standby: Forge]",
        "1.3000",
    ),
    "3B": (
        "DevOps & Pipeline Watcher",
        "engineering",
        "Sentinel",
        "python+MiniMaxAI/MiniMax-M3",
        "Forge",
        "z-ai/glm-5.3-flash",
        "[Standby: Forge]",
        "1.3000",
    ),
    "4": (
        "XAU/USD Strategist",
        "quant",
        "Quant",
        "deepseek/deepseek-v4-pro",
        "Cipher",
        "zai-org/GLM-5.3",
        "[Standby: Cipher]",
        "1.3000",
    ),
    "5": (
        "XAU Batch Backtester",
        "quant",
        "Engine-5",
        "python+deepseek/deepseek-v4-flash",
        "Cipher",
        "z-ai/glm-5.3-flash",
        "[Standby: Cipher]",
        "1.3000",
    ),
    "6": (
        "Blind QA & Auditor",
        "qa",
        "Veritas",
        "google/gemini-3.8-flash",
        "Aegis",
        "zai-org/GLM-5.3",
        "[Standby: Aegis]",
        "0.4000",
    ),
    "6B": (
        "Ephemeral Adversarial Auditor",
        "qa",
        "Temp Red-Team",
        "xai/grok-4.5",
        None,
        None,
        None,
        "0.3000",
    ),
    "6C": (
        "Dummy-Balance Paper Worker",
        "qa",
        "Paper-Sim",
        "deterministic-python",
        None,
        None,
        None,
        "0.0000",
    ),
    "7": (
        "Operations & Ledger Clerk",
        "ops",
        "Ledger-7",
        "python+z-ai/glm-5.3-flash",
        "Pixie",
        "deepseek/deepseek-v4-flash",
        "[Standby: Pixie]",
        "0.1000",
    ),
}


def _strip_comments(sql_text: str) -> str:
    return "\n".join(
        line for line in sql_text.splitlines() if not line.lstrip().startswith("--")
    )


def _extract_value_tuples(values_block: str) -> list[str]:
    tuples: list[str] = []
    depth = 0
    in_quotes = False
    start: int | None = None
    for idx, ch in enumerate(values_block):
        if ch == "'":
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                if depth == 0:
                    start = idx + 1
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and start is not None:
                    tuples.append(values_block[start:idx])
                    start = None
    return tuples


def _parse_tuple_values(tuple_sql: str) -> list[str | None]:
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for ch in tuple_sql:
        if ch == "'":
            in_quotes = not in_quotes
            current.append(ch)
        elif ch == "," and not in_quotes:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        parts.append("".join(current).strip())

    parsed: list[str | None] = []
    for item in parts:
        if item.upper() == "NULL":
            parsed.append(None)
        elif item.startswith("'") and item.endswith("'"):
            parsed.append(item[1:-1])
        else:
            parsed.append(item)
    return parsed


def test_phase2_migration_seat_bindings_and_additive_safety() -> None:
    assert MIGRATION_PATH.exists(), f"Missing migration file: {MIGRATION_PATH}"
    sql_text = MIGRATION_PATH.read_text(encoding="utf-8")
    cleaned = _strip_comments(sql_text)
    upper = cleaned.upper()

    # Additive-only safety checks
    assert "DROP TABLE" not in upper
    assert "DROP COLUMN" not in upper
    assert "TRUNCATE " not in upper
    assert "DELETE FROM" not in upper
    assert "RENAME " not in upper

    # Verify ON CONFLICT (seat_id) DO UPDATE upsert for all 11 seats
    upsert_match = re.search(
        r"INSERT\s+INTO\s+seats_registry\s*\(.*?\)\s*VALUES\s*(.*?)\s*ON\s+CONFLICT\s*\(\s*seat_id\s*\)\s*DO\s+UPDATE",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    assert upsert_match is not None, (
        "Expected INSERT INTO seats_registry ... ON CONFLICT (seat_id) DO UPDATE"
    )

    parsed_seats: dict[str, tuple[str | None, ...]] = {}
    for row_sql in _extract_value_tuples(upsert_match.group(1)):
        vals = _parse_tuple_values(row_sql)
        seat_id = vals[0]
        assert seat_id is not None
        parsed_seats[seat_id] = tuple(vals[1:9])

    assert len(parsed_seats) == 11
    assert parsed_seats == EXPECTED_PHASE2_SEATS


def test_phase2_migration_luna_tasks_status_and_new_tables() -> None:
    sql_text = MIGRATION_PATH.read_text(encoding="utf-8")
    cleaned = _strip_comments(sql_text)

    # Verify luna_tasks.status constraint expansion
    assert "luna_tasks" in cleaned
    expected_statuses = [
        "queued",
        "awaiting_approval",
        "vetoed",
        "overridden",
        "approved",
        "running",
        "blocked",
        "done",
    ]
    status_check_match = re.search(
        r"ADD\s+CONSTRAINT\s+luna_tasks_status_check\s+CHECK\s*\(\s*status\s+IN\s*\((.*?)\)\s*\)",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    assert status_check_match is not None
    actual_statuses = [s.strip().strip("'") for s in status_check_match.group(1).split(",")]
    assert actual_statuses == expected_statuses

    # Verify nova_audits table & constraints
    nova_match = re.search(
        r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+nova_audits\s*\((.*?)\)\s*;",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    assert nova_match is not None
    nova_ddl = nova_match.group(1)
    for required_fragment in (
        "audit_id UUID PRIMARY KEY DEFAULT gen_random_uuid()",
        "task_id UUID REFERENCES luna_tasks(task_id)",
        "persona_used TEXT",
        "model_used TEXT",
        "is_standby BOOLEAN DEFAULT FALSE",
        "verdict TEXT CHECK (verdict IN ('greenlit', 'counter', 'veto', 'clarify'))",
        "risk_flags JSONB DEFAULT '[]'::jsonb",
        "blunt_reason TEXT",
        "counter_proposal TEXT NULL",
        "action_plan JSONB DEFAULT '[]'::jsonb",
        "latency_ms INT",
        "cost_usd NUMERIC(10, 6)",
        "created_at TIMESTAMPTZ DEFAULT NOW()",
    ):
        assert required_fragment in nova_ddl

    # Verify founder_overrides table & constraints
    overrides_match = re.search(
        r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+founder_overrides\s*\((.*?)\)\s*;",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    assert overrides_match is not None
    overrides_ddl = overrides_match.group(1)
    for required_fragment in (
        "override_id UUID PRIMARY KEY DEFAULT gen_random_uuid()",
        "task_id UUID REFERENCES luna_tasks(task_id)",
        "audit_id UUID REFERENCES nova_audits(audit_id)",
        "nova_verdict TEXT",
        "outcome_status TEXT DEFAULT 'pending'",
        "notes TEXT NULL",
        "created_at TIMESTAMPTZ DEFAULT NOW()",
    ):
        assert required_fragment in overrides_ddl


@pytest.mark.anyio
async def test_seat_router_requires_seats_registry_without_hardcoded_fallback() -> None:
    router = SeatRouter(api_base_url="https://mock.goat.local/v1", api_key="test-key")
    try:
        with pytest.raises(RuntimeError, match="seats_registry"):
            await router.get_seat_config("+1")
    finally:
        await router.aclose()


def test_003_exact_provider_slugs_migration_seat_bindings_and_additive_safety() -> None:
    assert MIGRATION_003_PATH.exists(), f"Missing migration file: {MIGRATION_003_PATH}"
    sql_text = MIGRATION_003_PATH.read_text(encoding="utf-8")
    cleaned = _strip_comments(sql_text)
    upper = cleaned.upper()

    assert "DROP TABLE" not in upper
    assert "DROP COLUMN" not in upper
    assert "TRUNCATE " not in upper
    assert "DELETE FROM" not in upper
    assert "RENAME " not in upper

    upsert_match = re.search(
        r"INSERT\s+INTO\s+seats_registry\s*\(.*?\)\s*VALUES\s*(.*?)\s*ON\s+CONFLICT\s*\(\s*seat_id\s*\)\s*DO\s+UPDATE",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    assert upsert_match is not None, (
        "Expected INSERT INTO seats_registry ... ON CONFLICT (seat_id) DO UPDATE"
    )

    parsed_seats: dict[str, tuple[str | None, ...]] = {}
    for row_sql in _extract_value_tuples(upsert_match.group(1)):
        vals = _parse_tuple_values(row_sql)
        seat_id = vals[0]
        assert seat_id is not None
        parsed_seats[seat_id] = tuple(vals[1:9])

    assert len(parsed_seats) == 11
    assert parsed_seats == EXPECTED_PHASE2_SEATS
