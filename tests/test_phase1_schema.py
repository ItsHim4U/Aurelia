"""Verification tests for Phase 1 additive-only PostgreSQL migration & seed script."""

from __future__ import annotations

import re
from pathlib import Path

MIGRATION_PATH = Path(__file__).resolve().parents[1] / "migrations" / "001_phase1_luna_schema.sql"

EXPECTED_SEATS: dict[str, tuple[str, str, str, str, str | None, str | None, str | None, str]] = {
    "+1": (
        "Chief of Staff",
        "front_office",
        "Luna",
        "gpt-5.6-luna",
        "Pixie",
        "deepseek-v4-flash",
        "[Standby: Pixie]",
        "0.2500",
    ),
    "1": (
        "Principal Engineer",
        "architecture",
        "Nova",
        "qwen-3.8-max",
        "Atlas",
        "glm-5.3",
        "[Standby: Atlas]",
        "0.5000",
    ),
    "2": (
        "Career & DS/AI Coach",
        "career",
        "Sage",
        "deepseek-v4-pro",
        "Echo",
        "deepseek-v4-flash",
        "[Standby: Echo]",
        "0.4000",
    ),
    "3": (
        "Software Engineer",
        "engineering",
        "Koda",
        "kimi-k3",
        "Forge",
        "minimax-m3",
        "[Standby: Forge]",
        "1.3000",
    ),
    "3B": (
        "DevOps & Pipeline Watcher",
        "engineering",
        "Sentinel",
        "python+minimax-m3",
        "Forge",
        "glm-5.3-flash",
        "[Standby: Forge]",
        "1.3000",
    ),
    "4": (
        "XAU/USD Strategist",
        "quant",
        "Quant",
        "deepseek-v4-pro",
        "Cipher",
        "glm-5.3",
        "[Standby: Cipher]",
        "1.3000",
    ),
    "5": (
        "XAU Batch Backtester",
        "quant",
        "Engine-5",
        "python+deepseek-v4-flash",
        "Cipher",
        "glm-5.3-flash",
        "[Standby: Cipher]",
        "1.3000",
    ),
    "6": (
        "Blind QA & Auditor",
        "qa",
        "Veritas",
        "gemini-3.8-flash",
        "Aegis",
        "grok-4.5",
        "[Standby: Aegis]",
        "0.4000",
    ),
    "6B": (
        "Ephemeral Adversarial Auditor",
        "qa",
        "Temp Red-Team",
        "ephemeral-cross-family",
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
        "python+glm-5.3-flash",
        "Pixie",
        "deepseek-v4-flash",
        "[Standby: Pixie]",
        "0.1000",
    ),
}


def _split_sql_statements(sql_text: str) -> list[str]:
    lines = [line for line in sql_text.splitlines() if not line.lstrip().startswith("--")]
    cleaned = "\n".join(lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]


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


class _FakePhase1Database:
    """Offline idempotent executor simulating Postgres DDL + ON CONFLICT upserts."""

    def __init__(self) -> None:
        self.tables: set[str] = set()
        self.indexes: set[str] = set()
        self.seats_registry: dict[str, dict[str, str | None]] = {}
        self.luna_memory: dict[str, dict[str, str]] = {}

    def execute_migration(self, sql_text: str) -> None:
        for stmt in _split_sql_statements(sql_text):
            upper = stmt.upper()
            assert "ALTER TABLE" not in upper
            assert "DROP TABLE" not in upper
            assert "DROP COLUMN" not in upper
            assert "RENAME " not in upper

            create_tbl = re.match(
                r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z0-9_]+)",
                stmt,
                re.IGNORECASE,
            )
            if create_tbl:
                self.tables.add(create_tbl.group(1).lower())
                continue

            create_idx = re.match(
                r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z0-9_]+)",
                stmt,
                re.IGNORECASE,
            )
            if create_idx:
                self.indexes.add(create_idx.group(1).lower())
                continue

            if stmt.upper().startswith("INSERT INTO SEATS_REGISTRY"):
                assert "ON CONFLICT (SEAT_ID) DO UPDATE" in upper
                values_block = stmt.split("VALUES", 1)[1].split("ON CONFLICT", 1)[0]
                for row_sql in _extract_value_tuples(values_block):
                    vals = _parse_tuple_values(row_sql)
                    seat_id = vals[0]
                    assert seat_id is not None
                    self.seats_registry[seat_id] = {
                        "role": vals[1],
                        "pod": vals[2],
                        "primary_name": vals[3],
                        "primary_model": vals[4],
                        "standby_name": vals[5],
                        "standby_model": vals[6],
                        "standby_badge": vals[7],
                        "daily_cap_usd": vals[8],
                    }
                continue

            if stmt.upper().startswith("INSERT INTO LUNA_MEMORY"):
                assert "ON CONFLICT (KEY) DO UPDATE" in upper
                values_block = stmt.split("VALUES", 1)[1].split("ON CONFLICT", 1)[0].strip()
                row_tuples = _extract_value_tuples(values_block)
                assert len(row_tuples) == 1
                vals = _parse_tuple_values(row_tuples[0])
                category, key, value = vals[0], vals[1], vals[2]
                assert category is not None and key is not None and value is not None
                self.luna_memory[key] = {
                    "category": category,
                    "key": key,
                    "value": value,
                }


def test_phase1_migration_additive_only_and_idempotent() -> None:
    assert MIGRATION_PATH.exists(), f"Missing migration file: {MIGRATION_PATH}"
    sql_text = MIGRATION_PATH.read_text(encoding="utf-8")

    db = _FakePhase1Database()
    # Execute twice to verify idempotency
    db.execute_migration(sql_text)
    db.execute_migration(sql_text)

    assert db.tables == {"seats_registry", "luna_memory", "luna_tasks", "luna_chat_log"}
    assert "idx_luna_chat_log_chat_id_created_at" in db.indexes
    assert "(chat_id, created_at DESC)" in sql_text

    # Verify all 11 seats seeded without duplicates
    assert len(db.seats_registry) == 11
    for seat_id, expected in EXPECTED_SEATS.items():
        actual = db.seats_registry[seat_id]
        assert (
            actual["role"],
            actual["pod"],
            actual["primary_name"],
            actual["primary_model"],
            actual["standby_name"],
            actual["standby_model"],
            actual["standby_badge"],
            actual["daily_cap_usd"],
        ) == expected

    # Verify luna_memory hardware_limit seed
    assert len(db.luna_memory) == 1
    hw = db.luna_memory["hardware_limit"]
    assert hw["category"] == "hardware"
    assert hw["value"] == "t3.small (2 vCPU, 2 GiB RAM) - max 1 heavy worker process"

    # Verify required CHECK constraints and UUID default are present in DDL
    assert "CHECK (category IN ('preference', 'hardware', 'constraint', 'focus'))" in sql_text
    assert "task_id UUID PRIMARY KEY DEFAULT gen_random_uuid()" in sql_text
    assert "CHECK (status IN ('queued', 'running', 'blocked', 'done'))" in sql_text
    assert "CHECK (role IN ('user', 'assistant'))" in sql_text
