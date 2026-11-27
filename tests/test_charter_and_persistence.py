"""Offline tests for Phase 3 persistent governance state, FastAPI lifespan, and Task #001."""

import json
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from aurelia.api import RunStartRequest, create_app
from aurelia.charter import (
    CEO_TASK_001_SYSTEM_PROMPT,
    INSTITUTIONAL_CHARTER_JSON_SCHEMA,
    REQUIRED_CHARTER_SEATS,
    InstitutionalCharter,
    SeatSOP,
    _has_negated_scrum_reference,
    build_task_001_request,
    extract_charter_from_payload,
    parse_ceo_charter_response,
    run_task_001,
    validate_charter_rules,
)
from aurelia.config import Settings
from aurelia.graph import ceo_gate_node, ceo_node
from aurelia.ledger import BoardPacketRecord, InMemoryLedgerRepository, PostgresLedgerRepository
from aurelia.models import SeatModelRouter, SpendGateBlockedError


class ScriptedSeatRunnable:
    """Deterministic offline runnable returning scripted AIMessage responses."""

    def __init__(self, handler: Callable[[list[Any], int], AIMessage]) -> None:
        self._handler = handler
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> AIMessage:
        call_index = len(self.calls)
        self.calls.append(messages)
        return self._handler(messages, call_index)


def _offline_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "openai_api_key": "offline-openai",
        "anthropic_api_key": "offline-anthropic",
        "google_api_key": "offline-google",
        "daily_soft_cap_usd": 2.50,
        "daily_hard_cap_usd": 4.00,
        "founder_error_ceiling_pct": 5.0,
        "system_frozen": False,
        "langgraph_strict_msgpack": True,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _sample_sop(
    seat_id: str,
    *,
    role: str | None = None,
    daily_schedule_ist: str = "09:30-18:00 IST: Execute assigned institutional duties.",
    triggers: list[str] | None = None,
) -> SeatSOP:
    return SeatSOP(
        seat_id=seat_id,
        role=role or f"Seat {seat_id} Operator",
        daily_schedule_ist=daily_schedule_ist,
        triggers=triggers or ["IST cron schedule", "Ops Clerk #7 dispatch"],
        inputs=["Task brief", "Spend ledger status"],
        outputs=["Verified deliverable", "Daily Scrum update"],
        kpis=["100% guardrail compliance", "Zero missed IST deadlines"],
        escalation_rule="Escalate blockers to Ops Clerk #7; Pre-Board gates via QA #6 and CEO #1.",
    )


def _build_valid_charter() -> InstitutionalCharter:
    return InstitutionalCharter(
        institution_name="Aurelia",
        bi_management_confirmed=True,
        seat_sops=[
            _sample_sop(
                "2",
                role="Strategy, Learning & Career",
                daily_schedule_ist="07:30-10:30 IST: DS/AI active-recall drills & xdityx job hunt.",
            ),
            _sample_sop(
                "3",
                role="GitHub & Pipeline Ops",
                daily_schedule_ist="10:30-14:00 IST: xdityx PRs, CI/CD reliability & deploys.",
            ),
            _sample_sop(
                "4",
                role="XAU Desk Lead",
                daily_schedule_ist="14:00-22:30 IST: Live XAUUSD copilot ops & risk discipline.",
            ),
            _sample_sop(
                "5",
                role="XAU Backtest 1:4/1:5",
                daily_schedule_ist=(
                    "23:00-02:00 IST: Batch 1:4/1:5 R:R backtests + spread/slippage checks."
                ),
            ),
            _sample_sop(
                "6",
                role="QA & Compliance Auditor",
                daily_schedule_ist="18:00-20:30 IST: Blind QA & curriculum testing.",
            ),
            _sample_sop(
                "7",
                role="Ops & Telemetry Clerk",
                daily_schedule_ist=(
                    "09:15 IST Daily Scrum (Seats #2-#6; CEO #1 excluded); "
                    "21:00 IST EOD rollup to CEO (#1) & $2.50/$4.00 finance ledger enforcement."
                ),
            ),
            _sample_sop(
                "pool",
                role="Contract Worker Pool",
                daily_schedule_ist="On-demand IST while daily spend < $2.50 soft cap.",
            ),
        ],
        first_week_milestones=[
            "Approve Task #001 Operational Charter",
            "Run initial xdityx repo CI/CD & active-recall sprint",
            "Validate batch XAUUSD 1:4 and 1:5 backtest spread/slippage baseline",
        ],
    )


def test_persistent_system_freeze_blocks_router_across_fresh_settings() -> None:
    repo = InMemoryLedgerRepository()
    assert repo.is_system_frozen() is False

    repo.set_system_frozen(True, reason="Founder escape rate exceeded 5% ceiling")
    assert repo.is_system_frozen() is True

    # Simulate process restart with a fresh Settings object where system_frozen=False
    fresh_settings = _offline_settings(system_frozen=False)
    fake_ceo = ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="should not run"))
    fresh_router = SeatModelRouter(
        ledger=repo,
        settings=fresh_settings,
        seat_overrides={"1": fake_ceo},
    )

    with pytest.raises(SpendGateBlockedError) as exc_info:
        fresh_router.invoke_seat("1", [HumanMessage(content="Proceed?")], run_id=uuid4())

    assert exc_info.value.decision == "BLOCK"
    assert len(fake_ceo.calls) == 0

    repo.set_system_frozen(False, reason="Founder manual unfreeze")
    assert repo.is_system_frozen() is False


def test_auto_freeze_persists_across_fastapi_app_restart() -> None:
    shared_ledger = InMemoryLedgerRepository()
    checkpointer = InMemorySaver()
    overrides = {
        "7": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps({"summary": "ok", "acceptance_criteria": ["c1"], "payload": {}}),
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps({"qa_status": "PASSED", "qa_notes": "ok"}),
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps({"ceo_status": "APPROVED", "ceo_notes": "ok"}),
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps({"briefing": "Board Briefing ready."}),
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            )
        ),
    }

    for idx in range(9):
        shared_ledger.upsert_board_packet(
            BoardPacketRecord(
                run_id=f"prior-{idx}",
                origin_seat="3",
                title=f"Prior {idx}",
                payload={},
                qa_status="PASSED",
                ceo_status="APPROVED",
                founder_verdict="REJECTED" if idx == 0 else "ACCEPTED",
            )
        )

    app_v1 = create_app(
        settings=_offline_settings(),
        ledger=shared_ledger,
        router=SeatModelRouter(
            ledger=shared_ledger,
            settings=_offline_settings(),
            seat_overrides=overrides,
        ),
        checkpointer=checkpointer,
    )

    with TestClient(app_v1) as client:
        start_resp = client.post(
            "/runs/start",
            json={
                "run_id": "sample-10",
                "task_title": "Sample 10",
                "task_brief": "Trigger auto-freeze",
                "origin_seat": "3",
            },
        )
        assert start_resp.status_code == 200

        verdict_resp = client.post(
            "/runs/sample-10/verdict",
            json={"verdict": "REJECTED", "feedback": "Escape rate breach"},
        )
        assert verdict_resp.status_code == 200
        assert verdict_resp.json()["auto_frozen"] is True
        assert shared_ledger.is_system_frozen() is True

    # Simulate restart with fresh Settings(system_frozen=False) reading same persistent ledger
    fresh_settings = _offline_settings(system_frozen=False)
    app_v2 = create_app(
        settings=fresh_settings,
        ledger=shared_ledger,
        router=SeatModelRouter(
            ledger=shared_ledger,
            settings=fresh_settings,
            seat_overrides=overrides,
        ),
        checkpointer=checkpointer,
    )

    with TestClient(app_v2) as restarted_client:
        health_data = restarted_client.get("/health").json()
        assert health_data == {"status": "ok", "system_frozen": True}

        ledger_data = restarted_client.get("/ledger/status").json()
        assert ledger_data["system_frozen"] is True
        assert ledger_data["gate_status"] == "BLOCK"

        blocked_resp = restarted_client.post(
            "/runs/start",
            json={
                "run_id": "sample-11",
                "task_title": "Blocked After Restart",
                "task_brief": "Must return 503 due to persisted freeze",
                "origin_seat": "3",
            },
        )
        assert blocked_resp.status_code == 503


def test_postgres_ledger_repository_state_and_charter_sql() -> None:
    executed: list[tuple[str, Any]] = []
    fetch_queue: list[Any] = [
        (True,),
        ({"frozen": False},),
        (
            1,
            UUID("11111111-1111-1111-1111-111111111111"),
            {"institution_name": "Aurelia"},
            "APPROVED",
            datetime.now(),
        ),
    ]

    class FakeConn:
        def execute(self, sql: str, params: Any = None) -> "FakeConn":
            executed.append((sql, params))
            return self

        def fetchone(self) -> Any:
            return fetch_queue.pop(0) if fetch_queue else None

    class FakePool:
        @contextmanager
        def connection(self):  # type: ignore[no-untyped-def]
            yield FakeConn()

    repo = PostgresLedgerRepository(pool=FakePool())  # type: ignore[arg-type]

    assert repo.is_system_frozen() is True
    assert repo.is_system_frozen() is False

    repo.set_system_frozen(True, reason="Escape rate > 5%")
    assert any("INSERT INTO system_state" in sql for sql, _ in executed)

    run_uuid = UUID("11111111-1111-1111-1111-111111111111")
    charter_dict = _build_valid_charter().model_dump()
    repo.save_charter(run_uuid, charter_dict, status="DRAFT")
    repo.save_charter(run_uuid, charter_dict, status="APPROVED")

    charter_inserts = [
        params for sql, params in executed if "INSERT INTO institutional_charters" in sql
    ]
    assert len(charter_inserts) == 2
    assert charter_inserts[0][2] == "DRAFT"
    assert charter_inserts[0][3] is None
    assert charter_inserts[1][2] == "APPROVED"
    assert charter_inserts[1][3] is not None

    loaded = repo.get_charter(run_uuid)
    assert loaded is not None
    assert loaded.version == 1
    assert loaded.status == "APPROVED"


def test_validate_charter_rules_detects_violations() -> None:
    valid_charter = _build_valid_charter()
    assert validate_charter_rules(valid_charter) == []

    # Strict schema rejects non-Aurelia institution_name or extra fields
    with pytest.raises(ValidationError):
        InstitutionalCharter.model_validate(
            {**valid_charter.model_dump(), "institution_name": "OtherOrg"}
        )
    with pytest.raises(ValidationError):
        InstitutionalCharter.model_validate(
            {**valid_charter.model_dump(), "unexpected_field": 123}
        )

    # Missing seat '5' and 'pool'
    missing_seats_charter = valid_charter.model_copy(
        update={
            "seat_sops": [
                sop for sop in valid_charter.seat_sops if sop.seat_id not in {"5", "pool"}
            ]
        }
    )
    missing_violations = validate_charter_rules(missing_seats_charter)
    assert any("'5'" in v for v in missing_violations)
    assert any("'pool'" in v for v in missing_violations)

    # bi_management_confirmed=False
    unconfirmed_charter = valid_charter.model_copy(update={"bi_management_confirmed": False})
    assert any(
        "bi_management_confirmed" in v for v in validate_charter_rules(unconfirmed_charter)
    )

    # CEO ("1") placed in Daily Scrum via dedicated SeatSOP
    ceo_in_scrum = valid_charter.model_copy(
        update={
            "seat_sops": [
                *valid_charter.seat_sops,
                _sample_sop(
                    "1",
                    role="CEO",
                    daily_schedule_ist="09:15 IST: Attend Daily Scrum with Seats #2-#7.",
                ),
            ]
        }
    )
    assert any("CEO (Seat #1)" in v for v in validate_charter_rules(ceo_in_scrum))

    # CEO ("1") explicitly scheduled into Daily Scrum inside Seat #7 SOP
    seat7_with_ceo = valid_charter.model_copy(
        update={
            "seat_sops": [
                *(sop for sop in valid_charter.seat_sops if sop.seat_id != "7"),
                _sample_sop(
                    "7",
                    role="Ops & Telemetry Clerk",
                    daily_schedule_ist="09:15 IST: Facilitate Daily Scrum with CEO (#1) & #2-#6.",
                ),
            ]
        }
    )
    assert any("CEO (Seat #1)" in v for v in validate_charter_rules(seat7_with_ceo))

    # Seat #1 SOP that explicitly notes exclusion from Daily Scrum is allowed
    ceo_excluded_sop = valid_charter.model_copy(
        update={
            "seat_sops": [
                *valid_charter.seat_sops,
                _sample_sop(
                    "1",
                    role="CEO",
                    daily_schedule_ist=(
                        "21:00 IST: EOD rollup & Pre-Board review (excluded from Daily Scrum)."
                    ),
                ),
            ]
        }
    )
    assert validate_charter_rules(ceo_excluded_sop) == []

    # Expanded valid exclusion phrasings must not trigger false-positive violations
    for valid_schedule in (
        "09:30 IST Daily Scrum (Seats #2-#7); CEO (Seat #1) is excluded from the Daily Scrum.",
        "09:30 IST Daily Scrum without Seat #1; 21:00 IST EOD rollup to CEO (#1).",
        "09:30 IST Daily Scrum, excluding CEO; 21:00 IST EOD rollup to Seat #1.",
        "Seat #1 does not attend or receive Daily Scrum reports; reviews 21:00 IST EOD rollups.",
    ):
        assert _has_negated_scrum_reference(valid_schedule) is True
        charter_with_valid_exclusion = valid_charter.model_copy(
            update={
                "seat_sops": [
                    *(sop for sop in valid_charter.seat_sops if sop.seat_id != "7"),
                    _sample_sop(
                        "7",
                        role="Ops & Telemetry Clerk",
                        daily_schedule_ist=valid_schedule,
                    ),
                ]
            }
        )
        assert validate_charter_rules(charter_with_valid_exclusion) == []

    assert _has_negated_scrum_reference("without Seat #1") is True
    assert _has_negated_scrum_reference("excluding CEO") is True

    # Receiving Daily Scrum reports or attending in contrast clauses must still be rejected
    for invalid_schedule in (
        "10:00 IST: Seat #1 receives Daily Scrum reports from Seat #7.",
        "09:30 IST: Send Daily Scrum report to CEO (Seat #1).",
        (
            "09:30 IST Daily Scrum without Seat #1 attending, "
            "but Seat #1 receives Daily Scrum reports."
        ),
    ):
        charter_with_violation = valid_charter.model_copy(
            update={
                "seat_sops": [
                    *(sop for sop in valid_charter.seat_sops if sop.seat_id != "7"),
                    _sample_sop(
                        "7",
                        role="Ops & Telemetry Clerk",
                        daily_schedule_ist=invalid_schedule,
                    ),
                ]
            }
        )
        assert any("CEO (Seat #1)" in v for v in validate_charter_rules(charter_with_violation))

    # Daily Scrum output routed to Seat #1 in outputs is also rejected
    charter_scrum_output_to_ceo = valid_charter.model_copy(
        update={
            "seat_sops": [
                *(sop for sop in valid_charter.seat_sops if sop.seat_id != "7"),
                SeatSOP(
                    seat_id="7",
                    role="Ops & Telemetry Clerk",
                    daily_schedule_ist="09:30 IST Daily Scrum (Seats #2-#7; excluding CEO).",
                    triggers=["09:30 IST cron"],
                    inputs=["Seat #2-#7 updates"],
                    outputs=["Daily Scrum summary sent to Seat #1 (CEO)"],
                    kpis=["100% rollup delivery"],
                    escalation_rule="Escalate blockers to Seat #6 and Seat #1.",
                ),
            ]
        }
    )
    assert any(
        "CEO (Seat #1)" in v for v in validate_charter_rules(charter_scrum_output_to_ceo)
    )


def test_build_task_001_request_embeds_mandates() -> None:
    req = build_task_001_request()
    parsed = RunStartRequest(**req)
    assert UUID(req["run_id"])
    assert "Task #001" in parsed.task_title

    brief = parsed.task_brief
    for token in (
        "gemini-4-hydrogen",
        "xdityx",
        "claude-sonnet-5-5",
        "gpt-6.2-sol",
        "gemini-3.8-flash",
        "XAUUSD",
        "1:4",
        "1:5",
        "gemini-4-carbon",
        "claude-haiku-5-5",
        "Daily Scrum",
        "$2.50",
        "$4.00",
        "overrides all routine KPI and EOD duties",
        "zero new compute or spend",
    ):
        assert token in brief


def test_task_001_end_to_end_mocked_run_pauses_at_luna_with_valid_charter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_charter = _build_valid_charter()
    ledger = InMemoryLedgerRepository()
    checkpointer = InMemorySaver()
    settings = _offline_settings()

    overrides = {
        "7": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "summary": "Aurelia Day-to-Day Operational Charter & KPIs (Task #001)",
                        "acceptance_criteria": [
                            "Cover seats 2..7 and pool",
                            "Confirm Bi-Management (CEO excluded from Daily Scrum)",
                            "Enforce $2.50 soft / $4.00 hard IST spend caps",
                        ],
                        "payload": valid_charter.model_dump(),
                    }
                ),
                usage_metadata={"input_tokens": 1200, "output_tokens": 800, "total_tokens": 2000},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "qa_status": "PASSED",
                        "qa_notes": "All 7 operational seats and Bi-Management rules verified.",
                    }
                ),
                usage_metadata={"input_tokens": 900, "output_tokens": 250, "total_tokens": 1150},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "ceo_status": "APPROVED",
                        "ceo_notes": "Strategic alignment & IST risk boundaries approved.",
                    }
                ),
                usage_metadata={"input_tokens": 1100, "output_tokens": 300, "total_tokens": 1400},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "briefing": (
                            "Board Briefing for Aditya: Task #001 Operational Charter passed "
                            "QA #6 and CEO #1. Ready for Founder verdict."
                        )
                    }
                ),
                usage_metadata={"input_tokens": 600, "output_tokens": 180, "total_tokens": 780},
            )
        ),
    }
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)

    result = run_task_001(
        ledger=ledger,
        checkpointer=checkpointer,
        router=router,
        settings=settings,
    )

    assert result.status == "AWAITING_FOUNDER_VERDICT"
    assert result.qa_status == "PASSED"
    assert result.ceo_status == "APPROVED"
    assert result.violations == []
    assert result.charter is not None
    assert {s.seat_id for s in result.charter.seat_sops} == set(REQUIRED_CHARTER_SEATS)
    assert result.interrupt_payload is not None
    assert "Board Briefing for Aditya" in result.interrupt_payload["briefing"]

    extracted_from_interrupt = extract_charter_from_payload(result.interrupt_payload)
    assert extracted_from_interrupt is not None
    assert validate_charter_rules(extracted_from_interrupt) == []

    # Pending packet and DRAFT charter saved in ledger
    packet = ledger.get_board_packet(result.run_id)
    assert packet is not None
    assert packet.founder_verdict == "PENDING"

    draft_charter = ledger.get_charter(UUID(result.run_id))
    assert draft_charter is not None
    assert draft_charter.status == "DRAFT"
    assert draft_charter.approved_at is None

    # Resuming via FastAPI /runs/{run_id}/verdict approves the persisted charter
    app = create_app(
        settings=settings,
        ledger=ledger,
        router=router,
        checkpointer=checkpointer,
    )
    with TestClient(app) as client:
        verdict_resp = client.post(
            f"/runs/{result.run_id}/verdict",
            json={"verdict": "ACCEPTED", "feedback": "Charter approved for Day 1 ops."},
        )
        assert verdict_resp.status_code == 200
        assert verdict_resp.json()["status"] == "ACCEPTED"

    approved_charter = ledger.get_charter(UUID(result.run_id))
    assert approved_charter is not None
    assert approved_charter.status == "APPROVED"
    assert approved_charter.approved_at is not None

    # CLI runner smoke check with injected offline components
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_task_001 as run_task_001_cli

    run_id_file = tmp_path / "pending_run_id.txt"
    cli_result = run_task_001_cli.execute_task_001(
        settings=settings,
        ledger=ledger,
        checkpointer=checkpointer,
        router=router,
        run_id_file=run_id_file,
    )
    assert cli_result.status == "AWAITING_FOUNDER_VERDICT"
    assert run_id_file.read_text(encoding="utf-8") == cli_result.run_id


def test_run_task_001_cli_main_prints_gates_and_briefing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_task_001 as run_task_001_cli

    valid_charter = _build_valid_charter()

    class _CloseableLedger(InMemoryLedgerRepository):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _TestPostgresSaver(InMemorySaver):
        def __init__(self) -> None:
            super().__init__()
            self.setup_called = False

        def setup(self) -> None:
            self.setup_called = True

    ledger = _CloseableLedger()
    checkpointer = _TestPostgresSaver()
    settings = _offline_settings()
    overrides = {
        "7": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps(
                    {
                        "summary": "Task 001 CLI charter",
                        "acceptance_criteria": ["Cover all seats"],
                        "payload": valid_charter.model_dump(),
                    }
                ),
                usage_metadata={"input_tokens": 500, "output_tokens": 300, "total_tokens": 800},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps({"qa_status": "PASSED", "qa_notes": "QA passed"}),
                usage_metadata={"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps({"ceo_status": "APPROVED", "ceo_notes": "CEO approved"}),
                usage_metadata={"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps({"briefing": "Luna Board Briefing: Task #001 ready."}),
                usage_metadata={"input_tokens": 200, "output_tokens": 80, "total_tokens": 280},
            )
        ),
    }

    mock_pool = MagicMock()
    monkeypatch.setattr(run_task_001_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(
        run_task_001_cli.PostgresLedgerRepository,
        "from_dsn",
        lambda _dsn: ledger,
    )
    monkeypatch.setattr(run_task_001_cli, "ConnectionPool", lambda **_kwargs: mock_pool)
    monkeypatch.setattr(run_task_001_cli, "PostgresSaver", lambda _pool: checkpointer)
    monkeypatch.setattr(
        run_task_001_cli,
        "SeatModelRouter",
        lambda ledger, settings: SeatModelRouter(
            ledger=ledger, settings=settings, seat_overrides=overrides
        ),
    )

    explicit_run_id = str(uuid4())
    run_id_file = tmp_path / "task001_id.txt"
    exit_code = run_task_001_cli.main(
        ["--run-id", explicit_run_id, "--run-id-file", str(run_id_file)]
    )

    assert exit_code == 0
    captured = capsys.readouterr().out
    assert f"Run ID: {explicit_run_id}" in captured
    assert "QA Gate: PASSED" in captured
    assert "CEO Gate: APPROVED" in captured
    assert "Charter Valid: True" in captured
    assert "Luna Board Briefing: Task #001 ready." in captured
    assert run_id_file.read_text(encoding="utf-8") == explicit_run_id
    assert checkpointer.setup_called is True
    assert ledger.closed is True
    mock_pool.close.assert_called_once()


def test_fastapi_production_lifespan_initializes_and_closes_postgres_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_pg_ledger = MagicMock()
    mock_pg_ledger.is_system_frozen.return_value = False
    mock_pool = MagicMock()
    mock_saver = MagicMock()
    mock_graph = MagicMock()

    monkeypatch.setattr(
        "aurelia.api.PostgresLedgerRepository.from_dsn",
        lambda _dsn: mock_pg_ledger,
    )
    monkeypatch.setattr("aurelia.api.ConnectionPool", lambda **_kwargs: mock_pool)
    monkeypatch.setattr("aurelia.api.PostgresSaver", lambda _pool: mock_saver)
    monkeypatch.setattr("aurelia.api.compile_founding_core", lambda **_kwargs: mock_graph)

    app = create_app(settings=_offline_settings(langgraph_strict_msgpack=True))
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "system_frozen": False}
        assert app.state.ledger is mock_pg_ledger
        assert app.state.checkpointer is mock_saver
        assert app.state.graph is mock_graph
        mock_saver.setup.assert_called_once()

    mock_pool.close.assert_called_once()
    mock_pg_ledger.close.assert_called_once()


def test_task_001_ceo_fenced_json_parses_into_draft_payload_and_reaches_luna() -> None:
    valid_charter = _build_valid_charter()
    ledger = InMemoryLedgerRepository()
    checkpointer = InMemorySaver()
    settings = _offline_settings()

    fenced_charter_reply = f"```json\n{valid_charter.model_dump_json(indent=2)}\n```"
    overrides = {
        "7": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "summary": "Ops brief for Task #001",
                        "acceptance_criteria": ["Cover seats 2..7 and pool"],
                        "payload": {"target_schema": "InstitutionalCharter"},
                    }
                ),
                usage_metadata={"input_tokens": 400, "output_tokens": 120, "total_tokens": 520},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps({"qa_status": "PASSED", "qa_notes": "Blind QA passed."}),
                usage_metadata={"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=fenced_charter_reply,
                usage_metadata={"input_tokens": 800, "output_tokens": 450, "total_tokens": 1250},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {"briefing": "Board Briefing for Aditya: Task #001 Charter ready."}
                ),
                usage_metadata={"input_tokens": 350, "output_tokens": 100, "total_tokens": 450},
            )
        ),
    }
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)

    result = run_task_001(
        ledger=ledger,
        checkpointer=checkpointer,
        router=router,
        settings=settings,
    )

    assert len(overrides["1"].calls) == 1
    ceo_system_prompt = str(overrides["1"].calls[0][0].content)
    expected_schema = json.dumps(InstitutionalCharter.model_json_schema(), indent=2)
    assert ceo_system_prompt == CEO_TASK_001_SYSTEM_PROMPT
    assert expected_schema == INSTITUTIONAL_CHARTER_JSON_SCHEMA
    assert expected_schema in ceo_system_prompt
    assert (
        "Return ONLY raw JSON matching the exact InstitutionalCharter schema"
        in ceo_system_prompt
    )
    assert "no markdown fences" in ceo_system_prompt.lower()
    assert "no wrapper keys" in ceo_system_prompt.lower()
    assert "no commentary" in ceo_system_prompt.lower()
    assert "09:30 ist" in ceo_system_prompt.lower()
    assert "seat #2" in ceo_system_prompt.lower()
    assert "seat #7" in ceo_system_prompt.lower()
    assert "seat #1" in ceo_system_prompt.lower()
    assert "soft-cap alert" in ceo_system_prompt.lower()
    assert "hard-cap halt alert" in ceo_system_prompt.lower()
    assert "overrides all routine kpi and eod duties" in ceo_system_prompt.lower()
    assert "zero new compute or spend" in ceo_system_prompt.lower()
    assert "zero truncated clauses" in ceo_system_prompt.lower()

    # Blind QA (#6) must receive the drafted InstitutionalCharter before running its audit
    assert [e.seat_id for e in ledger.spend_entries] == ["7", "1", "6", "+1"]
    qa_prompt_text = "\n".join(str(m.content) for m in overrides["6"].calls[0])
    assert "seat_sops" in qa_prompt_text
    assert "bi_management_confirmed" in qa_prompt_text
    assert "first_week_milestones" in qa_prompt_text
    assert '"seat_id": "7"' in qa_prompt_text or '\\"seat_id\\": \\"7\\"' in qa_prompt_text

    assert result.status == "AWAITING_FOUNDER_VERDICT"
    assert result.qa_status == "PASSED"
    assert result.ceo_status == "APPROVED"
    assert result.violations == []
    assert result.charter == valid_charter
    assert result.interrupt_payload is not None
    assert "Board Briefing for Aditya" in result.interrupt_payload["briefing"]
    assert result.interrupt_payload["draft_payload"] == valid_charter.model_dump()
    assert (
        InstitutionalCharter.model_validate(result.interrupt_payload["draft_payload"])
        == valid_charter
    )

    packet = ledger.get_board_packet(result.run_id)
    assert packet is not None
    assert packet.payload["draft_payload"] == valid_charter.model_dump()
    assert packet.payload["charter_violations"] == []

    draft_charter = ledger.get_charter(UUID(result.run_id))
    assert draft_charter is not None
    assert draft_charter.status == "DRAFT"
    assert InstitutionalCharter.model_validate(draft_charter.charter_json) == valid_charter

    # Single top-level wrapper key + surrounding prose + markdown fences unwrap cleanly
    wrapped_fenced = (
        "Here is the finalized charter:\n\n"
        f"```json\n{json.dumps({'operational_charter': valid_charter.model_dump()})}\n```\n\n"
        "Submitted for Board review."
    )
    parsed_wrapped_charter, parse_err = parse_ceo_charter_response(
        AIMessage(content=wrapped_fenced)
    )
    assert parse_err is None
    assert parsed_wrapped_charter == valid_charter


def test_task_001_ceo_schema_correction_retry_recovers_and_surfaces_violations() -> None:
    valid_charter = _build_valid_charter()
    ledger = InMemoryLedgerRepository()
    checkpointer = InMemorySaver()
    settings = _offline_settings()

    # Case 1: JSONDecodeError on initial Seat #1 response triggers exact error retry & recovers
    overrides = {
        "7": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "summary": "Ops brief without charter",
                        "acceptance_criteria": ["Produce valid InstitutionalCharter"],
                        "payload": {"target_schema": "InstitutionalCharter"},
                    }
                ),
                usage_metadata={"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps({"qa_status": "PASSED", "qa_notes": "QA passed."}),
                usage_metadata={"input_tokens": 250, "output_tokens": 80, "total_tokens": 330},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _msgs, idx: AIMessage(
                content=(
                    '{"institution_name": "Aurelia", invalid json'
                    if idx == 0
                    else json.dumps(valid_charter.model_dump())
                ),
                usage_metadata={"input_tokens": 600, "output_tokens": 350, "total_tokens": 950},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps({"briefing": "Board Briefing for Aditya: Retry succeeded."}),
                usage_metadata={"input_tokens": 300, "output_tokens": 90, "total_tokens": 390},
            )
        ),
    }
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)

    result = run_task_001(
        ledger=ledger,
        checkpointer=checkpointer,
        router=router,
        settings=settings,
    )

    assert len(overrides["1"].calls) == 2
    retry_prompt = str(overrides["1"].calls[1][-1].content)
    assert "JSONDecodeError:" in retry_prompt
    assert result.status == "AWAITING_FOUNDER_VERDICT"
    assert result.ceo_status == "APPROVED"
    assert result.violations == []
    assert result.charter == valid_charter
    assert result.interrupt_payload is not None
    assert result.interrupt_payload["draft_payload"] == valid_charter.model_dump()

    # Case 2: ValidationError on initial Seat #1 response passes exact Pydantic error into retry
    validation_seat1 = ScriptedSeatRunnable(
        lambda _msgs, idx: AIMessage(
            content=(
                json.dumps(
                    {
                        **valid_charter.model_dump(),
                        "unexpected_extra": "forbidden",
                    }
                )
                if idx == 0
                else json.dumps({"charter_envelope": valid_charter.model_dump()})
            ),
            usage_metadata={"input_tokens": 300, "output_tokens": 150, "total_tokens": 450},
        )
    )
    validation_router = SeatModelRouter(
        ledger=InMemoryLedgerRepository(),
        settings=settings,
        seat_overrides={"1": validation_seat1},
    )
    recovered_gate = ceo_gate_node(
        {
            "run_id": str(uuid4()),
            "task_title": "Task #001: Operational Charter",
            "task_brief": "Produce charter JSON.",
            "origin_seat": "1",
            "qa_status": "PASSED",
            "qa_notes": "ok",
            "draft_payload": {"target_schema": "InstitutionalCharter"},
        },
        validation_router,
    )
    assert len(validation_seat1.calls) == 2
    assert "ValidationError:" in str(validation_seat1.calls[1][-1].content)
    assert "unexpected_extra" in str(validation_seat1.calls[1][-1].content)
    assert recovered_gate["ceo_status"] == "APPROVED"
    assert recovered_gate["draft_payload"] == valid_charter.model_dump()

    # Case 3: Exhausted single retry surfaces exact validation failure reason in charter_violations
    failing_overrides = {
        "7": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "summary": "Ops brief without charter",
                        "acceptance_criteria": ["Produce valid InstitutionalCharter"],
                        "payload": {"target_schema": "InstitutionalCharter"},
                    }
                ),
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps({"qa_status": "PASSED", "qa_notes": "QA passed."}),
                usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        **valid_charter.model_dump(),
                        "unexpected_extra": "forbidden",
                    }
                ),
                usage_metadata={"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(content=json.dumps({"briefing": "unused"}))
        ),
    }
    failing_ledger = InMemoryLedgerRepository()
    failing_router = SeatModelRouter(
        ledger=failing_ledger,
        settings=settings,
        seat_overrides=failing_overrides,
    )
    failing_result = run_task_001(
        ledger=failing_ledger,
        checkpointer=InMemorySaver(),
        router=failing_router,
        settings=settings,
    )
    assert failing_result.status == "FAILED_INTERNAL_GATE"
    assert failing_result.charter is None
    assert any("unexpected_extra" in v for v in failing_result.violations)
    assert any("ValidationError:" in v for v in failing_result.violations)


def test_ceo_node_direct_drafting_retry_and_qa_bounce_revision() -> None:
    valid_charter = _build_valid_charter()
    settings = _offline_settings()

    # Direct ceo_node skips non-charter tasks and injects schema + retries on charter tasks
    non_charter_seat1 = ScriptedSeatRunnable(
        lambda _msgs, _idx: AIMessage(content="should not be invoked")
    )
    non_charter_router = SeatModelRouter(
        ledger=InMemoryLedgerRepository(),
        settings=settings,
        seat_overrides={"1": non_charter_seat1},
    )
    assert (
        ceo_node(
            {
                "run_id": str(uuid4()),
                "task_title": "Regular Task",
                "task_brief": "Routine CI deployment check.",
                "origin_seat": "3",
            },
            non_charter_router,
        )
        == {}
    )
    assert len(non_charter_seat1.calls) == 0

    direct_seat1 = ScriptedSeatRunnable(
        lambda _msgs, idx: AIMessage(
            content=(
                '{"institution_name": "Aurelia"'
                if idx == 0
                else valid_charter.model_dump_json()
            ),
            usage_metadata={"input_tokens": 300, "output_tokens": 200, "total_tokens": 500},
        )
    )
    direct_router = SeatModelRouter(
        ledger=InMemoryLedgerRepository(),
        settings=settings,
        seat_overrides={"1": direct_seat1},
    )
    drafted = ceo_node(
        {
            "run_id": str(uuid4()),
            "task_title": "Task #001: Operational Charter",
            "task_brief": "Draft InstitutionalCharter.",
            "origin_seat": "1",
            "draft_payload": {"target_schema": "InstitutionalCharter"},
        },
        direct_router,
    )
    assert len(direct_seat1.calls) == 2
    assert drafted["ceo_status"] == "DRAFTED"
    assert drafted["draft_payload"] == valid_charter.model_dump()
    assert drafted["charter_error"] is None
    assert drafted["charter_violations"] == []

    # QA rejection on revision 0 bounces through ops_clerk back to ceo_node with qa_notes
    ledger = InMemoryLedgerRepository()
    revised_charter = valid_charter.model_copy(
        update={
            "first_week_milestones": [
                *valid_charter.first_week_milestones,
                "Verify Seat #7 soft/hard spend-cap alerts to Seat #1 and Seat +1.",
            ]
        }
    )
    overrides = {
        "7": ScriptedSeatRunnable(
            lambda _msgs, idx: AIMessage(
                content=json.dumps(
                    {
                        "summary": f"Ops brief rev {idx}",
                        "acceptance_criteria": ["Complete InstitutionalCharter"],
                        "payload": {"target_schema": "InstitutionalCharter"},
                    }
                ),
                usage_metadata={"input_tokens": 150, "output_tokens": 60, "total_tokens": 210},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _msgs, idx: AIMessage(
                content=(
                    valid_charter.model_dump_json()
                    if idx == 0
                    else revised_charter.model_dump_json()
                ),
                usage_metadata={"input_tokens": 500, "output_tokens": 300, "total_tokens": 800},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _msgs, idx: AIMessage(
                content=json.dumps(
                    {
                        "qa_status": "REJECTED" if idx == 0 else "PASSED",
                        "qa_notes": (
                            "Add explicit spend-cap alert milestone."
                            if idx == 0
                            else "All rules verified."
                        ),
                    }
                ),
                usage_metadata={"input_tokens": 250, "output_tokens": 80, "total_tokens": 330},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps({"briefing": "Board Briefing: Revised Charter ready."}),
                usage_metadata={"input_tokens": 200, "output_tokens": 70, "total_tokens": 270},
            )
        ),
    }
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)
    result = run_task_001(
        ledger=ledger,
        checkpointer=InMemorySaver(),
        router=router,
        settings=settings,
    )
    assert len(overrides["1"].calls) == 2
    assert "Add explicit spend-cap alert milestone." in str(overrides["1"].calls[1][-1].content)
    assert result.status == "AWAITING_FOUNDER_VERDICT"
    assert result.charter == revised_charter
    assert result.violations == []
