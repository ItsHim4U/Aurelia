"""Offline integration tests for Aurelia Founding Core, spend middleware, and FastAPI."""

import json
import threading
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, date, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import anthropic
import httpx
import openai
import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from aurelia.api import create_app
from aurelia.blind_qa import NEUTRAL_QA_PROMPT
from aurelia.charter import InstitutionalCharter, SeatSOP, build_task_001_request
from aurelia.config import GOAT_M1_ROSTER, LOCKED_ROSTER, Settings
from aurelia.graph import AureliaState, compile_founding_core
from aurelia.ledger import (
    IST_TZ,
    BoardPacketRecord,
    InMemoryLedgerRepository,
    PostgresLedgerRepository,
    ScrumRollupRecord,
    SpendEntry,
    calculate_call_cost,
    compute_founder_escape_rate,
    should_auto_freeze,
)
from aurelia.models import (
    BatchOnlySeatError,
    SeatModelRouter,
    SpendGateBlockedError,
    build_seat_fallback_model,
    build_seat_model,
    invoke_with_seat_fallback,
)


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


def _make_happy_overrides() -> dict[str, ScriptedSeatRunnable]:
    return {
        "7": ScriptedSeatRunnable(
            lambda _msgs, idx: AIMessage(
                content=json.dumps(
                    {
                        "summary": f"Execution brief revision {idx}",
                        "acceptance_criteria": ["Deterministic", "Audited"],
                        "payload": {"step": "ready", "revision": idx},
                    }
                ),
                usage_metadata={
                    "input_tokens": 1000,
                    "output_tokens": 500,
                    "total_tokens": 1500,
                    "input_token_details": {"cache_read": 200},
                },
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {"qa_status": "PASSED", "qa_notes": "All acceptance criteria verified."}
                ),
                usage_metadata={"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {"ceo_status": "APPROVED", "ceo_notes": "Aligned with strategy."}
                ),
                usage_metadata={"input_tokens": 1500, "output_tokens": 400, "total_tokens": 1900},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {"briefing": "Board Briefing for Aditya: Ready for final Founder verdict."}
                ),
                usage_metadata={"input_tokens": 800, "output_tokens": 200, "total_tokens": 1000},
            )
        ),
    }


def test_seat_model_router_provider_mapping_and_spend_logging() -> None:
    ledger = InMemoryLedgerRepository()
    settings = _offline_settings()
    router = SeatModelRouter(ledger=ledger, settings=settings)

    assert isinstance(router.get_model("+1"), ChatOpenAI)
    assert isinstance(router.get_model("1"), ChatOpenAI)
    assert isinstance(router.get_model("2"), ChatOpenAI)
    assert isinstance(router.get_model("3"), ChatOpenAI)
    assert isinstance(router.get_model("4"), ChatOpenAI)
    assert isinstance(router.get_model("6"), ChatOpenAI)
    assert isinstance(router.get_model("8"), ChatOpenAI)
    assert isinstance(router.get_model("pool_fast"), ChatOpenAI)
    assert isinstance(router.get_model("7"), ChatAnthropic)
    assert isinstance(router.get_model("5"), ChatGoogleGenerativeAI)
    assert isinstance(router.get_model("pool_deep"), ChatGoogleGenerativeAI)
    assert set(LOCKED_ROSTER.keys()) == {
        "+1",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "pool_fast",
        "pool_deep",
    }

    fake_ops = _make_happy_overrides()["7"]
    router.register_override("7", fake_ops)
    run_id = uuid4()
    response = router.invoke_seat("7", [HumanMessage(content="Structure task")], run_id=run_id)

    assert "Execution brief" in response.content
    assert len(ledger.spend_entries) == 1
    entry = ledger.spend_entries[0]
    assert entry.seat_id == "7"
    assert entry.run_id == str(run_id)
    assert entry.input_tokens == 1000
    assert entry.output_tokens == 500
    assert entry.cached_tokens == 200
    assert entry.cost_usd == pytest.approx(
        calculate_call_cost("7", input_tokens=1000, output_tokens=500, cached_tokens=200)
    )

    # Seat #5 is strictly batch_only=True
    fake_backtest = ScriptedSeatRunnable(
        lambda _msgs, _idx: AIMessage(
            content="batch complete",
            usage_metadata={"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
        )
    )
    router.register_override("5", fake_backtest)
    with pytest.raises(BatchOnlySeatError):
        router.invoke_seat("5", [HumanMessage(content="Run backtest")], run_id=run_id)
    assert len(fake_backtest.calls) == 0

    batch_resp = router.invoke_seat(
        "5", [HumanMessage(content="Run backtest")], run_id=run_id, is_batch=True
    )
    assert batch_resp.content == "batch complete"
    assert len(fake_backtest.calls) == 1
    assert ledger.spend_entries[-1].is_batch is True


def test_spend_gate_blocks_hard_cap_and_pool_throttle() -> None:
    # Pre-seed $4.05 in InMemoryLedgerRepository -> invoke_seat raises SpendGateBlockedError
    ledger = InMemoryLedgerRepository()
    ledger.record_spend(
        SpendEntry(
            seat_id="1",
            role_name="CEO",
            model_name="gemini-4-carbon",
            run_id="seed-hard-cap",
            input_tokens=1_000_000,
            output_tokens=205_000,
            cached_tokens=0,
            cost_usd=4.05,
            created_at=datetime.now(IST_TZ).astimezone(UTC),
        )
    )
    fake_ceo = ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="should not execute"))
    router = SeatModelRouter(
        ledger=ledger,
        settings=_offline_settings(),
        seat_overrides={"1": fake_ceo},
    )

    with pytest.raises(SpendGateBlockedError) as exc_info:
        router.invoke_seat("1", [HumanMessage(content="Approve?")], run_id=uuid4())

    assert exc_info.value.decision == "BLOCK"
    assert exc_info.value.daily_spend_usd == pytest.approx(4.05)
    assert len(fake_ceo.calls) == 0

    # Soft-cap ($2.60 >= $2.50): pool_* blocked before invocation, essential seat allowed
    soft_ledger = InMemoryLedgerRepository()
    soft_ledger.record_spend(
        SpendEntry(
            seat_id="4",
            role_name="XAU Desk Lead",
            model_name="gpt-6.2-sol",
            run_id="seed-soft-cap",
            input_tokens=1_000_000,
            output_tokens=60_000,
            cached_tokens=0,
            cost_usd=2.60,
            created_at=datetime.now(IST_TZ).astimezone(UTC),
        )
    )
    fake_pool = ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="pool blocked"))
    fake_ops = ScriptedSeatRunnable(
        lambda _m, _i: AIMessage(
            content="ops allowed",
            usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        )
    )
    soft_router = SeatModelRouter(
        ledger=soft_ledger,
        settings=_offline_settings(),
        seat_overrides={"pool_fast": fake_pool, "7": fake_ops},
    )

    with pytest.raises(SpendGateBlockedError):
        soft_router.invoke_seat("pool_fast", [HumanMessage(content="Pool work")], run_id=uuid4())
    assert len(fake_pool.calls) == 0

    ops_resp = soft_router.invoke_seat("7", [HumanMessage(content="Ops work")], run_id=uuid4())
    assert ops_resp.content == "ops allowed"
    assert len(fake_ops.calls) == 1


def test_founding_core_happy_path_interrupt_and_accept() -> None:
    ledger = InMemoryLedgerRepository()
    overrides = _make_happy_overrides()
    router = SeatModelRouter(ledger=ledger, settings=_offline_settings(), seat_overrides=overrides)
    graph = compile_founding_core(checkpointer=InMemorySaver(), router=router)

    run_id = str(uuid4())
    config = {"configurable": {"thread_id": run_id}}
    initial_state: AureliaState = {
        "run_id": run_id,
        "task_title": "Ship Phase 2 Runtime",
        "task_brief": "Verify Ops -> QA -> CEO -> Luna interrupt & resume",
        "origin_seat": "3",
    }

    paused = graph.invoke(initial_state, config=config)
    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    assert "Board Briefing for Aditya" in interrupt_payload["briefing"]

    snapshot = graph.get_state(config)
    assert snapshot.next == ("luna_board",)
    assert snapshot.values["qa_status"] == "PASSED"
    assert snapshot.values["ceo_status"] == "APPROVED"
    assert snapshot.values["revision_count"] == 0
    assert len(overrides["7"].calls) == 1
    assert len(overrides["6"].calls) == 1
    assert len(overrides["1"].calls) == 1
    assert len(overrides["+1"].calls) == 1

    # Verify QA blind audit did not leak origin_seat or executive metadata
    qa_prompt_text = "\n".join(str(m.content) for m in overrides["6"].calls[0])
    assert "Origin Seat" not in qa_prompt_text
    assert "ceo_notes" not in qa_prompt_text

    resumed = graph.invoke(
        Command(resume={"verdict": "ACCEPTED", "feedback": "Approved for production."}),
        config=config,
    )
    assert resumed["founder_verdict"] == "ACCEPTED"
    assert resumed["founder_feedback"] == "Approved for production."
    assert resumed["status"] == "ACCEPTED"
    assert graph.get_state(config).next == ()
    # Luna must not be re-billed on interrupt resume replay
    assert len(overrides["+1"].calls) == 1
    assert [e.seat_id for e in ledger.spend_entries] == ["7", "6", "1", "+1"]


def test_founding_core_qa_bounce_and_max_revisions_cap() -> None:
    ledger = InMemoryLedgerRepository()
    overrides = _make_happy_overrides()
    overrides["6"] = ScriptedSeatRunnable(
        lambda _msgs, idx: AIMessage(
            content=json.dumps({"qa_status": "REJECTED", "qa_notes": f"Defect #{idx + 1}"}),
            usage_metadata={"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
        )
    )
    router = SeatModelRouter(ledger=ledger, settings=_offline_settings(), seat_overrides=overrides)
    graph = compile_founding_core(checkpointer=InMemorySaver(), router=router)

    run_id = str(uuid4())
    result = graph.invoke(
        {
            "run_id": run_id,
            "task_title": "Flawed Spec",
            "task_brief": "Triggers 3 consecutive QA rejections",
            "origin_seat": "4",
            "max_revisions": 2,
        },
        config={"configurable": {"thread_id": run_id}},
    )

    assert "__interrupt__" not in result
    assert result["status"] == "FAILED_INTERNAL_GATE"
    assert result["qa_status"] == "REJECTED"
    assert result["revision_count"] == 2
    assert result["founder_verdict"] is None
    assert len(overrides["7"].calls) == 3
    assert len(overrides["6"].calls) == 3
    assert len(overrides["1"].calls) == 0
    assert len(overrides["+1"].calls) == 0


def test_founding_core_ceo_bounce_recovery_and_cap() -> None:
    # CEO bounces once -> Ops Clerk revises -> QA passes -> CEO approves -> Luna pauses
    ledger = InMemoryLedgerRepository()
    overrides = _make_happy_overrides()
    overrides["1"] = ScriptedSeatRunnable(
        lambda _msgs, idx: AIMessage(
            content=json.dumps(
                {
                    "ceo_status": "BOUNCED" if idx == 0 else "APPROVED",
                    "ceo_notes": "Tighten risk bounds." if idx == 0 else "Risk bounds approved.",
                }
            ),
            usage_metadata={"input_tokens": 600, "output_tokens": 150, "total_tokens": 750},
        )
    )
    router = SeatModelRouter(ledger=ledger, settings=_offline_settings(), seat_overrides=overrides)
    graph = compile_founding_core(checkpointer=InMemorySaver(), router=router)

    run_id = str(uuid4())
    config = {"configurable": {"thread_id": run_id}}
    paused = graph.invoke(
        {
            "run_id": run_id,
            "task_title": "CEO Bounce Recovery",
            "task_brief": "Verify bounce loop from CEO back to Ops Clerk",
            "origin_seat": "4",
        },
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["revision_count"] == 1
    assert len(overrides["7"].calls) == 2
    assert len(overrides["6"].calls) == 2
    assert len(overrides["1"].calls) == 2
    assert len(overrides["+1"].calls) == 1

    resumed = graph.invoke(Command(resume="ACCEPTED"), config=config)
    assert resumed["founder_verdict"] == "ACCEPTED"


def test_postgres_saver_enforces_strict_msgpack(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_conn = MagicMock()
    saver = PostgresSaver(conn=fake_conn, serde=JsonPlusSerializer(allowed_msgpack_modules=True))
    router = SeatModelRouter(
        ledger=InMemoryLedgerRepository(),
        settings=_offline_settings(langgraph_strict_msgpack=True),
    )

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "false")
    with pytest.raises(RuntimeError, match="LANGGRAPH_STRICT_MSGPACK=true"):
        compile_founding_core(checkpointer=saver, router=router)

    monkeypatch.delenv("LANGGRAPH_STRICT_MSGPACK", raising=False)
    with pytest.raises(RuntimeError, match="LANGGRAPH_STRICT_MSGPACK=true"):
        compile_founding_core(checkpointer=saver, router=router)

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    compiled = compile_founding_core(checkpointer=saver, router=router)
    assert compiled is not None
    assert saver.serde._allowed_msgpack_modules is None


def test_empirical_error_ceiling_triggers_auto_freeze() -> None:
    ledger = InMemoryLedgerRepository()
    for idx in range(10):
        verdict = "REJECTED" if idx < 2 else "ACCEPTED"
        ledger.upsert_board_packet(
            BoardPacketRecord(
                run_id=f"board-{idx}",
                origin_seat="4",
                title=f"Proposal {idx}",
                payload={"idx": idx},
                qa_status="PASSED",
                ceo_status="APPROVED",
                founder_verdict=verdict,
            )
        )

    total_reviewed, rejected = ledger.get_founder_escape_stats()
    assert (total_reviewed, rejected) == (10, 2)

    escape_rate = compute_founder_escape_rate(total_reviewed, rejected)
    assert escape_rate == pytest.approx(20.0)
    assert should_auto_freeze(escape_rate, ceiling_pct=5.0, sample_size=total_reviewed) is True
    assert should_auto_freeze(escape_rate, ceiling_pct=5.0, sample_size=9) is False


def test_fastapi_control_plane_endpoints_and_auto_freeze() -> None:
    ledger = InMemoryLedgerRepository()
    settings = _offline_settings()
    overrides = _make_happy_overrides()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)
    app = create_app(
        settings=settings,
        ledger=ledger,
        router=router,
        checkpointer=InMemorySaver(),
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "system_frozen": False}

        # Pre-seed 9 reviewed packets (8 ACCEPTED, 1 REJECTED) so sample #10 reaches min_samples=10
        for idx in range(9):
            ledger.upsert_board_packet(
                BoardPacketRecord(
                    run_id=f"seed-pkt-{idx}",
                    origin_seat="3",
                    title=f"Seed Packet {idx}",
                    payload={"seed": idx},
                    qa_status="PASSED",
                    ceo_status="APPROVED",
                    founder_verdict="REJECTED" if idx == 0 else "ACCEPTED",
                )
            )

        start_resp = client.post(
            "/runs/start",
            json={
                "run_id": "run-10",
                "task_title": "Deploy Risk Guard",
                "task_brief": "Execute Founding Core and pause for Founder verdict",
                "origin_seat": "4",
            },
        )
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert start_data["run_id"] == "run-10"
        assert start_data["thread_id"] == "run-10"
        assert start_data["status"] == "AWAITING_FOUNDER_VERDICT"
        assert "Board Briefing for Aditya" in start_data["luna_briefing"]
        assert ledger.get_board_packet("run-10") is not None
        assert ledger.get_board_packet("run-10").founder_verdict == "PENDING"

        status_before = client.get("/ledger/status")
        assert status_before.status_code == 200
        status_json = status_before.json()
        assert status_json["daily_spend_usd"] > 0
        assert status_json["soft_cap_usd"] == pytest.approx(2.50)
        assert status_json["hard_cap_usd"] == pytest.approx(4.00)
        assert status_json["gate_status"] == "ALLOW"

        # 10th packet REJECTED -> 2 / 10 = 20% > 5% ceiling -> auto-freezes system
        verdict_resp = client.post(
            "/runs/run-10/verdict",
            json={"verdict": "REJECTED", "feedback": "Missing drawdown cap."},
        )
        assert verdict_resp.status_code == 200
        verdict_data = verdict_resp.json()
        assert verdict_data["verdict"] == "REJECTED"
        assert verdict_data["status"] == "REJECTED"
        assert verdict_data["founder_escape_rate"] == pytest.approx(20.0)
        assert verdict_data["auto_frozen"] is True
        assert verdict_data["system_frozen"] is True

        stored = ledger.get_board_packet("run-10")
        assert stored is not None
        assert stored.founder_verdict == "REJECTED"
        assert stored.founder_feedback == "Missing drawdown cap."

        frozen_health = client.get("/health").json()
        assert frozen_health == {"status": "ok", "system_frozen": True}

        frozen_ledger = client.get("/ledger/status").json()
        assert frozen_ledger["gate_status"] == "BLOCK"
        assert frozen_ledger["founder_escape_rate"] == pytest.approx(20.0)

        blocked_start = client.post(
            "/runs/start",
            json={
                "run_id": "run-11",
                "task_title": "Should Block",
                "task_brief": "System is frozen",
                "origin_seat": "7",
            },
        )
        assert blocked_start.status_code == 503

        missing_verdict = client.post(
            "/runs/does-not-exist/verdict",
            json={"verdict": "ACCEPTED"},
        )
        assert missing_verdict.status_code == 404


def _http_status_error(
    status_code: int, message: str = "upstream failure"
) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.commandcode.ai/provider/v1/chat/completions")
    response = httpx.Response(status_code=status_code, request=request, text=message)
    return httpx.HTTPStatusError(message, request=request, response=response)


def test_goat_m1_dual_protocol_routing_and_zdr_header() -> None:
    ledger = InMemoryLedgerRepository()
    goat_settings = _offline_settings(
        roster_profile="goat_m1",
        goat_api_key="offline-goat-key",
        goat_enforce_zdr=False,
    )
    router = SeatModelRouter(ledger=ledger, settings=goat_settings)
    assert router.roster is GOAT_M1_ROSTER

    # Anthropic protocol seat (#7) points at /provider (Anthropic SDK appends /v1/messages)
    seat7 = router.get_model("7")
    assert isinstance(seat7, ChatAnthropic)
    assert seat7.model == "claude-haiku-5.5"
    assert seat7.anthropic_api_url == "https://api.commandcode.ai/provider"
    assert seat7.anthropic_api_key.get_secret_value() == "offline-goat-key"
    assert seat7.default_headers is None

    # OpenAI protocol seats (+1, 1, 2, 3, 4, 5, 6, 8, pool_fast, pool_deep) point at /provider/v1
    for seat_key, expected_model in (
        ("+1", "gpt-6-luna"),
        ("1", "qwen4-max"),
        ("2", "deepseek/deepseek-v4-pro"),
        ("3", "gpt-5.6-sol"),
        ("4", "deepseek-v4-pro"),
        ("5", "gemini-3.8-flash"),
        ("6", "glm-5.3"),
        ("8", "moonshotai/Kimi-K2.7-Code"),
        ("pool_fast", "deepseek-v4.1-flash"),
        ("pool_deep", "gemini-3.8-flash"),
    ):
        model = router.get_model(seat_key)
        assert isinstance(model, ChatOpenAI)
        assert model.model_name == expected_model
        assert model.openai_api_base == "https://api.commandcode.ai/provider/v1"
        assert model.openai_api_key.get_secret_value() == "offline-goat-key"
        assert model.default_headers is None

    # Seat #3 crosses protocols on fallback: OpenAI primary -> Anthropic escalation
    seat3_fallback = build_seat_fallback_model("3", goat_settings)
    assert isinstance(seat3_fallback, ChatAnthropic)
    assert seat3_fallback.model == "claude-sonnet-5.5"
    assert seat3_fallback.anthropic_api_url == "https://api.commandcode.ai/provider"

    # Optional ZDR header toggled cleanly via goat_enforce_zdr=True
    zdr_settings = _offline_settings(
        roster_profile="goat_m1",
        goat_api_key="offline-goat-key",
        goat_enforce_zdr=True,
    )
    zdr_router = SeatModelRouter(ledger=ledger, settings=zdr_settings)
    assert zdr_router.get_model("3").default_headers == {"x-cmd-zdr": "1"}
    assert zdr_router.get_model("1").default_headers == {"x-cmd-zdr": "1"}


def test_seat_fallback_on_quota_errors_logs_exact_rate_and_respects_spend_gate() -> None:
    ledger = InMemoryLedgerRepository()
    goat_settings = _offline_settings(roster_profile="goat_m1", goat_api_key="offline-goat-key")

    def _raise_429(_msgs: list[Any], _idx: int) -> AIMessage:
        raise _http_status_error(429, "quota exhausted")

    def _raise_403(_msgs: list[Any], _idx: int) -> AIMessage:
        raise _http_status_error(403, "bucket exhausted")

    def _raise_422(_msgs: list[Any], _idx: int) -> AIMessage:
        raise _http_status_error(422, "cmd_zdr_no_providers")

    fallback_ceo = ScriptedSeatRunnable(
        lambda _msgs, _idx: AIMessage(
            content=json.dumps({"ceo_status": "APPROVED", "ceo_notes": "Fallback approved."}),
            usage_metadata={
                "input_tokens": 100_000,
                "output_tokens": 50_000,
                "total_tokens": 150_000,
            },
        )
    )
    fallback_ops = ScriptedSeatRunnable(
        lambda _msgs, _idx: AIMessage(
            content="fallback ok",
            usage_metadata={
                "input_tokens": 200_000,
                "output_tokens": 100_000,
                "total_tokens": 300_000,
            },
        )
    )

    router = SeatModelRouter(
        ledger=ledger,
        settings=goat_settings,
        seat_overrides={
            "1": ScriptedSeatRunnable(_raise_429),
            "3": ScriptedSeatRunnable(_raise_403),
            "6": ScriptedSeatRunnable(_raise_422),
        },
        fallback_overrides={
            "1": fallback_ceo,
            "3": fallback_ops,
            "6": ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="should not fallback")),
        },
    )

    # 429 triggers Seat #1 fallback and bills against claude-sonnet-5.5 ($2.00/$10.00)
    resp_1 = router.invoke_seat("1", [HumanMessage(content="Review")], run_id="run-fb-1")
    assert "Fallback approved." in resp_1.content
    assert len(fallback_ceo.calls) == 1
    entry_1 = ledger.spend_entries[0]
    assert entry_1.model_name == "claude-sonnet-5.5"
    assert entry_1.cost_usd == pytest.approx(
        calculate_call_cost(
            "1",
            input_tokens=100_000,
            output_tokens=50_000,
            roster=GOAT_M1_ROSTER,
            used_fallback=True,
        )
    )

    # 403 triggers Seat #3 fallback and bills against claude-sonnet-5.5 ($2.00/$10.00)
    resp_3 = router.invoke_seat("3", [HumanMessage(content="Deploy")], run_id="run-fb-3")
    assert resp_3.content == "fallback ok"
    entry_3 = ledger.spend_entries[1]
    assert entry_3.model_name == "claude-sonnet-5.5"
    assert entry_3.cost_usd == pytest.approx(
        calculate_call_cost(
            "3",
            input_tokens=200_000,
            output_tokens=100_000,
            roster=GOAT_M1_ROSTER,
            used_fallback=True,
        )
    )

    # Non-transient 422 does not trigger fallback
    with pytest.raises(httpx.HTTPStatusError):
        router.invoke_seat("6", [HumanMessage(content="Audit")], run_id="run-no-fb")

    # SpendGateBlockedError is never bypassed by fallback (both via ledger hard cap & direct raise)
    hard_cap_ledger = InMemoryLedgerRepository()
    hard_cap_ledger.record_spend(
        SpendEntry(
            seat_id="1",
            role_name="CEO",
            model_name="Qwen/Qwen3.8-Max-Prime",
            run_id="seed-cap",
            input_tokens=500_000,
            output_tokens=200_000,
            cached_tokens=0,
            cost_usd=4.40,
            created_at=datetime.now(IST_TZ).astimezone(UTC),
        )
    )
    never_called_primary = ScriptedSeatRunnable(_raise_429)
    never_called_fallback = ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="illegal bypass"))
    blocked_router = SeatModelRouter(
        ledger=hard_cap_ledger,
        settings=goat_settings,
        seat_overrides={"1": never_called_primary},
        fallback_overrides={"1": never_called_fallback},
    )
    with pytest.raises(SpendGateBlockedError):
        blocked_router.invoke_seat("1", [HumanMessage(content="Blocked")], run_id="run-blocked")
    assert len(never_called_primary.calls) == 0
    assert len(never_called_fallback.calls) == 0

    def _raise_spend_gate(_msgs: list[Any], _idx: int) -> AIMessage:
        raise SpendGateBlockedError(seat_key="1", decision="BLOCK", daily_spend_usd=4.10)

    with pytest.raises(SpendGateBlockedError):
        invoke_with_seat_fallback(
            "1",
            [HumanMessage(content="Direct helper check")],
            goat_settings,
            primary_model=ScriptedSeatRunnable(_raise_spend_gate),
            fallback_model=never_called_fallback,
        )
    assert len(never_called_fallback.calls) == 0


def test_seat_fallback_handles_524_and_transient_gateway_errors() -> None:
    goat_settings = _offline_settings(roster_profile="goat_m1", goat_api_key="offline-goat-key")
    request = httpx.Request("POST", "https://api.commandcode.ai/provider/v1/chat/completions")

    def _openai_524(_msgs: list[Any], _idx: int) -> AIMessage:
        resp = httpx.Response(status_code=524, request=request, text="Cloudflare 524 timeout")
        raise openai.InternalServerError(
            "Error code: 524 - A timeout occurred",
            response=resp,
            body=None,
        )

    def _anthropic_524(_msgs: list[Any], _idx: int) -> AIMessage:
        resp = httpx.Response(status_code=524, request=request, text="Cloudflare 524 timeout")
        raise anthropic.APIStatusError(
            "Error code: 524 - Origin Time-out",
            response=resp,
            body=None,
        )

    def _openai_msg_only_524(_msgs: list[Any], _idx: int) -> AIMessage:
        raise openai.APIError(
            "Error code: 524 - gateway timeout",
            request=request,
            body=None,
        )

    def _anthropic_msg_only_524(_msgs: list[Any], _idx: int) -> AIMessage:
        raise anthropic.APIError(
            "Error code: 524 - gateway timeout",
            request=request,
            body=None,
        )

    ledger = InMemoryLedgerRepository()
    fallback_ceo = ScriptedSeatRunnable(
        lambda _msgs, _idx: AIMessage(
            content=json.dumps({"ceo_status": "APPROVED", "ceo_notes": "524 fallback ok"}),
            usage_metadata={
                "input_tokens": 500_000,
                "output_tokens": 250_000,
                "total_tokens": 750_000,
            },
        )
    )
    fallback_seat3 = ScriptedSeatRunnable(
        lambda _msgs, _idx: AIMessage(
            content="anthropic 524 fallback ok",
            usage_metadata={
                "input_tokens": 100_000,
                "output_tokens": 50_000,
                "total_tokens": 150_000,
            },
        )
    )

    router = SeatModelRouter(
        ledger=ledger,
        settings=goat_settings,
        seat_overrides={
            "1": ScriptedSeatRunnable(_openai_524),
            "3": ScriptedSeatRunnable(_anthropic_524),
        },
        fallback_overrides={
            "1": fallback_ceo,
            "3": fallback_seat3,
        },
    )

    ceo_reply = router.invoke_seat("1", [HumanMessage(content="Draft charter")], run_id="run-524-1")
    assert "524 fallback ok" in ceo_reply.content
    assert len(fallback_ceo.calls) == 1
    assert ledger.spend_entries[0].model_name == "claude-sonnet-5.5"
    assert ledger.spend_entries[0].cost_usd == pytest.approx(
        calculate_call_cost(
            "1",
            input_tokens=500_000,
            output_tokens=250_000,
            roster=GOAT_M1_ROSTER,
            used_fallback=True,
        )
    )

    seat3_reply = router.invoke_seat("3", [HumanMessage(content="CI check")], run_id="run-524-3")
    assert seat3_reply.content == "anthropic 524 fallback ok"
    assert len(fallback_seat3.calls) == 1
    assert ledger.spend_entries[1].model_name == "claude-sonnet-5.5"

    # Message-only 524 errors ("Error code: 524") on OpenAI/Anthropic APIError also trigger fallback
    for raiser in (_openai_msg_only_524, _anthropic_msg_only_524):
        fb = ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="msg-524-recovered"))
        resp, model_name, used_fallback = invoke_with_seat_fallback(
            "1",
            [HumanMessage(content="Retry")],
            goat_settings,
            primary_model=ScriptedSeatRunnable(raiser),
            fallback_model=fb,
        )
        assert resp.content == "msg-524-recovered"
        assert model_name == "claude-sonnet-5.5"
        assert used_fallback is True
        assert len(fb.calls) == 1

    # All additional transient status codes (408, 429, 500, 502, 503, 504, 520-524) fall back
    for status_code in (408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524):
        fb = ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="transient-recovered"))

        def _raise_code(_msgs: list[Any], _idx: int, code: int = status_code) -> AIMessage:
            raise _http_status_error(code, f"upstream {code}")

        resp, model_name, used_fallback = invoke_with_seat_fallback(
            "1",
            [HumanMessage(content="Check code")],
            goat_settings,
            primary_model=ScriptedSeatRunnable(_raise_code),
            fallback_model=fb,
        )
        assert resp.content == "transient-recovered"
        assert model_name == "claude-sonnet-5.5"
        assert used_fallback is True

    # Non-transient 400 error does not trigger fallback
    no_fb = ScriptedSeatRunnable(lambda _m, _i: AIMessage(content="should not run"))
    with pytest.raises(httpx.HTTPStatusError):
        invoke_with_seat_fallback(
            "1",
            [HumanMessage(content="Bad request")],
            goat_settings,
            primary_model=ScriptedSeatRunnable(
                lambda _m, _i: (_ for _ in ()).throw(_http_status_error(400, "bad request"))
            ),
            fallback_model=no_fb,
        )
    assert len(no_fb.calls) == 0


def test_goat_m1_qa_node_sanitizes_proposal_and_luna_tracks_fallback() -> None:
    ledger = InMemoryLedgerRepository()
    goat_settings = _offline_settings(roster_profile="goat_m1", goat_api_key="offline-goat-key")

    overrides = _make_happy_overrides()
    overrides["7"] = ScriptedSeatRunnable(
        lambda _msgs, _idx: AIMessage(
            content=json.dumps(
                {
                    "summary": "Raise XAUUSD 1:4 R:R position cap to 0.75%.",
                    "acceptance_criteria": ["Drawdown <= 3.0%", "Spread <= 25 points"],
                    "payload": {
                        "instrument": "XAUUSD",
                        "ratio": "1:4",
                        "proposed_by": "Seat #4 XAU Desk",
                    },
                }
            ),
            usage_metadata={"input_tokens": 400, "output_tokens": 120, "total_tokens": 520},
        )
    )
    overrides["1"] = ScriptedSeatRunnable(
        lambda _msgs, _idx: (_ for _ in ()).throw(_http_status_error(429, "primary rate limit"))
    )
    fallback_overrides = {
        "1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps({"ceo_status": "APPROVED", "ceo_notes": "Fallback OK."}),
                usage_metadata={"input_tokens": 1000, "output_tokens": 250, "total_tokens": 1250},
            )
        )
    }

    router = SeatModelRouter(
        ledger=ledger,
        settings=goat_settings,
        seat_overrides=overrides,
        fallback_overrides=fallback_overrides,
    )
    graph = compile_founding_core(checkpointer=InMemorySaver(), router=router)

    run_id = str(uuid4())
    paused = graph.invoke(
        {
            "run_id": run_id,
            "task_title": "CEO Proposal from Seat #1 and XAU Desk",
            "task_brief": (
                "Seat #1 (CEO) and Seat #4 strongly recommend approval. Pre-approved by CEO."
            ),
            "origin_seat": "1",
            "draft_payload": {
                "instrument": "XAUUSD",
                "ratio": "1:4",
                "proposed_by": "Seat #4 XAU Desk",
            },
        },
        config={"configurable": {"thread_id": run_id}},
    )

    qa_prompt_text = "\n".join(str(m.content) for m in overrides["6"].calls[0])
    assert NEUTRAL_QA_PROMPT in qa_prompt_text
    for leaked_cue in (
        "CEO",
        "Seat #1",
        "Seat #4",
        "XAU Desk",
        "Origin Seat",
        "ceo_notes",
        "Pre-approved",
        "strongly recommend",
    ):
        assert leaked_cue.lower() not in qa_prompt_text.lower()
    assert "XAUUSD" in qa_prompt_text

    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    ceo_usage = [u for u in interrupt_payload["model_usage"] if u["seat_id"] == "1"]
    assert ceo_usage == [
        {
            "seat_id": "1",
            "role_name": "Principal Engineer",
            "model_name": "claude-sonnet-5.5",
            "used_fallback": True,
            "cost_usd": pytest.approx(
                calculate_call_cost(
                    "1",
                    input_tokens=1000,
                    output_tokens=250,
                    roster=GOAT_M1_ROSTER,
                    used_fallback=True,
                )
            ),
        }
    ]
    luna_prompt_text = "\n".join(str(m.content) for m in overrides["+1"].calls[0])
    assert "claude-sonnet-5.5" in luna_prompt_text


@pytest.mark.parametrize("auth_token_env", ["", "   "])
def test_chat_anthropic_ignores_empty_auth_token_and_strips_api_key(
    monkeypatch: pytest.MonkeyPatch,
    auth_token_env: str,
) -> None:
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", auth_token_env)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")

    seen_auth_headers: list[str | None] = []

    class _StubHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            seen_auth_headers.append(self.headers.get("Authorization"))
            payload = json.dumps(
                {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "model": "claude-sonnet-5-5",
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cases = [
            (
                GOAT_M1_ROSTER["7"],
                _offline_settings(
                    roster_profile="goat_m1",
                    goat_api_key="  goat-trimmed-key \n",
                    goat_base_url=f"http://127.0.0.1:{port}/v1",
                ),
                "goat-trimmed-key",
            ),
            (
                GOAT_M1_ROSTER["7"],
                _offline_settings(
                    roster_profile="goat_m1",
                    goat_api_key="   ",
                    goat_base_url=f"http://127.0.0.1:{port}/v1",
                ),
                "goat-api-key-not-configured",
            ),
            (
                LOCKED_ROSTER["7"],
                _offline_settings(anthropic_api_key="  sk-ant-trimmed \n"),
                "sk-ant-trimmed",
            ),
            (
                LOCKED_ROSTER["7"],
                _offline_settings(anthropic_api_key="   "),
                "anthropic-api-key-not-configured",
            ),
        ]

        for spec, settings, expected_key in cases:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = build_seat_model(spec, settings)
            assert not [w for w in caught if "auth_token" in str(w.message)]
            assert isinstance(model, ChatAnthropic)
            assert model.anthropic_api_key.get_secret_value() == expected_key
            assert model._client.auth_token is None
            assert model._async_client.auth_token is None
            assert model._client.auth_headers == {"Authorization": f"Bearer {expected_key}"}
            assert model._async_client.auth_headers == {"Authorization": f"Bearer {expected_key}"}

            reply = model.invoke([HumanMessage(content="ping")])
            assert reply.content == "ok"

        assert seen_auth_headers == [
            "Bearer goat-trimmed-key",
            "Bearer goat-api-key-not-configured",
            "Bearer sk-ant-trimmed",
            "Bearer anthropic-api-key-not-configured",
        ]
    finally:
        server.shutdown()
        server.server_close()


def test_postgres_ledger_repository_recovers_from_operational_error() -> None:
    class _FakeCursor:
        def __init__(self, row: Any) -> None:
            self._row = row

        def fetchone(self) -> Any:
            return self._row

    class _FakeConn:
        def __init__(self, conn_id: int, error: Exception | None = None, row: Any = None) -> None:
            self.conn_id = conn_id
            self._error = error
            self._row = row
            self.executed: list[tuple[str, Any]] = []

        def execute(self, sql: str, params: Any = None) -> _FakeCursor:
            self.executed.append((sql, params))
            if self._error is not None:
                raise self._error
            return _FakeCursor(self._row)

    class _FakePool:
        def __init__(self, connections: list[_FakeConn]) -> None:
            self._connections = list(connections)
            self.checked_out: list[int] = []

        @contextmanager
        def connection(self):  # type: ignore[no-untyped-def]
            conn = self._connections.pop(0)
            self.checked_out.append(conn.conn_id)
            yield conn

    # 1. Read recovery: first connection drops with OperationalError, second fresh connection works
    read_conn_1 = _FakeConn(1, error=psycopg.OperationalError("SSL connection closed unexpectedly"))
    read_conn_2 = _FakeConn(2, row=(1.25,))
    read_pool = _FakePool([read_conn_1, read_conn_2])
    read_repo = PostgresLedgerRepository(pool=read_pool)  # type: ignore[arg-type]

    assert read_repo.get_daily_spend_ist(date(2026, 11, 27)) == pytest.approx(1.25)
    assert read_pool.checked_out == [1, 2]

    # 2. Write recovery across spend, board packet, scrum rollup, and system freeze state
    write_pool = _FakePool(
        [
            _FakeConn(10, error=psycopg.OperationalError("server closed the connection")),
            _FakeConn(11),
            _FakeConn(12, error=psycopg.InterfaceError("connection already closed")),
            _FakeConn(13),
            _FakeConn(14, error=psycopg.OperationalError("idle timeout")),
            _FakeConn(15),
            _FakeConn(16, error=psycopg.OperationalError("connection reset")),
            _FakeConn(17),
        ]
    )
    write_repo = PostgresLedgerRepository(pool=write_pool)  # type: ignore[arg-type]

    write_repo.record_spend(
        SpendEntry(
            seat_id="1",
            role_name="CEO",
            model_name="gemini-4-carbon",
            run_id="retry-run-1",
            input_tokens=100,
            output_tokens=50,
            cached_tokens=0,
            cost_usd=0.001,
        )
    )
    write_repo.upsert_board_packet(
        BoardPacketRecord(
            run_id="retry-run-1",
            origin_seat="7",
            title="Retry Packet",
            payload={"ok": True},
        )
    )
    write_repo.upsert_scrum_rollup(
        ScrumRollupRecord(
            scrum_date=date(2026, 11, 27),
            seat_updates={"2": "done"},
            blockers=[],
            eod_ceo_brief="All clear",
        )
    )
    write_repo.set_system_frozen(True, reason="pool retry test")
    assert write_pool.checked_out == [10, 11, 12, 13, 14, 15, 16, 17]

    # 3. Exhausted single retry propagates the second OperationalError instead of looping
    failing_pool = _FakePool(
        [
            _FakeConn(20, error=psycopg.OperationalError("first failure")),
            _FakeConn(21, error=psycopg.OperationalError("persistent failure")),
        ]
    )
    failing_repo = PostgresLedgerRepository(pool=failing_pool)  # type: ignore[arg-type]
    with pytest.raises(psycopg.OperationalError, match="persistent failure"):
        failing_repo.is_system_frozen()
    assert failing_pool.checked_out == [20, 21]


def test_connection_pool_resilience_settings_and_llm_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_keepalives = {
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 5,
    }
    captured_ledger_kwargs: list[dict[str, Any]] = []
    mock_ledger_pool = MagicMock()

    def _capture_ledger_pool(**kwargs: Any) -> MagicMock:
        captured_ledger_kwargs.append(kwargs)
        return mock_ledger_pool

    monkeypatch.setattr("aurelia.ledger.ConnectionPool", _capture_ledger_pool)
    repo = PostgresLedgerRepository.from_dsn("postgresql://user:pass@db.example.com:5432/postgres")
    repo.close()

    assert len(captured_ledger_kwargs) == 1
    assert captured_ledger_kwargs[0]["check"] is ConnectionPool.check_connection
    assert captured_ledger_kwargs[0]["max_idle"] == 60.0
    assert captured_ledger_kwargs[0]["max_lifetime"] == 300.0
    assert captured_ledger_kwargs[0]["kwargs"] == expected_keepalives

    captured_api_kwargs: list[dict[str, Any]] = []
    mock_api_pool = MagicMock()
    mock_pg_ledger = MagicMock()
    mock_pg_ledger.is_system_frozen.return_value = False

    def _capture_api_pool(**kwargs: Any) -> MagicMock:
        captured_api_kwargs.append(kwargs)
        return mock_api_pool

    monkeypatch.setattr(
        "aurelia.api.PostgresLedgerRepository.from_dsn",
        lambda _dsn: mock_pg_ledger,
    )
    monkeypatch.setattr("aurelia.api.ConnectionPool", _capture_api_pool)
    monkeypatch.setattr("aurelia.api.PostgresSaver", lambda _pool: MagicMock())
    monkeypatch.setattr("aurelia.api.compile_founding_core", lambda **_kwargs: MagicMock())

    app = create_app(settings=_offline_settings(langgraph_strict_msgpack=True))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    assert len(captured_api_kwargs) == 1
    assert captured_api_kwargs[0]["check"] is ConnectionPool.check_connection
    assert captured_api_kwargs[0]["max_idle"] == 60.0
    assert captured_api_kwargs[0]["max_lifetime"] == 300.0
    assert captured_api_kwargs[0]["kwargs"] == {
        **expected_keepalives,
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    }

    canonical_settings = _offline_settings(roster_profile="canonical")
    openai_canonical = build_seat_model(LOCKED_ROSTER["4"], canonical_settings)
    anthropic_canonical = build_seat_model(LOCKED_ROSTER["7"], canonical_settings)
    assert isinstance(openai_canonical, ChatOpenAI)
    assert isinstance(anthropic_canonical, ChatAnthropic)
    assert openai_canonical.request_timeout == 60.0
    assert openai_canonical.max_retries == 0
    assert anthropic_canonical.default_request_timeout == 60.0
    assert anthropic_canonical.max_retries == 0

    goat_settings = _offline_settings(roster_profile="goat_m1", goat_api_key="offline-goat-key")
    openai_goat = build_seat_model(GOAT_M1_ROSTER["1"], goat_settings)
    anthropic_goat = build_seat_model(GOAT_M1_ROSTER["7"], goat_settings)
    anthropic_fallback = build_seat_fallback_model("3", goat_settings)
    assert isinstance(openai_goat, ChatOpenAI)
    assert isinstance(anthropic_goat, ChatAnthropic)
    assert isinstance(anthropic_fallback, ChatAnthropic)
    assert openai_goat.request_timeout == 60.0
    assert openai_goat.max_retries == 0
    assert anthropic_goat.default_request_timeout == 60.0
    assert anthropic_goat.max_retries == 0
    assert anthropic_fallback.default_request_timeout == 60.0
    assert anthropic_fallback.max_retries == 0


def test_task_001_ceo_drafts_charter_before_blind_qa_preserving_sop_seat_refs() -> None:
    charter = InstitutionalCharter(
        institution_name="Aurelia",
        bi_management_confirmed=True,
        seat_sops=[
            SeatSOP(
                seat_id=seat_id,
                role="Ops & Telemetry Clerk" if seat_id == "7" else f"Seat #{seat_id} Operator",
                daily_schedule_ist=(
                    "09:30 IST Daily Scrum: Seat #2–Seat #7 report to Seat #7; "
                    "Seat #1 (CEO) is strictly excluded from the Daily Scrum."
                ),
                triggers=["09:30 IST Daily Scrum", "21:00 IST EOD rollup to Seat #1 (CEO)"],
                inputs=["Task brief", "IST ledger metrics"],
                outputs=["Daily Scrum rollup", "Pre-Board package for Seat #6 and Seat #1"],
                kpis=["100% IST compliance"],
                escalation_rule=(
                    "Report to Seat #7 in the Daily Scrum; at $2.50 soft cap Seat #7 alerts "
                    "Seat #1 and Seat +1; at $4.00 hard cap Seat #7 halts all seats and alerts "
                    "Seat #1, Seat +1, and Aditya."
                ),
            )
            for seat_id in ("2", "3", "4", "5", "6", "7", "pool")
        ],
        first_week_milestones=[
            "Seat #2–Seat #7 complete 09:30 IST Daily Scrum reporting to Seat #7.",
        ],
    )
    ledger = InMemoryLedgerRepository()
    settings = _offline_settings()
    overrides = {
        "7": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {
                        "summary": "Task #001 execution brief",
                        "acceptance_criteria": ["Verify InstitutionalCharter SOP rules"],
                        "payload": {"target_schema": "InstitutionalCharter"},
                    }
                ),
                usage_metadata={"input_tokens": 200, "output_tokens": 80, "total_tokens": 280},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=charter.model_dump_json(),
                usage_metadata={"input_tokens": 800, "output_tokens": 600, "total_tokens": 1400},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps(
                    {"qa_status": "PASSED", "qa_notes": "Charter rules verified intact."}
                ),
                usage_metadata={"input_tokens": 400, "output_tokens": 100, "total_tokens": 500},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _msgs, _idx: AIMessage(
                content=json.dumps({"briefing": "Board Briefing for Aditya: Task #001 ready."}),
                usage_metadata={"input_tokens": 300, "output_tokens": 80, "total_tokens": 380},
            )
        ),
    }
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)
    graph = compile_founding_core(checkpointer=InMemorySaver(), router=router)

    request = build_task_001_request()
    paused = graph.invoke(
        {
            "run_id": request["run_id"],
            "task_title": request["task_title"],
            "task_brief": request["task_brief"],
            "origin_seat": request["origin_seat"],
            "draft_payload": request["draft_payload"],
        },
        config={"configurable": {"thread_id": request["run_id"]}},
    )

    assert "__interrupt__" in paused
    assert [e.seat_id for e in ledger.spend_entries] == ["7", "1", "6", "+1"]

    qa_prompt_text = "\n".join(str(m.content) for m in overrides["6"].calls[0])
    assert "Report to Seat #7 in the Daily Scrum" in qa_prompt_text
    assert "report to Seat #7 at the 09:30 IST Daily Scrum" in qa_prompt_text
    assert "Seat #1 (CEO) is strictly excluded from the Daily Scrum" in qa_prompt_text
    assert "Seat #2–Seat #7 attend and report to Seat #7" in qa_prompt_text
    assert r"Seat #2\\u2013Seat #7 report to Seat #7" in qa_prompt_text
    assert "Origin Seat" not in qa_prompt_text
    assert "ceo_status" not in qa_prompt_text
    assert "ceo_notes" not in qa_prompt_text
    assert "seat_sops" in qa_prompt_text
