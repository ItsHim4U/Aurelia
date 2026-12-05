"""Offline tests for Task #002: IST Governance Loop (Seat #7) & Telegram Liaison (Seat +1)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from aurelia.api import create_app
from aurelia.config import Settings
from aurelia.graph import compile_founding_core
from aurelia.ledger import (
    IST_TZ,
    BoardPacketRecord,
    GovernanceRollupRecord,
    InMemoryLedgerRepository,
    LunaTelegramSession,
    PostgresLedgerRepository,
    SpendEntry,
)
from aurelia.models import SeatModelRouter
from aurelia.scheduler import ISTGovernanceScheduler
from aurelia.telegram_bridge import TelegramBridge


class ScriptedSeatRunnable:
    """Deterministic offline runnable returning scripted AIMessage responses."""

    def __init__(self, handler: Any) -> None:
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
        "database_url": "postgresql://offline:offline@127.0.0.1:1/aurelia_test",
        "daily_soft_cap_usd": 2.50,
        "daily_hard_cap_usd": 4.00,
        "founder_error_ceiling_pct": 5.0,
        "system_frozen": False,
        "langgraph_strict_msgpack": True,
        "telegram_bot_token": "123456:offline-bot-token",
        "telegram_founder_chat_id": "999000111",
        "telegram_enabled": True,
        "ist_timezone": "Asia/Kolkata",
        "luna_max_history_turns": 8,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_mock_telegram_client(
    recorded_calls: list[tuple[str, dict[str, Any]]],
    updates_queue: list[list[dict[str, Any]]] | None = None,
) -> httpx.Client:
    """Create an offline httpx.Client backed by MockTransport capturing Telegram API calls."""

    def _handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded_calls.append((method, body))
        if method == "getUpdates":
            batch = updates_queue.pop(0) if updates_queue else []
            return httpx.Response(200, json={"ok": True, "result": batch})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(recorded_calls)}})

    return httpx.Client(transport=httpx.MockTransport(_handler))


def _happy_graph_overrides() -> dict[str, ScriptedSeatRunnable]:
    return {
        "7": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps(
                    {
                        "summary": "Execution brief ready",
                        "acceptance_criteria": ["Deterministic", "Audited"],
                        "payload": {"clause_1": "Risk <= 0.5% per trade", "ratio": "1:4"},
                    }
                ),
                usage_metadata={"input_tokens": 200, "output_tokens": 80, "total_tokens": 280},
            )
        ),
        "6": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps(
                    {"qa_status": "PASSED", "qa_notes": "Zero charter violations; spread verified."}
                ),
                usage_metadata={"input_tokens": 200, "output_tokens": 60, "total_tokens": 260},
            )
        ),
        "1": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps(
                    {"ceo_status": "APPROVED", "ceo_notes": "Aligned with strategy."}
                ),
                usage_metadata={"input_tokens": 200, "output_tokens": 60, "total_tokens": 260},
            )
        ),
        "+1": ScriptedSeatRunnable(
            lambda _m, _i: AIMessage(
                content=json.dumps(
                    {"briefing": "Board Briefing for Aditya: Risk update ready for review."}
                ),
                usage_metadata={"input_tokens": 150, "output_tokens": 50, "total_tokens": 200},
            )
        ),
    }


def test_settings_defaults_and_disabled_telegram_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    for var in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_FOUNDER_CHAT_ID",
        "TELEGRAM_ENABLED",
        "IST_TIMEZONE",
        "LUNA_MAX_HISTORY_TURNS",
    ):
        monkeypatch.delenv(var, raising=False)

    defaults = Settings(_env_file=None)
    assert defaults.telegram_bot_token is None
    assert defaults.telegram_founder_chat_id is None
    assert defaults.telegram_enabled is False
    assert defaults.ist_timezone == "Asia/Kolkata"
    assert defaults.luna_max_history_turns == 8

    def _fail_transport(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP transport must never be called when Telegram is disabled.")

    for disabled_settings in (
        defaults,
        _offline_settings(telegram_enabled=False),
        _offline_settings(telegram_enabled=True, telegram_bot_token=None),
        _offline_settings(telegram_enabled=True, telegram_founder_chat_id=""),
    ):
        client = httpx.Client(transport=httpx.MockTransport(_fail_transport))
        bridge = TelegramBridge(
            settings=disabled_settings,
            ledger=InMemoryLedgerRepository(settings=disabled_settings),
            http_client=client,
        )
        assert bridge.is_enabled is False
        assert bridge.send_spend_alert("SOFT_CAP", 2.55, "2026-11-27", "test") is None
        assert bridge.send_luna_briefing("run-noop", "Title", "Briefing") is None
        assert bridge.send_eod_rollup("2026-11-27", "EOD summary") is None
        assert bridge.answer_callback_query("cb-1", "ok") is None
        assert bridge.get_updates() == []
        client.close()


def test_schema_sql_and_postgres_spend_alert_idempotency() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sql_text = (repo_root / "sql" / "schema.sql").read_text(encoding="utf-8")
    db_sql_text = (repo_root / "db" / "schema.sql").read_text(encoding="utf-8")
    assert sql_text == db_sql_text
    for required_table in (
        "CREATE TABLE IF NOT EXISTS telegram_alerts_sent",
        "CREATE TABLE IF NOT EXISTS luna_telegram_sessions",
        "CREATE TABLE IF NOT EXISTS governance_rollups",
    ):
        assert required_table in sql_text

    executed_sql: list[tuple[str, Any]] = []
    daily_spend_queue: list[float] = [2.60, 2.80, 4.10, 4.25]
    claimed_alerts: set[tuple[str, str]] = set()
    frozen_state: dict[str, bool] = {"frozen": False}

    class _FakeCursor:
        def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
            self._row = row
            self._rows = rows or []

        def fetchone(self) -> Any:
            return self._row

        def fetchall(self) -> list[Any]:
            return self._rows

    class _FakeConn:
        def execute(self, sql: str, params: Any = None) -> _FakeCursor:
            executed_sql.append((sql, params))
            if "SELECT COALESCE(SUM(cost_usd)" in sql:
                return _FakeCursor(row=(daily_spend_queue.pop(0),))
            if "INSERT INTO telegram_alerts_sent" in sql:
                key = (str(params[0]), str(params[1]))
                if key in claimed_alerts:
                    return _FakeCursor(row=None)
                claimed_alerts.add(key)
                return _FakeCursor(row=(params[0],))
            if "INSERT INTO system_state" in sql and params and params[0] == "system_frozen":
                frozen_state["frozen"] = True
            return _FakeCursor()

    class _FakePool:
        @contextmanager
        def connection(self):  # type: ignore[no-untyped-def]
            yield _FakeConn()

    recorded_http: list[tuple[str, dict[str, Any]]] = []
    settings = _offline_settings()
    bridge = TelegramBridge(
        settings=settings,
        http_client=_make_mock_telegram_client(recorded_http),
    )
    pg_repo = PostgresLedgerRepository(
        pool=_FakePool(),  # type: ignore[arg-type]
        settings=settings,
        telegram_bridge=bridge,
    )

    pg_repo.ensure_schema()
    ddl_blob = "\n".join(sql for sql, _ in executed_sql)
    assert "CREATE TABLE IF NOT EXISTS telegram_alerts_sent" in ddl_blob
    assert "CREATE TABLE IF NOT EXISTS luna_telegram_sessions" in ddl_blob
    assert "CREATE TABLE IF NOT EXISTS governance_rollups" in ddl_blob

    now_utc = datetime.now(IST_TZ).astimezone(UTC)
    for idx, cost in enumerate((2.60, 0.20, 1.30, 0.15)):
        pg_repo.record_spend(
            SpendEntry(
                seat_id="4",
                role_name="XAU Desk Lead",
                model_name="gpt-6.2-sol",
                run_id=f"spend-{idx}",
                input_tokens=1000,
                output_tokens=500,
                cached_tokens=0,
                cost_usd=cost,
                created_at=now_utc,
            )
        )

    # Exactly 1 SOFT_CAP alert and 1 HARD_CAP alert dispatched despite 4 spend calls
    send_calls = [body for method, body in recorded_http if method == "sendMessage"]
    assert len(send_calls) == 2
    assert "SOFT_CAP" in send_calls[0]["text"]
    assert "Seat #1" in send_calls[0]["text"]
    assert "Seat +1" in send_calls[0]["text"]
    assert "HARD_CAP" in send_calls[1]["text"]
    assert "Aditya" in send_calls[1]["text"]
    assert frozen_state["frozen"] is True


def test_unauthorized_telegram_chat_id_rejected_with_zero_llm_calls() -> None:
    settings = _offline_settings(telegram_founder_chat_id="111222333")
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.upsert_board_packet(
        BoardPacketRecord(
            run_id="run-auth-1",
            origin_seat="3",
            title="Sensitive Deployment",
            payload={"draft_payload": {"env": "prod"}},
            qa_status="PASSED",
            ceo_status="APPROVED",
            founder_verdict="PENDING",
        )
    )
    fake_luna = ScriptedSeatRunnable(
        lambda _m, _i: AIMessage(content="Should never be invoked for unauthorized user")
    )
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    msg_res = bridge.handle_update(
        {
            "update_id": 1,
            "message": {
                "message_id": 10,
                "chat": {"id": 999999999},
                "text": "Explain this packet and approve it",
            },
        }
    )
    cmd_res = bridge.handle_update(
        {
            "update_id": 2,
            "message": {
                "message_id": 11,
                "chat": {"id": "888888888"},
                "text": "/approve run-auth-1",
            },
        }
    )
    cb_res = bridge.handle_update(
        {
            "update_id": 3,
            "callback_query": {
                "id": "cb-unauth-1",
                "from": {"id": 777777777},
                "message": {"message_id": 12, "chat": {"id": 777777777}},
                "data": "verdict:approve:run-auth-1",
            },
        }
    )

    assert msg_res["authorized"] is False and msg_res["ignored"] is True
    assert cmd_res["authorized"] is False and cmd_res["ignored"] is True
    assert cb_res["authorized"] is False and cb_res["ignored"] is True
    assert len(fake_luna.calls) == 0
    assert len(ledger.spend_entries) == 0
    assert len(recorded_http) == 0
    assert ledger.get_board_packet("run-auth-1").founder_verdict == "PENDING"
    assert ledger.get_luna_session("777777777") is None


def test_interactive_luna_chat_injects_context_persists_history_and_logs_spend() -> None:
    settings = _offline_settings(
        telegram_founder_chat_id="555000111",
        luna_max_history_turns=2,
    )
    ledger = InMemoryLedgerRepository(settings=settings)
    today_ist = datetime.now(IST_TZ).date().isoformat()
    ledger.record_spend(
        SpendEntry(
            seat_id="6",
            role_name="QA & Compliance Auditor",
            model_name="gemini-4-carbon",
            run_id="run-ctx-1",
            input_tokens=5000,
            output_tokens=1000,
            cached_tokens=0,
            cost_usd=0.02,
            created_at=datetime.now(IST_TZ).astimezone(UTC),
        )
    )
    ledger.upsert_board_packet(
        BoardPacketRecord(
            run_id="run-ctx-1",
            origin_seat="4",
            title="XAUUSD 1:4 Spread Gate",
            payload={
                "draft_payload": {"clause": "Max spread 25 pts", "max_risk_pct": 0.5},
                "qa_notes": "Verified 1:4 R:R under 25-pt spread; slippage > 40 pts untested.",
                "ceo_notes": "Approved for Founder Board gate.",
                "charter_violations": [],
                "luna_briefing": "Ready for Founder review.",
            },
            qa_status="PASSED",
            ceo_status="APPROVED",
            founder_verdict="PENDING",
        )
    )
    ledger.save_governance_rollup(
        GovernanceRollupRecord(
            ist_date=today_ist,
            rollup_type="DAILY_SCRUM",
            payload={"summary": "Seats #2-#6 nominal at 09:30 IST."},
        )
    )
    ledger.upsert_luna_session(
        LunaTelegramSession(chat_id="555000111", active_run_id="run-ctx-1", history=[])
    )

    fake_luna = ScriptedSeatRunnable(
        lambda _msgs, idx: AIMessage(
            content=f"Turn {idx + 1}: Clause limits spread to 25 pts; QA notes slippage > 40 pts.",
            usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
        )
    )
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    for q in (
        "Explain the spread clause and QA risks.",
        "Compare 0.5% vs 1.0% risk.",
        "Summarize final decision options.",
    ):
        res = bridge.handle_update(
            {
                "update_id": 10,
                "message": {
                    "message_id": 20,
                    "chat": {"id": 555000111},
                    "text": q,
                },
            }
        )
        assert res["llm_invoked"] is True
        assert "/approve" in res["reply"].lower()
        assert "/reject" in res["reply"].lower()

    assert len(fake_luna.calls) == 3
    first_prompt = "\n".join(str(m.content) for m in fake_luna.calls[0])
    assert "Max spread 25 pts" in first_prompt
    assert "slippage > 40 pts untested" in first_prompt
    assert "Approved for Founder Board gate." in first_prompt
    assert "Seats #2-#6 nominal at 09:30 IST." in first_prompt
    assert "0.02" in first_prompt

    # Third turn sees prior multi-turn history
    third_prompt = "\n".join(str(m.content) for m in fake_luna.calls[2])
    assert "Compare 0.5% vs 1.0% risk." in third_prompt

    # Spend recorded under seat_id="+1"
    luna_spends = [e for e in ledger.spend_entries if e.seat_id == "+1"]
    assert len(luna_spends) == 3
    assert all(e.model_name == "gpt-6-luna" for e in luna_spends)

    # Session persisted and capped to luna_max_history_turns (2 turns = 4 messages)
    session = ledger.get_luna_session("555000111")
    assert session is not None
    assert session.active_run_id == "run-ctx-1"
    assert len(session.history) == 4
    assert session.history[0]["content"] == "Compare 0.5% vs 1.0% risk."

    # /reset_chat clears history while preserving active_run_id with zero LLM calls
    reset_res = bridge.handle_update(
        {
            "update_id": 11,
            "message": {"message_id": 21, "chat": {"id": 555000111}, "text": "/reset_chat"},
        }
    )
    assert reset_res["llm_invoked"] is False
    reset_session = ledger.get_luna_session("555000111")
    assert reset_session is not None
    assert reset_session.active_run_id == "run-ctx-1"
    assert reset_session.history == []


def test_hard_cap_freeze_blocks_luna_llm_but_allows_zero_spend_commands() -> None:
    settings = _offline_settings(telegram_founder_chat_id="555000111")
    ledger = InMemoryLedgerRepository(settings=settings)
    overrides = _happy_graph_overrides()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)
    checkpointer = InMemorySaver()
    graph = compile_founding_core(checkpointer=checkpointer, router=router, settings=settings)

    run_id = str(uuid4())
    paused = graph.invoke(
        {
            "run_id": run_id,
            "task_title": "Frozen Gate Approval Test",
            "task_brief": "Verify zero-spend /approve works under $4.00 hard-cap freeze",
            "origin_seat": "3",
        },
        config={"configurable": {"thread_id": run_id}},
    )
    assert "__interrupt__" in paused
    ledger.upsert_board_packet(
        BoardPacketRecord(
            run_id=run_id,
            origin_seat="3",
            title="Frozen Gate Approval Test",
            payload={
                "draft_payload": paused.get("draft_payload") or {},
                "qa_notes": paused.get("qa_notes") or "",
                "ceo_notes": paused.get("ceo_notes") or "",
                "luna_briefing": paused["__interrupt__"][0].value["briefing"],
            },
            qa_status="PASSED",
            ceo_status="APPROVED",
            founder_verdict="PENDING",
        )
    )
    luna_calls_before = len(overrides["+1"].calls)

    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        graph=graph,
        http_client=_make_mock_telegram_client(recorded_http),
    )
    ledger.set_telegram_bridge(bridge)

    # Crossing $4.00 hard cap triggers HARD_CAP alert & sets system_frozen=True
    ledger.record_spend(
        SpendEntry(
            seat_id="1",
            role_name="CEO",
            model_name="gemini-4-carbon",
            run_id="cap-run",
            input_tokens=1_000_000,
            output_tokens=200_000,
            cached_tokens=0,
            cost_usd=4.05,
            created_at=datetime.now(IST_TZ).astimezone(UTC),
        )
    )
    assert ledger.is_system_frozen() is True

    # Free-text Luna question must NOT invoke Seat +1 or ModelRouter
    free_text_res = bridge.handle_update(
        {
            "update_id": 100,
            "message": {
                "message_id": 200,
                "chat": {"id": 555000111},
                "text": "What are the risks in this proposal?",
            },
        }
    )
    assert free_text_res["llm_invoked"] is False
    assert free_text_res["action"] == "hard_cap_halt"
    assert len(overrides["+1"].calls) == luna_calls_before
    assert "$4.00" in free_text_res["reply"]
    assert "00:00 IST" in free_text_res["reply"]
    assert run_id in free_text_res["reply"]
    for cmd in ("/status", "/pending", "/approve", "/reject"):
        assert cmd in free_text_res["reply"]

    # Zero-spend /status and /pending work
    status_res = bridge.handle_update(
        {
            "update_id": 101,
            "message": {"message_id": 201, "chat": {"id": 555000111}, "text": "/status"},
        }
    )
    assert "system_frozen: True" in status_res["reply"]
    assert status_res["llm_invoked"] is False

    pending_res = bridge.handle_update(
        {
            "update_id": 102,
            "message": {"message_id": 202, "chat": {"id": 555000111}, "text": "/pending"},
        }
    )
    assert run_id in pending_res["reply"]
    assert pending_res["llm_invoked"] is False

    # Zero-spend /approve resumes graph without invoking any LLM
    approve_res = bridge.handle_update(
        {
            "update_id": 103,
            "message": {
                "message_id": 203,
                "chat": {"id": 555000111},
                "text": "/approve Ship under halt",
            },
        }
    )
    assert approve_res["llm_invoked"] is False
    assert approve_res["verdict_applied"] is True
    assert ledger.get_board_packet(run_id).founder_verdict == "ACCEPTED"
    assert ledger.get_board_packet(run_id).founder_feedback == "Ship under halt"
    assert graph.get_state({"configurable": {"thread_id": run_id}}).next == ()
    assert len(overrides["+1"].calls) == luna_calls_before


def test_inline_callbacks_and_uuidless_approve_resume_graph() -> None:
    settings = _offline_settings(telegram_founder_chat_id="555000111")
    ledger = InMemoryLedgerRepository(settings=settings)
    overrides = _happy_graph_overrides()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)
    checkpointer = InMemorySaver()
    graph = compile_founding_core(checkpointer=checkpointer, router=router, settings=settings)

    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        graph=graph,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    def _start_paused_run(title: str) -> str:
        rid = str(uuid4())
        res = graph.invoke(
            {
                "run_id": rid,
                "task_title": title,
                "task_brief": "Run through Founding Core",
                "origin_seat": "3",
            },
            config={"configurable": {"thread_id": rid}},
        )
        briefing = res["__interrupt__"][0].value["briefing"]
        ledger.upsert_board_packet(
            BoardPacketRecord(
                run_id=rid,
                origin_seat="3",
                title=title,
                payload={
                    "draft_payload": res.get("draft_payload") or {},
                    "qa_notes": res.get("qa_notes") or "",
                    "ceo_notes": res.get("ceo_notes") or "",
                    "luna_briefing": briefing,
                },
                qa_status="PASSED",
                ceo_status="APPROVED",
                founder_verdict="PENDING",
            )
        )
        bridge.send_luna_briefing(rid, title, briefing)
        return rid

    # 1. Inspect Details + Approve inline callback
    run_1 = _start_paused_run("Proposal Alpha")
    send_msg = [body for method, body in recorded_http if method == "sendMessage"][-1]
    keyboard = send_msg["reply_markup"]["inline_keyboard"]
    assert keyboard[0][0]["callback_data"] == f"verdict:approve:{run_1}"
    assert keyboard[0][1]["callback_data"] == f"verdict:reject:{run_1}"
    assert keyboard[1][0]["callback_data"] == f"inspect:{run_1}"

    inspect_res = bridge.handle_update(
        {
            "update_id": 200,
            "callback_query": {
                "id": "cb-inspect-1",
                "message": {"message_id": 1, "chat": {"id": 555000111}},
                "data": f"inspect:{run_1}",
            },
        }
    )
    assert inspect_res["action"] == "inspect"
    assert "Proposal Alpha" in inspect_res["reply"]

    approve_cb = bridge.handle_update(
        {
            "update_id": 201,
            "callback_query": {
                "id": "cb-approve-1",
                "message": {"message_id": 1, "chat": {"id": 555000111}},
                "data": f"verdict:approve:{run_1}",
            },
        }
    )
    assert approve_cb["verdict_applied"] is True
    assert ledger.get_board_packet(run_1).founder_verdict == "ACCEPTED"
    assert graph.get_state({"configurable": {"thread_id": run_1}}).next == ()
    assert any(
        method == "answerCallbackQuery" and body["callback_query_id"] == "cb-approve-1"
        for method, body in recorded_http
    )

    # 2. Reject inline callback
    run_2 = _start_paused_run("Proposal Beta")
    reject_cb = bridge.handle_update(
        {
            "update_id": 202,
            "callback_query": {
                "id": "cb-reject-2",
                "message": {"message_id": 2, "chat": {"id": 555000111}},
                "data": f"verdict:reject:{run_2}",
            },
        }
    )
    assert reject_cb["verdict_applied"] is True
    assert ledger.get_board_packet(run_2).founder_verdict == "REJECTED"
    assert graph.get_state({"configurable": {"thread_id": run_2}}).next == ()

    # 3. UUID-less /approve using active_run_id set by send_luna_briefing
    run_3 = _start_paused_run("Proposal Gamma")
    assert ledger.get_luna_session("555000111").active_run_id == run_3
    uuidless_res = bridge.handle_update(
        {
            "update_id": 203,
            "message": {"message_id": 3, "chat": {"id": 555000111}, "text": "/approve"},
        }
    )
    assert uuidless_res["verdict_applied"] is True
    assert uuidless_res["run_id"] == run_3
    assert ledger.get_board_packet(run_3).founder_verdict == "ACCEPTED"
    assert graph.get_state({"configurable": {"thread_id": run_3}}).next == ()

    # 4. UUID-less /reject <reason> using active_run_id
    run_4 = _start_paused_run("Proposal Delta")
    uuidless_reject = bridge.handle_update(
        {
            "update_id": 204,
            "message": {
                "message_id": 4,
                "chat": {"id": 555000111},
                "text": "/reject Missing stop loss",
            },
        }
    )
    assert uuidless_reject["verdict_applied"] is True
    assert uuidless_reject["run_id"] == run_4
    assert ledger.get_board_packet(run_4).founder_verdict == "REJECTED"
    assert ledger.get_board_packet(run_4).founder_feedback == "Missing stop loss"


def test_postgres_ledger_sessions_rollups_and_pending_packets_sql() -> None:
    now = datetime.now(UTC)
    executed: list[tuple[str, Any]] = []
    fetchone_queue: list[Any] = [
        ("555000111", "run-sql-1", [{"role": "user", "content": "hi"}], now),
        ("2026-11-27",),
        None,
    ]
    fetchall_queue: list[list[Any]] = [
        [("7", 0.05), ("+1", 0.01)],
        [(now, "run-sql-1", "3", "Title", {"k": "v"}, "PASSED", "APPROVED", "PENDING", None)],
        [(42, "2026-11-27", "EOD_ROLLUP", {"summary": "All green"}, now)],
    ]

    class _Cursor:
        def fetchone(self) -> Any:
            return fetchone_queue.pop(0) if fetchone_queue else None

        def fetchall(self) -> list[Any]:
            return fetchall_queue.pop(0) if fetchall_queue else []

    class _Conn:
        def execute(self, sql: str, params: Any = None) -> _Cursor:
            executed.append((sql, params))
            return _Cursor()

    class _Pool:
        @contextmanager
        def connection(self):  # type: ignore[no-untyped-def]
            yield _Conn()

    repo = PostgresLedgerRepository(pool=_Pool(), settings=_offline_settings())  # type: ignore[arg-type]

    repo.upsert_luna_session(
        LunaTelegramSession(
            chat_id="555000111",
            active_run_id="run-sql-1",
            history=[{"role": "user", "content": "hi"}],
            updated_at=now,
        )
    )
    session = repo.get_luna_session("555000111")
    assert session is not None
    assert session.active_run_id == "run-sql-1"
    assert session.history == [{"role": "user", "content": "hi"}]

    assert repo.claim_telegram_alert("2026-11-27", "SOFT_CAP") is True
    assert repo.claim_telegram_alert("2026-11-27", "SOFT_CAP") is False

    breakdown = repo.get_daily_spend_breakdown_ist(date(2026, 11, 27))
    assert breakdown == {"7": 0.05, "+1": 0.01}

    pending = repo.list_pending_board_packets(limit=5)
    assert len(pending) == 1
    assert pending[0].run_id == "run-sql-1"

    repo.save_governance_rollup(
        GovernanceRollupRecord(
            ist_date="2026-11-27",
            rollup_type="EOD_ROLLUP",
            payload={"summary": "All green"},
            created_at=now,
        )
    )
    latest = repo.get_latest_governance_rollup(rollup_type="EOD_ROLLUP", ist_date="2026-11-27")
    assert latest is not None
    assert latest.id == 42
    assert latest.payload == {"summary": "All green"}


def test_ist_scheduler_reset_scrum_and_eod_rollup() -> None:
    settings = _offline_settings(telegram_founder_chat_id="555000111")
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.set_system_frozen(True, reason="Prior-day $4.00 hard cap")

    seat1_ceo = ScriptedSeatRunnable(
        lambda _m, _i: AIMessage(content="CEO must never be called in Daily Scrum")
    )
    seat7_ops = ScriptedSeatRunnable(
        lambda msgs, _idx: AIMessage(
            content=json.dumps(
                {
                    "seat_updates": {
                        "1": "Hallucinated CEO entry that must be stripped",
                        "2": "Active recall drills complete",
                        "3": "xdityx CI green",
                        "4": "XAUUSD session standby",
                        "5": "Batch backtest queued",
                        "6": "Blind QA ready",
                        "pool_fast": "Idle",
                        "pool_deep": "Idle",
                    },
                    "blockers": ["Awaiting Founder verdict on Task #002"],
                    "summary": (
                        "EOD summary for CEO & Luna"
                        if "End-of-Day" in str(msgs[0].content)
                        else "09:30 IST Daily Scrum complete for Seats #2-#6 + pool."
                    ),
                    "escalated": False,
                }
            ),
            usage_metadata={"input_tokens": 500, "output_tokens": 150, "total_tokens": 650},
        )
    )
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"1": seat1_ceo, "7": seat7_ops},
    )
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )
    fixed_ist = datetime(2026, 11, 27, 9, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
    scheduler = ISTGovernanceScheduler(
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
        now_fn=lambda: fixed_ist,
    )

    # 1. 00:00 IST reset clears system_frozen with zero LLM calls
    reset_res = scheduler.run_midnight_reset()
    assert reset_res["prior_frozen_cleared"] is True
    assert reset_res["system_frozen"] is False
    assert ledger.is_system_frozen() is False
    assert len(seat7_ops.calls) == 0
    assert len(seat1_ceo.calls) == 0
    latest_reset = ledger.get_latest_governance_rollup("MIDNIGHT_RESET", "2026-11-27")
    assert latest_reset is not None and latest_reset.payload["zero_spend"] is True

    # 2. 09:30 IST Daily Scrum invokes Seat #7 only and strictly excludes Seat #1
    scrum_res = scheduler.run_daily_scrum()
    assert scrum_res["halted"] is False
    assert scrum_res["excluded_seats"] == ["1"]
    assert "1" not in scrum_res["seat_updates"]
    for seat in ("2", "3", "4", "5", "6", "pool_fast", "pool_deep"):
        assert seat in scrum_res["seat_updates"]
    assert len(seat1_ceo.calls) == 0
    assert len(seat7_ops.calls) == 1
    assert date(2026, 11, 27) in ledger.scrum_rollups
    assert ledger.scrum_rollups[date(2026, 11, 27)].eod_ceo_brief == ""

    # 3. 18:00 IST EOD rollup compiles via Seat #7 and pushes to Telegram
    eod_res = scheduler.run_eod_rollup()
    assert eod_res["halted"] is False
    assert eod_res["telegram_sent"] is True
    assert len(seat7_ops.calls) == 2
    assert len(seat1_ceo.calls) == 0
    assert any(
        m == "sendMessage" and "18:00 IST EOD Rollup" in b["text"]
        for m, b in recorded_http
    )

    # 4. Frozen / hard-cap halt skips ALL LLM calls for Scrum and EOD
    ledger.set_system_frozen(True, reason="Hard cap hit")
    halted_scrum = scheduler.run_daily_scrum()
    halted_eod = scheduler.run_eod_rollup()
    assert halted_scrum["halted"] is True and halted_scrum["zero_spend"] is True
    assert halted_eod["halted"] is True and halted_eod["zero_spend"] is True
    assert "ZERO-SPEND LEDGER REPORT" in halted_eod["summary"]
    assert len(seat7_ops.calls) == 2  # No additional LLM calls
    assert len(seat1_ceo.calls) == 0


def test_fastapi_governance_endpoints_telegram_webhook_and_daemon_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_ist_daemon

    settings = _offline_settings(telegram_founder_chat_id="555000111")
    ledger = InMemoryLedgerRepository(settings=settings)
    overrides = _happy_graph_overrides()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)
    checkpointer = InMemorySaver()
    graph = compile_founding_core(checkpointer=checkpointer, router=router, settings=settings)

    updates_queue = [
        [
            {
                "update_id": 500,
                "message": {"message_id": 1, "chat": {"id": 555000111}, "text": "/status"},
            }
        ]
    ]
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        graph=graph,
        http_client=_make_mock_telegram_client(recorded_http, updates_queue=updates_queue),
    )
    ledger.set_telegram_bridge(bridge)
    scheduler = ISTGovernanceScheduler(
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
        now_fn=lambda: datetime(2026, 11, 27, 9, 30, tzinfo=ZoneInfo("Asia/Kolkata")),
    )

    app = create_app(
        settings=settings,
        ledger=ledger,
        router=router,
        checkpointer=checkpointer,
        telegram_bridge=bridge,
        scheduler=scheduler,
    )

    with TestClient(app) as client:
        assert client.post("/governance/reset").json()["status"] == "RESET_COMPLETE"
        scrum_json = client.post("/governance/scrum").json()
        assert scrum_json["rollup_type"] == "DAILY_SCRUM"
        eod_json = client.post("/governance/eod").json()
        assert eod_json["rollup_type"] == "EOD_ROLLUP"

        webhook_unauth = client.post(
            "/telegram/webhook",
            json={"update_id": 1, "message": {"chat": {"id": 123}, "text": "/status"}},
        )
        assert webhook_unauth.status_code == 200
        assert webhook_unauth.json()["authorized"] is False

        webhook_auth = client.post(
            "/telegram/webhook",
            json={"update_id": 2, "message": {"chat": {"id": 555000111}, "text": "/status"}},
        )
        assert webhook_auth.status_code == 200
        assert webhook_auth.json()["authorized"] is True
        assert webhook_auth.json()["action"] == "command:/status"

    # Daemon --once poll + bounded --daemon tick verification
    poll_out = run_ist_daemon.run_once(
        "poll",
        settings=settings,
        ledger=ledger,
        checkpointer=checkpointer,
        router=router,
        telegram_bridge=bridge,
        scheduler=scheduler,
    )
    assert poll_out["processed_count"] == 1
    assert poll_out["results"][0]["action"] == "command:/status"

    fresh_ledger = InMemoryLedgerRepository(settings=settings)
    fresh_router = SeatModelRouter(
        ledger=fresh_ledger,
        settings=settings,
        seat_overrides=_happy_graph_overrides(),
    )
    fresh_bridge = TelegramBridge(
        settings=settings,
        ledger=fresh_ledger,
        router=fresh_router,
        http_client=_make_mock_telegram_client(recorded_http),
    )
    ticks = run_ist_daemon.run_daemon(
        settings=settings,
        ledger=fresh_ledger,
        checkpointer=InMemorySaver(),
        router=fresh_router,
        telegram_bridge=fresh_bridge,
        now_fn=lambda: datetime(2026, 11, 27, 9, 31, tzinfo=ZoneInfo("Asia/Kolkata")),
        max_iterations=2,
        idle_sleep_seconds=0.0,
    )
    assert len(ticks) == 2
    assert ticks[0]["executed_jobs"] == ["DAILY_SCRUM"]
    assert ticks[1]["executed_jobs"] == []


def test_telegram_chunking_over_4096_chars_splits_safely_and_sends_all_chunks() -> None:
    from aurelia.telegram_bridge import TELEGRAM_CHUNK_LENGTH, chunk_telegram_text

    # Build a > 8200-char markdown/HTML message with paragraph & newline boundaries
    paragraphs = [
        f"Section {i}: " + ("XAU/USD analysis and executive summary. " * 20)
        for i in range(1, 14)
    ]
    long_text = "\n\n".join(paragraphs)
    assert len(long_text) > 4096

    chunks = chunk_telegram_text(long_text, max_chars=TELEGRAM_CHUNK_LENGTH)
    assert len(chunks) >= 3
    assert all(len(c) <= TELEGRAM_CHUNK_LENGTH for c in chunks)
    assert "Section 1:" in chunks[0]
    assert "Section 13:" in chunks[-1]

    recorded_http: list[tuple[str, dict[str, Any]]] = []
    settings = _offline_settings(telegram_founder_chat_id="555000111", telegram_enabled=True)
    ledger = InMemoryLedgerRepository(settings=settings)
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides=_happy_graph_overrides(),
    )
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )
    keyboard = {"inline_keyboard": [[{"text": "Status", "callback_data": "fastlane:status"}]]}
    bridge.send_message(long_text, reply_markup=keyboard, parse_mode="HTML")

    send_calls = [body for method, body in recorded_http if method == "sendMessage"]
    assert len(send_calls) == len(chunks)
    assert all(len(call["text"]) <= 3900 for call in send_calls)
    # Inline keyboard only attached to the last chunk
    assert all("reply_markup" not in call for call in send_calls[:-1])
    assert send_calls[-1]["reply_markup"] == keyboard


def test_telegram_bridge_retries_without_parse_mode_on_http_400_and_caps_text() -> None:
    recorded_calls: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        recorded_calls.append(body)
        if body.get("parse_mode"):
            return httpx.Response(
                400,
                json={"ok": False, "error_code": 400, "description": "Bad Request: can't parse"},
            )
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 77}})

    settings = _offline_settings(telegram_founder_chat_id="555000111", telegram_enabled=True)
    ledger = InMemoryLedgerRepository(settings=settings)
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides=_happy_graph_overrides(),
    )
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )

    alert_text = "Alert: metric_foo <100 triggered on exp/strat_bar"
    res = bridge.send_message(alert_text, parse_mode="HTML")
    assert res is not None and res["ok"] is True
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["parse_mode"] == "HTML"
    assert "parse_mode" not in recorded_calls[1]
    assert recorded_calls[1]["text"] == alert_text

    # Direct _post_bot_api also caps text at 4096 characters
    recorded_calls.clear()
    huge_text = "A" * 5000
    direct = bridge._post_bot_api(
        "sendMessage",
        {"chat_id": "555000111", "text": huge_text, "parse_mode": "HTML"},
    )
    assert direct is not None and direct["ok"] is True
    assert len(recorded_calls) == 2
    assert len(recorded_calls[0]["text"]) == 4096
    assert len(recorded_calls[1]["text"]) == 4096
    assert "parse_mode" not in recorded_calls[1]


def test_governance_and_telegram_tests_isolated_from_live_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aurelia.config import get_settings

    live_pg_guard = "PostgresLedgerRepository.from_dsn must not be called in offline tests"
    monkeypatch.setattr(
        PostgresLedgerRepository,
        "from_dsn",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError(live_pg_guard)),
    )

    assert "127.0.0.1:1/aurelia_test" in get_settings().database_url
    settings = _offline_settings(telegram_founder_chat_id="555000111")
    assert settings.database_url == "postgresql://offline:offline@127.0.0.1:1/aurelia_test"

    ledger = InMemoryLedgerRepository(settings=settings)
    overrides = _happy_graph_overrides()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides=overrides)
    checkpointer = InMemorySaver()
    graph = compile_founding_core(checkpointer=checkpointer, router=router, settings=settings)
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        graph=graph,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    run_id = str(uuid4())
    res = graph.invoke(
        {
            "run_id": run_id,
            "task_title": "Synthetic Briefing Isolation Check",
            "task_brief": "Ensure synthetic briefings stay in-memory only.",
            "origin_seat": "3",
        },
        config={"configurable": {"thread_id": run_id}},
    )
    briefing = res["__interrupt__"][0].value["briefing"]
    ledger.upsert_board_packet(
        BoardPacketRecord(
            run_id=run_id,
            origin_seat="3",
            title="Synthetic Briefing Isolation Check",
            payload={"luna_briefing": briefing},
            qa_status="PASSED",
            ceo_status="APPROVED",
            founder_verdict="PENDING",
        )
    )
    bridge.send_luna_briefing(run_id, "Synthetic Briefing Isolation Check", briefing)
    assert len(ledger.list_pending_board_packets()) == 1
    assert any(method == "sendMessage" for method, _ in recorded_http)
