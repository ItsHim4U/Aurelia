"""Tests for Nova verdict cards, inline callbacks, /audit_pending, and queue context."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessage

from aurelia.config import Settings
from aurelia.ledger import InMemoryLedgerRepository, PostgresLedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.telegram_bridge import TelegramBridge
from bot.luna_fast_lane import classify_intent, route_luna_message
from bot.telegram_cards import format_nova_verdict_card
from core.nova_gate import NovaVerdict, dispatch_nova_background
from core.seat_router import SeatConfig, SeatRouter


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
        "telegram_bot_token": "123456:offline-bot-token",
        "telegram_founder_chat_id": "555000111",
        "telegram_enabled": True,
        "ist_timezone": "Asia/Kolkata",
        "luna_max_history_turns": 8,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_mock_telegram_client(
    recorded_calls: list[tuple[str, dict[str, Any]]],
) -> httpx.Client:
    def _handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded_calls.append((method, body))
        return httpx.Response(
            200,
            json={"ok": True, "result": {"message_id": len(recorded_calls)}},
        )

    return httpx.Client(transport=httpx.MockTransport(_handler))


class _CountingRunnable:
    def __init__(self, reply_text: str = "• Task 643e149d is queued for Nova audit.") -> None:
        self.calls: list[list[Any]] = []
        self._reply_text = reply_text

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(
            content=self._reply_text,
            usage_metadata={"input_tokens": 100, "output_tokens": 30, "total_tokens": 130},
        )


def _seed_task_and_audit(
    ledger: InMemoryLedgerRepository,
    *,
    verdict: str = "counter",
    counter_proposal: str | None = "Run 100-trade single-worker XAU backtest",
    task_status: str = "awaiting_approval",
) -> tuple[str, str]:
    task = ledger.insert_luna_task(
        user_prompt="Run parallel multi-model XAU backtest",
        intent_lane="task_intake",
        target_seat="#4",
        status=task_status,
        metadata={"chat_id": "555000111"},
    )
    task_id = str(task["task_id"])
    audit_id = str(uuid4())
    ledger.nova_audits.append(
        {
            "audit_id": audit_id,
            "task_id": task_id,
            "persona_used": "Nova",
            "model_used": "qwen-3.8-max-prime",
            "is_standby": False,
            "verdict": verdict,
            "risk_flags": ["ram_ceiling_2gb"],
            "blunt_reason": "Parallel workers exceed 2 GiB RAM ceiling on t3.small.",
            "counter_proposal": counter_proposal,
            "action_plan": ["Step 1", "Step 2", "Step 3"],
            "latency_ms": 210,
            "cost_usd": 0.0021,
        }
    )
    return task_id, audit_id


def test_format_nova_verdict_card_greenlit_veto_counter_and_atlas_standby() -> None:
    greenlit = NovaVerdict(
        audit_id="aud-green-1",
        task_id="task-1",
        persona_used="Nova",
        model_used="qwen-3.8-max-prime",
        is_standby=False,
        badge="",
        verdict="greenlit",
        risk_flags=[],
        blunt_reason="Clean single-worker scope.",
        counter_proposal=None,
        action_plan=["Validate data", "Run single worker", "Log metrics"],
        latency_ms=145,
        cost_usd=0.0015,
        task_status="awaiting_approval",
    )
    text, markup = format_nova_verdict_card(greenlit)
    lines = text.splitlines()
    assert lines[0] == "<b>🌙 Luna → 🛠️ Nova Audit</b>"
    assert len(lines) <= 6
    assert "• Validate data" in text
    assert lines[-1] == "<code>145ms | $0.0015 | nova | qwen-3.8-max-prime</code>"
    buttons = [btn for row in markup["inline_keyboard"] for btn in row]
    assert [b["callback_data"] for b in buttons] == [
        "nova:approve:aud-green-1",
        "nova:kill:aud-green-1",
    ]

    atlas_counter = NovaVerdict(
        audit_id="aud-atlas-2",
        task_id="task-2",
        persona_used="Atlas",
        model_used="deepseek-v4-pro",
        is_standby=True,
        badge="[Standby: Atlas]",
        verdict="counter",
        risk_flags=["scope_creep"],
        blunt_reason="Too many moving parts for 1-round MVP.",
        counter_proposal="Ship single-file smoke test first.",
        action_plan=[],
        latency_ms=320,
        cost_usd=0.0018,
        task_status="vetoed",
    )
    c_text, c_markup = format_nova_verdict_card(atlas_counter)
    c_lines = c_text.splitlines()
    assert c_lines[0] == "<b>🌙 Luna → 🛠️ [Standby: Atlas] Audit</b>"
    assert len(c_lines) <= 6
    assert "🛑 <b>Verdict:</b> COUNTER" in c_text
    assert "• <b>Trap:</b> Too many moving parts for 1-round MVP." in c_text
    assert "• <b>Counter:</b> Ship single-file smoke test first." in c_text
    c_buttons = [btn for row in c_markup["inline_keyboard"] for btn in row]
    assert [b["callback_data"] for b in c_buttons] == [
        "nova:kill:aud-atlas-2",
        "nova:counter:aud-atlas-2",
        "nova:override:aud-atlas-2",
    ]

    veto_no_counter = NovaVerdict(
        audit_id="aud-veto-3",
        task_id="task-3",
        persona_used="Nova",
        model_used="qwen-3.8-max-prime",
        is_standby=False,
        badge="",
        verdict="veto",
        risk_flags=["under_sampled"],
        blunt_reason="Under 100 trades.",
        counter_proposal=None,
        action_plan=[],
        latency_ms=110,
        cost_usd=0.0010,
        task_status="vetoed",
    )
    v_text, v_markup = format_nova_verdict_card(veto_no_counter)
    assert "• <b>Counter:</b>" not in v_text
    v_buttons = [btn for row in v_markup["inline_keyboard"] for btn in row]
    assert [b["callback_data"] for b in v_buttons] == [
        "nova:kill:aud-veto-3",
        "nova:override:aud-veto-3",
    ]


def test_nova_callbacks_kill_counter_override_approve_transitions() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=SeatModelRouter(ledger=ledger, settings=settings),
        http_client=_make_mock_telegram_client(recorded_http),
    )

    # 1. nova:kill:{audit_id} -> vetoed
    task_kill, audit_kill = _seed_task_and_audit(ledger, verdict="veto", counter_proposal=None)
    res_kill = bridge.handle_update(
        {
            "update_id": 10,
            "callback_query": {
                "id": "cq-kill",
                "from": {"id": 555000111},
                "message": {
                    "message_id": 101,
                    "chat": {"id": 555000111},
                    "text": (
                        "🌙 Luna → 🛠️ Nova Audit\n🛑 Verdict: VETO\n"
                        "110ms | $0.0010 | nova | qwen"
                    ),
                },
                "data": f"nova:kill:{audit_kill}",
            },
        }
    )
    assert res_kill["action"] == "nova:kill"
    assert res_kill["task_status"] == "vetoed"
    assert ledger.luna_tasks[0]["status"] == "vetoed"
    edit_method, edit_payload = recorded_http[-1]
    assert edit_method == "editMessageText"
    assert edit_payload["message_id"] == 101
    assert edit_payload["text"].endswith("❌ Killed by Founder")

    # 2. nova:counter:{audit_id} -> updates prompt/metadata + status='approved'
    task_cnt, audit_cnt = _seed_task_and_audit(
        ledger,
        verdict="counter",
        counter_proposal="Run lean 100-trade XAU test",
        task_status="vetoed",
    )
    res_cnt = bridge.handle_update(
        {
            "update_id": 11,
            "callback_query": {
                "id": "cq-counter",
                "from": {"id": 555000111},
                "message": {
                    "message_id": 102,
                    "chat": {"id": 555000111},
                    "text": (
                        "🌙 Luna → 🛠️ Nova Audit\n🛑 Verdict: COUNTER\n"
                        "210ms | $0.0021 | nova | qwen"
                    ),
                },
                "data": f"nova:counter:{audit_cnt}",
            },
        }
    )
    assert res_cnt["action"] == "nova:counter"
    assert res_cnt["task_status"] == "approved"
    cnt_row = next(t for t in ledger.luna_tasks if t["task_id"] == task_cnt)
    assert cnt_row["status"] == "approved"
    assert cnt_row["user_prompt"] == "Run lean 100-trade XAU test"
    assert cnt_row["metadata"]["counter_proposal"] == "Run lean 100-trade XAU test"
    assert recorded_http[-1][0] == "editMessageText"
    assert recorded_http[-1][1]["text"].endswith("🔧 Lean Counter Approved")

    # 3. nova:override:{audit_id} -> inserts founder_overrides + status='overridden'
    task_ovr, audit_ovr = _seed_task_and_audit(ledger, verdict="veto", task_status="vetoed")
    res_ovr = bridge.handle_update(
        {
            "update_id": 12,
            "callback_query": {
                "id": "cq-override",
                "from": {"id": 555000111},
                "message": {
                    "message_id": 103,
                    "chat": {"id": 555000111},
                    "text": (
                        "🌙 Luna → 🛠️ Nova Audit\n🛑 Verdict: VETO\n"
                        "150ms | $0.0015 | nova | qwen"
                    ),
                },
                "data": f"nova:override:{audit_ovr}",
            },
        }
    )
    assert res_ovr["action"] == "nova:override"
    assert res_ovr["task_status"] == "overridden"
    ovr_row = next(t for t in ledger.luna_tasks if t["task_id"] == task_ovr)
    assert ovr_row["status"] == "overridden"
    assert len(ledger.founder_overrides) == 1
    assert ledger.founder_overrides[0]["task_id"] == task_ovr
    assert ledger.founder_overrides[0]["audit_id"] == audit_ovr
    assert ledger.founder_overrides[0]["nova_verdict"] == "veto"
    assert ledger.founder_overrides[0]["outcome_status"] == "pending"
    assert recorded_http[-1][0] == "editMessageText"
    assert recorded_http[-1][1]["text"].endswith("⚡ Founder Override Logged")

    # 4. nova:approve:{audit_id} -> status='approved'
    task_app, audit_app = _seed_task_and_audit(
        ledger,
        verdict="greenlit",
        task_status="awaiting_approval",
    )
    res_app = bridge.handle_update(
        {
            "update_id": 13,
            "callback_query": {
                "id": "cq-approve",
                "from": {"id": 555000111},
                "message": {
                    "message_id": 104,
                    "chat": {"id": 555000111},
                    "text": "🌙 Luna → 🛠️ Nova Audit\n• Step 1\n120ms | $0.0012 | nova | qwen",
                },
                "data": f"nova:approve:{audit_app}",
            },
        }
    )
    assert res_app["action"] == "nova:approve"
    assert res_app["task_status"] == "approved"
    app_row = next(t for t in ledger.luna_tasks if t["task_id"] == task_app)
    assert app_row["status"] == "approved"
    assert recorded_http[-1][0] == "editMessageText"
    assert recorded_http[-1][1]["text"].endswith("✅ Greenlit & Approved")


def test_postgres_founder_overrides_and_open_tasks_sql() -> None:
    executed: list[tuple[str, Any]] = []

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
            executed.append((" ".join(sql.split()), params))
            if "INSERT INTO founder_overrides" in sql:
                return _FakeCursor(
                    row=(
                        "ovr-1",
                        params[0],
                        params[1],
                        params[2],
                        params[3],
                        params[4],
                        datetime.now(UTC),
                    )
                )
            if "WHERE status NOT IN ('done', 'vetoed')" in sql:
                return _FakeCursor(
                    rows=[
                        (
                            "643e149d-1111-4111-8111-111111111111",
                            "run xau backtest",
                            "task_intake",
                            "#4",
                            "queued",
                            {},
                            datetime.now(UTC),
                            datetime.now(UTC),
                        )
                    ]
                )
            return _FakeCursor()

    class _FakePool:
        @contextmanager
        def connection(self):  # type: ignore[no-untyped-def]
            yield _FakeConn()

    pg = PostgresLedgerRepository(pool=_FakePool(), settings=_offline_settings())  # type: ignore[arg-type]
    ovr = pg.insert_founder_override(
        task_id="643e149d-1111-4111-8111-111111111111",
        audit_id="aud-1",
        nova_verdict="veto",
        notes="Founder override",
    )
    assert ovr["override_id"] == "ovr-1"
    assert ovr["nova_verdict"] == "veto"
    assert any("INSERT INTO founder_overrides" in q for q, _ in executed)

    open_tasks = pg.list_open_luna_tasks(limit=5)
    assert len(open_tasks) == 1
    assert open_tasks[0]["task_id"].startswith("643e149d")
    assert any("status NOT IN ('done', 'vetoed')" in q for q, _ in executed)


def test_audit_pending_and_background_delivery_send_verdict_cards() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.luna_tasks.append(
        {
            "task_id": "643e149d-0000-4000-8000-000000000001",
            "user_prompt": "run xau backtest with 1:4",
            "intent_lane": "task_intake",
            "target_seat": "#4",
            "status": "queued",
            "metadata": {"chat_id": "555000111"},
            "created_at": datetime.now(UTC),
            "updated_at": datetime.now(UTC),
        }
    )

    nova_cfg = SeatConfig(
        seat_id="1",
        role="Principal Engineer",
        pod="architecture",
        primary_name="Nova",
        primary_model="qwen-3.8-max-prime",
        standby_name="Atlas",
        standby_model="deepseek-v4-pro",
        standby_badge="[Standby: Atlas]",
        daily_cap_usd=0.50,
        is_active=True,
    )

    def _nova_http(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "counter",
                                    "risk_flags": ["sample_size"],
                                    "blunt_reason": "Need >= 100 trades.",
                                    "counter_proposal": "Run 120-trade single-worker XAU backtest.",
                                    "action_plan": ["Run 120 trades"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 50},
            },
        )

    recorded_http: list[tuple[str, dict[str, Any]]] = []
    async_client = httpx.AsyncClient(transport=httpx.MockTransport(_nova_http))
    try:
        seat_router = SeatRouter(
            settings=settings,
            http_client=async_client,
            seat_loader=lambda: [nova_cfg],
            spend_loader=lambda _sid: 0.0,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        bridge = TelegramBridge(
            settings=settings,
            ledger=ledger,
            router=SeatModelRouter(ledger=ledger, settings=settings),
            http_client=_make_mock_telegram_client(recorded_http),
        )
        bridge.seat_router = seat_router  # type: ignore[attr-defined]

        res = bridge.handle_update(
            {
                "update_id": 20,
                "message": {"message_id": 20, "chat": {"id": 555000111}, "text": "/audit_pending"},
            }
        )
        assert res["action"] == "command:/audit_pending"
        assert res["audited_count"] == 1
        assert recorded_http[0][0] == "sendChatAction"
        send_msgs = [(m, p) for m, p in recorded_http if m == "sendMessage"]
        assert len(send_msgs) == 1
        method, payload = send_msgs[0]
        assert method == "sendMessage"
        assert payload["chat_id"] == "555000111"
        assert payload["parse_mode"] == "HTML"
        assert "<b>🌙 Luna → 🛠️ Nova Audit</b>" in payload["text"]
        assert "🛑 <b>Verdict:</b> COUNTER" in payload["text"]
        assert "🔧 Run Lean Counter" in json.dumps(payload["reply_markup"])

        # Also verify background task_intake handoff invokes on_verdict delivery
        async def _test_bg() -> None:
            task_row = ledger.insert_luna_task(
                user_prompt="build single script",
                intent_lane="task_intake",
                target_seat="#3",
                status="queued",
                metadata={"chat_id": "555000111"},
            )
            bg_task = dispatch_nova_background(
                task_row,
                ledger=ledger,
                seat_router=seat_router,
                on_verdict=lambda v: bridge.send_nova_verdict_card(v, chat_id="555000111"),
            )
            assert isinstance(bg_task, asyncio.Task)
            await bg_task

        asyncio.run(_test_bg())
        assert len(recorded_http) == 2
        assert recorded_http[-1][0] == "sendMessage"
        assert recorded_http[-1][1]["chat_id"] == "555000111"
    finally:
        asyncio.run(async_client.aclose())


def test_question_routes_to_chat_with_open_luna_tasks_context() -> None:
    assert classify_intent("Why is the task queued?") == "chat"
    assert classify_intent("What tasks are pending?") == "chat"
    assert classify_intent("How many tasks are in the queue?") == "chat"
    assert classify_intent("Explain the queued job") == "chat"
    assert classify_intent("Which seat owns the backtest") == "chat"
    assert classify_intent("Is anything running?") == "chat"

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.luna_tasks.append(
        {
            "task_id": "643e149d-1234-4111-8111-111111111111",
            "user_prompt": "run xau backtest",
            "intent_lane": "task_intake",
            "target_seat": "#4",
            "status": "queued",
            "metadata": {},
            "created_at": datetime.now(UTC),
            "updated_at": datetime.now(UTC),
        }
    )
    ledger.luna_tasks.append(
        {
            "task_id": "done1111-1234-4111-8111-111111111111",
            "user_prompt": "old finished task",
            "intent_lane": "task_intake",
            "target_seat": "#3",
            "status": "done",
            "metadata": {},
            "created_at": datetime.now(UTC),
            "updated_at": datetime.now(UTC),
        }
    )

    fake_luna = _CountingRunnable("• Task 643e149d is queued for Seat #4.")
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})
    res = route_luna_message(
        chat_id="555000111",
        text="Why is the task queued?",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert res.intent == "chat"
    assert res.llm_invoked is True
    assert len(fake_luna.calls) == 1
    prompt_blob = "\n".join(str(m.content) for m in fake_luna.calls[0])
    assert "643e149d" in prompt_blob
    assert "run xau backtest" in prompt_blob
    assert "queued" in prompt_blob
    assert "#4" in prompt_blob
    assert "old finished task" not in prompt_blob
