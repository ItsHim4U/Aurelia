"""Offline integration tests for Luna's < 1.5s Fast-Lane Router and HTML Telegram cards."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
from langchain_core.messages import AIMessage

from aurelia.config import Settings
from aurelia.ledger import (
    IST_TZ,
    InMemoryLedgerRepository,
    PostgresLedgerRepository,
    SpendEntry,
)
from aurelia.models import SeatModelRouter
from aurelia.telegram_bridge import TelegramBridge
from bot.luna_fast_lane import (
    classify_intent,
    clear_chat_buffer,
    clear_pending_proposal,
    get_chat_buffer,
    get_pending_proposal,
    route_luna_message,
)
from bot.telegram_cards import format_luna_card
from core.seat_router import SeatConfig, SeatResponse, SeatRouter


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
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(recorded_calls)}})

    return httpx.Client(transport=httpx.MockTransport(_handler))


class _CountingRunnable:
    def __init__(self, reply_text: str = "• Grounded reply ready.") -> None:
        self.calls: list[list[Any]] = []
        self._reply_text = reply_text

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(
            content=self._reply_text,
            usage_metadata={"input_tokens": 120, "output_tokens": 40, "total_tokens": 160},
        )


def test_classify_intent_slash_fast_path_only() -> None:
    clear_chat_buffer()
    assert classify_intent("/status") == "status"
    assert classify_intent("/queue") == "status"
    assert classify_intent("/shadow") == "status"
    assert classify_intent("/status@AureliaBot") == "status"

    # Natural language queries (even with status/task keywords) route to semantic LLM chat
    assert classify_intent("status") == "chat"
    assert classify_intent("seats health") == "chat"
    assert classify_intent("check queue") == "chat"
    assert classify_intent("What is our spend and budget today?") == "chat"
    assert classify_intent("How many tasks are in the queue?") == "chat"
    assert classify_intent("run xau backtest with 1:4") == "chat"
    assert classify_intent("Ping Red Team, not #4") == "chat"
    assert classify_intent("Explain the spread clause") == "chat"


def test_format_luna_card_html_and_standby_header() -> None:
    luna_resp = SeatResponse(
        text="ok",
        seat_id="+1",
        persona_name="Luna",
        model_id="gpt-5.6-luna",
        is_standby=False,
        badge="",
        latency_ms=142,
        cost_usd=0.0012,
    )
    card = format_luna_card(
        luna_resp,
        "**Spend** is `nominal` & <safe>\n- Line 2\n- Line 3\n- Line 4\n- Line 5",
        "luna | gpt-5.6-luna",
    )
    lines = card.splitlines()
    assert lines[0] == "<b>🌙 Luna</b>"
    assert len(lines) <= 6
    assert "<b>Spend</b>" in card
    assert "<code>nominal</code>" in card
    assert "&lt;safe&gt;" in card
    assert "**" not in card
    assert lines[-1] == "<code>142ms | $0.0012 | luna | gpt-5.6-luna</code>"

    pixie_resp = SeatResponse(
        text="ok",
        seat_id="+1",
        persona_name="Pixie",
        model_id="deepseek-v4-flash",
        is_standby=True,
        badge="[Standby: Pixie]",
        latency_ms=310,
        cost_usd=0.0005,
    )
    pixie_card = format_luna_card(pixie_resp, "• Failover active.", "pixie | deepseek-v4-flash")
    assert pixie_card.startswith("<b>✨ [Standby: Pixie]</b>\n")
    assert "<code>310ms | $0.0005 | pixie | deepseek-v4-flash</code>" in pixie_card


def test_telegram_fast_lane_slash_commands_and_two_step_confirm_zero_llm() -> None:
    clear_chat_buffer()
    clear_pending_proposal("555000111")
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.record_spend(
        SpendEntry(
            seat_id="4",
            role_name="XAU Desk Lead",
            model_name="gpt-6.2-sol",
            run_id="run-1",
            input_tokens=1000,
            output_tokens=200,
            cached_tokens=0,
            cost_usd=0.015,
            created_at=datetime.now(IST_TZ).astimezone(UTC),
        )
    )
    fake_luna = _CountingRunnable()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    status_res = bridge.handle_update(
        {
            "update_id": 1,
            "message": {"message_id": 1, "chat": {"id": 555000111}, "text": "/status"},
        }
    )
    assert status_res["action"] == "command:/status"
    assert status_res["llm_invoked"] is False
    assert "$0.0150" in status_res["reply"]

    queue_res = bridge.handle_update(
        {
            "update_id": 2,
            "message": {"message_id": 2, "chat": {"id": 555000111}, "text": "/queue"},
        }
    )
    assert queue_res["action"] == "command:/queue"
    assert queue_res["llm_invoked"] is False

    shadow_res = bridge.handle_update(
        {
            "update_id": 3,
            "message": {"message_id": 3, "chat": {"id": 555000111}, "text": "/shadow"},
        }
    )
    assert shadow_res["action"] == "command:/shadow"
    assert shadow_res["llm_invoked"] is False
    assert len(fake_luna.calls) == 0

    send_msgs = [payload for method, payload in recorded_http if method == "sendMessage"]
    assert len(send_msgs) == 3
    assert send_msgs[1].get("parse_mode") == "HTML"
    assert send_msgs[2].get("parse_mode") == "HTML"

    direct_status = route_luna_message(
        chat_id="555000111",
        text="/status",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert direct_status.intent == "status"
    assert direct_status.llm_invoked is False
    assert "$0.0150" in direct_status.html_text


def test_telegram_fast_lane_chat_loads_history_and_memory_and_logs_metrics() -> None:
    clear_chat_buffer()
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.upsert_luna_memory("constraint", "risk_cap", "Max 0.5% per XAU trade")
    for idx in range(7):
        ledger.append_luna_chat_log(555000111, "user", f"Prior user turn {idx}")
        ledger.append_luna_chat_log(555000111, "assistant", f"Prior assistant turn {idx}")

    fake_luna = _CountingRunnable("• Risk cap is 0.5% per XAU trade.")
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    chat_res = bridge.handle_update(
        {
            "update_id": 3,
            "message": {
                "message_id": 3,
                "chat": {"id": 555000111},
                "text": "Remind me of our risk cap.",
            },
        }
    )
    assert chat_res["intent"] == "chat"
    assert chat_res["llm_invoked"] is True
    assert chat_res["reply"].startswith("<b>🌙 Luna</b>")
    assert len(fake_luna.calls) == 1

    prompt_blob = "\n".join(str(m.content) for m in fake_luna.calls[0])
    assert "Max 0.5% per XAU trade" in prompt_blob
    assert "Prior user turn 6" in prompt_blob
    assert "Prior user turn 0" not in prompt_blob
    assert "Never trigger or suggest automatic web searches" in prompt_blob

    # Turn metrics saved to luna_chat_log
    assert len(ledger.luna_chat_logs) == 16
    last_log = ledger.luna_chat_logs[-1]
    assert last_log["role"] == "assistant"
    assert last_log["persona_used"] == "Luna"
    assert last_log["is_standby"] is False
    assert last_log["latency_ms"] >= 1

    assert recorded_http[-1][1]["parse_mode"] == "HTML"
    assert "inline_keyboard" in recorded_http[-1][1]["reply_markup"]


def test_standby_test_command_and_existing_slash_commands() -> None:
    settings = _offline_settings(roster_profile="goat_m1")
    ledger = InMemoryLedgerRepository(settings=settings)
    fallback_pixie = _CountingRunnable("• Pixie standby online and verified.")
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        fallback_overrides={"+1": fallback_pixie},
    )
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    standby_res = bridge.handle_update(
        {
            "update_id": 4,
            "message": {"message_id": 4, "chat": {"id": 555000111}, "text": "/standby_test"},
        }
    )
    assert standby_res["action"] == "command:/standby_test"
    assert standby_res["is_standby"] is True
    assert standby_res["reply"].startswith("<b>✨ [Standby: Pixie]</b>")
    assert recorded_http[-1][1]["parse_mode"] == "HTML"
    assert len(fallback_pixie.calls) == 1

    # Verify /backtest still works untouched
    backtest_res = bridge.handle_update(
        {
            "update_id": 5,
            "message": {"message_id": 5, "chat": {"id": 555000111}, "text": "/backtest 42 20"},
        }
    )
    assert backtest_res["action"] == "command:/backtest"
    assert backtest_res["status"] in {"PROMOTED", "COMPLETED"}


def test_postgres_ledger_fast_lane_tables_sql() -> None:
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
            executed.append((sql, params))
            if "INSERT INTO luna_tasks" in sql:
                return _FakeCursor(
                    row=(
                        "11111111-1111-4111-8111-111111111111",
                        params[0],
                        params[1],
                        params[2],
                        params[3],
                        {},
                        datetime.now(UTC),
                        datetime.now(UTC),
                    )
                )
            if "FROM luna_tasks" in sql:
                return _FakeCursor(rows=[("queued", 2), ("done", 3)])
            if "FROM luna_chat_log" in sql:
                return _FakeCursor(
                    rows=[
                        (
                            10,
                            555,
                            "user",
                            "Luna",
                            False,
                            "hi",
                            15,
                            0.0001,
                            datetime.now(UTC),
                        )
                    ]
                )
            if "FROM luna_memory" in sql:
                return _FakeCursor(rows=[(1, "constraint", "k1", "v1", datetime.now(UTC))])
            return _FakeCursor()

    class _FakePool:
        @contextmanager
        def connection(self):  # type: ignore[no-untyped-def]
            yield _FakeConn()

    pg = PostgresLedgerRepository(pool=_FakePool(), settings=_offline_settings())  # type: ignore[arg-type]
    task = pg.insert_luna_task("run xau backtest", "task_intake", "#4")
    assert task["target_seat"] == "#4"
    assert task["user_prompt"] == "run xau backtest"
    assert task["intent_lane"] == "task_intake"
    assert task["task_id"] == "11111111-1111-4111-8111-111111111111"
    counts = pg.get_luna_task_counts()
    assert counts["queued"] == 2
    assert counts["total"] == 5
    pg.append_luna_chat_log(555, "user", "hi", persona_used="Luna", is_standby=False, latency_ms=15)
    logs = pg.get_recent_luna_chat_log(555, limit=12)
    assert len(logs) == 1
    assert logs[0]["persona_used"] == "Luna"
    pg.upsert_luna_memory("constraint", "k1", "v1")
    mems = pg.get_luna_memories()
    assert mems[0]["category"] == "constraint"
    assert mems[0]["key"] == "k1"
    assert mems[0]["value"] == "v1"

    # Also verify route_luna_message direct call on explicit /queue
    res = route_luna_message(
        chat_id="555",
        text="/queue",
        ledger=InMemoryLedgerRepository(settings=_offline_settings()),
        router=SeatModelRouter(
            ledger=InMemoryLedgerRepository(settings=_offline_settings()),
            settings=_offline_settings(),
        ),
        settings=_offline_settings(),
    )
    assert res.intent == "status"
    assert res.llm_invoked is False


def test_fast_lane_with_core_seat_router_and_standby_failover() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.upsert_luna_memory("hardware", "hardware_limit", "t3.small (2 vCPU, 2 GiB RAM)")

    seat_cfg = SeatConfig(
        seat_id="+1",
        role="Chief of Staff",
        pod="front_office",
        primary_name="Luna",
        primary_model="gpt-5.6-luna",
        standby_name="Pixie",
        standby_model="deepseek-v4-flash",
        standby_badge="[Standby: Pixie]",
        daily_cap_usd=0.25,
        is_active=True,
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["model"] == "gpt-5.6-luna":
            raise httpx.ReadTimeout("Primary timeout")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "• Pixie standby active on t3.small."}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 60},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    async_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        seat_router = SeatRouter(
            settings=settings,
            http_client=async_client,
            seat_loader=lambda: [seat_cfg],
            spend_loader=lambda _sid: 0.01,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        res = route_luna_message(
            chat_id="555000111",
            text="What hardware are we running on?",
            ledger=ledger,
            router=seat_router,
            settings=settings,
        )
    finally:
        client.close()

    assert res.intent == "chat"
    assert res.llm_invoked is True
    assert res.seat_response.is_standby is True
    assert res.seat_response.persona_name == "Pixie"
    assert res.seat_response.model_id == "deepseek-v4-flash"
    assert res.seat_response.badge == "[Standby: Pixie]"
    assert res.html_text.startswith("<b>✨ [Standby: Pixie]</b>")
    assert ledger.luna_chat_logs[-1]["persona_used"] == "Pixie"
    assert ledger.luna_chat_logs[-1]["is_standby"] is True


def test_luna_reasoning_effort_and_max_tokens_budget() -> None:
    from aurelia.config import SeatSpec
    from aurelia.models import DEFAULT_LUNA_MAX_TOKENS, build_seat_model

    assert DEFAULT_LUNA_MAX_TOKENS >= 4096
    assert DEFAULT_LUNA_MAX_TOKENS == 4096
    settings = _offline_settings(goat_api_key="test-goat-key")
    assert settings.luna_max_tokens == 4096
    luna_spec = SeatSpec(
        seat_id="+1",
        role_name="Chief of Staff",
        model_name="gpt-6-luna",
        provider="goat",
        protocol="openai",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
    )
    model = build_seat_model(luna_spec, settings)
    assert getattr(model, "max_tokens", None) == 4096
    assert getattr(model, "reasoning_effort", None) == "medium"

    custom_settings = _offline_settings(goat_api_key="test-goat-key", luna_max_tokens=6144)
    custom_model = build_seat_model(luna_spec, custom_settings)
    assert getattr(custom_model, "max_tokens", None) == 6144

    # Also verify core.seat_router.SeatRouter sends reasoning_effort="medium" and max_tokens=4096
    captured_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "• Grounded reply."}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    seat_cfg = SeatConfig(
        seat_id="+1",
        role="Chief of Staff",
        pod="front_office",
        primary_name="Luna",
        primary_model="gpt-6-luna",
        daily_cap_usd=0.25,
        is_active=True,
    )
    async_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    seat_router = SeatRouter(
        settings=settings,
        http_client=async_client,
        seat_loader=lambda: [seat_cfg],
        spend_loader=lambda _sid: 0.0,
        api_base_url="https://mock.goat.local/v1",
        api_key="test-key",
    )
    import asyncio

    asyncio.run(seat_router.invoke_seat("+1", [{"role": "user", "content": "check"}]))
    assert captured_payloads[0]["reasoning_effort"] == "medium"
    assert captured_payloads[0]["max_tokens"] == 4096


def test_casual_greetings_fast_path_under_50ms_zero_db_zero_llm() -> None:
    import time

    from bot.luna_fast_lane import clear_pending_proposal

    clear_pending_proposal("555000111")
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    fake_luna = _CountingRunnable()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})

    for phrase in ("hi", "great", "ok", "thanks!", "Got it."):
        start = time.perf_counter()
        res = route_luna_message(
            chat_id="555000111",
            text=phrase,
            ledger=ledger,
            router=router,
            settings=settings,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert res.llm_invoked is False
        assert res.action == "fast_lane:casual_ack"
        assert elapsed_ms < 50.0

    assert len(fake_luna.calls) == 0
    assert len(ledger.luna_tasks) == 0
    assert len(ledger.luna_chat_logs) == 0


def test_send_chat_action_typing_fires_on_incoming_messages() -> None:
    from bot.luna_fast_lane import clear_pending_proposal

    clear_pending_proposal("555000111")
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    fake_luna = _CountingRunnable()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_mock_telegram_client(recorded_http),
    )

    bridge.handle_update(
        {
            "update_id": 100,
            "message": {"message_id": 100, "chat": {"id": 555000111}, "text": "hi"},
        }
    )
    assert recorded_http[0][0] == "sendChatAction"
    assert recorded_http[0][1] == {"chat_id": "555000111", "action": "typing"}
    assert recorded_http[1][0] == "sendMessage"

    recorded_http.clear()
    q_res = bridge.handle_update(
        {
            "update_id": 101,
            "message": {"message_id": 101, "chat": {"id": 555000111}, "text": "/queue"},
        }
    )
    assert q_res["action"] == "command:/queue"
    assert q_res["llm_invoked"] is False
    assert recorded_http[0][0] == "sendChatAction"
    assert recorded_http[1][0] == "sendMessage"


def test_org_state_injection_shadow_candidates_pod_failures_and_seat_attribution() -> None:
    from bot.luna_fast_lane import build_luna_org_context, clear_pending_proposal

    clear_pending_proposal("555000111")

    class _MockCursor:
        def __init__(self, rows: list[Any]) -> None:
            self._rows = rows

        def fetchall(self) -> list[Any]:
            return self._rows

    class _MockConn:
        def execute(self, sql: str, params: Any = None) -> _MockCursor:
            del params
            if "FROM paper_candidates" in sql and "shadow_paused = TRUE" in sql:
                return _MockCursor(
                    [
                        (
                            "cand2222-0000-0000-0000-000000000002",
                            "task2222-0000-0000-0000-000000000002",
                            "london_breakout",
                            "5m",
                            {"archetype": "london_breakout", "rr_target": 1.8},
                            True,
                        )
                    ]
                )
            if "FROM paper_candidates" in sql and "promoted_at, shadow_paused" in sql:
                return _MockCursor(
                    [
                        (
                            "cand1111-0000-0000-0000-000000000001",
                            "task1111-0000-0000-0000-000000000001",
                            "asian_breakout",
                            "5m",
                            {"archetype": "asian_breakout", "rr_target": 2.0},
                            "Clean Asian range",
                            "promoted",
                            None,
                            False,
                        ),
                        (
                            "cand2222-0000-0000-0000-000000000002",
                            "task2222-0000-0000-0000-000000000002",
                            "london_breakout",
                            "5m",
                            {"archetype": "london_breakout", "rr_target": 1.8},
                            None,
                            "promoted",
                            None,
                            True,
                        ),
                    ]
                )
            if "FROM paper_candidates" in sql:
                return _MockCursor(
                    [
                        (
                            "cand1111-0000-0000-0000-000000000001",
                            "task1111-0000-0000-0000-000000000001",
                            None,
                            None,
                            "asian_breakout",
                            "5m",
                            {"archetype": "asian_breakout", "rr_target": 2.0},
                            None,
                            "promoted",
                            None,
                            None,
                            False,
                        )
                    ]
                )
            if "FROM paper_trades" in sql:
                return _MockCursor([])
            if "FROM luna_tasks t" in sql:
                return _MockCursor(
                    [
                        (
                            "fail9999-0000-0000-0000-000000000009",
                            "#4",
                            "blocked",
                            "run xau backtest",
                            None,
                            "greenlit",
                            "ok",
                            "#5",
                            "asian_breakout",
                            "ran fallback",
                            {"fallback_reason": "missing_data_window"},
                            False,
                            ["Profit factor < 1.2"],
                            "Overfit to Q1",
                        )
                    ]
                )
            return _MockCursor([])

    class _MockPool:
        @contextmanager
        def connection(self) -> Any:
            yield _MockConn()

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger._pool = _MockPool()  # type: ignore[attr-defined]

    org_block = build_luna_org_context(ledger, settings)
    assert "<org_state>" in org_block
    assert "#1 Nova" in org_block
    assert "#6 Veritas" in org_block
    assert "asian_breakout" in org_block
    assert "cand1111" in org_block
    assert "cand2222" in org_block
    assert "shadow_paused" in org_block
    assert "fail9999" in org_block
    assert "Profit factor < 1.2" in org_block
    assert "Overfit to Q1" in org_block

    fake_luna = _CountingRunnable("• #6 Veritas rejected fail9999: Profit factor < 1.2.")
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})
    res = route_luna_message(
        chat_id="555000111",
        text="Why did the last run fail QA?",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert res.llm_invoked is True
    prompt_blob = "\n".join(str(m.content) for m in fake_luna.calls[0])
    assert "<org_state>" in prompt_blob
    assert "Profit factor < 1.2" in prompt_blob


def test_semantic_tool_routing_ping_seat_and_inspect_run_or_candidate() -> None:
    clear_chat_buffer()
    clear_pending_proposal("555000111")

    class _MockCursor:
        def __init__(self, rows: list[Any]) -> None:
            self._rows = rows

        def fetchall(self) -> list[Any]:
            return self._rows

    class _MockConn:
        def execute(self, sql: str, params: Any = None) -> _MockCursor:
            del params
            if "FROM luna_tasks t" in sql:
                return _MockCursor(
                    [
                        (
                            "8e5e7f65-0000-0000-0000-000000000001",
                            "#4",
                            "done",
                            "run london_breakout 5m 1:2.5",
                            None,
                            "greenlit",
                            "ok",
                            "#5",
                            "london_breakout",
                            "142 trades",
                            {},
                            True,
                            [],
                            "Red-Team: Watch London open spread spikes.",
                        )
                    ]
                )
            if "FROM luna_tasks" in sql and "ILIKE" in sql:
                return _MockCursor(
                    [
                        (
                            "8e5e7f65-0000-0000-0000-000000000001",
                            "#4",
                            "done",
                            "run london_breakout 5m 1:2.5",
                            None,
                            "Promoted after QA",
                            {},
                            datetime.now(UTC),
                            datetime.now(UTC),
                        )
                    ]
                )
            if "FROM paper_candidates" in sql and "ILIKE" in sql:
                return _MockCursor(
                    [
                        (
                            "cand8e5e-0000-0000-0000-000000000001",
                            "8e5e7f65-0000-0000-0000-000000000001",
                            "exec1111-0000-0000-0000-000000000001",
                            "qa111111-0000-0000-0000-000000000001",
                            "london_breakout",
                            "5m",
                            {"archetype": "london_breakout", "rr_target": 2.5},
                            "Red-Team: Watch London open spread spikes.",
                            "promoted",
                            datetime.now(UTC),
                            False,
                            datetime.now(UTC),
                        )
                    ]
                )
            if "FROM nova_audits" in sql:
                return _MockCursor(
                    [
                        (
                            "aud11111-0000-0000-0000-000000000001",
                            "greenlit",
                            [],
                            "Clean 5m window.",
                            None,
                            ["Run Engine-5"],
                            "Nova",
                            "qwen-3.8-max-prime",
                            datetime.now(UTC),
                        )
                    ]
                )
            if "FROM pod_executions" in sql:
                return _MockCursor(
                    [
                        (
                            "exec1111-0000-0000-0000-000000000001",
                            "#5",
                            "Engine-5",
                            "python+backtester",
                            "london_breakout 5m 1:2.5",
                            "142 trades, PF 1.68",
                            {"trades": 142, "pf": 1.68},
                            datetime.now(UTC),
                        )
                    ]
                )
            if "FROM qa_verdicts" in sql:
                return _MockCursor(
                    [
                        (
                            "qa111111-0000-0000-0000-000000000001",
                            "Veritas",
                            "deepseek-v4-pro",
                            True,
                            [],
                            "Red-Team: Watch London open spread spikes.",
                            datetime.now(UTC),
                        )
                    ]
                )
            if "FROM paper_trades" in sql:
                return _MockCursor([])
            return _MockCursor([])

    class _MockPool:
        @contextmanager
        def connection(self) -> Any:
            yield _MockConn()

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger._pool = _MockPool()  # type: ignore[attr-defined]

    # Mock OpenAI tool-calling flow via core.seat_router.SeatRouter
    seat_cfg = SeatConfig(
        seat_id="+1",
        role="Chief of Staff",
        pod="front_office",
        primary_name="Luna",
        primary_model="gpt-6-luna",
        daily_cap_usd=0.25,
        is_active=True,
    )
    call_idx = {"n": 0}
    seen_tool_outputs: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body.get("tools") is not None
        step = call_idx["n"]
        call_idx["n"] += 1
        if step == 0:
            # Model semantically routes "Ping Red Team, not #4" -> Red-Team
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_ping_1",
                                        "type": "function",
                                        "function": {
                                            "name": "ping_seat",
                                            "arguments": json.dumps(
                                                {
                                                    "seat": "Red-Team",
                                                    "question": "Latest adversarial critique?",
                                                }
                                            ),
                                        },
                                    },
                                    {
                                        "id": "call_inspect_1",
                                        "type": "function",
                                        "function": {
                                            "name": "inspect_run_or_candidate",
                                            "arguments": json.dumps({"identifier": "8e5e7f65"}),
                                        },
                                    },
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 30},
                },
            )
        for m in body["messages"]:
            if m.get("role") == "tool":
                seen_tool_outputs.append(json.loads(m["content"]))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "• Red-Team flagged London open spread spikes on 8e5e7f65 "
                                "(promoted to #6C, shadow_paused=False)."
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 300, "completion_tokens": 25},
            },
        )

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    seat_router = SeatRouter(
        settings=settings,
        http_client=async_client,
        seat_loader=lambda: [seat_cfg],
        spend_loader=lambda _sid: 0.0,
        api_base_url="https://mock.goat.local/v1",
        api_key="test-key",
    )

    res = route_luna_message(
        chat_id="555000111",
        text="Ping Red Team, not #4, and inspect 8e5e7f65",
        ledger=ledger,
        router=seat_router,
        settings=settings,
    )
    assert res.llm_invoked is True
    assert call_idx["n"] == 2
    assert seen_tool_outputs[0]["seat"] == "Red-Team"
    rt_note = seen_tool_outputs[0]["recent_records"][0]["red_team_notes"]
    assert "Watch London open spread spikes" in rt_note
    assert seen_tool_outputs[1]["found"] is True
    assert seen_tool_outputs[1]["paper_candidate"]["status"] == "promoted"
    assert seen_tool_outputs[1]["paper_candidate"]["shadow_paused"] is False
    qa_rt_note = seen_tool_outputs[1]["qa_verdicts"][0]["red_team_notes"]
    assert "Watch London open spread spikes" in qa_rt_note


def test_turn_to_turn_memory_continuity_and_operator_notes_and_propose_confirm() -> None:
    clear_chat_buffer()
    clear_pending_proposal("555000111")
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)

    class _ToolAwareFakeLuna:
        def __init__(self) -> None:
            self.calls: list[list[Any]] = []
            self._step = 0

        def bind_tools(self, tools: list[Any]) -> _ToolAwareFakeLuna:
            from bot.luna_fast_lane import LUNA_OPENAI_TOOLS

            assert len(tools) == len(LUNA_OPENAI_TOOLS)
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            self.calls.append(messages)
            self._step += 1
            last_human = str(messages[-1].content)
            if self._step == 1 and "Remember:" in last_human:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_note_1",
                            "name": "save_operator_note",
                            "args": {"note": "Never trade NFP Fridays on XAU/USD."},
                        }
                    ],
                )
            if self._step == 2:
                return AIMessage(
                    content="• Noted in permanent memory: no XAU/USD trades on NFP Fridays."
                )
            if self._step == 3 and "ICT silver bullet" in last_human:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_prop_uncoded",
                            "name": "propose_write_action",
                            "args": {
                                "action_type": "queue_backtest",
                                "params": {"archetype": "ict_silver_bullet"},
                            },
                        }
                    ],
                )
            if self._step == 4:
                return AIMessage(
                    content="• Engine-5 needs coded archetype or exact entry/SL/window/R:R spec."
                )
            if self._step == 5 and "london_breakout" in last_human:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_prop_valid",
                            "name": "propose_write_action",
                            "args": {
                                "action_type": "queue_backtest",
                                "params": {
                                    "archetype": "london_breakout",
                                    "timeframe": "5m",
                                    "rr_target": 2.5,
                                },
                            },
                        }
                    ],
                )
            if self._step == 6:
                return AIMessage(
                    content=(
                        "• Staged london_breakout (5m, 07:00-10:00 UTC, R:R 2.5). "
                        "Reply `confirm`."
                    )
                )
            return AIMessage(content="• Confirmed from prior turns.")

    fake_luna = _ToolAwareFakeLuna()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})

    # Turn 1: Save operator note via tool
    r1 = route_luna_message(
        chat_id="555000111",
        text="Remember: Never trade NFP Fridays on XAU/USD.",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert r1.llm_invoked is True
    assert len(ledger.get_luna_notes()) == 1
    assert "NFP Fridays" in ledger.get_luna_notes()[0]["note"]

    # Turn 2: Fast-path greeting should still be recorded in short-term chat buffer
    r_hi = route_luna_message(
        chat_id="555000111",
        text="thanks",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert r_hi.llm_invoked is False
    buf = get_chat_buffer("555000111")
    assert any(m["content"] == "thanks" for m in buf)

    # Turn 3: Uncoded strategy -> tool returns missing params, no pending_proposal staged
    r2 = route_luna_message(
        chat_id="555000111",
        text="backtest ICT silver bullet on XAU",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert r2.llm_invoked is True
    assert get_pending_proposal("555000111") is None
    assert len(ledger.luna_tasks) == 0

    # Verify turn 3 prompt had both luna_notes in <org_state> and prior turns from chat buffer
    turn3_blob = "\n".join(str(m.content) for m in fake_luna.calls[2])
    assert "Never trade NFP Fridays on XAU/USD." in turn3_blob
    assert "thanks" in turn3_blob

    # Turn 4: Coded strategy -> tool stages pending_proposal, then 'confirm' executes write
    r3 = route_luna_message(
        chat_id="555000111",
        text="run london_breakout 5m 1:2.5",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert r3.llm_invoked is True
    assert get_pending_proposal("555000111") is not None
    assert len(ledger.luna_tasks) == 0

    confirmed = route_luna_message(
        chat_id="555000111",
        text="confirm",
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert confirmed.llm_invoked is False
    assert confirmed.action == "fast_lane:task_intake"
    assert get_pending_proposal("555000111") is None
    assert len(ledger.luna_tasks) == 1
    assert ledger.luna_tasks[0]["metadata"]["archetype"] == "london_breakout"


def test_luna_docs_read_visibility_and_path_traversal_guard() -> None:
    from bot.luna_fast_lane import (
        LUNA_OPENAI_TOOLS,
        tool_get_system_visibility,
        tool_read_aurelia_docs,
    )

    tool_names = {t["function"]["name"] for t in LUNA_OPENAI_TOOLS}
    assert {
        "ping_seat",
        "inspect_run_or_candidate",
        "read_aurelia_docs",
        "get_system_visibility",
    } <= tool_names

    listing = tool_read_aurelia_docs(path="list")
    assert listing["ok"] is True
    assert any("Roster_and_Governance.md" in f for f in listing["files"])
    assert any("Standing_Operator_Rules.md" in f for f in listing["files"])
    assert any("Active_and_Queued_Archetypes.md" in f for f in listing["files"])
    assert any("STRAT_PO3_15M_IFVG_V1.md" in f for f in listing["files"])

    for doc_name in (
        "Roster_and_Governance.md",
        "decisions/Standing_Operator_Rules.md",
        "strategies/Active_and_Queued_Archetypes.md",
        "STRAT_PO3_15M_IFVG_V1.md",
    ):
        doc_res = tool_read_aurelia_docs(path=doc_name)
        assert doc_res["ok"] is True
        assert len(doc_res["content"]) > 20

    bad_paths = (
        "../.env",
        "../../src/aurelia/config.py",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
    )
    for bad_path in bad_paths:
        blocked = tool_read_aurelia_docs(path=bad_path)
        assert blocked["ok"] is False
        assert "Access denied" in blocked["error"]

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    vis = tool_get_system_visibility(ledger=ledger, settings=settings)
    assert vis["ok"] is True
    assert vis["git"]["head_commit"] is not None
    assert vis["git"]["branch"] is not None
    assert isinstance(vis["git"]["worktrees"], list)
    impl_names = {a["archetype"] for a in vis["archetypes"]["implemented"]}
    unimpl_names = {a["archetype"] for a in vis["archetypes"]["unimplemented"]}
    assert "volume_profile_va" in impl_names
    assert "three_candle_breakout" in impl_names
    assert "asian_breakout" in unimpl_names
    assert "london_breakout" in unimpl_names


def test_luna_full_conversational_card_does_not_truncate_lines() -> None:
    resp = SeatResponse(
        text="ok",
        seat_id="+1",
        persona_name="Luna",
        model_id="gpt-6-luna",
        is_standby=False,
        badge="",
        latency_ms=120,
        cost_usd=0.002,
    )
    long_body = "\n\n".join(
        f"Paragraph {idx}: Detailed executive update for Demon." for idx in range(1, 8)
    )
    card = format_luna_card(resp, long_body, "luna | gpt-6-luna", max_lines=None)
    for idx in range(1, 8):
        assert f"Paragraph {idx}:" in card


def test_ping_seat_all_roster_and_seat_router_metadata() -> None:
    from aurelia.config import AURELIA_SEAT_ROSTER, GOVERNANCE_QUORUM
    from bot.luna_fast_lane import tool_ping_seat

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    all_res = tool_ping_seat(
        seat="all",
        question="Full roster check",
        ledger=ledger,
        settings=settings,
    )
    assert all_res["ok"] is True
    assert set(all_res["roster"].keys()) == set(AURELIA_SEAT_ROSTER.keys())
    assert all_res["governance_quorum"] == GOVERNANCE_QUORUM
    assert all_res["roster"]["#3"]["seat_router"]["primary_model"] == "gpt-5.6-sol"

    sylvie_res = tool_ping_seat(seat="#3", question="Model?", ledger=ledger, settings=settings)
    assert sylvie_res["ok"] is True
    assert sylvie_res["seat_router_config"]["primary_model"] == "gpt-5.6-sol"


def test_luna_visibility_proposals_scorecards_slots_and_trigger_alpha_cycle(
    monkeypatch: Any,
) -> None:
    from uuid import uuid4

    import bot.luna_fast_lane as fast_lane_mod
    from bot.luna_fast_lane import (
        LUNA_OPENAI_TOOLS,
        build_luna_org_context,
        tool_get_system_visibility,
        tool_ping_seat,
        tool_trigger_alpha_cycle,
    )
    from core.seat_router import SeatConfig

    clear_chat_buffer()
    clear_pending_proposal("555000111")

    assert "trigger_alpha_cycle" in {t["function"]["name"] for t in LUNA_OPENAI_TOOLS}

    class _FakeCursor:
        def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
            self._row = row
            self._rows = rows or []

        def fetchone(self) -> Any:
            return self._row

        def fetchall(self) -> list[Any]:
            return self._rows

    class _FakeDb:
        def __init__(self) -> None:
            self.candidates: list[dict[str, Any]] = [
                {
                    "candidate_id": str(uuid4()),
                    "task_id": str(uuid4()),
                    "strategy_name": "Valid VA",
                    "timeframe": "15m",
                    "metrics_json": {
                        "archetype": "volume_profile_va",
                        "session_window": "07:00-18:00 UTC",
                        "rr_target": 2.0,
                    },
                    "status": "promoted",
                    "shadow_paused": False,
                    "created_at": datetime.now(UTC),
                }
            ]
            self.proposals: list[dict[str, Any]] = [
                {
                    "proposal_id": str(uuid4()),
                    "spec_hash": "abc123def456",
                    "archetype": "three_candle_breakout",
                    "timeframe": "5m",
                    "session_start_utc": "08:00",
                    "session_end_utc": "17:00",
                    "status": "PROPOSED",
                    "failure_reason": None,
                    "proposed_by": "#2",
                    "approved_by": None,
                    "spec_json": {
                        "archetype": "three_candle_breakout",
                        "timeframe": "5m",
                        "rr_ratio": 2.3,
                        "min_trades": 120,
                        "atr_threshold_pips": 18.5,
                        "entry_rule": "Break of 3-candle pause cluster with HTF confluence",
                        "exit_rule": "1.5x ATR SL, 2.3R TP, 20:45 UTC flat cutoff",
                    },
                    "created_at": datetime.now(UTC),
                    "updated_at": datetime.now(UTC),
                }
            ]
            self.scorecards: list[dict[str, Any]] = [
                {
                    "seat_id": "#4",
                    "seat_name": "Aegis",
                    "approvals": 2,
                    "rejections_caught": 0,
                    "shadow_wins": 1,
                    "shadow_retirements": 0,
                    "consecutive_failures": 0,
                    "strict_mode": False,
                    "updated_at": datetime.now(UTC),
                },
                {
                    "seat_id": "#6",
                    "seat_name": "Veritas",
                    "approvals": 0,
                    "rejections_caught": 3,
                    "shadow_wins": 0,
                    "shadow_retirements": 0,
                    "consecutive_failures": 0,
                    "strict_mode": False,
                    "updated_at": datetime.now(UTC),
                },
            ]

        @contextmanager
        def connection(self) -> Any:
            db = self

            class _Conn:
                def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
                    norm = " ".join(sql.split())
                    if "FROM seat_scorecards" in norm:
                        rows = [
                            (
                                s["seat_id"],
                                s["seat_name"],
                                s["approvals"],
                                s["rejections_caught"],
                                s["shadow_wins"],
                                s["shadow_retirements"],
                                s["consecutive_failures"],
                                s["strict_mode"],
                                s["updated_at"],
                            )
                            for s in db.scorecards
                        ]
                        return _FakeCursor(rows=rows)
                    if "SELECT COUNT(*) FROM strategy_proposals" in norm:
                        return _FakeCursor(row=(len(db.proposals),))
                    if "FROM strategy_proposals GROUP BY status" in norm:
                        return _FakeCursor(row=None, rows=[("PROPOSED", len(db.proposals))])
                    if "FROM strategy_proposals" in norm and "ORDER BY created_at DESC" in norm:
                        rows = [
                            (
                                p["proposal_id"],
                                p["spec_hash"],
                                p["archetype"],
                                p["timeframe"],
                                p["session_start_utc"],
                                p["session_end_utc"],
                                p["status"],
                                p["failure_reason"],
                                p["proposed_by"],
                                p["approved_by"],
                                p["created_at"],
                                p["updated_at"],
                                p.get("spec_json", {}),
                            )
                            for p in db.proposals
                        ]
                        return _FakeCursor(rows=rows)
                    if "SELECT COUNT(*) FROM pod_executions" in norm:
                        return _FakeCursor(row=(0,))
                    if "FROM pod_executions" in norm:
                        return _FakeCursor(rows=[])
                    if "FROM paper_candidates" in norm and "GROUP BY status" in norm:
                        return _FakeCursor(rows=[("promoted", False, len(db.candidates))])
                    if "FROM paper_candidates" in norm and "WHERE LOWER(status) IN" in norm:
                        rows = [
                            (
                                c["candidate_id"],
                                c["task_id"],
                                None,
                                None,
                                c["strategy_name"],
                                c["timeframe"],
                                c["metrics_json"],
                                None,
                                c["status"],
                                c["created_at"],
                                c["created_at"],
                                c["shadow_paused"],
                            )
                            for c in db.candidates
                            if not c["shadow_paused"]
                        ]
                        return _FakeCursor(rows=rows)
                    if "FROM paper_candidates" in norm:
                        rows = [
                            (
                                c["candidate_id"],
                                c["task_id"],
                                c["strategy_name"],
                                c["timeframe"],
                                c["metrics_json"],
                                None,
                                c["status"],
                                c["created_at"],
                                c["shadow_paused"],
                            )
                            for c in db.candidates
                        ]
                        return _FakeCursor(rows=rows)
                    if "FROM paper_trades" in norm:
                        if "FILTER" in norm:
                            return _FakeCursor(row=(0, 0, 0.0), rows=[(0, 0, 0.0)])
                        return _FakeCursor(rows=[])
                    return _FakeCursor(row=(0,), rows=[])

            yield _Conn()

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    fake_db = _FakeDb()
    ledger._pool = fake_db  # type: ignore[attr-defined]

    vis = tool_get_system_visibility(ledger=ledger, settings=settings)
    assert vis["strategy_proposals"]["total"] == 1
    assert vis["strategy_proposals"]["recent"][0]["spec_hash"] == "abc123def456"
    recent_spec = vis["strategy_proposals"]["recent"][0]["spec_json"]
    assert recent_spec["atr_threshold_pips"] == 18.5
    assert "Break of 3-candle pause cluster" in recent_spec["entry_rule"]
    assert vis["strategy_proposals"]["recent"][0]["parameters_json"] == recent_spec
    assert len(vis["seat_scorecards"]) == 2
    assert {s["seat_id"] for s in vis["seat_scorecards"]} == {"#4", "#6"}
    assert vis["shadow_tracker"]["max_slots"] == 3
    assert vis["shadow_tracker"]["occupied_slots"] == 1
    assert vis["shadow_tracker"]["open_slots"] == 2
    inv = {item["archetype"]: item for item in vis["archetypes"]["inventory"]}
    assert inv["ny_po3_ifvg"]["implemented_in_code"] is True
    assert inv["ny_po3_ifvg"]["research_status"] == "DROPPED"
    assert inv["asian_breakout"]["implemented_in_code"] is False
    assert inv["asian_breakout"]["research_status"] == "QUEUED"

    alpha_ping = tool_ping_seat(
        seat="#2",
        question="Proposals?",
        ledger=ledger,
        settings=settings,
    )
    assert alpha_ping["strategy_proposals"]["total"] == 1
    assert alpha_ping["strategy_proposals"]["recent"][0]["parameters_json"]["rr_ratio"] == 2.3
    org_ctx = build_luna_org_context(ledger, settings)
    assert '"atr_threshold_pips": 18.5' in org_ctx
    assert "1.5x ATR SL, 2.3R TP, 20:45 UTC flat cutoff" in org_ctx
    assert alpha_ping["shadow_slots"] == {"max_slots": 3, "occupied_slots": 1, "open_slots": 2}

    aegis_ping = tool_ping_seat(
        seat="#4",
        question="Scorecard?",
        ledger=ledger,
        settings=settings,
    )
    assert aegis_ping["scorecard"]["approvals"] == 2

    # 1. Direct invocation via SeatRouter when slots are open
    monkeypatch.setattr(
        fast_lane_mod,
        "_run_alpha_cycle_sync",
        lambda **kw: {
            "triggered": True,
            "proposal_id": "prop-1234",
            "archetype": "three_candle_breakout",
            "timeframe": "5m",
            "force": kw.get("force"),
        },
    )
    seat_router = SeatRouter(
        db_pool=fake_db,
        settings=settings,
        seat_loader=lambda: {
            "#2": SeatConfig(
                seat_id="#2",
                name="Alpha",
                role="XAU Strategy Architect",
                model="glm-5.3",
                escalation="claude-sonnet-5.5",
                vote_weight=0,
            )
        },
    )
    direct = tool_trigger_alpha_cycle(
        chat_id="555000111",
        ledger=ledger,
        settings=settings,
        force=False,
        confirmed=True,
        router=seat_router,
    )
    assert direct["ok"] is True
    assert direct["mode"] == "direct_invocation"
    assert direct["pending_confirmation"] is False
    assert direct["triggered"] is True
    assert direct["open_slots"] == 2

    # 2. Staged #0 Demon confirmation when confirmed=False -> 'confirm' executes
    staged = tool_trigger_alpha_cycle(
        chat_id="555000111",
        ledger=ledger,
        settings=settings,
        force=True,
        confirmed=False,
        router=seat_router,
    )
    assert staged["pending_confirmation"] is True
    assert staged["reply_markup"]["inline_keyboard"][0][0]["text"] == "Confirm & Run #2 Alpha"
    assert staged["reply_markup"]["inline_keyboard"][0][1]["text"] == "Cancel"
    assert get_pending_proposal("555000111") is not None

    confirmed = route_luna_message(
        chat_id="555000111",
        text="confirm",
        ledger=ledger,
        router=_CountingRunnable(),
        settings=settings,
    )
    assert confirmed.action == "fast_lane:trigger_alpha_cycle"
    assert "PROPOSED" in confirmed.html_text


def test_luna_delegation_auto_attaches_candidate_evidence_bundle_for_nova_and_aegis() -> None:
    import asyncio
    from uuid import uuid4

    from bot.luna_fast_lane import tool_propose_write_action
    from core.nova_gate import build_nova_brief
    from core.pod_dispatcher import execute_claimed_task

    clear_chat_buffer()
    clear_pending_proposal("555000111")

    cid = str(uuid4())
    tid = str(uuid4())
    eid = str(uuid4())
    qid = str(uuid4())
    now = datetime.now(UTC)

    class _AuditDb:
        @contextmanager
        def connection(self) -> Any:
            class _Cur:
                def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
                    self._row = row
                    self._rows = rows or []

                def fetchone(self) -> Any:
                    return self._row

                def fetchall(self) -> list[Any]:
                    return self._rows

            class _Conn:
                def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _Cur:
                    norm = " ".join(sql.split())
                    if "FROM paper_candidates" in norm:
                        return _Cur(
                            rows=[
                                (
                                    cid,
                                    tid,
                                    eid,
                                    qid,
                                    "Legacy Asian",
                                    "15m",
                                    {
                                        "archetype": "asian_breakout",
                                        "session_window": "00:00-06:00 UTC",
                                        "audit_hash": "hash_audit_777",
                                        "trade_count": 115,
                                        "profit_factor": 1.24,
                                    },
                                    "Red-Team: high Asian spread risk",
                                    "promoted",
                                    now,
                                    now,
                                    False,
                                )
                            ]
                        )
                    if "FROM pod_executions" in norm:
                        return _Cur(
                            row=(
                                eid,
                                tid,
                                "4",
                                "Quant -> Engine-5",
                                "deepseek-v4-pro",
                                "asian_breakout 15m",
                                "115 trades, PF 1.24",
                                {
                                    "backtest_metrics": {
                                        "trade_count": 115,
                                        "audit_hash": "hash_audit_777",
                                    }
                                },
                                120,
                                0.01,
                                now,
                            )
                        )
                    if "FROM qa_verdicts" in norm:
                        return _Cur(
                            row=(
                                qid,
                                eid,
                                "Veritas",
                                "glm-5.3",
                                True,
                                [],
                                "Red-Team: high Asian spread risk",
                                80,
                                0.005,
                                now,
                            )
                        )
                    if "FROM paper_trades" in norm and "status = 'OPEN'" in norm:
                        return _Cur(
                            rows=[
                                (
                                    str(uuid4()),
                                    cid,
                                    "asian_breakout",
                                    "LONG",
                                    "OPEN",
                                    datetime(2026, 6, 15, 7, 0, tzinfo=UTC),
                                    3505.0,
                                    3500.0,
                                    3515.0,
                                    50.0,
                                    2.0,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    datetime(2026, 6, 15, 7, 0, tzinfo=UTC),
                                )
                            ]
                        )
                    if "FROM paper_trades" in norm and "status = 'CLOSED'" in norm:
                        return _Cur(
                            rows=[
                                (
                                    str(uuid4()),
                                    cid,
                                    "asian_breakout",
                                    "LONG",
                                    "CLOSED",
                                    datetime(2026, 6, 14, 1, 0, tzinfo=UTC),
                                    3490.0,
                                    3485.0,
                                    3500.0,
                                    50.0,
                                    2.0,
                                    datetime(2026, 6, 14, 1, 30, tzinfo=UTC),
                                    3485.0,
                                    "SL",
                                    -50.0,
                                    -100.0,
                                    datetime(2026, 6, 14, 1, 0, tzinfo=UTC),
                                )
                            ]
                        )
                    if "INSERT INTO pod_executions" in norm:
                        return _Cur(row=(str(uuid4()),))
                    if "SELECT strict_mode FROM seat_scorecards" in norm:
                        return _Cur(row=(False,))
                    if "SELECT COUNT(*) FROM luna_tasks" in norm:
                        return _Cur(row=(0,))
                    if "SELECT daily_cap_usd FROM seats_registry" in norm:
                        return _Cur(row=(0.5,))
                    if "COALESCE(SUM(cost_usd), 0)" in norm:
                        return _Cur(row=(0.0,))
                    return _Cur(row=None, rows=[])

            yield _Conn()

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    audit_db = _AuditDb()
    ledger._pool = audit_db  # type: ignore[attr-defined]

    # 1. Stage #6C candidate audit delegation to #4 Aegis via Luna -> confirm inserts bundle
    staged = tool_propose_write_action(
        chat_id="555000111",
        action_type="queue_task",
        params={
            "target_seat": "#4",
            "user_prompt": "Audit #6C shadow candidates for legacy issues or retirement.",
        },
        ledger=ledger,
    )
    assert staged["valid"] is True
    assert staged["proposal"]["attach_evidence_bundle"] is True
    assert staged["proposal"]["evidence_bundle"]["candidate_count"] == 1

    confirmed = route_luna_message(
        chat_id="555000111",
        text="confirm",
        ledger=ledger,
        router=_CountingRunnable(),
        settings=settings,
    )
    assert confirmed.action == "fast_lane:task_intake"
    queued_task = ledger.luna_tasks[-1]
    assert queued_task["metadata"]["evidence_bundle_attached"] is True
    assert "AUTHORITATIVE READ-ONLY POSTGRES SNAPSHOT" in queued_task["user_prompt"]
    assert "hash_audit_777" in queued_task["user_prompt"]
    assert "3505.0" in queued_task["user_prompt"]

    # 2. Verify #1 Nova brief auto-attaches candidate_evidence_bundle even on raw task row
    raw_nova_task = {
        "task_id": str(uuid4()),
        "user_prompt": "Audit active #6C shadow candidates and open positions.",
        "target_seat": "#1",
        "intent_lane": "task_intake",
        "metadata": {},
    }
    nova_brief = build_nova_brief(raw_nova_task, audit_db)
    assert nova_brief["evidence_snapshot_complete"] is True
    assert "RETIRE" in nova_brief["verdict_guidance"]
    cand_entry = nova_brief["candidate_evidence_bundle"]["candidates"][0]
    assert cand_entry["backtest"]["audit_hash"] == "hash_audit_777"
    assert cand_entry["blind_qa"]["red_team_critique"] == "Red-Team: high Asian spread risk"
    assert cand_entry["shadow_stats"]["closed_trades"] == 1
    assert cand_entry["open_positions"][0]["entry_price"] == 3505.0
    assert cand_entry["is_archetype_implemented"] is False

    # 3. Verify execute_claimed_task sends complete bundle directly to #4 Aegis prompt
    seen_aegis_messages: list[list[dict[str, Any]]] = []

    def _mock_aegis(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_aegis_messages.append(body["messages"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": (
                                        f"Retire {cid} "
                                        "(unimplemented + off-session open trade)"
                                    ),
                                    "verdicts": [
                                        {
                                            "candidate_id": cid,
                                            "verdict": "RETIRE",
                                            "reason": (
                                                "unimplemented_archetype & off-session trade"
                                            ),
                                        }
                                    ],
                                    "key_points": ["Slot freed for #2 Alpha"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            },
        )

    async def _run_aegis_audit() -> Any:
        from core.seat_router import build_aurelia_seat_configs

        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_aegis)) as client:
            seat_router = SeatRouter(
                db_pool=audit_db,
                settings=settings,
                http_client=client,
                seat_loader=build_aurelia_seat_configs,
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            return await execute_claimed_task(queued_task, audit_db, seat_router)

    aegis_res = asyncio.run(_run_aegis_audit())
    assert aegis_res.ready_for_blind_qa is False
    assert aegis_res.artifact_json["audit_mode"] == "shadow_candidate_audit"
    assert len(seen_aegis_messages) == 1
    user_payload = seen_aegis_messages[0][-1]["content"]
    assert "AUTHORITATIVE READ-ONLY POSTGRES SNAPSHOT" in user_payload
    assert "hash_audit_777" in user_payload
    assert "Red-Team: high Asian spread risk" in user_payload
    assert '"closed_trades": 1' in user_payload
    assert '"entry_price": 3505.0' in user_payload
    assert '"is_archetype_implemented": false' in user_payload


def test_trigger_alpha_cycle_staged_inline_buttons_and_real_execution(
    monkeypatch: Any,
) -> None:
    from uuid import uuid4

    import core.pod_dispatcher as pod_dispatcher_mod
    from bot.luna_fast_lane import LUNA_OPENAI_TOOLS, trigger_alpha_cycle

    clear_chat_buffer()
    clear_pending_proposal("555000111")

    alpha_tool = next(
        t["function"] for t in LUNA_OPENAI_TOOLS if t["function"]["name"] == "trigger_alpha_cycle"
    )
    assert "confirmed" in alpha_tool["parameters"]["properties"]

    class _FakeCur:
        def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
            self._row = row
            self._rows = rows or []

        def fetchone(self) -> Any:
            return self._row

        def fetchall(self) -> list[Any]:
            return self._rows

    class _AlphaDb:
        @contextmanager
        def connection(self) -> Any:
            class _Conn:
                def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCur:
                    norm = " ".join(sql.split())
                    if "FROM paper_candidates" in norm:
                        return _FakeCur(rows=[])
                    if "FILTER" in norm and "FROM paper_trades" in norm:
                        return _FakeCur(row=(0, 0, 0.0), rows=[(0, 0, 0.0)])
                    return _FakeCur(row=(0,), rows=[])

            yield _Conn()

    alpha_calls: list[dict[str, Any]] = []
    prop_id = str(uuid4())

    async def _fake_trigger_alpha(
        db_pool: Any,
        router: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        alpha_calls.append({"db_pool": db_pool, "router": router, **kwargs})
        return {
            "triggered": True,
            "proposal_id": prop_id,
            "archetype": "vwap_reclaim_breakout",
            "spec_hash": "deadbeef12345678",
            "timeframe": "5m",
            "status": "PROPOSED",
            "routing_status": "PROPOSED",
        }

    monkeypatch.setattr(
        pod_dispatcher_mod,
        "trigger_alpha_ideation_if_slot_open",
        _fake_trigger_alpha,
    )

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger._pool = _AlphaDb()  # type: ignore[attr-defined]

    # 1. Luna calls trigger_alpha_cycle(force=True, confirmed=False) -> inline buttons attached
    class _StageAlphaRouter:
        def __init__(self) -> None:
            self.step = 0

        def invoke_seat(self, seat: str, messages: list[Any], **kwargs: Any) -> Any:
            self.step += 1
            if self.step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_alpha_stage",
                            "name": "trigger_alpha_cycle",
                            "args": {"force": True, "confirmed": False},
                        }
                    ],
                )
            return AIMessage(content="Staged #2 Alpha cycle. Tap Confirm & Run #2 Alpha to run.")

    staged_turn = route_luna_message(
        chat_id="555000111",
        text="Run #2 Alpha cycle now",
        ledger=ledger,
        router=_StageAlphaRouter(),
        settings=settings,
    )
    kb_buttons = staged_turn.reply_markup["inline_keyboard"][0]
    assert kb_buttons[0]["text"] == "Confirm & Run #2 Alpha"
    assert kb_buttons[0]["callback_data"] == "alpha:confirm:1"
    assert kb_buttons[1]["text"] == "Cancel"
    assert kb_buttons[1]["callback_data"] == "alpha:cancel"
    assert len(alpha_calls) == 0

    # 2. Cancel callback clears proposal without invoking #2 Alpha
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=_CountingRunnable(),
        http_client=_make_mock_telegram_client(recorded_http),
    )
    cancel_res = bridge.handle_update(
        {
            "update_id": 100,
            "callback_query": {
                "id": "cq-alpha-cancel",
                "data": "alpha:cancel",
                "from": {"id": 555000111},
                "message": {
                    "message_id": 50,
                    "chat": {"id": 555000111},
                    "text": "Staged #2 Alpha cycle.",
                },
            },
        }
    )
    assert cancel_res["action"] == "alpha:cancel"
    assert cancel_res["triggered"] is False
    assert get_pending_proposal("555000111") is None
    assert len(alpha_calls) == 0

    # 3. Confirm button tap executes trigger_alpha_ideation_if_slot_open(force=True)
    confirm_res = bridge.handle_update(
        {
            "update_id": 101,
            "callback_query": {
                "id": "cq-alpha-confirm",
                "data": "alpha:confirm:1",
                "from": {"id": 555000111},
                "message": {
                    "message_id": 51,
                    "chat": {"id": 555000111},
                    "text": "Staged #2 Alpha cycle.",
                },
            },
        }
    )
    assert confirm_res["action"] == "alpha:confirm"
    assert confirm_res["pending_confirmation"] is False
    assert confirm_res["triggered"] is True
    assert confirm_res["proposal_id"] == prop_id
    assert confirm_res["archetype"] == "vwap_reclaim_breakout"
    assert confirm_res["spec_hash"] == "deadbeef12345678"
    assert confirm_res["routing_status"] == "PROPOSED"
    assert len(alpha_calls) == 1
    assert alpha_calls[0]["force"] is True

    # 4. Direct confirmed=True invocation (e.g. after Demon explicit chat confirmation)
    direct_res = trigger_alpha_cycle(
        force=False,
        confirmed=True,
        chat_id="555000111",
        ledger=ledger,
        settings=settings,
    )
    assert direct_res["pending_confirmation"] is False
    assert direct_res["proposal_id"] == prop_id
    assert direct_res["archetype"] == "vwap_reclaim_breakout"
    assert direct_res["spec_hash"] == "deadbeef12345678"
    assert direct_res["routing_status"] == "PROPOSED"
    assert len(alpha_calls) == 2
    assert alpha_calls[1]["force"] is False


def test_close_orphan_shadow_trades_staged_and_confirmed() -> None:
    from uuid import uuid4

    from bot.luna_fast_lane import LUNA_OPENAI_TOOLS, tool_close_orphan_shadow_trades

    clear_chat_buffer()
    clear_pending_proposal("555000111")

    assert "close_orphan_shadow_trades" in {t["function"]["name"] for t in LUNA_OPENAI_TOOLS}

    cid_retired = str(uuid4())
    cid_active = str(uuid4())
    tid_1 = f"f70ce283-{str(uuid4())[9:]}"
    tid_2 = f"bf2e3354-{str(uuid4())[9:]}"
    tid_active = f"aaaa1111-{str(uuid4())[9:]}"
    now = datetime(2026, 6, 15, 10, 0, tzinfo=UTC)

    class _OrphanDb:
        def __init__(self) -> None:
            self.trades: list[dict[str, Any]] = [
                {
                    "trade_id": tid_1,
                    "candidate_id": cid_retired,
                    "archetype": "asian_breakout",
                    "direction": "LONG",
                    "status": "OPEN",
                    "entry_time_utc": now,
                    "entry_price": 3500.0,
                    "stop_loss": 3495.0,
                    "take_profit": 3510.0,
                    "stop_pips": 50.0,
                    "rr_target": 2.0,
                    "exit_time_utc": None,
                    "exit_price": None,
                    "exit_reason": None,
                    "pnl_pips": None,
                    "pnl_usd": None,
                    "bar_timestamp_utc": now,
                },
                {
                    "trade_id": tid_2,
                    "candidate_id": cid_retired,
                    "archetype": "asian_breakout",
                    "direction": "SHORT",
                    "status": "OPEN",
                    "entry_time_utc": now,
                    "entry_price": 3505.0,
                    "stop_loss": 3510.0,
                    "take_profit": 3495.0,
                    "stop_pips": 50.0,
                    "rr_target": 2.0,
                    "exit_time_utc": None,
                    "exit_price": None,
                    "exit_reason": None,
                    "pnl_pips": None,
                    "pnl_usd": None,
                    "bar_timestamp_utc": now,
                },
                {
                    "trade_id": tid_active,
                    "candidate_id": cid_active,
                    "archetype": "volume_profile_va",
                    "direction": "LONG",
                    "status": "OPEN",
                    "entry_time_utc": now,
                    "entry_price": 3510.0,
                    "stop_loss": 3505.0,
                    "take_profit": 3520.0,
                    "stop_pips": 50.0,
                    "rr_target": 2.0,
                    "exit_time_utc": None,
                    "exit_price": None,
                    "exit_reason": None,
                    "pnl_pips": None,
                    "pnl_usd": None,
                    "bar_timestamp_utc": now,
                },
            ]

        @contextmanager
        def connection(self) -> Any:
            db = self

            class _Cur:
                def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
                    self._row = row
                    self._rows = rows or []

                def fetchone(self) -> Any:
                    return self._row

                def fetchall(self) -> list[Any]:
                    return self._rows

            def _t_tuple(t: dict[str, Any]) -> tuple[Any, ...]:
                return (
                    t["trade_id"],
                    t["candidate_id"],
                    t["archetype"],
                    t["direction"],
                    t["status"],
                    t["entry_time_utc"],
                    t["entry_price"],
                    t["stop_loss"],
                    t["take_profit"],
                    t["stop_pips"],
                    t["rr_target"],
                    t["exit_time_utc"],
                    t["exit_price"],
                    t["exit_reason"],
                    t["pnl_pips"],
                    t["pnl_usd"],
                    t["bar_timestamp_utc"],
                )

            class _Conn:
                def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _Cur:
                    norm = " ".join(sql.split())
                    if "FROM paper_trades WHERE status = 'OPEN'" in norm:
                        return _Cur(rows=[_t_tuple(t) for t in db.trades if t["status"] == "OPEN"])
                    if "FROM paper_candidates" in norm:
                        return _Cur(
                            rows=[
                                (
                                    cid_retired,
                                    str(uuid4()),
                                    None,
                                    None,
                                    "Retired Asian",
                                    "15m",
                                    {},
                                    None,
                                    "RETIRED",
                                    now,
                                    now,
                                    True,
                                ),
                                (
                                    cid_active,
                                    str(uuid4()),
                                    None,
                                    None,
                                    "Active VA",
                                    "15m",
                                    {},
                                    None,
                                    "promoted",
                                    now,
                                    now,
                                    False,
                                ),
                            ]
                        )
                    if "UPDATE paper_trades SET status = 'CLOSED'" in norm:
                        trade_id = str(params[5])
                        for t in db.trades:
                            if t["trade_id"] == trade_id and t["status"] == "OPEN":
                                t["status"] = "CLOSED"
                                t["exit_time_utc"] = params[0]
                                t["exit_price"] = float(params[1])
                                t["exit_reason"] = params[2]
                                t["pnl_pips"] = float(params[3])
                                t["pnl_usd"] = float(params[4])
                                return _Cur(row=_t_tuple(t))
                        return _Cur(row=None)
                    return _Cur(row=(0,), rows=[])

            yield _Conn()

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    orphan_db = _OrphanDb()
    ledger._pool = orphan_db  # type: ignore[attr-defined]

    # 1. Stage via Luna tool loop -> attaches [Confirm Close Orphan Trades] / [Cancel]
    class _StageCloseRouter:
        def __init__(self) -> None:
            self.step = 0

        def invoke_seat(self, seat: str, messages: list[Any], **kwargs: Any) -> Any:
            self.step += 1
            if self.step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_close_orphans",
                            "name": "close_orphan_shadow_trades",
                            "args": {
                                "trade_ids": ["f70ce283", "bf2e3354"],
                                "confirmed": False,
                            },
                        }
                    ],
                )
            return AIMessage(content="Staged closing orphan trades f70ce283 and bf2e3354.")

    staged_res = route_luna_message(
        chat_id="555000111",
        text="Close orphan shadow trades f70ce283 and bf2e3354",
        ledger=ledger,
        router=_StageCloseRouter(),
        settings=settings,
    )
    buttons = staged_res.reply_markup["inline_keyboard"][0]
    assert buttons[0]["callback_data"] == "shadow_close:confirm"
    assert buttons[1]["callback_data"] == "shadow_close:cancel"
    assert all(t["status"] == "OPEN" for t in orphan_db.trades)

    # 2. Tap [Confirm Close Orphan Trades] button -> closes f70ce283 & bf2e3354, keeps active open
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=_CountingRunnable(),
        http_client=_make_mock_telegram_client(recorded_http),
    )
    cb_res = bridge.handle_update(
        {
            "update_id": 200,
            "callback_query": {
                "id": "cq-shadow-close",
                "data": "shadow_close:confirm",
                "from": {"id": 555000111},
                "message": {
                    "message_id": 60,
                    "chat": {"id": 555000111},
                    "text": "Staged closing orphan trades.",
                },
            },
        }
    )
    assert cb_res["action"] == "shadow_close:confirm"
    assert cb_res["closed_count"] == 2
    assert set(cb_res["closed_trade_ids"]) == {tid_1, tid_2}
    assert orphan_db.trades[0]["status"] == "CLOSED"
    assert orphan_db.trades[0]["exit_reason"] == "manual_founder_close"
    assert orphan_db.trades[0]["pnl_pips"] == 0.0
    assert orphan_db.trades[1]["status"] == "CLOSED"
    assert orphan_db.trades[2]["status"] == "OPEN"

    # 3. Direct confirmed=True call handles already-closed cleanly
    direct_noop = tool_close_orphan_shadow_trades(
        chat_id="555000111",
        ledger=ledger,
        trade_ids=["f70ce283"],
        confirmed=True,
    )
    assert direct_noop["pending_confirmation"] is False
    assert direct_noop["closed_count"] == 0
