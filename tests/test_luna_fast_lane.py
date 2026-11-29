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
from bot.luna_fast_lane import classify_intent, infer_target_seat, route_luna_message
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


def test_classify_intent_and_target_seat_inference() -> None:
    assert classify_intent("What is our spend and budget today?") == "chat"
    assert classify_intent("status") == "status"
    assert classify_intent("How many tasks are in the queue?") == "chat"
    assert classify_intent("seats health") == "status"
    assert classify_intent("check queue") == "status"

    assert classify_intent("run xau backtest with 1:4") == "task_intake"
    assert classify_intent("fix the CI pipeline") == "task_intake"
    assert classify_intent("prep a DS interview drill") == "task_intake"
    assert classify_intent("build multi-pod architecture spec") == "task_intake"

    assert classify_intent("Explain the spread clause") == "chat"
    assert classify_intent("What did we decide about risk?") == "chat"

    assert infer_target_seat("run xau backtest") == "#4"
    assert infer_target_seat("fix repo CI code") == "#3"
    assert infer_target_seat("prep interview drill") == "#2"
    assert infer_target_seat("design multi-pod architecture") == "#1"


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


def test_telegram_fast_lane_status_and_task_intake_zero_llm() -> None:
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

    intake_res = bridge.handle_update(
        {
            "update_id": 1,
            "message": {"message_id": 1, "chat": {"id": 555000111}, "text": "run xau backtest"},
        }
    )
    assert intake_res["intent"] == "task_intake"
    assert intake_res["llm_invoked"] is False
    assert intake_res["target_seat"] == "#4"
    assert "[Queued for Phase 2 Nova Handoff]" in intake_res["reply"]
    assert len(ledger.luna_tasks) == 1
    assert ledger.luna_tasks[0]["status"] == "queued"
    assert ledger.luna_tasks[0]["target_seat"] == "#4"
    assert ledger.luna_tasks[0]["user_prompt"] == "run xau backtest"
    assert ledger.luna_tasks[0]["intent_lane"] == "task_intake"
    assert ledger.luna_tasks[0]["task_id"]

    status_res = bridge.handle_update(
        {
            "update_id": 2,
            "message": {"message_id": 2, "chat": {"id": 555000111}, "text": "status"},
        }
    )
    assert status_res["intent"] == "status"
    assert status_res["llm_invoked"] is False
    assert "$0.0150" in status_res["reply"]
    assert "1 queued" in status_res["reply"]
    assert len(fake_luna.calls) == 0

    for _method, payload in recorded_http:
        assert payload.get("parse_mode") == "HTML"
        assert "reply_markup" in payload


def test_telegram_fast_lane_chat_loads_history_and_memory_and_logs_metrics() -> None:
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

    # Also verify route_luna_message direct call
    res = route_luna_message(
        chat_id="555",
        text="check queue",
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


def test_multi_clause_po3_strategy_routes_to_seat4_not_status() -> None:
    from aurelia.telegram_bridge import LUNA_TELEGRAM_SYSTEM_PROMPT
    from bot.luna_fast_lane import FAST_LANE_CHAT_SYSTEM_PROMPT

    msg = (
        "STRAT_PO3_15M_IFVG_V1: Evaluate XAUUSD 15m NY PO3 (09:00-12:00 EST / 14:00-17:00 UTC), "
        "1H bias, compression <= 0.6x ATR, sweep + IFVG, 1:1.5 R:R. "
        "Pass this to Nova (Seat #1) and queue for Seat #4."
    )
    assert classify_intent(msg) == "task_intake"
    assert infer_target_seat(msg) == "#4"

    # Short status queries still route to status; long messages with Seat #1 / Queue do not
    assert classify_intent("seats online") == "status"
    assert classify_intent("spend health") == "status"
    assert (
        classify_intent(
            "Please evaluate this new strategy idea and put it in the queue for Seat #1 Nova review"
        )
        == "task_intake"
    )

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    fake_luna = _CountingRunnable()
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"+1": fake_luna})

    res = route_luna_message(
        chat_id="555000111",
        text=msg,
        ledger=ledger,
        router=router,
        settings=settings,
    )
    assert res.intent == "task_intake"
    assert res.target_seat == "#4"
    assert res.llm_invoked is False
    assert fake_luna.calls == []
    assert "cannot message nova" in LUNA_TELEGRAM_SYSTEM_PROMPT.lower()
    assert "cannot message nova" in FAST_LANE_CHAT_SYSTEM_PROMPT.lower()
