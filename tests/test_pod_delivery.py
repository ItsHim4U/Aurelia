"""End-to-end tests for Pod Delivery cards, run_pod_cycle, daemon hook, and /dispatch_pending."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx

from aurelia.config import Settings
from aurelia.ledger import InMemoryLedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.scheduler import ISTGovernanceScheduler
from aurelia.telegram_bridge import TelegramBridge
from bot.telegram_cards import format_pod_delivery_card
from core.blind_qa import QaVerdict
from core.pod_dispatcher import PodExecutionResult, run_pod_cycle
from core.seat_router import SeatConfig, SeatRouter
from scripts.run_ist_daemon import run_daemon_tick


def _seat_configs() -> list[SeatConfig]:
    return [
        SeatConfig(
            seat_id="4",
            role="XAU/USD Strategist",
            pod="quant",
            primary_name="Quant",
            primary_model="deepseek/deepseek-v4-pro",
            standby_name="Cipher",
            standby_model="zai-org/GLM-5.3",
            standby_badge="[Standby: Cipher]",
            daily_cap_usd=1.30,
            is_active=True,
        ),
        SeatConfig(
            seat_id="5",
            role="XAU Batch Backtester",
            pod="quant",
            primary_name="Engine-5",
            primary_model="python+deepseek/deepseek-v4-flash",
            standby_name="Cipher",
            standby_model="z-ai/glm-5.3-flash",
            standby_badge="[Standby: Cipher]",
            daily_cap_usd=1.30,
            is_active=True,
        ),
        SeatConfig(
            seat_id="6",
            role="Blind QA & Auditor",
            pod="qa",
            primary_name="Veritas",
            primary_model="google/gemini-3.8-flash",
            standby_name="Aegis",
            standby_model="zai-org/GLM-5.3",
            standby_badge="[Standby: Aegis]",
            daily_cap_usd=0.40,
            is_active=True,
        ),
        SeatConfig(
            seat_id="6B",
            role="Ephemeral Adversarial Auditor",
            pod="qa",
            primary_name="Temp Red-Team",
            primary_model="xai/grok-4.5",
            standby_name=None,
            standby_model=None,
            standby_badge=None,
            daily_cap_usd=0.30,
            is_active=True,
        ),
    ]


class _FakeResult:
    def __init__(self, *, one: Any = None, all_rows: list[Any] | None = None) -> None:
        self._one = one
        self._all = all_rows or []

    def fetchone(self) -> Any:
        return self._one

    def fetchall(self) -> list[Any]:
        return list(self._all)


class _FakeConn:
    def __init__(self, db: _FakeDbPool) -> None:
        self.db = db

    @contextmanager
    def transaction(self):
        yield self

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeResult:
        normalized = " ".join(sql.split())
        self.db.queries.append((normalized, params))

        if "SELECT seat_id, role, pod, primary_name" in normalized:
            rows = [
                (
                    s.seat_id,
                    s.role,
                    s.pod,
                    s.primary_name,
                    s.primary_model,
                    s.standby_name,
                    s.standby_model,
                    s.standby_badge,
                    s.daily_cap_usd,
                    s.is_active,
                )
                for s in _seat_configs()
            ]
            return _FakeResult(all_rows=rows)

        if "SELECT COUNT(*) FROM luna_tasks WHERE status = 'running'" in normalized:
            running = sum(1 for t in self.db.luna_tasks.values() if t["status"] == "running")
            return _FakeResult(one=(running,))

        if "FROM luna_tasks WHERE status IN ('approved', 'overridden')" in normalized:
            candidates = [
                t
                for t in self.db.luna_tasks.values()
                if t["status"] in {"approved", "overridden"}
            ]
            candidates.sort(key=lambda t: t["created_at"])
            if not candidates:
                return _FakeResult(one=None)
            t = candidates[0]
            return _FakeResult(
                one=(
                    t["task_id"],
                    t["user_prompt"],
                    t["intent_lane"],
                    t["target_seat"],
                    t["status"],
                    t.get("metadata") or {},
                    t.get("counter_proposal"),
                    t["created_at"],
                )
            )

        if "UPDATE luna_tasks SET status = 'running'" in normalized:
            task_id = str(params[0])
            if task_id in self.db.luna_tasks:
                self.db.luna_tasks[task_id]["status"] = "running"
            return _FakeResult()

        if "SELECT verdict, counter_proposal FROM nova_audits" in normalized:
            return _FakeResult(one=None)

        if "INSERT INTO pod_executions" in normalized:
            exec_id = str(uuid4())
            self.db.pod_executions.append(
                {
                    "execution_id": exec_id,
                    "task_id": params[0],
                    "seat_id": params[1],
                    "persona_used": params[2],
                    "model_used": params[3],
                }
            )
            return _FakeResult(one=(exec_id,))

        if "UPDATE luna_tasks SET result_summary = %s" in normalized:
            summary, task_id = params[0], str(params[1])
            if task_id in self.db.luna_tasks:
                self.db.luna_tasks[task_id]["result_summary"] = summary
            return _FakeResult()

        if "INSERT INTO qa_verdicts" in normalized:
            qa_id = str(uuid4())
            self.db.qa_verdicts.append(
                {
                    "qa_id": qa_id,
                    "task_id": params[0],
                    "execution_id": params[1],
                    "qa_persona": params[2],
                    "passed": params[5],
                    "red_team_notes": params[7],
                }
            )
            return _FakeResult(one=(qa_id,))

        if "UPDATE luna_tasks SET status = %s" in normalized:
            status, task_id = params[0], str(params[1])
            if task_id in self.db.luna_tasks:
                self.db.luna_tasks[task_id]["status"] = status
            return _FakeResult()

        if "UPDATE founder_overrides SET outcome_status = %s" in normalized:
            return _FakeResult(one=None)

        return _FakeResult()


class _FakeDbPool:
    def __init__(self) -> None:
        self.luna_tasks: dict[str, dict[str, Any]] = {}
        self.pod_executions: list[dict[str, Any]] = []
        self.qa_verdicts: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self):
        yield _FakeConn(self)


def _offline_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "goat_base_url": "https://mock.goat.local/v1",
        "goat_api_key": "test-key",
        "goat_enforce_zdr": True,
        "telegram_bot_token": "123456:offline-bot-token",
        "telegram_founder_chat_id": "555000111",
        "telegram_enabled": True,
        "ist_timezone": "Asia/Kolkata",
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


def _make_pod_llm_transport() -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        model = str(payload.get("model") or "")
        sys_prompt = str((payload.get("messages") or [{}])[0].get("content") or "")

        if "Seat #4 (Quant" in sys_prompt:
            content = json.dumps(
                {
                    "symbol": "XAU/USD",
                    "timeframe": "15m",
                    "session_utc": "00:00-06:00",
                    "entry_rule": "Asian range breakout",
                    "exit_rule": "1:2 R:R",
                    "min_trades": 120,
                    "rr_target": 2.0,
                    "spread_points": 18.0,
                    "slippage_points": 3.0,
                }
            )
        elif "Seat #5 (Engine-5" in sys_prompt:
            content = (
                "- 150 trades executed (1:2 R:R, 18pt spread)\n"
                "- Profit Factor 1.45 | OOS WR 42.0%"
            )
        elif "Seat #6 (Veritas" in sys_prompt:
            content = json.dumps({"passed": True, "defects": []})
        elif "Seat #6B (Temp Red-Team" in sys_prompt or "grok" in model.lower():
            content = "Watch Asian rollover spread widening and news wick stop-runs."
        else:
            content = json.dumps({"summary": "Done.", "deliverable": {}, "key_points": []})

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            },
        )

    return httpx.MockTransport(_handler)


def test_format_pod_delivery_card_passed_and_flagged() -> None:
    task_row = {"task_id": "task-1", "target_seat": "#4"}
    execution = PodExecutionResult(
        execution_id="exec-1",
        task_id="task-1",
        seat_id="4",
        persona_used="Quant -> Engine-5",
        model_used="deepseek/deepseek-v4-pro -> deepseek/deepseek-v4-flash",
        is_standby=False,
        effective_spec="Test XAU 1:2",
        artifact_json={},
        summary_text="- 150 trades executed\n- Profit Factor 1.45",
        latency_ms=420,
        cost_usd=0.0012,
    )
    qa_pass = QaVerdict(
        qa_id="qa-1",
        task_id="task-1",
        execution_id="exec-1",
        qa_persona="Veritas",
        qa_model="google/gemini-3.8-flash",
        is_standby=False,
        passed=True,
        defects=[],
        red_team_notes="Asian rollover spread spikes may erode 1:2 R:R.",
        latency_ms=180,
        cost_usd=0.0005,
        task_status="done",
    )

    passed_card = format_pod_delivery_card(task_row, execution, qa_pass)
    lines = passed_card.splitlines()
    assert 5 <= len(lines) <= 7
    assert "<b>🌙 Luna → 📦 Pod Delivery (Quant → Engine-5 → Veritas → Red-Team)</b>" in lines[0]
    assert "✅ <b>QA:</b> PASSED (Veritas)" in lines[1]
    assert "🛡️ <b>Red-Team (Grok 4.5):</b>" in passed_card
    assert "600ms | $0.0017 |" in lines[-1]

    qa_fail = QaVerdict(
        qa_id="qa-2",
        task_id="task-1",
        execution_id="exec-1",
        qa_persona="Veritas",
        qa_model="google/gemini-3.8-flash",
        is_standby=False,
        passed=False,
        defects=[{"severity": "critical", "code": "insufficient_trades", "detail": "< 100 trades"}],
        red_team_notes=None,
        latency_ms=100,
        cost_usd=0.0002,
        task_status="blocked",
    )
    flagged_card = format_pod_delivery_card(task_row, execution, qa_fail)
    flagged_lines = flagged_card.splitlines()
    assert 5 <= len(flagged_lines) <= 7
    assert "<b>🌙 Luna → 📦 Pod Delivery (Quant → Engine-5 → Veritas)</b>" in flagged_lines[0]
    assert "✅" not in flagged_card
    assert "⚠️ <b>QA:</b> FLAGGED (Veritas)" in flagged_lines[1]
    assert "150 trades executed" in flagged_card
    assert "Profit Factor 1.45" in flagged_card
    assert "⚠️ <b>QA Defect:</b> &lt; 100 trades" in flagged_card
    assert "Red-Team" not in flagged_card


def test_run_pod_cycle_end_to_end_and_empty() -> None:
    db = _FakeDbPool()
    settings = _offline_settings()
    async_client = httpx.AsyncClient(transport=_make_pod_llm_transport())
    router = SeatRouter(
        db_pool=db,
        settings=settings,
        http_client=async_client,
        spend_loader=lambda _sid: 0.0,
    )

    assert run_pod_cycle(db, router) is None

    task_id = str(uuid4())
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": "Backtest XAU 1:2 Asian session",
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {"chat_id": "555000111"},
        "counter_proposal": None,
        "created_at": datetime.now(UTC),
    }

    sent_cards: list[tuple[str, str | None, str | None]] = []

    def _fake_send(text: str, *, chat_id: str | None = None, parse_mode: str | None = None) -> None:
        sent_cards.append((text, chat_id, parse_mode))

    result = run_pod_cycle(db, router, send_telegram_fn=_fake_send)
    assert result is not None
    assert result["task_id"] == task_id
    assert result["status"] == "done"
    assert result["passed"] is True
    assert result["delivered"] is True
    assert db.luna_tasks[task_id]["status"] == "done"
    assert len(db.pod_executions) == 1
    assert len(db.qa_verdicts) == 1
    assert len(sent_cards) == 1
    card_text, sent_chat_id, parse_mode = sent_cards[0]
    assert sent_chat_id == "555000111"
    assert parse_mode == "HTML"
    assert "<b>🌙 Luna → 📦 Pod Delivery (Quant → Engine-5 → Veritas → Red-Team)</b>" in card_text


def test_run_pod_cycle_error_isolation_marks_blocked() -> None:
    db = _FakeDbPool()
    task_id = str(uuid4())
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": "Unsupported seat task",
        "intent_lane": "task_intake",
        "target_seat": "#99",
        "status": "overridden",
        "metadata": {"chat_id": "555000111"},
        "counter_proposal": None,
        "created_at": datetime.now(UTC),
    }
    router = SeatRouter(
        db_pool=db,
        settings=_offline_settings(),
        http_client=httpx.AsyncClient(transport=_make_pod_llm_transport()),
        spend_loader=lambda _sid: 0.0,
    )

    result = run_pod_cycle(db, router)
    assert result is not None
    assert result["task_id"] == task_id
    assert result["status"] == "blocked"
    assert result["delivered"] is False
    assert "Unsupported target_seat" in result["error"]
    assert db.luna_tasks[task_id]["status"] == "blocked"


def test_daemon_tick_runs_pod_hook_safely() -> None:
    settings = _offline_settings(telegram_enabled=False)
    ledger = InMemoryLedgerRepository(settings=settings)
    router = SeatModelRouter(ledger=ledger, settings=settings)
    bridge = TelegramBridge(settings=settings, ledger=ledger, router=router)
    scheduler = ISTGovernanceScheduler(
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )

    order: list[str] = []

    def _nova_hook() -> None:
        order.append("nova")

    def _pod_hook() -> dict[str, Any]:
        order.append("pod")
        raise RuntimeError("isolated pod error")

    summary = run_daemon_tick(
        scheduler=scheduler,
        ledger=ledger,
        bridge=bridge,
        now_ist=datetime(2026, 11, 29, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
        completed_slots=set(),
        poll_timeout=0,
        nova_worker_hook=_nova_hook,
        pod_worker_hook=_pod_hook,
    )
    assert order == ["nova", "pod"]
    assert summary["pod_cycle"] is None


def test_telegram_dispatch_pending_and_help() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    db = _FakeDbPool()
    ledger._pool = db  # type: ignore[attr-defined]

    recorded_http: list[tuple[str, dict[str, Any]]] = []
    seat_router = SeatRouter(
        db_pool=db,
        settings=settings,
        http_client=httpx.AsyncClient(transport=_make_pod_llm_transport()),
        spend_loader=lambda _sid: 0.0,
    )
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=SeatModelRouter(ledger=ledger, settings=settings),
        http_client=_make_mock_telegram_client(recorded_http),
    )
    bridge.seat_router = seat_router  # type: ignore[attr-defined]

    # /help lists /dispatch_pending
    help_res = bridge.handle_update(
        {
            "update_id": 1,
            "message": {"message_id": 1, "chat": {"id": 555000111}, "text": "/help"},
        }
    )
    assert "/dispatch_pending" in help_res["reply"]

    # /dispatch_pending when queue is empty
    empty_res = bridge.handle_update(
        {
            "update_id": 2,
            "message": {"message_id": 2, "chat": {"id": 555000111}, "text": "/dispatch_pending"},
        }
    )
    assert empty_res["action"] == "command:/dispatch_pending"
    assert empty_res["dispatched"] is False
    assert "No <code>approved</code> or <code>overridden</code> tasks waiting" in empty_res["reply"]

    # Seed approved task and run /dispatch_pending
    task_id = str(uuid4())
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": "Run XAU 1:2 backtest",
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {"chat_id": "555000111"},
        "counter_proposal": None,
        "created_at": datetime.now(UTC),
    }

    dispatch_res = bridge.handle_update(
        {
            "update_id": 3,
            "message": {"message_id": 3, "chat": {"id": 555000111}, "text": "/dispatch_pending"},
        }
    )
    assert dispatch_res["action"] == "command:/dispatch_pending"
    assert dispatch_res["dispatched"] is True
    assert dispatch_res["status"] == "done"
    assert dispatch_res["passed"] is True
    assert db.luna_tasks[task_id]["status"] == "done"
    assert recorded_http[-1][0] == "sendMessage"
    assert recorded_http[-1][1]["parse_mode"] == "HTML"
    assert "<b>🌙 Luna → 📦 Pod Delivery" in recorded_http[-1][1]["text"]


def test_run_pod_cycle_engine5_max_tokens_chat_id_fallback_and_back_to_back_loops(
    monkeypatch: Any,
) -> None:
    db = _FakeDbPool()
    settings = _offline_settings()
    captured_models: list[tuple[str, int]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        model = str(payload.get("model") or "")
        max_tokens = int(payload.get("max_tokens") or 0)
        captured_models.append((model, max_tokens))
        return _make_pod_llm_transport().handle_request(request)

    # Own-client SeatRouter (no pre-built http_client) run back-to-back across 2 cycles
    # must not raise RuntimeError: Event loop is closed.
    orig_get_client = SeatRouter._get_client

    def _patched_get_client(self: SeatRouter) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        return orig_get_client(self)

    monkeypatch.setattr(SeatRouter, "_get_client", _patched_get_client)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999888777")

    router = SeatRouter(
        db_pool=db,
        settings=settings,
        spend_loader=lambda _sid: 0.0,
    )

    t1 = str(uuid4())
    db.luna_tasks[t1] = {
        "task_id": t1,
        "user_prompt": "Run XAU 1:2 backtest 1",
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {},
        "counter_proposal": None,
        "created_at": datetime.now(UTC),
    }
    t2 = str(uuid4())
    db.luna_tasks[t2] = {
        "task_id": t2,
        "user_prompt": "Run XAU 1:2 backtest 2",
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "telegram_chat_id": "111222333",
        "metadata": {"chat_id": "555000111"},
        "counter_proposal": None,
        "created_at": datetime.now(UTC),
    }

    sent: list[tuple[str, str | None]] = []

    def _send(text: str, *, chat_id: str | None = None, parse_mode: str | None = None) -> None:
        sent.append((text, chat_id))

    r1 = run_pod_cycle(db, router, send_telegram_fn=_send)
    r2 = run_pod_cycle(db, router, send_telegram_fn=_send)

    assert r1 is not None and r1["status"] == "done"
    assert r2 is not None and r2["status"] == "done"
    assert router._http_client is None  # closed cleanly after each cycle
    assert ("deepseek/deepseek-v4-pro", 1000) in captured_models
    assert ("deepseek/deepseek-v4-flash", 700) in captured_models
    assert ("google/gemini-3.8-flash", 1600) in captured_models
    assert ("xai/grok-4.5", 1000) in captured_models
    assert {c for _, c in sent} == {"999888777", "555000111"}

    from core.pod_dispatcher import _extract_telegram_chat_id

    assert (
        _extract_telegram_chat_id(
            {"telegram_chat_id": "111222333", "metadata": {"chat_id": "555000111"}}
        )
        == "111222333"
    )
