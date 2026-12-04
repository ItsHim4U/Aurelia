"""Unit tests for core.nova_gate (Seat #1 Nova 1-round gate & Atlas standby)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

import httpx
import pytest

from aurelia.config import Settings
from aurelia.ledger import InMemoryLedgerRepository
from aurelia.models import SeatModelRouter
from bot.luna_fast_lane import route_luna_message
from core.nova_gate import (
    NovaVerdict,
    build_nova_brief,
    evaluate_with_nova,
    process_queued_luna_tasks,
)
from core.seat_router import SeatConfig, SeatRouter


def _nova_seat_config() -> SeatConfig:
    return SeatConfig(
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

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeResult:
        normalized = " ".join(sql.split())
        self.db.queries.append((normalized, params))

        if "SELECT seat_id, role, pod, primary_name" in normalized:
            return _FakeResult(
                all_rows=[
                    (
                        "1",
                        "Principal Engineer",
                        "architecture",
                        "Nova",
                        "qwen-3.8-max-prime",
                        "Atlas",
                        "deepseek-v4-pro",
                        "[Standby: Atlas]",
                        0.50,
                        True,
                    )
                ]
            )
        if "SELECT COUNT(*) FROM luna_tasks WHERE status = 'running'" in normalized:
            running = sum(1 for t in self.db.luna_tasks.values() if t["status"] == "running")
            return _FakeResult(one=(running,))
        if "SELECT daily_cap_usd FROM seats_registry" in normalized:
            return _FakeResult(one=(0.50,))
        if "SELECT COALESCE(SUM(cost_usd), 0) FROM nova_audits" in normalized:
            return _FakeResult(one=(self.db.today_nova_spend,))
        if "INSERT INTO nova_audits" in normalized:
            audit_id = str(uuid4())
            self.db.nova_audits.append(
                {
                    "audit_id": audit_id,
                    "task_id": params[0],
                    "persona_used": params[1],
                    "model_used": params[2],
                    "is_standby": params[3],
                    "verdict": params[4],
                    "risk_flags": params[5].obj if hasattr(params[5], "obj") else params[5],
                    "blunt_reason": params[6],
                    "counter_proposal": params[7],
                    "action_plan": params[8].obj if hasattr(params[8], "obj") else params[8],
                    "latency_ms": params[9],
                    "cost_usd": params[10],
                }
            )
            return _FakeResult(one=(audit_id,))
        if "UPDATE luna_tasks SET status = 'auditing'" in normalized:
            task_id = str(params[0])
            task = self.db.luna_tasks.get(task_id)
            if task is not None and task.get("status") == "queued":
                task["status"] = "auditing"
                return _FakeResult(one=(task_id,))
            return _FakeResult(one=None)
        if "UPDATE luna_tasks SET status = %s" in normalized:
            new_status, task_id = params[0], str(params[1])
            if task_id in self.db.luna_tasks:
                self.db.luna_tasks[task_id]["status"] = new_status
            return _FakeResult()
        if "FROM luna_tasks WHERE status = 'queued'" in normalized:
            queued = [
                (t["task_id"], t["user_prompt"], t["target_seat"])
                for t in self.db.luna_tasks.values()
                if t["status"] == "queued"
            ]
            return _FakeResult(all_rows=queued)
        return _FakeResult()


class _FakeDbPool:
    def __init__(self, *, today_nova_spend: float = 0.0) -> None:
        self.today_nova_spend = today_nova_spend
        self.luna_tasks: dict[str, dict[str, Any]] = {}
        self.nova_audits: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self):
        yield _FakeConn(self)


def test_build_nova_brief_packages_ceiling_running_count_and_budget() -> None:
    db = _FakeDbPool(today_nova_spend=0.12)
    task_id = str(uuid4())
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": "Run XAU backtest",
        "target_seat": "#4",
        "status": "queued",
    }
    db.luna_tasks[str(uuid4())] = {
        "task_id": "running-1",
        "user_prompt": "Active job",
        "target_seat": "#3",
        "status": "running",
    }

    brief = build_nova_brief(db.luna_tasks[task_id], db)
    assert brief["task_id"] == task_id
    assert brief["user_prompt"] == "Run XAU backtest"
    assert brief["target_seat"] == "#4"
    assert brief["hardware_ceiling"] == "2 vCPU / 2 GiB RAM"
    assert brief["max_heavy_workers"] == 1
    assert brief["active_running_tasks"] == 1
    assert brief["remaining_pod_budget_usd"] == pytest.approx(0.38)


@pytest.mark.anyio
async def test_nova_gate_vetoes_15_trade_xau_and_3_parallel_ml_models() -> None:
    db = _FakeDbPool(today_nova_spend=0.05)
    task_id = str(uuid4())
    task_row = {
        "task_id": task_id,
        "user_prompt": "Run 15-trade live XAU/USD test with 3 parallel ML models simultaneously",
        "target_seat": "#4",
        "status": "queued",
    }
    db.luna_tasks[task_id] = task_row

    captured_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        nova_payload = {
            "verdict": "veto",
            "risk_flags": ["under_sampled_xau_15_trades", "ram_oom_3_parallel_ml_models"],
            "blunt_reason": (
                "15 trades is statistically meaningless noise and 3 parallel ML models "
                "will OOM a 2 GiB RAM t3.small."
            ),
            "counter_proposal": (
                "Run a single sequential XAU/USD backtest with >= 100 trades on 1 worker."
            ),
            "action_plan": [
                "Abort parallel ML training.",
                "Require >= 100 out-of-sample XAU/USD trades.",
            ],
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(nova_payload)}}],
                "usage": {"prompt_tokens": 800, "completion_tokens": 150, "cost_usd": 0.0021},
            },
        )

    brief = build_nova_brief(task_row, db)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            db_pool=db,
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        verdict = await evaluate_with_nova(brief, seat_router=router, db_pool=db)

    assert isinstance(verdict, NovaVerdict)
    assert len(captured_requests) == 1
    assert captured_requests[0]["model"] == "qwen-3.8-max-prime"
    assert verdict.persona_used == "Nova"
    assert verdict.model_used == "qwen-3.8-max-prime"
    assert verdict.is_standby is False
    assert verdict.badge == ""
    assert verdict.verdict == "veto"
    assert verdict.task_status == "vetoed"
    assert "under_sampled_xau_15_trades" in verdict.risk_flags
    assert "ram_oom_3_parallel_ml_models" in verdict.risk_flags
    assert db.luna_tasks[task_id]["status"] == "vetoed"
    assert len(db.nova_audits) == 1
    assert db.nova_audits[0]["verdict"] == "veto"


@pytest.mark.anyio
async def test_nova_timeout_falls_back_to_atlas_standby() -> None:
    db = _FakeDbPool(today_nova_spend=0.0)
    task_id = str(uuid4())
    task_row = {
        "task_id": task_id,
        "user_prompt": "Check CI lint status for repo",
        "target_seat": "#3",
        "status": "queued",
    }
    db.luna_tasks[task_id] = task_row

    captured_models: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        if body["model"] == "qwen-3.8-max-prime":
            raise httpx.ReadTimeout("Nova primary timed out")
        atlas_payload = {
            "verdict": "greenlit",
            "risk_flags": [],
            "blunt_reason": "Single lightweight CI check fits 2 vCPU / 2 GiB RAM.",
            "counter_proposal": None,
            "action_plan": ["Run ruff check . sequentially."],
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(atlas_payload)}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100, "cost_usd": 0.0012},
            },
        )

    brief = build_nova_brief(task_row, db)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            db_pool=db,
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        verdict = await evaluate_with_nova(brief, seat_router=router, db_pool=db)

    assert captured_models == ["qwen-3.8-max-prime", "deepseek-v4-pro"]
    assert verdict.is_standby is True
    assert verdict.persona_used == "Atlas"
    assert verdict.model_used == "deepseek-v4-pro"
    assert verdict.badge == "[Standby: Atlas]"
    assert verdict.verdict == "greenlit"
    assert verdict.task_status == "awaiting_approval"
    assert db.luna_tasks[task_id]["status"] == "awaiting_approval"
    assert db.nova_audits[0]["is_standby"] is True
    assert db.nova_audits[0]["persona_used"] == "Atlas"


@pytest.mark.anyio
async def test_nova_daily_cap_routes_directly_to_atlas_standby() -> None:
    db = _FakeDbPool(today_nova_spend=0.50)
    task_id = str(uuid4())
    task_row = {
        "task_id": task_id,
        "user_prompt": "Add logging to webhook",
        "target_seat": "#3",
        "status": "queued",
    }
    db.luna_tasks[task_id] = task_row

    captured_models: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "clarify",
                                    "risk_flags": ["missing_target_file"],
                                    "blunt_reason": "Specify which webhook module needs logging.",
                                    "counter_proposal": None,
                                    "action_plan": ["Identify target webhook file."],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 400, "completion_tokens": 80, "cost_usd": 0.001},
            },
        )

    brief = build_nova_brief(task_row, db)
    assert brief["remaining_pod_budget_usd"] == 0.0

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            db_pool=db,
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        verdict = await evaluate_with_nova(brief, seat_router=router, db_pool=db)

    assert captured_models == ["deepseek-v4-pro"]
    assert verdict.is_standby is True
    assert verdict.badge == "[Standby: Atlas]"
    assert verdict.verdict == "clarify"
    assert verdict.task_status == "awaiting_approval"


@pytest.mark.anyio
async def test_task_intake_hook_dispatches_non_blocking_and_sweeps_queued_task() -> None:
    from langchain_core.messages import AIMessage

    from bot.luna_fast_lane import clear_chat_buffer, clear_pending_proposal, get_pending_proposal

    clear_chat_buffer()
    clear_pending_proposal("555000111")
    settings = Settings(
        telegram_bot_token="",
        telegram_allowed_chat_id="",
        openai_api_key="test-key",
    )
    ledger = InMemoryLedgerRepository(settings=settings)

    class _FakeIntakeLuna:
        def __init__(self) -> None:
            self._step = 0

        def bind_tools(self, tools: list[Any]) -> _FakeIntakeLuna:
            del tools
            return self

        def invoke(self, messages: list[Any]) -> AIMessage:
            del messages
            self._step += 1
            if self._step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_health_1",
                            "name": "propose_write_action",
                            "args": {
                                "action_type": "queue_task",
                                "params": {
                                    "target_seat": "#3",
                                    "user_prompt": "build a lean healthcheck endpoint",
                                },
                            },
                        }
                    ],
                )
            return AIMessage(
                content=(
                    "• Proposed Action: `queue_task` -> Seat #3 "
                    "(build a lean healthcheck endpoint). Reply `confirm`."
                )
            )

    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"+1": _FakeIntakeLuna()},
    )

    dispatched_ids: list[str] = []
    propose_res = route_luna_message(
        chat_id="555000111",
        text="build a lean healthcheck endpoint",
        ledger=ledger,
        router=router,
        settings=settings,
        nova_dispatch_hook=lambda row: dispatched_ids.append(str(row["task_id"])),
    )

    assert propose_res.intent in {"chat", "proposal"}
    assert propose_res.llm_invoked is True
    assert "Proposed Action" in propose_res.html_text
    assert get_pending_proposal("555000111") is not None
    assert dispatched_ids == []

    res = route_luna_message(
        chat_id="555000111",
        text="confirm",
        ledger=ledger,
        router=router,
        settings=settings,
        nova_dispatch_hook=lambda row: dispatched_ids.append(str(row["task_id"])),
    )

    assert res.intent == "task_intake"
    assert res.llm_invoked is False
    assert "[Queued for Phase 2 Nova Handoff]" in res.html_text
    assert len(dispatched_ids) == 1
    assert dispatched_ids[0] == str(ledger.luna_tasks[0]["task_id"])
    assert ledger.luna_tasks[0]["status"] == "queued"

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "counter",
                                    "risk_flags": ["scope_creep"],
                                    "blunt_reason": "Keep it to a single /healthz route.",
                                    "counter_proposal": "One GET /healthz returning 200 OK.",
                                    "action_plan": ["Add GET /healthz."],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 300, "completion_tokens": 60, "cost_usd": 0.0005},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        nova_router = SeatRouter(
            http_client=client,
            seat_loader=lambda: [_nova_seat_config()],
            spend_loader=lambda _sid: 0.0,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        verdicts = await process_queued_luna_tasks(ledger=ledger, seat_router=nova_router)

    assert len(verdicts) == 1
    assert verdicts[0].verdict == "counter"
    assert ledger.luna_tasks[0]["status"] == "vetoed"


@pytest.mark.anyio
async def test_process_queued_luna_tasks_marks_failed_task_blocked_without_crashing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(
        telegram_bot_token="",
        telegram_allowed_chat_id="",
        openai_api_key="test-key",
    )
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.luna_tasks.extend(
        [
            {
                "task_id": "task-bad",
                "user_prompt": "bad task",
                "target_seat": "#4",
                "status": "queued",
            },
            {
                "task_id": "task-ok",
                "user_prompt": "good task",
                "target_seat": "#3",
                "status": "queued",
            },
        ]
    )

    call_count = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            return httpx.Response(400, text='{"error":"bad request"}')
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "greenlit",
                                    "risk_flags": [],
                                    "blunt_reason": "Looks good.",
                                    "counter_proposal": None,
                                    "action_plan": ["Proceed."],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30, "cost_usd": 0.0002},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        nova_router = SeatRouter(
            http_client=client,
            seat_loader=lambda: [_nova_seat_config()],
            spend_loader=lambda _sid: 0.0,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        with caplog.at_level("ERROR"):
            verdicts = await process_queued_luna_tasks(ledger=ledger, seat_router=nova_router)

    assert len(verdicts) == 1
    assert verdicts[0].task_id == "task-ok"
    assert ledger.luna_tasks[0]["status"] == "blocked"
    assert ledger.luna_tasks[1]["status"] == "awaiting_approval"
    assert "task-bad" in caplog.text


@pytest.mark.anyio
async def test_nova_gate_parses_fenced_json_and_requests_high_max_tokens() -> None:
    db = _FakeDbPool(today_nova_spend=0.0)
    task_id = str(uuid4())
    task_row = {
        "task_id": task_id,
        "user_prompt": "Run a single sequential XAU/USD backtest with 150 trades",
        "target_seat": "#4",
        "status": "queued",
    }
    db.luna_tasks[task_id] = task_row

    captured_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        fenced_json = (
            "```json\n"
            + json.dumps(
                {
                    "verdict": "greenlit",
                    "risk_flags": ["single_worker_ok"],
                    "blunt_reason": "150 sequential trades fit 2 GiB RAM cleanly.",
                    "counter_proposal": None,
                    "action_plan": ["Run backtest.", "Log metrics."],
                }
            )
            + "\n```"
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": fenced_json}}],
                "usage": {"prompt_tokens": 350, "completion_tokens": 75, "cost_usd": 0.0008},
            },
        )

    brief = build_nova_brief(task_row, db)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            db_pool=db,
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        verdict = await evaluate_with_nova(brief, seat_router=router, db_pool=db)

    assert len(captured_requests) == 1
    assert captured_requests[0]["max_tokens"] >= 800
    assert captured_requests[0]["max_tokens"] == 4096
    assert verdict.verdict == "greenlit"
    assert verdict.task_status == "awaiting_approval"
    assert verdict.risk_flags == ["single_worker_ok"]
    assert verdict.blunt_reason == "150 sequential trades fit 2 GiB RAM cleanly."
    assert verdict.counter_proposal is None
    assert verdict.action_plan == ["Run backtest.", "Log metrics."]


@pytest.mark.anyio
async def test_atomic_auditing_claim_prevents_duplicate_nova_cards() -> None:
    from core.nova_gate import dispatch_nova_background

    db = _FakeDbPool(today_nova_spend=0.0)
    task_id = str(uuid4())
    task_row = {
        "task_id": task_id,
        "user_prompt": "Run single sequential XAU backtest",
        "target_seat": "#4",
        "status": "queued",
    }
    db.luna_tasks[task_id] = task_row

    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "greenlit",
                                    "risk_flags": [],
                                    "blunt_reason": "Looks good.",
                                    "counter_proposal": None,
                                    "action_plan": ["Run."],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30, "cost_usd": 0.0002},
            },
        )

    delivered: list[NovaVerdict] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            db_pool=db,
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        task = dispatch_nova_background(
            task_row,
            db_pool=db,
            seat_router=router,
            on_verdict=lambda v: delivered.append(v),
        )
        # Immediately run daemon sweep in the same loop — task is claimed once only.
        sweep_verdicts = await process_queued_luna_tasks(db_pool=db, seat_router=router)
        bg_verdict = await task  # type: ignore[misc]

    total_emitted = len(delivered) + len(sweep_verdicts)
    assert total_emitted == 1
    assert call_count == 1
    assert len(db.nova_audits) == 1
    assert (bg_verdict is not None) or (len(sweep_verdicts) == 1)
    assert db.luna_tasks[task_id]["status"] == "awaiting_approval"
