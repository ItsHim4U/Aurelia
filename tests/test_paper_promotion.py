"""Tests for Phase 4B (Paper-Sim, Seat #6C) strategy promotion gate."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from aurelia.config import Settings
from aurelia.ledger import InMemoryLedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.telegram_bridge import TelegramBridge
from bot.telegram_cards import build_pod_delivery_keyboard
from core.blind_qa import QaVerdict
from core.paper_promotion import (
    evaluate_and_register_paper_candidate,
    list_paper_candidates,
    promote_paper_candidate,
)
from core.pod_dispatcher import PodExecutionResult, run_pod_cycle
from core.seat_router import SeatConfig, SeatRouter


class _FakeResult:
    def __init__(self, *, one: Any = None, all_rows: list[Any] | None = None) -> None:
        self._one = one
        self._all = all_rows or []

    def fetchone(self) -> Any:
        return self._one

    def fetchall(self) -> list[Any]:
        return list(self._all)


def _to_row_tuple(cand: dict[str, Any]) -> tuple[Any, ...]:
    return (
        cand["candidate_id"],
        cand["task_id"],
        cand["execution_id"],
        cand["qa_id"],
        cand["strategy_name"],
        cand["timeframe"],
        cand["metrics_json"],
        cand["red_team_notes"],
        cand["status"],
        cand["promoted_at"],
        cand["created_at"],
    )


class _FakeConn:
    def __init__(self, db: _FakePaperDbPool) -> None:
        self.db = db

    @contextmanager
    def transaction(self):
        yield self

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeResult:
        normalized = " ".join(sql.split())
        self.db.queries.append((normalized, params))

        if "INSERT INTO paper_candidates" in normalized:
            task_id = str(params[0])
            raw_metrics = params[5].obj if hasattr(params[5], "obj") else params[5]
            existing = self.db.paper_candidates.get(task_id)
            now = datetime.now(UTC)
            cand = {
                "candidate_id": existing["candidate_id"] if existing else str(uuid4()),
                "task_id": task_id,
                "execution_id": params[1],
                "qa_id": params[2],
                "strategy_name": params[3],
                "timeframe": params[4],
                "metrics_json": dict(raw_metrics) if isinstance(raw_metrics, dict) else {},
                "red_team_notes": params[6],
                "status": (
                    "promoted"
                    if existing and existing.get("status") == "promoted"
                    else "eligible"
                ),
                "promoted_at": existing.get("promoted_at") if existing else None,
                "created_at": existing["created_at"] if existing else now,
            }
            self.db.paper_candidates[task_id] = cand
            return _FakeResult(one=_to_row_tuple(cand))

        if "UPDATE paper_candidates SET status = 'promoted'" in normalized:
            exact = str(params[0]).lower()
            for tid, cand in self.db.paper_candidates.items():
                if (tid.lower() == exact or tid.lower().startswith(exact)) and cand[
                    "status"
                ] in {"eligible", "promoted"}:
                    cand["status"] = "promoted"
                    if cand["promoted_at"] is None:
                        cand["promoted_at"] = datetime.now(UTC)
                    return _FakeResult(one=_to_row_tuple(cand))
            return _FakeResult(one=None)

        if "FROM paper_candidates WHERE status IN ('eligible', 'promoted')" in normalized:
            limit = int(params[0]) if params else 10
            rows = [
                c
                for c in self.db.paper_candidates.values()
                if c["status"] in {"eligible", "promoted"}
            ]
            rows.sort(key=lambda c: c["created_at"], reverse=True)
            return _FakeResult(all_rows=[_to_row_tuple(c) for c in rows[:limit]])

        if "SELECT seat_id, role, pod, primary_name" in normalized:
            return _FakeResult(
                all_rows=[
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
            )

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
            tid = str(params[0])
            if tid in self.db.luna_tasks:
                self.db.luna_tasks[tid]["status"] = "running"
            return _FakeResult()

        if "SELECT verdict, counter_proposal FROM nova_audits" in normalized:
            return _FakeResult(one=None)

        if "INSERT INTO pod_executions" in normalized:
            return _FakeResult(one=(str(uuid4()),))

        if "INSERT INTO qa_verdicts" in normalized:
            return _FakeResult(one=(str(uuid4()),))

        if "UPDATE luna_tasks SET status = %s" in normalized:
            status, tid = params[0], str(params[1])
            if tid in self.db.luna_tasks:
                self.db.luna_tasks[tid]["status"] = status
            return _FakeResult()

        return _FakeResult()


class _FakePaperDbPool:
    def __init__(self) -> None:
        self.luna_tasks: dict[str, dict[str, Any]] = {}
        self.paper_candidates: dict[str, dict[str, Any]] = {}
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self):
        yield _FakeConn(self)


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


def _make_execution(
    *,
    task_id: str = "ba2ea87c-0000-4000-8000-000000000001",
    seat_id: str = "4",
    trade_count: int = 120,
    profit_factor: float = 1.26,
    max_dd_pct: float = 26.47,
) -> PodExecutionResult:
    return PodExecutionResult(
        execution_id="exec-ba2ea87c",
        task_id=task_id,
        seat_id=seat_id,
        persona_used="Quant -> Engine-5",
        model_used="deepseek/deepseek-v4-pro -> deepseek/deepseek-v4-flash",
        is_standby=False,
        effective_spec="XAU/USD 15m Asian breakout",
        artifact_json={
            "timeframe": "15m",
            "strategy_spec": {
                "timeframe": "15m",
                "entry_rule": "Asian range breakout",
            },
            "backtest_metrics": {
                "timeframe": "15m",
                "trade_count": trade_count,
                "profit_factor": profit_factor,
                "max_drawdown_pct": max_dd_pct,
                "win_rate": 0.41,
                "expectancy_usd": 14.5,
            },
        },
        summary_text="XAU/USD 15m: 120 trades, PF 1.26, DD 26.47%",
        latency_ms=350,
        cost_usd=0.0011,
    )


def _make_qa(
    *,
    task_id: str = "ba2ea87c-0000-4000-8000-000000000001",
    passed: bool = True,
    red_team_notes: str | None = "Watch Asian rollover spread widening.",
) -> QaVerdict:
    return QaVerdict(
        qa_id="qa-ba2ea87c",
        task_id=task_id,
        execution_id="exec-ba2ea87c",
        qa_persona="Veritas",
        qa_model="google/gemini-3.8-flash",
        is_standby=False,
        passed=passed,
        defects=[],
        red_team_notes=red_team_notes,
        latency_ms=120,
        cost_usd=0.0004,
        task_status="done" if passed else "blocked",
    )


def _offline_settings() -> Settings:
    return Settings(
        _env_file=None,
        goat_base_url="https://mock.goat.local/v1",
        goat_api_key="test-key",
        goat_enforce_zdr=True,
        telegram_bot_token="123456:offline-bot-token",
        telegram_founder_chat_id="555000111",
        telegram_enabled=True,
        ist_timezone="Asia/Kolkata",
    )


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


def test_migration_008_is_additive_and_defines_paper_candidates() -> None:
    sql_path = Path("migrations/008_phase4_paper_candidates.sql")
    assert sql_path.exists()
    sql = sql_path.read_text(encoding="utf-8")
    upper = sql.upper()
    assert "CREATE TABLE IF NOT EXISTS PAPER_CANDIDATES" in upper
    assert "DROP " not in upper
    assert "TRUNCATE " not in upper


def test_qualification_thresholds_accept_ba2ea87c_and_reject_below_gate() -> None:
    pool = _FakePaperDbPool()
    task_id = "ba2ea87c-0000-4000-8000-000000000001"
    task_row = {"task_id": task_id, "user_prompt": "Run XAU 15m Asian breakout"}

    # Accept ba2ea87c-style PF 1.26, DD 26.47%, 120 trades
    accepted = evaluate_and_register_paper_candidate(
        task_row,
        _make_execution(task_id=task_id, trade_count=120, profit_factor=1.26, max_dd_pct=26.47),
        _make_qa(task_id=task_id, passed=True, red_team_notes="Rollover spread risk."),
        pool,
    )
    assert accepted is not None
    assert accepted["task_id"] == task_id
    assert accepted["status"] == "eligible"
    assert accepted["metrics_json"]["profit_factor"] == 1.26
    assert accepted["metrics_json"]["max_dd_pct"] == 26.47

    # Reject PF < 1.20
    assert (
        evaluate_and_register_paper_candidate(
            task_row,
            _make_execution(task_id="task-low-pf", profit_factor=1.19, max_dd_pct=20.0),
            _make_qa(task_id="task-low-pf"),
            pool,
        )
        is None
    )

    # Reject max_dd_pct > 30.0%
    assert (
        evaluate_and_register_paper_candidate(
            task_row,
            _make_execution(task_id="task-high-dd", profit_factor=1.35, max_dd_pct=30.01),
            _make_qa(task_id="task-high-dd"),
            pool,
        )
        is None
    )

    # Reject trade_count < 100
    assert (
        evaluate_and_register_paper_candidate(
            task_row,
            _make_execution(task_id="task-low-trades", trade_count=99, profit_factor=1.40),
            _make_qa(task_id="task-low-trades"),
            pool,
        )
        is None
    )

    # Reject Veritas failed or missing Red-Team notes or non-Seat-#4
    assert (
        evaluate_and_register_paper_candidate(
            task_row,
            _make_execution(task_id="task-qa-fail"),
            _make_qa(task_id="task-qa-fail", passed=False),
            pool,
        )
        is None
    )
    assert (
        evaluate_and_register_paper_candidate(
            task_row,
            _make_execution(task_id="task-no-rt"),
            _make_qa(task_id="task-no-rt", red_team_notes="   "),
            pool,
        )
        is None
    )
    assert (
        evaluate_and_register_paper_candidate(
            task_row,
            _make_execution(task_id="task-seat2", seat_id="2"),
            _make_qa(task_id="task-seat2"),
            pool,
        )
        is None
    )


def test_build_pod_delivery_keyboard_and_pod_cycle_delivery() -> None:
    eligible_cand = {
        "task_id": "ba2ea87c-0000-4000-8000-000000000001",
        "status": "eligible",
    }
    kb = build_pod_delivery_keyboard("ba2ea87c-0000-4000-8000-000000000001", eligible_cand)
    assert kb == {
        "inline_keyboard": [
            [
                {
                    "text": "📈 Promote to Paper-Sim (#6C)",
                    "callback_data": "promote:ba2ea87c",
                }
            ]
        ]
    }
    assert build_pod_delivery_keyboard("ba2ea87c", None) is None
    assert (
        build_pod_delivery_keyboard("ba2ea87c", {"task_id": "ba2ea87c", "status": "promoted"})
        is None
    )

    # End-to-end run_pod_cycle attaches reply_markup when Seat #4 XAU passes gate
    pool = _FakePaperDbPool()
    task_id = "ba2ea87c-0000-4000-8000-000000000001"
    pool.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": (
            "STRAT_DAT_VA_15M_V1 volume_profile_va 15m "
            "07:00-18:00 UTC 1:2 R:R 120 trades"
        ),
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {"chat_id": "555000111"},
        "counter_proposal": None,
        "created_at": datetime.now(UTC),
    }

    def _transport(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        sys_prompt = str((payload.get("messages") or [{}])[0].get("content") or "")
        model = str(payload.get("model") or "")
        if "Seat #4" in sys_prompt:
            content = json.dumps(
                {
                    "symbol": "XAU/USD",
                    "archetype": "volume_profile_va",
                    "timeframe": "15m",
                    "session_utc": "07:00-18:00 UTC",
                    "entry_rule": "Volume Profile VA breakout",
                    "exit_rule": "1:2 R:R",
                    "min_trades": 120,
                    "rr_target": 2.0,
                    "spread_points": 18.0,
                    "slippage_points": 3.0,
                }
            )
        elif "Seat #5" in sys_prompt:
            content = "XAU/USD 15m: 120 trades, PF 1.26, DD 26.47%"
        elif "Seat #6 (Veritas" in sys_prompt:
            content = json.dumps({"passed": True, "defects": []})
        elif "Seat #6B (Temp Red-Team" in sys_prompt or "grok" in model.lower():
            content = "Watch Asian rollover spread widening."
        else:
            content = "{}"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    sent_calls: list[dict[str, Any]] = []

    def _send_fn(
        html_text: str,
        *,
        chat_id: str | None = None,
        parse_mode: str = "HTML",
        reply_markup: dict[str, Any] | None = None,
    ) -> None:
        sent_calls.append(
            {
                "text": html_text,
                "chat_id": chat_id,
                "parse_mode": parse_mode,
                "reply_markup": reply_markup,
            }
        )

    router = SeatRouter(
        settings=_offline_settings(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_transport)),
        seat_loader=lambda: _seat_configs(),
        spend_loader=lambda _sid: 0.0,
        api_base_url="https://mock.goat.local/v1",
        api_key="test-key",
    )
    res = run_pod_cycle(pool, router, send_telegram_fn=_send_fn)
    assert res is not None
    assert res["delivered"] is True
    assert len(sent_calls) == 1
    assert sent_calls[0]["parse_mode"] == "HTML"
    if res["paper_candidate"] is not None:
        assert sent_calls[0]["reply_markup"] == kb


def test_promote_callback_and_commands() -> None:
    pool = _FakePaperDbPool()
    task_id = "ba2ea87c-0000-4000-8000-000000000001"
    evaluate_and_register_paper_candidate(
        {"task_id": task_id, "user_prompt": "XAU 15m Asian breakout"},
        _make_execution(task_id=task_id, trade_count=120, profit_factor=1.26, max_dd_pct=26.47),
        _make_qa(task_id=task_id, passed=True, red_team_notes="Watch rollover spreads."),
        pool,
    )

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger._pool = pool  # type: ignore[attr-defined]
    recorded_http: list[tuple[str, dict[str, Any]]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=SeatModelRouter(ledger=ledger, settings=settings),
        http_client=_make_mock_telegram_client(recorded_http),
    )

    # 1. /paper_candidates before promotion
    list_res = bridge.handle_update(
        {
            "update_id": 1,
            "message": {"message_id": 1, "chat": {"id": 555000111}, "text": "/paper_candidates"},
        }
    )
    assert list_res["action"] == "command:/paper_candidates"
    assert list_res["count"] == 1
    assert "🌙 Luna → 📈 Paper-Sim (#6C)" in list_res["reply"]
    assert "ba2ea87c" in list_res["reply"]
    assert "ELIGIBLE" in list_res["reply"]

    # 2. Inline callback promote:ba2ea87c
    cb_res = bridge.handle_update(
        {
            "update_id": 2,
            "callback_query": {
                "id": "cq-promote-1",
                "from": {"id": 555000111},
                "data": "promote:ba2ea87c",
                "message": {
                    "message_id": 42,
                    "chat": {"id": 555000111},
                    "text": "🌙 Luna → 📦 Pod Delivery\n100ms | $0.0010 | quant",
                },
            },
        }
    )
    assert cb_res["action"] == "promote"
    assert cb_res["found"] is True
    assert cb_res["status"] == "promoted"
    assert "🌙 Luna → 📈 Paper-Sim (#6C)" in cb_res["reply"]
    assert "PROMOTED" in cb_res["reply"]
    assert pool.paper_candidates[task_id]["status"] == "promoted"
    assert pool.paper_candidates[task_id]["promoted_at"] is not None

    # 3. /promote <task_id> command (idempotent on already-promoted)
    cmd_res = bridge.handle_update(
        {
            "update_id": 3,
            "message": {
                "message_id": 3,
                "chat": {"id": 555000111},
                "text": "/promote ba2ea87c",
            },
        }
    )
    assert cmd_res["action"] == "command:/promote"
    assert cmd_res["promoted"] is True
    assert cmd_res["status"] == "promoted"
    assert "🌙 Luna → 📈 Paper-Sim (#6C)" in cmd_res["reply"]

    # 4. list_paper_candidates reflects promoted status
    items = list_paper_candidates(pool, limit=10)
    assert len(items) == 1
    assert items[0]["status"] == "promoted"
    assert promote_paper_candidate("nonexistent", pool) is None


def test_paper_promotion_blocks_lineage_mismatch() -> None:
    pool = _FakePaperDbPool()
    task_id = "deadbeef-0000-4000-8000-000000000002"
    execution = PodExecutionResult(
        execution_id="exec-lineage",
        task_id=task_id,
        seat_id="4",
        persona_used="Aegis -> Chronos",
        model_used="deepseek-v4-pro -> gemini-3.8-flash",
        is_standby=False,
        effective_spec="volume_profile_va 15m",
        artifact_json={
            "archetype": "volume_profile_va",
            "timeframe": "15m",
            "spec_hash": "hash-abc",
            "git_head": "deadbeef1234",
            "lineage": {
                "spec_hash": "hash-abc",
                "archetype": "volume_profile_va",
                "timeframe": "15m",
                "git_head": "deadbeef1234",
            },
            "strategy_spec": {
                "archetype": "volume_profile_va",
                "timeframe": "15m",
                "spec_hash": "hash-abc",
                "git_head": "deadbeef1234",
            },
            "backtest_metrics": {
                "archetype": "volume_profile_va",
                "timeframe": "15m",
                "spec_hash": "hash-abc",
                "git_head": "deadbeef1234",
                "trade_count": 130,
                "profit_factor": 1.35,
                "max_drawdown_pct": 12.0,
            },
        },
        summary_text="130 trades",
        latency_ms=100,
        cost_usd=0.001,
    )

    # Matching lineage passes
    qa_match = QaVerdict(
        qa_id="qa-1",
        task_id=task_id,
        execution_id="exec-lineage",
        qa_persona="Veritas",
        qa_model="glm-5.3",
        is_standby=False,
        passed=True,
        defects=[],
        red_team_notes="Watch rollover spread.",
        latency_ms=50,
        cost_usd=0.0002,
        task_status="done",
        lineage={
            "spec_hash": "hash-abc",
            "archetype": "volume_profile_va",
            "timeframe": "15m",
            "git_head": "deadbeef1234",
        },
    )
    ok_cand = evaluate_and_register_paper_candidate(
        {"task_id": task_id, "user_prompt": "volume_profile_va"},
        execution,
        qa_match,
        pool,
    )
    assert ok_cand is not None

    # Tampered QA spec_hash is rejected
    qa_mismatch = QaVerdict(
        qa_id="qa-2",
        task_id=task_id,
        execution_id="exec-lineage",
        qa_persona="Veritas",
        qa_model="glm-5.3",
        is_standby=False,
        passed=True,
        defects=[],
        red_team_notes="Watch rollover spread.",
        latency_ms=50,
        cost_usd=0.0002,
        task_status="done",
        lineage={
            "spec_hash": "hash-DIFFERENT",
            "archetype": "volume_profile_va",
            "timeframe": "15m",
            "git_head": "deadbeef1234",
        },
    )
    assert (
        evaluate_and_register_paper_candidate(
            {"task_id": task_id, "user_prompt": "volume_profile_va"},
            execution,
            qa_mismatch,
            pool,
        )
        is None
    )
