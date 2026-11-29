"""Unit tests for Phase 3A migration and core.pod_dispatcher."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from aurelia.config import Settings
from core.pod_dispatcher import (
    PodExecutionResult,
    claim_next_approved_task,
    execute_claimed_task,
)
from core.seat_router import SeatConfig, SeatRouter

MIGRATION_004_PATH = (
    Path(__file__).resolve().parents[1] / "migrations" / "004_phase3_pod_execution.sql"
)


def _pod_seat_configs() -> list[SeatConfig]:
    return [
        SeatConfig(
            seat_id="2",
            role="Career & DS/AI Coach",
            pod="career",
            primary_name="Sage",
            primary_model="deepseek/deepseek-v4-pro",
            standby_name="Echo",
            standby_model="Qwen/Qwen3.8-Max",
            standby_badge="[Standby: Echo]",
            daily_cap_usd=0.40,
            is_active=True,
        ),
        SeatConfig(
            seat_id="3",
            role="Software Engineer",
            pod="engineering",
            primary_name="Koda",
            primary_model="moonshotai/Kimi-K3",
            standby_name="Forge",
            standby_model="moonshotai/Kimi-K2.7-Code",
            standby_badge="[Standby: Forge]",
            daily_cap_usd=1.30,
            is_active=True,
        ),
        SeatConfig(
            seat_id="3B",
            role="DevOps & Pipeline Watcher",
            pod="engineering",
            primary_name="Sentinel",
            primary_model="python+MiniMaxAI/MiniMax-M3",
            standby_name="Forge",
            standby_model="z-ai/glm-5.3-flash",
            standby_badge="[Standby: Forge]",
            daily_cap_usd=1.30,
            is_active=True,
        ),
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
                for s in _pod_seat_configs()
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
                    t.get("intent_lane", "task_intake"),
                    t["target_seat"],
                    t["status"],
                    t.get("metadata", {}),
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
            task_id = str(params[0])
            matching = [a for a in self.db.nova_audits if str(a["task_id"]) == task_id]
            if not matching:
                return _FakeResult(one=None)
            latest = matching[-1]
            return _FakeResult(one=(latest["verdict"], latest["counter_proposal"]))

        if "INSERT INTO pod_executions" in normalized:
            execution_id = str(uuid4())
            self.db.pod_executions.append(
                {
                    "execution_id": execution_id,
                    "task_id": params[0],
                    "seat_id": params[1],
                    "persona_used": params[2],
                    "model_used": params[3],
                    "is_standby": params[4],
                    "effective_spec": params[5],
                    "artifact_json": params[6].obj if hasattr(params[6], "obj") else params[6],
                    "summary_text": params[7],
                    "latency_ms": params[8],
                    "cost_usd": params[9],
                }
            )
            return _FakeResult(one=(execution_id,))

        if "UPDATE luna_tasks SET result_summary = %s" in normalized:
            summary_text, task_id = params[0], str(params[1])
            if task_id in self.db.luna_tasks:
                self.db.luna_tasks[task_id]["result_summary"] = summary_text
            return _FakeResult()

        return _FakeResult()


class _FakeDbPool:
    def __init__(self) -> None:
        self.luna_tasks: dict[str, dict[str, Any]] = {}
        self.nova_audits: list[dict[str, Any]] = []
        self.pod_executions: list[dict[str, Any]] = []
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self):
        yield _FakeConn(self)


def _offline_settings() -> Settings:
    return Settings(
        goat_base_url="https://mock.goat.local/v1",
        goat_api_key="test-key",
        goat_enforce_zdr=True,
    )


def test_migration_004_is_additive_and_defines_pod_executions() -> None:
    sql_text = MIGRATION_004_PATH.read_text(encoding="utf-8")
    non_comment_sql = "\n".join(
        line for line in sql_text.splitlines() if not line.lstrip().startswith("--")
    )
    upper = " ".join(non_comment_sql.split()).upper()
    assert "CREATE TABLE IF NOT EXISTS POD_EXECUTIONS" in upper
    assert "DROP TABLE" not in upper
    assert "TRUNCATE" not in upper
    assert "ADD COLUMN IF NOT EXISTS COUNTER_PROPOSAL TEXT NULL" in upper
    assert "ADD COLUMN IF NOT EXISTS RESULT_SUMMARY TEXT NULL" in upper


def test_single_worker_lock_refuses_claim_when_task_already_running() -> None:
    db = _FakeDbPool()
    now = datetime.now(UTC)

    running_id = str(uuid4())
    approved_id = str(uuid4())
    db.luna_tasks[running_id] = {
        "task_id": running_id,
        "user_prompt": "Already running",
        "target_seat": "#3",
        "status": "running",
        "created_at": now - timedelta(minutes=5),
    }
    db.luna_tasks[approved_id] = {
        "task_id": approved_id,
        "user_prompt": "Waiting approved task",
        "target_seat": "#4",
        "status": "approved",
        "created_at": now,
    }

    claimed = claim_next_approved_task(db)
    assert claimed is None
    assert db.luna_tasks[approved_id]["status"] == "approved"


def test_claim_next_approved_task_picks_oldest_and_uses_skip_locked() -> None:
    db = _FakeDbPool()
    now = datetime.now(UTC)

    newer_id = str(uuid4())
    older_id = str(uuid4())
    db.luna_tasks[newer_id] = {
        "task_id": newer_id,
        "user_prompt": "Newer task",
        "target_seat": "#2",
        "status": "approved",
        "created_at": now,
    }
    db.luna_tasks[older_id] = {
        "task_id": older_id,
        "user_prompt": "Older overridden task",
        "target_seat": "#3",
        "status": "overridden",
        "created_at": now - timedelta(minutes=10),
    }

    claimed = claim_next_approved_task(db)
    assert claimed is not None
    assert claimed["task_id"] == older_id
    assert claimed["status"] == "running"
    assert claimed["claimed_from_status"] == "overridden"
    assert db.luna_tasks[older_id]["status"] == "running"
    assert db.luna_tasks[newer_id]["status"] == "approved"
    assert any("FOR UPDATE SKIP LOCKED" in sql for sql, _ in db.queries)


@pytest.mark.anyio
async def test_counter_approved_seat4_resolves_counter_proposal_and_runs_4_to_5() -> None:
    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    counter_spec = "XAU 15m, UTC 00:00-06:00, >=100 trades, fixed 1:2 R:R"

    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": "Run bloated 50-indicator XAU grid search",
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {"approved_via": "nova_counter"},
        "counter_proposal": counter_spec,
        "created_at": now,
    }
    db.nova_audits.append(
        {
            "audit_id": str(uuid4()),
            "task_id": task_id,
            "verdict": "counter",
            "counter_proposal": counter_spec,
        }
    )

    claimed = claim_next_approved_task(db)
    assert claimed is not None

    seen_calls: list[dict[str, Any]] = []

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_calls.append(body)
        model = body["model"]

        if model == "deepseek/deepseek-v4-pro":
            # Seat #4 Quant response
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "15m",
                                        "session_utc": "00:00-06:00",
                                        "entry_rule": "Asia session range breakout",
                                        "exit_rule": "1:2 R:R fixed TP/SL",
                                        "min_trades": 100,
                                        "rr_target": 2.0,
                                        "spread_points": 18.0,
                                        "slippage_points": 3.0,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 80},
                },
            )

        if model == "deepseek/deepseek-v4-flash":
            # Seat #5 Engine-5 report formatter
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "Engine-5 XAU 15m (00:00-06:00 UTC) completed >=100 trades "
                                    "with deterministic spread/slippage and OOS split."
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 45},
                },
            )

        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert isinstance(result, PodExecutionResult)
    assert result.execution_id is not None
    assert result.task_id == task_id
    assert result.seat_id == "4"
    assert result.effective_spec == counter_spec
    assert result.persona_used == "Quant -> Engine-5"
    assert result.model_used == "deepseek/deepseek-v4-pro -> deepseek/deepseek-v4-flash"
    assert result.is_standby is False
    assert result.ready_for_blind_qa is True

    # Verify #4 -> #5 invocation order and that Quant received Nova's counter_proposal
    assert [c["model"] for c in seen_calls] == [
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4-flash",
    ]
    assert seen_calls[0]["messages"][-1]["content"] == counter_spec

    # Verify deterministic Engine-5 backtest metrics & OOS split
    bt = result.artifact_json["backtest_metrics"]
    assert bt["trade_count"] >= 100
    assert "win_rate" in bt
    assert "profit_factor" in bt
    assert "max_drawdown_usd" in bt
    assert "expectancy_usd" in bt
    assert "in_sample" in result.artifact_json["oos_split"]
    assert "out_of_sample" in result.artifact_json["oos_split"]

    # Persisted to pod_executions, and luna_tasks stays 'running' for Blind QA
    assert len(db.pod_executions) == 1
    assert db.pod_executions[0]["effective_spec"] == counter_spec
    assert db.luna_tasks[task_id]["status"] == "running"
    assert db.luna_tasks[task_id]["result_summary"] == result.summary_text


@pytest.mark.anyio
async def test_single_shot_seats_and_overridden_task_use_exact_models() -> None:
    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    original_prompt = "Build Telegram webhook retry helper"

    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": original_prompt,
        "intent_lane": "task_intake",
        "target_seat": "#3",
        "status": "overridden",
        "metadata": {},
        "created_at": now,
    }
    db.nova_audits.append(
        {
            "audit_id": str(uuid4()),
            "task_id": task_id,
            "verdict": "counter",
            "counter_proposal": "Do not build retry helper",
        }
    )

    claimed = claim_next_approved_task(db)
    assert claimed is not None

    seen_models: list[str] = []

    def _mock_koda(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": "Implemented bounded exponential backoff helper.",
                                    "deliverable": {"module": "bot/retry.py"},
                                    "key_points": ["Max 3 retries", "Jittered delay"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_koda)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert seen_models == ["moonshotai/Kimi-K3"]
    assert result.seat_id == "3"
    assert result.persona_used == "Koda"
    assert result.model_used == "moonshotai/Kimi-K3"
    # Overridden task must execute the original user_prompt, not Nova's counter_proposal
    assert result.effective_spec == original_prompt
    assert result.summary_text == "Implemented bounded exponential backoff helper."
    assert len(db.pod_executions) == 1


@pytest.mark.anyio
async def test_seat4_1m_spec_honors_timeframe_and_trade_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod

    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    spec_1m = "XAU/USD 1m, UTC 00:00-06:00, 100-130 trades, fixed 1:2 R:R"

    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": spec_1m,
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {},
        "created_at": now,
    }

    claimed = claim_next_approved_task(db)
    assert claimed is not None

    sim_calls: list[dict[str, Any]] = []
    real_sim = pod_dispatcher_mod.simulate_xau_rr_strategy

    def _spy_sim(**kwargs: Any) -> Any:
        sim_calls.append(kwargs)
        return real_sim(**kwargs)

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _spy_sim)

    seen_calls: list[dict[str, Any]] = []

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_calls.append(body)
        model = body["model"]

        if model == "deepseek/deepseek-v4-pro":
            # Simulate Quant mis-defaulting timeframe to "15m" and omitting max_trades
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "15m",
                                        "session_utc": "00:00-06:00",
                                        "entry_rule": "1m breakout",
                                        "exit_rule": "1:2 R:R fixed TP/SL",
                                        "min_trades": 100,
                                        "rr_target": 2.0,
                                        "spread_points": 18.0,
                                        "slippage_points": 3.0,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 80},
                },
            )

        if model == "deepseek/deepseek-v4-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "XAU/USD 1m (00:00-06:00 UTC) completed 100-130 trades "
                                    "with deterministic spread/slippage and OOS split."
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 45},
                },
            )

        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert len(sim_calls) == 1
    assert sim_calls[0]["timeframe"] == "1m"
    assert sim_calls[0]["max_trades"] == 130

    assert result.artifact_json["timeframe"] == "1m"
    assert result.artifact_json["strategy_spec"]["timeframe"] == "1m"
    assert result.artifact_json["strategy_spec"]["max_trades"] == 130
    assert result.artifact_json["backtest_metrics"]["timeframe"] == "1m"
    assert 100 <= result.artifact_json["backtest_metrics"]["trade_count"] <= 130

    engine5_payload = json.loads(seen_calls[1]["messages"][-1]["content"])
    assert engine5_payload["timeframe"] == "1m"
    assert engine5_payload["backtest_metrics"]["timeframe"] == "1m"
    assert "XAU/USD 1m" in result.summary_text


@pytest.mark.anyio
async def test_execute_quant_pipeline_po3_archetype_and_slippage_sensitivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod

    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    spec_po3 = (
        "STRAT_PO3_15M_IFVG_V1: XAU/USD 15m NY session 14:00-17:00 UTC, "
        "1H bias, compression <= 0.6x ATR, sweep + IFVG, >= 100 trades, 1:1.5 R:R"
    )
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": spec_po3,
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {},
        "created_at": now,
    }
    claimed = claim_next_approved_task(db)
    assert claimed is not None

    sim_calls: list[dict[str, Any]] = []
    real_sim = pod_dispatcher_mod.simulate_xau_rr_strategy

    def _spy_sim(**kwargs: Any) -> Any:
        sim_calls.append(kwargs)
        return real_sim(**kwargs)

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _spy_sim)

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "deepseek/deepseek-v4-pro":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "15m",
                                        "min_trades": 100,
                                        "spread_points": 18.0,
                                        "slippage_points": 3.0,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 60},
                },
            )
        if model == "deepseek/deepseek-v4-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 10},
                },
            )
        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert len(sim_calls) == 1
    assert sim_calls[0]["archetype"] == "ny_po3_ifvg"
    assert sim_calls[0]["session_window"] == "14:00-17:00 UTC"
    assert sim_calls[0]["rr_target"] == 1.5

    assert result.artifact_json["archetype"] == "ny_po3_ifvg"
    assert result.artifact_json["session_window"] == "14:00-17:00 UTC"
    assert result.artifact_json["rr_ratio"] == 1.5
    ss = result.artifact_json["slippage_sensitivity"]
    for key in ("pf_1x", "pf_1_5x", "pf_2x", "exp_1x", "exp_2x"):
        assert key in ss
    assert "1x/1.5x/2x" in result.summary_text
    assert "PF" in result.summary_text


@pytest.mark.anyio
async def test_nova_counter_preserves_raw_prompt_po3_archetype_session_and_rr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod

    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    raw_prompt = (
        "STRAT_PO3_15M_IFVG_V1: XAU/USD 15m NY session 09:00-12:00 EST, "
        "1H bias, compression <= 0.6x ATR, sweep + IFVG, min R:R 1.1"
    )
    counter_spec = (
        "Run one single-process MVP backtest on fixed dates, no optimization, require >=100 trades"
    )
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": raw_prompt,
        "raw_prompt": raw_prompt,
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "counter_proposal": counter_spec,
        "metadata": {"approved_via": "nova_counter", "counter_proposal": counter_spec},
        "created_at": now,
    }
    claimed = claim_next_approved_task(db)
    assert claimed is not None
    claimed["raw_prompt"] = raw_prompt

    sim_calls: list[dict[str, Any]] = []
    real_sim = pod_dispatcher_mod.simulate_xau_rr_strategy

    def _spy_sim(**kwargs: Any) -> Any:
        sim_calls.append(kwargs)
        return real_sim(**kwargs)

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _spy_sim)

    seen_quant_prompts: list[str] = []

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "deepseek/deepseek-v4-pro":
            seen_quant_prompts.append(body["messages"][-1]["content"])
            # Even if Quant defaults to asian_breakout / 2.0, combined_spec must preserve PO3
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "15m",
                                        "archetype": "asian_breakout",
                                        "session_window": "00:00-06:00 UTC",
                                        "min_trades": 100,
                                        "rr_ratio": 2.0,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 60},
                },
            )
        if model == "deepseek/deepseek-v4-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 10},
                },
            )
        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert len(seen_quant_prompts) == 1
    assert counter_spec in seen_quant_prompts[0]
    assert "STRAT_PO3_15M_IFVG_V1" in seen_quant_prompts[0]

    assert len(sim_calls) == 1
    assert sim_calls[0]["archetype"] == "ny_po3_ifvg"
    assert sim_calls[0]["session_window"] == "14:00-17:00 UTC"
    assert sim_calls[0]["rr_target"] == 1.1

    assert result.artifact_json["archetype"] == "ny_po3_ifvg"
    assert result.artifact_json["session_window"] == "14:00-17:00 UTC"
    assert result.artifact_json["rr_ratio"] == 1.1


@pytest.mark.anyio
async def test_london_breakout_target_r_overrides_quant_asian_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod

    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    spec_london = (
        "XAU/USD 15m London session breakout (07:00-10:00 UTC), "
        "opening range breakout with target=1.8R, >= 100 trades"
    )
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": spec_london,
        "raw_prompt": spec_london,
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {},
        "created_at": now,
    }
    claimed = claim_next_approved_task(db)
    assert claimed is not None

    sim_calls: list[dict[str, Any]] = []
    real_sim = pod_dispatcher_mod.simulate_xau_rr_strategy

    def _spy_sim(**kwargs: Any) -> Any:
        sim_calls.append(kwargs)
        return real_sim(**kwargs)

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _spy_sim)

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "deepseek/deepseek-v4-pro":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "15m",
                                        "archetype": "asian_breakout",
                                        "session_window": "00:00-06:00 UTC",
                                        "min_trades": 100,
                                        "rr_target": 2.0,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 60},
                },
            )
        if model == "deepseek/deepseek-v4-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 10},
                },
            )
        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert len(sim_calls) == 1
    assert sim_calls[0]["archetype"] == "london_breakout"
    assert sim_calls[0]["session_window"] == "07:00-10:00 UTC"
    assert sim_calls[0]["rr_target"] == 1.8

    assert result.artifact_json["archetype"] == "london_breakout"
    assert result.artifact_json["session_window"] == "07:00-10:00 UTC"
    assert result.artifact_json["rr_ratio"] == 1.8


@pytest.mark.anyio
async def test_three_candle_breakout_overrides_asian_context_and_defaults_5m_08_17(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod

    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    spec_3c = (
        "STRAT_3C_5M_BREAKOUT_V1: XAU/USD 5m 3-candle impulse/pause breakout near 15m HTF "
        "PDH/PDL and Asian High/Low (00:00-07:00 UTC) levels, 2.3R and 3.0R targets, >= 100 trades"
    )
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": spec_3c,
        "raw_prompt": spec_3c,
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {},
        "created_at": now,
    }
    claimed = claim_next_approved_task(db)
    assert claimed is not None

    sim_calls: list[dict[str, Any]] = []
    real_sim = pod_dispatcher_mod.simulate_xau_rr_strategy

    def _spy_sim(**kwargs: Any) -> Any:
        sim_calls.append(kwargs)
        return real_sim(**kwargs)

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _spy_sim)

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "deepseek/deepseek-v4-pro":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "15m",
                                        "archetype": "asian_breakout",
                                        "session_window": "00:00-06:00 UTC",
                                        "min_trades": 100,
                                        "rr_ratio": 2.0,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 60},
                },
            )
        if model == "deepseek/deepseek-v4-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 10},
                },
            )
        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert len(sim_calls) == 1
    assert sim_calls[0]["archetype"] == "three_candle_breakout"
    assert sim_calls[0]["timeframe"] == "5m"
    assert sim_calls[0]["session_window"] == "08:00-17:00 UTC"
    assert sim_calls[0]["rr_target"] == 2.3

    assert result.artifact_json["archetype"] == "three_candle_breakout"
    assert result.artifact_json["timeframe"] == "5m"
    assert result.artifact_json["session_window"] == "08:00-17:00 UTC"
    assert result.artifact_json["rr_ratio"] == 2.3
    assert result.artifact_json["secondary_rr_comparison"]["rr_target"] == 3.0


@pytest.mark.anyio
async def test_volume_profile_va_routes_strat_dat_va_15m_07_18_and_2r(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod

    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    spec_va = (
        "STRAT_DAT_VA_15M_V1: XAU/USD prior-day 70% Volume Profile Value Area (00:00-23:45 UTC) "
        "VAH/VAL breakout with 1H EMA trend, 20-day ATR percentile, and same-slot RVOL filter"
    )
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": spec_va,
        "raw_prompt": spec_va,
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {},
        "created_at": now,
    }
    claimed = claim_next_approved_task(db)
    assert claimed is not None

    sim_calls: list[dict[str, Any]] = []
    real_sim = pod_dispatcher_mod.simulate_xau_rr_strategy

    def _spy_sim(**kwargs: Any) -> Any:
        sim_calls.append(kwargs)
        return real_sim(**kwargs)

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _spy_sim)

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "deepseek/deepseek-v4-pro":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "5m",
                                        "archetype": "asian_breakout",
                                        "session_window": "00:00-06:00 UTC",
                                        "min_trades": 100,
                                        "rr_ratio": 1.5,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 60},
                },
            )
        if model == "deepseek/deepseek-v4-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 10},
                },
            )
        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert len(sim_calls) == 1
    assert sim_calls[0]["archetype"] == "volume_profile_va"
    assert sim_calls[0]["timeframe"] == "15m"
    assert sim_calls[0]["session_window"] == "07:00-18:00 UTC"
    assert sim_calls[0]["rr_target"] == 2.0

    assert result.artifact_json["archetype"] == "volume_profile_va"
    assert result.artifact_json["timeframe"] == "15m"
    assert result.artifact_json["session_window"] == "07:00-18:00 UTC"
    assert result.artifact_json["rr_ratio"] == 2.0
    assert "volume_profile_va" in result.summary_text


def test_seat_and_chat_prompts_include_xau_pip_convention() -> None:
    from aurelia.telegram_bridge import LUNA_TELEGRAM_SYSTEM_PROMPT
    from bot.luna_fast_lane import FAST_LANE_CHAT_SYSTEM_PROMPT
    from core.blind_qa import RED_TEAM_SYSTEM_PROMPT, VERITAS_SYSTEM_PROMPT
    from core.nova_gate import NOVA_SYSTEM_PROMPT
    from core.pod_dispatcher import ENGINE5_SYSTEM_PROMPT, QUANT_SYSTEM_PROMPT

    for prompt in (
        NOVA_SYSTEM_PROMPT,
        QUANT_SYSTEM_PROMPT,
        ENGINE5_SYSTEM_PROMPT,
        VERITAS_SYSTEM_PROMPT,
        RED_TEAM_SYSTEM_PROMPT,
    ):
        assert "1 pip = $0.10" in prompt
        assert "100 pips = $10.00" in prompt

    for chat_prompt in (LUNA_TELEGRAM_SYSTEM_PROMPT, FAST_LANE_CHAT_SYSTEM_PROMPT):
        assert "1 pip = $0.10 (100 pips = $10.00)" in chat_prompt


@pytest.mark.anyio
async def test_pod_dispatcher_parses_pip_bounds_and_formats_pip_summary() -> None:
    from core.pod_dispatcher import _execute_quant_pipeline, _extract_pip_bounds

    bounds = _extract_pip_bounds("Run 15m asian_breakout with stop 100 pips and max spread 3 pips")
    assert bounds["sl_pips"] == 100.0
    assert bounds["sl_usd"] == 10.0
    assert bounds["sl_distance_points"] == 1000.0
    assert bounds["spread_pips"] == 3.0
    assert bounds["spread_usd"] == 0.30
    assert bounds["spread_points"] == 30.0

    db = _FakeDbPool()

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body.get("model")
        if model == "deepseek/deepseek-v4-pro":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "symbol": "XAU/USD",
                                        "timeframe": "15m",
                                        "archetype": "asian_breakout",
                                        "session_window": "00:00-06:00 UTC",
                                        "min_trades": 100,
                                        "rr_ratio": 2.0,
                                        "spread_points": 18.0,
                                        "slippage_points": 3.0,
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40},
                },
            )
        if model == "deepseek/deepseek-v4-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 10},
                },
            )
        raise AssertionError(f"Unexpected model invoked: {model}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        _, _, _, artifact_json, summary_text, _, _ = await _execute_quant_pipeline(
            effective_spec="15m asian_breakout 1:2 R:R",
            router=router,
        )

    bt = artifact_json["backtest_metrics"]
    assert bt["pip_size"] == 0.10
    assert bt["spread_pips"] == 1.8
    assert bt["slippage_pips"] == 0.3
    assert bt["avg_stop_pips"] == 100.0
    assert "1.8 pips ($0.18) spread, 0.3 pips ($0.03) slippage" in summary_text
