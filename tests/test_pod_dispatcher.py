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
            seat_id="1",
            role="Principal Engineer",
            pod="architecture",
            primary_name="Nova",
            primary_model="qwen4-max",
            standby_name="Escalation",
            standby_model="claude-sonnet-5.5",
            standby_badge="[Escalation: claude-sonnet-5.5]",
            daily_cap_usd=0.50,
            is_active=True,
        ),
        SeatConfig(
            seat_id="2",
            role="XAU Strategy Architect",
            pod="quant",
            primary_name="Alpha",
            primary_model="glm-5.3",
            standby_name="Escalation",
            standby_model="claude-sonnet-5.5",
            standby_badge="[Escalation: claude-sonnet-5.5]",
            daily_cap_usd=0.40,
            is_active=True,
        ),
        SeatConfig(
            seat_id="3",
            role="Software Engineer",
            pod="engineering",
            primary_name="Koda",
            primary_model="gpt-5.6-sol",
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
            primary_model="deepseek-v4-pro",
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
            primary_model="gemini-3.8-flash",
            standby_name="Cipher",
            standby_model="z-ai/glm-5.3-flash",
            standby_badge="[Standby: Cipher]",
            daily_cap_usd=1.30,
            is_active=True,
        ),
        SeatConfig(
            seat_id="6",
            role="QA, Security & Compliance Auditor",
            pod="qa",
            primary_name="Veritas",
            primary_model="glm-5.3",
            daily_cap_usd=0.40,
            is_active=True,
        ),
        SeatConfig(
            seat_id="8",
            role="Dedicated Sandbox Builder",
            pod="dev",
            primary_name="Forge",
            primary_model="moonshotai/Kimi-K2.7-Code",
            standby_name="Escalation",
            standby_model="claude-sonnet-5.5",
            standby_badge="[Escalation: claude-sonnet-5.5]",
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

        if "SELECT task_id::text FROM luna_tasks WHERE metadata->>'proposal_id'" in normalized:
            pid = str(params[0])
            for t in self.db.luna_tasks.values():
                if (t.get("metadata") or {}).get("proposal_id") == pid:
                    return _FakeResult(one=(t["task_id"],))
            return _FakeResult(one=None)

        if "INSERT INTO luna_tasks" in normalized:
            tid = str(params[0])
            raw_meta = params[2].obj if hasattr(params[2], "obj") else params[2]
            inferred_seat = "#5" if "'#5'" in normalized else "#4"
            self.db.luna_tasks[tid] = {
                "task_id": tid,
                "user_prompt": params[1],
                "intent_lane": "task_intake",
                "target_seat": inferred_seat,
                "status": "approved",
                "metadata": dict(raw_meta) if isinstance(raw_meta, dict) else {},
                "created_at": datetime.now(UTC),
            }
            return _FakeResult()

        if "UPDATE luna_tasks SET status = %s" in normalized:
            status, tid = params[0], str(params[1])
            if tid in self.db.luna_tasks:
                self.db.luna_tasks[tid]["status"] = status
            return _FakeResult()

        if "UPDATE luna_tasks SET metadata = COALESCE" in normalized:
            patch_meta, tid = params[0], str(params[1])
            patch_obj = patch_meta.obj if hasattr(patch_meta, "obj") else patch_meta
            if tid in self.db.luna_tasks and isinstance(patch_obj, dict):
                existing = self.db.luna_tasks[tid].setdefault("metadata", {})
                if isinstance(existing, dict):
                    existing.update(patch_obj)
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
                }
            )
            return _FakeResult(one=(qa_id,))

        if "FROM paper_candidates WHERE LOWER(status) IN" in normalized:
            cnt = sum(
                1
                for c in self.db.paper_candidates
                if str(c.get("status", "")).lower() in {"promoted", "active"}
                and not c.get("shadow_paused", False)
            )
            return _FakeResult(one=(cnt,))

        if "SELECT created_at FROM strategy_proposals" in normalized:
            if not self.db.strategy_proposals:
                return _FakeResult(one=None)
            ordered = sorted(
                self.db.strategy_proposals,
                key=lambda p: p["created_at"],
                reverse=True,
            )
            return _FakeResult(one=(ordered[0]["created_at"],))

        if "SELECT COUNT(*) FROM strategy_proposals WHERE created_at >=" in normalized:
            cutoff = params[0]
            cnt = sum(1 for p in self.db.strategy_proposals if p["created_at"] >= cutoff)
            return _FakeResult(one=(cnt,))

        if "FROM strategy_proposals WHERE status IN ('DROPPED', 'RETIRED')" in normalized:
            rows = [
                (p["archetype"], p["status"], p.get("failure_reason"))
                for p in self.db.strategy_proposals
                if p.get("status") in {"DROPPED", "RETIRED"} and p.get("failure_reason")
            ]
            return _FakeResult(all_rows=rows)

        if "SELECT proposal_id, status FROM strategy_proposals WHERE spec_hash = %s" in normalized:
            sh = str(params[0])
            for p in self.db.strategy_proposals:
                if p.get("spec_hash") == sh:
                    return _FakeResult(one=(p["proposal_id"], p["status"]))
            return _FakeResult(one=None)

        if "FROM strategy_proposals WHERE proposal_id::text = %s" in normalized:
            pid = str(params[0])
            for p in self.db.strategy_proposals:
                if p.get("proposal_id") == pid:
                    return _FakeResult(
                        one=(
                            p["proposal_id"],
                            p["spec_hash"],
                            p["archetype"],
                            p["timeframe"],
                            p["session_start_utc"],
                            p["session_end_utc"],
                            p.get("spec_json", {}),
                            p["status"],
                            p.get("proposed_by", "#2"),
                        )
                    )
            return _FakeResult(one=None)

        if "FROM strategy_proposals WHERE status = 'PROPOSED'" in normalized:
            rows = [
                (
                    p["proposal_id"],
                    p["spec_hash"],
                    p["archetype"],
                    p["timeframe"],
                    p["session_start_utc"],
                    p["session_end_utc"],
                    p.get("spec_json", {}),
                    p["status"],
                    p.get("proposed_by", "#2"),
                )
                for p in self.db.strategy_proposals
                if p.get("status") == "PROPOSED"
            ]
            return _FakeResult(all_rows=rows)

        if "UPDATE strategy_proposals SET status = 'DROPPED'" in normalized:
            reason, updated_at, pid = params[0], params[1], str(params[2])
            for p in self.db.strategy_proposals:
                if p.get("proposal_id") == pid:
                    p["status"] = "DROPPED"
                    p["failure_reason"] = reason
                    p["approved_by"] = "#4"
                    p["updated_at"] = updated_at
            return _FakeResult()

        if "UPDATE strategy_proposals SET status = 'ROUTED'" in normalized:
            updated_at, pid = params[0], str(params[1])
            for p in self.db.strategy_proposals:
                if p.get("proposal_id") == pid:
                    p["status"] = "ROUTED"
                    p["approved_by"] = "#4"
                    p["updated_at"] = updated_at
            return _FakeResult()

        if "INSERT INTO strategy_proposals" in normalized:
            raw_spec = params[6].obj if hasattr(params[6], "obj") else params[6]
            prop = {
                "proposal_id": str(params[0]),
                "spec_hash": str(params[1]),
                "archetype": str(params[2]),
                "timeframe": str(params[3]),
                "session_start_utc": str(params[4]),
                "session_end_utc": str(params[5]),
                "spec_json": dict(raw_spec) if isinstance(raw_spec, dict) else {},
                "status": "PROPOSED",
                "failure_reason": None,
                "created_at": params[7],
                "updated_at": params[8],
            }
            self.db.strategy_proposals.append(prop)
            return _FakeResult()

        if "INSERT INTO seat_scorecards" in normalized:
            sid = str(params[0])
            sname = str(params[1])
            app_inc = int(params[2])
            rej_inc = int(params[3])
            win_inc = int(params[4])
            ret_inc = int(params[5])
            init_consec = int(params[6])
            existing = self.db.seat_scorecards.get(sid)
            if existing is None:
                existing = {
                    "seat_id": sid,
                    "seat_name": sname,
                    "approvals": app_inc,
                    "rejections_caught": rej_inc,
                    "shadow_wins": win_inc,
                    "shadow_retirements": ret_inc,
                    "consecutive_failures": init_consec,
                    "strict_mode": init_consec >= 3,
                    "updated_at": datetime.now(UTC),
                }
                self.db.seat_scorecards[sid] = existing
            else:
                existing["seat_name"] = sname
                existing["approvals"] += app_inc
                existing["rejections_caught"] += rej_inc
                existing["shadow_wins"] += win_inc
                existing["shadow_retirements"] += ret_inc
                if "consecutive_failures = 0" in normalized:
                    existing["consecutive_failures"] = 0
                    existing["strict_mode"] = False
                elif "consecutive_failures + 1" in normalized:
                    existing["consecutive_failures"] += 1
                    existing["strict_mode"] = existing["consecutive_failures"] >= 3
            return _FakeResult(
                one=(
                    existing["seat_id"],
                    existing["seat_name"],
                    existing["approvals"],
                    existing["rejections_caught"],
                    existing["shadow_wins"],
                    existing["shadow_retirements"],
                    existing["consecutive_failures"],
                    existing["strict_mode"],
                    existing["updated_at"],
                )
            )

        if "SELECT strict_mode FROM seat_scorecards WHERE seat_id = %s" in normalized:
            sid = str(params[0])
            sc = self.db.seat_scorecards.get(sid)
            return _FakeResult(one=(sc["strict_mode"],) if sc else None)

        if "FROM seat_scorecards ORDER BY seat_id ASC" in normalized:
            rows = [
                (
                    sc["seat_id"],
                    sc["seat_name"],
                    sc["approvals"],
                    sc["rejections_caught"],
                    sc["shadow_wins"],
                    sc["shadow_retirements"],
                    sc["consecutive_failures"],
                    sc["strict_mode"],
                    sc["updated_at"],
                )
                for _, sc in sorted(self.db.seat_scorecards.items())
            ]
            return _FakeResult(all_rows=rows)

        return _FakeResult()


class _FakeDbPool:
    def __init__(self) -> None:
        self.luna_tasks: dict[str, dict[str, Any]] = {}
        self.nova_audits: list[dict[str, Any]] = []
        self.pod_executions: list[dict[str, Any]] = []
        self.qa_verdicts: list[dict[str, Any]] = []
        self.paper_candidates: list[dict[str, Any]] = []
        self.strategy_proposals: list[dict[str, Any]] = []
        self.seat_scorecards: dict[str, dict[str, Any]] = {}
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @contextmanager
    def connection(self):
        yield _FakeConn(self)


def _offline_settings() -> Settings:
    return Settings(
        _env_file=None,
        roster_profile="canonical",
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
    counter_spec = (
        "STRAT_SMA18_5M_V1 sma_18_2candle_breakout XAU 5m, "
        "UTC 07:00-18:00, >=100 trades, fixed 1:2 R:R"
    )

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

        if model == "deepseek-v4-pro":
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
                                        "archetype": "sma_18_2candle_breakout",
                                        "timeframe": "5m",
                                        "session_utc": "07:00-18:00 UTC",
                                        "entry_rule": "18-SMA 2-candle breakout setup",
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

        if model == "gemini-3.8-flash":
            # Seat #5 Engine-5 report formatter
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "Engine-5 XAU 5m (08:00-17:00 UTC) completed >=100 trades "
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
    assert result.model_used == "deepseek-v4-pro -> gemini-3.8-flash"
    assert result.is_standby is False
    assert result.ready_for_blind_qa is True
    assert result.artifact_json["lineage"]["archetype"] == "sma_18_2candle_breakout"
    assert result.artifact_json["lineage"]["timeframe"] == "5m"
    assert result.artifact_json["lineage"]["spec_hash"]

    # Verify #4 -> #5 invocation order and that Quant received Nova's counter_proposal
    assert [c["model"] for c in seen_calls] == [
        "deepseek-v4-pro",
        "gemini-3.8-flash",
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

    assert seen_models == ["gpt-5.6-sol"]
    assert result.seat_id == "3"
    assert result.persona_used == "Koda"
    assert result.model_used == "gpt-5.6-sol"
    # Overridden task must execute the original user_prompt, not Nova's counter_proposal
    assert result.effective_spec == original_prompt
    assert result.summary_text == "Implemented bounded exponential backoff helper."
    assert len(db.pod_executions) == 1


@pytest.mark.anyio
async def test_seat4_1m_spec_honors_timeframe_and_trade_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod
    from aurelia.xau_backtester import BacktestMetrics

    db = _FakeDbPool()
    now = datetime.now(UTC)
    task_id = str(uuid4())
    spec_1m = "XAU/USD 1m sma_18_2candle_breakout, UTC 07:00-17:00, 100-130 trades, fixed 1:2 R:R"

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

    def _spy_sim(**kwargs: Any) -> BacktestMetrics:
        sim_calls.append(kwargs)
        return BacktestMetrics(
            seed=42,
            rr_target=float(kwargs["rr_target"]),
            nominal_rr=float(kwargs["rr_target"]),
            spread_points=float(kwargs["spread_points"]),
            slippage_points=float(kwargs["slippage_points"]),
            net_rr_after_costs=1.8,
            total_signals=140,
            spread_rejected_signals=5,
            executed_trades=120,
            wins=54,
            losses=66,
            win_rate=0.45,
            gross_pnl_usd=1800.0,
            net_pnl_usd=1200.0,
            expectancy_per_trade_usd=10.0,
            profit_factor=1.35,
            max_drawdown_usd=450.0,
            max_drawdown_pct=4.5,
            account_equity=10000.0,
            risk_pct=1.0,
            trade_log=[
                {
                    "outcome": "WIN" if i % 2 == 0 else "LOSS",
                    "pnl_usd": 20.0 if i % 2 == 0 else -10.0,
                }
                for i in range(120)
            ],
            timeframe=str(kwargs["timeframe"]),
            archetype=str(kwargs["archetype"]),
            session_window=str(kwargs["session_window"]),
            slippage_sensitivity={
                "pf_1x": 1.35,
                "pf_1_5x": 1.25,
                "pf_2x": 1.15,
                "exp_1x": 10.0,
                "exp_2x": 5.0,
            },
            spread_pips=1.8,
            slippage_pips=0.3,
            avg_stop_pips=50.0,
        )

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _spy_sim)

    seen_calls: list[dict[str, Any]] = []

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_calls.append(body)
        model = body["model"]

        if model == "deepseek-v4-pro":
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

        if model == "gemini-3.8-flash":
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
        if model == "deepseek-v4-pro":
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
        if model == "gemini-3.8-flash":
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
        if model == "deepseek-v4-pro":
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
        if model == "gemini-3.8-flash":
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
async def test_london_breakout_unimplemented_dispatches_track_b_forge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unimplemented archetype (london_breakout) routes to Track B #8 Forge + 3/4 merge."""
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

    monkeypatch.setattr(
        pod_dispatcher_mod,
        "run_forge_worktree_checks",
        lambda **kw: {
            "passed": True,
            "output": "ruff + pytest green",
            "worktree_path": "../au-playground",
            "branch": kw["branch"],
            "diff": "+def _simulate_london_breakout(): pass",
        },
    )

    invoked_seats: list[str] = []

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        sys_msg = str((body.get("messages") or [{}])[0].get("content") or "")
        if model == "deepseek-v4-pro":
            invoked_seats.append("#4")
            content = json.dumps(
                {
                    "symbol": "XAU/USD",
                    "timeframe": "15m",
                    "archetype": "asian_breakout",
                    "session_window": "00:00-06:00 UTC",
                    "min_trades": 100,
                    "rr_target": 2.0,
                }
            )
        elif model == "moonshotai/Kimi-K2.7-Code":
            invoked_seats.append("#8")
            content = json.dumps(
                {
                    "summary": "Implemented london_breakout simulator",
                    "files_changed": ["src/aurelia/xau_backtester.py"],
                    "patch_notes": "Added deterministic 15m London breakout.",
                }
            )
        elif model == "gpt-5.6-sol" or "Sylvie" in sys_msg:
            invoked_seats.append("#3")
            content = json.dumps({"approved": True, "notes": "Clean diff."})
        elif model == "qwen4-max" or "Nova" in sys_msg:
            invoked_seats.append("#1")
            content = json.dumps({"approved": True, "notes": "Tests green."})
        else:
            raise AssertionError(f"Unexpected model invoked: {model}")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        result = await execute_claimed_task(claimed, db, router)

    assert invoked_seats == ["#4", "#8", "#3", "#1"]
    assert result.ready_for_blind_qa is False
    assert result.artifact_json["track"] == "B"
    assert result.artifact_json["archetype"] == "london_breakout"
    assert result.artifact_json["worktree_branch"] == "exp/strat-london_breakout"
    pkt = result.artifact_json["merge_packet"]
    assert pkt is not None
    assert pkt["nova_approved"] is True
    assert pkt["sylvie_approved"] is True
    assert pkt["quorum_votes"] == 2
    assert pkt["quorum_required"] == 3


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
        if model == "deepseek-v4-pro":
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
        if model == "gemini-3.8-flash":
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
        if model == "deepseek-v4-pro":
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
        if model == "gemini-3.8-flash":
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
async def test_pod_dispatcher_parses_pip_bounds_and_formats_pip_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod
    from aurelia.xau_backtester import BacktestMetrics
    from core.pod_dispatcher import _execute_quant_pipeline, _extract_pip_bounds

    bounds = _extract_pip_bounds("Run 15m asian_breakout with stop 100 pips and max spread 3 pips")
    assert bounds["sl_pips"] == 100.0
    assert bounds["sl_usd"] == 10.0
    assert bounds["sl_distance_points"] == 1000.0
    assert bounds["spread_pips"] == 3.0
    assert bounds["spread_usd"] == 0.30
    assert bounds["spread_points"] == 30.0

    captured_kwargs: dict[str, Any] = {}

    def _mock_sim(**kwargs: Any) -> BacktestMetrics:
        captured_kwargs.update(kwargs)
        rr = float(kwargs.get("rr_target") or 2.3)
        params = dict(kwargs.get("params") or {})
        return BacktestMetrics(
            seed=42,
            timeframe=str(kwargs["timeframe"]),
            archetype=str(kwargs["archetype"]),
            session_window=str(kwargs["session_window"]),
            rr_target=rr,
            nominal_rr=rr,
            spread_points=18.0,
            slippage_points=3.0,
            net_rr_after_costs=round(rr - 0.15, 4),
            total_signals=140,
            spread_rejected_signals=20,
            executed_trades=120,
            wins=60,
            losses=60,
            win_rate=0.50,
            gross_pnl_usd=2400.0,
            net_pnl_usd=1800.0,
            expectancy_per_trade_usd=15.0,
            profit_factor=1.50,
            max_drawdown_usd=350.0,
            max_drawdown_pct=3.5,
            account_equity=10000.0,
            risk_pct=1.0,
            trade_log=[],
            slippage_sensitivity={
                "pf_1x": 1.50,
                "pf_1_5x": 1.35,
                "pf_2x": 1.20,
                "exp_1x": 15.0,
                "exp_2x": 10.0,
            },
            spread_pips=1.8,
            slippage_pips=0.3,
            avg_stop_pips=float(params.get("sl_distance_points") or 1000.0) / 10.0,
        )

    monkeypatch.setattr(pod_dispatcher_mod, "simulate_xau_rr_strategy", _mock_sim)

    db = _FakeDbPool()

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body.get("model")
        if model == "deepseek-v4-pro":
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
                                        "archetype": "three_candle_breakout",
                                        "session_window": "08:00-17:00 UTC",
                                        "min_trades": 100,
                                        "rr_ratio": 2.3,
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
        if model == "gemini-3.8-flash":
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
            effective_spec="5m three_candle_breakout 1:2.3 R:R stop 100 pips",
            router=router,
        )

    bt = artifact_json["backtest_metrics"]
    assert bt["pip_size"] == 0.10
    assert bt["spread_pips"] == 1.8
    assert bt["slippage_pips"] == 0.3
    assert bt["avg_stop_pips"] == 100.0
    assert "1.8 pips ($0.18) spread, 0.3 pips ($0.03) slippage" in summary_text


@pytest.mark.anyio
async def test_alpha_ideation_cooldown_cap_dedup_and_ny_po3_ban() -> None:
    from core.pod_dispatcher import trigger_alpha_ideation_if_slot_open

    db = _FakeDbPool()
    db.strategy_proposals.append(
        {
            "proposal_id": "prev-drop-1",
            "spec_hash": "dropped-hash",
            "archetype": "ny_po3_ifvg",
            "timeframe": "15m",
            "session_start_utc": "14:00",
            "session_end_utc": "17:00",
            "status": "DROPPED",
            "failure_reason": "Under-sampled under 1.5x slippage",
            "created_at": datetime.now(UTC) - timedelta(hours=2),
            "updated_at": datetime.now(UTC) - timedelta(hours=2),
        }
    )

    llm_calls: list[dict[str, Any]] = []
    alpha_payload = {
        "archetype": "vwap_reclaim_breakout",
        "timeframe": "5m",
        "session_start_utc": "08:00",
        "session_end_utc": "16:30",
        "rr_ratio": 2.2,
        "min_trades": 120,
        "entry_rule": "5m close above session VWAP after liquidity sweep",
        "exit_rule": "2.2R TP, swing SL, 20:45 UTC flat cutoff",
        "rationale": "Avoids NY open chop.",
    }

    def _mock_alpha(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llm_calls.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(alpha_payload)}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 80},
            },
        )

    now = datetime.now(UTC)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_alpha)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        res1 = await trigger_alpha_ideation_if_slot_open(db, router, now_utc=now)
        assert res1["triggered"] is True
        assert res1["status"] == "ROUTED"
        assert res1["routed"] is True
        assert res1["routing_status"] == "ROUTED_TRACK_B"
        assert res1["track"] == "B"
        assert res1["target_executor"] == "#8 Forge (au-playground)"
        assert res1["task_id"] in db.luna_tasks
        assert db.luna_tasks[res1["task_id"]]["target_seat"] == "#4"
        assert db.luna_tasks[res1["task_id"]]["status"] == "approved"
        assert res1["archetype"] == "vwap_reclaim_breakout"
        assert len(llm_calls) == 1
        user_msg = llm_calls[0]["messages"][1]["content"]
        assert "Under-sampled under 1.5x slippage" in user_msg
        assert "1 pip = $0.10" in user_msg
        assert "20:45 UTC" in user_msg
        assert "ny_po3_ifvg" in user_msg

        # 30-min cooldown blocks at $0 LLM cost
        res_cd = await trigger_alpha_ideation_if_slot_open(
            db, router, now_utc=now + timedelta(minutes=10)
        )
        assert res_cd["triggered"] is False
        assert res_cd["reason"] == "cooldown_active"
        assert len(llm_calls) == 1

        # Duplicate spec_hash blocked after cooldown expires
        res_dup = await trigger_alpha_ideation_if_slot_open(
            db, router, now_utc=now + timedelta(minutes=35)
        )
        assert res_dup["triggered"] is False
        assert res_dup["reason"] == "duplicate_spec_hash"

        # Slot full (>= 3 active #6C) blocks at $0 LLM cost
        calls_before = len(llm_calls)
        db.paper_candidates = [
            {"status": "promoted", "shadow_paused": False},
            {"status": "promoted", "shadow_paused": False},
            {"status": "active", "shadow_paused": False},
        ]
        res_full = await trigger_alpha_ideation_if_slot_open(
            db, router, now_utc=now + timedelta(minutes=70)
        )
        assert res_full["triggered"] is False
        assert res_full["reason"] == "slots_full"
        assert len(llm_calls) == calls_before

        # Daily cap (6/day) blocks at $0 LLM cost
        db.paper_candidates = []
        for idx in range(5):
            db.strategy_proposals.append(
                {
                    "proposal_id": f"cap-{idx}",
                    "spec_hash": f"cap-hash-{idx}",
                    "archetype": "other",
                    "timeframe": "5m",
                    "session_start_utc": "08:00",
                    "session_end_utc": "12:00",
                    "status": "PROPOSED",
                    "failure_reason": None,
                    "created_at": now.replace(hour=0, minute=5) + timedelta(minutes=idx),
                    "updated_at": now,
                }
            )
        res_cap = await trigger_alpha_ideation_if_slot_open(
            db, router, now_utc=now + timedelta(hours=2)
        )
        assert res_cap["triggered"] is False
        assert res_cap["reason"] == "daily_cap_reached"
        assert len(llm_calls) == calls_before


@pytest.mark.anyio
async def test_track_b_merge_callback_enforces_3_of_4_quorum_and_enqueues_chronos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod
    from bot.nova_callbacks import handle_merge_callback

    db = _FakeDbPool()
    task_id = str(uuid4())
    db.luna_tasks[task_id] = {
        "task_id": task_id,
        "user_prompt": "Run asian_breakout 15m 1:2 R:R",
        "intent_lane": "task_intake",
        "target_seat": "#4",
        "status": "approved",
        "metadata": {"chat_id": "555000111"},
        "created_at": datetime.now(UTC),
    }

    monkeypatch.setattr(
        pod_dispatcher_mod,
        "run_forge_worktree_checks",
        lambda **kw: {
            "passed": True,
            "output": "green",
            "worktree_path": "../au-playground",
            "branch": kw["branch"],
            "diff": "+def _simulate_asian(): pass",
        },
    )

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        sys_msg = str((body.get("messages") or [{}])[0].get("content") or "")
        if model == "deepseek-v4-pro":
            content = json.dumps(
                {
                    "symbol": "XAU/USD",
                    "timeframe": "15m",
                    "archetype": "asian_breakout",
                    "session_window": "00:00-06:00 UTC",
                    "min_trades": 100,
                    "rr_ratio": 2.0,
                }
            )
        elif model == "moonshotai/Kimi-K2.7-Code":
            content = json.dumps({"summary": "Added asian_breakout simulator"})
        elif model == "gpt-5.6-sol" or "Sylvie" in sys_msg:
            content = json.dumps({"approved": True, "notes": "Sylvie LGTM"})
        elif model == "qwen4-max" or "Nova" in sys_msg:
            content = json.dumps({"approved": True, "notes": "Nova LGTM"})
        else:
            raise AssertionError(f"Unexpected model: {model}")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    sent_cards: list[dict[str, Any]] = []
    router = SeatRouter(
        db_pool=db,
        settings=_offline_settings(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)),
        seat_loader=lambda: _pod_seat_configs(),
        api_base_url="https://mock.goat.local/v1",
        api_key="test-key",
    )
    cycle_res = pod_dispatcher_mod.run_pod_cycle(
        db,
        router,
        send_telegram_fn=lambda txt, **kw: sent_cards.append({"text": txt, **kw}),
    )
    assert cycle_res is not None
    assert cycle_res["status"] == "awaiting_merge"
    assert cycle_res["merge_packet"] is not None
    merge_id = cycle_res["merge_packet"]["merge_id"]
    assert len(sent_cards) == 1
    assert "merge:approve:" in json.dumps(sent_cards[0]["reply_markup"])

    # #0 Demon taps [Approve & Merge] -> 3/4 quorum satisfied, branch merged, #5 Chronos enqueued
    merge_calls: list[dict[str, Any]] = []
    cb_res = handle_merge_callback(
        f"merge:approve:{merge_id}",
        db_pool=db,
        chat_id="555000111",
        merge_runner=lambda **kw: merge_calls.append(kw) or {"merged": True, "git_head": "abc1234"},
    )
    assert cb_res["merged"] is True
    assert cb_res["enqueued_task_id"] is not None
    assert len(merge_calls) == 1
    assert merge_calls[0]["branch_name"] == "exp/strat-asian_breakout"
    enqueued = db.luna_tasks[cb_res["enqueued_task_id"]]
    assert enqueued["status"] == "approved"
    assert enqueued["metadata"]["chronos_enqueued"] is True


def test_lead_scorecards_strict_mode_and_org_state_injection() -> None:
    from aurelia.ledger import InMemoryLedgerRepository
    from bot.luna_fast_lane import build_luna_org_context
    from core.pod_dispatcher import is_seat_in_strict_mode, update_seat_scorecard

    db = _FakeDbPool()
    assert is_seat_in_strict_mode(db, "#4") is False

    for _ in range(3):
        update_seat_scorecard(db, "#4", "qa_rejection")
        update_seat_scorecard(db, "#6", "rejection_caught")

    assert is_seat_in_strict_mode(db, "#4") is True
    assert db.seat_scorecards["#4"]["consecutive_failures"] == 3
    assert db.seat_scorecards["#6"]["rejections_caught"] == 3

    ledger = InMemoryLedgerRepository(settings=_offline_settings())
    ledger._pool = db  # type: ignore[attr-defined]
    org_state = build_luna_org_context(ledger, _offline_settings())
    assert "Lead Scorecards:" in org_state
    assert "STRICT_MODE=ON" in org_state
    assert "#4 Aegis" in org_state


@pytest.mark.anyio
async def test_track_a_lineage_equality_and_strict_mode_nova_cosign() -> None:
    from core.pod_dispatcher import (
        PodExecutionResult,
        validate_lineage_equality,
        verify_nova_cosign_for_aegis,
    )

    good_artifact = {
        "archetype": "three_candle_breakout",
        "timeframe": "5m",
        "lineage": {
            "spec_hash": "hash_aaa",
            "archetype": "three_candle_breakout",
            "timeframe": "5m",
            "git_head": "deadbeef",
        },
        "strategy_spec": {
            "spec_hash": "hash_aaa",
            "archetype": "three_candle_breakout",
            "timeframe": "5m",
        },
        "backtest_metrics": {
            "spec_hash": "hash_aaa",
            "archetype": "three_candle_breakout",
            "timeframe": "5m",
            "git_head": "deadbeef",
        },
    }
    ok, reason = validate_lineage_equality(good_artifact, expected_git_head="deadbeef")
    assert ok is True and reason is None

    bad_hash = {
        **good_artifact,
        "backtest_metrics": {**good_artifact["backtest_metrics"], "spec_hash": "hash_bbb"},
    }
    ok_hash, msg_hash = validate_lineage_equality(bad_hash)
    assert ok_hash is False and msg_hash is not None

    ok_head, msg_head = validate_lineage_equality(good_artifact, expected_git_head="cafe1234")
    assert ok_head is False and msg_head is not None

    db = _FakeDbPool()

    def _mock_nova(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "qwen4-max"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"cosign": False, "reason": "Strict mode veto: fragile OOS"}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_nova)) as client:
        router = SeatRouter(
            db_pool=db,
            settings=_offline_settings(),
            http_client=client,
            seat_loader=lambda: _pod_seat_configs(),
            api_base_url="https://mock.goat.local/v1",
            api_key="test-key",
        )
        execution = PodExecutionResult(
            execution_id="exec-strict-1",
            task_id="task-strict-1",
            seat_id="4",
            persona_used="Quant -> Engine-5",
            model_used="deepseek/deepseek-v4-pro -> deepseek/deepseek-v4-flash",
            is_standby=False,
            effective_spec="5m three_candle_breakout",
            artifact_json=good_artifact,
            summary_text="Aegis 5m backtest",
            latency_ms=120,
            cost_usd=0.01,
        )
        cosigned, veto_reason = await verify_nova_cosign_for_aegis(execution, router)

    assert cosigned is False
    assert "Strict mode veto" in veto_reason


def test_daemon_tick_wires_shadow_health_and_alpha_ideation() -> None:
    from aurelia.ledger import InMemoryLedgerRepository
    from aurelia.models import SeatModelRouter
    from aurelia.scheduler import ISTGovernanceScheduler
    from aurelia.telegram_bridge import TelegramBridge
    from scripts.run_ist_daemon import run_daemon_tick

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=SeatModelRouter(ledger=ledger, settings=settings),
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"ok": True, "result": []})
            )
        ),
    )
    scheduler = ISTGovernanceScheduler(
        ledger=ledger,
        router=SeatModelRouter(ledger=ledger, settings=settings),
        telegram_bridge=bridge,
        settings=settings,
    )
    health_calls: list[datetime] = []
    alpha_calls: list[datetime] = []
    tick_out = run_daemon_tick(
        scheduler=scheduler,
        ledger=ledger,
        bridge=bridge,
        now_ist=datetime(2026, 6, 15, 12, 0),
        completed_slots=set(),
        poll_timeout=1,
        shadow_health_hook=lambda ts: health_calls.append(ts) or [{"action": "HOLD"}],
        alpha_ideation_hook=lambda ts: alpha_calls.append(ts) or {"triggered": False},
    )
    assert len(health_calls) == 1
    assert len(alpha_calls) == 1
    assert tick_out["shadow_health"] == [{"action": "HOLD"}]
    assert tick_out["alpha_ideation"] == {"triggered": False}


def test_sweep_proposed_strategy_proposals_and_daemon_hook() -> None:
    from aurelia.ledger import InMemoryLedgerRepository
    from aurelia.models import SeatModelRouter
    from aurelia.scheduler import ISTGovernanceScheduler
    from aurelia.telegram_bridge import TelegramBridge
    from core.pod_dispatcher import sweep_proposed_strategy_proposals
    from scripts.run_ist_daemon import run_daemon_tick

    db = _FakeDbPool()
    now = datetime.now(UTC)
    db.strategy_proposals.extend(
        [
            {
                "proposal_id": "prop-track-a",
                "spec_hash": "hash-track-a",
                "archetype": "volume_profile_va",
                "timeframe": "15m",
                "session_start_utc": "07:00",
                "session_end_utc": "18:00",
                "spec_json": {
                    "archetype": "volume_profile_va",
                    "timeframe": "15m",
                    "rr_ratio": 2.0,
                    "min_trades": 120,
                    "entry_rule": "Close above VAH with 20d ATR pct >= 0.20",
                    "exit_rule": "2.0R TP, 20:45 UTC flat",
                },
                "status": "PROPOSED",
                "created_at": now,
                "updated_at": now,
            },
            {
                "proposal_id": "prop-track-b",
                "spec_hash": "hash-track-b",
                "archetype": "vwap_mean_reversion",
                "timeframe": "5m",
                "session_start_utc": "08:00",
                "session_end_utc": "16:30",
                "spec_json": {
                    "archetype": "vwap_mean_reversion",
                    "timeframe": "5m",
                    "rr_ratio": 2.2,
                    "min_trades": 150,
                    "entry_rule": "2-sigma VWAP band reclaim",
                    "exit_rule": "2.2R TP, 20:45 UTC flat",
                },
                "status": "PROPOSED",
                "created_at": now + timedelta(seconds=1),
                "updated_at": now + timedelta(seconds=1),
            },
            {
                "proposal_id": "prop-bad-cutoff",
                "spec_hash": "hash-bad-cutoff",
                "archetype": "london_breakout",
                "timeframe": "15m",
                "session_start_utc": "07:00",
                "session_end_utc": "21:30",
                "spec_json": {"min_trades": 120},
                "status": "PROPOSED",
                "created_at": now + timedelta(seconds=2),
                "updated_at": now + timedelta(seconds=2),
            },
        ]
    )

    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=SeatModelRouter(ledger=ledger, settings=settings),
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"ok": True, "result": []})
            )
        ),
    )
    scheduler = ISTGovernanceScheduler(
        ledger=ledger,
        router=SeatModelRouter(ledger=ledger, settings=settings),
        telegram_bridge=bridge,
        settings=settings,
    )

    tick_out = run_daemon_tick(
        scheduler=scheduler,
        ledger=ledger,
        bridge=bridge,
        now_ist=datetime(2026, 6, 15, 12, 0),
        completed_slots=set(),
        poll_timeout=1,
        proposal_sweep_hook=lambda ts: sweep_proposed_strategy_proposals(
            db, now_utc=ts.astimezone(UTC)
        ),
    )

    sweep_res = tick_out["proposal_sweep"]
    assert len(sweep_res) == 3

    by_pid = {r["proposal_id"]: r for r in sweep_res}
    assert by_pid["prop-track-a"]["routed"] is True
    assert by_pid["prop-track-a"]["track"] == "A"
    assert by_pid["prop-track-a"]["routing_status"] == "ROUTED_TRACK_A"
    assert by_pid["prop-track-a"]["target_executor"] == "#5 Chronos"

    assert by_pid["prop-track-b"]["routed"] is True
    assert by_pid["prop-track-b"]["track"] == "B"
    assert by_pid["prop-track-b"]["routing_status"] == "ROUTED_TRACK_B"
    assert by_pid["prop-track-b"]["target_executor"] == "#8 Forge (au-playground)"

    assert by_pid["prop-bad-cutoff"]["routed"] is False
    assert by_pid["prop-bad-cutoff"]["status"] == "DROPPED"
    assert "invalid_session_cutoff" in by_pid["prop-bad-cutoff"]["failure_reason"]

    # Idempotent: second sweep sees 0 remaining PROPOSED rows
    assert sweep_proposed_strategy_proposals(db) == []


def test_migration_011_department_hierarchy_and_seat_memory() -> None:
    mig_011 = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "011_department_hierarchy_and_seat_memory.sql"
    )
    sql_text = mig_011.read_text(encoding="utf-8")
    upper = " ".join(
        line for line in sql_text.splitlines() if not line.lstrip().startswith("--")
    ).upper()
    assert "DROP TABLE" not in upper
    assert "TRUNCATE" not in upper
    assert "CREATE TABLE IF NOT EXISTS SEAT_MEMORY" in upper
    assert "CHECK (CATEGORY IN ('MISTAKE', 'RULING', 'INVARIANT'))" in upper
    assert "ADD COLUMN IF NOT EXISTS DEPARTMENT" in upper
    assert "ADD COLUMN IF NOT EXISTS REPO_TARGET" in upper
    assert "ADD COLUMN IF NOT EXISTS BRANCH_NAME" in upper
    assert "ADD COLUMN IF NOT EXISTS VERIFY_CMD" in upper
    assert "ALTER TABLE SPEND_LEDGER" in upper


def test_department_ownership_worktree_resolution_and_spend_caps() -> None:
    from core.pod_dispatcher import enforce_department_ownership, resolve_forge_worktree

    repo_root = Path("C:/tmp/work/Aurelia")
    xau_repo, xau_wt = resolve_forge_worktree(department="xau", repo_root=repo_root)
    assert xau_repo == "au-playground"
    assert xau_wt == (repo_root.parent / "au-playground").resolve()

    eng_repo, eng_wt = resolve_forge_worktree(
        department="engineering", repo_target="aurelia-web", repo_root=repo_root
    )
    assert eng_repo == "aurelia-web"
    assert eng_wt == (repo_root.parent / "worktrees" / "aurelia-web").resolve()

    with pytest.raises(ValueError, match="Unsafe repo_target"):
        resolve_forge_worktree(
            department="engineering",
            repo_target="../escape",
            repo_root=repo_root,
        )

    assert enforce_department_ownership({"target_seat": "#4", "department": "xau"}) == "xau"
    assert (
        enforce_department_ownership(
            {"target_seat": "#8", "intent_lane": "venture_lab", "user_prompt": "Build MVP"}
        )
        == "engineering"
    )
    assert (
        enforce_department_ownership({"target_seat": "#6", "department": "assurance"})
        == "assurance"
    )

    with pytest.raises(ValueError, match="Department ownership violation"):
        enforce_department_ownership({"target_seat": "#3", "department": "xau"})

    class _SpendConn:
        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeResult:
            if "FROM spend_ledger" in sql:
                return _FakeResult(one=(2.50,))
            return _FakeResult()

    class _SpendPool:
        @contextmanager
        def connection(self):
            yield _SpendConn()

    with pytest.raises(ValueError, match="Assurance spend cap reached"):
        enforce_department_ownership(
            {"target_seat": "#4", "department": "xau"},
            db_pool=_SpendPool(),
            department_caps={"xau": 2.0},
        )


def test_track_b_sandbox_guardrails_rng_check_format_and_commit(tmp_path: Path) -> None:
    import subprocess
    import sys

    from core.pod_dispatcher import check_no_synthetic_rng, run_forge_worktree_checks

    repo_root = tmp_path / "Aurelia"
    repo_root.mkdir()
    (repo_root / "src").mkdir()
    (repo_root / "tests").mkdir()
    (repo_root / "src" / "clean_strat.py").write_text(
        '"""Base."""\n\n\ndef value() -> int:\n    return 1\n',
        encoding="utf-8",
    )
    (repo_root / "tests" / "test_clean_strat.py").write_text(
        (
            "from src.clean_strat import value\n\n\n"
            "def test_value() -> None:\n    assert value() > 0\n"
        ),
        encoding="utf-8",
    )

    def _git(cwd: Path, *args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr or proc.stdout}"

    _git(repo_root, "init", "-b", "main")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")
    _git(repo_root, "add", "-A")
    _git(repo_root, "commit", "-m", "initial commit")

    # 1. Reject synthetic RNG in src/
    bad_wt = tmp_path / "worktrees" / "rng-check"
    res_rng = run_forge_worktree_checks(
        department="engineering",
        repo_target="rng-check",
        branch="exp/rng-bad",
        artifact={
            "files": {
                "src/clean_strat.py": (
                    "import numpy as np\n\n"
                    "def value() -> int:\n"
                    "    return int(np.random.randint(1, 5))\n"
                )
            }
        },
        attempt=0,
        repo_root=repo_root,
        verify_cmd=f"{sys.executable.replace(chr(92), '/')} -m pytest -q",
    )
    assert res_rng["passed"] is False
    assert "RNG" in res_rng["output"] or "numpy" in res_rng["output"]
    rng_ok, _ = check_no_synthetic_rng(bad_wt, touched_files=["src/clean_strat.py"])
    assert rng_ok is False

    # 2. Clean edit passes ruff --fix/format, pytest, commits, and asserts commits_ahead >= 1
    res_ok = run_forge_worktree_checks(
        department="engineering",
        repo_target="eng-demo",
        branch="exp/clean-demo",
        artifact={
            "files": {
                "src/clean_strat.py": (
                    '"""Deterministic."""\n\ndef value() -> int:\n    x=   2\n    return x\n'
                )
            }
        },
        attempt=0,
        repo_root=repo_root,
        verify_cmd=f"{sys.executable.replace(chr(92), '/')} -m pytest -q",
    )
    assert res_ok["passed"] is True, res_ok["output"]
    assert res_ok["commits_ahead"] >= 1
    assert Path(res_ok["worktree_path"]) == (tmp_path / "worktrees" / "eng-demo").resolve()


def test_approve_merge_packet_propagates_proposal_id_and_enqueues_chronos() -> None:
    from core.pod_dispatcher import approve_and_merge_forge_packet, stage_forge_merge_packet

    db = _FakeDbPool()
    pkt = stage_forge_merge_packet(
        {
            "proposal_id": "prop-chrono-99",
            "branch_name": "exp/strat-london",
            "archetype": "london_breakout",
            "timeframe": "15m",
            "spec_hash": "abc123",
            "effective_spec": "Run london_breakout 15m backtest",
            "nova_approved": True,
            "sylvie_approved": True,
            "department": "xau",
            "repo_target": "au-playground",
        }
    )
    res = approve_and_merge_forge_packet(
        pkt["merge_id"],
        db_pool=db,
        merge_runner=lambda **_kw: {
            "merged": True,
            "git_head": "deadbeef",
            "message": "Merged cleanly",
        },
    )
    assert res["ok"] is True
    assert res["merged"] is True
    assert res["proposal_id"] == "prop-chrono-99"
    enqueued = db.luna_tasks[res["enqueued_task_id"]]
    assert enqueued["target_seat"] == "#5"
    assert enqueued["status"] == "approved"
    assert enqueued["metadata"]["proposal_id"] == "prop-chrono-99"
    assert enqueued["metadata"]["chronos_enqueued"] is True


def test_forge_sandbox_tool_loop_and_structured_edits_end_to_end(tmp_path: Path) -> None:
    import subprocess
    import sys

    from core.pod_dispatcher import (
        _execute_forge_sandbox_pipeline,
        _execute_forge_sandbox_tool,
        run_forge_worktree_checks,
    )

    repo_root = tmp_path / "Aurelia"
    repo_root.mkdir()
    (repo_root / "src").mkdir()
    (repo_root / "tests").mkdir()
    (repo_root / "src" / "strat.py").write_text(
        '"""Sample strategy."""\n\n\ndef signal() -> int:\n    return 1\n',
        encoding="utf-8",
    )
    (repo_root / "tests" / "test_strat.py").write_text(
        "from src.strat import signal\n\n\ndef test_signal() -> None:\n    assert signal() == 2\n",
        encoding="utf-8",
    )

    def _git(cwd: Path, *args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr or proc.stdout}"

    _git(repo_root, "init", "-b", "main")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")
    _git(repo_root, "add", "-A")
    _git(repo_root, "commit", "-m", "initial commit")

    # 1. Verify sandbox tool path-traversal guard
    wt_probe = tmp_path / "worktrees" / "probe"
    wt_probe.mkdir(parents=True)
    bad_write = _execute_forge_sandbox_tool(
        name="write_file",
        args={"path": "../escape.py", "content": "x = 1\n"},
        worktree_path=wt_probe,
        repo_root=repo_root,
        touched_files=[],
    )
    assert bad_write["ok"] is False
    assert "outside worktree" in bad_write["error"]

    # 2. Tool-call loop inside _execute_forge_sandbox_pipeline -> real run_forge_worktree_checks
    turn = 0
    captured_tools: list[Any] = []
    tool_outputs_seen: list[dict[str, Any]] = []
    pytest_cmd = f"{sys.executable.replace(chr(92), '/')} -m pytest -q"

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        body = json.loads(request.content.decode("utf-8"))
        captured_tools.append(body.get("tools"))
        for m in body.get("messages") or []:
            if m.get("role") == "tool":
                tool_outputs_seen.append(json.loads(m["content"]))
        turn += 1
        if turn == 1:
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_list",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": "{}"},
                    },
                    {
                        "id": "tc_read",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "src/strat.py"}),
                        },
                    },
                ],
            }
        elif turn == 2:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_edit",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {
                                    "path": "src/strat.py",
                                    "old_text": "return 1",
                                    "new_text": "return 2",
                                }
                            ),
                        },
                    },
                    {
                        "id": "tc_cmd",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": json.dumps({"command": pytest_cmd}),
                        },
                    },
                ],
            }
        else:
            msg = {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "summary": "Updated signal() to return 2 and verified pytest green.",
                        "files_changed": ["src/strat.py"],
                        "patch_notes": "Edited via sandbox tools.",
                    }
                ),
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    async def _run() -> tuple[str, str, bool, dict[str, Any], str, int, float]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                settings=_offline_settings(),
                http_client=client,
                seat_loader=lambda: _pod_seat_configs(),
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            return await _execute_forge_sandbox_pipeline(
                task_id="forge-tools-1",
                effective_spec="Fix signal() to return 2.",
                router=router,
                branch_name="exp/tool-loop",
                worktree_runner=run_forge_worktree_checks,
                department="engineering",
                repo_target="tool-demo",
                verify_cmd=pytest_cmd,
                repo_root=repo_root,
            )

    coro = _run()
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        _, _, _, artifact, summary, _, _ = exc.value

    assert turn == 3
    assert captured_tools[0] is not None
    assert {t["function"]["name"] for t in captured_tools[0]} == {
        "list_files",
        "read_file",
        "write_file",
        "edit_file",
        "run_command",
    }
    assert any(o.get("ok") and "src/strat.py" in o.get("files", []) for o in tool_outputs_seen)
    assert any(o.get("ok") and o.get("returncode") == 0 for o in tool_outputs_seen)
    assert artifact["passed"] is True, summary
    assert "return 2" in artifact["diff"]

    # 3. Structured `edits` in artifact JSON are deterministically applied when no tools are used
    res_edits = run_forge_worktree_checks(
        department="engineering",
        repo_target="edits-demo",
        branch="exp/structured-edits",
        artifact={
            "edits": [
                {
                    "path": "src/strat.py",
                    "old_text": "return 1",
                    "new_text": "return 2",
                }
            ]
        },
        attempt=0,
        repo_root=repo_root,
        verify_cmd=pytest_cmd,
    )
    assert res_edits["passed"] is True, res_edits["output"]
    assert res_edits["commits_ahead"] >= 1
    assert "+    return 2" in res_edits["diff"]


def test_forge_worktree_checks_runs_targeted_xau_and_branch_tests_only(tmp_path: Path) -> None:
    import subprocess

    from core.pod_dispatcher import run_forge_worktree_checks

    repo_root = tmp_path / "Aurelia"
    repo_root.mkdir()
    (repo_root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src", "."]\n',
        encoding="utf-8",
    )
    (repo_root / "src").mkdir()
    (repo_root / "tests").mkdir()
    (repo_root / "src" / "xau_mod.py").write_text(
        '"""Base XAU."""\n\n\ndef edge() -> int:\n    return 1\n',
        encoding="utf-8",
    )
    (repo_root / "tests" / "test_xau_backtester.py").write_text(
        "from src.xau_mod import edge\n\n\ndef test_base() -> None:\n    assert edge() >= 1\n",
        encoding="utf-8",
    )
    # Unrelated failing integration/DB test must NOT block Forge's targeted build gate
    (repo_root / "tests" / "test_unrelated_db_fail.py").write_text(
        'def test_unrelated_db() -> None:\n    raise AssertionError("unrelated DB failure")\n',
        encoding="utf-8",
    )

    def _git(cwd: Path, *args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr or proc.stdout}"

    _git(repo_root, "init", "-b", "main")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")
    _git(repo_root, "add", "-A")
    _git(repo_root, "commit", "-m", "initial commit")

    # Without verify_cmd, Forge runs ruff check . + tests/test_xau_backtester.py + new branch test
    res = run_forge_worktree_checks(
        department="xau",
        repo_target="au-playground",
        branch="exp/strat-targeted",
        artifact={
            "files": {
                "src/xau_mod.py": '"""Base XAU."""\n\n\ndef edge() -> int:\n    return 2\n',
                "tests/test_new_strat.py": (
                    "from src.xau_mod import edge\n\n\n"
                    "def test_new_edge() -> None:\n    assert edge() == 2\n"
                ),
            }
        },
        attempt=0,
        repo_root=repo_root,
    )
    assert res["passed"] is True, res["output"]
    assert "2 passed" in res["output"]
    assert res["commits_ahead"] >= 1


def test_forge_spec_driven_compliance_rejects_copied_hours_and_cutoff(tmp_path: Path) -> None:
    import subprocess

    from core.pod_dispatcher import check_spec_driven_strategy_compliance, run_forge_worktree_checks

    repo_root = tmp_path / "Aurelia"
    repo_root.mkdir()
    (repo_root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src", "."]\n',
        encoding="utf-8",
    )
    (repo_root / "src").mkdir()
    (repo_root / "tests").mkdir()
    (repo_root / "src" / "xau_backtester.py").write_text(
        (
            '"""Backtester."""\n\n'
            "STRATEGY_ARCHETYPES = {\n"
            '    "asian_breakout": {"session_window": "00:00-06:00 UTC", "min_rr": 2.0},\n'
            "}\n\n\n"
            'def load_xau_bars(timeframe: str = "15m") -> list[object]:\n'
            "    del timeframe\n"
            "    return []\n\n\n"
            "def _parse_session_window_minutes(session_window: str) -> tuple[int, int]:\n"
            '    start_s, end_s = session_window.replace("UTC", "").strip().split("-")\n'
            "    sh, sm = (int(x) for x in start_s.split(':'))\n"
            "    eh, em = (int(x) for x in end_s.split(':'))\n"
            "    return sh * 60 + sm, eh * 60 + em\n"
        ),
        encoding="utf-8",
    )
    (repo_root / "tests" / "test_xau_backtester.py").write_text(
        "def test_ok() -> None:\n    assert True\n",
        encoding="utf-8",
    )

    def _git(cwd: Path, *args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr or proc.stdout}"

    _git(repo_root, "init", "-b", "main")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")
    _git(repo_root, "add", "-A")
    _git(repo_root, "commit", "-m", "initial commit")

    spec = {
        "archetype": "asia_keltner_rsi2_reversion",
        "timeframe": "5m",
        "session_window": "01:00-05:30 UTC",
        "session_start_utc": "01:00",
        "session_end_utc": "05:30",
        "flat_cutoff_utc": "19:30",
        "rr_ratio": 2.0,
    }

    # 1. Reject copied 08:00-17:00 hardcoded bounds from three_candle_breakout
    bad_session = run_forge_worktree_checks(
        department="xau",
        repo_target="au-playground",
        branch="exp/strat-bad-session",
        strategy_spec=spec,
        artifact={
            "edits": [
                {
                    "path": "src/xau_backtester.py",
                    "old_text": "    return sh * 60 + sm, eh * 60 + em\n",
                    "new_text": (
                        "    return sh * 60 + sm, eh * 60 + em\n\n\n"
                        "def _sim_asia_keltner(minute_of_day: int) -> bool:\n"
                        "    return 8 * 60 <= minute_of_day < 17 * 60\n"
                    ),
                }
            ]
        },
        attempt=0,
        repo_root=repo_root,
    )
    assert bad_session["passed"] is False
    assert "hardcoded session bounds" in bad_session["output"]

    # 2. Reject hardcoded 20:45 flat cutoff when Nova counter-constraint specifies 19:30 UTC
    bad_cutoff = run_forge_worktree_checks(
        department="xau",
        repo_target="au-playground",
        branch="exp/strat-bad-cutoff",
        strategy_spec=spec,
        artifact={
            "edits": [
                {
                    "path": "src/xau_backtester.py",
                    "old_text": "    return sh * 60 + sm, eh * 60 + em\n",
                    "new_text": (
                        "    return sh * 60 + sm, eh * 60 + em\n\n\n"
                        "def _sim_asia_keltner(minute_of_day: int) -> str:\n"
                        "    if minute_of_day >= (20 * 60 + 45):\n"
                        '        return "FLAT_CUTOFF_2045"\n'
                        '    return "HOLD"\n'
                    ),
                }
            ]
        },
        attempt=0,
        repo_root=repo_root,
    )
    assert bad_cutoff["passed"] is False
    assert "cutoff" in bad_cutoff["output"].lower()

    # 3. Reject load_xau_bars("15m") when spec requires timeframe="5m"
    bad_tf = run_forge_worktree_checks(
        department="xau",
        repo_target="au-playground",
        branch="exp/strat-bad-tf",
        strategy_spec=spec,
        artifact={
            "edits": [
                {
                    "path": "src/xau_backtester.py",
                    "old_text": "    return sh * 60 + sm, eh * 60 + em\n",
                    "new_text": (
                        "    return sh * 60 + sm, eh * 60 + em\n\n\n"
                        "def _sim_asia_keltner() -> list[object]:\n"
                        '    return load_xau_bars("15m")\n'
                    ),
                }
            ]
        },
        attempt=0,
        repo_root=repo_root,
    )
    assert bad_tf["passed"] is False
    assert "timeframe" in bad_tf["output"].lower()

    # 4. Pass cleanly when session_window, flat_cutoff (19:30), timeframe (5m), and R:R match spec
    good = run_forge_worktree_checks(
        department="xau",
        repo_target="au-playground",
        branch="exp/strat-asia_keltner_rsi2_reversion",
        strategy_spec=spec,
        artifact={
            "edits": [
                {
                    "path": "src/xau_backtester.py",
                    "old_text": (
                        '    "asian_breakout": '
                        '{"session_window": "00:00-06:00 UTC", "min_rr": 2.0},\n'
                    ),
                    "new_text": (
                        '    "asian_breakout": '
                        '{"session_window": "00:00-06:00 UTC", "min_rr": 2.0},\n'
                        '    "asia_keltner_rsi2_reversion": {\n'
                        '        "session_window": "01:00-05:30 UTC",\n'
                        '        "flat_cutoff": "19:30 UTC",\n'
                        '        "timeframe": "5m",\n'
                        '        "min_rr": 2.0,\n'
                        "    },\n"
                    ),
                },
                {
                    "path": "src/xau_backtester.py",
                    "old_text": "    return sh * 60 + sm, eh * 60 + em\n",
                    "new_text": (
                        "    return sh * 60 + sm, eh * 60 + em\n\n\n"
                        "def _simulate_asia_keltner(\n"
                        "    minute_of_day: int,\n"
                        '    session_window: str = "01:00-05:30 UTC",\n'
                        "    rr_target: float = 2.0,\n"
                        ") -> str:\n"
                        "    del rr_target\n"
                        "    _ = load_xau_bars(\"5m\")\n"
                        "    s_min, e_min = _parse_session_window_minutes(session_window)\n"
                        "    if minute_of_day >= (19 * 60 + 30):\n"
                        '        return "FLAT_CUTOFF_1930"\n'
                        '    return "ENTER" if s_min <= minute_of_day < e_min else "WAIT"\n'
                    ),
                },
            ]
        },
        attempt=0,
        repo_root=repo_root,
    )
    assert good["passed"] is True, good["output"]
    assert good["commits_ahead"] >= 1
    ok, err = check_spec_driven_strategy_compliance(
        repo_root.parent / "au-playground",
        strategy_spec=spec,
        base_ref="main",
    )
    assert ok is True, err


def test_forge_budget_large_reads_final_reminder_and_codebase_anchors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.pod_dispatcher as pod_dispatcher_mod
    from core.pod_dispatcher import (
        FORGE_MAX_TOOL_ITERATIONS,
        _build_forge_codebase_anchor_map,
        _execute_forge_sandbox_pipeline,
        _execute_forge_sandbox_tool,
    )

    assert FORGE_MAX_TOOL_ITERATIONS == 36

    # 1. read_file returns up to 500 lines with clear pagination metadata
    wt = tmp_path / "wt"
    wt.mkdir()
    big_file = wt / "big.py"
    big_file.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 651)), encoding="utf-8")

    read_res = _execute_forge_sandbox_tool(
        name="read_file",
        args={"path": "big.py"},
        worktree_path=wt,
        repo_root=tmp_path,
        touched_files=[],
    )
    assert read_res["ok"] is True
    assert read_res["total_lines"] == 650
    assert read_res["start_line"] == 1
    assert read_res["end_line"] == 500
    assert read_res["lines_returned"] == 500
    assert read_res["has_more"] is True
    assert read_res["next_start_line"] == 501

    list_res = _execute_forge_sandbox_tool(
        name="list_files",
        args={},
        worktree_path=wt,
        repo_root=tmp_path,
        touched_files=[],
    )
    assert list_res["ok"] is True
    assert list_res["count"] == 1
    assert list_res["total_matched"] == 1

    # 2. Codebase anchor map covers real xau_backtester.py & test_xau_backtester.py
    real_root = Path(__file__).resolve().parents[1]
    anchor_text = _build_forge_codebase_anchor_map(real_root, real_root)
    for expected in (
        "STRATEGY_ARCHETYPES",
        "load_xau_bars",
        "simulate_xau_rr_strategy",
        "run_xau_backtest_batch",
        "tests/test_xau_backtester.py",
    ):
        assert expected in anchor_text

    # 3. Final 4 iterations reminder & XAU anchor injection in _execute_forge_sandbox_pipeline
    monkeypatch.setattr(pod_dispatcher_mod, "FORGE_MAX_TOOL_ITERATIONS", 6)
    seen_prompts: list[list[dict[str, Any]]] = []
    call_idx = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"])
        call_idx += 1
        if call_idx < 5:
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"tc_{call_idx}",
                        "type": "function",
                        "function": {"name": "list_files", "arguments": "{}"},
                    }
                ],
            }
        else:
            msg = {
                "role": "assistant",
                "content": json.dumps({"summary": "Done after reminder", "files_changed": []}),
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    async def _run() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                settings=_offline_settings(),
                http_client=client,
                seat_loader=lambda: _pod_seat_configs(),
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            _, _, _, artifact, _, _, _ = await _execute_forge_sandbox_pipeline(
                task_id="forge-rem-1",
                effective_spec="Implement strategy",
                router=router,
                branch_name="exp/strat-rem",
                worktree_runner=lambda **_kw: {"passed": True, "diff": "+pass"},
                department="xau",
                repo_target="au-playground",
                repo_root=real_root,
            )
            return artifact

    coro = _run()
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        artifact = exc.value

    assert artifact["passed"] is True
    assert "Codebase Anchors (" in seen_prompts[0][1]["content"]
    assert "STRATEGY_ARCHETYPES" in seen_prompts[0][1]["content"]
    # After step 2 (idx=1 -> remaining=4) and step 3 (idx=2 -> remaining=3), reminder appears
    final_msgs_text = "\n".join(str(m.get("content") or "") for m in seen_prompts[-1])
    assert "SYSTEM REMINDER (4 tool iterations remaining)" in final_msgs_text
    assert "Stop exploratory reads now" in final_msgs_text


def test_forge_compliance_ignores_reformatted_other_strategies_and_persists_block_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    import core.pod_dispatcher as pod_dispatcher_mod
    from core.pod_dispatcher import (
        _execute_track_b_forge_workflow,
        run_forge_worktree_checks,
    )

    repo_root = tmp_path / "Aurelia"
    repo_root.mkdir()
    (repo_root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src", "."]\n',
        encoding="utf-8",
    )
    (repo_root / "src").mkdir()
    (repo_root / "tests").mkdir()
    (repo_root / "src" / "xau_backtester.py").write_text(
        (
            '"""Backtester."""\n\n'
            "STRATEGY_ARCHETYPES = {\n"
            '    "sma_18_2candle_breakout": {\n'
            '        "session_window": "07:00-17:00 UTC",\n'
            '        "flat_cutoff": "20:45 UTC",\n'
            "    },\n"
            "}\n\n\n"
            "def _parse_session_window_minutes(session_window: str) -> tuple[int, int]:\n"
            '    s, e = session_window.replace("UTC", "").strip().split("-")\n'
            "    sh, sm = (int(x) for x in s.split(':'))\n"
            "    eh, em = (int(x) for x in e.split(':'))\n"
            "    return sh * 60 + sm, eh * 60 + em\n\n\n"
            "def _simulate_sma18_single_run(minute_of_day: int) -> str:\n"
            '    if 7 * 60 <= minute_of_day < 17 * 60 and minute_of_day >= (20 * 60 + 45):\n'
            '        return "FLAT_CUTOFF_2045"\n'
            '    return "OK"\n\n\n'
            "def simulate_xau_rr_strategy(archetype: str, minute_of_day: int) -> str:\n"
            '    if archetype == "sma_18_2candle_breakout":\n'
            "        return _simulate_sma18_single_run(minute_of_day)\n"
            '    raise ValueError("unknown")\n'
        ),
        encoding="utf-8",
    )
    (repo_root / "tests" / "test_xau_backtester.py").write_text(
        "def test_ok() -> None:\n    assert True\n",
        encoding="utf-8",
    )

    def _git(cwd: Path, *args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr or proc.stdout}"

    _git(repo_root, "init", "-b", "main")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test")
    _git(repo_root, "add", "-A")
    _git(repo_root, "commit", "-m", "initial commit")

    # 1. Reformatting pre-existing strategy (`sma_18_2candle_breakout`) must NOT fail compliance
    #    even when target spec uses 00:00-06:00 UTC and flat at 06:00 UTC.
    spec = {
        "archetype": "asia_keltner_rsi2_reversion",
        "timeframe": "5m",
        "session_window": "00:00-06:00 UTC",
        "session_start_utc": "00:00",
        "session_end_utc": "06:00",
        "flat_cutoff_utc": "06:00",
        "rr_ratio": 2.0,
    }
    res = run_forge_worktree_checks(
        department="xau",
        repo_target="au-playground",
        branch="exp/strat-asia_keltner_rsi2_reversion",
        strategy_spec=spec,
        artifact={
            "edits": [
                {
                    "path": "src/xau_backtester.py",
                    "old_text": (
                        '    "sma_18_2candle_breakout": {\n'
                        '        "session_window": "07:00-17:00 UTC",\n'
                        '        "flat_cutoff": "20:45 UTC",\n'
                        "    },\n"
                    ),
                    "new_text": (
                        '    "sma_18_2candle_breakout": {\n'
                        '        "session_window": "07:00-17:00 UTC",\n'
                        '        "flat_cutoff": "20:45 UTC",\n'
                        "    },\n"
                        '    "asia_keltner_rsi2_reversion": {\n'
                        '        "session_window": "00:00-06:00 UTC",\n'
                        '        "flat_cutoff": "06:00 UTC",\n'
                        '        "timeframe": "5m",\n'
                        '        "min_rr": 2.0,\n'
                        "    },\n"
                    ),
                },
                {
                    # Reformat pre-existing _simulate_sma18_single_run onto multiple lines
                    "path": "src/xau_backtester.py",
                    "old_text": (
                        "def _simulate_sma18_single_run(minute_of_day: int) -> str:\n"
                        "    if 7 * 60 <= minute_of_day < 17 * 60 "
                        "and minute_of_day >= (20 * 60 + 45):\n"
                        '        return "FLAT_CUTOFF_2045"\n'
                        '    return "OK"\n'
                    ),
                    "new_text": (
                        "def _simulate_sma18_single_run(minute_of_day: int) -> str:\n"
                        "    if (\n"
                        "        7 * 60 <= minute_of_day < 17 * 60\n"
                        "        and minute_of_day >= (20 * 60 + 45)\n"
                        "    ):\n"
                        '        return "FLAT_CUTOFF_2045"\n'
                        '    return "OK"\n\n\n'
                        "def _simulate_asia_keltner(\n"
                        "    minute_of_day: int,\n"
                        '    session_window: str = "00:00-06:00 UTC",\n'
                        "    rr_target: float = 2.0,\n"
                        ") -> str:\n"
                        "    del rr_target\n"
                        "    s_min, e_min = _parse_session_window_minutes(session_window)\n"
                        "    if minute_of_day >= (6 * 60):\n"
                        '        return "FLAT_CUTOFF_0600"\n'
                        '    return "ENTER" if s_min <= minute_of_day < e_min else "WAIT"\n'
                    ),
                },
                {
                    "path": "src/xau_backtester.py",
                    "old_text": '    raise ValueError("unknown")\n',
                    "new_text": (
                        '    if archetype == "asia_keltner_rsi2_reversion":\n'
                        "        return _simulate_asia_keltner(minute_of_day)\n"
                        '    raise ValueError("unknown")\n'
                    ),
                },
            ]
        },
        attempt=0,
        repo_root=repo_root,
    )
    assert res["passed"] is True, res["output"]

    # 2. counter_proposal overrides conflicting spec_json fields & failed Forge saves block_reason
    db = _FakeDbPool()
    tid = str(uuid4())
    db.luna_tasks[tid] = {
        "task_id": tid,
        "user_prompt": "raw prompt",
        "target_seat": "#4",
        "status": "running",
        "metadata": {
            "spec_json": {
                "archetype": "asia_keltner_rsi2_reversion",
                "timeframe": "15m",
                "session_window": "01:00-07:00 UTC",
                "flat_cutoff_utc": "20:45",
                "rr_ratio": 3.0,
            },
            "counter_proposal": (
                "Use 5m bars, session 00:00-06:00 UTC, flat at 06:00 UTC, 1:2 R:R."
            ),
        },
        "created_at": datetime.now(UTC),
    }

    captured_runner_specs: list[dict[str, Any]] = []

    def _failing_runner(**kw: Any) -> dict[str, Any]:
        captured_runner_specs.append(dict(kw.get("strategy_spec") or {}))
        return {
            "passed": False,
            "output": "Spec compliance failed: hardcoded 20:45 cutoff conflicts with 06:00 UTC",
        }

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"summary": "Attempted patch", "files_changed": []}
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    monkeypatch.setattr(pod_dispatcher_mod, "FORGE_MAX_RETRIES", 0)

    async def _run_fail() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_llm)) as client:
            router = SeatRouter(
                settings=_offline_settings(),
                http_client=client,
                seat_loader=lambda: _pod_seat_configs(),
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            _, _, _, artifact, _, _, _ = await _execute_track_b_forge_workflow(
                task_id=tid,
                effective_spec="Use 5m bars, session 00:00-06:00 UTC, flat at 06:00 UTC, 1:2 R:R.",
                strategy_spec={
                    "archetype": "asia_keltner_rsi2_reversion",
                    "timeframe": "15m",
                    "session_window": "01:00-07:00 UTC",
                    "rr_ratio": 3.0,
                },
                db_pool=db,
                router=router,
                worktree_runner=_failing_runner,
                task_metadata=db.luna_tasks[tid]["metadata"],
            )
            return artifact

    coro = _run_fail()
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        fail_artifact = exc.value

    assert captured_runner_specs[0]["flat_cutoff_utc"] == "06:00"
    assert captured_runner_specs[0]["session_window"] == "00:00-06:00 UTC"
    assert captured_runner_specs[0]["timeframe"] == "5m"
    assert captured_runner_specs[0]["rr_ratio"] == 2.0
    assert fail_artifact["strategy_spec"]["flat_cutoff_utc"] == "06:00"
    assert "hardcoded 20:45 cutoff" in fail_artifact["block_reason"]
    assert db.luna_tasks[tid]["status"] == "blocked"
    assert "hardcoded 20:45 cutoff" in db.luna_tasks[tid]["metadata"]["block_reason"]
