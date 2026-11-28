"""Unit tests for Phase 3B migration and core.blind_qa."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from aurelia.config import Settings
from core.blind_qa import run_blind_qa
from core.pod_dispatcher import PodExecutionResult
from core.seat_router import SeatConfig, SeatRouter, _build_request_timeout

MIGRATION_005_PATH = (
    Path(__file__).resolve().parents[1] / "migrations" / "005_phase3_blind_qa.sql"
)


def _qa_seat_configs() -> list[SeatConfig]:
    return [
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

        if "INSERT INTO qa_verdicts" in normalized:
            qa_id = str(uuid4())
            self.db.qa_verdicts.append(
                {
                    "qa_id": qa_id,
                    "task_id": params[0],
                    "execution_id": params[1],
                    "qa_persona": params[2],
                    "qa_model": params[3],
                    "is_standby": params[4],
                    "passed": params[5],
                    "defects": params[6].obj if hasattr(params[6], "obj") else params[6],
                    "red_team_notes": params[7],
                    "latency_ms": params[8],
                    "cost_usd": params[9],
                }
            )
            return _FakeResult(one=(qa_id,))

        if "UPDATE luna_tasks SET status = %s" in normalized:
            status, task_id = params[0], str(params[1])
            if task_id in self.db.luna_tasks:
                self.db.luna_tasks[task_id]["status"] = status
            return _FakeResult()

        if "UPDATE founder_overrides SET outcome_status = %s" in normalized:
            outcome_status, task_id = params[0], str(params[1])
            matched = [
                ov for ov in self.db.founder_overrides if str(ov["task_id"]) == task_id
            ]
            for ov in matched:
                ov["outcome_status"] = outcome_status
            if matched:
                return _FakeResult(one=(matched[0]["override_id"],))
            return _FakeResult(one=None)

        return _FakeResult()


class _FakeDbPool:
    def __init__(self) -> None:
        self.luna_tasks: dict[str, dict[str, Any]] = {}
        self.founder_overrides: list[dict[str, Any]] = []
        self.qa_verdicts: list[dict[str, Any]] = []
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


def test_migration_005_is_additive_and_defines_qa_verdicts() -> None:
    sql_text = MIGRATION_005_PATH.read_text(encoding="utf-8")
    non_comment_sql = "\n".join(
        line for line in sql_text.splitlines() if not line.lstrip().startswith("--")
    )
    upper = " ".join(non_comment_sql.split()).upper()
    assert "CREATE TABLE IF NOT EXISTS QA_VERDICTS" in upper
    assert "DROP TABLE" not in upper
    assert "TRUNCATE" not in upper
    for expected_col in (
        "QA_ID UUID PRIMARY KEY DEFAULT GEN_RANDOM_UUID()",
        "TASK_ID UUID REFERENCES LUNA_TASKS(TASK_ID)",
        "EXECUTION_ID UUID REFERENCES POD_EXECUTIONS(EXECUTION_ID)",
        "QA_PERSONA TEXT NOT NULL",
        "QA_MODEL TEXT NOT NULL",
        "IS_STANDBY BOOLEAN DEFAULT FALSE",
        "PASSED BOOLEAN NOT NULL",
        "DEFECTS JSONB NOT NULL DEFAULT '[]'::JSONB",
        "RED_TEAM_NOTES TEXT NULL",
        "LATENCY_MS INT NOT NULL DEFAULT 0",
        "COST_USD NUMERIC(10, 6) NOT NULL DEFAULT 0",
        "CREATED_AT TIMESTAMPTZ DEFAULT NOW()",
    ):
        assert expected_col in upper


@pytest.mark.anyio
async def test_veritas_rejects_under_100_trades_and_marks_override_regressed() -> None:
    db = _FakeDbPool()
    task_id = str(uuid4())
    execution_id = str(uuid4())
    override_id = str(uuid4())

    db.luna_tasks[task_id] = {"task_id": task_id, "status": "running"}
    db.founder_overrides.append(
        {
            "override_id": override_id,
            "task_id": task_id,
            "outcome_status": "pending",
        }
    )

    execution = PodExecutionResult(
        execution_id=execution_id,
        task_id=task_id,
        seat_id="4",
        persona_used="Quant -> Engine-5",
        model_used="deepseek/deepseek-v4-pro -> deepseek/deepseek-v4-flash",
        is_standby=False,
        effective_spec="Run XAU/USD 15m Asian session breakout backtest.",
        artifact_json={
            "strategy_spec": {
                "symbol": "XAU/USD",
                "timeframe": "15m",
                "spread_points": 18.0,
                "slippage_points": 3.0,
            },
            "backtest_metrics": {
                "trade_count": 42,
                "win_rate": 0.55,
                "profit_factor": 1.65,
            },
            "pipeline": {
                "quant_seat": "4",
                "quant_persona": "Quant",
                "quant_model": "deepseek/deepseek-v4-pro",
            },
            "self_praise": "This strategy is guaranteed profit!",
            "reasoning_chain": "Internal author CoT",
        },
        summary_text="Amazing 1.65 PF strategy by Quant!",
        latency_ms=420,
        cost_usd=0.002,
    )

    seen_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        assert body["model"] == "google/gemini-3.8-flash"
        assert body["max_tokens"] == 1600
        user_content = body["messages"][1]["content"]
        # Strict model-family isolation assertions
        assert "Quant" not in user_content
        assert "Engine-5" not in user_content
        assert "deepseek" not in user_content
        assert "guaranteed profit" not in user_content
        assert "Internal author CoT" not in user_content
        assert "Amazing 1.65 PF strategy" not in user_content
        assert "effective_spec" in user_content
        assert "acceptance_criteria" in user_content

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "passed": False,
                                    "defects": [
                                        {
                                            "severity": "critical",
                                            "code": "insufficient_trades",
                                            "detail": "Only 42 executed trades (< 100 minimum).",
                                        }
                                    ],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 60, "cost_usd": 0.0005},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            settings=_offline_settings(),
            http_client=client,
            seat_loader=_qa_seat_configs,
            spend_loader=lambda _sid: 0.0,
        )
        verdict = await run_blind_qa(execution, db, router)

    assert len(seen_requests) == 1  # Seat #6B must NOT be invoked on failure
    assert verdict.passed is False
    assert verdict.qa_persona == "Veritas"
    assert verdict.qa_model == "google/gemini-3.8-flash"
    assert verdict.red_team_notes is None
    assert verdict.task_status == "blocked"
    assert verdict.override_outcome_status == "regressed"
    assert any(d["code"] == "insufficient_trades" for d in verdict.defects)

    assert db.luna_tasks[task_id]["status"] == "blocked"
    assert db.founder_overrides[0]["outcome_status"] == "regressed"
    assert len(db.qa_verdicts) == 1
    assert db.qa_verdicts[0]["passed"] is False


@pytest.mark.anyio
async def test_veritas_pass_valid_xau_triggers_red_team_and_marks_done() -> None:
    db = _FakeDbPool()
    task_id = str(uuid4())
    execution_id = str(uuid4())
    db.luna_tasks[task_id] = {"task_id": task_id, "status": "running"}

    execution = PodExecutionResult(
        execution_id=execution_id,
        task_id=task_id,
        seat_id="4",
        persona_used="Quant -> Engine-5",
        model_used="deepseek/deepseek-v4-pro -> deepseek/deepseek-v4-flash",
        is_standby=False,
        effective_spec="XAU/USD 15m London-NY overlap breakout with 1:2 R:R, >= 100 trades.",
        artifact_json={
            "strategy_spec": {
                "symbol": "XAU/USD",
                "timeframe": "15m",
                "session_utc": "12:00-16:00",
                "spread_points": 18.0,
                "slippage_points": 3.0,
            },
            "backtest_metrics": {
                "trade_count": 148,
                "win_rate": 0.44,
                "profit_factor": 1.42,
                "max_drawdown_pct": 6.8,
            },
            "oos_split": {
                "in_sample": {"trade_count": 103, "profit_factor": 1.45},
                "out_of_sample": {"trade_count": 45, "profit_factor": 1.36},
            },
            "pipeline": {
                "quant_seat": "4",
                "quant_persona": "Quant",
                "quant_model": "deepseek/deepseek-v4-pro",
            },
        },
        summary_text="148 trades, PF 1.42, OOS PF 1.36.",
        latency_ms=500,
        cost_usd=0.003,
    )

    invoked_models: list[tuple[str, int]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        invoked_models.append((body["model"], body["max_tokens"]))
        if body["model"] == "google/gemini-3.8-flash":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": json.dumps({"passed": True, "defects": []})}}
                    ],
                    "usage": {"prompt_tokens": 250, "completion_tokens": 30, "cost_usd": 0.0004},
                },
            )
        if body["model"] == "xai/grok-4.5":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "- Asian liquidity spikes can sweep tight 15m stops.\n"
                                    "- Rollover spread widening > 45 pts erodes 1:2 expectancy.\n"
                                    "- CPI/NFP news wick stops risk multi-R slippage."
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 70, "cost_usd": 0.0008},
                },
            )
        raise AssertionError(f"Unexpected model {body['model']}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            settings=_offline_settings(),
            http_client=client,
            seat_loader=_qa_seat_configs,
            spend_loader=lambda _sid: 0.0,
        )
        verdict = await run_blind_qa(execution, db, router)

    assert invoked_models == [
        ("google/gemini-3.8-flash", 1600),
        ("xai/grok-4.5", 1000),
    ]
    assert verdict.passed is True
    assert verdict.defects == []
    assert verdict.red_team_notes is not None
    assert "Asian liquidity spikes" in verdict.red_team_notes
    assert verdict.task_status == "done"
    assert verdict.override_outcome_status is None
    assert verdict.cost_usd == pytest.approx(0.0012, abs=1e-6)

    assert db.luna_tasks[task_id]["status"] == "done"
    assert len(db.qa_verdicts) == 1
    assert db.qa_verdicts[0]["red_team_notes"] == verdict.red_team_notes


@pytest.mark.anyio
async def test_red_team_skipped_when_pf_at_or_below_1_15_or_non_quant_seat() -> None:
    db = _FakeDbPool()
    task_id = str(uuid4())
    db.luna_tasks[task_id] = {"task_id": task_id, "status": "running"}

    low_pf_execution = PodExecutionResult(
        execution_id=str(uuid4()),
        task_id=task_id,
        seat_id="4",
        persona_used="Quant -> Engine-5",
        model_used="deepseek/deepseek-v4-pro -> deepseek/deepseek-v4-flash",
        is_standby=False,
        effective_spec="XAU/USD 15m strategy",
        artifact_json={
            "backtest_metrics": {"trade_count": 120, "profit_factor": 1.15},
        },
        summary_text="120 trades, PF 1.15",
        latency_ms=300,
        cost_usd=0.001,
    )

    eng_execution = PodExecutionResult(
        execution_id=str(uuid4()),
        task_id=task_id,
        seat_id="3",
        persona_used="Koda",
        model_used="moonshotai/Kimi-K3",
        is_standby=False,
        effective_spec="Implement health check endpoint.",
        artifact_json={"summary": "Added /healthz", "deliverable": {"route": "/healthz"}},
        summary_text="Added /healthz",
        latency_ms=200,
        cost_usd=0.001,
    )

    invoked_models: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        invoked_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"passed": True, "defects": []})}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost_usd": 0.0002},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        router = SeatRouter(
            settings=_offline_settings(),
            http_client=client,
            seat_loader=_qa_seat_configs,
            spend_loader=lambda _sid: 0.0,
        )
        verdict_low_pf = await run_blind_qa(low_pf_execution, db, router)
        verdict_eng = await run_blind_qa(eng_execution, db, router)

    assert invoked_models == ["google/gemini-3.8-flash", "google/gemini-3.8-flash"]
    assert verdict_low_pf.passed is True
    assert verdict_low_pf.red_team_notes is None
    assert verdict_eng.passed is True
    assert verdict_eng.red_team_notes is None


@pytest.mark.anyio
async def test_blind_qa_flash_timeout_25s_and_unparseable_output_records_defect() -> None:
    timeout = _build_request_timeout("google/gemini-3.8-flash")
    assert timeout.read == 25.0

    db = _FakeDbPool()
    task_id = str(uuid4())
    db.luna_tasks[task_id] = {"task_id": task_id, "status": "running"}

    execution = PodExecutionResult(
        execution_id=str(uuid4()),
        task_id=task_id,
        seat_id="3",
        persona_used="Koda",
        model_used="moonshotai/Kimi-K3",
        is_standby=False,
        effective_spec="Implement health check endpoint.",
        artifact_json={"summary": "Added /healthz", "deliverable": {"route": "/healthz"}},
        summary_text="Added /healthz",
        latency_ms=200,
        cost_usd=0.001,
    )

    def _bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "NOT VALID JSON AT ALL"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost_usd": 0.0001},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_bad_handler)) as client:
        router = SeatRouter(
            settings=_offline_settings(),
            http_client=client,
            seat_loader=_qa_seat_configs,
            spend_loader=lambda _sid: 0.0,
        )
        verdict = await run_blind_qa(execution, db, router)

    assert verdict.passed is False
    assert verdict.task_status == "blocked"
    assert verdict.defects[0]["code"] == "invalid_qa_response"
    assert db.luna_tasks[task_id]["status"] == "blocked"
    assert len(db.qa_verdicts) == 1
    assert db.qa_verdicts[0]["passed"] is False
