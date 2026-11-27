"""Offline tests for Task #003: DS/AI Active-Recall Drills, Blind QA Grader, & xdityx Job Hunt."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from aurelia.api import create_app
from aurelia.config import Settings
from aurelia.drills import generate_daily_drill, grade_drill_submission
from aurelia.job_hunt import VALID_XDITYX_REPOS, generate_job_hunt_batch
from aurelia.ledger import (
    BoardPacketRecord,
    DSDrillSessionRecord,
    InMemoryLedgerRepository,
    PostgresLedgerRepository,
    SpendEntry,
)
from aurelia.models import SeatModelRouter, SpendGateBlockedError
from aurelia.telegram_bridge import TelegramBridge

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts import run_task_003  # noqa: E402


class RecordingFakeChatModel:
    """Offline LangChain-compatible fake model that records prompts and returns fixed JSON."""

    def __init__(self, responses: list[str], *, input_tokens: int = 120, output_tokens: int = 90):
        self._responses = list(responses)
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(list(messages))
        content = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        return AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "total_tokens": self._input_tokens + self._output_tokens,
            },
        )


def _offline_settings(*, telegram_enabled: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        roster_profile="goat_m1",
        goat_api_key="test-goat-key",
        telegram_enabled=telegram_enabled,
        telegram_bot_token="123456:TESTTOKEN" if telegram_enabled else "",
        telegram_founder_chat_id="999000111" if telegram_enabled else "",
        daily_soft_cap_usd=2.50,
        daily_hard_cap_usd=4.00,
    )


def _make_telegram_capture_client(sent_payloads: list[dict[str, Any]]) -> httpx.Client:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.content:
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent_payloads)}})

    return httpx.Client(transport=httpx.MockTransport(_handler))


def _sample_drill_json() -> str:
    return json.dumps(
        {
            "question_prompt": (
                "An e-commerce client wants to target retention discounts using an X-Learner. "
                "How do you validate unconfoundedness and evaluate uplift using Qini/AUUC?"
            ),
            "constraints": [
                "Address propensity score overlap / positivity.",
                "Contrast Qini coefficient with standard ROC-AUC.",
            ],
            "hidden_rubric": [
                "SECRET_RUBRIC_TOKEN: Explains inverse propensity weighting & overlap.",
                "Distinguishes CATE estimation from churn probability.",
            ],
            "reference_answer": "SECRET_REFERENCE_ANSWER: Use propensity trimming and Qini curves.",
        }
    )


def _sample_grade_json(score: float = 88.0) -> str:
    return json.dumps(
        {
            "score": score,
            "strengths": ["Clear explanation of positivity and Qini curves."],
            "blind_spots": ["Could mention variance stabilization in X-Learner second stage."],
            "optimal_interview_framing": "Start with business cost of targeting always-takers.",
        }
    )


def _sample_job_hunt_json(count: int = 3) -> str:
    items = [
        {
            "company_tier": "Tier-1 Analytics Consulting",
            "target_company": "Fractal Analytics",
            "role_title": "Senior Data Scientist - Decision Science",
            "mapped_repo": "profit-uplift-modeling-system",
            "resume_bullets": [
                "Implemented T-Learner and X-Learner uplift pipelines with Qini/AUUC evaluation."
            ],
            "cover_points": ["Direct alignment with causal marketing optimization."],
            "technical_talking_points": ["Propensity overlap and CATE validation."],
        },
        {
            "company_tier": "Tier-1 Analytics Consulting",
            "target_company": "Tiger Analytics",
            "role_title": "Lead Forecasting & MLOps Scientist",
            "mapped_repo": "xoserve-uk-gas-demand-forecasting",
            "resume_bullets": [
                "Built ARIMA/SARIMA forecasting pipeline with rolling-window CV and FastAPI CI/CD."
            ],
            "cover_points": ["Production time-series deployment with Docker and Render."],
            "technical_talking_points": ["Stationarity tests and leakage-free CV."],
        },
        {
            "company_tier": "Product DS / MLOps",
            "target_company": "Atlassian",
            "role_title": "Senior MLOps Engineer",
            "mapped_repo": "Churn-Mlops-System",
            "resume_bullets": [
                "Engineered drift detection and Prefect orchestration with GitHub Actions CI/CD."
            ],
            "cover_points": ["End-to-end automated retraining governance."],
            "technical_talking_points": ["Data vs concept drift thresholds."],
        },
    ]
    return json.dumps({"targets": items[:count]})


def test_drill_generation_persists_awaiting_answer_and_hides_rubric_from_telegram() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    seat2 = RecordingFakeChatModel([_sample_drill_json()])
    router = SeatModelRouter(ledger=ledger, settings=settings, seat_overrides={"2": seat2})
    sent: list[dict[str, Any]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_telegram_capture_client(sent),
    )

    result = generate_daily_drill(
        topic="causal_inference_uplift",
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )

    assert result.drill.id == 1
    assert result.drill.status == "AWAITING_ANSWER"
    assert result.drill.topic == "causal_inference_uplift"
    assert "SECRET_RUBRIC_TOKEN" in str(result.drill.question_payload["hidden_rubric"])
    assert len(sent) == 1
    telegram_text = sent[0]["text"]
    assert "X-Learner" in telegram_text
    assert "/answer 1 <your_answer>" in telegram_text
    assert "SECRET_RUBRIC_TOKEN" not in telegram_text
    assert "SECRET_REFERENCE_ANSWER" not in telegram_text


def test_blind_seat6_grading_strips_seat2_attribution_and_computes_7day_accuracy() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    seat2 = RecordingFakeChatModel([_sample_drill_json(), _sample_drill_json()])
    seat6 = RecordingFakeChatModel([_sample_grade_json(88.0), _sample_grade_json(60.0)])
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"2": seat2, "6": seat6},
    )
    sent: list[dict[str, Any]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_telegram_capture_client(sent),
    )

    d1 = generate_daily_drill(
        topic="causal_inference_uplift",
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )
    g1 = grade_drill_submission(
        drill_id=None,
        founder_answer="Check propensity overlap and evaluate Qini/AUUC uplift curves.",
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )

    assert g1.drill.id == d1.drill.id
    assert g1.drill.status == "GRADED"
    assert g1.score == 88.0
    assert g1.accuracy_stats["accuracy_pct"] == 88.0
    assert g1.accuracy_stats["meets_kpi"] is True
    # Verify Seat #6 received sanitized BlindAuditPacket with zero Seat #2 attribution
    seat6_prompt = seat6.calls[0][1].content
    assert "Seat #2" not in seat6_prompt
    assert "authored_by" not in seat6_prompt

    # Second drill graded at 60.0 -> rolling 7-day average = 74.0 (< 80% Charter KPI)
    d2 = generate_daily_drill(
        topic="ab_testing_experimentation",
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )
    g2 = grade_drill_submission(
        drill_id=d2.drill.id,
        founder_answer="Run a t-test.",
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )
    assert g2.accuracy_stats["graded_count"] == 2
    assert g2.accuracy_stats["accuracy_pct"] == 74.0
    assert g2.accuracy_stats["meets_kpi"] is False


def test_job_hunt_batch_maps_xdityx_repos_and_runs_blind_qa() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    seat2 = RecordingFakeChatModel([_sample_job_hunt_json(3)])
    seat6 = RecordingFakeChatModel([json.dumps({"qa_status": "PASSED", "qa_notes": "Grounded."})])
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"2": seat2, "6": seat6},
    )
    sent: list[dict[str, Any]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_telegram_capture_client(sent),
    )

    batch = generate_job_hunt_batch(
        count=3,
        ledger=ledger,
        router=router,
        telegram_bridge=bridge,
        settings=settings,
    )

    assert batch.effective_count == 3
    assert batch.throttled_by_soft_cap is False
    assert batch.qa_status == "PASSED"
    assert len(batch.targets) == 3
    assert all(t.mapped_repo in VALID_XDITYX_REPOS for t in batch.targets)
    assert batch.weekly_stats["total_targets"] == 3
    assert batch.weekly_stats["meets_kpi"] is True
    assert "xdityx/profit-uplift-modeling-system" in sent[0]["text"]
    assert "profit-uplift-modeling-system" in seat6.calls[0][1].content


def test_soft_cap_throttles_job_hunt_batch_to_one_target() -> None:
    settings = _offline_settings(telegram_enabled=False)
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.record_spend(
        SpendEntry(
            seat_id="2",
            role_name="Strategy, Learning & Career",
            model_name="qwen/qwen3-coder-next",
            run_id="prior-spend",
            input_tokens=100,
            output_tokens=100,
            cached_tokens=0,
            cost_usd=2.60,
        )
    )
    seat2 = RecordingFakeChatModel([_sample_job_hunt_json(1)])
    seat6 = RecordingFakeChatModel([json.dumps({"qa_status": "PASSED", "qa_notes": "OK"})])
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"2": seat2, "6": seat6},
    )

    batch = generate_job_hunt_batch(count=3, ledger=ledger, router=router, settings=settings)

    assert batch.requested_count == 3
    assert batch.effective_count == 1
    assert batch.throttled_by_soft_cap is True
    assert len(batch.targets) == 1


def test_hard_cap_freeze_aborts_drills_and_jobs_with_zero_llm_calls() -> None:
    settings = _offline_settings(telegram_enabled=False)
    ledger = InMemoryLedgerRepository(settings=settings)
    ledger.create_drill_session(
        DSDrillSessionRecord(
            run_id="r1",
            ist_date="2026-11-27",
            topic="causal_inference_uplift",
            difficulty="senior",
            question_payload={"question_prompt": "Test?"},
        )
    )
    ledger.set_system_frozen(True, reason="$4.00 hard cap")

    seat2 = RecordingFakeChatModel([_sample_drill_json()])
    seat6 = RecordingFakeChatModel([_sample_grade_json()])
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"2": seat2, "6": seat6},
    )

    with pytest.raises(SpendGateBlockedError):
        generate_daily_drill(ledger=ledger, router=router, settings=settings)
    with pytest.raises(SpendGateBlockedError):
        grade_drill_submission(1, "My answer", ledger=ledger, router=router, settings=settings)
    with pytest.raises(SpendGateBlockedError):
        generate_job_hunt_batch(count=3, ledger=ledger, router=router, settings=settings)

    assert len(seat2.calls) == 0
    assert len(seat6.calls) == 0


def test_telegram_commands_and_luna_ratified_charter_context() -> None:
    settings = _offline_settings()
    ledger = InMemoryLedgerRepository(settings=settings)
    charter_run_id = uuid4()
    ledger.save_charter(
        charter_run_id,
        {
            "institution_name": "Aurelia Autonomous Capital & DS Studio",
            "bi_management_confirmed": True,
        },
        status="APPROVED",
    )

    seat_plus1 = RecordingFakeChatModel(["Charter is ratified and active."])
    seat2 = RecordingFakeChatModel([_sample_drill_json(), _sample_job_hunt_json(2)])
    seat6 = RecordingFakeChatModel(
        [_sample_grade_json(91.0), json.dumps({"qa_status": "PASSED", "qa_notes": "Clean."})]
    )
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"+1": seat_plus1, "2": seat2, "6": seat6},
    )
    sent: list[dict[str, Any]] = []
    bridge = TelegramBridge(
        settings=settings,
        ledger=ledger,
        router=router,
        http_client=_make_telegram_capture_client(sent),
    )

    # 1. Luna free-text with NO pending Board packets:
    #    includes ratified charter and omits Approve/Reject footer
    chat_res = bridge.handle_update(
        {"message": {"chat": {"id": 999000111}, "text": "What is our charter status?"}}
    )
    assert chat_res["llm_invoked"] is True
    assert "Tap ✅ Approve / ❌ Reject" not in chat_res["reply"]
    luna_prompt = seat_plus1.calls[0][-1].content
    assert "Aurelia Autonomous Capital & DS Studio" in luna_prompt
    assert '"bi_management_confirmed": true' in luna_prompt
    assert '"ratification_timestamp":' in luna_prompt

    # 2. If a PENDING Board packet exists, Luna DOES append the Approve/Reject footer
    ledger.upsert_board_packet(
        BoardPacketRecord(
            run_id=str(uuid4()),
            origin_seat="7",
            title="Pending Proposal",
            payload={},
            founder_verdict="PENDING",
        )
    )
    chat_res_pending = bridge.handle_update(
        {"message": {"chat": {"id": 999000111}, "text": "Status?"}}
    )
    assert "Tap ✅ Approve / ❌ Reject" in chat_res_pending["reply"]

    # 3. Telegram /drill, /drill_stats, /answer, /jobs
    drill_res = bridge.handle_update(
        {"message": {"chat": {"id": 999000111}, "text": "/drill causal_inference_uplift"}}
    )
    assert drill_res["action"] == "command:/drill"
    assert drill_res["llm_invoked"] is True

    stats_res = bridge.handle_update(
        {"message": {"chat": {"id": 999000111}, "text": "/drill_stats"}}
    )
    assert stats_res["action"] == "command:/drill_stats"
    assert stats_res["llm_invoked"] is False
    assert stats_res["stats"]["open_drills_count"] == 1

    answer_res = bridge.handle_update(
        {"message": {"chat": {"id": 999000111}, "text": "/answer Use propensity overlap & Qini."}}
    )
    assert answer_res["action"] == "command:/answer"
    assert answer_res["score"] == 91.0

    jobs_res = bridge.handle_update(
        {"message": {"chat": {"id": 999000111}, "text": "/jobs 2"}}
    )
    assert jobs_res["action"] == "command:/jobs"
    assert jobs_res["effective_count"] == 2
    assert jobs_res["qa_status"] == "PASSED"


def test_fastapi_drills_and_jobs_endpoints_and_cli_task_003(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _offline_settings(telegram_enabled=False)
    ledger = InMemoryLedgerRepository(settings=settings)
    seat2 = RecordingFakeChatModel(
        [
            _sample_drill_json(),
            _sample_job_hunt_json(2),
            _sample_drill_json(),
            _sample_job_hunt_json(2),
        ]
    )
    seat6 = RecordingFakeChatModel(
        [
            _sample_grade_json(85.0),
            json.dumps({"qa_status": "PASSED", "qa_notes": "Verified."}),
            json.dumps({"qa_status": "PASSED", "qa_notes": "Verified."}),
        ]
    )
    router = SeatModelRouter(
        ledger=ledger,
        settings=settings,
        seat_overrides={"2": seat2, "6": seat6},
    )
    app = create_app(
        settings=settings,
        ledger=ledger,
        router=router,
        checkpointer=MemorySaver(),
    )

    with TestClient(app) as client:
        gen_resp = client.post("/drills/generate", json={"topic": "time_series_forecasting"})
        assert gen_resp.status_code == 200
        drill_id = gen_resp.json()["drill_id"]

        ans_resp = client.post(
            f"/drills/{drill_id}/answer",
            json={"answer": "Use ADF test and rolling-window CV without future leakage."},
        )
        assert ans_resp.status_code == 200
        assert ans_resp.json()["score"] == 85.0

        stats_resp = client.get("/drills/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["accuracy_pct"] == 85.0
        assert stats_resp.json()["meets_kpi"] is True

        jobs_resp = client.post("/jobs/generate", json={"count": 2})
        assert jobs_resp.status_code == 200
        assert jobs_resp.json()["qa_status"] == "PASSED"
        assert len(jobs_resp.json()["targets"]) == 2

    cli_result = run_task_003.execute_task_003(
        mode="both",
        topic="mlops_and_agentic_systems",
        count=2,
        dispatch_telegram=False,
        settings=settings,
        ledger=ledger,
        router=router,
    )
    assert cli_result.drill_result is not None
    assert cli_result.job_hunt_result is not None

    monkeypatch.setattr(run_task_003, "execute_task_003", lambda **kwargs: cli_result)
    assert run_task_003.main(["--mode", "both", "--no-telegram"]) == 0


def test_postgres_ledger_drills_jobs_and_charter_sql() -> None:
    executed: list[tuple[str, Any]] = []
    now_utc = datetime.now(UTC)

    class FakeResult:
        def __init__(self, row: Any = None, rows: list[Any] | None = None):
            self._row = row
            self._rows = rows or []

        def fetchone(self) -> Any:
            return self._row

        def fetchall(self) -> list[Any]:
            return self._rows

    class FakeConn:
        def execute(self, sql: str, params: Any = None) -> FakeResult:
            executed.append((sql, params))
            normalized = " ".join(sql.split()).upper()
            if "INSERT INTO DS_DRILL_SESSIONS" in normalized:
                return FakeResult(
                    row=(
                        1,
                        "run-1",
                        "2026-11-27",
                        "causal_inference_uplift",
                        "senior",
                        {"question_prompt": "Q?"},
                        None,
                        None,
                        None,
                        "AWAITING_ANSWER",
                        now_utc,
                        None,
                    )
                )
            if "UPDATE DS_DRILL_SESSIONS" in normalized:
                return FakeResult(
                    row=(
                        1,
                        "run-1",
                        "2026-11-27",
                        "causal_inference_uplift",
                        "senior",
                        {"question_prompt": "Q?"},
                        "My answer",
                        90.0,
                        {"score": 90.0},
                        "GRADED",
                        now_utc,
                        now_utc,
                    )
                )
            if "FROM DS_DRILL_SESSIONS" in normalized and "AVG(SEAT6_SCORE)" in normalized:
                return FakeResult(row=(2, 2, 87.5, 1))
            if "INSERT INTO JOB_HUNT_TARGETS" in normalized:
                return FakeResult(
                    row=(
                        1,
                        "run-2",
                        "2026-11-27",
                        "Tier-1",
                        "Senior DS",
                        "Fractal Analytics",
                        "profit-uplift-modeling-system",
                        {"resume_bullets": ["Built uplift pipeline"]},
                        "PASSED",
                        "SHORTLISTED",
                        now_utc,
                    )
                )
            if "FROM JOB_HUNT_TARGETS" in normalized and "COUNT(*)" in normalized:
                return FakeResult(row=(3, 3))
            if "FROM INSTITUTIONAL_CHARTERS" in normalized:
                return FakeResult(
                    row=(
                        1,
                        uuid4(),
                        {"institution_name": "Aurelia", "bi_management_confirmed": True},
                        "APPROVED",
                        now_utc - timedelta(hours=1),
                    )
                )
            return FakeResult()

    class FakeCtx:
        def __init__(self, conn: FakeConn):
            self._conn = conn

        def __enter__(self) -> FakeConn:
            return self._conn

        def __exit__(self, *args: Any) -> None:
            return None

    class FakePool:
        def __init__(self) -> None:
            self.conn = FakeConn()

        def connection(self) -> FakeCtx:
            return FakeCtx(self.conn)

    repo = PostgresLedgerRepository(pool=FakePool())  # type: ignore[arg-type]
    repo.ensure_schema()
    schema_sql = "\n".join(sql for sql, _ in executed)
    assert "ds_drill_sessions" in schema_sql
    assert "job_hunt_targets" in schema_sql

    created = repo.create_drill_session(
        DSDrillSessionRecord(
            run_id="run-1",
            ist_date="2026-11-27",
            topic="causal_inference_uplift",
            difficulty="senior",
            question_payload={"question_prompt": "Q?"},
        )
    )
    assert created.id == 1

    graded = repo.update_drill_grade(
        1,
        founder_response="My answer",
        seat6_score=90.0,
        seat6_feedback={"score": 90.0},
    )
    assert graded is not None and graded.seat6_score == 90.0

    drill_stats = repo.get_drill_accuracy_stats(days=7)
    assert drill_stats["accuracy_pct"] == 87.5
    assert drill_stats["meets_kpi"] is True

    job_stats = repo.get_weekly_job_hunt_stats(days=7)
    assert job_stats["total_targets"] == 3
    assert job_stats["meets_kpi"] is True

    charter = repo.get_latest_approved_charter()
    assert charter is not None
    assert charter.charter_json["institution_name"] == "Aurelia"
