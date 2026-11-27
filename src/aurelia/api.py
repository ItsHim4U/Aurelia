"""FastAPI control plane for Aurelia Founding Core, spend ledger, and Board verdicts."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, status
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, field_validator

from aurelia.charter import (
    explain_charter_validation_failure,
    extract_charter_from_payload,
    is_charter_task,
    validate_charter_rules,
)
from aurelia.config import LOCKED_ROSTER, Settings, get_active_roster, get_settings
from aurelia.drills import generate_daily_drill, grade_drill_submission
from aurelia.graph import AureliaState, compile_founding_core
from aurelia.job_hunt import generate_job_hunt_batch
from aurelia.ledger import (
    BoardPacketRecord,
    LedgerRepository,
    PostgresLedgerRepository,
    build_pool_options,
    check_spend_gate,
    compute_founder_escape_rate,
)
from aurelia.models import SeatModelRouter, SpendGateBlockedError
from aurelia.scheduler import ISTGovernanceScheduler
from aurelia.telegram_bridge import TelegramBridge
from aurelia.verdicts import (
    RunNotAwaitingVerdictError,
    RunNotFoundError,
    apply_founder_verdict,
)
from aurelia.xau_backtester import (
    DEFAULT_SEED,
    DEFAULT_SLIPPAGE_POINTS,
    DEFAULT_SPREAD_POINTS,
    run_xau_backtest_batch,
)


class HealthResponse(BaseModel):
    """Health check payload."""

    status: Literal["ok"] = "ok"
    system_frozen: bool


class LedgerStatusResponse(BaseModel):
    """Daily spend ledger and empirical Founder escape rate status."""

    daily_spend_usd: float
    soft_cap_usd: float
    hard_cap_usd: float
    gate_status: str
    pool_gate_status: str
    system_frozen: bool
    founder_escape_rate: float
    founder_error_ceiling_pct: float
    total_reviewed_packets: int
    rejected_packets: int


class RunStartRequest(BaseModel):
    """Request payload to start a Founding Core execution thread."""

    run_id: str | None = None
    task_title: str = Field(min_length=1)
    task_brief: str = Field(min_length=1)
    origin_seat: str = "7"
    draft_payload: dict[str, Any] = Field(default_factory=dict)
    max_revisions: int = Field(default=2, ge=0, le=10)

    @field_validator("origin_seat")
    @classmethod
    def validate_origin_seat(cls, value: str) -> str:
        if value not in LOCKED_ROSTER:
            raise ValueError(f"Unknown origin_seat {value!r}; must belong to LOCKED_ROSTER.")
        return value


class RunStartResponse(BaseModel):
    """Response returned after starting a Founding Core thread up to Board interrupt or failure."""

    run_id: str
    thread_id: str
    status: str
    qa_status: str | None = None
    ceo_status: str | None = None
    luna_briefing: str | None = None
    revision_count: int = 0
    founder_verdict: str | None = None
    interrupt: dict[str, Any] | None = None


class FounderVerdictRequest(BaseModel):
    """Founder verdict payload to resume a Board-interrupted run."""

    verdict: Literal["ACCEPTED", "REJECTED"]
    feedback: str | None = None


class FounderVerdictResponse(BaseModel):
    """Response returned after recording Founder verdict and resuming the graph."""

    run_id: str
    verdict: Literal["ACCEPTED", "REJECTED"]
    feedback: str | None = None
    status: str
    founder_escape_rate: float
    auto_frozen: bool
    system_frozen: bool


class DrillGenerateRequest(BaseModel):
    """Request payload to generate a Seat #2 DS/AI active-recall drill."""

    topic: str | None = None
    difficulty: str = "senior"
    dispatch_telegram: bool = True


class DrillAnswerRequest(BaseModel):
    """Request payload to submit a Founder answer for Seat #6 blind grading."""

    answer: str | None = None
    founder_answer: str | None = None
    dispatch_telegram: bool = True

    def resolved_answer(self) -> str:
        text = (self.answer if self.answer is not None else self.founder_answer) or ""
        return text.strip()


class JobHuntGenerateRequest(BaseModel):
    """Request payload to generate xdityx-mapped job-hunt targets with Seat #6 QA."""

    count: int = Field(default=3, ge=1, le=10)
    dispatch_telegram: bool = True


class XauBacktestRequest(BaseModel):
    """Request payload to run a deterministic XAU/USD R:R batch backtest."""

    rr_targets: list[float] | None = None
    seed: int = DEFAULT_SEED
    spread_points: float = DEFAULT_SPREAD_POINTS
    slippage_points: float = DEFAULT_SLIPPAGE_POINTS
    is_essential: bool = False
    dispatch_telegram: bool = True


def get_app_settings(request: Request) -> Settings:
    """Resolve active runtime settings from app state."""
    return request.app.state.settings


def get_ledger(request: Request) -> LedgerRepository:
    """Resolve active LedgerRepository from app state."""
    ledger = getattr(request.app.state, "ledger", None)
    if ledger is None:
        raise RuntimeError("LedgerRepository is not initialized on application state.")
    return ledger


def get_router(request: Request) -> SeatModelRouter:
    """Resolve active SeatModelRouter from app state."""
    router = getattr(request.app.state, "router", None)
    if router is None:
        raise RuntimeError("SeatModelRouter is not initialized on application state.")
    return router


def get_founding_graph(request: Request) -> CompiledStateGraph[Any]:
    """Resolve compiled Founding Core graph from app state."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise RuntimeError("Founding Core graph is not initialized on application state.")
    return graph


def get_telegram_bridge(request: Request) -> TelegramBridge:
    """Resolve active TelegramBridge from app state."""
    bridge = getattr(request.app.state, "telegram_bridge", None)
    if bridge is None:
        raise RuntimeError("TelegramBridge is not initialized on application state.")
    return bridge


def get_scheduler(request: Request) -> ISTGovernanceScheduler:
    """Resolve active ISTGovernanceScheduler from app state."""
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is None:
        raise RuntimeError("ISTGovernanceScheduler is not initialized on application state.")
    return scheduler


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
LedgerDep = Annotated[LedgerRepository, Depends(get_ledger)]
RouterDep = Annotated[SeatModelRouter, Depends(get_router)]
GraphDep = Annotated[CompiledStateGraph[Any], Depends(get_founding_graph)]
TelegramDep = Annotated[TelegramBridge, Depends(get_telegram_bridge)]
SchedulerDep = Annotated[ISTGovernanceScheduler, Depends(get_scheduler)]


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return dict(value)
    return {"value": value}


def create_app(
    *,
    settings: Settings | None = None,
    ledger: LedgerRepository | None = None,
    router: SeatModelRouter | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    telegram_bridge: TelegramBridge | None = None,
    scheduler: ISTGovernanceScheduler | None = None,
) -> FastAPI:
    """Create the Aurelia FastAPI control plane application with optional test dependencies."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pg_ledger: PostgresLedgerRepository | None = None
        pg_pool: ConnectionPool[Any] | None = None
        owned_bridge: TelegramBridge | None = None

        try:
            if app.state.ledger is None:
                pg_ledger = PostgresLedgerRepository.from_dsn(active_settings.database_url)
                if isinstance(pg_ledger, PostgresLedgerRepository):
                    pg_ledger._settings = active_settings
                pg_ledger.ensure_schema()
                app.state.ledger = pg_ledger

            if app.state.router is None:
                app.state.router = SeatModelRouter(
                    ledger=app.state.ledger,
                    settings=active_settings,
                )

            if app.state.checkpointer is None:
                if (
                    active_settings.langgraph_strict_msgpack
                    and os.getenv("LANGGRAPH_STRICT_MSGPACK") is None
                ):
                    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
                pg_pool = ConnectionPool(
                    conninfo=active_settings.database_url,
                    min_size=1,
                    max_size=5,
                    open=True,
                    **build_pool_options(
                        conn_kwargs={
                            "autocommit": True,
                            "prepare_threshold": 0,
                            "row_factory": dict_row,
                        },
                        check=getattr(ConnectionPool, "check_connection", None),
                    ),
                )
                app.state.pg_pool = pg_pool
                saver = PostgresSaver(pg_pool)
                saver.setup()
                app.state.checkpointer = saver

            if app.state.graph is None:
                app.state.graph = compile_founding_core(
                    checkpointer=app.state.checkpointer,
                    router=app.state.router,
                    settings=active_settings,
                )

            if app.state.telegram_bridge is None:
                owned_bridge = TelegramBridge(
                    settings=active_settings,
                    ledger=app.state.ledger,
                    router=app.state.router,
                    graph=app.state.graph,
                )
                app.state.telegram_bridge = owned_bridge

            if hasattr(app.state.ledger, "set_telegram_bridge"):
                app.state.ledger.set_telegram_bridge(app.state.telegram_bridge)

            if app.state.scheduler is None:
                app.state.scheduler = ISTGovernanceScheduler(
                    ledger=app.state.ledger,
                    router=app.state.router,
                    telegram_bridge=app.state.telegram_bridge,
                    settings=active_settings,
                )

            yield
        finally:
            if owned_bridge is not None:
                owned_bridge.close()
            if pg_pool is not None:
                pg_pool.close()
            if pg_ledger is not None:
                pg_ledger.close()

    app = FastAPI(title="Aurelia Control Plane", version="0.1.0", lifespan=lifespan)
    app.state.settings = active_settings
    app.state.ledger = ledger
    app.state.pg_pool = None
    app.state.router = router or (
        SeatModelRouter(ledger=ledger, settings=active_settings) if ledger is not None else None
    )
    app.state.checkpointer = checkpointer
    app.state.graph = (
        compile_founding_core(
            checkpointer=checkpointer,
            router=app.state.router,
            settings=active_settings,
        )
        if checkpointer is not None and app.state.router is not None
        else None
    )
    app.state.telegram_bridge = telegram_bridge or (
        TelegramBridge(
            settings=active_settings,
            ledger=ledger,
            router=app.state.router,
            graph=app.state.graph,
        )
        if ledger is not None and app.state.router is not None
        else None
    )
    if ledger is not None and app.state.telegram_bridge is not None and hasattr(
        ledger, "set_telegram_bridge"
    ):
        ledger.set_telegram_bridge(app.state.telegram_bridge)
    app.state.scheduler = scheduler or (
        ISTGovernanceScheduler(
            ledger=ledger,
            router=app.state.router,
            telegram_bridge=app.state.telegram_bridge,
            settings=active_settings,
        )
        if ledger is not None and app.state.router is not None
        else None
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request, app_settings: SettingsDep) -> HealthResponse:
        active_ledger = getattr(request.app.state, "ledger", None)
        persisted_frozen = active_ledger.is_system_frozen() if active_ledger is not None else False
        return HealthResponse(
            status="ok",
            system_frozen=bool(persisted_frozen or app_settings.system_frozen),
        )

    @app.get("/ledger/status", response_model=LedgerStatusResponse)
    def ledger_status(
        app_settings: SettingsDep,
        repo: LedgerDep,
    ) -> LedgerStatusResponse:
        daily_spend = repo.get_daily_spend_ist()
        is_frozen = repo.is_system_frozen() or app_settings.system_frozen
        active_roster = get_active_roster(app_settings)
        gate_status = check_spend_gate(
            daily_spend_usd=daily_spend,
            soft_cap=app_settings.daily_soft_cap_usd,
            hard_cap=app_settings.daily_hard_cap_usd,
            seat_key="1",
            system_frozen=is_frozen,
            roster=active_roster,
        )
        pool_gate_status = check_spend_gate(
            daily_spend_usd=daily_spend,
            soft_cap=app_settings.daily_soft_cap_usd,
            hard_cap=app_settings.daily_hard_cap_usd,
            seat_key="pool_fast",
            system_frozen=is_frozen,
            roster=active_roster,
        )
        total_reviewed, rejected = repo.get_founder_escape_stats()
        escape_rate = compute_founder_escape_rate(total_reviewed, rejected)
        return LedgerStatusResponse(
            daily_spend_usd=daily_spend,
            soft_cap_usd=app_settings.daily_soft_cap_usd,
            hard_cap_usd=app_settings.daily_hard_cap_usd,
            gate_status=gate_status,
            pool_gate_status=pool_gate_status,
            system_frozen=is_frozen,
            founder_escape_rate=escape_rate,
            founder_error_ceiling_pct=app_settings.founder_error_ceiling_pct,
            total_reviewed_packets=total_reviewed,
            rejected_packets=rejected,
        )

    @app.post("/runs/start", response_model=RunStartResponse)
    def start_run(
        payload: RunStartRequest,
        app_settings: SettingsDep,
        repo: LedgerDep,
        graph: GraphDep,
        bridge: TelegramDep,
    ) -> RunStartResponse:
        run_id = payload.run_id or str(uuid4())
        config = {"configurable": {"thread_id": run_id}}
        initial_state: AureliaState = {
            "run_id": run_id,
            "task_title": payload.task_title,
            "task_brief": payload.task_brief,
            "origin_seat": payload.origin_seat,
            "draft_payload": dict(payload.draft_payload),
            "qa_status": "PENDING",
            "qa_notes": "",
            "ceo_status": "PENDING",
            "ceo_notes": "",
            "luna_briefing": None,
            "revision_count": 0,
            "max_revisions": payload.max_revisions,
            "founder_verdict": None,
            "founder_feedback": None,
            "status": "IN_PROGRESS",
        }

        try:
            result = graph.invoke(initial_state, config=config)
        except SpendGateBlockedError as exc:
            is_frozen = repo.is_system_frozen() or app_settings.system_frozen
            code = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if is_frozen
                else status.HTTP_429_TOO_MANY_REQUESTS
            )
            raise HTTPException(status_code=code, detail=str(exc)) from exc

        interrupt_payload = _extract_interrupt_payload(result)
        snapshot = graph.get_state(config)
        values = dict(snapshot.values) if snapshot and snapshot.values else dict(result)

        if interrupt_payload is not None:
            luna_briefing = str(interrupt_payload.get("briefing") or "")
            qa_status = str(values.get("qa_status") or "PASSED")
            ceo_status = str(values.get("ceo_status") or "APPROVED")
            revision_count = int(values.get("revision_count") or 0)
            charter = extract_charter_from_payload(values)
            packet_payload: dict[str, Any] = {
                "task_brief": payload.task_brief,
                "draft_payload": values.get("draft_payload") or {},
                "qa_notes": values.get("qa_notes") or "",
                "ceo_notes": values.get("ceo_notes") or "",
                "luna_briefing": luna_briefing,
                "revision_count": revision_count,
            }
            if is_charter_task(values):
                packet_payload["charter_violations"] = (
                    validate_charter_rules(charter)
                    if charter is not None
                    else explain_charter_validation_failure(values)
                )
            packet = BoardPacketRecord(
                run_id=run_id,
                origin_seat=payload.origin_seat,
                title=payload.task_title,
                payload=packet_payload,
                qa_status=qa_status,
                ceo_status=ceo_status,
                founder_verdict="PENDING",
                founder_feedback=None,
            )
            repo.upsert_board_packet(packet)
            if charter is not None:
                try:
                    run_uuid = UUID(run_id)
                except ValueError:
                    run_uuid = None
                if run_uuid is not None:
                    repo.save_charter(run_uuid, charter.model_dump(), status="DRAFT")
            bridge.send_luna_briefing(run_id, payload.task_title, luna_briefing)
            return RunStartResponse(
                run_id=run_id,
                thread_id=run_id,
                status="AWAITING_FOUNDER_VERDICT",
                qa_status=qa_status,
                ceo_status=ceo_status,
                luna_briefing=luna_briefing,
                revision_count=revision_count,
                founder_verdict="PENDING",
                interrupt=interrupt_payload,
            )

        return RunStartResponse(
            run_id=run_id,
            thread_id=run_id,
            status=str(values.get("status") or "COMPLETED"),
            qa_status=values.get("qa_status"),
            ceo_status=values.get("ceo_status"),
            luna_briefing=values.get("luna_briefing"),
            revision_count=int(values.get("revision_count") or 0),
            founder_verdict=values.get("founder_verdict"),
            interrupt=None,
        )

    @app.post("/runs/{run_id}/verdict", response_model=FounderVerdictResponse)
    def submit_verdict(
        run_id: str,
        payload: FounderVerdictRequest,
        app_settings: SettingsDep,
        repo: LedgerDep,
        graph: GraphDep,
    ) -> FounderVerdictResponse:
        try:
            outcome = apply_founder_verdict(
                run_id=run_id,
                verdict=payload.verdict,
                feedback=payload.feedback,
                settings=app_settings,
                ledger=repo,
                graph=graph,
                allow_ledger_only_when_untracked=False,
            )
        except RunNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RunNotAwaitingVerdictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

        return FounderVerdictResponse(
            run_id=outcome.run_id,
            verdict=outcome.verdict,
            feedback=outcome.feedback,
            status=outcome.status,
            founder_escape_rate=outcome.founder_escape_rate,
            auto_frozen=outcome.auto_frozen,
            system_frozen=outcome.system_frozen,
        )

    @app.post("/governance/reset")
    def governance_reset(scheduler_svc: SchedulerDep) -> dict[str, Any]:
        return scheduler_svc.run_midnight_reset()

    @app.post("/governance/scrum")
    def governance_scrum(scheduler_svc: SchedulerDep) -> dict[str, Any]:
        return scheduler_svc.run_daily_scrum()

    @app.post("/governance/eod")
    def governance_eod(scheduler_svc: SchedulerDep) -> dict[str, Any]:
        return scheduler_svc.run_eod_rollup()

    @app.post("/telegram/webhook")
    async def telegram_webhook(
        request: Request,
        bridge: TelegramDep,
    ) -> dict[str, Any]:
        update = await request.json()
        if not isinstance(update, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Telegram webhook payload must be a JSON object.",
            )
        return bridge.handle_update(update)

    @app.post("/drills/generate")
    def generate_drill_endpoint(
        app_settings: SettingsDep,
        repo: LedgerDep,
        seat_router: RouterDep,
        bridge: TelegramDep,
        payload: DrillGenerateRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or DrillGenerateRequest()
        try:
            result = generate_daily_drill(
                topic=req.topic,
                difficulty=req.difficulty,
                ledger=repo,
                router=seat_router,
                telegram_bridge=bridge if req.dispatch_telegram else None,
                settings=app_settings,
            )
        except SpendGateBlockedError as exc:
            is_frozen = repo.is_system_frozen() or app_settings.system_frozen
            code = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if is_frozen
                else status.HTTP_429_TOO_MANY_REQUESTS
            )
            raise HTTPException(status_code=code, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return {
            "drill_id": result.drill.id,
            "run_id": result.run_id,
            "ist_date": result.drill.ist_date,
            "topic": result.drill.topic,
            "difficulty": result.drill.difficulty,
            "status": result.drill.status,
            "question_prompt": result.drill.question_payload.get("question_prompt"),
            "constraints": result.drill.question_payload.get("constraints", []),
            "prompt_message": result.prompt_message,
        }

    @app.post("/drills/{drill_id}/answer")
    def answer_drill_endpoint(
        drill_id: int,
        payload: DrillAnswerRequest,
        app_settings: SettingsDep,
        repo: LedgerDep,
        seat_router: RouterDep,
        bridge: TelegramDep,
    ) -> dict[str, Any]:
        answer_text = payload.resolved_answer()
        if not answer_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="answer (or founder_answer) must be non-empty.",
            )
        try:
            graded = grade_drill_submission(
                drill_id=drill_id,
                founder_answer=answer_text,
                ledger=repo,
                router=seat_router,
                telegram_bridge=bridge if payload.dispatch_telegram else None,
                settings=app_settings,
            )
        except SpendGateBlockedError as exc:
            is_frozen = repo.is_system_frozen() or app_settings.system_frozen
            code = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if is_frozen
                else status.HTTP_429_TOO_MANY_REQUESTS
            )
            raise HTTPException(status_code=code, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

        return {
            "drill_id": graded.drill.id,
            "status": graded.drill.status,
            "score": graded.score,
            "strengths": graded.strengths,
            "blind_spots": graded.blind_spots,
            "optimal_interview_framing": graded.optimal_interview_framing,
            "accuracy_stats": graded.accuracy_stats,
            "feedback_message": graded.feedback_message,
        }

    @app.get("/drills/stats")
    def drill_stats_endpoint(repo: LedgerDep) -> dict[str, Any]:
        stats = dict(repo.get_drill_accuracy_stats(days=7))
        latest_open = repo.get_latest_open_drill()
        stats["latest_open_drill_id"] = latest_open.id if latest_open is not None else None
        return stats

    @app.post("/jobs/generate")
    def generate_jobs_endpoint(
        app_settings: SettingsDep,
        repo: LedgerDep,
        seat_router: RouterDep,
        bridge: TelegramDep,
        payload: JobHuntGenerateRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or JobHuntGenerateRequest()
        try:
            batch = generate_job_hunt_batch(
                count=req.count,
                ledger=repo,
                router=seat_router,
                telegram_bridge=bridge if req.dispatch_telegram else None,
                settings=app_settings,
            )
        except SpendGateBlockedError as exc:
            is_frozen = repo.is_system_frozen() or app_settings.system_frozen
            code = (
                status.HTTP_503_SERVICE_UNAVAILABLE
                if is_frozen
                else status.HTTP_429_TOO_MANY_REQUESTS
            )
            raise HTTPException(status_code=code, detail=str(exc)) from exc

        return {
            "run_id": batch.run_id,
            "requested_count": batch.requested_count,
            "effective_count": batch.effective_count,
            "throttled_by_soft_cap": batch.throttled_by_soft_cap,
            "qa_status": batch.qa_status,
            "qa_notes": batch.qa_notes,
            "weekly_stats": batch.weekly_stats,
            "targets": [
                {
                    "id": t.id,
                    "company_tier": t.company_tier,
                    "target_company": t.target_company,
                    "role_title": t.role_title,
                    "mapped_repo": t.mapped_repo,
                    "qa_status": t.qa_status,
                    "application_status": t.application_status,
                    "pitch_brief": t.pitch_brief,
                }
                for t in batch.targets
            ],
            "summary_message": batch.summary_message,
        }

    @app.post("/xau/backtest")
    def run_xau_backtest_endpoint(
        app_settings: SettingsDep,
        repo: LedgerDep,
        seat_router: RouterDep,
        bridge: TelegramDep,
        payload: XauBacktestRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or XauBacktestRequest()
        result = run_xau_backtest_batch(
            rr_targets=req.rr_targets,
            seed=req.seed,
            spread_points=req.spread_points,
            slippage_points=req.slippage_points,
            is_essential=req.is_essential,
            dispatch_telegram=req.dispatch_telegram,
            ledger=repo,
            router=seat_router,
            settings=app_settings,
            telegram_bridge=bridge if req.dispatch_telegram else None,
        )
        if result.status == "FROZEN_HALT":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="System frozen ($4.00 hard-cap halt active).",
            )
        if result.status == "THROTTLED_NON_ESSENTIAL":
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Soft-cap throttle active ($2.50): non-essential Seat #5 batch paused.",
            )
        if result.status == "SEAT4_REJECTED":
            issues = "; ".join(result.seat4_validation.get("issues", []))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Seat #4 rejected parameters: {issues}",
            )

        return {
            "run_id": result.run_id,
            "ist_date": result.ist_date,
            "seed": result.seed,
            "spread_points": result.spread_points,
            "slippage_points": result.slippage_points,
            "status": result.status,
            "promoted": result.promoted,
            "comparison_table": result.comparison_table,
            "seat4_validation": result.seat4_validation,
            "seat6_qa": result.seat6_qa,
            "rr_results": {
                k: {
                    "seed": m.seed,
                    "rr_target": m.rr_target,
                    "nominal_rr": m.nominal_rr,
                    "net_rr_after_costs": m.net_rr_after_costs,
                    "spread_points": m.spread_points,
                    "slippage_points": m.slippage_points,
                    "total_signals": m.total_signals,
                    "spread_rejected_signals": m.spread_rejected_signals,
                    "executed_trades": m.executed_trades,
                    "wins": m.wins,
                    "losses": m.losses,
                    "win_rate": m.win_rate,
                    "gross_pnl_usd": m.gross_pnl_usd,
                    "net_pnl_usd": m.net_pnl_usd,
                    "expectancy_per_trade_usd": m.expectancy_per_trade_usd,
                    "profit_factor": m.profit_factor,
                    "max_drawdown_usd": m.max_drawdown_usd,
                    "max_drawdown_pct": m.max_drawdown_pct,
                }
                for k, m in result.rr_results.items()
            },
        }

    @app.get("/xau/backtests")
    def list_xau_backtests_endpoint(
        repo: LedgerDep,
        limit: int = 20,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        runs = repo.list_backtest_runs(limit=limit, run_id=run_id)
        return {
            "runs": [
                {
                    "id": r.id,
                    "run_id": r.run_id,
                    "ist_date": r.ist_date,
                    "seed": r.seed,
                    "rr_target": r.rr_target,
                    "max_spread_points": r.max_spread_points,
                    "slippage_points": r.slippage_points,
                    "params_payload": r.params_payload,
                    "metrics_payload": r.metrics_payload,
                    "seat4_validation": r.seat4_validation,
                    "qa_status": r.qa_status,
                    "qa_notes": r.qa_notes,
                    "promoted": r.promoted,
                    "created_at": r.created_at.isoformat(),
                }
                for r in runs
            ]
        }

    return app


app = create_app()
