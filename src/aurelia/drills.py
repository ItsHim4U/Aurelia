"""Seat #2 Active-Recall DS/AI Study Drill Loop & Seat #6 Blind Drill Grader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage

from aurelia.blind_qa import NEUTRAL_QA_PROMPT, build_blind_audit_packet
from aurelia.config import Settings, get_settings
from aurelia.ledger import DSDrillSessionRecord, LedgerRepository
from aurelia.models import SeatModelRouter, SpendGateBlockedError
from aurelia.nodes import coerce_run_id, extract_json_dict, response_text

if TYPE_CHECKING:
    from aurelia.telegram_bridge import TelegramBridge

DRILL_TRACKS: dict[str, dict[str, Any]] = {
    "causal_inference_uplift": {
        "title": "Causal Inference & Uplift Modeling",
        "focus": "propensity scores, T-Learner / X-Learner, Qini / AUUC, unconfoundedness",
        "target_roles": "Fractal Analytics, Tiger Analytics, Senior Decision Scientist",
    },
    "ab_testing_experimentation": {
        "title": "A/B Testing & Statistical Experimentation",
        "focus": "SRM, CUPED variance reduction, sequential testing, network interference",
        "target_roles": "Product Data Scientist, Analytics Consulting Lead",
    },
    "time_series_forecasting": {
        "title": "Time-Series Forecasting & Leakage Prevention",
        "focus": (
            "ARIMA/SARIMA stationarity, rolling-window CV, exogenous regressors, "
            "leakage prevention"
        ),
        "target_roles": "Energy/Demand Forecasting DS, Senior Applied Scientist",
    },
    "mlops_and_agentic_systems": {
        "title": "MLOps & Governed Agentic Systems",
        "focus": (
            "data/concept drift detection, FastAPI/Docker CI/CD, "
            "LangGraph state persistence & governance"
        ),
        "target_roles": "Senior MLOps Engineer, AI Systems Architect",
    },
}

VALID_DRILL_TOPICS: tuple[str, ...] = tuple(DRILL_TRACKS.keys())


@dataclass(frozen=True, slots=True)
class DrillGenerationResult:
    """Result returned after Seat #2 generates and persists an active-recall drill."""

    drill: DSDrillSessionRecord
    run_id: str
    model_name: str
    used_fallback: bool
    prompt_message: str


@dataclass(frozen=True, slots=True)
class DrillGradingResult:
    """Result returned after Seat #6 blindly grades a Founder's drill submission."""

    drill: DSDrillSessionRecord
    score: float
    strengths: list[str]
    blind_spots: list[str]
    optimal_interview_framing: str
    accuracy_stats: dict[str, Any]
    model_name: str
    used_fallback: bool
    feedback_message: str


def _ist_date_str(settings: Settings) -> str:
    return datetime.now(ZoneInfo(settings.ist_timezone)).date().isoformat()


def _enforce_hard_freeze_zero_spend(
    ledger: LedgerRepository,
    settings: Settings,
    seat_key: str,
) -> None:
    daily_spend = ledger.get_daily_spend_ist()
    is_frozen = bool(
        ledger.is_system_frozen()
        or settings.system_frozen
        or daily_spend >= settings.daily_hard_cap_usd
    )
    if is_frozen:
        raise SpendGateBlockedError(
            seat_key=seat_key,
            decision="BLOCK",
            daily_spend_usd=daily_spend,
        )


def _resolve_topic(topic: str | None, settings: Settings) -> str:
    if topic is not None and topic.strip():
        normalized = topic.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in DRILL_TRACKS:
            return normalized
        valid = ", ".join(VALID_DRILL_TOPICS)
        raise ValueError(f"Unknown drill topic {topic!r}. Valid topics: {valid}")
    day_ordinal = datetime.now(ZoneInfo(settings.ist_timezone)).date().toordinal()
    return VALID_DRILL_TOPICS[day_ordinal % len(VALID_DRILL_TOPICS)]


def format_drill_prompt_message(drill: DSDrillSessionRecord) -> str:
    """Format the Founder-facing drill prompt without exposing rubric or reference answer."""
    payload = drill.question_payload
    question_prompt = str(payload.get("question_prompt") or "").strip()
    constraints = payload.get("constraints") or []
    track_title = DRILL_TRACKS.get(drill.topic, {}).get("title", drill.topic)

    lines = [
        f"DS/AI Active-Recall Drill #{drill.id} [{track_title}]",
        f"Topic: {drill.topic} | Difficulty: {drill.difficulty} | IST Date: {drill.ist_date}",
        "",
        question_prompt,
    ]
    if isinstance(constraints, list) and constraints:
        lines.append("")
        lines.append("Constraints & Edge Cases to Address:")
        for item in constraints:
            lines.append(f"- {item}")

    lines.extend(
        [
            "",
            (
                f"Reply `/answer {drill.id} <your_answer>` or `/answer <your_answer>` "
                "for the latest open drill."
            ),
        ]
    )
    return "\n".join(lines)


def format_drill_grade_message(
    *,
    drill: DSDrillSessionRecord,
    score: float,
    strengths: list[str],
    blind_spots: list[str],
    optimal_framing: str,
    accuracy_stats: dict[str, Any],
) -> str:
    """Format Seat #6 blind grading feedback and rolling 7-day accuracy for Telegram/CLI."""
    kpi_target = float(accuracy_stats.get("charter_kpi_target_pct", 80.0))
    rolling_acc = float(accuracy_stats.get("accuracy_pct", 0.0))
    graded_count = int(accuracy_stats.get("graded_count", 0))
    kpi_status = "MEETS KPI" if accuracy_stats.get("meets_kpi") else "BELOW KPI"

    lines = [
        f"Seat #6 Blind Drill Grade — Drill #{drill.id} ({drill.topic})",
        f"Score: {score:.1f}/100",
        f"Rolling 7-Day Recall Accuracy: {rolling_acc:.2f}% across {graded_count} drill(s) "
        f"(Charter KPI >= {kpi_target:.0f}%: {kpi_status})",
    ]
    if strengths:
        lines.append("")
        lines.append("Strengths:")
        lines.extend(f"- {item}" for item in strengths)
    if blind_spots:
        lines.append("")
        lines.append("Blind Spots:")
        lines.extend(f"- {item}" for item in blind_spots)
    if optimal_framing:
        lines.append("")
        lines.append(f"Optimal Interview Framing:\n{optimal_framing}")
    return "\n".join(lines)


def _coerce_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def generate_daily_drill(
    topic: str | None = None,
    *,
    ledger: LedgerRepository,
    router: SeatModelRouter,
    telegram_bridge: TelegramBridge | None = None,
    settings: Settings | None = None,
    difficulty: str = "senior",
    run_id: str | None = None,
) -> DrillGenerationResult:
    """Invoke Seat #2 to generate and persist a scenario-based DS/AI active-recall drill."""
    active_settings = settings or get_settings()
    _enforce_hard_freeze_zero_spend(ledger, active_settings, seat_key="2")

    selected_topic = _resolve_topic(topic, active_settings)
    track = DRILL_TRACKS[selected_topic]
    active_run_id = run_id or str(uuid4())
    ist_date = _ist_date_str(active_settings)

    system_prompt = (
        "You are Seat #2 (Strategy, Learning & Career) designing a rigorous, scenario-based "
        "active-recall Data Science / AI interview drill for senior analytics consulting "
        "(Fractal Analytics, Tiger Analytics) and product DS/MLOps interviews.\n"
        "Respond strictly with a JSON object containing:\n"
        "- question_prompt: string (concrete business/technical scenario and question)\n"
        "- constraints: list[string] (3-5 technical constraints or edge cases to address)\n"
        "- hidden_rubric: list[string] (4-6 objective grading criteria)\n"
        "- reference_answer: string (concise, high-signal reference solution)"
    )
    user_prompt = (
        f"Generate a {difficulty}-level active-recall drill for track `{selected_topic}` "
        f"({track['title']}).\n"
        f"Core concepts to test: {track['focus']}.\n"
        f"Target interviews: {track['target_roles']}."
    )

    response, model_name, used_fallback = router.invoke_seat_with_attribution(
        "2",
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        run_id=coerce_run_id(active_run_id),
    )
    parsed = extract_json_dict(response)
    raw_text = response_text(response)

    if parsed is not None:
        question_prompt = str(parsed.get("question_prompt") or raw_text).strip()
        constraints = _coerce_str_list(parsed.get("constraints"))
        hidden_rubric = _coerce_str_list(parsed.get("hidden_rubric"))
        reference_answer = str(parsed.get("reference_answer") or "").strip()
    else:
        question_prompt = raw_text
        constraints = [f"Address core concepts: {track['focus']}."]
        hidden_rubric = ["Correct methodology", "Assumptions & edge cases", "Production trade-offs"]
        reference_answer = ""

    question_payload = {
        "track_title": track["title"],
        "question_prompt": question_prompt,
        "constraints": constraints,
        "hidden_rubric": hidden_rubric,
        "reference_answer": reference_answer,
    }

    stored = ledger.create_drill_session(
        DSDrillSessionRecord(
            run_id=active_run_id,
            ist_date=ist_date,
            topic=selected_topic,
            difficulty=difficulty,
            question_payload=question_payload,
            status="AWAITING_ANSWER",
            created_at=datetime.now(UTC),
        )
    )
    prompt_message = format_drill_prompt_message(stored)
    if telegram_bridge is not None:
        telegram_bridge.send_message(prompt_message)

    return DrillGenerationResult(
        drill=stored,
        run_id=active_run_id,
        model_name=model_name,
        used_fallback=used_fallback,
        prompt_message=prompt_message,
    )


def grade_drill_submission(
    drill_id: int | None,
    founder_answer: str,
    *,
    ledger: LedgerRepository,
    router: SeatModelRouter,
    telegram_bridge: TelegramBridge | None = None,
    settings: Settings | None = None,
    run_id: str | None = None,
) -> DrillGradingResult:
    """Invoke Seat #6 (Blind QA) to grade the Founder's drill answer objectively."""
    active_settings = settings or get_settings()
    _enforce_hard_freeze_zero_spend(ledger, active_settings, seat_key="6")

    cleaned_answer = founder_answer.strip()
    if not cleaned_answer:
        raise ValueError("Founder answer cannot be empty.")

    drill = (
        ledger.get_drill_session(drill_id)
        if drill_id is not None
        else ledger.get_latest_open_drill()
    )
    if drill is None or drill.id is None:
        target_label = f"drill_id={drill_id}" if drill_id is not None else "latest open drill"
        raise LookupError(f"No DS drill session found for {target_label}.")
    if drill.status == "GRADED":
        raise ValueError(f"Drill #{drill.id} has already been graded.")

    payload = drill.question_payload if isinstance(drill.question_payload, Mapping) else {}
    constraints = _coerce_str_list(payload.get("constraints"))
    hidden_rubric = _coerce_str_list(payload.get("hidden_rubric"))
    reference_answer = str(payload.get("reference_answer") or "").strip()

    _, neutral_prompt = build_blind_audit_packet(
        proposal={
            "task_title": f"DS/AI Active-Recall Evaluation ({drill.topic}, {drill.difficulty})",
            "question_prompt": str(payload.get("question_prompt") or ""),
            "reference_answer": reference_answer,
            "candidate_response": cleaned_answer,
        },
        explicit_assumptions=constraints,
        constraints_to_check=hidden_rubric
        or ["Grade technical accuracy, statistical rigor, and production clarity (0-100)."],
    )

    grading_run_id = run_id or f"{drill.run_id}-grade"
    system_prompt = (
        f"{NEUTRAL_QA_PROMPT}\n"
        "You are grading a candidate's active-recall Data Science / AI interview response "
        "against the provided rubric and reference solution.\n"
        "Respond strictly with a JSON object containing:\n"
        "- score: number from 0 to 100\n"
        "- strengths: list[string]\n"
        "- blind_spots: list[string]\n"
        "- optimal_interview_framing: string"
    )
    response, model_name, used_fallback = router.invoke_seat_with_attribution(
        "6",
        [SystemMessage(content=system_prompt), HumanMessage(content=neutral_prompt)],
        run_id=coerce_run_id(grading_run_id),
    )

    parsed = extract_json_dict(response)
    raw_text = response_text(response)

    if parsed is not None:
        raw_score = parsed.get("score")
        try:
            score = max(0.0, min(100.0, float(raw_score))) if raw_score is not None else 75.0
        except (TypeError, ValueError):
            score = 75.0
        strengths = _coerce_str_list(parsed.get("strengths"))
        blind_spots = _coerce_str_list(parsed.get("blind_spots"))
        optimal_framing = str(
            parsed.get("optimal_interview_framing") or parsed.get("optimal_framing") or ""
        ).strip()
    else:
        score = 75.0
        strengths = []
        blind_spots = ["Structured JSON grading unavailable; review narrative feedback."]
        optimal_framing = raw_text

    seat6_feedback = {
        "score": round(score, 2),
        "strengths": strengths,
        "blind_spots": blind_spots,
        "optimal_interview_framing": optimal_framing,
    }
    updated_drill = ledger.update_drill_grade(
        drill.id,
        founder_response=cleaned_answer,
        seat6_score=score,
        seat6_feedback=seat6_feedback,
        status="GRADED",
        graded_at=datetime.now(UTC),
    )
    if updated_drill is None:
        raise RuntimeError(f"Failed to persist grade for drill_id={drill.id}.")

    accuracy_stats = ledger.get_drill_accuracy_stats(days=7)
    feedback_message = format_drill_grade_message(
        drill=updated_drill,
        score=score,
        strengths=strengths,
        blind_spots=blind_spots,
        optimal_framing=optimal_framing,
        accuracy_stats=accuracy_stats,
    )
    if telegram_bridge is not None:
        telegram_bridge.send_message(feedback_message)

    return DrillGradingResult(
        drill=updated_drill,
        score=round(score, 2),
        strengths=strengths,
        blind_spots=blind_spots,
        optimal_interview_framing=optimal_framing,
        accuracy_stats=accuracy_stats,
        model_name=model_name,
        used_fallback=used_fallback,
        feedback_message=feedback_message,
    )
