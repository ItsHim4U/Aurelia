"""xdityx Repository-Mapped High-Hike Job-Hunt Engine (Seat #2 + Seat #6 Blind QA)."""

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
from aurelia.ledger import JobHuntTargetRecord, LedgerRepository
from aurelia.models import SeatModelRouter, SpendGateBlockedError
from aurelia.nodes import coerce_run_id, extract_json_dict, response_text

if TYPE_CHECKING:
    from aurelia.telegram_bridge import TelegramBridge

XDITYX_REPO_PORTFOLIO: dict[str, dict[str, str]] = {
    "profit-uplift-modeling-system": {
        "slug": "xdityx/profit-uplift-modeling-system",
        "capabilities": "Causal Inference, T/X-Learners, Propensity Modeling, Qini/AUUC",
    },
    "xoserve-uk-gas-demand-forecasting": {
        "slug": "xdityx/xoserve-uk-gas-demand-forecasting",
        "capabilities": (
            "Time-Series Forecasting, ARIMA/SARIMA, Rolling-Window CV, "
            "FastAPI/Docker/Render CI/CD"
        ),
    },
    "Churn-Mlops-System": {
        "slug": "xdityx/Churn-Mlops-System",
        "capabilities": "Automated Drift Detection, Prefect Orchestration, GitHub Actions CI/CD",
    },
    "A-B-Testing-Framework": {
        "slug": "xdityx/A-B-Testing-Framework",
        "capabilities": "Statistical Experimentation, Hypothesis Testing, Power Analysis",
    },
    "Aurelia": {
        "slug": "xdityx/Aurelia",
        "capabilities": (
            "Multi-Agent Governance, LangGraph, PostgreSQL Ledger, "
            "Deterministic Risk Controls"
        ),
    },
}

VALID_XDITYX_REPOS: tuple[str, ...] = tuple(XDITYX_REPO_PORTFOLIO.keys())


@dataclass(frozen=True, slots=True)
class JobHuntBatchResult:
    """Result returned after Seat #2 drafts and Seat #6 blindly audits a job-hunt batch."""

    run_id: str
    requested_count: int
    effective_count: int
    throttled_by_soft_cap: bool
    qa_status: str
    qa_notes: str
    targets: list[JobHuntTargetRecord]
    weekly_stats: dict[str, Any]
    summary_message: str


def _coerce_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _normalize_repo_name(raw_repo: str) -> str:
    cleaned = raw_repo.strip().removeprefix("xdityx/")
    for repo in VALID_XDITYX_REPOS:
        if cleaned.lower() == repo.lower():
            return repo
    return VALID_XDITYX_REPOS[0]


def format_job_hunt_summary(
    *,
    targets: list[JobHuntTargetRecord],
    qa_status: str,
    throttled: bool,
    weekly_stats: dict[str, Any],
) -> str:
    """Format a compact Telegram/CLI summary of xdityx-mapped job-hunt targets."""
    weekly_total = int(weekly_stats.get("total_targets", len(targets)))
    kpi_target = int(weekly_stats.get("charter_kpi_target", 3))
    kpi_status = "MEETS KPI" if weekly_stats.get("meets_kpi") else "IN PROGRESS"

    lines = [
        f"xdityx High-Hike Job-Hunt Batch (QA={qa_status})",
        f"Weekly Targets: {weekly_total}/{kpi_target} ({kpi_status})",
    ]
    if throttled:
        lines.append("Notice: $2.50 soft cap active — batch throttled to 1 target.")
    lines.append("")

    for idx, target in enumerate(targets, start=1):
        lines.append(
            f"{idx}. {target.target_company} [{target.company_tier}] — {target.role_title}"
        )
        lines.append(f"   Mapped Repo: xdityx/{target.mapped_repo}")
        bullets = target.pitch_brief.get("resume_bullets") or []
        if isinstance(bullets, list) and bullets:
            lines.append(f"   Lead Bullet: {bullets[0]}")
    return "\n".join(lines)


def generate_job_hunt_batch(
    count: int = 3,
    *,
    ledger: LedgerRepository,
    router: SeatModelRouter,
    telegram_bridge: TelegramBridge | None = None,
    settings: Settings | None = None,
    run_id: str | None = None,
) -> JobHuntBatchResult:
    """Generate and blindly QA xdityx repository-mapped high-hike job-hunt packages."""
    active_settings = settings or get_settings()
    daily_spend = ledger.get_daily_spend_ist()
    is_frozen = bool(
        ledger.is_system_frozen()
        or active_settings.system_frozen
        or daily_spend >= active_settings.daily_hard_cap_usd
    )
    if is_frozen:
        raise SpendGateBlockedError(
            seat_key="2",
            decision="BLOCK",
            daily_spend_usd=daily_spend,
        )

    requested_count = max(1, int(count))
    throttled = daily_spend >= active_settings.daily_soft_cap_usd
    effective_count = 1 if throttled else requested_count

    active_run_id = run_id or str(uuid4())
    ist_date = datetime.now(ZoneInfo(active_settings.ist_timezone)).date().isoformat()
    portfolio_lines = "\n".join(
        f"- {repo}: {meta['capabilities']}"
        for repo, meta in XDITYX_REPO_PORTFOLIO.items()
    )

    seat2_system = (
        "You are Seat #2 (Strategy, Learning & Career) building high-hike Data Science / MLOps "
        "job-hunt target packages strictly grounded in Aditya's actual `xdityx` GitHub portfolio.\n"
        "Rules:\n"
        "- Never fabricate fake metrics, fake revenue lift, or unverified numbers.\n"
        "- Map each target exclusively to one of the verified `xdityx` repositories.\n"
        "Respond strictly with a JSON object containing `targets`: list of objects, each with:\n"
        "- company_tier (string)\n"
        "- target_company (string)\n"
        "- role_title (string)\n"
        "- mapped_repo (exact repo name from the list)\n"
        "- resume_bullets (list[string])\n"
        "- cover_points (list[string])\n"
        "- technical_talking_points (list[string])"
    )
    seat2_user = (
        f"Generate exactly {effective_count} high-hike job-hunt target package(s) "
        f"(targeting Tier-1 analytics consulting like Fractal Analytics / Tiger Analytics and "
        f"senior product DS / MLOps roles).\n"
        f"Verified `xdityx` portfolio:\n{portfolio_lines}"
    )

    seat2_response, _, _ = router.invoke_seat_with_attribution(
        "2",
        [SystemMessage(content=seat2_system), HumanMessage(content=seat2_user)],
        run_id=coerce_run_id(active_run_id),
    )
    parsed_batch = extract_json_dict(seat2_response)
    raw_targets = (
        parsed_batch.get("targets")
        if parsed_batch is not None and isinstance(parsed_batch.get("targets"), list)
        else []
    )
    normalized_items: list[dict[str, Any]] = []
    for idx in range(effective_count):
        item = (
            raw_targets[idx]
            if idx < len(raw_targets) and isinstance(raw_targets[idx], Mapping)
            else {}
        )
        repo_name = _normalize_repo_name(
            str(item.get("mapped_repo") or VALID_XDITYX_REPOS[idx % len(VALID_XDITYX_REPOS)])
        )
        normalized_items.append(
            {
                "company_tier": str(item.get("company_tier") or "Tier-1 Analytics / Product DS"),
                "target_company": str(item.get("target_company") or f"Target Company {idx + 1}"),
                "role_title": str(item.get("role_title") or "Senior Data Scientist"),
                "mapped_repo": repo_name,
                "resume_bullets": _coerce_str_list(item.get("resume_bullets"))
                or [f"Built and maintained {XDITYX_REPO_PORTFOLIO[repo_name]['slug']}."],
                "cover_points": _coerce_str_list(item.get("cover_points")),
                "technical_talking_points": _coerce_str_list(item.get("technical_talking_points")),
            }
        )

    _, blind_prompt = build_blind_audit_packet(
        proposal={
            "task_title": "Job-Hunt Portfolio Mapping & Anti-Fabrication Audit",
            "targets": normalized_items,
        },
        evidence_citations=[
            f"{meta['slug']}: {meta['capabilities']}"
            for meta in XDITYX_REPO_PORTFOLIO.values()
        ],
        constraints_to_check=[
            "Verify every target maps to a real verified repository in the evidence list.",
            "Verify zero fabricated metrics or ungrounded numerical performance claims.",
        ],
    )
    qa_system = (
        f"{NEUTRAL_QA_PROMPT}\n"
        "Verify zero fabricated metrics and accurate repository mapping. "
        "Respond strictly with JSON containing qa_status ('PASSED' or 'REJECTED') and qa_notes."
    )
    qa_response, _, _ = router.invoke_seat_with_attribution(
        "6",
        [SystemMessage(content=qa_system), HumanMessage(content=blind_prompt)],
        run_id=coerce_run_id(f"{active_run_id}-qa"),
    )
    qa_parsed = extract_json_dict(qa_response)
    qa_text = response_text(qa_response)
    if qa_parsed is not None:
        raw_status = (
            str(qa_parsed.get("qa_status") or qa_parsed.get("status") or "").strip().upper()
        )
        qa_status = "PASSED" if raw_status == "PASSED" else "REJECTED"
        qa_notes = str(qa_parsed.get("qa_notes") or qa_parsed.get("notes") or qa_text).strip()
    else:
        upper = qa_text.upper()
        qa_status = "PASSED" if "PASSED" in upper and "REJECTED" not in upper else "REJECTED"
        qa_notes = qa_text

    saved_targets: list[JobHuntTargetRecord] = []
    now_utc = datetime.now(UTC)
    for item in normalized_items:
        pitch_brief = {
            "repo_slug": XDITYX_REPO_PORTFOLIO[item["mapped_repo"]]["slug"],
            "resume_bullets": item["resume_bullets"],
            "cover_points": item["cover_points"],
            "technical_talking_points": item["technical_talking_points"],
            "qa_notes": qa_notes,
        }
        saved = ledger.save_job_hunt_target(
            JobHuntTargetRecord(
                run_id=active_run_id,
                ist_date=ist_date,
                company_tier=item["company_tier"],
                role_title=item["role_title"],
                target_company=item["target_company"],
                mapped_repo=item["mapped_repo"],
                pitch_brief=pitch_brief,
                qa_status=qa_status,
                application_status="SHORTLISTED",
                created_at=now_utc,
            )
        )
        saved_targets.append(saved)

    weekly_stats = ledger.get_weekly_job_hunt_stats(days=7)
    summary_message = format_job_hunt_summary(
        targets=saved_targets,
        qa_status=qa_status,
        throttled=throttled,
        weekly_stats=weekly_stats,
    )
    if telegram_bridge is not None:
        telegram_bridge.send_message(summary_message)

    return JobHuntBatchResult(
        run_id=active_run_id,
        requested_count=requested_count,
        effective_count=effective_count,
        throttled_by_soft_cap=throttled,
        qa_status=qa_status,
        qa_notes=qa_notes,
        targets=saved_targets,
        weekly_stats=weekly_stats,
        summary_message=summary_message,
    )
