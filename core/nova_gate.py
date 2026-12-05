"""Nova (Seat #1) ruthless 1-round architectural & statistical gate with Atlas standby."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from psycopg.types.json import Jsonb

from aurelia.config import GOVERNANCE_QUORUM
from core.seat_memory import record_seat_memory, resolve_seat_department
from core.seat_router import SeatResponse, SeatRouter

logger = logging.getLogger(__name__)

VerdictKind = Literal["greenlit", "counter", "veto", "clarify"]

HARDWARE_CEILING_LABEL = "2 vCPU / 2 GiB RAM"
MAX_HEAVY_WORKERS = 1
NOVA_SEAT_ID = "1"
NOVA_DEFAULT_DAILY_CAP_USD = 0.50

_VALID_VERDICTS: frozenset[str] = frozenset({"greenlit", "counter", "veto", "clarify"})
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

NOVA_SYSTEM_PROMPT = """You are Seat #1 (Nova, Principal Engineer) for Aurelia.
This is a STRICT 1-ROUND structured gate (Luna -> Nova -> Luna).
Never ask for multi-turn back-and-forth loops.

Hardware Ceiling: AWS EC2 t3.small (2 vCPU / 2 GiB RAM, max 1 heavy worker process).
XAU/USD pip convention: 1 pip = $0.10 (100 pips = $10.00 move; $0.01 = 0.1 pip / 1 point).

Enforce these THREE RUTHLESS WALLS:
1. Compute & Token Burn:
   - Veto or counter parallel heavy processes, multi-model training/inference,
     or >1 concurrent heavy worker on 2 GiB RAM.
   - Veto or counter requests that exceed remaining daily pod budget ($0.50/day cap for Seat #1).
2. Statistical & Variance Traps:
   - Veto under-sampled XAU/USD tests (e.g., < 100 trades or high-R:R small-sample claims),
     lookahead bias, or curve-fit parameters.
3. Scope Creep:
   - Return `counter` with a lean, single-step MVP when scope is bloated or over-engineered.
4. Attached #6C Candidate Evidence Bundle:
   - When `candidate_evidence_bundle` is present in the brief, it is the COMPLETE read-only
     Postgres snapshot (backtests, blind_qa/audit_hash, Red-Team critiques, shadow trade stats,
     open positions, and is_archetype_implemented status). Issue a definitive verdict
     (APPROVE/RETIRE/PAUSE mapped via greenlit/veto) instead of `counter` for missing artifacts.

Keep `blunt_reason` and `counter_proposal` crisp (1-2 sentences each, under 180 characters)
and limit `action_plan` to max 3 short bullets so output stays compact and fast.

Respond ONLY with a single valid JSON object matching this exact schema (no prose, no markdown):
{
  "verdict": "greenlit" | "counter" | "veto" | "clarify",
  "risk_flags": ["short_snake_case_or_concise_flag"],
  "blunt_reason": "Concise, ruthless principal-engineer justification (1-2 sentences, <180 chars).",
  "counter_proposal": "Lean MVP/fix if counter/veto (1-2 sentences, <180 chars), else null.",
  "action_plan": ["Max 3 short bullets"]
}"""


@dataclass(frozen=True, slots=True)
class QuorumDecision:
    """Result of evaluating the 3/4 governance quorum for exp/* -> main merges."""

    approved: bool
    total_weight: int
    required_weight: int
    votes: dict[str, bool]
    vetoed_by_demon: bool
    demon_override: bool
    source_branch: str
    target_branch: str
    reason: str


def evaluate_merge_quorum(
    *,
    demon_approved: bool = False,
    nova_approved: bool = False,
    sylvie_approved: bool = False,
    demon_veto: bool = False,
    demon_override: bool = False,
    source_branch: str = "exp/sandbox",
    target_branch: str = "main",
) -> QuorumDecision:
    """Enforce 3/4 governance quorum (Demon=2, Nova=1, Sylvie=1, required=3) for exp/* -> main.

    Demon (#0) retains explicit veto and approval override authority.
    """
    required = int(GOVERNANCE_QUORUM["required"])
    votes = {
        "demon": bool(demon_approved or demon_override),
        "nova": bool(nova_approved),
        "sylvie": bool(sylvie_approved),
    }
    total_weight = (
        (int(GOVERNANCE_QUORUM["demon"]) if votes["demon"] else 0)
        + (int(GOVERNANCE_QUORUM["nova"]) if votes["nova"] else 0)
        + (int(GOVERNANCE_QUORUM["sylvie"]) if votes["sylvie"] else 0)
    )

    if demon_veto:
        return QuorumDecision(
            approved=False,
            total_weight=total_weight,
            required_weight=required,
            votes=votes,
            vetoed_by_demon=True,
            demon_override=False,
            source_branch=source_branch,
            target_branch=target_branch,
            reason="Merge blocked: explicit veto by Demon (#0 Sovereign Lead).",
        )

    if demon_override:
        return QuorumDecision(
            approved=True,
            total_weight=total_weight,
            required_weight=required,
            votes=votes,
            vetoed_by_demon=False,
            demon_override=True,
            source_branch=source_branch,
            target_branch=target_branch,
            reason="Merge approved: Demon (#0 Sovereign Lead) explicit override.",
        )

    approved = total_weight >= required
    if approved:
        reason = (
            f"Quorum satisfied ({total_weight}/4 >= {required}/4 required) "
            f"for {source_branch} -> {target_branch}."
        )
    else:
        reason = (
            f"Quorum rejected ({total_weight}/4 < {required}/4 required) "
            f"for {source_branch} -> {target_branch}."
        )

    return QuorumDecision(
        approved=approved,
        total_weight=total_weight,
        required_weight=required,
        votes=votes,
        vetoed_by_demon=False,
        demon_override=False,
        source_branch=source_branch,
        target_branch=target_branch,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class NovaVerdict:
    """Structured 1-round verdict returned by Nova (or standby Atlas)."""

    audit_id: str | None
    task_id: str
    persona_used: str
    model_used: str
    is_standby: bool
    badge: str
    verdict: VerdictKind
    risk_flags: list[str]
    blunt_reason: str
    counter_proposal: str | None
    action_plan: list[str]
    latency_ms: int
    cost_usd: float
    task_status: str


def _first_col(row: Any) -> Any:
    if isinstance(row, Mapping):
        return next(iter(row.values()))
    return row[0]


def build_nova_brief(task_row: dict[str, Any], db_pool: Any | None) -> dict[str, Any]:
    """Package task, hardware ceiling, active task count, and remaining pod budget for Nova."""
    task_id = str(task_row.get("task_id") or "")
    user_prompt = str(task_row.get("user_prompt") or "")
    target_seat = str(task_row.get("target_seat") or "")

    active_running_tasks = 0
    daily_cap_usd = NOVA_DEFAULT_DAILY_CAP_USD
    today_spend_usd = 0.0
    aegis_strict_mode = False

    if db_pool is not None:
        with db_pool.connection() as conn:
            running_row = conn.execute(
                "SELECT COUNT(*) FROM luna_tasks WHERE status = 'running'"
            ).fetchone()
            if running_row is not None:
                active_running_tasks = int(_first_col(running_row) or 0)

            cap_row = conn.execute(
                "SELECT daily_cap_usd FROM seats_registry WHERE seat_id = %s",
                (NOVA_SEAT_ID,),
            ).fetchone()
            if cap_row is not None:
                daily_cap_usd = float(_first_col(cap_row) or NOVA_DEFAULT_DAILY_CAP_USD)

            spend_row = conn.execute(
                """
                SELECT COALESCE(SUM(cost_usd), 0)
                FROM nova_audits
                WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date
                    = (NOW() AT TIME ZONE 'Asia/Kolkata')::date
                """
            ).fetchone()
            if spend_row is not None:
                today_spend_usd = float(_first_col(spend_row) or 0.0)

            try:
                strict_row = conn.execute(
                    "SELECT strict_mode FROM seat_scorecards WHERE seat_id = '#4' LIMIT 1"
                ).fetchone()
                if strict_row is not None:
                    aegis_strict_mode = bool(_first_col(strict_row))
            except Exception:
                aegis_strict_mode = False

    remaining_pod_budget_usd = round(max(0.0, daily_cap_usd - today_spend_usd), 6)

    brief: dict[str, Any] = {
        "task_id": task_id,
        "user_prompt": user_prompt,
        "target_seat": target_seat,
        "department": resolve_seat_department(
            target_seat,
            explicit_department=task_row.get("department"),
        ),
        "hardware_ceiling": HARDWARE_CEILING_LABEL,
        "max_heavy_workers": MAX_HEAVY_WORKERS,
        "active_running_tasks": active_running_tasks,
        "daily_cap_usd": daily_cap_usd,
        "today_spend_usd": today_spend_usd,
        "remaining_pod_budget_usd": remaining_pod_budget_usd,
        "aegis_strict_mode": aegis_strict_mode,
    }

    raw_meta = task_row.get("metadata")
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    intent_lane = str(task_row.get("intent_lane") or "")
    from aurelia.shadow_tracker import (
        build_candidate_evidence_bundle,
        is_shadow_or_candidate_audit,
    )

    if meta.get("evidence_bundle") is not None or is_shadow_or_candidate_audit(
        user_prompt,
        target_seat=target_seat,
        intent_lane=intent_lane,
    ):
        bundle = meta.get("evidence_bundle") or build_candidate_evidence_bundle(
            candidate_ids=meta.get("candidate_ids"),
            db_pool=db_pool,
        )
        brief["candidate_evidence_bundle"] = bundle
        brief["evidence_snapshot_complete"] = True
        brief["verdict_guidance"] = (
            "The attached candidate_evidence_bundle is the COMPLETE read-only Postgres snapshot. "
            "Issue a definitive verdict (APPROVE / RETIRE / PAUSE mapped via greenlit/veto) "
            "instead of COUNTER claiming missing artifacts."
        )

    return brief


def _parse_nova_json(raw_text: str) -> dict[str, Any]:
    cleaned = _JSON_FENCE_RE.sub("", (raw_text or "").strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"Nova response is not valid JSON: {raw_text!r}") from None
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, Mapping):
        raise ValueError("Nova JSON payload must be an object.")

    verdict = str(parsed.get("verdict") or "").strip().lower()
    if verdict not in _VALID_VERDICTS:
        raise ValueError(f"Invalid Nova verdict {verdict!r}; expected one of {_VALID_VERDICTS}.")

    raw_flags = parsed.get("risk_flags") or []
    risk_flags = (
        [str(f).strip() for f in raw_flags if str(f).strip()]
        if isinstance(raw_flags, list)
        else []
    )

    raw_plan = parsed.get("action_plan") or []
    action_plan = (
        [str(s).strip() for s in raw_plan if str(s).strip()]
        if isinstance(raw_plan, list)
        else []
    )

    blunt_reason = str(parsed.get("blunt_reason") or "").strip()
    raw_counter = parsed.get("counter_proposal")
    counter_proposal = (
        str(raw_counter).strip()
        if raw_counter is not None and str(raw_counter).strip()
        else None
    )

    return {
        "verdict": verdict,
        "risk_flags": risk_flags,
        "blunt_reason": blunt_reason,
        "counter_proposal": counter_proposal,
        "action_plan": action_plan,
    }


def _resolve_task_status(verdict: VerdictKind) -> str:
    if verdict in {"greenlit", "clarify"}:
        return "awaiting_approval"
    return "vetoed"


def _persist_nova_outcome(
    *,
    verdict_obj: NovaVerdict,
    db_pool: Any | None,
    ledger: Any | None,
) -> str | None:
    audit_id = verdict_obj.audit_id
    if db_pool is not None:
        insert_sql = """
            INSERT INTO nova_audits (
                task_id, persona_used, model_used, is_standby,
                verdict, risk_flags, blunt_reason, counter_proposal,
                action_plan, latency_ms, cost_usd
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING audit_id
        """
        update_sql = """
            UPDATE luna_tasks
            SET status = %s, updated_at = NOW()
            WHERE task_id = %s
        """
        with db_pool.connection() as conn:
            row = conn.execute(
                insert_sql,
                (
                    verdict_obj.task_id or None,
                    verdict_obj.persona_used,
                    verdict_obj.model_used,
                    bool(verdict_obj.is_standby),
                    verdict_obj.verdict,
                    Jsonb(verdict_obj.risk_flags),
                    verdict_obj.blunt_reason,
                    verdict_obj.counter_proposal,
                    Jsonb(verdict_obj.action_plan),
                    int(verdict_obj.latency_ms),
                    float(verdict_obj.cost_usd),
                ),
            ).fetchone()
            if row is not None:
                audit_id = str(_first_col(row))
            if verdict_obj.task_id:
                conn.execute(update_sql, (verdict_obj.task_status, verdict_obj.task_id))
        return audit_id

    if ledger is not None:
        audit_id = audit_id or str(uuid4())
        if hasattr(ledger, "nova_audits") and isinstance(ledger.nova_audits, list):
            ledger.nova_audits.append(
                {
                    "audit_id": audit_id,
                    "task_id": verdict_obj.task_id,
                    "persona_used": verdict_obj.persona_used,
                    "model_used": verdict_obj.model_used,
                    "is_standby": verdict_obj.is_standby,
                    "verdict": verdict_obj.verdict,
                    "risk_flags": list(verdict_obj.risk_flags),
                    "blunt_reason": verdict_obj.blunt_reason,
                    "counter_proposal": verdict_obj.counter_proposal,
                    "action_plan": list(verdict_obj.action_plan),
                    "latency_ms": verdict_obj.latency_ms,
                    "cost_usd": verdict_obj.cost_usd,
                }
            )
        if hasattr(ledger, "luna_tasks") and isinstance(ledger.luna_tasks, list):
            for task in ledger.luna_tasks:
                if str(task.get("task_id") or "") == verdict_obj.task_id:
                    task["status"] = verdict_obj.task_status
                    break

    return audit_id


async def evaluate_with_nova(
    brief: dict[str, Any],
    force_standby: bool = False,
    *,
    seat_router: SeatRouter | None = None,
    db_pool: Any | None = None,
    ledger: Any | None = None,
) -> NovaVerdict:
    """Evaluate a Luna task brief with Seat #1 (Nova) in 1 round, failing over to Atlas."""
    active_router = seat_router
    owns_router = False
    if active_router is None:
        active_router = SeatRouter(db_pool=db_pool)
        owns_router = True

    try:
        messages = [
            {"role": "system", "content": NOVA_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(brief, default=str)},
        ]
        seat_resp: SeatResponse = await active_router.invoke_seat(
            NOVA_SEAT_ID,
            messages,
            force_standby=force_standby,
            max_tokens=4096,
        )
    finally:
        if owns_router and active_router is not None:
            await active_router.aclose()

    try:
        parsed = _parse_nova_json(seat_resp.text)
    except ValueError as exc:
        logger.warning("Failed to parse Nova JSON response (%s); defaulting to clarify.", exc)
        parsed = {
            "verdict": "clarify",
            "risk_flags": ["malformed_nova_output"],
            "blunt_reason": f"Nova output could not be parsed as strict JSON: {exc}",
            "counter_proposal": None,
            "action_plan": ["Re-submit task with clearer constraints."],
        }

    verdict_str: VerdictKind = parsed["verdict"]
    task_status = _resolve_task_status(verdict_str)
    task_id = str(brief.get("task_id") or "")

    verdict_obj = NovaVerdict(
        audit_id=None,
        task_id=task_id,
        persona_used=seat_resp.persona_name,
        model_used=seat_resp.model_id,
        is_standby=seat_resp.is_standby,
        badge=seat_resp.badge,
        verdict=verdict_str,
        risk_flags=parsed["risk_flags"],
        blunt_reason=parsed["blunt_reason"],
        counter_proposal=parsed["counter_proposal"],
        action_plan=parsed["action_plan"],
        latency_ms=seat_resp.latency_ms,
        cost_usd=seat_resp.cost_usd,
        task_status=task_status,
    )

    persisted_audit_id = _persist_nova_outcome(
        verdict_obj=verdict_obj,
        db_pool=db_pool,
        ledger=ledger,
    )
    if persisted_audit_id != verdict_obj.audit_id:
        verdict_obj = NovaVerdict(
            audit_id=persisted_audit_id,
            task_id=verdict_obj.task_id,
            persona_used=verdict_obj.persona_used,
            model_used=verdict_obj.model_used,
            is_standby=verdict_obj.is_standby,
            badge=verdict_obj.badge,
            verdict=verdict_obj.verdict,
            risk_flags=verdict_obj.risk_flags,
            blunt_reason=verdict_obj.blunt_reason,
            counter_proposal=verdict_obj.counter_proposal,
            action_plan=verdict_obj.action_plan,
            latency_ms=verdict_obj.latency_ms,
            cost_usd=verdict_obj.cost_usd,
            task_status=verdict_obj.task_status,
        )

    if verdict_obj.verdict in {"veto", "counter"} and verdict_obj.blunt_reason:
        record_seat_memory(
            db_pool,
            seat_id=str(brief.get("target_seat") or NOVA_SEAT_ID),
            department=brief.get("department"),
            category="mistake" if verdict_obj.verdict == "veto" else "ruling",
            lesson=verdict_obj.blunt_reason,
            source_ref=f"nova:{verdict_obj.audit_id or verdict_obj.task_id}",
        )

    return verdict_obj


def _mark_task_blocked(
    *,
    task_id: str,
    db_pool: Any | None,
    ledger: Any | None,
) -> None:
    """Best-effort update marking a failed queued task as `blocked`."""
    if not task_id:
        return
    if db_pool is not None:
        try:
            with db_pool.connection() as conn:
                conn.execute(
                    "UPDATE luna_tasks SET status = %s, updated_at = NOW() WHERE task_id = %s",
                    ("blocked", task_id),
                )
        except Exception:
            logger.exception("Failed to mark task %s as blocked in PostgreSQL.", task_id)
        return
    if ledger is not None and hasattr(ledger, "luna_tasks") and isinstance(ledger.luna_tasks, list):
        for task in ledger.luna_tasks:
            if str(task.get("task_id") or "") == task_id:
                task["status"] = "blocked"
                break


def _claim_task_for_audit(
    *,
    task_id: str,
    db_pool: Any | None,
    ledger: Any | None,
) -> bool:
    """Atomically claim a `queued` task into `auditing` so it is audited at most once."""
    if not task_id:
        return True
    if db_pool is not None:
        with db_pool.connection() as conn:
            row = conn.execute(
                """
                UPDATE luna_tasks
                SET status = 'auditing', updated_at = NOW()
                WHERE task_id = %s AND status = 'queued'
                RETURNING task_id
                """,
                (task_id,),
            ).fetchone()
        return row is not None
    if ledger is not None and hasattr(ledger, "luna_tasks") and isinstance(ledger.luna_tasks, list):
        for task in ledger.luna_tasks:
            if str(task.get("task_id") or "") == task_id:
                if str(task.get("status") or "").lower() != "queued":
                    return False
                task["status"] = "auditing"
                return True
        return False
    return True


async def process_queued_luna_tasks(
    *,
    db_pool: Any | None = None,
    ledger: Any | None = None,
    seat_router: SeatRouter | None = None,
    limit: int = 10,
) -> list[NovaVerdict]:
    """Sweep `queued` tasks in `luna_tasks` and evaluate each once with Nova."""
    queued_rows: list[dict[str, Any]] = []
    if db_pool is not None:
        with db_pool.connection() as conn:
            tx_ctx = conn.transaction() if hasattr(conn, "transaction") else None
            if tx_ctx is not None:
                tx_ctx.__enter__()
            try:
                rows = conn.execute(
                    """
                    SELECT task_id, user_prompt, target_seat
                    FROM luna_tasks
                    WHERE status = 'queued'
                    ORDER BY created_at ASC
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
                for row in rows or []:
                    if isinstance(row, Mapping):
                        row_dict = {
                            "task_id": str(row.get("task_id") or ""),
                            "user_prompt": str(row.get("user_prompt") or ""),
                            "target_seat": str(row.get("target_seat") or ""),
                        }
                    else:
                        row_dict = {
                            "task_id": str(row[0]),
                            "user_prompt": str(row[1]),
                            "target_seat": str(row[2]),
                        }
                    if row_dict["task_id"]:
                        conn.execute(
                            """
                            UPDATE luna_tasks
                            SET status = 'auditing', updated_at = NOW()
                            WHERE task_id = %s AND status = 'queued'
                            """,
                            (row_dict["task_id"],),
                        )
                    queued_rows.append(row_dict)
                if tx_ctx is not None:
                    tx_ctx.__exit__(None, None, None)
            except BaseException as exc:
                if tx_ctx is not None:
                    tx_ctx.__exit__(type(exc), exc, exc.__traceback__)
                raise
    elif ledger is not None and hasattr(ledger, "luna_tasks"):
        for task in ledger.luna_tasks:
            if str(task.get("status") or "").lower() == "queued":
                task["status"] = "auditing"
                queued_rows.append(dict(task))
                if len(queued_rows) >= limit:
                    break

    verdicts: list[NovaVerdict] = []
    for row in queued_rows:
        try:
            brief = build_nova_brief(row, db_pool)
            verdict = await evaluate_with_nova(
                brief,
                seat_router=seat_router,
                db_pool=db_pool,
                ledger=ledger,
            )
            verdicts.append(verdict)
        except Exception as exc:
            task_id = str(row.get("task_id") or "")
            logger.exception(
                "Nova audit failed for queued task %s (%s); marking task blocked.",
                task_id,
                exc,
            )
            _mark_task_blocked(task_id=task_id, db_pool=db_pool, ledger=ledger)
    return verdicts


def dispatch_nova_background(
    task_row: dict[str, Any],
    *,
    db_pool: Any | None = None,
    ledger: Any | None = None,
    seat_router: SeatRouter | None = None,
    on_verdict: Callable[[NovaVerdict], Any] | None = None,
) -> asyncio.Task[NovaVerdict | None] | threading.Thread:
    """Non-blocking background dispatch for a newly queued `task_intake` row."""

    async def _run() -> NovaVerdict | None:
        task_id = str(task_row.get("task_id") or "")
        if not _claim_task_for_audit(task_id=task_id, db_pool=db_pool, ledger=ledger):
            return None
        try:
            brief = build_nova_brief(task_row, db_pool)
            verdict = await evaluate_with_nova(
                brief,
                seat_router=seat_router,
                db_pool=db_pool,
                ledger=ledger,
            )
        except Exception as exc:
            logger.exception(
                "Background Nova audit failed for task %s (%s); marking task blocked.",
                task_id,
                exc,
            )
            _mark_task_blocked(task_id=task_id, db_pool=db_pool, ledger=ledger)
            return None
        if on_verdict is not None:
            try:
                outcome = on_verdict(verdict)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                logger.warning("Nova verdict delivery callback failed", exc_info=True)
        return verdict

    try:
        loop = asyncio.get_running_loop()
        return loop.create_task(_run())
    except RuntimeError:
        thread = threading.Thread(
            target=lambda: asyncio.run(_run()),
            name=f"nova-gate-{str(task_row.get('task_id') or '')[:8]}",
            daemon=True,
        )
        thread.start()
        return thread
