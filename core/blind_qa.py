"""Phase 3B Cross-Family Blind QA (Veritas, Seat #6) & Conditional Red-Team (Seat #6B)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from psycopg.types.json import Jsonb

from core.pod_dispatcher import PodExecutionResult, validate_lineage_equality
from core.seat_memory import record_seat_memory
from core.seat_router import SeatResponse, SeatRouter

VERITAS_SEAT_ID = "6"
RED_TEAM_SEAT_ID = "6B"
QUANT_SEAT_ID = "4"

MIN_QUANT_TRADES = 100
RED_TEAM_MIN_PROFIT_FACTOR = 1.15

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

# Strict model-family isolation: strip all author identity, model lineage,
# self-praise, and reasoning-chain keys before Veritas or Red-Team sees the artifact.
_FORBIDDEN_AUTHOR_KEYS: frozenset[str] = frozenset(
    {
        "pipeline",
        "seat_id",
        "origin_seat",
        "author",
        "author_seat",
        "authored_by",
        "persona_used",
        "model_used",
        "is_standby",
        "quant_seat",
        "quant_persona",
        "quant_model",
        "quant_standby",
        "engine_seat",
        "engine_persona",
        "engine_model",
        "engine_standby",
        "summary_text",
        "reasoning",
        "reasoning_chain",
        "chain_of_thought",
        "thought_process",
        "self_praise",
        "endorsement",
        "sign_off",
        "signoff",
    }
)

VERITAS_SYSTEM_PROMPT = """You are Seat #6 (Veritas, QA, Security & Compliance Auditor) for Aurelia.
Evaluate the deliverable strictly against `effective_spec` and `acceptance_criteria`.
You have NO knowledge of who authored this work.
XAU/USD pip convention: 1 pip = $0.10 (100 pips = $10.00 move; $0.01 = 0.1 pip / 1 point).

Check ruthlessly for:
1. `< 100` executed trades (for trading/backtest deliverables)
2. Missing spread or slippage modeling
3. Lookahead bias or future-data leakage
4. Out-of-sample (OOS) degradation vs. in-sample metrics
5. Incomplete deliverable or unmet specification requirements

Respond ONLY with a single valid JSON object (no markdown, no prose):
{
  "passed": true | false,
  "defects": [
    {
      "severity": "critical" | "warning",
      "code": "short_snake_case_code",
      "detail": "Concise factual defect description"
    }
  ]
}
If `passed` is true, `defects` should be `[]` (or only non-blocking warnings).
Return at most 3 defects, each with `detail` (reason) under 120 characters."""

RED_TEAM_SYSTEM_PROMPT = """You are Seat #6B (Temp Red-Team, Adversarial Auditor) for Aurelia.
Attack this passing XAU/USD strategy for regime fragility.
XAU/USD pip convention: 1 pip = $0.10 (100 pips = $10.00 move; $0.01 = 0.1 pip / 1 point).
Focus specifically on:
- Asian session liquidity spikes and stop-run sweeps
- Spread widening during rollovers and thin liquidity windows
- News wick stops and adverse slippage shocks

Provide 2-3 concise, high-signal adversarial bullet points under 450 characters total."""

_QUANT_ACCEPTANCE_CRITERIA: tuple[str, ...] = (
    "Minimum 100 executed trades (trade_count >= 100)",
    "Explicit spread_points and slippage_points modeled",
    "No lookahead bias in entry/exit rules",
    "Consistent out-of-sample (OOS) performance without severe degradation",
    "Complete deliverable matching effective_spec",
)

_GENERAL_ACCEPTANCE_CRITERIA: tuple[str, ...] = (
    "Complete deliverable directly addressing effective_spec",
    "No placeholder/stub content or unverified claims",
    "Consistent, internally coherent structured output",
)


@dataclass(frozen=True, slots=True)
class QaVerdict:
    """Result persisted to `qa_verdicts` after Blind QA (and optional Red-Team)."""

    qa_id: str | None
    task_id: str
    execution_id: str | None
    qa_persona: str
    qa_model: str
    is_standby: bool
    passed: bool
    defects: list[dict[str, Any]]
    red_team_notes: str | None
    latency_ms: int
    cost_usd: float
    task_status: str
    override_outcome_status: str | None = None
    lineage: dict[str, Any] | None = None


def _first_col(row: Any) -> Any:
    if isinstance(row, Mapping):
        return next(iter(row.values()))
    return row[0]


def _normalize_seat_id(raw_seat: Any) -> str:
    return str(raw_seat or "").strip().lstrip("#")


def _sanitize_blind_artifact(value: Any) -> Any:
    """Recursively strip author identity, model lineage, reasoning, and self-praise."""
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in _FORBIDDEN_AUTHOR_KEYS:
                continue
            sanitized[key_str] = _sanitize_blind_artifact(v)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_blind_artifact(item) for item in value]
    return value


def _extract_quant_metrics(artifact_json: Mapping[str, Any]) -> tuple[int, float]:
    """Extract `(trade_count, profit_factor)` from a Quant artifact payload."""
    metrics_block: Mapping[str, Any] = {}
    for candidate_key in ("backtest_metrics", "metrics"):
        candidate = artifact_json.get(candidate_key)
        if isinstance(candidate, Mapping):
            metrics_block = candidate
            break

    raw_trades = metrics_block.get(
        "trade_count",
        metrics_block.get(
            "executed_trades",
            artifact_json.get("trade_count", artifact_json.get("executed_trades", 0)),
        ),
    )
    raw_pf = metrics_block.get(
        "profit_factor",
        artifact_json.get("profit_factor", 0.0),
    )

    try:
        trade_count = int(raw_trades or 0)
    except (TypeError, ValueError):
        trade_count = 0

    try:
        profit_factor = float(raw_pf or 0.0)
    except (TypeError, ValueError):
        profit_factor = 0.0

    return trade_count, profit_factor


def _parse_veritas_json(raw_text: str) -> tuple[bool, list[dict[str, Any]]]:
    cleaned = _JSON_FENCE_RE.sub("", (raw_text or "").strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"Veritas response is not valid JSON: {raw_text!r}") from None
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, Mapping):
        raise ValueError("Veritas JSON payload must be an object.")

    if "passed" not in parsed:
        raise ValueError("Veritas JSON payload missing required 'passed' boolean.")

    passed = bool(parsed["passed"])
    raw_defects = parsed.get("defects") or []
    defects: list[dict[str, Any]] = []
    if isinstance(raw_defects, list):
        for item in raw_defects:
            if isinstance(item, Mapping):
                default_sev = "warning" if passed else "critical"
                defects.append(
                    {
                        "severity": str(item.get("severity") or default_sev),
                        "code": str(item.get("code") or "qa_defect"),
                        "detail": str(item.get("detail") or item.get("message") or "").strip(),
                    }
                )
            elif str(item).strip():
                defects.append(
                    {
                        "severity": "warning" if passed else "critical",
                        "code": "qa_defect",
                        "detail": str(item).strip(),
                    }
                )

    if not passed and not defects:
        defects.append(
            {
                "severity": "critical",
                "code": "qa_rejected",
                "detail": "Veritas rejected the deliverable without detailed defect notes.",
            }
        )

    return passed, defects


def _build_blind_qa_payload(execution: PodExecutionResult, seat_id: str) -> dict[str, Any]:
    criteria = (
        list(_QUANT_ACCEPTANCE_CRITERIA)
        if seat_id == QUANT_SEAT_ID
        else list(_GENERAL_ACCEPTANCE_CRITERIA)
    )
    return {
        "effective_spec": execution.effective_spec,
        "artifact": _sanitize_blind_artifact(execution.artifact_json),
        "acceptance_criteria": criteria,
    }


def _persist_qa_verdict(
    *,
    db_pool: Any | None,
    verdict: QaVerdict,
) -> tuple[str | None, str | None]:
    qa_id = verdict.qa_id
    override_outcome_status: str | None = None
    if db_pool is None:
        return qa_id or str(uuid4()), None

    insert_sql = """
        INSERT INTO qa_verdicts (
            task_id, execution_id, qa_persona, qa_model, is_standby,
            passed, defects, red_team_notes, latency_ms, cost_usd
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING qa_id
    """
    update_task_sql = """
        UPDATE luna_tasks
        SET status = %s, updated_at = NOW()
        WHERE task_id = %s
    """
    update_override_sql = """
        UPDATE founder_overrides
        SET outcome_status = %s
        WHERE task_id = %s
        RETURNING override_id
    """

    with db_pool.connection() as conn:
        tx_ctx = conn.transaction() if hasattr(conn, "transaction") else None
        if tx_ctx is not None:
            tx_ctx.__enter__()
        try:
            row = conn.execute(
                insert_sql,
                (
                    verdict.task_id or None,
                    verdict.execution_id or None,
                    verdict.qa_persona,
                    verdict.qa_model,
                    bool(verdict.is_standby),
                    bool(verdict.passed),
                    Jsonb(verdict.defects),
                    verdict.red_team_notes,
                    int(verdict.latency_ms),
                    float(verdict.cost_usd),
                ),
            ).fetchone()
            if row is not None:
                qa_id = str(_first_col(row))

            if verdict.task_id:
                conn.execute(update_task_sql, (verdict.task_status, verdict.task_id))
                desired_outcome = "validated" if verdict.passed else "regressed"
                override_row = conn.execute(
                    update_override_sql,
                    (desired_outcome, verdict.task_id),
                ).fetchone()
                if override_row is not None:
                    override_outcome_status = desired_outcome

            if tx_ctx is not None:
                tx_ctx.__exit__(None, None, None)
        except BaseException as exc:
            if tx_ctx is not None:
                tx_ctx.__exit__(type(exc), exc, exc.__traceback__)
            raise

    return qa_id, override_outcome_status


async def run_blind_qa(
    execution: PodExecutionResult,
    db_pool: Any | None,
    router: SeatRouter,
) -> QaVerdict:
    """Run Seat #6 (Veritas) blind QA and conditional Seat #6B Red-Team on a pod execution."""
    seat_id = _normalize_seat_id(execution.seat_id)
    blind_payload = _build_blind_qa_payload(execution, seat_id)

    veritas_messages = [
        {"role": "system", "content": VERITAS_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(blind_payload, default=str)},
    ]
    veritas_resp: SeatResponse = await router.invoke_seat(
        VERITAS_SEAT_ID,
        veritas_messages,
        max_tokens=4096,
    )

    try:
        passed, defects = _parse_veritas_json(veritas_resp.text)
    except (ValueError, json.JSONDecodeError) as exc:
        passed = False
        defects = [
            {
                "severity": "critical",
                "code": "invalid_qa_response",
                "detail": str(exc),
            }
        ]

    trade_count, profit_factor = _extract_quant_metrics(execution.artifact_json)
    if seat_id == QUANT_SEAT_ID and trade_count < MIN_QUANT_TRADES:
        passed = False
        if not any(d.get("code") == "insufficient_trades" for d in defects):
            defects.append(
                {
                    "severity": "critical",
                    "code": "insufficient_trades",
                    "detail": (
                        f"Executed trade_count={trade_count} is below the "
                        f"minimum required {MIN_QUANT_TRADES} trades."
                    ),
                }
            )

    if seat_id == QUANT_SEAT_ID:
        lineage_ok, lineage_err = validate_lineage_equality(execution.artifact_json)
        if not lineage_ok:
            passed = False
            if not any(d.get("code") == "lineage_mismatch" for d in defects):
                defects.append(
                    {
                        "severity": "critical",
                        "code": "lineage_mismatch",
                        "detail": str(lineage_err or "Lineage equality check failed.")[:120],
                    }
                )

    raw_lineage = (
        execution.artifact_json.get("lineage")
        if isinstance(execution.artifact_json, Mapping)
        else None
    )
    lineage_copy = dict(raw_lineage) if isinstance(raw_lineage, Mapping) else None

    total_latency_ms = int(veritas_resp.latency_ms)
    total_cost_usd = float(veritas_resp.cost_usd)
    red_team_notes: str | None = None

    if (
        seat_id == QUANT_SEAT_ID
        and passed
        and trade_count >= MIN_QUANT_TRADES
        and profit_factor > RED_TEAM_MIN_PROFIT_FACTOR
    ):
        red_team_messages = [
            {"role": "system", "content": RED_TEAM_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(blind_payload, default=str)},
        ]
        red_team_resp: SeatResponse = await router.invoke_seat(
            RED_TEAM_SEAT_ID,
            red_team_messages,
            max_tokens=4096,
        )
        red_team_notes = (red_team_resp.text or "").strip() or None
        total_latency_ms += int(red_team_resp.latency_ms)
        total_cost_usd += float(red_team_resp.cost_usd)

    task_status = "done" if passed else "blocked"
    draft = QaVerdict(
        qa_id=None,
        task_id=execution.task_id,
        execution_id=execution.execution_id,
        qa_persona=veritas_resp.persona_name,
        qa_model=veritas_resp.model_id,
        is_standby=bool(veritas_resp.is_standby),
        passed=passed,
        defects=defects,
        red_team_notes=red_team_notes,
        latency_ms=total_latency_ms,
        cost_usd=round(total_cost_usd, 6),
        task_status=task_status,
        lineage=lineage_copy,
    )

    qa_id, override_outcome_status = _persist_qa_verdict(db_pool=db_pool, verdict=draft)
    if not draft.passed and db_pool is not None:
        defect_summary = "; ".join(
            str(d.get("detail") or d.get("code") or "").strip()
            for d in (draft.defects or [])[:2]
            if str(d.get("detail") or d.get("code") or "").strip()
        )
        if defect_summary:
            record_seat_memory(
                db_pool,
                seat_id=draft.seat_id if hasattr(draft, "seat_id") else execution.seat_id,
                category="mistake",
                lesson=f"Blind QA rejection: {defect_summary}",
                source_ref=f"qa:{qa_id or draft.task_id}",
            )
    return QaVerdict(
        qa_id=qa_id,
        task_id=draft.task_id,
        execution_id=draft.execution_id,
        qa_persona=draft.qa_persona,
        qa_model=draft.qa_model,
        is_standby=draft.is_standby,
        passed=draft.passed,
        defects=draft.defects,
        red_team_notes=draft.red_team_notes,
        latency_ms=draft.latency_ms,
        cost_usd=draft.cost_usd,
        task_status=draft.task_status,
        override_outcome_status=override_outcome_status,
        lineage=draft.lineage,
    )
