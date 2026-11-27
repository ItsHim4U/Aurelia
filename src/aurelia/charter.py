"""CEO Task #001 Operational Charter schemas, validator, and Founding Core runner."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aurelia.config import Settings, get_settings
from aurelia.ledger import BoardPacketRecord, LedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.nodes import extract_json_candidates, response_text, strip_markdown_fences

if TYPE_CHECKING:
    from aurelia.graph import AureliaState

REQUIRED_CHARTER_SEATS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "pool")

_CEO_ACTOR = (
    r"(?:\bceo\b|\bseat\s*#?\s*1(?![\dA-Za-z_-])|(?<!\w)#1(?![\dA-Za-z_-]))"
    r"(?:\s*\([^()\n]{1,40}\))?"
)
_EXCLUSION_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<!\bnot\s)\b(?:excluded|exempt|barred|prohibited|omitted|excused)\s+from\b"
        r"[^.\n|]*\bscrum\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?<!\bnot\s)\b(?:excluding|without|except|minus|barring|omitting)\s+(?:the\s+)?"
        rf"{_CEO_ACTOR}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_CEO_ACTOR}\s*(?:is|are)?\s*(?:strictly\s+)?"
        r"(?:excluded|exempt|barred|prohibited|omitted|excused|absent|"
        r"not\s+(?:in|included|attending|participating|present))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:not\s+in|no|does\s+not\s+attend|doesn't\s+attend|never\s+attends?|"
        r"does\s+not\s+participate|does\s+not\s+receive|never\s+receives?|no\s+daily\s+scrum)\b"
        r"[^.\n|]*\bscrum\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bscrum\b[^.\n|]*\b(?:not\s+(?:for|to|with|sent\s+to|shared\s+with|including)|no)\s+"
        rf"{_CEO_ACTOR}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_CEO_ACTOR}\s+(?:does\s+not|doesn't|never|will\s+not|shall\s+not|cannot|must\s+not)\s+"
        r"(?:attend|join|participate\s+in|receive)\b[^.\n|]*\bscrum\b",
        re.IGNORECASE,
    ),
)
_CEO_IN_SCRUM_REGEXES = (
    re.compile(
        rf"{_CEO_ACTOR}\s+"
        r"(?:in|attends?|joins?|participates?\s+in|facilitates?|leads?|runs?|chairs?|"
        r"receives?|gets?|reviews?|reads?|monitors?|consumes?)\b[^.;\n|]*\bscrum\b"
    ),
    re.compile(
        rf"\bdaily\s+scrum\s+(?:with|including|for|attended\s+by|led\s+by)\s+[^.;\n|]*{_CEO_ACTOR}"
    ),
    re.compile(rf"\bscrum\b[^.;\n|]*\b(?:with|to|for)\s+{_CEO_ACTOR}"),
    re.compile(
        r"\b(?:send|deliver|submit|route|forward|report|share|dispatch|cc)\b"
        rf"[^.;\n|]*\bscrum\b[^.;\n|]*\b(?:to|with)\s+{_CEO_ACTOR}"
    ),
    re.compile(r"\bseats?\s*#?1\s*[-–&,]\s*#?[2-7]\b[^.;\n|]*\bscrum\b"),
    re.compile(r"\bscrum\b[^.;\n|]*\bseats?\s*#?1\s*[-–&,]\s*#?[2-7]\b"),
)
_SCRUM_SUBSPLIT_RE = re.compile(
    r",\s*(?=(?:but|however|while)\b|"
    r"and\s+(?:seat\s*#?1\b|#1\b|\bceo\b|seat\s*#?[2-7]\b)|"
    r"\d{2}:\d{2}\s*ist\b|eod\b|pre-?board\b)",
    re.IGNORECASE,
)


class SeatSOP(BaseModel):
    """Standard Operating Procedure contract for an operational seat or worker pool."""

    model_config = ConfigDict(extra="forbid")

    seat_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    daily_schedule_ist: str = Field(min_length=1)
    triggers: list[str]
    inputs: list[str]
    outputs: list[str]
    kpis: list[str]
    escalation_rule: str = Field(min_length=1)


class InstitutionalCharter(BaseModel):
    """Task #001 output schema defining Aurelia's Bi-Management day-to-day charter."""

    model_config = ConfigDict(extra="forbid")

    institution_name: Literal["Aurelia"] = "Aurelia"
    bi_management_confirmed: bool
    seat_sops: list[SeatSOP]
    first_week_milestones: list[str]


def _normalize_seat_id(raw_seat_id: str) -> str:
    return raw_seat_id.strip().lstrip("#").lower()


def _has_negated_scrum_reference(text: str) -> bool:
    return any(pattern.search(text) for pattern in _EXCLUSION_REGEXES)


def _split_scrum_clauses(text: str) -> list[str]:
    """Split SOP text on sentences, top-level semicolons, and contrasting clauses."""
    clauses: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch in ".\n" or (ch == ";" and depth == 0):
            segment = text[start:idx].strip()
            if segment:
                clauses.append(segment)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        clauses.append(tail)

    refined: list[str] = []
    for clause in clauses:
        for part in _SCRUM_SUBSPLIT_RE.split(clause):
            stripped = part.strip()
            if stripped:
                refined.append(stripped)
    return refined


def _ceo_scheduled_in_scrum(sop: SeatSOP) -> bool:
    normalized_id = _normalize_seat_id(sop.seat_id)
    is_ceo_sop = normalized_id in {"1", "ceo"} or bool(re.search(r"\bceo\b", sop.role.lower()))

    if is_ceo_sop:
        for segment in (sop.daily_schedule_ist, *sop.triggers, *sop.inputs):
            for sentence in re.split(r"[.\n]+", segment):
                lowered_sentence = sentence.lower()
                if "scrum" in lowered_sentence and not _has_negated_scrum_reference(
                    lowered_sentence
                ):
                    return True

    combined_texts = [
        sop.daily_schedule_ist,
        *sop.triggers,
        *sop.inputs,
        *sop.outputs,
        sop.escalation_rule,
    ]
    for text in combined_texts:
        for clause in _split_scrum_clauses(text):
            lowered = clause.lower()
            if "scrum" not in lowered or _has_negated_scrum_reference(lowered):
                continue
            if any(pattern.search(lowered) for pattern in _CEO_IN_SCRUM_REGEXES):
                return True

    return False


def validate_charter_rules(charter: InstitutionalCharter) -> list[str]:
    """Deterministically verify Bi-Management and seat coverage rules on an InstitutionalCharter."""
    violations: list[str] = []

    if not charter.bi_management_confirmed:
        violations.append(
            "Bi-Management governance rule violated: bi_management_confirmed must be True "
            "(CEO Seat #1 excluded from Daily Scrum)."
        )

    present_seats = {_normalize_seat_id(sop.seat_id) for sop in charter.seat_sops}
    for required_seat in REQUIRED_CHARTER_SEATS:
        if required_seat not in present_seats:
            violations.append(f"Missing required SeatSOP for seat {required_seat!r}.")

    for sop in charter.seat_sops:
        if _ceo_scheduled_in_scrum(sop):
            violations.append(
                "Bi-Management violation: CEO (Seat #1) cannot be scheduled in Daily Scrum "
                f"(found in SeatSOP {sop.seat_id!r})."
            )
            break

    return violations


def build_task_001_request() -> dict[str, Any]:
    """Construct the Founding Core start payload for CEO Task #001."""
    task_brief = (
        "Draft Aurelia's Day-to-Day Operational Charter & KPIs as a strict InstitutionalCharter "
        "JSON payload covering seats '2', '3', '4', '5', '6', '7', and 'pool' under IST "
        "(Asia/Kolkata) schedules and Bi-Management governance (Seat #2–Seat #7 attend and "
        "report to Seat #7 at the 09:30 IST Daily Scrum; Seat #1 CEO is strictly excluded from "
        "the Daily Scrum and reviews only EOD rollups and pre-Board gates).\n\n"
        "Founder Mandates:\n"
        "- Seat #2 (gemini-4-hydrogen): Active-recall Data Science/AI study drills + high-hike "
        "job hunt mapped to `xdityx` GitHub repositories.\n"
        "- Seat #3 (claude-sonnet-5-5): `xdityx` PRs, CI/CD reliability, and deployment "
        "pipelines.\n"
        "- Seat #4 (gpt-6.2-sol) & Seat #5 (gemini-3.8-flash Batch, batch_only=True): Live "
        "XAUUSD copilot ops and deterministic 1:4 / 1:5 R:R backtesting with spread/slippage "
        "checks.\n"
        "- Seat #6 (gemini-4-carbon) & Seat #7 (claude-haiku-5-5): Blind QA/curriculum testing, "
        "09:30 IST Daily Scrum facilitation, and $2.50 soft / $4.00 hard daily IST finance ledger "
        "enforcement (at $2.50 soft cap Seat #7 throttles pool & Seat #5 and alerts Seat #1 and "
        "Seat +1; at $4.00 hard cap Seat #7 halts all seats and alerts Seat #1, Seat +1, and "
        "Founder — a $4.00 hard-cap halt overrides all routine KPI and EOD duties, and any "
        "permitted halt-state reporting or state preservation must incur zero new compute or "
        "spend).\n"
        "- Pool workers ('pool'): Throttled once daily IST spend reaches $2.50."
    )
    return {
        "run_id": str(uuid4()),
        "task_title": "Task #001: Draft Aurelia Day-to-Day Operational Charter & KPIs",
        "task_brief": task_brief,
        "origin_seat": "1",
        "draft_payload": {
            "target_schema": "InstitutionalCharter",
            "institution_name": "Aurelia",
            "required_seats": list(REQUIRED_CHARTER_SEATS),
            "bi_management_rule": (
                "Seat #2–Seat #7 report to Seat #7 at the 09:30 IST Daily Scrum; "
                "Seat #1 (CEO) excluded from Daily Scrum."
            ),
            "spend_caps_usd": {"soft_cap": 2.50, "hard_cap": 4.00},
        },
        "max_revisions": 2,
    }


def extract_charter_from_payload(payload: Mapping[str, Any] | None) -> InstitutionalCharter | None:
    """Extract and validate an InstitutionalCharter from nested Founding Core state payloads."""
    if not isinstance(payload, Mapping):
        return None

    candidates: list[Mapping[str, Any]] = [payload]
    for key in ("draft_payload", "payload", "charter"):
        nested = payload.get(key)
        if isinstance(nested, Mapping):
            candidates.append(nested)
            for inner_key in ("payload", "charter"):
                deeper = nested.get(inner_key)
                if isinstance(deeper, Mapping):
                    candidates.append(deeper)

    for candidate in candidates:
        if "seat_sops" not in candidate:
            continue
        try:
            return InstitutionalCharter.model_validate(dict(candidate))
        except ValidationError:
            continue
    return None


_CHARTER_HINT_KEYS: frozenset[str] = frozenset(
    {
        "institution_name",
        "bi_management_confirmed",
        "seat_sops",
        "first_week_milestones",
    }
)

INSTITUTIONAL_CHARTER_JSON_SCHEMA = json.dumps(
    InstitutionalCharter.model_json_schema(),
    indent=2,
)

CEO_TASK_001_SYSTEM_PROMPT = (
    "You are Seat #1 (CEO). For this charter task, produce Aurelia's finalized Operational "
    "Charter.\n"
    "Return ONLY raw JSON matching the exact InstitutionalCharter schema below — no markdown "
    "fences (no ```json or ```), no wrapper keys, and no commentary or surrounding prose.\n\n"
    "Exact InstitutionalCharter JSON Schema:\n"
    f"{INSTITUTIONAL_CHARTER_JSON_SCHEMA}\n\n"
    "Governance and authoring rules:\n"
    '- "institution_name" MUST be "Aurelia".\n'
    '- "bi_management_confirmed" MUST be true.\n'
    '- "seat_sops" MUST cover every required seat_id: "2", "3", "4", "5", "6", "7", and "pool".\n'
    "- Write complete, self-contained, unambiguous operational rules across every SeatSOP "
    "(daily_schedule_ist, triggers, inputs, outputs, kpis, escalation_rule) and every "
    "first_week_milestones item with zero truncated clauses, zero ellipses (...), and zero "
    "placeholder text.\n"
    "- Use explicit seat numbers (Seat #1, Seat #2, Seat #3, Seat #4, Seat #5, Seat #6, "
    "Seat #7, Seat +1, pool) in every operational rule:\n"
    "  * Daily Scrum (09:30 IST): Explicitly state that Seat #2–Seat #7 (Seat #2, Seat #3, "
    "Seat #4, Seat #5, Seat #6, and Seat #7) participate and report to Seat #7 (Ops & "
    "Telemetry Clerk, Scrum facilitator) at the 09:30 IST Daily Scrum, and that Seat #1 "
    "(CEO) is strictly excluded from the Daily Scrum and reviews only EOD rollups from "
    "Seat #7 and pre-Board gates.\n"
    "  * Spend-Cap Alerts & Hard-Cap Override: Explicitly specify both the alert sender and all "
    "alert recipients for both caps — at the $2.50 daily IST soft cap, Seat #7 throttles pool "
    "('pool_fast', 'pool_deep') and non-essential batch Seat #5 and sends a soft-cap alert to "
    "Seat #1 (CEO) and Seat +1 (Luna); at the $4.00 daily IST hard cap, Seat #7 halts all seats "
    "(Seat #1–Seat #7, Seat +1, pool) and sends a hard-cap halt alert to Seat #1 (CEO), "
    "Seat +1 (Luna), and Aditya (Founder). Explicitly require that a $4.00 hard-cap halt "
    "overrides all routine KPI and EOD duties, and any permitted halt-state reporting or "
    "state preservation must incur zero new compute or spend.\n"
    "- Output raw JSON only, starting with { and ending with }."
)


def is_charter_task(state: Mapping[str, Any]) -> bool:
    """Return True when the Founding Core state represents Task #001 / a charter task."""
    title = str(state.get("task_title") or "")
    brief = str(state.get("task_brief") or "")
    if "task #001" in title.lower() or "charter" in title.lower():
        return True
    if "institutionalcharter" in brief.lower() or "charter" in brief.lower():
        return True

    draft = state.get("draft_payload")
    if isinstance(draft, Mapping):
        if str(draft.get("target_schema") or "").strip() == "InstitutionalCharter":
            return True
        nested = draft.get("payload")
        if (
            isinstance(nested, Mapping)
            and str(nested.get("target_schema") or "").strip() == "InstitutionalCharter"
        ):
            return True
    return False


def build_ceo_charter_messages(state: Mapping[str, Any]) -> list[SystemMessage | HumanMessage]:
    """Build Seat #1's Task #001 prompt enforcing raw InstitutionalCharter JSON output."""
    prior_errors = [
        f"Prior Schema Error: {state['charter_error']}"
        for _ in [1]
        if state.get("charter_error")
    ]
    prior_ceo_notes = [
        f"Prior CEO Notes: {state['ceo_notes']}"
        for _ in [1]
        if state.get("ceo_notes")
    ]
    extra_context = "\n".join([*prior_errors, *prior_ceo_notes])
    extra_block = f"\n{extra_context}" if extra_context else ""
    return [
        SystemMessage(content=CEO_TASK_001_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Run ID: {state.get('run_id', '')}\n"
                f"Origin Seat: {state.get('origin_seat', '1')}\n"
                f"Task Title: {state.get('task_title', '')}\n"
                f"Task Brief: {state.get('task_brief', '')}\n"
                f"QA Status: {state.get('qa_status')}\n"
                f"QA Notes: {state.get('qa_notes', '')}{extra_block}\n"
                f"Draft Payload: {json.dumps(state.get('draft_payload') or {})}"
            )
        ),
    ]


def build_ceo_charter_retry_message(error_reason: str) -> HumanMessage:
    """Build the single self-correction retry prompt containing the exact parse/validation error."""
    return HumanMessage(
        content=(
            "Your previous response failed JSON parsing or InstitutionalCharter schema "
            f"validation.\nExact error:\n{error_reason}\n\n"
            "Retry instructions: Return ONLY raw JSON matching the exact InstitutionalCharter "
            "JSON Schema provided above (no markdown fences, no wrapper keys, no commentary)."
        )
    )


def _unwrap_single_wrapper_dict(candidate: Mapping[str, Any]) -> dict[str, Any] | None:
    """Unwrap a single top-level wrapper key if its value is a JSON object."""
    if len(candidate) != 1:
        return None
    only_value = next(iter(candidate.values()))
    if isinstance(only_value, Mapping):
        return dict(only_value)
    return None


def parse_ceo_charter_response(response: Any) -> tuple[InstitutionalCharter | None, str | None]:
    """Strip markdown fences, unwrap single wrapper key, and validate InstitutionalCharter."""
    candidates = extract_json_candidates(response)
    if not candidates:
        stripped = strip_markdown_fences(response_text(response))
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return None, f"JSONDecodeError: {exc}"
        return (
            None,
            f"ValidationError: Expected a JSON object matching InstitutionalCharter, got "
            f"{type(parsed).__name__}.",
        )

    last_error: str | None = None
    for candidate in candidates:
        try:
            return InstitutionalCharter.model_validate(candidate), None
        except ValidationError as exc:
            last_error = f"ValidationError: {exc}"

        unwrapped = _unwrap_single_wrapper_dict(candidate)
        if unwrapped is not None:
            try:
                return InstitutionalCharter.model_validate(unwrapped), None
            except ValidationError as exc:
                last_error = f"ValidationError: {exc}"
            continue

        if not any(key in candidate for key in _CHARTER_HINT_KEYS):
            for key in ("draft_payload", "payload", "charter"):
                nested = candidate.get(key)
                if isinstance(nested, Mapping):
                    try:
                        return InstitutionalCharter.model_validate(dict(nested)), None
                    except ValidationError as exc:
                        last_error = f"ValidationError: {exc}"

    return None, last_error or "ValidationError: Response JSON did not match InstitutionalCharter."


def explain_charter_validation_failure(state: Mapping[str, Any]) -> list[str]:
    """Surface exact JSON/Pydantic/gate validation reasons in charter_violations."""
    reasons: list[str] = []

    charter_error = state.get("charter_error")
    if isinstance(charter_error, str) and charter_error.strip():
        reasons.append(
            "Missing or invalid InstitutionalCharter payload in draft_payload: "
            f"{charter_error.strip()}"
        )

    draft = state.get("draft_payload")
    if not isinstance(draft, Mapping) or not draft:
        if not reasons:
            reasons.append(
                "Missing or invalid InstitutionalCharter payload in draft_payload: "
                "draft_payload is empty or not a JSON object."
            )
    else:
        candidates: list[Mapping[str, Any]] = [draft]
        for key in ("draft_payload", "payload", "charter"):
            nested = draft.get(key)
            if isinstance(nested, Mapping):
                candidates.append(nested)
        selected = next(
            (item for item in candidates if any(k in item for k in _CHARTER_HINT_KEYS)),
            draft,
        )
        try:
            InstitutionalCharter.model_validate(dict(selected))
        except ValidationError as exc:
            if not any(str(exc) in existing for existing in reasons):
                if not reasons:
                    reasons.append(
                        f"Missing or invalid InstitutionalCharter payload in draft_payload: {exc}"
                    )
                else:
                    reasons.append(f"draft_payload ValidationError: {exc}")

    if state.get("qa_status") == "REJECTED":
        qa_notes = str(state.get("qa_notes") or "").strip()
        if qa_notes:
            reasons.append(f"QA rejected proposal before CEO charter gate: {qa_notes}")

    if state.get("ceo_status") == "BOUNCED":
        ceo_notes = str(state.get("ceo_notes") or "").strip()
        if ceo_notes and not any(ceo_notes in existing for existing in reasons):
            reasons.append(f"CEO gate bounced: {ceo_notes}")

    if not reasons:
        reasons.append("Missing or invalid InstitutionalCharter payload in draft_payload.")
    return reasons


def _extract_interrupt_payload(result: Mapping[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    if isinstance(value, Mapping):
        return dict(value)
    return {"value": value}


@dataclass(frozen=True, slots=True)
class Task001Result:
    """Structured result returned after running Task #001 up to Board interrupt or halt."""

    run_id: str
    status: str
    qa_status: str | None
    ceo_status: str | None
    luna_briefing: str | None
    charter: InstitutionalCharter | None
    violations: list[str]
    interrupt_payload: dict[str, Any] | None


def run_task_001(
    *,
    ledger: LedgerRepository,
    checkpointer: BaseCheckpointSaver[Any],
    router: SeatModelRouter | None = None,
    settings: Settings | None = None,
    run_id: str | None = None,
) -> Task001Result:
    """Execute CEO Task #001 through the Founding Core up to Luna's Board interrupt."""
    from aurelia.graph import compile_founding_core

    request_payload = build_task_001_request()
    active_run_id = run_id or str(request_payload["run_id"])
    active_settings = settings or (router.settings if router is not None else get_settings())
    active_router = router or SeatModelRouter(ledger=ledger, settings=active_settings)

    graph = compile_founding_core(
        checkpointer=checkpointer,
        router=active_router,
        settings=active_settings,
    )
    config = {"configurable": {"thread_id": active_run_id}}
    initial_state: AureliaState = {
        "run_id": active_run_id,
        "task_title": str(request_payload["task_title"]),
        "task_brief": str(request_payload["task_brief"]),
        "origin_seat": str(request_payload["origin_seat"]),
        "draft_payload": dict(request_payload["draft_payload"]),
        "qa_status": "PENDING",
        "qa_notes": "",
        "ceo_status": "PENDING",
        "ceo_notes": "",
        "luna_briefing": None,
        "revision_count": 0,
        "max_revisions": int(request_payload["max_revisions"]),
        "founder_verdict": None,
        "founder_feedback": None,
        "status": "IN_PROGRESS",
    }

    result = graph.invoke(initial_state, config=config)
    interrupt_payload = _extract_interrupt_payload(result)
    snapshot = graph.get_state(config)
    values = dict(snapshot.values) if snapshot and snapshot.values else dict(result)

    charter = extract_charter_from_payload(values)
    violations = (
        validate_charter_rules(charter)
        if charter is not None
        else explain_charter_validation_failure(values)
    )

    qa_status = values.get("qa_status")
    ceo_status = values.get("ceo_status")

    if interrupt_payload is not None:
        luna_briefing = str(interrupt_payload.get("briefing") or "")
        revision_count = int(values.get("revision_count") or 0)
        ledger.upsert_board_packet(
            BoardPacketRecord(
                run_id=active_run_id,
                origin_seat=str(request_payload["origin_seat"]),
                title=str(request_payload["task_title"]),
                payload={
                    "task_brief": request_payload["task_brief"],
                    "draft_payload": values.get("draft_payload") or {},
                    "qa_notes": values.get("qa_notes") or "",
                    "ceo_notes": values.get("ceo_notes") or "",
                    "luna_briefing": luna_briefing,
                    "revision_count": revision_count,
                    "charter_violations": violations,
                },
                qa_status=str(qa_status or "PASSED"),
                ceo_status=str(ceo_status or "APPROVED"),
                founder_verdict="PENDING",
                founder_feedback=None,
            )
        )
        if charter is not None:
            try:
                run_uuid = UUID(active_run_id)
            except ValueError:
                run_uuid = None
            if run_uuid is not None:
                ledger.save_charter(run_uuid, charter.model_dump(), status="DRAFT")

        return Task001Result(
            run_id=active_run_id,
            status="AWAITING_FOUNDER_VERDICT",
            qa_status=str(qa_status) if qa_status is not None else None,
            ceo_status=str(ceo_status) if ceo_status is not None else None,
            luna_briefing=luna_briefing,
            charter=charter,
            violations=violations,
            interrupt_payload=interrupt_payload,
        )

    return Task001Result(
        run_id=active_run_id,
        status=str(values.get("status") or "COMPLETED"),
        qa_status=str(qa_status) if qa_status is not None else None,
        ceo_status=str(ceo_status) if ceo_status is not None else None,
        luna_briefing=values.get("luna_briefing"),
        charter=charter,
        violations=violations,
        interrupt_payload=None,
    )
