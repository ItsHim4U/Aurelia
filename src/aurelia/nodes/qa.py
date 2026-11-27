"""Seat #6 (QA & Compliance Auditor) node with structurally blind proposal sanitization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage

from aurelia.blind_qa import NEUTRAL_QA_PROMPT, build_blind_audit_packet
from aurelia.models import SeatModelRouter
from aurelia.nodes import coerce_run_id, extract_json_dict, response_text

if TYPE_CHECKING:
    from aurelia.graph import AureliaState


def qa_auditor_node(
    state: AureliaState | Mapping[str, Any],
    router: SeatModelRouter,
) -> dict[str, Any]:
    """Seat #6: Sanitize proposal through `build_blind_audit_packet` before blind QA audit."""
    _, neutral_prompt = build_blind_audit_packet(state)
    messages = [
        SystemMessage(
            content=(
                f"{NEUTRAL_QA_PROMPT} "
                "Respond with JSON containing qa_status ('PASSED' or 'REJECTED') and qa_notes."
            )
        ),
        HumanMessage(content=neutral_prompt),
    ]
    response = router.invoke_seat("6", messages, run_id=coerce_run_id(str(state["run_id"])))
    parsed = extract_json_dict(response)
    text = response_text(response)

    if parsed is not None:
        raw_status = str(parsed.get("qa_status") or parsed.get("status") or "").strip().upper()
        qa_status = "PASSED" if raw_status == "PASSED" else "REJECTED"
        qa_notes = str(parsed.get("qa_notes") or parsed.get("notes") or text)
    else:
        upper = text.upper()
        qa_status = "PASSED" if "PASSED" in upper and "REJECTED" not in upper else "REJECTED"
        qa_notes = text

    return {
        "qa_status": qa_status,
        "qa_notes": qa_notes,
    }
