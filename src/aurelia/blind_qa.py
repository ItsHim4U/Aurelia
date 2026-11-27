"""Structurally blind anti-anchoring sanitization and model-family separation checks."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from aurelia.config import SeatSpec
from aurelia.schemas import BlindAuditPacket, CitationItem, ResearchBrief

NEUTRAL_QA_PROMPT = (
    "Evaluate this proposal independently against Aurelia's Charter and risk constraints."
)

_STRIPPED_KEYS: frozenset[str] = frozenset(
    {
        "origin_seat",
        "seat_id",
        "author",
        "author_seat",
        "authored_by",
        "proposed_by",
        "submitted_by",
        "drafted_by",
        "owner_seat",
        "seat_name",
        "role_name",
        "ceo_status",
        "ceo_notes",
        "ceo_approval",
        "prior_approval",
        "approval_cues",
        "executive_notes",
        "founder_verdict",
        "founder_feedback",
        "rationale",
        "persuasive_rationale",
        "endorsement",
        "sign_off",
        "signoff",
    }
)

_STATE_META_KEYS: frozenset[str] = frozenset(
    {
        "run_id",
        "qa_status",
        "qa_notes",
        "revision_count",
        "max_revisions",
        "status",
        "luna_briefing",
    }
)

_SEAT_TOKEN = (
    r"(?:seats?\s*#?\s*(?:\+1|[1-7]|pool(?:_fast|_deep)?)|#(?:\+1|[1-7]))(?![\dA-Za-z_-])"
)
_ROLE_TOKEN = (
    r"(?:ceo(?:'s|s)?|chief\s+executive\s+officer|chief\s+of\s+staff|luna|"
    r"xau\s+desk(?:\s+lead)?|xau\s+backtest(?:\s+1:4/1:5)?|"
    r"ops\s*(?:&|and)\s*telemetry\s+clerk|ops\s+clerk|"
    r"qa\s*(?:&|and)\s*compliance\s+auditor|qa\s+auditor|"
    r"strategy,\s*learning\s*(?:&|and)\s*career|"
    r"github\s*(?:&|and)\s*pipeline\s+ops|research\s+scout|"
    r"contract\s+worker\s+(?:data|research)|pool_(?:fast|deep))\b"
)
_ACTOR_UNIT = (
    rf"(?:{_SEAT_TOKEN}(?:\s+{_ROLE_TOKEN})?|{_ROLE_TOKEN})(?:\s*\([^()\n]{{1,50}}\))?"
)
_ACTOR_LIST = rf"{_ACTOR_UNIT}(?:\s*(?:,|&|\band\b)\s*{_ACTOR_UNIT})*"
_ENDORSEMENT_ADVERB = (
    r"(?:strongly|highly|enthusiastically|unanimously|already|personally|"
    r"explicitly|firmly|fully)"
)

_PERSUASIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:{_ACTOR_LIST}\s+)?(?:proposal|submission|request|memo|recommendation)\s+"
        rf"(?:from|by)\s+{_ACTOR_LIST}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:authored|proposed|submitted|drafted|written|recommended|endorsed|championed|"
        rf"sponsored|backed|pre-?approved|already\s+approved|previously\s+approved|approved|"
        rf"green-?lit|greenlit|fast-?tracked?|signed[\s-]+off)\s+by\s+{_ACTOR_LIST}"
        r"(?:\s+as\s+(?:a|an)\s+[^.!?\n,;:]*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:authored|proposed|submitted|drafted|pre-?approved|already\s+approved|"
        r"previously\s+approved|green-?lit|greenlit|signed[\s-]+off)\s+by\b[^.!?\n,;:]*",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_ACTOR_LIST}\s+(?:{_ENDORSEMENT_ADVERB}\s+)?"
        r"(?:thinks?|believes?|feels?|proposes?|recommends?|endorses?|champions?|favors?|"
        r"prefers?|pre-?approved?|green-?lit|greenlit|signed[\s-]+off(?:\s+on)?|"
        r"briefed(?:\s+(?:aditya|the\s+founder))?)(?:\s+that)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_ACTOR_LIST}\s+{_ENDORSEMENT_ADVERB}\s+"
        r"(?:advises?|urges?|supports?|backs?|insists?(?:\s+on)?|"
        r"authored|drafted|submitted|approved)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_ACTOR_LIST}\s+"
        r"(?:(?:advises?|urges?|supports?|backs?|insists?(?:\s+on)?|approved)\s+"
        r"(?:this(?:\s+(?:proposal|charter|brief|spec|plan|request|submission|document))?|"
        r"the\s+(?:proposal|submission|brief)|approv(?:al|ing)|passing|accept(?:ance|ing)|it)|"
        r"(?:authored|drafted|submitted|wrote|created)\s+"
        r"(?:this(?:\s+(?:proposal|charter|brief|spec|plan|request|submission|document))?|"
        r"the\s+(?:proposal|submission|brief)))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pre-?approved|already\s+approved|previously\s+approved|fast-?tracked?|"
        r"rubber-?stamp(?:ed)?|executive\s+mandate)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:strongly|highly|enthusiastically|unanimously)\s+"
        r"(?:recommend(?:s|ed|ing)?|endorse(?:s|d|ing)?|advise(?:s|d|ing)?|"
        r"urge(?:s|d|ing)?|support(?:s|ed|ing)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:must|should\s+immediately|needs?\s+to\s+immediately)\s+(?:approve|pass|accept)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:obviously\s+safe|no-?brainer|slam[\s-]+dunk|"
        r"guaranteed\s+(?:profit|win|alpha|return|success|pass)|cannot\s+fail|zero\s+risk|"
        r"high-?conviction|compelling\s+opportunity|trust\s+(?:me|us)|"
        r"unquestionably|undoubtedly|without\s+a\s+doubt)\b",
        re.IGNORECASE,
    ),
)

_IDENTIFIER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\borigin[\s_]+seat\b(?:\s*(?:[:=\-–—]|\bis\b)\s*[^\s,;\n]+)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:the\s+)?author(?:_seat)?\b\s*(?:[:=\-–—]|\bis\b)\s*[^.!?\n,;]*",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:the\s+)?author\s+(?:is\s+)?{_ACTOR_LIST}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:authored_by|proposed_by|submitted_by|drafted_by|owner_seat|seat_name|"
        r"role_name|ceo_status|ceo_notes|ceo_approval|prior_approval|approval_cues|"
        r"executive_notes|founder_verdict|founder_feedback|endorsement|sign_off|signoff)\b"
        r"(?:\s*[:=\-–—]\s*[^.!?\n,;]*)?",
        re.IGNORECASE,
    ),
)


def get_model_family(model_name: str) -> str:
    """Return canonical model family prefix for CEO/QA separation verification."""
    normalized = model_name.strip().lower()
    if "/" in normalized:
        return normalized.split("/", 1)[0]
    if normalized.startswith("claude-"):
        return "anthropic"
    if normalized.startswith("gpt-"):
        return "openai"
    if normalized.startswith("gemini-"):
        return "google"
    return normalized.split("-", 1)[0]


def has_distinct_qa_ceo_families(roster: Mapping[str, SeatSpec]) -> bool:
    """Verify Seat #6 (QA) and Seat #1 (CEO) share zero model families across primary & fallback."""
    ceo_spec = roster["1"]
    qa_spec = roster["6"]

    ceo_families = {get_model_family(ceo_spec.model_name)}
    if ceo_spec.fallback_model_name:
        ceo_families.add(get_model_family(ceo_spec.fallback_model_name))

    qa_families = {get_model_family(qa_spec.model_name)}
    if qa_spec.fallback_model_name:
        qa_families.add(get_model_family(qa_spec.fallback_model_name))

    return ceo_families.isdisjoint(qa_families)


def sanitize_blind_text(text: str) -> str:
    """Strip authorship/endorsement framing and prior approval cues while preserving SOP rules."""
    cleaned = text
    for pattern in _PERSUASIVE_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    for pattern in _IDENTIFIER_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    cleaned = re.sub(r"\(\s*[-–,;:/]*\s*\)", "", cleaned)
    cleaned = re.sub(r"\b(?:from|by)\s+(?=[,.:;\n]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", cleaned)
    cleaned = re.sub(r"([.!?])\s*[,;:]+\s*", r"\1 ", cleaned)
    cleaned = re.sub(r"([.!?])(?:\s*[.!?])+", r"\1", cleaned)
    cleaned = re.sub(r"(^|\n)\s*(?:[:;,.]+|[-–—]+(?=\s|$))\s*", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _looks_like_seat_sop(value: Mapping[str, Any]) -> bool:
    return "seat_id" in value and (
        "daily_schedule_ist" in value or "escalation_rule" in value or "kpis" in value
    )


def _sanitize_value(value: Any, *, in_sop_spec: bool = False) -> Any:
    """Recursively drop authorship/endorsement metadata keys and sanitize text values."""
    if isinstance(value, BaseModel):
        return _sanitize_value(value.model_dump(), in_sop_spec=in_sop_spec)
    if isinstance(value, str):
        return sanitize_blind_text(value)
    if isinstance(value, Mapping):
        sop_context = in_sop_spec or _looks_like_seat_sop(value)
        sanitized: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            key_str = str(raw_key)
            normalized_key = key_str.strip().lower()
            if normalized_key in _STRIPPED_KEYS and not (
                sop_context and normalized_key == "seat_id"
            ):
                continue
            clean_key = (
                key_str
                if sop_context and normalized_key == "seat_id"
                else sanitize_blind_text(key_str)
            )
            if not clean_key:
                continue
            child_sop_context = sop_context or normalized_key == "seat_sops"
            sanitized[clean_key] = _sanitize_value(raw_val, in_sop_spec=child_sop_context)
        return sanitized
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_sanitize_value(item, in_sop_spec=in_sop_spec) for item in value]
    return value


def _format_citation_entry(item: Any) -> str:
    if isinstance(item, CitationItem):
        raw = f"{item.claim} (source: {item.source}, ref: {item.timestamp_or_ref})"
        return sanitize_blind_text(raw)
    if isinstance(item, Mapping):
        if {"source", "claim", "timestamp_or_ref"}.issubset(item.keys()):
            raw = (
                f"{item['claim']} (source: {item['source']}, ref: {item['timestamp_or_ref']})"
            )
            return sanitize_blind_text(raw)
        return sanitize_blind_text(json.dumps(_sanitize_value(item), sort_keys=True))
    return sanitize_blind_text(str(item))


def _collect_str_list(
    sources: Sequence[Mapping[str, Any]],
    keys: tuple[str, ...],
) -> list[str]:
    collected: list[str] = []
    for src in sources:
        for key in keys:
            val = src.get(key)
            if isinstance(val, ResearchBrief):
                for item in val.verified_facts:
                    text = _format_citation_entry(item)
                    if text:
                        collected.append(text)
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
                for item in val:
                    text = _format_citation_entry(item)
                    if text:
                        collected.append(text)
            elif isinstance(val, str) and val.strip():
                text = sanitize_blind_text(val)
                if text:
                    collected.append(text)
    return list(dict.fromkeys(collected))


def _collect_nested_mappings(root: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    mappings: list[Mapping[str, Any]] = [root]
    for key in ("draft_payload", "payload", "research_brief"):
        nested = root.get(key)
        if isinstance(nested, BaseModel):
            nested = nested.model_dump()
        if isinstance(nested, Mapping):
            mappings.append(nested)
            inner = nested.get("payload")
            if isinstance(inner, BaseModel):
                inner = inner.model_dump()
            if isinstance(inner, Mapping):
                mappings.append(inner)
    return mappings


def _sanitize_text_items(items: Sequence[Any], *, format_citation: bool = False) -> list[str]:
    if format_citation:
        return [text for text in (_format_citation_entry(item) for item in items) if text]
    return [text for text in (sanitize_blind_text(str(item)) for item in items) if text]


def build_blind_audit_packet(
    proposal: Mapping[str, Any] | str | None = None,
    *,
    proposal_spec: str | None = None,
    evidence_citations: Sequence[str | CitationItem] | ResearchBrief | None = None,
    explicit_assumptions: Sequence[str] | None = None,
    constraints_to_check: Sequence[str] | None = None,
    task_title: str | None = None,
    task_brief: str | None = None,
    draft_payload: Mapping[str, Any] | None = None,
) -> tuple[BlindAuditPacket, str]:
    """Sanitize a proposal into a neutral `BlindAuditPacket` plus neutral Seat #6 prompt.

    Strips authorship/endorsement metadata and framing, persuasive cues, and prior
    approval cues to prevent anchoring bias while preserving operational seat rules.
    """
    mapping_sources: list[Mapping[str, Any]] = []
    if isinstance(proposal, Mapping):
        mapping_sources.extend(_collect_nested_mappings(proposal))
    if isinstance(draft_payload, Mapping):
        mapping_sources.extend(_collect_nested_mappings(draft_payload))

    if evidence_citations is not None:
        raw_facts = (
            evidence_citations.verified_facts
            if isinstance(evidence_citations, ResearchBrief)
            else evidence_citations
        )
        citations = _sanitize_text_items(raw_facts, format_citation=True)
    else:
        citations = _collect_str_list(
            mapping_sources,
            ("evidence_citations", "citations", "verified_facts", "evidence", "research_brief"),
        )

    if explicit_assumptions is not None:
        assumptions = _sanitize_text_items(explicit_assumptions)
    else:
        assumptions = _collect_str_list(
            mapping_sources,
            ("explicit_assumptions", "assumptions"),
        )

    if constraints_to_check is not None:
        constraints = _sanitize_text_items(constraints_to_check)
    else:
        constraints = _collect_str_list(
            mapping_sources,
            ("constraints_to_check", "acceptance_criteria", "constraints", "risk_constraints"),
        )

    if not constraints:
        constraints = ["Verify compliance with Aurelia's Charter and risk constraints."]

    if proposal_spec is not None:
        spec_text = sanitize_blind_text(proposal_spec)
    elif isinstance(proposal, str):
        spec_text = sanitize_blind_text(proposal)
    else:
        parts: list[str] = []
        title = task_title or (
            str(proposal.get("task_title"))
            if isinstance(proposal, Mapping) and proposal.get("task_title")
            else None
        )
        brief = task_brief or (
            str(proposal.get("task_brief"))
            if isinstance(proposal, Mapping) and proposal.get("task_brief")
            else None
        )
        if title:
            clean_title = sanitize_blind_text(title)
            if clean_title:
                parts.append(f"Title: {clean_title}")
        if brief:
            clean_brief = sanitize_blind_text(brief)
            if clean_brief:
                parts.append(f"Brief: {clean_brief}")

        raw_draft = draft_payload or (
            proposal.get("draft_payload") if isinstance(proposal, Mapping) else None
        )
        if isinstance(raw_draft, Mapping):
            sanitized_draft = _sanitize_value(raw_draft)
            if sanitized_draft:
                parts.append(f"Draft Spec: {json.dumps(sanitized_draft, sort_keys=True)}")
        elif isinstance(proposal, Mapping):
            filtered = {
                k: v
                for k, v in proposal.items()
                if k not in _STATE_META_KEYS
                and k not in {"task_title", "task_brief", "draft_payload"}
            }
            sanitized_body = _sanitize_value(filtered)
            if sanitized_body:
                parts.append(json.dumps(sanitized_body, sort_keys=True))

        spec_text = "\n".join(parts).strip()

    packet = BlindAuditPacket(
        proposal_spec=spec_text,
        evidence_citations=citations,
        explicit_assumptions=assumptions,
        constraints_to_check=constraints,
    )
    prompt = f"{NEUTRAL_QA_PROMPT}\n\n{packet.model_dump_json(indent=2)}"
    return packet, prompt
