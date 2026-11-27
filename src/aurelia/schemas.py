"""Strict Pydantic schemas for fact-only Research Scout and structurally blind QA."""

from pydantic import BaseModel, ConfigDict, Field


class CitationItem(BaseModel):
    """Single sourced, verifiable claim gathered by Research Scout (`pool_deep`)."""

    model_config = ConfigDict(extra="forbid")

    source: str
    claim: str
    timestamp_or_ref: str


class ResearchBrief(BaseModel):
    """Fact-only Research Scout (`pool_deep`) output; decisions/recommendations forbidden."""

    model_config = ConfigDict(extra="forbid")

    topic: str
    verified_facts: list[CitationItem] = Field(default_factory=list)
    unknowns_or_gaps: list[str] = Field(default_factory=list)


class BlindAuditPacket(BaseModel):
    """Sanitized, anti-anchoring proposal packet delivered to Seat #6 (QA & Compliance Auditor)."""

    model_config = ConfigDict(extra="forbid")

    proposal_spec: str
    evidence_citations: list[str] = Field(default_factory=list)
    explicit_assumptions: list[str] = Field(default_factory=list)
    constraints_to_check: list[str] = Field(default_factory=list)
