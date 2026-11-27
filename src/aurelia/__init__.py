"""Aurelia Core package."""

from aurelia.blind_qa import (
    NEUTRAL_QA_PROMPT,
    build_blind_audit_packet,
    has_distinct_qa_ceo_families,
)
from aurelia.charter import (
    REQUIRED_CHARTER_SEATS,
    InstitutionalCharter,
    SeatSOP,
    Task001Result,
    build_task_001_request,
    run_task_001,
    validate_charter_rules,
)
from aurelia.config import (
    GOAT_M1_ROSTER,
    LOCKED_ROSTER,
    SeatSpec,
    Settings,
    get_active_roster,
    get_settings,
)
from aurelia.graph import AureliaState, compile_founding_core
from aurelia.ledger import (
    BoardPacketRecord,
    CharterRecord,
    InMemoryLedgerRepository,
    LedgerRepository,
    PostgresLedgerRepository,
    ScrumRollupRecord,
    SpendEntry,
    calculate_call_cost,
    check_spend_gate,
    compute_founder_escape_rate,
    should_auto_freeze,
)
from aurelia.models import (
    BatchOnlySeatError,
    SeatModelRouter,
    SpendGateBlockedError,
    build_seat_fallback_model,
    invoke_with_seat_fallback,
)
from aurelia.schemas import BlindAuditPacket, CitationItem, ResearchBrief

__all__ = [
    "AureliaState",
    "BatchOnlySeatError",
    "BlindAuditPacket",
    "BoardPacketRecord",
    "CharterRecord",
    "CitationItem",
    "GOAT_M1_ROSTER",
    "InMemoryLedgerRepository",
    "InstitutionalCharter",
    "LOCKED_ROSTER",
    "LedgerRepository",
    "NEUTRAL_QA_PROMPT",
    "PostgresLedgerRepository",
    "REQUIRED_CHARTER_SEATS",
    "ResearchBrief",
    "ScrumRollupRecord",
    "SeatModelRouter",
    "SeatSOP",
    "SeatSpec",
    "Settings",
    "SpendEntry",
    "SpendGateBlockedError",
    "Task001Result",
    "build_blind_audit_packet",
    "build_seat_fallback_model",
    "build_task_001_request",
    "calculate_call_cost",
    "check_spend_gate",
    "compile_founding_core",
    "compute_founder_escape_rate",
    "get_active_roster",
    "get_settings",
    "has_distinct_qa_ceo_families",
    "invoke_with_seat_fallback",
    "run_task_001",
    "should_auto_freeze",
    "validate_charter_rules",
]
