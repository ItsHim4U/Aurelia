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
    BacktestRunRecord,
    BoardPacketRecord,
    CharterRecord,
    GovernanceRollupRecord,
    InMemoryLedgerRepository,
    LedgerRepository,
    LunaTelegramSession,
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
from aurelia.scheduler import (
    ISTGovernanceScheduler,
    run_daily_scrum,
    run_eod_rollup,
    run_midnight_reset,
)
from aurelia.schemas import BlindAuditPacket, CitationItem, ResearchBrief
from aurelia.telegram_bridge import TelegramBridge
from aurelia.verdicts import (
    FounderVerdictOutcome,
    RunNotAwaitingVerdictError,
    RunNotFoundError,
    apply_founder_verdict,
)
from aurelia.xau_backtester import (
    BacktestMetrics,
    BatchBacktestResult,
    run_xau_backtest_batch,
    simulate_xau_rr_strategy,
)

__all__ = [
    "AureliaState",
    "BacktestMetrics",
    "BacktestRunRecord",
    "BatchBacktestResult",
    "BatchOnlySeatError",
    "BlindAuditPacket",
    "BoardPacketRecord",
    "CharterRecord",
    "CitationItem",
    "FounderVerdictOutcome",
    "GOAT_M1_ROSTER",
    "GovernanceRollupRecord",
    "ISTGovernanceScheduler",
    "InMemoryLedgerRepository",
    "InstitutionalCharter",
    "LOCKED_ROSTER",
    "LedgerRepository",
    "LunaTelegramSession",
    "NEUTRAL_QA_PROMPT",
    "PostgresLedgerRepository",
    "REQUIRED_CHARTER_SEATS",
    "ResearchBrief",
    "RunNotAwaitingVerdictError",
    "RunNotFoundError",
    "ScrumRollupRecord",
    "SeatModelRouter",
    "SeatSOP",
    "SeatSpec",
    "Settings",
    "SpendEntry",
    "SpendGateBlockedError",
    "Task001Result",
    "TelegramBridge",
    "apply_founder_verdict",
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
    "run_daily_scrum",
    "run_eod_rollup",
    "run_midnight_reset",
    "run_task_001",
    "run_xau_backtest_batch",
    "should_auto_freeze",
    "simulate_xau_rr_strategy",
    "validate_charter_rules",
]
