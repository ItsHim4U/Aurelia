"""Locked 7+1 roster specifications (canonical & goat_m1) and runtime configuration."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ProtocolName = Literal["openai", "anthropic", "google"]
ProviderName = Literal["openai", "anthropic", "google", "goat"]
RosterProfile = Literal["canonical", "goat_m1"]

ESCALATION_MODEL = "claude-sonnet-5.5"
CONTEXT_OVERFLOW_THRESHOLD_TOKENS = 250_000
ESCALATION_ELIGIBLE_SEATS: frozenset[str] = frozenset({"#1", "#2", "#3", "#8", "pool_deep"})

AURELIA_SEAT_ROSTER: dict[str, dict[str, Any]] = {
    "#0": {
        "name": "Demon",
        "role": "Sovereign Lead / Final Decision Authority",
        "model": "human",
        "vote_weight": 2,
    },
    "+1": {
        "name": "Luna",
        "role": "Front-Desk Router / Intake",
        "model": "gpt-6-luna",
        "vote_weight": 0,
    },
    "#1": {
        "name": "Nova",
        "role": "Principal Engineer",
        "model": "qwen4-max",
        "escalation": ESCALATION_MODEL,
        "vote_weight": 1,
    },
    "#2": {
        "name": "Alpha",
        "role": "XAU Strategy Architect",
        "model": "deepseek/deepseek-v4-pro",
        "standby_model": "zai-org/GLM-5.3",
        "escalation": ESCALATION_MODEL,
        "vote_weight": 0,
    },
    "#3": {
        "name": "Sylvie",
        "role": "CTO & GitHub Ops",
        "model": "gpt-5.6-sol",
        "escalation": ESCALATION_MODEL,
        "vote_weight": 1,
    },
    "#4": {
        "name": "Aegis",
        "role": "XAU Desk Lead",
        "model": "deepseek-v4-pro",
        "vote_weight": 0,
    },
    "#5": {
        "name": "Chronos",
        "role": "XAU Backtest Runner",
        "model": "gemini-3.8-flash",
        "vote_weight": 0,
    },
    "#6": {
        "name": "Veritas",
        "role": "QA, Security & Compliance Auditor",
        "model": "glm-5.3",
        "vote_weight": 0,
    },
    "#7": {
        "name": "Pulse",
        "role": "Ops & Telemetry",
        "model": "claude-haiku-5.5",
        "vote_weight": 0,
    },
    "#8": {
        "name": "Forge",
        "role": "Dedicated Sandbox Builder",
        "pod": "engineering",
        "model": "moonshotai/Kimi-K2.7-Code",
        "standby_name": "Cipher",
        "standby_model": "zai-org/GLM-5.3",
        "standby_badge": "[Standby: Cipher]",
        "daily_cap_usd": 1.30,
        "escalation": ESCALATION_MODEL,
        "vote_weight": 0,
    },
    "pool_fast": {
        "role": "Contract Worker Data",
        "model": "deepseek-v4.1-flash",
        "vote_weight": 0,
    },
    "pool_deep": {
        "role": "Research Scout",
        "model": "gemini-3.8-flash",
        "escalation": ESCALATION_MODEL,
        "vote_weight": 0,
    },
}

GOVERNANCE_QUORUM: dict[str, int] = {
    "demon": 2,    # #0 (Sovereign Lead)
    "nova": 1,     # #1 (Principal Engineer)
    "sylvie": 1,   # #3 (CTO & GitHub Ops)
    "required": 3, # 3/4 majority required to merge exp/* -> main
}


def normalize_roster_seat_key(seat_id: str) -> str:
    """Normalize seat identifiers (e.g. '3' -> '#3', 'pool_fast' -> 'pool_fast')."""
    raw = str(seat_id or "").strip()
    if raw in AURELIA_SEAT_ROSTER:
        return raw
    prefixed = f"#{raw.lstrip('#')}"
    if prefixed in AURELIA_SEAT_ROSTER:
        return prefixed
    return raw


def resolve_seat_entry(seat_id: str) -> dict[str, Any]:
    """Return the `AURELIA_SEAT_ROSTER` metadata entry for a seat or worker pool."""
    key = normalize_roster_seat_key(seat_id)
    if key not in AURELIA_SEAT_ROSTER:
        raise KeyError(f"Unknown Aurelia seat or pool: {seat_id!r}")
    return AURELIA_SEAT_ROSTER[key]


def resolve_seat_model(
    seat_id: str,
    *,
    estimated_tokens: int = 0,
    settings: "Settings | None" = None,
) -> str:
    """Resolve the effective model ID for `seat_id`, applying >250K context escalation on #3."""
    key = normalize_roster_seat_key(seat_id)
    entry = resolve_seat_entry(key)
    if key == "#3" and estimated_tokens > CONTEXT_OVERFLOW_THRESHOLD_TOKENS:
        return str(entry.get("escalation") or ESCALATION_MODEL)
    if settings is not None:
        roster_key = key.lstrip("#") if key.startswith("#") else key
        active_roster = get_active_roster(settings)
        if roster_key in active_roster:
            return active_roster[roster_key].model_name
    return str(entry["model"])


@dataclass(frozen=True, slots=True)
class SeatSpec:
    """Immutable specification for an Aurelia roster seat or contract worker pool."""

    seat_id: str
    role_name: str
    provider: ProviderName
    model_name: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    batch_only: bool = False
    essential: bool = True
    protocol: ProtocolName | None = None
    fallback_model_name: str | None = None
    fallback_protocol: ProtocolName | None = None
    fallback_input_per_1m: float | None = None
    fallback_output_per_1m: float | None = None
    pool_models: tuple[str, ...] = ()
    temperature: float | None = None


LOCKED_ROSTER: dict[str, SeatSpec] = {
    "+1": SeatSpec(
        seat_id="+1",
        role_name="Luna",
        provider="openai",
        model_name="gpt-6-luna",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        batch_only=False,
        essential=True,
    ),
    "1": SeatSpec(
        seat_id="1",
        role_name="Principal Engineer",
        provider="openai",
        model_name="qwen4-max",
        input_cost_per_1m=1.50,
        output_cost_per_1m=4.50,
        fallback_model_name=ESCALATION_MODEL,
        fallback_protocol="anthropic",
        fallback_input_per_1m=2.00,
        fallback_output_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "2": SeatSpec(
        seat_id="2",
        role_name="XAU Strategy Architect",
        provider="openai",
        model_name="deepseek/deepseek-v4-pro",
        input_cost_per_1m=0.66,
        output_cost_per_1m=1.98,
        fallback_model_name="zai-org/GLM-5.3",
        fallback_protocol="openai",
        fallback_input_per_1m=1.40,
        fallback_output_per_1m=4.40,
        batch_only=False,
        essential=True,
    ),
    "3": SeatSpec(
        seat_id="3",
        role_name="CTO & GitHub Ops",
        provider="openai",
        model_name="gpt-5.6-sol",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        fallback_model_name=ESCALATION_MODEL,
        fallback_protocol="anthropic",
        fallback_input_per_1m=2.00,
        fallback_output_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "4": SeatSpec(
        seat_id="4",
        role_name="XAU Desk Lead",
        provider="openai",
        model_name="deepseek-v4-pro",
        input_cost_per_1m=0.66,
        output_cost_per_1m=1.98,
        batch_only=False,
        essential=True,
    ),
    "5": SeatSpec(
        seat_id="5",
        role_name="XAU Backtest Runner",
        provider="google",
        model_name="gemini-3.8-flash",
        input_cost_per_1m=0.375,
        output_cost_per_1m=1.875,
        batch_only=True,
        essential=False,
    ),
    "6": SeatSpec(
        seat_id="6",
        role_name="QA, Security & Compliance Auditor",
        provider="openai",
        model_name="glm-5.3",
        input_cost_per_1m=1.40,
        output_cost_per_1m=4.40,
        batch_only=False,
        essential=True,
    ),
    "7": SeatSpec(
        seat_id="7",
        role_name="Ops & Telemetry",
        provider="anthropic",
        model_name="claude-haiku-5.5",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        batch_only=False,
        essential=True,
    ),
    "8": SeatSpec(
        seat_id="8",
        role_name="Dedicated Sandbox Builder",
        provider="openai",
        model_name="moonshotai/Kimi-K2.7-Code",
        input_cost_per_1m=0.95,
        output_cost_per_1m=4.00,
        fallback_model_name="zai-org/GLM-5.3",
        fallback_protocol="openai",
        fallback_input_per_1m=1.40,
        fallback_output_per_1m=4.40,
        batch_only=False,
        essential=True,
    ),
    "pool_fast": SeatSpec(
        seat_id="pool_fast",
        role_name="Contract Worker Data",
        provider="openai",
        model_name="deepseek-v4.1-flash",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        batch_only=False,
        essential=False,
    ),
    "pool_deep": SeatSpec(
        seat_id="pool_deep",
        role_name="Research Scout",
        provider="google",
        model_name="gemini-3.8-flash",
        input_cost_per_1m=0.75,
        output_cost_per_1m=3.75,
        fallback_model_name=ESCALATION_MODEL,
        fallback_protocol="anthropic",
        fallback_input_per_1m=2.00,
        fallback_output_per_1m=10.00,
        batch_only=False,
        essential=False,
    ),
}


GOAT_M1_ROSTER: dict[str, SeatSpec] = {
    "+1": SeatSpec(
        seat_id="+1",
        role_name="Luna",
        provider="goat",
        protocol="openai",
        model_name="gpt-6-luna",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        fallback_model_name="gpt-5.6-luna",
        fallback_protocol="openai",
        fallback_input_per_1m=0.10,
        fallback_output_per_1m=0.50,
        batch_only=False,
        essential=True,
    ),
    "1": SeatSpec(
        seat_id="1",
        role_name="Principal Engineer",
        provider="goat",
        protocol="openai",
        model_name="Qwen/Qwen4-Max",
        input_cost_per_1m=1.50,
        output_cost_per_1m=4.50,
        fallback_model_name="claude-sonnet-5-5",
        fallback_protocol="anthropic",
        fallback_input_per_1m=2.00,
        fallback_output_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "2": SeatSpec(
        seat_id="2",
        role_name="XAU Strategy Architect",
        provider="goat",
        protocol="openai",
        model_name="deepseek/deepseek-v4-pro",
        input_cost_per_1m=0.66,
        output_cost_per_1m=1.98,
        fallback_model_name="zai-org/GLM-5.4",
        fallback_protocol="openai",
        fallback_input_per_1m=1.40,
        fallback_output_per_1m=4.40,
        batch_only=False,
        essential=True,
    ),
    "3": SeatSpec(
        seat_id="3",
        role_name="CTO & GitHub Ops",
        provider="goat",
        protocol="openai",
        model_name="gpt-5.6-sol",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        fallback_model_name="claude-sonnet-5-5",
        fallback_protocol="anthropic",
        fallback_input_per_1m=2.00,
        fallback_output_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "4": SeatSpec(
        seat_id="4",
        role_name="XAU Desk Lead",
        provider="goat",
        protocol="openai",
        model_name="zai-org/GLM-5.4",
        input_cost_per_1m=1.40,
        output_cost_per_1m=4.40,
        fallback_model_name="xai/grok-4.7",
        fallback_protocol="openai",
        fallback_input_per_1m=1.40,
        fallback_output_per_1m=4.40,
        batch_only=False,
        essential=True,
    ),
    "5": SeatSpec(
        seat_id="5",
        role_name="XAU Backtest Runner",
        provider="goat",
        protocol="openai",
        model_name="google/gemini-3.8-flash",
        input_cost_per_1m=1.50,
        output_cost_per_1m=7.50,
        fallback_model_name="google/gemini-3.7-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=0.375,
        fallback_output_per_1m=1.875,
        batch_only=True,
        essential=False,
    ),
    "6": SeatSpec(
        seat_id="6",
        role_name="QA, Security & Compliance Auditor",
        provider="goat",
        protocol="openai",
        model_name="zai-org/GLM-5.4",
        input_cost_per_1m=1.40,
        output_cost_per_1m=4.40,
        fallback_model_name="xai/grok-4.7",
        fallback_protocol="openai",
        fallback_input_per_1m=1.40,
        fallback_output_per_1m=4.40,
        batch_only=False,
        essential=True,
    ),
    "7": SeatSpec(
        seat_id="7",
        role_name="Ops & Telemetry",
        provider="goat",
        protocol="openai",
        model_name="stealth/glyph-cluster:free",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        fallback_model_name="recursive/flint-v1.1:free",
        fallback_protocol="openai",
        fallback_input_per_1m=0.10,
        fallback_output_per_1m=0.50,
        batch_only=False,
        essential=True,
    ),
    "8": SeatSpec(
        seat_id="8",
        role_name="Dedicated Sandbox Builder",
        provider="goat",
        protocol="openai",
        model_name="moonshotai/Kimi-K3.1-Pro",
        input_cost_per_1m=0.95,
        output_cost_per_1m=4.00,
        fallback_model_name="zai-org/GLM-5.4",
        fallback_protocol="openai",
        fallback_input_per_1m=1.40,
        fallback_output_per_1m=4.40,
        temperature=1.0,
        batch_only=False,
        essential=True,
    ),
    "pool_fast": SeatSpec(
        seat_id="pool_fast",
        role_name="Contract Worker Data",
        provider="goat",
        protocol="openai",
        model_name="xiaomi/mimo-v2.6-pro",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        fallback_model_name="deepseek/deepseek-v4.1-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=0.15,
        fallback_output_per_1m=0.60,
        pool_models=("xiaomi/mimo-v2.6-pro", "deepseek/deepseek-v4.1-flash"),
        batch_only=False,
        essential=False,
    ),
    "pool_deep": SeatSpec(
        seat_id="pool_deep",
        role_name="Research Scout",
        provider="goat",
        protocol="openai",
        model_name="subquadratic/subq-savant-1.4",
        input_cost_per_1m=1.50,
        output_cost_per_1m=7.50,
        fallback_model_name="google/gemini-3.8-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=1.50,
        fallback_output_per_1m=7.50,
        pool_models=("subquadratic/subq-savant-1.4", "google/gemini-3.8-flash"),
        batch_only=False,
        essential=False,
    ),
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env with test-safe defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""
    database_url: str = "postgresql://postgres:postgres@localhost:5432/aurelia"

    roster_profile: RosterProfile = "canonical"
    goat_api_key: SecretStr | None = None
    goat_base_url: str = "https://api.commandcode.ai/provider/v1"
    goat_enforce_zdr: bool = False

    daily_soft_cap_usd: float = Field(default=2.50, ge=0.0)
    daily_hard_cap_usd: float = Field(default=4.00, ge=0.0)
    founder_error_ceiling_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    system_frozen: bool = False
    langgraph_strict_msgpack: bool = True

    telegram_bot_token: str | None = None
    telegram_founder_chat_id: str | None = None
    telegram_enabled: bool = False
    ist_timezone: str = "Asia/Kolkata"
    luna_max_history_turns: int = Field(default=8, ge=1)
    luna_max_tokens: int = Field(default=4096, ge=256)
    twelvedata_api_key: str = ""


_ROSTER_PROFILES: dict[RosterProfile, dict[str, SeatSpec]] = {
    "canonical": LOCKED_ROSTER,
    "goat_m1": GOAT_M1_ROSTER,
}


def get_active_roster(settings: Settings | None = None) -> dict[str, SeatSpec]:
    """Return the Founder-approved roster dictionary for `settings.roster_profile`."""
    active_settings = settings or get_settings()
    roster = _ROSTER_PROFILES.get(active_settings.roster_profile)
    if roster is None:
        raise ValueError(
            f"Unsupported roster_profile {active_settings.roster_profile!r}; "
            "expected 'canonical' or 'goat_m1'."
        )
    return roster


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
