"""Locked 7+1 roster specifications (canonical & goat_m1) and runtime configuration."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ProtocolName = Literal["openai", "anthropic", "google"]
ProviderName = Literal["openai", "anthropic", "google", "goat"]
RosterProfile = Literal["canonical", "goat_m1"]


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
        role_name="CEO",
        provider="google",
        model_name="gemini-4-carbon",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "2": SeatSpec(
        seat_id="2",
        role_name="Strategy, Learning & Career",
        provider="google",
        model_name="gemini-4-hydrogen",
        input_cost_per_1m=1.50,
        output_cost_per_1m=7.50,
        batch_only=False,
        essential=True,
    ),
    "3": SeatSpec(
        seat_id="3",
        role_name="GitHub & Pipeline Ops",
        provider="anthropic",
        model_name="claude-sonnet-5-5",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "4": SeatSpec(
        seat_id="4",
        role_name="XAU Desk Lead",
        provider="openai",
        model_name="gpt-6.2-sol",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "5": SeatSpec(
        seat_id="5",
        role_name="XAU Backtest 1:4/1:5",
        provider="google",
        model_name="gemini-3.8-flash",
        input_cost_per_1m=0.375,
        output_cost_per_1m=1.875,
        batch_only=True,
        essential=False,
    ),
    "6": SeatSpec(
        seat_id="6",
        role_name="QA & Compliance Auditor",
        provider="google",
        model_name="gemini-4-carbon",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        batch_only=False,
        essential=True,
    ),
    "7": SeatSpec(
        seat_id="7",
        role_name="Ops & Telemetry Clerk",
        provider="anthropic",
        model_name="claude-haiku-5-5",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        batch_only=False,
        essential=True,
    ),
    "pool_fast": SeatSpec(
        seat_id="pool_fast",
        role_name="Contract Worker Data",
        provider="openai",
        model_name="gpt-6-luna",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        batch_only=False,
        essential=False,
    ),
    "pool_deep": SeatSpec(
        seat_id="pool_deep",
        role_name="Contract Worker Research",
        provider="google",
        model_name="gemini-3.8-flash",
        input_cost_per_1m=0.75,
        output_cost_per_1m=3.75,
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
        fallback_model_name="z-ai/glm-5.3-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=0.15,
        fallback_output_per_1m=0.50,
        batch_only=False,
        essential=True,
    ),
    "1": SeatSpec(
        seat_id="1",
        role_name="CEO",
        provider="goat",
        protocol="openai",
        model_name="Qwen/Qwen3.8-Max-Prime",
        input_cost_per_1m=4.00,
        output_cost_per_1m=12.00,
        fallback_model_name="deepseek/deepseek-v4-pro",
        fallback_protocol="openai",
        fallback_input_per_1m=0.66,
        fallback_output_per_1m=1.98,
        batch_only=False,
        essential=True,
    ),
    "2": SeatSpec(
        seat_id="2",
        role_name="Strategy, Learning & Career",
        provider="goat",
        protocol="openai",
        model_name="Qwen/Qwen4-Max",
        input_cost_per_1m=1.50,
        output_cost_per_1m=4.50,
        fallback_model_name="Qwen/Qwen3.8-27B",
        fallback_protocol="openai",
        fallback_input_per_1m=0.40,
        fallback_output_per_1m=3.00,
        batch_only=False,
        essential=True,
    ),
    "3": SeatSpec(
        seat_id="3",
        role_name="GitHub & Pipeline Ops",
        provider="goat",
        protocol="anthropic",
        model_name="claude-sonnet-5-5",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        fallback_model_name="moonshotai/Kimi-K2.7-Code",
        fallback_protocol="openai",
        fallback_input_per_1m=0.95,
        fallback_output_per_1m=4.00,
        batch_only=False,
        essential=True,
    ),
    "4": SeatSpec(
        seat_id="4",
        role_name="XAU Desk Lead",
        provider="goat",
        protocol="openai",
        model_name="deepseek/deepseek-v4-pro",
        input_cost_per_1m=0.66,
        output_cost_per_1m=1.98,
        fallback_model_name="deepseek/deepseek-v4.1-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=0.15,
        fallback_output_per_1m=0.60,
        batch_only=False,
        essential=True,
    ),
    "5": SeatSpec(
        seat_id="5",
        role_name="XAU Backtest 1:4/1:5",
        provider="goat",
        protocol="openai",
        model_name="google/gemini-3.8-flash",
        input_cost_per_1m=1.50,
        output_cost_per_1m=7.50,
        fallback_model_name="inclusionai/ling-3.1-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=0.30,
        fallback_output_per_1m=0.90,
        batch_only=True,
        essential=False,
    ),
    "6": SeatSpec(
        seat_id="6",
        role_name="QA & Compliance Auditor",
        provider="goat",
        protocol="openai",
        model_name="moonshotai/Kimi-K3.1-Pro",
        input_cost_per_1m=2.00,
        output_cost_per_1m=10.00,
        fallback_model_name="zai-org/GLM-5.3",
        fallback_protocol="openai",
        fallback_input_per_1m=1.40,
        fallback_output_per_1m=4.40,
        batch_only=False,
        essential=True,
    ),
    "7": SeatSpec(
        seat_id="7",
        role_name="Ops & Telemetry Clerk",
        provider="goat",
        protocol="anthropic",
        model_name="claude-haiku-5-5",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.50,
        fallback_model_name="tencent/hy3-paid",
        fallback_protocol="openai",
        fallback_input_per_1m=0.14,
        fallback_output_per_1m=0.58,
        batch_only=False,
        essential=True,
    ),
    "pool_fast": SeatSpec(
        seat_id="pool_fast",
        role_name="Contract Worker Data",
        provider="goat",
        protocol="openai",
        model_name="deepseek/deepseek-v4.1-flash",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        fallback_model_name="z-ai/glm-5.3-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=0.15,
        fallback_output_per_1m=0.50,
        batch_only=False,
        essential=False,
    ),
    "pool_deep": SeatSpec(
        seat_id="pool_deep",
        role_name="Research Scout",
        provider="goat",
        protocol="openai",
        model_name="google/gemini-3.8-flash",
        input_cost_per_1m=1.50,
        output_cost_per_1m=7.50,
        fallback_model_name="z-ai/glm-5.3-flash",
        fallback_protocol="openai",
        fallback_input_per_1m=0.15,
        fallback_output_per_1m=0.50,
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
