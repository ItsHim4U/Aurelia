"""True Identity async LLM Router with 60s seats_registry TTL cache & Pixie standby."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from aurelia.config import (
    AURELIA_SEAT_ROSTER,
    CONTEXT_OVERFLOW_THRESHOLD_TOKENS,
    ESCALATION_ELIGIBLE_SEATS,
    ESCALATION_MODEL,
    GOVERNANCE_QUORUM,
    LOCKED_ROSTER,
    SeatSpec,
    Settings,
    get_active_roster,
    normalize_roster_seat_key,
)
from core.seat_memory import format_seat_memory_block, load_active_seat_memories

logger = logging.getLogger(__name__)

DEFAULT_GOAT_BASE_URL = "https://api.commandcode.ai/provider/v1"

DEFAULT_CACHE_TTL_SECONDS = 60.0
DEFAULT_PRIMARY_TIMEOUT_SECONDS = 1.2
DEFAULT_STANDBY_TIMEOUT_SECONDS = 1.2
DEFAULT_MAX_TOKENS = 4096
DEFAULT_LUNA_MAX_TOKENS = 4096

# Approximate per-1M token rates for fast-lane cost estimation when provider omits cost.
_MODEL_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-5.6-luna": (0.10, 0.50),
    "gpt-6-luna": (0.10, 0.50),
    "qwen4-max": (1.50, 4.50),
    "Qwen/Qwen4-Max": (1.50, 4.50),
    "qwen/qwen4-max": (1.50, 4.50),
    "qwen-3.8-max-prime": (0.60, 1.80),
    "Qwen/Qwen3.8-Max-Prime": (0.60, 1.80),
    "gpt-5.6-sol": (2.00, 10.00),
    "claude-sonnet-5.5": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5.5": (0.10, 0.50),
    "kimi-k2.7-code": (0.95, 4.00),
    "moonshotai/Kimi-K2.7-Code": (0.95, 4.00),
    "moonshotai/kimi-k2.7-code": (0.95, 4.00),
    "moonshotai/Kimi-K3.1-Pro": (0.95, 4.00),
    "moonshotai/kimi-k3.1-pro": (0.95, 4.00),
    "deepseek-v4-pro": (0.66, 1.98),
    "deepseek/deepseek-v4-pro": (0.66, 1.98),
    "deepseek-v4-flash": (0.15, 0.50),
    "deepseek/deepseek-v4-flash": (0.15, 0.50),
    "deepseek-v4.1-flash": (0.15, 0.60),
    "deepseek/deepseek-v4.1-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.375, 1.875),
    "google/gemini-3.8-flash": (1.50, 7.50),
    "google/gemini-3.7-flash": (0.375, 1.875),
    "z-ai/glm-5.3-flash": (0.15, 0.50),
    "glm-5.3-flash": (0.15, 0.50),
    "glm-5.3": (1.40, 4.40),
    "zai-org/GLM-5.3": (1.40, 4.40),
    "zai-org/glm-5.3": (1.40, 4.40),
    "GLM-5.4": (1.40, 4.40),
    "glm-5.4": (1.40, 4.40),
    "zai-org/GLM-5.4": (1.40, 4.40),
    "zai-org/glm-5.4": (1.40, 4.40),
    "Kimi K3.1 Pro": (0.95, 4.00),
    "kimi k3.1 pro": (0.95, 4.00),
    "Grok 4.7": (1.40, 4.40),
    "grok 4.7": (1.40, 4.40),
    "xai/grok-4.7": (1.40, 4.40),
    "Glyph Cluster": (0.10, 0.50),
    "glyph cluster": (0.10, 0.50),
    "stealth/glyph-cluster:free": (0.0, 0.0),
    "Flint 1.1": (0.10, 0.50),
    "flint 1.1": (0.10, 0.50),
    "recursive/flint-v1.1:free": (0.0, 0.0),
    "SubQ Savant 1.4": (1.50, 7.50),
    "subq savant 1.4": (1.50, 7.50),
    "subquadratic/subq-savant-1.4": (1.50, 7.50),
    "MiMo V2.6 Pro": (0.15, 0.60),
    "mimo v2.6 pro": (0.15, 0.60),
    "xiaomi/mimo-v2.6-pro": (0.15, 0.60),
}


def estimate_prompt_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate prompt token count (~4 chars/token) for context-overflow routing."""
    total_chars = sum(len(str(msg.get("content") or "")) for msg in messages)
    if total_chars <= 0:
        return 0
    return max(1, total_chars // 4)


_FAST_MODEL_TOKENS = ("flash", "mini", "lite", "luna")


def _resolve_standby_metadata(
    entry: Mapping[str, Any],
    *,
    default_escalation_name: str,
    spec: SeatSpec | None = None,
) -> tuple[str | None, str | None, str | None]:
    standby_model = (
        spec.fallback_model_name if spec is not None else None
    ) or entry.get("standby_model") or entry.get("escalation")
    if spec is not None and spec.fallback_model_name is None:
        standby_model = None
    if not standby_model:
        return None, None, None
    has_dedicated = bool(
        entry.get("standby_model")
        or (
            spec is not None
            and spec.fallback_model_name
            and spec.fallback_model_name != ESCALATION_MODEL
        )
    )
    fallback_name = "Standby" if has_dedicated else default_escalation_name
    standby_name = str(entry.get("standby_name") or fallback_name)
    default_badge = (
        f"[Standby: {standby_model}]"
        if has_dedicated
        else f"[Escalation: {standby_model}]"
    )
    standby_badge = str(entry.get("standby_badge") or default_badge)
    return standby_name, str(standby_model), standby_badge


def build_aurelia_seat_configs(settings: Settings | None = None) -> list[SeatConfig]:
    """Build `SeatConfig` entries strictly from `get_active_roster(settings)` & roster metadata."""
    active_roster = get_active_roster(settings) if settings is not None else LOCKED_ROSTER
    configs: list[SeatConfig] = []
    for raw_key, entry in AURELIA_SEAT_ROSTER.items():
        seat_id = raw_key.lstrip("#") if raw_key.startswith("#") else raw_key
        spec = active_roster.get(seat_id)
        primary_model = spec.model_name if spec is not None else str(entry["model"])
        role = spec.role_name if spec is not None and spec.seat_id != "+1" else str(entry["role"])
        default_esc = "Escalation" if spec is not None else str(entry.get("name") or raw_key)
        standby_name, standby_model, standby_badge = _resolve_standby_metadata(
            entry,
            default_escalation_name=default_esc,
            spec=spec,
        )
        default_pod = "governance" if raw_key in {"#0", "#1", "#3"} else "operations"
        configs.append(
            SeatConfig(
                seat_id=seat_id,
                role=role,
                pod=str(entry.get("pod") or _SEAT_POD_MAP.get(raw_key, default_pod)),
                primary_name=str(entry.get("name") or raw_key),
                primary_model=primary_model,
                standby_name=standby_name,
                standby_model=standby_model,
                standby_badge=standby_badge,
                daily_cap_usd=float(
                    entry.get("daily_cap_usd")
                    if entry.get("daily_cap_usd") is not None
                    else _SEAT_DAILY_CAPS.get(raw_key, 0.50 if raw_key == "#1" else 0.25)
                ),
                is_active=True,
            )
        )
    return configs


def _strip_python_prefix(model_id: str) -> str:
    """Strip leading `python+` prefix from hybrid seat model IDs before LLM invocation."""
    return model_id.removeprefix("python+")


def _is_reasoning_model(model_id: str) -> bool:
    """Return True for reasoning/thinking models that emit `reasoning_content` tokens."""
    lowered = (model_id or "").strip().lower()
    if not lowered or any(tok in lowered for tok in ("flash", "mini", "lite", "flint")):
        return False
    return any(
        token in lowered
        for token in (
            "deepseek-v4-pro",
            "glm-5.3",
            "glm-5.4",
            "qwen3.8-max",
            "qwen-3.8-max",
            "qwen4-max",
            "kimi-k3",
            "kimi k3",
            "grok-4.7",
            "grok 4.7",
            "subq",
            "thinking",
            "reason",
        )
    )


def _build_request_timeout(model_id: str) -> httpx.Timeout:
    """Return an httpx.Timeout tailored to fast vs. heavy reasoning models."""
    lowered = model_id.lower()
    is_fast = any(token in lowered for token in _FAST_MODEL_TOKENS)
    read_timeout = 25.0 if is_fast else 45.0
    return httpx.Timeout(connect=5.0, read=read_timeout, write=10.0, pool=5.0)


@dataclass(frozen=True, slots=True)
class SeatConfig:
    """Seat configuration loaded from `seats_registry`."""

    seat_id: str
    role: str
    pod: str
    primary_name: str
    primary_model: str
    standby_name: str | None = None
    standby_model: str | None = None
    standby_badge: str | None = None
    daily_cap_usd: float = 0.25
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class SeatResponse:
    """Normalized True Identity response returned by `SeatRouter.invoke_seat`."""

    text: str
    seat_id: str
    persona_name: str
    model_id: str
    is_standby: bool
    badge: str
    latency_ms: int
    cost_usd: float
    tool_calls: list[dict[str, Any]] | None = None


_SEAT_POD_MAP: dict[str, str] = {
    "#0": "sovereign",
    "+1": "front_office",
    "#1": "architecture",
    "#2": "quant",
    "#3": "engineering",
    "#4": "quant",
    "#5": "quant",
    "#6": "qa",
    "#7": "ops",
    "#8": "engineering",
    "pool_fast": "pool",
    "pool_deep": "pool",
}

_SEAT_DAILY_CAPS: dict[str, float] = {
    "#0": 0.0,
    "+1": 0.25,
    "#1": 0.50,
    "#2": 0.40,
    "#3": 1.30,
    "#4": 1.30,
    "#5": 1.30,
    "#6": 0.40,
    "#7": 0.10,
    "#8": 1.30,
    "pool_fast": 0.25,
    "pool_deep": 0.50,
}


def get_runtime_seat_binding(
    seat_id: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Return authoritative runtime binding from `get_active_roster` & `AURELIA_SEAT_ROSTER`."""
    normalized = normalize_roster_seat_key(seat_id)
    if normalized not in AURELIA_SEAT_ROSTER:
        raise KeyError(f"Seat {seat_id!r} not found in AURELIA_SEAT_ROSTER.")
    entry = AURELIA_SEAT_ROSTER[normalized]
    db_seat_id = normalized.lstrip("#") if normalized.startswith("#") else normalized
    active_roster = get_active_roster(settings) if settings is not None else LOCKED_ROSTER
    spec = active_roster.get(db_seat_id)
    model_name = spec.model_name if spec is not None else entry["model"]
    fallback_model = spec.fallback_model_name if spec is not None else entry.get("escalation")
    return {
        "seat_id": normalized,
        "name": entry.get("name", normalized),
        "role": entry["role"],
        "model": model_name,
        "fallback_model": fallback_model,
        "escalation": fallback_model or entry.get("escalation"),
        "vote_weight": int(entry.get("vote_weight", 0)),
        "governance_quorum": dict(GOVERNANCE_QUORUM),
    }


def sync_seats_registry(db_pool: Any, settings: Settings | None = None) -> int:
    """Idempotently sync `seats_registry` rows in Postgres to match `get_active_roster`."""
    if db_pool is None:
        return 0
    active_roster = get_active_roster(settings) if settings is not None else LOCKED_ROSTER
    upsert_sql = """
        INSERT INTO seats_registry (
            seat_id, role, pod, primary_name, primary_model,
            standby_name, standby_model, standby_badge,
            daily_cap_usd, is_active, updated_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, NOW())
        ON CONFLICT (seat_id) DO UPDATE SET
            role = EXCLUDED.role,
            pod = EXCLUDED.pod,
            primary_name = EXCLUDED.primary_name,
            primary_model = EXCLUDED.primary_model,
            standby_name = EXCLUDED.standby_name,
            standby_model = EXCLUDED.standby_model,
            standby_badge = EXCLUDED.standby_badge,
            daily_cap_usd = EXCLUDED.daily_cap_usd,
            is_active = TRUE,
            updated_at = NOW()
    """
    synced = 0
    with db_pool.connection() as conn:
        for roster_key, entry in AURELIA_SEAT_ROSTER.items():
            db_seat_id = roster_key.lstrip("#") if roster_key.startswith("#") else roster_key
            spec = active_roster.get(db_seat_id)
            primary_model = spec.model_name if spec is not None else str(entry["model"])
            standby_name, standby_model, standby_badge = _resolve_standby_metadata(
                entry,
                default_escalation_name="Escalation",
                spec=spec,
            )
            conn.execute(
                upsert_sql,
                (
                    db_seat_id,
                    str(entry["role"]),
                    _SEAT_POD_MAP.get(roster_key, "core"),
                    str(entry.get("name", roster_key)),
                    primary_model,
                    standby_name,
                    standby_model,
                    standby_badge,
                    float(_SEAT_DAILY_CAPS.get(roster_key, 0.25)),
                ),
            )
            synced += 1
    return synced


def build_standby_system_guard(
    *,
    standby_name: str,
    primary_name: str,
    role: str,
) -> str:
    """Strict system-prompt guard enforcing True Identity on standby models."""
    return (
        f"IDENTITY GUARD: You are {standby_name} (standby {role}), NOT {primary_name}. "
        f"Respond concisely as {standby_name}, never claim to be {primary_name}, "
        f"and never sign off as {primary_name}."
    )


def _estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = (
        _MODEL_RATES_PER_1M.get(model_id)
        or _MODEL_RATES_PER_1M.get(model_id.lower())
        or (0.15, 0.50)
    )
    return round(
        (max(0, input_tokens) / 1_000_000.0) * in_rate
        + (max(0, output_tokens) / 1_000_000.0) * out_rate,
        6,
    )


class SeatRouter:
    """Async True Identity router with 60s `seats_registry` TTL cache & Pixie fallback."""

    def __init__(
        self,
        *,
        db_pool: Any | None = None,
        settings: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
        seat_loader: Callable[[], Sequence[SeatConfig] | Awaitable[Sequence[SeatConfig]]]
        | None = None,
        spend_loader: Callable[[str], float | Awaitable[float]] | None = None,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        primary_timeout_seconds: float = DEFAULT_PRIMARY_TIMEOUT_SECONDS,
        standby_timeout_seconds: float = DEFAULT_STANDBY_TIMEOUT_SECONDS,
        api_base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.db_pool = db_pool
        self.settings = settings
        self._http_client = http_client
        self._owns_client = http_client is None
        self._seat_loader = seat_loader
        self._spend_loader = spend_loader
        self._cache_ttl_seconds = float(cache_ttl_seconds)
        self._primary_timeout_seconds = float(primary_timeout_seconds)
        self._standby_timeout_seconds = float(standby_timeout_seconds)
        base_url = api_base_url or (
            getattr(settings, "goat_base_url", None) if settings is not None else None
        ) or os.getenv("GOAT_BASE_URL", DEFAULT_GOAT_BASE_URL)
        self._api_base_url = str(base_url).rstrip("/")
        if api_key is not None:
            self._api_key = api_key.strip()
        elif settings is not None and getattr(settings, "goat_api_key", None) is not None:
            self._api_key = settings.goat_api_key.get_secret_value().strip()
        elif settings is not None:
            self._api_key = str(getattr(settings, "openai_api_key", "") or "").strip()
        else:
            self._api_key = (
                os.getenv("GOAT_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
            ).strip()
        self._enforce_zdr = bool(
            getattr(settings, "goat_enforce_zdr", False)
            if settings is not None
            else os.getenv("GOAT_ENFORCE_ZDR", "").strip().lower() in {"1", "true", "yes"}
        )

        self._seat_cache: dict[str, SeatConfig] = {}
        self._cache_loaded_at: float | None = None

    async def aclose(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=max(self._primary_timeout_seconds, self._standby_timeout_seconds)
            )
        return self._http_client

    def _overlay_active_roster(self, cfg: SeatConfig) -> SeatConfig:
        """Strictly resolve primary and fallback models from `get_active_roster()`."""
        active_roster = get_active_roster(self.settings)
        spec = active_roster.get(cfg.seat_id)
        if spec is None:
            return cfg
        standby_model = spec.fallback_model_name
        if standby_model:
            has_dedicated = standby_model != ESCALATION_MODEL
            standby_name = cfg.standby_name or ("Standby" if has_dedicated else "Escalation")
            standby_badge = (
                f"[Standby: {standby_name}]"
                if has_dedicated and cfg.standby_name
                else (
                    f"[Standby: {standby_model}]"
                    if has_dedicated
                    else f"[Escalation: {standby_model}]"
                )
            )
        else:
            standby_name = None
            standby_badge = None
        return SeatConfig(
            seat_id=cfg.seat_id,
            role=cfg.role,
            pod=cfg.pod,
            primary_name=cfg.primary_name,
            primary_model=spec.model_name,
            standby_name=standby_name,
            standby_model=standby_model,
            standby_badge=standby_badge,
            daily_cap_usd=cfg.daily_cap_usd,
            is_active=cfg.is_active,
        )

    async def _load_seats_from_source(self) -> dict[str, SeatConfig]:
        if self._seat_loader is not None:
            loaded = self._seat_loader()
            if hasattr(loaded, "__await__"):
                loaded = await loaded  # type: ignore[misc]
            return {cfg.seat_id: cfg for cfg in loaded if cfg.is_active}

        if self.db_pool is not None:
            sql = """
                SELECT seat_id, role, pod, primary_name, primary_model,
                       standby_name, standby_model, standby_badge,
                       daily_cap_usd, is_active
                FROM seats_registry
                WHERE is_active = TRUE
            """
            with self.db_pool.connection() as conn:
                rows = conn.execute(sql).fetchall()
            configs: dict[str, SeatConfig] = {}
            for row in rows or []:
                cfg = SeatConfig(
                    seat_id=str(row[0]),
                    role=str(row[1]),
                    pod=str(row[2]),
                    primary_name=str(row[3]),
                    primary_model=str(row[4]),
                    standby_name=str(row[5]) if row[5] is not None else None,
                    standby_model=str(row[6]) if row[6] is not None else None,
                    standby_badge=str(row[7]) if row[7] is not None else None,
                    daily_cap_usd=float(row[8] or 0.0),
                    is_active=bool(row[9]),
                )
                configs[cfg.seat_id] = self._overlay_active_roster(cfg)
            if configs:
                return configs
            # If seats_registry table returned 0 rows but settings exist, seed from active roster
            if self.settings is not None:
                return {
                    cfg.seat_id: cfg
                    for cfg in build_aurelia_seat_configs(self.settings)
                    if cfg.is_active
                }

        raise RuntimeError(
            "seats_registry is unavailable or empty; "
            "configure db_pool or seat_loader as the single source of truth."
        )

    async def get_seat_config(self, seat_id: str) -> SeatConfig:
        now = time.monotonic()
        if (
            self._cache_loaded_at is None
            or (now - self._cache_loaded_at) >= self._cache_ttl_seconds
            or not self._seat_cache
        ):
            self._seat_cache = await self._load_seats_from_source()
            self._cache_loaded_at = now

        if seat_id not in self._seat_cache:
            raise KeyError(f"Seat {seat_id!r} not found or inactive in seats_registry.")
        return self._seat_cache[seat_id]

    async def get_today_seat_spend(self, seat_id: str) -> float:
        if self._spend_loader is not None:
            val = self._spend_loader(seat_id)
            if hasattr(val, "__await__"):
                val = await val  # type: ignore[misc]
            return float(val or 0.0)

        if self.db_pool is not None and seat_id in {"+1", "1"}:
            table_name = "luna_chat_log" if seat_id == "+1" else "nova_audits"
            sql = f"""
                SELECT COALESCE(SUM(cost_usd), 0)
                FROM {table_name}
                WHERE (created_at AT TIME ZONE 'Asia/Kolkata')::date
                    = (NOW() AT TIME ZONE 'Asia/Kolkata')::date
            """
            with self.db_pool.connection() as conn:
                row = conn.execute(sql).fetchone()
            if not row:
                return 0.0
            val = next(iter(row.values())) if isinstance(row, Mapping) else row[0]
            return float(val or 0.0)

        return 0.0

    async def _call_chat_completions(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[str, float, list[dict[str, Any]] | None]:
        del timeout_seconds  # Per-model httpx.Timeout is used below.
        client = self._get_client()
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if self._enforce_zdr:
            headers["x-cmd-zdr"] = "1"

        effective_max_tokens = DEFAULT_MAX_TOKENS if max_tokens is None else int(max_tokens)
        if "luna" in model_id.lower() and max_tokens is None:
            effective_max_tokens = int(
                getattr(self.settings, "luna_max_tokens", DEFAULT_LUNA_MAX_TOKENS)
                if self.settings is not None
                else DEFAULT_LUNA_MAX_TOKENS
            )
        if _is_reasoning_model(model_id):
            effective_max_tokens = max(DEFAULT_MAX_TOKENS, effective_max_tokens)

        temperature = 1.0 if "kimi-k" in model_id.lower() else 0.2
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": temperature,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        elif "luna" in model_id.lower():
            payload["reasoning_effort"] = "medium"
        elif _is_reasoning_model(model_id):
            payload["reasoning_effort"] = "low"
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        response = await client.post(
            f"{self._api_base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=_build_request_timeout(model_id),
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        content = ""
        reasoning_content = ""
        finish_reason: str | None = None
        tool_calls: list[dict[str, Any]] | None = None
        if choices and isinstance(choices[0], Mapping):
            raw_finish = choices[0].get("finish_reason")
            finish_reason = str(raw_finish) if raw_finish is not None else None
            msg = choices[0].get("message") or {}
            if isinstance(msg, Mapping):
                content = str(msg.get("content") or "").strip()
                reasoning_content = str(msg.get("reasoning_content") or "").strip()
                raw_tool_calls = msg.get("tool_calls")
                if isinstance(raw_tool_calls, list) and raw_tool_calls:
                    tool_calls = [dict(tc) for tc in raw_tool_calls if isinstance(tc, Mapping)]

        usage = data.get("usage") if isinstance(data, Mapping) else None
        if isinstance(usage, Mapping):
            prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            completion_tokens = int(
                usage.get("completion_tokens") or usage.get("output_tokens") or 0
            )
            explicit_cost = usage.get("cost_usd")
            cost_usd = (
                float(explicit_cost)
                if explicit_cost is not None
                else _estimate_cost_usd(model_id, prompt_tokens, completion_tokens)
            )
        else:
            cost_usd = 0.0

        if not content and not tool_calls and (reasoning_content or finish_reason == "length"):
            logger.warning(
                "Empty content returned by model %s (finish_reason=%r, max_tokens=%d, "
                "reasoning_chars=%d, usage=%s)",
                model_id,
                finish_reason,
                effective_max_tokens,
                len(reasoning_content),
                dict(usage) if isinstance(usage, Mapping) else {},
            )

        return content, cost_usd, tool_calls

    async def invoke_seat(
        self,
        seat_id: str,
        messages: list[dict[str, Any]],
        force_standby: bool = False,
        *,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        estimated_tokens: int | None = None,
        reasoning_effort: str | None = None,
        department: str | None = None,
    ) -> SeatResponse:
        """Invoke a seat with identity enforcement, memory injection, escalation, and failover."""
        if max_tokens is not None:
            max_tokens = max(DEFAULT_MAX_TOKENS, int(max_tokens))

        seat = await self.get_seat_config(seat_id)
        use_standby = bool(force_standby)
        try:
            normalized_seat = normalize_roster_seat_key(seat.seat_id)
        except KeyError:
            normalized_seat = str(seat.seat_id)

        effective_messages = list(messages)
        if self.db_pool is not None:
            memories = load_active_seat_memories(
                self.db_pool,
                seat_id=seat.seat_id,
                department=department,
                limit=8,
            )
            mem_block = format_seat_memory_block(memories)
            if mem_block:
                effective_messages = [
                    {"role": "system", "content": mem_block},
                    *effective_messages,
                ]

        if not use_standby and seat_id in {"+1", "1"}:
            daily_spend = await self.get_today_seat_spend(seat_id)
            if daily_spend >= seat.daily_cap_usd:
                logger.info(
                    "Seat %s daily cap reached ($%.4f >= $%.4f); routing to standby %s.",
                    seat_id,
                    daily_spend,
                    seat.daily_cap_usd,
                    seat.standby_name,
                )
                use_standby = True

        start = time.perf_counter()
        primary_model = _strip_python_prefix(seat.primary_model)
        ctx_tokens = (
            estimate_prompt_tokens(effective_messages)
            if estimated_tokens is None
            else int(estimated_tokens)
        )

        # Context-overflow escalation: #3 Sylvie (gpt-5.6-sol) > 250K tokens -> claude-sonnet-5.5
        if (
            not use_standby
            and (normalized_seat == "#3" or primary_model == "gpt-5.6-sol")
            and ctx_tokens > CONTEXT_OVERFLOW_THRESHOLD_TOKENS
        ):
            logger.warning(
                "Seat %s estimated context (%d tokens) exceeds %d; escalating to %s.",
                seat.seat_id,
                ctx_tokens,
                CONTEXT_OVERFLOW_THRESHOLD_TOKENS,
                ESCALATION_MODEL,
            )
            text, cost_usd, tool_calls = await self._call_chat_completions(
                model_id=ESCALATION_MODEL,
                messages=list(effective_messages),
                timeout_seconds=self._standby_timeout_seconds,
                max_tokens=max_tokens,
                tools=tools,
                reasoning_effort=reasoning_effort,
            )
            latency_ms = max(1, int((time.perf_counter() - start) * 1000))
            return SeatResponse(
                text=text,
                seat_id=seat.seat_id,
                persona_name=seat.primary_name,
                model_id=ESCALATION_MODEL,
                is_standby=True,
                badge=f"[Escalation: {ESCALATION_MODEL}]",
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                tool_calls=tool_calls,
            )

        escalation_fallback = (
            ESCALATION_MODEL if normalized_seat in ESCALATION_ELIGIBLE_SEATS else None
        )
        effective_standby_model = seat.standby_model or escalation_fallback

        if not use_standby:
            try:
                text, cost_usd, tool_calls = await self._call_chat_completions(
                    model_id=primary_model,
                    messages=list(effective_messages),
                    timeout_seconds=self._primary_timeout_seconds,
                    max_tokens=max_tokens,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                )
                latency_ms = max(1, int((time.perf_counter() - start) * 1000))
                return SeatResponse(
                    text=text,
                    seat_id=seat.seat_id,
                    persona_name=seat.primary_name,
                    model_id=primary_model,
                    is_standby=False,
                    badge="",
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    tool_calls=tool_calls,
                )
            except httpx.HTTPStatusError as exc:
                response_text = exc.response.text if exc.response is not None else ""
                status_code = exc.response.status_code if exc.response is not None else "unknown"
                logger.warning(
                    "Primary seat %s (%s) returned HTTP %s: %s",
                    seat.seat_id,
                    primary_model,
                    status_code,
                    response_text,
                )
                if not effective_standby_model:
                    raise
                logger.warning(
                    "Failing over seat %s to standby/escalation %s (%s).",
                    seat.seat_id,
                    seat.standby_name or "Escalation",
                    effective_standby_model,
                )
            except (httpx.TimeoutException, httpx.HTTPError, TimeoutError) as exc:
                if not effective_standby_model:
                    raise
                logger.warning(
                    "Primary seat %s (%s) failed (%s: %s); failing over to %s (%s).",
                    seat.seat_id,
                    primary_model,
                    type(exc).__name__,
                    str(exc),
                    seat.standby_name or "Escalation",
                    effective_standby_model,
                )

        if not effective_standby_model:
            raise RuntimeError(f"Seat {seat.seat_id!r} has no standby_model configured.")

        standby_model = _strip_python_prefix(effective_standby_model)
        standby_name = seat.standby_name or (
            seat.primary_name if escalation_fallback else "Pixie"
        )
        badge = seat.standby_badge or (
            f"[Escalation: {standby_model}]"
            if escalation_fallback and not seat.standby_model
            else f"[Standby: {standby_name}]"
        )
        guard_msg = {
            "role": "system",
            "content": build_standby_system_guard(
                standby_name=standby_name,
                primary_name=seat.primary_name,
                role=seat.role,
            ),
        }
        standby_messages = [guard_msg, *effective_messages]

        standby_start = time.perf_counter()
        text, cost_usd, tool_calls = await self._call_chat_completions(
            model_id=standby_model,
            messages=standby_messages,
            timeout_seconds=self._standby_timeout_seconds,
            max_tokens=max_tokens,
            tools=tools,
            reasoning_effort=reasoning_effort,
        )
        latency_ms = max(1, int((time.perf_counter() - standby_start) * 1000))
        return SeatResponse(
            text=text,
            seat_id=seat.seat_id,
            persona_name=standby_name,
            model_id=standby_model,
            is_standby=True,
            badge=badge,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            tool_calls=tool_calls,
        )
