"""Seat-to-provider dual-protocol model routing, fallback execution, and spend middleware."""

import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
from uuid import UUID

import anthropic
import httpx
import openai
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from aurelia.config import (
    CONTEXT_OVERFLOW_THRESHOLD_TOKENS,
    ESCALATION_MODEL,
    ProtocolName,
    SeatSpec,
    Settings,
    get_active_roster,
    get_settings,
)
from aurelia.ledger import (
    LedgerRepository,
    SpendEntry,
    calculate_call_cost,
    check_spend_gate,
)

FALLBACK_HTTP_STATUS_CODES: frozenset[int] = frozenset(
    {402, 403, 408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
)
DEFAULT_MODEL_TIMEOUT_SECONDS = 60.0
DEFAULT_MODEL_MAX_RETRIES = 0
DEFAULT_LUNA_MAX_TOKENS = 4096

_STATUS_CODE_MESSAGE_RE = re.compile(
    r"(?:"
    r"\b(?:error\s+code|status(?:\s+code)?|http(?:/\d(?:\.\d)?)?)\s*[:=]?\s*"
    r"|\b(?:server|client)\s+error\s+'?"
    r")([45]\d{2})\b",
    re.IGNORECASE,
)


class SpendGateBlockedError(RuntimeError):
    """Raised before model invocation when the spend or freeze gate blocks execution."""

    def __init__(self, seat_key: str, decision: str, daily_spend_usd: float) -> None:
        self.seat_key = seat_key
        self.decision = decision
        self.daily_spend_usd = daily_spend_usd
        super().__init__(
            f"Spend gate blocked seat {seat_key!r} (decision={decision}, "
            f"daily_spend_usd={daily_spend_usd:.6f})"
        )


class BatchOnlySeatError(ValueError):
    """Raised when a batch-only seat (e.g. Seat #5) is invoked outside batch mode."""

    def __init__(self, seat_key: str) -> None:
        self.seat_key = seat_key
        super().__init__(
            f"Seat {seat_key!r} is strictly batch_only=True and requires is_batch=True."
        )


def _build_chat_anthropic(
    model_name: str,
    api_key: str,
    *,
    placeholder_key: str,
    base_url: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_MODEL_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MODEL_MAX_RETRIES,
) -> ChatAnthropic:
    """Instantiate `ChatAnthropic` with a stripped, non-empty credential.

    Passing an explicit non-empty `api_key` (and `auth_token=None` when supported by the
    installed `ChatAnthropic` schema) prevents the Anthropic SDK from reading an empty or
    whitespace `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_API_KEY` env var or emitting an invalid
    `Authorization: Bearer ` header.
    """
    cleaned_key = api_key.strip() or placeholder_key
    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": cleaned_key,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if "auth_token" in getattr(ChatAnthropic, "model_fields", {}):
        kwargs["auth_token"] = None
    if base_url is not None:
        kwargs["base_url"] = base_url
    if default_headers:
        kwargs["default_headers"] = default_headers
    return ChatAnthropic(**kwargs)


def _build_chat_openai(
    model_name: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_MODEL_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MODEL_MAX_RETRIES,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> ChatOpenAI:
    """Instantiate `ChatOpenAI` with an explicit default request timeout and zero SDK retries."""
    kwargs: dict[str, Any] = {
        "model": model_name,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if base_url is not None:
        kwargs["base_url"] = base_url
    if default_headers:
        kwargs["default_headers"] = default_headers
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatOpenAI(**kwargs)


def _build_goat_model(
    model_name: str,
    protocol: ProtocolName | None,
    settings: Settings,
    seat_id: str,
    *,
    temperature: float | None = None,
) -> ChatOpenAI | ChatAnthropic:
    """Instantiate a dual-protocol GOAT client targeting Command Code Provider API."""
    goat_key = (
        settings.goat_api_key.get_secret_value().strip()
        if settings.goat_api_key is not None
        else ""
    )
    # Placeholder prevents openai SDK MissingCredentials error during offline construction
    # and avoids falling back to unrelated OPENAI_API_KEY env credentials.
    api_key = goat_key or "goat-api-key-not-configured"
    headers = {"x-cmd-zdr": "1"} if settings.goat_enforce_zdr else None
    normalized_base = settings.goat_base_url.rstrip("/")

    if protocol == "anthropic":
        return _build_chat_anthropic(
            model_name,
            api_key,
            placeholder_key="goat-api-key-not-configured",
            base_url=normalized_base.removesuffix("/v1"),
            default_headers=headers,
        )

    if protocol == "openai":
        is_luna = seat_id == "+1" or "luna" in model_name.lower()
        luna_max_tokens = int(getattr(settings, "luna_max_tokens", DEFAULT_LUNA_MAX_TOKENS))
        effective_temp = (
            1.0
            if (temperature is None and "kimi-k" in model_name.lower())
            else temperature
        )
        return _build_chat_openai(
            model_name,
            api_key=api_key,
            base_url=normalized_base,
            default_headers=headers,
            reasoning_effort="medium" if is_luna else None,
            max_tokens=luna_max_tokens if is_luna else None,
            temperature=effective_temp,
        )

    raise ValueError(f"Unsupported GOAT protocol {protocol!r} for seat {seat_id!r}")


def build_seat_model(
    spec: SeatSpec,
    settings: Settings,
) -> ChatOpenAI | ChatAnthropic | ChatGoogleGenerativeAI:
    """Instantiate the locked LangChain chat model client for a roster seat."""
    if spec.provider == "goat":
        return _build_goat_model(
            spec.model_name,
            spec.protocol,
            settings,
            spec.seat_id,
            temperature=spec.temperature,
        )

    if spec.provider == "openai":
        is_luna = spec.seat_id == "+1" or "luna" in spec.model_name.lower()
        luna_max_tokens = int(getattr(settings, "luna_max_tokens", DEFAULT_LUNA_MAX_TOKENS))
        effective_temp = (
            1.0
            if (spec.temperature is None and "kimi-k" in spec.model_name.lower())
            else spec.temperature
        )
        return _build_chat_openai(
            spec.model_name,
            api_key=settings.openai_api_key or None,
            reasoning_effort="medium" if is_luna else None,
            max_tokens=luna_max_tokens if is_luna else None,
            temperature=effective_temp,
        )

    if spec.provider == "anthropic":
        return _build_chat_anthropic(
            spec.model_name,
            settings.anthropic_api_key,
            placeholder_key="anthropic-api-key-not-configured",
        )

    if spec.provider == "google":
        kwargs = {"model": spec.model_name}
        if settings.google_api_key:
            kwargs["api_key"] = settings.google_api_key
        return ChatGoogleGenerativeAI(**kwargs)

    raise ValueError(f"Unsupported provider {spec.provider!r} for seat {spec.seat_id!r}")


def build_seat_fallback_model(
    seat_key: str,
    settings: Settings | None = None,
) -> ChatOpenAI | ChatAnthropic | ChatGoogleGenerativeAI:
    """Instantiate the configured fallback LangChain chat model for `seat_key`."""
    active_settings = settings or get_settings()
    roster = get_active_roster(active_settings)
    if seat_key not in roster:
        raise KeyError(f"Unknown seat key: {seat_key!r}")

    spec = roster[seat_key]
    if not spec.fallback_model_name:
        raise ValueError(f"Seat {seat_key!r} does not define a fallback_model_name.")

    if spec.provider == "goat":
        protocol = spec.fallback_protocol or spec.protocol
        return _build_goat_model(spec.fallback_model_name, protocol, active_settings, spec.seat_id)

    fallback_provider = spec.fallback_protocol or spec.provider
    fallback_spec = replace(
        spec,
        provider=fallback_provider,
        model_name=spec.fallback_model_name,
    )
    return build_seat_model(fallback_spec, active_settings)


def _coerce_http_status_code(value: Any) -> int | None:
    """Coerce an int or numeric string into an HTTP status code if valid."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value if 100 <= value <= 599 else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            parsed = int(stripped)
            return parsed if 100 <= parsed <= 599 else None
    return None


def _extract_status_from_body(body: Any) -> int | None:
    if not isinstance(body, Mapping):
        return None
    for key in ("status_code", "status", "code"):
        parsed = _coerce_http_status_code(body.get(key))
        if parsed is not None:
            return parsed
    nested = body.get("error")
    if isinstance(nested, Mapping):
        for key in ("status_code", "status", "code"):
            parsed = _coerce_http_status_code(nested.get(key))
            if parsed is not None:
                return parsed
    return None


def _extract_http_status_code(exc: BaseException) -> int | None:
    """Walk an exception chain to extract an HTTP status code from attributes, body, or text."""
    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    while queue:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))

        for attr in ("status_code", "code", "http_status"):
            parsed = _coerce_http_status_code(getattr(current, attr, None))
            if parsed is not None:
                return parsed

        response = getattr(current, "response", None)
        if response is not None:
            for attr in ("status_code", "status"):
                parsed = _coerce_http_status_code(getattr(response, attr, None))
                if parsed is not None:
                    return parsed

        body_code = _extract_status_from_body(getattr(current, "body", None))
        if body_code is not None:
            return body_code

        for text_candidate in (getattr(current, "message", None), str(current)):
            if isinstance(text_candidate, str) and text_candidate:
                match = _STATUS_CODE_MESSAGE_RE.search(text_candidate)
                if match:
                    return int(match.group(1))

        for linked in (current.__cause__, current.__context__):
            if linked is not None and id(linked) not in seen:
                queue.append(linked)
        for arg in getattr(current, "args", ()):
            if isinstance(arg, BaseException) and id(arg) not in seen:
                queue.append(arg)
    return None


def is_transient_fallback_error(exc: BaseException) -> bool:
    """Return True when `exc` represents a transient upstream error eligible for fallback."""
    status_code = _extract_http_status_code(exc)
    if status_code in FALLBACK_HTTP_STATUS_CODES:
        return True

    seen: set[int] = set()
    queue: list[BaseException] = [exc]
    while queue:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(
            current,
            (
                httpx.TimeoutException,
                openai.APITimeoutError,
                anthropic.APITimeoutError,
                TimeoutError,
            ),
        ):
            return True
        for linked in (current.__cause__, current.__context__):
            if linked is not None and id(linked) not in seen:
                queue.append(linked)
        for arg in getattr(current, "args", ()):
            if isinstance(arg, BaseException) and id(arg) not in seen:
                queue.append(arg)
    return False


def _call_runnable(model: Any, messages: list[Any]) -> Any:
    return model.invoke(messages) if hasattr(model, "invoke") else model(messages)


def estimate_prompt_tokens(messages: list[Any]) -> int:
    """Estimate prompt token count (~4 chars/token) for context-overflow escalation."""
    total_chars = 0
    for msg in messages:
        if isinstance(msg, Mapping):
            total_chars += len(str(msg.get("content") or ""))
        else:
            total_chars += len(str(getattr(msg, "content", msg) or ""))
    if total_chars <= 0:
        return 0
    return max(1, total_chars // 4)


def invoke_with_seat_fallback(
    seat_key: str,
    messages: list[Any],
    settings: Settings | None = None,
    *,
    primary_model: Any | None = None,
    fallback_model: Any | None = None,
    ledger: LedgerRepository | None = None,
    is_batch: bool = False,
    tools: list[dict[str, Any]] | None = None,
    estimated_tokens: int | None = None,
) -> tuple[Any, str, bool]:
    """Invoke a seat's primary model with spend gating and fallback on transient HTTP errors.

    Never bypasses `SpendGateBlockedError` or `BatchOnlySeatError`. Transient HTTP errors
    (402, 403, 408, 429, 500, 502, 503, 504, and Cloudflare 520-524) and upstream timeouts
    trigger fallback to the seat's configured backup model.
    Returns `(response, actual_model_name, used_fallback)`.
    """
    active_settings = settings or get_settings()
    roster = get_active_roster(active_settings)
    if seat_key not in roster:
        raise KeyError(f"Unknown seat key: {seat_key!r}")

    spec = roster[seat_key]
    if spec.batch_only and not is_batch:
        raise BatchOnlySeatError(seat_key)

    if ledger is not None:
        is_frozen = ledger.is_system_frozen() or active_settings.system_frozen
        daily_spend = ledger.get_daily_spend_ist()
        decision = check_spend_gate(
            daily_spend_usd=daily_spend,
            soft_cap=active_settings.daily_soft_cap_usd,
            hard_cap=active_settings.daily_hard_cap_usd,
            seat_key=seat_key,
            system_frozen=is_frozen,
            roster=roster,
        )
        if decision == "BLOCK" or (decision == "THROTTLE_POOL" and seat_key.startswith("pool_")):
            raise SpendGateBlockedError(
                seat_key=seat_key,
                decision=decision,
                daily_spend_usd=daily_spend,
            )
    elif active_settings.system_frozen:
        raise SpendGateBlockedError(
            seat_key=seat_key,
            decision="BLOCK",
            daily_spend_usd=0.0,
        )

    ctx_tokens = (
        estimate_prompt_tokens(messages) if estimated_tokens is None else int(estimated_tokens)
    )
    if (
        seat_key.lstrip("#") == "3"
        and spec.model_name == "gpt-5.6-sol"
        and ctx_tokens > CONTEXT_OVERFLOW_THRESHOLD_TOKENS
    ):
        escalation_target = fallback_model or build_seat_fallback_model(seat_key, active_settings)
        active_escalation = (
            escalation_target.bind_tools(tools)
            if tools and hasattr(escalation_target, "bind_tools")
            else escalation_target
        )
        escalation_response = _call_runnable(active_escalation, messages)
        return escalation_response, ESCALATION_MODEL, True

    primary = (
        primary_model if primary_model is not None else build_seat_model(spec, active_settings)
    )
    active_primary = (
        primary.bind_tools(tools)
        if tools and hasattr(primary, "bind_tools")
        else primary
    )
    try:
        response = _call_runnable(active_primary, messages)
        return response, spec.model_name, False
    except (SpendGateBlockedError, BatchOnlySeatError):
        raise
    except Exception as exc:
        if not is_transient_fallback_error(exc) or not spec.fallback_model_name:
            raise
        fallback = (
            fallback_model
            if fallback_model is not None
            else build_seat_fallback_model(seat_key, active_settings)
        )
        active_fallback = (
            fallback.bind_tools(tools)
            if tools and hasattr(fallback, "bind_tools")
            else fallback
        )
        fallback_response = _call_runnable(active_fallback, messages)
        return fallback_response, spec.fallback_model_name, True


def _extract_token_usage(response: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, output_tokens, cached_tokens) from model response metadata."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None and isinstance(response, Mapping):
        usage = response.get("usage_metadata")

    if isinstance(usage, Mapping) and usage:
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        cached_raw = usage.get("cached_tokens")
        if cached_raw is None:
            details = usage.get("input_token_details")
            if isinstance(details, Mapping):
                cached_raw = details.get("cache_read") or details.get("cached_tokens") or 0
            else:
                cached_raw = 0
        cached_tokens = int(cached_raw or 0)
        return input_tokens, output_tokens, cached_tokens

    response_meta = getattr(response, "response_metadata", None)
    if response_meta is None and isinstance(response, Mapping):
        response_meta = response.get("response_metadata")

    if isinstance(response_meta, Mapping):
        token_usage = response_meta.get("token_usage") or response_meta.get("usage")
        if isinstance(token_usage, Mapping):
            input_tokens = int(
                token_usage.get("input_tokens")
                or token_usage.get("prompt_tokens")
                or token_usage.get("prompt_token_count")
                or 0
            )
            output_tokens = int(
                token_usage.get("output_tokens")
                or token_usage.get("completion_tokens")
                or token_usage.get("candidates_token_count")
                or 0
            )
            prompt_details = token_usage.get("prompt_tokens_details")
            cached_raw = (
                token_usage.get("cached_tokens")
                or token_usage.get("cache_read_input_tokens")
                or token_usage.get("cached_content_token_count")
                or (
                    prompt_details.get("cached_tokens")
                    if isinstance(prompt_details, Mapping)
                    else 0
                )
            )
            cached_tokens = int(cached_raw or 0)
            return input_tokens, output_tokens, cached_tokens

    return 0, 0, 0


class SeatModelRouter:
    """Routes active-roster seat invocations through deterministic pre-call spend gates."""

    def __init__(
        self,
        ledger: LedgerRepository,
        settings: Settings | None = None,
        seat_overrides: Mapping[str, Any] | None = None,
        fallback_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.ledger = ledger
        self.settings = settings or get_settings()
        self.roster = get_active_roster(self.settings)
        self._models: dict[str, Any] = {}
        self._fallback_models: dict[str, Any] = {}
        self._run_usage: dict[str, list[dict[str, Any]]] = {}

        if seat_overrides:
            for seat_key, runnable in seat_overrides.items():
                self.register_override(seat_key, runnable)
        if fallback_overrides:
            for seat_key, runnable in fallback_overrides.items():
                self.register_fallback_override(seat_key, runnable)

    def register_override(self, seat_key: str, runnable: Any) -> None:
        """Attach an injectable fake/mock runnable for an existing active-roster seat."""
        if seat_key not in self.roster:
            raise KeyError(f"Unknown seat key: {seat_key!r}")
        self._models[seat_key] = runnable

    def register_fallback_override(self, seat_key: str, runnable: Any) -> None:
        """Attach an injectable fake/mock fallback runnable for an existing active-roster seat."""
        if seat_key not in self.roster:
            raise KeyError(f"Unknown seat key: {seat_key!r}")
        self._fallback_models[seat_key] = runnable

    def get_model(self, seat_key: str) -> Any:
        """Return the configured runnable or provider chat model for `seat_key`."""
        if seat_key not in self.roster:
            raise KeyError(f"Unknown seat key: {seat_key!r}")
        if seat_key not in self._models:
            self._models[seat_key] = build_seat_model(self.roster[seat_key], self.settings)
        return self._models[seat_key]

    def get_fallback_model(self, seat_key: str) -> Any:
        """Return the configured fallback runnable or chat model for `seat_key`."""
        if seat_key not in self.roster:
            raise KeyError(f"Unknown seat key: {seat_key!r}")
        if seat_key not in self._fallback_models:
            self._fallback_models[seat_key] = build_seat_fallback_model(seat_key, self.settings)
        return self._fallback_models[seat_key]

    def get_run_usage(self, run_id: UUID | str) -> list[dict[str, Any]]:
        """Return recorded per-call model attribution entries for `run_id`."""
        return list(self._run_usage.get(str(run_id), []))

    def invoke_seat_with_attribution(
        self,
        seat_key: str,
        messages: list[Any],
        run_id: UUID | str,
        is_batch: bool = False,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, str, bool]:
        """Invoke seat with pre-call spend gates, fallback handling, and exact ledger logging."""
        if seat_key not in self.roster:
            raise KeyError(f"Unknown seat key: {seat_key!r}")

        spec = self.roster[seat_key]
        primary = self.get_model(seat_key)
        fallback_override = self._fallback_models.get(seat_key)

        response, actual_model_name, used_fallback = invoke_with_seat_fallback(
            seat_key,
            messages,
            self.settings,
            primary_model=primary,
            fallback_model=fallback_override,
            ledger=self.ledger,
            is_batch=is_batch,
            tools=tools,
        )

        input_tokens, output_tokens, cached_tokens = _extract_token_usage(response)
        cost_usd = calculate_call_cost(
            seat_key=seat_key,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            roster=self.roster,
            used_fallback=used_fallback,
        )
        run_key = str(run_id)
        self.ledger.record_spend(
            SpendEntry(
                seat_id=spec.seat_id,
                role_name=spec.role_name,
                model_name=actual_model_name,
                run_id=run_key,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                cost_usd=cost_usd,
                is_batch=is_batch,
            )
        )
        self._run_usage.setdefault(run_key, []).append(
            {
                "seat_id": spec.seat_id,
                "role_name": spec.role_name,
                "model_name": actual_model_name,
                "used_fallback": used_fallback,
                "cost_usd": cost_usd,
            }
        )
        return response, actual_model_name, used_fallback

    def invoke_seat(
        self,
        seat_key: str,
        messages: list[Any],
        run_id: UUID | str,
        is_batch: bool = False,
    ) -> Any:
        """Check spend/freeze gates, invoke the seat model with fallback, and persist spend."""
        response, _, _ = self.invoke_seat_with_attribution(
            seat_key=seat_key,
            messages=messages,
            run_id=run_id,
            is_batch=is_batch,
        )
        return response


SeatRouter = SeatModelRouter
