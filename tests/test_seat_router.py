"""Unit tests for core.seat_router True Identity LLM Router & Pixie standby."""

from __future__ import annotations

import json
from collections.abc import Coroutine
from typing import Any

import httpx
import pytest

from core.seat_router import SeatConfig, SeatResponse, SeatRouter


def _run_coro[T](coro: Coroutine[Any, Any, T]) -> T:
    """Drive a pure-Python coroutine without spawning a Windows ProactorEventLoop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        return exc.value


def _luna_seat_config() -> SeatConfig:
    return SeatConfig(
        seat_id="+1",
        role="Chief of Staff",
        pod="front_office",
        primary_name="Luna",
        primary_model="gpt-5.6-luna",
        standby_name="Pixie",
        standby_model="deepseek-v4-flash",
        standby_badge="[Standby: Pixie]",
        daily_cap_usd=0.25,
        is_active=True,
    )


def test_seat_router_primary_execution_and_ttl_cache() -> None:
    async def _run() -> None:
        seat_loads = 0

        def _load_seats() -> list[SeatConfig]:
            nonlocal seat_loads
            seat_loads += 1
            return [_luna_seat_config()]

        captured_requests: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Board packet ready for review."}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                http_client=client,
                seat_loader=_load_seats,
                spend_loader=lambda _sid: 0.05,
                cache_ttl_seconds=60.0,
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )

            resp1 = await router.invoke_seat("+1", [{"role": "user", "content": "Hello Luna"}])
            resp2 = await router.invoke_seat("+1", [{"role": "user", "content": "Any updates?"}])

        assert isinstance(resp1, SeatResponse)
        assert resp1.is_standby is False
        assert resp1.badge == ""
        assert resp1.persona_name == "Luna"
        assert resp1.model_id == "gpt-5.6-luna"
        assert resp1.text == "Board packet ready for review."
        assert resp1.cost_usd > 0.0
        assert resp1.latency_ms >= 1

        # 60s TTL cache avoids repeated seats_registry queries
        assert seat_loads == 1
        assert resp2.persona_name == "Luna"
        assert len(captured_requests) == 2
        assert captured_requests[0]["model"] == "gpt-5.6-luna"
        assert "IDENTITY GUARD" not in json.dumps(captured_requests[0])

    _run_coro(_run())


def test_seat_router_timeout_triggers_pixie_standby_with_identity_guard() -> None:
    async def _run() -> None:
        captured_requests: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            if body["model"] == "gpt-5.6-luna":
                raise httpx.ReadTimeout("Primary exceeded 1.2s fast-lane timeout")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Pixie here. Queue is clear."}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 100},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                http_client=client,
                seat_loader=lambda: [_luna_seat_config()],
                spend_loader=lambda _sid: 0.02,
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            resp = await router.invoke_seat("+1", [{"role": "user", "content": "Quick check"}])

        assert resp.is_standby is True
        assert resp.persona_name == "Pixie"
        assert resp.model_id == "deepseek-v4-flash"
        assert resp.badge == "[Standby: Pixie]"
        assert resp.text == "Pixie here. Queue is clear."

        assert len(captured_requests) == 2
        standby_req = captured_requests[1]
        assert standby_req["model"] == "deepseek-v4-flash"
        assert standby_req["messages"][0]["role"] == "system"
        assert "You are Pixie" in standby_req["messages"][0]["content"]
        assert "never claim to be Luna" in standby_req["messages"][0]["content"]

    _run_coro(_run())


def test_seat_router_quota_exhaustion_routes_directly_to_pixie() -> None:
    async def _run() -> None:
        captured_requests: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Pixie standing in under cap."}}],
                    "usage": {"prompt_tokens": 400, "completion_tokens": 80},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                http_client=client,
                seat_loader=lambda: [_luna_seat_config()],
                spend_loader=lambda _sid: 0.25,  # >= $0.25 daily_cap_usd
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            resp = await router.invoke_seat("+1", [{"role": "user", "content": "Status?"}])

        # Primary must not be called when daily cap is exhausted
        assert len(captured_requests) == 1
        assert captured_requests[0]["model"] == "deepseek-v4-flash"
        assert resp.is_standby is True
        assert resp.persona_name == "Pixie"
        assert resp.badge == "[Standby: Pixie]"

    _run_coro(_run())


def test_seat_router_http_400_logs_body_and_fails_over_to_standby(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        captured_requests: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            if body["model"] == "gpt-5.6-luna":
                return httpx.Response(400, text='{"error":"invalid model slug"}')
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Pixie recovered from HTTP 400."}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 50},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                http_client=client,
                seat_loader=lambda: [_luna_seat_config()],
                spend_loader=lambda _sid: 0.0,
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            with caplog.at_level("WARNING"):
                resp = await router.invoke_seat("+1", [{"role": "user", "content": "Hello"}])

        assert len(captured_requests) == 2
        assert resp.is_standby is True
        assert resp.badge == "[Standby: Pixie]"
        assert resp.model_id == "deepseek-v4-flash"
        assert resp.text == "Pixie recovered from HTTP 400."
        assert "invalid model slug" in caplog.text

    _run_coro(_run())


def test_seat_router_strips_python_prefix_for_hybrid_seat() -> None:
    async def _run() -> None:
        hybrid_seat = SeatConfig(
            seat_id="3B",
            role="DevOps & Pipeline Watcher",
            pod="engineering",
            primary_name="Sentinel",
            primary_model="python+MiniMaxAI/MiniMax-M3",
            standby_name="Forge",
            standby_model="z-ai/glm-5.3-flash",
            standby_badge="[Standby: Forge]",
            daily_cap_usd=1.30,
            is_active=True,
        )
        captured_models: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_models.append(body["model"])
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Sentinel online."}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                http_client=client,
                seat_loader=lambda: [hybrid_seat],
                spend_loader=lambda _sid: 0.0,
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            resp = await router.invoke_seat("3B", [{"role": "user", "content": "Check logs"}])

        assert captured_models == ["MiniMaxAI/MiniMax-M3"]
        assert resp.model_id == "MiniMaxAI/MiniMax-M3"
        assert resp.is_standby is False

    _run_coro(_run())


def test_seat_router_uses_45s_read_timeout_for_reasoning_and_12s_for_fast(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        nova_seat = SeatConfig(
            seat_id="1",
            role="Principal Engineer",
            pod="architecture",
            primary_name="Nova",
            primary_model="Qwen/Qwen3.8-Max-Prime",
            standby_name="Atlas",
            standby_model="deepseek/deepseek-v4-pro",
            standby_badge="[Standby: Atlas]",
            daily_cap_usd=0.50,
            is_active=True,
        )
        luna_seat = SeatConfig(
            seat_id="+1",
            role="Chief of Staff",
            pod="front_office",
            primary_name="Luna",
            primary_model="gpt-6-luna",
            standby_name="Pixie",
            standby_model="deepseek/deepseek-v4-flash",
            standby_badge="[Standby: Pixie]",
            daily_cap_usd=0.25,
            is_active=True,
        )
        seen_timeouts: dict[str, dict[str, float]] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            seen_timeouts[model] = dict(request.extensions.get("timeout") or {})
            if model == "Qwen/Qwen3.8-Max-Prime":
                raise httpx.ReadTimeout("")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                http_client=client,
                seat_loader=lambda: [nova_seat, luna_seat],
                spend_loader=lambda _sid: 0.0,
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )
            with caplog.at_level("WARNING"):
                atlas_resp = await router.invoke_seat("1", [{"role": "user", "content": "Audit"}])
            luna_resp = await router.invoke_seat("+1", [{"role": "user", "content": "Hi"}])

        assert atlas_resp.is_standby is True
        assert "ReadTimeout" in caplog.text
        assert seen_timeouts["Qwen/Qwen3.8-Max-Prime"] == {
            "connect": 5.0,
            "read": 45.0,
            "write": 10.0,
            "pool": 5.0,
        }
        assert seen_timeouts["deepseek/deepseek-v4-pro"] == {
            "connect": 5.0,
            "read": 45.0,
            "write": 10.0,
            "pool": 5.0,
        }
        assert luna_resp.is_standby is False
        assert seen_timeouts["gpt-6-luna"] == {
            "connect": 5.0,
            "read": 25.0,
            "write": 10.0,
            "pool": 5.0,
        }

    _run_coro(_run())


def test_call_chat_completions_reasoning_models_budget_effort_and_empty_diag(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from core.seat_router import DEFAULT_MAX_TOKENS, build_aurelia_seat_configs

    assert DEFAULT_MAX_TOKENS >= 4096

    seat2_cfg = next(cfg for cfg in build_aurelia_seat_configs() if cfg.seat_id == "2")
    assert seat2_cfg.primary_model == "deepseek/deepseek-v4-pro"
    assert seat2_cfg.standby_model == "zai-org/GLM-5.3"

    seat8_cfg = next(cfg for cfg in build_aurelia_seat_configs() if cfg.seat_id == "8")
    assert seat8_cfg.role == "Dedicated Sandbox Builder"
    assert seat8_cfg.pod == "engineering"
    assert seat8_cfg.primary_name == "Forge"
    assert seat8_cfg.primary_model == "moonshotai/Kimi-K2.7-Code"
    assert seat8_cfg.standby_name == "Cipher"
    assert seat8_cfg.standby_model == "zai-org/GLM-5.3"
    assert seat8_cfg.standby_badge == "[Standby: Cipher]"
    assert seat8_cfg.daily_cap_usd == 1.30
    assert seat8_cfg.is_active is True

    async def _run() -> None:
        captured_payloads: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(body)
            user_text = str((body.get("messages") or [{}])[-1].get("content") or "")
            if body["model"] == "zai-org/GLM-5.3" and "Starved call" in user_text:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {
                                    "content": "",
                                    "reasoning_content": "Internal chain-of-thought...",
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 220,
                            "completion_tokens": 4096,
                            "total_tokens": 4316,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"archetype": "vwap_reclaim"}'},
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 45},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            router = SeatRouter(
                http_client=client,
                seat_loader=build_aurelia_seat_configs,
                spend_loader=lambda _sid: 0.0,
                api_base_url="https://mock.goat.local/v1",
                api_key="test-key",
            )

            # 1. Default reasoning models get max_tokens >= 4096 and reasoning_effort="low"
            for model_id in (
                "deepseek/deepseek-v4-pro",
                "zai-org/GLM-5.3",
                "Qwen/Qwen3.8-Max-Prime",
            ):
                await router._call_chat_completions(
                    model_id=model_id,
                    messages=[{"role": "user", "content": "Propose XAU strategy JSON."}],
                )

            # 2. Reasoning model enforces 4096 floor even if caller passes max_tokens=1000
            await router._call_chat_completions(
                model_id="deepseek/deepseek-v4-pro",
                messages=[{"role": "user", "content": "Small budget override"}],
                max_tokens=1000,
                reasoning_effort="medium",
            )

            # 3. Reasoning model honors explicit max_tokens > 4096
            await router._call_chat_completions(
                model_id="deepseek/deepseek-v4-pro",
                messages=[{"role": "user", "content": "Large budget override"}],
                max_tokens=8192,
            )

            # 4. Non-reasoning / flash models omit reasoning_effort and allow < 4096 max_tokens
            await router._call_chat_completions(
                model_id="z-ai/glm-5.3-flash",
                messages=[{"role": "user", "content": "Flash check"}],
                max_tokens=700,
            )

            # 5. Empty content with reasoning_content / finish_reason="length" logs diagnostics
            with caplog.at_level("WARNING"):
                text, _, _ = await router._call_chat_completions(
                    model_id="zai-org/GLM-5.3",
                    messages=[{"role": "user", "content": "Starved call"}],
                    max_tokens=1000,
                )
            assert text == ""

        for idx in range(3):
            assert captured_payloads[idx]["max_tokens"] >= 4096
            assert captured_payloads[idx]["reasoning_effort"] == "low"

        assert captured_payloads[3]["max_tokens"] == 4096
        assert captured_payloads[3]["reasoning_effort"] == "medium"

        assert captured_payloads[4]["max_tokens"] == 8192
        assert captured_payloads[4]["reasoning_effort"] == "low"

        assert captured_payloads[5]["max_tokens"] == 700
        assert "reasoning_effort" not in captured_payloads[5]

        assert captured_payloads[6]["max_tokens"] == 4096
        assert "finish_reason='length'" in caplog.text
        assert "completion_tokens" in caplog.text

    _run_coro(_run())
