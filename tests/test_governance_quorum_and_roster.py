"""Unit tests for the finalized 9-seat + 2-pool roster, 3/4 governance quorum,
context-overflow escalation (>250K tokens), and #8 Forge pod isolation.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from aurelia.config import (
    AURELIA_SEAT_ROSTER,
    ESCALATION_MODEL,
    GOAT_M1_ROSTER,
    GOVERNANCE_QUORUM,
    LOCKED_ROSTER,
    Settings,
    resolve_seat_model,
)
from aurelia.models import invoke_with_seat_fallback
from core.nova_gate import evaluate_merge_quorum
from core.pod_dispatcher import (
    FORGE_MAX_RETRIES,
    FORGE_TARGET_REPO,
    assert_dev_context_isolated,
    execute_claimed_task,
)
from core.seat_router import SeatConfig, SeatRouter


def test_all_10_seats_and_2_pools_resolve_to_exact_models() -> None:
    """Verify all 10 seats (#0, +1, #1-#8) and 2 pools (pool_fast, pool_deep)."""
    expected_models = {
        "#0": "human",
        "+1": "gpt-6-luna",
        "#1": "qwen4-max",
        "#2": "deepseek/deepseek-v4-pro",
        "#3": "gpt-5.6-sol",
        "#4": "deepseek-v4-pro",
        "#5": "gemini-3.8-flash",
        "#6": "glm-5.3",
        "#7": "claude-haiku-5.5",
        "#8": "moonshotai/Kimi-K2.7-Code",
        "pool_fast": "deepseek-v4.1-flash",
        "pool_deep": "gemini-3.8-flash",
    }
    assert set(AURELIA_SEAT_ROSTER.keys()) == set(expected_models.keys())
    for seat_key, expected_model in expected_models.items():
        assert AURELIA_SEAT_ROSTER[seat_key]["model"] == expected_model
        assert resolve_seat_model(seat_key) == expected_model

    assert AURELIA_SEAT_ROSTER["#2"]["name"] == "Alpha"
    assert AURELIA_SEAT_ROSTER["#2"]["role"] == "XAU Strategy Architect"
    assert AURELIA_SEAT_ROSTER["#2"]["vote_weight"] == 0

    for escalated_seat in ("#1", "#2", "#3", "#8", "pool_deep"):
        assert AURELIA_SEAT_ROSTER[escalated_seat]["escalation"] == ESCALATION_MODEL

    assert GOVERNANCE_QUORUM == {
        "demon": 2,
        "nova": 1,
        "sylvie": 1,
        "required": 3,
    }

    assert LOCKED_ROSTER["6"].model_name == "glm-5.3"
    assert LOCKED_ROSTER["7"].model_name == "claude-haiku-5.5"
    assert LOCKED_ROSTER["8"].model_name == "moonshotai/Kimi-K2.7-Code"
    assert LOCKED_ROSTER["8"].fallback_model_name == "zai-org/GLM-5.3"
    assert LOCKED_ROSTER["pool_fast"].model_name == "deepseek-v4.1-flash"
    assert LOCKED_ROSTER["pool_deep"].model_name == "gemini-3.8-flash"

    assert GOAT_M1_ROSTER["1"].model_name == "Qwen/Qwen4-Max"
    assert GOAT_M1_ROSTER["1"].fallback_model_name == "claude-sonnet-5-5"
    assert GOAT_M1_ROSTER["2"].model_name == "deepseek/deepseek-v4-pro"
    assert GOAT_M1_ROSTER["2"].fallback_model_name == "zai-org/GLM-5.4"
    assert GOAT_M1_ROSTER["4"].model_name == "zai-org/GLM-5.4"
    assert GOAT_M1_ROSTER["4"].fallback_model_name == "xai/grok-4.7"
    assert GOAT_M1_ROSTER["5"].model_name == "google/gemini-3.8-flash"
    assert GOAT_M1_ROSTER["5"].fallback_model_name == "google/gemini-3.7-flash"
    assert GOAT_M1_ROSTER["6"].model_name == "zai-org/GLM-5.4"
    assert GOAT_M1_ROSTER["6"].fallback_model_name == "xai/grok-4.7"
    assert GOAT_M1_ROSTER["7"].model_name == "stealth/glyph-cluster:free"
    assert GOAT_M1_ROSTER["7"].fallback_model_name == "recursive/flint-v1.1:free"
    assert GOAT_M1_ROSTER["8"].model_name == "moonshotai/Kimi-K3.1-Pro"
    assert GOAT_M1_ROSTER["8"].fallback_model_name == "zai-org/GLM-5.4"
    assert GOAT_M1_ROSTER["8"].temperature == 1.0
    assert GOAT_M1_ROSTER["pool_fast"].model_name == "xiaomi/mimo-v2.6-pro"
    assert GOAT_M1_ROSTER["pool_fast"].fallback_model_name == "deepseek/deepseek-v4.1-flash"
    assert GOAT_M1_ROSTER["pool_deep"].model_name == "subquadratic/subq-savant-1.4"
    assert GOAT_M1_ROSTER["pool_deep"].fallback_model_name == "google/gemini-3.8-flash"

    for roster in (LOCKED_ROSTER, GOAT_M1_ROSTER):
        assert roster["+1"].model_name == "gpt-6-luna"
        assert roster["2"].model_name == "deepseek/deepseek-v4-pro"
        assert roster["2"].role_name == "XAU Strategy Architect"
        assert roster["3"].model_name == "gpt-5.6-sol"


def test_quorum_math_and_demon_veto_override() -> None:
    """Verify 3/4 quorum math: Demon+Nova=3/4, Demon+Sylvie=3/4, Nova+Sylvie=2/4."""
    dn = evaluate_merge_quorum(demon_approved=True, nova_approved=True, sylvie_approved=False)
    assert dn.approved is True
    assert dn.total_weight == 3
    assert dn.required_weight == 3

    ds = evaluate_merge_quorum(demon_approved=True, nova_approved=False, sylvie_approved=True)
    assert ds.approved is True
    assert ds.total_weight == 3

    all_three = evaluate_merge_quorum(demon_approved=True, nova_approved=True, sylvie_approved=True)
    assert all_three.approved is True
    assert all_three.total_weight == 4

    ns_only = evaluate_merge_quorum(demon_approved=False, nova_approved=True, sylvie_approved=True)
    assert ns_only.approved is False
    assert ns_only.total_weight == 2

    demon_only = evaluate_merge_quorum(
        demon_approved=True, nova_approved=False, sylvie_approved=False
    )
    assert demon_only.approved is False
    assert demon_only.total_weight == 2

    override = evaluate_merge_quorum(demon_override=True)
    assert override.approved is True
    assert override.demon_override is True

    veto = evaluate_merge_quorum(
        demon_approved=False,
        nova_approved=True,
        sylvie_approved=True,
        demon_veto=True,
    )
    assert veto.approved is False
    assert veto.vetoed_by_demon is True


@pytest.mark.anyio
async def test_sylvie_context_overflow_routes_to_escalation_model() -> None:
    """Context > 250K tokens on #3 Sylvie routes from gpt-5.6-sol to claude-sonnet-5.5."""
    assert resolve_seat_model("#3", estimated_tokens=250_000) == "gpt-5.6-sol"
    assert resolve_seat_model("#3", estimated_tokens=250_001) == ESCALATION_MODEL

    called_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        called_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Escalated response"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = SeatRouter(
        http_client=client,
        seat_loader=lambda: [
            SeatConfig(
                seat_id="3",
                role="CTO & GitHub Ops",
                pod="ops",
                primary_name="Sylvie",
                primary_model="gpt-5.6-sol",
            )
        ],
    )
    try:
        huge_prompt = "x" * (250_001 * 4)
        resp = await router.invoke_seat("3", [{"role": "user", "content": huge_prompt}])
        assert resp.model_id == ESCALATION_MODEL
        assert called_models == [ESCALATION_MODEL]
    finally:
        await router.aclose()


def test_models_layer_context_overflow_escalation() -> None:
    """invoke_with_seat_fallback routes #3 >250K tokens directly to claude-sonnet-5.5."""
    class _FakeRunnable:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def invoke(self, messages: Any) -> str:
            return f"ok:{self.tag}:{len(messages)}"

    settings = Settings(roster_profile="canonical", openai_api_key="test", anthropic_api_key="test")
    resp, model_name, used_fallback = invoke_with_seat_fallback(
        "3",
        [{"role": "user", "content": "x" * (250_005 * 4)}],
        settings=settings,
        primary_model=_FakeRunnable("primary"),
        fallback_model=_FakeRunnable("escalation"),
    )
    assert model_name == ESCALATION_MODEL
    assert used_fallback is True
    assert str(resp).startswith("ok:escalation:")


@pytest.mark.anyio
async def test_primary_failure_escalates_for_eligible_seats() -> None:
    """#1, #3, #8, and pool_deep fall back to claude-sonnet-5.5 on primary timeout/failure."""
    for seat_id, primary_model in (
        ("1", "qwen4-max"),
        ("3", "gpt-5.6-sol"),
        ("8", "kimi-k2.7-code"),
        ("pool_deep", "gemini-3.8-flash"),
    ):
        attempts: list[str] = []

        def handler(
            request: httpx.Request,
            *,
            _primary: str = primary_model,
            _attempts: list[str] = attempts,
        ) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            _attempts.append(body["model"])
            if body["model"] == _primary:
                return httpx.Response(503, json={"error": "upstream timeout"})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Recovered"}}]},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        router = SeatRouter(
            http_client=client,
            seat_loader=lambda sid=seat_id, pm=primary_model: [
                SeatConfig(
                    seat_id=sid,
                    role="Test",
                    pod="core",
                    primary_name="Test",
                    primary_model=pm,
                )
            ],
        )
        try:
            resp = await router.invoke_seat(seat_id, [{"role": "user", "content": "ping"}])
            assert resp.model_id == ESCALATION_MODEL
            assert attempts == [primary_model, ESCALATION_MODEL]
        finally:
            await router.aclose()


@pytest.mark.anyio
async def test_forge_sandbox_isolation_caps_retries_and_blocks_aegis() -> None:
    """#8 Forge caps pytest/ruff retries at 2 before escalating; #4 Aegis rejects /dev logs."""
    with pytest.raises(ValueError, match="Aegis"):
        assert_dev_context_isolated("#4", "dev_build_log")

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = json.dumps({"summary": "patch", "files": []})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": payload}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    router = SeatRouter(
        http_client=client,
        seat_loader=lambda: [
            SeatConfig(
                seat_id="8",
                role="Dedicated Sandbox Builder",
                pod="dev",
                primary_name="Forge",
                primary_model="kimi-k2.7-code",
            )
        ],
    )
    try:
        task_row = {
            "task_id": "forge-task-1234",
            "user_prompt": "Implement feature X and run pytest + ruff",
            "target_seat": "8",
            "status": "approved",
            "metadata": {"branch": "exp/feature-x"},
        }
        result = await execute_claimed_task(
            task_row,
            None,
            router,
            worktree_runner=lambda **kw: {"passed": False, "output": "ruff E501"},
        )
        assert calls == FORGE_MAX_RETRIES + 1  # initial attempt + 2 retries
        assert result.artifact_json["target_repo"] == FORGE_TARGET_REPO
        assert result.artifact_json["worktree_branch"] == "exp/feature-x"
        assert result.artifact_json["escalated"] is True
        assert result.artifact_json["escalation_model"] == ESCALATION_MODEL
        assert result.artifact_json["aegis_context_isolated"] is True
    finally:
        await router.aclose()


def test_ping_seat_returns_runtime_bindings_with_empty_db_history() -> None:
    """ping_seat resolves all seats/pools from AURELIA_SEAT_ROSTER even with zero DB runs."""
    from aurelia.ledger import InMemoryLedgerRepository
    from bot.luna_fast_lane import FAST_LANE_CHAT_SYSTEM_PROMPT, tool_ping_seat
    from core.seat_router import get_runtime_seat_binding, sync_seats_registry

    assert "Demon (#0, Sovereign Lead)" in FAST_LANE_CHAT_SYSTEM_PROMPT
    assert "#8 Forge" in FAST_LANE_CHAT_SYSTEM_PROMPT
    assert "1 pip = $0.10 (100 pips = $10.00)" in FAST_LANE_CHAT_SYSTEM_PROMPT

    settings = Settings(roster_profile="canonical")
    ledger = InMemoryLedgerRepository(settings=settings)

    cases = [
        ("#0", "Demon", "Sovereign Lead / Final Decision Authority", "human", 2),
        ("Demon", "Demon", "Sovereign Lead / Final Decision Authority", "human", 2),
        ("#2", "Alpha", "XAU Strategy Architect", "deepseek/deepseek-v4-pro", 0),
        ("Alpha", "Alpha", "XAU Strategy Architect", "deepseek/deepseek-v4-pro", 0),
        ("#3", "Sylvie", "CTO & GitHub Ops", "gpt-5.6-sol", 1),
        ("Sylvie", "Sylvie", "CTO & GitHub Ops", "gpt-5.6-sol", 1),
        ("#4", "Aegis", "XAU Desk Lead", "deepseek-v4-pro", 0),
        ("Aegis", "Aegis", "XAU Desk Lead", "deepseek-v4-pro", 0),
        ("#8", "Forge", "Dedicated Sandbox Builder", "moonshotai/Kimi-K2.7-Code", 0),
        ("Forge", "Forge", "Dedicated Sandbox Builder", "moonshotai/Kimi-K2.7-Code", 0),
        ("pool_fast", "pool_fast", "Contract Worker Data", "deepseek-v4.1-flash", 0),
        ("pool_deep", "pool_deep", "Research Scout", "gemini-3.8-flash", 0),
    ]
    for query, exp_name, exp_role, exp_model, exp_weight in cases:
        res = tool_ping_seat(
            seat=query,
            question="Status and bound model?",
            ledger=ledger,
            settings=settings,
        )
        assert res["ok"] is True
        assert res["name"] == exp_name
        assert res["role"] == exp_role
        assert res["model"] == exp_model
        assert res["vote_weight"] == exp_weight
        assert res["governance_quorum"] == GOVERNANCE_QUORUM
        assert res["recent_records"] == []
        binding = get_runtime_seat_binding(res["seat_id"])
        assert binding["model"] == exp_model

    executed_rows: list[tuple[Any, ...]] = []

    class _FakeConn:
        def execute(self, sql: str, params: tuple[Any, ...]) -> None:
            assert "INSERT INTO seats_registry" in sql
            executed_rows.append(params)

    class _FakePool:
        def connection(self) -> Any:
            from contextlib import nullcontext

            return nullcontext(_FakeConn())

    assert sync_seats_registry(_FakePool()) == len(AURELIA_SEAT_ROSTER)
    assert len(executed_rows) == len(AURELIA_SEAT_ROSTER)


def test_migration_010_and_root_cleanup() -> None:
    """Verify migration 010 defines strategy_proposals & seat_scorecards and root junk is gone."""
    import subprocess
    from pathlib import Path

    sql_path = Path("migrations/010_phase6_strategy_pipeline_and_scorecards.sql")
    assert sql_path.exists()
    sql_lines = [
        line
        for line in sql_path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    ]
    upper = "\n".join(sql_lines).upper()
    assert "CREATE TABLE IF NOT EXISTS STRATEGY_PROPOSALS" in upper
    assert "CREATE TABLE IF NOT EXISTS SEAT_SCORECARDS" in upper
    assert "INSERT INTO SEAT_SCORECARDS" in upper
    for sid in ("'#4'", "'#1'", "'#3'", "'#6'"):
        assert sid in upper
    assert "ON CONFLICT (SEAT_ID) DO NOTHING" in upper
    assert "PROPOSAL_ID" in upper and "SPEC_HASH" in upper
    assert "CONSECUTIVE_FAILURES" in upper and "STRICT_MODE" in upper
    assert "DROP TABLE" not in upper
    assert "TRUNCATE" not in upper

    tracked = (
        subprocess.check_output(["git", "ls-files"])
        .decode("utf-8", errors="ignore")
        .splitlines()
    )
    assert "0.75`" not in tracked
    assert "`three_candle_breakout`" not in tracked
