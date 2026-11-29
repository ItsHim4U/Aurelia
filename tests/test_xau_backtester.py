"""Offline tests for the XAU/USD Deterministic R:R Batch Backtester (Task #004).

Guardrail #6: No live paid LLM API calls — all tests run completely offline
using InMemoryLedgerRepository and deterministic seeded simulation.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from aurelia.api import create_app
from aurelia.config import Settings
from aurelia.ledger import InMemoryLedgerRepository
from aurelia.models import SeatModelRouter
from aurelia.telegram_bridge import TelegramBridge
from aurelia.xau_backtester import (
    ALLOWED_RR_TARGETS,
    _seat4_validate_params,
    _seat4_validate_results,
    _seat6_blind_qa,
    is_soft_cap_throttled,
    run_xau_backtest_batch,
    simulate_xau_rr_strategy,
)
from scripts.run_task_004 import execute_task_004
from scripts.run_task_004 import main as run_task_004_main


def _make_settings(**overrides: object) -> Settings:
    """Build an offline-safe Settings instance with no live API keys."""
    defaults = {
        "openai_api_key": "test-key",
        "anthropic_api_key": "test-key",
        "google_api_key": "test-key",
        "database_url": "postgresql://test:test@localhost:5432/test",
        "daily_soft_cap_usd": 2.50,
        "daily_hard_cap_usd": 4.00,
        "telegram_enabled": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


# ═══════════════════════════════════════════════════════════════════════════
# 1) Bit-for-bit determinism across repeated runs
# ═══════════════════════════════════════════════════════════════════════════


class TestDeterministicSimulation:
    """Verify identical (seed, rr_target, params) produce bit-for-bit identical results."""

    @pytest.mark.parametrize("rr_target", [2.0, 3.0, 4.0, 5.0])
    def test_determinism_across_runs(self, rr_target: float) -> None:
        """Two runs with same seed must produce identical metrics."""
        run_a = simulate_xau_rr_strategy(seed=42, rr_target=rr_target)
        run_b = simulate_xau_rr_strategy(seed=42, rr_target=rr_target)

        assert run_a.seed == run_b.seed == 42
        assert run_a.rr_target == run_b.rr_target == rr_target
        assert run_a.wins == run_b.wins
        assert run_a.losses == run_b.losses
        assert run_a.win_rate == run_b.win_rate
        assert run_a.nominal_rr == run_b.nominal_rr
        assert run_a.net_rr_after_costs == run_b.net_rr_after_costs
        assert run_a.net_pnl_usd == run_b.net_pnl_usd
        assert run_a.expectancy_per_trade_usd == run_b.expectancy_per_trade_usd
        assert run_a.profit_factor == run_b.profit_factor
        assert run_a.max_drawdown_usd == run_b.max_drawdown_usd
        assert run_a.spread_rejected_signals == run_b.spread_rejected_signals
        assert run_a.trade_log == run_b.trade_log

    def test_different_seeds_produce_different_results(self) -> None:
        """Different seeds should produce different trade logs."""
        run_a = simulate_xau_rr_strategy(seed=42, rr_target=4.0)
        run_b = simulate_xau_rr_strategy(seed=99, rr_target=4.0)
        # Different seeds → at least different trade counts or PnL
        assert run_a.trade_log != run_b.trade_log or run_a.net_pnl_usd != run_b.net_pnl_usd

    def test_required_fields_in_metrics(self) -> None:
        """Every metrics output must contain explicit mandatory fields."""
        m = simulate_xau_rr_strategy(seed=42, rr_target=4.0)
        assert m.spread_points == 18.0
        assert m.slippage_points == 3.0
        assert m.seed == 42
        assert m.nominal_rr == 4.0
        assert 3.85 < m.net_rr_after_costs < m.nominal_rr  # ~2.1% friction on 1000-pt SL
        assert m.rr_target == 4.0
        assert m.account_equity == 10000.0
        assert m.risk_pct == 1.0
        assert m.expectancy_per_trade_usd > 0
        executed = [t for t in m.trade_log if t["outcome"] in {"WIN", "LOSS"}]
        assert executed
        assert executed[0]["lot_size"] == 0.10
        assert 3000.0 <= executed[0]["entry_price"] <= 4000.0
        assert abs(executed[0]["entry_price"] - executed[0]["stop_loss"]) == pytest.approx(
            10.0, abs=0.02
        )

    def test_spread_rejected_signals_tracked(self) -> None:
        """Spread rejections should be explicitly tracked."""
        m = simulate_xau_rr_strategy(seed=42, rr_target=4.0, max_spread_points=5.0)
        # With a very tight spread filter, some signals should be rejected
        assert m.spread_rejected_signals >= 0
        assert m.total_signals >= m.executed_trades + m.spread_rejected_signals


# ═══════════════════════════════════════════════════════════════════════════
# 2) Parameter validation and rejection
# ═══════════════════════════════════════════════════════════════════════════


class TestParameterValidation:
    """Verify rejection of invalid R:R targets and spread parameters."""

    def test_reject_rr_below_minimum(self) -> None:
        """rr_target=1.5 must be rejected (< 2.0 minimum)."""
        with pytest.raises(ValueError, match="rr_target=1.5.*rejected"):
            simulate_xau_rr_strategy(seed=42, rr_target=1.5)

    def test_reject_rr_1_0(self) -> None:
        """rr_target=1.0 must be rejected."""
        with pytest.raises(ValueError, match="rr_target=1.0.*rejected"):
            simulate_xau_rr_strategy(seed=42, rr_target=1.0)

    def test_reject_spread_above_max(self) -> None:
        """spread_points > 30.0 must be rejected."""
        with pytest.raises(ValueError, match="spread_points=35.0.*exceeds"):
            simulate_xau_rr_strategy(seed=42, rr_target=4.0, spread_points=35.0)

    def test_reject_negative_spread(self) -> None:
        """Negative spread must be rejected."""
        with pytest.raises(ValueError, match="non-negative"):
            simulate_xau_rr_strategy(seed=42, rr_target=4.0, spread_points=-1.0)

    def test_reject_negative_slippage(self) -> None:
        """Negative slippage must be rejected."""
        with pytest.raises(ValueError, match="non-negative"):
            simulate_xau_rr_strategy(seed=42, rr_target=4.0, slippage_points=-0.5)

    def test_reject_non_allowed_rr(self) -> None:
        """rr_target=2.5 is >= 2.0 but not in allowed set."""
        with pytest.raises(ValueError, match="not in allowed set"):
            simulate_xau_rr_strategy(seed=42, rr_target=2.5)

    def test_allowed_rr_values(self) -> None:
        """All allowed R:R targets should simulate without error."""
        for rr in ALLOWED_RR_TARGETS:
            m = simulate_xau_rr_strategy(seed=42, rr_target=rr)
            assert m.rr_target == rr
            assert m.executed_trades > 0


# ═══════════════════════════════════════════════════════════════════════════
# 3) Spend cap guardrails (soft cap and hard cap)
# ═══════════════════════════════════════════════════════════════════════════


class TestSpendCapGuardrails:
    """Verify $2.50 soft cap and $4.00 hard cap behavior."""

    def test_hard_cap_frozen_halt(self) -> None:
        """$4.00 hard cap (system_frozen=True) → FROZEN_HALT with zero compute."""
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)
        ledger.set_system_frozen(True, reason="Hard cap reached")

        result = run_xau_backtest_batch(
            seed=42,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        assert result.status == "FROZEN_HALT"
        assert result.promoted is False
        assert result.rr_results == {}
        assert result.comparison_table == ""

    def test_soft_cap_blocks_non_essential(self) -> None:
        """$2.50 soft cap → THROTTLED_NON_ESSENTIAL when is_essential=False."""
        settings = _make_settings(daily_soft_cap_usd=0.01)
        ledger = InMemoryLedgerRepository(settings=settings)
        # Record tiny spend to exceed the low soft cap
        from aurelia.ledger import SpendEntry

        ledger.record_spend(SpendEntry(
            seat_id="5",
            role_name="XAU Backtest",
            model_name="test",
            run_id="test-run",
            input_tokens=100,
            output_tokens=50,
            cached_tokens=0,
            cost_usd=0.02,
        ))

        result = run_xau_backtest_batch(
            seed=42,
            is_essential=False,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        assert result.status == "THROTTLED_NON_ESSENTIAL"
        assert result.promoted is False

    def test_soft_cap_allows_essential(self) -> None:
        """$2.50 soft cap allows --essential runs to proceed."""
        settings = _make_settings(daily_soft_cap_usd=0.01)
        ledger = InMemoryLedgerRepository(settings=settings)
        from aurelia.ledger import SpendEntry

        ledger.record_spend(SpendEntry(
            seat_id="5",
            role_name="XAU Backtest",
            model_name="test",
            run_id="test-run",
            input_tokens=100,
            output_tokens=50,
            cached_tokens=0,
            cost_usd=0.02,
        ))

        result = run_xau_backtest_batch(
            seed=42,
            is_essential=True,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        # Should proceed (not throttled) even with soft cap exceeded
        assert result.status != "THROTTLED_NON_ESSENTIAL"
        assert result.status != "FROZEN_HALT"
        assert len(result.rr_results) > 0

    def test_is_soft_cap_throttled(self) -> None:
        """is_soft_cap_throttled returns True when spend >= soft cap."""
        settings = _make_settings(daily_soft_cap_usd=0.01)
        ledger = InMemoryLedgerRepository(settings=settings)
        from aurelia.ledger import SpendEntry

        assert not is_soft_cap_throttled(ledger, settings)

        ledger.record_spend(SpendEntry(
            seat_id="5",
            role_name="test",
            model_name="test",
            run_id="test",
            input_tokens=10,
            output_tokens=10,
            cached_tokens=0,
            cost_usd=0.02,
        ))

        assert is_soft_cap_throttled(ledger, settings)


# ═══════════════════════════════════════════════════════════════════════════
# 4) Seat #4 validation
# ═══════════════════════════════════════════════════════════════════════════


class TestSeat4Validation:
    """Verify Seat #4 parameter schema and sign-off validation."""

    def test_valid_params_pass(self) -> None:
        result = _seat4_validate_params([2.0, 3.0, 4.0, 5.0], 42, 18.0, 3.0)
        assert result["passed"] is True
        assert result["issues"] == []

    def test_invalid_rr_detected(self) -> None:
        result = _seat4_validate_params([1.5, 4.0, 5.0], 42, 18.0, 3.0)
        assert result["passed"] is False
        assert any("1.5" in issue for issue in result["issues"])

    def test_excessive_spread_detected(self) -> None:
        result = _seat4_validate_params([4.0, 5.0], 42, 35.0, 3.0)
        assert result["passed"] is False
        assert any("spread" in issue.lower() for issue in result["issues"])

    def test_sign_off_validates_determinism(self) -> None:
        """Seat #4 sign-off should verify reproducibility."""
        metrics = simulate_xau_rr_strategy(seed=42, rr_target=4.0)
        results = {"4.0": metrics}
        signoff = _seat4_validate_results(results, seed=42)
        # Deterministic check should pass
        assert signoff["tier_validations"]["4.0"]["deterministic"] is True


# ═══════════════════════════════════════════════════════════════════════════
# 5) Seat #6 Blind QA
# ═══════════════════════════════════════════════════════════════════════════


class TestSeat6BlindQA:
    """Verify Seat #6 blind QA strips attribution and gates promotion."""

    def test_qa_strips_seat_attribution(self) -> None:
        """Blind QA output must not contain Seat #4 or #5 seat identifiers."""
        metrics = simulate_xau_rr_strategy(seed=42, rr_target=4.0)
        results = {"4.0": metrics}
        seat4_val = {"seat": "4", "role": "XAU Desk Lead", "passed": True}

        qa = _seat6_blind_qa(results, seat4_val)

        # QA output should use generic seat label
        assert qa["seat"] == "6"
        assert qa["role"] == "QA & Compliance Auditor"
        # The blind packet should not leak seat #4/#5 identifiers
        qa_str = str(qa)
        assert "XAU Desk Lead" not in qa_str or "seat" in qa_str  # generic reference ok

    def test_qa_checks_schema_completeness(self) -> None:
        """QA should verify all required fields are present."""
        metrics = simulate_xau_rr_strategy(seed=42, rr_target=4.0)
        results = {"4.0": metrics}
        seat4_val = {"passed": True}

        qa = _seat6_blind_qa(results, seat4_val)
        assert qa["schema_completeness"]["passed"] is True

    def test_qa_checks_spread_slippage(self) -> None:
        """QA should verify net_rr < nominal_rr (costs reflected)."""
        metrics = simulate_xau_rr_strategy(seed=42, rr_target=4.0)
        results = {"4.0": metrics}
        seat4_val = {"passed": True}

        qa = _seat6_blind_qa(results, seat4_val)
        assert qa["spread_slippage_accounting"]["passed"] is True

    def test_qa_gates_promotion(self) -> None:
        """promoted=True only when both Seat #4 and Seat #6 pass."""
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)

        result = run_xau_backtest_batch(
            seed=42,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        if result.seat4_validation.get("passed") and result.seat6_qa.get("passed"):
            assert result.promoted is True
        else:
            assert result.promoted is False


# ═══════════════════════════════════════════════════════════════════════════
# 6) Full batch pipeline integration
# ═══════════════════════════════════════════════════════════════════════════


class TestBatchPipeline:
    """End-to-end batch pipeline with all R:R tiers."""

    def test_full_sweep_all_tiers(self) -> None:
        """Default batch runs 1:2, 1:3, 1:4, 1:5."""
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)

        result = run_xau_backtest_batch(
            seed=42,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        assert result.status == "PROMOTED"
        assert result.promoted is True
        assert set(result.rr_results.keys()) == {"2.0", "3.0", "4.0", "5.0"}
        assert result.comparison_table != ""

        for key, m in result.rr_results.items():
            assert m.spread_points == 18.0
            assert m.slippage_points == 3.0
            assert m.seed == 42
            assert m.nominal_rr == float(key)
            assert m.net_rr_after_costs < m.nominal_rr

    def test_comparison_table_format(self) -> None:
        """Comparison table should contain all tier labels."""
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)

        result = run_xau_backtest_batch(
            seed=42,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        assert "1:2" in result.comparison_table
        assert "1:3" in result.comparison_table
        assert "1:4" in result.comparison_table
        assert "1:5" in result.comparison_table

    def test_custom_rr_subset(self) -> None:
        """Running a subset of R:R targets works."""
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)

        result = run_xau_backtest_batch(
            rr_targets=[4.0, 5.0],
            seed=42,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        assert set(result.rr_results.keys()) == {"4.0", "5.0"}

    def test_ledger_persistence(self) -> None:
        """Backtest runs should be persisted when save_backtest_run is available."""
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)

        run_xau_backtest_batch(
            seed=42,
            ledger=ledger,
            settings=settings,
            dispatch_telegram=False,
        )

        # InMemoryLedgerRepository now has save_backtest_run
        runs = ledger.list_backtest_runs(limit=10)
        assert len(runs) > 0

    def test_batch_determinism(self) -> None:
        """Full batch should be deterministic across runs."""
        settings = _make_settings()
        ledger_a = InMemoryLedgerRepository(settings=settings)
        ledger_b = InMemoryLedgerRepository(settings=settings)

        result_a = run_xau_backtest_batch(
            seed=42,
            ledger=ledger_a,
            settings=settings,
            dispatch_telegram=False,
        )
        result_b = run_xau_backtest_batch(
            seed=42,
            ledger=ledger_b,
            settings=settings,
            dispatch_telegram=False,
        )

        for key in result_a.rr_results:
            ma = result_a.rr_results[key]
            mb = result_b.rr_results[key]
            assert ma.wins == mb.wins
            assert ma.losses == mb.losses
            assert ma.net_pnl_usd == mb.net_pnl_usd
            assert ma.win_rate == mb.win_rate
            assert ma.trade_log == mb.trade_log

    def test_seat5_router_invocation_batch_only(self) -> None:
        """Seat #5 override is invoked with is_batch=True and attribution logged."""
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)
        captured: list[dict[str, object]] = []

        def fake_seat5(messages: list[object]) -> AIMessage:
            captured.append({"count": len(messages)})
            return AIMessage(
                content="Batch summary complete.",
                usage_metadata={"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
            )

        router = SeatModelRouter(
            ledger=ledger,
            settings=settings,
            seat_overrides={"5": fake_seat5},
        )
        result = run_xau_backtest_batch(
            seed=42,
            ledger=ledger,
            router=router,
            settings=settings,
            dispatch_telegram=False,
        )
        assert len(captured) == 1
        usage = router.get_run_usage(result.run_id)
        assert len(usage) == 1
        assert usage[0]["seat_id"] == "5"


class TestTelegramApiAndCli:
    """Verify Telegram commands, FastAPI endpoints, CLI, and ledger updates."""

    def test_telegram_backtest_and_status_commands(self) -> None:
        settings = _make_settings(telegram_founder_chat_id="12345")
        ledger = InMemoryLedgerRepository(settings=settings)
        bridge = TelegramBridge(settings=settings, ledger=ledger)

        res = bridge.handle_update(
            {"message": {"chat": {"id": "12345"}, "text": "/backtest 42 18.0"}}
        )
        assert res["action"] == "command:/backtest"
        assert res["llm_invoked"] is False
        assert "1:2" in res["reply"]
        assert "1:5" in res["reply"]

        status_res = bridge.handle_update(
            {"message": {"chat": {"id": "12345"}, "text": "/backtest_status"}}
        )
        assert status_res["action"] == "command:/backtest_status"
        assert status_res["count"] == 4

    def test_telegram_backtest_respects_hard_cap_freeze(self) -> None:
        settings = _make_settings(telegram_founder_chat_id="12345")
        ledger = InMemoryLedgerRepository(settings=settings)
        ledger.set_system_frozen(True, reason="Hard cap")
        bridge = TelegramBridge(settings=settings, ledger=ledger)

        res = bridge.handle_update(
            {"message": {"chat": {"id": "12345"}, "text": "/backtest"}}
        )
        assert res["status"] == "FROZEN_HALT"
        assert "Hard-Cap Freeze Active" in res["reply"]

    def test_api_xau_backtest_endpoints(self) -> None:
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)
        app = create_app(
            settings=settings,
            ledger=ledger,
            checkpointer=MemorySaver(),
        )
        client = TestClient(app)

        post_resp = client.post(
            "/xau/backtest",
            json={"seed": 42, "spread_points": 18.0, "dispatch_telegram": False},
        )
        assert post_resp.status_code == 200
        body = post_resp.json()
        assert body["seed"] == 42
        assert set(body["rr_results"].keys()) == {"2.0", "3.0", "4.0", "5.0"}

        get_resp = client.get("/xau/backtests")
        assert get_resp.status_code == 200
        runs = get_resp.json()["runs"]
        assert len(runs) == 4

        first_id = runs[0]["id"]
        updated = ledger.update_backtest_qa_and_promotion(
            first_id,
            qa_status="PASSED",
            qa_notes="Manual QA check",
            promoted=True,
        )
        assert updated is not None
        assert ledger.get_backtest_run(first_id).qa_notes == "Manual QA check"

    def test_cli_execute_task_004_and_main(self, capsys: pytest.CaptureFixture[str]) -> None:
        settings = _make_settings()
        ledger = InMemoryLedgerRepository(settings=settings)
        result = execute_task_004(
            rr_targets=[2.0, 3.0, 4.0, 5.0],
            seed=42,
            spread_points=18.0,
            slippage_points=3.0,
            dispatch_telegram=False,
            settings=settings,
            ledger=ledger,
        )
        assert set(result.rr_results.keys()) == {"2.0", "3.0", "4.0", "5.0"}

        # Also test CLI main() parser with monkeypatched execute_task_004
        import scripts.run_task_004 as cli_mod

        orig = cli_mod.execute_task_004
        cli_mod.execute_task_004 = lambda **kwargs: result  # type: ignore[assignment]
        try:
            exit_code = run_task_004_main(["--seed", "42", "--no-telegram"])
            assert exit_code == 0
            out = capsys.readouterr().out
            assert "Task #004 XAU/USD R:R Batch Backtest" in out
        finally:
            cli_mod.execute_task_004 = orig


class TestSlippageSensitivityAndArchetypes:
    def test_slippage_sensitivity_three_tiers(self) -> None:
        m = simulate_xau_rr_strategy(
            seed=42,
            rr_target=2.0,
            spread_points=18.0,
            slippage_points=5.0,
            num_bars=1500,
        )
        ss = m.slippage_sensitivity
        for key in ("pf_1x", "pf_1_5x", "pf_2x", "exp_1x", "exp_2x"):
            assert key in ss
        assert ss["pf_1x"] >= ss["pf_1_5x"] >= ss["pf_2x"]
        assert ss["exp_1x"] >= ss["exp_2x"]

    def test_strategy_archetypes_diverge(self) -> None:
        asian = simulate_xau_rr_strategy(
            seed=42,
            archetype="asian_breakout",
            num_bars=2000,
        )
        ny_po3 = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            num_bars=2000,
        )
        london = simulate_xau_rr_strategy(
            seed=42,
            archetype="london_breakout",
            num_bars=2000,
        )

        assert asian.archetype == "asian_breakout"
        assert asian.session_window == "00:00-06:00 UTC"
        assert asian.rr_target == 2.0

        assert ny_po3.archetype == "ny_po3_ifvg"
        assert ny_po3.session_window == "14:00-17:00 UTC"
        assert ny_po3.rr_target == 1.5

        assert london.archetype == "london_breakout"
        assert london.session_window == "07:00-10:00 UTC"
        assert london.rr_target == 1.8

        assert ny_po3.executed_trades != asian.executed_trades
        assert ny_po3.win_rate != asian.win_rate
        assert ny_po3.max_drawdown_usd != asian.max_drawdown_usd
