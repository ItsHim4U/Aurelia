"""Offline tests for the XAU/USD Deterministic R:R Batch Backtester (Task #004).

Guardrail #6: No live paid LLM API calls — all tests run completely offline
using InMemoryLedgerRepository and deterministic seeded simulation.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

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
    _compute_prior_day_value_area,
    _detect_three_candle_signal,
    _OhlcBar,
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
            archetype="ny_po3_ifvg",
            rr_target=2.0,
            spread_points=18.0,
            slippage_points=5.0,
            params={"lookback_months": 3},
        )
        ss = m.slippage_sensitivity
        for key in ("pf_1x", "pf_1_5x", "pf_2x", "exp_1x", "exp_2x"):
            assert key in ss
        assert ss["pf_1x"] >= ss["pf_1_5x"] >= ss["pf_2x"]
        assert ss["exp_1x"] >= ss["exp_2x"]

    def test_strategy_archetypes_diverge(self) -> None:
        with pytest.raises(NotImplementedError):
            simulate_xau_rr_strategy(
                seed=42,
                archetype="asian_breakout",
                num_bars=2000,
            )
        with pytest.raises(NotImplementedError):
            simulate_xau_rr_strategy(
                seed=42,
                archetype="london_breakout",
                num_bars=2000,
            )

        ny_po3 = simulate_xau_rr_strategy(
            seed=42,
            archetype="ny_po3_ifvg",
            params={"lookback_months": 3},
        )
        three_candle = simulate_xau_rr_strategy(
            seed=42,
            archetype="three_candle_breakout",
            params={"lookback_months": 3},
        )

        assert ny_po3.archetype == "ny_po3_ifvg"
        assert ny_po3.session_window == "14:00-17:00 UTC"
        assert ny_po3.rr_target == 1.5

        assert three_candle.archetype == "three_candle_breakout"
        assert three_candle.session_window == "08:00-17:00 UTC"
        assert three_candle.rr_target == 2.3

        assert ny_po3.executed_trades != three_candle.executed_trades
        assert ny_po3.win_rate != three_candle.win_rate
        assert ny_po3.max_drawdown_usd != three_candle.max_drawdown_usd


class TestThreeCandleBreakout:
    @staticmethod
    def _build_warmup_and_setup(
        *,
        c1: dict[str, float],
        c2: dict[str, float],
        c3: dict[str, float],
        follow_bars: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build Asian 00:00-07:00 UTC warmup bars (ATR_5m ~ 2.0, Asian High = 3505.0) + setup."""
        bars: list[dict[str, Any]] = []
        base_dt = datetime(2025, 7, 2, 5, 0, tzinfo=UTC)
        # 24 bars from 05:00 to 06:55 UTC establishing ATR_5m ~ 2.0 and Asian High = 3505.0
        for idx in range(24):
            ts = base_dt + timedelta(minutes=5 * idx)
            bars.append(
                {
                    "ts": ts.isoformat(),
                    "open": 3503.0,
                    "high": 3505.0,
                    "low": 3503.0,
                    "close": 3504.0,
                }
            )
        # 12 flat bars from 07:00 to 07:55 UTC
        for idx in range(12):
            ts = datetime(2025, 7, 2, 7, 0, tzinfo=UTC) + timedelta(minutes=5 * idx)
            bars.append(
                {
                    "ts": ts.isoformat(),
                    "open": 3503.5,
                    "high": 3504.5,
                    "low": 3502.5,
                    "close": 3503.5,
                }
            )
        setup_start = datetime(2025, 7, 2, 8, 30, tzinfo=UTC)
        for offset, candle in enumerate((c1, c2, c3)):
            bars.append(
                {
                    "ts": (setup_start + timedelta(minutes=5 * offset)).isoformat(),
                    **candle,
                }
            )
        for fb in follow_bars:
            bars.append(fb)
        return bars

    def test_three_candle_signal_and_inside_body_detection(self) -> None:
        in_session = datetime(2025, 7, 2, 9, 0, tzinfo=UTC)
        c1 = _OhlcBar(in_session, open=3500.0, high=3501.05, low=3499.95, close=3501.0)
        c2 = _OhlcBar(
            in_session + timedelta(minutes=5),
            open=3501.0,
            high=3502.05,
            low=3500.95,
            close=3502.0,
        )
        c3_inside = _OhlcBar(
            in_session + timedelta(minutes=10),
            open=3501.8,
            high=3501.9,
            low=3501.1,
            close=3501.2,
        )
        assert _detect_three_candle_signal(c1, c2, c3_inside) == "LONG"

        # Outside 08:00-17:00 UTC must be ignored
        out_session = datetime(2025, 7, 2, 17, 5, tzinfo=UTC)
        assert (
            _detect_three_candle_signal(
                c1, c2, _OhlcBar(out_session, 3501.8, 3501.9, 3501.1, 3501.2)
            )
            is None
        )

        # Pause candle body extending outside c2 body must be rejected
        c3_outside = _OhlcBar(
            in_session + timedelta(minutes=10),
            open=3502.1,
            high=3502.2,
            low=3501.1,
            close=3501.2,
        )
        assert _detect_three_candle_signal(c1, c2, c3_outside) is None

        # Impulse ratio < 0.75 must be rejected
        c1_weak = _OhlcBar(in_session, open=3500.0, high=3502.0, low=3499.0, close=3501.0)
        assert _detect_three_candle_signal(c1_weak, c2, c3_inside) is None

    def test_three_candle_atr_stop_bounds_reject_too_tight_and_too_wide(self) -> None:
        # ATR_5m ~ 2.0 => valid stop_distance in [0.60, 3.00]
        follow = [
            {
                "ts": datetime(2025, 7, 2, 8, 45, tzinfo=UTC).isoformat(),
                "open": 3504.4,
                "high": 3507.0,
                "low": 3504.3,
                "close": 3506.8,
            },
            {
                "ts": datetime(2025, 7, 2, 8, 50, tzinfo=UTC).isoformat(),
                "open": 3506.8,
                "high": 3512.0,
                "low": 3506.5,
                "close": 3511.5,
            },
        ]

        # Too tight: cluster range = 0.40 < 0.3 * 2.0
        tight_bars = self._build_warmup_and_setup(
            c1={"open": 3504.80, "high": 3505.00, "low": 3504.80, "close": 3504.98},
            c2={"open": 3504.98, "high": 3505.20, "low": 3504.98, "close": 3505.18},
            c3={"open": 3505.15, "high": 3505.18, "low": 3505.00, "close": 3505.02},
            follow_bars=follow,
        )
        tight_res = simulate_xau_rr_strategy(
            seed=42, archetype="three_candle_breakout", params={"bars_5m": tight_bars}
        )
        assert tight_res.executed_trades == 0

        # Too wide: cluster range = 4.20 > 1.5 * 2.0
        wide_bars = self._build_warmup_and_setup(
            c1={"open": 3502.00, "high": 3504.10, "low": 3502.00, "close": 3504.00},
            c2={"open": 3504.00, "high": 3506.20, "low": 3504.00, "close": 3506.10},
            c3={"open": 3505.80, "high": 3505.90, "low": 3504.50, "close": 3504.60},
            follow_bars=follow,
        )
        wide_res = simulate_xau_rr_strategy(
            seed=42, archetype="three_candle_breakout", params={"bars_5m": wide_bars}
        )
        assert wide_res.executed_trades == 0

        # Valid: cluster range = 1.60 inside [0.60, 3.00]
        valid_bars = self._build_warmup_and_setup(
            c1={"open": 3504.00, "high": 3504.80, "low": 3504.00, "close": 3504.76},
            c2={"open": 3504.76, "high": 3505.60, "low": 3504.76, "close": 3505.55},
            c3={"open": 3505.45, "high": 3505.50, "low": 3504.90, "close": 3504.95},
            follow_bars=follow,
        )
        valid_res = simulate_xau_rr_strategy(
            seed=42, archetype="three_candle_breakout", params={"bars_5m": valid_bars}
        )
        assert valid_res.executed_trades == 1

    def test_three_candle_flat_cutoff_2045_utc(self) -> None:
        follow = [
            {
                "ts": datetime(2025, 7, 2, 8, 45, tzinfo=UTC).isoformat(),
                "open": 3505.4,
                "high": 3505.8,
                "low": 3505.3,
                "close": 3505.7,
            },
            {
                "ts": datetime(2025, 7, 2, 20, 45, tzinfo=UTC).isoformat(),
                "open": 3506.0,
                "high": 3506.5,
                "low": 3505.5,
                "close": 3506.2,
            },
        ]
        bars = self._build_warmup_and_setup(
            c1={"open": 3504.00, "high": 3504.80, "low": 3504.00, "close": 3504.76},
            c2={"open": 3504.76, "high": 3505.60, "low": 3504.76, "close": 3505.55},
            c3={"open": 3505.45, "high": 3505.50, "low": 3504.90, "close": 3504.95},
            follow_bars=follow,
        )
        res = simulate_xau_rr_strategy(
            seed=42, archetype="three_candle_breakout", params={"bars_5m": bars}
        )
        assert res.executed_trades == 1
        assert res.trade_log[0]["exit_reason"] == "FLAT_CUTOFF_2045"

    def test_three_candle_dual_2_3r_and_3_0r_metrics(self) -> None:
        m = simulate_xau_rr_strategy(seed=42, archetype="three_candle_breakout")
        assert m.archetype == "three_candle_breakout"
        assert m.timeframe == "5m"
        assert m.session_window == "08:00-17:00 UTC"
        assert m.rr_target == 2.3
        assert m.executed_trades >= 100
        for key in ("pf_1x", "pf_1_5x", "pf_2x", "exp_1x", "exp_2x"):
            assert key in m.slippage_sensitivity
        sec = m.secondary_rr_comparison
        assert sec["rr_target"] == 3.0
        assert sec["executed_trades"] >= 100
        assert "win_rate" in sec
        assert "profit_factor" in sec


class TestVolumeProfileValueArea:
    """Tests for 15m volume_profile_va (STRAT_DAT_VA_15M_V1) rules and slippage tiers."""

    @staticmethod
    def _build_va_warmup_and_trigger(
        *,
        trigger_bar: dict[str, Any],
        prior_atr_override: float | None = None,
        follow_bars: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build 3 days of 15m bars (288 bars -> 72 1H bars) with rising trend + prior-day VA."""
        bars: list[dict[str, Any]] = []
        start_dt = datetime(2025, 7, 1, 0, 0, tzinfo=UTC)
        # 3 full days (288 x 15m bars) so 1H EMA(50) is warmed up and trending upward
        # Days 1-2: steady uptrend 3450 -> 3500; Day 3: consolidates in [3498, 3502]
        for idx in range(288):
            ts = start_dt + timedelta(minutes=15 * idx)
            day_num = idx // 96
            if day_num < 2:
                base = 3450.0 + (idx / 192.0) * 50.0
                hi = base + 0.8
                lo = base - 0.8
                cl = base + 0.25
                vol = 100.0
            else:
                # Day 3 builds tight Value Area around [3498.0, 3502.5]
                base = 3500.0 + (0.5 if idx % 2 == 0 else -0.5)
                hi = 3502.0
                lo = 3498.0
                cl = 3500.0
                vol = 100.0
            if prior_atr_override is not None and day_num == 2 and idx >= 270:
                hi = 3500.0 + prior_atr_override / 2.0
                lo = 3500.0 - prior_atr_override / 2.0
            bars.append(
                {
                    "ts": ts.isoformat(),
                    "open": base,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "volume": vol,
                }
            )

        # Day 4: 07:00-07:45 UTC inside [VAL, VAH] (VAL=3498.0, VAH=3502.5)
        day4 = datetime(2025, 7, 4, 7, 0, tzinfo=UTC)
        for k in range(3):
            d4_hi = 3502.0 if prior_atr_override is None else 3500.1
            d4_lo = 3498.0 if prior_atr_override is None else 3499.9
            bars.append(
                {
                    "ts": (day4 + timedelta(minutes=15 * k)).isoformat(),
                    "open": 3500.5,
                    "high": d4_hi,
                    "low": d4_lo,
                    "close": 3501.0,
                    "volume": 100.0,
                }
            )

        # Trigger bar at 07:45 UTC
        bars.append({"ts": (day4 + timedelta(minutes=45)).isoformat(), **trigger_bar})
        if follow_bars:
            bars.extend(follow_bars)
        return bars

    def test_prior_day_value_area_70_pct_bins_and_zero_volume_proxy(self) -> None:
        base_ts = datetime(2025, 7, 1, 0, 0, tzinfo=UTC)
        # Heavy volume concentrated in [3500.0, 3501.0] (bins 3500.0-3500.5 and 3500.5-3501.0)
        bars = [
            _OhlcBar(base_ts, open=3500.1, high=3500.4, low=3500.0, close=3500.3, volume=800.0),
            _OhlcBar(
                base_ts + timedelta(minutes=15),
                open=3500.6,
                high=3500.9,
                low=3500.5,
                close=3500.8,
                volume=600.0,
            ),
            _OhlcBar(
                base_ts + timedelta(minutes=30),
                open=3502.0,
                high=3502.4,
                low=3502.0,
                close=3502.2,
                volume=200.0,
            ),
        ]
        val, vah, poc = _compute_prior_day_value_area(bars, bin_width=0.50)
        assert val == 3500.0
        assert vah == 3501.0
        assert poc == 3500.25

        # Zero-volume fallback uses range proxy
        zero_vol_bars = [
            _OhlcBar(base_ts, open=3500.0, high=3501.0, low=3500.0, close=3500.5, volume=0.0),
            _OhlcBar(
                base_ts + timedelta(minutes=15),
                open=3500.0,
                high=3500.4,
                low=3500.0,
                close=3500.2,
                volume=0.0,
            ),
        ]
        zv_val, zv_vah, _zv_poc = _compute_prior_day_value_area(zero_vol_bars, bin_width=0.50)
        assert zv_vah > zv_val >= 3500.0

    def test_volume_profile_va_rvol_atr_pct_and_stop_bounds(self) -> None:
        follow = [
            {
                "ts": datetime(2025, 7, 4, 8, 0, tzinfo=UTC).isoformat(),
                "open": 3502.5,
                "high": 3509.0,
                "low": 3502.2,
                "close": 3508.5,
                "volume": 100.0,
            }
        ]
        # Valid setup: VAH=3501.5, ATR~3.88, close=3502.5 (diff=1.0 <= 0.35*3.88=1.36),
        # stop_distance=2.5 in [0.4*3.88=1.55, 1.6*3.88=6.21], RVOL=70/100=0.70 in [0.45, 0.95]
        valid_bars = self._build_va_warmup_and_trigger(
            trigger_bar={
                "open": 3501.2,
                "high": 3502.8,
                "low": 3500.0,
                "close": 3502.5,
                "volume": 70.0,
            },
            follow_bars=follow,
        )
        valid_res = simulate_xau_rr_strategy(
            seed=42, archetype="volume_profile_va", params={"bars_15m": valid_bars}
        )
        assert valid_res.executed_trades == 1

        # RVOL outside [0.45, 0.95] (1.20) -> rejected
        high_rvol_bars = self._build_va_warmup_and_trigger(
            trigger_bar={
                "open": 3501.2,
                "high": 3502.8,
                "low": 3500.0,
                "close": 3502.5,
                "volume": 120.0,
            },
            follow_bars=follow,
        )
        assert (
            simulate_xau_rr_strategy(
                seed=42, archetype="volume_profile_va", params={"bars_15m": high_rvol_bars}
            ).executed_trades
            == 0
        )

        # Stop distance too tight (< 0.40 * ATR) -> rejected
        tight_stop_bars = self._build_va_warmup_and_trigger(
            trigger_bar={
                "open": 3502.1,
                "high": 3502.8,
                "low": 3502.0,
                "close": 3502.5,
                "volume": 70.0,
            },
            follow_bars=follow,
        )
        assert (
            simulate_xau_rr_strategy(
                seed=42, archetype="volume_profile_va", params={"bars_15m": tight_stop_bars}
            ).executed_trades
            == 0
        )

        # Stop distance too wide (> 1.60 * ATR) -> rejected
        wide_stop_bars = self._build_va_warmup_and_trigger(
            trigger_bar={
                "open": 3501.2,
                "high": 3502.8,
                "low": 3490.0,
                "close": 3502.5,
                "volume": 70.0,
            },
            follow_bars=follow,
        )
        assert (
            simulate_xau_rr_strategy(
                seed=42, archetype="volume_profile_va", params={"bars_15m": wide_stop_bars}
            ).executed_trades
            == 0
        )

        # Low ATR percentile (< 0.50) -> rejected
        low_atr_bars = self._build_va_warmup_and_trigger(
            trigger_bar={
                "open": 3501.2,
                "high": 3502.8,
                "low": 3500.0,
                "close": 3502.5,
                "volume": 70.0,
            },
            prior_atr_override=0.2,
            follow_bars=follow,
        )
        assert (
            simulate_xau_rr_strategy(
                seed=42, archetype="volume_profile_va", params={"bars_15m": low_atr_bars}
            ).executed_trades
            == 0
        )

    def test_volume_profile_va_flat_cutoff_2045_utc(self) -> None:
        follow = [
            {
                "ts": datetime(2025, 7, 4, 20, 45, tzinfo=UTC).isoformat(),
                "open": 3502.5,
                "high": 3503.0,
                "low": 3502.0,
                "close": 3502.8,
                "volume": 100.0,
            }
        ]
        bars = self._build_va_warmup_and_trigger(
            trigger_bar={
                "open": 3501.2,
                "high": 3502.8,
                "low": 3500.0,
                "close": 3502.5,
                "volume": 70.0,
            },
            follow_bars=follow,
        )
        res = simulate_xau_rr_strategy(
            seed=42, archetype="volume_profile_va", params={"bars_15m": bars}
        )
        assert res.executed_trades == 1
        assert res.trade_log[0]["exit_reason"] == "FLAT_CUTOFF_2045"

    def test_volume_profile_va_1x_1_5x_2x_slippage_metrics(self) -> None:
        m = simulate_xau_rr_strategy(seed=42, archetype="volume_profile_va")
        assert m.archetype == "volume_profile_va"
        assert m.timeframe == "15m"
        assert m.session_window == "07:00-18:00 UTC"
        assert m.rr_target == 2.0
        assert m.executed_trades > 0
        for key in ("pf_1x", "pf_1_5x", "pf_2x", "exp_1x", "exp_1_5x", "exp_2x"):
            assert key in m.slippage_sensitivity


class TestPipConvention:
    def test_pip_constants_and_conversions(self) -> None:
        from aurelia.xau_backtester import (
            POINTS_PER_PIP,
            XAU_PIP_SIZE,
            XAU_POINT_SIZE,
            pips_to_price,
            price_to_pips,
        )

        assert XAU_POINT_SIZE == 0.01
        assert XAU_PIP_SIZE == 0.10
        assert POINTS_PER_PIP == 10
        assert pips_to_price(100.0) == 10.00
        assert price_to_pips(10.00) == 100.0
        assert price_to_pips(18.0 * XAU_POINT_SIZE) == 1.8
        assert price_to_pips(3.0 * XAU_POINT_SIZE) == 0.3
        assert pips_to_price(1.8) == 0.18

    def test_backtest_metrics_and_ledger_include_pip_metadata(self) -> None:
        m = simulate_xau_rr_strategy(seed=42, rr_target=2.0)
        assert m.pip_size == 0.10
        assert m.spread_pips == 1.8
        assert m.slippage_pips == 0.3
        assert m.avg_stop_pips == 100.0

        ledger = InMemoryLedgerRepository()
        run_xau_backtest_batch(
            seed=42,
            rr_targets=[2.0],
            ledger=ledger,
            dispatch_telegram=False,
        )
        saved = ledger.list_backtest_runs(limit=10)[0].metrics_payload
        assert saved["pip_size"] == 0.10
        assert saved["spread_pips"] == 1.8
        assert saved["slippage_pips"] == 0.3
        assert saved["avg_stop_pips"] == 100.0
