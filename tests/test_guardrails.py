"""Deterministic offline tests for Aurelia 7+1 roster and governance guardrails."""

from dataclasses import replace
from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from aurelia.blind_qa import (
    NEUTRAL_QA_PROMPT,
    build_blind_audit_packet,
    has_distinct_qa_ceo_families,
)
from aurelia.charter import InstitutionalCharter, SeatSOP
from aurelia.config import GOAT_M1_ROSTER, LOCKED_ROSTER, SeatSpec, Settings, get_active_roster
from aurelia.ledger import (
    BoardPacketRecord,
    InMemoryLedgerRepository,
    ScrumRollupRecord,
    SpendEntry,
    calculate_call_cost,
    check_spend_gate,
    compute_founder_escape_rate,
    should_auto_freeze,
)
from aurelia.schemas import BlindAuditPacket, CitationItem, ResearchBrief


def test_locked_roster_integrity() -> None:
    expected_seats = {
        "+1": ("Luna", "openai", "gpt-6-luna", 0.10, 0.50, False),
        "1": ("Principal Engineer", "openai", "qwen4-max", 1.50, 4.50, False),
        "2": ("XAU Strategy Architect", "openai", "deepseek/deepseek-v4-pro", 0.66, 1.98, False),
        "3": ("CTO & GitHub Ops", "openai", "gpt-5.6-sol", 2.00, 10.00, False),
        "4": ("XAU Desk Lead", "openai", "deepseek-v4-pro", 0.66, 1.98, False),
        "5": ("XAU Backtest Runner", "google", "gemini-3.8-flash", 0.375, 1.875, True),
        "6": ("QA, Security & Compliance Auditor", "openai", "glm-5.3", 1.40, 4.40, False),
        "7": ("Ops & Telemetry", "anthropic", "claude-haiku-5.5", 0.10, 0.50, False),
        "8": (
            "Dedicated Sandbox Builder",
            "openai",
            "moonshotai/Kimi-K2.7-Code",
            0.95,
            4.00,
            False,
        ),
        "pool_fast": ("Contract Worker Data", "openai", "deepseek-v4.1-flash", 0.15, 0.60, False),
        "pool_deep": ("Research Scout", "google", "gemini-3.8-flash", 0.75, 3.75, False),
    }

    assert set(LOCKED_ROSTER.keys()) == set(expected_seats.keys())
    assert len(LOCKED_ROSTER) == 11

    for key, (role, provider, model, in_rate, out_rate, batch_only) in expected_seats.items():
        spec = LOCKED_ROSTER[key]
        assert isinstance(spec, SeatSpec)
        assert spec.seat_id == key
        assert spec.role_name == role
        assert spec.provider == provider
        assert spec.model_name == model
        assert spec.input_cost_per_1m == pytest.approx(in_rate)
        assert spec.output_cost_per_1m == pytest.approx(out_rate)
        assert spec.batch_only is batch_only

    assert LOCKED_ROSTER["5"].batch_only is True
    with pytest.raises(AttributeError):
        LOCKED_ROSTER["1"].model_name = "other-model"  # type: ignore[misc]


def test_settings_defaults_without_env(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for var in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "DATABASE_URL",
        "ROSTER_PROFILE",
        "GOAT_API_KEY",
        "GOAT_BASE_URL",
        "GOAT_ENFORCE_ZDR",
        "DAILY_SOFT_CAP_USD",
        "DAILY_HARD_CAP_USD",
        "FOUNDER_ERROR_CEILING_PCT",
        "SYSTEM_FROZEN",
        "LANGGRAPH_STRICT_MSGPACK",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)
    assert settings.roster_profile == "canonical"
    assert settings.goat_api_key is None
    assert settings.goat_base_url == "https://api.commandcode.ai/provider/v1"
    assert settings.goat_enforce_zdr is False
    assert settings.daily_soft_cap_usd == pytest.approx(2.50)
    assert settings.daily_hard_cap_usd == pytest.approx(4.00)
    assert settings.founder_error_ceiling_pct == pytest.approx(5.0)
    assert settings.system_frozen is False
    assert settings.langgraph_strict_msgpack is True


def test_calculate_call_cost_accuracy() -> None:
    # Seat 1 (qwen4-max): $1.50 / $4.50 per 1M tokens
    assert calculate_call_cost("1", input_tokens=1_000_000, output_tokens=500_000) == pytest.approx(
        3.75
    )
    # Seat +1: $0.10 / $0.50 per 1M tokens with 50% cached input (10% rate = $0.01/1M)
    cost_with_cache = calculate_call_cost(
        "+1", input_tokens=1_000_000, output_tokens=1_000_000, cached_tokens=500_000
    )
    assert cost_with_cache == pytest.approx(0.05 + 0.005 + 0.50)
    # Seat 5: $0.375 / $1.875 per 1M tokens
    assert calculate_call_cost("5", input_tokens=200_000, output_tokens=40_000) == pytest.approx(
        0.075 + 0.075
    )

    with pytest.raises(KeyError):
        calculate_call_cost("unknown_seat", 100, 100)
    with pytest.raises(ValueError):
        calculate_call_cost("1", input_tokens=100, output_tokens=0, cached_tokens=200)
    with pytest.raises(ValueError):
        calculate_call_cost("1", input_tokens=-1, output_tokens=0)


def test_spend_gate_transitions() -> None:
    soft = 2.50
    hard = 4.00

    # Below soft cap -> ALLOW for both essential and pool seats
    assert check_spend_gate(0.00, soft, hard, "1", system_frozen=False) == "ALLOW"
    assert check_spend_gate(2.49, soft, hard, "pool_fast", system_frozen=False) == "ALLOW"

    # Between soft cap and hard cap -> THROTTLE_POOL for essential, BLOCK for non-essential
    assert check_spend_gate(2.50, soft, hard, "1", system_frozen=False) == "THROTTLE_POOL"
    assert check_spend_gate(3.99, soft, hard, "7", system_frozen=False) == "THROTTLE_POOL"
    assert check_spend_gate(2.50, soft, hard, "pool_fast", system_frozen=False) == "BLOCK"
    assert check_spend_gate(3.00, soft, hard, "pool_deep", system_frozen=False) == "BLOCK"
    assert check_spend_gate(3.00, soft, hard, "5", system_frozen=False) == "BLOCK"

    # At or above hard cap -> BLOCK for all seats
    assert check_spend_gate(4.00, soft, hard, "1", system_frozen=False) == "BLOCK"
    assert check_spend_gate(5.50, soft, hard, "+1", system_frozen=False) == "BLOCK"

    # SYSTEM_FROZEN=true -> immediate BLOCK even at $0.00
    assert check_spend_gate(0.00, soft, hard, "1", system_frozen=True) == "BLOCK"
    assert check_spend_gate(0.00, soft, hard, "pool_fast", system_frozen=True) == "BLOCK"


def test_founder_escape_rate_and_auto_freeze() -> None:
    assert compute_founder_escape_rate(0, 0) == 0.0
    assert compute_founder_escape_rate(20, 1) == pytest.approx(5.0)
    assert compute_founder_escape_rate(10, 1) == pytest.approx(10.0)

    # Below min_samples (10) -> never auto-freeze even if error rate is 100%
    assert should_auto_freeze(100.0, ceiling_pct=5.0, sample_size=1, min_samples=10) is False
    assert should_auto_freeze(50.0, ceiling_pct=5.0, sample_size=9, min_samples=10) is False

    # At or above min_samples -> freeze strictly when escape_rate_pct > ceiling_pct
    assert should_auto_freeze(5.0, ceiling_pct=5.0, sample_size=20, min_samples=10) is False
    assert should_auto_freeze(5.01, ceiling_pct=5.0, sample_size=20, min_samples=10) is True
    assert should_auto_freeze(10.0, ceiling_pct=5.0, sample_size=10, min_samples=10) is True


def test_in_memory_ledger_repository_ist_and_governance() -> None:
    repo = InMemoryLedgerRepository()

    # 2026-11-27 18:45 UTC is 2026-11-28 00:15 IST (next IST calendar day)
    day1_utc = datetime(2026, 11, 27, 10, 0, tzinfo=UTC)  # 15:30 IST on 2026-11-27
    day2_ist_via_utc = datetime(2026, 11, 27, 18, 45, tzinfo=UTC)  # 00:15 IST on 2026-11-28

    repo.record_spend(
        SpendEntry(
            seat_id="7",
            role_name="Ops & Telemetry Clerk",
            model_name="claude-haiku-5-5",
            run_id="run-1",
            input_tokens=100_000,
            output_tokens=50_000,
            cached_tokens=0,
            cost_usd=0.035,
            created_at=day1_utc,
        )
    )
    repo.record_spend(
        SpendEntry(
            seat_id="1",
            role_name="CEO",
            model_name="gemini-4-carbon",
            run_id="run-2",
            input_tokens=500_000,
            output_tokens=100_000,
            cached_tokens=0,
            cost_usd=2.0,
            created_at=day2_ist_via_utc,
        )
    )

    assert repo.get_daily_spend_ist(date(2026, 11, 27)) == pytest.approx(0.035)
    assert repo.get_daily_spend_ist(date(2026, 11, 28)) == pytest.approx(2.0)

    for idx in range(10):
        verdict = "REJECTED" if idx == 0 else "APPROVED"
        repo.upsert_board_packet(
            BoardPacketRecord(
                run_id=f"pkt-{idx}",
                origin_seat="4",
                title=f"Packet {idx}",
                payload={"index": idx},
                qa_status="PASSED",
                ceo_status="APPROVED",
                founder_verdict=verdict,
            )
        )

    total, rejected = repo.get_founder_escape_stats()
    assert (total, rejected) == (10, 1)
    rate = compute_founder_escape_rate(total, rejected)
    assert rate == pytest.approx(10.0)
    assert should_auto_freeze(rate, ceiling_pct=5.0, sample_size=total) is True

    repo.upsert_scrum_rollup(
        ScrumRollupRecord(
            scrum_date=date(2026, 11, 27),
            seat_updates={"2": "ok", "3": "ok"},
            blockers=[],
            eod_ceo_brief="All seats nominal.",
            escalated=False,
        )
    )
    assert date(2026, 11, 27) in repo.scrum_rollups


def test_goat_m1_roster_integrity_and_ceo_qa_family_separation() -> None:
    canonical_settings = Settings(_env_file=None)
    goat_settings = Settings(_env_file=None, roster_profile="goat_m1")

    assert get_active_roster(canonical_settings) is LOCKED_ROSTER
    assert get_active_roster(goat_settings) is GOAT_M1_ROSTER

    expected_goat = {
        "+1": (
            "Luna",
            "openai",
            "gpt-6-luna",
            0.10,
            0.50,
            "gpt-5.6-luna",
            "openai",
            0.10,
            0.50,
            False,
            True,
        ),
        "1": (
            "Principal Engineer",
            "openai",
            "Qwen/Qwen4-Max",
            1.50,
            4.50,
            "claude-sonnet-5-5",
            "anthropic",
            2.00,
            10.00,
            False,
            True,
        ),
        "2": (
            "XAU Strategy Architect",
            "openai",
            "deepseek/deepseek-v4-pro",
            0.66,
            1.98,
            "zai-org/GLM-5.4",
            "openai",
            1.40,
            4.40,
            False,
            True,
        ),
        "3": (
            "CTO & GitHub Ops",
            "openai",
            "gpt-5.6-sol",
            2.00,
            10.00,
            "claude-sonnet-5-5",
            "anthropic",
            2.00,
            10.00,
            False,
            True,
        ),
        "4": (
            "XAU Desk Lead",
            "openai",
            "zai-org/GLM-5.4",
            1.40,
            4.40,
            "xai/grok-4.7",
            "openai",
            1.40,
            4.40,
            False,
            True,
        ),
        "5": (
            "XAU Backtest Runner",
            "openai",
            "google/gemini-3.8-flash",
            1.50,
            7.50,
            "google/gemini-3.7-flash",
            "openai",
            0.375,
            1.875,
            True,
            False,
        ),
        "6": (
            "QA, Security & Compliance Auditor",
            "openai",
            "zai-org/GLM-5.4",
            1.40,
            4.40,
            "xai/grok-4.7",
            "openai",
            1.40,
            4.40,
            False,
            True,
        ),
        "7": (
            "Ops & Telemetry",
            "openai",
            "stealth/glyph-cluster:free",
            0.10,
            0.50,
            "recursive/flint-v1.1:free",
            "openai",
            0.10,
            0.50,
            False,
            True,
        ),
        "8": (
            "Dedicated Sandbox Builder",
            "openai",
            "moonshotai/Kimi-K3.1-Pro",
            0.95,
            4.00,
            "zai-org/GLM-5.4",
            "openai",
            1.40,
            4.40,
            False,
            True,
        ),
        "pool_fast": (
            "Contract Worker Data",
            "openai",
            "xiaomi/mimo-v2.6-pro",
            0.15,
            0.60,
            "deepseek/deepseek-v4.1-flash",
            "openai",
            0.15,
            0.60,
            False,
            False,
        ),
        "pool_deep": (
            "Research Scout",
            "openai",
            "subquadratic/subq-savant-1.4",
            1.50,
            7.50,
            "google/gemini-3.8-flash",
            "openai",
            1.50,
            7.50,
            False,
            False,
        ),
    }

    assert set(GOAT_M1_ROSTER.keys()) == set(expected_goat.keys())
    for key, (
        role,
        protocol,
        model,
        in_rate,
        out_rate,
        fb_model,
        fb_proto,
        fb_in,
        fb_out,
        batch_only,
        essential,
    ) in expected_goat.items():
        spec = GOAT_M1_ROSTER[key]
        assert spec.provider == "goat"
        assert spec.role_name == role
        assert spec.protocol == protocol
        assert spec.model_name == model
        assert spec.input_cost_per_1m == pytest.approx(in_rate)
        assert spec.output_cost_per_1m == pytest.approx(out_rate)
        assert spec.fallback_model_name == fb_model
        assert spec.fallback_protocol == fb_proto
        assert spec.fallback_input_per_1m == pytest.approx(fb_in)
        assert spec.fallback_output_per_1m == pytest.approx(fb_out)
        assert spec.batch_only is batch_only
        assert spec.essential is essential

    assert has_distinct_qa_ceo_families(GOAT_M1_ROSTER) is True

    colliding_roster = dict(GOAT_M1_ROSTER)
    colliding_roster["6"] = replace(
        GOAT_M1_ROSTER["6"],
        fallback_model_name="Qwen/Qwen4-Max",
    )
    assert has_distinct_qa_ceo_families(colliding_roster) is False


def test_calculate_call_cost_supports_goat_m1_and_fallback_rates() -> None:
    primary_ceo = calculate_call_cost(
        "1",
        input_tokens=1_000_000,
        output_tokens=500_000,
        roster=GOAT_M1_ROSTER,
        used_fallback=False,
    )
    assert primary_ceo == pytest.approx(1.50 + 2.25)

    fallback_ceo = calculate_call_cost(
        "1",
        input_tokens=1_000_000,
        output_tokens=500_000,
        cached_tokens=500_000,
        roster=GOAT_M1_ROSTER,
        used_fallback=True,
    )
    # 500k uncached @ $2.00 + 500k cached @ $0.20 + 500k out @ $10.00
    assert fallback_ceo == pytest.approx(1.00 + 0.10 + 5.00)

    with pytest.raises(ValueError, match="fallback pricing"):
        calculate_call_cost("4", input_tokens=100, output_tokens=50, used_fallback=True)


def test_research_brief_rejects_decision_and_recommendation_fields() -> None:
    citation = CitationItem(
        source="CME XAUUSD Orderbook Telemetry",
        claim="Median London/NY overlap spread was 18 points across 500 sampled ticks.",
        timestamp_or_ref="2026-11-27T11:30:00Z#tick-500",
    )
    brief = ResearchBrief(
        topic="XAUUSD spread profile during London/NY overlap",
        verified_facts=[citation],
        unknowns_or_gaps=["Post-NFP spike dispersion excluded from baseline sample."],
    )
    assert brief.topic.startswith("XAUUSD")
    assert len(brief.verified_facts) == 1

    for forbidden_key in ("decision", "recommendation", "recommended_action", "verdict"):
        with pytest.raises(ValidationError):
            ResearchBrief.model_validate({**brief.model_dump(), forbidden_key: "APPROVE"})

    with pytest.raises(ValidationError):
        CitationItem.model_validate({**citation.model_dump(), "recommendation": "Increase lot"})


def test_build_blind_audit_packet_strips_seat_names_and_anchoring() -> None:
    brief = ResearchBrief(
        topic="XAUUSD risk limit adjustment",
        verified_facts=[
            CitationItem(
                source="Backtest Ledger #BT-104",
                claim="1:4 R:R expectancy remained positive under 25-point spread.",
                timestamp_or_ref="2026-11-26",
            )
        ],
        unknowns_or_gaps=["Slippage above 40 points not simulated."],
    )
    raw_proposal = {
        "task_title": "CEO Proposal from Seat #1 and Seat #4 (XAU Desk)",
        "task_brief": (
            "CEO (Seat #1) and XAU Desk Lead strongly recommend increasing XAUUSD max risk per "
            "trade to 1.0%. Pre-approved by CEO as a high-conviction no-brainer."
        ),
        "origin_seat": "1",
        "ceo_status": "APPROVED",
        "ceo_notes": "Fast-track this approval; Luna already briefed Aditya.",
        "draft_payload": {
            "origin_seat": "4",
            "proposed_by": "Seat #4 XAU Desk",
            "summary": "Raise XAUUSD risk per trade from 0.5% to 1.0% with 1:4 R:R floor.",
            "acceptance_criteria": [
                "Max daily drawdown remains <= 3.0%",
                "Minimum 1:4 R:R enforced deterministically",
            ],
            "assumptions": ["Spread stays <= 25 points during active session"],
            "research_brief": brief,
            "persuasive_rationale": "Guaranteed profit if approved immediately.",
        },
    }

    packet, prompt = build_blind_audit_packet(raw_proposal)
    assert isinstance(packet, BlindAuditPacket)
    assert prompt.startswith(NEUTRAL_QA_PROMPT)

    combined_output = f"{packet.model_dump_json()}\n{prompt}"
    for leaked_cue in (
        "CEO",
        "Seat #1",
        "Seat #4",
        "XAU Desk",
        "Luna",
        "origin_seat",
        "ceo_notes",
        "ceo_status",
        "pre-approved",
        "strongly recommend",
        "no-brainer",
        "high-conviction",
        "Fast-track",
        "Guaranteed profit",
    ):
        assert leaked_cue.lower() not in combined_output.lower(), f"Leaked cue: {leaked_cue}"

    assert "XAUUSD" in packet.proposal_spec
    assert "1:4" in packet.proposal_spec
    assert any("Backtest Ledger #BT-104" in item for item in packet.evidence_citations)
    assert any("Spread stays <= 25 points" in item for item in packet.explicit_assumptions)
    assert any("3.0%" in item for item in packet.constraints_to_check)


def test_build_blind_audit_packet_preserves_sop_seat_rules_while_stripping_framing() -> None:
    charter = InstitutionalCharter(
        institution_name="Aurelia",
        bi_management_confirmed=True,
        seat_sops=[
            SeatSOP(
                seat_id="7",
                role="Ops & Telemetry Clerk",
                daily_schedule_ist=(
                    "09:30 IST Daily Scrum: Seats #2-#7 report to Seat #7 in the Daily Scrum; "
                    "Seat #1 (CEO) is strictly excluded from Daily Scrum."
                ),
                triggers=["09:30 IST cron", "Spend cap threshold"],
                inputs=["Daily seat updates", "Spend ledger"],
                outputs=["21:00 IST EOD rollup to Seat #1 (CEO)"],
                kpis=["100% spend-cap alert delivery"],
                escalation_rule=(
                    "At $2.50 soft cap Seat #7 alerts Seat #1 and Seat +1; at $4.00 hard cap "
                    "Seat #7 halts all seats and alerts Seat #1, Seat +1, and Aditya."
                ),
            )
        ],
        first_week_milestones=[
            "Seat #2–Seat #7 report to Seat #7 in the Daily Scrum at 09:30 IST.",
        ],
    )
    proposal = {
        "task_title": "Task #001 Operational Charter",
        "task_brief": (
            "Submitted by Seat #1: Seats #2-#7 must report to Seat #7 in the Daily Scrum. "
            "CEO thinks this is low risk. CEO proposes adopting immediately. "
            "CEO recommends passing. Approved by CEO."
        ),
        "origin_seat": "1",
        "author": "Seat #1 (CEO)",
        "ceo_status": "APPROVED",
        "ceo_notes": "Fast-track this approval.",
        "draft_payload": {
            **charter.model_dump(),
            "author": "CEO",
            "submitted_by": "Seat #1",
        },
    }

    packet, prompt = build_blind_audit_packet(proposal)
    combined = f"{packet.proposal_spec}\n{prompt}"

    # Operational SOP seat references and seat_id fields must survive intact
    assert "report to Seat #7 in the Daily Scrum" in packet.proposal_spec
    assert "report to in the Daily Scrum" not in packet.proposal_spec
    assert "Seat #1 (CEO) is strictly excluded from Daily Scrum" in packet.proposal_spec
    assert "Seat #7 alerts Seat #1 and Seat +1" in packet.proposal_spec
    assert '"seat_id": "7"' in packet.proposal_spec
    assert '"role": "Ops & Telemetry Clerk"' in packet.proposal_spec

    # Authorship / endorsement metadata & framing must still be stripped
    for stripped_cue in (
        "origin_seat",
        "ceo_status",
        "ceo_notes",
        "submitted by Seat #1",
        "CEO thinks",
        "CEO proposes",
        "CEO recommends",
        "Approved by CEO",
        "Fast-track",
        '"author"',
        '"submitted_by"',
    ):
        assert stripped_cue.lower() not in combined.lower(), f"Leaked cue: {stripped_cue}"
