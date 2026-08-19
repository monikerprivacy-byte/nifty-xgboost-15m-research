from __future__ import annotations

import time
from datetime import timedelta

import pytest

from live_gateway import LiveGateway
from utils.operator_formula_engine import build_trade_plan
from utils.prediction_contract_runtime import (
    build_prediction_contract,
    flatten_prediction_contract,
)


def _ce_trade_plan() -> dict[str, float | str]:
    plan = build_trade_plan(
        "CE",
        {
            "anchor_15m_setup_label": "CONTINUATION_BASE",
            "underlying_ltp": 22105.0,
            "accept_zone_low": 22080.0,
            "accept_zone_high": 22100.0,
            "break_level": 22110.0,
            "pullback_ref": 22095.0,
            "nearest_liquidity_above": 22130.0,
            "next_liquidity_above": 22180.0,
            "nearest_liquidity_below": 22060.0,
            "next_liquidity_below": 22020.0,
            "atr_15m": 18.0,
            "atr_1m": 3.6,
            "delta_live": 0.75,
            "theta_per_min": 0.001,
            "mid_price": 60.0,
            "live_option_last": 60.2,
            "spread_pct": 0.004,
            "dte_days": 1.0,
            "contract_quality_score": 82.0,
            "iv_state": "FAIR",
            "moneyness_bucket": "ATM",
            "velocity_15m_norm": 1.0,
            "flow_persistence_norm": 1.0,
            "agreement_norm": 1.0,
            "regime_norm": 1.0,
            "vacuum_norm": 0.9,
            "friction_norm": 0.03,
        },
    )
    plan["eta_to_t1_p50"] = 14.5
    plan["eta_to_t1_p75"] = 19.2
    plan["eta_to_t2_p50"] = 29.5
    plan["speed_bucket"] = "steady"
    return plan


def test_build_prediction_contract_emits_monotonic_barriers_and_virtual_policy() -> None:
    trade_plan = _ce_trade_plan()
    contract = build_prediction_contract(
        {
            "option_type": "CE",
            "selection_confidence_pct": 68.0,
            "composite_confidence_pct": 72.0,
            "contract_tradeability_score": 82.0,
            "is_trade_allowed": True,
            "current_price": 60.2,
            "contract_spread_pct": 0.4,
            "feed_quality_grade": "GREEN",
            "source_alignment_truth_tier": "PAIR_FULL",
        },
        trade_plan=trade_plan,
        bottom_profile={"state_score": 78.0, "gate_pass": True},
    )

    probs = contract["barrier_probabilities_pct"]
    assert contract["version"] == "option_buyer_multi_output_v1"
    assert probs["p_hit_1p3x"] >= probs["p_hit_1p5x"] >= probs["p_hit_2p0x"]
    assert contract["virtual_trade_policy"]["class"] in {"PROBE_1P3X", "FULL_1P5X", "RUNNER_2P0X"}
    assert contract["soft_risk_advisory"]["observer_only"] is True
    assert contract["soft_risk_advisory"]["profile_name"] == "graded_aplus_focus_no_zero"
    assert contract["soft_risk_advisory"]["tier"] in {"A_PLUS", "A", "NORMAL", "CAUTION", "DANGER"}
    assert contract["soft_risk_advisory"]["suggested_size_mult"] > 0.0
    assert contract["observer_surface"]["hint_label"] in {
        "SUPPORT_BELOW_VACUUM",
        "DEMAND_BOUNCE_POWER",
        "VACUUM_ZONE_EDGE",
        "ZONE_NEUTRAL",
        "ZONE_NO_POWER",
    }
    assert contract["observer_surface"]["ce_formula_verified"] is True
    assert contract["observer_surface"]["pe_formula_proven"] is False
    assert contract["dow_context"]["primary_state"] in {"UP", "DOWN", "RANGE"}
    assert contract["dow_context"]["secondary_state"] in {"NORMAL", "COUNTERTREND"}
    assert contract["dow_context"]["confirmation_state"] in {"CONFIRMED", "NON_CONFIRMED"}
    assert contract["dow_context"]["volume_confirm_state"] in {"CONFIRM", "FADE"}
    assert contract["dow_context"]["reversal_state"] in {"INTACT", "REVERSAL_CANDIDATE"}

    flat = flatten_prediction_contract(contract)
    assert flat["prediction_contract_version"] == "option_buyer_multi_output_v1"
    assert flat["entry_option_max_pay"] == pytest.approx(contract["entry_option_max_pay"])
    assert flat["target_confidence_1p3x_pct"] == pytest.approx(probs["p_hit_1p3x"])
    assert "market_mechanics" in contract
    assert "mechanics_session_regime" in flat
    assert "observer_demand_bounce_power_pct" in flat
    assert "observer_vacuum_zone_edge_pct" in flat
    assert "observer_support_anchor_below_pct" in flat
    assert "observer_vacuum_above_support_pct" in flat
    assert "observer_support_reclaim_advantage_pct" in flat
    assert "observer_support_break_risk_pct" in flat
    assert "observer_support_anchor_price" in flat
    assert "observer_contract_support_anchor_price" in flat
    assert "observer_contract_support_anchor_gap_pct" in flat
    assert "observer_contract_bounce_memory_pct" in flat
    assert "observer_contract_support_anchor_strength_pct" in flat
    assert "observer_contract_support_anchor_break_risk_pct" in flat
    assert "observer_contract_support_anchor_rr_1p5x" in flat
    assert "observer_contract_support_anchor_rr_2p0x" in flat
    assert "observer_contract_support_anchor_label" in flat
    assert flat["observer_ce_formula_verified"] is True
    assert flat["observer_pe_formula_proven"] is False
    assert flat["dow_primary_state"] in {"UP", "DOWN", "RANGE"}
    assert flat["dow_confirmation_state"] in {"CONFIRMED", "NON_CONFIRMED"}
    assert isinstance(flat["dow_gate_pass"], bool)
    assert isinstance(flat["dow_gate_reason"], str)
    assert flat["soft_risk_tier"] == contract["soft_risk_advisory"]["tier"]
    assert flat["suggested_size_mult"] == pytest.approx(contract["soft_risk_advisory"]["suggested_size_mult"])
    assert flat["soft_risk_observer_only"] is True


def test_build_prediction_contract_blocks_when_trade_plan_gate_is_blocked() -> None:
    trade_plan = build_trade_plan(
        "CE",
        {
            "anchor_15m_setup_label": "RECLAIM",
            "underlying_ltp": 22105.0,
            "accept_zone_low": 22090.0,
            "accept_zone_high": 22110.0,
            "break_level": 22112.0,
            "pullback_ref": 22100.0,
            "nearest_liquidity_above": 22140.0,
            "next_liquidity_above": 22190.0,
            "atr_15m": 18.0,
            "atr_1m": 4.0,
            "delta_live": 0.30,
            "theta_per_min": 0.03,
            "mid_price": 100.0,
            "live_option_last": 150.0,
            "spread_pct": 0.012,
            "dte_days": 1.0,
            "contract_quality_score": 82.0,
            "iv_state": "SLIGHTLY_RICH",
            "moneyness_bucket": "ATM",
            "velocity_15m_norm": 0.50,
            "flow_persistence_norm": 0.45,
            "agreement_norm": 0.55,
            "regime_norm": 0.50,
            "vacuum_norm": 0.35,
            "friction_norm": 0.20,
        },
    )
    contract = build_prediction_contract(
        {
            "option_type": "CE",
            "selection_confidence_pct": 64.0,
            "composite_confidence_pct": 58.0,
            "contract_tradeability_score": 79.0,
            "is_trade_allowed": False,
            "current_price": 150.0,
            "contract_spread_pct": 1.2,
            "feed_quality_grade": "AMBER",
            "source_alignment_truth_tier": "PAIR_FULL",
            "entry_block_reason": "max_pay_violated",
        },
        trade_plan=trade_plan,
        bottom_profile={"state_score": 54.0, "gate_pass": False},
    )

    assert contract["gate_state"] == "BLOCK"
    assert contract["gate_reason"] == "max_pay_violated"
    assert contract["virtual_trade_policy"]["class"] == "NO_TRADE"
    assert contract["virtual_trade_policy"]["state"] == "IDLE"
    assert contract["soft_risk_advisory"]["observer_only"] is True
    assert contract["soft_risk_advisory"]["tier"] in {"CAUTION", "DANGER"}
    assert contract["soft_risk_advisory"]["suggested_size_mult"] <= 0.35


def test_build_prediction_contract_can_emit_sub_one_target_probabilities() -> None:
    trade_plan = _ce_trade_plan()
    trade_plan["t1_option_pct"] = 0.0
    trade_plan["t2_option_pct"] = 0.0
    trade_plan["speed_bucket"] = "late"
    trade_plan["trade_grade"] = "C"
    contract = build_prediction_contract(
        {
            "option_type": "CE",
            "selection_confidence_pct": 4.0,
            "composite_confidence_pct": 5.0,
            "contract_tradeability_score": 8.0,
            "is_trade_allowed": False,
            "current_price": 190.0,
            "contract_spread_pct": 6.5,
            "feed_quality_grade": "RED",
            "source_alignment_truth_tier": "PAIR_ISSUE",
            "entry_block_reason": "max_pay_violated",
        },
        trade_plan=trade_plan,
        bottom_profile={"state_score": 10.0, "gate_pass": False},
    )

    probs = contract["barrier_probabilities_pct"]
    assert probs["p_hit_1p3x"] < 1.0
    assert probs["p_hit_1p5x"] < 1.0
    assert probs["p_hit_2p0x"] < 1.0
    assert probs["p_hit_1p3x"] >= probs["p_hit_1p5x"] >= probs["p_hit_2p0x"]


def test_build_prediction_contract_dow_gate_blocks_virtual_open_even_when_base_gate_allow() -> None:
    trade_plan = _ce_trade_plan()
    trade_plan["speed_bucket"] = "steady"
    trade_plan["trade_grade"] = "A"
    contract = build_prediction_contract(
        {
            "option_type": "CE",
            "selection_confidence_pct": 74.0,
            "composite_confidence_pct": 78.0,
            "contract_tradeability_score": 80.0,
            "is_trade_allowed": True,
            "current_price": 60.1,
            "contract_spread_pct": 0.35,
            "feed_quality_grade": "GREEN",
            "source_alignment_truth_tier": "PAIR_FULL",
            # Force Dow non-confirmation despite otherwise decent setup.
            "dir_er_15m_signed": -0.45,
            "dir_er_1h_signed": -0.30,
            "dir_er_4h_signed": 0.34,
            "htf_gap_signed": 0.30,
            "ltf_gap_signed": -0.28,
            "bvc_signed_flow_score": 38.0,
            "tick_signed_volume_score": 41.0,
            "delta_weighted_option_flow_score": 44.0,
            "flow_persistence_score": 42.0,
            "flow_now_score": 46.0,
            "flow_accel_score": 43.0,
            "vacuum_score": 68.0,
            "flow_toxicity_score": 62.0,
            "flow_exhaustion_score": 58.0,
            "depth_pressure_score": 49.0,
            "absorption_score": 47.0,
        },
        trade_plan=trade_plan,
        bottom_profile={"state_score": 76.0, "gate_pass": True},
    )

    assert contract["gate_state"] == "BLOCK"
    assert "dow_" in str(contract["gate_reason"] or "")
    assert contract["dow_context"]["gate_pass"] is False
    assert contract["virtual_trade_policy"]["class"] == "NO_TRADE"


def test_build_prediction_contract_sparse_neutral_dow_abstains_instead_of_forcing_side() -> None:
    trade_plan = _ce_trade_plan()
    trade_plan["speed_bucket"] = "steady"
    trade_plan["trade_grade"] = "A"
    contract = build_prediction_contract(
        {
            "option_type": "CE",
            "selection_confidence_pct": 72.0,
            "composite_confidence_pct": 76.0,
            "contract_tradeability_score": 20.0,
            "is_trade_allowed": True,
            "current_price": 60.2,
            "contract_spread_pct": 6.5,
            "feed_quality_grade": "GREEN",
            "source_alignment_truth_tier": "NO_TRUTH",
            # Keep directional evidence and flow evidence almost flat so the sparse-neutral path must abstain.
            "dir_er_15m_signed": 0.01,
            "dir_er_1h_signed": -0.01,
            "dir_er_4h_signed": 0.0,
            "htf_gap_signed": 0.0,
            "ltf_gap_signed": 0.0,
            "bvc_signed_flow_score": 50.0,
            "tick_signed_volume_score": 50.0,
            "delta_weighted_option_flow_score": 50.0,
            "flow_persistence_score": 50.0,
            "flow_now_score": 50.0,
            "flow_accel_score": 50.0,
            "vacuum_score": 50.0,
            "flow_toxicity_score": 50.0,
            "flow_exhaustion_score": 50.0,
            "depth_pressure_score": 50.0,
            "absorption_score": 50.0,
        },
        trade_plan=trade_plan,
        bottom_profile={"state_score": 76.0, "gate_pass": True},
    )

    flat = flatten_prediction_contract(contract)
    assert contract["gate_state"] == "BLOCK"
    assert "dow_sparse_neutral_abstain" in str(contract["gate_reason"] or "")
    assert contract["dow_context"]["primary_state"] == "RANGE"
    assert contract["dow_context"]["sparse_signal"] is True
    assert contract["dow_context"]["neutral_abstain"] is True
    assert contract["dow_context"]["signal_coverage_pct"] < 8.0
    assert contract["virtual_trade_policy"]["class"] == "NO_TRADE"
    assert flat["dow_sparse_signal"] is True
    assert flat["dow_neutral_abstain"] is True
    assert flat["dow_primary_state"] == "RANGE"
    assert flat["dow_signal_coverage_pct"] < 8.0


def test_build_prediction_contract_simple_confidence_allow_bypasses_soft_contract_gates() -> None:
    trade_plan = _ce_trade_plan()
    trade_plan["speed_bucket"] = "steady"
    trade_plan["trade_grade"] = "A"
    contract = build_prediction_contract(
        {
            "option_type": "CE",
            "selection_confidence_pct": 52.0,
            "composite_confidence_pct": 55.0,
            "contract_tradeability_score": 74.0,
            "is_trade_allowed": True,
            "simple_confidence_allow_applied": True,
            "current_price": 150.0,
            "contract_spread_pct": 0.35,
            "feed_quality_grade": "GREEN",
            "source_alignment_truth_tier": "PAIR_FULL",
            "entry_block_reason": "max_pay_violated",
            # Force Dow non-confirmation; simple-confidence mode should keep this informational only.
            "dir_er_15m_signed": -0.45,
            "dir_er_1h_signed": -0.30,
            "dir_er_4h_signed": 0.34,
            "htf_gap_signed": 0.30,
            "ltf_gap_signed": -0.28,
            "bvc_signed_flow_score": 38.0,
            "tick_signed_volume_score": 41.0,
            "delta_weighted_option_flow_score": 44.0,
            "flow_persistence_score": 42.0,
            "flow_now_score": 46.0,
            "flow_accel_score": 43.0,
            "vacuum_score": 68.0,
            "flow_toxicity_score": 62.0,
            "flow_exhaustion_score": 58.0,
            "depth_pressure_score": 49.0,
            "absorption_score": 47.0,
        },
        trade_plan=trade_plan,
        bottom_profile={"state_score": 76.0, "gate_pass": True},
        runtime_config={"simple_confidence_allow_enabled": True},
    )

    assert contract["gate_state"] == "ALLOW"
    assert contract["gate_reason"] == ""
    assert contract["virtual_trade_policy"]["class"] != "NO_TRADE"


def test_live_gateway_attach_prediction_contract_emits_flat_panel_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    monkeypatch.setattr(
        gateway,
        "_panel_session_truth_snapshot",
        lambda *args, **kwargs: {
            "phase": "MARKET",
            "phase_label": "MARKET LIVE",
            "review_only": False,
            "options_tradable": True,
            "options_tradable_label": "YES",
            "note": "unit test",
        },
    )
    monkeypatch.setattr(
        gateway,
        "_bottom_continuation_profile",
        lambda signal_like: {
            "available": True,
            "state": "READY",
            "state_score": 77.0,
            "gate_pass": True,
            "note": "test profile",
        },
    )
    current_day = gateway._market_now_local()
    contract_key = gateway._contract_key(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "adjusted_strike": 22100.0,
            "selected_expiry": (current_day + timedelta(days=1)).isoformat(),
        }
    )
    now_ts = time.time()
    gateway._contract_ticks["NIFTY"] = [
        (now_ts - 360.0, contract_key, 59.2, "DHAN_WS_LIVE"),
        (now_ts - 300.0, contract_key, 57.9, "DHAN_WS_LIVE"),
        (now_ts - 240.0, contract_key, 56.4, "DHAN_WS_LIVE"),
        (now_ts - 180.0, contract_key, 57.0, "DHAN_WS_LIVE"),
        (now_ts - 120.0, contract_key, 58.6, "DHAN_WS_LIVE"),
        (now_ts - 60.0, contract_key, 60.0, "DHAN_WS_LIVE"),
    ]
    out = gateway._attach_prediction_contract(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "underlying": 22105.0,
            "current_price": 60.2,
            "contract_ltp": 60.2,
            "selection_confidence_pct": 68.0,
            "composite_confidence_pct": 72.0,
            "contract_tradeability_score": 82.0,
            "contract_spread_pct": 0.4,
            "contract_bid_price": 60.1,
            "contract_ask_price": 60.3,
            "contract_bid_qty": 2400,
            "contract_ask_qty": 1800,
            "contract_tbq": 9200.0,
            "contract_tsq": 7600.0,
            "contract_total_buy_qty": 8100,
            "contract_total_sell_qty": 6200,
            "contract_depth_support_qty": 9100.0,
            "contract_day_low": 56.4,
            "contract_delta": 0.74,
            "contract_theta": 0.001,
            "contract_iv": 19.0,
            "moneyness_label": "ATM",
            "adjusted_strike": 22100.0,
            "selected_expiry": (current_day + timedelta(days=1)).isoformat(),
            "contract_updated_at": current_day.isoformat(),
            "contract_source": "DHAN_WS_LIVE",
            "feed_quality_grade": "GREEN",
            "source_alignment_truth_tier": "PAIR_FULL",
            "is_trade_allowed": True,
            "auto_quality_pass": True,
            "entry_block_reason": "",
        }
    )

    assert out["prediction_contract_version"] == "option_buyer_multi_output_v1"
    assert isinstance(out["prediction_contract"], dict)
    assert isinstance(out["operator_trade_plan"], dict)
    assert out["target_confidence_1p3x_pct"] >= out["target_confidence_1p5x_pct"] >= out["target_confidence_2p0x_pct"]
    assert out["entry_option_max_pay"] == pytest.approx(out["prediction_contract"]["entry_option_max_pay"])
    assert out["auto_virtual_trade_class"] in {"PROBE_1P3X", "FULL_1P5X", "RUNNER_2P0X"}
    assert "mechanics_impact_depth_stress_pct" in out
    assert "mechanics_session_regime" in out
    assert "observer_hint_label" in out
    assert "observer_demand_bounce_power_pct" in out
    assert "observer_vacuum_zone_edge_pct" in out
    assert "observer_support_anchor_below_pct" in out
    assert "observer_vacuum_above_support_pct" in out
    assert "observer_support_reclaim_advantage_pct" in out
    assert "observer_support_break_risk_pct" in out
    assert "observer_support_anchor_price" in out
    assert out["observer_contract_support_anchor_price"] == pytest.approx(56.4)
    assert out["observer_contract_bounce_memory_pct"] is not None
    assert out["observer_contract_support_anchor_strength_pct"] is not None
    assert out["observer_contract_support_anchor_break_risk_pct"] is not None
    assert out["observer_contract_support_anchor_rr_1p5x"] is not None
    assert out["observer_contract_support_anchor_label"] in {
        "STRONG_BOUNCE_ANCHOR",
        "DEFENDED_ANCHOR",
        "WATCH_ANCHOR",
        "ANCHOR_AT_RISK",
    }
    assert out["observer_ce_formula_verified"] is True
    assert out["observer_pe_formula_proven"] is False
    assert out["soft_risk_tier"] in {"A_PLUS", "A", "NORMAL", "CAUTION", "DANGER"}
    assert out["suggested_size_mult"] > 0.0
    assert out["soft_risk_observer_only"] is True
    assert out["tier_action_note"]


def test_live_gateway_attach_prediction_contract_uses_pre_underlying_confidence_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    monkeypatch.setattr(gateway, "_contract_tradeability_snapshot", lambda signal_like: {})
    monkeypatch.setattr(gateway, "_bottom_continuation_profile", lambda signal_like: {})
    monkeypatch.setattr(gateway, "_operator_formula_payload", lambda signal_like: {})
    monkeypatch.setattr(gateway, "_contract_support_anchor_snapshot", lambda signal_like: {})
    monkeypatch.setattr(
        gateway,
        "_panel_session_truth_snapshot",
        lambda *args, **kwargs: {
            "phase": "MARKET",
            "review_only": False,
        },
    )

    captured: dict[str, float] = {}

    def _fake_build_prediction_contract(signal, **kwargs):
        captured["selection_confidence_pct"] = float(signal.get("selection_confidence_pct"))
        captured["composite_confidence_pct"] = float(signal.get("composite_confidence_pct"))
        return {
            "version": "unit_test",
            "engine_mode": "unit_test",
            "publish_grade": "A",
            "publish_score_pct": 70.0,
            "gate_state": "ALLOW",
            "gate_reason": "",
            "confidence_vector": {
                "side_confidence_pct": 66.0,
                "path_confidence_pct": 61.0,
                "execution_confidence_pct": 58.0,
                "timing_confidence_pct": 57.0,
                "risk_confidence_pct": 59.0,
            },
            "barrier_probabilities_pct": {
                "p_hit_1p3x": 68.0,
                "p_hit_1p5x": 59.0,
                "p_hit_2p0x": 37.0,
                "p_fail_before_1p3x": 22.0,
                "p_fail_after_1p3_before_1p5": 9.0,
            },
            "eta_minutes": {
                "1p3x": {"p50": 10.0, "p75": 14.0},
                "1p5x": {"p50": 18.0, "p75": 24.0},
                "2p0x": {"p50": 38.0, "p75": 50.0},
            },
            "market_mechanics": {},
            "dow_context": {},
            "observer_surface": {},
            "soft_risk_advisory": {},
            "virtual_trade_policy": {},
        }

    monkeypatch.setattr("live_gateway.build_prediction_contract", _fake_build_prediction_contract)

    out = gateway._attach_prediction_contract(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selection_confidence_pct": 72.0,
            "selection_confidence_pre_underlying_pct": 41.0,
            "composite_confidence_pct": 76.0,
            "composite_confidence_pre_underlying_pct": 44.0,
            "contract_tradeability_score": 83.0,
            "is_trade_allowed": True,
            "current_price": 61.0,
            "selected_expiry": "2026-03-17",
            "adjusted_strike": 22100.0,
        }
    )

    assert captured["selection_confidence_pct"] == pytest.approx(41.0)
    assert captured["composite_confidence_pct"] == pytest.approx(44.0)
    assert out["prediction_contract_engine_mode"] == "unit_test"


def test_attach_prediction_contract_marks_snapshot_rows_non_tradable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    monkeypatch.setattr(
        gateway,
        "_panel_session_truth_snapshot",
        lambda *args, **kwargs: {
            "phase": "CLOSED",
            "phase_label": "SNAPSHOT ONLY",
            "review_only": True,
            "options_tradable": False,
            "options_tradable_label": "NO",
            "note": "snapshot test",
        },
    )
    current_day = gateway._market_now_local()
    out = gateway._attach_prediction_contract(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "underlying": 22105.0,
            "current_price": 60.2,
            "contract_ltp": 60.2,
            "selection_confidence_pct": 68.0,
            "composite_confidence_pct": 72.0,
            "contract_tradeability_score": 82.0,
            "contract_spread_pct": 0.4,
            "contract_updated_at": current_day.isoformat(),
            "contract_source": "DHAN_WS_LIVE",
            "feed_quality_grade": "GREEN",
            "source_alignment_truth_tier": "PAIR_FULL",
            "is_trade_allowed": True,
            "auto_quality_pass": True,
            "entry_block_reason": "",
        }
    )

    assert out["prediction_contract_gate_state"] == "BLOCK"
    assert "snapshot_non_tradable" in str(out["prediction_contract_gate_reason"] or "")
    assert out["auto_virtual_trade_class"] == "NO_TRADE"
    assert out["auto_virtual_trade_state"] == "IDLE"
    assert "snapshot_non_tradable" in str(out["auto_virtual_trade_reason"] or "")


def test_operator_nest_single_anchor_guard_splits_collapsed_levels() -> None:
    gateway = LiveGateway()
    row = {
        "symbol": "RELIANCE",
        "selected_side": "CE",
        "underlying_price": 1407.8,
        "observer_support_anchor_price": 1407.2,
        "observer_resistance_anchor_price": 1407.2,
        "observer_contract_support_anchor_price": 40.05,
        "nearest_liquidity_above": 1410.8,
        "next_liquidity_above": 1414.0,
        "nearest_liquidity_below": 1403.6,
        "next_liquidity_below": 1400.2,
        "observer_contract_support_anchor_strength_pct": 46.0,
        "observer_contract_support_anchor_break_risk_pct": 16.5,
        "observer_support_reclaim_advantage_pct": 33.0,
        "observer_demand_bounce_power_pct": 45.8,
        "observer_pe_breakdown_pressure_pct": 28.0,
        "observer_vacuum_above_support_pct": 25.3,
        "observer_vacuum_zone_edge_pct": 55.8,
        "observer_support_break_risk_pct": 9.9,
        "observer_zone_no_power_risk_pct": 39.9,
        "observer_one_side_thin_risk_pct": 0.0,
        "observer_stale_quote_risk_pct": 0.0,
        "path_confidence_pct": 64.3,
        "execution_confidence_pct": 50.0,
        "risk_confidence_pct": 58.0,
        "target_confidence_1p5x_pct": 1.0,
        "target_confidence_2p0x_pct": 1.0,
    }
    nest = gateway._operator_nest_summary(row)
    levels = nest.get("levels") if isinstance(nest, dict) else {}
    support = (levels or {}).get("support_anchor_price")
    resistance = (levels or {}).get("resistance_anchor_price")

    assert nest.get("available") is True
    assert support != resistance
    assert "single_anchor_guard_applied" in str((nest.get("scenario") or {}).get("probability_note") or "")
