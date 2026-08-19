from __future__ import annotations

from operator_clean.feature_contract import (
    FEATURE_COLUMNS,
    build_feature_frame,
    monotone_constraints_tuple,
    operator_row_to_feature_dict,
    resolve_interaction_constraints,
)


def test_operator_row_to_feature_dict_has_expected_columns() -> None:
    row = {
        "alignment_score": 67.0,
        "active_side_gap": 18.0,
        "regime_4h_bias_score_ce": 72.0,
        "regime_4h_bias_score_pe": 34.0,
        "sponsor_1h_score_ce": 65.0,
        "sponsor_1h_score_pe": 40.0,
        "anchor_15m_score_ce": 61.0,
        "anchor_15m_score_pe": 45.0,
        "trigger_1m_score_ce": 58.0,
        "trigger_1m_score_pe": 49.0,
        "liquidity_score_ce": 62.0,
        "liquidity_score_pe": 43.0,
        "ce_contract_quality_score": 69.0,
        "pe_contract_quality_score": 52.0,
        "regime_4h_strength_score": 64.0,
        "sponsor_1h_strength_score": 56.0,
        "regime_4h_structure_state_code": 2,
        "sponsor_1h_structure_state_code": 1,
        "anchor_15m_structure_state_code": 1,
        "trigger_1m_flow_state_code": 1,
        "regime_4h_accept_reject_state_code": 1,
        "sponsor_1h_accept_reject_state_code": 1,
        "anchor_15m_accept_reject_state_code": 1,
        "regime_4h_effort_result_state_code": 2,
        "sponsor_1h_effort_result_state_code": 1,
        "anchor_15m_effort_result_state_code": 1,
        "trigger_1m_effort_result_state_code": 1,
        "regime_4h_velocity_state_code": 1,
        "sponsor_1h_velocity_state_code": 1,
        "anchor_15m_velocity_state_code": 1,
        "trigger_1m_velocity_state_code": 1,
        "regime_4h_volatility_norm_state_code": 1,
        "sponsor_1h_volatility_norm_state_code": 1,
        "anchor_15m_volatility_norm_state_code": 1,
        "trigger_1m_vacuum_state_code": 0,
        "flow_persistence_score": 60.0,
        "effort_result_score": 62.0,
        "vacuum_score": 55.0,
        "flow_toxicity_score": 28.0,
        "tick_signed_volume_score": 61.0,
        "bvc_signed_flow_score": 68.0,
        "delta_weighted_option_flow_score": 64.0,
        "depth_pressure_score": 57.0,
        "absorption_score": 59.0,
        "flow_now_score": 63.0,
        "flow_accel_score": 58.0,
        "flow_exhaustion_score": 35.0,
        "ce_spread_pct": 0.012,
        "pe_spread_pct": 0.015,
        "ce_slippage_budget_pct": 0.007,
        "pe_slippage_budget_pct": 0.008,
        "ce_dte_days": 2.0,
        "pe_dte_days": 2.0,
        "ce_moneyness_bucket": "ATM",
        "pe_moneyness_bucket": "NEAR_ATM",
        "ce_trade_score_raw": 66.0,
        "pe_trade_score_raw": 41.0,
        "setup_label": "RECLAIM",
        "event_ts": "2026-04-17 09:30:00",
        "underlying_close": 22105.0,
        "accept_zone_low": 22082.0,
        "accept_zone_high": 22102.0,
        "nearest_liquidity_above": 22136.0,
        "nearest_liquidity_below": 22066.0,
        "next_liquidity_above": 22178.0,
        "next_liquidity_below": 22028.0,
    }
    features = operator_row_to_feature_dict(row)

    assert set(FEATURE_COLUMNS).issubset(features.keys())
    for key in FEATURE_COLUMNS:
        value = float(features[key])
        if key.endswith("_signed"):
            assert -1.0 <= value <= 1.0
        else:
            assert 0.0 <= value <= 1.0

    assert float(features["session_open_drive_flag"]) == 1.0
    assert float(features["session_midday_flag"]) == 0.0
    assert float(features["session_close_drive_flag"]) == 0.0


def test_monotone_constraints_are_side_consistent() -> None:
    ce = monotone_constraints_tuple(FEATURE_COLUMNS, "CE")
    pe = monotone_constraints_tuple(FEATURE_COLUMNS, "PE")
    pos = {name: idx for idx, name in enumerate(FEATURE_COLUMNS)}

    assert ce[pos["htf_gap_signed"]] == 1
    assert pe[pos["htf_gap_signed"]] == -1
    assert ce[pos["flow_toxicity_norm"]] == -1
    assert pe[pos["flow_toxicity_norm"]] == -1
    assert ce[pos["impact_flow_signed"]] == 1
    assert pe[pos["impact_flow_signed"]] == -1
    assert ce[pos["money_flow_stack_signed"]] == 1
    assert pe[pos["money_flow_stack_signed"]] == -1
    assert ce[pos["ce_contract_quality_norm"]] == 1
    assert pe[pos["pe_contract_quality_norm"]] == 1
    assert ce[pos["vacuum_fragility_risk_norm"]] == -1
    assert pe[pos["vacuum_fragility_risk_norm"]] == -1
    assert ce[pos["pin_risk_norm"]] == -1
    assert pe[pos["pin_risk_norm"]] == -1
    assert ce[pos["htf_effort_stack_norm"]] == 1
    assert pe[pos["htf_effort_stack_norm"]] == -1
    assert ce[pos["ltf_velocity_stack_norm"]] == 1
    assert pe[pos["ltf_velocity_stack_norm"]] == -1
    assert ce[pos["power_15m_signed"]] == 1
    assert pe[pos["power_15m_signed"]] == -1
    assert ce[pos["power_1h_signed"]] == 1
    assert pe[pos["power_1h_signed"]] == -1
    assert ce[pos["net_power_mtf_signed"]] == 1
    assert pe[pos["net_power_mtf_signed"]] == -1
    assert ce[pos["demand_zone_score"]] == 1
    assert pe[pos["demand_zone_score"]] == -1
    assert ce[pos["buying_power_score"]] == 1
    assert pe[pos["buying_power_score"]] == -1
    assert ce[pos["support_anchor_distance_norm"]] == 1
    assert pe[pos["support_anchor_distance_norm"]] == -1
    assert ce[pos["support_anchor_below_score"]] == 1
    assert pe[pos["support_anchor_below_score"]] == -1
    assert ce[pos["vacuum_above_support_score"]] == 1
    assert pe[pos["vacuum_above_support_score"]] == -1
    assert ce[pos["support_to_next_wall_range_norm"]] == 1
    assert pe[pos["support_to_next_wall_range_norm"]] == -1
    assert ce[pos["support_reclaim_advantage_score"]] == 1
    assert pe[pos["support_reclaim_advantage_score"]] == -1
    assert ce[pos["support_break_risk_norm"]] == -1
    assert pe[pos["support_break_risk_norm"]] == 1
    assert ce[pos["ce_demand_bounce_score"]] == 1
    assert pe[pos["ce_demand_bounce_score"]] == -1
    assert ce[pos["pe_breakdown_pressure_score"]] == -1
    assert pe[pos["pe_breakdown_pressure_score"]] == 1
    assert ce[pos["zone_no_power_risk_norm"]] == -1
    assert pe[pos["zone_no_power_risk_norm"]] == -1
    assert ce[pos["power_conflict_flag"]] == -1
    assert pe[pos["power_conflict_flag"]] == -1
    assert ce[pos["high_power_high_trap_flag"]] == -1
    assert pe[pos["high_power_high_trap_flag"]] == -1



def test_interaction_constraints_use_valid_feature_names() -> None:
    groups = resolve_interaction_constraints(FEATURE_COLUMNS)
    assert groups
    feature_set = set(FEATURE_COLUMNS)
    for group in groups:
        assert len(group) >= 2
        for name in group:
            assert name in feature_set

    frame = build_feature_frame([{"alignment_score": 50.0}])
    assert list(frame.columns) == FEATURE_COLUMNS
    assert frame.shape == (1, len(FEATURE_COLUMNS))


def test_session_drive_flags_switch_by_time() -> None:
    open_row = operator_row_to_feature_dict({"event_ts": "2026-04-17 09:20:00"})
    mid_row = operator_row_to_feature_dict({"event_ts": "2026-04-17 12:00:00"})
    close_row = operator_row_to_feature_dict({"event_ts": "2026-04-17 14:40:00"})

    assert open_row["session_open_drive_flag"] == 1.0
    assert open_row["session_midday_flag"] == 0.0
    assert open_row["session_close_drive_flag"] == 0.0

    assert mid_row["session_open_drive_flag"] == 0.0
    assert mid_row["session_midday_flag"] == 1.0
    assert mid_row["session_close_drive_flag"] == 0.0

    assert close_row["session_open_drive_flag"] == 0.0
    assert close_row["session_midday_flag"] == 0.0
    assert close_row["session_close_drive_flag"] == 1.0


def test_support_below_vacuum_features_prefer_clean_bullish_anchor() -> None:
    bullish = operator_row_to_feature_dict(
        {
            "underlying_close": 22110.0,
            "accept_zone_low": 22092.0,
            "accept_zone_high": 22108.0,
            "nearest_liquidity_above": 22142.0,
            "nearest_liquidity_below": 22090.0,
            "next_liquidity_above": 22186.0,
            "next_liquidity_below": 22044.0,
            "anchor_15m_accept_reject_state_code": 2,
            "flow_persistence_score": 72.0,
            "vacuum_score": 74.0,
            "flow_toxicity_score": 24.0,
            "absorption_score": 68.0,
            "depth_pressure_score": 62.0,
            "tick_signed_volume_score": 67.0,
            "bvc_signed_flow_score": 70.0,
            "delta_weighted_option_flow_score": 64.0,
            "flow_now_score": 66.0,
            "flow_accel_score": 61.0,
            "flow_exhaustion_score": 28.0,
            "liquidity_score_ce": 65.0,
            "liquidity_score_pe": 42.0,
            "ce_contract_quality_score": 72.0,
            "pe_contract_quality_score": 51.0,
            "ce_spread_pct": 0.008,
            "pe_spread_pct": 0.012,
            "ce_slippage_budget_pct": 0.005,
            "pe_slippage_budget_pct": 0.007,
            "setup_label": "RECLAIM",
        }
    )
    bearish = operator_row_to_feature_dict(
        {
            "underlying_close": 22110.0,
            "accept_zone_low": 22060.0,
            "accept_zone_high": 22118.0,
            "nearest_liquidity_above": 22118.0,
            "nearest_liquidity_below": 22054.0,
            "next_liquidity_above": 22134.0,
            "next_liquidity_below": 22020.0,
            "anchor_15m_accept_reject_state_code": -1,
            "flow_persistence_score": 42.0,
            "vacuum_score": 38.0,
            "flow_toxicity_score": 69.0,
            "absorption_score": 39.0,
            "depth_pressure_score": 34.0,
            "tick_signed_volume_score": 39.0,
            "bvc_signed_flow_score": 36.0,
            "delta_weighted_option_flow_score": 34.0,
            "flow_now_score": 37.0,
            "flow_accel_score": 33.0,
            "flow_exhaustion_score": 66.0,
            "liquidity_score_ce": 46.0,
            "liquidity_score_pe": 61.0,
            "ce_contract_quality_score": 49.0,
            "pe_contract_quality_score": 63.0,
            "ce_spread_pct": 0.021,
            "pe_spread_pct": 0.024,
            "ce_slippage_budget_pct": 0.014,
            "pe_slippage_budget_pct": 0.016,
            "pair_truth_state": "PAIR_ONE_SIDED",
            "freshness_class": "DB_FALLBACK",
            "setup_label": "FAILED_AUCTION",
            "trap_15m_norm": 0.72,
            "trap_1h_norm": 0.76,
            "trap_4h_norm": 0.81,
        }
    )

    assert bullish["support_anchor_below_score"] > bearish["support_anchor_below_score"]
    assert bullish["vacuum_above_support_score"] > bearish["vacuum_above_support_score"]
    assert bullish["support_reclaim_advantage_score"] > bearish["support_reclaim_advantage_score"]
    assert bullish["support_break_risk_norm"] < bearish["support_break_risk_norm"]
