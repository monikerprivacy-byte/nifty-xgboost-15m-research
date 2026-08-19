from __future__ import annotations

import pandas as pd

from analyze_operator_clean_buying_power_zones import add_buying_power_zone_scores, build_report


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:15:00",
                "symbol": "NIFTY",
                "baseline_selected_side": "CE",
                "ce_trade_score_final": 72.0,
                "pe_trade_score_final": 42.0,
                "underlying_close": 100.0,
                "accept_zone_low": 98.0,
                "accept_zone_high": 104.0,
                "nearest_liquidity_below": 99.0,
                "nearest_liquidity_above": 108.0,
                "net_power_mtf_signed": 0.45,
                "impact_flow_signed": 0.40,
                "money_flow_stack_signed": 0.35,
                "inventory_pressure_signed": 0.20,
                "liquidity_gap_signed": 0.25,
                "effort_velocity_sync_norm": 0.80,
                "flow_persistence_norm": 0.75,
                "absorption_support_norm": 0.75,
                "execution_friction_norm": 0.20,
                "vacuum_norm": 0.75,
                "vacuum_fragility_risk_norm": 0.25,
                "fragility_norm": 0.20,
                "impact_depth_stress_norm": 0.20,
                "anchor_accept_state_norm": 0.75,
                "trap_15m_norm": 0.20,
                "trap_1h_norm": 0.20,
                "trap_4h_norm": 0.20,
                "y_ce_1p2x": 1,
                "y_ce_1p3x": 1,
                "y_ce_1p5x": 1,
                "y_ce_1p7x": 0,
                "y_ce_2p0x": 0,
                "y_pe_1p2x": 0,
                "y_pe_1p3x": 0,
                "y_pe_1p5x": 0,
                "y_pe_1p7x": 0,
                "y_pe_2p0x": 0,
            },
            {
                "session_date": "2026-04-02",
                "event_ts": "2026-04-02 09:15:00",
                "symbol": "NIFTY",
                "baseline_selected_side": "PE",
                "ce_trade_score_final": 40.0,
                "pe_trade_score_final": 70.0,
                "underlying_close": 103.0,
                "accept_zone_low": 98.0,
                "accept_zone_high": 104.0,
                "nearest_liquidity_below": 94.0,
                "nearest_liquidity_above": 104.0,
                "net_power_mtf_signed": -0.45,
                "impact_flow_signed": -0.40,
                "money_flow_stack_signed": -0.35,
                "inventory_pressure_signed": -0.20,
                "liquidity_gap_signed": -0.25,
                "effort_velocity_sync_norm": 0.80,
                "flow_persistence_norm": 0.75,
                "absorption_support_norm": 0.75,
                "execution_friction_norm": 0.20,
                "vacuum_norm": 0.25,
                "vacuum_fragility_risk_norm": 0.25,
                "fragility_norm": 0.20,
                "impact_depth_stress_norm": 0.20,
                "anchor_accept_state_norm": 0.25,
                "trap_15m_norm": 0.20,
                "trap_1h_norm": 0.20,
                "trap_4h_norm": 0.20,
                "y_ce_1p2x": 0,
                "y_ce_1p3x": 0,
                "y_ce_1p5x": 0,
                "y_ce_1p7x": 0,
                "y_ce_2p0x": 0,
                "y_pe_1p2x": 1,
                "y_pe_1p3x": 1,
                "y_pe_1p5x": 1,
                "y_pe_1p7x": 1,
                "y_pe_2p0x": 0,
            },
            {
                "session_date": "2026-04-03",
                "event_ts": "2026-04-03 09:15:00",
                "symbol": "NIFTY",
                "baseline_selected_side": "CE",
                "ce_trade_score_final": 55.0,
                "pe_trade_score_final": 50.0,
                "underlying_close": 103.0,
                "accept_zone_low": 98.0,
                "accept_zone_high": 104.0,
                "nearest_liquidity_below": 94.0,
                "nearest_liquidity_above": 104.0,
                "net_power_mtf_signed": -0.30,
                "impact_flow_signed": -0.30,
                "money_flow_stack_signed": -0.30,
                "inventory_pressure_signed": -0.20,
                "liquidity_gap_signed": -0.20,
                "effort_velocity_sync_norm": 0.40,
                "flow_persistence_norm": 0.30,
                "absorption_support_norm": 0.25,
                "execution_friction_norm": 0.75,
                "vacuum_norm": 0.25,
                "vacuum_fragility_risk_norm": 0.70,
                "fragility_norm": 0.70,
                "impact_depth_stress_norm": 0.70,
                "anchor_accept_state_norm": 0.30,
                "trap_15m_norm": 0.80,
                "trap_1h_norm": 0.75,
                "trap_4h_norm": 0.70,
                "y_ce_1p2x": 0,
                "y_ce_1p3x": 0,
                "y_ce_1p5x": 0,
                "y_ce_1p7x": 0,
                "y_ce_2p0x": 0,
                "y_pe_1p2x": 1,
                "y_pe_1p3x": 0,
                "y_pe_1p5x": 0,
                "y_pe_1p7x": 0,
                "y_pe_2p0x": 0,
            },
        ]
    )


def test_buying_power_zone_scores_split_demand_and_supply() -> None:
    out = add_buying_power_zone_scores(_frame())

    assert out.loc[0, "buying_power_score"] > out.loc[0, "selling_power_score"]
    assert out.loc[1, "selling_power_score"] > out.loc[1, "buying_power_score"]
    assert out.loc[0, "demand_bounce_score"] > out.loc[2, "demand_bounce_score"]
    assert out.loc[1, "supply_reject_score"] > out.loc[2, "supply_reject_score"]
    assert out.loc[0, "side_zone_power_score"] > out.loc[2, "side_zone_power_score"]


def test_build_report_has_ladder_and_observer_verdict() -> None:
    report = build_report(_frame(), source_path="unit", holdout_start_date=None)

    assert report["rows"] == 3
    assert report["zone_context_attached_rate"] == 1.0
    assert "hit_rate_1p2x" in report["segments"]["all_lane_a"]
    assert "hit_rate_2p0x" in report["segments"]["all_lane_a"]
    assert report["by_side"]["CE"]["all_lane_a"]["rows"] == 2
    assert report["by_side"]["PE"]["all_lane_a"]["rows"] == 1
    assert report["verdict"]["buying_power_zone_posture"] == "observer_replay_first"
