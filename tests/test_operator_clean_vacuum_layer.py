from __future__ import annotations

import pandas as pd

from analyze_operator_clean_vacuum_layer import add_vacuum_layer_scores, build_report


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:15:00",
                "symbol": "NIFTY",
                "baseline_selected_side": "CE",
                "ce_trade_score_final": 70.0,
                "pe_trade_score_final": 40.0,
                "vacuum_norm": 0.80,
                "flow_persistence_norm": 0.80,
                "effort_velocity_sync_norm": 0.80,
                "impact_depth_stress_norm": 0.20,
                "fragility_norm": 0.20,
                "vacuum_fragility_risk_norm": 0.30,
                "execution_friction_norm": 0.20,
                "net_power_mtf_signed": 0.40,
                "net_over_trap_mtf_signed": 0.30,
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
                "ce_minutes_to_1p5x": 15.0,
                "ce_mae_before_1p5x_pct": -2.0,
            },
            {
                "session_date": "2026-04-02",
                "event_ts": "2026-04-02 09:15:00",
                "symbol": "NIFTY",
                "baseline_selected_side": "PE",
                "ce_trade_score_final": 45.0,
                "pe_trade_score_final": 65.0,
                "vacuum_norm": 0.20,
                "flow_persistence_norm": 0.75,
                "effort_velocity_sync_norm": 0.70,
                "impact_depth_stress_norm": 0.25,
                "fragility_norm": 0.25,
                "vacuum_fragility_risk_norm": 0.30,
                "execution_friction_norm": 0.25,
                "net_power_mtf_signed": -0.35,
                "net_over_trap_mtf_signed": -0.25,
                "trap_15m_norm": 0.25,
                "trap_1h_norm": 0.25,
                "trap_4h_norm": 0.25,
                "y_ce_1p2x": 0,
                "y_ce_1p3x": 0,
                "y_ce_1p5x": 0,
                "y_ce_1p7x": 0,
                "y_ce_2p0x": 0,
                "y_pe_1p2x": 1,
                "y_pe_1p3x": 1,
                "y_pe_1p5x": 0,
                "y_pe_1p7x": 0,
                "y_pe_2p0x": 0,
            },
            {
                "session_date": "2026-04-03",
                "event_ts": "2026-04-03 09:15:00",
                "symbol": "NIFTY",
                "baseline_selected_side": "CE",
                "ce_trade_score_final": 55.0,
                "pe_trade_score_final": 45.0,
                "vacuum_norm": 0.20,
                "flow_persistence_norm": 0.30,
                "effort_velocity_sync_norm": 0.30,
                "impact_depth_stress_norm": 0.70,
                "fragility_norm": 0.70,
                "vacuum_fragility_risk_norm": 0.70,
                "execution_friction_norm": 0.75,
                "net_power_mtf_signed": -0.20,
                "net_over_trap_mtf_signed": -0.20,
                "trap_15m_norm": 0.80,
                "trap_1h_norm": 0.75,
                "trap_4h_norm": 0.70,
                "y_ce_1p2x": 0,
                "y_ce_1p3x": 0,
                "y_ce_1p5x": 0,
                "y_ce_1p7x": 0,
                "y_ce_2p0x": 0,
                "y_pe_1p2x": 1,
                "y_pe_1p3x": 1,
                "y_pe_1p5x": 1,
                "y_pe_1p7x": 0,
                "y_pe_2p0x": 0,
            },
        ]
    )


def test_add_vacuum_layer_scores_is_side_aware() -> None:
    out = add_vacuum_layer_scores(_frame())

    assert out.loc[0, "vacuum_signed_score"] > 0
    assert out.loc[0, "side_aligned_vacuum_score"] > 0
    assert out.loc[1, "vacuum_signed_score"] < 0
    assert out.loc[1, "side_aligned_vacuum_score"] > 0
    assert out.loc[2, "side_aligned_vacuum_score"] < 0
    assert out.loc[0, "vacuum_clean_score"] > out.loc[2, "vacuum_clean_score"]
    assert out.loc[2, "vacuum_trap_score"] > out.loc[0, "vacuum_trap_score"]


def test_build_report_carries_full_ladder_and_side_split() -> None:
    report = build_report(_frame(), source_path="unit", holdout_start_date=None)

    assert report["rows"] == 3
    assert "hit_rate_1p2x" in report["segments"]["all_lane_a"]
    assert "hit_rate_2p0x" in report["segments"]["all_lane_a"]
    assert report["by_side"]["CE"]["all_lane_a"]["rows"] == 2
    assert report["by_side"]["PE"]["all_lane_a"]["rows"] == 1
    assert report["verdict"]["vacuum_standalone_gate"] == "reject"
