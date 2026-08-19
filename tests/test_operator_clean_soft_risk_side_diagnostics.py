from __future__ import annotations

import pandas as pd

from analyze_operator_clean_soft_risk_side_diagnostics import (
    side_asymmetry,
    side_distribution,
    side_tier_breakdown,
    side_tier_scenarios,
    verdict_from_holdout,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:15:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 70.0,
                "pe_trade_score_final": 40.0,
                "net_power_mtf_signed": 0.30,
                "net_over_trap_mtf_signed": 0.40,
                "trap_15m_norm": 0.20,
                "trap_1h_norm": 0.25,
                "trap_4h_norm": 0.30,
                "power_alignment_mtf_norm": 1.0,
                "power_conflict_flag": 0.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.75,
                "y_ce_1p5x": 1,
                "y_pe_1p5x": 0,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 0,
            },
            {
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:30:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 35.0,
                "pe_trade_score_final": 65.0,
                "net_power_mtf_signed": -0.30,
                "net_over_trap_mtf_signed": -0.40,
                "trap_15m_norm": 0.20,
                "trap_1h_norm": 0.25,
                "trap_4h_norm": 0.30,
                "power_alignment_mtf_norm": 1.0,
                "power_conflict_flag": 0.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.75,
                "y_ce_1p5x": 0,
                "y_pe_1p5x": 1,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 0,
            },
            {
                "session_date": "2026-04-02",
                "event_ts": "2026-04-02 09:15:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 60.0,
                "pe_trade_score_final": 45.0,
                "net_power_mtf_signed": -0.12,
                "net_over_trap_mtf_signed": -0.40,
                "trap_15m_norm": 0.55,
                "trap_1h_norm": 0.60,
                "trap_4h_norm": 0.62,
                "power_alignment_mtf_norm": 0.50,
                "power_conflict_flag": 0.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.50,
                "y_ce_1p5x": 0,
                "y_pe_1p5x": 1,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 0,
            },
            {
                "session_date": "2026-04-02",
                "event_ts": "2026-04-02 09:30:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 55.0,
                "pe_trade_score_final": 62.0,
                "net_power_mtf_signed": 0.45,
                "net_over_trap_mtf_signed": 0.80,
                "trap_15m_norm": 0.82,
                "trap_1h_norm": 0.80,
                "trap_4h_norm": 0.70,
                "power_alignment_mtf_norm": 0.3333,
                "power_conflict_flag": 1.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.25,
                "y_ce_1p5x": 0,
                "y_pe_1p5x": 1,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 0,
            },
        ]
    )


def test_side_distribution_separates_ce_pe_tiers() -> None:
    dist = side_distribution(_frame())

    assert dist["CE"]["rows"] == 2
    assert dist["CE"]["tier_counts"]["A_PLUS"] == 1
    assert dist["CE"]["tier_counts"]["CAUTION"] == 1
    assert dist["PE"]["rows"] == 2
    assert dist["PE"]["tier_counts"]["A_PLUS"] == 1
    assert dist["PE"]["tier_counts"]["DANGER"] == 1


def test_side_tier_breakdown_reports_lift_vs_side_baseline() -> None:
    breakdown = side_tier_breakdown(_frame())

    assert breakdown["CE"]["baseline"]["chosen_hit_rate_1p5x"] == 0.5
    assert breakdown["CE"]["tiers"]["A_PLUS"]["chosen_hit_rate_1p5x"] == 1.0
    assert breakdown["CE"]["tiers"]["A_PLUS"]["delta_vs_side_baseline"]["chosen_hit_rate_1p5x"] == 0.5


def test_side_tier_scenarios_report_side_specific_missed_winners() -> None:
    scenarios = side_tier_scenarios(_frame())

    assert scenarios["PE"]["avoid_danger"]["metrics"]["accepted_rows"] == 1
    assert scenarios["PE"]["avoid_danger"]["missed_winners_by_target"]["1p5x"] == 1
    assert scenarios["PE"]["avoid_danger"]["capture_rate_by_target"]["1p5x"] == 0.5


def test_side_asymmetry_and_verdict_are_advisory_only() -> None:
    breakdown = side_tier_breakdown(_frame())
    scenarios = side_tier_scenarios(_frame())
    asym = side_asymmetry(breakdown)
    verdict = verdict_from_holdout(holdout_breakdown=breakdown, holdout_scenarios=scenarios, min_side_rows=1)

    assert "chosen_hit_rate_1p5x" in asym["baseline_ce_minus_pe"]
    assert verdict["advisory_only"] is True
    assert verdict["runtime_change_allowed"] is False
    assert verdict["side_notes"]["PE"]["avoid_caution_danger_missed_winners"]["1p5x"] == 1
