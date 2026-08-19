from __future__ import annotations

import pandas as pd

from analyze_operator_clean_soft_risk_sizing_policy import (
    SizingProfile,
    evaluate_profiles,
    evaluate_profiles_by_side,
    evaluate_sizing_profile,
    rank_profiles,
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
                "power_15m_signed": 0.30,
                "power_1h_signed": 0.30,
                "power_4h_signed": 0.30,
                "trap_15m_norm": 0.20,
                "trap_1h_norm": 0.25,
                "trap_4h_norm": 0.30,
                "power_alignment_mtf_norm": 1.0,
                "power_conflict_flag": 0.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.75,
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
                "ce_option_max_next_n": 150.0,
                "pe_option_max_next_n": 90.0,
                "ce_minutes_to_1p5x": 15.0,
                "pe_minutes_to_1p5x": None,
                "ce_mae_before_1p5x_pct": -2.0,
                "pe_mae_before_1p5x_pct": None,
            },
            {
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:30:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 60.0,
                "pe_trade_score_final": 45.0,
                "net_power_mtf_signed": -0.12,
                "net_over_trap_mtf_signed": -0.40,
                "power_15m_signed": -0.12,
                "power_1h_signed": -0.10,
                "power_4h_signed": -0.05,
                "trap_15m_norm": 0.55,
                "trap_1h_norm": 0.60,
                "trap_4h_norm": 0.62,
                "power_alignment_mtf_norm": 0.50,
                "power_conflict_flag": 0.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.50,
                "y_ce_1p2x": 1,
                "y_ce_1p3x": 1,
                "y_ce_1p5x": 0,
                "y_ce_1p7x": 0,
                "y_ce_2p0x": 0,
                "y_pe_1p2x": 0,
                "y_pe_1p3x": 0,
                "y_pe_1p5x": 1,
                "y_pe_1p7x": 0,
                "y_pe_2p0x": 0,
                "ce_option_max_next_n": 130.0,
                "pe_option_max_next_n": 150.0,
                "ce_minutes_to_1p5x": None,
                "pe_minutes_to_1p5x": 30.0,
                "ce_mae_before_1p5x_pct": None,
                "pe_mae_before_1p5x_pct": -8.0,
            },
            {
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:45:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 55.0,
                "pe_trade_score_final": 62.0,
                "net_power_mtf_signed": 0.45,
                "net_over_trap_mtf_signed": 0.80,
                "power_15m_signed": 0.45,
                "power_1h_signed": 0.45,
                "power_4h_signed": 0.45,
                "trap_15m_norm": 0.82,
                "trap_1h_norm": 0.80,
                "trap_4h_norm": 0.70,
                "power_alignment_mtf_norm": 0.3333,
                "power_conflict_flag": 1.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.25,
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
                "ce_option_max_next_n": 90.0,
                "pe_option_max_next_n": 150.0,
                "ce_minutes_to_1p5x": None,
                "pe_minutes_to_1p5x": 45.0,
                "ce_mae_before_1p5x_pct": None,
                "pe_mae_before_1p5x_pct": -10.0,
            },
        ]
    )


def test_no_zero_sizing_retains_winners_with_reduced_exposure() -> None:
    profile = SizingProfile(
        name="test_no_zero",
        tier_sizes={"A_PLUS": 1.0, "A": 0.8, "NORMAL": 0.6, "CAUTION": 0.4, "DANGER": 0.1},
    )

    metrics = evaluate_sizing_profile(_frame(), profile)

    assert metrics["zero_size_missed_winner_count_1p5x"] == 0
    assert metrics["gross_exposure_rate_vs_full"] < 1.0
    assert metrics["winner_exposure_retention_1p5x"] > 0.0


def test_hard_block_reference_misses_risk_tier_winner() -> None:
    profile = SizingProfile(
        name="hard_block",
        tier_sizes={"A_PLUS": 1.0, "A": 1.0, "NORMAL": 1.0, "CAUTION": 0.0, "DANGER": 0.0},
    )

    metrics = evaluate_sizing_profile(_frame(), profile)

    assert metrics["zero_size_rows"] >= 1
    assert metrics["zero_size_missed_winner_count_1p5x"] >= 1


def test_rank_profiles_prefers_no_zero_profiles_over_hard_block() -> None:
    profiles = [
        SizingProfile(name="lane_a_full_size", tier_sizes={"A_PLUS": 1.0, "A": 1.0, "NORMAL": 1.0, "CAUTION": 1.0, "DANGER": 1.0}),
        SizingProfile(name="hard", tier_sizes={"A_PLUS": 1.0, "A": 1.0, "NORMAL": 1.0, "CAUTION": 0.0, "DANGER": 0.0}),
        SizingProfile(name="soft", tier_sizes={"A_PLUS": 1.0, "A": 0.8, "NORMAL": 0.6, "CAUTION": 0.4, "DANGER": 0.1}),
    ]

    metrics = evaluate_profiles(_frame(), profiles)
    ranked = rank_profiles(metrics)

    assert ranked[0]["no_zero_target_misses"] is True
    assert next(item for item in ranked if item["name"] == "hard")["no_zero_target_misses"] is False


def test_evaluate_profiles_by_side_returns_ce_pe_blocks() -> None:
    profiles = [
        SizingProfile(name="lane_a_full_size", tier_sizes={"A_PLUS": 1.0, "A": 1.0, "NORMAL": 1.0, "CAUTION": 1.0, "DANGER": 1.0}),
        SizingProfile(name="soft", tier_sizes={"A_PLUS": 1.0, "A": 0.8, "NORMAL": 0.6, "CAUTION": 0.4, "DANGER": 0.1}),
    ]

    metrics = evaluate_profiles_by_side(_frame(), profiles)

    assert set(metrics) == {"CE", "PE"}
    assert "soft" in metrics["CE"]
    assert "soft" in metrics["PE"]
