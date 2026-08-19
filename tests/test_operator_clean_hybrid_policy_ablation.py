from __future__ import annotations

import pandas as pd

from analyze_operator_clean_hybrid_policy_ablation import (
    PolicyConfig,
    apply_policy,
    build_policy_grid,
    evaluate_accept_policy,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": "a",
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:15:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 60.0,
                "pe_trade_score_final": 40.0,
                "net_power_mtf_signed": 0.20,
                "net_over_trap_mtf_signed": 0.30,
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
                "ce_option_max_next_n": 151.0,
                "pe_option_max_next_n": 80.0,
                "ce_minutes_to_1p5x": 15.0,
                "pe_minutes_to_1p5x": None,
                "ce_minutes_to_2p0x": None,
                "pe_minutes_to_2p0x": None,
                "ce_mae_before_1p5x_pct": -2.0,
                "pe_mae_before_1p5x_pct": None,
                "ce_mae_before_2p0x_pct": None,
                "pe_mae_before_2p0x_pct": None,
            },
            {
                "event_id": "b",
                "session_date": "2026-04-01",
                "event_ts": "2026-04-01 09:30:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 55.0,
                "pe_trade_score_final": 50.0,
                "net_power_mtf_signed": -0.25,
                "net_over_trap_mtf_signed": -0.40,
                "trap_15m_norm": 0.70,
                "trap_1h_norm": 0.60,
                "trap_4h_norm": 0.55,
                "power_alignment_mtf_norm": 0.3333,
                "power_conflict_flag": 1.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.50,
                "y_ce_1p5x": 0,
                "y_pe_1p5x": 1,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 1,
                "ce_option_max_next_n": 90.0,
                "pe_option_max_next_n": 210.0,
                "ce_minutes_to_1p5x": None,
                "pe_minutes_to_1p5x": 30.0,
                "ce_minutes_to_2p0x": None,
                "pe_minutes_to_2p0x": 45.0,
                "ce_mae_before_1p5x_pct": None,
                "pe_mae_before_1p5x_pct": -3.0,
                "ce_mae_before_2p0x_pct": None,
                "pe_mae_before_2p0x_pct": -4.0,
            },
        ]
    )


def test_veto_policy_rejects_conflict_trap_against_lane_a_side() -> None:
    policy = PolicyConfig(
        name="veto_conflict_trap",
        kind="veto",
        min_side_net_power=-0.10,
        min_side_net_over_trap=-0.20,
        max_trap=0.65,
        conflict_mode="veto",
    )

    accept = apply_policy(_frame(), policy)

    assert accept.tolist() == [True, False]


def test_policy_metrics_report_no_trade_save_and_missed_winner_counts() -> None:
    frame = _frame()
    accept = apply_policy(
        frame,
        PolicyConfig(name="only_clean", kind="veto", min_side_net_power=0.0, max_trap=0.65, conflict_mode="veto"),
    )
    metrics = evaluate_accept_policy(frame, accept)

    assert metrics["accepted_rows"] == 1
    assert metrics["abstained_rows"] == 1
    assert metrics["accepted_hit_count_1p5x"] == 1
    assert metrics["accepted_hit_count_1p2x"] == 1
    assert metrics["accepted_hit_count_1p3x"] == 1
    assert metrics["accepted_hit_count_1p7x"] == 0
    assert metrics["abstained_hit_count_1p5x"] == 0
    assert metrics["no_trade_save_rate_1p5x"] == 1.0
    assert metrics["no_trade_save_rate_1p2x"] == 1.0
    assert metrics["decisive_wrong_side_saves"] == 1


def test_policy_grid_includes_accept_all_and_mtf_variants() -> None:
    policies = build_policy_grid()
    names = {p.name for p in policies}

    assert "lane_a_accept_all" in names
    assert any(p.kind == "veto" for p in policies)
    assert any(p.kind == "confirm" for p in policies)
    assert any(p.kind == "margin_or_confirm" for p in policies)
