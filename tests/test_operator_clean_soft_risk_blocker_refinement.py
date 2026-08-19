from __future__ import annotations

import pandas as pd

from analyze_operator_clean_soft_risk_blocker_refinement import (
    _enrich,
    combined_rule_metrics,
    evaluate_selected_rules,
    search_side_rules,
)


def _frame() -> pd.DataFrame:
    rows = []
    for i in range(12):
        rows.append(
            {
                "session_date": "2026-04-01" if i < 6 else "2026-04-02",
                "event_ts": f"2026-04-0{1 if i < 6 else 2} 09:{15 + i:02d}:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 58.0 if i % 3 == 0 else 70.0,
                "pe_trade_score_final": 42.0,
                "net_power_mtf_signed": -0.20 if i % 3 == 0 else 0.30,
                "net_over_trap_mtf_signed": -0.55 if i % 3 == 0 else 0.40,
                "power_15m_signed": -0.20 if i % 3 == 0 else 0.30,
                "power_1h_signed": -0.10 if i % 3 == 0 else 0.30,
                "power_4h_signed": 0.00 if i % 3 == 0 else 0.30,
                "trap_15m_norm": 0.78 if i % 3 == 0 else 0.20,
                "trap_1h_norm": 0.80 if i % 3 == 0 else 0.25,
                "trap_4h_norm": 0.70 if i % 3 == 0 else 0.30,
                "power_alignment_mtf_norm": 0.3333 if i % 3 == 0 else 1.0,
                "power_conflict_flag": 1.0 if i % 3 == 0 else 0.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.25 if i % 3 == 0 else 0.75,
                "y_ce_1p2x": 0 if i % 3 == 0 else 1,
                "y_ce_1p3x": 0 if i % 3 == 0 else 1,
                "y_ce_1p5x": 0 if i % 3 == 0 else 1,
                "y_ce_1p7x": 0,
                "y_ce_2p0x": 0,
                "y_pe_1p2x": 0,
                "y_pe_1p3x": 0,
                "y_pe_1p5x": 0,
                "y_pe_1p7x": 0,
                "y_pe_2p0x": 0,
            }
        )
    return pd.DataFrame(rows)


def test_search_side_rules_keeps_only_winner_preserving_calibration_rules() -> None:
    frame = _enrich(_frame())

    rules = search_side_rules(
        frame,
        side="CE",
        required_targets=["1p2x", "1p3x", "1p5x", "1p7x", "2p0x"],
        max_atoms=1,
        min_blocked_rows=2,
        top_n=5,
    )

    assert rules
    assert all(rule["winner_preserving_required_targets"] for rule in rules)
    assert all(rule["missed_winners_by_target"]["1p5x"] == 0 for rule in rules)


def test_evaluate_selected_rules_and_combined_rule_preserve_winners() -> None:
    frame = _enrich(_frame())
    rules = {
        "CE": search_side_rules(
            frame,
            side="CE",
            required_targets=["1p2x", "1p3x", "1p5x", "1p7x", "2p0x"],
            max_atoms=1,
            min_blocked_rows=2,
            top_n=1,
        ),
        "PE": [],
    }

    holdout = evaluate_selected_rules(frame, rules, required_targets=["1p2x", "1p3x", "1p5x", "1p7x", "2p0x"])
    combined = combined_rule_metrics(frame, rules, rule_rank=0, required_targets=["1p2x", "1p3x", "1p5x", "1p7x", "2p0x"])

    assert holdout["CE"][0]["blocked_rows"] >= 2
    assert holdout["CE"][0]["missed_winners_by_target"]["1p5x"] == 0
    assert combined["winner_preserving_required_targets"] is True
    assert combined["missed_winners_by_target"]["1p5x"] == 0
