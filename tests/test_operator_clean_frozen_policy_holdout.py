from __future__ import annotations

import pandas as pd

from analyze_operator_clean_frozen_policy_holdout import (
    frozen_candidate_policies,
    policy_verdict,
    resolve_holdout_dates,
)


def test_resolve_holdout_dates_uses_last_n_sessions() -> None:
    frame = pd.DataFrame(
        {
            "session_date": [
                "2026-04-01",
                "2026-04-02",
                "2026-04-03",
                "2026-04-06",
                "2026-04-07",
            ]
        }
    )

    calibration, holdout = resolve_holdout_dates(frame, holdout_sessions=2)

    assert calibration == ["2026-04-01", "2026-04-02", "2026-04-03"]
    assert holdout == ["2026-04-06", "2026-04-07"]


def test_frozen_candidates_include_phase7_mild_policy() -> None:
    policies = {p.name: p for p in frozen_candidate_policies()}

    assert "lane_a_accept_all" in policies
    mild = policies["phase7_mild_margin_or_confirm"]
    assert mild.kind == "margin_or_confirm"
    assert mild.min_side_net_power == -0.15
    assert mild.min_side_net_over_trap == -0.50
    assert mild.max_trap == 0.80
    assert mild.min_score_margin == 3.0
    assert mild.conflict_mode == "allow"


def test_policy_verdict_blocks_any_missed_ladder_winner() -> None:
    lane_a = {
        "decisive_accuracy": 0.5,
        "median_mae_before_1p5x_hit": -5.0,
    }
    policy = {
        "decisive_accuracy": 0.6,
        "median_mae_before_1p5x_hit": -4.0,
    }
    for tag in ["1p2x", "1p3x", "1p5x", "1p7x", "2p0x"]:
        policy[f"capture_rate_vs_lane_a_{tag}"] = 1.0
        policy[f"abstained_hit_count_{tag}"] = 0
    policy["capture_rate_vs_lane_a_1p3x"] = 0.95
    policy["abstained_hit_count_1p3x"] = 1

    verdict = policy_verdict(
        policy_metrics=policy,
        lane_a_metrics=lane_a,
        min_decisive_rows=5,
        holdout_decisive_rows=10,
    )

    assert verdict["promotion_eligible"] is False
    assert verdict["capture_ok_all_targets"] is False
    assert verdict["missed_winner_ok_all_targets"] is False
