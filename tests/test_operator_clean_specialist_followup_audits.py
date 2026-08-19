from __future__ import annotations

import math

import pandas as pd

from analyze_operator_clean_specialist_extended_holdout import _split_train_val_dates
from analyze_operator_clean_specialist_missed_winners import _winner_rows


def test_split_train_val_dates_keeps_non_empty_train_and_val() -> None:
    train_dates, val_dates = _split_train_val_dates(
        ["2026-04-01", "2026-04-02", "2026-04-03", "2026-04-04", "2026-04-07", "2026-04-08"]
    )
    assert train_dates == ["2026-04-01", "2026-04-02", "2026-04-03", "2026-04-04"]
    assert val_dates == ["2026-04-07", "2026-04-08"]


def test_winner_rows_separates_not_selected_and_below_topk() -> None:
    rows = pd.DataFrame(
        {
            "event_id": ["a", "b", "c", "d"],
            "session_date": ["2026-04-01"] * 4,
            "symbol": ["AAA", "BBB", "CCC", "DDD"],
            "event_ts": pd.to_datetime(
                ["2026-04-01 09:15", "2026-04-01 09:20", "2026-04-01 09:25", "2026-04-01 09:30"]
            ),
            "baseline_selected_side": ["CE", "PE", "CE", "CE"],
            "audit_prob": [0.90, 0.80, 0.70, 0.60],
            "ce_demand_bounce_score": [0.5, 0.4, 0.3, 0.2],
            "y_ce_1p5x": [0, 1, 1, 0],
            "ce_minutes_to_1p5x": [None, 20.0, 15.0, None],
            "ce_mae_before_1p5x_pct": [None, -5.0, -2.0, None],
        }
    )
    out = _winner_rows(
        rows,
        side="CE",
        target_col="y_ce_1p5x",
        minutes_col="ce_minutes_to_1p5x",
        mae_col="ce_mae_before_1p5x_pct",
        score_field="ce_demand_bounce_score",
        top_k=1,
    )
    assert out["winner_count"] == 2
    assert out["captured_count"] == 0
    assert out["missed_count"] == 2
    assert out["miss_category_counts"]["not_selected_side"] == 1
    assert out["miss_category_counts"]["selected_below_topk"] == 1
    assert {row["symbol"] for row in out["missed_rows"]} == {"BBB", "CCC"}


def test_winner_rows_captures_selected_topk() -> None:
    rows = pd.DataFrame(
        {
            "event_id": ["a", "b"],
            "session_date": ["2026-04-01", "2026-04-01"],
            "symbol": ["AAA", "BBB"],
            "event_ts": pd.to_datetime(["2026-04-01 09:15", "2026-04-01 09:20"]),
            "baseline_selected_side": ["CE", "CE"],
            "audit_prob": [0.90, 0.20],
            "ce_demand_bounce_score": [0.5, 0.2],
            "y_ce_1p5x": [1, 0],
            "ce_minutes_to_1p5x": [11.0, None],
            "ce_mae_before_1p5x_pct": [-3.0, None],
        }
    )
    out = _winner_rows(
        rows,
        side="CE",
        target_col="y_ce_1p5x",
        minutes_col="ce_minutes_to_1p5x",
        mae_col="ce_mae_before_1p5x_pct",
        score_field="ce_demand_bounce_score",
        top_k=1,
    )
    assert out["captured_count"] == 1
    assert math.isclose(out["captured_share"], 1.0, rel_tol=1e-9)
    assert out["missed_count"] == 0
