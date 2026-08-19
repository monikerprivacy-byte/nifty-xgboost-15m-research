from __future__ import annotations

import pandas as pd

from train_operator_clean_ce_demand_bounce_specialist import (
    _filtered_splits as ce_filtered_splits,
    _select_threshold as ce_select_threshold,
)
from train_operator_clean_pe_breakdown_pressure_specialist import (
    _filtered_splits as pe_filtered_splits,
    _select_threshold as pe_select_threshold,
)


def test_ce_threshold_respects_min_rows_and_floor() -> None:
    frame = pd.DataFrame({"ce_demand_bounce_score": [0.10, 0.20, 0.33, 0.41, 0.52, 0.61, 0.70]})
    threshold = ce_select_threshold(frame, quantile=0.90, floor=0.45, min_train_rows=3)
    assert 0.45 <= threshold <= 0.70
    assert int((frame["ce_demand_bounce_score"] >= threshold).sum()) >= 3


def test_pe_threshold_respects_min_rows_and_floor() -> None:
    frame = pd.DataFrame({"pe_breakdown_pressure_score": [0.05, 0.12, 0.18, 0.24, 0.28, 0.33, 0.39]})
    threshold = pe_select_threshold(frame, quantile=0.90, floor=0.22, min_train_rows=3)
    assert 0.22 <= threshold <= 0.39
    assert int((frame["pe_breakdown_pressure_score"] >= threshold).sum()) >= 3


def test_filtered_splits_follow_side_specific_scores() -> None:
    split = {
        "train": pd.DataFrame(
            {
                "ce_demand_bounce_score": [0.20, 0.55, 0.70],
                "pe_breakdown_pressure_score": [0.10, 0.31, 0.41],
            }
        ),
        "val": pd.DataFrame(
            {
                "ce_demand_bounce_score": [0.48, 0.62],
                "pe_breakdown_pressure_score": [0.19, 0.35],
            }
        ),
        "test": pd.DataFrame(
            {
                "ce_demand_bounce_score": [0.51, 0.27],
                "pe_breakdown_pressure_score": [0.29, 0.14],
            }
        ),
    }

    ce_filtered = ce_filtered_splits(split, threshold=0.50)
    pe_filtered = pe_filtered_splits(split, threshold=0.30)

    assert [len(ce_filtered[name]) for name in ("train", "val", "test")] == [2, 1, 1]
    assert [len(pe_filtered[name]) for name in ("train", "val", "test")] == [2, 1, 0]
