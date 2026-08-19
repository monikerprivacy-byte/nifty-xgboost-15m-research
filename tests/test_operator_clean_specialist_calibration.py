from __future__ import annotations

import math

import numpy as np
import pandas as pd

from analyze_operator_clean_specialist_calibration import (
    _bin_table,
    _ece,
    _pick_best_method,
    _recommend_method,
    _summary_from_hits,
    _topk_metrics,
)


def test_ece_is_zero_for_perfect_constant_bin_match() -> None:
    y = np.array([0, 0, 1, 1], dtype=int)
    p = np.array([0.0, 0.0, 1.0, 1.0], dtype=float)
    ece = _ece(y, p, bins=2)
    assert ece is not None
    assert math.isclose(ece, 0.0, abs_tol=1e-9)


def test_pick_best_method_prefers_lowest_logloss_then_brier() -> None:
    val_metrics = {
        "raw": {"logloss": 0.42, "brier": 0.16, "ece_10": 0.07},
        "sigmoid": {"logloss": 0.39, "brier": 0.17, "ece_10": 0.06},
        "isotonic": {"logloss": 0.39, "brier": 0.15, "ece_10": 0.05},
    }
    assert _pick_best_method(val_metrics) == "isotonic"


def test_recommend_method_prefers_sigmoid_when_validation_is_sparse() -> None:
    val_metrics = {
        "raw": {"logloss": 0.42, "brier": 0.16, "ece_10": 0.07},
        "sigmoid": {"logloss": 0.21, "brier": 0.08, "ece_10": 0.03},
        "isotonic": {"logloss": 0.18, "brier": 0.07, "ece_10": 0.01},
    }
    chosen, reason, best = _recommend_method(val_metrics, val_rows=185, val_positives=2)
    assert best == "isotonic"
    assert chosen == "sigmoid"
    assert reason == "sparse_validation_prefers_sigmoid"


def test_topk_metrics_rank_by_probability_with_session_caps() -> None:
    rows = pd.DataFrame(
        {
            "session_date": ["2026-04-01", "2026-04-01", "2026-04-02", "2026-04-02"],
            "symbol": ["A", "B", "A", "B"],
            "event_ts": pd.to_datetime(
                ["2026-04-01 09:15", "2026-04-01 09:30", "2026-04-02 09:15", "2026-04-02 09:30"]
            ),
            "audit_prob": [0.9, 0.2, 0.8, 0.7],
            "y_ce_1p5x": [1, 0, 0, 1],
            "ce_minutes_to_1p5x": [10.0, np.nan, np.nan, 22.0],
            "ce_mae_before_1p5x_pct": [-3.0, np.nan, np.nan, -8.0],
        }
    )
    topk = _topk_metrics(rows, "audit_prob", "y_ce_1p5x", "ce_minutes_to_1p5x", "ce_mae_before_1p5x_pct", ks=(1, 2))
    assert math.isclose(topk["top1"]["hit_rate"], 0.5, rel_tol=1e-9)
    assert math.isclose(topk["top1"]["session_any_hit_rate"], 0.5, rel_tol=1e-9)
    assert math.isclose(topk["top2"]["hit_rate"], 0.5, rel_tol=1e-9)
    assert topk["top1"]["top_symbols"][0]["symbol"] == "A"


def test_summary_from_hits_and_bin_table_handle_empty_and_hits() -> None:
    empty = pd.DataFrame(columns=["target", "minutes", "mae"])
    summary = _summary_from_hits(empty, "target", "minutes", "mae")
    assert summary["rows"] == 0
    assert summary["hit_rate"] is None

    rows = pd.DataFrame(
        {
            "session_date": ["2026-04-01", "2026-04-01"],
            "target": [1, 0],
            "minutes": [12.0, np.nan],
            "mae": [-5.0, np.nan],
        }
    )
    summary = _summary_from_hits(rows, "target", "minutes", "mae")
    assert math.isclose(summary["hit_rate"], 0.5, rel_tol=1e-9)
    assert math.isclose(summary["session_any_hit_rate"], 1.0, rel_tol=1e-9)
    bins = _bin_table(np.array([0, 1]), np.array([0.2, 0.8]), bins=2)
    assert len(bins) == 2
