from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from analyze_operator_clean_rolling_ablation import (
    build_rolling_folds,
    build_variant_feature_sets,
)


def _sample_frame() -> pd.DataFrame:
    base = datetime(2026, 3, 18, 9, 15)
    rows = []
    dates = [date(2026, 3, 18) + timedelta(days=i) for i in range(16)]
    for idx, session_date in enumerate(dates):
        rows.append(
            {
                "event_id": f"evt_{idx}",
                "session_date": session_date,
                "event_ts": base + timedelta(days=idx),
                "symbol": "NIFTY",
                "y_ce_1p5x": 1 if idx in (3, 10) else 0,
                "y_pe_1p5x": 1 if idx in (6, 12) else 0,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 0,
            }
        )
    return pd.DataFrame(rows)


def test_build_variant_feature_sets_has_expected_counts() -> None:
    variants = build_variant_feature_sets(model_dir=None)

    assert len(variants["base_62"]) == 62
    assert len(variants["base_62_plus_mtf_core"]) == 80
    assert len(variants["full_89"]) == 89
    assert set(variants["base_62"]).issubset(set(variants["full_89"]))
    assert set(variants["base_62_plus_mtf_core"]).issubset(set(variants["full_89"]))


def test_build_rolling_folds_skips_low_decisive_test_blocks_and_keeps_non_overlap() -> None:
    frame = _sample_frame()
    folds = build_rolling_folds(
        frame,
        train_sessions=6,
        val_sessions=2,
        test_sessions=3,
        step_sessions=3,
        min_test_decisive_rows=1,
    )

    assert len(folds) >= 2
    all_test_dates = []
    for fold in folds:
        assert len(fold.train_dates) == 6
        assert len(fold.val_dates) == 2
        assert len(fold.test_dates) == 3
        all_test_dates.extend(list(fold.test_dates))

    assert len(all_test_dates) == len(set(all_test_dates))
