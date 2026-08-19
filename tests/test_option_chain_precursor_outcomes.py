from __future__ import annotations

import pandas as pd

from analyze_option_chain_precursor_outcomes import (
    _build_precursor_rows,
    _lottery_meta_from_precursor,
    _precursor_state,
)


def test_precursor_state_priority() -> None:
    assert _precursor_state(10.0, 5.0) == "NEAR_AND_FAR_BUILD"
    assert _precursor_state(10.0, 0.0) == "NEAR_BUILD_ONLY"
    assert _precursor_state(0.0, 5.0) == "FAR_BUILD_ONLY"
    assert _precursor_state(0.0, 0.0) == "NO_POSITIVE_BUILD"


def test_lottery_meta_marks_front_near_and_far_build_live() -> None:
    row = {
        "dte": 3,
        "near_atm_pos_oi_change": 1000.0,
        "far_otm_pos_oi_change": 900.0,
        "far_otm_concentration": 0.11,
        "precursor_state": "NEAR_AND_FAR_BUILD",
    }
    out = _lottery_meta_from_precursor(row)
    assert out["lottery_lane_label"] == "CONVEXITY LIVE"
    assert out["lottery_heat_pct"] is not None


def test_build_precursor_rows_extracts_expected_state() -> None:
    df = pd.DataFrame(
        [
            {
                "trade_date": pd.Timestamp("2026-04-01").date(),
                "symbol": "NIFTY",
                "expiry_date": pd.Timestamp("2026-04-07").date(),
                "expiry_rank": 1,
                "strike": 22100.0,
                "option_type": "PE",
                "close": 110.0,
                "high": 125.0,
                "oi": 1000.0,
                "oi_change": 400.0,
                "underlying_price": 22200.0,
            },
            {
                "trade_date": pd.Timestamp("2026-04-01").date(),
                "symbol": "NIFTY",
                "expiry_date": pd.Timestamp("2026-04-07").date(),
                "expiry_rank": 1,
                "strike": 22300.0,
                "option_type": "CE",
                "close": 115.0,
                "high": 132.0,
                "oi": 1000.0,
                "oi_change": 420.0,
                "underlying_price": 22200.0,
            },
            {
                "trade_date": pd.Timestamp("2026-04-01").date(),
                "symbol": "NIFTY",
                "expiry_date": pd.Timestamp("2026-04-07").date(),
                "expiry_rank": 1,
                "strike": 22800.0,
                "option_type": "CE",
                "close": 12.0,
                "high": 20.0,
                "oi": 900.0,
                "oi_change": 650.0,
                "underlying_price": 22200.0,
            },
            {
                "trade_date": pd.Timestamp("2026-04-01").date(),
                "symbol": "NIFTY",
                "expiry_date": pd.Timestamp("2026-04-07").date(),
                "expiry_rank": 1,
                "strike": 21600.0,
                "option_type": "PE",
                "close": 11.0,
                "high": 18.0,
                "oi": 950.0,
                "oi_change": 610.0,
                "underlying_price": 22200.0,
            },
        ]
    )
    out = _build_precursor_rows(df)
    assert len(out) == 1
    row = out.iloc[0].to_dict()
    assert row["precursor_state"] == "NEAR_AND_FAR_BUILD"
    assert row["lottery_lane_label"] in {"CONVEXITY LIVE", "CONVEXITY WATCH"}
