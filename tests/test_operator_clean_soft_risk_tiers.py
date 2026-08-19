from __future__ import annotations

import pandas as pd

from analyze_operator_clean_soft_risk_tiers import (
    ExtremeBlockerConfig,
    add_soft_risk_tiers,
    blocker_mask,
    resolve_holdout_dates,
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
            },
            {
                "session_date": "2026-04-02",
                "event_ts": "2026-04-02 09:15:00",
                "symbol": "NIFTY",
                "ce_trade_score_final": 55.0,
                "pe_trade_score_final": 50.0,
                "net_power_mtf_signed": -0.45,
                "net_over_trap_mtf_signed": -0.80,
                "trap_15m_norm": 0.82,
                "trap_1h_norm": 0.80,
                "trap_4h_norm": 0.70,
                "power_alignment_mtf_norm": 0.3333,
                "power_conflict_flag": 1.0,
                "high_power_high_trap_flag": 0.0,
                "mtf_confirmed_share": 0.25,
                "y_ce_1p5x": 0,
                "y_pe_1p5x": 1,
            },
        ]
    )


def test_soft_risk_tiers_mark_clean_and_danger_rows() -> None:
    out = add_soft_risk_tiers(_frame())

    assert out.loc[0, "soft_risk_tier"] == "A_PLUS"
    assert out.loc[1, "soft_risk_tier"] == "DANGER"
    assert out.loc[0, "soft_risk_score"] < out.loc[1, "soft_risk_score"]


def test_extreme_blocker_blocks_only_high_risk_low_margin_row() -> None:
    out = add_soft_risk_tiers(_frame())
    mask = blocker_mask(out, ExtremeBlockerConfig(name="danger", danger_tier_only=True))

    assert mask.tolist() == [False, True]


def test_resolve_holdout_dates_by_explicit_range() -> None:
    frame = pd.DataFrame({"session_date": ["2026-04-01", "2026-04-02", "2026-04-03"]})

    calibration, holdout = resolve_holdout_dates(
        frame,
        holdout_sessions=1,
        holdout_start_date="2026-04-02",
        holdout_end_date="2026-04-03",
    )

    assert calibration == ["2026-04-01"]
    assert holdout == ["2026-04-02", "2026-04-03"]
