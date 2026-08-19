from __future__ import annotations

from pathlib import Path

import pandas as pd

from low_conf_manipulated_move_regime_trainer import (
    ALLOWED_BANDS,
    ALLOWED_SIDE,
    build_rolling_day_folds,
    prepare_training_frame,
    run_low_conf_regime_research,
)


def _row(
    trade_date: str,
    ts_iso: str,
    symbol: str,
    selected_side: str,
    confidence_band: str,
    capture_1: bool,
    capture_2: bool,
    late: bool,
    signal_age_sec: float = 120.0,
) -> dict:
    return {
        "trade_date": trade_date,
        "ts_iso": ts_iso,
        "symbol": symbol,
        "segment_type": "INDEX" if symbol in {"NIFTY", "BANKNIFTY", "SENSEX"} else "STOCK",
        "selected_side": selected_side,
        "confidence_band": confidence_band,
        "effective_confidence_pct": 34.0 if confidence_band == "30_38" else 41.0,
        "confidence_pct": 41.0,
        "selection_confidence_pct": 34.0,
        "signal_age_sec": signal_age_sec,
        "signal_origin_age_sec": signal_age_sec + 30.0,
        "tick_volume_delta": 1.0,
        "tick_oi_delta": 0.5,
        "underlying": 22800.0 if symbol == "NIFTY" else 1800.0,
        "strike": 22850.0 if symbol == "NIFTY" else 1840.0,
        "contract_ltp": 12.0,
        "dup_rows": 1,
        "contract_spread_pct": None,
        "contract_depth_support_lots": None,
        "contract_depth_support_qty": None,
        "iv": None,
        "oi": None,
        "delta": None,
        "theta": None,
        "gamma": None,
        "vega": None,
        "is_allowed": False,
        "stock_pressure_dual_pressure_flag": False,
        "late_signal_flag": bool(late),
        "trade": "AVOID",
        "contract_source": "DHAN_WS_LIVE",
        "underlying_source": "DHAN_WS_LIVE",
        "contract_reality_grade": "B",
        "contract_mark_mode": "EXACT_LIVE",
        "entry_block_reason": "signal_not_allowed" if not late else "late_session_window_over",
        "nifty_absorption_tag": "ABSORB" if symbol == "NIFTY" else "NA",
        "mtf_sync_tag": "SYNC_OK",
        "new_money_bias": "CE_NEW",
        "expiry": "2026-03-30",
        "low_conf_buyer_capture_1p5x": capture_1,
        "low_conf_buyer_capture_2p0x": capture_2,
        "late_for_buyer_no_trade": late,
    }


def test_prepare_training_frame_filters_ce_bands_and_derives_columns() -> None:
    raw = pd.DataFrame(
        [
            _row("2026-03-09", "2026-03-09T09:15:00", "NIFTY", "CE", "30_38", True, False, False),
            _row("2026-03-09", "2026-03-09T09:16:00", "NIFTY", "PE", "30_38", False, False, False),
            _row("2026-03-09", "2026-03-09T09:17:00", "NIFTY", "CE", "20_30", False, False, False),
        ]
    )
    out = prepare_training_frame(raw)
    assert len(out) == 1
    assert out["selected_side"].iloc[0] == ALLOWED_SIDE
    assert out["confidence_band"].iloc[0] in ALLOWED_BANDS
    assert "days_to_expiry" in out.columns
    assert "minute_of_day" in out.columns
    assert "signed_moneyness_pct" in out.columns


def test_build_rolling_day_folds_orders_dates() -> None:
    raw = pd.DataFrame(
        [
            _row("2026-03-09", "2026-03-09T09:15:00", "NIFTY", "CE", "30_38", True, False, False),
            _row("2026-03-13", "2026-03-13T09:15:00", "NIFTY", "CE", "38_45", False, False, False),
            _row("2026-03-16", "2026-03-16T09:15:00", "NIFTY", "CE", "30_38", True, True, False),
            _row("2026-03-27", "2026-03-27T09:15:00", "NIFTY", "CE", "38_45", False, False, True),
        ]
    )
    df = prepare_training_frame(raw)
    folds = build_rolling_day_folds(df)
    assert len(folds) == 2
    assert folds[0]["train_dates"] == ["2026-03-09"]
    assert folds[0]["val_dates"] == ["2026-03-13"]
    assert folds[0]["test_dates"] == ["2026-03-16"]
    assert folds[1]["train_dates"] == ["2026-03-09", "2026-03-13"]
    assert folds[1]["val_dates"] == ["2026-03-16"]
    assert folds[1]["test_dates"] == ["2026-03-27"]


def test_run_low_conf_regime_research_end_to_end(tmp_path: Path) -> None:
    rows = []
    for idx in range(40):
        rows.append(
            _row(
                "2026-03-09",
                f"2026-03-09T09:{15 + idx // 2:02d}:00",
                "NIFTY" if idx % 2 == 0 else "BHARTIARTL",
                "CE",
                "30_38" if idx % 3 else "38_45",
                capture_1=idx % 5 == 0,
                capture_2=idx % 9 == 0,
                late=False,
            )
        )
    for idx in range(24):
        rows.append(
            _row(
                "2026-03-13",
                f"2026-03-13T09:{15 + idx // 2:02d}:00",
                "NIFTY",
                "CE",
                "30_38",
                capture_1=idx % 7 == 0,
                capture_2=False,
                late=False,
            )
        )
    for idx in range(24):
        rows.append(
            _row(
                "2026-03-16",
                f"2026-03-16T09:{15 + idx // 2:02d}:00",
                "BHARTIARTL",
                "CE",
                "38_45",
                capture_1=idx % 4 == 0,
                capture_2=idx % 8 == 0,
                late=False,
            )
        )
    for idx in range(24):
        rows.append(
            _row(
                "2026-03-27",
                f"2026-03-27T09:{15 + idx // 2:02d}:00",
                "NIFTY",
                "CE",
                "30_38",
                capture_1=False,
                capture_2=False,
                late=idx % 3 == 0,
                signal_age_sec=1200.0,
            )
        )
    csv_path = tmp_path / "label_pack.csv.gz"
    pd.DataFrame(rows).to_csv(csv_path, index=False, compression="gzip")
    result = run_low_conf_regime_research(csv_path)
    assert result["scope"] == "low_conf_manipulated_move_r2_xgb_v1"
    assert result["dataset"]["rows"] > 0
    assert len(result["folds"]) == 2
    assert result["feature_matrix"]["encoded_feature_count"] > 0
    assert "watchlist_capture_1p5x_pct" in result["aggregate"]
