from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from build_bottom_state_meta_v1 import BOTTOM_STATE_META_V1_COLUMNS
from build_bottom_state_meta_v1_feature_manifest import build_bottom_state_feature_manifest
from train_bottom_state_meta_v1 import (
    prepare_model_frame,
    split_frame_time_ordered,
    train_bottom_state_meta_v1,
)


def _expiry_meta(bucket: str) -> tuple[float, int]:
    if bucket == "0DTE":
        return 0.0, 0
    if bucket == "1DTE":
        return 1.0, 1
    if bucket == "2_3DTE":
        return 2.0, 2
    return 5.0, 3


def _synthetic_bottom_state_frame(days: int = 36) -> pd.DataFrame:
    rows = []
    expiry_buckets = ["0DTE", "1DTE", "2_3DTE", "4D_PLUS"]
    label_specs = {
        0: {"name": "NONE", "flush": 4.0, "reclaim": 0.4, "ret": -0.2, "fmax": 1.10, "fmin": -6.0, "hits": (False, False, False, False)},
        1: {"name": "FLUSH", "flush": 25.0, "reclaim": 1.2, "ret": -1.8, "fmax": 1.12, "fmin": -13.0, "hits": (False, False, False, False)},
        2: {"name": "RECLAIM", "flush": 27.0, "reclaim": 5.5, "ret": 1.4, "fmax": 1.28, "fmin": -11.0, "hits": (True, False, False, False)},
        3: {"name": "CONTINUATION", "flush": 29.0, "reclaim": 8.2, "ret": 2.8, "fmax": 1.70, "fmin": -7.0, "hits": (True, True, True, True)},
    }
    start_date = date(2026, 1, 2)
    for day_idx in range(days):
        trade_day = start_date + timedelta(days=day_idx)
        segment = "INDEX" if day_idx % 2 == 0 else "STOCK"
        symbol = "NIFTY" if segment == "INDEX" else "HDFCBANK"
        continuation_floor = 1.5 if segment == "INDEX" else 1.3
        continuation_mae_floor = -14.0 if segment == "INDEX" else -16.0
        for bucket_idx, bucket in enumerate(expiry_buckets):
            days_to_expiry, expiry_ord = _expiry_meta(bucket)
            expiry_day = trade_day + timedelta(days=int(days_to_expiry))
            for label_id, spec in label_specs.items():
                minute_offset = bucket_idx * 20 + label_id
                ts = datetime.combine(trade_day, time(9, 15)) + timedelta(minutes=minute_offset)
                close = 40.0 + bucket_idx * 12.0 + label_id * 8.0 + (day_idx % 5)
                underlying = 24000.0 + bucket_idx * 10.0 + day_idx
                strike = underlying + (bucket_idx - 1.5) * 50.0
                strike_distance_pct = abs(strike - underlying) * 100.0 / underlying
                future_max = max(spec["fmax"], continuation_floor + 0.2 if label_id == 3 else spec["fmax"])
                row = {col: None for col in BOTTOM_STATE_META_V1_COLUMNS}
                row.update(
                    {
                        "ts": ts,
                        "trade_date": trade_day,
                        "symbol": symbol,
                        "segment": segment,
                        "option_type": "CE" if label_id % 2 == 0 else "PE",
                        "strike": float(strike),
                        "expiry_date": expiry_day,
                        "source": "synthetic_bottom_state",
                        "close": close,
                        "high": close * (1.02 if label_id >= 2 else 1.01),
                        "low": close * (0.97 if label_id >= 1 else 0.99),
                        "vol": 900.0 + bucket_idx * 70.0 + label_id * 25.0,
                        "oi": 4000.0 + bucket_idx * 150.0 + label_id * 80.0,
                        "underlying_price": underlying,
                        "days_to_expiry": days_to_expiry,
                        "same_day_expiry_flag": bool(days_to_expiry == 0.0),
                        "expiry_bucket": bucket,
                        "expiry_bucket_ord": expiry_ord,
                        "time_from_open_min": minute_offset,
                        "time_to_close_min": (15 * 60 + 29) - (9 * 60 + 15 + minute_offset),
                        "dte_x_time_to_close": days_to_expiry * ((15 * 60 + 29) - (9 * 60 + 15 + minute_offset)),
                        "strike_distance_pct": strike_distance_pct,
                        "strike_distance_x_dte": strike_distance_pct * (days_to_expiry + 1.0),
                        "premium_bucket": "20_TO_50" if close < 50.0 else "50_TO_100" if close < 100.0 else "100_PLUS",
                        "contract_ret_1m_pct": spec["ret"],
                        "contract_ret_3m_pct": spec["ret"] * 1.25,
                        "contract_ret_5m_pct": spec["ret"] * 1.5,
                        "underlying_ret_1m_pct": 0.15 * label_id,
                        "underlying_ret_3m_pct": 0.22 * label_id,
                        "underlying_ret_5m_pct": 0.30 * label_id,
                        "range_pct": 1.0 + label_id * 0.6,
                        "vol_ratio_5": 0.9 + label_id * 0.25,
                        "oi_ratio_5": 0.95 + label_id * 0.18,
                        "oi_delta_1m": label_id * 12.0,
                        "close_vs_ema3_pct": -0.4 if label_id == 1 else 0.25 * label_id,
                        "close_vs_ema8_pct": -0.6 if label_id == 1 else 0.18 * label_id,
                        "flush_drawdown_10m_pct": spec["flush"],
                        "reclaim_from_low_5m_pct": spec["reclaim"],
                        "reclaim_from_low_10m_pct": spec["reclaim"] + 1.0,
                        "future_max_mult_5m": min(future_max, 1.22 if label_id < 3 else future_max),
                        "future_max_mult_15m": min(future_max, 1.35 if label_id < 3 else future_max),
                        "future_max_mult_30m": min(future_max, 1.45 if label_id < 3 else future_max),
                        "future_max_mult_session": future_max,
                        "future_min_return_15m_pct": spec["fmin"],
                        "future_min_return_30m_pct": spec["fmin"] - 1.0,
                        "future_min_return_session_pct": spec["fmin"] - 2.0,
                        "hit_1p2x_15m": bool(spec["hits"][0]),
                        "hit_1p2x_session": bool(spec["hits"][0]),
                        "hit_1p3x_session": bool(spec["hits"][1]),
                        "hit_1p5x_session": bool(spec["hits"][2]),
                        "hit_2p0x_session": bool(spec["hits"][3] and bucket != "4D_PLUS"),
                        "flush_seed_v1": bool(label_id == 1),
                        "reclaim_seed_v1": bool(label_id in {2, 3}),
                        "continuation_seed_v1": bool(label_id == 3),
                        "continuation_floor_mult_v1": continuation_floor,
                        "continuation_early_mae_floor_pct_v1": continuation_mae_floor,
                        "bottom_state_label_v1": spec["name"],
                        "bottom_state_label_id_v1": label_id,
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_model_frame_expands_manifest_columns() -> None:
    frame = _synthetic_bottom_state_frame(days=2)
    manifest = build_bottom_state_feature_manifest(schema_columns=list(BOTTOM_STATE_META_V1_COLUMNS))

    prepared = prepare_model_frame(frame, manifest)

    training_cols = manifest["training_feature_columns"]
    assert set(training_cols).issubset(prepared.columns)
    assert prepared["segment__INDEX"].sum() > 0
    assert prepared["expiry_bucket__0DTE"].sum() > 0
    assert prepared["premium_bucket__50_TO_100"].sum() > 0


def test_split_frame_time_ordered_keeps_chronological_boundaries() -> None:
    frame = _synthetic_bottom_state_frame(days=30)
    split = split_frame_time_ordered(frame, minimum_holdout_days=6)

    assert not split["train"].empty
    assert not split["val"].empty
    assert not split["test"].empty
    assert max(split["train"]["trade_date"]) < min(split["val"]["trade_date"])
    assert max(split["val"]["trade_date"]) < min(split["test"]["trade_date"])


def test_train_bottom_state_meta_v1_smoke_generates_models_and_reports(tmp_path: Path) -> None:
    frame = _synthetic_bottom_state_frame(days=36)
    parquet_path = tmp_path / "bottom_state_meta_v1_latest.parquet"
    manifest_path = tmp_path / "bottom_state_meta_v1_feature_manifest_latest.json"
    model_root = tmp_path / "models"

    frame.to_parquet(parquet_path, index=False)
    manifest = build_bottom_state_feature_manifest(schema_columns=list(BOTTOM_STATE_META_V1_COLUMNS), parquet_path=parquet_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    out = train_bottom_state_meta_v1(
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        model_root=model_root,
        log_dir=tmp_path / "logs",
        artifact_dir=tmp_path / "artifacts",
        params_override={"n_estimators": 24, "early_stopping_rounds": 5, "max_depth": 3},
    )

    report = out["report"]
    assert report["recommended_strategy"] in {"pooled_multiclass", "split_head_ensemble"}
    assert "pooled_model" in report
    assert "split_models" in report
    assert report["strategy_compare"]["pooled_multiclass"]["rows"] > 0
    assert report["strategy_compare"]["split_head_ensemble"]["rows"] > 0
    assert Path(out["paths"]["report_json_latest"]).exists()
    assert Path(report["pooled_model"]["artifacts"]["model"]).exists()
    for payload in report["split_models"].values():
        assert Path(payload["artifacts"]["model"]).exists()
