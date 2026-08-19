#!/usr/bin/env python3
"""
Research-only evaluation for the TradingView OBV+MACD indicator shared by the user.

Goal:
- compute a causal approximation of the indicator on per-contract OHLCV
- add normalized feature variants to the current ultra training frame
- compare baseline vs baseline+indicator on the current segment splits

This script does not mutate production models.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl
import xgboost as xgb

from data_engine import DataEngine
from evaluate_ultra_full_current import _entry_simulation, _mode_profile, json_safe
from settings import DB_TABLE_NAME
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_manifest,
    load_raw_rows,
    load_segment_meta,
    resolve_feature_columns,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
    train_direction,
    train_regressor,
    train_spike,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
LOGS_DIR = ROOT / "logs"
SEGMENTS = ["INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M", "EOD_INDEX", "EOD_STOCKS"]
PARTITION_COLS = ["symbol", "strike", "option_type", "expiry_date"]
TV_WINDOW = 28
TV_VOL_SMOOTH = 14
TV_DEMA_LEN = 9
TV_SLOW_EMA = 26
TV_SLOPE_LEN = 2
TV_FEATURES = [
    "tv_obv_shadow_rel",
    "tv_obv_out_rel",
    "tv_obv_macd_rel",
    "tv_obv_proj_rel",
    "tv_obv_channel_gap_rel",
    "tv_obv_channel_dev_rel",
    "tv_obv_trend_state",
    "tv_obv_trend_flip",
]


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _resolve_segments() -> List[str]:
    raw = str(os.getenv("TV_OBV_MACD_SEGMENTS", "") or "").strip()
    if not raw:
        return list(SEGMENTS)
    wanted = []
    for token in raw.split(","):
        seg = str(token).strip().upper()
        if seg and seg not in wanted:
            wanted.append(seg)
    return [seg for seg in SEGMENTS if seg in wanted]


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.size, np.nan, dtype=np.float64)
    if window <= 0 or values.size == 0:
        return out
    csum = np.cumsum(np.insert(values.astype(np.float64), 0, 0.0))
    idx = np.arange(window - 1, values.size)
    out[idx] = (csum[idx + 1] - csum[idx + 1 - window]) / float(window)
    return out


def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.size, np.nan, dtype=np.float64)
    if window <= 1 or values.size == 0:
        return out
    vals = values.astype(np.float64)
    csum = np.cumsum(np.insert(vals, 0, 0.0))
    csum_sq = np.cumsum(np.insert(vals * vals, 0, 0.0))
    idx = np.arange(window - 1, values.size)
    sums = csum[idx + 1] - csum[idx + 1 - window]
    sums_sq = csum_sq[idx + 1] - csum_sq[idx + 1 - window]
    mean = sums / float(window)
    var = np.maximum((sums_sq / float(window)) - (mean * mean), 0.0)
    out[idx] = np.sqrt(var)
    return out


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    vals = values.astype(np.float64)
    out = np.full(vals.size, np.nan, dtype=np.float64)
    if vals.size == 0:
        return out
    alpha = 1.0 if span <= 1 else (2.0 / (float(span) + 1.0))
    prev = np.nan
    for i, val in enumerate(vals):
        if not np.isfinite(val):
            out[i] = prev
            continue
        if not np.isfinite(prev):
            prev = val
        else:
            prev = (alpha * val) + ((1.0 - alpha) * prev)
        out[i] = prev
    return out


def _dema(values: np.ndarray, span: int) -> np.ndarray:
    ema1 = _ema(values, span)
    ema2 = _ema(ema1, span)
    return (2.0 * ema1) - ema2


def _slope_projection(values: np.ndarray, length: int = TV_SLOPE_LEN, offset: int = 0) -> np.ndarray:
    out = np.full(values.size, np.nan, dtype=np.float64)
    if length <= 1 or values.size < length:
        return out
    x = np.arange(2.0, float(length) + 2.0, dtype=np.float64)
    sum_x = float(np.sum(x))
    sum_x_sqr = float(np.sum(x * x))
    denom = (float(length) * sum_x_sqr) - (sum_x * sum_x)
    if abs(denom) < 1e-9:
        return out
    for end_idx in range(length - 1, values.size):
        window = values[end_idx - length + 1:end_idx + 1]
        if not np.all(np.isfinite(window)):
            continue
        sum_y = float(np.sum(window))
        sum_xy = float(np.sum(window * x))
        slope = ((float(length) * sum_xy) - (sum_x * sum_y)) / denom
        average = sum_y / float(length)
        intercept = average - (slope * sum_x / float(length)) + slope
        out[end_idx] = intercept + (slope * (float(length) - float(offset)))
    return out


def _t_channel(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = values.size
    basis = np.full(n, np.nan, dtype=np.float64)
    dev = np.full(n, np.nan, dtype=np.float64)
    trend = np.zeros(n, dtype=np.float64)
    flip = np.zeros(n, dtype=np.float64)
    cum_abs = 0.0
    prev_basis = np.nan
    prev_dev = np.nan
    prev_trend = 0.0
    for i, src in enumerate(values.astype(np.float64)):
        if not np.isfinite(src):
            basis[i] = prev_basis
            dev[i] = prev_dev
            trend[i] = prev_trend
            continue
        basis_ref = src if not np.isfinite(prev_basis) else prev_basis
        cum_abs += abs(src - basis_ref)
        n5 = float(i)
        a15 = (cum_abs / n5) if n5 > 0 else 0.0
        if src > (basis_ref + a15):
            curr_basis = src
        elif src < (basis_ref - a15):
            curr_basis = src
        else:
            curr_basis = basis_ref
        delta_basis = 0.0 if not np.isfinite(basis_ref) else (curr_basis - basis_ref)
        curr_dev = a15 if abs(delta_basis) > 1e-12 else (a15 if not np.isfinite(prev_dev) else prev_dev)
        if delta_basis > 0:
            curr_trend = 1.0
        elif delta_basis < 0:
            curr_trend = -1.0
        else:
            curr_trend = prev_trend
        curr_flip = curr_trend - prev_trend
        basis[i] = curr_basis
        dev[i] = curr_dev
        trend[i] = curr_trend
        flip[i] = curr_flip
        prev_basis = curr_basis
        prev_dev = curr_dev
        prev_trend = curr_trend
    return basis, dev, trend, flip


def _compute_tv_indicator_features(group: pl.DataFrame) -> pl.DataFrame:
    high = group["high"].to_numpy().astype(np.float64)
    low = group["low"].to_numpy().astype(np.float64)
    close = group["close"].to_numpy().astype(np.float64)
    volume = group["vol"].to_numpy().astype(np.float64)
    close_safe = np.where(np.abs(close) > 1e-9, close, np.nan)

    close_diff = np.diff(close, prepend=np.nan)
    sign = np.where(close_diff > 0.0, 1.0, np.where(close_diff < 0.0, -1.0, 0.0))
    signed_vol = np.where(np.isfinite(sign) & np.isfinite(volume), sign * volume, 0.0)
    obv_flow = np.cumsum(signed_vol)

    price_spread = _rolling_std(high - low, TV_WINDOW)
    smooth = _rolling_mean(obv_flow, TV_VOL_SMOOTH)
    flow_delta = obv_flow - np.nan_to_num(smooth, nan=0.0)
    v_spread = _rolling_std(flow_delta, TV_WINDOW)
    shadow = np.where(np.isfinite(v_spread) & (v_spread > 1e-9), (flow_delta / v_spread) * np.nan_to_num(price_spread, nan=0.0), 0.0)
    out = np.where(shadow > 0.0, high + shadow, low + shadow)
    ma = _dema(out, TV_DEMA_LEN)
    slow_ma = _ema(close, TV_SLOW_EMA)
    macd = ma - slow_ma
    proj = _slope_projection(macd, length=TV_SLOPE_LEN, offset=0)
    basis, dev, trend, flip = _t_channel(proj)

    def pct(arr: np.ndarray) -> np.ndarray:
        return np.nan_to_num((arr / close_safe) * 100.0, nan=0.0, posinf=0.0, neginf=0.0)

    def pct_gap(arr: np.ndarray) -> np.ndarray:
        return np.nan_to_num(((arr / close_safe) - 1.0) * 100.0, nan=0.0, posinf=0.0, neginf=0.0)

    features = {
        "tv_obv_shadow_rel": pct(shadow),
        "tv_obv_out_rel": pct_gap(out),
        "tv_obv_macd_rel": pct(macd),
        "tv_obv_proj_rel": pct(proj),
        "tv_obv_channel_gap_rel": pct(proj - basis),
        "tv_obv_channel_dev_rel": pct(dev),
        "tv_obv_trend_state": np.nan_to_num(trend, nan=0.0),
        "tv_obv_trend_flip": np.nan_to_num(flip, nan=0.0),
    }
    return group.with_columns([pl.Series(name=name, values=values) for name, values in features.items()])


def augment_with_tv_obv_macd(df_feat: pl.DataFrame) -> pl.DataFrame:
    if df_feat.is_empty():
        return df_feat
    tagged = df_feat.with_row_index("_row_id")
    groups = tagged.partition_by(PARTITION_COLS, maintain_order=True)
    enriched: List[pl.DataFrame] = []
    for group in groups:
        group_sorted = group.sort("ts" if "ts" in group.columns else "date")
        enriched.append(_compute_tv_indicator_features(group_sorted))
    out = pl.concat(enriched, how="vertical_relaxed").sort("_row_id").drop("_row_id")
    fill_exprs = [pl.col(name).fill_nan(0.0).fill_null(0.0).cast(pl.Float64).alias(name) for name in TV_FEATURES]
    return out.with_columns(fill_exprs)


def _booster_gain_map(model: xgb.XGBModel, feature_cols: List[str]) -> Dict[str, float]:
    raw = model.get_booster().get_score(importance_type="gain") or {}
    out: Dict[str, float] = {}
    for key, val in raw.items():
        if not (isinstance(key, str) and key.startswith("f")):
            continue
        try:
            idx = int(key[1:])
        except Exception:
            continue
        if 0 <= idx < len(feature_cols):
            out[feature_cols[idx]] = float(val)
    return out


def _train_variant(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: List[str],
    params: Dict[str, Any],
    spike_min_return_pct: float,
) -> Dict[str, Any]:
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)

    y_train_dir = train_df["y_direction"].to_numpy().astype(np.int32)
    y_val_dir = val_df["y_direction"].to_numpy().astype(np.int32)
    y_test_dir = test_df["y_direction"].to_numpy().astype(np.int32)

    y_train_gain = train_df["y_gain"].to_numpy().astype(np.float32)
    y_val_gain = val_df["y_gain"].to_numpy().astype(np.float32)
    y_test_gain = test_df["y_gain"].to_numpy().astype(np.float32)

    y_train_stop = train_df["y_stop"].to_numpy().astype(np.float32)
    y_val_stop = val_df["y_stop"].to_numpy().astype(np.float32)
    y_test_stop = test_df["y_stop"].to_numpy().astype(np.float32)

    y_train_spike = train_df["y_spike"].to_numpy().astype(np.int32)
    y_val_spike = val_df["y_spike"].to_numpy().astype(np.int32)
    y_test_spike = test_df["y_spike"].to_numpy().astype(np.int32)

    direction_model, direction_thr, direction_metrics = train_direction(
        params=params,
        X_train=X_train,
        y_train=y_train_dir,
        X_val=X_val,
        y_val=y_val_dir,
        X_test=X_test,
        y_test=y_test_dir,
    )
    gain_model, gain_metrics = train_regressor(
        params=params,
        X_train=X_train,
        y_train=y_train_gain,
        X_val=X_val,
        y_val=y_val_gain,
        X_test=X_test,
        y_test=y_test_gain,
    )
    stop_model, stop_metrics = train_regressor(
        params=params,
        X_train=X_train,
        y_train=y_train_stop,
        X_val=X_val,
        y_val=y_val_stop,
        X_test=X_test,
        y_test=y_test_stop,
    )
    spike_model, spike_thr, spike_metrics = train_spike(
        params=params,
        X_train=X_train,
        y_train=y_train_spike,
        X_val=X_val,
        y_val=y_val_spike,
        X_test=X_test,
        y_test=y_test_spike,
    )

    gain_pred = gain_model.predict(X_test).astype(np.float64)
    stop_pred = stop_model.predict(X_test).astype(np.float64)
    direction_prob = direction_model.predict_proba(X_test)[:, 1].astype(np.float64)
    spike_prob = spike_model.predict_proba(X_test)[:, 1].astype(np.float64)
    entry_report = _entry_simulation(
        {
            "gain_pred": gain_pred,
            "stop_pred": stop_pred,
            "direction_prob": direction_prob,
            "spike_prob": spike_prob,
            "direction_pred": (direction_prob >= float(direction_thr)).astype(np.int32),
            "spike_pred": (spike_prob >= float(spike_thr)).astype(np.int32),
            "spike_score": direction_prob * spike_prob,
        },
        _mode_profile(),
    )
    final_count = int((entry_report.get("counts") or {}).get("final", 0))
    final_mask = (
        (direction_prob >= float(_mode_profile()["direction_threshold"]))
        & (spike_prob >= float(_mode_profile()["spike_threshold"]))
        & ((direction_prob * spike_prob) >= float(_mode_profile()["min_spike_score"]))
        & (gain_pred >= float(_mode_profile()["min_expected_gain"]))
        & (np.abs(stop_pred) <= float(_mode_profile()["max_expected_stop"]))
        & (
            np.where(np.abs(stop_pred) > 1e-9, np.abs(gain_pred / stop_pred), 0.0)
            >= float(_mode_profile()["min_rr_ratio"])
        )
    )
    selected_actual_gain = y_test_gain[final_mask] if final_mask.size else np.array([], dtype=np.float32)
    selected_actual_spike = y_test_spike[final_mask] if final_mask.size else np.array([], dtype=np.int32)

    direction_gain_map = _booster_gain_map(direction_model, feature_cols)
    spike_gain_map = _booster_gain_map(spike_model, feature_cols)
    direction_total_gain = float(sum(direction_gain_map.values()) or 0.0)
    spike_total_gain = float(sum(spike_gain_map.values()) or 0.0)

    def _top_new(raw_map: Dict[str, float]) -> List[Dict[str, Any]]:
        rows = [
            {"feature": name, "gain": float(val)}
            for name, val in raw_map.items()
            if name.startswith("ce_tv_") or name.startswith("pe_tv_")
        ]
        rows.sort(key=lambda x: float(x["gain"]), reverse=True)
        return rows[:8]

    selected_summary = {
        "selected_count": final_count,
        "selected_rate_pct": float((final_count / len(test_df)) * 100.0) if len(test_df) > 0 else 0.0,
        "selected_actual_mean_return_pct": float(np.mean(selected_actual_gain)) if selected_actual_gain.size else 0.0,
        "selected_actual_median_return_pct": float(np.median(selected_actual_gain)) if selected_actual_gain.size else 0.0,
        "selected_actual_positive_rate": float(np.mean(selected_actual_gain > 0.0)) if selected_actual_gain.size else 0.0,
        "selected_actual_spike_rate": float(np.mean(selected_actual_spike == 1)) if selected_actual_spike.size else 0.0,
        "spike_label_min_return_pct": float(spike_min_return_pct),
    }

    return {
        "direction_threshold": float(direction_thr),
        "spike_threshold": float(spike_thr),
        "metrics": {
            "direction_balanced_accuracy": float(direction_metrics["test_balanced_accuracy"]),
            "direction_accuracy": float(direction_metrics["test_accuracy"]),
            "spike_balanced_accuracy": float(spike_metrics["test_balanced_accuracy"]),
            "spike_accuracy": float(spike_metrics["test_accuracy"]),
            "class_score": float(
                0.5
                * (
                    (0.7 * float(direction_metrics["test_balanced_accuracy"]) + 0.3 * float(direction_metrics["test_accuracy"]))
                    + (0.65 * float(spike_metrics["test_balanced_accuracy"]) + 0.35 * float(spike_metrics["test_accuracy"]))
                )
            ),
            "gain_rmse": float(gain_metrics["rmse"]),
            "gain_mae": float(gain_metrics["mae"]),
            "stop_rmse": float(stop_metrics["rmse"]),
            "stop_mae": float(stop_metrics["mae"]),
            "combined_rmse": float(gain_metrics["rmse"] + stop_metrics["rmse"]),
        },
        "entry_simulation": entry_report,
        "selected_actuals": selected_summary,
        "new_feature_gain": {
            "direction_gain_share_pct": float(
                (100.0 * sum(v["gain"] for v in _top_new(direction_gain_map)) / direction_total_gain)
            ) if direction_total_gain > 0 else 0.0,
            "spike_gain_share_pct": float(
                (100.0 * sum(v["gain"] for v in _top_new(spike_gain_map)) / spike_total_gain)
            ) if spike_total_gain > 0 else 0.0,
            "top_direction": _top_new(direction_gain_map),
            "top_spike": _top_new(spike_gain_map),
        },
    }


def _metric_delta(base: Dict[str, Any], aug: Dict[str, Any], path: Tuple[str, ...]) -> float:
    ref_base: Any = base
    ref_aug: Any = aug
    for key in path:
        ref_base = ref_base[key]
        ref_aug = ref_aug[key]
    return float(ref_aug) - float(ref_base)


def run_segment(seg_key: str) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src_type.startswith("INTRA") else DB_TABLE_NAME
    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    feature_path = seg_dir / "feature_columns.pkl"

    de = DataEngine()
    base_features = list(de.get_feature_columns())
    baseline_feature_cols = resolve_feature_columns(seg_key, src_type, base_features, feature_path)
    augmented_base_features = list(base_features) + list(TV_FEATURES)
    augmented_feature_cols = list(baseline_feature_cols) + [f"ce_{name}" for name in TV_FEATURES] + [f"pe_{name}" for name in TV_FEATURES]

    raw = load_raw_rows(table, symbols)
    raw = apply_intraday_quality_filter(raw, seg_key)
    feat = de.engineer_all_features(raw)
    feat_aug = augment_with_tv_obv_macd(feat)
    time_col = "ts" if ("ts" in feat.columns and bool(feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 0.6 if src_type.startswith("INTRA") else 1.2)),
    )
    pair_base = build_pair_frame(
        df_feat=feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    pair_aug = build_pair_frame(
        df_feat=feat_aug,
        base_features=augmented_base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    pair_base = ensure_feature_cols(pair_base, baseline_feature_cols)
    pair_aug = ensure_feature_cols(pair_aug, augmented_feature_cols)
    train_base, val_base, test_base = split_time_ordered(pair_base, time_col)
    train_aug, val_aug, test_aug = split_time_ordered(pair_aug, time_col)

    params = dict((seg_meta.get("best", {}) or {}).get("params", {}) or {})
    if not params:
        params = {
            "n_estimators": 1200,
            "learning_rate": 0.02,
            "max_depth": 3,
            "min_child_weight": 10,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "gamma": 0.2,
            "early_stopping_rounds": 80,
        }

    t0 = time.time()
    baseline = _train_variant(train_base, val_base, test_base, baseline_feature_cols, params, spike_min_return_pct)
    t1 = time.time()
    augmented = _train_variant(train_aug, val_aug, test_aug, augmented_feature_cols, params, spike_min_return_pct)
    t2 = time.time()

    verdict = "flat"
    class_delta = _metric_delta(baseline, augmented, ("metrics", "class_score"))
    rmse_delta = _metric_delta(baseline, augmented, ("metrics", "combined_rmse"))
    if class_delta > 0.01 and rmse_delta <= 0.0:
        verdict = "improved"
    elif class_delta < -0.01 or rmse_delta > 0.05:
        verdict = "worse"

    return {
        "segment": seg_key,
        "source": src_type,
        "rows": {
            "raw": int(len(raw)),
            "features": int(len(feat)),
            "pair_base": int(len(pair_base)),
            "pair_aug": int(len(pair_aug)),
            "train": int(len(train_base)),
            "val": int(len(val_base)),
            "test": int(len(test_base)),
        },
        "baseline_feature_count": int(len(baseline_feature_cols)),
        "augmented_feature_count": int(len(augmented_feature_cols)),
        "added_feature_count": int(len(augmented_feature_cols) - len(baseline_feature_cols)),
        "added_features": [f"ce_{name}" for name in TV_FEATURES] + [f"pe_{name}" for name in TV_FEATURES],
        "baseline": baseline,
        "augmented": augmented,
        "delta": {
            "class_score": class_delta,
            "direction_balanced_accuracy": _metric_delta(baseline, augmented, ("metrics", "direction_balanced_accuracy")),
            "spike_balanced_accuracy": _metric_delta(baseline, augmented, ("metrics", "spike_balanced_accuracy")),
            "gain_rmse": _metric_delta(baseline, augmented, ("metrics", "gain_rmse")),
            "stop_rmse": _metric_delta(baseline, augmented, ("metrics", "stop_rmse")),
            "combined_rmse": rmse_delta,
            "selected_actual_mean_return_pct": _metric_delta(baseline, augmented, ("selected_actuals", "selected_actual_mean_return_pct")),
            "selected_actual_spike_rate": _metric_delta(baseline, augmented, ("selected_actuals", "selected_actual_spike_rate")),
        },
        "verdict": verdict,
        "runtime_sec": {
            "baseline_train": round(t1 - t0, 2),
            "augmented_train": round(t2 - t1, 2),
            "total": round(t2 - t0, 2),
        },
    }


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = now_ts()
    segments = _resolve_segments()
    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "segments_requested": segments,
        "indicator_defaults": {
            "window_len": TV_WINDOW,
            "volume_sma_len": TV_VOL_SMOOTH,
            "obv_length_ema": 1,
            "ma_type": "DEMA",
            "ma_len": TV_DEMA_LEN,
            "slow_ema_len": TV_SLOW_EMA,
            "slope_len": TV_SLOPE_LEN,
        },
        "new_base_features": list(TV_FEATURES),
        "segments": {},
    }
    for seg_key in segments:
        print(f"[tv-obv-macd] running {seg_key}")
        report["segments"][seg_key] = run_segment(seg_key)

    out_json = LOGS_DIR / f"tv_obv_macd_feature_research_{run_id}.json"
    out_md = LOGS_DIR / f"tv_obv_macd_feature_research_{run_id}.md"
    latest_json = LOGS_DIR / "tv_obv_macd_feature_research_latest.json"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines = [
        "# TradingView OBV MACD Feature Research",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Segments: {', '.join(segments)}",
        f"- Added base features: {', '.join(TV_FEATURES)}",
        "",
    ]
    for seg_key in segments:
        seg = report["segments"][seg_key]
        delta = seg["delta"]
        md_lines.extend(
            [
                f"## {seg_key}",
                f"- Verdict: {seg['verdict']}",
                f"- Class score delta: {delta['class_score']:.4f}",
                f"- Direction balanced accuracy delta: {delta['direction_balanced_accuracy']:.4f}",
                f"- Spike balanced accuracy delta: {delta['spike_balanced_accuracy']:.4f}",
                f"- Combined RMSE delta: {delta['combined_rmse']:.4f}",
                f"- Selected actual mean return delta: {delta['selected_actual_mean_return_pct']:.4f}",
                f"- Selected actual spike-rate delta: {delta['selected_actual_spike_rate']:.4f}",
                "",
            ]
        )
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(str(out_json))


if __name__ == "__main__":
    main()
