#!/usr/bin/env python3
"""
Research-only EMA geometry ablation for ultra-hybrid intraday segments.

Goal:
- Test whether richer EMA distance / angle / geometry features improve the current
  ultra-hybrid directional stack without touching live runtime.

What it does:
- Builds a clean research dataset from current intraday rows.
- Keeps the current production feature family as the control.
- Adds EMA geometry families as optional extras:
  - distance_only
  - angle_only
  - geometry_full
- Retrains a same-recipe baseline on old features, then compares the new families
  against both:
  - deployed current ultra models
  - retrained old-feature control

Evaluation only: no deployment / overwrite.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import polars as pl
import xgboost as xgb

import sandbox_intraday_index_15m_option_buyer_tuner as buyer_tuner
import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from data_engine import DataEngine
from settings import DB_TABLE_NAME
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_raw_rows,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")

EMA_DISTANCE_BASES = [
    "ema_geom_dist_close_ema9_pct",
    "ema_geom_dist_close_ema21_pct",
    "ema_geom_close_vs_mid_pct",
    "ema_geom_ema9_vs_ema21_pct",
    "ema_geom_spread_abs_pct",
    "ema_geom_spread_compression_5",
]

EMA_ANGLE_BASES = [
    "ema_geom_ema9_slope_1_pct",
    "ema_geom_ema21_slope_1_pct",
    "ema_geom_ema9_slope_3_pct",
    "ema_geom_ema21_slope_3_pct",
    "ema_geom_ema9_angle_deg",
    "ema_geom_ema21_angle_deg",
    "ema_geom_angle_spread_deg",
    "ema_geom_slope_delta_3_pct",
    "ema_geom_slope_accel_3_pct",
]

EMA_SHAPE_BASES = [
    "ema_geom_fan_bull",
    "ema_geom_fan_bear",
    "ema_geom_close_above_ema9",
    "ema_geom_close_below_ema21",
]

VARIANTS: Dict[str, List[str]] = {
    "distance_only": list(EMA_DISTANCE_BASES),
    "angle_only": list(EMA_ANGLE_BASES),
    "geometry_full": list(EMA_DISTANCE_BASES + EMA_ANGLE_BASES + EMA_SHAPE_BASES),
}

FIXED_PRUNE_THRESHOLD = 0.015
FIXED_WEIGHTED = True


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if np.isnan(fv):
        return None
    return round(float(fv), d)


def _ema_np(close: np.ndarray, span: int) -> np.ndarray:
    x = np.asarray(close, dtype=np.float64)
    n = int(x.shape[0])
    out = np.zeros(n, dtype=np.float64)
    if n <= 0:
        return out
    alpha = 2.0 / (float(span) + 1.0)
    out[0] = float(x[0])
    for i in range(1, n):
        out[i] = (alpha * float(x[i])) + ((1.0 - alpha) * float(out[i - 1]))
    return out


def _safe_pct(curr: np.ndarray, prev: np.ndarray) -> np.ndarray:
    prev_safe = np.where(np.abs(prev) > 1e-9, prev, np.nan)
    out = ((curr / prev_safe) - 1.0) * 100.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _shift(arr: np.ndarray, periods: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if periods <= 0:
        return np.asarray(arr, dtype=np.float64)
    if arr.shape[0] > periods:
        out[periods:] = arr[:-periods]
    return out


def _pair_cols_from_bases(bases: Sequence[str]) -> List[str]:
    out: List[str] = []
    for side in ("ce", "pe"):
        for base in bases:
            col = f"{side}_{str(base).strip()}"
            if col not in out:
                out.append(col)
    return out


def _delta_summary(new_m: Dict[str, Any], old_m: Dict[str, Any]) -> Dict[str, Any]:
    d = tuner._delta_metrics(new_m, old_m)
    return {
        "class_score": _round(d.get("class_score")),
        "direction_balanced_accuracy": _round(d.get("direction_balanced_accuracy")),
        "direction_recall": _round(d.get("direction_recall")),
        "spike_recall": _round(d.get("spike_recall")),
        "signal_rate": _round(d.get("signal_rate")),
        "big_move_capture_spike_recall": _round(d.get("big_move_capture_spike_recall")),
        "combined_rmse_improvement_pct": _round(
            tuner._rmse_improve_pct(new_m.get("combined_rmse", 0.0), old_m.get("combined_rmse", 0.0))
        ),
    }


def _top_new_features(feature_cols: Sequence[str], model_bundle: Dict[str, Any], limit: int = 12) -> List[Dict[str, Any]]:
    cols = [str(c) for c in list(feature_cols or []) if str(c).strip()]
    ema_cols = [c for c in cols if "ema_geom_" in c]
    if not ema_cols:
        return []

    agg: Dict[str, float] = {c: 0.0 for c in ema_cols}
    for head_name in ("direction", "spike", "gain", "stop"):
        model = (model_bundle.get("models") or {}).get(head_name)
        if model is None:
            continue
        booster_model = getattr(model, "base_model", model)
        if not hasattr(booster_model, "get_booster"):
            continue
        raw = tuner._normalize_importance(booster_model.get_booster().get_score(importance_type="gain"), cols)
        for col in ema_cols:
            agg[col] += float(raw.get(col, 0.0))

    rows = [{"feature": k, "agg_gain": _round(v, 6)} for k, v in sorted(agg.items(), key=lambda x: x[1], reverse=True)[:limit]]
    return rows


def _augment_ema_geometry_features(df_raw: pl.DataFrame, intraday_mode: bool) -> pl.DataFrame:
    req = {"symbol", "option_type", "close"}
    if not req.issubset(set(df_raw.columns)):
        return df_raw

    out = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("option_type").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("option_type"),
            pl.col("close").cast(pl.Float64, strict=False).alias("close"),
        ]
    )
    if "strike" in out.columns:
        out = out.with_columns(pl.col("strike").cast(pl.Float64, strict=False).alias("strike"))
    if "expiry_date" in out.columns:
        out = out.with_columns(pl.col("expiry_date").cast(pl.Date, strict=False).alias("expiry_date"))
    if "date" in out.columns:
        out = out.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date"))
    if "ts" in out.columns:
        out = out.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).alias("ts"))

    join_cols = ["symbol", "option_type"]
    part_cols = ["symbol", "option_type"]
    if "strike" in out.columns:
        join_cols.append("strike")
        part_cols.append("strike")
    if "expiry_date" in out.columns:
        join_cols.append("expiry_date")
        part_cols.append("expiry_date")
    if "date" in out.columns:
        join_cols.append("date")
        if intraday_mode:
            part_cols.append("date")
    order_cols = list(part_cols)
    if intraday_mode and "ts" in out.columns:
        join_cols.append("ts")
        order_cols.append("ts")
    elif "date" in out.columns:
        order_cols.append("date")

    out = out.sort(order_cols)
    pieces: List[pl.DataFrame] = []
    for sub in out.partition_by(part_cols, maintain_order=True, as_dict=False):
        close = np.asarray(sub.get_column("close"), dtype=np.float64)
        n = int(close.shape[0])
        if n <= 0:
            continue

        ema9 = _ema_np(close, span=9)
        ema21 = _ema_np(close, span=21)
        ema_mid = (ema9 + ema21) / 2.0
        spread_abs = np.abs(ema9 - ema21)

        dist_close_ema9 = _safe_pct(close, ema9)
        dist_close_ema21 = _safe_pct(close, ema21)
        close_vs_mid = _safe_pct(close, ema_mid)
        ema9_vs_ema21 = _safe_pct(ema9, ema21)

        close_safe = np.where(np.abs(close) > 1e-9, close, np.nan)
        spread_abs_pct = np.nan_to_num((spread_abs / close_safe) * 100.0, nan=0.0, posinf=0.0, neginf=0.0)

        spread_ma5 = np.zeros(n, dtype=np.float64)
        for i in range(n):
            spread_ma5[i] = float(np.mean(spread_abs_pct[max(0, i - 4) : i + 1]))
        spread_compression = np.nan_to_num(
            spread_abs_pct / np.where(np.abs(spread_ma5) > 1e-9, spread_ma5, np.nan),
            nan=1.0,
            posinf=1.0,
            neginf=1.0,
        )

        ema9_shift1 = _shift(ema9, 1)
        ema21_shift1 = _shift(ema21, 1)
        ema9_shift3 = _shift(ema9, 3)
        ema21_shift3 = _shift(ema21, 3)

        ema9_slope_1 = _safe_pct(ema9, ema9_shift1)
        ema21_slope_1 = _safe_pct(ema21, ema21_shift1)
        ema9_slope_3 = _safe_pct(ema9, ema9_shift3)
        ema21_slope_3 = _safe_pct(ema21, ema21_shift3)

        # Angle uses normalized slope ratio, not raw chart pixel angle.
        ema9_angle = np.degrees(np.arctan(np.nan_to_num(((ema9 / np.where(np.abs(ema9_shift3) > 1e-9, ema9_shift3, np.nan)) - 1.0) / 3.0, nan=0.0)))
        ema21_angle = np.degrees(np.arctan(np.nan_to_num(((ema21 / np.where(np.abs(ema21_shift3) > 1e-9, ema21_shift3, np.nan)) - 1.0) / 3.0, nan=0.0)))
        angle_spread = ema9_angle - ema21_angle
        slope_delta_3 = ema9_slope_3 - ema21_slope_3
        slope_accel_3 = ema9_slope_1 - ema21_slope_1

        fan_bull = ((ema9 > ema21) & (ema9_slope_3 > 0.0) & (ema21_slope_3 > 0.0)).astype(np.float64)
        fan_bear = ((ema9 < ema21) & (ema9_slope_3 < 0.0) & (ema21_slope_3 < 0.0)).astype(np.float64)
        close_above_ema9 = (close > ema9).astype(np.float64)
        close_below_ema21 = (close < ema21).astype(np.float64)

        part_df = sub.select(join_cols).with_columns(
            [
                pl.Series("ema_geom_dist_close_ema9_pct", np.clip(dist_close_ema9, -40.0, 40.0)),
                pl.Series("ema_geom_dist_close_ema21_pct", np.clip(dist_close_ema21, -40.0, 40.0)),
                pl.Series("ema_geom_close_vs_mid_pct", np.clip(close_vs_mid, -40.0, 40.0)),
                pl.Series("ema_geom_ema9_vs_ema21_pct", np.clip(ema9_vs_ema21, -25.0, 25.0)),
                pl.Series("ema_geom_spread_abs_pct", np.clip(spread_abs_pct, 0.0, 25.0)),
                pl.Series("ema_geom_spread_compression_5", np.clip(spread_compression, 0.0, 5.0)),
                pl.Series("ema_geom_ema9_slope_1_pct", np.clip(ema9_slope_1, -20.0, 20.0)),
                pl.Series("ema_geom_ema21_slope_1_pct", np.clip(ema21_slope_1, -20.0, 20.0)),
                pl.Series("ema_geom_ema9_slope_3_pct", np.clip(ema9_slope_3, -30.0, 30.0)),
                pl.Series("ema_geom_ema21_slope_3_pct", np.clip(ema21_slope_3, -30.0, 30.0)),
                pl.Series("ema_geom_ema9_angle_deg", np.clip(ema9_angle, -25.0, 25.0)),
                pl.Series("ema_geom_ema21_angle_deg", np.clip(ema21_angle, -25.0, 25.0)),
                pl.Series("ema_geom_angle_spread_deg", np.clip(angle_spread, -25.0, 25.0)),
                pl.Series("ema_geom_slope_delta_3_pct", np.clip(slope_delta_3, -30.0, 30.0)),
                pl.Series("ema_geom_slope_accel_3_pct", np.clip(slope_accel_3, -25.0, 25.0)),
                pl.Series("ema_geom_fan_bull", fan_bull),
                pl.Series("ema_geom_fan_bear", fan_bear),
                pl.Series("ema_geom_close_above_ema9", close_above_ema9),
                pl.Series("ema_geom_close_below_ema21", close_below_ema21),
            ]
        )
        pieces.append(part_df)

    if not pieces:
        return out.with_columns([pl.lit(0.0).alias(c) for c in list(dict.fromkeys(EMA_DISTANCE_BASES + EMA_ANGLE_BASES + EMA_SHAPE_BASES))])

    geom = pl.concat(pieces, how="vertical_relaxed")
    out = out.join(geom, on=join_cols, how="left")
    return out.with_columns(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0) for c in list(dict.fromkeys(EMA_DISTANCE_BASES + EMA_ANGLE_BASES + EMA_SHAPE_BASES))]
    )


def _segment_dataset(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    seg_dir = ROOT / "models" / "ultra_hybrid" / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src.startswith("INTRA") else DB_TABLE_NAME
    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    if not symbols:
        raise RuntimeError(f"{seg_key}: no symbols in meta")

    old_feature_cols = tuner._load_feature_cols(seg_dir)
    df_raw = load_raw_rows(table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: raw frame empty")

    intraday = bool(src.startswith("INTRA"))
    df_raw = _augment_ema_geometry_features(df_raw, intraday_mode=intraday)

    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: engineered frame empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    base_features = list(dict.fromkeys(list(de.get_feature_columns()) + EMA_DISTANCE_BASES + EMA_ANGLE_BASES + EMA_SHAPE_BASES))
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
        src,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.2)),
    )
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)

    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    if df_pair.is_empty():
        raise RuntimeError(f"{seg_key}: pair frame empty")

    df_pair = ensure_feature_cols(df_pair, old_feature_cols + _pair_cols_from_bases(EMA_DISTANCE_BASES + EMA_ANGLE_BASES + EMA_SHAPE_BASES))
    if time_col == "ts":
        df_pair = df_pair.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).dt.date().alias("_session_date"))
    else:
        df_pair = df_pair.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("_session_date"))
    df_pair = df_pair.sort(time_col)

    unique_dates = sorted(set(df_pair["_session_date"].to_list()))
    if len(unique_dates) < max(holdout_days + 2, 8):
        raise RuntimeError(f"{seg_key}: insufficient unique dates for split. found={len(unique_dates)}")

    holdout_dates = unique_dates[-holdout_days:]
    holdout_start = holdout_dates[0]
    train_pool = df_pair.filter(pl.col("_session_date") < pl.lit(holdout_start)).sort(time_col)
    test_df = df_pair.filter(pl.col("_session_date").is_in(holdout_dates)).sort(time_col)
    if train_pool.is_empty() or test_df.is_empty():
        raise RuntimeError(f"{seg_key}: train/test split invalid")

    n = len(train_pool)
    i = int(n * 0.80)
    train_df = train_pool.slice(0, max(1, i))
    val_df = train_pool.slice(max(1, i), max(1, n - max(1, i)))
    if train_df.is_empty() or val_df.is_empty():
        raise RuntimeError(f"{seg_key}: train/val split invalid")

    old_meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    baseline_direction_thr = float(
        (old_meta.get("segment_thresholds", {}) or {}).get(
            "direction", (old_meta.get("best", {}) or {}).get("threshold", 0.5)
        )
    )
    baseline_spike_thr = float(
        (old_meta.get("segment_thresholds", {}) or {}).get(
            "spike", (old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)
        )
    )

    return {
        "seg_dir": seg_dir,
        "seg_meta": seg_meta,
        "source": src,
        "time_col": time_col,
        "symbols": symbols,
        "old_feature_cols": old_feature_cols,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "holdout_dates": [str(x) for x in holdout_dates],
        "baseline_thresholds": {"direction": baseline_direction_thr, "spike": baseline_spike_thr},
        "rows": {
            "raw": int(len(df_raw)),
            "pair_total": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }


def _train_bundle(
    ds: Dict[str, Any],
    feature_cols: List[str],
    params: Dict[str, Any],
    *,
    weighted: bool,
    prune_threshold: float,
) -> Dict[str, Any]:
    pruned_cols, prune_info = tuner._probe_prune_features(
        params=params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        threshold=float(prune_threshold),
    )

    w_dir = tuner._make_sample_weight(ds["train_df"], "y_direction") if weighted else None
    w_spk = tuner._make_sample_weight(ds["train_df"], "y_spike") if weighted else None
    w_gain = tuner._make_sample_weight(ds["train_df"], "y_gain") if weighted else None
    w_stop = tuner._make_sample_weight(ds["train_df"], "y_stop") if weighted else None

    dir_model, dir_thr, dir_train = tuner._train_binary_head(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=w_dir,
    )
    spk_model, spk_thr, spk_train = tuner._train_binary_head(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=w_spk,
    )
    gain_model, gain_train = buyer_tuner._train_reg_head_robust(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=w_gain,
    )
    stop_model, stop_train = buyer_tuner._train_reg_head_robust(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=w_stop,
    )

    gain_model_eval, gain_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=gain_model,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_gain",
    )
    stop_model_eval, stop_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=stop_model,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_stop",
    )

    metrics = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=pruned_cols,
        direction_model=dir_model,
        direction_thr=float(dir_thr),
        spike_model=spk_model,
        spike_thr=float(spk_thr),
        gain_model=gain_model_eval,
        stop_model=stop_model_eval,
    )
    overfit = tuner._overfit_risk(dir_train, spk_train, gain_train, stop_train)
    return {
        "feature_cols": pruned_cols,
        "prune_info": {"enabled": True, "threshold": float(prune_threshold), **prune_info},
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "metrics": metrics,
        "overfit": overfit,
        "regression_mode": {
            "gain_affine_calibration": gain_cal,
            "stop_affine_calibration": stop_cal,
        },
        "models": {
            "direction": dir_model,
            "spike": spk_model,
            "gain": gain_model_eval,
            "stop": stop_model_eval,
        },
    }


def _load_deployed_baseline(ds: Dict[str, Any]) -> Dict[str, Any]:
    seg_dir = Path(ds["seg_dir"])
    d = xgb.XGBClassifier()
    d.load_model(str(seg_dir / "direction_model.json"))
    s = xgb.XGBClassifier()
    s.load_model(str(seg_dir / "spike_model.json"))
    g = xgb.XGBRegressor()
    g.load_model(str(seg_dir / "gain_model.json"))
    st = xgb.XGBRegressor()
    st.load_model(str(seg_dir / "stop_model.json"))
    metrics = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        direction_model=d,
        direction_thr=float((ds.get("baseline_thresholds") or {}).get("direction", 0.5)),
        spike_model=s,
        spike_thr=float((ds.get("baseline_thresholds") or {}).get("spike", 0.5)),
        gain_model=g,
        stop_model=st,
    )
    return {
        "feature_cols": list(ds["old_feature_cols"]),
        "thresholds": dict(ds.get("baseline_thresholds") or {}),
        "metrics": metrics,
        "models": {"direction": d, "spike": s, "gain": g, "stop": st},
    }


def _run_holdout(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    ds = _segment_dataset(seg_key=seg_key, holdout_days=holdout_days)
    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError(f"{seg_key}: missing base params")
    base_params.pop("early_stopping_rounds", None)
    base_params.setdefault("n_jobs", 6)
    base_params.setdefault("random_state", 42)
    base_params.setdefault("tree_method", "hist")

    deployed = _load_deployed_baseline(ds)
    old_recipe = _train_bundle(
        ds=ds,
        feature_cols=list(ds["old_feature_cols"]),
        params=base_params,
        weighted=FIXED_WEIGHTED,
        prune_threshold=FIXED_PRUNE_THRESHOLD,
    )

    variants: Dict[str, Any] = {}
    best_variant = ""
    best_objective = -1e12
    for variant_name, bases in VARIANTS.items():
        feature_cols = list(dict.fromkeys(list(ds["old_feature_cols"]) + _pair_cols_from_bases(bases)))
        bundle = _train_bundle(
            ds=ds,
            feature_cols=feature_cols,
            params=base_params,
            weighted=FIXED_WEIGHTED,
            prune_threshold=FIXED_PRUNE_THRESHOLD,
        )
        objective = buyer_tuner._option_buyer_objective(
            metrics=bundle["metrics"],
            overfit=bundle["overfit"],
            baseline_metrics=old_recipe["metrics"],
        )
        payload = {
            "feature_family": variant_name,
            "feature_count_input": int(len(feature_cols)),
            "feature_count_after_prune": int(len(bundle["feature_cols"])),
            "thresholds": {k: _round(v) for k, v in (bundle.get("thresholds") or {}).items()},
            "metrics": buyer_tuner._compact_metrics(bundle["metrics"]),
            "delta_vs_retrained_old": _delta_summary(bundle["metrics"], old_recipe["metrics"]),
            "delta_vs_deployed": _delta_summary(bundle["metrics"], deployed["metrics"]),
            "option_buyer_objective_vs_retrained_old": _round(objective, 6),
            "overfitting_risk": dict(bundle["overfit"]),
            "top_new_features": _top_new_features(bundle["feature_cols"], bundle),
        }
        variants[variant_name] = payload
        if float(objective) > best_objective:
            best_objective = float(objective)
            best_variant = variant_name

    return {
        "segment": seg_key,
        "holdout_days": int(holdout_days),
        "holdout_dates": list(ds["holdout_dates"]),
        "rows": dict(ds["rows"]),
        "fixed_recipe": {
            "params": copy.deepcopy(base_params),
            "weighted": bool(FIXED_WEIGHTED),
            "prune_threshold": float(FIXED_PRUNE_THRESHOLD),
        },
        "deployed_baseline": {
            "metrics": buyer_tuner._compact_metrics(deployed["metrics"]),
        },
        "retrained_old_same_recipe": {
            "feature_count_after_prune": int(len(old_recipe["feature_cols"])),
            "thresholds": {k: _round(v) for k, v in (old_recipe.get("thresholds") or {}).items()},
            "metrics": buyer_tuner._compact_metrics(old_recipe["metrics"]),
            "overfitting_risk": dict(old_recipe["overfit"]),
        },
        "variants": variants,
        "best_variant_vs_retrained_old": best_variant,
        "best_objective_vs_retrained_old": _round(best_objective, 6),
    }


def run_research(segments: Sequence[str], holdouts: Sequence[int]) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "evaluation_only_no_deploy",
        "goal": "test_ema_angle_geometry_distance_features_for_directional_ultra_segments",
        "segments": {},
        "aggregate_summary": {},
        "research_note": (
            "Angle features are normalized from EMA slopes, not raw chart pixel angles. "
            "This keeps the family comparable across sessions and avoids screen-scale artifacts."
        ),
    }

    for seg_key in segments:
        seg_runs: List[Dict[str, Any]] = []
        for holdout in holdouts:
            seg_runs.append(_run_holdout(seg_key=seg_key, holdout_days=int(holdout)))
        report["segments"][seg_key] = seg_runs

        agg: Dict[str, Any] = {}
        for variant_name in VARIANTS:
            obj = [float((r["variants"][variant_name]).get("option_buyer_objective_vs_retrained_old", 0.0) or 0.0) for r in seg_runs]
            class_delta = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("class_score", 0.0) or 0.0) for r in seg_runs]
            dir_delta = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("direction_balanced_accuracy", 0.0) or 0.0) for r in seg_runs]
            capture_delta = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("big_move_capture_spike_recall", 0.0) or 0.0) for r in seg_runs]
            rmse_imp = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("combined_rmse_improvement_pct", 0.0) or 0.0) for r in seg_runs]
            wins = sum(1 for x in obj if x > 0.0)
            agg[variant_name] = {
                "wins_positive_objective": int(wins),
                "mean_objective_vs_retrained_old": _round(np.mean(np.asarray(obj, dtype=np.float64))),
                "mean_class_delta_vs_retrained_old": _round(np.mean(np.asarray(class_delta, dtype=np.float64))),
                "mean_direction_bal_delta_vs_retrained_old": _round(np.mean(np.asarray(dir_delta, dtype=np.float64))),
                "mean_big_move_capture_delta_vs_retrained_old": _round(np.mean(np.asarray(capture_delta, dtype=np.float64))),
                "mean_combined_rmse_improvement_pct_vs_retrained_old": _round(np.mean(np.asarray(rmse_imp, dtype=np.float64))),
            }
        report["aggregate_summary"][seg_key] = agg
    return report


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# EMA Geometry Feature Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Scope: `INTRADAY_INDEX_15M`, `INTRADAY_STOCKS_15M`")
    lines.append("- Control: retrained old-feature baseline with the same fixed recipe")
    lines.append("- Variants: `distance_only`, `angle_only`, `geometry_full`")
    lines.append("")
    lines.append("## Aggregate Summary")
    lines.append("")
    for seg_key, agg in (report.get("aggregate_summary") or {}).items():
        lines.append(f"### {seg_key}")
        for variant_name, block in agg.items():
            lines.append(
                "- `{}`: wins `{}` | mean_obj `{}` | class `{:+}` | dir_bal `{:+}` | big_move `{:+}` | combined_rmse `{:+}%`".format(
                    variant_name,
                    block.get("wins_positive_objective"),
                    block.get("mean_objective_vs_retrained_old"),
                    float(block.get("mean_class_delta_vs_retrained_old") or 0.0),
                    float(block.get("mean_direction_bal_delta_vs_retrained_old") or 0.0),
                    float(block.get("mean_big_move_capture_delta_vs_retrained_old") or 0.0),
                    float(block.get("mean_combined_rmse_improvement_pct_vs_retrained_old") or 0.0),
                )
            )
        lines.append("")
    lines.append("## Holdout Detail")
    lines.append("")
    for seg_key, runs in (report.get("segments") or {}).items():
        lines.append(f"### {seg_key}")
        for run in runs:
            lines.append(
                "- holdout `{}` dates `{}` -> best `{}` obj `{}`".format(
                    run.get("holdout_days"),
                    " .. ".join(run.get("holdout_dates") or []),
                    run.get("best_variant_vs_retrained_old"),
                    run.get("best_objective_vs_retrained_old"),
                )
            )
            for variant_name, payload in (run.get("variants") or {}).items():
                top_feat = ", ".join([str(x.get("feature")) for x in list(payload.get("top_new_features") or [])[:4]])
                lines.append(
                    "  - `{}` class `{:+}` dir `{:+}` big_move `{:+}` rmse `{:+}%` overfit `{}` top_new=`{}`".format(
                        variant_name,
                        float((payload.get("delta_vs_retrained_old") or {}).get("class_score") or 0.0),
                        float((payload.get("delta_vs_retrained_old") or {}).get("direction_balanced_accuracy") or 0.0),
                        float((payload.get("delta_vs_retrained_old") or {}).get("big_move_capture_spike_recall") or 0.0),
                        float((payload.get("delta_vs_retrained_old") or {}).get("combined_rmse_improvement_pct") or 0.0),
                        ((payload.get("overfitting_risk") or {}).get("level") or ""),
                        top_feat,
                    )
                )
        lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append("- Use this as a research verdict only; it does not directly prove same-contract `1.5x/2.0x` buyer uplift.")
    lines.append("- If a family wins only on short holdouts, treat it as a possible regime overlay, not a broad live replacement.")
    lines.append("- Raw chart angle is not used; normalized EMA slope geometry is used instead.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", nargs="*", default=list(SEGMENTS))
    parser.add_argument("--holdouts", nargs="*", type=int, default=[2, 5, 10, 20])
    args = parser.parse_args()

    segments = [str(x).upper().strip() for x in (args.segments or []) if str(x).strip()]
    holdouts = [int(x) for x in (args.holdouts or []) if int(x) > 0]
    report = run_research(segments=segments, holdouts=holdouts)

    stamp = now_ts()
    json_path = LOGS_DIR / f"sandbox_ema_geometry_feature_research_{stamp}.json"
    md_path = LOGS_DIR / f"sandbox_ema_geometry_feature_research_{stamp}.md"
    latest_json = LOGS_DIR / "sandbox_ema_geometry_feature_research_latest.json"
    latest_md = LOGS_DIR / "sandbox_ema_geometry_feature_research_latest.md"

    payload = json.loads(json.dumps(report, default=json_safe))
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = _markdown(payload)
    md_path.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path)}, indent=2))


if __name__ == "__main__":
    main()
