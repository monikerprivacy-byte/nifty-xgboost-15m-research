#!/usr/bin/env python3
"""
Sandbox tuner for DIRECTION and SPIKE XGBoost model params.

Workflow:
1) Load dataset using the same trainer pipeline.
2) Build fixed chronological train/val/test splits.
3) Run quick search on sampled split.
4) Re-run top candidates on full split.
5) Save ranked results to logs/.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import xgboost as xgb
from loguru import logger

from sequence_builder import build_flat_sequences
from settings import (
    HYBRID_INTRADAY_EOD_CONFIG,
    INDEX_SYMBOLS,
    RETRAIN_PROFILES,
    TRAINING_PARTITION_COLS,
    XGB_TRAINING_CONFIG,
)
from trainer import XGBTrainer, make_json_safe


GAP_OPEN_FEATURE_COLUMNS = [
    "gap_open_prev_close_pct",
    "gap_open_prev_close_abs_pct",
    "gap_open_prev_close_dir",
]
VIX_FEATURE_COLUMNS = [
    "vix_day_close",
    "vix_day_ret_1",
    "vix_day_ret_3",
    "vix_day_range_pct",
    "vix_day_gap_pct",
]
AVAILABLE_LIVE_FEATURE_COLUMNS = [
    "pcr_oi",
    "chain_oi_share",
    "oi_zero_flag",
    "vol_zero_flag",
]
CALCULUS_FEATURE_COLUMNS = [
    "underlying_velocity_3",
    "underlying_acceleration_3",
    "reversal_impulse_5",
    "sign_flip_count_5",
]
INDEX_SYMBOL_SET = {str(s).strip().upper() for s in INDEX_SYMBOLS}


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _profile_min_date(profile: str) -> Optional[str]:
    cfg = RETRAIN_PROFILES.get(str(profile), {}) or {}
    rolling_days = cfg.get("rolling_days")
    if rolling_days is None:
        return None
    return (datetime.now() - timedelta(days=int(rolling_days))).strftime("%Y-%m-%d")


def _even_indices(n: int, max_n: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    return np.linspace(0, n - 1, num=max_n, dtype=np.int64)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    tpr = float(np.mean(y_pred[pos_mask] == 1)) if np.any(pos_mask) else 0.0
    tnr = float(np.mean(y_pred[neg_mask] == 0)) if np.any(neg_mask) else 0.0
    return (tpr + tnr) / 2.0


def _f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    return (2.0 * precision * recall) / (precision + recall + 1e-9)


def _clear_diag_prefix(diag: Dict[str, Any], prefix: str) -> None:
    keys = [k for k in diag.keys() if k.startswith(prefix)]
    for k in keys:
        diag.pop(k, None)


def _load_vix_feature_frames(csv_15m: str) -> Dict[str, pl.DataFrame]:
    vix = pl.read_csv(csv_15m)
    vix = vix.rename({c: str(c).strip().lower() for c in vix.columns})
    required = {"time", "open", "high", "low", "close"}
    if not required.issubset(set(vix.columns)):
        raise ValueError(f"VIX CSV missing required columns: expected={sorted(required)} got={vix.columns}")

    vix = (
        vix.with_columns(
            [
                (pl.from_epoch(pl.col("time").cast(pl.Int64), time_unit="s") + pl.duration(hours=5, minutes=30)).alias("ts"),
                pl.col("open").cast(pl.Float64, strict=False),
                pl.col("high").cast(pl.Float64, strict=False),
                pl.col("low").cast(pl.Float64, strict=False),
                pl.col("close").cast(pl.Float64, strict=False),
            ]
        )
        .sort("ts")
        .with_columns(pl.col("ts").cast(pl.Date).alias("date"))
        .with_columns(
            [
                pl.col("close").alias("vix_close_15m"),
                ((pl.col("close") / pl.col("close").shift(1) - 1.0) * 100.0).alias("vix_ret_1_15m"),
                ((pl.col("close") / pl.col("close").shift(3) - 1.0) * 100.0).alias("vix_ret_3_15m"),
                (((pl.col("high") - pl.col("low")) / pl.col("close")) * 100.0).alias("vix_range_pct_15m"),
            ]
        )
    )
    roll_mean = pl.col("close").rolling_mean(window_size=20)
    roll_std = pl.col("close").rolling_std(window_size=20)
    vix = vix.with_columns(
        (
            (pl.col("close") - roll_mean)
            / pl.when(roll_std.abs() > 1e-9).then(roll_std).otherwise(None)
        ).alias("vix_level_z20_15m")
    )
    intraday = vix.select(
        [
            "ts",
            "vix_close_15m",
            "vix_ret_1_15m",
            "vix_ret_3_15m",
            "vix_range_pct_15m",
            "vix_level_z20_15m",
        ]
    )

    daily = (
        vix.group_by("date")
        .agg(
            [
                pl.col("open").first().alias("vix_day_open"),
                pl.col("high").max().alias("vix_day_high"),
                pl.col("low").min().alias("vix_day_low"),
                pl.col("close").last().alias("vix_day_close"),
            ]
        )
        .sort("date")
        .with_columns(
            [
                ((pl.col("vix_day_close") / pl.col("vix_day_close").shift(1) - 1.0) * 100.0).alias("vix_day_ret_1"),
                ((pl.col("vix_day_close") / pl.col("vix_day_close").shift(3) - 1.0) * 100.0).alias("vix_day_ret_3"),
                (((pl.col("vix_day_high") - pl.col("vix_day_low")) / pl.col("vix_day_close")) * 100.0).alias(
                    "vix_day_range_pct"
                ),
                ((pl.col("vix_day_open") / pl.col("vix_day_close").shift(1) - 1.0) * 100.0).alias("vix_day_gap_pct"),
            ]
        )
        .select(
            [
                "date",
                "vix_day_close",
                "vix_day_ret_1",
                "vix_day_ret_3",
                "vix_day_range_pct",
                "vix_day_gap_pct",
            ]
        )
    )
    return {"intraday": intraday, "daily": daily}


def _augment_with_vix_features(df_raw: pl.DataFrame, vix_frames: Optional[Dict[str, pl.DataFrame]]) -> pl.DataFrame:
    if not vix_frames:
        return df_raw

    df = df_raw
    if "date" in df.columns:
        df = df.with_columns(pl.col("date").cast(pl.Date, strict=False))
        df = df.join(vix_frames["daily"], on="date", how="left")
    if "ts" in df.columns:
        df = df.with_columns(pl.col("ts").cast(pl.Datetime, strict=False))
        df = df.join(vix_frames["intraday"], on="ts", how="left")

    fill_cols = [c for c in VIX_FEATURE_COLUMNS if c in df.columns]
    if fill_cols:
        df = df.with_columns([pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c) for c in fill_cols])
    return df


def _augment_with_available_live_features(df_raw: pl.DataFrame) -> pl.DataFrame:
    exp_col = "final_expiry" if "final_expiry" in df_raw.columns else "expiry_date"
    if exp_col not in df_raw.columns or "date" not in df_raw.columns or "option_type" not in df_raw.columns:
        return df_raw

    df = df_raw.with_columns(
        [
            pl.col("date").cast(pl.Date, strict=False).alias("date"),
            pl.col("oi").cast(pl.Float64, strict=False).fill_null(0.0).alias("oi"),
            pl.col("vol").cast(pl.Float64, strict=False).fill_null(0.0).alias("vol"),
        ]
    )
    part = ["symbol", exp_col, "date"]
    df = df.with_columns(
        [
            pl.when(pl.col("option_type") == "PE").then(pl.col("oi")).otherwise(pl.lit(0.0)).alias("_pe_oi"),
            pl.when(pl.col("option_type") == "CE").then(pl.col("oi")).otherwise(pl.lit(0.0)).alias("_ce_oi"),
            pl.col("oi").sum().over(part).alias("_chain_oi_total"),
        ]
    )
    pe_oi_sum = pl.col("_pe_oi").sum().over(part)
    ce_oi_sum = pl.col("_ce_oi").sum().over(part)
    chain_total = pl.col("_chain_oi_total")

    df = df.with_columns(
        [
            pl.when(ce_oi_sum > 1e-8).then(pe_oi_sum / ce_oi_sum).otherwise(pl.lit(1.0)).alias("pcr_oi"),
            pl.when(chain_total > 1e-8).then(pl.col("oi") / chain_total).otherwise(pl.lit(0.0)).alias("chain_oi_share"),
            (pl.col("oi") <= 0.0).cast(pl.Float64).alias("oi_zero_flag"),
            (pl.col("vol") <= 0.0).cast(pl.Float64).alias("vol_zero_flag"),
        ]
    )
    return df.drop(["_pe_oi", "_ce_oi", "_chain_oi_total"])


def _augment_with_calculus_features(df_raw: pl.DataFrame) -> pl.DataFrame:
    if "symbol" not in df_raw.columns or "underlying_price" not in df_raw.columns:
        return df_raw
    if "ts" not in df_raw.columns and "date" not in df_raw.columns:
        return df_raw

    order_cols = ["symbol"]
    join_cols = ["symbol"]
    if "date" in df_raw.columns:
        order_cols.append("date")
        join_cols.append("date")
    if "ts" in df_raw.columns:
        order_cols.append("ts")
        join_cols.append("ts")

    part_cols = ["symbol"]
    if "date" in df_raw.columns:
        part_cols.append("date")

    df_base = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"),
        ]
    )
    if "date" in df_base.columns:
        df_base = df_base.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date"))
    if "ts" in df_base.columns:
        df_base = df_base.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).alias("ts"))

    unique_base = (
        df_base.select(join_cols + ["underlying_price"])
        .drop_nulls(["underlying_price"])
        .unique(subset=join_cols, keep="last")
        .sort(order_cols)
    )
    if unique_base.is_empty():
        return df_raw

    parts: List[pl.DataFrame] = []
    for sub in unique_base.partition_by(part_cols, maintain_order=True, as_dict=False):
        px = np.asarray(sub.get_column("underlying_price"), dtype=np.float64)
        n = int(px.shape[0])
        if n == 0:
            continue

        vel = np.zeros(n, dtype=np.float64)
        if n >= 4:
            prev = np.where(np.abs(px[:-3]) > 1e-9, px[:-3], np.nan)
            vel[3:] = ((px[3:] / prev) - 1.0) * 100.0
            vel = np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0)

        accel = np.zeros(n, dtype=np.float64)
        if n >= 2:
            accel[1:] = vel[1:] - vel[:-1]

        rolling_low = np.zeros(n, dtype=np.float64)
        for i in range(n):
            rolling_low[i] = float(np.min(px[max(0, i - 4) : i + 1]))
        rolling_low = np.where(np.abs(rolling_low) > 1e-9, rolling_low, np.nan)
        reversal = ((px / rolling_low) - 1.0) * 100.0
        reversal = np.nan_to_num(reversal, nan=0.0, posinf=0.0, neginf=0.0)

        sign = np.zeros(n, dtype=np.int8)
        sign[vel > 1e-9] = 1
        sign[vel < -1e-9] = -1
        flips = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            if sign[i] != 0 and sign[i - 1] != 0 and sign[i] != sign[i - 1]:
                flips[i] = 1.0
        sign_flip_count = np.zeros(n, dtype=np.float64)
        for i in range(n):
            sign_flip_count[i] = float(np.sum(flips[max(0, i - 4) : i + 1]))

        part_df = sub.select(join_cols).with_columns(
            [
                pl.Series("underlying_velocity_3", np.clip(vel, -25.0, 25.0)),
                pl.Series("underlying_acceleration_3", np.clip(accel, -25.0, 25.0)),
                pl.Series("reversal_impulse_5", np.clip(reversal, 0.0, 25.0)),
                pl.Series("sign_flip_count_5", np.clip(sign_flip_count, 0.0, 5.0)),
            ]
        )
        parts.append(part_df)

    if not parts:
        return df_base.with_columns([pl.lit(0.0).alias(c) for c in CALCULUS_FEATURE_COLUMNS])

    unique_base = pl.concat(parts, how="vertical_relaxed")

    return df_base.join(unique_base, on=join_cols, how="left").with_columns(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c) for c in CALCULUS_FEATURE_COLUMNS]
    )


def _load_raw_training_frame(
    trainer: XGBTrainer,
    min_date: Optional[str],
    data_source: str,
    vix_frames: Optional[Dict[str, pl.DataFrame]],
    with_available_live_features: bool = False,
    with_calculus_features: bool = False,
) -> Tuple[pl.DataFrame, str]:
    requested_source = trainer._normalize_data_source(data_source)
    effective_max_date = None
    if bool(XGB_TRAINING_CONFIG.get("exclude_current_date_by_default", True)):
        effective_max_date = (datetime.now().date() - timedelta(days=1)).strftime("%Y-%m-%d")

    if requested_source == "AUTO":
        if bool((HYBRID_INTRADAY_EOD_CONFIG or {}).get("prefer_intraday_for_auto_source", True)):
            attempts = ["INTRADAY", "HYBRID", "EOD"]
        else:
            attempts = ["HYBRID", "INTRADAY", "EOD"]
    else:
        attempts = [requested_source]

    errors: Dict[str, str] = {}
    for src in attempts:
        try:
            if src == "HYBRID":
                df_raw = trainer._load_hybrid_daily_frame(min_date=min_date, max_date=effective_max_date)
            elif src == "INTRADAY":
                df_raw = trainer._load_intraday_daily_frame(min_date=min_date, max_date=effective_max_date)
            else:
                df_raw = trainer._load_eod_raw_frame(min_date=min_date, max_date=effective_max_date)

            if len(df_raw) == 0:
                raise ValueError(f"{src} source returned 0 rows")

            df_raw = trainer._apply_intraday_rollup_if_enabled(df_raw, source_used=src)
            if len(df_raw) == 0:
                raise ValueError(f"{src} source returned 0 rows after roll-up")

            df_raw = _augment_with_vix_features(df_raw, vix_frames=vix_frames)
            if bool(with_available_live_features):
                df_raw = _augment_with_available_live_features(df_raw)
            if bool(with_calculus_features):
                df_raw = _augment_with_calculus_features(df_raw)
            trainer.training_diagnostics["data_source_requested"] = requested_source
            trainer.training_diagnostics["data_source_used"] = src
            return df_raw, src
        except Exception as e:
            errors[src] = str(e)
            logger.warning(f"Data source {src} failed: {e}")
            continue

    trainer.training_diagnostics["data_source_requested"] = requested_source
    trainer.training_diagnostics["data_source_errors"] = errors
    raise RuntimeError(f"No usable training data source. Requested={requested_source}, errors={errors}")


def _symbol_type_from_symbol(symbol: Any) -> str:
    sym = str(symbol or "").strip().upper()
    if not sym:
        return "UNKNOWN"
    return "INDEX" if sym in INDEX_SYMBOL_SET else "STOCK"


def _segment_metrics(y_true: np.ndarray, y_pred: np.ndarray, symbol_types: np.ndarray) -> Dict[str, Dict[str, float]]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    st = np.asarray(symbol_types).astype(str)

    out: Dict[str, Dict[str, float]] = {}
    for seg in ("INDEX", "STOCK"):
        mask = st == seg
        if not np.any(mask):
            out[seg] = {
                "n": 0,
                "accuracy": 0.0,
                "balanced_accuracy": 0.0,
                "f1": 0.0,
                "positive_rate_pct": 0.0,
            }
            continue
        y_t = y_true[mask]
        y_p = y_pred[mask]
        out[seg] = {
            "n": int(y_t.shape[0]),
            "accuracy": float(np.mean(y_p == y_t)),
            "balanced_accuracy": float(_balanced_accuracy(y_t, y_p)),
            "f1": float(_f1(y_t, y_p)),
            "positive_rate_pct": float(np.mean(y_t) * 100.0),
        }
    return out


def _tune_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    thresholds: np.ndarray,
) -> Tuple[float, float, float, float]:
    best_thr = 0.5
    best_score = -1.0
    best_bal = 0.0
    best_f1 = 0.0
    for thr in thresholds:
        pred = (proba >= thr).astype(int)
        bal = _balanced_accuracy(y_true, pred)
        f1 = _f1(y_true, pred)
        score = (0.70 * bal) + (0.30 * f1)
        if score > best_score:
            best_score = float(score)
            best_thr = float(thr)
            best_bal = float(bal)
            best_f1 = float(f1)
    return best_thr, best_score, best_bal, best_f1


def _build_direction_candidates() -> List[Dict[str, Any]]:
    return [
        {"name": "baseline", "params": {}, "use_class_weight": True},
        {
            "name": "d_reg_d4_lowlr",
            "params": {
                "n_estimators": 2600,
                "learning_rate": 0.018,
                "max_depth": 4,
                "min_child_weight": 8,
                "subsample": 0.90,
                "colsample_bytree": 0.78,
                "reg_alpha": 0.8,
                "reg_lambda": 4.0,
                "gamma": 0.20,
            },
            "use_class_weight": True,
        },
        {
            "name": "d_balanced_d5",
            "params": {
                "n_estimators": 3200,
                "learning_rate": 0.016,
                "max_depth": 5,
                "min_child_weight": 6,
                "subsample": 0.90,
                "colsample_bytree": 0.82,
                "reg_alpha": 0.55,
                "reg_lambda": 3.2,
                "gamma": 0.14,
            },
            "use_class_weight": True,
        },
        {
            "name": "d_fast_d3",
            "params": {
                "n_estimators": 1400,
                "learning_rate": 0.040,
                "max_depth": 3,
                "min_child_weight": 10,
                "subsample": 0.88,
                "colsample_bytree": 0.75,
                "reg_alpha": 1.2,
                "reg_lambda": 4.8,
                "gamma": 0.28,
            },
            "use_class_weight": True,
        },
        {
            "name": "d_mid_d4",
            "params": {
                "n_estimators": 2200,
                "learning_rate": 0.024,
                "max_depth": 4,
                "min_child_weight": 6,
                "subsample": 0.92,
                "colsample_bytree": 0.82,
                "reg_alpha": 0.65,
                "reg_lambda": 2.8,
                "gamma": 0.12,
            },
            "use_class_weight": True,
        },
        {
            "name": "d_robust_d4_nocw",
            "params": {
                "n_estimators": 3000,
                "learning_rate": 0.020,
                "max_depth": 4,
                "min_child_weight": 12,
                "subsample": 0.86,
                "colsample_bytree": 0.72,
                "reg_alpha": 1.6,
                "reg_lambda": 5.2,
                "gamma": 0.34,
            },
            "use_class_weight": False,
        },
    ]


def _build_spike_candidates() -> List[Dict[str, Any]]:
    return [
        {"name": "baseline", "params": {}, "use_auto_class_weight": True},
        {
            "name": "s_balanced_d4",
            "params": {
                "n_estimators": 2200,
                "learning_rate": 0.030,
                "max_depth": 4,
                "min_child_weight": 5,
                "subsample": 0.90,
                "colsample_bytree": 0.80,
                "reg_alpha": 0.8,
                "reg_lambda": 3.4,
                "gamma": 0.20,
            },
            "use_auto_class_weight": True,
        },
        {
            "name": "s_shallow_d3",
            "params": {
                "n_estimators": 1800,
                "learning_rate": 0.040,
                "max_depth": 3,
                "min_child_weight": 8,
                "subsample": 0.88,
                "colsample_bytree": 0.75,
                "reg_alpha": 1.2,
                "reg_lambda": 4.6,
                "gamma": 0.34,
            },
            "use_auto_class_weight": True,
        },
        {
            "name": "s_slow_d4",
            "params": {
                "n_estimators": 3200,
                "learning_rate": 0.018,
                "max_depth": 4,
                "min_child_weight": 10,
                "subsample": 0.90,
                "colsample_bytree": 0.82,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "gamma": 0.24,
            },
            "use_auto_class_weight": True,
        },
        {
            "name": "s_mid_d5",
            "params": {
                "n_estimators": 2600,
                "learning_rate": 0.025,
                "max_depth": 5,
                "min_child_weight": 6,
                "subsample": 0.92,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.6,
                "reg_lambda": 2.8,
                "gamma": 0.16,
            },
            "use_auto_class_weight": True,
        },
        {
            "name": "s_robust_d3_nocw",
            "params": {
                "n_estimators": 1400,
                "learning_rate": 0.050,
                "max_depth": 3,
                "min_child_weight": 12,
                "subsample": 0.86,
                "colsample_bytree": 0.70,
                "reg_alpha": 1.6,
                "reg_lambda": 6.0,
                "gamma": 0.40,
            },
            "use_auto_class_weight": False,
        },
    ]


def _prepare_training_matrices(
    trainer: XGBTrainer,
    profile: str,
    data_source: str,
    vix_frames: Optional[Dict[str, pl.DataFrame]] = None,
    with_available_live_features: bool = False,
    with_calculus_features: bool = False,
    protect_spike_from_calculus_features: bool = False,
) -> Dict[str, Any]:
    min_date = _profile_min_date(profile)
    df_raw, source_used = _load_raw_training_frame(
        trainer=trainer,
        min_date=min_date,
        data_source=data_source,
        vix_frames=vix_frames,
        with_available_live_features=with_available_live_features,
        with_calculus_features=with_calculus_features,
    )
    df = trainer.data_engine.engineer_all_features(df_raw)
    df = trainer._calculate_targets(df)
    time_col = trainer._sequence_time_col(df)

    X, y_dict, metadata = build_flat_sequences(
        df=df,
        seq_len=trainer.seq_len,
        feature_cols=trainer.feature_columns,
        return_metadata=True,
        partition_cols=TRAINING_PARTITION_COLS,
        time_col=time_col,
    )
    trainer.training_diagnostics["sequence_time_col"] = str(time_col)
    trainer.training_diagnostics["data_source_used"] = source_used
    X_train, X_test, y_train, y_test, train_dates, _test_dates, test_metadata = trainer._split_data_chronological(
        X, y_dict, metadata
    )
    train_sample_weights = trainer._compute_profile_sample_weights(train_dates, profile)

    X_train_spike_raw, X_test_spike_raw, spike_sup = trainer._apply_spike_feature_suppression(X_train, X_test)

    X_train_scaled = trainer.scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = trainer.scaler.transform(X_test).astype(np.float32)
    if spike_sup:
        X_train_spike_scaled = trainer.scaler.transform(X_train_spike_raw).astype(np.float32)
        X_test_spike_scaled = trainer.scaler.transform(X_test_spike_raw).astype(np.float32)
    else:
        X_train_spike_scaled = X_train_scaled
        X_test_spike_scaled = X_test_scaled
    if bool(protect_spike_from_calculus_features):
        n_features = len(trainer.feature_columns)
        for col in CALCULUS_FEATURE_COLUMNS:
            if col not in trainer.feature_columns:
                continue
            feat_idx = trainer.feature_columns.index(col)
            positions = np.arange(feat_idx, X_train_spike_scaled.shape[1], n_features)
            X_train_spike_scaled[:, positions] = 0.0
            X_test_spike_scaled[:, positions] = 0.0

    val_ratio = float(XGB_TRAINING_CONFIG.get("early_stopping_val_split", 0.15))
    X_tr_scaled, X_val_scaled, y_tr, y_val, inner_train_mask, inner_val_mask = (
        trainer._split_train_validation_chronological(
            X_train_scaled,
            y_train,
            train_dates=train_dates,
            val_ratio=val_ratio,
            return_masks=True,
        )
    )
    if spike_sup:
        X_tr_spike_scaled = X_train_spike_scaled[inner_train_mask]
        X_val_spike_scaled = X_train_spike_scaled[inner_val_mask]
    else:
        X_tr_spike_scaled = X_tr_scaled
        X_val_spike_scaled = X_val_scaled

    if train_sample_weights is not None:
        w_tr = np.asarray(train_sample_weights[inner_train_mask], dtype=np.float32)
        w_val = np.asarray(train_sample_weights[inner_val_mask], dtype=np.float32)
    else:
        w_tr = None
        w_val = None
    test_symbol_type = np.array(
        [_symbol_type_from_symbol((m or {}).get("symbol")) for m in (test_metadata or [])],
        dtype=object,
    )
    if test_symbol_type.shape[0] != X_test.shape[0]:
        test_symbol_type = np.array(["UNKNOWN"] * int(X_test.shape[0]), dtype=object)

    return {
        "profile": profile,
        "min_date": min_date,
        "data_source": data_source,
        "X_tr": X_tr_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "X_tr_spike": X_tr_spike_scaled,
        "X_val_spike": X_val_spike_scaled,
        "X_test_spike": X_test_spike_scaled,
        "y_tr": y_tr,
        "y_val": y_val,
        "y_test": y_test,
        "w_tr": w_tr,
        "w_val": w_val,
        "spike_feature_suppression_active": bool(spike_sup),
        "test_symbol_type": test_symbol_type,
    }


def _sample_dataset(full_ds: Dict[str, Any], quick_cfg: Dict[str, int]) -> Dict[str, Any]:
    ds = copy.deepcopy(full_ds)

    idx_tr = _even_indices(len(ds["X_tr"]), quick_cfg["train"])
    idx_val = _even_indices(len(ds["X_val"]), quick_cfg["val"])
    idx_test = _even_indices(len(ds["X_test"]), quick_cfg["test"])

    ds["X_tr"] = ds["X_tr"][idx_tr]
    ds["X_val"] = ds["X_val"][idx_val]
    ds["X_test"] = ds["X_test"][idx_test]

    ds["X_tr_spike"] = ds["X_tr_spike"][idx_tr]
    ds["X_val_spike"] = ds["X_val_spike"][idx_val]
    ds["X_test_spike"] = ds["X_test_spike"][idx_test]
    ds["test_symbol_type"] = np.asarray(ds["test_symbol_type"])[idx_test]

    for key in ("gain", "stop", "direction", "spike"):
        ds["y_tr"][key] = ds["y_tr"][key][idx_tr]
        ds["y_val"][key] = ds["y_val"][key][idx_val]
        ds["y_test"][key] = ds["y_test"][key][idx_test]

    if ds["w_tr"] is not None:
        ds["w_tr"] = ds["w_tr"][idx_tr]
    if ds["w_val"] is not None:
        ds["w_val"] = ds["w_val"][idx_val]
    return ds


def _eval_direction_candidate(
    trainer: XGBTrainer,
    ds: Dict[str, Any],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    _clear_diag_prefix(trainer.training_diagnostics, "direction_")

    params = XGB_TRAINING_CONFIG["xgb_params"].copy()
    params.update(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {}))
    params.update(XGB_TRAINING_CONFIG.get("xgb_direction_params", {}))
    params.update(candidate.get("params", {}))
    params["objective"] = "binary:logistic"
    params["eval_metric"] = XGB_TRAINING_CONFIG.get("classifier_eval_metric", "aucpr")

    use_cw = bool(candidate.get("use_class_weight", True))
    raw_spw = float(trainer._compute_scale_pos_weight(ds["y_tr"]["direction"]))
    if use_cw:
        alpha = float(XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_alpha", 1.0))
        cap = float(XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_cap", 10.0))
        min_apply = float(XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_min_apply", 1.2))
        alpha = max(0.0, min(1.0, alpha))
        cap = max(1.0, cap)
        min_apply = max(1.0, min_apply)
        effective_spw = 1.0 + max(0.0, (raw_spw - 1.0)) * alpha
        effective_spw = min(effective_spw, cap)
        if effective_spw >= min_apply:
            params["scale_pos_weight"] = effective_spw
    else:
        params.pop("scale_pos_weight", None)

    es_rounds = int(
        XGB_TRAINING_CONFIG.get(
            "direction_early_stopping_rounds",
            XGB_TRAINING_CONFIG.get("early_stopping_rounds", 50),
        )
    )
    model = xgb.XGBClassifier(**params, early_stopping_rounds=es_rounds)
    model = trainer._train_with_early_stopping(
        model=model,
        X_train=ds["X_tr"],
        y_train=ds["y_tr"]["direction"],
        X_val=ds["X_val"],
        y_val=ds["y_val"]["direction"],
        model_name="DIRECTION",
        sample_weight_train=ds["w_tr"],
        sample_weight_val=ds["w_val"],
        warm_start_model=None,
    )

    val_proba = model.predict_proba(ds["X_val"])[:, 1]
    thr_grid = np.arange(0.35, 0.66, 0.01, dtype=np.float32)
    best_thr, best_val_score, best_val_bal, best_val_f1 = _tune_threshold(
        ds["y_val"]["direction"], val_proba, thr_grid
    )

    test_proba = model.predict_proba(ds["X_test"])[:, 1]
    test_pred = (test_proba >= best_thr).astype(np.int32)
    acc = float(np.mean(test_pred == ds["y_test"]["direction"]))
    bal = float(_balanced_accuracy(ds["y_test"]["direction"], test_pred))
    f1 = float(_f1(ds["y_test"]["direction"], test_pred))

    forced_retrain = bool(trainer.training_diagnostics.get("direction_forced_retrain", False))
    best_iter = trainer.training_diagnostics.get("direction_best_iteration")
    best_rounds = trainer.training_diagnostics.get("direction_best_rounds")
    if best_iter is None and hasattr(model, "best_iteration"):
        best_iter = int(model.best_iteration)
    if best_rounds is None and best_iter is not None:
        best_rounds = int(best_iter) + 1

    score = (0.70 * bal) + (0.30 * f1)
    if forced_retrain:
        score -= 0.010
    if best_rounds is not None and int(best_rounds) < 15:
        score -= 0.008
    test_by_segment = _segment_metrics(
        ds["y_test"]["direction"],
        test_pred,
        ds.get("test_symbol_type", np.array(["UNKNOWN"] * len(test_pred))),
    )

    return {
        "name": candidate["name"],
        "params": params,
        "use_class_weight": use_cw,
        "raw_scale_pos_weight": raw_spw,
        "direction_threshold": float(best_thr),
        "val_weighted_score": float(best_val_score),
        "val_balanced_accuracy": float(best_val_bal),
        "val_f1": float(best_val_f1),
        "test_accuracy": acc,
        "test_balanced_accuracy": bal,
        "test_f1": f1,
        "score_rank": float(score),
        "best_iteration": None if best_iter is None else int(best_iter),
        "best_rounds": None if best_rounds is None else int(best_rounds),
        "forced_retrain": forced_retrain,
        "test_by_segment": test_by_segment,
    }


def _eval_spike_candidate(
    trainer: XGBTrainer,
    ds: Dict[str, Any],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    _clear_diag_prefix(trainer.training_diagnostics, "spike_")

    params = XGB_TRAINING_CONFIG["xgb_params"].copy()
    params.update(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {}))
    params.update(XGB_TRAINING_CONFIG.get("xgb_spike_params", {}))
    params.update(candidate.get("params", {}))
    params["objective"] = "binary:logistic"
    params["eval_metric"] = XGB_TRAINING_CONFIG.get("classifier_eval_metric", "aucpr")

    use_auto_cw = bool(candidate.get("use_auto_class_weight", True))
    pos_rate = float(np.mean(ds["y_tr"]["spike"]))
    neg_rate = 1.0 - pos_rate
    raw_spw = float(trainer._compute_scale_pos_weight(ds["y_tr"]["spike"]))
    if use_auto_cw and pos_rate > 0 and (neg_rate / max(pos_rate, 1e-9)) > 2.0:
        params["scale_pos_weight"] = raw_spw
    else:
        params.pop("scale_pos_weight", None)

    es_rounds = int(
        XGB_TRAINING_CONFIG.get(
            "spike_early_stopping_rounds",
            XGB_TRAINING_CONFIG.get("early_stopping_rounds", 50),
        )
    )
    model = xgb.XGBClassifier(**params, early_stopping_rounds=es_rounds)
    model = trainer._train_with_early_stopping(
        model=model,
        X_train=ds["X_tr_spike"],
        y_train=ds["y_tr"]["spike"],
        X_val=ds["X_val_spike"],
        y_val=ds["y_val"]["spike"],
        model_name="SPIKE",
        sample_weight_train=ds["w_tr"],
        sample_weight_val=ds["w_val"],
        warm_start_model=None,
    )

    val_proba = model.predict_proba(ds["X_val_spike"])[:, 1]
    thr_grid = np.arange(0.20, 0.81, 0.02, dtype=np.float32)
    best_thr, best_val_score, best_val_bal, best_val_f1 = _tune_threshold(
        ds["y_val"]["spike"], val_proba, thr_grid
    )

    test_proba = model.predict_proba(ds["X_test_spike"])[:, 1]
    test_pred = (test_proba >= best_thr).astype(np.int32)
    acc = float(np.mean(test_pred == ds["y_test"]["spike"]))
    bal = float(_balanced_accuracy(ds["y_test"]["spike"], test_pred))
    f1 = float(_f1(ds["y_test"]["spike"], test_pred))

    forced_retrain = bool(trainer.training_diagnostics.get("spike_forced_retrain", False))
    best_iter = trainer.training_diagnostics.get("spike_best_iteration")
    best_rounds = trainer.training_diagnostics.get("spike_best_rounds")
    if best_iter is None and hasattr(model, "best_iteration"):
        best_iter = int(model.best_iteration)
    if best_rounds is None and best_iter is not None:
        best_rounds = int(best_iter) + 1

    score = (0.65 * bal) + (0.35 * f1)
    if forced_retrain:
        score -= 0.012
    if best_rounds is not None and int(best_rounds) < 10:
        score -= 0.008
    test_by_segment = _segment_metrics(
        ds["y_test"]["spike"],
        test_pred,
        ds.get("test_symbol_type", np.array(["UNKNOWN"] * len(test_pred))),
    )

    return {
        "name": candidate["name"],
        "params": params,
        "use_auto_class_weight": use_auto_cw,
        "raw_scale_pos_weight": raw_spw,
        "spike_threshold": float(best_thr),
        "val_weighted_score": float(best_val_score),
        "val_balanced_accuracy": float(best_val_bal),
        "val_f1": float(best_val_f1),
        "test_accuracy": acc,
        "test_balanced_accuracy": bal,
        "test_f1": f1,
        "score_rank": float(score),
        "best_iteration": None if best_iter is None else int(best_iter),
        "best_rounds": None if best_rounds is None else int(best_rounds),
        "forced_retrain": forced_retrain,
        "test_by_segment": test_by_segment,
    }


def _rank_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        results,
        key=lambda x: (
            float(x.get("score_rank", 0.0)),
            float(x.get("test_balanced_accuracy", 0.0)),
            float(x.get("test_f1", 0.0)),
        ),
        reverse=True,
    )


def _run_stage(
    trainer: XGBTrainer,
    stage_name: str,
    ds: Dict[str, Any],
    direction_candidates: List[Dict[str, Any]],
    spike_candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    logger.info(f"\n=== {stage_name}: Direction sweep ({len(direction_candidates)} candidates) ===")
    direction_results = []
    for c in direction_candidates:
        t0 = time.time()
        r = _eval_direction_candidate(trainer, ds, c)
        r["elapsed_sec"] = round(time.time() - t0, 2)
        direction_results.append(r)
        logger.info(
            f"[{stage_name}] DIRECTION {c['name']}: bal={r['test_balanced_accuracy']:.4f} "
            f"f1={r['test_f1']:.4f} score={r['score_rank']:.4f} "
            f"best_iter={r['best_iteration']} forced={r['forced_retrain']}"
        )
    direction_results = _rank_results(direction_results)

    logger.info(f"\n=== {stage_name}: Spike sweep ({len(spike_candidates)} candidates) ===")
    spike_results = []
    for c in spike_candidates:
        t0 = time.time()
        r = _eval_spike_candidate(trainer, ds, c)
        r["elapsed_sec"] = round(time.time() - t0, 2)
        spike_results.append(r)
        logger.info(
            f"[{stage_name}] SPIKE {c['name']}: bal={r['test_balanced_accuracy']:.4f} "
            f"f1={r['test_f1']:.4f} score={r['score_rank']:.4f} "
            f"best_iter={r['best_iteration']} forced={r['forced_retrain']}"
        )
    spike_results = _rank_results(spike_results)

    return {
        "stage": stage_name,
        "direction": direction_results,
        "spike": spike_results,
    }


def _select_candidates(
    ranked: List[Dict[str, Any]],
    full_pool: List[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    names = [r["name"] for r in ranked[:top_k]]
    if "baseline" not in names:
        names = ["baseline"] + names
    idx = {c["name"]: c for c in full_pool}
    out = []
    for n in names:
        if n in idx:
            out.append(idx[n])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sandbox tune direction/spike params.")
    parser.add_argument(
        "--profile",
        type=str,
        default="LAST_180D (Recommended)",
        help="Retrain profile name from settings.RETRAIN_PROFILES",
    )
    parser.add_argument(
        "--data-source",
        type=str,
        default="HYBRID",
        choices=["AUTO", "HYBRID", "INTRADAY", "EOD"],
    )
    parser.add_argument("--quick-train", type=int, default=22000)
    parser.add_argument("--quick-val", type=int, default=12000)
    parser.add_argument("--quick-test", type=int, default=12000)
    parser.add_argument("--shortlist-k", type=int, default=3)
    parser.add_argument("--min-best-direction", type=int, default=10)
    parser.add_argument("--min-best-spike", type=int, default=8)
    parser.add_argument("--disable-underfit-retrain", action="store_true")
    parser.add_argument("--skip-full", action="store_true", help="Only run quick stage.")
    parser.add_argument(
        "--with-gap-open-features",
        action="store_true",
        help="Append gap-open auxiliary features to training feature columns.",
    )
    parser.add_argument(
        "--vix-15m-csv",
        type=str,
        default="",
        help="Optional TradingView 15m India VIX CSV path for sandbox-only VIX features.",
    )
    parser.add_argument(
        "--with-available-live-features",
        action="store_true",
        help="Append sandbox-only feature pack built from currently available live/API fields (OI/volume chain context).",
    )
    parser.add_argument(
        "--with-calculus-features",
        action="store_true",
        help="Append sandbox-only underlying derivative feature pack (velocity/acceleration/reversal/chop).",
    )
    parser.add_argument(
        "--protect-spike-from-calculus-features",
        action="store_true",
        help="Mask calculus feature columns from the spike path while keeping them in the direction path.",
    )
    parser.add_argument(
        "--smoke-baseline-only",
        action="store_true",
        help="Run only baseline direction/spike candidates (fast smoke mode).",
    )
    args = parser.parse_args()

    np.random.seed(int(XGB_TRAINING_CONFIG.get("random_seed", 42)))

    # Sandbox-local underfit guard control (helps avoid very slow forced retrain loops).
    mbm = dict(XGB_TRAINING_CONFIG.get("min_best_iteration_by_model", {}) or {})
    if int(args.min_best_direction) >= 0:
        mbm["direction"] = int(args.min_best_direction)
    if int(args.min_best_spike) >= 0:
        mbm["spike"] = int(args.min_best_spike)
    XGB_TRAINING_CONFIG["min_best_iteration_by_model"] = mbm
    if bool(args.disable_underfit_retrain):
        XGB_TRAINING_CONFIG["underfit_retrain_on_trainval"] = False

    t_global = time.time()
    trainer = XGBTrainer()
    vix_frames: Optional[Dict[str, pl.DataFrame]] = None
    if bool(args.with_gap_open_features):
        existing = [str(c) for c in trainer.feature_columns]
        extras = [c for c in GAP_OPEN_FEATURE_COLUMNS if c not in existing]
        if extras:
            trainer.feature_columns = existing + extras
            logger.info(f"Gap-open features enabled: +{len(extras)} -> total={len(trainer.feature_columns)}")
    if str(args.vix_15m_csv or "").strip():
        vix_frames = _load_vix_feature_frames(str(args.vix_15m_csv).strip())
        existing = [str(c) for c in trainer.feature_columns]
        extras = [c for c in VIX_FEATURE_COLUMNS if c not in existing]
        if extras:
            trainer.feature_columns = existing + extras
            logger.info(f"VIX features enabled: +{len(extras)} -> total={len(trainer.feature_columns)}")
    if bool(args.with_available_live_features):
        existing = [str(c) for c in trainer.feature_columns]
        extras = [c for c in AVAILABLE_LIVE_FEATURE_COLUMNS if c not in existing]
        if extras:
            trainer.feature_columns = existing + extras
            logger.info(f"Available-live features enabled: +{len(extras)} -> total={len(trainer.feature_columns)}")
    if bool(args.with_calculus_features):
        existing = [str(c) for c in trainer.feature_columns]
        extras = [c for c in CALCULUS_FEATURE_COLUMNS if c not in existing]
        if extras:
            trainer.feature_columns = existing + extras
            logger.info(f"Calculus features enabled: +{len(extras)} -> total={len(trainer.feature_columns)}")
    full_ds = _prepare_training_matrices(
        trainer=trainer,
        profile=args.profile,
        data_source=args.data_source,
        vix_frames=vix_frames,
        with_available_live_features=bool(args.with_available_live_features),
        with_calculus_features=bool(args.with_calculus_features),
        protect_spike_from_calculus_features=bool(args.protect_spike_from_calculus_features),
    )
    quick_ds = _sample_dataset(
        full_ds,
        {
            "train": int(args.quick_train),
            "val": int(args.quick_val),
            "test": int(args.quick_test),
        },
    )

    direction_candidates = _build_direction_candidates()
    spike_candidates = _build_spike_candidates()
    if bool(args.smoke_baseline_only):
        direction_candidates = [c for c in direction_candidates if c.get("name") == "baseline"][:1]
        spike_candidates = [c for c in spike_candidates if c.get("name") == "baseline"][:1]

    quick_results = _run_stage(
        trainer=trainer,
        stage_name="quick",
        ds=quick_ds,
        direction_candidates=direction_candidates,
        spike_candidates=spike_candidates,
    )

    # Save quick checkpoint immediately so long runs are resumable.
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    quick_ckpt = {
        "summary": {
            "profile": args.profile,
            "min_date": full_ds["min_date"],
            "data_source": args.data_source,
            "dataset_full": {
                "inner_train": int(len(full_ds["X_tr"])),
                "inner_val": int(len(full_ds["X_val"])),
                "test": int(len(full_ds["X_test"])),
            },
            "dataset_quick": {
                "inner_train": int(len(quick_ds["X_tr"])),
                "inner_val": int(len(quick_ds["X_val"])),
                "test": int(len(quick_ds["X_test"])),
            },
            "sandbox_underfit_guard": {
                "min_best_direction": int(args.min_best_direction),
                "min_best_spike": int(args.min_best_spike),
                "underfit_retrain_on_trainval": bool(
                    XGB_TRAINING_CONFIG.get("underfit_retrain_on_trainval", True)
                ),
            },
            "with_gap_open_features": bool(args.with_gap_open_features),
            "with_vix_features": bool(vix_frames),
            "vix_15m_csv": str(args.vix_15m_csv or ""),
            "with_available_live_features": bool(args.with_available_live_features),
            "with_calculus_features": bool(args.with_calculus_features),
            "protect_spike_from_calculus_features": bool(args.protect_spike_from_calculus_features),
            "smoke_baseline_only": bool(args.smoke_baseline_only),
            "spike_feature_suppression_active": bool(full_ds["spike_feature_suppression_active"]),
            "elapsed_sec_so_far": round(time.time() - t_global, 2),
        },
        "quick": quick_results,
        "full": None,
    }
    with open(out_dir / "direction_spike_sandbox_quick_checkpoint.json", "w", encoding="utf-8") as f:
        json.dump(make_json_safe(quick_ckpt), f, indent=2)

    full_results = None
    if not args.skip_full:
        direction_shortlist = _select_candidates(
            quick_results["direction"], direction_candidates, top_k=int(args.shortlist_k)
        )
        spike_shortlist = _select_candidates(
            quick_results["spike"], spike_candidates, top_k=int(args.shortlist_k)
        )
        full_results = _run_stage(
            trainer=trainer,
            stage_name="full",
            ds=full_ds,
            direction_candidates=direction_shortlist,
            spike_candidates=spike_shortlist,
        )

    best_direction = (
        full_results["direction"][0] if full_results is not None else quick_results["direction"][0]
    )
    best_spike = (
        full_results["spike"][0] if full_results is not None else quick_results["spike"][0]
    )

    summary = {
        "profile": args.profile,
        "min_date": full_ds["min_date"],
        "data_source": args.data_source,
        "dataset_full": {
            "inner_train": int(len(full_ds["X_tr"])),
            "inner_val": int(len(full_ds["X_val"])),
            "test": int(len(full_ds["X_test"])),
        },
        "dataset_quick": {
            "inner_train": int(len(quick_ds["X_tr"])),
            "inner_val": int(len(quick_ds["X_val"])),
            "test": int(len(quick_ds["X_test"])),
        },
        "sandbox_underfit_guard": {
            "min_best_direction": int(args.min_best_direction),
            "min_best_spike": int(args.min_best_spike),
            "underfit_retrain_on_trainval": bool(XGB_TRAINING_CONFIG.get("underfit_retrain_on_trainval", True)),
        },
        "with_gap_open_features": bool(args.with_gap_open_features),
        "with_vix_features": bool(vix_frames),
        "vix_15m_csv": str(args.vix_15m_csv or ""),
        "with_available_live_features": bool(args.with_available_live_features),
        "with_calculus_features": bool(args.with_calculus_features),
        "protect_spike_from_calculus_features": bool(args.protect_spike_from_calculus_features),
        "smoke_baseline_only": bool(args.smoke_baseline_only),
        "spike_feature_suppression_active": bool(full_ds["spike_feature_suppression_active"]),
        "best_direction": best_direction,
        "best_spike": best_spike,
        "elapsed_sec": round(time.time() - t_global, 2),
    }

    payload = {
        "summary": summary,
        "quick": quick_results,
        "full": full_results,
    }

    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()
    out_full = out_dir / f"direction_spike_sandbox_results_{ts}.json"
    out_compact = out_dir / "direction_spike_sandbox_results_compact.json"
    out_latest = out_dir / "direction_spike_sandbox_results.json"

    with open(out_full, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(payload), f, indent=2)
    with open(out_latest, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(payload), f, indent=2)
    with open(out_compact, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(summary), f, indent=2)

    logger.info(f"Saved full results: {out_full}")
    logger.info(f"Saved latest results: {out_latest}")
    logger.info(f"Saved compact summary: {out_compact}")
    logger.info(
        "BEST DIRECTION: "
        f"{best_direction['name']} | bal={best_direction['test_balanced_accuracy']:.4f} "
        f"f1={best_direction['test_f1']:.4f}"
    )
    logger.info(
        "BEST SPIKE: "
        f"{best_spike['name']} | bal={best_spike['test_balanced_accuracy']:.4f} "
        f"f1={best_spike['test_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
