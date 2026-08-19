#!/usr/bin/env python3
"""
Sandbox comparison for all four XGBoost models:
- gain
- stop
- direction
- spike

Workflow:
1) Train current baseline with the existing feature set.
2) Aggregate flat-sequence importances back to base feature names.
3) Build a reduced feature pack by dropping dead IV features + bottom-ranked noise features.
4) Re-train reduced and reduced+tuned candidates.
5) Save a compact comparison JSON in logs/.

This script does not write production model artifacts.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import xgboost as xgb
from loguru import logger

from sequence_builder import build_flat_sequences
from settings import XGB_TRAINING_CONFIG
from trainer import XGBTrainer, make_json_safe
from tune_direction_spike_sandbox import (
    _balanced_accuracy,
    _f1,
    _load_raw_training_frame,
    _profile_min_date,
    _sample_dataset,
)


KNOWN_DEAD_FEATURES = {
    "iv_rank_ce",
    "iv_rank_pe",
    "iv_skew",
}

# Keep structurally important anchors even if a small smoke run ranks them low.
MUST_KEEP_FEATURES = {
    "atr_normalized",
    "close_vwap_gap_15m",
    "delta_proxy",
    "implied_leverage",
    "moneyness",
    "oi_ma_ratio_3",
    "pcr_volume",
    "strike_underlying_ratio",
    "time_to_expiry_norm",
    "trend_alignment_15m_daily",
    "underlying_return_1d",
    "underlying_trend_5",
    "volume_ma_ratio_3",
}

INDEX_SYMBOL_SET = {
    "NIFTY",
    "BANKNIFTY",
    "FINNIFTY",
    "MIDCPNIFTY",
    "SENSEX",
    "BANKEX",
}

FEED_QUALITY_FEATURE_COLUMNS = [
    "feed_snapshot_count",
    "feed_gap_median_sec",
    "feed_gap_p95_sec",
    "feed_break_count",
    "feed_break_density",
    "feed_contract_fallback_pct",
    "feed_underlying_fallback_pct",
    "feed_source_mismatch_pct",
    "feed_contract_switch_rate",
    "feed_underlying_switch_rate",
    "feed_gap_recon_mean_sec",
    "feed_gap_recon_p95_sec",
    "feed_reconstruction_ratio",
    "feed_gap_smooth_last_sec",
    "feed_gap_velocity_sec",
    "feed_gap_acceleration_sec",
]


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _symbol_type_from_symbol(symbol: Any) -> str:
    sym = str(symbol or "").strip().upper()
    if not sym:
        return "UNKNOWN"
    return "INDEX" if sym in INDEX_SYMBOL_SET else "STOCK"


def _prepare_base_frame(
    trainer: XGBTrainer,
    profile: str,
    data_source: str,
    feed_quality_df: Optional[pl.DataFrame] = None,
) -> Dict[str, Any]:
    min_date = _profile_min_date(profile)
    df_raw, source_used = _load_raw_training_frame(
        trainer=trainer,
        min_date=min_date,
        data_source=data_source,
        vix_frames=None,
        with_available_live_features=False,
    )
    df = trainer.data_engine.engineer_all_features(df_raw)
    if feed_quality_df is not None and not feed_quality_df.is_empty():
        df = df.with_columns(pl.col("date").cast(pl.Date, strict=False))
        df = df.join(feed_quality_df, on=["date", "symbol"], how="left")
        for c in FEED_QUALITY_FEATURE_COLUMNS:
            if c in df.columns:
                df = df.with_columns(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c))
    df = trainer._calculate_targets(df)
    time_col = trainer._sequence_time_col(df)
    return {
        "df": df,
        "min_date": min_date,
        "source_used": source_used,
        "time_col": str(time_col),
    }


def _load_feed_quality_features(jsonl_path: str) -> pl.DataFrame:
    def _ewm_smooth(vals: List[float], alpha: float = 0.35) -> List[float]:
        if not vals:
            return []
        out: List[float] = []
        prev = float(vals[0])
        out.append(prev)
        for v in vals[1:]:
            prev = float(alpha * float(v)) + float((1.0 - alpha) * prev)
            out.append(prev)
        return out

    def _reconstruct_gaps(gaps: List[float], target_step: float) -> List[float]:
        if not gaps:
            return []
        tgt = float(max(1.0, min(60.0, target_step)))
        out: List[float] = []
        for raw_g in gaps:
            g = float(max(0.0, raw_g))
            if g <= 0.0:
                continue
            if g <= float(1.5 * tgt):
                out.append(g)
                continue
            steps = max(2, int(np.ceil(g / tgt)))
            rem = g
            for _ in range(steps - 1):
                chunk = float(min(tgt, rem))
                out.append(chunk)
                rem -= chunk
            if rem > 0.0:
                if rem < float(0.25 * tgt) and out:
                    out[-1] += rem
                else:
                    out.append(rem)
        return out

    path = Path(str(jsonl_path))
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if not rows:
        return pl.DataFrame()

    base = pl.DataFrame(rows).select(
        [
            pl.col("ts").cast(pl.Float64),
            pl.col("ts_iso").cast(pl.Utf8),
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("underlying_source").cast(pl.Utf8).fill_null(""),
            pl.col("contract_source").cast(pl.Utf8).fill_null(""),
        ]
    )
    base = base.with_columns(
        pl.col("ts_iso").str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("date")
    ).filter(pl.col("date").is_not_null() & pl.col("symbol").is_not_null())
    if base.is_empty():
        return pl.DataFrame()

    parts: List[pl.DataFrame] = []
    for (day, sym), sub in base.group_by(["date", "symbol"], maintain_order=True):
        sdf = sub.sort("ts")
        ts_vals = sdf.get_column("ts").to_list()
        gaps = []
        prev = None
        for t in ts_vals:
            t = float(t)
            if prev is not None:
                g = float(t - prev)
                if g > 0:
                    gaps.append(g)
            prev = t
        if gaps:
            med = float(np.median(gaps))
            p95 = float(np.percentile(gaps, 95))
            thr = max(90.0, 3.0 * med)
            break_count = int(sum(g > thr for g in gaps))
            break_density = float(break_count / max(1, len(gaps)))
            recon_gaps = _reconstruct_gaps(gaps, med if med > 0.0 else 15.0)
            recon_mean = float(np.mean(recon_gaps)) if recon_gaps else med
            recon_p95 = float(np.percentile(recon_gaps, 95)) if recon_gaps else p95
            recon_ratio = float(len(recon_gaps) / max(1, len(gaps)))
            smooth_vals = _ewm_smooth(recon_gaps, alpha=0.35)
            smooth_last = float(smooth_vals[-1]) if smooth_vals else recon_mean
            gap_velocity = float(smooth_vals[-1] - smooth_vals[0]) if len(smooth_vals) >= 2 else 0.0
            if len(smooth_vals) >= 3:
                tail_delta = float(smooth_vals[-1] - smooth_vals[-2])
                head_delta = float(smooth_vals[1] - smooth_vals[0])
                gap_accel = float(tail_delta - head_delta)
            else:
                gap_accel = 0.0
        else:
            med = 0.0
            p95 = 0.0
            break_count = 0
            break_density = 0.0
            recon_mean = 0.0
            recon_p95 = 0.0
            recon_ratio = 1.0
            smooth_last = 0.0
            gap_velocity = 0.0
            gap_accel = 0.0

        us = sdf.get_column("underlying_source").to_list()
        cs = sdf.get_column("contract_source").to_list()
        n = max(1, len(us))
        contract_fb = sum((("FALLBACK" in str(x)) or (not str(x).strip())) for x in cs) / n
        under_fb = sum((("FALLBACK" in str(x)) or (not str(x).strip())) for x in us) / n
        mismatch = sum(str(a) != str(b) for a, b in zip(us, cs)) / n
        denom = max(1, len(us) - 1)
        contract_switch = sum(str(cs[i]) != str(cs[i - 1]) for i in range(1, len(cs))) / denom
        under_switch = sum(str(us[i]) != str(us[i - 1]) for i in range(1, len(us))) / denom

        parts.append(
            pl.DataFrame(
                {
                    "date": [day],
                    "symbol": [sym],
                    "feed_snapshot_count": [float(len(ts_vals))],
                    "feed_gap_median_sec": [med],
                    "feed_gap_p95_sec": [p95],
                    "feed_break_count": [float(break_count)],
                    "feed_break_density": [float(break_density)],
                    "feed_contract_fallback_pct": [float(contract_fb * 100.0)],
                    "feed_underlying_fallback_pct": [float(under_fb * 100.0)],
                    "feed_source_mismatch_pct": [float(mismatch * 100.0)],
                    "feed_contract_switch_rate": [float(contract_switch)],
                    "feed_underlying_switch_rate": [float(under_switch)],
                    "feed_gap_recon_mean_sec": [float(recon_mean)],
                    "feed_gap_recon_p95_sec": [float(recon_p95)],
                    "feed_reconstruction_ratio": [float(recon_ratio)],
                    "feed_gap_smooth_last_sec": [float(smooth_last)],
                    "feed_gap_velocity_sec": [float(gap_velocity)],
                    "feed_gap_acceleration_sec": [float(gap_accel)],
                }
            )
        )
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="vertical_relaxed")


def _build_dataset_from_prepared_frame(
    trainer: XGBTrainer,
    prepared: Dict[str, Any],
    profile: str,
) -> Dict[str, Any]:
    df = prepared["df"]
    time_col = str(prepared["time_col"])
    X, y_dict, metadata = build_flat_sequences(
        df=df,
        seq_len=trainer.seq_len,
        feature_cols=trainer.feature_columns,
        return_metadata=True,
        partition_cols=["symbol", "strike", "option_type", "expiry_date"],
        time_col=time_col,
    )
    trainer.training_diagnostics["sequence_time_col"] = str(time_col)
    trainer.training_diagnostics["data_source_used"] = str(prepared["source_used"])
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
        "min_date": prepared["min_date"],
        "data_source": prepared["source_used"],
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


def _segment_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    symbol_types: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    st = np.asarray(symbol_types).astype(str)
    out: Dict[str, Dict[str, float]] = {}
    for seg in ("INDEX", "STOCK"):
        mask = st == seg
        if not np.any(mask):
            out[seg] = {"n": 0, "rmse": 0.0, "mae": 0.0}
            continue
        err = y_pred[mask] - y_true[mask]
        out[seg] = {
            "n": int(np.sum(mask)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
        }
    return out


def _segment_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    symbol_types: np.ndarray,
) -> Dict[str, Dict[str, float]]:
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
            }
            continue
        y_t = y_true[mask]
        y_p = y_pred[mask]
        out[seg] = {
            "n": int(np.sum(mask)),
            "accuracy": float(np.mean(y_p == y_t)),
            "balanced_accuracy": float(_balanced_accuracy(y_t, y_p)),
            "f1": float(_f1(y_t, y_p)),
        }
    return out


def _aggregate_flat_importance(model: xgb.XGBModel, feature_columns: List[str]) -> Dict[str, float]:
    raw = np.asarray(getattr(model, "feature_importances_", []), dtype=np.float64)
    n_feat = int(len(feature_columns))
    if n_feat <= 0 or raw.size == 0:
        return {str(c): 0.0 for c in feature_columns}
    agg = np.zeros(n_feat, dtype=np.float64)
    for idx, val in enumerate(raw):
        agg[idx % n_feat] += float(val)
    total = float(np.sum(agg))
    if total > 0:
        agg = agg / total
    return {str(feature_columns[i]): float(agg[i]) for i in range(n_feat)}


def _direction_threshold_score(
    y_true: np.ndarray,
    pred: np.ndarray,
    weights: Dict[str, float],
) -> Tuple[float, float, float, float]:
    acc = float(np.mean(pred == y_true))
    bal = float(_balanced_accuracy(y_true, pred))
    f1 = float(_f1(y_true, pred))
    score = (
        float(weights.get("accuracy", 0.0)) * acc
        + float(weights.get("balanced_accuracy", 0.0)) * bal
        + float(weights.get("f1", 0.0)) * f1
    )
    return score, acc, bal, f1


def _tune_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    thresholds: np.ndarray,
    weights: Dict[str, float],
) -> Tuple[float, float, float, float, float]:
    best_thr = 0.5
    best_score = -1.0
    best_acc = 0.0
    best_bal = 0.0
    best_f1 = 0.0
    for thr in thresholds:
        pred = (proba >= thr).astype(np.int32)
        score, acc, bal, f1 = _direction_threshold_score(y_true, pred, weights)
        if score > best_score:
            best_thr = float(thr)
            best_score = float(score)
            best_acc = float(acc)
            best_bal = float(bal)
            best_f1 = float(f1)
    return best_thr, best_score, best_acc, best_bal, best_f1


def _base_model_params() -> Dict[str, Dict[str, Any]]:
    base = {
        "gain": dict(XGB_TRAINING_CONFIG["xgb_params"]),
        "stop": dict(XGB_TRAINING_CONFIG["xgb_params"]),
        "direction": dict(XGB_TRAINING_CONFIG["xgb_params"]),
        "spike": dict(XGB_TRAINING_CONFIG["xgb_params"]),
    }
    base["gain"].update(dict(XGB_TRAINING_CONFIG.get("xgb_gain_params", {})))
    base["stop"].update(dict(XGB_TRAINING_CONFIG.get("xgb_stop_params", {})))
    base["direction"].update(dict(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {})))
    base["direction"].update(dict(XGB_TRAINING_CONFIG.get("xgb_direction_params", {})))
    base["spike"].update(dict(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {})))
    base["spike"].update(dict(XGB_TRAINING_CONFIG.get("xgb_spike_params", {})))
    return base


def _candidate_specs(full_features: List[str]) -> List[Dict[str, Any]]:
    return [
        {
            "name": "current_baseline",
            "feature_columns": list(full_features),
            "prune_from_baseline": False,
            "bottom_prune_count": 0,
            "model_params_override": {},
            "direction_class_weight": {},
            "spike_class_weight": {},
            "direction_threshold_weights": {
                "accuracy": 0.0,
                "balanced_accuracy": 1.0,
                "f1": 0.0,
            },
            "spike_threshold_weights": {
                "accuracy": 0.0,
                "balanced_accuracy": 0.70,
                "f1": 0.30,
            },
        },
        {
            "name": "reduced_pruned",
            "feature_columns": list(full_features),
            "prune_from_baseline": True,
            "bottom_prune_count": 8,
            "model_params_override": {},
            "direction_class_weight": {},
            "spike_class_weight": {},
            "direction_threshold_weights": {
                "accuracy": 0.0,
                "balanced_accuracy": 1.0,
                "f1": 0.0,
            },
            "spike_threshold_weights": {
                "accuracy": 0.0,
                "balanced_accuracy": 0.70,
                "f1": 0.30,
            },
        },
        {
            "name": "reduced_tuned_accuracy",
            "feature_columns": list(full_features),
            "prune_from_baseline": True,
            "bottom_prune_count": 8,
            "model_params_override": {
                "gain": {
                    "n_estimators": 2800,
                    "learning_rate": 0.040,
                    "max_depth": 5,
                    "min_child_weight": 4,
                    "subsample": 0.86,
                    "colsample_bytree": 0.80,
                    "reg_alpha": 0.15,
                    "reg_lambda": 1.8,
                },
                "stop": {
                    "n_estimators": 3400,
                    "learning_rate": 0.016,
                    "max_depth": 4,
                    "min_child_weight": 5,
                    "subsample": 0.92,
                    "colsample_bytree": 0.78,
                    "reg_alpha": 0.70,
                    "reg_lambda": 3.4,
                    "gamma": 0.05,
                    "eval_metric": "mae",
                },
                "direction": {
                    "n_estimators": 3600,
                    "learning_rate": 0.016,
                    "max_depth": 4,
                    "min_child_weight": 10,
                    "subsample": 0.88,
                    "colsample_bytree": 0.76,
                    "reg_alpha": 1.30,
                    "reg_lambda": 4.6,
                    "gamma": 0.22,
                },
                "spike": {
                    "n_estimators": 3000,
                    "learning_rate": 0.020,
                    "max_depth": 4,
                    "min_child_weight": 7,
                    "subsample": 0.91,
                    "colsample_bytree": 0.78,
                    "reg_alpha": 0.90,
                    "reg_lambda": 4.0,
                    "gamma": 0.18,
                },
            },
            "direction_class_weight": {
                "alpha": 0.45,
                "cap": 2.80,
                "min_apply": 1.02,
                "enabled": True,
            },
            "spike_class_weight": {
                "cap": 6.0,
                "min_apply": 1.02,
                "enabled": True,
            },
            "direction_threshold_weights": {
                "accuracy": 0.50,
                "balanced_accuracy": 0.35,
                "f1": 0.15,
            },
            "spike_threshold_weights": {
                "accuracy": 0.15,
                "balanced_accuracy": 0.55,
                "f1": 0.30,
            },
        },
        {
            "name": "reduced_tuned_stable",
            "feature_columns": list(full_features),
            "prune_from_baseline": True,
            "bottom_prune_count": 8,
            "model_params_override": {
                "gain": {
                    "n_estimators": 3200,
                    "learning_rate": 0.035,
                    "max_depth": 5,
                    "min_child_weight": 5,
                    "subsample": 0.84,
                    "colsample_bytree": 0.78,
                    "reg_alpha": 0.20,
                    "reg_lambda": 2.2,
                },
                "stop": {
                    "n_estimators": 3800,
                    "learning_rate": 0.014,
                    "max_depth": 4,
                    "min_child_weight": 6,
                    "subsample": 0.90,
                    "colsample_bytree": 0.76,
                    "reg_alpha": 0.80,
                    "reg_lambda": 4.2,
                    "gamma": 0.08,
                    "eval_metric": "mae",
                },
                "direction": {
                    "n_estimators": 4200,
                    "learning_rate": 0.014,
                    "max_depth": 4,
                    "min_child_weight": 12,
                    "subsample": 0.86,
                    "colsample_bytree": 0.72,
                    "reg_alpha": 1.80,
                    "reg_lambda": 6.0,
                    "gamma": 0.30,
                },
                "spike": {
                    "n_estimators": 3400,
                    "learning_rate": 0.018,
                    "max_depth": 4,
                    "min_child_weight": 8,
                    "subsample": 0.90,
                    "colsample_bytree": 0.78,
                    "reg_alpha": 1.00,
                    "reg_lambda": 4.8,
                    "gamma": 0.22,
                },
            },
            "direction_class_weight": {
                "alpha": 0.70,
                "cap": 3.50,
                "min_apply": 1.02,
                "enabled": True,
            },
            "spike_class_weight": {
                "cap": 7.0,
                "min_apply": 1.02,
                "enabled": True,
            },
            "direction_threshold_weights": {
                "accuracy": 0.25,
                "balanced_accuracy": 0.55,
                "f1": 0.20,
            },
            "spike_threshold_weights": {
                "accuracy": 0.05,
                "balanced_accuracy": 0.65,
                "f1": 0.30,
            },
        },
    ]


def _resolve_reduced_features(
    full_features: List[str],
    baseline_aggregate_importance: Dict[str, float],
    bottom_prune_count: int,
) -> Tuple[List[str], Dict[str, Any]]:
    importance = {str(k): float(v) for k, v in (baseline_aggregate_importance or {}).items()}
    dead = [f for f in full_features if f in KNOWN_DEAD_FEATURES]

    ranked_low = sorted(
        [
            (f, float(importance.get(f, 0.0)))
            for f in full_features
            if f not in KNOWN_DEAD_FEATURES and f not in MUST_KEEP_FEATURES
        ],
        key=lambda x: (x[1], x[0]),
    )
    bottom = [f for f, _ in ranked_low[: max(0, int(bottom_prune_count))]]
    pruned = set(dead) | set(bottom)
    reduced = [f for f in full_features if f not in pruned]
    debug = {
        "known_dead_removed": dead,
        "bottom_noise_removed": bottom,
        "full_feature_count": int(len(full_features)),
        "reduced_feature_count": int(len(reduced)),
    }
    return reduced, debug


def _train_all_models(
    trainer: XGBTrainer,
    ds: Dict[str, Any],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    feature_columns = [str(c) for c in trainer.feature_columns]
    base_params = _base_model_params()
    param_override = dict(candidate.get("model_params_override", {}) or {})
    test_symbol_type = np.asarray(ds.get("test_symbol_type"), dtype=object)

    for model_key in ("gain", "stop", "direction", "spike"):
        base_params[model_key].update(dict(param_override.get(model_key, {}) or {}))

    # GAIN
    gain_params = dict(base_params["gain"])
    gain_params["objective"] = "reg:squarederror"
    gain_model = xgb.XGBRegressor(
        **gain_params,
        early_stopping_rounds=int(XGB_TRAINING_CONFIG.get("gain_early_stopping_rounds", XGB_TRAINING_CONFIG.get("early_stopping_rounds", 120))),
    )
    gain_model = trainer._train_with_early_stopping(
        model=gain_model,
        X_train=ds["X_tr"],
        y_train=ds["y_tr"]["gain"],
        X_val=ds["X_val"],
        y_val=ds["y_val"]["gain"],
        model_name="GAIN",
        sample_weight_train=ds["w_tr"],
        sample_weight_val=ds["w_val"],
        warm_start_model=None,
    )
    gain_pred = gain_model.predict(ds["X_test"])
    metrics["gain"] = {
        "rmse": float(np.sqrt(np.mean((gain_pred - ds["y_test"]["gain"]) ** 2))),
        "mae": float(np.mean(np.abs(gain_pred - ds["y_test"]["gain"]))),
        "by_segment": _segment_regression_metrics(ds["y_test"]["gain"], gain_pred, test_symbol_type),
        "importance_agg": _aggregate_flat_importance(gain_model, feature_columns),
    }

    # STOP
    stop_params = dict(base_params["stop"])
    stop_params["objective"] = "reg:squarederror"
    stop_model = xgb.XGBRegressor(
        **stop_params,
        early_stopping_rounds=int(XGB_TRAINING_CONFIG.get("stop_early_stopping_rounds", XGB_TRAINING_CONFIG.get("early_stopping_rounds", 120))),
    )
    stop_model = trainer._train_with_early_stopping(
        model=stop_model,
        X_train=ds["X_tr"],
        y_train=ds["y_tr"]["stop"],
        X_val=ds["X_val"],
        y_val=ds["y_val"]["stop"],
        model_name="STOP",
        sample_weight_train=ds["w_tr"],
        sample_weight_val=ds["w_val"],
        warm_start_model=None,
    )
    stop_pred = stop_model.predict(ds["X_test"])
    metrics["stop"] = {
        "rmse": float(np.sqrt(np.mean((stop_pred - ds["y_test"]["stop"]) ** 2))),
        "mae": float(np.mean(np.abs(stop_pred - ds["y_test"]["stop"]))),
        "by_segment": _segment_regression_metrics(ds["y_test"]["stop"], stop_pred, test_symbol_type),
        "importance_agg": _aggregate_flat_importance(stop_model, feature_columns),
    }

    # DIRECTION
    direction_params = dict(base_params["direction"])
    direction_params["objective"] = "binary:logistic"
    direction_params["eval_metric"] = XGB_TRAINING_CONFIG.get("classifier_eval_metric", "aucpr")
    direction_cw_cfg = dict(candidate.get("direction_class_weight", {}) or {})
    use_dir_cw = bool(direction_cw_cfg.get("enabled", True))
    dir_raw_spw = float(trainer._compute_scale_pos_weight(ds["y_tr"]["direction"]))
    if use_dir_cw:
        alpha = float(direction_cw_cfg.get("alpha", XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_alpha", 0.65)))
        cap = float(direction_cw_cfg.get("cap", XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_cap", 3.5)))
        min_apply = float(direction_cw_cfg.get("min_apply", XGB_TRAINING_CONFIG.get("direction_scale_pos_weight_min_apply", 1.05)))
        eff = 1.0 + max(0.0, (dir_raw_spw - 1.0)) * alpha
        eff = min(eff, cap)
        if eff >= min_apply:
            direction_params["scale_pos_weight"] = eff
    else:
        direction_params.pop("scale_pos_weight", None)
        eff = 1.0
    direction_model = xgb.XGBClassifier(
        **direction_params,
        early_stopping_rounds=int(XGB_TRAINING_CONFIG.get("direction_early_stopping_rounds", XGB_TRAINING_CONFIG.get("early_stopping_rounds", 180))),
    )
    direction_model = trainer._train_with_early_stopping(
        model=direction_model,
        X_train=ds["X_tr"],
        y_train=ds["y_tr"]["direction"],
        X_val=ds["X_val"],
        y_val=ds["y_val"]["direction"],
        model_name="DIRECTION",
        sample_weight_train=ds["w_tr"],
        sample_weight_val=ds["w_val"],
        warm_start_model=None,
    )
    dir_val_proba = direction_model.predict_proba(ds["X_val"])[:, 1]
    dir_thr, dir_score, dir_val_acc, dir_val_bal, dir_val_f1 = _tune_threshold(
        ds["y_val"]["direction"],
        dir_val_proba,
        np.arange(0.35, 0.71, 0.01, dtype=np.float32),
        weights=dict(candidate.get("direction_threshold_weights", {}) or {}),
    )
    dir_test_proba = direction_model.predict_proba(ds["X_test"])[:, 1]
    dir_test_pred = (dir_test_proba >= dir_thr).astype(np.int32)
    metrics["direction"] = {
        "accuracy": float(np.mean(dir_test_pred == ds["y_test"]["direction"])),
        "balanced_accuracy": float(_balanced_accuracy(ds["y_test"]["direction"], dir_test_pred)),
        "f1": float(_f1(ds["y_test"]["direction"], dir_test_pred)),
        "threshold": float(dir_thr),
        "val_score": float(dir_score),
        "val_accuracy": float(dir_val_acc),
        "val_balanced_accuracy": float(dir_val_bal),
        "val_f1": float(dir_val_f1),
        "raw_scale_pos_weight": float(dir_raw_spw),
        "effective_scale_pos_weight": float(eff),
        "by_segment": _segment_classification_metrics(ds["y_test"]["direction"], dir_test_pred, test_symbol_type),
        "importance_agg": _aggregate_flat_importance(direction_model, feature_columns),
    }

    # SPIKE
    spike_params = dict(base_params["spike"])
    spike_params["objective"] = "binary:logistic"
    spike_params["eval_metric"] = XGB_TRAINING_CONFIG.get("classifier_eval_metric", "aucpr")
    spike_cw_cfg = dict(candidate.get("spike_class_weight", {}) or {})
    use_spike_cw = bool(spike_cw_cfg.get("enabled", True))
    spike_raw_spw = float(trainer._compute_scale_pos_weight(ds["y_tr"]["spike"]))
    if use_spike_cw and float(np.mean(ds["y_tr"]["spike"])) > 0.0:
        cap = float(spike_cw_cfg.get("cap", XGB_TRAINING_CONFIG.get("spike_scale_pos_weight_cap", 8.0)))
        min_apply = float(spike_cw_cfg.get("min_apply", XGB_TRAINING_CONFIG.get("spike_scale_pos_weight_min_apply", 1.05)))
        spike_eff = min(spike_raw_spw, cap)
        if spike_eff >= min_apply:
            spike_params["scale_pos_weight"] = spike_eff
    else:
        spike_params.pop("scale_pos_weight", None)
        spike_eff = 1.0
    spike_model = xgb.XGBClassifier(
        **spike_params,
        early_stopping_rounds=int(XGB_TRAINING_CONFIG.get("spike_early_stopping_rounds", XGB_TRAINING_CONFIG.get("early_stopping_rounds", 120))),
    )
    spike_model = trainer._train_with_early_stopping(
        model=spike_model,
        X_train=ds["X_tr_spike"],
        y_train=ds["y_tr"]["spike"],
        X_val=ds["X_val_spike"],
        y_val=ds["y_val"]["spike"],
        model_name="SPIKE",
        sample_weight_train=ds["w_tr"],
        sample_weight_val=ds["w_val"],
        warm_start_model=None,
    )
    spike_val_proba = spike_model.predict_proba(ds["X_val_spike"])[:, 1]
    spike_thr, spike_score, spike_val_acc, spike_val_bal, spike_val_f1 = _tune_threshold(
        ds["y_val"]["spike"],
        spike_val_proba,
        np.arange(0.20, 0.81, 0.02, dtype=np.float32),
        weights=dict(candidate.get("spike_threshold_weights", {}) or {}),
    )
    spike_test_proba = spike_model.predict_proba(ds["X_test_spike"])[:, 1]
    spike_test_pred = (spike_test_proba >= spike_thr).astype(np.int32)
    metrics["spike"] = {
        "accuracy": float(np.mean(spike_test_pred == ds["y_test"]["spike"])),
        "balanced_accuracy": float(_balanced_accuracy(ds["y_test"]["spike"], spike_test_pred)),
        "f1": float(_f1(ds["y_test"]["spike"], spike_test_pred)),
        "threshold": float(spike_thr),
        "val_score": float(spike_score),
        "val_accuracy": float(spike_val_acc),
        "val_balanced_accuracy": float(spike_val_bal),
        "val_f1": float(spike_val_f1),
        "raw_scale_pos_weight": float(spike_raw_spw),
        "effective_scale_pos_weight": float(spike_eff),
        "by_segment": _segment_classification_metrics(ds["y_test"]["spike"], spike_test_pred, test_symbol_type),
        "importance_agg": _aggregate_flat_importance(spike_model, feature_columns),
    }

    agg = {f: 0.0 for f in feature_columns}
    model_weights = {
        "gain": 0.20,
        "stop": 0.20,
        "direction": 0.35,
        "spike": 0.25,
    }
    for model_key, weight in model_weights.items():
        imp_key = metrics[model_key]["importance_agg"]
        for feat, val in imp_key.items():
            agg[str(feat)] = agg.get(str(feat), 0.0) + float(weight) * float(val)
    metrics["aggregate_feature_importance"] = agg
    return metrics


def _top_bottom_importance(aggregate_feature_importance: Dict[str, float], n: int = 10) -> Dict[str, List[Tuple[str, float]]]:
    items = sorted(
        [(str(k), float(v)) for k, v in (aggregate_feature_importance or {}).items()],
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "top": items[:n],
        "bottom": list(reversed(items[-n:])),
    }


def _delta_from_baseline(baseline: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "gain_rmse_delta": float(current["gain"]["rmse"] - baseline["gain"]["rmse"]),
        "gain_mae_delta": float(current["gain"]["mae"] - baseline["gain"]["mae"]),
        "stop_rmse_delta": float(current["stop"]["rmse"] - baseline["stop"]["rmse"]),
        "stop_mae_delta": float(current["stop"]["mae"] - baseline["stop"]["mae"]),
        "direction_accuracy_delta": float(current["direction"]["accuracy"] - baseline["direction"]["accuracy"]),
        "direction_balanced_accuracy_delta": float(current["direction"]["balanced_accuracy"] - baseline["direction"]["balanced_accuracy"]),
        "direction_f1_delta": float(current["direction"]["f1"] - baseline["direction"]["f1"]),
        "spike_accuracy_delta": float(current["spike"]["accuracy"] - baseline["spike"]["accuracy"]),
        "spike_balanced_accuracy_delta": float(current["spike"]["balanced_accuracy"] - baseline["spike"]["balanced_accuracy"]),
        "spike_f1_delta": float(current["spike"]["f1"] - baseline["spike"]["f1"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="All-model smoke comparison: baseline vs reduced vs tuned.")
    parser.add_argument("--profile", type=str, default="LAST_180D (Recommended)")
    parser.add_argument("--data-source", type=str, default="INTRADAY", choices=["INTRADAY", "EOD", "HYBRID", "AUTO"])
    parser.add_argument("--quick-train", type=int, default=4000)
    parser.add_argument("--quick-val", type=int, default=2000)
    parser.add_argument("--quick-test", type=int, default=2000)
    parser.add_argument("--output-prefix", type=str, default="all_model_smoke")
    parser.add_argument("--disable-underfit-retrain", action="store_true", default=True)
    parser.add_argument("--min-best-gain", type=int, default=0)
    parser.add_argument("--min-best-stop", type=int, default=0)
    parser.add_argument("--min-best-direction", type=int, default=0)
    parser.add_argument("--min-best-spike", type=int, default=0)
    parser.add_argument("--feed-snapshot-jsonl", type=str, default="")
    parser.add_argument("--with-feed-quality-features", action="store_true")
    parser.add_argument("--only-baseline", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    if bool(args.disable_underfit_retrain):
        XGB_TRAINING_CONFIG["underfit_retrain_on_trainval"] = False
    mbm = dict(XGB_TRAINING_CONFIG.get("min_best_iteration_by_model", {}) or {})
    mbm["gain"] = int(args.min_best_gain)
    mbm["stop"] = int(args.min_best_stop)
    mbm["direction"] = int(args.min_best_direction)
    mbm["spike"] = int(args.min_best_spike)
    XGB_TRAINING_CONFIG["min_best_iteration_by_model"] = mbm
    base_trainer = XGBTrainer()
    feed_quality_df: Optional[pl.DataFrame] = None
    if bool(args.with_feed_quality_features) and str(args.feed_snapshot_jsonl or "").strip():
        feed_quality_df = _load_feed_quality_features(str(args.feed_snapshot_jsonl).strip())
        if feed_quality_df is not None and not feed_quality_df.is_empty():
            extras = [c for c in FEED_QUALITY_FEATURE_COLUMNS if c not in base_trainer.feature_columns]
            if extras:
                base_trainer.feature_columns = [str(c) for c in base_trainer.feature_columns] + extras
                logger.info(f"Feed-quality features enabled: +{len(extras)} -> total={len(base_trainer.feature_columns)}")
    prepared = _prepare_base_frame(
        trainer=base_trainer,
        profile=str(args.profile),
        data_source=str(args.data_source),
        feed_quality_df=feed_quality_df,
    )
    feature_specs = _candidate_specs(base_trainer.feature_columns)
    if bool(args.only_baseline):
        feature_specs = [feature_specs[0]]
    baseline_agg_importance: Dict[str, float] = {}
    results: List[Dict[str, Any]] = []

    for spec in feature_specs:
        trainer = XGBTrainer()
        full_features = [str(c) for c in trainer.feature_columns]
        if bool(args.with_feed_quality_features) and feed_quality_df is not None and not feed_quality_df.is_empty():
            extras = [c for c in FEED_QUALITY_FEATURE_COLUMNS if c not in full_features]
            full_features = full_features + extras
        prune_debug: Dict[str, Any] = {
            "known_dead_removed": [],
            "bottom_noise_removed": [],
            "full_feature_count": int(len(full_features)),
            "reduced_feature_count": int(len(full_features)),
        }
        if bool(spec.get("prune_from_baseline")):
            reduced_features, prune_debug = _resolve_reduced_features(
                full_features=full_features,
                baseline_aggregate_importance=baseline_agg_importance,
                bottom_prune_count=int(spec.get("bottom_prune_count", 0)),
            )
            trainer.feature_columns = reduced_features
        else:
            trainer.feature_columns = list(full_features)

        ds_full = _build_dataset_from_prepared_frame(
            trainer=trainer,
            prepared=prepared,
            profile=str(args.profile),
        )
        ds = _sample_dataset(
            ds_full,
            {
                "train": int(args.quick_train),
                "val": int(args.quick_val),
                "test": int(args.quick_test),
            },
        )

        logger.info(
            f"[{args.data_source}] {spec['name']}: features={len(trainer.feature_columns)} "
            f"train={len(ds['X_tr'])} val={len(ds['X_val'])} test={len(ds['X_test'])}"
        )
        metrics = _train_all_models(trainer=trainer, ds=ds, candidate=spec)
        if not baseline_agg_importance:
            baseline_agg_importance = dict(metrics.get("aggregate_feature_importance", {}) or {})

        result = {
            "name": str(spec["name"]),
            "feature_count": int(len(trainer.feature_columns)),
            "feature_columns": [str(c) for c in trainer.feature_columns],
            "prune_debug": prune_debug,
            "metrics": metrics,
            "importance_summary": _top_bottom_importance(metrics.get("aggregate_feature_importance", {}), n=10),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        if results:
            result["delta_vs_baseline"] = _delta_from_baseline(results[0]["metrics"], metrics)
        else:
            result["delta_vs_baseline"] = None
        results.append(result)

    payload = {
        "summary": {
            "profile": str(args.profile),
            "data_source": str(args.data_source),
            "quick_train": int(args.quick_train),
            "quick_val": int(args.quick_val),
            "quick_test": int(args.quick_test),
            "underfit_retrain_on_trainval": bool(XGB_TRAINING_CONFIG.get("underfit_retrain_on_trainval", True)),
            "min_best_iteration_by_model": dict(XGB_TRAINING_CONFIG.get("min_best_iteration_by_model", {}) or {}),
            "with_feed_quality_features": bool(args.with_feed_quality_features),
            "feed_snapshot_jsonl": str(args.feed_snapshot_jsonl or ""),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "results": results,
    }

    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()
    out_full = out_dir / f"{args.output_prefix}_{str(args.data_source).lower()}_{ts}.json"
    out_latest = out_dir / f"{args.output_prefix}_{str(args.data_source).lower()}_latest.json"
    with open(out_full, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(payload), f, indent=2)
    with open(out_latest, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(payload), f, indent=2)

    logger.info(f"Saved full results: {out_full}")
    logger.info(f"Saved latest results: {out_latest}")
    if results:
        baseline = results[0]
        logger.info(
            f"BASELINE {baseline['name']}: gain_rmse={baseline['metrics']['gain']['rmse']:.4f} "
            f"stop_rmse={baseline['metrics']['stop']['rmse']:.4f} "
            f"dir_bal={baseline['metrics']['direction']['balanced_accuracy']:.4f} "
            f"spike_bal={baseline['metrics']['spike']['balanced_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
