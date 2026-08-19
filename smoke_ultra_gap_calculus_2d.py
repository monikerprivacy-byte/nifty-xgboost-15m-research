#!/usr/bin/env python3
"""
Evaluation-only smoke test for recent 2-session gap stress on 15m ultra-hybrid.

What it does:
- Segments: INTRADAY_INDEX_15M, INTRADAY_STOCKS_15M
- Baseline: current saved ultra-hybrid heads
- Challenger: direction+spike retrained with GAP% + calculus features
- Holdout: latest N session dates (default 2)
- Gain/Stop heads stay baseline for apples-to-apples class behavior check

This script does NOT deploy models.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

from data_engine import DataEngine
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    THRESH_OBJECTIVE,
    ULTRA_DIR,
    apply_intraday_quality_filter,
    build_pair_frame,
    choose_threshold,
    ensure_feature_cols,
    load_segment_meta,
    load_raw_rows,
    resolve_spike_min_return_pct,
    segment_source,
)
from tune_direction_spike_sandbox import _augment_with_calculus_features
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
GAP_BASE_FEATURES = [
    "gap_open_prev_close_pct",
    "gap_open_prev_close_abs_pct",
    "gap_open_prev_close_dir",
]
CALCULUS_BASE_FEATURES = [
    "underlying_velocity_3",
    "underlying_acceleration_3",
    "reversal_impulse_5",
    "sign_flip_count_5",
]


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


def _append_unique(base: List[str], extras: Sequence[str]) -> List[str]:
    out = list(base)
    for c in extras:
        k = str(c).strip()
        if k and k not in out:
            out.append(k)
    return out


def _segment_feature_cols(seg_dir: Path) -> List[str]:
    path = seg_dir / "feature_columns.pkl"
    if not path.exists():
        raise RuntimeError(f"Missing feature columns: {path}")
    cols = [str(c) for c in list(joblib.load(path) or []) if str(c).strip()]
    if not cols:
        raise RuntimeError(f"Empty feature columns: {path}")
    return cols


def _challenger_feature_cols(old_cols: List[str]) -> List[str]:
    out = list(old_cols)
    for side in ("ce", "pe"):
        for base in GAP_BASE_FEATURES + CALCULUS_BASE_FEATURES:
            col = f"{side}_{base}"
            if col not in out:
                out.append(col)
    return out


def _pair_base_features() -> List[str]:
    base = list(DataEngine().get_feature_columns())
    return _append_unique(base, GAP_BASE_FEATURES + CALCULUS_BASE_FEATURES)


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _class_bundle(y_dir: np.ndarray, pred_dir: np.ndarray, y_spk: np.ndarray, pred_spk: np.ndarray) -> Dict[str, float]:
    d_bal = float(balanced_accuracy_score(y_dir, pred_dir))
    d_f1 = float(f1_score(y_dir, pred_dir, zero_division=0))
    p_bal = float(balanced_accuracy_score(y_spk, pred_spk))
    p_f1 = float(f1_score(y_spk, pred_spk, zero_division=0))
    class_score = 0.5 * ((0.7 * d_bal + 0.3 * d_f1) + (0.65 * p_bal + 0.35 * p_f1))
    return {
        "direction_balanced_accuracy": d_bal,
        "direction_f1": d_f1,
        "spike_balanced_accuracy": p_bal,
        "spike_f1": p_f1,
        "class_score": float(class_score),
    }


def _conservative_params(base_params: Dict[str, Any], head_name: str) -> Dict[str, Any]:
    p = copy.deepcopy(base_params or {})
    p.pop("early_stopping_rounds", None)
    p.setdefault("n_estimators", 1080)
    p.setdefault("learning_rate", 0.02)
    p.setdefault("max_depth", 3)
    p.setdefault("min_child_weight", 8)
    p.setdefault("subsample", 0.9)
    p.setdefault("colsample_bytree", 0.8)
    p.setdefault("reg_alpha", 0.5)
    p.setdefault("reg_lambda", 3.0)
    p.setdefault("gamma", 0.1)

    p["learning_rate"] = max(0.006, float(p["learning_rate"]) * 0.80)
    p["n_estimators"] = int(min(2200, max(400, round(float(p["n_estimators"]) * 1.20))))
    p["min_child_weight"] = int(max(3, int(p["min_child_weight"]) + 1))
    p["reg_lambda"] = float(float(p["reg_lambda"]) + 0.6)
    p["gamma"] = float(float(p["gamma"]) + 0.05)

    if str(head_name).lower() == "spike":
        p["n_estimators"] = int(min(2400, max(500, round(float(p["n_estimators"]) * 1.08))))
        p["min_child_weight"] = int(max(4, int(p["min_child_weight"]) + 1))
    return p


def _effective_spw(raw_spw: float, head_name: str) -> float:
    alpha = 0.65 if str(head_name).lower() == "direction" else 0.75
    cap = 3.5 if str(head_name).lower() == "direction" else 6.0
    eff = 1.0 + max(0.0, raw_spw - 1.0) * alpha
    return float(min(cap, eff))


def _train_binary_head(
    head_name: str,
    base_params: Dict[str, Any],
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df[y_col].to_numpy().astype(np.int32)
    y_val = val_df[y_col].to_numpy().astype(np.int32)
    y_test = test_df[y_col].to_numpy().astype(np.int32)

    params = _conservative_params(base_params, head_name=head_name)
    params["objective"] = "binary:logistic"
    params["eval_metric"] = "logloss"
    params.setdefault("n_jobs", 6)
    params.setdefault("random_state", 42)
    params.setdefault("tree_method", "hist")

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    raw_spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
    eff_spw = _effective_spw(raw_spw, head_name=head_name)
    if eff_spw >= 1.05:
        params["scale_pos_weight"] = eff_spw
    else:
        params.pop("scale_pos_weight", None)

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    grid = (
        np.arange(0.35, 0.81, 0.01, dtype=np.float32)
        if str(head_name).lower() == "direction"
        else np.arange(0.20, 0.91, 0.01, dtype=np.float32)
    )
    val_proba = model.predict_proba(X_val)[:, 1]
    thr, val_acc, val_bal, val_obj = choose_threshold(
        y_true=y_val,
        proba=val_proba,
        grid=grid,
        objective=THRESH_OBJECTIVE,
    )

    train_pred = (model.predict_proba(X_train)[:, 1] >= thr).astype(np.int32)
    val_pred = (val_proba >= thr).astype(np.int32)
    test_pred = (model.predict_proba(X_test)[:, 1] >= thr).astype(np.int32)
    metrics = {
        "threshold": float(thr),
        "threshold_objective": str(THRESH_OBJECTIVE),
        "params_effective": copy.deepcopy(params),
        "raw_scale_pos_weight": float(raw_spw),
        "effective_scale_pos_weight": float(eff_spw),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "train_balanced_accuracy": float(balanced_accuracy_score(y_train, train_pred)),
        "train_f1": float(f1_score(y_train, train_pred, zero_division=0)),
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_f1": float(f1_score(y_val, val_pred, zero_division=0)),
        "val_threshold_objective_score": float(val_obj),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
    }
    metrics["train_minus_val_balanced_accuracy"] = float(
        metrics["train_balanced_accuracy"] - metrics["val_balanced_accuracy"]
    )
    return model, float(thr), metrics


def _train_reg_head(
    head_name: str,
    base_params: Dict[str, Any],
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
) -> Tuple[xgb.XGBRegressor, Dict[str, Any]]:
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df[y_col].to_numpy().astype(np.float32)
    y_val = val_df[y_col].to_numpy().astype(np.float32)
    y_test = test_df[y_col].to_numpy().astype(np.float32)

    params = _conservative_params(base_params, head_name=head_name)
    params["objective"] = "reg:squarederror"
    params["eval_metric"] = "rmse"
    params.setdefault("n_jobs", 6)
    params.setdefault("random_state", 42)
    params.setdefault("tree_method", "hist")
    params.pop("scale_pos_weight", None)

    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)
    pred_test = model.predict(X_test)
    m_train = _reg_metrics(y_train, pred_train)
    m_val = _reg_metrics(y_val, pred_val)
    m_test = _reg_metrics(y_test, pred_test)
    metrics = {
        "params_effective": copy.deepcopy(params),
        "train_rmse": float(m_train["rmse"]),
        "train_mae": float(m_train["mae"]),
        "val_rmse": float(m_val["rmse"]),
        "val_mae": float(m_val["mae"]),
        "test_rmse": float(m_test["rmse"]),
        "test_mae": float(m_test["mae"]),
        "train_minus_val_rmse": float(m_train["rmse"] - m_val["rmse"]),
    }
    return model, metrics


def _prune_added_features(
    old_feature_cols: List[str],
    new_feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    base_params: Dict[str, Any],
) -> Tuple[List[str], Dict[str, Any]]:
    added = [c for c in new_feature_cols if c not in old_feature_cols]
    if not added:
        return list(new_feature_cols), {
            "enabled": False,
            "reason": "no_added_features",
            "initial_feature_count": int(len(new_feature_cols)),
            "final_feature_count": int(len(new_feature_cols)),
            "added_initial": 0,
            "added_kept": 0,
            "added_dropped": [],
        }

    X_train = train_df.select(new_feature_cols).to_numpy().astype(np.float32)
    y_train = train_df["y_direction"].to_numpy().astype(np.int32)
    X_val = val_df.select(new_feature_cols).to_numpy().astype(np.float32)
    y_val = val_df["y_direction"].to_numpy().astype(np.int32)

    p = _conservative_params(base_params, head_name="direction")
    p["n_estimators"] = int(min(900, max(300, int(p.get("n_estimators", 600)))))
    p["learning_rate"] = float(max(0.01, float(p.get("learning_rate", 0.03))))
    p["objective"] = "binary:logistic"
    p["eval_metric"] = "logloss"
    p.setdefault("n_jobs", 6)
    p.setdefault("random_state", 42)
    p.setdefault("tree_method", "hist")

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    raw_spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
    eff_spw = _effective_spw(raw_spw, head_name="direction")
    if eff_spw >= 1.05:
        p["scale_pos_weight"] = eff_spw
    else:
        p.pop("scale_pos_weight", None)

    mdl = xgb.XGBClassifier(**p)
    mdl.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    imp = np.asarray(mdl.feature_importances_, dtype=np.float64)
    if imp.size != len(new_feature_cols):
        return list(new_feature_cols), {
            "enabled": False,
            "reason": "importance_shape_mismatch",
            "initial_feature_count": int(len(new_feature_cols)),
            "final_feature_count": int(len(new_feature_cols)),
            "added_initial": int(len(added)),
            "added_kept": int(len(added)),
            "added_dropped": [],
        }

    imp_map = {c: float(v) for c, v in zip(new_feature_cols, imp)}
    added_imp = [(c, float(imp_map.get(c, 0.0))) for c in added]
    added_nonzero = [c for c, v in added_imp if v > 0.0]

    # Keep all old features. Prune only added features with zero pilot importance.
    keep_added = list(added_nonzero)
    if len(keep_added) < min(4, len(added)):
        # Safety: keep top-k added features to avoid accidental underfit.
        k = min(max(4, len(added_nonzero)), len(added))
        keep_added = [c for c, _ in sorted(added_imp, key=lambda x: x[1], reverse=True)[:k]]

    final_cols = list(old_feature_cols) + [c for c in keep_added if c not in old_feature_cols]
    dropped = [c for c in added if c not in keep_added]
    return final_cols, {
        "enabled": True,
        "reason": "pilot_zero_importance_prune_on_added_only",
        "initial_feature_count": int(len(new_feature_cols)),
        "final_feature_count": int(len(final_cols)),
        "added_initial": int(len(added)),
        "added_kept": int(len(keep_added)),
        "added_dropped": dropped,
        "added_importance": {c: float(v) for c, v in sorted(added_imp, key=lambda x: x[1], reverse=True)},
    }


def _evaluate_mixed(
    seg_dir: Path,
    test_df: pl.DataFrame,
    old_feature_cols: List[str],
    new_feature_cols: List[str],
    direction_model: xgb.XGBClassifier,
    direction_thr: float,
    spike_model: xgb.XGBClassifier,
    spike_thr: float,
    gain_model: xgb.XGBRegressor | None,
    stop_model: xgb.XGBRegressor | None,
) -> Dict[str, Any]:
    old_df = ensure_feature_cols(test_df, old_feature_cols)
    new_df = ensure_feature_cols(test_df, new_feature_cols)
    X_old = old_df.select(old_feature_cols).to_numpy().astype(np.float32)
    X_new = new_df.select(new_feature_cols).to_numpy().astype(np.float32)

    y_dir = test_df["y_direction"].to_numpy().astype(np.int32)
    y_spk = test_df["y_spike"].to_numpy().astype(np.int32)
    y_gain = test_df["y_gain"].to_numpy().astype(np.float32)
    y_stop = test_df["y_stop"].to_numpy().astype(np.float32)

    if gain_model is None:
        mdl_gain = xgb.XGBRegressor()
        mdl_gain.load_model(str(seg_dir / "gain_model.json"))
        pred_gain = mdl_gain.predict(X_old)
    else:
        pred_gain = gain_model.predict(X_new)

    if stop_model is None:
        mdl_stop = xgb.XGBRegressor()
        mdl_stop.load_model(str(seg_dir / "stop_model.json"))
        pred_stop = mdl_stop.predict(X_old)
    else:
        pred_stop = stop_model.predict(X_new)

    pred_dir = (direction_model.predict_proba(X_new)[:, 1] >= float(direction_thr)).astype(np.int32)
    pred_spk = (spike_model.predict_proba(X_new)[:, 1] >= float(spike_thr)).astype(np.int32)

    cls = _class_bundle(y_dir, pred_dir, y_spk, pred_spk)
    g = _reg_metrics(y_gain, pred_gain)
    s = _reg_metrics(y_stop, pred_stop)
    return {
        **cls,
        "gain_rmse": float(g["rmse"]),
        "gain_mae": float(g["mae"]),
        "stop_rmse": float(s["rmse"]),
        "stop_mae": float(s["mae"]),
        "combined_rmse": float(g["rmse"] + s["rmse"]),
        "combined_mae": float(g["mae"] + s["mae"]),
    }


def _daily_delta_view(
    seg_dir: Path,
    test_df: pl.DataFrame,
    old_feature_cols: List[str],
    new_feature_cols: List[str],
    old_dir_thr: float,
    old_spike_thr: float,
    direction_model_new: xgb.XGBClassifier,
    direction_thr_new: float,
    spike_model_new: xgb.XGBClassifier,
    spike_thr_new: float,
) -> List[Dict[str, Any]]:
    old_df_all = ensure_feature_cols(test_df, old_feature_cols)
    new_df_all = ensure_feature_cols(test_df, new_feature_cols)

    mdl_dir_old = xgb.XGBClassifier()
    mdl_dir_old.load_model(str(seg_dir / "direction_model.json"))
    mdl_spk_old = xgb.XGBClassifier()
    mdl_spk_old.load_model(str(seg_dir / "spike_model.json"))

    out: List[Dict[str, Any]] = []
    for d in sorted(set(test_df["_session_date"].to_list())):
        mask = test_df["_session_date"] == d
        sub = test_df.filter(mask)
        if sub.is_empty():
            continue

        sub_old = old_df_all.filter(mask)
        sub_new = new_df_all.filter(mask)
        X_old = sub_old.select(old_feature_cols).to_numpy().astype(np.float32)
        X_new = sub_new.select(new_feature_cols).to_numpy().astype(np.float32)

        y_dir = sub["y_direction"].to_numpy().astype(np.int32)
        y_spk = sub["y_spike"].to_numpy().astype(np.int32)

        pred_dir_old = (mdl_dir_old.predict_proba(X_old)[:, 1] >= float(old_dir_thr)).astype(np.int32)
        pred_spk_old = (mdl_spk_old.predict_proba(X_old)[:, 1] >= float(old_spike_thr)).astype(np.int32)
        pred_dir_new = (direction_model_new.predict_proba(X_new)[:, 1] >= float(direction_thr_new)).astype(np.int32)
        pred_spk_new = (spike_model_new.predict_proba(X_new)[:, 1] >= float(spike_thr_new)).astype(np.int32)

        b = _class_bundle(y_dir, pred_dir_old, y_spk, pred_spk_old)
        a = _class_bundle(y_dir, pred_dir_new, y_spk, pred_spk_new)
        out.append(
            {
                "date": str(d),
                "rows": int(len(sub)),
                "baseline": b,
                "challenger": a,
                "delta": {
                    "class_score": float(a["class_score"] - b["class_score"]),
                    "direction_balanced_accuracy": float(
                        a["direction_balanced_accuracy"] - b["direction_balanced_accuracy"]
                    ),
                    "spike_balanced_accuracy": float(
                        a["spike_balanced_accuracy"] - b["spike_balanced_accuracy"]
                    ),
                },
            }
        )
    return out


def _gap_stats(test_df: pl.DataFrame) -> Dict[str, Any]:
    if test_df.is_empty():
        return {"rows": 0}
    if "ce_gap_open_prev_close_pct" not in test_df.columns or "pe_gap_open_prev_close_pct" not in test_df.columns:
        return {"rows": int(len(test_df)), "available": False}
    tmp = test_df.with_columns(
        (((pl.col("ce_gap_open_prev_close_pct") + pl.col("pe_gap_open_prev_close_pct")) / 2.0).alias("_gap_avg_pct"))
    )
    rows = int(len(tmp))
    neg_share = float(tmp.select((pl.col("_gap_avg_pct") < 0.0).cast(pl.Float64).mean()).item() or 0.0)
    per_date = (
        tmp.group_by("_session_date")
        .agg(
            [
                pl.count().alias("rows"),
                pl.mean("_gap_avg_pct").alias("mean_gap_pct"),
                pl.median("_gap_avg_pct").alias("median_gap_pct"),
                (pl.col("_gap_avg_pct") < 0.0).cast(pl.Float64).mean().alias("neg_share"),
            ]
        )
        .sort("_session_date")
    )
    return {
        "rows": rows,
        "available": True,
        "mean_gap_pct": float(tmp.select(pl.mean("_gap_avg_pct")).item() or 0.0),
        "median_gap_pct": float(tmp.select(pl.median("_gap_avg_pct")).item() or 0.0),
        "min_gap_pct": float(tmp.select(pl.min("_gap_avg_pct")).item() or 0.0),
        "max_gap_pct": float(tmp.select(pl.max("_gap_avg_pct")).item() or 0.0),
        "neg_share": neg_share,
        "per_date": [
            {
                "date": str(r[0]),
                "rows": int(r[1]),
                "mean_gap_pct": float(r[2] if r[2] is not None else 0.0),
                "median_gap_pct": float(r[3] if r[3] is not None else 0.0),
                "neg_share": float(r[4] if r[4] is not None else 0.0),
            }
            for r in per_date.rows()
        ],
    }


def _build_segment_dataset(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src = segment_source(seg_key, seg_meta)
    if not src.startswith("INTRA"):
        raise RuntimeError(f"{seg_key}: only intraday supported in this smoke script, got source={src}")

    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    if not symbols:
        raise RuntimeError(f"{seg_key}: no symbols configured")

    old_feature_cols = _segment_feature_cols(seg_dir)
    new_feature_cols = _challenger_feature_cols(old_feature_cols)

    intraday_table = intraday_research_table()
    df_raw = load_raw_rows(intraday_table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: raw frame empty")

    df_raw = _augment_with_calculus_features(df_raw)
    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: engineered frame empty")

    time_col = (
        "ts"
        if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item()))
        else "date"
    )
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
        src,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.2)),
    )
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)

    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=_pair_base_features(),
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    if df_pair.is_empty():
        raise RuntimeError(f"{seg_key}: pair frame empty")

    df_pair = ensure_feature_cols(df_pair, new_feature_cols)
    if time_col == "ts":
        df_pair = df_pair.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).dt.date().alias("_session_date"))
    else:
        df_pair = df_pair.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("_session_date"))
    df_pair = df_pair.sort(time_col)

    unique_dates = sorted(set(df_pair["_session_date"].to_list()))
    if len(unique_dates) < max(holdout_days + 2, 6):
        raise RuntimeError(
            f"{seg_key}: not enough unique dates for robust holdout. found={len(unique_dates)}, need>={max(holdout_days + 2, 6)}"
        )

    holdout_dates = unique_dates[-int(holdout_days) :]
    holdout_start = holdout_dates[0]
    train_pool = df_pair.filter(pl.col("_session_date") < pl.lit(holdout_start)).sort(time_col)
    test_df = df_pair.filter(pl.col("_session_date").is_in(holdout_dates)).sort(time_col)
    if train_pool.is_empty() or test_df.is_empty():
        raise RuntimeError(f"{seg_key}: invalid train/test after holdout split")

    n = len(train_pool)
    i = int(n * 0.80)
    train_df = train_pool.slice(0, max(1, i))
    val_df = train_pool.slice(max(1, i), max(1, n - max(1, i)))
    if train_df.is_empty() or val_df.is_empty():
        raise RuntimeError(f"{seg_key}: invalid train/val split on pre-holdout pool")

    old_meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    old_direction_thr = float(
        (old_meta.get("segment_thresholds", {}) or {}).get(
            "direction", (old_meta.get("best", {}) or {}).get("threshold", 0.5)
        )
    )
    old_spike_thr = float(
        (old_meta.get("segment_thresholds", {}) or {}).get(
            "spike", (old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)
        )
    )

    return {
        "seg_dir": seg_dir,
        "seg_meta": seg_meta,
        "time_col": time_col,
        "symbols": symbols,
        "old_feature_cols": old_feature_cols,
        "new_feature_cols": new_feature_cols,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "holdout_dates": [str(d) for d in holdout_dates],
        "old_thresholds": {"direction": old_direction_thr, "spike": old_spike_thr},
        "rows": {
            "raw": int(len(df_raw)),
            "pair_total": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }


def _decision(before: Dict[str, Any], after: Dict[str, Any], dir_metrics: Dict[str, Any], spk_metrics: Dict[str, Any]) -> Dict[str, Any]:
    d_class = float(after["class_score"] - before["class_score"])
    d_dir = float(after["direction_balanced_accuracy"] - before["direction_balanced_accuracy"])
    d_spk = float(after["spike_balanced_accuracy"] - before["spike_balanced_accuracy"])
    d_rmse = float(after["combined_rmse"] - before["combined_rmse"])

    underfit_flag = bool(
        (float(dir_metrics.get("train_balanced_accuracy", 0.0)) < 0.52 and float(dir_metrics.get("val_balanced_accuracy", 0.0)) < 0.52)
        or (float(spk_metrics.get("train_balanced_accuracy", 0.0)) < 0.52 and float(spk_metrics.get("val_balanced_accuracy", 0.0)) < 0.52)
    )
    overfit_flag = bool(
        abs(float(dir_metrics.get("train_minus_val_balanced_accuracy", 0.0))) > 0.15
        or abs(float(spk_metrics.get("train_minus_val_balanced_accuracy", 0.0))) > 0.15
    )

    deploy_candidate = bool(
        (d_class >= 0.0)
        and (d_dir >= 0.0)
        and (d_spk >= -0.01)
        and (d_rmse <= 0.15)
        and (not underfit_flag)
    )
    reason = (
        f"class_delta={d_class:+.4f}, dir_bal_delta={d_dir:+.4f}, "
        f"spike_bal_delta={d_spk:+.4f}, rmse_delta={d_rmse:+.4f}, "
        f"underfit={underfit_flag}, overfit={overfit_flag}"
    )
    return {
        "deploy_candidate": deploy_candidate,
        "reason": reason,
        "delta": {
            "class_score": d_class,
            "direction_balanced_accuracy": d_dir,
            "spike_balanced_accuracy": d_spk,
            "combined_rmse": d_rmse,
        },
        "underfit_flag": underfit_flag,
        "overfit_flag": overfit_flag,
    }


def run_smoke(holdout_days: int) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "evaluation_only_no_deploy",
        "scope": list(SEGMENTS),
        "holdout_days": int(holdout_days),
        "segments": {},
        "recommendation": {},
    }

    for seg_key in SEGMENTS:
        ds = _build_segment_dataset(seg_key=seg_key, holdout_days=holdout_days)
        base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
        if not base_params:
            raise RuntimeError(f"{seg_key}: missing current params in meta")

        pruned_feature_cols, prune_info = _prune_added_features(
            old_feature_cols=ds["old_feature_cols"],
            new_feature_cols=ds["new_feature_cols"],
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            base_params=base_params,
        )

        direction_model, dir_thr_new, dir_metrics = _train_binary_head(
            head_name="direction",
            base_params=base_params,
            feature_cols=pruned_feature_cols,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_direction",
        )
        spike_model, spk_thr_new, spk_metrics = _train_binary_head(
            head_name="spike",
            base_params=base_params,
            feature_cols=pruned_feature_cols,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_spike",
        )
        gain_model, gain_metrics = _train_reg_head(
            head_name="gain",
            base_params=base_params,
            feature_cols=pruned_feature_cols,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_gain",
        )
        stop_model, stop_metrics = _train_reg_head(
            head_name="stop",
            base_params=base_params,
            feature_cols=pruned_feature_cols,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_stop",
        )

        before = eval_head_models(
            test_df=ds["test_df"],
            feature_cols=ds["old_feature_cols"],
            seg_dir=ds["seg_dir"],
            direction_thr=float(ds["old_thresholds"]["direction"]),
            spike_thr=float(ds["old_thresholds"]["spike"]),
        )
        after = _evaluate_mixed(
            seg_dir=ds["seg_dir"],
            test_df=ds["test_df"],
            old_feature_cols=ds["old_feature_cols"],
            new_feature_cols=pruned_feature_cols,
            direction_model=direction_model,
            direction_thr=float(dir_thr_new),
            spike_model=spike_model,
            spike_thr=float(spk_thr_new),
            gain_model=gain_model,
            stop_model=stop_model,
        )
        decision = _decision(before=before, after=after, dir_metrics=dir_metrics, spk_metrics=spk_metrics)
        daily = _daily_delta_view(
            seg_dir=ds["seg_dir"],
            test_df=ds["test_df"],
            old_feature_cols=ds["old_feature_cols"],
            new_feature_cols=pruned_feature_cols,
            old_dir_thr=float(ds["old_thresholds"]["direction"]),
            old_spike_thr=float(ds["old_thresholds"]["spike"]),
            direction_model_new=direction_model,
            direction_thr_new=float(dir_thr_new),
            spike_model_new=spike_model,
            spike_thr_new=float(spk_thr_new),
        )

        report["segments"][seg_key] = {
            "symbols": ds["symbols"],
            "time_col": ds["time_col"],
            "holdout_dates": ds["holdout_dates"],
            "rows": ds["rows"],
            "feature_count_old": int(len(ds["old_feature_cols"])),
            "feature_count_new": int(len(pruned_feature_cols)),
            "added_segment_features": [c for c in pruned_feature_cols if c not in ds["old_feature_cols"]],
            "feature_pruning": prune_info,
            "thresholds": {
                "baseline_direction": float(ds["old_thresholds"]["direction"]),
                "baseline_spike": float(ds["old_thresholds"]["spike"]),
                "challenger_direction": float(dir_thr_new),
                "challenger_spike": float(spk_thr_new),
            },
            "gap_stats": _gap_stats(ds["test_df"]),
            "baseline": before,
            "challenger_mixed": after,
            "challenger_training": {
                "direction": dir_metrics,
                "spike": spk_metrics,
                "gain": gain_metrics,
                "stop": stop_metrics,
            },
            "daily_smoke": daily,
            "decision": decision,
        }
        report["recommendation"][seg_key] = {
            "deploy_candidate": bool(decision["deploy_candidate"]),
            "reason": str(decision["reason"]),
        }

    return report


def write_reports(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"ultra_gap_calculus_2d_smoke_{stamp}.json"
    out_md = LOGS_DIR / f"ultra_gap_calculus_2d_smoke_{stamp}.md"
    out_latest = LOGS_DIR / "ultra_gap_calculus_2d_smoke_latest.json"

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines: List[str] = [
        "# Ultra Gap+Calculus 2D Smoke (15m)",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- mode: {report.get('mode')}",
        f"- holdout_days: {report.get('holdout_days')}",
        "",
    ]
    for seg_key, seg in (report.get("segments", {}) or {}).items():
        b = seg.get("baseline", {}) or {}
        a = seg.get("challenger_mixed", {}) or {}
        d = (seg.get("decision", {}) or {}).get("delta", {}) or {}
        md_lines.extend(
            [
                f"## {seg_key}",
                f"- holdout_dates: {', '.join(seg.get('holdout_dates', []))}",
                f"- feature_count: {seg.get('feature_count_old')} -> {seg.get('feature_count_new')}",
                f"- baseline class_score: {float(b.get('class_score', 0.0)):.4f}",
                f"- challenger class_score: {float(a.get('class_score', 0.0)):.4f}",
                f"- delta class_score: {float(d.get('class_score', 0.0)):+.4f}",
                f"- delta direction_bal: {float(d.get('direction_balanced_accuracy', 0.0)):+.4f}",
                f"- delta spike_bal: {float(d.get('spike_balanced_accuracy', 0.0)):+.4f}",
                f"- delta combined_rmse: {float(d.get('combined_rmse', 0.0)):+.4f}",
                f"- deploy_candidate: {bool((seg.get('decision', {}) or {}).get('deploy_candidate', False))}",
                f"- reason: {(seg.get('decision', {}) or {}).get('reason', '')}",
                "",
            ]
        )
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")
    return out_json, out_md


def main() -> None:
    parser = argparse.ArgumentParser(description="2-session smoke test for gap% + calculus challenger on ultra 15m segments.")
    parser.add_argument("--holdout-days", type=int, default=2, help="Latest session dates for holdout smoke (default: 2).")
    args = parser.parse_args()

    report = run_smoke(holdout_days=max(1, int(args.holdout_days)))
    out_json, out_md = write_reports(report)
    print(f"ULTRA_GAP_CALCULUS_2D_SMOKE_JSON={out_json}")
    print(f"ULTRA_GAP_CALCULUS_2D_SMOKE_MD={out_md}")


if __name__ == "__main__":
    main()
