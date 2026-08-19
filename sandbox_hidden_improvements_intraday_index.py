#!/usr/bin/env python3
"""
Sandbox: Hidden improvements stack for INTRADAY_INDEX_15M.

Improvements tested:
1) Session regime features (OPEN/MIDDAY/CLOSE)
2) Micro confirmation layer (post-model direction calibration + allow mask)
3) Dynamic gain/stop scaling with intraday volatility ratio

Safety:
- Evaluation only
- No production artifact writes
- No DuckDB writes
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    mean_absolute_error,
    mean_squared_error,
)

from micro_alpha_integration_intraday_index import (
    SEG_KEY,
    _build_dataset,
)
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    THRESH_OBJECTIVE,
    choose_threshold,
    ensure_feature_cols,
)


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
MICRO_BEST_LATEST = LOGS_DIR / "micro_alpha_integration_intraday_index_latest.json"

REGIME_BASES = [
    "session_regime_open",
    "session_regime_midday",
    "session_regime_close",
    "session_regime_code",
]
VOL_RATIO_BASES = ["intraday_volatility_ratio"]
MICRO_BASES = ["idx1m_velocity_15_pct_per_min", "idx1m_cum_delta_15_norm"]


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


def _append_unique(base: Sequence[str], extras: Sequence[str]) -> List[str]:
    out: List[str] = list(base)
    for x in extras:
        s = str(x).strip()
        if s and s not in out:
            out.append(s)
    return out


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


def _side_cols(bases: Sequence[str]) -> List[str]:
    out: List[str] = []
    for side in ("ce", "pe"):
        for b in bases:
            out.append(f"{side}_{b}")
    return out


def _add_session_regime(df: pl.DataFrame, time_col: str) -> pl.DataFrame:
    if time_col not in df.columns:
        out = df
        for b in REGIME_BASES:
            out = out.with_columns(pl.lit(0.0).alias(b))
        for c in _side_cols(REGIME_BASES):
            out = out.with_columns(pl.lit(0.0).alias(c))
        return out

    if time_col == "ts":
        mod_expr = (pl.col("ts").dt.hour() * 60 + pl.col("ts").dt.minute()).alias("_minute_of_day")
        out = df.with_columns(mod_expr)
        cond_open = (pl.col("_minute_of_day") >= 9 * 60 + 15) & (pl.col("_minute_of_day") < 10 * 60 + 30)
        cond_mid = (pl.col("_minute_of_day") >= 10 * 60 + 30) & (pl.col("_minute_of_day") < 13 * 60 + 30)
        cond_close = (pl.col("_minute_of_day") >= 13 * 60 + 30) & (pl.col("_minute_of_day") <= 15 * 60 + 30)
    else:
        # Fallback if no intraday timestamp granularity is available.
        out = df
        cond_open = pl.lit(0)
        cond_mid = pl.lit(1)
        cond_close = pl.lit(0)

    out = out.with_columns(
        [
            pl.when(cond_open).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_open"),
            pl.when(cond_mid).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_midday"),
            pl.when(cond_close).then(pl.lit(1.0)).otherwise(pl.lit(0.0)).alias("session_regime_close"),
            pl.when(cond_open)
            .then(pl.lit(1.0))
            .when(cond_close)
            .then(pl.lit(-1.0))
            .otherwise(pl.lit(0.0))
            .alias("session_regime_code"),
        ]
    )
    out = out.with_columns(
        [
            pl.col("session_regime_open").alias("ce_session_regime_open"),
            pl.col("session_regime_midday").alias("ce_session_regime_midday"),
            pl.col("session_regime_close").alias("ce_session_regime_close"),
            pl.col("session_regime_code").alias("ce_session_regime_code"),
            pl.col("session_regime_open").alias("pe_session_regime_open"),
            pl.col("session_regime_midday").alias("pe_session_regime_midday"),
            pl.col("session_regime_close").alias("pe_session_regime_close"),
            pl.col("session_regime_code").alias("pe_session_regime_code"),
        ]
    )
    if "_minute_of_day" in out.columns:
        out = out.drop("_minute_of_day")
    return out


def _add_intraday_vol_ratio(df: pl.DataFrame, time_col: str) -> pl.DataFrame:
    if (
        "symbol" not in df.columns
        or "date" not in df.columns
        or time_col not in df.columns
        or "underlying_price" not in df.columns
    ):
        out = df.with_columns(pl.lit(1.0).alias("intraday_volatility_ratio"))
        out = out.with_columns(
            [
                pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
                pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
            ]
        )
        return out

    uniq = (
        df.select(
            [
                pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
                pl.col("date").cast(pl.Date, strict=False).alias("date"),
                pl.col(time_col),
                pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"),
            ]
        )
        .drop_nulls(["symbol", "date", time_col, "underlying_price"])
        .unique(subset=["symbol", "date", time_col], keep="last")
        .sort(["symbol", "date", time_col])
    )
    if uniq.is_empty():
        out = df.with_columns(pl.lit(1.0).alias("intraday_volatility_ratio"))
        out = out.with_columns(
            [
                pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
                pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
            ]
        )
        return out

    uniq = uniq.with_columns(
        (
            pl.col("underlying_price") / pl.col("underlying_price").shift(1).over(["symbol", "date"])
        ).log().fill_nan(0.0).fill_null(0.0).alias("_ret_log")
    )

    daily = (
        uniq.group_by(["symbol", "date"])
        .agg(pl.col("_ret_log").std().alias("daily_vol"))
        .sort(["symbol", "date"])
        .with_columns(pl.col("daily_vol").fill_null(0.0).fill_nan(0.0))
        .with_columns(
            pl.col("daily_vol")
            .shift(1)
            .rolling_mean(window_size=20)
            .over("symbol")
            .alias("daily_vol_20")
        )
        .with_columns(
            pl.when(pl.col("daily_vol_20") > 1e-9)
            .then(pl.col("daily_vol") / pl.col("daily_vol_20"))
            .otherwise(pl.lit(1.0))
            .alias("intraday_volatility_ratio")
        )
        .with_columns(
            pl.col("intraday_volatility_ratio")
            .fill_null(1.0)
            .fill_nan(1.0)
            .clip(0.6, 1.8)
        )
        .select(["symbol", "date", "intraday_volatility_ratio"])
    )

    out = df.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("date").cast(pl.Date, strict=False).alias("date"),
        ]
    ).join(daily, on=["symbol", "date"], how="left")

    out = out.with_columns(pl.col("intraday_volatility_ratio").fill_null(1.0).fill_nan(1.0).clip(0.6, 1.8))
    out = out.with_columns(
        [
            pl.col("intraday_volatility_ratio").alias("ce_intraday_volatility_ratio"),
            pl.col("intraday_volatility_ratio").alias("pe_intraday_volatility_ratio"),
        ]
    )
    return out


def _enrich_splits(ds: Dict[str, Any]) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    time_col = str(ds["time_col"])
    train_df = ds["train_df"].with_columns(pl.lit("train").alias("_split"))
    val_df = ds["val_df"].with_columns(pl.lit("val").alias("_split"))
    test_df = ds["test_df"].with_columns(pl.lit("test").alias("_split"))

    all_df = pl.concat([train_df, val_df, test_df], how="vertical_relaxed").sort(time_col)
    all_df = _add_session_regime(all_df, time_col=time_col)
    all_df = _add_intraday_vol_ratio(all_df, time_col=time_col)

    tr = all_df.filter(pl.col("_split") == "train").drop("_split")
    va = all_df.filter(pl.col("_split") == "val").drop("_split")
    te = all_df.filter(pl.col("_split") == "test").drop("_split")
    return tr, va, te


def _train_binary_head(
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
    params: Dict[str, Any],
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    train_df = ensure_feature_cols(train_df, feature_cols)
    val_df = ensure_feature_cols(val_df, feature_cols)
    test_df = ensure_feature_cols(test_df, feature_cols)

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)

    y_train = train_df[y_col].to_numpy().astype(np.int32)
    y_val = val_df[y_col].to_numpy().astype(np.int32)
    y_test = test_df[y_col].to_numpy().astype(np.int32)

    p = copy.deepcopy(params or {})
    p["objective"] = "binary:logistic"
    p["eval_metric"] = "logloss"
    p.setdefault("n_jobs", 6)
    p.setdefault("random_state", 42)
    p.setdefault("tree_method", "hist")

    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    if pos > 0 and neg > 0:
        p["scale_pos_weight"] = float(neg / pos)

    model = xgb.XGBClassifier(**p)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    grid = np.arange(0.35, 0.81, 0.01, dtype=np.float32)
    val_proba = model.predict_proba(X_val)[:, 1]
    thr, val_acc, val_bal, val_obj = choose_threshold(
        y_true=y_val,
        proba=val_proba,
        grid=grid,
        objective=THRESH_OBJECTIVE,
    )

    train_pred = (model.predict_proba(X_train)[:, 1] >= thr).astype(np.int32)
    test_pred = (model.predict_proba(X_test)[:, 1] >= thr).astype(np.int32)

    metrics = {
        "threshold": float(thr),
        "params_effective": copy.deepcopy(p),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "train_balanced_accuracy": float(balanced_accuracy_score(y_train, train_pred)),
        "train_f1": float(f1_score(y_train, train_pred, zero_division=0)),
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_threshold_objective_score": float(val_obj),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "train_minus_val_balanced_accuracy": float(
            balanced_accuracy_score(y_train, train_pred) - val_bal
        ),
    }
    return model, float(thr), metrics


def _train_huber_reg(
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
    params: Dict[str, Any],
) -> Tuple[xgb.XGBRegressor, Dict[str, Any]]:
    train_df = ensure_feature_cols(train_df, feature_cols)
    val_df = ensure_feature_cols(val_df, feature_cols)
    test_df = ensure_feature_cols(test_df, feature_cols)

    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train = train_df[y_col].to_numpy().astype(np.float32)
    y_val = val_df[y_col].to_numpy().astype(np.float32)
    y_test = test_df[y_col].to_numpy().astype(np.float32)

    p = copy.deepcopy(params or {})
    p["objective"] = "reg:pseudohubererror"
    p["eval_metric"] = "rmse"
    p.pop("scale_pos_weight", None)
    p.setdefault("n_jobs", 6)
    p.setdefault("random_state", 42)
    p.setdefault("tree_method", "hist")

    model = xgb.XGBRegressor(**p)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    m_train = _reg_metrics(y_train, model.predict(X_train))
    m_val = _reg_metrics(y_val, model.predict(X_val))
    m_test = _reg_metrics(y_test, model.predict(X_test))
    return model, {
        "params_effective": copy.deepcopy(p),
        "train_rmse": float(m_train["rmse"]),
        "val_rmse": float(m_val["rmse"]),
        "test_rmse": float(m_test["rmse"]),
        "train_mae": float(m_train["mae"]),
        "val_mae": float(m_val["mae"]),
        "test_mae": float(m_test["mae"]),
        "val_minus_train_rmse": float(m_val["rmse"] - m_train["rmse"]),
    }


def _apply_micro_confirmation(proba: np.ndarray, vel: np.ndarray, cum_delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    out = np.asarray(proba, dtype=np.float64).copy()
    v = np.asarray(vel, dtype=np.float64)
    c = np.asarray(cum_delta, dtype=np.float64)

    bullish = (v > 0.0) & (c > 0.0)
    bearish = (v < 0.0) & (c < 0.0)
    mixed = ~(bullish | bearish)

    # Confirmation boost/penalty + confidence shrink on mixed flow.
    out[bullish] = np.clip(out[bullish] + 0.06, 0.0, 1.0)
    out[bearish] = np.clip(out[bearish] - 0.06, 0.0, 1.0)
    out[mixed] = 0.5 + (out[mixed] - 0.5) * 0.85

    return out.astype(np.float32), np.asarray(bullish | bearish)


def _evaluate_variant(
    test_df: pl.DataFrame,
    direction_model: xgb.XGBClassifier,
    direction_thr: float,
    direction_feature_cols: List[str],
    spike_model: xgb.XGBClassifier,
    spike_thr: float,
    spike_feature_cols: List[str],
    gain_model: xgb.XGBRegressor,
    gain_feature_cols: List[str],
    stop_model: xgb.XGBRegressor,
    stop_feature_cols: List[str],
    apply_confirmation: bool,
    apply_dynamic_scale: bool,
) -> Dict[str, Any]:
    all_needed = _append_unique(
        _append_unique(
            _append_unique(direction_feature_cols, spike_feature_cols),
            gain_feature_cols,
        ),
        stop_feature_cols,
    )
    all_needed = _append_unique(all_needed, MICRO_BASES + VOL_RATIO_BASES)
    df = ensure_feature_cols(test_df, all_needed)

    X_dir = df.select(direction_feature_cols).to_numpy().astype(np.float32)
    X_spk = df.select(spike_feature_cols).to_numpy().astype(np.float32)
    X_gain = df.select(gain_feature_cols).to_numpy().astype(np.float32)
    X_stop = df.select(stop_feature_cols).to_numpy().astype(np.float32)

    y_dir = df["y_direction"].to_numpy().astype(np.int32)
    y_spk = df["y_spike"].to_numpy().astype(np.int32)
    y_gain = df["y_gain"].to_numpy().astype(np.float32)
    y_stop = df["y_stop"].to_numpy().astype(np.float32)

    dir_proba = direction_model.predict_proba(X_dir)[:, 1].astype(np.float32)
    confirmation_mask = np.ones_like(dir_proba, dtype=bool)
    if apply_confirmation:
        vel = df["idx1m_velocity_15_pct_per_min"].to_numpy().astype(np.float32)
        cum_delta = df["idx1m_cum_delta_15_norm"].to_numpy().astype(np.float32)
        dir_proba, confirmation_mask = _apply_micro_confirmation(dir_proba, vel, cum_delta)
    pred_dir = (dir_proba >= float(direction_thr)).astype(np.int32)

    spk_proba = spike_model.predict_proba(X_spk)[:, 1].astype(np.float32)
    pred_spk = (spk_proba >= float(spike_thr)).astype(np.int32)

    pred_gain = gain_model.predict(X_gain).astype(np.float32)
    pred_stop = stop_model.predict(X_stop).astype(np.float32)
    ratio = np.ones_like(pred_gain, dtype=np.float32)
    if apply_dynamic_scale:
        ratio = df["intraday_volatility_ratio"].to_numpy().astype(np.float32)
        ratio = np.clip(ratio, 0.6, 1.8)
        pred_gain = np.clip(pred_gain * ratio, -100.0, 300.0)
        pred_stop = np.clip(pred_stop * ratio, -15.0, 15.0)

    cls = _class_bundle(y_dir, pred_dir, y_spk, pred_spk)
    g = _reg_metrics(y_gain, pred_gain)
    s = _reg_metrics(y_stop, pred_stop)

    out: Dict[str, Any] = {
        **cls,
        "gain_rmse": float(g["rmse"]),
        "gain_mae": float(g["mae"]),
        "stop_rmse": float(s["rmse"]),
        "stop_mae": float(s["mae"]),
        "combined_rmse": float(g["rmse"] + s["rmse"]),
        "combined_mae": float(g["mae"] + s["mae"]),
        "direction_threshold": float(direction_thr),
        "spike_threshold": float(spike_thr),
        "rows_test": int(len(df)),
    }

    if apply_confirmation:
        allow_mask = np.asarray(confirmation_mask, dtype=bool)
        out["confirmation"] = {
            "coverage_pct": float(np.mean(allow_mask) * 100.0),
            "rows_allowed": int(np.sum(allow_mask)),
            "rows_total": int(len(allow_mask)),
            "allowed_direction_accuracy": float(
                np.mean((pred_dir[allow_mask] == y_dir[allow_mask]).astype(np.float64))
            )
            if np.any(allow_mask)
            else None,
            "allowed_direction_precision": float(
                precision_score(y_dir[allow_mask], pred_dir[allow_mask], zero_division=0)
            )
            if np.any(allow_mask)
            else None,
            "allowed_direction_balanced_accuracy": float(
                balanced_accuracy_score(y_dir[allow_mask], pred_dir[allow_mask])
            )
            if np.any(allow_mask) and len(np.unique(y_dir[allow_mask])) > 1
            else None,
        }
    if apply_dynamic_scale:
        out["dynamic_scale"] = {
            "ratio_mean": float(np.mean(ratio)),
            "ratio_min": float(np.min(ratio)),
            "ratio_max": float(np.max(ratio)),
        }
    return out


def _delta_metrics(after: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, float]:
    return {
        "class_score": float(after["class_score"] - baseline["class_score"]),
        "direction_balanced_accuracy": float(
            after["direction_balanced_accuracy"] - baseline["direction_balanced_accuracy"]
        ),
        "spike_balanced_accuracy": float(
            after["spike_balanced_accuracy"] - baseline["spike_balanced_accuracy"]
        ),
        "gain_rmse": float(after["gain_rmse"] - baseline["gain_rmse"]),
        "stop_rmse": float(after["stop_rmse"] - baseline["stop_rmse"]),
        "combined_rmse": float(after["combined_rmse"] - baseline["combined_rmse"]),
    }


def _improve_pct(after: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, float]:
    gain = (
        ((baseline["gain_rmse"] - after["gain_rmse"]) / baseline["gain_rmse"]) * 100.0
        if float(baseline["gain_rmse"]) > 1e-9
        else 0.0
    )
    stop = (
        ((baseline["stop_rmse"] - after["stop_rmse"]) / baseline["stop_rmse"]) * 100.0
        if float(baseline["stop_rmse"]) > 1e-9
        else 0.0
    )
    return {"gain_rmse": float(gain), "stop_rmse": float(stop)}


def run_hidden_improvement_stack() -> Dict[str, Any]:
    ds = _build_dataset(holdout_days=2)
    train_df, val_df, test_df = _enrich_splits(ds)

    baseline = eval_head_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        seg_dir=ds["seg_dir"],
        direction_thr=float(ds["baseline_thresholds"]["direction"]),
        spike_thr=float(ds["baseline_thresholds"]["spike"]),
    )

    brain_best_after: Dict[str, Any] = {}
    brain_best_delta: Dict[str, Any] = {}
    if MICRO_BEST_LATEST.exists():
        try:
            bb = json.loads(MICRO_BEST_LATEST.read_text(encoding="utf-8"))
            if isinstance(bb.get("after"), dict):
                brain_best_after = dict(bb.get("after") or {})
            if isinstance(bb.get("delta_vs_baseline"), dict):
                brain_best_delta = dict(bb.get("delta_vs_baseline") or {})
        except Exception:
            brain_best_after = {}
            brain_best_delta = {}

    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError(f"{SEG_KEY}: missing base params")

    direction_params = copy.deepcopy(base_params)
    direction_params.pop("early_stopping_rounds", None)
    direction_params["learning_rate"] = 0.005
    direction_params["n_estimators"] = 2500
    direction_params["max_depth"] = 4
    direction_params["min_child_weight"] = 10
    direction_params["reg_lambda"] = 3.0

    spike_params = copy.deepcopy(base_params)
    spike_params.pop("early_stopping_rounds", None)
    spike_params["learning_rate"] = 0.005
    spike_params["n_estimators"] = 2000
    spike_params["max_depth"] = 4
    spike_params["min_child_weight"] = 12
    spike_params["reg_lambda"] = 3.0

    reg_params = copy.deepcopy(base_params)
    reg_params.pop("early_stopping_rounds", None)
    reg_params["learning_rate"] = 0.005
    reg_params["n_estimators"] = 2500
    reg_params["max_depth"] = 6
    reg_params["min_child_weight"] = 25

    regime_cols = _side_cols(REGIME_BASES)
    vol_ratio_cols = _side_cols(VOL_RATIO_BASES)

    # Hidden #1: session regime features into model.
    direction_features_regime = _append_unique(ds["old_feature_cols"], regime_cols)
    spike_features_regime = _append_unique(ds["old_feature_cols"], regime_cols)
    reg_features_regime = _append_unique(ds["reg_feature_cols"], regime_cols)

    direction_model_regime, direction_thr_regime, direction_train = _train_binary_head(
        feature_cols=direction_features_regime,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_direction",
        params=direction_params,
    )
    spike_model_regime, spike_thr_regime, spike_train = _train_binary_head(
        feature_cols=spike_features_regime,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_spike",
        params=spike_params,
    )
    gain_model_regime, gain_train_regime = _train_huber_reg(
        feature_cols=reg_features_regime,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_gain",
        params=reg_params,
    )
    stop_model_regime, stop_train_regime = _train_huber_reg(
        feature_cols=reg_features_regime,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_stop",
        params=reg_params,
    )

    regime_only_after = _evaluate_variant(
        test_df=test_df,
        direction_model=direction_model_regime,
        direction_thr=direction_thr_regime,
        direction_feature_cols=direction_features_regime,
        spike_model=spike_model_regime,
        spike_thr=spike_thr_regime,
        spike_feature_cols=spike_features_regime,
        gain_model=gain_model_regime,
        gain_feature_cols=reg_features_regime,
        stop_model=stop_model_regime,
        stop_feature_cols=reg_features_regime,
        apply_confirmation=False,
        apply_dynamic_scale=False,
    )

    # Hidden #2: micro confirmation layer.
    regime_plus_confirm_after = _evaluate_variant(
        test_df=test_df,
        direction_model=direction_model_regime,
        direction_thr=direction_thr_regime,
        direction_feature_cols=direction_features_regime,
        spike_model=spike_model_regime,
        spike_thr=spike_thr_regime,
        spike_feature_cols=spike_features_regime,
        gain_model=gain_model_regime,
        gain_feature_cols=reg_features_regime,
        stop_model=stop_model_regime,
        stop_feature_cols=reg_features_regime,
        apply_confirmation=True,
        apply_dynamic_scale=False,
    )

    # Hidden #3: dynamic gain/stop with volatility ratio.
    reg_features_full = _append_unique(reg_features_regime, vol_ratio_cols)
    gain_model_full, gain_train_full = _train_huber_reg(
        feature_cols=reg_features_full,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_gain",
        params=reg_params,
    )
    stop_model_full, stop_train_full = _train_huber_reg(
        feature_cols=reg_features_full,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_stop",
        params=reg_params,
    )
    full_stack_after = _evaluate_variant(
        test_df=test_df,
        direction_model=direction_model_regime,
        direction_thr=direction_thr_regime,
        direction_feature_cols=direction_features_regime,
        spike_model=spike_model_regime,
        spike_thr=spike_thr_regime,
        spike_feature_cols=spike_features_regime,
        gain_model=gain_model_full,
        gain_feature_cols=reg_features_full,
        stop_model=stop_model_full,
        stop_feature_cols=reg_features_full,
        apply_confirmation=True,
        apply_dynamic_scale=True,
    )

    variants = {
        "session_regime_only": regime_only_after,
        "session_regime_plus_micro_confirmation": regime_plus_confirm_after,
        "full_hidden_stack": full_stack_after,
    }

    result_variants: Dict[str, Any] = {}
    for name, after in variants.items():
        d_vs_base = _delta_metrics(after, baseline)
        imp_vs_base = _improve_pct(after, baseline)
        d_vs_brain = _delta_metrics(after, brain_best_after) if brain_best_after else {}
        imp_vs_brain = _improve_pct(after, brain_best_after) if brain_best_after else {}
        result_variants[name] = {
            "after": after,
            "delta_vs_baseline": d_vs_base,
            "improvement_pct_vs_baseline": imp_vs_base,
            "delta_vs_brain_best_after": d_vs_brain,
            "improvement_pct_vs_brain_best_after": imp_vs_brain,
            "class_score_positive_vs_baseline": bool(d_vs_base.get("class_score", 0.0) > 0.0),
        }

    return {
        "generated_at": now_iso(),
        "segment": SEG_KEY,
        "mode": "sandbox_evaluation_only",
        "holdout_dates": ds.get("holdout_dates", []),
        "rows": ds.get("rows", {}),
        "baseline": baseline,
        "brain_best_reference": {
            "source": str(MICRO_BEST_LATEST),
            "after": brain_best_after,
            "delta_vs_baseline": brain_best_delta,
        },
        "feature_counts": {
            "baseline_old": int(len(ds["old_feature_cols"])),
            "reg_gap_calculus": int(len(ds["reg_feature_cols"])),
            "direction_regime": int(len(direction_features_regime)),
            "spike_regime": int(len(spike_features_regime)),
            "reg_regime": int(len(reg_features_regime)),
            "reg_full_with_vol_ratio": int(len(reg_features_full)),
        },
        "thresholds": {
            "baseline_direction": float(ds["baseline_thresholds"]["direction"]),
            "baseline_spike": float(ds["baseline_thresholds"]["spike"]),
            "regime_direction": float(direction_thr_regime),
            "regime_spike": float(spike_thr_regime),
        },
        "training": {
            "session_regime_models": {
                "direction": direction_train,
                "spike": spike_train,
                "gain": gain_train_regime,
                "stop": stop_train_regime,
            },
            "full_hidden_stack_regression_retrain": {
                "gain": gain_train_full,
                "stop": stop_train_full,
            },
        },
        "variants": result_variants,
    }


def _build_verdict_table(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name, payload in (report.get("variants") or {}).items():
        d = payload.get("delta_vs_baseline") or {}
        imp = payload.get("improvement_pct_vs_baseline") or {}
        rows.append(
            {
                "variant": name,
                "class_score_delta": float(d.get("class_score", 0.0)),
                "direction_bal_acc_delta": float(d.get("direction_balanced_accuracy", 0.0)),
                "spike_bal_acc_delta": float(d.get("spike_balanced_accuracy", 0.0)),
                "gain_rmse_improve_pct": float(imp.get("gain_rmse", 0.0)),
                "stop_rmse_improve_pct": float(imp.get("stop_rmse", 0.0)),
            }
        )
    return rows


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = now_ts()
    out_json = LOGS_DIR / f"hidden_improvement_stack_intraday_index_{ts}.json"
    out_md = LOGS_DIR / f"hidden_improvement_stack_intraday_index_{ts}.md"
    out_latest = LOGS_DIR / "hidden_improvement_stack_intraday_index_latest.json"

    verdict_rows = _build_verdict_table(report)
    report = dict(report)
    report["verdict_table_vs_baseline"] = verdict_rows

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md: List[str] = [
        "# Hidden Improvements Sandbox (INTRADAY_INDEX_15M)",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- holdout_dates: {', '.join(report.get('holdout_dates') or [])}",
        "",
        "## Verdict Table (Delta vs Baseline)",
        "",
        "| Variant | Class Score Δ | Direction Bal Acc Δ | Spike Bal Acc Δ | Gain RMSE Improve % | Stop RMSE Improve % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in verdict_rows:
        md.append(
            "| {variant} | {class_score_delta:+.4f} | {direction_bal_acc_delta:+.4f} | "
            "{spike_bal_acc_delta:+.4f} | {gain_rmse_improve_pct:+.2f}% | {stop_rmse_improve_pct:+.2f}% |".format(
                **r
            )
        )

    md.extend(["", "## Notes", ""])
    for name, payload in (report.get("variants") or {}).items():
        conf = ((payload.get("after") or {}).get("confirmation") or {})
        if conf:
            md.append(
                f"- {name}: confirmation coverage={float(conf.get('coverage_pct', 0.0)):.2f}% "
                f"allowed_rows={int(conf.get('rows_allowed', 0))}/{int(conf.get('rows_total', 0))}"
            )

    out_md.write_text("\n".join(md), encoding="utf-8")
    return out_json, out_md


def main() -> None:
    report = run_hidden_improvement_stack()
    out_json, out_md = write_report(report)
    print(f"HIDDEN_IMPROVEMENT_JSON={out_json}")
    print(f"HIDDEN_IMPROVEMENT_MD={out_md}")


if __name__ == "__main__":
    main()

