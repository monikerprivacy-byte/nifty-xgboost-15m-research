#!/usr/bin/env python3
"""
Full sandbox matrix for INTRADAY_INDEX_15M:

Run | Regime | Micro Confirm | Vol Scaling
------------------------------------------
Baseline | 0 | 0 | 0
Run 1    | 1 | 0 | 0
Run 2    | 0 | 1 | 0
Run 3    | 0 | 0 | 1
Run 4    | 1 | 1 | 0
Run 5    | 1 | 0 | 1
Run 6    | 0 | 1 | 1
Run 7    | 1 | 1 | 1

Safety:
- Evaluation only
- No production model writes
- No DuckDB writes
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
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
    mean_absolute_error,
    mean_squared_error,
)

from micro_alpha_integration_intraday_index import SEG_KEY, _build_dataset
from train_ultra_hybrid_fresh import THRESH_OBJECTIVE, choose_threshold, ensure_feature_cols


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

REGIME_BASES = [
    "session_regime_open",
    "session_regime_midday",
    "session_regime_close",
    "session_regime_code",
]
VOL_RATIO_BASES = ["intraday_volatility_ratio"]
MICRO_BASES = ["idx1m_velocity_15_pct_per_min", "idx1m_cum_delta_15_norm"]


RUN_MATRIX = [
    {"run": "Baseline", "regime": False, "micro_confirm": False, "vol_scaling": False},
    {"run": "Run 1", "regime": True, "micro_confirm": False, "vol_scaling": False},
    {"run": "Run 2", "regime": False, "micro_confirm": True, "vol_scaling": False},
    {"run": "Run 3", "regime": False, "micro_confirm": False, "vol_scaling": True},
    {"run": "Run 4", "regime": True, "micro_confirm": True, "vol_scaling": False},
    {"run": "Run 5", "regime": True, "micro_confirm": False, "vol_scaling": True},
    {"run": "Run 6", "regime": False, "micro_confirm": True, "vol_scaling": True},
    {"run": "Run 7", "regime": True, "micro_confirm": True, "vol_scaling": True},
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


def _append_unique(base: Sequence[str], extras: Sequence[str]) -> List[str]:
    out: List[str] = list(base)
    for x in extras:
        s = str(x).strip()
        if s and s not in out:
            out.append(s)
    return out


def _side_cols(bases: Sequence[str]) -> List[str]:
    out: List[str] = []
    for side in ("ce", "pe"):
        for b in bases:
            out.append(f"{side}_{b}")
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


def _add_session_regime(df: pl.DataFrame, time_col: str) -> pl.DataFrame:
    if time_col == "ts" and "ts" in df.columns:
        out = df.with_columns((pl.col("ts").dt.hour() * 60 + pl.col("ts").dt.minute()).alias("_minute_of_day"))
        cond_open = (pl.col("_minute_of_day") >= 9 * 60 + 15) & (pl.col("_minute_of_day") < 10 * 60 + 30)
        cond_mid = (pl.col("_minute_of_day") >= 10 * 60 + 30) & (pl.col("_minute_of_day") < 13 * 60 + 30)
        cond_close = (pl.col("_minute_of_day") >= 13 * 60 + 30) & (pl.col("_minute_of_day") <= 15 * 60 + 30)
    else:
        # No minute-level timestamp: degrade to neutral midday bucket.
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
        .with_columns(pl.col("intraday_volatility_ratio").fill_null(1.0).fill_nan(1.0).clip(0.6, 1.8))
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
    val_pred = (val_proba >= thr).astype(np.int32)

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
            balanced_accuracy_score(y_train, train_pred) - balanced_accuracy_score(y_val, val_pred)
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


def _apply_micro_confirmation(proba: np.ndarray, vel: np.ndarray, cum_delta: np.ndarray) -> np.ndarray:
    out = np.asarray(proba, dtype=np.float64).copy()
    v = np.asarray(vel, dtype=np.float64)
    c = np.asarray(cum_delta, dtype=np.float64)

    bullish = (v > 0.0) & (c > 0.0)
    bearish = (v < 0.0) & (c < 0.0)
    mixed = ~(bullish | bearish)

    out[bullish] = np.clip(out[bullish] + 0.06, 0.0, 1.0)
    out[bearish] = np.clip(out[bearish] - 0.06, 0.0, 1.0)
    out[mixed] = 0.5 + (out[mixed] - 0.5) * 0.85
    return out.astype(np.float32)


@dataclass
class Bundle:
    name: str
    direction_model: xgb.XGBClassifier
    direction_thr: float
    direction_cols: List[str]
    spike_model: xgb.XGBClassifier
    spike_thr: float
    spike_cols: List[str]
    gain_model: xgb.XGBRegressor
    gain_cols: List[str]
    stop_model: xgb.XGBRegressor
    stop_cols: List[str]
    train_metrics: Dict[str, Any]


def _build_bundle(
    name: str,
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    direction_cols: List[str],
    spike_cols: List[str],
    reg_cols: List[str],
    direction_params: Dict[str, Any],
    spike_params: Dict[str, Any],
    reg_params: Dict[str, Any],
) -> Bundle:
    d_model, d_thr, d_met = _train_binary_head(
        feature_cols=direction_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_direction",
        params=direction_params,
    )
    s_model, s_thr, s_met = _train_binary_head(
        feature_cols=spike_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_spike",
        params=spike_params,
    )
    g_model, g_met = _train_huber_reg(
        feature_cols=reg_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_gain",
        params=reg_params,
    )
    st_model, st_met = _train_huber_reg(
        feature_cols=reg_cols,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        y_col="y_stop",
        params=reg_params,
    )
    return Bundle(
        name=name,
        direction_model=d_model,
        direction_thr=d_thr,
        direction_cols=list(direction_cols),
        spike_model=s_model,
        spike_thr=s_thr,
        spike_cols=list(spike_cols),
        gain_model=g_model,
        gain_cols=list(reg_cols),
        stop_model=st_model,
        stop_cols=list(reg_cols),
        train_metrics={"direction": d_met, "spike": s_met, "gain": g_met, "stop": st_met},
    )


def _evaluate_on_df(
    df: pl.DataFrame,
    bundle: Bundle,
    micro_confirm: bool,
    vol_scaling: bool,
) -> Dict[str, Any]:
    needed = _append_unique(
        _append_unique(
            _append_unique(bundle.direction_cols, bundle.spike_cols),
            bundle.gain_cols,
        ),
        bundle.stop_cols,
    )
    needed = _append_unique(needed, MICRO_BASES + VOL_RATIO_BASES)
    frame = ensure_feature_cols(df, needed)

    X_dir = frame.select(bundle.direction_cols).to_numpy().astype(np.float32)
    X_spk = frame.select(bundle.spike_cols).to_numpy().astype(np.float32)
    X_gain = frame.select(bundle.gain_cols).to_numpy().astype(np.float32)
    X_stop = frame.select(bundle.stop_cols).to_numpy().astype(np.float32)

    y_dir = frame["y_direction"].to_numpy().astype(np.int32)
    y_spk = frame["y_spike"].to_numpy().astype(np.int32)
    y_gain = frame["y_gain"].to_numpy().astype(np.float32)
    y_stop = frame["y_stop"].to_numpy().astype(np.float32)

    dir_proba = bundle.direction_model.predict_proba(X_dir)[:, 1].astype(np.float32)
    if micro_confirm:
        vel = frame["idx1m_velocity_15_pct_per_min"].to_numpy().astype(np.float32)
        cd = frame["idx1m_cum_delta_15_norm"].to_numpy().astype(np.float32)
        dir_proba = _apply_micro_confirmation(dir_proba, vel=vel, cum_delta=cd)
    pred_dir = (dir_proba >= float(bundle.direction_thr)).astype(np.int32)

    spk_proba = bundle.spike_model.predict_proba(X_spk)[:, 1].astype(np.float32)
    pred_spk = (spk_proba >= float(bundle.spike_thr)).astype(np.int32)

    pred_gain = bundle.gain_model.predict(X_gain).astype(np.float32)
    pred_stop = bundle.stop_model.predict(X_stop).astype(np.float32)
    ratio = np.ones_like(pred_gain, dtype=np.float32)
    if vol_scaling:
        ratio = frame["intraday_volatility_ratio"].to_numpy().astype(np.float32)
        ratio = np.clip(ratio, 0.6, 1.8)
        pred_gain = np.clip(pred_gain * ratio, -100.0, 300.0)
        pred_stop = np.clip(pred_stop * ratio, -15.0, 15.0)

    cls = _class_bundle(y_dir, pred_dir, y_spk, pred_spk)
    g = _reg_metrics(y_gain, pred_gain)
    s = _reg_metrics(y_stop, pred_stop)

    # Trade-allow logic:
    # - Without confirmation: allow all positive direction predictions.
    # - With confirmation: require positive direction + positive micro flow.
    if micro_confirm:
        vel = frame["idx1m_velocity_15_pct_per_min"].to_numpy().astype(np.float32)
        cd = frame["idx1m_cum_delta_15_norm"].to_numpy().astype(np.float32)
        allow_mask = (pred_dir == 1) & (vel > 0.0) & (cd > 0.0)
    else:
        allow_mask = pred_dir == 1

    out = {
        **cls,
        "gain_rmse": float(g["rmse"]),
        "gain_mae": float(g["mae"]),
        "stop_rmse": float(s["rmse"]),
        "stop_mae": float(s["mae"]),
        "combined_rmse": float(g["rmse"] + s["rmse"]),
        "combined_mae": float(g["mae"] + s["mae"]),
        "rows": int(len(frame)),
        "allowed_rows": int(np.sum(allow_mask)),
        "allowed_rows_pct": float(np.mean(allow_mask.astype(np.float64)) * 100.0) if len(allow_mask) else 0.0,
        "direction_threshold": float(bundle.direction_thr),
        "spike_threshold": float(bundle.spike_thr),
        "dynamic_ratio_mean": float(np.mean(ratio)) if vol_scaling else 1.0,
        "dynamic_ratio_min": float(np.min(ratio)) if vol_scaling else 1.0,
        "dynamic_ratio_max": float(np.max(ratio)) if vol_scaling else 1.0,
    }
    return out


def _delta_metrics(after: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, float]:
    return {
        "class_score": float(after["class_score"] - baseline["class_score"]),
        "direction_balanced_accuracy": float(
            after["direction_balanced_accuracy"] - baseline["direction_balanced_accuracy"]
        ),
        "spike_balanced_accuracy": float(after["spike_balanced_accuracy"] - baseline["spike_balanced_accuracy"]),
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


def _holdout_class_scores(
    test_df: pl.DataFrame,
    holdout_dates: Sequence[str],
    bundle: Bundle,
    micro_confirm: bool,
    vol_scaling: bool,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for d in holdout_dates:
        day_df = test_df.filter(pl.col("date").cast(pl.Utf8) == str(d))
        if day_df.is_empty():
            continue
        met = _evaluate_on_df(day_df, bundle=bundle, micro_confirm=micro_confirm, vol_scaling=vol_scaling)
        out[str(d)] = float(met["class_score"])
    return out


def run_matrix() -> Dict[str, Any]:
    ds = _build_dataset(holdout_days=2)
    train_df, val_df, test_df = _enrich_splits(ds)
    holdout_dates = [str(x) for x in ds.get("holdout_dates", [])]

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

    # Two bundles only: baseline-features and regime-features.
    baseline_bundle = _build_bundle(
        name="bundle_baseline",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        direction_cols=list(ds["old_feature_cols"]),
        spike_cols=list(ds["old_feature_cols"]),
        reg_cols=list(ds["reg_feature_cols"]),
        direction_params=direction_params,
        spike_params=spike_params,
        reg_params=reg_params,
    )
    regime_bundle = _build_bundle(
        name="bundle_regime",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        direction_cols=_append_unique(ds["old_feature_cols"], regime_cols),
        spike_cols=_append_unique(ds["old_feature_cols"], regime_cols),
        reg_cols=_append_unique(ds["reg_feature_cols"], regime_cols),
        direction_params=direction_params,
        spike_params=spike_params,
        reg_params=reg_params,
    )

    runs_out: List[Dict[str, Any]] = []
    baseline_metrics: Dict[str, Any] | None = None
    baseline_day_scores: Dict[str, float] = {}

    for spec in RUN_MATRIX:
        use_regime = bool(spec["regime"])
        micro_confirm = bool(spec["micro_confirm"])
        vol_scaling = bool(spec["vol_scaling"])
        bundle = regime_bundle if use_regime else baseline_bundle

        metrics = _evaluate_on_df(
            test_df,
            bundle=bundle,
            micro_confirm=micro_confirm,
            vol_scaling=vol_scaling,
        )
        day_scores = _holdout_class_scores(
            test_df=test_df,
            holdout_dates=holdout_dates,
            bundle=bundle,
            micro_confirm=micro_confirm,
            vol_scaling=vol_scaling,
        )

        if spec["run"] == "Baseline":
            baseline_metrics = dict(metrics)
            baseline_day_scores = dict(day_scores)

        runs_out.append(
            {
                **spec,
                "bundle": bundle.name,
                "metrics": metrics,
                "holdout_day_class_score": day_scores,
                "train_val_gap_pct": {
                    "direction": float(
                        abs(bundle.train_metrics["direction"]["train_minus_val_balanced_accuracy"]) * 100.0
                    ),
                    "spike": float(
                        abs(bundle.train_metrics["spike"]["train_minus_val_balanced_accuracy"]) * 100.0
                    ),
                    "max_of_heads": float(
                        max(
                            abs(bundle.train_metrics["direction"]["train_minus_val_balanced_accuracy"]),
                            abs(bundle.train_metrics["spike"]["train_minus_val_balanced_accuracy"]),
                        )
                        * 100.0
                    ),
                },
            }
        )

    if baseline_metrics is None:
        raise RuntimeError("Baseline run missing in matrix output")

    # Add deltas, checks, validity gates.
    best_overall: Dict[str, Any] | None = None
    best_valid: Dict[str, Any] | None = None
    for row in runs_out:
        met = row["metrics"]
        delta = _delta_metrics(met, baseline_metrics)
        imp = _improve_pct(met, baseline_metrics)
        row["delta_vs_baseline"] = delta
        row["improvement_pct_vs_baseline"] = imp

        # Holdout consistency: if overall class delta is positive, require per-day class delta not negative.
        day_consistency = True
        day_delta: Dict[str, float] = {}
        for d in holdout_dates:
            b = float(baseline_day_scores.get(d, 0.0))
            r = float((row.get("holdout_day_class_score") or {}).get(d, 0.0))
            dd = float(r - b)
            day_delta[d] = dd
        if delta["class_score"] >= 0.0:
            day_consistency = all(v >= -0.002 for v in day_delta.values()) if day_delta else False
        else:
            day_consistency = all(v <= 0.002 for v in day_delta.values()) if day_delta else False
        row["holdout_day_class_delta"] = day_delta

        checks = {
            "allowed_rows_gt_20": bool(int(met["allowed_rows"]) > 20),
            "train_val_gap_lt_5pct": bool(float(row["train_val_gap_pct"]["max_of_heads"]) < 5.0),
            "holdout_consistency": bool(day_consistency),
        }
        row["checks"] = checks
        row["invalid_reason"] = ""
        if int(met["allowed_rows"]) == 0:
            row["invalid_reason"] = "allowed_rows=0"

        score = (
            float(delta["class_score"]) * 100.0
            + float(delta["direction_balanced_accuracy"]) * 120.0
            + float(delta["spike_balanced_accuracy"]) * 80.0
            + float(imp["gain_rmse"])
            + float(imp["stop_rmse"])
        )
        row["rank_score"] = float(score)

        if row["invalid_reason"] == "":
            if best_overall is None or float(row["rank_score"]) > float(best_overall["rank_score"]):
                best_overall = row
        if row["invalid_reason"] == "" and all(checks.values()):
            if best_valid is None or float(row["rank_score"]) > float(best_valid["rank_score"]):
                best_valid = row

    summary_table = []
    for row in runs_out:
        d = row["delta_vs_baseline"]
        i = row["improvement_pct_vs_baseline"]
        summary_table.append(
            {
                "run": row["run"],
                "regime": bool(row["regime"]),
                "micro_confirm": bool(row["micro_confirm"]),
                "vol_scaling": bool(row["vol_scaling"]),
                "class_score_delta": float(d["class_score"]),
                "direction_bal_acc_delta": float(d["direction_balanced_accuracy"]),
                "spike_bal_acc_delta": float(d["spike_balanced_accuracy"]),
                "gain_rmse_improve_pct": float(i["gain_rmse"]),
                "stop_rmse_improve_pct": float(i["stop_rmse"]),
                "allowed_rows": int(row["metrics"]["allowed_rows"]),
                "train_val_gap_max_pct": float(row["train_val_gap_pct"]["max_of_heads"]),
                "holdout_consistency": bool(row["checks"]["holdout_consistency"]),
                "invalid_reason": str(row["invalid_reason"]),
            }
        )

    return {
        "generated_at": now_iso(),
        "segment": SEG_KEY,
        "mode": "full_sandbox_matrix",
        "holdout_dates": holdout_dates,
        "rows": ds.get("rows", {}),
        "feature_counts": {
            "baseline_direction": int(len(baseline_bundle.direction_cols)),
            "baseline_spike": int(len(baseline_bundle.spike_cols)),
            "baseline_reg": int(len(baseline_bundle.gain_cols)),
            "regime_direction": int(len(regime_bundle.direction_cols)),
            "regime_spike": int(len(regime_bundle.spike_cols)),
            "regime_reg": int(len(regime_bundle.gain_cols)),
        },
        "bundles_train_metrics": {
            "baseline": baseline_bundle.train_metrics,
            "regime": regime_bundle.train_metrics,
        },
        "baseline_metrics": baseline_metrics,
        "runs": runs_out,
        "summary_table": summary_table,
        "winner_any_non_invalid": {
            "run": str(best_overall["run"]) if best_overall else "",
            "rank_score": float(best_overall["rank_score"]) if best_overall else None,
        },
        "winner_strict_all_checks": {
            "run": str(best_valid["run"]) if best_valid else "",
            "rank_score": float(best_valid["rank_score"]) if best_valid else None,
        },
    }


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = now_ts()
    out_json = LOGS_DIR / f"sandbox_regime_micro_vol_intraday_index_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_regime_micro_vol_intraday_index_{ts}.md"
    out_latest = LOGS_DIR / "sandbox_regime_micro_vol_intraday_index_latest.json"

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    lines: List[str] = [
        "# Sandbox Regime + Micro + Vol Matrix (INTRADAY_INDEX_15M)",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- holdout_dates: {', '.join(report.get('holdout_dates') or [])}",
        "",
        "## Full Matrix (Delta vs Baseline)",
        "",
        "| Run | Regime | Micro | Vol | Class Δ | Direction Δ | Spike Δ | Gain RMSE Improve % | Stop RMSE Improve % | Allowed Rows | Train-Val Gap Max % | Holdout Consistent | Invalid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in report.get("summary_table") or []:
        lines.append(
            "| {run} | {regime} | {micro_confirm} | {vol_scaling} | "
            "{class_score_delta:+.4f} | {direction_bal_acc_delta:+.4f} | {spike_bal_acc_delta:+.4f} | "
            "{gain_rmse_improve_pct:+.2f}% | {stop_rmse_improve_pct:+.2f}% | {allowed_rows} | "
            "{train_val_gap_max_pct:.2f} | {holdout_consistency} | {invalid_reason} |".format(**r)
        )

    any_w = report.get("winner_any_non_invalid") or {}
    strict_w = report.get("winner_strict_all_checks") or {}
    lines.extend(
        [
            "",
            "## Winners",
            "",
            f"- winner_any_non_invalid: {any_w.get('run') or 'NONE'} (score={any_w.get('rank_score')})",
            f"- winner_strict_all_checks: {strict_w.get('run') or 'NONE'} (score={strict_w.get('rank_score')})",
            "",
            "## Validity Rules Applied",
            "",
            "- `allowed_rows > 20`",
            "- `train_val_gap < 5%` (max of direction/spike head train-val balanced-accuracy gap)",
            "- `holdout_consistency = true`",
            "- if `allowed_rows = 0`, run is invalid",
            "",
        ]
    )
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_json, out_md


def main() -> None:
    report = run_matrix()
    out_json, out_md = write_report(report)
    print(f"MATRIX_JSON={out_json}")
    print(f"MATRIX_MD={out_md}")


if __name__ == "__main__":
    main()

