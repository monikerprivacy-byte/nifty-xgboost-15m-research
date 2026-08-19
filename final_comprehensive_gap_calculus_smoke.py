#!/usr/bin/env python3
"""
Final comprehensive smoke test across all ultra-hybrid segments.

Segments:
- EOD_INDEX
- EOD_STOCKS
- INTRADAY_INDEX_15M
- INTRADAY_STOCKS_15M

Challenger setup:
- Gap% + Calculus features added for all segments.
- All 4 heads retrained: direction, spike, gain, stop.
- Segment-specific param rules:
  * INTRADAY_INDEX_15M: max_depth=6, min_child_weight=20, reg_lambda=5.0
  * Others: baseline params + min_child_weight=15

Evaluation output:
- Class Score Delta (vs baseline saved segment)
- Direction Balanced Accuracy Delta
- Gain/Stop RMSE Improvement (%)
- Overfitting risk (train-val gap)
"""

from __future__ import annotations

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
from settings import DB_TABLE_NAME
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    THRESH_OBJECTIVE,
    ULTRA_DIR,
    apply_intraday_quality_filter,
    build_pair_frame,
    choose_threshold,
    ensure_feature_cols,
    load_raw_rows,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

SEGMENTS = (
    "EOD_INDEX",
    "EOD_STOCKS",
    "INTRADAY_INDEX_15M",
    "INTRADAY_STOCKS_15M",
)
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


def _append_unique(base: List[str], extras: Sequence[str]) -> List[str]:
    out = list(base)
    for c in extras:
        cc = str(c).strip()
        if cc and cc not in out:
            out.append(cc)
    return out


def _augment_gap_features(df_raw: pl.DataFrame) -> pl.DataFrame:
    if not {"symbol", "date", "open", "close"}.issubset(set(df_raw.columns)):
        return df_raw
    df = df_raw.with_columns(
        [
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("date").cast(pl.Date, strict=False).alias("date"),
            pl.col("open").cast(pl.Float64, strict=False).alias("open"),
            pl.col("close").cast(pl.Float64, strict=False).alias("close"),
        ]
    )
    day = (
        df.group_by(["symbol", "date"])
        .agg(
            [
                pl.col("open").first().alias("_day_open"),
                pl.col("close").last().alias("_day_close"),
            ]
        )
        .sort(["symbol", "date"])
        .with_columns(
            (
                (pl.col("_day_open") / pl.col("_day_close").shift(1).over("symbol") - 1.0) * 100.0
            ).alias("gap_open_prev_close_pct")
        )
        .with_columns(
            [
                pl.col("gap_open_prev_close_pct").abs().alias("gap_open_prev_close_abs_pct"),
                pl.when(pl.col("gap_open_prev_close_pct") > 1e-9)
                .then(pl.lit(1.0))
                .when(pl.col("gap_open_prev_close_pct") < -1e-9)
                .then(pl.lit(-1.0))
                .otherwise(pl.lit(0.0))
                .alias("gap_open_prev_close_dir"),
            ]
        )
        .select(
            [
                "symbol",
                "date",
                "gap_open_prev_close_pct",
                "gap_open_prev_close_abs_pct",
                "gap_open_prev_close_dir",
            ]
        )
    )
    out = df.join(day, on=["symbol", "date"], how="left")
    return out.with_columns(
        [
            pl.col("gap_open_prev_close_pct").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("gap_open_prev_close_abs_pct").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("gap_open_prev_close_dir").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
        ]
    )


def _augment_calculus_features(df_raw: pl.DataFrame, intraday_mode: bool) -> pl.DataFrame:
    if "symbol" not in df_raw.columns or "underlying_price" not in df_raw.columns:
        return df_raw
    if "ts" not in df_raw.columns and "date" not in df_raw.columns:
        return df_raw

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

    order_cols = ["symbol"]
    join_cols = ["symbol"]
    if "date" in df_base.columns:
        order_cols.append("date")
        join_cols.append("date")
    if "ts" in df_base.columns:
        order_cols.append("ts")
        join_cols.append("ts")

    # For intraday: compute within each session-day.
    # For EOD: compute across dates within symbol (no day partition).
    part_cols = ["symbol", "date"] if (intraday_mode and "date" in df_base.columns and "ts" in df_base.columns) else ["symbol"]

    uniq = (
        df_base.select(join_cols + ["underlying_price"])
        .drop_nulls(["underlying_price"])
        .unique(subset=join_cols, keep="last")
        .sort(order_cols)
    )
    if uniq.is_empty():
        return df_base

    parts: List[pl.DataFrame] = []
    for sub in uniq.partition_by(part_cols, maintain_order=True, as_dict=False):
        px = np.asarray(sub.get_column("underlying_price"), dtype=np.float64)
        n = int(px.shape[0])
        if n <= 0:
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
        return df_base.with_columns([pl.lit(0.0).alias(c) for c in CALCULUS_BASE_FEATURES])

    calc = pl.concat(parts, how="vertical_relaxed")
    out = df_base.join(calc, on=join_cols, how="left")
    return out.with_columns(
        [
            pl.col("underlying_velocity_3").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("underlying_acceleration_3").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("reversal_impulse_5").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
            pl.col("sign_flip_count_5").cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0),
        ]
    )


def _load_feature_cols(seg_dir: Path) -> List[str]:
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


def _resolve_override_params(seg_key: str, base_params: Dict[str, Any]) -> Dict[str, Any]:
    p = copy.deepcopy(base_params or {})
    p.pop("early_stopping_rounds", None)
    if seg_key == "INTRADAY_INDEX_15M":
        p["max_depth"] = 6
        p["min_child_weight"] = 20
        p["reg_lambda"] = 5.0
    else:
        p["min_child_weight"] = 15
    return p


def _train_binary_head(
    params: Dict[str, Any],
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

    grid = (
        np.arange(0.35, 0.81, 0.01, dtype=np.float32)
        if y_col == "y_direction"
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
    }
    metrics["train_minus_val_balanced_accuracy"] = float(
        metrics["train_balanced_accuracy"] - metrics["val_balanced_accuracy"]
    )
    return model, float(thr), metrics


def _train_reg_head(
    params: Dict[str, Any],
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

    p = copy.deepcopy(params or {})
    p["objective"] = "reg:squarederror"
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
    metrics = {
        "params_effective": copy.deepcopy(p),
        "train_rmse": float(m_train["rmse"]),
        "val_rmse": float(m_val["rmse"]),
        "test_rmse": float(m_test["rmse"]),
        "train_mae": float(m_train["mae"]),
        "val_mae": float(m_val["mae"]),
        "test_mae": float(m_test["mae"]),
        "val_minus_train_rmse": float(m_val["rmse"] - m_train["rmse"]),
    }
    return model, metrics


def _evaluate_challenger(
    test_df: pl.DataFrame,
    feature_cols: List[str],
    direction_model: xgb.XGBClassifier,
    direction_thr: float,
    spike_model: xgb.XGBClassifier,
    spike_thr: float,
    gain_model: xgb.XGBRegressor,
    stop_model: xgb.XGBRegressor,
) -> Dict[str, Any]:
    df = ensure_feature_cols(test_df, feature_cols)
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    y_dir = df["y_direction"].to_numpy().astype(np.int32)
    y_spk = df["y_spike"].to_numpy().astype(np.int32)
    y_gain = df["y_gain"].to_numpy().astype(np.float32)
    y_stop = df["y_stop"].to_numpy().astype(np.float32)

    pred_dir = (direction_model.predict_proba(X)[:, 1] >= float(direction_thr)).astype(np.int32)
    pred_spk = (spike_model.predict_proba(X)[:, 1] >= float(spike_thr)).astype(np.int32)
    pred_gain = gain_model.predict(X)
    pred_stop = stop_model.predict(X)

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


def _overfit_risk(
    direction_metrics: Dict[str, Any],
    spike_metrics: Dict[str, Any],
    gain_metrics: Dict[str, Any],
    stop_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    d_gap = float(direction_metrics.get("train_minus_val_balanced_accuracy", 0.0))
    s_gap = float(spike_metrics.get("train_minus_val_balanced_accuracy", 0.0))
    g_gap = float(gain_metrics.get("val_minus_train_rmse", 0.0))
    st_gap = float(stop_metrics.get("val_minus_train_rmse", 0.0))

    max_cls_gap = max(abs(d_gap), abs(s_gap))
    max_reg_gap = max(g_gap, st_gap)
    if max_cls_gap >= 0.20 or max_reg_gap >= 1.0:
        level = "HIGH"
    elif max_cls_gap >= 0.10 or max_reg_gap >= 0.50:
        level = "MEDIUM"
    else:
        level = "LOW"
    return {
        "level": level,
        "direction_train_minus_val_bal": d_gap,
        "spike_train_minus_val_bal": s_gap,
        "gain_val_minus_train_rmse": g_gap,
        "stop_val_minus_train_rmse": st_gap,
    }


def _segment_dataset(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src.startswith("INTRA") else DB_TABLE_NAME
    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    if not symbols:
        raise RuntimeError(f"{seg_key}: no symbols in meta")

    old_feature_cols = _load_feature_cols(seg_dir)
    challenger_feature_cols = _challenger_feature_cols(old_feature_cols)

    df_raw = load_raw_rows(table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: raw frame empty")

    df_raw = _augment_gap_features(df_raw)
    df_raw = _augment_calculus_features(df_raw, intraday_mode=bool(src.startswith("INTRA")))

    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: engineered frame empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    base_features = _append_unique(list(de.get_feature_columns()), GAP_BASE_FEATURES + CALCULUS_BASE_FEATURES)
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

    df_pair = ensure_feature_cols(df_pair, challenger_feature_cols)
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
        "challenger_feature_cols": challenger_feature_cols,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "holdout_dates": [str(x) for x in holdout_dates],
        "baseline_thresholds": {
            "direction": baseline_direction_thr,
            "spike": baseline_spike_thr,
        },
        "rows": {
            "raw": int(len(df_raw)),
            "pair_total": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }


def run_smoke(holdout_days: int = 2) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "evaluation_only_no_deploy",
        "holdout_days": int(holdout_days),
        "segments": {},
        "final_verdict_table": [],
    }

    for seg_key in SEGMENTS:
        ds = _segment_dataset(seg_key=seg_key, holdout_days=holdout_days)
        base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
        if not base_params:
            raise RuntimeError(f"{seg_key}: missing base params")
        tuned_params = _resolve_override_params(seg_key, base_params)

        baseline = eval_head_models(
            test_df=ds["test_df"],
            feature_cols=ds["old_feature_cols"],
            seg_dir=ds["seg_dir"],
            direction_thr=float(ds["baseline_thresholds"]["direction"]),
            spike_thr=float(ds["baseline_thresholds"]["spike"]),
        )

        dir_model, dir_thr, dir_metrics = _train_binary_head(
            params=tuned_params,
            feature_cols=ds["challenger_feature_cols"],
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_direction",
        )
        spk_model, spk_thr, spk_metrics = _train_binary_head(
            params=tuned_params,
            feature_cols=ds["challenger_feature_cols"],
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_spike",
        )
        gain_model, gain_metrics = _train_reg_head(
            params=tuned_params,
            feature_cols=ds["challenger_feature_cols"],
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_gain",
        )
        stop_model, stop_metrics = _train_reg_head(
            params=tuned_params,
            feature_cols=ds["challenger_feature_cols"],
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            test_df=ds["test_df"],
            y_col="y_stop",
        )

        challenger = _evaluate_challenger(
            test_df=ds["test_df"],
            feature_cols=ds["challenger_feature_cols"],
            direction_model=dir_model,
            direction_thr=float(dir_thr),
            spike_model=spk_model,
            spike_thr=float(spk_thr),
            gain_model=gain_model,
            stop_model=stop_model,
        )

        delta = {
            "class_score": float(challenger["class_score"] - baseline["class_score"]),
            "direction_balanced_accuracy": float(
                challenger["direction_balanced_accuracy"] - baseline["direction_balanced_accuracy"]
            ),
            "spike_balanced_accuracy": float(
                challenger["spike_balanced_accuracy"] - baseline["spike_balanced_accuracy"]
            ),
            "gain_rmse": float(challenger["gain_rmse"] - baseline["gain_rmse"]),
            "stop_rmse": float(challenger["stop_rmse"] - baseline["stop_rmse"]),
            "combined_rmse": float(challenger["combined_rmse"] - baseline["combined_rmse"]),
        }

        gain_improve_pct = (
            (float(baseline["gain_rmse"]) - float(challenger["gain_rmse"])) / float(baseline["gain_rmse"]) * 100.0
            if float(baseline["gain_rmse"]) > 1e-9
            else 0.0
        )
        stop_improve_pct = (
            (float(baseline["stop_rmse"]) - float(challenger["stop_rmse"])) / float(baseline["stop_rmse"]) * 100.0
            if float(baseline["stop_rmse"]) > 1e-9
            else 0.0
        )
        combined_improve_pct = (
            (float(baseline["combined_rmse"]) - float(challenger["combined_rmse"]))
            / float(baseline["combined_rmse"])
            * 100.0
            if float(baseline["combined_rmse"]) > 1e-9
            else 0.0
        )

        overfit = _overfit_risk(
            direction_metrics=dir_metrics,
            spike_metrics=spk_metrics,
            gain_metrics=gain_metrics,
            stop_metrics=stop_metrics,
        )

        report["segments"][seg_key] = {
            "source": ds["source"],
            "symbols": ds["symbols"],
            "time_col": ds["time_col"],
            "holdout_dates": ds["holdout_dates"],
            "rows": ds["rows"],
            "feature_count_old": int(len(ds["old_feature_cols"])),
            "feature_count_new": int(len(ds["challenger_feature_cols"])),
            "added_segment_features": [
                c for c in ds["challenger_feature_cols"] if c not in ds["old_feature_cols"]
            ],
            "params_used": tuned_params,
            "thresholds": {
                "baseline_direction": float(ds["baseline_thresholds"]["direction"]),
                "baseline_spike": float(ds["baseline_thresholds"]["spike"]),
                "challenger_direction": float(dir_thr),
                "challenger_spike": float(spk_thr),
            },
            "baseline": baseline,
            "challenger": challenger,
            "delta_vs_baseline": delta,
            "rmse_improvement_pct": {
                "gain": float(gain_improve_pct),
                "stop": float(stop_improve_pct),
                "combined": float(combined_improve_pct),
            },
            "training": {
                "direction": dir_metrics,
                "spike": spk_metrics,
                "gain": gain_metrics,
                "stop": stop_metrics,
            },
            "overfitting_risk": overfit,
        }

        report["final_verdict_table"].append(
            {
                "segment": seg_key,
                "class_score_delta": float(delta["class_score"]),
                "directional_acc_delta": float(delta["direction_balanced_accuracy"]),
                "gain_rmse_improvement_pct": float(gain_improve_pct),
                "stop_rmse_improvement_pct": float(stop_improve_pct),
                "combined_rmse_improvement_pct": float(combined_improve_pct),
                "overfitting_risk": str(overfit["level"]),
                "train_val_gap_summary": {
                    "direction_bal_gap": float(overfit["direction_train_minus_val_bal"]),
                    "spike_bal_gap": float(overfit["spike_train_minus_val_bal"]),
                    "gain_rmse_gap": float(overfit["gain_val_minus_train_rmse"]),
                    "stop_rmse_gap": float(overfit["stop_val_minus_train_rmse"]),
                },
            }
        )

    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"final_comprehensive_gap_calculus_smoke_{stamp}.json"
    out_md = LOGS_DIR / f"final_comprehensive_gap_calculus_smoke_{stamp}.md"
    out_latest = LOGS_DIR / "final_comprehensive_gap_calculus_smoke_latest.json"

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    lines: List[str] = [
        "# Final Comprehensive Gap+Calculus Smoke",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- holdout_days: {report.get('holdout_days')}",
        "",
        "## Final Verdict Table",
        "",
        "| Segment | Class Score Delta | Directional Acc Delta | Gain RMSE Improve % | Stop RMSE Improve % | Combined RMSE Improve % | Overfitting Risk |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report.get("final_verdict_table", []):
        lines.append(
            "| {segment} | {class_score_delta:+.4f} | {directional_acc_delta:+.4f} | {gain_rmse_improvement_pct:+.2f}% | {stop_rmse_improvement_pct:+.2f}% | {combined_rmse_improvement_pct:+.2f}% | {overfitting_risk} |".format(
                **row
            )
        )
    lines.append("")
    for seg_key, seg in (report.get("segments", {}) or {}).items():
        d = seg.get("delta_vs_baseline", {}) or {}
        lines.extend(
            [
                f"## {seg_key}",
                f"- holdout_dates: {', '.join(seg.get('holdout_dates', []))}",
                f"- params_used: {json.dumps(seg.get('params_used', {}), default=json_safe)}",
                f"- class_score delta: {float(d.get('class_score', 0.0)):+.4f}",
                f"- direction_bal delta: {float(d.get('direction_balanced_accuracy', 0.0)):+.4f}",
                f"- spike_bal delta: {float(d.get('spike_balanced_accuracy', 0.0)):+.4f}",
                f"- gain_rmse delta: {float(d.get('gain_rmse', 0.0)):+.4f}",
                f"- stop_rmse delta: {float(d.get('stop_rmse', 0.0)):+.4f}",
                f"- combined_rmse delta: {float(d.get('combined_rmse', 0.0)):+.4f}",
                f"- overfitting_risk: {(seg.get('overfitting_risk', {}) or {}).get('level', 'UNKNOWN')}",
                "",
            ]
        )
    out_md.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return out_json, out_md


def main() -> None:
    report = run_smoke(holdout_days=2)
    out_json, out_md = write_report(report)
    print(f"FINAL_COMPREHENSIVE_SMOKE_JSON={out_json}")
    print(f"FINAL_COMPREHENSIVE_SMOKE_MD={out_md}")


if __name__ == "__main__":
    main()
