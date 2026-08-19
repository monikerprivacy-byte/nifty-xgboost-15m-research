#!/usr/bin/env python3
"""
Deep EOD symbol-wise head tuning with gated evidence.

Scope:
- EOD_STOCKS: symbol-level threshold + regression head calibration.
- EOD_INDEX: explicit NIFTY vs BANKNIFTY head calibration.
- Compare against current ultra baseline on past holdouts.
- Optionally write only proven overrides into shadow manifest.

No production artifact overwrite.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

from data_engine import DataEngine
from settings import DB_TABLE_NAME
from train_ultra_hybrid_fresh import (
    ULTRA_DIR,
    build_pair_frame,
    ensure_feature_cols,
    load_raw_rows,
    load_segment_meta,
    resolve_spike_min_return_pct,
)


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DEFAULT_SHADOW_MANIFEST = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"

SEG_STOCKS = "EOD_STOCKS"
SEG_INDEX = "EOD_INDEX"
SEGMENTS = (SEG_STOCKS, SEG_INDEX)
INDEX_SYMBOLS = ("NIFTY", "BANKNIFTY")


@dataclass
class TuneParams:
    direction_thr: float
    spike_thr: float
    gain_scale: float
    gain_bias: float
    stop_scale: float
    stop_bias: float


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
    if not np.isfinite(fv):
        return None
    return round(fv, d)


def _parse_holdouts(raw: str) -> List[int]:
    out: List[int] = []
    for token in str(raw or "").split(","):
        t = token.strip()
        if not t:
            continue
        try:
            v = max(2, int(t))
        except Exception:
            continue
        if v not in out:
            out.append(v)
    return out if out else [10, 20, 40]


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def _class_score(y_dir: np.ndarray, pred_dir: np.ndarray, y_spk: np.ndarray, pred_spk: np.ndarray) -> float:
    d_bal = float(balanced_accuracy_score(y_dir, pred_dir))
    d_f1 = float(f1_score(y_dir, pred_dir, zero_division=0))
    p_bal = float(balanced_accuracy_score(y_spk, pred_spk))
    p_f1 = float(f1_score(y_spk, pred_spk, zero_division=0))
    return float(0.5 * ((0.7 * d_bal + 0.3 * d_f1) + (0.65 * p_bal + 0.35 * p_f1)))


def _rmse_improve_pct(new_rmse: float, old_rmse: float) -> float:
    if abs(float(old_rmse)) <= 1e-9:
        return 0.0
    return float((float(old_rmse) - float(new_rmse)) / float(old_rmse) * 100.0)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_segment_runtime(seg_key: str) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    meta = load_segment_meta(seg_dir)
    feature_path = seg_dir / "feature_columns.pkl"
    if not feature_path.exists():
        raise RuntimeError(f"{seg_key}: missing feature columns {feature_path}")
    feature_cols = [str(c) for c in list(joblib.load(feature_path) or []) if str(c).strip()]
    if not feature_cols:
        raise RuntimeError(f"{seg_key}: empty feature columns")

    d = xgb.XGBClassifier()
    d.load_model(str(seg_dir / "direction_model.json"))
    s = xgb.XGBClassifier()
    s.load_model(str(seg_dir / "spike_model.json"))
    g = xgb.XGBRegressor()
    g.load_model(str(seg_dir / "gain_model.json"))
    st = xgb.XGBRegressor()
    st.load_model(str(seg_dir / "stop_model.json"))

    thresholds = dict(meta.get("segment_thresholds") or {})
    if "direction" not in thresholds:
        thresholds["direction"] = float((meta.get("best", {}) or {}).get("threshold", 0.5))
    if "spike" not in thresholds:
        thresholds["spike"] = float((meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5))

    return {
        "seg_dir": seg_dir,
        "meta": meta,
        "symbols": [str(sy).upper().strip() for sy in list(meta.get("symbols") or []) if str(sy).strip()],
        "feature_cols": feature_cols,
        "thresholds": {"direction": float(thresholds["direction"]), "spike": float(thresholds["spike"])},
        "models": {"direction": d, "spike": s, "gain": g, "stop": st},
    }


def _build_pair_frame_for_segment(
    runtime: Dict[str, Any],
    data_engine: DataEngine,
) -> pl.DataFrame:
    seg_key = str(runtime["meta"].get("segment") or "")
    symbols = list(runtime.get("symbols") or [])
    if not symbols:
        raise RuntimeError(f"{seg_key}: no symbols in meta")

    df_raw = load_raw_rows(DB_TABLE_NAME, symbols)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: empty raw rows")

    df_feat = data_engine.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: empty engineered rows")

    base_features = list(data_engine.get_feature_columns())
    forward_bars = int(runtime["meta"].get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
        "EOD",
        float((runtime["meta"].get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.2)),
    )
    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=base_features,
        time_col="date",
        forward_bars=forward_bars,
        spike_min_return_pct=float(spike_min_return_pct),
    )
    if df_pair.is_empty():
        raise RuntimeError(f"{seg_key}: empty pair frame")
    df_pair = ensure_feature_cols(df_pair, runtime["feature_cols"])
    df_pair = df_pair.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("_session_date")).sort(["_session_date", "symbol"])
    return df_pair


def _split_by_holdout(df_pair: pl.DataFrame, holdout_days: int) -> Dict[str, Any]:
    unique_dates = sorted(set(df_pair["_session_date"].to_list()))
    if len(unique_dates) < max(holdout_days + 2, 10):
        raise RuntimeError(
            f"insufficient unique dates for holdout={holdout_days}, found={len(unique_dates)}"
        )
    holdout_dates = unique_dates[-int(holdout_days):]
    holdout_start = holdout_dates[0]
    train_pool = df_pair.filter(pl.col("_session_date") < pl.lit(holdout_start)).sort(["_session_date", "symbol"])
    test_df = df_pair.filter(pl.col("_session_date").is_in(holdout_dates)).sort(["_session_date", "symbol"])
    if train_pool.is_empty() or test_df.is_empty():
        raise RuntimeError("train/test split is empty")

    n = len(train_pool)
    i = int(n * 0.80)
    train_df = train_pool.slice(0, max(1, i))
    val_df = train_pool.slice(max(1, i), max(1, n - max(1, i)))
    if train_df.is_empty() or val_df.is_empty():
        raise RuntimeError("train/val split is empty")

    return {
        "holdout_days": int(holdout_days),
        "holdout_dates": [str(d) for d in holdout_dates],
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "rows": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
    }


def _build_pred_cache(df: pl.DataFrame, runtime: Dict[str, Any]) -> Dict[str, Any]:
    feature_cols = list(runtime["feature_cols"])
    df = ensure_feature_cols(df, feature_cols)
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    y_dir = df["y_direction"].to_numpy().astype(np.int32)
    y_spk = df["y_spike"].to_numpy().astype(np.int32)
    y_gain = df["y_gain"].to_numpy().astype(np.float32)
    y_stop = df["y_stop"].to_numpy().astype(np.float32)
    ret = df["ret_fwd_pct"].to_numpy().astype(np.float32) if "ret_fwd_pct" in df.columns else y_gain

    m = runtime["models"]
    p_dir = m["direction"].predict_proba(X)[:, 1]
    p_spk = m["spike"].predict_proba(X)[:, 1]
    p_gain = m["gain"].predict(X)
    p_stop = m["stop"].predict(X)
    return {
        "rows": int(len(df)),
        "y_dir": y_dir,
        "y_spk": y_spk,
        "y_gain": y_gain,
        "y_stop": y_stop,
        "ret": ret,
        "p_dir": p_dir,
        "p_spk": p_spk,
        "p_gain": p_gain,
        "p_stop": p_stop,
    }


def _evaluate_cache(cache: Dict[str, Any], params: TuneParams) -> Dict[str, Any]:
    y_dir = cache["y_dir"]
    y_spk = cache["y_spk"]
    y_gain = cache["y_gain"]
    y_stop = cache["y_stop"]
    ret = cache["ret"]

    pred_dir = (cache["p_dir"] >= float(params.direction_thr)).astype(np.int32)
    pred_spk = (cache["p_spk"] >= float(params.spike_thr)).astype(np.int32)
    pred_gain = (cache["p_gain"] * float(params.gain_scale)) + float(params.gain_bias)
    pred_stop = (cache["p_stop"] * float(params.stop_scale)) + float(params.stop_bias)

    pred_gain = np.clip(pred_gain, -100.0, 300.0)
    pred_stop = np.clip(pred_stop, -15.0, 15.0)
    signal_mask = (pred_dir == 1) & (pred_spk == 1)
    signal_rate = float(np.mean(signal_mask))
    no_signal = bool(signal_rate < 0.005)

    ret_abs = np.abs(ret)
    big_thr = float(np.quantile(ret_abs, 0.90)) if len(ret_abs) else 0.0
    big_mask = ret_abs >= big_thr
    if int(np.sum(big_mask)) <= 0:
        big_cap = 0.0
        big_dir_hit = 0.0
    else:
        big_cap = float(np.mean(pred_spk[big_mask] == 1))
        y_big_dir = (ret[big_mask] > 0.0).astype(np.int32)
        big_dir_hit = float(np.mean(pred_dir[big_mask] == y_big_dir))

    return {
        "rows": int(cache["rows"]),
        "direction_balanced_accuracy": float(balanced_accuracy_score(y_dir, pred_dir)),
        "direction_f1": float(f1_score(y_dir, pred_dir, zero_division=0)),
        "direction_recall": float(recall_score(y_dir, pred_dir, zero_division=0)),
        "direction_precision": float(precision_score(y_dir, pred_dir, zero_division=0)),
        "spike_balanced_accuracy": float(balanced_accuracy_score(y_spk, pred_spk)),
        "spike_f1": float(f1_score(y_spk, pred_spk, zero_division=0)),
        "spike_recall": float(recall_score(y_spk, pred_spk, zero_division=0)),
        "spike_precision": float(precision_score(y_spk, pred_spk, zero_division=0)),
        "class_score": float(_class_score(y_dir, pred_dir, y_spk, pred_spk)),
        "gain_rmse": float(_rmse(y_gain, pred_gain)),
        "gain_mae": float(_mae(y_gain, pred_gain)),
        "stop_rmse": float(_rmse(y_stop, pred_stop)),
        "stop_mae": float(_mae(y_stop, pred_stop)),
        "combined_rmse": float(_rmse(y_gain, pred_gain) + _rmse(y_stop, pred_stop)),
        "combined_mae": float(_mae(y_gain, pred_gain) + _mae(y_stop, pred_stop)),
        "signal_rate": float(signal_rate),
        "no_signal_flag": bool(no_signal),
        "big_move_threshold_abs_ret_pct": float(big_thr),
        "big_move_capture_spike_recall": float(big_cap),
        "big_move_direction_hit_rate": float(big_dir_hit),
    }


def _fit_scale_bias(
    pred: np.ndarray,
    truth: np.ndarray,
    scale_min: float,
    scale_max: float,
    bias_min: float,
    bias_max: float,
) -> Tuple[float, float]:
    x = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    if x.size < 20 or y.size < 20:
        return 1.0, 0.0
    if float(np.std(x)) <= 1e-9:
        return 1.0, 0.0
    A = np.vstack([x, np.ones_like(x)]).T
    try:
        sol, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        scale = float(sol[0])
        bias = float(sol[1])
    except Exception:
        return 1.0, 0.0
    if not np.isfinite(scale):
        scale = 1.0
    if not np.isfinite(bias):
        bias = 0.0
    scale = float(np.clip(scale, scale_min, scale_max))
    bias = float(np.clip(bias, bias_min, bias_max))
    return scale, bias


def _threshold_objective(
    y_dir: np.ndarray,
    y_spk: np.ndarray,
    p_dir: np.ndarray,
    p_spk: np.ndarray,
    dir_thr: float,
    spk_thr: float,
) -> float:
    pred_dir = (p_dir >= float(dir_thr)).astype(np.int32)
    pred_spk = (p_spk >= float(spk_thr)).astype(np.int32)
    class_score = float(_class_score(y_dir, pred_dir, y_spk, pred_spk))
    dir_recall = float(recall_score(y_dir, pred_dir, zero_division=0))
    spk_recall = float(recall_score(y_spk, pred_spk, zero_division=0))
    signal_rate = float(np.mean((pred_dir == 1) & (pred_spk == 1)))
    target = 0.08
    presence = max(0.0, 1.0 - (abs(signal_rate - target) / target))
    penalty = 0.0
    if signal_rate < 0.005:
        penalty += 0.15
    return float(class_score + 0.10 * dir_recall + 0.12 * spk_recall + 0.05 * presence - penalty)


def _tune_on_validation(val_cache: Dict[str, Any], base_thresholds: Dict[str, float]) -> TuneParams:
    base_dir = float(base_thresholds.get("direction", 0.5))
    base_spk = float(base_thresholds.get("spike", 0.5))
    y_dir = val_cache["y_dir"]
    y_spk = val_cache["y_spk"]
    p_dir = val_cache["p_dir"]
    p_spk = val_cache["p_spk"]

    dir_grid = np.arange(max(0.15, base_dir - 0.20), min(0.90, base_dir + 0.20) + 1e-9, 0.02, dtype=np.float32)
    spk_grid = np.arange(max(0.10, base_spk - 0.25), min(0.95, base_spk + 0.25) + 1e-9, 0.02, dtype=np.float32)
    if dir_grid.size == 0:
        dir_grid = np.asarray([base_dir], dtype=np.float32)
    if spk_grid.size == 0:
        spk_grid = np.asarray([base_spk], dtype=np.float32)

    best_obj = _threshold_objective(y_dir, y_spk, p_dir, p_spk, base_dir, base_spk)
    best_dir = float(base_dir)
    best_spk = float(base_spk)
    for d in dir_grid:
        for s in spk_grid:
            obj = _threshold_objective(y_dir, y_spk, p_dir, p_spk, float(d), float(s))
            if obj > best_obj:
                best_obj = float(obj)
                best_dir = float(d)
                best_spk = float(s)

    gain_scale, gain_bias = _fit_scale_bias(
        pred=val_cache["p_gain"],
        truth=val_cache["y_gain"],
        scale_min=0.50,
        scale_max=1.70,
        bias_min=-15.0,
        bias_max=15.0,
    )
    stop_scale, stop_bias = _fit_scale_bias(
        pred=val_cache["p_stop"],
        truth=val_cache["y_stop"],
        scale_min=0.50,
        scale_max=1.70,
        bias_min=-8.0,
        bias_max=8.0,
    )

    tuned = TuneParams(
        direction_thr=float(best_dir),
        spike_thr=float(best_spk),
        gain_scale=float(gain_scale),
        gain_bias=float(gain_bias),
        stop_scale=float(stop_scale),
        stop_bias=float(stop_bias),
    )

    base = TuneParams(
        direction_thr=float(base_dir),
        spike_thr=float(base_spk),
        gain_scale=1.0,
        gain_bias=0.0,
        stop_scale=1.0,
        stop_bias=0.0,
    )
    base_metrics = _evaluate_cache(val_cache, base)
    tuned_metrics = _evaluate_cache(val_cache, tuned)

    # Guarded fallback: keep baseline if calibration hurts validation materially.
    if float(tuned_metrics["class_score"]) < float(base_metrics["class_score"]) - 0.002:
        tuned.direction_thr = float(base_dir)
        tuned.spike_thr = float(base_spk)
    if float(tuned_metrics["gain_rmse"]) > float(base_metrics["gain_rmse"]) * 1.005:
        tuned.gain_scale = 1.0
        tuned.gain_bias = 0.0
    if float(tuned_metrics["stop_rmse"]) > float(base_metrics["stop_rmse"]) * 1.005:
        tuned.stop_scale = 1.0
        tuned.stop_bias = 0.0

    return tuned


def _symbol_windows(
    seg_key: str,
    runtime: Dict[str, Any],
    pair_df: pl.DataFrame,
    holdouts: Sequence[int],
    min_train_rows: int,
    min_val_rows: int,
    min_test_rows: int,
) -> Dict[str, Any]:
    symbols = sorted(set(pair_df["symbol"].to_list()))
    out: Dict[str, Any] = {"segment": seg_key, "symbols": {}, "holdouts": list(holdouts)}

    for symbol in symbols:
        sym_rows: List[Dict[str, Any]] = []
        row_sum = 0
        for holdout in holdouts:
            split = _split_by_holdout(pair_df, int(holdout))
            train_sym = split["train_df"].filter(pl.col("symbol") == symbol)
            val_sym = split["val_df"].filter(pl.col("symbol") == symbol)
            test_sym = split["test_df"].filter(pl.col("symbol") == symbol)
            if len(train_sym) < min_train_rows or len(val_sym) < min_val_rows or len(test_sym) < min_test_rows:
                continue

            train_cache = _build_pred_cache(train_sym, runtime)
            val_cache = _build_pred_cache(val_sym, runtime)
            test_cache = _build_pred_cache(test_sym, runtime)

            base_params = TuneParams(
                direction_thr=float(runtime["thresholds"]["direction"]),
                spike_thr=float(runtime["thresholds"]["spike"]),
                gain_scale=1.0,
                gain_bias=0.0,
                stop_scale=1.0,
                stop_bias=0.0,
            )
            tuned_params = _tune_on_validation(
                val_cache=val_cache,
                base_thresholds=runtime["thresholds"],
            )
            base_test = _evaluate_cache(test_cache, base_params)
            tuned_test = _evaluate_cache(test_cache, tuned_params)
            row_sum += int(test_cache["rows"])

            delta = {
                "class_score": float(tuned_test["class_score"] - base_test["class_score"]),
                "direction_balanced_accuracy": float(
                    tuned_test["direction_balanced_accuracy"] - base_test["direction_balanced_accuracy"]
                ),
                "spike_balanced_accuracy": float(
                    tuned_test["spike_balanced_accuracy"] - base_test["spike_balanced_accuracy"]
                ),
                "direction_recall": float(tuned_test["direction_recall"] - base_test["direction_recall"]),
                "spike_recall": float(tuned_test["spike_recall"] - base_test["spike_recall"]),
                "signal_rate": float(tuned_test["signal_rate"] - base_test["signal_rate"]),
                "combined_rmse_delta": float(tuned_test["combined_rmse"] - base_test["combined_rmse"]),
                "combined_rmse_improve_pct": float(
                    _rmse_improve_pct(tuned_test["combined_rmse"], base_test["combined_rmse"])
                ),
                "gain_rmse_improve_pct": float(_rmse_improve_pct(tuned_test["gain_rmse"], base_test["gain_rmse"])),
                "stop_rmse_improve_pct": float(_rmse_improve_pct(tuned_test["stop_rmse"], base_test["stop_rmse"])),
            }

            sym_rows.append(
                {
                    "holdout_days": int(holdout),
                    "holdout_dates": list(split["holdout_dates"]),
                    "rows": {
                        "train": int(len(train_sym)),
                        "val": int(len(val_sym)),
                        "test": int(len(test_sym)),
                    },
                    "params_tuned": {
                        "direction_thr": float(tuned_params.direction_thr),
                        "spike_thr": float(tuned_params.spike_thr),
                        "gain_scale": float(tuned_params.gain_scale),
                        "gain_bias": float(tuned_params.gain_bias),
                        "stop_scale": float(tuned_params.stop_scale),
                        "stop_bias": float(tuned_params.stop_bias),
                    },
                    "baseline_test": base_test,
                    "tuned_test": tuned_test,
                    "delta_tuned_minus_baseline": delta,
                }
            )

        if not sym_rows:
            continue

        class_deltas = [float((r["delta_tuned_minus_baseline"] or {}).get("class_score", 0.0)) for r in sym_rows]
        rmse_improves = [
            float((r["delta_tuned_minus_baseline"] or {}).get("combined_rmse_improve_pct", 0.0)) for r in sym_rows
        ]
        test_rows = [int((r.get("rows") or {}).get("test", 0)) for r in sym_rows]
        w = np.asarray(test_rows, dtype=np.float64)
        if float(np.sum(w)) <= 1e-9:
            w = np.ones(len(sym_rows), dtype=np.float64)
        w = w / float(np.sum(w))

        def _wavg(vals: Sequence[float]) -> float:
            arr = np.asarray(list(vals), dtype=np.float64)
            return float(np.sum(arr * w))

        avg_params = {
            "direction_thr": float(_wavg([float((r["params_tuned"] or {}).get("direction_thr", runtime["thresholds"]["direction"])) for r in sym_rows])),
            "spike_thr": float(_wavg([float((r["params_tuned"] or {}).get("spike_thr", runtime["thresholds"]["spike"])) for r in sym_rows])),
            "gain_scale": float(_wavg([float((r["params_tuned"] or {}).get("gain_scale", 1.0)) for r in sym_rows])),
            "gain_bias": float(_wavg([float((r["params_tuned"] or {}).get("gain_bias", 0.0)) for r in sym_rows])),
            "stop_scale": float(_wavg([float((r["params_tuned"] or {}).get("stop_scale", 1.0)) for r in sym_rows])),
            "stop_bias": float(_wavg([float((r["params_tuned"] or {}).get("stop_bias", 0.0)) for r in sym_rows])),
        }

        nonneg_class = int(sum(1 for x in class_deltas if x >= 0.0))
        nonneg_rmse = int(sum(1 for x in rmse_improves if x >= 0.0))
        n = max(1, len(sym_rows))
        class_ratio = float(nonneg_class / n)
        rmse_ratio = float(nonneg_rmse / n)
        avg_class = float(np.mean(class_deltas))
        avg_rmse_imp = float(np.mean(rmse_improves))

        evidence_gate = (
            (len(sym_rows) >= 2)
            and (row_sum >= 200)
            and (class_ratio >= 0.67)
            and (rmse_ratio >= 0.67)
            and (avg_class >= 0.0025)
            and (avg_rmse_imp >= 1.00)
        )

        out["symbols"][str(symbol)] = {
            "segment": seg_key,
            "windows": sym_rows,
            "aggregate": {
                "windows_count": int(len(sym_rows)),
                "test_rows_total": int(row_sum),
                "avg_class_score_delta": float(avg_class),
                "avg_combined_rmse_improve_pct": float(avg_rmse_imp),
                "non_negative_windows": {
                    "class_score": int(nonneg_class),
                    "combined_rmse_improve_pct": int(nonneg_rmse),
                },
                "ratios": {
                    "class_score": float(class_ratio),
                    "combined_rmse_improve_pct": float(rmse_ratio),
                },
                "evidence_gate_passed": bool(evidence_gate),
            },
            "recommended_params_weighted": avg_params,
        }

    return out


def _build_recommended_overrides(report: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = {SEG_STOCKS: {}, SEG_INDEX: {}}
    for seg_key in SEGMENTS:
        seg = (report.get("segments") or {}).get(seg_key) or {}
        sym_map = dict(seg.get("symbols") or {})
        for symbol, payload in sym_map.items():
            agg = dict(payload.get("aggregate") or {})
            if not bool(agg.get("evidence_gate_passed", False)):
                continue
            p = dict(payload.get("recommended_params_weighted") or {})
            out[seg_key][str(symbol).upper()] = {
                "thresholds": {
                    "direction": float(np.clip(float(p.get("direction_thr", 0.5)), 0.05, 0.95)),
                    "spike": float(np.clip(float(p.get("spike_thr", 0.5)), 0.05, 0.95)),
                },
                "regression_adjustments": {
                    "gain": {
                        "scale": float(np.clip(float(p.get("gain_scale", 1.0)), 0.25, 4.0)),
                        "bias": float(np.clip(float(p.get("gain_bias", 0.0)), -100.0, 100.0)),
                    },
                    "stop": {
                        "scale": float(np.clip(float(p.get("stop_scale", 1.0)), 0.25, 4.0)),
                        "bias": float(np.clip(float(p.get("stop_bias", 0.0)), -100.0, 100.0)),
                    },
                },
            }
    return out


def _compatibility_summary(
    report: Dict[str, Any],
    recommended: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    eod_keys = sorted(set(recommended.keys()))
    intraday_touched = [k for k in eod_keys if str(k).startswith("INTRADAY_")]
    return {
        "predictor_requirement": "symbol_head_overrides support in predictor.py",
        "overrides_scope_segments": eod_keys,
        "intraday_15m_overrides_touched": intraday_touched,
        "intraday_15m_compatibility_safe": bool(len(intraday_touched) == 0),
        "total_recommended_overrides": int(sum(len(v or {}) for v in recommended.values())),
        "index_override_symbols": sorted(list((recommended.get(SEG_INDEX) or {}).keys())),
        "stocks_override_symbols_count": int(len(recommended.get(SEG_STOCKS) or {})),
        "gating_policy": {
            "windows_min": 2,
            "test_rows_total_min": 200,
            "class_ratio_min": 0.67,
            "rmse_ratio_min": 0.67,
            "avg_class_delta_min": 0.0025,
            "avg_combined_rmse_improve_pct_min": 1.0,
        },
        "generated_at": report.get("generated_at"),
    }


def _update_shadow_manifest(
    shadow_manifest_path: Path,
    recommended: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    before = _load_json(shadow_manifest_path)
    if not before:
        raise RuntimeError(f"Shadow manifest missing or invalid: {shadow_manifest_path}")

    after = copy.deepcopy(before)
    raw_overrides = dict(after.get("symbol_head_overrides") or {})
    raw_overrides[SEG_STOCKS] = dict(recommended.get(SEG_STOCKS) or {})
    raw_overrides[SEG_INDEX] = dict(recommended.get(SEG_INDEX) or {})
    after["symbol_head_overrides"] = raw_overrides
    after["updated_at"] = now_iso()
    after["symbol_override_tuner_updated_at"] = now_iso()
    after["symbol_override_tuner_source"] = "sandbox_eod_symbolwise_head_tuner.py"

    shadow_manifest_path.write_text(json.dumps(after, indent=2, default=json_safe), encoding="utf-8")
    return {
        "path": str(shadow_manifest_path),
        "counts": {
            SEG_STOCKS: int(len(raw_overrides.get(SEG_STOCKS) or {})),
            SEG_INDEX: int(len(raw_overrides.get(SEG_INDEX) or {})),
        },
    }


def run_research(
    holdouts: Sequence[int],
    min_train_rows: int,
    min_val_rows: int,
    min_test_rows: int,
) -> Dict[str, Any]:
    de = DataEngine()

    runtime_stocks = _load_segment_runtime(SEG_STOCKS)
    runtime_index = _load_segment_runtime(SEG_INDEX)

    pair_stocks = _build_pair_frame_for_segment(runtime_stocks, data_engine=de)
    pair_index = _build_pair_frame_for_segment(runtime_index, data_engine=de)

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "deep_eod_symbolwise_head_tuning",
        "holdouts": [int(h) for h in holdouts],
        "segments": {},
    }
    report["segments"][SEG_STOCKS] = _symbol_windows(
        seg_key=SEG_STOCKS,
        runtime=runtime_stocks,
        pair_df=pair_stocks,
        holdouts=holdouts,
        min_train_rows=int(min_train_rows),
        min_val_rows=int(min_val_rows),
        min_test_rows=int(min_test_rows),
    )
    report["segments"][SEG_INDEX] = _symbol_windows(
        seg_key=SEG_INDEX,
        runtime=runtime_index,
        pair_df=pair_index.filter(pl.col("symbol").is_in(list(INDEX_SYMBOLS))),
        holdouts=holdouts,
        min_train_rows=max(120, int(min_train_rows // 2)),
        min_val_rows=max(40, int(min_val_rows // 2)),
        min_test_rows=max(40, int(min_test_rows // 2)),
    )

    recommended = _build_recommended_overrides(report)
    report["recommended_symbol_head_overrides"] = recommended
    report["compatibility"] = _compatibility_summary(report, recommended)
    return report


def _compact_summary_table(report: Dict[str, Any], seg_key: str, limit: int = 14) -> List[Dict[str, Any]]:
    seg = (report.get("segments") or {}).get(seg_key) or {}
    rows: List[Dict[str, Any]] = []
    for symbol, payload in (seg.get("symbols") or {}).items():
        agg = dict(payload.get("aggregate") or {})
        rows.append(
            {
                "symbol": symbol,
                "gate": bool(agg.get("evidence_gate_passed", False)),
                "windows": int(agg.get("windows_count", 0)),
                "rows": int(agg.get("test_rows_total", 0)),
                "avg_class_delta": _round(agg.get("avg_class_score_delta")),
                "avg_rmse_improve_pct": _round(agg.get("avg_combined_rmse_improve_pct")),
                "class_ratio": _round((agg.get("ratios") or {}).get("class_score")),
                "rmse_ratio": _round((agg.get("ratios") or {}).get("combined_rmse_improve_pct")),
            }
        )
    rows.sort(
        key=lambda x: (
            int(bool(x.get("gate"))),
            float(x.get("avg_class_delta") or 0.0),
            float(x.get("avg_rmse_improve_pct") or 0.0),
        ),
        reverse=True,
    )
    return rows[:limit]


def _build_markdown(report: Dict[str, Any], shadow_update: Dict[str, Any]) -> str:
    rec = dict(report.get("recommended_symbol_head_overrides") or {})
    comp = dict(report.get("compatibility") or {})
    lines: List[str] = [
        "# EOD Symbol-Wise Head Tuning Report",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Holdouts: {', '.join(str(x) for x in (report.get('holdouts') or []))}",
        f"- Recommended EOD_STOCKS overrides: {len(rec.get(SEG_STOCKS) or {})}",
        f"- Recommended EOD_INDEX overrides: {len(rec.get(SEG_INDEX) or {})}",
        f"- Intraday 15m compatibility safe: {comp.get('intraday_15m_compatibility_safe')}",
        "",
    ]

    for seg_key in SEGMENTS:
        lines.extend([f"## {seg_key}", "", "| Symbol | Gate | Windows | TestRows | Avg Class Delta | Avg RMSE Improve % | Class Ratio | RMSE Ratio |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for r in _compact_summary_table(report, seg_key):
            lines.append(
                "| {symbol} | {gate} | {windows} | {rows} | {avg_class_delta} | {avg_rmse_improve_pct} | {class_ratio} | {rmse_ratio} |".format(
                    **r
                )
            )
        lines.append("")

    lines.extend(
        [
            "## Shadow Manifest Update",
            "",
            f"- Updated: {bool(shadow_update)}",
        ]
    )
    if shadow_update:
        lines.extend(
            [
                f"- Path: {shadow_update.get('path')}",
                f"- Counts: {shadow_update.get('counts')}",
            ]
        )
    lines.append("")

    lines.extend(
        [
            "## Compatibility Notes",
            "",
            f"- Predictor requirement: {comp.get('predictor_requirement')}",
            f"- Override scope segments: {comp.get('overrides_scope_segments')}",
            f"- Intraday 15m touched: {comp.get('intraday_15m_overrides_touched')}",
            f"- Total overrides: {comp.get('total_recommended_overrides')}",
            "",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def write_outputs(report: Dict[str, Any], shadow_update: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_eod_symbolwise_head_tuner_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_eod_symbolwise_head_tuner_{stamp}.md"
    latest_json = LOGS_DIR / "sandbox_eod_symbolwise_head_tuner_latest.json"
    latest_md = LOGS_DIR / "sandbox_eod_symbolwise_head_tuner_latest.md"

    payload = copy.deepcopy(report)
    payload["shadow_manifest_update"] = copy.deepcopy(shadow_update)

    txt_json = json.dumps(payload, indent=2, default=json_safe)
    out_json.write_text(txt_json, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")

    md = _build_markdown(report, shadow_update)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    return out_json, out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days-list", type=str, default="10,20,40")
    ap.add_argument("--min-train-rows", type=int, default=240)
    ap.add_argument("--min-val-rows", type=int, default=80)
    ap.add_argument("--min-test-rows", type=int, default=80)
    ap.add_argument("--shadow-manifest", type=str, default=str(DEFAULT_SHADOW_MANIFEST))
    ap.add_argument("--no-apply-shadow", action="store_true")
    args = ap.parse_args()

    holdouts = _parse_holdouts(args.holdout_days_list)
    report = run_research(
        holdouts=holdouts,
        min_train_rows=int(args.min_train_rows),
        min_val_rows=int(args.min_val_rows),
        min_test_rows=int(args.min_test_rows),
    )

    shadow_update: Dict[str, Any] = {}
    if not bool(args.no_apply_shadow):
        shadow_update = _update_shadow_manifest(
            shadow_manifest_path=Path(str(args.shadow_manifest)),
            recommended=report.get("recommended_symbol_head_overrides") or {},
        )

    out_json, out_md = write_outputs(report, shadow_update=shadow_update)
    print(out_json)
    print(out_md)
    if shadow_update:
        print(f"SHADOW_MANIFEST_UPDATED={shadow_update.get('path')}")


if __name__ == "__main__":
    main()
