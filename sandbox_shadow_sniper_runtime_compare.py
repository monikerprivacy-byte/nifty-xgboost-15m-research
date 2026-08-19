#!/usr/bin/env python3
"""
Shadow-only runtime sniper audit (8+2 universe) with rolling holdouts.

What this does:
- Keeps production posture unchanged (STANDARD gate lock check only).
- Trains only a TTM-2 shadow head in-memory (no production overwrite).
- Reuses current production/base direction-spike-gain-stop heads.
- Compares base STANDARD vs shadow SNIPER signal logic on holdouts (31d, 52d by default).
- Applies hard-gate verdict:
  1) class score non-degrade,
  2) gain/stop RMSE non-degrade,
  3) big-move capture non-degrade,
  4) noise false-signal clearly reduced.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb

import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from settings import XGB_TRAINING_CONFIG
from train_ultra_hybrid_fresh import ensure_feature_cols


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
BASE_ROOT = ROOT / "models" / "ultra_hybrid"

SEGMENTS = ("INTRADAY_STOCKS_15M", "INTRADAY_INDEX_15M")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 6) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if np.isnan(fv):
        return None
    return round(fv, d)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0:
        return 0.0
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _segment_dataset_with_fallback(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    req = max(1, int(holdout_days))
    try:
        ds = tuner._segment_dataset(seg_key, holdout_days=req)
        ds["_requested_holdout_days"] = int(req)
        ds["_effective_holdout_days"] = int(req)
        ds["_fallback_applied"] = False
        ds["_fallback_reason"] = None
        return ds
    except RuntimeError as e:
        msg = str(e)
        m = re.search(r"found=(\d+)", msg)
        if not m:
            raise
        found = int(m.group(1))
        eff = max(1, found - 2)
        if eff >= req:
            raise
        ds = tuner._segment_dataset(seg_key, holdout_days=eff)
        ds["_requested_holdout_days"] = int(req)
        ds["_effective_holdout_days"] = int(eff)
        ds["_fallback_applied"] = True
        ds["_fallback_reason"] = f"insufficient_unique_dates_found={found}"
        return ds


def _load_base_pack(seg_key: str, fallback_thresholds: Dict[str, float]) -> Dict[str, Any]:
    seg_dir = BASE_ROOT / seg_key.lower()
    if not seg_dir.exists():
        raise FileNotFoundError(f"Missing base segment dir: {seg_dir}")

    feature_cols = [str(c) for c in list(joblib.load(seg_dir / "feature_columns.pkl") or []) if str(c).strip()]
    if not feature_cols:
        raise RuntimeError(f"Empty base feature columns: {seg_dir}")

    meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    seg_thr = dict(meta.get("segment_thresholds") or {})
    thresholds = {
        "direction": float(seg_thr.get("direction", fallback_thresholds.get("direction", 0.5))),
        "spike": float(seg_thr.get("spike", fallback_thresholds.get("spike", 0.5))),
    }

    dir_model = xgb.XGBClassifier()
    dir_model.load_model(str(seg_dir / "direction_model.json"))
    spk_model = xgb.XGBClassifier()
    spk_model.load_model(str(seg_dir / "spike_model.json"))
    gain_model = xgb.XGBRegressor()
    gain_model.load_model(str(seg_dir / "gain_model.json"))
    stop_model = xgb.XGBRegressor()
    stop_model.load_model(str(seg_dir / "stop_model.json"))

    return {
        "dir": str(seg_dir),
        "feature_columns": feature_cols,
        "thresholds": thresholds,
        "models": {
            "direction": dir_model,
            "spike": spk_model,
            "gain": gain_model,
            "stop": stop_model,
        },
    }


def _predict_base(df: pl.DataFrame, pack: Dict[str, Any]) -> Dict[str, np.ndarray]:
    cols = list(pack["feature_columns"])
    d = ensure_feature_cols(df, cols)
    x = d.select(cols).to_numpy().astype(np.float32)
    th = dict(pack["thresholds"])
    models = dict(pack["models"])

    dir_proba = models["direction"].predict_proba(x)[:, 1].astype(np.float32)
    spk_proba = models["spike"].predict_proba(x)[:, 1].astype(np.float32)
    gain_pred = models["gain"].predict(x).astype(np.float32)
    stop_pred = models["stop"].predict(x).astype(np.float32)

    dir_pred = (dir_proba >= float(th["direction"])).astype(np.int32)
    spk_pred = (spk_proba >= float(th["spike"])).astype(np.int32)
    score = (dir_proba * spk_proba).astype(np.float32)
    signal = ((dir_pred == 1) & (spk_pred == 1)).astype(np.int32)

    return {
        "dir_proba": dir_proba,
        "spk_proba": spk_proba,
        "dir_pred": dir_pred,
        "spk_pred": spk_pred,
        "gain_pred": gain_pred,
        "stop_pred": stop_pred,
        "score_standard": score,
        "signal_standard": signal,
    }


def _pick_ttm_features(ds: Dict[str, Any], train_df: pl.DataFrame, target_count: int, min_count: int, max_count: int) -> Dict[str, Any]:
    available = [str(c) for c in list(ds.get("challenger_feature_cols") or []) if str(c).strip()]
    if not available:
        available = [str(c) for c in list(ds.get("old_feature_cols") or []) if str(c).strip()]

    soft_cfg = dict((XGB_TRAINING_CONFIG.get("ttm_head", {}) or {}).get("soft_prune", {}) or {})
    keywords = [str(x).strip().lower() for x in (soft_cfg.get("keywords") or []) if str(x).strip()]
    priority = [str(x).strip().lower() for x in (soft_cfg.get("priority_features") or []) if str(x).strip()]

    avail_l = [c.lower() for c in available]
    selected: List[str] = []

    for pf in priority:
        for c in available:
            if c.lower() == pf and c not in selected:
                selected.append(c)

    for c in available:
        cl = c.lower()
        if c in selected:
            continue
        if any(k in cl for k in keywords):
            selected.append(c)

    if len(selected) < int(min_count):
        # Fill using high-variance columns from training frame to avoid dead/flat features.
        remain = [c for c in available if c not in selected]
        if remain:
            d = ensure_feature_cols(train_df, remain)
            var_row = d.select([pl.col(c).var().alias(c) for c in remain]).to_dicts()
            var_map = dict(var_row[0]) if var_row else {}
            ranked = sorted(remain, key=lambda c: float(var_map.get(c) or 0.0), reverse=True)
            for c in ranked:
                if c not in selected:
                    selected.append(c)
                if len(selected) >= int(min_count):
                    break

    if len(selected) < int(target_count):
        for c in available:
            if c not in selected:
                selected.append(c)
            if len(selected) >= int(target_count):
                break

    if len(selected) > int(max_count):
        selected = selected[: int(max_count)]

    return {
        "features": selected,
        "keywords": keywords,
        "priority_features": [x for x in (soft_cfg.get("priority_features") or [])],
        "selected_count": int(len(selected)),
    }


def _train_ttm_head(
    *,
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: List[str],
    ttm_move_threshold_pct: float,
) -> Dict[str, Any]:
    def _add_ttm(df_in: pl.DataFrame) -> pl.DataFrame:
        return df_in.with_columns(
            (pl.col("ret_fwd_pct").abs() >= pl.lit(float(ttm_move_threshold_pct))).cast(pl.Int32).alias("y_ttm2")
        )

    tr = _add_ttm(train_df)
    va = _add_ttm(val_df)
    te = _add_ttm(test_df)

    ttm_cfg = dict(XGB_TRAINING_CONFIG.get("ttm_head", {}) or {})
    params = copy.deepcopy(XGB_TRAINING_CONFIG.get("xgb_params", {}) or {})
    params.update(copy.deepcopy(XGB_TRAINING_CONFIG.get("xgb_classifier_params", {}) or {}))
    params.update(copy.deepcopy(ttm_cfg.get("xgb_params", {}) or {}))
    params["objective"] = str(ttm_cfg.get("objective", "binary:logistic"))
    params["eval_metric"] = str(ttm_cfg.get("eval_metric", XGB_TRAINING_CONFIG.get("classifier_eval_metric", "logloss")))
    params["early_stopping_rounds"] = int(ttm_cfg.get("early_stopping_rounds", XGB_TRAINING_CONFIG.get("early_stopping_rounds", 120)))

    model, thr, trm = tuner._train_binary_head(
        params=params,
        feature_cols=feature_cols,
        train_df=tr,
        val_df=va,
        test_df=te,
        y_col="y_ttm2",
    )

    te2 = ensure_feature_cols(te, feature_cols)
    va2 = ensure_feature_cols(va, feature_cols)
    x_test = te2.select(feature_cols).to_numpy().astype(np.float32)
    x_val = va2.select(feature_cols).to_numpy().astype(np.float32)
    test_proba = model.predict_proba(x_test)[:, 1].astype(np.float32)
    val_proba = model.predict_proba(x_val)[:, 1].astype(np.float32)
    test_pred = (test_proba >= float(thr)).astype(np.int32)

    return {
        "model": model,
        "threshold": float(thr),
        "metrics": trm,
        "test_proba": test_proba,
        "val_proba": val_proba,
        "test_pred": test_pred,
    }


def _select_runtime_ttm_gate_threshold(
    *,
    base_signal_val: np.ndarray,
    ttm_val_proba: np.ndarray,
    ret_fwd_val: np.ndarray,
    bigmove_quantile: float,
    fallback_thr: float,
) -> Dict[str, Any]:
    signal = np.asarray(base_signal_val).astype(np.int32)
    ttm_p = np.asarray(ttm_val_proba).astype(np.float32)
    ret_abs = np.abs(np.asarray(ret_fwd_val).astype(np.float32))
    if len(signal) == 0 or len(ttm_p) == 0 or len(ret_abs) == 0:
        return {
            "threshold": float(fallback_thr),
            "source": "fallback_empty_val",
            "base_big_capture_val": 0.0,
            "base_noise_val": 0.0,
            "chosen_big_capture_val": 0.0,
            "chosen_noise_val": 0.0,
            "capture_floor": 0.0,
            "objective": 0.0,
        }

    big_thr_val = float(np.quantile(ret_abs, float(bigmove_quantile)))
    big_mask = ret_abs >= big_thr_val
    non_big = ~big_mask

    base_big_capture = float(np.mean(signal[big_mask] == 1)) if np.any(big_mask) else 0.0
    base_noise = float(np.mean(signal[non_big] == 1)) if np.any(non_big) else 0.0
    # Keep at least 85% big-capture (or absolute floor fallback for very low baseline capture).
    capture_floor = max(0.05, 0.85 * base_big_capture)

    best_thr = float(fallback_thr)
    best_obj = -1e12
    best_big = 0.0
    best_noise = 0.0
    best_found = False

    for thr in np.arange(0.05, 0.951, 0.01, dtype=np.float32):
        gated = ((signal == 1) & (ttm_p >= float(thr))).astype(np.int32)
        big_cap = float(np.mean(gated[big_mask] == 1)) if np.any(big_mask) else 0.0
        noise = float(np.mean(gated[non_big] == 1)) if np.any(non_big) else 0.0
        if big_cap + 1e-12 < capture_floor:
            continue
        # Prefer preserving capture while reducing noise.
        obj = (2.0 * big_cap) - (1.0 * noise)
        if obj > best_obj:
            best_obj = float(obj)
            best_thr = float(thr)
            best_big = float(big_cap)
            best_noise = float(noise)
            best_found = True

    if not best_found:
        # Relaxed fallback: avoid extreme suppression, keep signal alive.
        best_thr = float(np.percentile(ttm_p, 35))
        gated = ((signal == 1) & (ttm_p >= float(best_thr))).astype(np.int32)
        best_big = float(np.mean(gated[big_mask] == 1)) if np.any(big_mask) else 0.0
        best_noise = float(np.mean(gated[non_big] == 1)) if np.any(non_big) else 0.0
        best_obj = float((2.0 * best_big) - best_noise)
        src = "relaxed_percentile_fallback"
    else:
        src = "val_capture_noise_grid"

    return {
        "threshold": float(best_thr),
        "source": str(src),
        "base_big_capture_val": float(base_big_capture),
        "base_noise_val": float(base_noise),
        "chosen_big_capture_val": float(best_big),
        "chosen_noise_val": float(best_noise),
        "capture_floor": float(capture_floor),
        "objective": float(best_obj),
    }


def _signal_metrics(signal: np.ndarray, mask_big: np.ndarray) -> Dict[str, float]:
    sig = np.asarray(signal).astype(np.int32)
    big = np.asarray(mask_big).astype(bool)
    non_big = ~big

    out = {
        "signal_rate": float(np.mean(sig == 1)) if len(sig) else 0.0,
        "big_move_capture": float(np.mean(sig[big] == 1)) if np.any(big) else 0.0,
        "noise_false_signal_rate": float(np.mean(sig[non_big] == 1)) if np.any(non_big) else 0.0,
        "big_rows": int(np.sum(big)),
        "non_big_rows": int(np.sum(non_big)),
        "signals_total": int(np.sum(sig == 1)),
    }
    return out


def _evaluate_one(seg_key: str, holdout_days: int, bigmove_quantile: float) -> Dict[str, Any]:
    ds = _segment_dataset_with_fallback(seg_key, holdout_days)
    base = _load_base_pack(seg_key, fallback_thresholds=dict(ds.get("baseline_thresholds") or {}))

    train_df = ds["train_df"]
    val_df = ds["val_df"]
    test_df = ds["test_df"]

    # Base predictions (production heads untouched).
    pred_train = _predict_base(train_df, base)
    pred_val = _predict_base(val_df, base)
    pred_test = _predict_base(test_df, base)

    y_dir = test_df["y_direction"].to_numpy().astype(np.int32)
    y_spk = test_df["y_spike"].to_numpy().astype(np.int32)
    y_gain = test_df["y_gain"].to_numpy().astype(np.float32)
    y_stop = test_df["y_stop"].to_numpy().astype(np.float32)
    ret_fwd = test_df["ret_fwd_pct"].to_numpy().astype(np.float32)
    ret_abs = np.abs(ret_fwd)
    big_thr = float(np.quantile(ret_abs, bigmove_quantile)) if len(ret_abs) else 0.0
    mask_big = ret_abs >= big_thr

    base_class_score = float(tuner._class_score(y_dir, pred_test["dir_pred"], y_spk, pred_test["spk_pred"]))
    base_gain_rmse = float(_rmse(y_gain, pred_test["gain_pred"]))
    base_stop_rmse = float(_rmse(y_stop, pred_test["stop_pred"]))
    base_combined_rmse = float(base_gain_rmse + base_stop_rmse)
    base_signal = pred_test["signal_standard"]
    base_sig_m = _signal_metrics(base_signal, mask_big)

    # Shadow-only runtime override: train TTM head and apply sniper gate.
    ttm_label_cfg = dict(XGB_TRAINING_CONFIG.get("ttm_labeling", {}) or {})
    ttm_move_thr = float(ttm_label_cfg.get("move_threshold_pct", XGB_TRAINING_CONFIG.get("spike_min_return_pct", 2.0)))
    ttm_head_cfg = dict(XGB_TRAINING_CONFIG.get("ttm_head", {}) or {})
    soft_cfg = dict(ttm_head_cfg.get("soft_prune", {}) or {})
    target_feat = int(soft_cfg.get("target_features", 60))
    min_feat = int(soft_cfg.get("min_features", 55))
    max_feat = int(soft_cfg.get("max_features", 70))
    pick = _pick_ttm_features(ds, train_df=train_df, target_count=target_feat, min_count=min_feat, max_count=max_feat)
    ttm_features = list(pick["features"])
    if not ttm_features:
        raise RuntimeError(f"{seg_key}: no TTM features selected")

    ttm = _train_ttm_head(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=ttm_features,
        ttm_move_threshold_pct=ttm_move_thr,
    )

    # Sniper runtime gate: Direction + Spike + TTM-2.
    # Keep direction/spike thresholds segment-wise (no fixed 0.70 shortcuts).
    gate_sel = _select_runtime_ttm_gate_threshold(
        base_signal_val=pred_val["signal_standard"],
        ttm_val_proba=ttm["val_proba"],
        ret_fwd_val=val_df["ret_fwd_pct"].to_numpy().astype(np.float32),
        bigmove_quantile=float(bigmove_quantile),
        fallback_thr=float(ttm["threshold"]),
    )
    ttm_thr = float(gate_sel["threshold"])
    shadow_signal = ((pred_test["signal_standard"] == 1) & (ttm["test_proba"] >= ttm_thr)).astype(np.int32)
    shadow_sig_m = _signal_metrics(shadow_signal, mask_big)

    shadow_class_score = base_class_score
    shadow_gain_rmse = base_gain_rmse
    shadow_stop_rmse = base_stop_rmse
    shadow_combined_rmse = base_combined_rmse

    # Hard gates
    class_non_degrade = bool(shadow_class_score >= base_class_score - 1e-9)
    rmse_non_degrade = bool(shadow_combined_rmse <= base_combined_rmse + 1e-9)
    bigmove_non_degrade = bool(shadow_sig_m["big_move_capture"] >= base_sig_m["big_move_capture"] - 1e-9)

    noise_drop_abs = float(base_sig_m["noise_false_signal_rate"] - shadow_sig_m["noise_false_signal_rate"])
    noise_drop_req = max(0.005, 0.10 * float(base_sig_m["noise_false_signal_rate"]))
    noise_clearly_lower = bool(noise_drop_abs >= noise_drop_req)

    hard_pass = bool(class_non_degrade and rmse_non_degrade and bigmove_non_degrade and noise_clearly_lower)

    return {
        "segment": seg_key,
        "holdout_days_requested": int(ds.get("_requested_holdout_days", holdout_days)),
        "holdout_days_effective": int(ds.get("_effective_holdout_days", holdout_days)),
        "holdout_fallback_applied": bool(ds.get("_fallback_applied", False)),
        "holdout_fallback_reason": ds.get("_fallback_reason"),
        "holdout_dates": list(ds.get("holdout_dates") or []),
        "symbols": list(ds.get("symbols") or []),
        "rows": dict(ds.get("rows") or {}),
        "big_move_quantile": float(bigmove_quantile),
        "big_move_threshold_abs_ret_pct": _round(big_thr, 6),
        "segment_thresholds_base": {
            "direction": float(base["thresholds"]["direction"]),
            "spike": float(base["thresholds"]["spike"]),
        },
        "shadow_runtime_override": {
            "mode": "SNIPER",
            "logic": "direction_and_spike_and_ttm2",
            "ttm_move_threshold_pct": float(ttm_move_thr),
            "ttm_threshold": float(ttm_thr),
            "ttm_threshold_source": str(gate_sel.get("source")),
            "ttm_feature_count": int(len(ttm_features)),
            "ttm_feature_pick": {
                "selected_count": int(pick.get("selected_count", 0)),
                "keywords": list(pick.get("keywords") or []),
                "priority_features": list(pick.get("priority_features") or []),
            },
            "val_gate_calibration": {
                "base_big_capture_val": _round(gate_sel.get("base_big_capture_val")),
                "base_noise_val": _round(gate_sel.get("base_noise_val")),
                "chosen_big_capture_val": _round(gate_sel.get("chosen_big_capture_val")),
                "chosen_noise_val": _round(gate_sel.get("chosen_noise_val")),
                "capture_floor": _round(gate_sel.get("capture_floor")),
                "objective": _round(gate_sel.get("objective")),
            },
        },
        "base_metrics": {
            "class_score": _round(base_class_score),
            "gain_rmse": _round(base_gain_rmse),
            "stop_rmse": _round(base_stop_rmse),
            "combined_rmse": _round(base_combined_rmse),
            "signal": {k: _round(v) if isinstance(v, float) else v for k, v in base_sig_m.items()},
        },
        "shadow_metrics": {
            "class_score": _round(shadow_class_score),
            "gain_rmse": _round(shadow_gain_rmse),
            "stop_rmse": _round(shadow_stop_rmse),
            "combined_rmse": _round(shadow_combined_rmse),
            "signal": {k: _round(v) if isinstance(v, float) else v for k, v in shadow_sig_m.items()},
            "ttm_head_metrics": {
                "val_balanced_accuracy": _round((ttm["metrics"] or {}).get("val_balanced_accuracy")),
                "test_balanced_accuracy": _round((ttm["metrics"] or {}).get("test_balanced_accuracy")),
                "test_f1": _round((ttm["metrics"] or {}).get("test_f1")),
            },
        },
        "delta_shadow_minus_base": {
            "class_score": _round(shadow_class_score - base_class_score),
            "gain_rmse": _round(shadow_gain_rmse - base_gain_rmse),
            "stop_rmse": _round(shadow_stop_rmse - base_stop_rmse),
            "combined_rmse": _round(shadow_combined_rmse - base_combined_rmse),
            "big_move_capture": _round(shadow_sig_m["big_move_capture"] - base_sig_m["big_move_capture"]),
            "signal_rate": _round(shadow_sig_m["signal_rate"] - base_sig_m["signal_rate"]),
            "noise_false_signal_rate": _round(shadow_sig_m["noise_false_signal_rate"] - base_sig_m["noise_false_signal_rate"]),
            "noise_drop_abs": _round(noise_drop_abs),
            "noise_drop_required_min": _round(noise_drop_req),
        },
        "hard_gates": {
            "class_non_degrade": bool(class_non_degrade),
            "rmse_non_degrade": bool(rmse_non_degrade),
            "bigmove_capture_non_degrade": bool(bigmove_non_degrade),
            "noise_false_signal_clearly_lower": bool(noise_clearly_lower),
            "pass_all": bool(hard_pass),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdouts", type=str, default="31,52", help="Comma-separated holdout day windows.")
    ap.add_argument("--bigmove-quantile", type=float, default=0.90)
    args = ap.parse_args()

    q = float(args.bigmove_quantile)
    q = min(0.99, max(0.50, q))
    holdouts = [int(x) for x in str(args.holdouts).split(",") if str(x).strip()]
    holdouts = [h for h in holdouts if h > 0]
    if not holdouts:
        holdouts = [31, 52]

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()

    ttm_head_cfg = dict(XGB_TRAINING_CONFIG.get("ttm_head", {}) or {})
    prod_gate_mode = str(ttm_head_cfg.get("gating_mode", "STANDARD")).upper()
    production_lock_ok = bool(prod_gate_mode == "STANDARD")

    rows: List[Dict[str, Any]] = []
    for h in holdouts:
        for seg in SEGMENTS:
            rows.append(_evaluate_one(seg_key=seg, holdout_days=int(h), bigmove_quantile=q))

    pass_rows = [r for r in rows if bool((r.get("hard_gates") or {}).get("pass_all", False))]
    agg = {
        "total_runs": int(len(rows)),
        "pass_runs": int(len(pass_rows)),
        "pass_rate": _round(float(len(pass_rows) / len(rows)) if rows else 0.0, 4),
        "by_holdout": {},
        "by_segment": {},
    }

    for h in holdouts:
        rr = [r for r in rows if int(r.get("holdout_days_requested", h)) == int(h)]
        n = len(rr)
        p = sum(1 for r in rr if bool((r.get("hard_gates") or {}).get("pass_all", False)))
        agg["by_holdout"][str(h)] = {"runs": int(n), "pass": int(p), "pass_rate": _round(float(p / n) if n else 0.0, 4)}

    for seg in SEGMENTS:
        rr = [r for r in rows if str(r.get("segment")) == str(seg)]
        n = len(rr)
        p = sum(1 for r in rr if bool((r.get("hard_gates") or {}).get("pass_all", False)))
        agg["by_segment"][str(seg)] = {"runs": int(n), "pass": int(p), "pass_rate": _round(float(p / n) if n else 0.0, 4)}

    overall_hard_pass = bool(len(rows) > 0 and len(pass_rows) == len(rows))
    verdict = "PROMOTE_ELIGIBLE" if overall_hard_pass else "KEEP_SHADOW"

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "mode": "shadow_runtime_sniper_compare",
        "universe_expectation": "8_stocks_plus_2_index",
        "production_posture": {
            "required_mode": "STANDARD",
            "current_ttm_head_gating_mode": str(prod_gate_mode),
            "production_lock_ok": bool(production_lock_ok),
            "note": "This run is shadow-only. Production artifacts are untouched.",
        },
        "shadow_runtime_override": {
            "enabled": True,
            "mode": "SNIPER",
            "ttm_head_enabled": True,
            "ttm_primary_target": str((ttm_head_cfg.get("primary_target") or "ttm_2")),
            "sniper_logic": "signal = (direction_pass and spike_pass and ttm2_pass)",
            "segment_threshold_policy": "segment-wise thresholds from baseline meta; no fixed 0.70",
        },
        "dual_display_policy": {
            "monday_live_plan": "OBSERVATION_ONLY",
            "shadow_execution": "DISABLED_FOR_ORDERS",
            "note": "Shadow output should be monitored only; no production order routing.",
        },
        "holdouts_requested": [int(h) for h in holdouts],
        "bigmove_quantile": float(q),
        "results": rows,
        "aggregate": agg,
        "hard_gate_summary": {
            "overall_pass": bool(overall_hard_pass),
            "verdict": verdict,
            "rules": [
                "class_score_non_degrade",
                "gain_stop_rmse_non_degrade",
                "big_move_capture_non_degrade",
                "false_noise_signal_clearly_lower",
            ],
        },
    }

    out_json = LOGS_DIR / f"sandbox_shadow_sniper_runtime_compare_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_shadow_sniper_runtime_compare_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_shadow_sniper_runtime_compare_latest.json"
    latest_md = LOGS_DIR / "sandbox_shadow_sniper_runtime_compare_latest.md"

    payload = json.dumps(report, indent=2, default=_json_safe)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Shadow Runtime SNIPER Compare (8+2)")
    lines.append("")
    lines.append(f"- Generated: {report['generated_at']}")
    lines.append(f"- Holdouts requested: {', '.join(str(x) for x in report['holdouts_requested'])}")
    lines.append(f"- Big-move quantile: {report['bigmove_quantile']}")
    lines.append(f"- Production lock OK (STANDARD): {report['production_posture']['production_lock_ok']}")
    lines.append(f"- Overall hard-gate pass: {report['hard_gate_summary']['overall_pass']}")
    lines.append(f"- Verdict: {report['hard_gate_summary']['verdict']}")
    lines.append("")
    lines.append("## Aggregate")
    lines.append("")
    lines.append(f"- Total runs: {agg['total_runs']}")
    lines.append(f"- Pass runs: {agg['pass_runs']}")
    lines.append(f"- Pass rate: {agg['pass_rate']}")
    lines.append("")
    lines.append("## Per Run")
    lines.append("")
    for r in rows:
        seg = str(r.get("segment"))
        h = int(r.get("holdout_days_requested", 0))
        he = int(r.get("holdout_days_effective", h))
        gates = dict(r.get("hard_gates") or {})
        d = dict(r.get("delta_shadow_minus_base") or {})
        lines.append(f"### {seg} | holdout={h} (effective={he})")
        lines.append(f"- Hard pass: {gates.get('pass_all')}")
        lines.append(f"- Class delta: {d.get('class_score')}")
        lines.append(f"- Combined RMSE delta: {d.get('combined_rmse')}")
        lines.append(f"- Big-move capture delta: {d.get('big_move_capture')}")
        lines.append(f"- Noise false-signal delta: {d.get('noise_false_signal_rate')}")
        lines.append("")

    text = "\n".join(lines)
    out_md.write_text(text, encoding="utf-8")
    latest_md.write_text(text, encoding="utf-8")

    print(str(out_json))


if __name__ == "__main__":
    main()
