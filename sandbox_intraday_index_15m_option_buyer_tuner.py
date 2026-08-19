#!/usr/bin/env python3
"""
Option-buyer focused deep tuner for INTRADAY_INDEX_15M.

What it does:
- Runs tuning across multiple holdout windows.
- Compares each tuned candidate against:
  - baseline ultra segment pack
  - current shadow manifest segment
- Selects best candidate per window via an option-buyer objective.
- Emits JSON + Markdown reports.

Evaluation only: no model deployment / overwrite.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import polars as pl
import xgboost as xgb

import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEG_KEY = "INTRADAY_INDEX_15M"


@dataclass
class BuyerCandidate:
    name: str
    params: Dict[str, Any]
    weighted: bool
    noise_prune: bool
    prune_threshold: float = 0.015


class _AffineRegressor:
    """Prediction wrapper for lightweight post-fit bias correction on regression heads."""

    def __init__(
        self,
        base_model: xgb.XGBRegressor,
        scale: float = 1.0,
        bias: float = 0.0,
        clip_lo: float | None = None,
        clip_hi: float | None = None,
    ) -> None:
        self.base_model = base_model
        self.scale = float(scale)
        self.bias = float(bias)
        self.clip_lo = None if clip_lo is None else float(clip_lo)
        self.clip_hi = None if clip_hi is None else float(clip_hi)

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.asarray(self.base_model.predict(X), dtype=np.float32)
        pred = (self.scale * pred) + self.bias
        if self.clip_lo is not None and self.clip_hi is not None:
            pred = np.clip(pred, self.clip_lo, self.clip_hi)
        return pred.astype(np.float32)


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


def _rmse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _train_reg_head_robust(
    params: Dict[str, Any],
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    y_col: str,
    sample_weight: np.ndarray | None = None,
) -> Tuple[xgb.XGBRegressor, Dict[str, Any]]:
    train_df = tuner.ensure_feature_cols(train_df, feature_cols)
    val_df = tuner.ensure_feature_cols(val_df, feature_cols)
    test_df = tuner.ensure_feature_cols(test_df, feature_cols)

    x_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    x_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    x_test = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_train_raw = train_df[y_col].to_numpy().astype(np.float32)
    y_val_raw = val_df[y_col].to_numpy().astype(np.float32)
    y_test_raw = test_df[y_col].to_numpy().astype(np.float32)

    # Hard-outlier clipping on train/val targets stabilizes RMSE in noisy index tails.
    q01 = float(np.quantile(y_train_raw, 0.01)) if len(y_train_raw) else 0.0
    q99 = float(np.quantile(y_train_raw, 0.99)) if len(y_train_raw) else 0.0
    y_train = np.clip(y_train_raw, q01, q99).astype(np.float32)
    y_val = np.clip(y_val_raw, q01, q99).astype(np.float32)

    p = copy.deepcopy(params or {})
    p.pop("early_stopping_rounds", None)
    p.pop("scale_pos_weight", None)
    p["objective"] = "reg:pseudohubererror"
    p["eval_metric"] = "rmse"
    p.setdefault("n_jobs", 6)
    p.setdefault("random_state", 42)
    p.setdefault("tree_method", "hist")

    model = xgb.XGBRegressor(**p)
    fit_kwargs: Dict[str, Any] = {"eval_set": [(x_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight

    # Fallback for environments where pseudohuber is unavailable.
    robust_used = True
    try:
        model.fit(x_train, y_train, **fit_kwargs)
    except Exception:
        robust_used = False
        p["objective"] = "reg:squarederror"
        model = xgb.XGBRegressor(**p)
        model.fit(x_train, y_train, **fit_kwargs)

    pred_train = np.asarray(model.predict(x_train), dtype=np.float32)
    pred_val = np.asarray(model.predict(x_val), dtype=np.float32)
    pred_test = np.asarray(model.predict(x_test), dtype=np.float32)
    metrics = {
        "params_effective": copy.deepcopy(p),
        "robust_objective_used": bool(robust_used),
        "target_clip_q01": float(q01),
        "target_clip_q99": float(q99),
        "train_rmse": float(_rmse_np(y_train_raw, pred_train)),
        "val_rmse": float(_rmse_np(y_val_raw, pred_val)),
        "test_rmse": float(_rmse_np(y_test_raw, pred_test)),
        "train_mae": float(np.mean(np.abs(y_train_raw - pred_train))) if len(y_train_raw) else 0.0,
        "val_mae": float(np.mean(np.abs(y_val_raw - pred_val))) if len(y_val_raw) else 0.0,
        "test_mae": float(np.mean(np.abs(y_test_raw - pred_test))) if len(y_test_raw) else 0.0,
        "val_minus_train_rmse": float(_rmse_np(y_val_raw, pred_val) - _rmse_np(y_train_raw, pred_train)),
    }
    return model, metrics


def _maybe_affine_calibrate_reg_head(
    model: xgb.XGBRegressor,
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    y_col: str,
) -> Tuple[Any, Dict[str, Any]]:
    val_df = tuner.ensure_feature_cols(val_df, feature_cols)
    x_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    y_val = val_df[y_col].to_numpy().astype(np.float32)
    base_pred = np.asarray(model.predict(x_val), dtype=np.float32)
    if len(y_val) < 30:
        return model, {"enabled": False, "reason": "small_val"}

    lo = float(np.quantile(train_df[y_col].to_numpy().astype(np.float32), 0.005))
    hi = float(np.quantile(train_df[y_col].to_numpy().astype(np.float32), 0.995))
    base_rmse = _rmse_np(y_val, base_pred)

    if float(np.std(base_pred)) < 1e-8:
        return model, {"enabled": False, "reason": "flat_pred", "base_rmse_val": float(base_rmse)}

    try:
        scale, bias = np.polyfit(base_pred.astype(np.float64), y_val.astype(np.float64), 1)
    except Exception:
        return model, {"enabled": False, "reason": "polyfit_error", "base_rmse_val": float(base_rmse)}

    scale = float(np.clip(scale, 0.5, 1.5))
    bias = float(np.clip(bias, -3.0, 3.0))
    aff = _AffineRegressor(model, scale=scale, bias=bias, clip_lo=lo, clip_hi=hi)
    cal_pred = np.asarray(aff.predict(x_val), dtype=np.float32)
    cal_rmse = _rmse_np(y_val, cal_pred)

    if cal_rmse + 1e-9 < base_rmse:
        return aff, {
            "enabled": True,
            "scale": float(scale),
            "bias": float(bias),
            "clip_lo": float(lo),
            "clip_hi": float(hi),
            "base_rmse_val": float(base_rmse),
            "calibrated_rmse_val": float(cal_rmse),
        }
    return model, {
        "enabled": False,
        "reason": "no_improve",
        "scale": float(scale),
        "bias": float(bias),
        "base_rmse_val": float(base_rmse),
        "calibrated_rmse_val": float(cal_rmse),
    }


def _compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "class_score",
        "direction_balanced_accuracy",
        "direction_recall",
        "direction_precision",
        "spike_balanced_accuracy",
        "spike_recall",
        "spike_precision",
        "signal_rate",
        "big_move_capture_spike_recall",
        "gain_rmse",
        "stop_rmse",
        "combined_rmse",
        "no_signal_flag",
    ]
    return {k: _round(m.get(k)) if k != "no_signal_flag" else bool(m.get(k, False)) for k in keys}


def _delta_summary(new_m: Dict[str, Any], old_m: Dict[str, Any]) -> Dict[str, Any]:
    d = tuner._delta_metrics(new_m, old_m)
    return {
        "class_score": _round(d.get("class_score")),
        "direction_balanced_accuracy": _round(d.get("direction_balanced_accuracy")),
        "direction_recall": _round(d.get("direction_recall")),
        "spike_balanced_accuracy": _round(d.get("spike_balanced_accuracy")),
        "spike_recall": _round(d.get("spike_recall")),
        "signal_rate": _round(d.get("signal_rate")),
        "big_move_capture_spike_recall": _round(d.get("big_move_capture_spike_recall")),
        "gain_rmse_delta": _round(d.get("gain_rmse")),
        "stop_rmse_delta": _round(d.get("stop_rmse")),
        "combined_rmse_delta": _round(d.get("combined_rmse")),
        "gain_rmse_improvement_pct": _round(tuner._rmse_improve_pct(new_m.get("gain_rmse", 0.0), old_m.get("gain_rmse", 0.0))),
        "stop_rmse_improvement_pct": _round(tuner._rmse_improve_pct(new_m.get("stop_rmse", 0.0), old_m.get("stop_rmse", 0.0))),
        "combined_rmse_improvement_pct": _round(
            tuner._rmse_improve_pct(new_m.get("combined_rmse", 0.0), old_m.get("combined_rmse", 0.0))
        ),
    }


def _make_candidate_grid(base_params: Dict[str, Any]) -> List[BuyerCandidate]:
    p = copy.deepcopy(base_params or {})
    p.pop("early_stopping_rounds", None)

    base_depth = int(p.get("max_depth", 2))
    base_child = float(p.get("min_child_weight", 11.0))
    base_estimators = int(p.get("n_estimators", 1080))
    base_sub = float(p.get("subsample", 0.9))
    base_col = float(p.get("colsample_bytree", 0.8))
    base_lambda = float(p.get("reg_lambda", 3.0))
    base_alpha = float(p.get("reg_alpha", 0.5))
    base_gamma = float(p.get("gamma", 0.1))

    cands: List[BuyerCandidate] = []

    c1 = copy.deepcopy(p)
    c1.update(
        {
            "learning_rate": 0.018,
            "n_estimators": max(1400, base_estimators + 280),
            "max_depth": max(3, min(4, base_depth + 1)),
            "min_child_weight": max(13.0, base_child + 2.0),
            "subsample": min(0.98, max(0.88, base_sub + 0.04)),
            "colsample_bytree": min(0.92, max(0.80, base_col + 0.04)),
            "reg_lambda": max(3.5, base_lambda + 0.4),
            "reg_alpha": max(0.4, base_alpha),
            "gamma": max(0.06, base_gamma - 0.03),
        }
    )
    cands.append(BuyerCandidate(name="buyer_flow_capture", params=c1, weighted=True, noise_prune=True, prune_threshold=0.012))

    c2 = copy.deepcopy(p)
    c2.update(
        {
            "learning_rate": 0.014,
            "n_estimators": max(1500, base_estimators + 380),
            "max_depth": max(2, min(3, base_depth)),
            "min_child_weight": max(16.0, base_child + 4.0),
            "subsample": min(0.96, max(0.86, base_sub + 0.02)),
            "colsample_bytree": min(0.90, max(0.78, base_col + 0.02)),
            "reg_lambda": max(4.4, base_lambda + 1.0),
            "reg_alpha": max(0.8, base_alpha + 0.2),
            "gamma": max(0.12, base_gamma + 0.02),
        }
    )
    cands.append(BuyerCandidate(name="buyer_balanced_precision", params=c2, weighted=True, noise_prune=True, prune_threshold=0.015))

    c3 = copy.deepcopy(p)
    c3.update(
        {
            "learning_rate": 0.011,
            "n_estimators": max(1800, base_estimators + 600),
            "max_depth": max(3, min(4, base_depth + 1)),
            "min_child_weight": max(12.0, base_child + 1.0),
            "subsample": 0.95,
            "colsample_bytree": 0.88,
            "reg_lambda": max(3.2, base_lambda),
            "reg_alpha": max(0.35, base_alpha - 0.05),
            "gamma": max(0.05, base_gamma - 0.05),
        }
    )
    cands.append(BuyerCandidate(name="buyer_bigmove_focus", params=c3, weighted=True, noise_prune=True, prune_threshold=0.010))

    c4 = copy.deepcopy(p)
    c4.update(
        {
            "learning_rate": 0.008,
            "n_estimators": max(2100, base_estimators + 900),
            "max_depth": max(2, min(3, base_depth)),
            "min_child_weight": max(22.0, base_child + 8.0),
            "subsample": 0.90,
            "colsample_bytree": 0.78,
            "reg_lambda": max(6.0, base_lambda + 2.0),
            "reg_alpha": max(1.0, base_alpha + 0.5),
            "gamma": max(0.24, base_gamma + 0.10),
        }
    )
    cands.append(BuyerCandidate(name="buyer_ultrastable_guard", params=c4, weighted=True, noise_prune=True, prune_threshold=0.020))

    c5 = copy.deepcopy(p)
    c5.update(
        {
            "learning_rate": 0.016,
            "n_estimators": max(1300, base_estimators + 120),
            "max_depth": max(3, min(5, base_depth + 2)),
            "min_child_weight": max(11.0, base_child),
            "subsample": min(0.98, max(0.90, base_sub + 0.06)),
            "colsample_bytree": min(0.94, max(0.82, base_col + 0.06)),
            "reg_lambda": max(3.0, base_lambda),
            "reg_alpha": max(0.35, base_alpha - 0.10),
            "gamma": max(0.08, base_gamma - 0.02),
        }
    )
    cands.append(BuyerCandidate(name="buyer_signal_presence", params=c5, weighted=True, noise_prune=False, prune_threshold=0.0))

    # Add legacy signal-capture tuner configs as control arms.
    existing_names = {c.name for c in cands}
    for lc in tuner._candidate_grid(SEG_KEY, base_params):
        lname = f"legacy_{str(lc.name)}"
        if lname in existing_names:
            continue
        cands.append(
            BuyerCandidate(
                name=lname,
                params=copy.deepcopy(lc.params),
                weighted=bool(lc.weighted),
                noise_prune=bool(lc.noise_prune),
                prune_threshold=float(lc.prune_threshold),
            )
        )
        existing_names.add(lname)

    return cands


def _option_buyer_objective(metrics: Dict[str, Any], overfit: Dict[str, Any], baseline_metrics: Dict[str, Any]) -> float:
    signal_rate = float(metrics.get("signal_rate", 0.0))
    target_rate = 0.18
    presence = max(0.0, 1.0 - (abs(signal_rate - target_rate) / target_rate))
    if signal_rate < 0.008:
        presence = 0.0

    abs_score = (
        0.24 * float(metrics.get("class_score", 0.0))
        + 0.12 * float(metrics.get("direction_balanced_accuracy", 0.0))
        + 0.13 * float(metrics.get("direction_recall", 0.0))
        + 0.08 * float(metrics.get("direction_precision", 0.0))
        + 0.15 * float(metrics.get("spike_recall", 0.0))
        + 0.08 * float(metrics.get("spike_precision", 0.0))
        + 0.14 * float(metrics.get("big_move_capture_spike_recall", 0.0))
        + 0.06 * presence
    )

    delta = tuner._delta_metrics(metrics, baseline_metrics)
    d_class = float(delta.get("class_score", 0.0))
    d_spk_rec = float(delta.get("spike_recall", 0.0))
    d_sig = float(delta.get("signal_rate", 0.0))
    d_cap = float(delta.get("big_move_capture_spike_recall", 0.0))
    d_rmse = float(delta.get("combined_rmse", 0.0))
    delta_bonus = (
        0.60 * d_class
        + 0.10 * float(delta.get("direction_recall", 0.0))
        + 0.20 * d_spk_rec
        + 0.08 * max(0.0, d_sig)
        + 0.14 * d_cap
    )

    rmse_regression = max(0.0, d_rmse)
    penalty = 0.0
    penalty += max(0.0, abs(float(overfit.get("direction_train_minus_val_bal", 0.0))) - 0.08) * 0.9
    penalty += max(0.0, abs(float(overfit.get("spike_train_minus_val_bal", 0.0))) - 0.08) * 0.9
    penalty += max(0.0, float(overfit.get("gain_val_minus_train_rmse", 0.0)) - 0.35) * 0.10
    penalty += max(0.0, float(overfit.get("stop_val_minus_train_rmse", 0.0)) - 0.35) * 0.10
    penalty += rmse_regression * 0.12
    penalty += max(0.0, -d_class) * 1.20
    penalty += max(0.0, -d_cap) * 0.60
    if bool(metrics.get("no_signal_flag", False)):
        penalty += 0.30

    return float(abs_score + delta_bonus - penalty)


def _evaluate_baseline(ds: Dict[str, Any]) -> Dict[str, Any]:
    seg_dir = Path(ds["seg_dir"])

    d = xgb.XGBClassifier()
    d.load_model(str(seg_dir / "direction_model.json"))
    s = xgb.XGBClassifier()
    s.load_model(str(seg_dir / "spike_model.json"))
    g = xgb.XGBRegressor()
    g.load_model(str(seg_dir / "gain_model.json"))
    st = xgb.XGBRegressor()
    st.load_model(str(seg_dir / "stop_model.json"))

    return tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        direction_model=d,
        direction_thr=float((ds.get("baseline_thresholds") or {}).get("direction", 0.5)),
        spike_model=s,
        spike_thr=float((ds.get("baseline_thresholds") or {}).get("spike", 0.5)),
        gain_model=g,
        stop_model=st,
    )


def _evaluate_shadow(ds: Dict[str, Any], shadow_manifest: Dict[str, Any]) -> Dict[str, Any]:
    out = tuner._eval_shadow_segment(
        seg_key=SEG_KEY,
        test_df=ds["test_df"],
        fallback_feature_cols=list(ds["old_feature_cols"]),
        shadow_manifest=shadow_manifest,
    )
    if bool(out.get("available", False)):
        return dict(out.get("metrics") or {})
    return {}


def _candidate_symbol_breakdown(
    test_df: pl.DataFrame,
    baseline_metrics_runtime: Dict[str, Any],
    best_runtime: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if "symbol" not in test_df.columns:
        return []

    rows: List[Dict[str, Any]] = []
    for part in test_df.partition_by("symbol", maintain_order=True):
        if part.is_empty():
            continue
        sym = str(part["symbol"][0])
        old_m = tuner._evaluate_models(
            test_df=part,
            feature_cols=baseline_metrics_runtime["feature_cols"],
            direction_model=baseline_metrics_runtime["models"]["direction"],
            direction_thr=baseline_metrics_runtime["thresholds"]["direction"],
            spike_model=baseline_metrics_runtime["models"]["spike"],
            spike_thr=baseline_metrics_runtime["thresholds"]["spike"],
            gain_model=baseline_metrics_runtime["models"]["gain"],
            stop_model=baseline_metrics_runtime["models"]["stop"],
        )
        new_m = tuner._evaluate_models(
            test_df=part,
            feature_cols=best_runtime["feature_cols"],
            direction_model=best_runtime["models"]["direction"],
            direction_thr=best_runtime["thresholds"]["direction"],
            spike_model=best_runtime["models"]["spike"],
            spike_thr=best_runtime["thresholds"]["spike"],
            gain_model=best_runtime["models"]["gain"],
            stop_model=best_runtime["models"]["stop"],
        )
        rows.append(
            {
                "symbol": sym,
                "rows": int(len(part)),
                "old": _compact_metrics(old_m),
                "new": _compact_metrics(new_m),
                "delta_new_minus_old": _delta_summary(new_m, old_m),
            }
        )
    rows.sort(key=lambda x: int(x.get("rows", 0)), reverse=True)
    return rows


def _train_candidate(
    ds: Dict[str, Any],
    cand: BuyerCandidate,
    baseline_metrics: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    feature_cols = list(ds["challenger_feature_cols"])
    prune_info: Dict[str, Any] = {"enabled": bool(cand.noise_prune), "threshold": float(cand.prune_threshold)}
    if cand.noise_prune:
        feature_cols, pinfo = tuner._probe_prune_features(
            params=cand.params,
            feature_cols=feature_cols,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            threshold=float(cand.prune_threshold),
        )
        prune_info.update(pinfo)

    w_dir = tuner._make_sample_weight(ds["train_df"], "y_direction") if cand.weighted else None
    w_spk = tuner._make_sample_weight(ds["train_df"], "y_spike") if cand.weighted else None
    w_gain = tuner._make_sample_weight(ds["train_df"], "y_gain") if cand.weighted else None
    w_stop = tuner._make_sample_weight(ds["train_df"], "y_stop") if cand.weighted else None

    dir_model, dir_thr, dir_train = tuner._train_binary_head(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=w_dir,
    )
    spk_model, spk_thr, spk_train = tuner._train_binary_head(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=w_spk,
    )
    gain_model, gain_train = _train_reg_head_robust(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=w_gain,
    )
    stop_model, stop_train = _train_reg_head_robust(
        params=cand.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=w_stop,
    )
    gain_model_eval, gain_cal = _maybe_affine_calibrate_reg_head(
        model=gain_model,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_gain",
    )
    stop_model_eval, stop_cal = _maybe_affine_calibrate_reg_head(
        model=stop_model,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_stop",
    )

    metrics = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=feature_cols,
        direction_model=dir_model,
        direction_thr=float(dir_thr),
        spike_model=spk_model,
        spike_thr=float(spk_thr),
        gain_model=gain_model_eval,
        stop_model=stop_model_eval,
    )
    overfit = tuner._overfit_risk(dir_train, spk_train, gain_train, stop_train)
    objective = _option_buyer_objective(metrics=metrics, overfit=overfit, baseline_metrics=baseline_metrics)

    payload = {
        "name": cand.name,
        "params": copy.deepcopy(cand.params),
        "weighted": bool(cand.weighted),
        "feature_count": int(len(feature_cols)),
        "prune_info": prune_info,
        "thresholds": {"direction": _round(dir_thr), "spike": _round(spk_thr)},
        "metrics": _compact_metrics(metrics),
        "overfitting_risk": overfit,
        "regression_mode": {
            "objective": "reg:pseudohubererror_with_fallback",
            "gain_affine_calibration": gain_cal,
            "stop_affine_calibration": stop_cal,
        },
        "option_buyer_objective": _round(objective, 6),
    }
    runtime = {
        "feature_cols": feature_cols,
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "models": {
            "direction": dir_model,
            "spike": spk_model,
            "gain": gain_model_eval,
            "stop": stop_model_eval,
        },
        "metrics_raw": metrics,
    }
    return payload, runtime


def _parse_holdout_list(v: str) -> List[int]:
    out: List[int] = []
    for p in str(v or "").split(","):
        t = p.strip()
        if not t:
            continue
        try:
            n = max(1, int(t))
        except Exception:
            continue
        if n not in out:
            out.append(n)
    return out if out else [2, 5, 10, 20]


def run_research(holdout_days_list: Sequence[int]) -> Dict[str, Any]:
    shadow_manifest = tuner._load_shadow_manifest()

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "segment": SEG_KEY,
        "mode": "option_buyer_research_tuning",
        "holdout_days_list": [int(x) for x in holdout_days_list],
        "windows": [],
        "aggregate": {},
    }

    candidate_freq: Dict[str, int] = {}
    deltas_class: List[float] = []
    deltas_signal: List[float] = []
    deltas_bigcap: List[float] = []
    rmse_improve_combined: List[float] = []
    win_class_nonneg = 0
    win_rmse_nonneg = 0

    for h in holdout_days_list:
        ds = tuner._segment_dataset(seg_key=SEG_KEY, holdout_days=int(h))
        base_params = copy.deepcopy(((ds.get("seg_meta") or {}).get("best") or {}).get("params") or {})
        if not base_params:
            raise RuntimeError(f"{SEG_KEY}: missing base params for holdout={h}")

        baseline_raw = _evaluate_baseline(ds)
        shadow_raw = _evaluate_shadow(ds, shadow_manifest=shadow_manifest)
        if not shadow_raw:
            shadow_raw = baseline_raw

        seg_dir = Path(ds["seg_dir"])
        baseline_runtime = {
            "feature_cols": list(ds["old_feature_cols"]),
            "thresholds": {
                "direction": float((ds.get("baseline_thresholds") or {}).get("direction", 0.5)),
                "spike": float((ds.get("baseline_thresholds") or {}).get("spike", 0.5)),
            },
            "models": {
                "direction": xgb.XGBClassifier(),
                "spike": xgb.XGBClassifier(),
                "gain": xgb.XGBRegressor(),
                "stop": xgb.XGBRegressor(),
            },
        }
        baseline_runtime["models"]["direction"].load_model(str(seg_dir / "direction_model.json"))
        baseline_runtime["models"]["spike"].load_model(str(seg_dir / "spike_model.json"))
        baseline_runtime["models"]["gain"].load_model(str(seg_dir / "gain_model.json"))
        baseline_runtime["models"]["stop"].load_model(str(seg_dir / "stop_model.json"))

        best_payload: Dict[str, Any] = {}
        best_runtime: Dict[str, Any] = {}
        best_obj = -1e12
        candidates_out: List[Dict[str, Any]] = []

        for cand in _make_candidate_grid(base_params):
            payload, runtime = _train_candidate(ds=ds, cand=cand, baseline_metrics=baseline_raw)
            metrics_raw = runtime["metrics_raw"]
            payload["delta_vs_baseline"] = _delta_summary(metrics_raw, baseline_raw)
            payload["delta_vs_shadow"] = _delta_summary(metrics_raw, shadow_raw)
            payload["rmse_improvement_vs_baseline_pct"] = {
                "gain": _round(tuner._rmse_improve_pct(metrics_raw.get("gain_rmse", 0.0), baseline_raw.get("gain_rmse", 0.0))),
                "stop": _round(tuner._rmse_improve_pct(metrics_raw.get("stop_rmse", 0.0), baseline_raw.get("stop_rmse", 0.0))),
                "combined": _round(
                    tuner._rmse_improve_pct(
                        metrics_raw.get("combined_rmse", 0.0),
                        baseline_raw.get("combined_rmse", 0.0),
                    )
                ),
            }
            candidates_out.append(payload)
            obj = float(payload.get("option_buyer_objective", -1e12))
            if obj > best_obj:
                best_obj = obj
                best_payload = payload
                best_runtime = runtime

        best_metrics_raw = dict(best_runtime.get("metrics_raw") or {})
        best_delta_base = _delta_summary(best_metrics_raw, baseline_raw)
        best_delta_shadow = _delta_summary(best_metrics_raw, shadow_raw)
        symbol_breakdown = _candidate_symbol_breakdown(
            test_df=ds["test_df"],
            baseline_metrics_runtime=baseline_runtime,
            best_runtime=best_runtime,
        )

        candidate_name = str(best_payload.get("name", ""))
        candidate_freq[candidate_name] = int(candidate_freq.get(candidate_name, 0) + 1)

        cls_delta_val = float(best_delta_base.get("class_score") or 0.0)
        sig_delta_val = float(best_delta_base.get("signal_rate") or 0.0)
        cap_delta_val = float(best_delta_base.get("big_move_capture_spike_recall") or 0.0)
        rmse_delta_val = float(best_delta_base.get("combined_rmse_improvement_pct") or 0.0)
        deltas_class.append(cls_delta_val)
        deltas_signal.append(sig_delta_val)
        deltas_bigcap.append(cap_delta_val)
        rmse_improve_combined.append(rmse_delta_val)
        if cls_delta_val >= 0.0:
            win_class_nonneg += 1
        if rmse_delta_val >= 0.0:
            win_rmse_nonneg += 1

        report["windows"].append(
            {
                "holdout_days": int(h),
                "holdout_dates": list(ds.get("holdout_dates") or []),
                "rows": dict(ds.get("rows") or {}),
                "baseline_metrics": _compact_metrics(baseline_raw),
                "shadow_metrics": _compact_metrics(shadow_raw),
                "candidates": candidates_out,
                "best_candidate_name": candidate_name,
                "best_candidate": best_payload,
                "best_delta_vs_baseline": best_delta_base,
                "best_delta_vs_shadow": best_delta_shadow,
                "test_symbol_breakdown_best_vs_baseline": symbol_breakdown,
            }
        )

    total_windows = max(1, len(list(holdout_days_list)))
    aggregate = {
        "windows_count": int(total_windows),
        "best_candidate_frequency": candidate_freq,
        "avg_best_delta_vs_baseline": {
            "class_score": _round(float(np.mean(deltas_class)) if deltas_class else 0.0),
            "signal_rate": _round(float(np.mean(deltas_signal)) if deltas_signal else 0.0),
            "big_move_capture_spike_recall": _round(float(np.mean(deltas_bigcap)) if deltas_bigcap else 0.0),
            "combined_rmse_improvement_pct": _round(float(np.mean(rmse_improve_combined)) if rmse_improve_combined else 0.0),
        },
        "window_wins_non_negative": {
            "class_score": int(win_class_nonneg),
            "combined_rmse_improvement_pct": int(win_rmse_nonneg),
        },
        "window_wins_ratio": {
            "class_score": _round(float(win_class_nonneg / total_windows), 4),
            "combined_rmse_improvement_pct": _round(float(win_rmse_nonneg / total_windows), 4),
        },
    }
    report["aggregate"] = aggregate
    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_intraday_index_15m_option_buyer_tuner_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_intraday_index_15m_option_buyer_tuner_{stamp}.md"
    out_latest = LOGS_DIR / "sandbox_intraday_index_15m_option_buyer_tuner_latest.json"
    out_latest_md = LOGS_DIR / "sandbox_intraday_index_15m_option_buyer_tuner_latest.md"

    txt_json = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(txt_json, encoding="utf-8")
    out_latest.write_text(txt_json, encoding="utf-8")

    lines: List[str] = [
        "# INTRADAY_INDEX_15M Option-Buyer Deep Tuner",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Holdout windows: {', '.join(str(x) for x in (report.get('holdout_days_list') or []))}",
        "",
        "## Aggregate",
        "",
    ]
    agg = dict(report.get("aggregate") or {})
    avg = dict(agg.get("avg_best_delta_vs_baseline") or {})
    win = dict(agg.get("window_wins_non_negative") or {})
    ratio = dict(agg.get("window_wins_ratio") or {})
    lines.extend(
        [
            f"- Avg class-score delta vs baseline: {avg.get('class_score')}",
            f"- Avg signal-rate delta vs baseline: {avg.get('signal_rate')}",
            f"- Avg big-move-capture delta vs baseline: {avg.get('big_move_capture_spike_recall')}",
            f"- Avg combined RMSE improvement vs baseline: {avg.get('combined_rmse_improvement_pct')}%",
            f"- Class-score non-negative windows: {win.get('class_score')} ({ratio.get('class_score')})",
            f"- Combined-RMSE-improve non-negative windows: {win.get('combined_rmse_improvement_pct')} ({ratio.get('combined_rmse_improvement_pct')})",
            "",
            "## Window Winners",
            "",
            "| Holdout | Winner | Objective | Class Δ | Signal Δ | BigMoveCapture Δ | Combined RMSE Improve % | Overfit |",
            "|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )

    for w in report.get("windows", []):
        best = dict(w.get("best_candidate") or {})
        delta = dict(w.get("best_delta_vs_baseline") or {})
        overfit = str((best.get("overfitting_risk") or {}).get("level", "UNKNOWN"))
        lines.append(
            "| {holdout_days} | {name} | {obj:+.4f} | {cls:+.4f} | {sig:+.4f} | {cap:+.4f} | {rmse:+.2f}% | {overfit} |".format(
                holdout_days=int(w.get("holdout_days", 0)),
                name=str(w.get("best_candidate_name", "")),
                obj=float(best.get("option_buyer_objective", 0.0) or 0.0),
                cls=float(delta.get("class_score", 0.0) or 0.0),
                sig=float(delta.get("signal_rate", 0.0) or 0.0),
                cap=float(delta.get("big_move_capture_spike_recall", 0.0) or 0.0),
                rmse=float(delta.get("combined_rmse_improvement_pct", 0.0) or 0.0),
                overfit=overfit,
            )
        )

    lines.append("")
    out_md.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    out_latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days-list", type=str, default="2,5,10,20")
    args = ap.parse_args()

    holdouts = _parse_holdout_list(args.holdout_days_list)
    report = run_research(holdout_days_list=holdouts)
    out_json, out_md = write_report(report)
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
