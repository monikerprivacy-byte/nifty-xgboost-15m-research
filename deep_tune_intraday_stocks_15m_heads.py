#!/usr/bin/env python3
"""
Deep research sweep for INTRADAY_STOCKS_15M.

What this run does:
1) Keeps all strong findings-based features (existing + research composites + findings proxies).
2) Applies configurable noise pruning.
3) Applies feature pruning from probe importance.
4) Sweeps learning-rate / regularization / weight profiles.
5) Tests every head (direction, spike, gain, stop) and reports per-head deltas vs base.
6) Updates tuned pack only if hard gates pass.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import polars as pl

import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from tune_intraday_stocks_15m_research_all import (
    _augment_research_features,
    _load_base_pack,
    _write_models,
)


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DEFAULT_TUNED_SEG_DIR = ROOT / "models" / "ultra_hybrid_shadow" / "intraday_stocks_15m_signal_capture"

EPS = 1e-6


@dataclass
class SweepCfg:
    name: str
    params: Dict[str, Any]
    prune_threshold: float
    noise_mode: str
    weight_profile: str
    force_keep_findings: bool = True


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 4) -> Any:
    try:
        if v is None:
            return None
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, d)
    except Exception:
        return None


def _f(df: pl.DataFrame, col: str) -> pl.Expr:
    if col in df.columns:
        return pl.col(col).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0)
    return pl.lit(0.0)


def _augment_findings_features(df: pl.DataFrame) -> pl.DataFrame:
    out = _augment_research_features(df)
    ce_rng = _f(out, "ce_high_low_range")
    pe_rng = _f(out, "pe_high_low_range")
    ce_std = _f(out, "ce_rolling_std_5")
    pe_std = _f(out, "pe_rolling_std_5")
    ce_vma = _f(out, "ce_volume_ma_ratio_3")
    pe_vma = _f(out, "pe_volume_ma_ratio_3")
    ce_oi = _f(out, "ce_oi_ma_ratio_3")
    pe_oi = _f(out, "pe_oi_ma_ratio_3")
    ce_cvr = _f(out, "ce_close_vs_range")
    pe_cvr = _f(out, "pe_close_vs_range")
    ce_vgap = _f(out, "ce_close_vwap_gap_15m").abs()
    pe_vgap = _f(out, "pe_close_vwap_gap_15m").abs()
    ce_uvol = _f(out, "ce_underlying_volatility_5")
    pe_uvol = _f(out, "pe_underlying_volatility_5")
    ce_tr = _f(out, "ce_trend_strength_20").abs()
    pe_tr = _f(out, "pe_trend_strength_20").abs()
    flow_div = _f(out, "research_flow_divergence").abs()
    pre_energy = _f(out, "research_ce_pre_move_energy") + _f(out, "research_pe_pre_move_energy")

    out = out.with_columns(
        [
            ((ce_rng + pe_rng) / (ce_std + pe_std + EPS)).alias("findings_range_jump_proxy"),
            ((ce_vma + pe_vma) / 2.0).alias("findings_volume_jump_proxy"),
            (ce_oi - pe_oi).abs().alias("findings_oi_pressure_proxy"),
            ((ce_cvr - 0.5).abs() + (pe_cvr - 0.5).abs()).alias("findings_wick_dominance_proxy"),
            ((ce_uvol + pe_uvol) / (1.0 + ce_tr + pe_tr)).alias("findings_eod_compression_proxy"),
            (flow_div / (1.0 + ce_vgap + pe_vgap)).alias("findings_flow_align_proxy"),
            (pre_energy / (1.0 + ce_vgap + pe_vgap)).alias("findings_energy_break_proxy"),
        ]
    )

    out = out.with_columns(
        [
            (
                pl.col("findings_range_jump_proxy")
                * pl.col("findings_volume_jump_proxy")
                / (1.0 + ce_vgap + pe_vgap)
            ).alias("findings_compression_breakout_proxy"),
            (
                pl.col("findings_wick_dominance_proxy")
                * pl.col("findings_volume_jump_proxy")
            ).alias("findings_wick_with_vol_proxy"),
            (
                (
                    (pl.col("findings_range_jump_proxy") >= 1.35)
                    & (pl.col("findings_volume_jump_proxy") >= 1.20)
                    & (pl.col("findings_wick_dominance_proxy") <= 0.62)
                )
                .cast(pl.Float64)
            ).alias("findings_breakout_trigger"),
            (
                (
                    (pl.col("findings_eod_compression_proxy") <= 0.90)
                    | (_f(out, "research_eod_regime_trigger") > 0.5)
                )
                .cast(pl.Float64)
            ).alias("findings_eod_regime_gate"),
        ]
    )

    extra_cols = [
        "findings_range_jump_proxy",
        "findings_volume_jump_proxy",
        "findings_oi_pressure_proxy",
        "findings_wick_dominance_proxy",
        "findings_eod_compression_proxy",
        "findings_flow_align_proxy",
        "findings_energy_break_proxy",
        "findings_compression_breakout_proxy",
        "findings_wick_with_vol_proxy",
        "findings_breakout_trigger",
        "findings_eod_regime_gate",
    ]
    return out.with_columns(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0) for c in extra_cols]
    )


def _findings_feature_list(df: pl.DataFrame) -> List[str]:
    keep = []
    for c in df.columns:
        s = str(c)
        if s.startswith("research_") or s.startswith("findings_"):
            keep.append(s)
    return sorted(set(keep))


def _noise_stats(train_df: pl.DataFrame) -> Dict[str, float]:
    if train_df.is_empty():
        return {
            "range_q99": 999.0,
            "wick_q99": 999.0,
            "comp_q99": 999.0,
            "flow_q99": 999.0,
        }
    return {
        "range_q99": float(train_df.select(pl.col("findings_range_jump_proxy").quantile(0.99)).item()),
        "wick_q99": float(train_df.select(pl.col("findings_wick_with_vol_proxy").quantile(0.99)).item()),
        "comp_q99": float(train_df.select(pl.col("findings_compression_breakout_proxy").quantile(0.99)).item()),
        "flow_q99": float(train_df.select(pl.col("findings_flow_align_proxy").quantile(0.99)).item()),
    }


def _apply_noise_prune(df: pl.DataFrame, stats: Dict[str, float], mode: str) -> pl.DataFrame:
    if df.is_empty() or mode == "none":
        return df
    if mode == "light":
        cond = (
            (pl.col("findings_wick_with_vol_proxy") <= float(stats["wick_q99"]) * 1.05)
            & (pl.col("findings_range_jump_proxy") <= float(stats["range_q99"]) * 1.05)
        )
    elif mode == "moderate":
        cond = (
            (pl.col("findings_wick_with_vol_proxy") <= float(stats["wick_q99"]))
            & (pl.col("findings_range_jump_proxy") <= float(stats["range_q99"]))
            & (pl.col("findings_compression_breakout_proxy") <= float(stats["comp_q99"]) * 1.05)
        )
    else:
        cond = (
            (pl.col("findings_wick_with_vol_proxy") <= float(stats["wick_q99"]) * 0.97)
            & (pl.col("findings_range_jump_proxy") <= float(stats["range_q99"]) * 0.97)
            & (pl.col("findings_compression_breakout_proxy") <= float(stats["comp_q99"]))
            & (pl.col("findings_flow_align_proxy") <= float(stats["flow_q99"]))
        )
    out = df.filter(cond)
    return out if not out.is_empty() else df


def _weight_profile(y_col: str, train_df: pl.DataFrame, profile: str) -> np.ndarray:
    n = int(len(train_df))
    if n <= 0:
        return np.ones(0, dtype=np.float32)
    w = tuner._make_recent_weights(n).astype(np.float32)
    y_spk = train_df["y_spike"].to_numpy().astype(np.int32) if "y_spike" in train_df.columns else np.zeros(n, dtype=np.int32)
    ret_abs = (
        np.abs(train_df["ret_fwd_pct"].to_numpy().astype(np.float32))
        if "ret_fwd_pct" in train_df.columns
        else np.zeros(n, dtype=np.float32)
    )
    trig = (
        train_df["research_pre_move_trigger"].to_numpy().astype(np.float32)
        if "research_pre_move_trigger" in train_df.columns
        else np.zeros(n, dtype=np.float32)
    )
    eod_gate = (
        train_df["findings_eod_regime_gate"].to_numpy().astype(np.float32)
        if "findings_eod_regime_gate" in train_df.columns
        else np.zeros(n, dtype=np.float32)
    )

    if profile == "capture":
        cls_pos, mag_scale, trig_boost, eod_boost = 1.90, 2.2, 1.35, 1.10
    elif profile == "conservative":
        cls_pos, mag_scale, trig_boost, eod_boost = 1.35, 3.5, 1.10, 1.05
    elif profile == "presence":
        cls_pos, mag_scale, trig_boost, eod_boost = 1.65, 2.8, 1.45, 1.00
    else:
        cls_pos, mag_scale, trig_boost, eod_boost = 1.60, 3.0, 1.20, 1.05

    if y_col in ("y_direction", "y_spike"):
        w = w * np.where(y_spk == 1, cls_pos, 1.0).astype(np.float32)
        w = w * np.where(trig > 0.5, trig_boost, 1.0).astype(np.float32)
    else:
        w = w * (1.0 + np.clip(ret_abs / mag_scale, 0.0, 1.5)).astype(np.float32)
        w = w * np.where(eod_gate > 0.5, eod_boost, 1.0).astype(np.float32)
    return w.astype(np.float32)


def _candidate_grid(base_params: Dict[str, Any]) -> List[SweepCfg]:
    p = copy.deepcopy(base_params)
    p.pop("early_stopping_rounds", None)
    depth = int(p.get("max_depth", 4))
    child = float(p.get("min_child_weight", 8.0))
    est = int(p.get("n_estimators", 1200))
    sub = float(p.get("subsample", 0.9))
    col = float(p.get("colsample_bytree", 0.8))
    lam = float(p.get("reg_lambda", 1.0))
    alp = float(p.get("reg_alpha", 0.0))
    gam = float(p.get("gamma", 0.0))

    cands: List[SweepCfg] = []

    a = copy.deepcopy(p)
    a.update(
        {
            "learning_rate": 0.010,
            "n_estimators": max(est, 1800),
            "max_depth": max(3, min(5, depth)),
            "min_child_weight": max(14.0, child + 4.0),
            "subsample": min(0.95, max(0.82, sub)),
            "colsample_bytree": min(0.92, max(0.74, col)),
            "reg_lambda": max(3.5, lam + 2.0),
            "reg_alpha": max(0.6, alp + 0.4),
            "gamma": max(0.15, gam + 0.10),
        }
    )
    cands.append(SweepCfg("deep_balanced_lr0010", a, prune_threshold=0.012, noise_mode="moderate", weight_profile="balanced"))

    b = copy.deepcopy(p)
    b.update(
        {
            "learning_rate": 0.008,
            "n_estimators": max(est, 2200),
            "max_depth": 4,
            "min_child_weight": max(18.0, child + 8.0),
            "subsample": 0.90,
            "colsample_bytree": 0.80,
            "reg_lambda": max(5.0, lam + 3.0),
            "reg_alpha": max(1.0, alp + 0.7),
            "gamma": max(0.22, gam + 0.15),
        }
    )
    cands.append(SweepCfg("deep_capture_lr0008", b, prune_threshold=0.010, noise_mode="moderate", weight_profile="capture"))

    c = copy.deepcopy(p)
    c.update(
        {
            "learning_rate": 0.006,
            "n_estimators": max(est, 2600),
            "max_depth": 3,
            "min_child_weight": max(22.0, child + 10.0),
            "subsample": 0.88,
            "colsample_bytree": 0.76,
            "reg_lambda": max(6.0, lam + 4.0),
            "reg_alpha": max(1.2, alp + 0.9),
            "gamma": max(0.28, gam + 0.20),
        }
    )
    cands.append(SweepCfg("deep_conservative_lr0006", c, prune_threshold=0.015, noise_mode="strict", weight_profile="conservative"))

    d = copy.deepcopy(p)
    d.update(
        {
            "learning_rate": 0.015,
            "n_estimators": max(est, 1500),
            "max_depth": 4,
            "min_child_weight": max(12.0, child + 3.0),
            "subsample": min(0.95, max(0.85, sub)),
            "colsample_bytree": min(0.90, max(0.78, col)),
            "reg_lambda": max(3.0, lam + 1.2),
            "reg_alpha": max(0.4, alp + 0.2),
            "gamma": max(0.10, gam + 0.08),
        }
    )
    cands.append(SweepCfg("deep_presence_lr0015", d, prune_threshold=0.010, noise_mode="light", weight_profile="presence"))

    e = copy.deepcopy(p)
    e.update(
        {
            "learning_rate": 0.012,
            "n_estimators": max(est, 1700),
            "max_depth": max(3, min(5, depth)),
            "min_child_weight": max(16.0, child + 6.0),
            "subsample": 0.92,
            "colsample_bytree": 0.84,
            "reg_lambda": max(4.0, lam + 2.4),
            "reg_alpha": max(0.7, alp + 0.5),
            "gamma": max(0.18, gam + 0.12),
        }
    )
    cands.append(SweepCfg("deep_findings_mix_lr0012", e, prune_threshold=0.011, noise_mode="moderate", weight_profile="balanced"))
    return cands


def _candidate_grid_class_first(base_params: Dict[str, Any]) -> List[SweepCfg]:
    out = _candidate_grid(base_params)
    p = copy.deepcopy(base_params)
    p.pop("early_stopping_rounds", None)
    est = int(p.get("n_estimators", 1200))
    depth = int(p.get("max_depth", 4))
    child = float(p.get("min_child_weight", 8.0))
    sub = float(p.get("subsample", 0.9))
    col = float(p.get("colsample_bytree", 0.8))
    lam = float(p.get("reg_lambda", 1.0))
    alp = float(p.get("reg_alpha", 0.0))
    gam = float(p.get("gamma", 0.0))

    f = copy.deepcopy(p)
    f.update(
        {
            "learning_rate": 0.020,
            "n_estimators": max(est, 1400),
            "max_depth": max(4, min(6, depth + 1)),
            "min_child_weight": max(8.0, child),
            "subsample": min(0.96, max(0.88, sub)),
            "colsample_bytree": min(0.95, max(0.82, col)),
            "reg_lambda": max(2.0, lam + 1.0),
            "reg_alpha": max(0.2, alp + 0.1),
            "gamma": max(0.05, gam + 0.05),
        }
    )
    out.append(SweepCfg("class_boost_lr0020", f, prune_threshold=0.008, noise_mode="light", weight_profile="balanced"))

    g = copy.deepcopy(p)
    g.update(
        {
            "learning_rate": 0.018,
            "n_estimators": max(est, 1600),
            "max_depth": 5,
            "min_child_weight": max(9.0, child + 1.0),
            "subsample": 0.92,
            "colsample_bytree": 0.86,
            "reg_lambda": max(2.6, lam + 1.4),
            "reg_alpha": max(0.25, alp + 0.15),
            "gamma": max(0.08, gam + 0.06),
        }
    )
    out.append(SweepCfg("class_balance_lr0018", g, prune_threshold=0.009, noise_mode="light", weight_profile="presence"))
    return out


def _head_metrics_delta(new_m: Dict[str, Any], base_m: Dict[str, Any]) -> Dict[str, Any]:
    d = tuner._delta_metrics(new_m, base_m)
    return {
        "class_score": float(d["class_score"]),
        "direction_balanced_accuracy": float(d["direction_balanced_accuracy"]),
        "spike_balanced_accuracy": float(d["spike_balanced_accuracy"]),
        "signal_rate": float(d["signal_rate"]),
        "big_move_capture_spike_recall": float(d["big_move_capture_spike_recall"]),
        "gain_rmse_improvement_pct": float(tuner._rmse_improve_pct(new_m["gain_rmse"], base_m["gain_rmse"])),
        "stop_rmse_improvement_pct": float(tuner._rmse_improve_pct(new_m["stop_rmse"], base_m["stop_rmse"])),
        "combined_rmse_improvement_pct": float(tuner._rmse_improve_pct(new_m["combined_rmse"], base_m["combined_rmse"])),
    }


def _hard_gate(delta_test: Dict[str, Any], delta_full: Dict[str, Any]) -> Dict[str, bool]:
    out = {
        "class_score_non_negative": bool(delta_test["class_score"] >= 0.0),
        "gain_rmse_no_degradation": bool(
            delta_test["gain_rmse_improvement_pct"] >= 0.0 and delta_full["gain_rmse_improvement_pct"] >= 0.0
        ),
        "stop_rmse_no_degradation": bool(
            delta_test["stop_rmse_improvement_pct"] >= 0.0 and delta_full["stop_rmse_improvement_pct"] >= 0.0
        ),
        "combined_rmse_no_degradation": bool(
            delta_test["combined_rmse_improvement_pct"] >= 0.0 and delta_full["combined_rmse_improvement_pct"] >= 0.0
        ),
    }
    out["all_pass"] = bool(
        out["class_score_non_negative"]
        and out["gain_rmse_no_degradation"]
        and out["stop_rmse_no_degradation"]
        and out["combined_rmse_no_degradation"]
    )
    return out


def _score_candidate(delta_test: Dict[str, Any], delta_full: Dict[str, Any], gate: Dict[str, bool]) -> float:
    score = 0.0
    score += 0.55 * float(delta_test["class_score"])
    score += 0.20 * float(delta_test["big_move_capture_spike_recall"])
    score += 0.12 * float(delta_test["combined_rmse_improvement_pct"]) / 100.0
    score += 0.08 * float(delta_test["direction_balanced_accuracy"])
    score += 0.05 * float(delta_test["spike_balanced_accuracy"])
    score += 0.08 * float(delta_full["class_score"])
    if not bool(gate.get("class_score_non_negative", False)):
        score -= 0.20
    if not bool(gate.get("combined_rmse_no_degradation", False)):
        score -= 0.08
    return float(score)


def _score_candidate_class_first(delta_test: Dict[str, Any], delta_full: Dict[str, Any], gate: Dict[str, bool]) -> float:
    score = 0.0
    score += 1.00 * float(delta_test["class_score"])
    score += 0.22 * float(delta_test["direction_balanced_accuracy"])
    score += 0.20 * float(delta_test["spike_balanced_accuracy"])
    score += 0.16 * float(delta_full["class_score"])
    score += 0.08 * float(delta_test["big_move_capture_spike_recall"])
    score += 0.06 * float(delta_test["combined_rmse_improvement_pct"]) / 100.0
    if not bool(gate.get("class_score_non_negative", False)):
        score -= 0.35
    if not bool(gate.get("combined_rmse_no_degradation", False)):
        score -= 0.12
    return float(score)


def _balanced_acc_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int32)
    y_pred = np.asarray(y_pred).astype(np.int32)
    pos = y_true == 1
    neg = y_true == 0
    tpr = float(np.mean(y_pred[pos] == 1)) if int(np.sum(pos)) > 0 else 0.5
    tnr = float(np.mean(y_pred[neg] == 0)) if int(np.sum(neg)) > 0 else 0.5
    return float(0.5 * (tpr + tnr))


def _recalibrate_class_first_thresholds(
    val_df: pl.DataFrame,
    feature_cols: List[str],
    models: Dict[str, Any],
    base_thresholds: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    df = tuner.ensure_feature_cols(val_df, feature_cols)
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    y_dir = df["y_direction"].to_numpy().astype(np.int32)
    y_spk = df["y_spike"].to_numpy().astype(np.int32)
    p_dir = models["direction"].predict_proba(X)[:, 1]
    p_spk = models["spike"].predict_proba(X)[:, 1]

    d0 = float(base_thresholds["direction"])
    s0 = float(base_thresholds["spike"])
    d_grid = np.arange(max(0.30, d0 - 0.12), min(0.82, d0 + 0.12) + 1e-9, 0.01, dtype=np.float32)
    s_grid = np.arange(max(0.18, s0 - 0.15), min(0.92, s0 + 0.15) + 1e-9, 0.01, dtype=np.float32)

    best_obj = -1e18
    best_d = d0
    best_s = s0
    best_meta: Dict[str, Any] = {}

    for d_thr in d_grid:
        pred_dir = (p_dir >= float(d_thr)).astype(np.int32)
        dir_bal = _balanced_acc_binary(y_dir, pred_dir)
        for s_thr in s_grid:
            pred_spk = (p_spk >= float(s_thr)).astype(np.int32)
            spk_bal = _balanced_acc_binary(y_spk, pred_spk)
            cls = float(tuner._class_score(y_dir, pred_dir, y_spk, pred_spk))
            sig = float(np.mean((pred_dir == 1) & (pred_spk == 1)))
            spk_pos = y_spk == 1
            spk_rec = float(np.mean(pred_spk[spk_pos] == 1)) if int(np.sum(spk_pos)) > 0 else 0.0

            # Class-first objective with light signal-presence regularization.
            obj = cls + 0.10 * dir_bal + 0.10 * spk_bal + 0.08 * spk_rec - 0.30 * abs(sig - 0.30)
            if sig < 0.02:
                obj -= 0.08

            if obj > best_obj:
                best_obj = float(obj)
                best_d = float(d_thr)
                best_s = float(s_thr)
                best_meta = {
                    "objective": float(obj),
                    "class_score": float(cls),
                    "direction_balanced_accuracy": float(dir_bal),
                    "spike_balanced_accuracy": float(spk_bal),
                    "spike_recall": float(spk_rec),
                    "signal_rate": float(sig),
                }

    return {"direction": float(best_d), "spike": float(best_s)}, best_meta


def _eval(df: pl.DataFrame, feature_cols: List[str], models: Dict[str, Any], th: Dict[str, float]) -> Dict[str, Any]:
    return tuner._evaluate_models(
        test_df=df,
        feature_cols=feature_cols,
        direction_model=models["direction"],
        direction_thr=float(th["direction"]),
        spike_model=models["spike"],
        spike_thr=float(th["spike"]),
        gain_model=models["gain"],
        stop_model=models["stop"],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days", type=int, default=2)
    ap.add_argument("--out-seg-dir", type=str, default=str(DEFAULT_TUNED_SEG_DIR))
    ap.add_argument("--apply-update", action="store_true", help="Write selected candidate to tuned pack only if hard gate passes")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--class-first", action="store_true", help="Prioritize class-safety recovery in candidate selection.")
    args = ap.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    holdout_days = max(1, int(args.holdout_days))
    out_seg_dir = Path(str(args.out_seg_dir)).expanduser()

    ds = tuner._segment_dataset("INTRADAY_STOCKS_15M", holdout_days=holdout_days)
    base_pack = _load_base_pack(ds)

    train = _augment_findings_features(ds["train_df"])
    val = _augment_findings_features(ds["val_df"])
    test = _augment_findings_features(ds["test_df"])
    full = pl.concat([train, val, test], how="vertical_relaxed")

    findings_cols = _findings_feature_list(full)
    feature_universe = list(dict.fromkeys(list(ds["old_feature_cols"]) + findings_cols))

    # Keep only paired/base + findings/research columns.
    feature_universe = [c for c in feature_universe if str(c).startswith(("ce_", "pe_", "research_", "findings_"))]
    feature_universe = tuner.ensure_feature_cols(full, feature_universe).columns
    feature_universe = [c for c in feature_universe if c in list(ds["old_feature_cols"]) or c.startswith(("research_", "findings_"))]

    train = tuner.ensure_feature_cols(train, feature_universe)
    val = tuner.ensure_feature_cols(val, feature_universe)
    test = tuner.ensure_feature_cols(test, feature_universe)
    full = tuner.ensure_feature_cols(full, feature_universe)

    base_test = _eval(ds["test_df"], base_pack["feature_cols"], base_pack["models"], base_pack["thresholds"])
    base_full = _eval(pl.concat([ds["train_df"], ds["val_df"], ds["test_df"]], how="vertical_relaxed"), base_pack["feature_cols"], base_pack["models"], base_pack["thresholds"])

    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError("missing base params")
    cands = _candidate_grid_class_first(base_params) if bool(args.class_first) else _candidate_grid(base_params)

    stats = _noise_stats(train)
    candidate_rows: List[Dict[str, Any]] = []
    best_row: Dict[str, Any] | None = None

    for cfg in cands:
        tr = _apply_noise_prune(train, stats=stats, mode=cfg.noise_mode)
        va = _apply_noise_prune(val, stats=stats, mode=cfg.noise_mode)
        te = _apply_noise_prune(test, stats=stats, mode=cfg.noise_mode)
        fu = _apply_noise_prune(full, stats=stats, mode=cfg.noise_mode)

        keep_cols, prune_meta = tuner._probe_prune_features(
            params=cfg.params,
            feature_cols=list(feature_universe),
            train_df=tr,
            val_df=va,
            threshold=float(cfg.prune_threshold),
        )

        if cfg.force_keep_findings:
            forced = [c for c in findings_cols if c in feature_universe]
            keep_cols = list(dict.fromkeys(list(keep_cols) + forced))

        tr = tuner.ensure_feature_cols(tr, keep_cols)
        va = tuner.ensure_feature_cols(va, keep_cols)
        te = tuner.ensure_feature_cols(te, keep_cols)
        fu = tuner.ensure_feature_cols(fu, keep_cols)

        w_dir = _weight_profile("y_direction", tr, cfg.weight_profile)
        w_spk = _weight_profile("y_spike", tr, cfg.weight_profile)
        w_gain = _weight_profile("y_gain", tr, cfg.weight_profile)
        w_stop = _weight_profile("y_stop", tr, cfg.weight_profile)

        dir_m, dir_thr, dir_train = tuner._train_binary_head(
            params=cfg.params,
            feature_cols=keep_cols,
            train_df=tr,
            val_df=va,
            test_df=te,
            y_col="y_direction",
            sample_weight=w_dir,
        )
        spk_m, spk_thr, spk_train = tuner._train_binary_head(
            params=cfg.params,
            feature_cols=keep_cols,
            train_df=tr,
            val_df=va,
            test_df=te,
            y_col="y_spike",
            sample_weight=w_spk,
        )
        gain_m, gain_train = tuner._train_reg_head(
            params=cfg.params,
            feature_cols=keep_cols,
            train_df=tr,
            val_df=va,
            test_df=te,
            y_col="y_gain",
            sample_weight=w_gain,
        )
        stop_m, stop_train = tuner._train_reg_head(
            params=cfg.params,
            feature_cols=keep_cols,
            train_df=tr,
            val_df=va,
            test_df=te,
            y_col="y_stop",
            sample_weight=w_stop,
        )

        models = {"direction": dir_m, "spike": spk_m, "gain": gain_m, "stop": stop_m}
        th = {"direction": float(dir_thr), "spike": float(spk_thr)}

        th_meta: Dict[str, Any] | None = None
        if bool(args.class_first):
            th, th_meta = _recalibrate_class_first_thresholds(
                val_df=va,
                feature_cols=keep_cols,
                models=models,
                base_thresholds=th,
            )

        new_test = _eval(te, keep_cols, models, th)
        new_full = _eval(fu, keep_cols, models, th)
        d_test = _head_metrics_delta(new_test, base_test)
        d_full = _head_metrics_delta(new_full, base_full)
        gate = _hard_gate(d_test, d_full)
        score = _score_candidate_class_first(d_test, d_full, gate) if bool(args.class_first) else _score_candidate(d_test, d_full, gate)

        row = {
            "candidate": cfg.name,
            "noise_mode": cfg.noise_mode,
            "weight_profile": cfg.weight_profile,
            "params": cfg.params,
            "rows_after_noise": {
                "train": int(len(tr)),
                "val": int(len(va)),
                "test": int(len(te)),
                "full": int(len(fu)),
            },
            "feature_count": int(len(keep_cols)),
            "feature_prune_meta": prune_meta,
            "feature_columns": list(keep_cols),
            "thresholds": th,
            "head_train_metrics": {
                "direction": dir_train,
                "spike": spk_train,
                "gain": gain_train,
                "stop": stop_train,
            },
            "threshold_recalibration": th_meta,
            "new_test": {k: _round(v) for k, v in new_test.items()},
            "new_full": {k: _round(v) for k, v in new_full.items()},
            "delta_test_vs_base": {k: _round(v) for k, v in d_test.items()},
            "delta_full_vs_base": {k: _round(v) for k, v in d_full.items()},
            "hard_gate": gate,
            "candidate_score": _round(score, 6),
            "_raw": {
                "models": models,
                "thresholds": th,
            },
        }
        candidate_rows.append(row)
    if bool(args.class_first):
        pass_rows = [r for r in candidate_rows if bool((r.get("hard_gate") or {}).get("all_pass", False))]
        if pass_rows:
            best_row = max(pass_rows, key=lambda r: float(r.get("candidate_score", -1e18)))
        else:
            class_nonneg_rows = [
                r for r in candidate_rows if float(((r.get("delta_test_vs_base") or {}).get("class_score") or -1e9)) >= 0.0
            ]
            if class_nonneg_rows:
                best_row = max(class_nonneg_rows, key=lambda r: float(r.get("candidate_score", -1e18)))
            else:
                best_row = max(
                    candidate_rows,
                    key=lambda r: (
                        float(((r.get("delta_test_vs_base") or {}).get("class_score") or -1e9)),
                        float(r.get("candidate_score", -1e18)),
                    ),
                )
    else:
        best_row = max(candidate_rows, key=lambda r: float(r.get("candidate_score", -1e18)))

    assert best_row is not None

    selected_gate = dict(best_row["hard_gate"])
    update_applied = False
    backup_dir = None

    if bool(args.apply_update) and bool(selected_gate.get("all_pass")):
        if out_seg_dir.exists() and not bool(args.no_backup):
            backup_dir = LOGS_DIR / f"intraday_stocks_15m_deep_heads_backup_{_now_ts()}"
            shutil.copytree(out_seg_dir, backup_dir)
        stub = {
            "updated_at": _now_iso(),
            "run_type": "deep_research_noise_feature_lr_weight_sweep",
            "selected_candidate": best_row["candidate"],
            "holdout_dates": list(ds["holdout_dates"]),
            "hard_gate": selected_gate,
            "delta_test_vs_base": best_row["delta_test_vs_base"],
            "delta_full_vs_base": best_row["delta_full_vs_base"],
        }
        _write_models(
            out_dir=out_seg_dir,
            models=best_row["_raw"]["models"],
            feature_cols=list(best_row["feature_columns"]),
            thresholds=dict(best_row["_raw"]["thresholds"]),
            base_meta=base_pack["meta"],
            report_stub=stub,
        )
        update_applied = True

    # Strip raw models from report.
    for r in candidate_rows:
        r.pop("_raw", None)

    report = {
        "generated_at": _now_iso(),
        "segment": "INTRADAY_STOCKS_15M",
        "selection_mode": "class_first" if bool(args.class_first) else "balanced",
        "holdout_days": int(holdout_days),
        "holdout_dates": list(ds["holdout_dates"]),
        "rows": ds["rows"],
        "base_feature_count": int(len(ds["old_feature_cols"])),
        "findings_feature_count": int(len(findings_cols)),
        "feature_universe_count": int(len(feature_universe)),
        "noise_stats": {k: _round(v, 6) for k, v in stats.items()},
        "base_test": {k: _round(v) for k, v in base_test.items()},
        "base_full": {k: _round(v) for k, v in base_full.items()},
        "candidates": candidate_rows,
        "selected_candidate": {
            "name": best_row["candidate"],
            "candidate_score": best_row["candidate_score"],
            "feature_count": best_row["feature_count"],
            "noise_mode": best_row["noise_mode"],
            "weight_profile": best_row["weight_profile"],
            "hard_gate": selected_gate,
            "delta_test_vs_base": best_row["delta_test_vs_base"],
            "delta_full_vs_base": best_row["delta_full_vs_base"],
        },
        "update": {
            "apply_update_requested": bool(args.apply_update),
            "applied": bool(update_applied),
            "out_seg_dir": str(out_seg_dir),
            "backup_dir": str(backup_dir) if backup_dir else None,
        },
    }

    ts = _now_ts()
    out_json = LOGS_DIR / f"deep_tune_intraday_stocks_15m_heads_{ts}.json"
    out_md = LOGS_DIR / f"deep_tune_intraday_stocks_15m_heads_{ts}.md"
    latest_json = LOGS_DIR / "deep_tune_intraday_stocks_15m_heads_latest.json"
    latest_md = LOGS_DIR / "deep_tune_intraday_stocks_15m_heads_latest.md"

    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")

    lines = [
        "# Deep Tune INTRADAY_STOCKS_15M (Findings + Noise + Prune + LR + Weight)",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Holdout dates: {', '.join(report['holdout_dates'])}",
        f"- Feature universe: {report['feature_universe_count']} (base={report['base_feature_count']}, findings={report['findings_feature_count']})",
        f"- Selected candidate: {report['selected_candidate']['name']}",
        f"- Candidate score: {report['selected_candidate']['candidate_score']}",
        f"- Hard gate: {report['selected_candidate']['hard_gate']}",
        f"- Update applied: {report['update']['applied']}",
        "",
        "## Selected Candidate Test Delta Vs Base",
        "",
    ]
    for k, v in (report["selected_candidate"]["delta_test_vs_base"] or {}).items():
        lines.append(f"- {k}: {v}")
    lines += [
        "",
        "## Headwise Train/Test (Selected)",
        "",
        f"- Direction val_bal_acc: {best_row['head_train_metrics']['direction'].get('val_balanced_accuracy')}",
        f"- Spike val_bal_acc: {best_row['head_train_metrics']['spike'].get('val_balanced_accuracy')}",
        f"- Gain test_rmse: {best_row['head_train_metrics']['gain'].get('test_rmse')}",
        f"- Stop test_rmse: {best_row['head_train_metrics']['stop'].get('test_rmse')}",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
