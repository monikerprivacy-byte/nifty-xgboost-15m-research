#!/usr/bin/env python3
"""
Research-only selective feature-family geometry ablation for INTRADAY_INDEX_15M.

Goal:
- test whether broader geometry families help the current index lane when applied
  selectively to the strongest feature groups instead of adding angle everywhere.

What it does:
- loads the current intraday index training lane
- keeps the deployed ultra feature family as control
- builds pair-frame geometry overlays on top of current engineered features:
  - trend geometry
  - volume geometry
  - CE/PE divergence geometry
  - intraday structure geometry
- compares new variants against:
  - deployed current ultra models
  - retrained old-feature control with the same fixed recipe

Evaluation only: no deployment / overwrite.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import polars as pl
import xgboost as xgb

import sandbox_intraday_index_15m_option_buyer_tuner as buyer_tuner
import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from data_engine import DataEngine
from settings import DB_TABLE_NAME
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_raw_rows,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEGMENTS = ("INTRADAY_INDEX_15M",)

TREND_GEOM_FEATURES = [
    "ce_trend_geom_dist_close_ema21_pct",
    "pe_trend_geom_dist_close_ema21_pct",
    "ce_trend_geom_dist_close_sma21_pct",
    "pe_trend_geom_dist_close_sma21_pct",
    "ce_trend_geom_close_vs_mid_pct",
    "pe_trend_geom_close_vs_mid_pct",
    "ce_trend_geom_fastslow_spread_pct",
    "pe_trend_geom_fastslow_spread_pct",
    "ce_trend_geom_spread_compression_5",
    "pe_trend_geom_spread_compression_5",
    "ce_trend_geom_ema21_slope_1_pct",
    "pe_trend_geom_ema21_slope_1_pct",
    "ce_trend_geom_sma21_slope_1_pct",
    "pe_trend_geom_sma21_slope_1_pct",
    "ce_trend_geom_price_slope_1_pct",
    "pe_trend_geom_price_slope_1_pct",
    "ce_trend_geom_slope_accel_3_pct",
    "pe_trend_geom_slope_accel_3_pct",
    "ce_trend_geom_trend_strength_gap",
    "pe_trend_geom_trend_strength_gap",
    "ce_trend_geom_momentum_gap",
    "pe_trend_geom_momentum_gap",
]

VOLUME_GEOM_FEATURES = [
    "ce_vol_geom_obv_delta_1",
    "pe_vol_geom_obv_delta_1",
    "ce_vol_geom_force_delta_1",
    "pe_vol_geom_force_delta_1",
    "ce_vol_geom_vpt_delta_1",
    "pe_vol_geom_vpt_delta_1",
    "ce_vol_geom_pressure_gap",
    "pe_vol_geom_pressure_gap",
    "ce_vol_geom_flow_compression_5",
    "pe_vol_geom_flow_compression_5",
    "ce_vol_geom_oi_mom_delta_1",
    "pe_vol_geom_oi_mom_delta_1",
    "ce_vol_geom_obv_force_div",
    "pe_vol_geom_obv_force_div",
]

CEPE_GEOM_FEATURES = [
    "cepe_geom_price_ratio_pct",
    "cepe_geom_ema21_ratio_pct",
    "cepe_geom_fastslow_gap_pct",
    "cepe_geom_slope_gap_1_pct",
    "cepe_geom_force_gap_norm",
    "cepe_geom_atm_corr_gap",
    "cepe_geom_otm_divergence_gap",
    "cepe_geom_divergence_compression_5",
    "cepe_geom_pcr_slope_1",
    "cepe_geom_iv_skew_delta_1",
]

STRUCTURE_GEOM_FEATURES = [
    "ce_structure_geom_vwap_gap_slope_1",
    "pe_structure_geom_vwap_gap_slope_1",
    "ce_structure_geom_alignment_accel_3",
    "pe_structure_geom_alignment_accel_3",
    "ce_structure_geom_late_day_delta_1",
    "pe_structure_geom_late_day_delta_1",
]

VARIANTS: Dict[str, List[str]] = {
    "trend_geometry_only": list(TREND_GEOM_FEATURES),
    "volume_geometry_only": list(VOLUME_GEOM_FEATURES),
    "cepe_divergence_geometry_only": list(CEPE_GEOM_FEATURES),
    "trend_plus_volume": list(TREND_GEOM_FEATURES + VOLUME_GEOM_FEATURES),
    "trend_plus_cepe_divergence": list(TREND_GEOM_FEATURES + CEPE_GEOM_FEATURES),
    "selective_full": list(TREND_GEOM_FEATURES + VOLUME_GEOM_FEATURES + CEPE_GEOM_FEATURES + STRUCTURE_GEOM_FEATURES),
}

FIXED_PRUNE_THRESHOLD = 0.015
FIXED_WEIGHTED = True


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


def _shift(arr: np.ndarray, periods: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    if periods <= 0:
        return np.asarray(arr, dtype=np.float64)
    if arr.shape[0] > periods:
        out[periods:] = arr[:-periods]
    return out


def _safe_pct(curr: np.ndarray, prev: np.ndarray) -> np.ndarray:
    prev_safe = np.where(np.abs(prev) > 1e-9, prev, np.nan)
    out = ((curr / prev_safe) - 1.0) * 100.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _delta_norm(curr: np.ndarray, prev: np.ndarray) -> np.ndarray:
    denom = np.abs(prev) + 1.0
    out = (curr - prev) / denom
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _rolling_mean_abs(arr: np.ndarray, win: int) -> np.ndarray:
    x = np.asarray(np.abs(arr), dtype=np.float64)
    n = int(x.shape[0])
    out = np.ones(n, dtype=np.float64)
    for i in range(n):
        out[i] = float(np.mean(x[max(0, i - win + 1) : i + 1])) if n > 0 else 1.0
    return np.where(np.abs(out) > 1e-9, out, 1.0)


def _get_series(sub: pl.DataFrame, col: str) -> np.ndarray:
    if col not in sub.columns:
        return np.zeros(len(sub), dtype=np.float64)
    return np.asarray(sub.get_column(col).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0), dtype=np.float64)


def _safe_avg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64))


def _append_variant_cols(base: List[str], extras: Sequence[str]) -> List[str]:
    out = list(base)
    for c in extras:
        cc = str(c).strip()
        if cc and cc not in out:
            out.append(cc)
    return out


def _delta_summary(new_m: Dict[str, Any], old_m: Dict[str, Any]) -> Dict[str, Any]:
    d = tuner._delta_metrics(new_m, old_m)
    return {
        "class_score": _round(d.get("class_score")),
        "direction_balanced_accuracy": _round(d.get("direction_balanced_accuracy")),
        "direction_recall": _round(d.get("direction_recall")),
        "spike_recall": _round(d.get("spike_recall")),
        "signal_rate": _round(d.get("signal_rate")),
        "big_move_capture_spike_recall": _round(d.get("big_move_capture_spike_recall")),
        "combined_rmse_improvement_pct": _round(
            tuner._rmse_improve_pct(new_m.get("combined_rmse", 0.0), old_m.get("combined_rmse", 0.0))
        ),
    }


def _top_new_features(feature_cols: Sequence[str], model_bundle: Dict[str, Any], limit: int = 12) -> List[Dict[str, Any]]:
    cols = [str(c) for c in list(feature_cols or []) if str(c).strip()]
    geom_cols = [c for c in cols if "_geom_" in c]
    if not geom_cols:
        return []

    agg: Dict[str, float] = {c: 0.0 for c in geom_cols}
    for head_name in ("direction", "spike", "gain", "stop"):
        model = (model_bundle.get("models") or {}).get(head_name)
        if model is None:
            continue
        booster_model = getattr(model, "base_model", model)
        if not hasattr(booster_model, "get_booster"):
            continue
        raw = tuner._normalize_importance(booster_model.get_booster().get_score(importance_type="gain"), cols)
        for col in geom_cols:
            agg[col] += float(raw.get(col, 0.0))

    return [{"feature": k, "agg_gain": _round(v, 6)} for k, v in sorted(agg.items(), key=lambda x: x[1], reverse=True)[:limit]]


def _augment_feature_family_geometry(df_pair: pl.DataFrame, time_col: str) -> pl.DataFrame:
    req = {"symbol", "strike", "expiry_date", "ce_close", "pe_close"}
    if not req.issubset(set(df_pair.columns)):
        return df_pair.with_columns([pl.lit(0.0).alias(c) for c in list(dict.fromkeys(
            TREND_GEOM_FEATURES + VOLUME_GEOM_FEATURES + CEPE_GEOM_FEATURES + STRUCTURE_GEOM_FEATURES
        ))])

    part_cols = ["symbol", "strike", "expiry_date"]
    out = df_pair.sort(part_cols + [time_col])
    pieces: List[pl.DataFrame] = []

    for sub in out.partition_by(part_cols, maintain_order=True, as_dict=False):
        n = len(sub)
        if n <= 0:
            continue

        ce_close = _get_series(sub, "ce_close")
        pe_close = _get_series(sub, "pe_close")
        ce_ema9 = _get_series(sub, "ce_ema_9")
        pe_ema9 = _get_series(sub, "pe_ema_9")
        ce_ema21 = _get_series(sub, "ce_ema_21")
        pe_ema21 = _get_series(sub, "pe_ema_21")
        ce_sma21 = _get_series(sub, "ce_sma_21")
        pe_sma21 = _get_series(sub, "pe_sma_21")
        ce_tr20 = _get_series(sub, "ce_trend_strength_20")
        pe_tr20 = _get_series(sub, "pe_trend_strength_20")
        ce_tr30 = _get_series(sub, "ce_trend_strength_30")
        pe_tr30 = _get_series(sub, "pe_trend_strength_30")
        ce_mom3 = _get_series(sub, "ce_momentum_3")
        pe_mom3 = _get_series(sub, "pe_momentum_3")
        ce_mom5 = _get_series(sub, "ce_momentum_5")
        pe_mom5 = _get_series(sub, "pe_momentum_5")

        ce_mid = _safe_avg(ce_ema21, ce_sma21)
        pe_mid = _safe_avg(pe_ema21, pe_sma21)

        ce_fastslow_spread = _safe_pct(ce_ema9, ce_ema21)
        pe_fastslow_spread = _safe_pct(pe_ema9, pe_ema21)

        ce_spread_abs_pct = np.nan_to_num((np.abs(ce_ema9 - ce_ema21) / (np.abs(ce_close) + 1e-9)) * 100.0, nan=0.0, posinf=0.0, neginf=0.0)
        pe_spread_abs_pct = np.nan_to_num((np.abs(pe_ema9 - pe_ema21) / (np.abs(pe_close) + 1e-9)) * 100.0, nan=0.0, posinf=0.0, neginf=0.0)

        ce_ema21_slope_1 = _safe_pct(ce_ema21, _shift(ce_ema21, 1))
        pe_ema21_slope_1 = _safe_pct(pe_ema21, _shift(pe_ema21, 1))
        ce_sma21_slope_1 = _safe_pct(ce_sma21, _shift(ce_sma21, 1))
        pe_sma21_slope_1 = _safe_pct(pe_sma21, _shift(pe_sma21, 1))
        ce_price_slope_1 = _safe_pct(ce_close, _shift(ce_close, 1))
        pe_price_slope_1 = _safe_pct(pe_close, _shift(pe_close, 1))
        ce_ema9_slope_1 = _safe_pct(ce_ema9, _shift(ce_ema9, 1))
        pe_ema9_slope_1 = _safe_pct(pe_ema9, _shift(pe_ema9, 1))

        ce_force = _get_series(sub, "ce_force_index")
        pe_force = _get_series(sub, "pe_force_index")
        ce_obv = _get_series(sub, "ce_obv_5")
        pe_obv = _get_series(sub, "pe_obv_5")
        ce_obv_slope = _get_series(sub, "ce_obv_slope_3")
        pe_obv_slope = _get_series(sub, "pe_obv_slope_3")
        ce_vpt = _get_series(sub, "ce_volume_price_trend")
        pe_vpt = _get_series(sub, "pe_volume_price_trend")
        ce_vol_ratio = _get_series(sub, "ce_volume_ma_ratio_3")
        pe_vol_ratio = _get_series(sub, "pe_volume_ma_ratio_3")
        ce_oi_ratio = _get_series(sub, "ce_oi_ma_ratio_3")
        pe_oi_ratio = _get_series(sub, "pe_oi_ma_ratio_3")
        ce_oi_mom = _get_series(sub, "ce_oi_change_momentum")
        pe_oi_mom = _get_series(sub, "pe_oi_change_momentum")

        pcr_base = _safe_avg(_get_series(sub, "ce_pcr_volume"), _get_series(sub, "pe_pcr_volume"))
        iv_skew_base = _safe_avg(_get_series(sub, "ce_iv_skew"), _get_series(sub, "pe_iv_skew"))
        ce_atm_corr = _get_series(sub, "ce_ce_atm_corr_5")
        pe_atm_corr = _get_series(sub, "pe_pe_atm_corr_5")
        ce_otm_div = _get_series(sub, "ce_ce_otm_divergence")
        pe_otm_div = _get_series(sub, "pe_pe_otm_divergence")

        ce_vwap_gap = _get_series(sub, "ce_close_vwap_gap_15m")
        pe_vwap_gap = _get_series(sub, "pe_close_vwap_gap_15m")
        ce_align = _get_series(sub, "ce_trend_alignment_15m_daily")
        pe_align = _get_series(sub, "pe_trend_alignment_15m_daily")
        ce_late = _get_series(sub, "ce_late_day_momentum_4")
        pe_late = _get_series(sub, "pe_late_day_momentum_4")

        ce_part = {
            "ce_trend_geom_dist_close_ema21_pct": np.clip(_safe_pct(ce_close, ce_ema21), -50.0, 50.0),
            "ce_trend_geom_dist_close_sma21_pct": np.clip(_safe_pct(ce_close, ce_sma21), -50.0, 50.0),
            "ce_trend_geom_close_vs_mid_pct": np.clip(_safe_pct(ce_close, ce_mid), -50.0, 50.0),
            "ce_trend_geom_fastslow_spread_pct": np.clip(ce_fastslow_spread, -40.0, 40.0),
            "ce_trend_geom_spread_compression_5": np.clip(ce_spread_abs_pct / _rolling_mean_abs(ce_spread_abs_pct, 5), 0.0, 5.0),
            "ce_trend_geom_ema21_slope_1_pct": np.clip(ce_ema21_slope_1, -25.0, 25.0),
            "ce_trend_geom_sma21_slope_1_pct": np.clip(ce_sma21_slope_1, -25.0, 25.0),
            "ce_trend_geom_price_slope_1_pct": np.clip(ce_price_slope_1, -25.0, 25.0),
            "ce_trend_geom_slope_accel_3_pct": np.clip(ce_ema9_slope_1 - ce_ema21_slope_1, -30.0, 30.0),
            "ce_trend_geom_trend_strength_gap": np.clip(ce_tr20 - ce_tr30, -20.0, 20.0),
            "ce_trend_geom_momentum_gap": np.clip(ce_mom3 - ce_mom5, -30.0, 30.0),
            "ce_vol_geom_obv_delta_1": np.clip(_delta_norm(ce_obv, _shift(ce_obv, 1)), -30.0, 30.0),
            "ce_vol_geom_force_delta_1": np.clip(_delta_norm(ce_force, _shift(ce_force, 1)), -30.0, 30.0),
            "ce_vol_geom_vpt_delta_1": np.clip(_delta_norm(ce_vpt, _shift(ce_vpt, 1)), -30.0, 30.0),
            "ce_vol_geom_pressure_gap": np.clip(ce_vol_ratio - ce_oi_ratio, -10.0, 10.0),
            "ce_vol_geom_flow_compression_5": np.clip(np.abs(ce_force) / _rolling_mean_abs(ce_force, 5), 0.0, 5.0),
            "ce_vol_geom_oi_mom_delta_1": np.clip(_delta_norm(ce_oi_mom, _shift(ce_oi_mom, 1)), -20.0, 20.0),
            "ce_vol_geom_obv_force_div": np.clip(ce_obv_slope - _delta_norm(ce_force, _shift(ce_force, 1)), -30.0, 30.0),
            "ce_structure_geom_vwap_gap_slope_1": np.clip(_delta_norm(ce_vwap_gap, _shift(ce_vwap_gap, 1)), -20.0, 20.0),
            "ce_structure_geom_alignment_accel_3": np.clip(_delta_norm(ce_align, _shift(ce_align, 1)) - _delta_norm(ce_align, _shift(ce_align, 3)), -20.0, 20.0),
            "ce_structure_geom_late_day_delta_1": np.clip(_delta_norm(ce_late, _shift(ce_late, 1)), -20.0, 20.0),
        }

        pe_part = {
            "pe_trend_geom_dist_close_ema21_pct": np.clip(_safe_pct(pe_close, pe_ema21), -50.0, 50.0),
            "pe_trend_geom_dist_close_sma21_pct": np.clip(_safe_pct(pe_close, pe_sma21), -50.0, 50.0),
            "pe_trend_geom_close_vs_mid_pct": np.clip(_safe_pct(pe_close, pe_mid), -50.0, 50.0),
            "pe_trend_geom_fastslow_spread_pct": np.clip(pe_fastslow_spread, -40.0, 40.0),
            "pe_trend_geom_spread_compression_5": np.clip(pe_spread_abs_pct / _rolling_mean_abs(pe_spread_abs_pct, 5), 0.0, 5.0),
            "pe_trend_geom_ema21_slope_1_pct": np.clip(pe_ema21_slope_1, -25.0, 25.0),
            "pe_trend_geom_sma21_slope_1_pct": np.clip(pe_sma21_slope_1, -25.0, 25.0),
            "pe_trend_geom_price_slope_1_pct": np.clip(pe_price_slope_1, -25.0, 25.0),
            "pe_trend_geom_slope_accel_3_pct": np.clip(pe_ema9_slope_1 - pe_ema21_slope_1, -30.0, 30.0),
            "pe_trend_geom_trend_strength_gap": np.clip(pe_tr20 - pe_tr30, -20.0, 20.0),
            "pe_trend_geom_momentum_gap": np.clip(pe_mom3 - pe_mom5, -30.0, 30.0),
            "pe_vol_geom_obv_delta_1": np.clip(_delta_norm(pe_obv, _shift(pe_obv, 1)), -30.0, 30.0),
            "pe_vol_geom_force_delta_1": np.clip(_delta_norm(pe_force, _shift(pe_force, 1)), -30.0, 30.0),
            "pe_vol_geom_vpt_delta_1": np.clip(_delta_norm(pe_vpt, _shift(pe_vpt, 1)), -30.0, 30.0),
            "pe_vol_geom_pressure_gap": np.clip(pe_vol_ratio - pe_oi_ratio, -10.0, 10.0),
            "pe_vol_geom_flow_compression_5": np.clip(np.abs(pe_force) / _rolling_mean_abs(pe_force, 5), 0.0, 5.0),
            "pe_vol_geom_oi_mom_delta_1": np.clip(_delta_norm(pe_oi_mom, _shift(pe_oi_mom, 1)), -20.0, 20.0),
            "pe_vol_geom_obv_force_div": np.clip(pe_obv_slope - _delta_norm(pe_force, _shift(pe_force, 1)), -30.0, 30.0),
            "pe_structure_geom_vwap_gap_slope_1": np.clip(_delta_norm(pe_vwap_gap, _shift(pe_vwap_gap, 1)), -20.0, 20.0),
            "pe_structure_geom_alignment_accel_3": np.clip(_delta_norm(pe_align, _shift(pe_align, 1)) - _delta_norm(pe_align, _shift(pe_align, 3)), -20.0, 20.0),
            "pe_structure_geom_late_day_delta_1": np.clip(_delta_norm(pe_late, _shift(pe_late, 1)), -20.0, 20.0),
        }

        cepe_otm_gap = ce_otm_div - pe_otm_div
        pair_part = {
            "cepe_geom_price_ratio_pct": np.clip(_safe_pct(ce_close, pe_close), -80.0, 80.0),
            "cepe_geom_ema21_ratio_pct": np.clip(_safe_pct(ce_ema21, pe_ema21), -80.0, 80.0),
            "cepe_geom_fastslow_gap_pct": np.clip(ce_fastslow_spread - pe_fastslow_spread, -50.0, 50.0),
            "cepe_geom_slope_gap_1_pct": np.clip(ce_ema21_slope_1 - pe_ema21_slope_1, -40.0, 40.0),
            "cepe_geom_force_gap_norm": np.clip((ce_force - pe_force) / (np.abs(ce_force) + np.abs(pe_force) + 1.0), -3.0, 3.0),
            "cepe_geom_atm_corr_gap": np.clip(ce_atm_corr - pe_atm_corr, -4.0, 4.0),
            "cepe_geom_otm_divergence_gap": np.clip(cepe_otm_gap, -6.0, 6.0),
            "cepe_geom_divergence_compression_5": np.clip(np.abs(cepe_otm_gap) / _rolling_mean_abs(cepe_otm_gap, 5), 0.0, 5.0),
            "cepe_geom_pcr_slope_1": np.clip(_delta_norm(pcr_base, _shift(pcr_base, 1)), -20.0, 20.0),
            "cepe_geom_iv_skew_delta_1": np.clip(_delta_norm(iv_skew_base, _shift(iv_skew_base, 1)), -20.0, 20.0),
        }

        feat_df = sub.select(part_cols + [time_col]).with_columns(
            [pl.Series(name, values) for name, values in {**ce_part, **pe_part, **pair_part}.items()]
        )
        pieces.append(feat_df)

    feature_names = list(dict.fromkeys(TREND_GEOM_FEATURES + VOLUME_GEOM_FEATURES + CEPE_GEOM_FEATURES + STRUCTURE_GEOM_FEATURES))
    if not pieces:
        return out.with_columns([pl.lit(0.0).alias(c) for c in feature_names])

    geom = pl.concat(pieces, how="vertical_relaxed")
    out = out.join(geom, on=part_cols + [time_col], how="left")
    return out.with_columns([pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c) for c in feature_names])


def _segment_dataset(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    seg_dir = ROOT / "models" / "ultra_hybrid" / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src.startswith("INTRA") else DB_TABLE_NAME
    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    if not symbols:
        raise RuntimeError(f"{seg_key}: no symbols in meta")

    old_feature_cols = tuner._load_feature_cols(seg_dir)
    df_raw = load_raw_rows(table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: raw frame empty")

    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: engineered frame empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    base_features = list(de.get_feature_columns())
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

    df_pair = _augment_feature_family_geometry(df_pair, time_col=time_col)
    all_extra_cols = list(dict.fromkeys(TREND_GEOM_FEATURES + VOLUME_GEOM_FEATURES + CEPE_GEOM_FEATURES + STRUCTURE_GEOM_FEATURES))
    df_pair = ensure_feature_cols(df_pair, old_feature_cols + all_extra_cols)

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
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "holdout_dates": [str(x) for x in holdout_dates],
        "baseline_thresholds": {"direction": baseline_direction_thr, "spike": baseline_spike_thr},
        "rows": {
            "raw": int(len(df_raw)),
            "pair_total": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }


def _train_bundle(
    ds: Dict[str, Any],
    feature_cols: List[str],
    params: Dict[str, Any],
    *,
    weighted: bool,
    prune_threshold: float,
) -> Dict[str, Any]:
    pruned_cols, prune_info = tuner._probe_prune_features(
        params=params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        threshold=float(prune_threshold),
    )

    w_dir = tuner._make_sample_weight(ds["train_df"], "y_direction") if weighted else None
    w_spk = tuner._make_sample_weight(ds["train_df"], "y_spike") if weighted else None
    w_gain = tuner._make_sample_weight(ds["train_df"], "y_gain") if weighted else None
    w_stop = tuner._make_sample_weight(ds["train_df"], "y_stop") if weighted else None

    dir_model, dir_thr, dir_train = tuner._train_binary_head(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=w_dir,
    )
    spk_model, spk_thr, spk_train = tuner._train_binary_head(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=w_spk,
    )
    gain_model, gain_train = buyer_tuner._train_reg_head_robust(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=w_gain,
    )
    stop_model, stop_train = buyer_tuner._train_reg_head_robust(
        params=params,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=w_stop,
    )

    gain_model_eval, gain_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=gain_model,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_gain",
    )
    stop_model_eval, stop_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=stop_model,
        feature_cols=pruned_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_stop",
    )

    metrics = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=pruned_cols,
        direction_model=dir_model,
        direction_thr=float(dir_thr),
        spike_model=spk_model,
        spike_thr=float(spk_thr),
        gain_model=gain_model_eval,
        stop_model=stop_model_eval,
    )
    overfit = tuner._overfit_risk(dir_train, spk_train, gain_train, stop_train)
    return {
        "feature_cols": pruned_cols,
        "prune_info": {"enabled": True, "threshold": float(prune_threshold), **prune_info},
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "metrics": metrics,
        "overfit": overfit,
        "regression_mode": {
            "gain_affine_calibration": gain_cal,
            "stop_affine_calibration": stop_cal,
        },
        "models": {
            "direction": dir_model,
            "spike": spk_model,
            "gain": gain_model_eval,
            "stop": stop_model_eval,
        },
    }


def _load_deployed_baseline(ds: Dict[str, Any]) -> Dict[str, Any]:
    seg_dir = Path(ds["seg_dir"])
    d = xgb.XGBClassifier()
    d.load_model(str(seg_dir / "direction_model.json"))
    s = xgb.XGBClassifier()
    s.load_model(str(seg_dir / "spike_model.json"))
    g = xgb.XGBRegressor()
    g.load_model(str(seg_dir / "gain_model.json"))
    st = xgb.XGBRegressor()
    st.load_model(str(seg_dir / "stop_model.json"))
    metrics = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        direction_model=d,
        direction_thr=float((ds.get("baseline_thresholds") or {}).get("direction", 0.5)),
        spike_model=s,
        spike_thr=float((ds.get("baseline_thresholds") or {}).get("spike", 0.5)),
        gain_model=g,
        stop_model=st,
    )
    return {
        "feature_cols": list(ds["old_feature_cols"]),
        "thresholds": dict(ds.get("baseline_thresholds") or {}),
        "metrics": metrics,
        "models": {"direction": d, "spike": s, "gain": g, "stop": st},
    }


def _run_holdout(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    ds = _segment_dataset(seg_key=seg_key, holdout_days=holdout_days)
    base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
    if not base_params:
        raise RuntimeError(f"{seg_key}: missing base params")
    base_params.pop("early_stopping_rounds", None)
    base_params.setdefault("n_jobs", 6)
    base_params.setdefault("random_state", 42)
    base_params.setdefault("tree_method", "hist")

    deployed = _load_deployed_baseline(ds)
    old_recipe = _train_bundle(
        ds=ds,
        feature_cols=list(ds["old_feature_cols"]),
        params=base_params,
        weighted=FIXED_WEIGHTED,
        prune_threshold=FIXED_PRUNE_THRESHOLD,
    )

    variants: Dict[str, Any] = {}
    best_variant = ""
    best_objective = -1e12
    for variant_name, extras in VARIANTS.items():
        feature_cols = _append_variant_cols(list(ds["old_feature_cols"]), extras)
        bundle = _train_bundle(
            ds=ds,
            feature_cols=feature_cols,
            params=base_params,
            weighted=FIXED_WEIGHTED,
            prune_threshold=FIXED_PRUNE_THRESHOLD,
        )
        objective = buyer_tuner._option_buyer_objective(
            metrics=bundle["metrics"],
            overfit=bundle["overfit"],
            baseline_metrics=old_recipe["metrics"],
        )
        payload = {
            "feature_family": variant_name,
            "feature_count_input": int(len(feature_cols)),
            "feature_count_after_prune": int(len(bundle["feature_cols"])),
            "thresholds": {k: _round(v) for k, v in (bundle.get("thresholds") or {}).items()},
            "metrics": buyer_tuner._compact_metrics(bundle["metrics"]),
            "delta_vs_retrained_old": _delta_summary(bundle["metrics"], old_recipe["metrics"]),
            "delta_vs_deployed": _delta_summary(bundle["metrics"], deployed["metrics"]),
            "option_buyer_objective_vs_retrained_old": _round(objective, 6),
            "overfitting_risk": dict(bundle["overfit"]),
            "top_new_features": _top_new_features(bundle["feature_cols"], bundle),
        }
        variants[variant_name] = payload
        if float(objective) > best_objective:
            best_objective = float(objective)
            best_variant = variant_name

    return {
        "segment": seg_key,
        "holdout_days": int(holdout_days),
        "holdout_dates": list(ds["holdout_dates"]),
        "rows": dict(ds["rows"]),
        "fixed_recipe": {
            "params": copy.deepcopy(base_params),
            "weighted": bool(FIXED_WEIGHTED),
            "prune_threshold": float(FIXED_PRUNE_THRESHOLD),
        },
        "deployed_baseline": {
            "metrics": buyer_tuner._compact_metrics(deployed["metrics"]),
        },
        "retrained_old_same_recipe": {
            "feature_count_after_prune": int(len(old_recipe["feature_cols"])),
            "thresholds": {k: _round(v) for k, v in (old_recipe.get("thresholds") or {}).items()},
            "metrics": buyer_tuner._compact_metrics(old_recipe["metrics"]),
            "overfitting_risk": dict(old_recipe["overfit"]),
        },
        "variants": variants,
        "best_variant_vs_retrained_old": best_variant,
        "best_objective_vs_retrained_old": _round(best_objective, 6),
    }


def run_research(segments: Sequence[str], holdouts: Sequence[int]) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "evaluation_only_no_deploy",
        "goal": "test_selective_feature_family_geometry_on_intraday_index_ultra_lane",
        "segments": {},
        "aggregate_summary": {},
        "research_note": (
            "This is a selective geometry engine on current pair-frame features, not blanket angle expansion. "
            "It remains a proxy evaluation unless followed by direct contract-target replay."
        ),
    }

    for seg_key in segments:
        seg_runs: List[Dict[str, Any]] = []
        for holdout in holdouts:
            seg_runs.append(_run_holdout(seg_key=seg_key, holdout_days=int(holdout)))
        report["segments"][seg_key] = seg_runs

        agg: Dict[str, Any] = {}
        for variant_name in VARIANTS:
            obj = [float((r["variants"][variant_name]).get("option_buyer_objective_vs_retrained_old", 0.0) or 0.0) for r in seg_runs]
            class_delta = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("class_score", 0.0) or 0.0) for r in seg_runs]
            dir_delta = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("direction_balanced_accuracy", 0.0) or 0.0) for r in seg_runs]
            capture_delta = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("big_move_capture_spike_recall", 0.0) or 0.0) for r in seg_runs]
            rmse_imp = [float((r["variants"][variant_name]["delta_vs_retrained_old"]).get("combined_rmse_improvement_pct", 0.0) or 0.0) for r in seg_runs]
            wins = sum(1 for x in obj if x > 0.0)
            agg[variant_name] = {
                "wins_positive_objective": int(wins),
                "mean_objective_vs_retrained_old": _round(np.mean(np.asarray(obj, dtype=np.float64))),
                "mean_class_delta_vs_retrained_old": _round(np.mean(np.asarray(class_delta, dtype=np.float64))),
                "mean_direction_bal_delta_vs_retrained_old": _round(np.mean(np.asarray(dir_delta, dtype=np.float64))),
                "mean_big_move_capture_delta_vs_retrained_old": _round(np.mean(np.asarray(capture_delta, dtype=np.float64))),
                "mean_combined_rmse_improvement_pct_vs_retrained_old": _round(np.mean(np.asarray(rmse_imp, dtype=np.float64))),
            }
        report["aggregate_summary"][seg_key] = agg
    return report


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Selective Feature-Family Geometry Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Scope: `INTRADAY_INDEX_15M`")
    lines.append("- Control: retrained old-feature baseline with the same fixed recipe")
    lines.append("- Variants: `trend_geometry_only`, `volume_geometry_only`, `cepe_divergence_geometry_only`, `trend_plus_volume`, `trend_plus_cepe_divergence`, `selective_full`")
    lines.append("")
    lines.append("## Aggregate Summary")
    lines.append("")
    for seg_key, agg in (report.get("aggregate_summary") or {}).items():
        lines.append(f"### {seg_key}")
        for variant_name, block in agg.items():
            lines.append(
                "- `{}`: wins `{}` | mean_obj `{}` | class `{:+}` | dir_bal `{:+}` | big_move `{:+}` | combined_rmse `{:+}%`".format(
                    variant_name,
                    block.get("wins_positive_objective"),
                    block.get("mean_objective_vs_retrained_old"),
                    float(block.get("mean_class_delta_vs_retrained_old") or 0.0),
                    float(block.get("mean_direction_bal_delta_vs_retrained_old") or 0.0),
                    float(block.get("mean_big_move_capture_delta_vs_retrained_old") or 0.0),
                    float(block.get("mean_combined_rmse_improvement_pct_vs_retrained_old") or 0.0),
                )
            )
        lines.append("")
    lines.append("## Holdout Detail")
    lines.append("")
    for seg_key, runs in (report.get("segments") or {}).items():
        lines.append(f"### {seg_key}")
        for run in runs:
            lines.append(
                "- holdout `{}` dates `{}` -> best `{}` obj `{}`".format(
                    run.get("holdout_days"),
                    " .. ".join(run.get("holdout_dates") or []),
                    run.get("best_variant_vs_retrained_old"),
                    run.get("best_objective_vs_retrained_old"),
                )
            )
            for variant_name, payload in (run.get("variants") or {}).items():
                top_feat = ", ".join([str(x.get("feature")) for x in list(payload.get("top_new_features") or [])[:4]])
                lines.append(
                    "  - `{}` class `{:+}` dir `{:+}` big_move `{:+}` rmse `{:+}%` overfit `{}` top_new=`{}`".format(
                        variant_name,
                        float((payload.get("delta_vs_retrained_old") or {}).get("class_score") or 0.0),
                        float((payload.get("delta_vs_retrained_old") or {}).get("direction_balanced_accuracy") or 0.0),
                        float((payload.get("delta_vs_retrained_old") or {}).get("big_move_capture_spike_recall") or 0.0),
                        float((payload.get("delta_vs_retrained_old") or {}).get("combined_rmse_improvement_pct") or 0.0),
                        ((payload.get("overfitting_risk") or {}).get("level") or ""),
                        top_feat,
                    )
                )
        lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append("- This is still a proxy evaluation on the current pair-frame learning lane; it does not directly prove same-contract `1.5x/2.0x` uplift.")
    lines.append("- A family that wins only on short holdouts should be treated as a regime overlay, not a broad live replacement.")
    lines.append("- The key question here is whether selective geometry adds stable information beyond the current pruned feature pack.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", nargs="*", default=list(SEGMENTS))
    parser.add_argument("--holdouts", nargs="*", type=int, default=[2, 5, 10, 20])
    args = parser.parse_args()

    segments = [str(x).upper().strip() for x in (args.segments or []) if str(x).strip()]
    holdouts = [int(x) for x in (args.holdouts or []) if int(x) > 0]
    report = run_research(segments=segments, holdouts=holdouts)

    stamp = now_ts()
    json_path = LOGS_DIR / f"sandbox_feature_family_geometry_research_{stamp}.json"
    md_path = LOGS_DIR / f"sandbox_feature_family_geometry_research_{stamp}.md"
    latest_json = LOGS_DIR / "sandbox_feature_family_geometry_research_latest.json"
    latest_md = LOGS_DIR / "sandbox_feature_family_geometry_research_latest.md"

    payload = json.loads(json.dumps(report, default=json_safe))
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = _markdown(payload)
    md_path.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path)}, indent=2))


if __name__ == "__main__":
    main()
