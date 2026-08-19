#!/usr/bin/env python3
"""
Research-only NIFTY challenger using stock-weighted CE/PE volume-flow features.

Goal:
- use tracked stock option volumes with official NIFTY weights
- build XGBoost-friendly modern OBV-style features, side-separated for CE and PE
- compare NIFTY-only intraday baseline vs augmented challenger on the same overlap window

This does not mutate production models.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from data_engine import DataEngine
from evaluate_ultra_full_current import _entry_simulation, _mode_profile
from settings import DB_TABLE_NAME
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_segment_meta,
    load_raw_rows,
    resolve_feature_columns,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
    train_direction,
    train_regressor,
    train_spike,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
LOGS_DIR = ROOT / "logs"
SEG_KEY = "INTRADAY_INDEX_15M"
TARGET_SYMBOL = "NIFTY"
TRACKED_STOCK_WEIGHTS = {
    "HDFCBANK": 11.83,
    "ICICIBANK": 8.58,
    "RELIANCE": 8.20,
    "BHARTIARTL": 4.56,
    "SBIN": 4.34,
    "AXISBANK": 3.46,
    "KOTAKBANK": 2.66,
    "BAJFINANCE": 2.30,
}
TOTAL_TRACKED_WEIGHT = float(sum(TRACKED_STOCK_WEIGHTS.values()) or 1.0)
TRACKED_STOCK_WEIGHT_NORM = {
    symbol: float(weight) / TOTAL_TRACKED_WEIGHT for symbol, weight in TRACKED_STOCK_WEIGHTS.items()
}
STOCK_OBV_FEATURES = [
    "stockw_ce_obv_step_z",
    "stockw_pe_obv_step_z",
    "stockw_ce_obv_slope_3",
    "stockw_pe_obv_slope_3",
    "stockw_ce_flow_impulse",
    "stockw_pe_flow_impulse",
    "stockw_ce_breadth",
    "stockw_pe_breadth",
    "stockw_ce_cov",
    "stockw_pe_cov",
    "stockw_ce_active_names",
    "stockw_pe_active_names",
    "stockw_obv_step_spread",
    "stockw_flow_impulse_spread",
    "stockw_breadth_spread",
    "stockw_dual_heat",
]
FEATURE_PACKS = {
    "full": list(STOCK_OBV_FEATURES),
    "pe_focus": [
        "stockw_pe_obv_step_z",
        "stockw_pe_obv_slope_3",
        "stockw_pe_flow_impulse",
        "stockw_pe_breadth",
        "stockw_pe_cov",
        "stockw_flow_impulse_spread",
        "stockw_obv_step_spread",
        "stockw_dual_heat",
    ],
    "spread_conflict": [
        "stockw_obv_step_spread",
        "stockw_flow_impulse_spread",
        "stockw_breadth_spread",
        "stockw_dual_heat",
        "stockw_ce_cov",
        "stockw_pe_cov",
    ],
    "breadth_cov": [
        "stockw_ce_breadth",
        "stockw_pe_breadth",
        "stockw_breadth_spread",
        "stockw_ce_cov",
        "stockw_pe_cov",
        "stockw_dual_heat",
    ],
    "slope_only": [
        "stockw_ce_obv_slope_3",
        "stockw_pe_obv_slope_3",
        "stockw_obv_step_spread",
        "stockw_flow_impulse_spread",
        "stockw_dual_heat",
    ],
}
VOL_BASE_WIN = 5
ZS_WIN = 10


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    return str(obj)


def _booster_gain_map(model: xgb.XGBModel, feature_cols: List[str]) -> Dict[str, float]:
    raw = model.get_booster().get_score(importance_type="gain") or {}
    out: Dict[str, float] = {}
    for key, val in raw.items():
        if not (isinstance(key, str) and key.startswith("f")):
            continue
        try:
            idx = int(key[1:])
        except Exception:
            continue
        if 0 <= idx < len(feature_cols):
            out[feature_cols[idx]] = float(val)
    return out


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    w = weights.astype(float).to_numpy()
    v = values.astype(float).to_numpy()
    denom = float(np.sum(w))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(v * w) / denom)


def _load_research_raw() -> tuple[pl.DataFrame, pl.DataFrame, str, Dict[str, Any], List[str]]:
    seg_dir = ULTRA_DIR / SEG_KEY.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(SEG_KEY, seg_meta)
    table = intraday_research_table() if src_type.startswith("INTRA") else DB_TABLE_NAME
    base_features = list(DataEngine().get_feature_columns())

    nifty_raw = load_raw_rows(table, [TARGET_SYMBOL])
    nifty_raw = apply_intraday_quality_filter(nifty_raw, SEG_KEY)
    if nifty_raw.is_empty():
        raise RuntimeError("NIFTY intraday raw data empty after quality filter")

    stock_raw = load_raw_rows(table, list(TRACKED_STOCK_WEIGHTS.keys()))
    stock_raw = apply_intraday_quality_filter(stock_raw, "INTRADAY_STOCKS_15M")
    if stock_raw.is_empty():
        raise RuntimeError("Tracked stock raw data empty after quality filter")

    return nifty_raw, stock_raw, src_type, seg_meta, base_features


def _prepare_stock_side_features(stock_raw: pl.DataFrame) -> pd.DataFrame:
    keep_cols = ["ts", "date", "symbol", "strike", "option_type", "expiry_date", "close", "vol", "oi", "underlying_price"]
    pdf = stock_raw.select([c for c in keep_cols if c in stock_raw.columns]).to_pandas()
    if pdf.empty:
        raise RuntimeError("No stock rows available for weighted OBV research")

    pdf["ts"] = pd.to_datetime(pdf["ts"])
    pdf["date"] = pd.to_datetime(pdf["date"]).dt.date
    pdf["expiry_date"] = pd.to_datetime(pdf["expiry_date"]).dt.date
    pdf["days_to_expiry"] = (pd.to_datetime(pdf["expiry_date"]) - pd.to_datetime(pdf["date"])).dt.days
    pdf = pdf[pdf["days_to_expiry"] >= 0].copy()
    if pdf.empty:
        raise RuntimeError("No non-expired stock rows available")

    pdf["min_dte"] = pdf.groupby(["symbol", "option_type", "ts"])["days_to_expiry"].transform("min")
    pdf = pdf[pdf["days_to_expiry"] == pdf["min_dte"]].copy()
    pdf["vol_w"] = np.where(pdf["vol"].fillna(0.0).astype(float) > 0.0, pdf["vol"].astype(float), 1.0)
    pdf["close_x_vol"] = pdf["close"].astype(float) * pdf["vol_w"]

    grouped = (
        pdf.groupby(["ts", "symbol", "option_type"], as_index=False)
        .agg(
            total_vol=("vol", "sum"),
            total_oi=("oi", "sum"),
            rows=("strike", "count"),
            close_x_vol=("close_x_vol", "sum"),
            vol_w=("vol_w", "sum"),
            underlying_price=("underlying_price", "last"),
        )
    )
    grouped["vwap_close"] = np.where(
        grouped["vol_w"].astype(float) > 1e-9,
        grouped["close_x_vol"].astype(float) / grouped["vol_w"].astype(float),
        0.0,
    )
    grouped["weight_norm"] = grouped["symbol"].map(TRACKED_STOCK_WEIGHT_NORM).astype(float)
    grouped = grouped.sort_values(["symbol", "option_type", "ts"]).reset_index(drop=True)

    parts: List[pd.DataFrame] = []
    for (symbol, side), g in grouped.groupby(["symbol", "option_type"], sort=False):
        g = g.sort_values("ts").copy()
        price_ret_pct = g["vwap_close"].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100.0
        roll_vol = g["total_vol"].rolling(VOL_BASE_WIN, min_periods=2).mean().fillna(g["total_vol"].expanding().mean())
        vol_pulse = np.log1p(np.maximum(g["total_vol"].astype(float), 0.0) / (np.maximum(roll_vol.astype(float), 0.0) + 1.0))
        sign = np.sign(price_ret_pct)
        obv_step = sign * vol_pulse
        obv_state = np.cumsum(obv_step)
        obv_slope_3 = pd.Series(obv_state).diff(3).fillna(0.0)
        step_mean = pd.Series(obv_step).rolling(ZS_WIN, min_periods=3).mean()
        step_std = pd.Series(obv_step).rolling(ZS_WIN, min_periods=3).std()
        obv_step_z = ((pd.Series(obv_step) - step_mean) / (step_std + 1e-6)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        flow_impulse = obv_step * np.clip(np.abs(price_ret_pct), 0.0, 10.0)
        g["obv_step_z"] = obv_step_z.astype(float)
        g["obv_slope_3"] = obv_slope_3.astype(float)
        g["flow_impulse"] = pd.Series(flow_impulse).fillna(0.0).astype(float)
        g["breadth"] = sign.astype(float)
        g["heat"] = np.abs(obv_step).astype(float)
        parts.append(g)

    enriched = pd.concat(parts, ignore_index=True)
    side_rows: List[Dict[str, Any]] = []
    for (ts, side), g in enriched.groupby(["ts", "option_type"], sort=True):
        cov = float(g["weight_norm"].sum())
        if cov <= 1e-12:
            continue
        dyn_w = g["weight_norm"] / cov
        side_rows.append(
            {
                "ts": pd.Timestamp(ts),
                "side": str(side),
                "cov": cov,
                "active_names": int(g["symbol"].nunique()),
                "obv_step_z": _weighted_mean(g["obv_step_z"], dyn_w),
                "obv_slope_3": _weighted_mean(g["obv_slope_3"], dyn_w),
                "flow_impulse": _weighted_mean(g["flow_impulse"], dyn_w),
                "breadth": _weighted_mean(g["breadth"], dyn_w),
                "heat": _weighted_mean(g["heat"], dyn_w),
            }
        )

    side_df = pd.DataFrame(side_rows)
    if side_df.empty:
        raise RuntimeError("Weighted stock side features are empty")

    ce = side_df[side_df["side"] == "CE"].drop(columns=["side"]).rename(
        columns={
            "cov": "stockw_ce_cov",
            "active_names": "stockw_ce_active_names",
            "obv_step_z": "stockw_ce_obv_step_z",
            "obv_slope_3": "stockw_ce_obv_slope_3",
            "flow_impulse": "stockw_ce_flow_impulse",
            "breadth": "stockw_ce_breadth",
            "heat": "stockw_ce_heat",
        }
    )
    pe = side_df[side_df["side"] == "PE"].drop(columns=["side"]).rename(
        columns={
            "cov": "stockw_pe_cov",
            "active_names": "stockw_pe_active_names",
            "obv_step_z": "stockw_pe_obv_step_z",
            "obv_slope_3": "stockw_pe_obv_slope_3",
            "flow_impulse": "stockw_pe_flow_impulse",
            "breadth": "stockw_pe_breadth",
            "heat": "stockw_pe_heat",
        }
    )
    panel = ce.merge(pe, on="ts", how="outer").sort_values("ts").fillna(0.0)
    panel["stockw_obv_step_spread"] = panel["stockw_ce_obv_step_z"] - panel["stockw_pe_obv_step_z"]
    panel["stockw_flow_impulse_spread"] = panel["stockw_ce_flow_impulse"] - panel["stockw_pe_flow_impulse"]
    panel["stockw_breadth_spread"] = panel["stockw_ce_breadth"] - panel["stockw_pe_breadth"]
    panel["stockw_dual_heat"] = np.minimum(panel["stockw_ce_heat"], panel["stockw_pe_heat"])
    panel = panel.drop(columns=["stockw_ce_heat", "stockw_pe_heat"])
    return panel


def _train_variant(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: List[str],
    params: Dict[str, Any],
    spike_min_return_pct: float,
) -> Dict[str, Any]:
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feature_cols).to_numpy().astype(np.float32)

    y_train_dir = train_df["y_direction"].to_numpy().astype(np.int32)
    y_val_dir = val_df["y_direction"].to_numpy().astype(np.int32)
    y_test_dir = test_df["y_direction"].to_numpy().astype(np.int32)

    y_train_gain = train_df["y_gain"].to_numpy().astype(np.float32)
    y_val_gain = val_df["y_gain"].to_numpy().astype(np.float32)
    y_test_gain = test_df["y_gain"].to_numpy().astype(np.float32)

    y_train_stop = train_df["y_stop"].to_numpy().astype(np.float32)
    y_val_stop = val_df["y_stop"].to_numpy().astype(np.float32)
    y_test_stop = test_df["y_stop"].to_numpy().astype(np.float32)

    y_train_spike = train_df["y_spike"].to_numpy().astype(np.int32)
    y_val_spike = val_df["y_spike"].to_numpy().astype(np.int32)
    y_test_spike = test_df["y_spike"].to_numpy().astype(np.int32)

    direction_model, direction_thr, direction_metrics = train_direction(
        params=params,
        X_train=X_train,
        y_train=y_train_dir,
        X_val=X_val,
        y_val=y_val_dir,
        X_test=X_test,
        y_test=y_test_dir,
    )
    gain_model, gain_metrics = train_regressor(
        params=params,
        X_train=X_train,
        y_train=y_train_gain,
        X_val=X_val,
        y_val=y_val_gain,
        X_test=X_test,
        y_test=y_test_gain,
    )
    stop_model, stop_metrics = train_regressor(
        params=params,
        X_train=X_train,
        y_train=y_train_stop,
        X_val=X_val,
        y_val=y_val_stop,
        X_test=X_test,
        y_test=y_test_stop,
    )
    spike_model, spike_thr, spike_metrics = train_spike(
        params=params,
        X_train=X_train,
        y_train=y_train_spike,
        X_val=X_val,
        y_val=y_val_spike,
        X_test=X_test,
        y_test=y_test_spike,
    )

    gain_pred = gain_model.predict(X_test).astype(np.float64)
    stop_pred = stop_model.predict(X_test).astype(np.float64)
    direction_prob = direction_model.predict_proba(X_test)[:, 1].astype(np.float64)
    spike_prob = spike_model.predict_proba(X_test)[:, 1].astype(np.float64)
    entry_report = _entry_simulation(
        {
            "gain_pred": gain_pred,
            "stop_pred": stop_pred,
            "direction_prob": direction_prob,
            "spike_prob": spike_prob,
            "direction_pred": (direction_prob >= float(direction_thr)).astype(np.int32),
            "spike_pred": (spike_prob >= float(spike_thr)).astype(np.int32),
            "spike_score": direction_prob * spike_prob,
        },
        _mode_profile(),
    )

    final_mask = (
        (direction_prob >= float(_mode_profile()["direction_threshold"]))
        & (spike_prob >= float(_mode_profile()["spike_threshold"]))
        & ((direction_prob * spike_prob) >= float(_mode_profile()["min_spike_score"]))
        & (gain_pred >= float(_mode_profile()["min_expected_gain"]))
        & (np.abs(stop_pred) <= float(_mode_profile()["max_expected_stop"]))
        & (
            np.where(np.abs(stop_pred) > 1e-9, np.abs(gain_pred / stop_pred), 0.0)
            >= float(_mode_profile()["min_rr_ratio"])
        )
    )
    selected_actual_gain = y_test_gain[final_mask] if final_mask.size else np.array([], dtype=np.float32)
    selected_actual_spike = y_test_spike[final_mask] if final_mask.size else np.array([], dtype=np.int32)

    direction_gain_map = _booster_gain_map(direction_model, feature_cols)
    spike_gain_map = _booster_gain_map(spike_model, feature_cols)
    direction_total_gain = float(sum(direction_gain_map.values()) or 0.0)
    spike_total_gain = float(sum(spike_gain_map.values()) or 0.0)

    def _top_new(raw_map: Dict[str, float]) -> List[Dict[str, Any]]:
        rows = [{"feature": name, "gain": float(val)} for name, val in raw_map.items() if name in STOCK_OBV_FEATURES]
        rows.sort(key=lambda x: float(x["gain"]), reverse=True)
        return rows[:10]

    return {
        "direction_threshold": float(direction_thr),
        "spike_threshold": float(spike_thr),
        "metrics": {
            "direction_balanced_accuracy": float(direction_metrics["test_balanced_accuracy"]),
            "direction_accuracy": float(direction_metrics["test_accuracy"]),
            "spike_balanced_accuracy": float(spike_metrics["test_balanced_accuracy"]),
            "spike_accuracy": float(spike_metrics["test_accuracy"]),
            "class_score": float(
                0.5
                * (
                    (0.7 * float(direction_metrics["test_balanced_accuracy"]) + 0.3 * float(direction_metrics["test_accuracy"]))
                    + (0.65 * float(spike_metrics["test_balanced_accuracy"]) + 0.35 * float(spike_metrics["test_accuracy"]))
                )
            ),
            "gain_rmse": float(gain_metrics["rmse"]),
            "gain_mae": float(gain_metrics["mae"]),
            "stop_rmse": float(stop_metrics["rmse"]),
            "stop_mae": float(stop_metrics["mae"]),
            "combined_rmse": float(gain_metrics["rmse"] + stop_metrics["rmse"]),
        },
        "entry_simulation": entry_report,
        "selected_actuals": {
            "selected_count": int(np.sum(final_mask)),
            "selected_rate_pct": float((np.sum(final_mask) / len(test_df)) * 100.0) if len(test_df) > 0 else 0.0,
            "selected_actual_mean_return_pct": float(np.mean(selected_actual_gain)) if selected_actual_gain.size else 0.0,
            "selected_actual_median_return_pct": float(np.median(selected_actual_gain)) if selected_actual_gain.size else 0.0,
            "selected_actual_positive_rate": float(np.mean(selected_actual_gain > 0.0)) if selected_actual_gain.size else 0.0,
            "selected_actual_spike_rate": float(np.mean(selected_actual_spike == 1)) if selected_actual_spike.size else 0.0,
            "spike_label_min_return_pct": float(spike_min_return_pct),
        },
        "new_feature_gain": {
            "direction_gain_share_pct": float((100.0 * sum(v["gain"] for v in _top_new(direction_gain_map)) / direction_total_gain))
            if direction_total_gain > 0
            else 0.0,
            "spike_gain_share_pct": float((100.0 * sum(v["gain"] for v in _top_new(spike_gain_map)) / spike_total_gain))
            if spike_total_gain > 0
            else 0.0,
            "top_direction": _top_new(direction_gain_map),
            "top_spike": _top_new(spike_gain_map),
        },
    }


def _metric_delta(base: Dict[str, Any], aug: Dict[str, Any], path: tuple[str, ...]) -> float:
    ref_base: Any = base
    ref_aug: Any = aug
    for key in path:
        ref_base = ref_base[key]
        ref_aug = ref_aug[key]
    return float(ref_aug) - float(ref_base)


def run_research() -> Dict[str, Any]:
    nifty_raw, stock_raw, src_type, seg_meta, base_features = _load_research_raw()
    seg_dir = ULTRA_DIR / SEG_KEY.lower()
    feature_path = seg_dir / "feature_columns.pkl"
    baseline_feature_cols = resolve_feature_columns(SEG_KEY, src_type, base_features, feature_path)
    augmented_feature_cols = list(baseline_feature_cols) + list(STOCK_OBV_FEATURES)

    de = DataEngine()
    feat = de.engineer_all_features(nifty_raw)
    if feat.is_empty():
        raise RuntimeError("NIFTY engineered feature frame empty")
    time_col = "ts" if ("ts" in feat.columns and bool(feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        SEG_KEY,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.5)),
    )
    pair = build_pair_frame(
        df_feat=feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    pair = ensure_feature_cols(pair, baseline_feature_cols)
    if pair.is_empty():
        raise RuntimeError("NIFTY pair frame empty")

    stock_panel = _prepare_stock_side_features(stock_raw)
    stock_pl = pl.from_pandas(stock_panel).with_columns(pl.col("ts").cast(pl.Datetime("us")))
    pair_aug = pair.join(stock_pl, on="ts", how="inner") if time_col == "ts" else pair.join(stock_pl.with_columns(pl.col("ts").dt.date().alias("date")).drop("ts"), on="date", how="inner")
    if pair_aug.is_empty():
        raise RuntimeError("No overlap rows after joining stock OBV features")

    if time_col == "ts":
        pair_aug = pair_aug.filter((pl.col("stockw_ce_cov") > 0.0) & (pl.col("stockw_pe_cov") > 0.0))
    if pair_aug.is_empty():
        raise RuntimeError("Overlap rows vanished after CE/PE coverage filter")
    pair_aug = ensure_feature_cols(pair_aug, augmented_feature_cols)
    pair_base = pair_aug.select([c for c in pair_aug.columns if c not in STOCK_OBV_FEATURES])
    pair_base = ensure_feature_cols(pair_base, baseline_feature_cols)

    train_base, val_base, test_base = split_time_ordered(pair_base, time_col)
    train_aug, val_aug, test_aug = split_time_ordered(pair_aug, time_col)
    if train_base.is_empty() or val_base.is_empty() or test_base.is_empty():
        raise RuntimeError("Baseline split invalid")
    if train_aug.is_empty() or val_aug.is_empty() or test_aug.is_empty():
        raise RuntimeError("Augmented split invalid")

    params = dict((seg_meta.get("best", {}) or {}).get("params", {}) or {})
    if not params:
        params = {
            "n_estimators": 1080,
            "learning_rate": 0.023,
            "max_depth": 2,
            "min_child_weight": 11,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "gamma": 0.1,
            "early_stopping_rounds": 80,
        }

    t0 = time.time()
    baseline = _train_variant(train_base, val_base, test_base, baseline_feature_cols, params, spike_min_return_pct)
    t1 = time.time()

    pack_sweep: Dict[str, Any] = {}
    for pack_name, pack_feats in FEATURE_PACKS.items():
        aug_cols = list(baseline_feature_cols) + list(pack_feats)
        pair_pack = ensure_feature_cols(pair_aug, aug_cols)
        train_pack, val_pack, test_pack = split_time_ordered(pair_pack, time_col)
        p0 = time.time()
        result = _train_variant(train_pack, val_pack, test_pack, aug_cols, params, spike_min_return_pct)
        p1 = time.time()
        delta = {
            "class_score": _metric_delta(baseline, result, ("metrics", "class_score")),
            "direction_balanced_accuracy": _metric_delta(baseline, result, ("metrics", "direction_balanced_accuracy")),
            "spike_balanced_accuracy": _metric_delta(baseline, result, ("metrics", "spike_balanced_accuracy")),
            "gain_rmse": _metric_delta(baseline, result, ("metrics", "gain_rmse")),
            "stop_rmse": _metric_delta(baseline, result, ("metrics", "stop_rmse")),
            "combined_rmse": _metric_delta(baseline, result, ("metrics", "combined_rmse")),
            "selected_actual_mean_return_pct": _metric_delta(baseline, result, ("selected_actuals", "selected_actual_mean_return_pct")),
            "selected_actual_spike_rate": _metric_delta(baseline, result, ("selected_actuals", "selected_actual_spike_rate")),
            "selected_count": _metric_delta(baseline, result, ("selected_actuals", "selected_count")),
        }
        verdict = "flat"
        if delta["class_score"] > 0.01 and delta["combined_rmse"] <= 0.0:
            verdict = "improved"
        elif delta["class_score"] < -0.01 or delta["combined_rmse"] > 0.05:
            verdict = "worse"
        pack_sweep[pack_name] = {
            "feature_count": int(len(pack_feats)),
            "features": list(pack_feats),
            "result": result,
            "delta": delta,
            "verdict": verdict,
            "runtime_sec": round(p1 - p0, 2),
        }
    t2 = time.time()

    best_pack_name = max(
        pack_sweep.keys(),
        key=lambda name: (
            float((pack_sweep[name]["result"]["metrics"] or {}).get("class_score", 0.0)),
            float((pack_sweep[name]["result"]["metrics"] or {}).get("direction_balanced_accuracy", 0.0)),
        ),
    )
    best_pack = pack_sweep[best_pack_name]
    augmented = pack_sweep["full"]["result"]
    delta = pack_sweep["full"]["delta"]
    verdict = "no_pack_improved"
    if any(str(v.get("verdict")) == "improved" for v in pack_sweep.values()):
        verdict = "some_pack_improved"

    overlap_days = sorted({str(x)[:10] for x in pair_aug["ts"].to_list()}) if "ts" in pair_aug.columns else sorted({str(x) for x in pair_aug["date"].to_list()})
    coverage_stats = {
        "ce_cov_mean": float(pair_aug["stockw_ce_cov"].mean()),
        "pe_cov_mean": float(pair_aug["stockw_pe_cov"].mean()),
        "ce_cov_median": float(pair_aug["stockw_ce_cov"].median()),
        "pe_cov_median": float(pair_aug["stockw_pe_cov"].median()),
        "active_names_ce_mean": float(pair_aug["stockw_ce_active_names"].mean()),
        "active_names_pe_mean": float(pair_aug["stockw_pe_active_names"].mean()),
    }

    return {
        "generated_at": datetime.now().isoformat(),
        "segment": SEG_KEY,
        "target_symbol": TARGET_SYMBOL,
        "source_table": intraday_research_table(),
        "source_type": src_type,
        "weights_raw_pct": TRACKED_STOCK_WEIGHTS,
        "weights_tracked_norm_pct": {k: round(v * 100.0, 4) for k, v in TRACKED_STOCK_WEIGHT_NORM.items()},
        "stock_obv_features": list(STOCK_OBV_FEATURES),
        "rows": {
            "nifty_raw": int(len(nifty_raw)),
            "nifty_features": int(len(feat)),
            "nifty_pair_prejoin": int(len(pair)),
            "stock_raw": int(len(stock_raw)),
            "stock_panel_rows": int(len(stock_panel)),
            "overlap_pair_rows": int(len(pair_aug)),
            "train": int(len(train_aug)),
            "val": int(len(val_aug)),
            "test": int(len(test_aug)),
        },
        "overlap": {
            "date_min": overlap_days[0] if overlap_days else "",
            "date_max": overlap_days[-1] if overlap_days else "",
            "days": int(len(set(overlap_days))),
            "coverage_stats": coverage_stats,
        },
        "baseline_feature_count": int(len(baseline_feature_cols)),
        "augmented_feature_count": int(len(augmented_feature_cols)),
        "baseline": baseline,
        "augmented": augmented,
        "delta": delta,
        "pack_sweep": pack_sweep,
        "best_pack": {
            "name": best_pack_name,
            **best_pack,
        },
        "verdict": verdict,
        "runtime_sec": {
            "baseline_train": round(t1 - t0, 2),
            "augmented_train": round(t2 - t1, 2),
            "total": round(t2 - t0, 2),
        },
    }


def render_markdown(report: Dict[str, Any]) -> str:
    delta = report["delta"]
    cov = report["overlap"]["coverage_stats"]
    best_pack = report["best_pack"]
    lines = [
        "# NIFTY Weighted Stock Volume OBV XGB Research",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Segment: `{report['segment']}` | Target symbol: `{report['target_symbol']}`",
        f"- Source table: `{report['source_table']}` | Source type: `{report['source_type']}`",
        f"- Overall verdict: `{report['verdict']}`",
        f"- Best pack: `{best_pack['name']}` | verdict `{best_pack['verdict']}`",
        f"- Overlap: `{report['overlap']['date_min']}` -> `{report['overlap']['date_max']}` | days `{report['overlap']['days']}`",
        f"- Rows train/val/test: `{report['rows']['train']}` / `{report['rows']['val']}` / `{report['rows']['test']}`",
        "",
        "## Added Features",
    ]
    for name in report["stock_obv_features"]:
        lines.append(f"- `{name}`")
    lines.extend(
        [
            "",
            "## Coverage",
            f"- CE coverage mean/median: `{cov['ce_cov_mean']:.4f}` / `{cov['ce_cov_median']:.4f}`",
            f"- PE coverage mean/median: `{cov['pe_cov_mean']:.4f}` / `{cov['pe_cov_median']:.4f}`",
            f"- Active stock names mean CE/PE: `{cov['active_names_ce_mean']:.2f}` / `{cov['active_names_pe_mean']:.2f}`",
            "",
            "## Result Delta",
            f"- Class score delta: `{delta['class_score']:.4f}`",
            f"- Direction balanced accuracy delta: `{delta['direction_balanced_accuracy']:.4f}`",
            f"- Spike balanced accuracy delta: `{delta['spike_balanced_accuracy']:.4f}`",
            f"- Combined RMSE delta: `{delta['combined_rmse']:.4f}`",
            f"- Selected actual mean return delta: `{delta['selected_actual_mean_return_pct']:.4f}`",
            f"- Selected actual spike-rate delta: `{delta['selected_actual_spike_rate']:.4f}`",
            "",
            "## Pack Sweep",
        ]
    )
    for pack_name, payload in report["pack_sweep"].items():
        d = payload["delta"]
        lines.extend(
            [
                f"- `{pack_name}` verdict `{payload['verdict']}` | class delta `{d['class_score']:.4f}` | "
                f"dir_bal delta `{d['direction_balanced_accuracy']:.4f}` | spike_bal delta `{d['spike_balanced_accuracy']:.4f}` | "
                f"rmse delta `{d['combined_rmse']:.4f}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Top New Features",
        ]
    )
    for row in report["augmented"]["new_feature_gain"]["top_direction"][:6]:
        lines.append(f"- direction `{row['feature']}` gain `{row['gain']:.4f}`")
    for row in report["augmented"]["new_feature_gain"]["top_spike"][:6]:
        lines.append(f"- spike `{row['feature']}` gain `{row['gain']:.4f}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = now_ts()
    report = run_research()
    out_json = LOGS_DIR / f"nifty_weighted_stock_volume_obv_xgb_research_{run_id}.json"
    out_md = LOGS_DIR / f"nifty_weighted_stock_volume_obv_xgb_research_{run_id}.md"
    latest_json = LOGS_DIR / "nifty_weighted_stock_volume_obv_xgb_research_latest.json"
    latest_md = LOGS_DIR / "nifty_weighted_stock_volume_obv_xgb_research_latest.md"
    text_json = json.dumps(report, indent=2, default=json_safe)
    text_md = render_markdown(report)
    out_json.write_text(text_json, encoding="utf-8")
    out_md.write_text(text_md, encoding="utf-8")
    latest_json.write_text(text_json, encoding="utf-8")
    latest_md.write_text(text_md, encoding="utf-8")
    print(text_json)


if __name__ == "__main__":
    main()
