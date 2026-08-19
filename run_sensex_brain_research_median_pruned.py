#!/usr/bin/env python3
"""
Brain-aligned SENSEX sandbox research:
- use saved index research family (gap/calculus/signal/timing)
- add median/typical-price derived features
- sanitize splits with train-median fill + train quantile clipping
- run noise-pruned candidate search on isolated SENSEX data

Evaluation only. Does not touch production/shadow manifests.
"""

from __future__ import annotations

import argparse
import copy
import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import polars as pl
import xgboost as xgb

import data_engine as data_engine_module
import settings as settings_module
import sandbox_intraday_index_15m_option_buyer_tuner as buyer_tuner
import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from data_engine import DataEngine
from train_ultra_hybrid_fresh import (
    build_pair_frame,
    apply_intraday_quality_filter,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from utils.duckdb_readonly import open_read_connection
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"

SEG_KEY = "INTRADAY_INDEX_15M"
MEDIAN_BASE_FEATURES = [
    "median_close_vs_hl2_pct",
    "median_close_vs_typical_pct",
    "median_close_vs_ohlc4_pct",
    "median_body_vs_ohlc4_pct",
    "median_range_vs_ohlc4_pct",
    "median_vol_vs_med5_ratio",
    "median_oi_vs_med5_ratio",
    "median_underlying_vs_day_median_pct",
]


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@contextmanager
def _temporary_symbol_universe(symbol: str):
    sym = str(symbol or "").upper().strip()
    targets = []
    for module in (settings_module, data_engine_module):
        universe = getattr(module, "CUSTOM_SYMBOL_UNIVERSE", None)
        if isinstance(universe, list):
            original = list(universe)
            normalized = {str(s).upper().strip() for s in universe if str(s).strip()}
            if sym and sym not in normalized:
                universe.append(sym)
            targets.append((universe, original))
    try:
        yield
    finally:
        for universe, original in reversed(targets):
            universe[:] = original


def _table_exists_in_db(db_path: Path, table: str) -> bool:
    name = str(table or "").strip()
    if not name:
        return False
    with open_read_connection(str(db_path), context=f"sensex_research.table_exists.{name}") as con:
        row = con.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_name = ?
            """,
            [name],
        ).fetchone()
    return bool(int((row or [0])[0] or 0) > 0)


def _resolve_intraday_table(db_path: Path) -> str:
    preferred = str(intraday_research_table() or "").strip()
    if preferred and _table_exists_in_db(db_path, preferred):
        return preferred
    for fallback in ("intraday_options_data", "intraday_options_data_curated"):
        if _table_exists_in_db(db_path, fallback):
            return fallback
    raise RuntimeError(f"No usable intraday table found in {db_path}")


def _load_raw_rows(db_path: Path, table: str, symbol: str) -> pl.DataFrame:
    with open_read_connection(str(db_path), context=f"sensex_research.load_raw.{table}") as con:
        return pl.from_arrow(
            con.execute(f"SELECT * FROM {table} WHERE upper(symbol)=?", [str(symbol).upper().strip()]).arrow()
        )


def _load_feature_cols(path: Path) -> List[str]:
    import joblib

    cols = [str(c).strip() for c in list(joblib.load(path) or []) if str(c).strip()]
    if not cols:
        raise RuntimeError(f"Empty feature columns: {path}")
    return cols


def _load_shadow_index_feature_union(manifest_path: Path = SHADOW_MANIFEST_PATH) -> List[str]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    seg = ((payload.get("segments") or {}).get(SEG_KEY) or {})
    if not seg:
        raise RuntimeError(f"Missing {SEG_KEY} in shadow manifest: {manifest_path}")
    rel_paths: List[str] = []
    shared = str(seg.get("feature_columns") or "").strip()
    if shared:
        rel_paths.append(shared)
    for rel in dict(seg.get("head_feature_columns") or {}).values():
        p = str(rel or "").strip()
        if p:
            rel_paths.append(p)
    rel_paths = list(dict.fromkeys(rel_paths))
    cols: List[str] = []
    for rel in rel_paths:
        cols = _append_unique(cols, _load_feature_cols(ROOT / rel))
    if not cols:
        raise RuntimeError(f"Shadow union feature set empty: {manifest_path}")
    return cols


def _drop_eod_linked_features(feature_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    keep: List[str] = []
    drop: List[str] = []
    explicit = {
        "underlying_return_1d",
        "trend_alignment_15m_daily",
        "late_day_momentum_4",
        "gap_open_prev_close_pct",
        "gap_open_prev_close_abs_pct",
        "gap_open_prev_close_dir",
        "median_underlying_vs_day_median_pct",
    }
    tokens = (
        "eod",
        "daily",
        "prev_day",
        "late_day",
        "_1d",
        "day_median",
        "gap_open_prev_close",
    )
    for col in [str(c).strip() for c in list(feature_cols or []) if str(c).strip()]:
        base = col[3:] if col.startswith(("ce_", "pe_")) else col
        base_l = base.lower()
        is_eod = (base in explicit) or any(tok in base_l for tok in tokens)
        if is_eod:
            drop.append(col)
        else:
            keep.append(col)
    return keep, drop


def _append_unique(base: List[str], extras: Sequence[str]) -> List[str]:
    out = list(base)
    for c in extras:
        cc = str(c).strip()
        if cc and cc not in out:
            out.append(cc)
    return out


def _pair_feature_cols_from_bases(base_names: Sequence[str]) -> List[str]:
    out: List[str] = []
    for base in base_names:
        b = str(base).strip()
        if not b:
            continue
        out.append(f"ce_{b}")
        out.append(f"pe_{b}")
    return out


def _augment_median_typical_features(df_raw: pl.DataFrame) -> pl.DataFrame:
    required = {"open", "high", "low", "close", "vol", "oi", "symbol"}
    if not required.issubset(set(df_raw.columns)):
        return df_raw

    out = df_raw.with_columns(
        [
            pl.col("open").cast(pl.Float64, strict=False).alias("open"),
            pl.col("high").cast(pl.Float64, strict=False).alias("high"),
            pl.col("low").cast(pl.Float64, strict=False).alias("low"),
            pl.col("close").cast(pl.Float64, strict=False).alias("close"),
            pl.col("vol").cast(pl.Float64, strict=False).alias("vol"),
            pl.col("oi").cast(pl.Float64, strict=False).alias("oi"),
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
        ]
    )
    if "date" in out.columns:
        out = out.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date"))
    if "ts" in out.columns:
        out = out.with_columns(pl.col("ts").cast(pl.Datetime, strict=False).alias("ts"))
    if "strike" in out.columns:
        out = out.with_columns(pl.col("strike").cast(pl.Float64, strict=False).alias("strike"))
    if "expiry_date" in out.columns:
        out = out.with_columns(pl.col("expiry_date").cast(pl.Date, strict=False).alias("expiry_date"))
    if "underlying_price" in out.columns:
        out = out.with_columns(pl.col("underlying_price").cast(pl.Float64, strict=False).alias("underlying_price"))
    else:
        out = out.with_columns(pl.lit(None).cast(pl.Float64).alias("underlying_price"))

    part_cols = ["symbol", "option_type", "strike", "expiry_date"]
    part_cols = [c for c in part_cols if c in out.columns]
    if not part_cols:
        part_cols = ["symbol"]
    day_cols = [c for c in ("symbol", "date") if c in out.columns]
    if not day_cols:
        day_cols = ["symbol"]

    hl2 = (pl.col("high") + pl.col("low")) / 2.0
    typical = (pl.col("high") + pl.col("low") + pl.col("close")) / 3.0
    ohlc4 = (pl.col("open") + pl.col("high") + pl.col("low") + pl.col("close")) / 4.0
    vol_med5 = pl.col("vol").rolling_median(window_size=5, min_periods=3).over(part_cols)
    oi_med5 = pl.col("oi").rolling_median(window_size=5, min_periods=3).over(part_cols)
    und_day_med = pl.col("underlying_price").median().over(day_cols)

    safe_hl2 = hl2.abs().clip(lower_bound=1e-9)
    safe_typical = typical.abs().clip(lower_bound=1e-9)
    safe_ohlc4 = ohlc4.abs().clip(lower_bound=1e-9)

    return out.with_columns(
        [
            (((pl.col("close") / safe_hl2) - 1.0) * 100.0).alias("median_close_vs_hl2_pct"),
            (((pl.col("close") / safe_typical) - 1.0) * 100.0).alias("median_close_vs_typical_pct"),
            (((pl.col("close") / safe_ohlc4) - 1.0) * 100.0).alias("median_close_vs_ohlc4_pct"),
            (((pl.col("close") - pl.col("open")) / safe_ohlc4) * 100.0).alias("median_body_vs_ohlc4_pct"),
            (((pl.col("high") - pl.col("low")) / safe_ohlc4) * 100.0).alias("median_range_vs_ohlc4_pct"),
            (pl.col("vol") / (vol_med5.abs().clip(lower_bound=1e-9))).alias("median_vol_vs_med5_ratio"),
            (pl.col("oi") / (oi_med5.abs().clip(lower_bound=1e-9))).alias("median_oi_vs_med5_ratio"),
            (((pl.col("underlying_price") / und_day_med.abs().clip(lower_bound=1e-9)) - 1.0) * 100.0).alias(
                "median_underlying_vs_day_median_pct"
            ),
        ]
    ).with_columns(
        [
            pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).clip(-25.0, 25.0).alias(c)
            if c not in {"median_vol_vs_med5_ratio", "median_oi_vs_med5_ratio"}
            else pl.col(c).cast(pl.Float64, strict=False).fill_null(1.0).fill_nan(1.0).clip(0.0, 8.0).alias(c)
            for c in MEDIAN_BASE_FEATURES
        ]
    )


def _sanitize_splits(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: Sequence[str],
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, Dict[str, Any]]:
    stats: Dict[str, Tuple[float, float, float]] = {}
    total_null_before = 0
    total_clip_touches = 0

    for col in feature_cols:
        if col in train_df.columns:
            arr = np.asarray(train_df[col].to_numpy(), dtype=np.float64)
        else:
            arr = np.asarray([], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            med = 0.0
            lo = -10.0
            hi = 10.0
        else:
            med = float(np.median(arr))
            lo = float(np.quantile(arr, 0.01))
            hi = float(np.quantile(arr, 0.99))
            if not np.isfinite(lo):
                lo = med
            if not np.isfinite(hi):
                hi = med
            if hi < lo:
                lo, hi = hi, lo
            if abs(hi - lo) < 1e-9:
                lo = med - 1.0
                hi = med + 1.0
        stats[str(col)] = (med, lo, hi)

    def _apply(df_in: pl.DataFrame) -> pl.DataFrame:
        nonlocal total_null_before, total_clip_touches
        exprs: List[pl.Expr] = []
        for col, (med, lo, hi) in stats.items():
            if col in df_in.columns:
                total_null_before += int(
                    df_in.select(
                        pl.col(col).cast(pl.Float64, strict=False).is_null().fill_null(False).cast(pl.Int64).sum()
                    ).item()
                    or 0
                )
                total_clip_touches += int(
                    df_in.select(
                        (
                            (
                                pl.col(col).cast(pl.Float64, strict=False).fill_null(med).fill_nan(med) < lo
                            )
                            | (
                                pl.col(col).cast(pl.Float64, strict=False).fill_null(med).fill_nan(med) > hi
                            )
                        )
                        .cast(pl.Int64)
                        .sum()
                    ).item()
                    or 0
                )
                expr = pl.col(col).cast(pl.Float64, strict=False).fill_null(med).fill_nan(med).clip(lo, hi).alias(col)
            else:
                expr = pl.lit(med).cast(pl.Float64).alias(col)
            exprs.append(expr)
        return df_in.with_columns(exprs)

    out_train = _apply(train_df)
    out_val = _apply(val_df)
    out_test = _apply(test_df)
    return out_train, out_val, out_test, {
        "feature_count": int(len(list(feature_cols))),
        "fill_or_null_events": int(total_null_before),
        "clip_touch_events": int(total_clip_touches),
    }


def _gain_vector(model: Any, feature_cols: List[str]) -> np.ndarray:
    vec = np.zeros(len(feature_cols), dtype=np.float64)
    if not hasattr(model, "get_booster"):
        return vec
    raw = model.get_booster().get_score(importance_type="gain") or {}
    for k, v in raw.items():
        if not (isinstance(k, str) and k.startswith("f") and k[1:].isdigit()):
            continue
        idx = int(k[1:])
        if 0 <= idx < len(feature_cols):
            vec[idx] = float(v)
    return vec


def _top_features(runtime: Dict[str, Any], top_n: int = 20) -> List[Dict[str, Any]]:
    feature_cols = [str(c) for c in list(runtime.get("feature_cols") or []) if str(c).strip()]
    if not feature_cols:
        return []
    models = dict(runtime.get("models") or {})
    total = np.zeros(len(feature_cols), dtype=np.float64)
    for name in ("direction", "spike", "gain", "stop"):
        mdl = models.get(name)
        if mdl is None:
            continue
        total += _gain_vector(mdl, feature_cols)
    rows = [(feature_cols[i], float(total[i])) for i in range(len(feature_cols)) if float(total[i]) > 0.0]
    rows.sort(key=lambda x: x[1], reverse=True)
    return [{"feature": f, "gain": g} for f, g in rows[: max(1, int(top_n))]]


def _presence_score(signal_rate: float, target_rate: float = 0.30) -> float:
    sr = float(signal_rate)
    target = max(0.01, float(target_rate))
    score = max(0.0, 1.0 - (abs(sr - target) / target))
    if sr < 0.015:
        return 0.0
    return float(score)


def _sensex_guarded_objective(metrics: Dict[str, Any], baseline_metrics: Dict[str, Any]) -> float:
    m = dict(metrics or {})
    b = dict(baseline_metrics or {})
    class_score = float(m.get("class_score", 0.0))
    dir_bal = float(m.get("direction_balanced_accuracy", 0.0))
    spk_bal = float(m.get("spike_balanced_accuracy", 0.0))
    big_cap = float(m.get("big_move_capture_spike_recall", 0.0))
    signal_rate = float(m.get("signal_rate", 0.0))
    combined_rmse = float(m.get("combined_rmse", 0.0))

    d_class = class_score - float(b.get("class_score", 0.0))
    d_dir = dir_bal - float(b.get("direction_balanced_accuracy", 0.0))
    d_spk = spk_bal - float(b.get("spike_balanced_accuracy", 0.0))
    d_rmse = float(b.get("combined_rmse", 0.0)) - combined_rmse
    rmse_gain = d_rmse / max(1e-9, float(b.get("combined_rmse", 1.0)))

    score = (
        0.42 * class_score
        + 0.18 * dir_bal
        + 0.08 * spk_bal
        + 0.12 * big_cap
        + 0.06 * _presence_score(signal_rate, target_rate=0.32)
        + 0.24 * max(0.0, d_class)
        + 0.12 * max(0.0, d_dir)
        + 0.05 * max(0.0, d_spk)
        + 0.08 * max(0.0, rmse_gain)
    )
    if class_score < float(b.get("class_score", 0.0)) - 0.03:
        score -= 0.18
    if dir_bal < float(b.get("direction_balanced_accuracy", 0.0)) - 0.04:
        score -= 0.10
    if combined_rmse > float(b.get("combined_rmse", 0.0)) + 0.05:
        score -= 0.12
    return float(score)


def _retune_candidate_thresholds(runtime: Dict[str, Any], ds: Dict[str, Any], baseline_metrics: Dict[str, Any]) -> Dict[str, Any]:
    feature_cols = [str(c) for c in list(runtime.get("feature_cols") or []) if str(c).strip()]
    models = dict(runtime.get("models") or {})
    if not feature_cols or not models:
        return {
            "applied": False,
            "reason": "missing_runtime",
            "thresholds": dict(runtime.get("thresholds") or {}),
            "metrics_test": dict(runtime.get("metrics_raw") or {}),
        }

    val_df = ds["val_df"]
    test_df = ds["test_df"]
    current_thresholds = dict(runtime.get("thresholds") or {})
    current_dir = float(current_thresholds.get("direction", 0.5))
    current_spk = float(current_thresholds.get("spike", 0.5))
    current_val = tuner._evaluate_models(
        test_df=val_df,
        feature_cols=feature_cols,
        direction_model=models["direction"],
        direction_thr=current_dir,
        spike_model=models["spike"],
        spike_thr=current_spk,
        gain_model=models["gain"],
        stop_model=models["stop"],
    )
    best = {
        "direction_thr": current_dir,
        "spike_thr": current_spk,
        "objective": _sensex_guarded_objective(current_val, baseline_metrics),
        "metrics_val": current_val,
    }

    dir_grid = np.unique(np.clip(np.concatenate([np.linspace(0.38, 0.82, 12), np.asarray([current_dir])]), 0.05, 0.95))
    spk_grid = np.unique(np.clip(np.concatenate([np.linspace(0.18, 0.72, 14), np.asarray([current_spk])]), 0.05, 0.95))

    for dir_thr in dir_grid.tolist():
        for spk_thr in spk_grid.tolist():
            val_metrics = tuner._evaluate_models(
                test_df=val_df,
                feature_cols=feature_cols,
                direction_model=models["direction"],
                direction_thr=float(dir_thr),
                spike_model=models["spike"],
                spike_thr=float(spk_thr),
                gain_model=models["gain"],
                stop_model=models["stop"],
            )
            obj = _sensex_guarded_objective(val_metrics, baseline_metrics)
            if obj > float(best["objective"]) + 1e-9:
                best = {
                    "direction_thr": float(dir_thr),
                    "spike_thr": float(spk_thr),
                    "objective": float(obj),
                    "metrics_val": val_metrics,
                }

    test_metrics = tuner._evaluate_models(
        test_df=test_df,
        feature_cols=feature_cols,
        direction_model=models["direction"],
        direction_thr=float(best["direction_thr"]),
        spike_model=models["spike"],
        spike_thr=float(best["spike_thr"]),
        gain_model=models["gain"],
        stop_model=models["stop"],
    )
    return {
        "applied": True,
        "thresholds": {"direction": float(best["direction_thr"]), "spike": float(best["spike_thr"])},
        "objective_val": float(best["objective"]),
        "metrics_val": best["metrics_val"],
        "metrics_test": test_metrics,
    }


def _train_local_baseline(ds: Dict[str, Any], base_params: Dict[str, Any]) -> Dict[str, Any]:
    old_cols = list(ds["old_feature_cols"])
    dir_model, dir_thr, dir_train = tuner._train_binary_head(
        params=base_params,
        feature_cols=old_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=None,
    )
    spk_model, spk_thr, spk_train = tuner._train_binary_head(
        params=base_params,
        feature_cols=old_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=None,
    )
    gain_model, gain_train = buyer_tuner._train_reg_head_robust(
        params=base_params,
        feature_cols=old_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=None,
    )
    stop_model, stop_train = buyer_tuner._train_reg_head_robust(
        params=base_params,
        feature_cols=old_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=None,
    )
    gain_eval, gain_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=gain_model,
        feature_cols=old_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_gain",
    )
    stop_eval, stop_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=stop_model,
        feature_cols=old_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_stop",
    )
    metrics = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=old_cols,
        direction_model=dir_model,
        direction_thr=float(dir_thr),
        spike_model=spk_model,
        spike_thr=float(spk_thr),
        gain_model=gain_eval,
        stop_model=stop_eval,
    )
    return {
        "feature_cols": old_cols,
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "models": {
            "direction": dir_model,
            "spike": spk_model,
            "gain": gain_eval,
            "stop": stop_eval,
        },
        "metrics_raw": metrics,
        "overfit": tuner._overfit_risk(dir_train, spk_train, gain_train, stop_train),
        "regression_mode": {
            "gain_affine_calibration": gain_cal,
            "stop_affine_calibration": stop_cal,
        },
    }


def _brain_context() -> Dict[str, Any]:
    best_model_path = ROOT / "brain_details" / "best_models" / "INTRADAY_INDEX_15M_best_model.json"
    best_model = json.loads(best_model_path.read_text(encoding="utf-8")) if best_model_path.exists() else {}
    return {
        "filter_findings_path": str(ROOT / "brain_details" / "FILTER_FINDINGS.md"),
        "best_model_path": str(best_model_path),
        "index_best_model_summary": {
            "direction_head": str(((best_model.get("fusion_decision") or {}).get("head_combo") or {}).get("direction") or ""),
            "feature_mode": str((((best_model.get("segment_artifacts") or {}).get("training_context") or {}).get("feature_mode") or "")),
            "macro_runtime_enabled": bool((((best_model.get("fusion_decision") or {}).get("macro_v21") or {}).get("enabled"))),
        },
        "important_findings_path": str(ROOT / "brain_details" / "IMPORTANT_FINDINGS.md"),
        "note": "Production/shadow lock kept untouched; this run is isolated SENSEX-only sandbox.",
    }


def _build_dataset(
    symbol: str,
    db_path: Path,
    feature_seed: str = "production",
    drop_eod_values: bool = False,
) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / SEG_KEY.lower()
    seg_meta = load_segment_meta(seg_dir)
    src = segment_source(SEG_KEY, seg_meta)
    if not src.startswith("INTRA"):
        raise RuntimeError(f"{SEG_KEY}: expected INTRADAY source, got {src}")

    table = _resolve_intraday_table(db_path)
    raw = _load_raw_rows(db_path=db_path, table=table, symbol=symbol)
    raw = apply_intraday_quality_filter(raw, SEG_KEY)
    if raw.is_empty():
        raise RuntimeError(f"{symbol}: raw intraday frame empty")

    raw = tuner._augment_gap_features(raw)
    raw = tuner._augment_calculus_features(raw, intraday_mode=True)
    raw = tuner._augment_signal_capture_features(raw, intraday_mode=True)
    raw = tuner._augment_timing_hint_features(raw, intraday_mode=True)
    raw = tuner._augment_relation_features(raw, intraday_mode=True)
    raw = _augment_median_typical_features(raw)

    de = DataEngine()
    with _temporary_symbol_universe(symbol):
        feat = de.engineer_all_features(raw)
    if feat.is_empty():
        raise RuntimeError(f"{symbol}: engineered feature frame empty")

    base_features = _append_unique(list(de.get_feature_columns()), list(tuner.GAP_BASE_FEATURES))
    base_features = _append_unique(base_features, list(tuner.CALCULUS_BASE_FEATURES))
    base_features = _append_unique(base_features, list(tuner.SIGNAL_CAPTURE_BASES))
    base_features = _append_unique(base_features, list(tuner.TIMING_BASE_FEATURES))
    base_features = _append_unique(base_features, list(tuner.RELATION_BASE_FEATURES))
    base_features = _append_unique(base_features, list(MEDIAN_BASE_FEATURES))

    time_col = "ts" if ("ts" in feat.columns and bool(feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        SEG_KEY,
        src,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.5)),
    )
    pair = build_pair_frame(
        df_feat=feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    if pair.is_empty():
        raise RuntimeError(f"{symbol}: pair frame empty")

    if str(feature_seed).strip().lower() == "shadow_index_union":
        old_cols = _load_shadow_index_feature_union()
    else:
        old_cols = _load_feature_cols(seg_dir / "feature_columns.pkl")
    ultra_pair_cols = _pair_feature_cols_from_bases(list(de.get_feature_columns()))
    median_pair_cols = _pair_feature_cols_from_bases(MEDIAN_BASE_FEATURES)
    research_pair_cols = _pair_feature_cols_from_bases(
        list(tuner.GAP_BASE_FEATURES)
        + list(tuner.CALCULUS_BASE_FEATURES)
        + list(tuner.SIGNAL_CAPTURE_BASES)
        + list(tuner.TIMING_BASE_FEATURES)
        + list(tuner.RELATION_BASE_FEATURES)
    )
    challenger_cols = _append_unique(old_cols, ultra_pair_cols)
    challenger_cols = _append_unique(challenger_cols, research_pair_cols)
    challenger_cols = _append_unique(challenger_cols, median_pair_cols)
    dropped_eod_features: List[str] = []
    if bool(drop_eod_values):
        old_cols, dropped_old = _drop_eod_linked_features(old_cols)
        challenger_cols, dropped_challenger = _drop_eod_linked_features(challenger_cols)
        dropped_eod_features = sorted(set(dropped_old + dropped_challenger))

    pair = tuner.ensure_feature_cols(pair, challenger_cols)
    train_df, val_df, test_df = split_time_ordered(pair, time_col)
    if train_df.is_empty() or val_df.is_empty() or test_df.is_empty():
        raise RuntimeError(f"{symbol}: invalid split sizes after pair build")

    train_df, val_df, test_df, sanitize_summary = _sanitize_splits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=challenger_cols,
    )

    return {
        "seg_dir": seg_dir,
        "seg_meta": seg_meta,
        "time_col": time_col,
        "feature_seed": str(feature_seed),
        "drop_eod_values": bool(drop_eod_values),
        "old_feature_cols": old_cols,
        "ultra_pair_feature_cols": ultra_pair_cols,
        "challenger_feature_cols": challenger_cols,
        "median_pair_feature_cols": median_pair_cols,
        "research_pair_feature_cols": research_pair_cols,
        "dropped_eod_features": dropped_eod_features,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "rows": {
            "raw": int(len(raw)),
            "features": int(len(feat)),
            "pair": int(len(pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "sanitize_summary": sanitize_summary,
    }


def run(
    symbol: str,
    db_path: Path,
    feature_seed: str = "production",
    drop_eod_values: bool = False,
) -> Dict[str, Any]:
    ds = _build_dataset(
        symbol=symbol,
        db_path=db_path,
        feature_seed=feature_seed,
        drop_eod_values=drop_eod_values,
    )
    base_params = copy.deepcopy(((ds.get("seg_meta") or {}).get("best") or {}).get("params") or {})
    if not base_params:
        raise RuntimeError(f"{SEG_KEY}: missing base params")

    baseline_runtime = _train_local_baseline(ds=ds, base_params=base_params)
    baseline_raw = dict(baseline_runtime.get("metrics_raw") or {})

    winners_all: List[Tuple[str, float]] = []
    winners_pruned: List[Tuple[str, float]] = []
    winners_guarded: List[Tuple[str, float]] = []
    candidates_out: List[Dict[str, Any]] = []
    best_all_payload: Dict[str, Any] = {}
    best_all_runtime: Dict[str, Any] = {}
    best_all_obj = -1e18
    best_pruned_payload: Dict[str, Any] = {}
    best_pruned_runtime: Dict[str, Any] = {}
    best_pruned_obj = -1e18
    best_guarded_payload: Dict[str, Any] = {}
    best_guarded_runtime: Dict[str, Any] = {}
    best_guarded_obj = -1e18

    candidate_pool = [c for c in buyer_tuner._make_candidate_grid(base_params)]
    for cand in candidate_pool:
        payload, runtime = buyer_tuner._train_candidate(ds=ds, cand=cand, baseline_metrics=baseline_raw)
        raw_before_retune = dict(runtime.get("metrics_raw") or {})
        threshold_retune = _retune_candidate_thresholds(runtime=runtime, ds=ds, baseline_metrics=baseline_raw)
        raw = dict(threshold_retune.get("metrics_test") or raw_before_retune)
        runtime["metrics_raw"] = raw
        runtime["thresholds"] = dict(threshold_retune.get("thresholds") or runtime.get("thresholds") or {})
        payload["base_threshold_metrics"] = buyer_tuner._compact_metrics(raw_before_retune)
        payload["threshold_retune"] = {
            "applied": bool(threshold_retune.get("applied", False)),
            "thresholds": {
                "direction": buyer_tuner._round((threshold_retune.get("thresholds") or {}).get("direction")),
                "spike": buyer_tuner._round((threshold_retune.get("thresholds") or {}).get("spike")),
            },
            "objective_val": buyer_tuner._round(threshold_retune.get("objective_val")),
            "metrics_val": buyer_tuner._compact_metrics(dict(threshold_retune.get("metrics_val") or {})),
        }
        payload["delta_vs_local_baseline"] = buyer_tuner._delta_summary(raw, baseline_raw)
        payload["rmse_improvement_vs_local_baseline_pct"] = {
            "gain": buyer_tuner._round(tuner._rmse_improve_pct(raw.get("gain_rmse", 0.0), baseline_raw.get("gain_rmse", 0.0))),
            "stop": buyer_tuner._round(tuner._rmse_improve_pct(raw.get("stop_rmse", 0.0), baseline_raw.get("stop_rmse", 0.0))),
            "combined": buyer_tuner._round(
                tuner._rmse_improve_pct(raw.get("combined_rmse", 0.0), baseline_raw.get("combined_rmse", 0.0))
            ),
        }
        payload["thresholds"] = {
            "direction": buyer_tuner._round((runtime.get("thresholds") or {}).get("direction")),
            "spike": buyer_tuner._round((runtime.get("thresholds") or {}).get("spike")),
        }
        payload["metrics"] = buyer_tuner._compact_metrics(raw)
        candidates_out.append(payload)
        obj = float(payload.get("option_buyer_objective", -1e18) or -1e18)
        guarded_obj = _sensex_guarded_objective(raw, baseline_raw)
        payload["sensex_guarded_objective"] = buyer_tuner._round(guarded_obj, 6)
        winners_all.append((str(payload.get("name") or ""), obj))
        if obj > best_all_obj:
            best_all_obj = obj
            best_all_payload = payload
            best_all_runtime = runtime
        if bool((payload.get("prune_info") or {}).get("enabled", False)):
            winners_pruned.append((str(payload.get("name") or ""), obj))
            if obj > best_pruned_obj:
                best_pruned_obj = obj
                best_pruned_payload = payload
                best_pruned_runtime = runtime
        winners_guarded.append((str(payload.get("name") or ""), guarded_obj))
        if guarded_obj > best_guarded_obj:
            best_guarded_obj = guarded_obj
            best_guarded_payload = payload
            best_guarded_runtime = runtime

    if not best_pruned_payload:
        best_pruned_payload = copy.deepcopy(best_all_payload)
        best_pruned_runtime = dict(best_all_runtime)
    if not best_guarded_payload:
        best_guarded_payload = copy.deepcopy(best_pruned_payload)
        best_guarded_runtime = dict(best_pruned_runtime)

    top_features_best_pruned = _top_features(best_pruned_runtime, top_n=24)
    selected_features = [str(c) for c in list(best_pruned_runtime.get("feature_cols") or []) if str(c).strip()]
    selected_median = [c for c in selected_features if str(c).startswith("ce_median_") or str(c).startswith("pe_median_")]
    top_features_best_guarded = _top_features(best_guarded_runtime, top_n=24)
    selected_guarded_features = [str(c) for c in list(best_guarded_runtime.get("feature_cols") or []) if str(c).strip()]
    selected_guarded_median = [
        c for c in selected_guarded_features if str(c).startswith("ce_median_") or str(c).startswith("pe_median_")
    ]

    report = {
        "generated_at": datetime.now().isoformat(),
        "symbol": str(symbol).upper().strip(),
        "db_path": str(db_path),
        "segment": SEG_KEY,
        "brain_context": _brain_context(),
        "dataset": {
            "rows": dict(ds.get("rows") or {}),
            "sanitize_summary": dict(ds.get("sanitize_summary") or {}),
            "feature_seed": str(ds.get("feature_seed") or ""),
            "drop_eod_values": bool(ds.get("drop_eod_values", False)),
            "old_feature_count": int(len(ds.get("old_feature_cols") or [])),
            "ultra_pair_feature_count": int(len(ds.get("ultra_pair_feature_cols") or [])),
            "challenger_feature_count": int(len(ds.get("challenger_feature_cols") or [])),
            "research_pair_feature_count": int(len(ds.get("research_pair_feature_cols") or [])),
            "median_pair_feature_count": int(len(ds.get("median_pair_feature_cols") or [])),
            "dropped_eod_feature_count": int(len(ds.get("dropped_eod_features") or [])),
            "dropped_eod_features": list(ds.get("dropped_eod_features") or []),
            "micro_alpha_overlap_available": False,
            "micro_alpha_note": "SENSEX 1m spot OHLC micro-alpha features were not materialized in this isolated run.",
        },
        "baseline_local_old84": {
            "metrics": buyer_tuner._compact_metrics(baseline_raw),
            "overfitting_risk": baseline_runtime.get("overfit"),
            "thresholds": {
                "direction": buyer_tuner._round((baseline_runtime.get("thresholds") or {}).get("direction")),
                "spike": buyer_tuner._round((baseline_runtime.get("thresholds") or {}).get("spike")),
            },
        },
        "candidate_count": int(len(candidates_out)),
        "candidates": candidates_out,
        "winner_overall": best_all_payload,
        "winner_best_pruned": best_pruned_payload,
        "winner_best_pruned_top_features": top_features_best_pruned,
        "winner_best_pruned_selected_feature_count": int(len(selected_features)),
        "winner_best_pruned_selected_median_feature_count": int(len(selected_median)),
        "winner_best_pruned_selected_median_features": selected_median,
        "winner_best_guarded": best_guarded_payload,
        "winner_best_guarded_top_features": top_features_best_guarded,
        "winner_best_guarded_selected_feature_count": int(len(selected_guarded_features)),
        "winner_best_guarded_selected_median_feature_count": int(len(selected_guarded_median)),
        "winner_best_guarded_selected_median_features": selected_guarded_median,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SENSEX")
    ap.add_argument("--db-path", required=True)
    ap.add_argument("--feature-seed", default="production", choices=["production", "shadow_index_union"])
    ap.add_argument("--drop-eod-values", action="store_true")
    args = ap.parse_args()

    db_path = Path(str(args.db_path or "")).expanduser()
    if not db_path.exists():
        raise SystemExit(f"DB path not found: {db_path}")

    report = run(
        symbol=str(args.symbol),
        db_path=db_path,
        feature_seed=str(args.feature_seed),
        drop_eod_values=bool(args.drop_eod_values),
    )
    out_path = LOGS_DIR / f"sensex_brain_research_median_pruned_{_now_ts()}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_path))


if __name__ == "__main__":
    main()
