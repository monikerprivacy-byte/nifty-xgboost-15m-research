#!/usr/bin/env python3
"""
Evaluate current ultra-hybrid segments on full current data and simulate
current strategy entry gates.

This is intentionally not a PnL backtest because ultra-hybrid segment outputs
are pair-level, not clean single-contract side-trade paths.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import polars as pl
import xgboost as xgb

from data_engine import DataEngine
from settings import (
    DB_TABLE_NAME,
    MODE_STRATEGY_PROFILES,
    SMART_ENTRY_CONFIG,
    SMART_STRATEGY_CONFIG,
)
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_manifest,
    load_raw_rows,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
LOGS_DIR = ROOT / "logs"


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return str(obj)


def _mode_profile() -> Dict[str, Any]:
    mode = str((SMART_STRATEGY_CONFIG or {}).get("mode", "INTRADAY") or "INTRADAY").upper()
    profile = dict((MODE_STRATEGY_PROFILES or {}).get(mode, {}) or {})
    out = dict(profile)
    out["mode"] = mode
    out["direction_threshold"] = float((SMART_ENTRY_CONFIG or {}).get("direction_threshold", 0.52) or 0.52)
    out["spike_threshold"] = float((SMART_ENTRY_CONFIG or {}).get("spike_threshold", 0.50) or 0.50)
    out["min_spike_score"] = float((SMART_ENTRY_CONFIG or {}).get("min_spike_score", 0.70) or 0.70)
    out["min_expected_gain"] = float((SMART_ENTRY_CONFIG or {}).get("min_expected_gain", 5.0) or 5.0)
    out["max_expected_stop"] = float((SMART_ENTRY_CONFIG or {}).get("max_expected_stop", 15.0) or 15.0)
    out["min_rr_ratio"] = float((SMART_ENTRY_CONFIG or {}).get("min_rr_ratio", 1.5) or 1.5)
    out["max_hold_candles"] = int((SMART_STRATEGY_CONFIG or {}).get("max_hold_candles", profile.get("max_hold_candles", 6)) or 6)
    return out


def _load_segment_dataset(seg_key: str) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src_type.startswith("INTRA") else DB_TABLE_NAME
    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    base_features = list(DataEngine().get_feature_columns())
    feature_path = seg_dir / "feature_columns.pkl"
    if not feature_path.exists():
        raise RuntimeError(f"{seg_key}: feature_columns missing at {feature_path}")
    feature_cols = [str(c) for c in list(joblib.load(feature_path) or []) if str(c).strip()]
    if not feature_cols:
        raise RuntimeError(f"{seg_key}: feature_columns empty at {feature_path}")

    df_raw = load_raw_rows(table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 0.6 if src_type.startswith("INTRA") else 1.2)),
    )
    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    df_pair = ensure_feature_cols(df_pair, feature_cols)
    train_df, val_df, test_df = split_time_ordered(df_pair, time_col)
    return {
        "seg_meta": seg_meta,
        "seg_dir": seg_dir,
        "src_type": src_type,
        "feature_cols": feature_cols,
        "feature_path": feature_path,
        "time_col": time_col,
        "df_raw": df_raw,
        "df_feat": df_feat,
        "df_pair": df_pair,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }


def _predict_current(seg_dir: Path, feature_cols: List[str], threshold_dir: float, threshold_spike: float, test_df: pl.DataFrame) -> Dict[str, Any]:
    df = ensure_feature_cols(test_df, feature_cols)
    X = df.select(feature_cols).to_numpy().astype(np.float32)

    mdl_gain = xgb.XGBRegressor()
    mdl_gain.load_model(str(seg_dir / "gain_model.json"))
    mdl_stop = xgb.XGBRegressor()
    mdl_stop.load_model(str(seg_dir / "stop_model.json"))
    mdl_dir = xgb.XGBClassifier()
    mdl_dir.load_model(str(seg_dir / "direction_model.json"))
    mdl_spk = xgb.XGBClassifier()
    mdl_spk.load_model(str(seg_dir / "spike_model.json"))

    gain_pred = mdl_gain.predict(X).astype(np.float64)
    stop_pred = mdl_stop.predict(X).astype(np.float64)
    direction_prob = mdl_dir.predict_proba(X)[:, 1].astype(np.float64)
    spike_prob = mdl_spk.predict_proba(X)[:, 1].astype(np.float64)
    dir_pred = (direction_prob >= float(threshold_dir)).astype(np.int32)
    spike_pred = (spike_prob >= float(threshold_spike)).astype(np.int32)

    return {
        "gain_pred": gain_pred,
        "stop_pred": stop_pred,
        "direction_prob": direction_prob,
        "spike_prob": spike_prob,
        "direction_pred": dir_pred,
        "spike_pred": spike_pred,
        "spike_score": direction_prob * spike_prob,
    }


def _entry_simulation(preds: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    gain = np.asarray(preds["gain_pred"], dtype=np.float64)
    stop = np.asarray(preds["stop_pred"], dtype=np.float64)
    direction_prob = np.asarray(preds["direction_prob"], dtype=np.float64)
    spike_prob = np.asarray(preds["spike_prob"], dtype=np.float64)
    spike_score = np.asarray(preds["spike_score"], dtype=np.float64)

    masks = {}
    masks["direction"] = direction_prob >= float(cfg["direction_threshold"])
    masks["spike"] = spike_prob >= float(cfg["spike_threshold"])
    masks["score"] = spike_score >= float(cfg["min_spike_score"])
    masks["gain"] = gain >= float(cfg["min_expected_gain"])
    masks["stop"] = np.abs(stop) <= float(cfg["max_expected_stop"])

    rr = np.where(np.abs(stop) > 1e-9, np.abs(gain / stop), 0.0)
    masks["rr"] = rr >= float(cfg["min_rr_ratio"])

    final_mask = masks["direction"] & masks["spike"] & masks["score"] & masks["gain"] & masks["stop"] & masks["rr"]
    n = len(gain)
    counts = {k: int(np.sum(v)) for k, v in masks.items()}
    counts["final"] = int(np.sum(final_mask))

    rates = {f"{k}_rate_pct": float((v / n) * 100.0) if n > 0 else 0.0 for k, v in counts.items()}

    return {
        "n_test_rows": int(n),
        "counts": counts,
        "rates": rates,
        "avg_predicted_gain_final": float(np.mean(gain[final_mask])) if np.any(final_mask) else 0.0,
        "avg_predicted_stop_final": float(np.mean(stop[final_mask])) if np.any(final_mask) else 0.0,
        "avg_direction_prob_final": float(np.mean(direction_prob[final_mask])) if np.any(final_mask) else 0.0,
        "avg_spike_prob_final": float(np.mean(spike_prob[final_mask])) if np.any(final_mask) else 0.0,
        "avg_spike_score_final": float(np.mean(spike_score[final_mask])) if np.any(final_mask) else 0.0,
        "avg_rr_final": float(np.mean(rr[final_mask])) if np.any(final_mask) else 0.0,
    }


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = now_ts()
    mode_cfg = _mode_profile()
    manifest = load_manifest()

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "strategy_mode": mode_cfg["mode"],
        "strategy_entry_config": mode_cfg,
        "segments": {},
    }

    for seg_key in ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M", "EOD_INDEX", "EOD_STOCKS"):
        ds = _load_segment_dataset(seg_key)
        seg_meta = ds["seg_meta"]
        seg_dir = ds["seg_dir"]
        seg_thresholds = dict((seg_meta.get("segment_thresholds", {}) or {}))
        dir_thr = float(seg_thresholds.get("direction", float((seg_meta.get("best", {}) or {}).get("threshold", 0.5)))
                        )
        spk_thr = float(seg_thresholds.get("spike", float((seg_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)))
                        )

        full_eval = eval_head_models(
            test_df=ds["test_df"],
            feature_cols=list(ds["feature_cols"]),
            seg_dir=seg_dir,
            direction_thr=dir_thr,
            spike_thr=spk_thr,
        )
        preds = _predict_current(
            seg_dir=seg_dir,
            feature_cols=list(ds["feature_cols"]),
            threshold_dir=dir_thr,
            threshold_spike=spk_thr,
            test_df=ds["test_df"],
        )
        entry_sim = _entry_simulation(preds, mode_cfg)

        report["segments"][seg_key] = {
            "source": str(ds["src_type"]),
            "feature_count": int(len(ds["feature_cols"])),
            "rows": {
                "raw": int(len(ds["df_raw"])),
                "features": int(len(ds["df_feat"])),
                "pair": int(len(ds["df_pair"])),
                "train": int(len(ds["train_df"])),
                "val": int(len(ds["val_df"])),
                "test": int(len(ds["test_df"])),
            },
            "thresholds": {
                "direction": dir_thr,
                "spike": spk_thr,
            },
            "metrics": full_eval,
            "entry_simulation": entry_sim,
        }

    out_json = LOGS_DIR / f"ultra_full_current_eval_{run_ts}.json"
    out_md = LOGS_DIR / f"ultra_full_current_eval_{run_ts}.md"
    latest = LOGS_DIR / "ultra_full_current_eval_latest.json"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines = [
        "# Ultra Full Current Evaluation",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- strategy_mode: {report['strategy_mode']}",
        f"- entry thresholds: dir>={mode_cfg['direction_threshold']:.2f}, spike>={mode_cfg['spike_threshold']:.2f}, score>={mode_cfg['min_spike_score']:.2f}, gain>={mode_cfg['min_expected_gain']:.1f}, stop<={mode_cfg['max_expected_stop']:.1f}, rr>={mode_cfg['min_rr_ratio']:.2f}",
        "",
    ]
    for seg_key, seg in report["segments"].items():
        m = seg["metrics"]
        sim = seg["entry_simulation"]
        md_lines.extend(
            [
                f"## {seg_key}",
                f"- rows: {seg['rows']}",
                f"- feature_count: {seg['feature_count']}",
                f"- thresholds: {seg['thresholds']}",
                f"- direction_bal: {m['direction_balanced_accuracy']:.4f}",
                f"- direction_f1: {m['direction_f1']:.4f}",
                f"- spike_bal: {m['spike_balanced_accuracy']:.4f}",
                f"- spike_f1: {m['spike_f1']:.4f}",
                f"- gain_rmse: {m['gain_rmse']:.4f}",
                f"- stop_rmse: {m['stop_rmse']:.4f}",
                f"- class_score: {m['class_score']:.4f}",
                f"- combined_rmse: {m['combined_rmse']:.4f}",
                f"- final signal count: {sim['counts']['final']}/{sim['n_test_rows']} ({sim['rates']['final_rate_pct']:.2f}%)",
                "",
            ]
        )
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    print(f"ULTRA_FULL_EVAL_JSON={out_json}")
    print(f"ULTRA_FULL_EVAL_MD={out_md}")


if __name__ == "__main__":
    main()
