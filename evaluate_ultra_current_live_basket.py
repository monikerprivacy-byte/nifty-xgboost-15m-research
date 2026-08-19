#!/usr/bin/env python3
"""
Evaluate current ultra-hybrid segments on the current live symbol basket only.

This answers whether the deployed ultra bundle still looks healthy after the
runtime universe was reduced from the older broader basket to the current live
basket from data/live_gateway_config.json.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import polars as pl

from data_engine import DataEngine
from evaluate_ultra_full_current import _entry_simulation, _mode_profile, _predict_current, json_safe
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_raw_rows,
    load_segment_meta,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from settings import DB_TABLE_NAME
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
LOGS_DIR = ROOT / "logs"
CFG_PATH = ROOT / "data" / "live_gateway_config.json"
FULL_EVAL_LATEST = LOGS_DIR / "ultra_full_current_eval_latest.json"


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_live_symbols() -> List[str]:
    payload = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    return [str(s).upper().strip() for s in (payload.get("symbols") or []) if str(s).strip()]


def _load_segment_dataset(seg_key: str, symbols: List[str]) -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src_type.startswith("INTRA") else DB_TABLE_NAME
    train_symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    use_symbols = [s for s in symbols if s in train_symbols]
    if not use_symbols:
        return {
            "seg_meta": seg_meta,
            "seg_dir": seg_dir,
            "src_type": src_type,
            "train_symbols": train_symbols,
            "use_symbols": [],
            "feature_cols": [],
            "time_col": None,
            "df_raw": pl.DataFrame(),
            "df_feat": pl.DataFrame(),
            "df_pair": pl.DataFrame(),
            "train_df": pl.DataFrame(),
            "val_df": pl.DataFrame(),
            "test_df": pl.DataFrame(),
        }

    de = DataEngine()
    base_features = list(de.get_feature_columns())
    feature_path = seg_dir / "feature_columns.pkl"
    feature_cols = [str(c) for c in list(joblib.load(feature_path) or []) if str(c).strip()]

    df_raw = load_raw_rows(table, use_symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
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
        "train_symbols": train_symbols,
        "use_symbols": use_symbols,
        "feature_cols": feature_cols,
        "time_col": time_col,
        "df_raw": df_raw,
        "df_feat": df_feat,
        "df_pair": df_pair,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = now_ts()
    live_symbols = _load_live_symbols()
    mode_cfg = _mode_profile()
    full_eval = json.loads(FULL_EVAL_LATEST.read_text(encoding="utf-8")) if FULL_EVAL_LATEST.exists() else {}

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "live_symbols": live_symbols,
        "live_symbol_count": len(live_symbols),
        "strategy_entry_config": mode_cfg,
        "segments": {},
    }

    for seg_key in ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M", "EOD_INDEX", "EOD_STOCKS"):
        ds = _load_segment_dataset(seg_key, live_symbols)
        seg_meta = ds["seg_meta"]
        seg_thresholds = dict((seg_meta.get("segment_thresholds", {}) or {}))
        dir_thr = float(seg_thresholds.get("direction", float((seg_meta.get("best", {}) or {}).get("threshold", 0.5))))
        spk_thr = float(seg_thresholds.get("spike", float((seg_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5))))

        if not ds["use_symbols"] or ds["test_df"].is_empty():
            report["segments"][seg_key] = {
                "source": str(ds["src_type"]),
                "train_symbol_count": int(len(ds["train_symbols"])),
                "live_symbol_count": int(len(ds["use_symbols"])),
                "live_symbols_used": list(ds["use_symbols"]),
                "rows": {
                    "raw": int(len(ds["df_raw"])),
                    "features": int(len(ds["df_feat"])),
                    "pair": int(len(ds["df_pair"])),
                    "train": int(len(ds["train_df"])),
                    "val": int(len(ds["val_df"])),
                    "test": int(len(ds["test_df"])),
                },
                "skipped": True,
                "reason": "no live symbols in segment or no test rows",
            }
            continue

        subset_eval = eval_head_models(
            test_df=ds["test_df"],
            feature_cols=list(ds["feature_cols"]),
            seg_dir=ds["seg_dir"],
            direction_thr=dir_thr,
            spike_thr=spk_thr,
        )
        preds = _predict_current(
            seg_dir=ds["seg_dir"],
            feature_cols=list(ds["feature_cols"]),
            threshold_dir=dir_thr,
            threshold_spike=spk_thr,
            test_df=ds["test_df"],
        )
        entry_sim = _entry_simulation(preds, mode_cfg)

        full_seg = ((full_eval.get("segments") or {}).get(seg_key) or {})
        full_metrics = dict(full_seg.get("metrics") or {})
        delta = {}
        for k, v in subset_eval.items():
            if k in full_metrics and isinstance(full_metrics.get(k), (int, float)):
                delta[k] = float(v) - float(full_metrics[k])

        report["segments"][seg_key] = {
            "source": str(ds["src_type"]),
            "train_symbol_count": int(len(ds["train_symbols"])),
            "live_symbol_count": int(len(ds["use_symbols"])),
            "live_symbols_used": list(ds["use_symbols"]),
            "rows": {
                "raw": int(len(ds["df_raw"])),
                "features": int(len(ds["df_feat"])),
                "pair": int(len(ds["df_pair"])),
                "train": int(len(ds["train_df"])),
                "val": int(len(ds["val_df"])),
                "test": int(len(ds["test_df"])),
            },
            "thresholds": {"direction": dir_thr, "spike": spk_thr},
            "metrics_current_live_basket": subset_eval,
            "metrics_full_training_universe_reference": full_metrics,
            "metrics_delta_vs_full_reference": delta,
            "entry_simulation_current_live_basket": entry_sim,
        }

    out_json = LOGS_DIR / f"ultra_live_basket_eval_{run_ts}.json"
    latest_json = LOGS_DIR / "ultra_live_basket_eval_latest.json"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines = [
        "# Ultra Live Basket Evaluation",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Live symbols ({report['live_symbol_count']}): {', '.join(live_symbols)}",
        "",
    ]
    for seg_key, seg in report["segments"].items():
        md_lines.append(f"## {seg_key}")
        if seg.get("skipped"):
            md_lines.append(f"- Skipped: {seg.get('reason')}")
            md_lines.append("")
            continue
        md_lines.extend(
            [
                f"- Live symbols used: {', '.join(seg['live_symbols_used'])}",
                f"- Rows test: {seg['rows']['test']}",
                f"- Direction bal: {seg['metrics_current_live_basket']['direction_balanced_accuracy']:.4f}",
                f"- Spike bal: {seg['metrics_current_live_basket']['spike_balanced_accuracy']:.4f}",
                f"- Class score: {seg['metrics_current_live_basket']['class_score']:.4f}",
                f"- Entry final rate: {seg['entry_simulation_current_live_basket']['rates']['final_rate_pct']:.4f}%",
                "",
            ]
        )
    (LOGS_DIR / f"ultra_live_basket_eval_{run_ts}.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(str(out_json))


if __name__ == "__main__":
    main()
