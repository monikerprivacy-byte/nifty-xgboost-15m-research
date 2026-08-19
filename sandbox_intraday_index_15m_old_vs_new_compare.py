#!/usr/bin/env python3
"""
Deep old-vs-new comparison for INTRADAY_INDEX_15M.

Compares:
- Old baseline: models/ultra_hybrid/intraday_index_15m
- New tuned: segment wiring from models/ultra_hybrid_shadow/ultra_hybrid_manifest_shadow.json

Includes runtime compatibility smoke + split/symbol/time-bucket metrics.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import polars as pl
import xgboost as xgb

import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
OLD_SEG_DIR = ROOT / "models" / "ultra_hybrid" / "intraday_index_15m"
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"
SEG_KEY = "INTRADAY_INDEX_15M"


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
    return round(fv, d)


def _compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "class_score",
        "direction_balanced_accuracy",
        "spike_balanced_accuracy",
        "signal_rate",
        "big_move_capture_spike_recall",
        "gain_rmse",
        "stop_rmse",
        "combined_rmse",
    ]
    return {k: _round(m.get(k)) for k in keys}


def _delta_summary(new_m: Dict[str, Any], old_m: Dict[str, Any]) -> Dict[str, Any]:
    d = tuner._delta_metrics(new_m, old_m)
    return {
        "class_score": _round(d.get("class_score")),
        "direction_balanced_accuracy": _round(d.get("direction_balanced_accuracy")),
        "spike_balanced_accuracy": _round(d.get("spike_balanced_accuracy")),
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


def _load_old_pack(fallback_thresholds: Dict[str, float]) -> Dict[str, Any]:
    if not OLD_SEG_DIR.exists():
        raise FileNotFoundError(f"Missing old segment dir: {OLD_SEG_DIR}")
    feature_cols = [str(c) for c in list(joblib.load(OLD_SEG_DIR / "feature_columns.pkl") or []) if str(c).strip()]
    if not feature_cols:
        raise RuntimeError("Old feature columns empty")

    dir_model = xgb.XGBClassifier()
    dir_model.load_model(str(OLD_SEG_DIR / "direction_model.json"))
    spk_model = xgb.XGBClassifier()
    spk_model.load_model(str(OLD_SEG_DIR / "spike_model.json"))
    gain_model = xgb.XGBRegressor()
    gain_model.load_model(str(OLD_SEG_DIR / "gain_model.json"))
    stop_model = xgb.XGBRegressor()
    stop_model.load_model(str(OLD_SEG_DIR / "stop_model.json"))

    old_meta = json.loads((OLD_SEG_DIR / "meta.json").read_text(encoding="utf-8"))
    seg_thr = dict(old_meta.get("segment_thresholds") or {})
    thresholds = {
        "direction": float(seg_thr.get("direction", fallback_thresholds.get("direction", 0.5))),
        "spike": float(seg_thr.get("spike", fallback_thresholds.get("spike", 0.5))),
    }

    return {
        "dir": str(OLD_SEG_DIR),
        "feature_columns": feature_cols,
        "thresholds": thresholds,
        "models": {
            "direction": dir_model,
            "spike": spk_model,
            "gain": gain_model,
            "stop": stop_model,
        },
    }


def _evaluate_old(df: pl.DataFrame, old_pack: Dict[str, Any]) -> Dict[str, Any]:
    cols = list(old_pack["feature_columns"])
    dfe = tuner.ensure_feature_cols(df, cols)
    m = dict(old_pack["models"])
    th = dict(old_pack["thresholds"])
    return tuner._evaluate_models(
        test_df=dfe,
        feature_cols=cols,
        direction_model=m["direction"],
        direction_thr=float(th["direction"]),
        spike_model=m["spike"],
        spike_thr=float(th["spike"]),
        gain_model=m["gain"],
        stop_model=m["stop"],
    )


def _evaluate_new(df: pl.DataFrame, fallback_feature_cols: List[str], shadow_manifest: Dict[str, Any]) -> Dict[str, Any]:
    out = tuner._eval_shadow_segment(
        seg_key=SEG_KEY,
        test_df=df,
        fallback_feature_cols=list(fallback_feature_cols),
        shadow_manifest=shadow_manifest,
    )
    if not bool(out.get("available", False)):
        raise RuntimeError("Shadow segment not available for INTRADAY_INDEX_15M")
    return {
        "metrics": dict(out.get("metrics") or {}),
        "thresholds": dict(out.get("thresholds") or {}),
        "feature_count_eval_union": int(out.get("feature_count_eval_union") or 0),
    }


def _bucketize_test_df(test_df: pl.DataFrame) -> pl.DataFrame:
    if "ts" not in test_df.columns:
        return test_df.with_columns(pl.lit("unknown").alias("_bucket"))
    return (
        test_df.with_columns(
            [
                (pl.col("ts").cast(pl.Datetime, strict=False).dt.hour() * 60 + pl.col("ts").cast(pl.Datetime, strict=False).dt.minute()).alias("_m")
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("_m") < 630)
                .then(pl.lit("open_0915_1030"))
                .when(pl.col("_m") < 780)
                .then(pl.lit("mid_1030_1300"))
                .otherwise(pl.lit("late_1300_1530"))
                .alias("_bucket")
            ]
        )
        .drop(["_m"])
    )


def _compatibility_smoke(shadow_manifest: Dict[str, Any], full_df: pl.DataFrame, fallback_feature_cols: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "manifest_path": str(SHADOW_MANIFEST_PATH),
        "manifest_exists": SHADOW_MANIFEST_PATH.exists(),
        "manifest_load_ok": False,
        "predict_auto_smoke": [],
    }

    seg_cfg = ((shadow_manifest.get("segments") or {}).get(SEG_KEY) or {})
    head_map = dict(seg_cfg.get("head_feature_columns") or {})
    shared_fc = str(seg_cfg.get("feature_columns") or "")
    required_new_cols: List[str] = []
    for head in ("direction", "spike", "gain", "stop"):
        p = str(head_map.get(head) or "").strip()
        cols = tuner._load_feature_cols_from_any(p if p else shared_fc, fallback_feature_cols)
        required_new_cols.extend(cols)
    required_new_cols = list(dict.fromkeys([str(c) for c in required_new_cols if str(c).strip()]))
    missing_new = [c for c in required_new_cols if c not in full_df.columns]
    missing_old = [c for c in fallback_feature_cols if c not in full_df.columns]

    out["feature_schema"] = {
        "required_new_feature_count": int(len(required_new_cols)),
        "missing_new_features": missing_new,
        "missing_old_features": missing_old,
    }

    if not SHADOW_MANIFEST_PATH.exists():
        return out

    try:
        from predictor import PredictionEngine

        eng = PredictionEngine()
        eng._ULTRA_HYBRID_MANIFEST_PATH = SHADOW_MANIFEST_PATH
        ok = bool(eng.load_models())
        out["manifest_load_ok"] = ok
        if ok:
            for sym in ("NIFTY", "BANKNIFTY"):
                for side in ("CE", "PE"):
                    row: Dict[str, Any] = {"symbol": sym, "side": side, "ok": False}
                    try:
                        pred = eng.predict_auto(symbol=sym, option_type=side, use_optimized_settings=True)
                        signal = dict((pred or {}).get("signal") or {})
                        row["ok"] = True
                        row["is_trade_allowed"] = bool(signal.get("is_trade_allowed", False))
                        row["confidence_pct"] = _round(signal.get("confidence_pct"))
                        row["direction_probability"] = _round(signal.get("direction_probability"))
                        row["spike_probability"] = _round(signal.get("spike_probability"))
                    except Exception as e:
                        row["error"] = f"{type(e).__name__}:{e}"
                    out["predict_auto_smoke"].append(row)
    except Exception as e:
        out["error"] = f"{type(e).__name__}:{e}"

    summary_flags = {
        "old_feature_schema_missing_count": int(len(missing_old)),
        "new_feature_schema_missing_count": int(len(missing_new)),
        "shadow_manifest_load_ok": bool(out.get("manifest_load_ok", False)),
        "predict_auto_smoke_all_ok": bool(
            out.get("predict_auto_smoke")
            and all(bool(x.get("ok", False)) for x in list(out.get("predict_auto_smoke") or []))
        ),
    }
    summary_flags["compatible_with_ultra_hybrid_runtime"] = bool(
        summary_flags["new_feature_schema_missing_count"] == 0 and summary_flags["shadow_manifest_load_ok"]
    )
    out["summary_flags"] = summary_flags
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days", type=int, default=2)
    args = ap.parse_args()
    holdout_days = max(1, int(args.holdout_days))

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = now_ts()

    ds = tuner._segment_dataset(SEG_KEY, holdout_days=holdout_days)
    old_pack = _load_old_pack(fallback_thresholds=dict(ds["baseline_thresholds"]))
    shadow_manifest = tuner._load_shadow_manifest()

    train_df = ds["train_df"]
    val_df = ds["val_df"]
    test_df = ds["test_df"]
    full_df = pl.concat([train_df, val_df, test_df], how="vertical_relaxed")

    split_rows = {
        "train": int(len(train_df)),
        "val": int(len(val_df)),
        "test": int(len(test_df)),
        "full": int(len(full_df)),
    }

    split_metrics: Dict[str, Any] = {}
    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df), ("full", full_df)):
        old_m = _evaluate_old(frame, old_pack)
        new_eval = _evaluate_new(frame, fallback_feature_cols=list(ds["old_feature_cols"]), shadow_manifest=shadow_manifest)
        new_m = dict(new_eval["metrics"])
        split_metrics[name] = {
            "rows": int(len(frame)),
            "old": _compact_metrics(old_m),
            "new": _compact_metrics(new_m),
            "new_eval_meta": {
                "thresholds": dict(new_eval["thresholds"]),
                "feature_count_eval_union": int(new_eval["feature_count_eval_union"]),
            },
            "delta_new_minus_old": _delta_summary(new_m, old_m),
        }

    symbol_breakdown: List[Dict[str, Any]] = []
    if "symbol" in test_df.columns:
        syms = [str(s) for s in sorted(set(test_df.get_column("symbol").to_list()))]
        for sym in syms:
            sub = test_df.filter(pl.col("symbol") == pl.lit(sym))
            if sub.is_empty():
                continue
            old_m = _evaluate_old(sub, old_pack)
            new_m = _evaluate_new(sub, fallback_feature_cols=list(ds["old_feature_cols"]), shadow_manifest=shadow_manifest)["metrics"]
            symbol_breakdown.append(
                {
                    "symbol": sym,
                    "rows": int(len(sub)),
                    "old": _compact_metrics(old_m),
                    "new": _compact_metrics(new_m),
                    "delta_new_minus_old": _delta_summary(new_m, old_m),
                }
            )

    bucket_breakdown: List[Dict[str, Any]] = []
    bucket_df = _bucketize_test_df(test_df)
    if "_bucket" in bucket_df.columns:
        buckets = [str(b) for b in sorted(set(bucket_df.get_column("_bucket").to_list()))]
        for b in buckets:
            sub = bucket_df.filter(pl.col("_bucket") == pl.lit(b))
            if sub.is_empty():
                continue
            old_m = _evaluate_old(sub, old_pack)
            new_m = _evaluate_new(sub, fallback_feature_cols=list(ds["old_feature_cols"]), shadow_manifest=shadow_manifest)["metrics"]
            bucket_breakdown.append(
                {
                    "bucket": b,
                    "rows": int(len(sub)),
                    "old": _compact_metrics(old_m),
                    "new": _compact_metrics(new_m),
                    "delta_new_minus_old": _delta_summary(new_m, old_m),
                }
            )

    compat = _compatibility_smoke(
        shadow_manifest=shadow_manifest,
        full_df=full_df,
        fallback_feature_cols=list(ds["old_feature_cols"]),
    )

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "segment": SEG_KEY,
        "holdout_days": int(holdout_days),
        "holdout_dates": list(ds.get("holdout_dates") or []),
        "rows": split_rows,
        "symbols_count": int(len(ds.get("symbols") or [])),
        "baseline_pack": {
            "dir": old_pack["dir"],
            "feature_count": int(len(old_pack["feature_columns"])),
            "thresholds": dict(old_pack["thresholds"]),
        },
        "new_pack": {
            "shadow_manifest": str(SHADOW_MANIFEST_PATH),
            "segment_key": SEG_KEY,
        },
        "split_metrics": split_metrics,
        "test_symbol_breakdown": symbol_breakdown,
        "test_time_bucket_breakdown": bucket_breakdown,
        "compatibility": compat,
    }

    out_json = LOGS_DIR / f"sandbox_intraday_index_15m_old_vs_new_compare_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_intraday_index_15m_old_vs_new_compare_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_intraday_index_15m_old_vs_new_compare_latest.json"
    latest_md = LOGS_DIR / "sandbox_intraday_index_15m_old_vs_new_compare_latest.md"

    payload = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    md_lines: List[str] = [
        "# INTRADAY_INDEX_15M Old vs New Deep Compare",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Holdout days: {report['holdout_days']}",
        f"- Holdout dates: {', '.join(report['holdout_dates'])}",
        f"- Rows (train/val/test/full): {split_rows['train']} / {split_rows['val']} / {split_rows['test']} / {split_rows['full']}",
        f"- Baseline feature count: {report['baseline_pack']['feature_count']}",
        f"- Runtime compatibility (summary): {bool((report['compatibility'].get('summary_flags') or {}).get('compatible_with_ultra_hybrid_runtime', False))}",
        "",
        "## Split Summary",
        "",
    ]

    for split in ("train", "val", "test", "full"):
        s = report["split_metrics"][split]
        d = s["delta_new_minus_old"]
        md_lines.extend(
            [
                f"### {split.upper()} ({s['rows']} rows)",
                f"- Class score delta: {d['class_score']}",
                f"- Direction bal delta: {d['direction_balanced_accuracy']}",
                f"- Spike bal delta: {d['spike_balanced_accuracy']}",
                f"- Signal rate delta: {d['signal_rate']}",
                f"- Big-move capture delta: {d['big_move_capture_spike_recall']}",
                f"- Gain RMSE improvement: {d['gain_rmse_improvement_pct']}%",
                f"- Stop RMSE improvement: {d['stop_rmse_improvement_pct']}%",
                "",
            ]
        )

    md_lines.extend(["## Compatibility", ""])
    flags = dict(report["compatibility"].get("summary_flags") or {})
    md_lines.extend(
        [
            f"- Missing old features: {flags.get('old_feature_schema_missing_count')}",
            f"- Missing new features: {flags.get('new_feature_schema_missing_count')}",
            f"- Shadow manifest load OK: {flags.get('shadow_manifest_load_ok')}",
            f"- predict_auto smoke all OK: {flags.get('predict_auto_smoke_all_ok')}",
            "",
        ]
    )

    text = "\n".join(md_lines)
    out_md.write_text(text, encoding="utf-8")
    latest_md.write_text(text, encoding="utf-8")

    print(str(out_json))


if __name__ == "__main__":
    main()

