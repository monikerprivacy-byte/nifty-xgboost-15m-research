#!/usr/bin/env python3
"""
Deep old-vs-new comparison for INTRADAY_STOCKS_15M.

Purpose:
- Compare current ultra baseline segment vs new capture_weighted_lowlr shadow segment.
- Validate compatibility with ultra-hybrid manifest/runtime loading path.
- Produce split-wise and bucket-wise evidence on historical data.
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
from tune_intraday_stocks_15m_research_all import _augment_research_features


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
OLD_SEG_DIR = ROOT / "models" / "ultra_hybrid" / "intraday_stocks_15m"
NEW_SEG_DIR = ROOT / "models" / "ultra_hybrid_shadow" / "intraday_stocks_15m_signal_capture"
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"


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


def _load_segment_pack(seg_dir: Path, fallback_thresholds: Dict[str, float]) -> Dict[str, Any]:
    if not seg_dir.exists():
        raise FileNotFoundError(f"Missing segment dir: {seg_dir}")

    feature_path = seg_dir / "feature_columns.pkl"
    if not feature_path.exists():
        raise FileNotFoundError(f"Missing feature columns: {feature_path}")
    feature_cols = [str(c) for c in list(joblib.load(feature_path) or []) if str(c).strip()]
    if not feature_cols:
        raise RuntimeError(f"Empty feature columns at {feature_path}")

    meta_path = seg_dir / "meta.json"
    thresholds = dict(fallback_thresholds)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        seg_thresholds = dict((meta.get("segment_thresholds") or {}))
        thresholds["direction"] = float(seg_thresholds.get("direction", thresholds["direction"]))
        thresholds["spike"] = float(seg_thresholds.get("spike", thresholds["spike"]))

    direction_model = xgb.XGBClassifier()
    direction_model.load_model(str(seg_dir / "direction_model.json"))
    spike_model = xgb.XGBClassifier()
    spike_model.load_model(str(seg_dir / "spike_model.json"))
    gain_model = xgb.XGBRegressor()
    gain_model.load_model(str(seg_dir / "gain_model.json"))
    stop_model = xgb.XGBRegressor()
    stop_model.load_model(str(seg_dir / "stop_model.json"))

    return {
        "dir": str(seg_dir),
        "feature_columns": feature_cols,
        "thresholds": thresholds,
        "models": {
            "direction": direction_model,
            "spike": spike_model,
            "gain": gain_model,
            "stop": stop_model,
        },
    }


def _evaluate(df: pl.DataFrame, pack: Dict[str, Any]) -> Dict[str, Any]:
    feature_cols = list(pack["feature_columns"])
    df_eval = tuner.ensure_feature_cols(df, feature_cols)
    models = dict(pack["models"])
    th = dict(pack["thresholds"])
    return tuner._evaluate_models(
        test_df=df_eval,
        feature_cols=feature_cols,
        direction_model=models["direction"],
        direction_thr=float(th["direction"]),
        spike_model=models["spike"],
        spike_thr=float(th["spike"]),
        gain_model=models["gain"],
        stop_model=models["stop"],
    )


def _compatibility_smoke() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "manifest_path": str(SHADOW_MANIFEST_PATH),
        "manifest_exists": SHADOW_MANIFEST_PATH.exists(),
        "manifest_load_ok": False,
        "predict_auto_smoke": [],
    }
    if not SHADOW_MANIFEST_PATH.exists():
        return out

    try:
        from predictor import PredictionEngine

        eng = PredictionEngine()
        eng._ULTRA_HYBRID_MANIFEST_PATH = SHADOW_MANIFEST_PATH
        ok = bool(eng.load_models())
        out["manifest_load_ok"] = ok
        if not ok:
            return out

        for sym in ("RELIANCE", "SBIN"):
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
    return out


def _bucketize_test_df(test_df: pl.DataFrame) -> pl.DataFrame:
    if "ts" not in test_df.columns:
        return test_df.with_columns(pl.lit("unknown").alias("_bucket"))
    return test_df.with_columns(
        [
            (pl.col("ts").cast(pl.Datetime, strict=False).dt.hour() * 60 + pl.col("ts").cast(pl.Datetime, strict=False).dt.minute()).alias("_m"),
        ]
    ).with_columns(
        [
            pl.when(pl.col("_m") < 630)
            .then(pl.lit("open_0915_1030"))
            .when(pl.col("_m") < 780)
            .then(pl.lit("mid_1030_1300"))
            .otherwise(pl.lit("late_1300_1530"))
            .alias("_bucket")
        ]
    ).drop(["_m"])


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days", type=int, default=2)
    ap.add_argument("--new-seg-dir", type=str, default=str(NEW_SEG_DIR))
    args = ap.parse_args()
    holdout_days = max(1, int(args.holdout_days))
    new_seg_dir = Path(str(args.new_seg_dir)).expanduser()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = now_ts()

    ds = tuner._segment_dataset("INTRADAY_STOCKS_15M", holdout_days=holdout_days)
    base_thr = dict(ds["baseline_thresholds"])

    old_pack = _load_segment_pack(OLD_SEG_DIR, fallback_thresholds=base_thr)
    new_pack = _load_segment_pack(new_seg_dir, fallback_thresholds=base_thr)

    train_df_raw = ds["train_df"]
    val_df_raw = ds["val_df"]
    test_df_raw = ds["test_df"]

    # Fair compare: if new pack depends on research_* columns, materialize them first.
    train_df = _augment_research_features(train_df_raw)
    val_df = _augment_research_features(val_df_raw)
    test_df = _augment_research_features(test_df_raw)
    full_df = pl.concat([train_df, val_df, test_df], how="vertical_relaxed")

    split_rows = {
        "train": int(len(train_df)),
        "val": int(len(val_df)),
        "test": int(len(test_df)),
        "full": int(len(full_df)),
    }

    split_metrics: Dict[str, Any] = {}
    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df), ("full", full_df)):
        old_m = _evaluate(frame, old_pack)
        new_m = _evaluate(frame, new_pack)
        split_metrics[name] = {
            "rows": int(len(frame)),
            "old": _compact_metrics(old_m),
            "new": _compact_metrics(new_m),
            "delta_new_minus_old": _delta_summary(new_m, old_m),
        }

    symbol_breakdown: List[Dict[str, Any]] = []
    if "symbol" in test_df.columns:
        syms = [str(s) for s in sorted(set(test_df.get_column("symbol").to_list()))]
        for sym in syms:
            sub = test_df.filter(pl.col("symbol") == pl.lit(sym))
            if sub.is_empty():
                continue
            old_m = _evaluate(sub, old_pack)
            new_m = _evaluate(sub, new_pack)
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
            old_m = _evaluate(sub, old_pack)
            new_m = _evaluate(sub, new_pack)
            bucket_breakdown.append(
                {
                    "bucket": b,
                    "rows": int(len(sub)),
                    "old": _compact_metrics(old_m),
                    "new": _compact_metrics(new_m),
                    "delta_new_minus_old": _delta_summary(new_m, old_m),
                }
            )

    missing_old = [c for c in old_pack["feature_columns"] if c not in full_df.columns]
    missing_new = [c for c in new_pack["feature_columns"] if c not in full_df.columns]
    compat_smoke = _compatibility_smoke()

    summary_flags = {
        "old_feature_schema_missing_count": int(len(missing_old)),
        "new_feature_schema_missing_count": int(len(missing_new)),
        "shadow_manifest_load_ok": bool(compat_smoke.get("manifest_load_ok", False)),
        "predict_auto_smoke_all_ok": bool(
            compat_smoke.get("predict_auto_smoke")
            and all(bool(x.get("ok", False)) for x in list(compat_smoke.get("predict_auto_smoke") or []))
        ),
    }
    summary_flags["compatible_with_ultra_hybrid_runtime"] = bool(
        summary_flags["new_feature_schema_missing_count"] == 0
        and summary_flags["shadow_manifest_load_ok"]
    )

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "segment": "INTRADAY_STOCKS_15M",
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
            "dir": new_pack["dir"],
            "feature_count": int(len(new_pack["feature_columns"])),
            "thresholds": dict(new_pack["thresholds"]),
        },
        "split_metrics": split_metrics,
        "test_symbol_breakdown": symbol_breakdown,
        "test_time_bucket_breakdown": bucket_breakdown,
        "compatibility": {
            "feature_schema": {
                "missing_old_features": missing_old,
                "missing_new_features": missing_new,
            },
            "runtime_smoke": compat_smoke,
            "summary_flags": summary_flags,
        },
    }

    out_json = LOGS_DIR / f"sandbox_intraday_stocks_15m_old_vs_new_compare_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_intraday_stocks_15m_old_vs_new_compare_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_intraday_stocks_15m_old_vs_new_compare_latest.json"
    latest_md = LOGS_DIR / "sandbox_intraday_stocks_15m_old_vs_new_compare_latest.md"

    payload = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    md_lines: List[str] = [
        "# INTRADAY_STOCKS_15M Old vs New Deep Compare",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Holdout days: {report['holdout_days']}",
        f"- Holdout dates: {', '.join(report['holdout_dates'])}",
        f"- Rows (train/val/test/full): {split_rows['train']} / {split_rows['val']} / {split_rows['test']} / {split_rows['full']}",
        f"- Baseline feature count: {report['baseline_pack']['feature_count']}",
        f"- New feature count: {report['new_pack']['feature_count']}",
        f"- Runtime compatibility (summary): {report['compatibility']['summary_flags']['compatible_with_ultra_hybrid_runtime']}",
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
    flags = report["compatibility"]["summary_flags"]
    md_lines.extend(
        [
            f"- Missing old features: {flags['old_feature_schema_missing_count']}",
            f"- Missing new features: {flags['new_feature_schema_missing_count']}",
            f"- Shadow manifest load OK: {flags['shadow_manifest_load_ok']}",
            f"- predict_auto smoke all OK: {flags['predict_auto_smoke_all_ok']}",
            "",
        ]
    )

    text = "\n".join(md_lines)
    out_md.write_text(text, encoding="utf-8")
    latest_md.write_text(text, encoding="utf-8")

    print(str(out_json))


if __name__ == "__main__":
    main()
