#!/usr/bin/env python3
"""
Deep EOD option research for EOD_INDEX + EOD_STOCKS.

Research layers:
1) Old research recovery (bestmix backups, deploy deltas, smoke/gain-stop logs).
2) EOD raw-data profiling on options_data.
3) Fresh multi-window model evaluation (baseline vs shadow).
4) Diagnostics by perspective (symbol / CE-PE / moneyness / return buckets).

Evaluation-only. No model overwrite/deploy.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb

import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from settings import DB_TABLE_NAME
from train_ultra_hybrid_fresh import load_raw_rows


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"

SEGMENTS = ("EOD_INDEX", "EOD_STOCKS")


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
        "direction_recall",
        "spike_balanced_accuracy",
        "spike_recall",
        "signal_rate",
        "big_move_capture_spike_recall",
        "gain_rmse",
        "stop_rmse",
        "combined_rmse",
        "no_signal_flag",
    ]
    out: Dict[str, Any] = {}
    for k in keys:
        if k == "no_signal_flag":
            out[k] = bool(m.get(k, False))
        else:
            out[k] = _round(m.get(k))
    return out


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


def _parse_holdout_list(v: str) -> List[int]:
    out: List[int] = []
    for t in str(v or "").split(","):
        tt = t.strip()
        if not tt:
            continue
        try:
            n = max(2, int(tt))
        except Exception:
            continue
        if n not in out:
            out.append(n)
    return out if out else [10, 20, 40]


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _meta_test_snapshot(meta: Dict[str, Any]) -> Dict[str, Any]:
    best = dict(meta.get("best") or {})
    hm = dict(meta.get("head_metrics") or {})
    return {
        "generated_at": meta.get("generated_at"),
        "updated_at": meta.get("updated_at"),
        "feature_kept": meta.get("feature_pruning", {}).get("kept"),
        "test_accuracy": _round(best.get("test_accuracy")),
        "test_balanced_accuracy": _round(best.get("test_balanced_accuracy")),
        "direction_threshold": _round((meta.get("segment_thresholds") or {}).get("direction")),
        "spike_threshold": _round((meta.get("segment_thresholds") or {}).get("spike")),
        "gain_rmse": _round(hm.get("gain_rmse")),
        "stop_rmse": _round(hm.get("stop_rmse")),
        "spike_balanced_accuracy": _round(hm.get("spike_balanced_accuracy")),
    }


def _backup_meta_timeline(seg_slug: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(ROOT.glob(f"logs/ultra_bestmix_backup_*/{seg_slug}/meta.json")):
        meta = _load_json(p)
        if not meta:
            continue
        rows.append(
            {
                "backup_dir": str(p.parent.parent),
                "meta_path": str(p),
                "snapshot": _meta_test_snapshot(meta),
            }
        )
    return rows


def _deploy_delta_timeline(seg_key: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(ROOT.glob("logs/ultra_bestmix_deploy_report_*.json")):
        d = _load_json(p)
        if not d:
            continue
        seg = ((d.get("segments") or {}).get(seg_key) or {})
        if not seg:
            continue
        rows.append(
            {
                "report_path": str(p),
                "run_started": d.get("run_started"),
                "run_finished": d.get("run_finished"),
                "delta_after_minus_before": dict(seg.get("delta_after_minus_before") or {}),
                "rows": dict(seg.get("rows") or {}),
            }
        )
    return rows


def _extract_eod_log_summary() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["ultra_eod_smoke_compare_latest"] = _load_json(ROOT / "logs" / "ultra_eod_smoke_compare_latest.json")
    out["ultra_eod_gain_stop_compare_latest"] = _load_json(ROOT / "logs" / "ultra_eod_gain_stop_compare_latest.json")
    out["ultra_full_current_eval_latest"] = _load_json(ROOT / "logs" / "ultra_full_current_eval_latest.json")
    out["signal_capture_tuner_latest"] = _load_json(ROOT / "logs" / "sandbox_ultra_hybrid_signal_capture_tuner_latest.json")
    out["feed_recon_baseline_eod_latest"] = _load_json(ROOT / "logs" / "feed_recon_baseline_eod_latest.json")
    out["feed_recon_aug_eod_latest"] = _load_json(ROOT / "logs" / "feed_recon_aug_eod_latest.json")
    return out


def _compact_recon(d: Dict[str, Any]) -> Dict[str, Any]:
    if not d:
        return {}
    res = list(d.get("results") or [])
    picks: List[Dict[str, Any]] = []
    for r in res:
        met = dict(r.get("metrics") or {})
        g = dict(met.get("gain") or {})
        s = dict(met.get("stop") or {})
        dr = dict(met.get("direction") or {})
        sp = dict(met.get("spike") or {})
        picks.append(
            {
                "name": r.get("name"),
                "feature_count": r.get("feature_count"),
                "direction_balanced_accuracy": _round(dr.get("balanced_accuracy")),
                "spike_balanced_accuracy": _round(sp.get("balanced_accuracy")),
                "direction_f1": _round(dr.get("f1")),
                "spike_f1": _round(sp.get("f1")),
                "gain_rmse": _round(g.get("rmse")),
                "stop_rmse": _round(s.get("rmse")),
                "combined_rmse": _round((float(g.get("rmse", 0.0)) + float(s.get("rmse", 0.0)))),
            }
        )
    picks_sorted_class = sorted(
        picks,
        key=lambda x: float((x.get("direction_balanced_accuracy") or 0.0) + (x.get("spike_balanced_accuracy") or 0.0)),
        reverse=True,
    )
    picks_sorted_rmse = sorted(picks, key=lambda x: float(x.get("combined_rmse") or 1e18))
    return {
        "summary": dict(d.get("summary") or {}),
        "top_by_class": picks_sorted_class[:3],
        "top_by_rmse": picks_sorted_rmse[:3],
    }


def _collect_old_research() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "generated_at": now_iso(),
        "current_meta": {},
        "backup_timeline": {},
        "deploy_delta_timeline": {},
        "logs": {},
    }
    for seg in SEGMENTS:
        slug = seg.lower()
        cur_meta = _load_json(ROOT / "models" / "ultra_hybrid" / slug / "meta.json")
        out["current_meta"][seg] = _meta_test_snapshot(cur_meta)
        out["backup_timeline"][seg] = _backup_meta_timeline(slug)
        out["deploy_delta_timeline"][seg] = _deploy_delta_timeline(seg)

    logs = _extract_eod_log_summary()
    out["logs"]["smoke_compare"] = {
        seg: ((logs.get("ultra_eod_smoke_compare_latest", {}).get("segments") or {}).get(seg, {}))
        for seg in SEGMENTS
    }
    out["logs"]["gain_stop_compare"] = {
        seg: ((logs.get("ultra_eod_gain_stop_compare_latest", {}).get("segments") or {}).get(seg, {}))
        for seg in SEGMENTS
    }
    out["logs"]["full_current_eval"] = {
        seg: ((logs.get("ultra_full_current_eval_latest", {}).get("segments") or {}).get(seg, {}))
        for seg in SEGMENTS
    }
    out["logs"]["signal_capture_tuner"] = {
        "final_verdict_rows": [
            r
            for r in list((logs.get("signal_capture_tuner_latest", {}).get("final_verdict_table") or []))
            if str(r.get("segment")) in SEGMENTS
        ]
    }
    out["logs"]["feed_recon_baseline"] = _compact_recon(logs.get("feed_recon_baseline_eod_latest", {}))
    out["logs"]["feed_recon_aug"] = _compact_recon(logs.get("feed_recon_aug_eod_latest", {}))
    return out


def _data_profile_for_symbols(symbols: Sequence[str]) -> Dict[str, Any]:
    syms = [str(s).upper().strip() for s in symbols if str(s).strip()]
    df = load_raw_rows(DB_TABLE_NAME, syms)
    if df.is_empty():
        return {"rows": 0}

    cols = set(df.columns)
    out: Dict[str, Any] = {
        "rows": int(len(df)),
        "symbols_count": int(df.select(pl.col("symbol").n_unique()).item()) if "symbol" in cols else None,
        "date_range": {},
        "null_rate_pct": {},
        "ce_pe_counts": {},
        "top_symbols_by_rows": [],
        "top_expiries_by_rows": [],
        "latest_30d_rows": None,
        "latest_30d_symbol_coverage": None,
    }

    if "date" in cols:
        dmin = df.select(pl.col("date").cast(pl.Date, strict=False).min()).item()
        dmax = df.select(pl.col("date").cast(pl.Date, strict=False).max()).item()
        out["date_range"] = {"min": str(dmin) if dmin is not None else None, "max": str(dmax) if dmax is not None else None}
        if dmax is not None:
            cut = pl.lit(dmax) - pl.duration(days=30)
            d30 = df.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("date")).filter(pl.col("date") >= cut)
            out["latest_30d_rows"] = int(len(d30))
            out["latest_30d_symbol_coverage"] = int(d30.select(pl.col("symbol").n_unique()).item()) if "symbol" in cols else None

    for c in ("open", "high", "low", "close", "vol", "oi", "underlying_price", "strike", "expiry_date"):
        if c in cols:
            nn = int(df.select(pl.col(c).is_null().sum()).item())
            out["null_rate_pct"][c] = _round((nn / max(1, len(df))) * 100.0, 4)

    if "option_type" in cols:
        cepe = (
            df.with_columns(pl.col("option_type").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("option_type"))
            .group_by("option_type")
            .agg(pl.len().alias("rows"))
            .sort("rows", descending=True)
        )
        out["ce_pe_counts"] = {str(r["option_type"]): int(r["rows"]) for r in cepe.to_dicts()}

    if "symbol" in cols:
        sym = df.group_by("symbol").agg(pl.len().alias("rows")).sort("rows", descending=True).head(15)
        out["top_symbols_by_rows"] = sym.to_dicts()

    if "expiry_date" in cols:
        exp = (
            df.with_columns(pl.col("expiry_date").cast(pl.Date, strict=False).alias("expiry_date"))
            .group_by("expiry_date")
            .agg(pl.len().alias("rows"))
            .sort("rows", descending=True)
            .head(12)
        )
        out["top_expiries_by_rows"] = [{**r, "expiry_date": str(r.get("expiry_date"))} for r in exp.to_dicts()]
    return out


def _load_baseline_runtime(ds: Dict[str, Any]) -> Dict[str, Any]:
    seg_dir = Path(ds["seg_dir"])
    d = xgb.XGBClassifier()
    d.load_model(str(seg_dir / "direction_model.json"))
    s = xgb.XGBClassifier()
    s.load_model(str(seg_dir / "spike_model.json"))
    g = xgb.XGBRegressor()
    g.load_model(str(seg_dir / "gain_model.json"))
    st = xgb.XGBRegressor()
    st.load_model(str(seg_dir / "stop_model.json"))
    return {
        "feature_cols": list(ds["old_feature_cols"]),
        "thresholds": {
            "direction": float((ds.get("baseline_thresholds") or {}).get("direction", 0.5)),
            "spike": float((ds.get("baseline_thresholds") or {}).get("spike", 0.5)),
        },
        "models": {"direction": d, "spike": s, "gain": g, "stop": st},
    }


def _eval_runtime(df: pl.DataFrame, runtime: Dict[str, Any]) -> Dict[str, Any]:
    return tuner._evaluate_models(
        test_df=df,
        feature_cols=runtime["feature_cols"],
        direction_model=runtime["models"]["direction"],
        direction_thr=float(runtime["thresholds"]["direction"]),
        spike_model=runtime["models"]["spike"],
        spike_thr=float(runtime["thresholds"]["spike"]),
        gain_model=runtime["models"]["gain"],
        stop_model=runtime["models"]["stop"],
    )


def _top_symbol_breakdown(df: pl.DataFrame, runtime: Dict[str, Any], top_n: int = 12) -> List[Dict[str, Any]]:
    if "symbol" not in df.columns:
        return []
    sym = df.group_by("symbol").agg(pl.len().alias("rows")).sort("rows", descending=True).head(top_n)
    out: List[Dict[str, Any]] = []
    for r in sym.to_dicts():
        s = str(r["symbol"])
        sub = df.filter(pl.col("symbol") == s)
        met = _eval_runtime(sub, runtime)
        out.append({"symbol": s, "rows": int(r["rows"]), "metrics": _compact_metrics(met)})
    return out


def _by_option_type(df: pl.DataFrame, runtime: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "option_type" not in df.columns:
        return []
    out: List[Dict[str, Any]] = []
    for side in ("CE", "PE"):
        sub = df.with_columns(pl.col("option_type").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("option_type")).filter(
            pl.col("option_type") == side
        )
        if sub.is_empty():
            continue
        met = _eval_runtime(sub, runtime)
        out.append({"option_type": side, "rows": int(len(sub)), "metrics": _compact_metrics(met)})
    return out


def _by_moneyness(df: pl.DataFrame, runtime: Dict[str, Any], max_groups: int = 8) -> List[Dict[str, Any]]:
    if "moneyness_bucket" not in df.columns:
        return []
    g = (
        df.with_columns(pl.col("moneyness_bucket").cast(pl.Utf8).fill_null("unknown").alias("_mb"))
        .group_by("_mb")
        .agg(pl.len().alias("rows"))
        .sort("rows", descending=True)
        .head(max_groups)
    )
    out: List[Dict[str, Any]] = []
    for r in g.to_dicts():
        key = str(r["_mb"])
        sub = df.with_columns(pl.col("moneyness_bucket").cast(pl.Utf8).fill_null("unknown").alias("_mb")).filter(pl.col("_mb") == key).drop(
            ["_mb"]
        )
        if sub.is_empty():
            continue
        met = _eval_runtime(sub, runtime)
        out.append({"moneyness_bucket": key, "rows": int(r["rows"]), "metrics": _compact_metrics(met)})
    return out


def _by_return_bucket(df: pl.DataFrame, runtime: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "ret_fwd_pct" not in df.columns:
        return []
    arr = np.abs(df["ret_fwd_pct"].to_numpy().astype(np.float64))
    if arr.size == 0:
        return []
    q50 = float(np.quantile(arr, 0.50))
    q80 = float(np.quantile(arr, 0.80))
    out: List[Dict[str, Any]] = []
    specs = [
        ("low", pl.col("_abs_ret") < q50),
        ("mid", (pl.col("_abs_ret") >= q50) & (pl.col("_abs_ret") < q80)),
        ("high", pl.col("_abs_ret") >= q80),
    ]
    base = df.with_columns(pl.col("ret_fwd_pct").cast(pl.Float64).abs().alias("_abs_ret"))
    for name, cond in specs:
        sub = base.filter(cond).drop(["_abs_ret"])
        if sub.is_empty():
            continue
        met = _eval_runtime(sub, runtime)
        out.append({"bucket": name, "rows": int(len(sub)), "metrics": _compact_metrics(met)})
    return out


def _fresh_eval_for_segment(seg_key: str, holdout_days_list: Sequence[int], shadow_manifest: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"holdouts": [], "aggregate": {}}

    class_deltas: List[float] = []
    rmse_impr: List[float] = []
    shadow_class_deltas: List[float] = []
    shadow_rmse_impr: List[float] = []

    for h in holdout_days_list:
        ds = tuner._segment_dataset(seg_key=seg_key, holdout_days=int(h))
        runtime = _load_baseline_runtime(ds)
        base_raw = _eval_runtime(ds["test_df"], runtime)
        base_compact = _compact_metrics(base_raw)

        sh = tuner._eval_shadow_segment(
            seg_key=seg_key,
            test_df=ds["test_df"],
            fallback_feature_cols=list(ds["old_feature_cols"]),
            shadow_manifest=shadow_manifest,
        )
        shadow_raw = dict(sh.get("metrics") or {}) if bool(sh.get("available", False)) else dict(base_raw)
        shadow_compact = _compact_metrics(shadow_raw)

        delta_shadow_vs_base = _delta_summary(shadow_raw, base_raw)

        class_deltas.append(0.0)
        rmse_impr.append(0.0)
        shadow_class_deltas.append(float(delta_shadow_vs_base.get("class_score") or 0.0))
        shadow_rmse_impr.append(float(delta_shadow_vs_base.get("combined_rmse_improvement_pct") or 0.0))

        out["holdouts"].append(
            {
                "holdout_days": int(h),
                "holdout_dates": list(ds.get("holdout_dates") or []),
                "rows": dict(ds.get("rows") or {}),
                "baseline_metrics": base_compact,
                "shadow_metrics": shadow_compact,
                "delta_shadow_minus_baseline": delta_shadow_vs_base,
                "diagnostics": {
                    "top_symbols_baseline": _top_symbol_breakdown(ds["test_df"], runtime=runtime, top_n=12),
                    "option_type_baseline": _by_option_type(ds["test_df"], runtime=runtime),
                    "moneyness_baseline": _by_moneyness(ds["test_df"], runtime=runtime, max_groups=8),
                    "return_bucket_baseline": _by_return_bucket(ds["test_df"], runtime=runtime),
                },
            }
        )

    n = max(1, len(out["holdouts"]))
    out["aggregate"] = {
        "holdouts_count": int(n),
        "avg_delta_shadow_minus_baseline": {
            "class_score": _round(float(np.mean(shadow_class_deltas)) if shadow_class_deltas else 0.0),
            "combined_rmse_improvement_pct": _round(float(np.mean(shadow_rmse_impr)) if shadow_rmse_impr else 0.0),
        },
        "non_negative_windows": {
            "class_score": int(sum(1 for x in shadow_class_deltas if x >= 0.0)),
            "combined_rmse_improvement_pct": int(sum(1 for x in shadow_rmse_impr if x >= 0.0)),
        },
        "ratios": {
            "class_score": _round(float(sum(1 for x in shadow_class_deltas if x >= 0.0) / n), 4),
            "combined_rmse_improvement_pct": _round(float(sum(1 for x in shadow_rmse_impr if x >= 0.0) / n), 4),
        },
    }
    return out


def run_research(holdout_days_list: Sequence[int]) -> Dict[str, Any]:
    old_research = _collect_old_research()
    shadow_manifest = tuner._load_shadow_manifest()

    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "deep_eod_option_research",
        "holdout_days_list": [int(x) for x in holdout_days_list],
        "segments": {},
        "old_research": old_research,
    }

    for seg in SEGMENTS:
        cur_meta = _load_json(ROOT / "models" / "ultra_hybrid" / seg.lower() / "meta.json")
        symbols = list(cur_meta.get("symbols") or [])
        report["segments"][seg] = {
            "symbols": symbols,
            "data_profile": _data_profile_for_symbols(symbols),
            "fresh_eval": _fresh_eval_for_segment(seg_key=seg, holdout_days_list=holdout_days_list, shadow_manifest=shadow_manifest),
        }
    return report


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Deep EOD Option Research",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Holdout windows: {', '.join(str(x) for x in (report.get('holdout_days_list') or []))}",
        "",
    ]

    old = dict(report.get("old_research") or {})
    lines.extend(["## Old Research Recovery", ""])
    for seg in SEGMENTS:
        cur = ((old.get("current_meta") or {}).get(seg) or {})
        lines.extend(
            [
                f"### {seg}",
                f"- Current saved snapshot: test_bal_acc={cur.get('test_balanced_accuracy')}, gain_rmse={cur.get('gain_rmse')}, stop_rmse={cur.get('stop_rmse')}",
                f"- Backup timeline points: {len((old.get('backup_timeline') or {}).get(seg) or [])}",
                f"- Deploy delta points: {len((old.get('deploy_delta_timeline') or {}).get(seg) or [])}",
                "",
            ]
        )

    logs = dict(old.get("logs") or {})
    smoke = dict(logs.get("smoke_compare") or {})
    gain = dict(logs.get("gain_stop_compare") or {})
    lines.extend(["### Legacy Smoke/Gain-Stop", ""])
    for seg in SEGMENTS:
        s = smoke.get(seg) or {}
        g = gain.get(seg) or {}
        lines.extend(
            [
                f"- {seg}: smoke best={s.get('best_candidate')} | class_delta_vs_baseline={_round((s.get('delta_best_minus_baseline') or {}).get('overall_score'))}",
                f"  gain-stop best_combined={_round((g.get('best_combined') or {}).get('combined_rmse'))} | baseline_combined={_round((g.get('baseline') or {}).get('combined_rmse'))}",
            ]
        )
    lines.append("")

    lines.extend(["## Fresh Multi-Window Evaluation", ""])
    for seg in SEGMENTS:
        segd = (report.get("segments") or {}).get(seg) or {}
        prof = segd.get("data_profile") or {}
        agg = ((segd.get("fresh_eval") or {}).get("aggregate") or {})
        avg = agg.get("avg_delta_shadow_minus_baseline") or {}
        wn = agg.get("non_negative_windows") or {}
        lines.extend(
            [
                f"### {seg}",
                f"- Data rows: {prof.get('rows')} | Date range: {((prof.get('date_range') or {}).get('min'))} -> {((prof.get('date_range') or {}).get('max'))}",
                f"- CE/PE counts: {prof.get('ce_pe_counts')}",
                f"- Avg shadow-vs-baseline class delta: {avg.get('class_score')}",
                f"- Avg shadow-vs-baseline combined RMSE improvement: {avg.get('combined_rmse_improvement_pct')}%",
                f"- Non-negative windows (class / rmse): {wn.get('class_score')} / {wn.get('combined_rmse_improvement_pct')}",
                "",
                "| Holdout | Baseline Class | Baseline Signal | Shadow Class Δ | Shadow RMSE Improve % |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for h in (segd.get("fresh_eval") or {}).get("holdouts", []):
            bm = h.get("baseline_metrics") or {}
            dd = h.get("delta_shadow_minus_baseline") or {}
            lines.append(
                "| {h} | {bc} | {bs} | {dc} | {dr}% |".format(
                    h=int(h.get("holdout_days", 0)),
                    bc=_round(bm.get("class_score")),
                    bs=_round(bm.get("signal_rate")),
                    dc=_round(dd.get("class_score")),
                    dr=_round(dd.get("combined_rmse_improvement_pct")),
                )
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_eod_option_deep_research_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_eod_option_deep_research_{stamp}.md"
    out_latest = LOGS_DIR / "sandbox_eod_option_deep_research_latest.json"
    out_latest_md = LOGS_DIR / "sandbox_eod_option_deep_research_latest.md"

    txt_json = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(txt_json, encoding="utf-8")
    out_latest.write_text(txt_json, encoding="utf-8")

    md = _build_markdown(report)
    out_md.write_text(md, encoding="utf-8")
    out_latest_md.write_text(md, encoding="utf-8")
    return out_json, out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days-list", type=str, default="10,20,40")
    args = ap.parse_args()

    holdouts = _parse_holdout_list(args.holdout_days_list)
    report = run_research(holdout_days_list=holdouts)
    out_json, out_md = write_report(report)
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
