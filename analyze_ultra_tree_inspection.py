#!/usr/bin/env python3
"""
Inspect deployed ultra-hybrid XGBoost intraday heads using the exact current
manifest/schema, then summarize buyer-relevant limits and false positives.

This is intentionally an inspection/audit tool, not a retrainer.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from evaluate_ultra_full_current import _load_segment_dataset


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"

DEFAULT_SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def to_jsonable(obj: Any, seen: set[int] | None = None) -> Any:
    if seen is None:
        seen = set()

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [to_jsonable(item, seen) for item in obj.tolist()]
    if isinstance(obj, pl.Series):
        return [to_jsonable(item, seen) for item in obj.to_list()]

    obj_id = id(obj)
    if obj_id in seen:
        return "<circular_ref>"

    if isinstance(obj, dict):
        seen.add(obj_id)
        out = {str(k): to_jsonable(v, seen) for k, v in obj.items()}
        seen.remove(obj_id)
        return out
    if isinstance(obj, (list, tuple, set)):
        seen.add(obj_id)
        out = [to_jsonable(item, seen) for item in obj]
        seen.remove(obj_id)
        return out

    return str(obj)


def _resolve_feature_name(raw_name: Any, feature_cols: List[str]) -> str:
    name = str(raw_name)
    if name.startswith("f") and name[1:].isdigit():
        idx = int(name[1:])
        if 0 <= idx < len(feature_cols):
            return str(feature_cols[idx])
    return name


def _normalized_importance(booster: xgb.Booster, feature_cols: List[str], importance_type: str = "gain") -> List[Dict[str, Any]]:
    raw = booster.get_score(importance_type=importance_type) or {}
    mapped: Dict[str, float] = {}
    for raw_key, raw_val in raw.items():
        feat = _resolve_feature_name(raw_key, feature_cols)
        mapped[feat] = mapped.get(feat, 0.0) + float(raw_val or 0.0)
    total = float(sum(float(v or 0.0) for v in mapped.values()) or 0.0)
    rows: List[Dict[str, Any]] = []
    for feat in feature_cols:
        val = float(mapped.get(feat, 0.0) or 0.0)
        rows.append(
            {
                "feature": feat,
                "value": val,
                "share_pct": (val / total * 100.0) if total > 0.0 else 0.0,
            }
        )
    rows.sort(key=lambda item: (float(item["value"]), item["feature"]), reverse=True)
    return rows


def _root_split_summary(booster: xgb.Booster, feature_cols: List[str]) -> List[Dict[str, Any]]:
    try:
        df = booster.trees_to_dataframe()
    except Exception:
        return []
    if df is None or df.empty:
        return []
    roots = df[(df["Node"] == 0) & (df["Feature"] != "Leaf")].copy()
    if roots.empty:
        return []
    roots["Feature"] = roots["Feature"].map(lambda value: _resolve_feature_name(value, feature_cols))
    roots["Gain"] = pd.to_numeric(roots["Gain"], errors="coerce").fillna(0.0)
    roots["Cover"] = pd.to_numeric(roots["Cover"], errors="coerce").fillna(0.0)
    grouped = (
        roots.groupby("Feature", as_index=False)
        .agg(root_count=("Tree", "count"), gain_mean=("Gain", "mean"), cover_mean=("Cover", "mean"))
        .sort_values(["root_count", "gain_mean", "Feature"], ascending=[False, False, True])
    )
    out: List[Dict[str, Any]] = []
    for _, row in grouped.iterrows():
        out.append(
            {
                "feature": str(row["Feature"]),
                "root_count": int(row["root_count"]),
                "gain_mean": float(row["gain_mean"]),
                "cover_mean": float(row["cover_mean"]),
            }
        )
    return out


def _dump_preview(booster: xgb.Booster, tree_limit: int = 2, line_limit: int = 8) -> List[str]:
    try:
        dumps = booster.get_dump(with_stats=True)
    except Exception:
        return []
    out: List[str] = []
    for i, blob in enumerate(dumps[: max(0, int(tree_limit))]):
        lines = [str(line).rstrip() for line in str(blob).splitlines()[: max(0, int(line_limit))]]
        out.append(f"Tree {i}")
        out.extend(lines)
    return out


def _shap_summary(
    booster: xgb.Booster,
    X: np.ndarray,
    feature_cols: List[str],
    mask: np.ndarray | None = None,
) -> Dict[str, Any]:
    if X.size == 0:
        return {"rows": 0, "top_abs": [], "top_signed_positive": [], "top_signed_negative": []}
    if mask is None:
        use_X = X
    else:
        use_X = X[np.asarray(mask, dtype=bool)]
    if use_X.size == 0:
        return {"rows": 0, "top_abs": [], "top_signed_positive": [], "top_signed_negative": []}
    dmat = xgb.DMatrix(use_X, feature_names=feature_cols)
    contribs = booster.predict(dmat, pred_contribs=True)
    if contribs.ndim != 2 or contribs.shape[1] < len(feature_cols):
        return {"rows": int(use_X.shape[0]), "top_abs": [], "top_signed_positive": [], "top_signed_negative": []}
    contribs = contribs[:, : len(feature_cols)]
    mean_abs = np.mean(np.abs(contribs), axis=0)
    mean_signed = np.mean(contribs, axis=0)
    abs_rows = [
        {"feature": feature_cols[i], "value": float(mean_abs[i])}
        for i in range(len(feature_cols))
        if float(mean_abs[i]) > 0.0
    ]
    signed_pos = [
        {"feature": feature_cols[i], "value": float(mean_signed[i])}
        for i in range(len(feature_cols))
        if float(mean_signed[i]) > 0.0
    ]
    signed_neg = [
        {"feature": feature_cols[i], "value": float(mean_signed[i])}
        for i in range(len(feature_cols))
        if float(mean_signed[i]) < 0.0
    ]
    abs_rows.sort(key=lambda item: (float(item["value"]), item["feature"]), reverse=True)
    signed_pos.sort(key=lambda item: (float(item["value"]), item["feature"]), reverse=True)
    signed_neg.sort(key=lambda item: (float(item["value"]), item["feature"]))
    return {
        "rows": int(use_X.shape[0]),
        "top_abs": abs_rows[:10],
        "top_signed_positive": signed_pos[:10],
        "top_signed_negative": signed_neg[:10],
    }


def _high_conf_cut(base_thr: float, floor: float = 0.70, uplift: float = 0.12) -> float:
    return float(max(float(floor), float(base_thr) + float(uplift)))


def _sample_rows(df: pl.DataFrame, indices: np.ndarray, cols: Iterable[str], limit: int = 8) -> List[Dict[str, Any]]:
    if df.is_empty() or len(indices) == 0:
        return []
    use_cols = [c for c in cols if c in df.columns]
    if not use_cols:
        return []
    picked = df[indices[: max(0, int(limit))]].select(use_cols).to_dicts()
    out: List[Dict[str, Any]] = []
    for row in picked:
        clean: Dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, datetime):
                clean[k] = v.isoformat()
            else:
                clean[k] = json_safe(v)
        out.append(clean)
    return out


def _false_positive_audit(
    df: pl.DataFrame,
    feature_cols: List[str],
    booster: xgb.Booster,
    probs: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    label_col: str,
    *,
    floor: float = 0.70,
    uplift: float = 0.12,
) -> Dict[str, Any]:
    high_cut = _high_conf_cut(threshold, floor=floor, uplift=uplift)
    pred_mask = probs >= high_cut
    fp_mask = pred_mask & (y_true == 0)
    tp_mask = pred_mask & (y_true == 1)
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    fp_idx = np.where(fp_mask)[0]
    tp_idx = np.where(tp_mask)[0]
    sample_cols = [
        c
        for c in ("symbol", "strike", "expiry_date", "ts", "date", "ce_close", "pe_close", "ret_fwd_pct", label_col)
        if c in df.columns
    ]
    fp_shap = _shap_summary(booster, X, feature_cols, fp_mask)
    tp_shap = _shap_summary(booster, X, feature_cols, tp_mask)
    return {
        "high_conf_cut": float(high_cut),
        "high_conf_pred_rows": int(np.sum(pred_mask)),
        "false_positive_rows": int(fp_idx.size),
        "true_positive_rows": int(tp_idx.size),
        "false_positive_rate_within_high_conf_pct": float((fp_idx.size / max(1, int(np.sum(pred_mask)))) * 100.0),
        "sample_false_positive_rows": _sample_rows(df, fp_idx, sample_cols, limit=8),
        "sample_true_positive_rows": _sample_rows(df, tp_idx, sample_cols, limit=8),
        "false_positive_shap": fp_shap,
        "true_positive_shap": tp_shap,
    }


def _buyer_gate_false_positive_audit(
    df: pl.DataFrame,
    direction_booster: xgb.Booster,
    spike_booster: xgb.Booster,
    X: np.ndarray,
    feature_cols: List[str],
    direction_prob: np.ndarray,
    spike_prob: np.ndarray,
    dir_thr: float,
    spike_thr: float,
) -> Dict[str, Any]:
    gate_mask = (direction_prob >= dir_thr) & (spike_prob >= spike_thr)
    score = direction_prob * spike_prob
    high_gate_cut = float(max(0.45, np.nanpercentile(score[gate_mask], 75) if np.any(gate_mask) else 0.45))
    selected_mask = gate_mask & (score >= high_gate_cut)
    miss_mask = selected_mask & (df["y_spike"].to_numpy().astype(np.int32) == 0)
    hit_mask = selected_mask & (df["y_spike"].to_numpy().astype(np.int32) == 1)
    combined_shap = _shap_summary(direction_booster, X, feature_cols, selected_mask)
    miss_shap = _shap_summary(direction_booster, X, feature_cols, miss_mask)
    hit_shap = _shap_summary(direction_booster, X, feature_cols, hit_mask)
    sample_cols = [
        c
        for c in ("symbol", "strike", "expiry_date", "ts", "date", "ret_fwd_pct", "y_direction", "y_spike", "y_gain")
        if c in df.columns
    ]
    miss_idx = np.where(miss_mask)[0]
    hit_idx = np.where(hit_mask)[0]
    return {
        "selected_rows": int(np.sum(selected_mask)),
        "selected_miss_rows": int(miss_idx.size),
        "selected_hit_rows": int(hit_idx.size),
        "selected_score_cut": high_gate_cut,
        "selected_miss_rate_pct": float((miss_idx.size / max(1, int(np.sum(selected_mask)))) * 100.0),
        "sample_selected_miss_rows": _sample_rows(df, miss_idx, sample_cols, limit=8),
        "sample_selected_hit_rows": _sample_rows(df, hit_idx, sample_cols, limit=8),
        "selected_shap": combined_shap,
        "selected_miss_shap": miss_shap,
        "selected_hit_shap": hit_shap,
    }


def _inspect_head(
    seg_dir: Path,
    feature_cols: List[str],
    df: pl.DataFrame,
    X: np.ndarray,
    model_name: str,
    y_col: str | None,
    threshold: float | None,
    *,
    audit_floor: float = 0.70,
    audit_uplift: float = 0.12,
) -> Dict[str, Any]:
    model_path = seg_dir / f"{model_name}_model.json"
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    dmat = xgb.DMatrix(X, feature_names=feature_cols)
    pred = booster.predict(dmat)
    out: Dict[str, Any] = {
        "model_path": str(model_path),
        "feature_importance_gain_top": _normalized_importance(booster, feature_cols, importance_type="gain")[:15],
        "feature_importance_weight_top": _normalized_importance(booster, feature_cols, importance_type="weight")[:15],
        "root_splits_top": _root_split_summary(booster, feature_cols)[:12],
        "tree_dump_preview": _dump_preview(booster, tree_limit=2, line_limit=8),
        "global_shap": _shap_summary(booster, X, feature_cols),
    }
    if y_col and y_col in df.columns and threshold is not None:
        y_true = df[y_col].to_numpy()
        out["false_positive_audit"] = _false_positive_audit(
            df,
            feature_cols,
            booster,
            pred,
            y_true,
            float(threshold),
            y_col,
            floor=audit_floor,
            uplift=audit_uplift,
        )
    out["pred"] = pred
    out["booster"] = booster
    return out


def inspect_segment(seg_key: str) -> Dict[str, Any]:
    ds = _load_segment_dataset(seg_key)
    seg_dir = ds["seg_dir"]
    feature_cols = list(ds["feature_cols"])
    df = ds["test_df"]
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    seg_meta = ds["seg_meta"]
    thresholds = dict(seg_meta.get("segment_thresholds") or {})
    dir_thr = float(thresholds.get("direction", float((seg_meta.get("best") or {}).get("threshold", 0.5))))
    spike_thr = float(thresholds.get("spike", float((seg_meta.get("head_metrics") or {}).get("spike_threshold", 0.5))))

    direction = _inspect_head(seg_dir, feature_cols, df, X, "direction", "y_direction", dir_thr)
    spike = _inspect_head(seg_dir, feature_cols, df, X, "spike", "y_spike", spike_thr, audit_floor=0.75, audit_uplift=0.15)
    gain = _inspect_head(seg_dir, feature_cols, df, X, "gain", None, None)
    stop = _inspect_head(seg_dir, feature_cols, df, X, "stop", None, None)

    buyer_gate_audit = _buyer_gate_false_positive_audit(
        df=df,
        direction_booster=direction["booster"],
        spike_booster=spike["booster"],
        X=X,
        feature_cols=feature_cols,
        direction_prob=np.asarray(direction["pred"], dtype=np.float64),
        spike_prob=np.asarray(spike["pred"], dtype=np.float64),
        dir_thr=dir_thr,
        spike_thr=spike_thr,
    )
    direction.pop("pred", None)
    direction.pop("booster", None)
    spike.pop("pred", None)
    spike.pop("booster", None)
    gain.pop("pred", None)
    gain.pop("booster", None)
    stop.pop("pred", None)
    stop.pop("booster", None)

    target_truth = {
        "pair_target_definition": "ret_fwd_pct = forward return of (CE close + PE close) / (CE close + PE close)",
        "buyer_side_warning": "Current ultra-hybrid intraday target is pair/straddle expansion, not direct selected-side CE/PE buyer capture.",
        "direction_label": "y_direction = ret_fwd_pct > 0",
        "spike_label": "y_spike = ret_fwd_pct >= spike_min_return_pct",
        "gain_label": "y_gain = clipped ret_fwd_pct",
        "stop_label": "y_stop = clipped negative ret_fwd_pct",
    }

    return {
        "segment": seg_key,
        "source": str(ds["src_type"]),
        "rows": {
            "raw": int(len(ds["df_raw"])),
            "features": int(len(ds["df_feat"])),
            "pair": int(len(ds["df_pair"])),
            "train": int(len(ds["train_df"])),
            "val": int(len(ds["val_df"])),
            "test": int(len(ds["test_df"])),
        },
        "feature_count": int(len(feature_cols)),
        "thresholds": {"direction": dir_thr, "spike": spike_thr},
        "target_truth": target_truth,
        "direction_head": direction,
        "spike_head": spike,
        "gain_head": {
            "feature_importance_gain_top": gain["feature_importance_gain_top"],
            "root_splits_top": gain["root_splits_top"],
            "global_shap": gain["global_shap"],
        },
        "stop_head": {
            "feature_importance_gain_top": stop["feature_importance_gain_top"],
            "root_splits_top": stop["root_splits_top"],
            "global_shap": stop["global_shap"],
        },
        "buyer_gate_false_positive_audit": buyer_gate_audit,
    }


def _fmt_feature_rows(rows: List[Dict[str, Any]], limit: int = 6, *, share_key: str = "share_pct") -> str:
    if not rows:
        return "-"
    out = []
    for row in rows[: max(0, int(limit))]:
        if share_key in row:
            out.append(f"{row['feature']} ({float(row[share_key]):.1f}%)")
        elif "root_count" in row:
            out.append(f"{row['feature']} (roots {int(row['root_count'])}, gain {float(row['gain_mean']):.2f})")
        else:
            out.append(f"{row['feature']} ({float(row['value']):.4f})")
    return ", ".join(out)


def _fmt_samples(rows: List[Dict[str, Any]], limit: int = 4) -> List[str]:
    out: List[str] = []
    for row in rows[: max(0, int(limit))]:
        bits = []
        for key in ("symbol", "strike", "ts", "date", "ret_fwd_pct", "y_gain", "y_direction", "y_spike"):
            if key in row:
                bits.append(f"{key}={row[key]}")
        out.append(", ".join(bits))
    return out


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Ultra Tree Inspection",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Segments: {', '.join(report['segments_inspected'])}",
        "",
        "## Hard Lock",
        "- Current intraday ultra-hybrid target is pair/straddle expansion, not direct selected-side CE/PE buyer capture.",
        "- So tree inspection can improve desk/meta filters, but interpreting it as a pure CE/PE side engine would be dishonest.",
        "",
    ]
    for seg_key in report["segments_inspected"]:
        seg = report["segments"][seg_key]
        dir_head = seg["direction_head"]
        spk_head = seg["spike_head"]
        gate = seg["buyer_gate_false_positive_audit"]
        lines.extend(
            [
                f"## {seg_key}",
                f"- Rows test: {seg['rows']['test']}",
                f"- Feature count: {seg['feature_count']}",
                f"- Direction threshold: {seg['thresholds']['direction']:.3f}",
                f"- Spike threshold: {seg['thresholds']['spike']:.3f}",
                f"- Target truth: {seg['target_truth']['buyer_side_warning']}",
                f"- Direction top gain features: {_fmt_feature_rows(dir_head['feature_importance_gain_top'])}",
                f"- Direction root-split features: {_fmt_feature_rows(dir_head['root_splits_top'], share_key='root_count')}",
                f"- Direction global SHAP-like features: {_fmt_feature_rows(dir_head['global_shap']['top_abs'], share_key='value')}",
                f"- Direction high-conf false positives: {dir_head['false_positive_audit']['false_positive_rows']} / {dir_head['false_positive_audit']['high_conf_pred_rows']} at cut {dir_head['false_positive_audit']['high_conf_cut']:.2f}",
                f"- Direction FP pushes: {_fmt_feature_rows(dir_head['false_positive_audit']['false_positive_shap']['top_signed_positive'], share_key='value')}",
                f"- Spike top gain features: {_fmt_feature_rows(spk_head['feature_importance_gain_top'])}",
                f"- Spike root-split features: {_fmt_feature_rows(spk_head['root_splits_top'], share_key='root_count')}",
                f"- Spike global SHAP-like features: {_fmt_feature_rows(spk_head['global_shap']['top_abs'], share_key='value')}",
                f"- Spike high-conf false positives: {spk_head['false_positive_audit']['false_positive_rows']} / {spk_head['false_positive_audit']['high_conf_pred_rows']} at cut {spk_head['false_positive_audit']['high_conf_cut']:.2f}",
                f"- Spike FP pushes: {_fmt_feature_rows(spk_head['false_positive_audit']['false_positive_shap']['top_signed_positive'], share_key='value')}",
                f"- Buyer-gate misses: {gate['selected_miss_rows']} / {gate['selected_rows']} selected rows at score cut {gate['selected_score_cut']:.3f}",
                f"- Buyer-gate miss pushes: {_fmt_feature_rows(gate['selected_miss_shap']['top_signed_positive'], share_key='value')}",
                "",
            ]
        )
        dir_samples = _fmt_samples(dir_head["false_positive_audit"]["sample_false_positive_rows"])
        spike_samples = _fmt_samples(spk_head["false_positive_audit"]["sample_false_positive_rows"])
        gate_samples = _fmt_samples(gate["sample_selected_miss_rows"])
        if dir_samples:
            lines.append("- Direction FP samples:")
            for item in dir_samples:
                lines.append(f"  - {item}")
        if spike_samples:
            lines.append("- Spike FP samples:")
            for item in spike_samples:
                lines.append(f"  - {item}")
        if gate_samples:
            lines.append("- Buyer-gate miss samples:")
            for item in gate_samples:
                lines.append(f"  - {item}")
        lines.append("")

    lines.extend(
        [
            "## Recommendation",
            "- Do not jump to base-model retrain from tree inspection alone.",
            "- Use inspection output to build negative filters and regime-aware meta layers first.",
            "- Highest-ROI next use is false-positive suppression, not raw probability inflation.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect deployed ultra-hybrid XGBoost trees and false positives.")
    parser.add_argument("--segments", default=",".join(DEFAULT_SEGMENTS), help="Comma-separated segment keys to inspect.")
    args = parser.parse_args()

    segs = [str(s).strip().upper() for s in str(args.segments or "").split(",") if str(s).strip()]
    if not segs:
        raise SystemExit("No segments requested")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "segments_inspected": segs,
        "segments": {},
    }
    for seg in segs:
        report["segments"][seg] = inspect_segment(seg)

    run_ts = now_ts()
    out_json = LOGS_DIR / f"ultra_tree_inspection_{run_ts}.json"
    out_md = LOGS_DIR / f"ultra_tree_inspection_{run_ts}.md"
    latest_json = ARTIFACTS_DIR / "ultra_tree_inspection_latest.json"

    clean_report = to_jsonable(report)
    out_json.write_text(json.dumps(clean_report, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(clean_report, indent=2), encoding="utf-8")
    out_md.write_text(_build_markdown(report), encoding="utf-8")

    print(str(out_json))


if __name__ == "__main__":
    main()
