#!/usr/bin/env python3
"""
Replay-only suppressor analysis for the deployed ultra-hybrid intraday heads.

Purpose:
- take the top miss-driver features from the latest tree inspection artifact
- test simple negative filters on the current deployed test sets
- rank replay-only suppressors by honesty improvement

This is intentionally not a runtime change or a retrain.
"""

from __future__ import annotations

import json
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from evaluate_ultra_full_current import _load_segment_dataset, _predict_current


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
INSPECTION_LATEST = ARTIFACTS_DIR / "ultra_tree_inspection_latest.json"

DEFAULT_SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
KEEP_FRACTIONS = (0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55)


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round((float(num) * 100.0) / float(den), 2)


def _round(value: Any, digits: int = 4) -> float | None:
    try:
        val = float(value)
    except Exception:
        return None
    if not np.isfinite(val):
        return None
    return round(val, digits)


def _load_candidate_features() -> Dict[str, List[str]]:
    if not INSPECTION_LATEST.exists():
        raise RuntimeError(f"Missing inspection artifact: {INSPECTION_LATEST}")
    payload = json.loads(INSPECTION_LATEST.read_text(encoding="utf-8"))
    out: Dict[str, List[str]] = {}
    for seg in payload.get("segments_inspected") or []:
        seg_payload = ((payload.get("segments") or {}).get(seg) or {})
        miss_shap = ((((seg_payload.get("buyer_gate_false_positive_audit") or {}).get("selected_miss_shap") or {}).get("top_signed_positive")) or [])
        feats: List[str] = []
        for row in miss_shap:
            feat = str((row or {}).get("feature") or "").strip()
            if feat and feat not in feats:
                feats.append(feat)
        out[str(seg)] = feats[:6]
    return out


def _selected_dataframe(seg_key: str) -> Dict[str, Any]:
    ds = _load_segment_dataset(seg_key)
    seg_meta = ds["seg_meta"]
    thresholds = dict(seg_meta.get("segment_thresholds") or {})
    dir_thr = float(thresholds.get("direction", float((seg_meta.get("best") or {}).get("threshold", 0.5))))
    spike_thr = float(thresholds.get("spike", float((seg_meta.get("head_metrics") or {}).get("spike_threshold", 0.5))))
    preds = _predict_current(
        seg_dir=ds["seg_dir"],
        feature_cols=list(ds["feature_cols"]),
        threshold_dir=dir_thr,
        threshold_spike=spike_thr,
        test_df=ds["test_df"],
    )
    score = np.asarray(preds["direction_prob"], dtype=np.float64) * np.asarray(preds["spike_prob"], dtype=np.float64)
    gate_mask = (
        (np.asarray(preds["direction_prob"], dtype=np.float64) >= dir_thr)
        & (np.asarray(preds["spike_prob"], dtype=np.float64) >= spike_thr)
    )
    selected_cut = float(max(0.45, np.nanpercentile(score[gate_mask], 75) if np.any(gate_mask) else 0.45))
    selected_mask = gate_mask & (score >= selected_cut)

    keep_cols = list(ds["feature_cols"]) + [c for c in ("symbol", "strike", "ts", "date", "ret_fwd_pct", "y_direction", "y_spike", "y_gain") if c in ds["test_df"].columns]
    frame = ds["test_df"].select(keep_cols).to_pandas()
    frame["direction_prob"] = np.asarray(preds["direction_prob"], dtype=np.float64)
    frame["spike_prob"] = np.asarray(preds["spike_prob"], dtype=np.float64)
    frame["spike_score"] = score
    frame["selected"] = selected_mask.astype(bool)
    selected = frame.loc[frame["selected"]].copy()

    return {
        "seg_meta": seg_meta,
        "feature_cols": list(ds["feature_cols"]),
        "thresholds": {"direction": dir_thr, "spike": spike_thr, "selected_score_cut": selected_cut},
        "rows": {"test": int(len(ds["test_df"])), "selected": int(len(selected))},
        "selected_df": selected,
    }


def _summarize_subset(subset: pd.DataFrame, baseline_hits: int, baseline_rows: int) -> Dict[str, Any]:
    rows = int(len(subset))
    hits = int(pd.to_numeric(subset.get("y_spike"), errors="coerce").fillna(0).astype(int).sum()) if rows else 0
    misses = int(rows - hits)
    direction_hits = int(pd.to_numeric(subset.get("y_direction"), errors="coerce").fillna(0).astype(int).sum()) if rows else 0
    ret = pd.to_numeric(subset.get("ret_fwd_pct"), errors="coerce") if rows else pd.Series(dtype=float)
    return {
        "rows": rows,
        "rows_vs_baseline_pct": _pct(rows, baseline_rows),
        "hit_rows": hits,
        "miss_rows": misses,
        "spike_precision_pct": _pct(hits, rows),
        "miss_rate_pct": _pct(misses, rows),
        "hit_retention_pct": _pct(hits, baseline_hits),
        "direction_positive_pct": _pct(direction_hits, rows),
        "median_ret_fwd_pct": _round(ret.median()) if rows else None,
        "mean_ret_fwd_pct": _round(ret.mean()) if rows else None,
    }


def _orientation(feature: str, selected_df: pd.DataFrame) -> str:
    hit_rows = selected_df.loc[pd.to_numeric(selected_df["y_spike"], errors="coerce").fillna(0).astype(int) == 1]
    miss_rows = selected_df.loc[pd.to_numeric(selected_df["y_spike"], errors="coerce").fillna(0).astype(int) == 0]
    hit_med = pd.to_numeric(hit_rows.get(feature), errors="coerce").median()
    miss_med = pd.to_numeric(miss_rows.get(feature), errors="coerce").median()
    if pd.isna(hit_med) or pd.isna(miss_med):
        return "high_risk"
    return "high_risk" if float(miss_med) >= float(hit_med) else "low_risk"


def _apply_single_filter(selected_df: pd.DataFrame, feature: str, orient: str, keep_fraction: float) -> Dict[str, Any] | None:
    vals = pd.to_numeric(selected_df.get(feature), errors="coerce")
    valid = vals.notna()
    if int(valid.sum()) < 20:
        return None

    keep_fraction = float(keep_fraction)
    if orient == "high_risk":
        threshold = float(vals[valid].quantile(keep_fraction))
        keep_mask = valid & (vals <= threshold)
        rule = "<="
    else:
        threshold = float(vals[valid].quantile(1.0 - keep_fraction))
        keep_mask = valid & (vals >= threshold)
        rule = ">="

    subset = selected_df.loc[keep_mask].copy()
    return {
        "type": "single",
        "feature": feature,
        "orientation": orient,
        "keep_fraction": keep_fraction,
        "rule": rule,
        "threshold": _round(threshold, 6),
        "subset": subset,
    }


def _pick_best_single(selected_df: pd.DataFrame, feature: str, baseline: Dict[str, Any]) -> Dict[str, Any] | None:
    orient = _orientation(feature, selected_df)
    baseline_hits = int(baseline.get("hit_rows") or 0)
    baseline_rows = int(baseline.get("rows") or 0)
    ranked: List[Dict[str, Any]] = []
    for keep_fraction in KEEP_FRACTIONS:
        tested = _apply_single_filter(selected_df, feature, orient, keep_fraction)
        if not tested:
            continue
        summary = _summarize_subset(tested["subset"], baseline_hits, baseline_rows)
        if (summary.get("hit_retention_pct") or 0.0) < 55.0:
            continue
        if (summary.get("rows_vs_baseline_pct") or 0.0) < 35.0:
            continue
        tested["summary"] = summary
        ranked.append(tested)
    if not ranked:
        return None
    ranked.sort(
        key=lambda item: (
            float(((item.get("summary") or {}).get("spike_precision_pct") or -1.0)),
            float(((item.get("summary") or {}).get("hit_retention_pct") or -1.0)),
            float(((item.get("summary") or {}).get("rows_vs_baseline_pct") or -1.0)),
            float(((item.get("summary") or {}).get("mean_ret_fwd_pct") or -10**9)),
        ),
        reverse=True,
    )
    best = dict(ranked[0])
    best.pop("subset", None)
    return best


def _apply_combo(selected_df: pd.DataFrame, filters: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    keep_mask = pd.Series(True, index=selected_df.index)
    for item in filters:
        feature = str(item["feature"])
        vals = pd.to_numeric(selected_df.get(feature), errors="coerce")
        thr = float(item["threshold"])
        if str(item["rule"]) == "<=":
            keep_mask = keep_mask & vals.notna() & (vals <= thr)
        else:
            keep_mask = keep_mask & vals.notna() & (vals >= thr)
    return selected_df.loc[keep_mask].copy()


def _pick_best_combo(selected_df: pd.DataFrame, singles: Sequence[Dict[str, Any]], baseline: Dict[str, Any]) -> Dict[str, Any] | None:
    baseline_hits = int(baseline.get("hit_rows") or 0)
    baseline_rows = int(baseline.get("rows") or 0)
    ranked: List[Dict[str, Any]] = []
    shortlisted = list(singles)[:4]
    for pair in combinations(shortlisted, 2):
        subset = _apply_combo(selected_df, pair)
        summary = _summarize_subset(subset, baseline_hits, baseline_rows)
        if (summary.get("hit_retention_pct") or 0.0) < 45.0:
            continue
        if (summary.get("rows_vs_baseline_pct") or 0.0) < 20.0:
            continue
        ranked.append(
            {
                "type": "combo",
                "features": [str(pair[0]["feature"]), str(pair[1]["feature"])],
                "rules": [
                    f"{pair[0]['feature']} {pair[0]['rule']} {pair[0]['threshold']}",
                    f"{pair[1]['feature']} {pair[1]['rule']} {pair[1]['threshold']}",
                ],
                "summary": summary,
            }
        )
    if not ranked:
        return None
    ranked.sort(
        key=lambda item: (
            float(((item.get("summary") or {}).get("spike_precision_pct") or -1.0)),
            float(((item.get("summary") or {}).get("hit_retention_pct") or -1.0)),
            float(((item.get("summary") or {}).get("rows_vs_baseline_pct") or -1.0)),
            float(((item.get("summary") or {}).get("mean_ret_fwd_pct") or -10**9)),
        ),
        reverse=True,
    )
    return ranked[0]


def _segment_result(seg_key: str, candidates: Sequence[str]) -> Dict[str, Any]:
    built = _selected_dataframe(seg_key)
    selected_df = built["selected_df"]
    baseline = _summarize_subset(
        selected_df,
        int(pd.to_numeric(selected_df["y_spike"], errors="coerce").fillna(0).astype(int).sum()),
        int(len(selected_df)),
    )

    ranked_singles: List[Dict[str, Any]] = []
    for feature in candidates:
        if feature not in selected_df.columns:
            continue
        best = _pick_best_single(selected_df, feature, baseline)
        if best:
            ranked_singles.append(best)

    ranked_singles.sort(
        key=lambda item: (
            float(((item.get("summary") or {}).get("spike_precision_pct") or -1.0)),
            float(((item.get("summary") or {}).get("hit_retention_pct") or -1.0)),
            float(((item.get("summary") or {}).get("rows_vs_baseline_pct") or -1.0)),
            float(((item.get("summary") or {}).get("mean_ret_fwd_pct") or -10**9)),
        ),
        reverse=True,
    )
    best_combo = _pick_best_combo(selected_df, ranked_singles, baseline)

    findings: List[str] = []
    if ranked_singles:
        top = ranked_singles[0]
        top_summary = top.get("summary") or {}
        findings.append(
            f"Best single suppressor is `{top.get('feature')} {top.get('rule')} {top.get('threshold')}` "
            f"with spike precision `{top_summary.get('spike_precision_pct')}` vs baseline `{baseline.get('spike_precision_pct')}`."
        )
    if best_combo:
        combo_summary = best_combo.get("summary") or {}
        findings.append(
            f"Best paired suppressor lifts spike precision to `{combo_summary.get('spike_precision_pct')}` "
            f"with hit retention `{combo_summary.get('hit_retention_pct')}`."
        )
    if not findings:
        findings.append("No suppressor met the minimum retention/coverage constraints on the current selected set.")

    return {
        "generated_at": _now_iso(),
        "segment": seg_key,
        "candidate_features": list(candidates),
        "thresholds": built["thresholds"],
        "rows": built["rows"],
        "baseline": baseline,
        "best_single_filters": ranked_singles[:5],
        "best_combo_filter": best_combo,
        "key_findings": findings,
    }


def _render_segment_md(seg: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    lines.append(f"## {seg.get('segment')}")
    lines.append(f"- Test rows: `{((seg.get('rows') or {}).get('test'))}`")
    lines.append(f"- Selected rows: `{((seg.get('rows') or {}).get('selected'))}`")
    lines.append(f"- Candidate features: `{', '.join(seg.get('candidate_features') or [])}`")
    lines.append(
        f"- Baseline selected spike precision: `{((seg.get('baseline') or {}).get('spike_precision_pct'))}` "
        f"miss rate: `{((seg.get('baseline') or {}).get('miss_rate_pct'))}` "
        f"median ret_fwd_pct: `{((seg.get('baseline') or {}).get('median_ret_fwd_pct'))}`"
    )
    lines.append("")
    lines.append("### Best Singles")
    for item in seg.get("best_single_filters") or []:
        summary = item.get("summary") or {}
        lines.append(
            f"- `{item.get('feature')} {item.get('rule')} {item.get('threshold')}` "
            f"(keep `{item.get('keep_fraction')}`): "
            f"`precision={summary.get('spike_precision_pct')}` "
            f"`miss={summary.get('miss_rate_pct')}` "
            f"`hit_retention={summary.get('hit_retention_pct')}` "
            f"`rows_vs_baseline={summary.get('rows_vs_baseline_pct')}` "
            f"`median_ret={summary.get('median_ret_fwd_pct')}`"
        )
    if not (seg.get("best_single_filters") or []):
        lines.append("- None passed replay retention/coverage constraints.")
    lines.append("")
    lines.append("### Best Combo")
    combo = seg.get("best_combo_filter") or {}
    if combo:
        summary = combo.get("summary") or {}
        lines.append(
            f"- `{'; '.join(combo.get('rules') or [])}` "
            f"`precision={summary.get('spike_precision_pct')}` "
            f"`miss={summary.get('miss_rate_pct')}` "
            f"`hit_retention={summary.get('hit_retention_pct')}` "
            f"`rows_vs_baseline={summary.get('rows_vs_baseline_pct')}` "
            f"`median_ret={summary.get('median_ret_fwd_pct')}`"
        )
    else:
        lines.append("- No paired suppressor beat the minimum replay constraints.")
    lines.append("")
    lines.append("### Findings")
    for item in seg.get("key_findings") or []:
        lines.append(f"- {item}")
    lines.append("")
    return lines


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    candidates_map = _load_candidate_features()

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "scope": "ultra_negative_filter_replay",
        "source_artifact": str(INSPECTION_LATEST),
        "segments_inspected": list(DEFAULT_SEGMENTS),
        "segments": {},
        "hard_lock": "Replay-only honesty suppressor study on pair-target ultra heads; not direct buyer-contract backtest.",
    }
    for seg in DEFAULT_SEGMENTS:
        report["segments"][seg] = _segment_result(seg, candidates_map.get(seg, []))

    ts = _now_ts()
    json_path = LOGS_DIR / f"ultra_negative_filter_replay_{ts}.json"
    md_path = LOGS_DIR / f"ultra_negative_filter_replay_{ts}.md"
    latest_json = ARTIFACTS_DIR / "ultra_negative_filter_replay_latest.json"
    json_text = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
    json_path.write_text(json_text, encoding="utf-8")
    latest_json.write_text(json_text, encoding="utf-8")

    md_lines: List[str] = []
    md_lines.append("# Ultra Negative Filter Replay")
    md_lines.append("")
    md_lines.append(f"- Generated: `{report.get('generated_at')}`")
    md_lines.append(f"- Source artifact: `{report.get('source_artifact')}`")
    md_lines.append(f"- Hard lock: {report.get('hard_lock')}")
    md_lines.append("")
    for seg in report.get("segments_inspected") or []:
        md_lines.extend(_render_segment_md((report.get("segments") or {}).get(seg) or {}))
    md_path.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")
    print(str(json_path))


if __name__ == "__main__":
    main()
