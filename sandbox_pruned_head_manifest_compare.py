#!/usr/bin/env python3
"""
Compare a strict pruned-head challenger against current key manifest variants.

Design:
- INTRADAY_INDEX_15M: same as research_special / pass_profile_v2
  (micro_alpha direction + base spike/gain/stop)
- INTRADAY_STOCKS_15M: base direction/spike/stop + signal_capture gain
- EOD segments: base-locked
- INTRADAY_INDEX_15M_SENSEX: carry over from research_special/current shadow
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import sandbox_research_special_manifest_compare as specialcmp


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
PRUNED_DIR = ROOT / "models" / "ultra_hybrid_research_pruned_heads"
PRUNED_MANIFEST_PATH = PRUNED_DIR / "ultra_hybrid_manifest.json"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 6) -> Any:
    return specialcmp._round(v, d)


def _build_pruned_manifest() -> Dict[str, Any]:
    base_manifest = specialcmp._load_json(specialcmp.BASE_MANIFEST_PATH)
    shadow_manifest = specialcmp._load_json(specialcmp.SHADOW_MANIFEST_PATH)
    research_special_manifest = specialcmp._load_json(specialcmp.SPECIAL_MANIFEST_PATH)

    out = copy.deepcopy(research_special_manifest)
    out_segments = out.get("segments", {}) or {}

    # Index remains the proven research-special mix.
    idx_seg = copy.deepcopy(out_segments.get("INTRADAY_INDEX_15M") or {})
    if not idx_seg:
        raise RuntimeError("Missing INTRADAY_INDEX_15M in research special manifest")
    idx_seg["training_context"] = {
        "schema_version": "v1",
        "run_id": f"research_pruned_heads_{_now_ts()}",
        "run_type": "research_pruned_head_manifest",
        "segment": "INTRADAY_INDEX_15M",
        "source": "INTRADAY",
        "design": "strict_head_noise_prune",
        "notes": [
            "kept research_special index route because fresh noise pruning still validates only micro_alpha direction",
            "spike tied base with zero uplift, and gain/stop alternatives degraded RMSE",
        ],
        "parents": {
            "research_special_manifest": str(specialcmp.SPECIAL_MANIFEST_PATH.relative_to(ROOT)),
        },
        "created_at": _now_iso(),
    }
    out_segments["INTRADAY_INDEX_15M"] = idx_seg

    base_stocks = copy.deepcopy(((base_manifest.get("segments") or {}).get("INTRADAY_STOCKS_15M")) or {})
    shadow_stocks = copy.deepcopy(((shadow_manifest.get("segments") or {}).get("INTRADAY_STOCKS_15M")) or {})
    if not base_stocks or not shadow_stocks:
        raise RuntimeError("Missing stock segments in base/shadow manifests")

    sig_dir = ROOT / "models" / "ultra_hybrid_shadow" / "intraday_stocks_15m_signal_capture"
    if not sig_dir.exists():
        raise RuntimeError(f"Missing signal_capture dir: {sig_dir}")

    pruned_stocks = copy.deepcopy(base_stocks)
    pruned_stocks["heads"] = dict(pruned_stocks.get("heads") or {})
    pruned_stocks["heads"]["gain"] = str((sig_dir / "gain_model.json").relative_to(ROOT))

    hf = dict(pruned_stocks.get("head_feature_columns") or {})
    # Keep existing base cols for direction/spike/stop, use signal_capture-specific gain cols.
    hf["gain"] = str((sig_dir / "feature_columns_gain.pkl").relative_to(ROOT))
    pruned_stocks["head_feature_columns"] = hf
    pruned_stocks["training_context"] = {
        "schema_version": "v1",
        "run_id": f"research_pruned_heads_{_now_ts()}",
        "run_type": "research_pruned_head_manifest",
        "segment": "INTRADAY_STOCKS_15M",
        "source": "INTRADAY",
        "design": "strict_head_noise_prune",
        "notes": [
            "kept base direction, spike, stop after fresh noise pruning",
            "replaced only gain head with intraday_stocks_15m_signal_capture because it passed 3/3 holdouts with small stable RMSE win",
            "did not promote stock direction/spike because they degraded class/capture",
        ],
        "parents": {
            "base_manifest": str(specialcmp.BASE_MANIFEST_PATH.relative_to(ROOT)),
            "shadow_manifest": str(specialcmp.SHADOW_MANIFEST_PATH.relative_to(ROOT)),
            "research_special_manifest": str(specialcmp.SPECIAL_MANIFEST_PATH.relative_to(ROOT)),
        },
        "created_at": _now_iso(),
    }
    out_segments["INTRADAY_STOCKS_15M"] = pruned_stocks

    # Keep optional sensex from research_special/current shadow carryover.
    sensex_seg = copy.deepcopy((out_segments.get("INTRADAY_INDEX_15M_SENSEX")) or {})
    if not sensex_seg:
        sensex_seg = copy.deepcopy(((shadow_manifest.get("segments") or {}).get("INTRADAY_INDEX_15M_SENSEX")) or {})
    if sensex_seg:
        out_segments["INTRADAY_INDEX_15M_SENSEX"] = sensex_seg

    out["segments"] = out_segments
    out["research_pruned_generated_at"] = _now_iso()
    out["research_pruned_source"] = {
        "reports": [
            "logs/head_level_noise_pruning_research_20260314_225918.json",
            "logs/research_special_manifest_compare_20260314_182941.json",
        ],
        "thesis": {
            "index": "keep research_special/pass_profile_v2 index route because fresh pruning re-confirmed micro_alpha direction only",
            "stocks": "use only signal_capture gain head; keep base direction/spike/stop",
            "eod": "stay base-locked",
        },
    }
    out["shadow_mode"] = False
    out["shadow_source"] = "research_pruned_head_manifest"
    out["latest_training_run_id"] = f"research_pruned_heads_{_now_ts()}"
    out["latest_training_run_type"] = "research_pruned_head_manifest"
    return out


def _write_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Pruned Head Manifest Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Pruned manifest: `{report.get('pruned_manifest_path')}`")
    lines.append(f"- Sanity load ok: `{bool((report.get('manifest_sanity') or {}).get('load_ok'))}`")
    lines.append("")
    lines.append("## Manifest Design")
    for key, row in (report.get("manifest_design") or {}).items():
        lines.append(f"- {key}: `{row.get('summary', '')}`")
    lines.append("")
    lines.append("## Intraday Holdout Compare")
    for seg_key, rows in (report.get("intraday_compare") or {}).items():
        lines.append(f"### {seg_key}")
        for row in rows:
            lines.append(
                f"- holdout `{row.get('holdout_days_requested')}` (effective `{row.get('holdout_days_effective')}`): "
                f"class winner `{row.get('winner_class_score')}`, rmse winner `{row.get('winner_combined_rmse')}`"
            )
            lines.append(
                f"  pruned vs base: class `{row.get('pruned_vs_base', {}).get('class_score')}`, "
                f"rmse `{row.get('pruned_vs_base', {}).get('combined_rmse')}`, "
                f"signal `{row.get('pruned_vs_base', {}).get('signal_rate')}`"
            )
            lines.append(
                f"  pruned vs shadow_current: class `{row.get('pruned_vs_shadow_current', {}).get('class_score')}`, "
                f"rmse `{row.get('pruned_vs_shadow_current', {}).get('combined_rmse')}`, "
                f"signal `{row.get('pruned_vs_shadow_current', {}).get('signal_rate')}`"
            )
            lines.append(
                f"  pruned vs pass_profile_v2: class `{row.get('pruned_vs_pass_profile_v2', {}).get('class_score')}`, "
                f"rmse `{row.get('pruned_vs_pass_profile_v2', {}).get('combined_rmse')}`"
            )
            lines.append(
                f"  pruned vs research_special: class `{row.get('pruned_vs_research_special', {}).get('class_score')}`, "
                f"rmse `{row.get('pruned_vs_research_special', {}).get('combined_rmse')}`, "
                f"signal `{row.get('pruned_vs_research_special', {}).get('signal_rate')}`"
            )
        lines.append("")
    lines.append("## EOD Equality")
    for seg_key, row in (report.get("eod_compare") or {}).items():
        lines.append(
            f"- {seg_key}: all_equal=`{row.get('all_equal')}`, "
            f"current class=`{row.get('current_full_metrics', {}).get('class_score')}`, "
            f"current combined_rmse=`{row.get('current_full_metrics', {}).get('combined_rmse')}`"
        )
    lines.append("")
    lines.append("## Lock")
    for key in ("index", "stocks", "overall"):
        val = (report.get("lock") or {}).get(key)
        if val:
            lines.append(f"- {key}: `{val}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    PRUNED_DIR.mkdir(parents=True, exist_ok=True)

    base_manifest = specialcmp._load_json(specialcmp.BASE_MANIFEST_PATH)
    shadow_manifest = specialcmp._load_json(specialcmp.SHADOW_MANIFEST_PATH)
    pass_profile_manifest = specialcmp._load_json(specialcmp.PASS_PROFILE_V2_PATH)
    research_special_manifest = specialcmp._load_json(specialcmp.SPECIAL_MANIFEST_PATH)

    pruned_manifest = _build_pruned_manifest()
    PRUNED_MANIFEST_PATH.write_text(json.dumps(pruned_manifest, indent=2), encoding="utf-8")

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "pruned_manifest_path": str(PRUNED_MANIFEST_PATH),
        "manifest_design": {
            "INTRADAY_INDEX_15M": {"summary": "same as research_special/pass_profile_v2 (micro_alpha direction + base spike/gain/stop)"},
            "INTRADAY_STOCKS_15M": {"summary": "base direction/spike/stop + signal_capture gain only"},
            "EOD_INDEX": {"summary": "base_locked"},
            "EOD_STOCKS": {"summary": "base_locked"},
            "INTRADAY_INDEX_15M_SENSEX": {"summary": "carry_forward_from_research_special"},
        },
        "manifest_sanity": specialcmp._manifest_sanity(PRUNED_MANIFEST_PATH),
        "intraday_compare": {},
        "eod_compare": {},
        "lock": {},
    }

    candidate_manifests = {
        "base": base_manifest,
        "shadow_current": shadow_manifest,
        "pass_profile_v2": pass_profile_manifest,
        "research_special": research_special_manifest,
        "research_pruned": pruned_manifest,
    }

    for seg_key in specialcmp.INTRADAY_SEGMENTS:
        seg_rows: List[Dict[str, Any]] = []
        for holdout in specialcmp.HOLDOUTS:
            ds = specialcmp._segment_dataset_with_fallback(seg_key, holdout)
            metrics_by_name: Dict[str, Dict[str, Any]] = {}
            for name, manifest in candidate_manifests.items():
                seg_cfg = ((manifest.get("segments") or {}).get(seg_key) or {})
                pack = specialcmp._load_pack_from_manifest_seg(name, seg_key, seg_cfg)
                metrics_by_name[name] = specialcmp._eval_pack(ds["test_df"], pack)
            seg_rows.append(
                {
                    "holdout_days_requested": int(ds["_requested_holdout_days"]),
                    "holdout_days_effective": int(ds["_effective_holdout_days"]),
                    "fallback_applied": bool(ds["_fallback_applied"]),
                    "fallback_reason": ds["_fallback_reason"],
                    "holdout_dates": list(ds["holdout_dates"]),
                    "rows": dict(ds["rows"]),
                    **{name: specialcmp._compact_metrics(metrics) for name, metrics in metrics_by_name.items()},
                    "pruned_vs_base": specialcmp._delta_metrics(metrics_by_name["research_pruned"], metrics_by_name["base"]),
                    "pruned_vs_shadow_current": specialcmp._delta_metrics(metrics_by_name["research_pruned"], metrics_by_name["shadow_current"]),
                    "pruned_vs_pass_profile_v2": specialcmp._delta_metrics(metrics_by_name["research_pruned"], metrics_by_name["pass_profile_v2"]),
                    "pruned_vs_research_special": specialcmp._delta_metrics(metrics_by_name["research_pruned"], metrics_by_name["research_special"]),
                    "winner_class_score": specialcmp._winner_key(metrics_by_name, "class_score", higher_is_better=True),
                    "winner_combined_rmse": specialcmp._winner_key(metrics_by_name, "combined_rmse", higher_is_better=False),
                }
            )
        report["intraday_compare"][seg_key] = seg_rows

    current_full = specialcmp._current_full_reference()
    for seg_key in specialcmp.EOD_SEGMENTS:
        seg_variants = [
            ((manifest.get("segments") or {}).get(seg_key) or {})
            for manifest in candidate_manifests.values()
        ]
        metrics = dict((((current_full.get("segments") or {}).get(seg_key) or {}).get("metrics")) or {})
        report["eod_compare"][seg_key] = {
            "all_equal": specialcmp._all_equal_dicts(seg_variants),
            "current_full_metrics": {
                "class_score": _round(metrics.get("class_score")),
                "combined_rmse": _round(metrics.get("combined_rmse")),
                "direction_balanced_accuracy": _round(metrics.get("direction_balanced_accuracy")),
                "spike_balanced_accuracy": _round(metrics.get("spike_balanced_accuracy")),
            },
        }

    idx_rows = report["intraday_compare"]["INTRADAY_INDEX_15M"]
    stk_rows = report["intraday_compare"]["INTRADAY_STOCKS_15M"]
    idx_wins = sum(1 for row in idx_rows if row["winner_class_score"] == "research_pruned")
    stk_wins = sum(1 for row in stk_rows if row["winner_class_score"] == "research_pruned")
    report["lock"] = {
        "index": (
            "pruned challenger is intentionally identical to research_special on index; any delta here should be zero and the proven index route remains unchanged"
        ),
        "stocks": (
            f"pruned challenger stock gain-only wins class on {stk_wins}/{len(stk_rows)} holdouts versus broader variants; use exact holdout deltas above to decide if the small RMSE-only gain is worth adopting"
        ),
        "overall": (
            f"compare the pruned challenger only as a narrow head-refinement path, not a new broad model; index should tie research_special, while stock-side value exists only if gain-head swap improves honest rollback enough to justify extra complexity"
        ),
    }

    ts = _now_ts()
    out_json = LOGS_DIR / f"pruned_head_manifest_compare_{ts}.json"
    out_md = LOGS_DIR / f"pruned_head_manifest_compare_{ts}.md"
    latest_json = LOGS_DIR / "pruned_head_manifest_compare_latest.json"
    latest_md = LOGS_DIR / "pruned_head_manifest_compare_latest.md"

    payload = json.dumps(report, indent=2)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    text = _write_markdown(report)
    out_md.write_text(text, encoding="utf-8")
    latest_md.write_text(text, encoding="utf-8")

    print(str(out_json))


if __name__ == "__main__":
    main()
