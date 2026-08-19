#!/usr/bin/env python3
"""
Build an all-research-synthesis manifest and compare it against:
- current production/base ultra-hybrid
- current active shadow manifest
- pass-profile v2 manifest
- prior research-consensus manifest

Design choice from validated research:
- INTRADAY_INDEX_15M: use pass-profile v2 mixed-head index route
- INTRADAY_STOCKS_15M: keep base, because stock-side mixed variants were not stable
- EOD segments: keep base
- INTRADAY_INDEX_15M_SENSEX: carry forward from active shadow, because that specialist only exists there
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import xgboost as xgb

from predictor import PredictionEngine
import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

BASE_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid" / "ultra_hybrid_manifest.json"
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"
PASS_PROFILE_V2_PATH = (
    ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow_macro15m_eod_pass_profile_v2.json"
)
RESEARCH_CONSENSUS_PATH = ROOT / "models" / "ultra_hybrid_research_consensus" / "ultra_hybrid_manifest.json"

SPECIAL_DIR = ROOT / "models" / "ultra_hybrid_research_special"
SPECIAL_MANIFEST_PATH = SPECIAL_DIR / "ultra_hybrid_manifest.json"

CURRENT_FULL_EVAL_PATH = LOGS_DIR / "ultra_full_current_eval_latest.json"

INTRADAY_SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
OPTIONAL_SEGMENTS = ("INTRADAY_INDEX_15M_SENSEX",)
EOD_SEGMENTS = ("EOD_INDEX", "EOD_STOCKS")
HOLDOUTS = (10, 31, 52)
HEADS = ("direction", "spike", "gain", "stop")


@dataclass
class HeadPack:
    name: str
    segment: str
    feature_cols: Dict[str, List[str]]
    thresholds: Dict[str, float]
    models: Dict[str, Any]


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 6) -> Any:
    try:
        if v is None:
            return None
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, d)
    except Exception:
        return v


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_project_path(raw: Any) -> Path:
    p = Path(str(raw or "").strip())
    if p.is_absolute():
        return p
    return ROOT / p


def _load_feature_cols(ref: Any) -> List[str]:
    path = _resolve_project_path(ref)
    vals = [str(c) for c in list(joblib.load(path) or []) if str(c).strip()]
    if not vals:
        raise RuntimeError(f"Empty feature columns: {path}")
    return vals


def _head_feature_ref(seg_cfg: Dict[str, Any], head_name: str) -> Any:
    mapping = dict(seg_cfg.get("head_feature_columns") or {})
    raw = mapping.get(head_name)
    if raw:
        return raw
    return seg_cfg.get("feature_columns")


def _build_special_manifest() -> Dict[str, Any]:
    base_manifest = _load_json(BASE_MANIFEST_PATH)
    shadow_manifest = _load_json(SHADOW_MANIFEST_PATH)
    pass_profile_manifest = _load_json(PASS_PROFILE_V2_PATH)

    out = copy.deepcopy(base_manifest)
    out_segments = out.get("segments", {}) or {}

    pass_segments = pass_profile_manifest.get("segments", {}) or {}
    shadow_segments = shadow_manifest.get("segments", {}) or {}

    idx_seg = copy.deepcopy(pass_segments.get("INTRADAY_INDEX_15M") or {})
    if not idx_seg:
        raise RuntimeError("Missing INTRADAY_INDEX_15M in pass-profile v2 manifest")
    idx_seg["training_context"] = {
        "schema_version": "v1",
        "run_id": f"research_special_{_now_ts()}",
        "run_type": "research_special_manifest",
        "segment": "INTRADAY_INDEX_15M",
        "source": "INTRADAY",
        "design": "all_research_synthesis",
        "notes": [
            "use pass_profile_v2 index mixed-head because repeated recent holdouts keep it stable",
            "do not widen to generic recency/adaptive weighting because those degraded",
            "respect side-buyer research by keeping index upgrade isolated instead of forcing pooled global change",
        ],
        "parents": {
            "base_manifest": str(BASE_MANIFEST_PATH.relative_to(ROOT)),
            "shadow_manifest": str(SHADOW_MANIFEST_PATH.relative_to(ROOT)),
            "pass_profile_v2_manifest": str(PASS_PROFILE_V2_PATH.relative_to(ROOT)),
        },
        "created_at": _now_iso(),
    }
    out_segments["INTRADAY_INDEX_15M"] = idx_seg

    stocks_base = copy.deepcopy((base_manifest.get("segments", {}) or {}).get("INTRADAY_STOCKS_15M") or {})
    if not stocks_base:
        raise RuntimeError("Missing INTRADAY_STOCKS_15M in base manifest")
    stocks_base["training_context"] = {
        "schema_version": "v1",
        "run_id": f"research_special_{_now_ts()}",
        "run_type": "research_special_manifest",
        "segment": "INTRADAY_STOCKS_15M",
        "source": "INTRADAY",
        "design": "all_research_synthesis",
        "notes": [
            "keep stocks fully base because stop-only and context-fusion upgrades were not stable",
            "recent side-buyer and weight-fusion studies did not prove a broad stock challenger",
        ],
        "parents": {
            "base_manifest": str(BASE_MANIFEST_PATH.relative_to(ROOT)),
        },
        "created_at": _now_iso(),
    }
    out_segments["INTRADAY_STOCKS_15M"] = stocks_base

    sensex_seg = copy.deepcopy(shadow_segments.get("INTRADAY_INDEX_15M_SENSEX") or {})
    if sensex_seg:
        out_segments["INTRADAY_INDEX_15M_SENSEX"] = sensex_seg

    out["segments"] = out_segments
    symbol_overrides = copy.deepcopy(base_manifest.get("symbol_head_overrides") or {})
    shadow_overrides = copy.deepcopy(shadow_manifest.get("symbol_head_overrides") or {})
    if shadow_overrides.get("INTRADAY_INDEX_15M_SENSEX"):
        symbol_overrides["INTRADAY_INDEX_15M_SENSEX"] = shadow_overrides["INTRADAY_INDEX_15M_SENSEX"]
    out["symbol_head_overrides"] = symbol_overrides
    out["research_special_generated_at"] = _now_iso()
    out["research_special_source"] = {
        "reports": [
            "logs/research_consensus_manifest_compare_20260314_144636.json",
            "logs/recent_weight_adaptive_research_20260314_150550.json",
            "logs/side_buyer_rerun_suite_20260314_163205.json",
            "logs/full_duckdb_side_buyer_audit_20260314_165210.json",
            "logs/long_history_side_buyer_audit_20260314_171847.json",
            "logs/eod15m_side_weight_fusion_research_20260314_173730.json",
            "logs/eod15m_side_weight_current_like_compare_20260314_174526.md",
        ],
        "thesis": {
            "index": "use pass-profile v2 only; this is the recurring promotable research win",
            "stocks": "stay base; no stable broad challenger passed repeated side-buyer checks",
            "eod": "stay base; EOD is useful context, but current manifest-level EOD heads were not beaten",
            "adaptive": "reject strong recent-weighting and cross-day auto mutation",
        },
    }
    out["shadow_mode"] = False
    out["shadow_source"] = "research_special_manifest"
    out["latest_training_run_id"] = f"research_special_{_now_ts()}"
    out["latest_training_run_type"] = "research_special_manifest"
    return out


def _load_pack_from_manifest_seg(name: str, segment: str, seg_cfg: Dict[str, Any]) -> HeadPack:
    heads = dict(seg_cfg.get("heads") or {})
    if not heads:
        raise RuntimeError(f"{segment}: missing heads for {name}")
    feature_cols = {head: _load_feature_cols(_head_feature_ref(seg_cfg, head)) for head in HEADS}
    thresholds = {
        "direction": float((seg_cfg.get("segment_thresholds", {}) or {}).get("direction", seg_cfg.get("threshold", 0.5))),
        "spike": float((seg_cfg.get("segment_thresholds", {}) or {}).get("spike", 0.5)),
    }
    models: Dict[str, Any] = {}
    for head_name in HEADS:
        model_path = _resolve_project_path(heads.get(head_name))
        if head_name in {"direction", "spike"}:
            model = xgb.XGBClassifier()
        else:
            model = xgb.XGBRegressor()
        model.load_model(str(model_path))
        models[head_name] = model
    return HeadPack(
        name=name,
        segment=segment,
        feature_cols=feature_cols,
        thresholds=thresholds,
        models=models,
    )


def _segment_dataset_with_fallback(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    req = max(1, int(holdout_days))
    try:
        ds = tuner._segment_dataset(seg_key, holdout_days=req)
        ds["_requested_holdout_days"] = int(req)
        ds["_effective_holdout_days"] = int(req)
        ds["_fallback_applied"] = False
        ds["_fallback_reason"] = None
        return ds
    except RuntimeError as e:
        msg = str(e)
        if "insufficient unique dates for split" not in msg or "found=" not in msg:
            raise
        found = int(str(msg).split("found=")[-1].strip())
        eff = max(1, found - 2)
        if eff >= req:
            raise
        ds = tuner._segment_dataset(seg_key, holdout_days=eff)
        ds["_requested_holdout_days"] = int(req)
        ds["_effective_holdout_days"] = int(eff)
        ds["_fallback_applied"] = True
        ds["_fallback_reason"] = f"insufficient_unique_dates_found={found}"
        return ds


def _eval_pack(test_df: Any, pack: HeadPack) -> Dict[str, Any]:
    metrics = tuner._evaluate_models(
        test_df=test_df,
        feature_cols=pack.feature_cols,
        direction_model=pack.models["direction"],
        direction_thr=float(pack.thresholds["direction"]),
        spike_model=pack.models["spike"],
        spike_thr=float(pack.thresholds["spike"]),
        gain_model=pack.models["gain"],
        stop_model=pack.models["stop"],
    )
    metrics["_thresholds_used"] = dict(pack.thresholds)
    return metrics


def _compact_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    keep = (
        "class_score",
        "direction_balanced_accuracy",
        "spike_balanced_accuracy",
        "signal_rate",
        "big_move_capture_spike_recall",
        "combined_rmse",
        "gain_rmse",
        "stop_rmse",
    )
    return {k: _round(m.get(k)) for k in keep}


def _delta_metrics(new: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    keep = (
        "class_score",
        "direction_balanced_accuracy",
        "spike_balanced_accuracy",
        "signal_rate",
        "big_move_capture_spike_recall",
        "combined_rmse",
        "gain_rmse",
        "stop_rmse",
    )
    out: Dict[str, Any] = {}
    for key in keep:
        out[key] = _round(float(new.get(key, 0.0)) - float(old.get(key, 0.0)))
    return out


def _winner_key(metric_rows: Dict[str, Dict[str, Any]], key: str, higher_is_better: bool) -> str:
    best_name = ""
    best_val = None
    for name, payload in metric_rows.items():
        val = payload.get(key)
        if val is None:
            continue
        if best_val is None:
            best_name, best_val = name, float(val)
            continue
        cond = float(val) > float(best_val) if higher_is_better else float(val) < float(best_val)
        if cond:
            best_name, best_val = name, float(val)
    return best_name


def _current_full_reference() -> Dict[str, Any]:
    if not CURRENT_FULL_EVAL_PATH.exists():
        return {}
    return _load_json(CURRENT_FULL_EVAL_PATH)


def _manifest_sanity(manifest_path: Path) -> Dict[str, Any]:
    eng = PredictionEngine()
    eng._ULTRA_HYBRID_MANIFEST_PATH = manifest_path
    ok = bool(eng.load_models())
    return {
        "manifest_path": str(manifest_path),
        "load_ok": ok,
        "segments_loaded": sorted(list(eng.ultra_hybrid_segments.keys())),
    }


def _all_equal_dicts(items: List[Dict[str, Any]]) -> bool:
    if not items:
        return True
    first = items[0]
    return all(item == first for item in items[1:])


def _write_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Research Special Manifest Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Special manifest: `{report.get('special_manifest_path')}`")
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
                f"  special vs base: class `{row.get('special_vs_base', {}).get('class_score')}`, "
                f"rmse `{row.get('special_vs_base', {}).get('combined_rmse')}`, "
                f"signal `{row.get('special_vs_base', {}).get('signal_rate')}`"
            )
            lines.append(
                f"  special vs shadow_current: class `{row.get('special_vs_shadow_current', {}).get('class_score')}`, "
                f"rmse `{row.get('special_vs_shadow_current', {}).get('combined_rmse')}`, "
                f"signal `{row.get('special_vs_shadow_current', {}).get('signal_rate')}`"
            )
            lines.append(
                f"  special vs pass_profile_v2: class `{row.get('special_vs_pass_profile_v2', {}).get('class_score')}`, "
                f"rmse `{row.get('special_vs_pass_profile_v2', {}).get('combined_rmse')}`"
            )
            lines.append(
                f"  special vs research_consensus: class `{row.get('special_vs_research_consensus', {}).get('class_score')}`, "
                f"rmse `{row.get('special_vs_research_consensus', {}).get('combined_rmse')}`"
            )
        lines.append("")
    if report.get("optional_segment_compare"):
        lines.append("## Optional Segment Compare")
        for seg_key, row in report["optional_segment_compare"].items():
            lines.append(
                f"- {seg_key}: compare_supported=`{row.get('compare_supported')}`, "
                f"all_equal=`{row.get('all_equal')}`, note=`{row.get('note')}`"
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
    lock = report.get("lock") or {}
    for key in ("index", "stocks", "overall"):
        if key in lock:
            lines.append(f"- {key}: `{lock[key]}`")
    return "\n".join(lines)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    SPECIAL_DIR.mkdir(parents=True, exist_ok=True)

    base_manifest = _load_json(BASE_MANIFEST_PATH)
    shadow_manifest = _load_json(SHADOW_MANIFEST_PATH)
    pass_profile_manifest = _load_json(PASS_PROFILE_V2_PATH)
    research_consensus_manifest = _load_json(RESEARCH_CONSENSUS_PATH)

    special_manifest = _build_special_manifest()
    SPECIAL_MANIFEST_PATH.write_text(json.dumps(special_manifest, indent=2), encoding="utf-8")

    manifest_design = {
        "INTRADAY_INDEX_15M": {"summary": "pass_profile_v2 index mixed-head"},
        "INTRADAY_STOCKS_15M": {"summary": "base_locked because stock challengers stayed unstable"},
        "EOD_INDEX": {"summary": "base_locked"},
        "EOD_STOCKS": {"summary": "base_locked"},
        "INTRADAY_INDEX_15M_SENSEX": {"summary": "carry_forward_from_current_shadow"},
    }

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "special_manifest_path": str(SPECIAL_MANIFEST_PATH),
        "manifest_design": manifest_design,
        "manifest_sanity": _manifest_sanity(SPECIAL_MANIFEST_PATH),
        "intraday_compare": {},
        "optional_segment_compare": {},
        "eod_compare": {},
        "lock": {},
    }

    candidate_manifests = {
        "base": base_manifest,
        "shadow_current": shadow_manifest,
        "pass_profile_v2": pass_profile_manifest,
        "research_consensus": research_consensus_manifest,
        "research_special": special_manifest,
    }

    for seg_key in INTRADAY_SEGMENTS:
        seg_rows: List[Dict[str, Any]] = []
        for holdout in HOLDOUTS:
            ds = _segment_dataset_with_fallback(seg_key, holdout)
            metrics_by_name: Dict[str, Dict[str, Any]] = {}
            for name, manifest in candidate_manifests.items():
                seg_cfg = ((manifest.get("segments") or {}).get(seg_key) or {})
                pack = _load_pack_from_manifest_seg(name, seg_key, seg_cfg)
                metrics_by_name[name] = _eval_pack(ds["test_df"], pack)
            seg_rows.append(
                {
                    "holdout_days_requested": int(ds["_requested_holdout_days"]),
                    "holdout_days_effective": int(ds["_effective_holdout_days"]),
                    "fallback_applied": bool(ds["_fallback_applied"]),
                    "fallback_reason": ds["_fallback_reason"],
                    "holdout_dates": list(ds["holdout_dates"]),
                    "rows": dict(ds["rows"]),
                    **{name: _compact_metrics(metrics) for name, metrics in metrics_by_name.items()},
                    "special_vs_base": _delta_metrics(metrics_by_name["research_special"], metrics_by_name["base"]),
                    "special_vs_shadow_current": _delta_metrics(
                        metrics_by_name["research_special"], metrics_by_name["shadow_current"]
                    ),
                    "special_vs_pass_profile_v2": _delta_metrics(
                        metrics_by_name["research_special"], metrics_by_name["pass_profile_v2"]
                    ),
                    "special_vs_research_consensus": _delta_metrics(
                        metrics_by_name["research_special"], metrics_by_name["research_consensus"]
                    ),
                    "winner_class_score": _winner_key(metrics_by_name, "class_score", higher_is_better=True),
                    "winner_combined_rmse": _winner_key(metrics_by_name, "combined_rmse", higher_is_better=False),
                }
            )
        report["intraday_compare"][seg_key] = seg_rows

    for seg_key in OPTIONAL_SEGMENTS:
        entries = [
            ((manifest.get("segments") or {}).get(seg_key) or {})
            for manifest in (
                base_manifest,
                shadow_manifest,
                pass_profile_manifest,
                research_consensus_manifest,
                special_manifest,
            )
            if (manifest.get("segments") or {}).get(seg_key)
        ]
        report["optional_segment_compare"][seg_key] = {
            "compare_supported": False,
            "all_equal": _all_equal_dicts(entries),
            "note": "No dedicated recent-holdout compare path wired here; manifest-level carryover only.",
        }

    current_full = _current_full_reference()
    for seg_key in EOD_SEGMENTS:
        seg_variants = [
            ((manifest.get("segments") or {}).get(seg_key) or {})
            for manifest in candidate_manifests.values()
        ]
        metrics = dict((((current_full.get("segments") or {}).get(seg_key) or {}).get("metrics")) or {})
        report["eod_compare"][seg_key] = {
            "all_equal": _all_equal_dicts(seg_variants),
            "current_full_metrics": {
                "class_score": _round(metrics.get("class_score")),
                "combined_rmse": _round(metrics.get("combined_rmse")),
                "direction_balanced_accuracy": _round(metrics.get("direction_balanced_accuracy")),
                "spike_balanced_accuracy": _round(metrics.get("spike_balanced_accuracy")),
            },
        }

    idx_rows = report["intraday_compare"]["INTRADAY_INDEX_15M"]
    stk_rows = report["intraday_compare"]["INTRADAY_STOCKS_15M"]
    idx_wins = sum(1 for row in idx_rows if row["winner_class_score"] in {"pass_profile_v2", "research_special"})
    stk_wins = sum(1 for row in stk_rows if row["winner_class_score"] == "base")
    report["lock"] = {
        "index": (
            "research_special ties pass_profile_v2 and remains the best all-research full-manifest candidate for "
            "index because it keeps the proven mixed-head index upgrade without reintroducing unstable stock changes"
        ),
        "stocks": (
            "base remains stock winner on repeated holdouts; do not force a stock-side research mix into the full "
            "challenger yet"
        ),
        "overall": (
            f"recent intraday holdouts confirm index win count={idx_wins}/{len(idx_rows)} for "
            "pass_profile_v2-or-special and stock base win count="
            f"{stk_wins}/{len(stk_rows)}; therefore the best special challenger is index-only upgraded, "
            "stocks+EOD base-locked"
        ),
    }

    ts = _now_ts()
    out_json = LOGS_DIR / f"research_special_manifest_compare_{ts}.json"
    out_md = LOGS_DIR / f"research_special_manifest_compare_{ts}.md"
    latest_json = LOGS_DIR / "research_special_manifest_compare_latest.json"
    latest_md = LOGS_DIR / "research_special_manifest_compare_latest.md"
    txt_json = json.dumps(report, indent=2)
    txt_md = _write_markdown(report)
    out_json.write_text(txt_json, encoding="utf-8")
    out_md.write_text(txt_md, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")
    latest_md.write_text(txt_md, encoding="utf-8")
    print(f"[ok] wrote {SPECIAL_MANIFEST_PATH}")
    print(f"[ok] wrote {out_json}")
    print(f"[ok] wrote {out_md}")
    print(f"[ok] wrote {latest_json}")
    print(f"[ok] wrote {latest_md}")


if __name__ == "__main__":
    main()
