#!/usr/bin/env python3
"""
Build a research-consensus ultra-hybrid manifest and compare it against:
- current production/base ultra-hybrid
- current active shadow manifest

Design choice:
- INTRADAY_INDEX_15M: use shadow micro-alpha direction head only, keep base spike/gain/stop
- INTRADAY_STOCKS_15M: use shadow signal-capture stop head only, keep base direction/spike/gain
- EOD segments: keep base, because no materialized promoted challenger artifact exists
- SENSEX shadow specialist route: carry forward from active shadow manifest
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import xgboost as xgb

from predictor import PredictionEngine
import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

BASE_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid" / "ultra_hybrid_manifest.json"
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"

RESEARCH_DIR = ROOT / "models" / "ultra_hybrid_research_consensus"
RESEARCH_MANIFEST_PATH = RESEARCH_DIR / "ultra_hybrid_manifest.json"

CURRENT_FULL_EVAL_PATH = LOGS_DIR / "ultra_full_current_eval_latest.json"

INTRADAY_SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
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


def _build_research_manifest() -> Dict[str, Any]:
    base_manifest = _load_json(BASE_MANIFEST_PATH)
    shadow_manifest = _load_json(SHADOW_MANIFEST_PATH)

    out = copy.deepcopy(base_manifest)
    base_segments = out.get("segments", {}) or {}
    shadow_segments = shadow_manifest.get("segments", {}) or {}

    idx_base = copy.deepcopy(base_segments.get("INTRADAY_INDEX_15M") or {})
    idx_shadow = copy.deepcopy(shadow_segments.get("INTRADAY_INDEX_15M") or {})
    if not idx_base or not idx_shadow:
        raise RuntimeError("Missing INTRADAY_INDEX_15M in base/shadow manifests")
    idx_base["model"] = idx_shadow.get("heads", {}).get("direction") or idx_shadow.get("model")
    idx_base["heads"] = {
        "direction": idx_shadow.get("heads", {}).get("direction"),
        "spike": idx_base.get("heads", {}).get("spike"),
        "gain": idx_base.get("heads", {}).get("gain"),
        "stop": idx_base.get("heads", {}).get("stop"),
    }
    idx_base["head_feature_columns"] = {
        "direction": _head_feature_ref(idx_shadow, "direction"),
        "spike": _head_feature_ref(idx_base, "spike"),
        "gain": _head_feature_ref(idx_base, "gain"),
        "stop": _head_feature_ref(idx_base, "stop"),
    }
    idx_thresholds = dict(idx_base.get("segment_thresholds") or {})
    idx_thresholds["direction"] = float(
        (idx_shadow.get("segment_thresholds", {}) or {}).get("direction", idx_shadow.get("threshold", 0.5))
    )
    idx_thresholds["spike"] = float(
        (idx_base.get("segment_thresholds", {}) or {}).get("spike", idx_base.get("threshold", 0.5))
    )
    idx_base["segment_thresholds"] = idx_thresholds
    idx_base["training_context"] = {
        "schema_version": "v1",
        "run_id": f"research_consensus_{_now_ts()}",
        "run_type": "research_consensus_manifest",
        "segment": "INTRADAY_INDEX_15M",
        "source": "INTRADAY",
        "design": "mixed_heads",
        "notes": [
            "direction_head=shadow_micro_alpha",
            "spike_gain_stop=base",
            "built_from_recent_head_mix_and shadow compare research",
        ],
        "parents": {
            "base_manifest": str(BASE_MANIFEST_PATH.relative_to(ROOT)),
            "shadow_manifest": str(SHADOW_MANIFEST_PATH.relative_to(ROOT)),
        },
        "created_at": _now_iso(),
    }
    base_segments["INTRADAY_INDEX_15M"] = idx_base

    stk_base = copy.deepcopy(base_segments.get("INTRADAY_STOCKS_15M") or {})
    if not stk_base:
        raise RuntimeError("Missing INTRADAY_STOCKS_15M in base manifest")
    stk_stop_model = "models/ultra_hybrid_shadow/intraday_stocks_15m_signal_capture/stop_model.json"
    stk_stop_features = "models/ultra_hybrid_shadow/intraday_stocks_15m_signal_capture/feature_columns_stop.pkl"
    stk_base["heads"] = {
        "direction": stk_base.get("heads", {}).get("direction"),
        "spike": stk_base.get("heads", {}).get("spike"),
        "gain": stk_base.get("heads", {}).get("gain"),
        "stop": stk_stop_model,
    }
    stk_base["head_feature_columns"] = {
        "direction": _head_feature_ref(stk_base, "direction"),
        "spike": _head_feature_ref(stk_base, "spike"),
        "gain": _head_feature_ref(stk_base, "gain"),
        "stop": stk_stop_features,
    }
    stk_base["training_context"] = {
        "schema_version": "v1",
        "run_id": f"research_consensus_{_now_ts()}",
        "run_type": "research_consensus_manifest",
        "segment": "INTRADAY_STOCKS_15M",
        "source": "INTRADAY",
        "design": "mixed_heads",
        "notes": [
            "direction_spike_gain=base",
            "stop_head=shadow_signal_capture",
            "built_from recent head-mix and option-side research",
        ],
        "parents": {
            "base_manifest": str(BASE_MANIFEST_PATH.relative_to(ROOT)),
            "shadow_manifest": str(SHADOW_MANIFEST_PATH.relative_to(ROOT)),
        },
        "created_at": _now_iso(),
    }
    base_segments["INTRADAY_STOCKS_15M"] = stk_base

    sensex_seg = copy.deepcopy(shadow_segments.get("INTRADAY_INDEX_15M_SENSEX") or {})
    if sensex_seg:
        base_segments["INTRADAY_INDEX_15M_SENSEX"] = sensex_seg

    symbol_overrides = copy.deepcopy(base_manifest.get("symbol_head_overrides") or {})
    shadow_overrides = copy.deepcopy(shadow_manifest.get("symbol_head_overrides") or {})
    if shadow_overrides.get("INTRADAY_INDEX_15M_SENSEX"):
        symbol_overrides["INTRADAY_INDEX_15M_SENSEX"] = shadow_overrides["INTRADAY_INDEX_15M_SENSEX"]
    out["symbol_head_overrides"] = symbol_overrides
    out["segments"] = base_segments
    out["research_consensus_generated_at"] = _now_iso()
    out["research_consensus_source"] = {
        "reports": [
            "logs/head_mix_vs_full_shadow_compare_latest.json",
            "logs/pass_profile_v2_compare_latest.json",
            "logs/sandbox_intraday_index_15m_old_vs_new_compare_latest.json",
            "logs/sandbox_intraday_stocks_15m_old_vs_new_compare_latest.json",
            "logs/cepe_quality_research_matrix_20260314_142853.md",
            "logs/cepe_open_bias_issue_research_20260314_142426.json",
            "logs/cepe_futures_include_exclude_research_20260314_134718.json",
            "logs/stocks_cepe_underlying_include_exclude_research_20260314_140902.json",
        ],
        "thesis": {
            "index": "shadow direction head has recurring edge, shadow gain/stop do not",
            "stocks": "shadow stop head can help slightly; full shadow pack is not stable",
            "eod": "hold base because no promoted materialized challenger exists",
        },
    }
    out["shadow_mode"] = False
    out["shadow_source"] = "research_consensus_manifest"
    out["latest_training_run_id"] = f"research_consensus_{_now_ts()}"
    out["latest_training_run_type"] = "research_consensus_manifest"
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


def _write_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Research Consensus Manifest Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Research manifest: `{report.get('research_manifest_path')}`")
    lines.append(f"- Sanity load ok: `{bool((report.get('manifest_sanity') or {}).get('load_ok'))}`")
    lines.append("")
    lines.append("## Manifest Design")
    design = report.get("manifest_design") or {}
    for key in ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M", "EOD_INDEX", "EOD_STOCKS", "INTRADAY_INDEX_15M_SENSEX"):
        row = design.get(key)
        if not isinstance(row, dict):
            continue
        lines.append(f"- {key}: `{row.get('summary', '')}`")
    lines.append("")
    lines.append("## Recent Holdout Compare")
    intraday = report.get("intraday_compare") or {}
    for seg_key, rows in intraday.items():
        lines.append(f"### {seg_key}")
        for row in rows:
            lines.append(
                f"- holdout `{row.get('holdout_days_requested')}` (effective `{row.get('holdout_days_effective')}`): "
                f"class winner `{row.get('winner_class_score')}`, rmse winner `{row.get('winner_combined_rmse')}`"
            )
            lines.append(
                f"  research vs base: class `{row.get('research_vs_base', {}).get('class_score')}`, "
                f"rmse `{row.get('research_vs_base', {}).get('combined_rmse')}`, "
                f"signal `{row.get('research_vs_base', {}).get('signal_rate')}`"
            )
            lines.append(
                f"  research vs shadow: class `{row.get('research_vs_shadow', {}).get('class_score')}`, "
                f"rmse `{row.get('research_vs_shadow', {}).get('combined_rmse')}`, "
                f"signal `{row.get('research_vs_shadow', {}).get('signal_rate')}`"
            )
        lines.append("")
    unchanged = report.get("unchanged_segments") or {}
    if unchanged:
        lines.append("## Unchanged Segments")
        for seg_key, row in unchanged.items():
            lines.append(
                f"- {seg_key}: research/base/shadow identical = `{row.get('all_equal')}`, "
                f"current class `{row.get('current_full_metrics', {}).get('class_score')}`, "
                f"current combined_rmse `{row.get('current_full_metrics', {}).get('combined_rmse')}`"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and compare research-consensus ultra-hybrid manifest.")
    ap.add_argument("--write-manifest-only", action="store_true", help="Only write the manifest and skip compare runs.")
    args = ap.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)

    research_manifest = _build_research_manifest()
    RESEARCH_MANIFEST_PATH.write_text(json.dumps(research_manifest, indent=2), encoding="utf-8")

    manifest_design = {
        "INTRADAY_INDEX_15M": {
            "summary": "direction=shadow_micro_alpha; spike/gain/stop=base",
        },
        "INTRADAY_STOCKS_15M": {
            "summary": "direction/spike/gain=base; stop=shadow_signal_capture",
        },
        "EOD_INDEX": {
            "summary": "base_locked",
        },
        "EOD_STOCKS": {
            "summary": "base_locked",
        },
        "INTRADAY_INDEX_15M_SENSEX": {
            "summary": "carry_forward_from_active_shadow_if_present",
        },
    }

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "research_manifest_path": str(RESEARCH_MANIFEST_PATH),
        "manifest_design": manifest_design,
        "manifest_sanity": _manifest_sanity(RESEARCH_MANIFEST_PATH),
        "intraday_compare": {},
        "unchanged_segments": {},
    }

    if not args.write_manifest_only:
        base_manifest = _load_json(BASE_MANIFEST_PATH)
        shadow_manifest = _load_json(SHADOW_MANIFEST_PATH)
        current_full = _current_full_reference()

        for seg_key in INTRADAY_SEGMENTS:
            base_seg = (base_manifest.get("segments", {}) or {}).get(seg_key) or {}
            shadow_seg = (shadow_manifest.get("segments", {}) or {}).get(seg_key) or {}
            research_seg = (research_manifest.get("segments", {}) or {}).get(seg_key) or {}
            base_pack = _load_pack_from_manifest_seg("base", seg_key, base_seg)
            shadow_pack = _load_pack_from_manifest_seg("shadow_current", seg_key, shadow_seg)
            research_pack = _load_pack_from_manifest_seg("research_consensus", seg_key, research_seg)

            seg_rows: List[Dict[str, Any]] = []
            for holdout in HOLDOUTS:
                ds = _segment_dataset_with_fallback(seg_key, holdout)
                base_metrics = _eval_pack(ds["test_df"], base_pack)
                shadow_metrics = _eval_pack(ds["test_df"], shadow_pack)
                research_metrics = _eval_pack(ds["test_df"], research_pack)
                metrics_by_name = {
                    "base": base_metrics,
                    "shadow_current": shadow_metrics,
                    "research_consensus": research_metrics,
                }
                seg_rows.append(
                    {
                        "holdout_days_requested": int(ds["_requested_holdout_days"]),
                        "holdout_days_effective": int(ds["_effective_holdout_days"]),
                        "fallback_applied": bool(ds["_fallback_applied"]),
                        "fallback_reason": ds["_fallback_reason"],
                        "holdout_dates": list(ds["holdout_dates"]),
                        "rows": dict(ds["rows"]),
                        "base": _compact_metrics(base_metrics),
                        "shadow_current": _compact_metrics(shadow_metrics),
                        "research_consensus": _compact_metrics(research_metrics),
                        "research_vs_base": _delta_metrics(research_metrics, base_metrics),
                        "research_vs_shadow": _delta_metrics(research_metrics, shadow_metrics),
                        "winner_class_score": _winner_key(metrics_by_name, "class_score", higher_is_better=True),
                        "winner_combined_rmse": _winner_key(metrics_by_name, "combined_rmse", higher_is_better=False),
                    }
                )
            report["intraday_compare"][seg_key] = seg_rows

        for seg_key in ("EOD_INDEX", "EOD_STOCKS"):
            current_seg = ((current_full.get("segments") or {}).get(seg_key) or {})
            metrics = dict(current_seg.get("metrics") or {})
            base_seg = ((base_manifest.get("segments") or {}).get(seg_key) or {})
            shadow_seg = ((shadow_manifest.get("segments") or {}).get(seg_key) or {})
            research_seg = ((research_manifest.get("segments") or {}).get(seg_key) or {})
            report["unchanged_segments"][seg_key] = {
                "all_equal": bool(base_seg == shadow_seg == research_seg),
                "current_full_metrics": {
                    "class_score": _round(metrics.get("class_score")),
                    "combined_rmse": _round(metrics.get("combined_rmse")),
                    "direction_balanced_accuracy": _round(metrics.get("direction_balanced_accuracy")),
                    "spike_balanced_accuracy": _round(metrics.get("spike_balanced_accuracy")),
                },
            }

    ts = _now_ts()
    out_json = LOGS_DIR / f"research_consensus_manifest_compare_{ts}.json"
    out_md = LOGS_DIR / f"research_consensus_manifest_compare_{ts}.md"
    latest_json = LOGS_DIR / "research_consensus_manifest_compare_latest.json"
    latest_md = LOGS_DIR / "research_consensus_manifest_compare_latest.md"
    txt_json = json.dumps(report, indent=2)
    txt_md = _write_markdown(report)
    out_json.write_text(txt_json, encoding="utf-8")
    out_md.write_text(txt_md, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")
    latest_md.write_text(txt_md, encoding="utf-8")
    print(f"[ok] wrote {RESEARCH_MANIFEST_PATH}")
    print(f"[ok] wrote {out_json}")
    print(f"[ok] wrote {out_md}")
    print(f"[ok] wrote {latest_json}")
    print(f"[ok] wrote {latest_md}")


if __name__ == "__main__":
    main()
