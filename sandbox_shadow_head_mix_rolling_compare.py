#!/usr/bin/env python3
"""
Head-mix rolling compare across available base/shadow packs.

Goal:
- Try exact head swaps (direction/spike/gain/stop) using all available packs.
- Evaluate per segment on rolling holdouts.
- Find combinations that are slightly better than baseline while respecting hard gates.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import xgboost as xgb

import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
BASE_ROOT = ROOT / "models" / "ultra_hybrid"
SHADOW_ROOT = ROOT / "models" / "ultra_hybrid_shadow"

SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
HEADS = ("direction", "spike", "gain", "stop")


@dataclass
class HeadPack:
    name: str
    segment: str
    dir_path: Path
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
        fv = float(v)
        if np.isnan(fv):
            return None
        return round(fv, d)
    except Exception:
        return v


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
        m = re.search(r"found=(\d+)", msg)
        if not m:
            raise
        found = int(m.group(1))
        eff = max(1, found - 2)
        if eff >= req:
            raise
        ds = tuner._segment_dataset(seg_key, holdout_days=eff)
        ds["_requested_holdout_days"] = int(req)
        ds["_effective_holdout_days"] = int(eff)
        ds["_fallback_applied"] = True
        ds["_fallback_reason"] = f"insufficient_unique_dates_found={found}"
        return ds


def _load_feature_cols(path: Path) -> List[str]:
    vals = [str(c) for c in list(joblib.load(path) or []) if str(c).strip()]
    if not vals:
        raise RuntimeError(f"Empty feature columns: {path}")
    return vals


def _load_pack(name: str, segment: str, seg_dir: Path) -> HeadPack:
    if not seg_dir.exists():
        raise FileNotFoundError(f"Missing pack dir: {seg_dir}")
    meta_path = seg_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    shared_fc_path = seg_dir / "feature_columns.pkl"
    shared_cols = _load_feature_cols(shared_fc_path)
    fcols: Dict[str, List[str]] = {}
    for h in HEADS:
        hp = seg_dir / f"feature_columns_{h}.pkl"
        fcols[h] = _load_feature_cols(hp) if hp.exists() else list(shared_cols)

    seg_thr = dict(meta.get("segment_thresholds") or {})
    hm = dict(meta.get("head_metrics") or {})
    thresholds = {
        "direction": float(seg_thr.get("direction", meta.get("threshold", 0.5) or 0.5)),
        "spike": float(seg_thr.get("spike", hm.get("spike_threshold", 0.5) or 0.5)),
    }

    m_dir = xgb.XGBClassifier()
    m_dir.load_model(str(seg_dir / "direction_model.json"))
    m_spk = xgb.XGBClassifier()
    m_spk.load_model(str(seg_dir / "spike_model.json"))
    m_gain = xgb.XGBRegressor()
    m_gain.load_model(str(seg_dir / "gain_model.json"))
    m_stop = xgb.XGBRegressor()
    m_stop.load_model(str(seg_dir / "stop_model.json"))

    return HeadPack(
        name=name,
        segment=segment,
        dir_path=seg_dir,
        feature_cols=fcols,
        thresholds=thresholds,
        models={"direction": m_dir, "spike": m_spk, "gain": m_gain, "stop": m_stop},
    )


def _available_packs(seg_key: str) -> List[HeadPack]:
    out: List[HeadPack] = []
    base_dir = BASE_ROOT / seg_key.lower()
    out.append(_load_pack("base", seg_key, base_dir))

    if seg_key == "INTRADAY_INDEX_15M":
        for nm in ("intraday_index_15m_micro_alpha", "intraday_index_15m_stability_v3"):
            d = SHADOW_ROOT / nm
            if d.exists():
                out.append(_load_pack(nm, seg_key, d))
    elif seg_key == "INTRADAY_STOCKS_15M":
        d = SHADOW_ROOT / "intraday_stocks_15m_signal_capture"
        if d.exists():
            out.append(_load_pack("intraday_stocks_15m_signal_capture", seg_key, d))
    return out


def _eval_combo(
    test_df,
    packs_by_name: Dict[str, HeadPack],
    combo: Dict[str, str],
) -> Dict[str, Any]:
    dir_pack = packs_by_name[combo["direction"]]
    spk_pack = packs_by_name[combo["spike"]]
    gain_pack = packs_by_name[combo["gain"]]
    stop_pack = packs_by_name[combo["stop"]]

    fcols = {
        "direction": list(dir_pack.feature_cols["direction"]),
        "spike": list(spk_pack.feature_cols["spike"]),
        "gain": list(gain_pack.feature_cols["gain"]),
        "stop": list(stop_pack.feature_cols["stop"]),
    }
    m = tuner._evaluate_models(
        test_df=test_df,
        feature_cols=fcols,
        direction_model=dir_pack.models["direction"],
        direction_thr=float(dir_pack.thresholds["direction"]),
        spike_model=spk_pack.models["spike"],
        spike_thr=float(spk_pack.thresholds["spike"]),
        gain_model=gain_pack.models["gain"],
        stop_model=stop_pack.models["stop"],
    )
    m["_thresholds_used"] = {
        "direction": float(dir_pack.thresholds["direction"]),
        "spike": float(spk_pack.thresholds["spike"]),
    }
    return m


def _objective_vs_base(m: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    class_delta = float(m.get("class_score", 0.0) - b.get("class_score", 0.0))
    capture_delta = float(
        m.get("big_move_capture_spike_recall", 0.0)
        - b.get("big_move_capture_spike_recall", 0.0)
    )
    rmse_improve_pct = float(
        tuner._rmse_improve_pct(
            float(m.get("combined_rmse", 0.0)),
            float(b.get("combined_rmse", 0.0)),
        )
    )
    signal_delta = float(m.get("signal_rate", 0.0) - b.get("signal_rate", 0.0))
    no_signal = bool(m.get("no_signal_flag", False))

    score = (
        (1.00 * class_delta)
        + (0.50 * capture_delta)
        + (0.01 * rmse_improve_pct)
        + (0.10 * signal_delta)
    )
    if no_signal:
        score -= 0.15
    return {
        "score": float(score),
        "class_delta": class_delta,
        "capture_delta": capture_delta,
        "rmse_improve_pct": rmse_improve_pct,
        "signal_delta": signal_delta,
        "no_signal": no_signal,
    }


def _hard_gates(m: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, bool]:
    class_non_degrade = bool(
        float(m.get("class_score", 0.0)) >= float(b.get("class_score", 0.0)) - 1e-12
    )
    rmse_non_degrade = bool(
        float(m.get("combined_rmse", 0.0))
        <= float(b.get("combined_rmse", 0.0)) + 1e-12
    )
    capture_non_degrade = bool(
        float(m.get("big_move_capture_spike_recall", 0.0))
        >= float(b.get("big_move_capture_spike_recall", 0.0)) - 1e-12
    )
    signal_not_collapsed = bool(
        float(m.get("signal_rate", 0.0))
        >= max(0.005, 0.20 * float(b.get("signal_rate", 0.0)))
    )
    pass_all = bool(
        class_non_degrade
        and rmse_non_degrade
        and capture_non_degrade
        and signal_not_collapsed
    )
    return {
        "class_non_degrade": class_non_degrade,
        "rmse_non_degrade": rmse_non_degrade,
        "capture_non_degrade": capture_non_degrade,
        "signal_not_collapsed": signal_not_collapsed,
        "pass_all": pass_all,
    }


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


def _run_segment_holdout(seg: str, holdout: int, top_k: int) -> Dict[str, Any]:
    ds = _segment_dataset_with_fallback(seg, holdout)
    packs = _available_packs(seg)
    if not packs:
        raise RuntimeError(f"{seg}: no packs found")
    packs_by_name = {p.name: p for p in packs}

    base_combo = {h: "base" for h in HEADS}
    base_metrics = _eval_combo(ds["test_df"], packs_by_name, base_combo)

    combos: List[Dict[str, str]] = []
    names = list(packs_by_name.keys())
    for d, s, g, st in itertools.product(names, names, names, names):
        combos.append({"direction": d, "spike": s, "gain": g, "stop": st})

    rows: List[Dict[str, Any]] = []
    for cmb in combos:
        m = _eval_combo(ds["test_df"], packs_by_name, cmb)
        gates = _hard_gates(m, base_metrics)
        obj = _objective_vs_base(m, base_metrics)
        rows.append(
            {
                "combo": cmb,
                "metrics": _compact_metrics(m),
                "thresholds_used": m.get("_thresholds_used"),
                "gates": gates,
                "objective": {k: _round(v) for k, v in obj.items()},
            }
        )

    rows_sorted = sorted(
        rows,
        key=lambda r: (
            bool((r.get("gates") or {}).get("pass_all", False)),
            float((r.get("objective") or {}).get("score", -1e9)),
        ),
        reverse=True,
    )
    pass_rows = [r for r in rows_sorted if bool((r.get("gates") or {}).get("pass_all", False))]

    best_any = rows_sorted[0] if rows_sorted else None
    best_pass = pass_rows[0] if pass_rows else None

    return {
        "segment": seg,
        "holdout_days_requested": int(ds.get("_requested_holdout_days", holdout)),
        "holdout_days_effective": int(ds.get("_effective_holdout_days", holdout)),
        "holdout_fallback_applied": bool(ds.get("_fallback_applied", False)),
        "holdout_fallback_reason": ds.get("_fallback_reason"),
        "symbols": list(ds.get("symbols") or []),
        "rows": dict(ds.get("rows") or {}),
        "packs_available": names,
        "combos_total": int(len(combos)),
        "combos_pass": int(len(pass_rows)),
        "baseline_metrics": _compact_metrics(base_metrics),
        "best_any": best_any,
        "best_pass": best_pass,
        "top_rows": rows_sorted[: max(1, int(top_k))],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdouts", type=str, default="31,52")
    ap.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args()

    holdouts = [int(x) for x in str(args.holdouts).split(",") if str(x).strip()]
    holdouts = [h for h in holdouts if h > 0]
    if not holdouts:
        holdouts = [31, 52]
    top_k = max(1, int(args.top_k))

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for h in holdouts:
        for seg in SEGMENTS:
            try:
                results.append(_run_segment_holdout(seg, h, top_k=top_k))
            except Exception as e:
                errors.append(
                    {
                        "segment": seg,
                        "holdout_days_requested": int(h),
                        "error": f"{type(e).__name__}: {e}",
                    }
                )

    pass_runs = [
        r for r in results if bool(((r.get("best_pass") or {}).get("gates") or {}).get("pass_all", False))
    ]
    summary = {
        "total_runs": int(len(results)),
        "runs_with_pass_combo": int(len(pass_runs)),
        "pass_rate": float(len(pass_runs) / len(results)) if results else 0.0,
        "errors": int(len(errors)),
    }

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "mode": "shadow_head_mix_rolling_compare",
        "holdouts_requested": [int(x) for x in holdouts],
        "results": results,
        "errors": errors,
        "summary": summary,
    }

    out_json = LOGS_DIR / f"sandbox_shadow_head_mix_rolling_compare_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_shadow_head_mix_rolling_compare_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_shadow_head_mix_rolling_compare_latest.json"
    latest_md = LOGS_DIR / "sandbox_shadow_head_mix_rolling_compare_latest.md"

    payload = json.dumps(report, indent=2, default=str)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Shadow Head Mix Rolling Compare")
    lines.append("")
    lines.append(f"- Generated: {report['generated_at']}")
    lines.append(f"- Holdouts: {', '.join(str(h) for h in holdouts)}")
    lines.append(f"- Runs with pass combo: {summary['runs_with_pass_combo']}/{summary['total_runs']}")
    lines.append("")
    for r in results:
        lines.append(
            f"## {r.get('segment')} | holdout={r.get('holdout_days_requested')} (effective={r.get('holdout_days_effective')})"
        )
        lines.append(f"- Packs: {', '.join(r.get('packs_available') or [])}")
        lines.append(f"- Combos pass: {r.get('combos_pass')}/{r.get('combos_total')}")
        bp = r.get("best_pass")
        ba = r.get("best_any")
        if bp:
            lines.append(f"- Best pass combo: {bp.get('combo')}")
            lines.append(f"  objective: {bp.get('objective')}")
            lines.append(f"  metrics: {bp.get('metrics')}")
        elif ba:
            lines.append(f"- No pass combo. Best-any combo: {ba.get('combo')}")
            lines.append(f"  objective: {ba.get('objective')}")
            lines.append(f"  metrics: {ba.get('metrics')}")
        lines.append("")
    if errors:
        lines.append("## Errors")
        for e in errors:
            lines.append(f"- {e.get('segment')} | holdout={e.get('holdout_days_requested')} | {e.get('error')}")

    text = "\n".join(lines) + "\n"
    out_md.write_text(text, encoding="utf-8")
    latest_md.write_text(text, encoding="utf-8")

    print(str(out_json))


if __name__ == "__main__":
    main()

