#!/usr/bin/env python3
"""
Shadow target (TGT) calculation research for max capture with controlled loss.

Scope:
- Uses current locked shadow gate on INTRADAY_INDEX_15M + INTRADAY_STOCKS_15M.
- Runs 30-day holdout signal extraction.
- Sweeps fixed targets and dynamic targets (from model gain prediction).
- Returns safe / balanced / aggressive TGT profiles.

Outputs:
- logs/sandbox_shadow_target_takeprofit_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_shadow_target_takeprofit_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_shadow_target_takeprofit_research_latest.json
- logs/sandbox_shadow_target_takeprofit_research_latest.md
"""

from __future__ import annotations

import itertools
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import sandbox_shadow_triplex_bigsignal_lock_research as lock


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 6) -> Any:
    try:
        if v is None:
            return None
        x = float(v)
        if not np.isfinite(x):
            return None
        return round(x, d)
    except Exception:
        return v


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return _round(float(obj), 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _build_prediction_df(holdout_days: int = 30) -> Dict[str, Any]:
    manifest = lock._load_manifest()
    seg_cfgs = dict(manifest.get("segments") or {})

    rows: List[pd.DataFrame] = []
    coverage: Dict[str, Any] = {}
    for seg in SEGMENTS:
        pack = lock._prepare_segment_df(seg, holdout_days=holdout_days)
        pred = lock._predict_segment(
            pack["df"],
            seg_cfg=seg_cfgs.get(seg) or {},
            fallback_feature_cols=pack["old_feature_cols"],
        )
        rows.append(pred)
        coverage[seg] = {
            "rows": int(pack["rows"]),
            "symbols": int(len(pack["symbols"])),
            "dates": int(len(pack["dates"])),
            "holdout_dates": list(pack["holdout_dates"]),
        }
    full = pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()
    return {"manifest": manifest, "full": full, "coverage": coverage}


def _apply_locked_gate(df: pd.DataFrame, manifest: Dict[str, Any]) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out_parts: List[pd.DataFrame] = []
    segs = dict(manifest.get("segments") or {})
    for seg in SEGMENTS:
        sub = df[df["segment_key"] == seg].copy()
        th = dict((segs.get(seg) or {}).get("segment_thresholds") or {})
        d = float(th.get("direction", 0.5) or 0.5)
        s = float(th.get("spike", 0.5) or 0.5)
        g = float(th.get("min_gain", 0.0) or 0.0)
        rr = float(th.get("rr_ratio", 0.0) or 0.0)
        # Note: score threshold is not directly available in this holdout frame.
        mask = (
            (pd.to_numeric(sub["direction_prob"], errors="coerce").fillna(0.0) >= d)
            & (pd.to_numeric(sub["spike_prob"], errors="coerce").fillna(0.0) >= s)
            & (pd.to_numeric(sub["gain_pred"], errors="coerce").fillna(0.0) >= g)
            & (pd.to_numeric(sub["rr_ratio"], errors="coerce").fillna(0.0) >= rr)
        )
        out_parts.append(sub.loc[mask].copy())
    if not out_parts:
        return pd.DataFrame()
    out = pd.concat(out_parts, axis=0, ignore_index=True)
    # ret_fwd_pct is already in percent units in this project pipeline.
    out["ret_pct"] = pd.to_numeric(out["ret_fwd_pct"], errors="coerce").fillna(0.0)
    out["pred_gain"] = pd.to_numeric(out["gain_pred"], errors="coerce").fillna(0.0)
    out["pred_stop_abs"] = np.abs(pd.to_numeric(out["stop_pred"], errors="coerce").fillna(0.0))
    return out


def _eval_target(ret: np.ndarray, tgt: np.ndarray, stop_abs: np.ndarray) -> Dict[str, Any]:
    n = int(ret.shape[0])
    if n <= 0:
        return {
            "rows": 0,
            "target_mean": 0.0,
            "hit_rate": 0.0,
            "win_rate": 0.0,
            "loss_rate": 0.0,
            "avg_pnl": 0.0,
            "median_pnl": 0.0,
            "p10_pnl": 0.0,
            "p90_pnl": 0.0,
            "capture_ratio_positive": 0.0,
        }
    tgt = np.maximum(tgt, 0.1)
    stop_abs = np.maximum(stop_abs, 0.1)
    hit = ret >= tgt
    pnl = np.where(hit, tgt, np.maximum(ret, -stop_abs))
    pos = ret[ret > 0.0]
    if pos.size > 0:
        cap_pos = np.minimum(pos, tgt[ret > 0.0])
        cap_ratio = float(cap_pos.mean() / (pos.mean() + 1e-9))
    else:
        cap_ratio = 0.0
    return {
        "rows": n,
        "target_mean": float(np.mean(tgt)),
        "hit_rate": float(np.mean(hit)),
        "win_rate": float(np.mean(pnl > 0.0)),
        "loss_rate": float(np.mean(pnl < 0.0)),
        "avg_pnl": float(np.mean(pnl)),
        "median_pnl": float(np.median(pnl)),
        "p10_pnl": float(np.quantile(pnl, 0.10)),
        "p90_pnl": float(np.quantile(pnl, 0.90)),
        "capture_ratio_positive": cap_ratio,
    }


def _fixed_sweep(df: pd.DataFrame) -> List[Dict[str, Any]]:
    ret = df["ret_pct"].to_numpy(dtype=np.float64)
    stop_abs = np.clip(df["pred_stop_abs"].to_numpy(dtype=np.float64), 0.75, 15.0)
    rows: List[Dict[str, Any]] = []
    for t in np.arange(2.0, 12.01, 0.5):
        tgt = np.full_like(ret, fill_value=float(t), dtype=np.float64)
        m = _eval_target(ret, tgt, stop_abs)
        m["mode"] = "fixed"
        m["target_pct"] = float(t)
        rows.append(m)
    rows.sort(
        key=lambda x: (
            float(x.get("avg_pnl", 0.0)),
            float(x.get("hit_rate", 0.0)),
            float(x.get("capture_ratio_positive", 0.0)),
        ),
        reverse=True,
    )
    return rows


def _dynamic_sweep(df: pd.DataFrame) -> List[Dict[str, Any]]:
    ret = df["ret_pct"].to_numpy(dtype=np.float64)
    gain = np.clip(df["pred_gain"].to_numpy(dtype=np.float64), 0.0, 300.0)
    stop_abs = np.clip(df["pred_stop_abs"].to_numpy(dtype=np.float64), 0.75, 15.0)
    rows: List[Dict[str, Any]] = []
    alphas = np.arange(0.45, 1.06, 0.05)
    floors = [2.0, 2.5, 3.0, 3.5]
    caps = [6.0, 8.0, 10.0, 12.0]
    stop_mults = [0.9, 1.0, 1.15]
    for a, floor, cap, sm in itertools.product(alphas, floors, caps, stop_mults):
        tgt = np.clip(a * gain, floor, cap)
        stp = np.clip(stop_abs * sm, 0.75, 15.0)
        m = _eval_target(ret, tgt, stp)
        m.update(
            {
                "mode": "dynamic_gain_based",
                "alpha": float(a),
                "floor": float(floor),
                "cap": float(cap),
                "stop_mult": float(sm),
            }
        )
        rows.append(m)
    rows.sort(
        key=lambda x: (
            float(x.get("avg_pnl", 0.0)),
            float(x.get("hit_rate", 0.0)),
            float(x.get("capture_ratio_positive", 0.0)),
        ),
        reverse=True,
    )
    return rows


def _pick_profile(cands: List[Dict[str, Any]], min_hit: float, min_win: float) -> Dict[str, Any]:
    valid = [
        c
        for c in cands
        if float(c.get("hit_rate", 0.0)) >= float(min_hit)
        and float(c.get("win_rate", 0.0)) >= float(min_win)
    ]
    if not valid:
        valid = list(cands)
    valid.sort(
        key=lambda x: (
            float(x.get("avg_pnl", 0.0)),
            float(x.get("hit_rate", 0.0)),
            float(x.get("capture_ratio_positive", 0.0)),
        ),
        reverse=True,
    )
    return valid[0] if valid else {}


def _pick_safe(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    pool = [c for c in cands if float(c.get("win_rate", 0.0)) >= 0.85]
    if not pool:
        pool = list(cands)
    pool.sort(
        key=lambda x: (
            float(x.get("hit_rate", 0.0)),
            float(x.get("avg_pnl", 0.0)),
            float(x.get("capture_ratio_positive", 0.0)),
        ),
        reverse=True,
    )
    return pool[0] if pool else {}


def _segment_pick(df: pd.DataFrame, min_hit: float = 0.58) -> Dict[str, Any]:
    if df.empty:
        return {}
    fixed = _fixed_sweep(df)
    dyn = _dynamic_sweep(df)
    best_fixed = _pick_profile(fixed, min_hit=min_hit, min_win=0.52)
    best_dyn = _pick_profile(dyn, min_hit=min_hit, min_win=0.52)
    best_mode = best_dyn
    if float((best_fixed or {}).get("avg_pnl", -1e9)) > float((best_dyn or {}).get("avg_pnl", -1e9)):
        best_mode = best_fixed
    return {
        "best_mode": best_mode,
        "best_fixed": best_fixed,
        "best_dynamic": best_dyn,
    }


def _ret_summary(ret: np.ndarray) -> Dict[str, Any]:
    if ret.size <= 0:
        return {}
    pos = ret[ret > 0]
    neg = ret[ret <= 0]
    return {
        "rows": int(ret.size),
        "mean": float(np.mean(ret)),
        "median": float(np.median(ret)),
        "p25": float(np.quantile(ret, 0.25)),
        "p75": float(np.quantile(ret, 0.75)),
        "p90": float(np.quantile(ret, 0.90)),
        "positive_rate": float(np.mean(ret > 0)),
        "positive_mean": float(np.mean(pos)) if pos.size else 0.0,
        "negative_mean": float(np.mean(neg)) if neg.size else 0.0,
    }


def _formula_examples(alpha: float, floor: float, cap: float) -> List[Dict[str, Any]]:
    samples = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
    out = []
    for g in samples:
        t = min(cap, max(floor, alpha * g))
        out.append({"pred_gain_pct": g, "target_pct": _round(t, 4)})
    return out


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Shadow Target Take-Profit Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Holdout days: `{report.get('holdout_days')}`")
    lines.append(f"- Allowed signals: `{(report.get('allowed') or {}).get('total', 0)}`")
    lines.append("")
    lines.append("## Gate Used")
    g = report.get("gate_used") or {}
    lines.append(
        f"- direction `{g.get('direction')}` | spike `{g.get('spike')}` | min_gain `{g.get('min_gain')}` | rr `{g.get('rr_ratio')}`"
    )
    lines.append("- Note: score-threshold unavailable in this holdout frame; target study uses deployed hard 15m gate core.")
    lines.append("")
    lines.append("## Return Snapshot (Allowed Only)")
    rs = report.get("allowed_return_summary") or {}
    lines.append(
        f"- mean `{_round(rs.get('mean'),4)}` | median `{_round(rs.get('median'),4)}` | p25 `{_round(rs.get('p25'),4)}` | p75 `{_round(rs.get('p75'),4)}` | positive_rate `{_round(rs.get('positive_rate'),4)}`"
    )
    lines.append("")
    lines.append("## Recommended Profiles")
    for k in ("safe", "balanced", "aggressive"):
        p = (report.get("recommended_profiles") or {}).get(k) or {}
        if not p:
            continue
        mode = str(p.get("mode", ""))
        if mode == "fixed":
            lines.append(
                f"- `{k}`: FIXED TGT `{_round(p.get('target_pct'),3)}%` | hit `{_round(p.get('hit_rate'),4)}` | avg_pnl `{_round(p.get('avg_pnl'),4)}`"
            )
        else:
            lines.append(
                f"- `{k}`: DYNAMIC `clip({_round(p.get('alpha'),3)} * pred_gain, {_round(p.get('floor'),2)}, {_round(p.get('cap'),2)})` | hit `{_round(p.get('hit_rate'),4)}` | avg_pnl `{_round(p.get('avg_pnl'),4)}`"
            )
    lines.append("")
    lines.append("## Balanced Formula")
    bf = report.get("balanced_formula") or {}
    lines.append(
        f"- `target_pct = clip({bf.get('alpha')} * pred_gain_pct, {bf.get('floor')}, {bf.get('cap')})`"
    )
    lines.append(f"- stop scaling: `pred_stop_abs * {bf.get('stop_mult')}` (clipped 0.75% to 15%)")
    ex = bf.get("examples") or []
    if ex:
        lines.append("- examples:")
        for e in ex:
            lines.append(f"  - pred_gain `{e.get('pred_gain_pct')}%` -> target `{e.get('target_pct')}%`")
    lines.append("")
    lines.append("## Segment Best")
    for seg, m in (report.get("segment_recommendations") or {}).items():
        bm = (m or {}).get("best_mode") or {}
        if not bm:
            continue
        if bm.get("mode") == "fixed":
            desc = f"fixed { _round(bm.get('target_pct'),3) }%"
        else:
            desc = f"dynamic alpha={_round(bm.get('alpha'),3)} floor={_round(bm.get('floor'),2)} cap={_round(bm.get('cap'),2)}"
        lines.append(
            f"- `{seg}`: {desc} | hit `{_round(bm.get('hit_rate'),4)}` | avg_pnl `{_round(bm.get('avg_pnl'),4)}`"
        )
    lines.append("")
    lines.append("## Verdict")
    for v in report.get("verdict", []):
        lines.append(f"- {v}")
    return "\n".join(lines)


def main() -> int:
    pack = _build_prediction_df(holdout_days=30)
    manifest = pack["manifest"]
    full = pack["full"]
    coverage = pack["coverage"]
    if full.empty:
        raise RuntimeError("No holdout predictions available for target research.")

    allowed = _apply_locked_gate(full, manifest)
    if allowed.empty:
        raise RuntimeError("No allowed signals after locked gate; target research cannot proceed.")

    seg0 = (manifest.get("segments") or {}).get("INTRADAY_INDEX_15M", {})
    th0 = dict(seg0.get("segment_thresholds") or {})
    gate_used = {
        "direction": float(th0.get("direction", 0.0) or 0.0),
        "spike": float(th0.get("spike", 0.0) or 0.0),
        "min_gain": float(th0.get("min_gain", 0.0) or 0.0),
        "rr_ratio": float(th0.get("rr_ratio", 0.0) or 0.0),
        "score": float(th0.get("score", 0.0) or 0.0),
    }

    fixed_all = _fixed_sweep(allowed)
    dyn_all = _dynamic_sweep(allowed)
    all_cands = list(dyn_all) + list(fixed_all)

    safe = _pick_safe(all_cands)
    balanced = _pick_profile(all_cands, min_hit=0.60, min_win=0.58)
    aggressive = _pick_profile(all_cands, min_hit=0.50, min_win=0.52)

    if not balanced:
        balanced = dyn_all[0] if dyn_all else (fixed_all[0] if fixed_all else {})

    if balanced.get("mode") == "dynamic_gain_based":
        bf = {
            "alpha": _round(balanced.get("alpha"), 4),
            "floor": _round(balanced.get("floor"), 4),
            "cap": _round(balanced.get("cap"), 4),
            "stop_mult": _round(balanced.get("stop_mult"), 4),
            "examples": _formula_examples(
                float(balanced.get("alpha", 0.7)),
                float(balanced.get("floor", 2.5)),
                float(balanced.get("cap", 8.0)),
            ),
        }
    else:
        t = float(balanced.get("target_pct", 3.0) or 3.0)
        bf = {
            "alpha": None,
            "floor": _round(t, 4),
            "cap": _round(t, 4),
            "stop_mult": 1.0,
            "examples": [{"pred_gain_pct": g, "target_pct": _round(t, 4)} for g in [3.0, 5.0, 8.0, 12.0]],
        }

    seg_reco: Dict[str, Any] = {}
    for seg in SEGMENTS:
        seg_reco[seg] = _segment_pick(allowed[allowed["segment_key"] == seg].copy(), min_hit=0.58)

    allowed_split = {}
    for seg in SEGMENTS:
        sub = allowed[allowed["segment_key"] == seg]
        ret = sub["ret_pct"].to_numpy(dtype=np.float64)
        allowed_split[seg] = {
            "rows": int(len(sub)),
            "return_summary": _ret_summary(ret),
        }

    top_fixed = fixed_all[0] if fixed_all else {}
    top_dyn = dyn_all[0] if dyn_all else {}
    if float(top_fixed.get("avg_pnl", -1e9)) > float(top_dyn.get("avg_pnl", -1e9)) * 1.05:
        v1 = "Fixed high target gives max average capture, but hit-rate drops materially."
    else:
        v1 = "Dynamic target from model gain prediction gives strong avg capture with better consistency."

    report = {
        "generated_at": _now_iso(),
        "task": "Shadow TGT calculation research for max capture using locked 1m+15m+EOD stack gate",
        "holdout_days": 30,
        "coverage": coverage,
        "gate_used": gate_used,
        "allowed": {
            "total": int(len(allowed)),
            "index": int((allowed["segment_key"] == "INTRADAY_INDEX_15M").sum()),
            "stocks": int((allowed["segment_key"] == "INTRADAY_STOCKS_15M").sum()),
        },
        "allowed_return_summary": _ret_summary(allowed["ret_pct"].to_numpy(dtype=np.float64)),
        "allowed_split": allowed_split,
        "top10_fixed": fixed_all[:10],
        "top10_dynamic": dyn_all[:10],
        "recommended_profiles": {
            "safe": safe,
            "balanced": balanced,
            "aggressive": aggressive,
        },
        "balanced_formula": bf,
        "segment_recommendations": seg_reco,
        "verdict": [
            v1,
            "Balanced profile should be used as default; safe/aggressive can be selected by session regime.",
            "Use same model for shadow index + shadow stocks, but keep segment-specific target profile overrides if needed.",
        ],
        "notes": [
            "Score-threshold was not directly available in this holdout frame; research used hard deployed 15m gate core.",
            "ret_fwd_pct is horizon-end return proxy; pathwise target-first/stop-first sequencing is not modeled here.",
        ],
    }

    ts = _now_ts()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    json_path = LOG_DIR / f"sandbox_shadow_target_takeprofit_research_{ts}.json"
    md_path = LOG_DIR / f"sandbox_shadow_target_takeprofit_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_shadow_target_takeprofit_research_latest.json"
    latest_md = LOG_DIR / "sandbox_shadow_target_takeprofit_research_latest.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report), f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_to_md(report))
    with open(latest_json, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report), f, indent=2)
    with open(latest_md, "w", encoding="utf-8") as f:
        f.write(_to_md(report))

    print(f"[ok] wrote {json_path}")
    print(f"[ok] wrote {md_path}")
    print(f"[ok] wrote {latest_json}")
    print(f"[ok] wrote {latest_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
