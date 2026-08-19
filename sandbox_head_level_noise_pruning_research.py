#!/usr/bin/env python3
"""
Fresh head-level noise-pruning research.

What it does:
- Evaluates one-head swaps against base for each intraday segment.
- Uses rolling holdouts and hard gates to judge whether a head survives pruning.
- Pulls latest EOD head aggregates and applies the existing denoise rule there too.

Outputs:
- logs/head_level_noise_pruning_research_YYYYMMDD_HHMMSS.json
- logs/head_level_noise_pruning_research_YYYYMMDD_HHMMSS.md
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import sandbox_all_heads_denoised_compare as denoise_all
import sandbox_shadow_head_mix_rolling_compare as headmix


ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"

SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
HEADS = ("direction", "spike", "gain", "stop")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _stamp() -> str:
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


def _one_head_rows(seg: str, holdout: int) -> Dict[str, Any]:
    ds = headmix._segment_dataset_with_fallback(seg, holdout)
    packs = headmix._available_packs(seg)
    if not packs:
        raise RuntimeError(f"{seg}: no packs found")
    packs_by_name = {p.name: p for p in packs}

    base_combo = {h: "base" for h in HEADS}
    base_metrics = headmix._eval_combo(ds["test_df"], packs_by_name, base_combo)

    rows: List[Dict[str, Any]] = []
    for head in HEADS:
        for pack_name in packs_by_name:
            if pack_name == "base":
                continue
            combo = dict(base_combo)
            combo[head] = pack_name
            metrics = headmix._eval_combo(ds["test_df"], packs_by_name, combo)
            gates = headmix._hard_gates(metrics, base_metrics)
            objective = headmix._objective_vs_base(metrics, base_metrics)
            rows.append(
                {
                    "head": head,
                    "pack": pack_name,
                    "combo": combo,
                    "metrics": headmix._compact_metrics(metrics),
                    "gates": gates,
                    "objective": {k: _round(v) for k, v in objective.items()},
                    "thresholds_used": metrics.get("_thresholds_used"),
                }
            )
    return {
        "segment": seg,
        "holdout_days_requested": int(ds.get("_requested_holdout_days", holdout)),
        "holdout_days_effective": int(ds.get("_effective_holdout_days", holdout)),
        "holdout_fallback_applied": bool(ds.get("_fallback_applied", False)),
        "holdout_fallback_reason": ds.get("_fallback_reason"),
        "symbols": list(ds.get("symbols") or []),
        "rows": dict(ds.get("rows") or {}),
        "packs_available": list(packs_by_name.keys()),
        "baseline_metrics": headmix._compact_metrics(base_metrics),
        "one_head_rows": rows,
    }


def _aggregate_segment(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    holdouts_total = len(results)
    baseline_avg: Dict[str, float] = {}
    for key in (
        "class_score",
        "direction_balanced_accuracy",
        "spike_balanced_accuracy",
        "signal_rate",
        "big_move_capture_spike_recall",
        "gain_rmse",
        "stop_rmse",
        "combined_rmse",
    ):
        vals = [float((r.get("baseline_metrics") or {}).get(key, 0.0) or 0.0) for r in results]
        baseline_avg[key] = float(sum(vals) / len(vals)) if vals else 0.0

    out_heads: Dict[str, Any] = {}
    for head in HEADS:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for r in results:
            for row in (r.get("one_head_rows") or []):
                if str(row.get("head")) != head:
                    continue
                grouped.setdefault(str(row.get("pack")), []).append(
                    {
                        "holdout_days_requested": r.get("holdout_days_requested"),
                        "holdout_days_effective": r.get("holdout_days_effective"),
                        "metrics": row.get("metrics") or {},
                        "gates": row.get("gates") or {},
                        "objective": row.get("objective") or {},
                    }
                )

        candidate_rows: List[Dict[str, Any]] = []
        for pack_name, rows in grouped.items():
            pass_count = sum(1 for rr in rows if bool((rr.get("gates") or {}).get("pass_all", False)))
            avg_obj = {
                "score": _round(sum(float((rr.get("objective") or {}).get("score", 0.0) or 0.0) for rr in rows) / len(rows)),
                "class_delta": _round(sum(float((rr.get("objective") or {}).get("class_delta", 0.0) or 0.0) for rr in rows) / len(rows)),
                "capture_delta": _round(sum(float((rr.get("objective") or {}).get("capture_delta", 0.0) or 0.0) for rr in rows) / len(rows)),
                "rmse_improve_pct": _round(sum(float((rr.get("objective") or {}).get("rmse_improve_pct", 0.0) or 0.0) for rr in rows) / len(rows)),
                "signal_delta": _round(sum(float((rr.get("objective") or {}).get("signal_delta", 0.0) or 0.0) for rr in rows) / len(rows)),
            }
            avg_metrics = {
                "class_score": _round(sum(float((rr.get("metrics") or {}).get("class_score", 0.0) or 0.0) for rr in rows) / len(rows)),
                "direction_balanced_accuracy": _round(sum(float((rr.get("metrics") or {}).get("direction_balanced_accuracy", 0.0) or 0.0) for rr in rows) / len(rows)),
                "spike_balanced_accuracy": _round(sum(float((rr.get("metrics") or {}).get("spike_balanced_accuracy", 0.0) or 0.0) for rr in rows) / len(rows)),
                "signal_rate": _round(sum(float((rr.get("metrics") or {}).get("signal_rate", 0.0) or 0.0) for rr in rows) / len(rows)),
                "big_move_capture_spike_recall": _round(sum(float((rr.get("metrics") or {}).get("big_move_capture_spike_recall", 0.0) or 0.0) for rr in rows) / len(rows)),
                "gain_rmse": _round(sum(float((rr.get("metrics") or {}).get("gain_rmse", 0.0) or 0.0) for rr in rows) / len(rows)),
                "stop_rmse": _round(sum(float((rr.get("metrics") or {}).get("stop_rmse", 0.0) or 0.0) for rr in rows) / len(rows)),
                "combined_rmse": _round(sum(float((rr.get("metrics") or {}).get("combined_rmse", 0.0) or 0.0) for rr in rows) / len(rows)),
            }
            stable_prune_pass = bool(
                pass_count == holdouts_total
                and float(avg_obj["class_delta"] or 0.0) >= -1e-12
                and float(avg_obj["capture_delta"] or 0.0) >= -1e-12
                and float(avg_obj["rmse_improve_pct"] or 0.0) >= -1e-12
            )
            candidate_rows.append(
                {
                    "pack": pack_name,
                    "holdouts_pass": int(pass_count),
                    "holdouts_total": int(holdouts_total),
                    "stable_prune_pass": stable_prune_pass,
                    "avg_objective": avg_obj,
                    "avg_metrics": avg_metrics,
                    "per_holdout": rows,
                }
            )

        candidate_rows = sorted(
            candidate_rows,
            key=lambda x: (
                bool(x.get("stable_prune_pass")),
                int(x.get("holdouts_pass", 0)),
                float(((x.get("avg_objective") or {}).get("score")) or -1e9),
            ),
            reverse=True,
        )
        best_alt = candidate_rows[0] if candidate_rows else None
        recommended = {
            "pack": "base",
            "reason": "no alternative survived noise pruning",
        }
        if (
            best_alt
            and bool(best_alt.get("stable_prune_pass"))
            and float(((best_alt.get("avg_objective") or {}).get("score")) or 0.0) > 1e-12
        ):
            recommended = {
                "pack": str(best_alt.get("pack")),
                "reason": "stable pass across all holdouts with non-degrading hard gates",
            }
        out_heads[head] = {
            "baseline_avg_metrics": {k: _round(v) for k, v in baseline_avg.items()},
            "candidates": candidate_rows,
            "recommended": recommended,
        }
    return out_heads


def _load_eod_head_denoise() -> Dict[str, Any]:
    payload = denoise_all._load_json(denoise_all.EOD_HEAD)
    if not payload:
        return {}
    return denoise_all._denoise_eod_heads(payload)


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Head-Level Noise Pruning Research")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- Holdouts: `{', '.join(str(x) for x in report['holdouts'])}`")
    lines.append("")

    for seg_payload in report.get("intraday_segments") or []:
        seg = str(seg_payload.get("segment"))
        lines.append(f"## {seg}")
        lines.append("")
        lines.append(f"- Requested/effective holdouts: {[(r.get('holdout_days_requested'), r.get('holdout_days_effective')) for r in (seg_payload.get('raw_results') or [])]}")
        lines.append(f"- Packs: {', '.join(seg_payload.get('packs_available') or [])}")
        lines.append("")
        for head in HEADS:
            hp = ((seg_payload.get("head_summary") or {}).get(head) or {})
            rec = hp.get("recommended") or {}
            lines.append(f"### {head}")
            lines.append(f"- Recommended: `{rec.get('pack')}` | {rec.get('reason')}")
            candidates = hp.get("candidates") or []
            if not candidates:
                lines.append("- No non-base candidate")
                lines.append("")
                continue
            top = candidates[:3]
            for row in top:
                obj = row.get("avg_objective") or {}
                lines.append(
                    "- "
                    f"{row.get('pack')}: stable_pass={row.get('stable_prune_pass')}, "
                    f"holdouts={row.get('holdouts_pass')}/{row.get('holdouts_total')}, "
                    f"classΔ={obj.get('class_delta')}, captureΔ={obj.get('capture_delta')}, "
                    f"rmse%={obj.get('rmse_improve_pct')}, signalΔ={obj.get('signal_delta')}"
                )
            lines.append("")

    eod = report.get("eod_head_denoise") or {}
    if eod:
        lines.append("## EOD Latest Head Denoise")
        lines.append("")
        for seg, rows in eod.items():
            lines.append(f"### {seg}")
            for row in rows:
                lines.append(
                    "- "
                    f"{row.get('head')}: pass={row.get('denoise_pass')}, "
                    f"strict={row.get('strict_gate')}, relaxed={row.get('relaxed_gate')}, "
                    f"classΔ={row.get('avg_class_delta')}, rmse%={row.get('avg_combined_rmse_improve_pct')}"
                )
            lines.append("")

    lines.append("## Lock")
    lines.append("")
    lines.append("- Noise pruning keeps only heads that survive repeated holdouts without degrading class/capture/RMSE.")
    lines.append("- Heads failing stability stay on `base`; this is a prune, not a forced upgrade.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdouts", type=str, default="10,31,52")
    args = ap.parse_args()

    holdouts = [int(x) for x in str(args.holdouts).split(",") if str(x).strip()]
    holdouts = [h for h in holdouts if h > 0]
    if not holdouts:
        holdouts = [10, 31, 52]

    intraday_segments: List[Dict[str, Any]] = []
    for seg in SEGMENTS:
        raw_results = [_one_head_rows(seg, holdout) for holdout in holdouts]
        intraday_segments.append(
            {
                "segment": seg,
                "packs_available": list(raw_results[0].get("packs_available") or []),
                "raw_results": raw_results,
                "head_summary": _aggregate_segment(raw_results),
            }
        )

    report = {
        "generated_at": _now_iso(),
        "mode": "head_level_noise_pruning_research",
        "holdouts": [int(x) for x in holdouts],
        "intraday_segments": intraday_segments,
        "eod_head_denoise": _load_eod_head_denoise(),
    }

    LOGS.mkdir(parents=True, exist_ok=True)
    ts = _stamp()
    out_json = LOGS / f"head_level_noise_pruning_research_{ts}.json"
    out_md = LOGS / f"head_level_noise_pruning_research_{ts}.md"
    latest_json = LOGS / "head_level_noise_pruning_research_latest.json"
    latest_md = LOGS / "head_level_noise_pruning_research_latest.md"

    payload = json.dumps(report, indent=2, default=str)
    text = _build_markdown(report)
    out_json.write_text(payload, encoding="utf-8")
    out_md.write_text(text, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    latest_md.write_text(text, encoding="utf-8")
    print(str(out_json))


if __name__ == "__main__":
    main()
