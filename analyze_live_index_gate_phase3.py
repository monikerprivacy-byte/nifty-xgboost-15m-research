#!/usr/bin/env python3
"""
Research-only Phase 3 live index gate search on actual live-selected rows.

Purpose:
- study CE/PE imbalance on actual live-selected rows
- search interpretable time/freshness/quality gates
- identify the best next live-index gating candidate

No runtime or manifest changes are made here.
"""

from __future__ import annotations

import itertools
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import analyze_shadow_ultra_past_compare as past_compare
from analyze_live_index_actual_calibration import _load_actual_live_frame
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
TIME_BUCKET_LABELS = [label for label, _start, _end in past_compare.TIME_BUCKETS]
CONFIDENCE_THRESHOLDS = [35.0, 40.0, 45.0, 50.0, 55.0]
REFRESH_THRESHOLDS = [None, 0.0, 60.0, 300.0]
REFRESH_COUNT_THRESHOLDS = [None, 0, 1]
SIDE_MODES = ("ALL", "CE_ONLY", "PE_ONLY")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _time_subsets() -> List[Tuple[str, ...]]:
    out: List[Tuple[str, ...]] = []
    for r in range(1, len(TIME_BUCKET_LABELS) + 1):
        out.extend(tuple(x) for x in itertools.combinations(TIME_BUCKET_LABELS, r))
    return out


def _safe_num(v: Any) -> Optional[float]:
    try:
        fv = float(v)
    except Exception:
        return None
    if not math.isfinite(fv):
        return None
    return float(fv)


def _summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = int(len(records))
    out: Dict[str, Any] = {
        "trades": total,
        "success_1p5x": int(sum(1 for row in records if bool(row.get("hit_1p5x")))),
        "success_2p0x": int(sum(1 for row in records if bool(row.get("hit_2p0x")))),
    }
    if total > 0:
        out["success_rate_1p5x"] = roundish(out["success_1p5x"] / total)
        out["success_rate_2p0x"] = roundish(out["success_2p0x"] / total)
    for src, dst in (
        ("minutes_to_1p5x", "median_minutes_to_1p5x"),
        ("minutes_to_2p0x", "median_minutes_to_2p0x"),
        ("mae_before_1p5x_pct", "mae_before_1p5x_median_pct"),
        ("confidence_pct", "median_confidence_pct"),
        ("signal_refresh_age_sec", "median_signal_refresh_age_sec"),
        ("same_contract_refresh_count", "median_same_contract_refresh_count"),
    ):
        vals = sorted(
            float(row[src]) for row in records if row.get(src) is not None and math.isfinite(float(row[src]))
        )
        if vals:
            out[dst] = roundish(vals[len(vals) // 2])
    return jsonify(out)


def _slice_block(frame: pd.DataFrame, by_cols: Sequence[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if frame.empty:
        return out
    grouped = frame.groupby(list(by_cols), dropna=False)
    for key, sub in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        row: Dict[str, Any] = {str(col): (None if pd.isna(val) else val) for col, val in zip(by_cols, key)}
        row.update(_summary(sub.to_dict(orient="records")))
        out.append(jsonify(row))
    return sorted(out, key=lambda r: tuple(str(r.get(col)) for col in by_cols))


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy().reset_index(drop=True)
    out["signal_refresh_age_sec"] = pd.to_numeric(out["signal_refresh_age_sec"], errors="coerce")
    out["same_contract_refresh_count"] = pd.to_numeric(out["same_contract_refresh_count"], errors="coerce")
    out["confidence_pct"] = pd.to_numeric(out["confidence_pct"], errors="coerce")
    out["auto_quality_pass"] = out["auto_quality_pass"].fillna(False).astype(bool)
    out["contract_reality_known"] = out["contract_reality_grade"].fillna("").astype(str).str.strip().ne("")
    out["contract_buyer_cost_bad"] = out["contract_buyer_cost_tone"].fillna("").astype(str).str.lower().eq("bad")
    out["signal_refresh_bin"] = pd.cut(
        out["signal_refresh_age_sec"],
        bins=[-np.inf, 0.0, 60.0, 300.0, np.inf],
        labels=["<=0s", "0-60s", "60-300s", ">300s"],
    ).astype(str)
    return out


def _filter_candidate(frame: pd.DataFrame, candidate: Dict[str, Any]) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    mask &= frame["confidence_pct"] >= float(candidate["min_confidence_pct"])
    side_mode = str(candidate["side_mode"])
    if side_mode == "CE_ONLY":
        mask &= frame["option_type"].astype(str).eq("CE")
    elif side_mode == "PE_ONLY":
        mask &= frame["option_type"].astype(str).eq("PE")
    allowed_buckets = set(candidate["time_buckets"])
    mask &= frame["time_bucket"].astype(str).isin(list(allowed_buckets))
    max_refresh = candidate.get("max_signal_refresh_age_sec")
    if max_refresh is not None:
        age = pd.to_numeric(frame["signal_refresh_age_sec"], errors="coerce")
        mask &= age.notna() & (age <= float(max_refresh))
    max_refresh_count = candidate.get("max_same_contract_refresh_count")
    if max_refresh_count is not None:
        cnt = pd.to_numeric(frame["same_contract_refresh_count"], errors="coerce")
        mask &= cnt.notna() & (cnt <= int(max_refresh_count))
    if bool(candidate.get("require_auto_quality_pass")):
        mask &= frame["auto_quality_pass"].astype(bool)
    if bool(candidate.get("require_contract_reality_known")):
        mask &= frame["contract_reality_known"].astype(bool)
    return frame.loc[mask].copy().reset_index(drop=True)


def _candidate_name(candidate: Dict[str, Any]) -> str:
    parts = [
        f"conf>={int(candidate['min_confidence_pct'])}",
        str(candidate["side_mode"]),
        "tb=" + ",".join(candidate["time_buckets"]),
    ]
    if candidate.get("max_signal_refresh_age_sec") is not None:
        parts.append(f"refresh<={int(candidate['max_signal_refresh_age_sec'])}s")
    if candidate.get("max_same_contract_refresh_count") is not None:
        parts.append(f"same_refresh<={int(candidate['max_same_contract_refresh_count'])}")
    if bool(candidate.get("require_auto_quality_pass")):
        parts.append("auto_quality_pass")
    if bool(candidate.get("require_contract_reality_known")):
        parts.append("contract_reality_known")
    return " | ".join(parts)


def _rank_key(summary: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
    return (
        float(summary.get("success_rate_1p5x") or -1.0),
        float(summary.get("success_rate_2p0x") or -1.0),
        -float(summary.get("median_minutes_to_1p5x") or 10**9),
        float(summary.get("mae_before_1p5x_median_pct") or -10**9),
        int(summary.get("trades") or 0),
    )


def _stable_rank_key(fit_summary: Dict[str, Any], hold_summary: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
    fit_hit15 = float(fit_summary.get("success_rate_1p5x") or -1.0)
    hold_hit15 = float(hold_summary.get("success_rate_1p5x") or -1.0)
    fit_hit20 = float(fit_summary.get("success_rate_2p0x") or -1.0)
    hold_hit20 = float(hold_summary.get("success_rate_2p0x") or -1.0)
    fit_mins = float(fit_summary.get("median_minutes_to_1p5x") or 10**9)
    hold_mins = float(hold_summary.get("median_minutes_to_1p5x") or 10**9)
    fit_mae = float(fit_summary.get("mae_before_1p5x_median_pct") or -10**9)
    hold_mae = float(hold_summary.get("mae_before_1p5x_median_pct") or -10**9)
    fit_trades = int(fit_summary.get("trades") or 0)
    hold_trades = int(hold_summary.get("trades") or 0)
    return (
        min(fit_hit15, hold_hit15),
        min(fit_hit20, hold_hit20),
        -max(fit_mins, hold_mins),
        min(fit_mae, hold_mae),
        min(fit_trades, hold_trades),
    )


def _candidate_grid() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for min_conf in CONFIDENCE_THRESHOLDS:
        for side_mode in SIDE_MODES:
            for time_buckets in _time_subsets():
                for max_refresh in REFRESH_THRESHOLDS:
                        for max_same_refresh in REFRESH_COUNT_THRESHOLDS:
                            for require_quality in (False, True):
                                for require_reality in (False, True):
                                    rows.append(
                                        {
                                            "min_confidence_pct": float(min_conf),
                                            "side_mode": side_mode,
                                            "time_buckets": list(time_buckets),
                                            "max_signal_refresh_age_sec": max_refresh,
                                            "max_same_contract_refresh_count": max_same_refresh,
                                            "require_auto_quality_pass": bool(require_quality),
                                            "require_contract_reality_known": bool(require_reality),
                                        }
                                    )
    return rows


def _split_specs(all_dates: List[str]) -> List[Dict[str, Any]]:
    late_dates = [date for date in all_dates if date >= "2026-03-23"]
    latest3 = all_dates[-3:] if len(all_dates) >= 3 else []
    return [
        {
            "name": "forward_to_late_window",
            "fit_dates": [date for date in all_dates if date < "2026-03-23"],
            "test_dates": late_dates,
        },
        {
            "name": "forward_to_latest3",
            "fit_dates": all_dates[:-3],
            "test_dates": latest3,
        },
    ]


def _evaluate_split(name: str, fit_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Any]:
    fit_min_trades = max(25, int(round(len(fit_df) * 0.08)))
    test_min_trades = max(15, int(round(len(test_df) * 0.06)))
    baseline = {
        "fit": _summary(fit_df.to_dict(orient="records")),
        "test": _summary(test_df.to_dict(orient="records")),
    }
    rows: List[Dict[str, Any]] = []
    for candidate in _candidate_grid():
        fit_sel = _filter_candidate(fit_df, candidate)
        test_sel = _filter_candidate(test_df, candidate)
        fit_summary = _summary(fit_sel.to_dict(orient="records"))
        test_summary = _summary(test_sel.to_dict(orient="records"))
        if int(fit_summary.get("trades") or 0) < fit_min_trades:
            continue
        if int(test_summary.get("trades") or 0) < test_min_trades:
            continue
        rows.append(
            jsonify(
                {
                    "candidate": candidate,
                    "name": _candidate_name(candidate),
                    "fit_summary": fit_summary,
                    "test_summary": test_summary,
                    "fit_rank_key": list(_rank_key(fit_summary)),
                    "test_rank_key": list(_rank_key(test_summary)),
                    "stable_rank_key": list(_stable_rank_key(fit_summary, test_summary)),
                }
            )
        )
    by_fit = sorted(rows, key=lambda r: tuple(r["fit_rank_key"]), reverse=True)
    by_test = sorted(rows, key=lambda r: tuple(r["test_rank_key"]), reverse=True)
    by_stable = sorted(rows, key=lambda r: tuple(r["stable_rank_key"]), reverse=True)
    return jsonify(
        {
            "name": name,
            "fit_rows": int(len(fit_df)),
            "test_rows": int(len(test_df)),
            "fit_min_trades": int(fit_min_trades),
            "test_min_trades": int(test_min_trades),
            "baseline": baseline,
            "top_fit_candidates": by_fit[:12],
            "top_test_candidates": by_test[:12],
            "top_stable_candidates": by_stable[:12],
            "best_stable_candidate": by_stable[0] if by_stable else None,
        }
    )


def build_report() -> Dict[str, Any]:
    frame, coverage = _load_actual_live_frame()
    frame = _normalize_frame(frame)
    all_dates = sorted(frame["session_date"].astype(str).unique().tolist())
    late_df = frame.loc[frame["session_date"].astype(str) >= "2026-03-23"].copy().reset_index(drop=True)

    split_reports: Dict[str, Any] = {}
    for spec in _split_specs(all_dates):
        fit_dates = [date for date in spec["fit_dates"] if date in all_dates]
        test_dates = [date for date in spec["test_dates"] if date in all_dates]
        if not fit_dates or not test_dates:
            continue
        fit_df = frame.loc[frame["session_date"].isin(fit_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["session_date"].isin(test_dates)].copy().reset_index(drop=True)
        split_reports[spec["name"]] = _evaluate_split(spec["name"], fit_df, test_df)

    report = {
        "generated_at": _now_iso(),
        "task": "Phase 3 actual-live gate research for the deployed live index model.",
        "scope_notes": [
            "Only actual live-selected index rows are used.",
            "Gate search is restricted to interpretable slices: side, time bucket, confidence, signal freshness, same-contract refresh count, and auto-quality flag.",
            "Ranking uses buyer-first order: `1.5x` first, `2.0x` second, then time-to-hit, then MAE, then coverage.",
        ],
        "coverage": coverage,
        "all_dates": all_dates,
        "late_window_descriptives": {
            "overall": _summary(late_df.to_dict(orient="records")),
            "by_side": _slice_block(late_df, ["option_type"]),
            "by_time_bucket": _slice_block(late_df, ["time_bucket"]),
            "by_side_time_bucket": _slice_block(late_df, ["option_type", "time_bucket"]),
            "by_refresh_bin": _slice_block(late_df, ["signal_refresh_bin"]),
            "by_auto_quality_pass": _slice_block(late_df, ["auto_quality_pass"]),
            "by_contract_reality_known": _slice_block(late_df, ["contract_reality_known"]),
        },
        "splits": split_reports,
    }
    return jsonify(report)


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Index Gate Phase 3")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    lines.append("")
    lines.append("## Late Descriptives")
    overall = ((report.get("late_window_descriptives") or {}).get("overall")) or {}
    lines.append(
        f"- Late overall: trades=`{overall.get('trades')}` 1.5x=`{overall.get('success_rate_1p5x')}` "
        f"2.0x=`{overall.get('success_rate_2p0x')}` mins1.5=`{overall.get('median_minutes_to_1p5x')}` "
        f"mae1.5=`{overall.get('mae_before_1p5x_median_pct')}`"
    )
    for block_name in ("by_side", "by_time_bucket", "by_refresh_bin", "by_auto_quality_pass", "by_contract_reality_known"):
        lines.append(f"### {block_name}")
        for row in ((report.get("late_window_descriptives") or {}).get(block_name)) or []:
            tag = " ".join(f"{k}={row.get(k)}" for k in row.keys() if k not in {
                "trades", "success_1p5x", "success_2p0x", "success_rate_1p5x", "success_rate_2p0x",
                "median_minutes_to_1p5x", "median_minutes_to_2p0x", "mae_before_1p5x_median_pct",
                "median_confidence_pct", "median_signal_refresh_age_sec", "median_same_contract_refresh_count",
            })
            lines.append(
                f"- {tag}: trades=`{row.get('trades')}` 1.5x=`{row.get('success_rate_1p5x')}` "
                f"2.0x=`{row.get('success_rate_2p0x')}` mins1.5=`{row.get('median_minutes_to_1p5x')}` "
                f"mae1.5=`{row.get('mae_before_1p5x_median_pct')}`"
            )
        lines.append("")

    for split_name, payload in (report.get("splits") or {}).items():
        lines.append(f"## {split_name}")
        base = payload.get("baseline") or {}
        lines.append(
            f"- Baseline holdout: trades=`{((base.get('test') or {}).get('trades'))}` "
            f"1.5x=`{((base.get('test') or {}).get('success_rate_1p5x'))}` "
            f"2.0x=`{((base.get('test') or {}).get('success_rate_2p0x'))}` "
            f"mins1.5=`{((base.get('test') or {}).get('median_minutes_to_1p5x'))}` "
            f"mae1.5=`{((base.get('test') or {}).get('mae_before_1p5x_median_pct'))}`"
        )
        best = payload.get("best_stable_candidate") or {}
        hold = best.get("test_summary") or {}
        lines.append(
            f"- Best stable candidate: `{best.get('name')}` | trades=`{hold.get('trades')}` "
            f"1.5x=`{hold.get('success_rate_1p5x')}` 2.0x=`{hold.get('success_rate_2p0x')}` "
            f"mins1.5=`{hold.get('median_minutes_to_1p5x')}` mae1.5=`{hold.get('mae_before_1p5x_median_pct')}`"
        )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = _now_ts()
    out_json = LOGS_DIR / f"live_index_gate_phase3_{ts}.json"
    out_md = LOGS_DIR / f"live_index_gate_phase3_{ts}.md"
    latest_json = ARTIFACT_DIR / "live_index_gate_phase3_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
