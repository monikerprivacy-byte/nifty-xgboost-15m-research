#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from analyze_operator_clean_hybrid_policy_ablation import evaluate_accept_policy
from analyze_operator_clean_soft_risk_tiers import add_soft_risk_tiers, resolve_holdout_dates
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import TARGET_LADDER, target_mae_col, target_minutes_col


SIDE_ORDER = ("CE", "PE")
TIER_ORDER = ("A_PLUS", "A", "NORMAL", "CAUTION", "DANGER")
SIDE_SCENARIOS: dict[str, tuple[str, ...]] = {
    "lane_a_all": TIER_ORDER,
    "a_plus_only": ("A_PLUS",),
    "a_or_better": ("A_PLUS", "A"),
    "avoid_danger": ("A_PLUS", "A", "NORMAL", "CAUTION"),
    "avoid_caution_danger": ("A_PLUS", "A", "NORMAL"),
}


def _normalize_dates(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            continue
        out.append(str(ts.date()))
    return sorted(set(out))


def _subset(frame: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    return frame.loc[frame["session_date"].astype(str).isin(dates)].copy().reset_index(drop=True)


def _metrics(frame: pd.DataFrame, accept_mask: np.ndarray | None = None) -> dict[str, Any]:
    frame = frame.copy()
    # Unit frames and older compact exports can omit path columns; the shared
    # evaluator expects the columns but treats all-null values as path unknown.
    for col in ("ce_option_max_next_n", "pe_option_max_next_n"):
        if col not in frame.columns:
            frame[col] = np.nan
    for side in ("ce", "pe"):
        for tag, _ in TARGET_LADDER:
            for col in (target_minutes_col(side, tag), target_mae_col(side, tag)):
                if col not in frame.columns:
                    frame[col] = np.nan
    if accept_mask is None:
        accept_mask = np.ones(len(frame), dtype=bool)
    return evaluate_accept_policy(frame.reset_index(drop=True), np.asarray(accept_mask, dtype=bool))


def _delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    keys = [
        "decisive_accuracy",
        "balanced_accuracy_side",
        "wrong_pe_when_actual_ce",
        "wrong_ce_when_actual_pe",
        "median_minutes_to_1p5x_hit",
        "median_minutes_to_2p0x_hit",
        "median_mae_before_1p5x_hit",
        "median_mae_before_2p0x_hit",
        *[f"chosen_hit_rate_{tag}" for tag, _ in TARGET_LADDER],
    ]
    out: dict[str, float | None] = {}
    for key in keys:
        c = candidate.get(key)
        b = baseline.get(key)
        out[key] = None if c is None or b is None else float(c) - float(b)
    return out


def _missed_counts(metrics: dict[str, Any]) -> dict[str, int]:
    return {tag: int(metrics.get(f"abstained_hit_count_{tag}") or 0) for tag, _ in TARGET_LADDER}


def _capture_rates(metrics: dict[str, Any]) -> dict[str, Any]:
    return {tag: metrics.get(f"capture_rate_vs_lane_a_{tag}") for tag, _ in TARGET_LADDER}


def side_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    f = add_soft_risk_tiers(frame)
    out: dict[str, Any] = {}
    total = max(len(f), 1)
    for side in SIDE_ORDER:
        side_mask = f["policy_lane_a_side"].astype(str).eq(side)
        side_frame = f.loc[side_mask]
        out[side] = {
            "rows": int(len(side_frame)),
            "share": float(len(side_frame) / total),
            "tier_counts": {
                tier: int(side_frame["soft_risk_tier"].astype(str).eq(tier).sum())
                for tier in TIER_ORDER
            },
        }
    return out


def side_tier_breakdown(frame: pd.DataFrame) -> dict[str, Any]:
    f = add_soft_risk_tiers(frame)
    out: dict[str, Any] = {}
    total_rows = max(len(f), 1)
    for side in SIDE_ORDER:
        side_frame = f.loc[f["policy_lane_a_side"].astype(str).eq(side)].copy().reset_index(drop=True)
        baseline = _metrics(side_frame)
        tiers: dict[str, Any] = {}
        for tier in TIER_ORDER:
            tier_frame = side_frame.loc[side_frame["soft_risk_tier"].astype(str).eq(tier)].copy().reset_index(drop=True)
            metrics = _metrics(tier_frame)
            metrics.update(
                {
                    "tier_rows": int(len(tier_frame)),
                    "tier_share_within_side": float(len(tier_frame) / len(side_frame)) if len(side_frame) else 0.0,
                    "tier_share_total": float(len(tier_frame) / total_rows),
                    "delta_vs_side_baseline": _delta(metrics, baseline),
                }
            )
            tiers[tier] = metrics
        out[side] = {
            "baseline": baseline,
            "tiers": tiers,
        }
    return out


def side_tier_scenarios(frame: pd.DataFrame) -> dict[str, Any]:
    f = add_soft_risk_tiers(frame)
    out: dict[str, Any] = {}
    for side in SIDE_ORDER:
        side_frame = f.loc[f["policy_lane_a_side"].astype(str).eq(side)].copy().reset_index(drop=True)
        side_out: dict[str, Any] = {}
        for name, accepted_tiers in SIDE_SCENARIOS.items():
            accept = side_frame["soft_risk_tier"].astype(str).isin(set(accepted_tiers)).to_numpy(dtype=bool)
            metrics = _metrics(side_frame, accept)
            side_out[name] = {
                "accepted_tiers": list(accepted_tiers),
                "metrics": metrics,
                "missed_winners_by_target": _missed_counts(metrics),
                "capture_rate_by_target": _capture_rates(metrics),
            }
        out[side] = side_out
    return out


def side_asymmetry(breakdown: dict[str, Any]) -> dict[str, Any]:
    def val(side: str, path: tuple[str, ...]) -> Any:
        cur: Any = breakdown.get(side, {})
        for key in path:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(key)
        return cur

    keys = [
        "chosen_hit_rate_1p2x",
        "chosen_hit_rate_1p3x",
        "chosen_hit_rate_1p5x",
        "chosen_hit_rate_1p7x",
        "chosen_hit_rate_2p0x",
        "decisive_accuracy",
        "median_mae_before_1p5x_hit",
    ]
    out: dict[str, Any] = {"baseline_ce_minus_pe": {}, "a_plus_ce_minus_pe": {}, "caution_ce_minus_pe": {}}
    for key in keys:
        ce_base = val("CE", ("baseline", key))
        pe_base = val("PE", ("baseline", key))
        ce_aplus = val("CE", ("tiers", "A_PLUS", key))
        pe_aplus = val("PE", ("tiers", "A_PLUS", key))
        ce_caution = val("CE", ("tiers", "CAUTION", key))
        pe_caution = val("PE", ("tiers", "CAUTION", key))
        out["baseline_ce_minus_pe"][key] = None if ce_base is None or pe_base is None else float(ce_base) - float(pe_base)
        out["a_plus_ce_minus_pe"][key] = None if ce_aplus is None or pe_aplus is None else float(ce_aplus) - float(pe_aplus)
        out["caution_ce_minus_pe"][key] = None if ce_caution is None or pe_caution is None else float(ce_caution) - float(pe_caution)
    return out


def verdict_from_holdout(
    *,
    holdout_breakdown: dict[str, Any],
    holdout_scenarios: dict[str, Any],
    min_side_rows: int,
) -> dict[str, Any]:
    side_notes: dict[str, Any] = {}
    for side in SIDE_ORDER:
        base = holdout_breakdown.get(side, {}).get("baseline", {})
        a_plus = holdout_breakdown.get(side, {}).get("tiers", {}).get("A_PLUS", {})
        caution = holdout_breakdown.get(side, {}).get("tiers", {}).get("CAUTION", {})
        avoid_caution = holdout_scenarios.get(side, {}).get("avoid_caution_danger", {}).get("missed_winners_by_target", {})
        side_rows = int(base.get("rows") or base.get("accepted_rows") or 0)
        a_plus_rows = int(a_plus.get("tier_rows") or 0)
        caution_rows = int(caution.get("tier_rows") or 0)
        a_plus_lift = a_plus.get("delta_vs_side_baseline", {}).get("chosen_hit_rate_1p5x")
        caution_delta = caution.get("delta_vs_side_baseline", {}).get("chosen_hit_rate_1p5x")
        side_notes[side] = {
            "side_rows": side_rows,
            "a_plus_rows": a_plus_rows,
            "caution_rows": caution_rows,
            "a_plus_1p5x_lift_vs_side_baseline": a_plus_lift,
            "caution_1p5x_delta_vs_side_baseline": caution_delta,
            "avoid_caution_danger_missed_winners": avoid_caution,
            "a_plus_has_min_rows": bool(a_plus_rows >= int(min_side_rows)),
            "caution_has_min_rows": bool(caution_rows >= int(min_side_rows)),
        }
    return {
        "advisory_only": True,
        "runtime_change_allowed": False,
        "model_promotion_allowed": False,
        "reason": "Side split is diagnostic. Hard tier blocks are not deployable unless side-specific winner preservation is proven.",
        "side_notes": side_notes,
    }


def _write_report(report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = out_dir / f"operator_clean_soft_risk_side_diagnostics_{ts}.json"
    out_md = out_dir / f"operator_clean_soft_risk_side_diagnostics_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Operator-Clean Soft Risk Side Diagnostics",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- rows: `{report['scope']['rows']}`",
        f"- holdout_rows: `{report['scope']['holdout_rows']}`",
        "",
        "## Verdict",
        json.dumps(report["verdict"], indent=2),
        "",
        "## Holdout Side Distribution",
        json.dumps(report["holdout_side_distribution"], indent=2),
        "",
        "## Holdout Side Asymmetry",
        json.dumps(report["holdout_side_asymmetry"], indent=2),
        "",
        "## Holdout Side Tier Breakdown",
        json.dumps(report["holdout_side_tier_breakdown"], indent=2),
        "",
        "## Holdout Side Tier Scenarios",
        json.dumps(report["holdout_side_tier_scenarios"], indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_json = out_dir / "operator_clean_soft_risk_side_diagnostics_latest.json"
    latest_md = out_dir / "operator_clean_soft_risk_side_diagnostics_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def main() -> int:
    ap = argparse.ArgumentParser(description="CE/PE side diagnostics for operator-clean soft risk tiers.")
    ap.add_argument("--compact-replay-parquet", default="artifacts/research/compact_replay/operator_clean_events_latest.parquet")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--holdout-sessions", type=int, default=26)
    ap.add_argument("--holdout-start-date", default=None)
    ap.add_argument("--holdout-end-date", default=None)
    ap.add_argument("--min-side-tier-rows", type=int, default=25)
    args = ap.parse_args()

    frame = load_compact_replay_events(
        args.compact_replay_parquet,
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
        horizon_bars=int(args.horizon_bars),
        ensure_sample_weights_present=False,
    )
    if frame.empty:
        raise RuntimeError("No rows available for side diagnostics.")
    frame = add_soft_risk_tiers(frame).reset_index(drop=True)
    calibration_dates, holdout_dates = resolve_holdout_dates(
        frame,
        holdout_sessions=int(args.holdout_sessions),
        holdout_start_date=args.holdout_start_date,
        holdout_end_date=args.holdout_end_date,
    )
    calibration = _subset(frame, calibration_dates)
    holdout = _subset(frame, holdout_dates)
    if holdout.empty:
        raise RuntimeError("Holdout split produced no rows.")

    calibration_breakdown = side_tier_breakdown(calibration)
    holdout_breakdown = side_tier_breakdown(holdout)
    holdout_scenarios = side_tier_scenarios(holdout)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "compact_replay_parquet": str(Path(str(args.compact_replay_parquet)).expanduser().resolve()),
            "start_date": str(args.start_date) if args.start_date else None,
            "end_date": str(args.end_date) if args.end_date else None,
            "symbols": [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()],
            "horizon_bars": int(args.horizon_bars),
            "rows": int(len(frame)),
            "session_count": int(len(_normalize_dates(frame["session_date"].unique()))),
            "calibration_dates": calibration_dates,
            "holdout_dates": holdout_dates,
            "calibration_rows": int(len(calibration)),
            "holdout_rows": int(len(holdout)),
            "min_side_tier_rows": int(args.min_side_tier_rows),
        },
        "verdict": verdict_from_holdout(
            holdout_breakdown=holdout_breakdown,
            holdout_scenarios=holdout_scenarios,
            min_side_rows=int(args.min_side_tier_rows),
        ),
        "calibration_side_distribution": side_distribution(calibration),
        "holdout_side_distribution": side_distribution(holdout),
        "calibration_side_tier_breakdown": calibration_breakdown,
        "holdout_side_tier_breakdown": holdout_breakdown,
        "calibration_side_tier_scenarios": side_tier_scenarios(calibration),
        "holdout_side_tier_scenarios": holdout_scenarios,
        "calibration_side_asymmetry": side_asymmetry(calibration_breakdown),
        "holdout_side_asymmetry": side_asymmetry(holdout_breakdown),
    }
    out_json, out_md = _write_report(report)
    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
