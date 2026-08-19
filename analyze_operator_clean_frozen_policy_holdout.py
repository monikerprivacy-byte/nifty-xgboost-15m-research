#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from analyze_operator_clean_hybrid_policy_ablation import (
    PolicyConfig,
    apply_policy,
    evaluate_accept_policy,
    policy_utility,
)
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import TARGET_LADDER, ensure_ladder_outcome_columns


def _normalize_dates(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            continue
        out.append(str(ts.date()))
    return sorted(set(out))


def frozen_candidate_policies() -> list[PolicyConfig]:
    return [
        PolicyConfig(name="lane_a_accept_all", kind="accept_all"),
        PolicyConfig(
            name="phase7_mild_margin_or_confirm",
            kind="margin_or_confirm",
            min_side_net_power=-0.15,
            min_side_net_over_trap=-0.50,
            max_trap=0.80,
            min_alignment=0.0,
            min_score_margin=3.0,
            conflict_mode="allow",
            min_confirmed_share=0.0,
        ),
        PolicyConfig(
            name="veto_negative_power",
            kind="veto",
            min_side_net_power=0.0,
            min_side_net_over_trap=-0.15,
            max_trap=0.80,
            conflict_mode="margin_override",
            conflict_margin_override=6.0,
        ),
        PolicyConfig(
            name="strict_confirm_clean_mtf",
            kind="confirm",
            min_side_net_power=0.0,
            min_side_net_over_trap=0.0,
            max_trap=0.65,
            min_alignment=0.6666,
            min_score_margin=0.0,
            conflict_mode="veto",
        ),
        PolicyConfig(
            name="strict_margin_or_clean_mtf",
            kind="margin_or_confirm",
            min_side_net_power=0.0,
            min_side_net_over_trap=0.0,
            max_trap=0.65,
            min_alignment=0.6666,
            min_score_margin=6.0,
            conflict_mode="veto",
        ),
    ]


def resolve_holdout_dates(
    frame: pd.DataFrame,
    *,
    holdout_sessions: int,
    holdout_start_date: str | None = None,
    holdout_end_date: str | None = None,
) -> tuple[list[str], list[str]]:
    dates = _normalize_dates(frame.get("session_date", pd.Series(dtype=object)).unique())
    if not dates:
        return [], []

    if holdout_start_date or holdout_end_date:
        start = pd.to_datetime(holdout_start_date or dates[0], errors="coerce")
        end = pd.to_datetime(holdout_end_date or dates[-1], errors="coerce")
        if pd.isna(start) or pd.isna(end):
            raise ValueError("invalid holdout start/end date")
        holdout = [d for d in dates if start.date() <= pd.to_datetime(d).date() <= end.date()]
    else:
        holdout = dates[-max(1, int(holdout_sessions)) :]
    holdout_set = set(holdout)
    calibration = [d for d in dates if d not in holdout_set and d < min(holdout, default="9999-99-99")]
    return calibration, holdout


def _subset(frame: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    return frame.loc[frame["session_date"].astype(str).isin(dates)].copy().reset_index(drop=True)


def _decisive_rows_1p5(frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    return int((frame["y_ce_1p5x"].astype(int) != frame["y_pe_1p5x"].astype(int)).sum())


def _target_keys(prefix: str) -> list[str]:
    return [f"{prefix}_{tag}" for tag, _ in TARGET_LADDER]


def policy_verdict(
    *,
    policy_metrics: dict[str, Any],
    lane_a_metrics: dict[str, Any],
    min_decisive_rows: int,
    holdout_decisive_rows: int,
) -> dict[str, Any]:
    capture_ok = True
    missed_ok = True
    capture: dict[str, Any] = {}
    missed: dict[str, Any] = {}
    for tag, _ in TARGET_LADDER:
        cap = policy_metrics.get(f"capture_rate_vs_lane_a_{tag}")
        miss_count = int(policy_metrics.get(f"abstained_hit_count_{tag}") or 0)
        capture[tag] = cap
        missed[tag] = miss_count
        if cap is not None and float(cap) < 1.0:
            capture_ok = False
        if miss_count > 0:
            missed_ok = False

    policy_acc = policy_metrics.get("decisive_accuracy")
    lane_acc = lane_a_metrics.get("decisive_accuracy")
    acc_ok = True if policy_acc is None or lane_acc is None else float(policy_acc) >= float(lane_acc)

    policy_mae = policy_metrics.get("median_mae_before_1p5x_hit")
    lane_mae = lane_a_metrics.get("median_mae_before_1p5x_hit")
    mae_ok = True if policy_mae is None or lane_mae is None else float(policy_mae) >= float(lane_mae)

    enough_rows = int(holdout_decisive_rows) >= int(min_decisive_rows)
    promotion_eligible = bool(enough_rows and capture_ok and missed_ok and acc_ok and mae_ok)
    return {
        "promotion_eligible": promotion_eligible,
        "enough_decisive_rows": enough_rows,
        "capture_ok_all_targets": capture_ok,
        "missed_winner_ok_all_targets": missed_ok,
        "decisive_accuracy_not_worse": acc_ok,
        "median_mae_1p5_not_worse": mae_ok,
        "capture_rate_by_target": capture,
        "missed_winners_by_target": missed,
    }


def evaluate_policies(frame: pd.DataFrame, policies: list[PolicyConfig], *, min_policy_coverage: float, min_policy_accepted_rows: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for policy in policies:
        accept = apply_policy(frame, policy)
        metrics = evaluate_accept_policy(frame, accept)
        out[policy.name] = {
            "policy": asdict(policy),
            "utility": policy_utility(
                metrics,
                min_coverage=float(min_policy_coverage),
                min_accepted_rows=int(min_policy_accepted_rows),
            ),
            "metrics": metrics,
        }
    return out


def _write_report(report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = out_dir / f"operator_clean_frozen_policy_holdout_{ts}.json"
    out_md = out_dir / f"operator_clean_frozen_policy_holdout_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Operator-Clean Frozen Policy Holdout",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- rows: `{report['scope']['rows']}`",
        f"- calibration_rows: `{report['scope']['calibration_rows']}`",
        f"- holdout_rows: `{report['scope']['holdout_rows']}`",
        f"- holdout_decisive_rows_1p5x: `{report['scope']['holdout_decisive_rows_1p5x']}`",
        "",
        "## Verdicts",
        json.dumps(report["holdout_verdicts"], indent=2),
        "",
        "## Holdout Metrics",
        json.dumps(report["holdout_metrics"], indent=2),
        "",
        "## Calibration Metrics",
        json.dumps(report["calibration_metrics"], indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_json = out_dir / "operator_clean_frozen_policy_holdout_latest.json"
    latest_md = out_dir / "operator_clean_frozen_policy_holdout_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate fixed operator-clean policies on a frozen holdout split.")
    ap.add_argument("--compact-replay-parquet", default="artifacts/research/compact_replay/operator_clean_events_latest.parquet")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--holdout-sessions", type=int, default=12)
    ap.add_argument("--holdout-start-date", default=None)
    ap.add_argument("--holdout-end-date", default=None)
    ap.add_argument("--min-holdout-decisive-rows", type=int, default=25)
    ap.add_argument("--min-policy-coverage", type=float, default=0.35)
    ap.add_argument("--min-policy-accepted-rows", type=int, default=25)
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
        raise RuntimeError("No rows available for frozen policy holdout.")
    frame = ensure_ladder_outcome_columns(frame).reset_index(drop=True)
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

    policies = frozen_candidate_policies()
    calibration_metrics = evaluate_policies(
        calibration,
        policies,
        min_policy_coverage=float(args.min_policy_coverage),
        min_policy_accepted_rows=int(args.min_policy_accepted_rows),
    )
    holdout_metrics = evaluate_policies(
        holdout,
        policies,
        min_policy_coverage=float(args.min_policy_coverage),
        min_policy_accepted_rows=int(args.min_policy_accepted_rows),
    )
    lane_a = holdout_metrics["lane_a_accept_all"]["metrics"]
    decisive_rows = _decisive_rows_1p5(holdout)
    verdicts = {
        name: policy_verdict(
            policy_metrics=payload["metrics"],
            lane_a_metrics=lane_a,
            min_decisive_rows=int(args.min_holdout_decisive_rows),
            holdout_decisive_rows=decisive_rows,
        )
        for name, payload in holdout_metrics.items()
    }
    utility_rank = sorted(
        (
            {
                "policy": name,
                "utility": float(payload["utility"]),
                "coverage": payload["metrics"].get("coverage"),
                **{key: payload["metrics"].get(key) for key in _target_keys("chosen_hit_rate")},
            }
            for name, payload in holdout_metrics.items()
        ),
        key=lambda item: item["utility"],
        reverse=True,
    )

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
            "holdout_decisive_rows_1p5x": int(decisive_rows),
            "min_holdout_decisive_rows": int(args.min_holdout_decisive_rows),
            "policy_count": int(len(policies)),
        },
        "utility_rank_holdout": utility_rank,
        "calibration_metrics": calibration_metrics,
        "holdout_metrics": holdout_metrics,
        "holdout_verdicts": verdicts,
    }
    out_json, out_md = _write_report(report)
    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
