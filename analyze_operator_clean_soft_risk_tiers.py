#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from analyze_operator_clean_hybrid_policy_ablation import (
    _lane_side_features,
    _safe_num,
    evaluate_accept_policy,
)
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import TARGET_LADDER, ensure_ladder_outcome_columns


@dataclass(frozen=True)
class ExtremeBlockerConfig:
    name: str
    min_risk_score: float = 70.0
    max_score_margin: float | None = None
    min_trap: float | None = None
    require_conflict: bool = False
    require_negative_power: bool = False
    danger_tier_only: bool = False
    high_power_trap_only: bool = False


def _clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(values.astype(float), 0.0, 1.0)


def _normalize_dates(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        ts = pd.to_datetime(value, errors="coerce")
        if pd.isna(ts):
            continue
        out.append(str(ts.date()))
    return sorted(set(out))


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
            raise ValueError("invalid holdout date")
        holdout = [d for d in dates if start.date() <= pd.to_datetime(d).date() <= end.date()]
    else:
        holdout = dates[-max(1, int(holdout_sessions)) :]
    first_holdout = min(holdout, default="9999-99-99")
    calibration = [d for d in dates if d < first_holdout]
    return calibration, holdout


def add_soft_risk_tiers(frame: pd.DataFrame) -> pd.DataFrame:
    f = _lane_side_features(ensure_ladder_outcome_columns(frame)).copy()

    side_power = _safe_num(f, "policy_side_net_power", 0.0).to_numpy(dtype=float)
    side_over_trap = _safe_num(f, "policy_side_net_over_trap", 0.0).to_numpy(dtype=float)
    trap = _safe_num(f, "policy_trap_max", 0.0).to_numpy(dtype=float)
    alignment = _safe_num(f, "policy_alignment", 0.0).to_numpy(dtype=float)
    confirmed = _safe_num(f, "policy_confirmed_share", 0.0).to_numpy(dtype=float)
    margin = _safe_num(f, "policy_score_margin", 0.0).to_numpy(dtype=float)
    conflict = f.get("policy_conflict", pd.Series(False, index=f.index)).astype(bool).to_numpy()
    high_power_trap = f.get("policy_high_power_high_trap", pd.Series(False, index=f.index)).astype(bool).to_numpy()

    neg_power_risk = _clip01((-side_power + 0.05) / 0.45)
    neg_over_risk = _clip01((-side_over_trap + 0.10) / 1.10)
    trap_risk = _clip01((trap - 0.45) / 0.45)
    low_align_risk = _clip01((0.75 - alignment) / 0.75)
    low_confirmed_risk = _clip01((0.65 - confirmed) / 0.65)
    low_margin_risk = _clip01((6.0 - margin) / 6.0)
    conflict_risk = conflict.astype(float)
    high_power_trap_risk = high_power_trap.astype(float)

    risk_score = 100.0 * (
        0.22 * neg_power_risk
        + 0.18 * neg_over_risk
        + 0.18 * trap_risk
        + 0.12 * low_align_risk
        + 0.08 * low_confirmed_risk
        + 0.08 * low_margin_risk
        + 0.10 * conflict_risk
        + 0.04 * high_power_trap_risk
    )

    a_plus = (
        (side_power >= 0.05)
        & (side_over_trap >= 0.0)
        & (trap <= 0.65)
        & (alignment >= 0.6666)
        & (confirmed >= 0.50)
        & ~conflict
        & ~high_power_trap
    )
    a_clean = (
        (side_power >= -0.05)
        & (side_over_trap >= -0.15)
        & (trap <= 0.80)
        & (alignment >= 0.3333)
        & ~high_power_trap
    )
    danger = (
        (risk_score >= 70.0)
        | high_power_trap
        | ((side_power < -0.20) & (trap >= 0.65) & conflict)
        | ((side_over_trap < -0.65) & (trap >= 0.75))
    )
    caution = (
        (risk_score >= 45.0)
        | conflict
        | (trap >= 0.75)
        | (side_power < -0.10)
        | (side_over_trap < -0.35)
    )

    tier = np.full(len(f), "NORMAL", dtype=object)
    tier[caution] = "CAUTION"
    tier[danger] = "DANGER"
    tier[a_clean & ~danger] = "A"
    tier[a_plus & ~danger] = "A_PLUS"

    f["soft_risk_score"] = risk_score
    f["soft_quality_score"] = 100.0 - risk_score
    f["soft_risk_tier"] = tier
    f["soft_a_plus_flag"] = tier == "A_PLUS"
    f["soft_danger_flag"] = tier == "DANGER"
    return f


def build_extreme_blocker_grid() -> list[ExtremeBlockerConfig]:
    configs: list[ExtremeBlockerConfig] = [
        ExtremeBlockerConfig(name="no_block", min_risk_score=999.0),
        ExtremeBlockerConfig(name="danger_tier_only", danger_tier_only=True),
        ExtremeBlockerConfig(name="high_power_trap_only", high_power_trap_only=True),
        ExtremeBlockerConfig(name="conflict_negative_power", min_risk_score=45.0, require_conflict=True, require_negative_power=True),
    ]
    for threshold in (60.0, 65.0, 70.0, 75.0, 80.0):
        configs.append(ExtremeBlockerConfig(name=f"risk_ge_{threshold:.0f}", min_risk_score=threshold))
        for margin in (3.0, 6.0, 9.0):
            configs.append(
                ExtremeBlockerConfig(
                    name=f"risk_ge_{threshold:.0f}_margin_le_{margin:.0f}",
                    min_risk_score=threshold,
                    max_score_margin=margin,
                )
            )
        for trap in (0.65, 0.75):
            configs.append(
                ExtremeBlockerConfig(
                    name=f"risk_ge_{threshold:.0f}_trap_ge_{trap:.2f}",
                    min_risk_score=threshold,
                    min_trap=trap,
                )
            )
    return configs


def blocker_mask(frame: pd.DataFrame, config: ExtremeBlockerConfig) -> np.ndarray:
    risk = _safe_num(frame, "soft_risk_score", 0.0).to_numpy(dtype=float)
    margin = _safe_num(frame, "policy_score_margin", 0.0).to_numpy(dtype=float)
    trap = _safe_num(frame, "policy_trap_max", 0.0).to_numpy(dtype=float)
    conflict = frame.get("policy_conflict", pd.Series(False, index=frame.index)).astype(bool).to_numpy()
    side_power = _safe_num(frame, "policy_side_net_power", 0.0).to_numpy(dtype=float)
    high_power_trap = frame.get("policy_high_power_high_trap", pd.Series(False, index=frame.index)).astype(bool).to_numpy()
    danger = frame.get("soft_danger_flag", pd.Series(False, index=frame.index)).astype(bool).to_numpy()

    if config.high_power_trap_only:
        block = high_power_trap
    elif config.danger_tier_only:
        block = danger
    else:
        block = risk >= float(config.min_risk_score)
    if config.max_score_margin is not None:
        block &= margin <= float(config.max_score_margin)
    if config.min_trap is not None:
        block &= trap >= float(config.min_trap)
    if config.require_conflict:
        block &= conflict
    if config.require_negative_power:
        block &= side_power < 0.0
    return np.asarray(block, dtype=bool)


def tier_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tier in ["A_PLUS", "A", "NORMAL", "CAUTION", "DANGER"]:
        mask = frame["soft_risk_tier"].astype(str).eq(tier).to_numpy()
        out[tier] = evaluate_accept_policy(frame, mask)
    return out


def _subset(frame: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    return frame.loc[frame["session_date"].astype(str).isin(dates)].copy().reset_index(drop=True)


def _missed_counts(metrics: dict[str, Any]) -> dict[str, int]:
    return {tag: int(metrics.get(f"abstained_hit_count_{tag}") or 0) for tag, _ in TARGET_LADDER}


def _capture_rates(metrics: dict[str, Any]) -> dict[str, Any]:
    return {tag: metrics.get(f"capture_rate_vs_lane_a_{tag}") for tag, _ in TARGET_LADDER}


def _winner_preserving(metrics: dict[str, Any], *, required_targets: Iterable[str]) -> bool:
    for tag in required_targets:
        if int(metrics.get(f"abstained_hit_count_{tag}") or 0) > 0:
            return False
    return True


def evaluate_blockers(frame: pd.DataFrame, configs: list[ExtremeBlockerConfig], *, required_targets: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for config in configs:
        block = blocker_mask(frame, config)
        accept = ~block
        metrics = evaluate_accept_policy(frame, accept)
        out[config.name] = {
            "config": asdict(config),
            "blocked_rows": int(block.sum()),
            "blocked_rate": float(block.mean()) if len(block) else 0.0,
            "winner_preserving_required_targets": _winner_preserving(metrics, required_targets=required_targets),
            "missed_winners_by_target": _missed_counts(metrics),
            "capture_rate_by_target": _capture_rates(metrics),
            "metrics": metrics,
        }
    return out


def rank_blockers(blockers: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, payload in blockers.items():
        metrics = payload["metrics"]
        rows.append(
            {
                "name": name,
                "winner_preserving": bool(payload["winner_preserving_required_targets"]),
                "blocked_rows": int(payload["blocked_rows"]),
                "blocked_rate": float(payload["blocked_rate"]),
                "decisive_accuracy": metrics.get("decisive_accuracy"),
                "mae_1p5": metrics.get("median_mae_before_1p5x_hit"),
                "hit_1p2x": metrics.get("chosen_hit_rate_1p2x"),
                "hit_1p3x": metrics.get("chosen_hit_rate_1p3x"),
                "hit_1p5x": metrics.get("chosen_hit_rate_1p5x"),
                "hit_1p7x": metrics.get("chosen_hit_rate_1p7x"),
                "hit_2p0x": metrics.get("chosen_hit_rate_2p0x"),
                "missed": payload["missed_winners_by_target"],
            }
        )
    rows.sort(
        key=lambda item: (
            item["winner_preserving"],
            item["blocked_rows"],
            float(item["decisive_accuracy"] or 0.0),
            float(item["hit_1p5x"] or 0.0),
        ),
        reverse=True,
    )
    return rows


def _write_report(report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = out_dir / f"operator_clean_soft_risk_tiers_{ts}.json"
    out_md = out_dir / f"operator_clean_soft_risk_tiers_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Operator-Clean Soft Risk Tiers",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- rows: `{report['scope']['rows']}`",
        f"- holdout_rows: `{report['scope']['holdout_rows']}`",
        f"- holdout_decisive_rows_1p5x: `{report['scope']['holdout_decisive_rows_1p5x']}`",
        "",
        "## Verdict",
        json.dumps(report["verdict"], indent=2),
        "",
        "## Holdout Tier Distribution",
        json.dumps(report["holdout_tier_distribution"], indent=2),
        "",
        "## Holdout Tier Metrics",
        json.dumps(report["holdout_tier_metrics"], indent=2),
        "",
        "## Holdout Blocker Rank",
        json.dumps(report["holdout_blocker_rank"], indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_json = out_dir / "operator_clean_soft_risk_tiers_latest.json"
    latest_md = out_dir / "operator_clean_soft_risk_tiers_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate MTF mechanics as soft risk tiers and winner-preserving extreme blockers.")
    ap.add_argument("--compact-replay-parquet", default="artifacts/research/compact_replay/operator_clean_events_latest.parquet")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--holdout-sessions", type=int, default=26)
    ap.add_argument("--holdout-start-date", default=None)
    ap.add_argument("--holdout-end-date", default=None)
    ap.add_argument("--required-targets", default="1p2x,1p3x,1p5x,1p7x,2p0x")
    ap.add_argument("--min-meaningful-blocked-rows", type=int, default=10)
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
        raise RuntimeError("No rows available for soft risk tier analysis.")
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

    required_targets = [s.strip() for s in str(args.required_targets).split(",") if s.strip()]
    configs = build_extreme_blocker_grid()
    calibration_blockers = evaluate_blockers(calibration, configs, required_targets=required_targets)
    holdout_blockers = evaluate_blockers(holdout, configs, required_targets=required_targets)
    holdout_rank = rank_blockers(holdout_blockers)
    calibration_rank = rank_blockers(calibration_blockers)
    deployable = [
        item
        for item in holdout_rank
        if item["winner_preserving"] and int(item["blocked_rows"]) >= int(args.min_meaningful_blocked_rows)
    ]
    holdout_decisive = int((holdout["y_ce_1p5x"].astype(int) != holdout["y_pe_1p5x"].astype(int)).sum())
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
            "holdout_decisive_rows_1p5x": holdout_decisive,
            "required_targets": required_targets,
        },
        "verdict": {
            "deployable_extreme_blocker_found": bool(deployable),
            "best_deployable_blocker": deployable[0] if deployable else None,
            "min_meaningful_blocked_rows": int(args.min_meaningful_blocked_rows),
            "soft_tier_only": True,
            "reason": "Use mechanics as risk tier unless an extreme blocker preserves all required ladder winners and blocks a meaningful number of rows on holdout.",
        },
        "calibration_tier_distribution": calibration["soft_risk_tier"].value_counts(dropna=False).to_dict(),
        "holdout_tier_distribution": holdout["soft_risk_tier"].value_counts(dropna=False).to_dict(),
        "calibration_tier_metrics": tier_metrics(calibration),
        "holdout_tier_metrics": tier_metrics(holdout),
        "calibration_blockers": calibration_blockers,
        "holdout_blockers": holdout_blockers,
        "calibration_blocker_rank": calibration_rank[:20],
        "holdout_blocker_rank": holdout_rank[:20],
    }
    out_json, out_md = _write_report(report)
    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
