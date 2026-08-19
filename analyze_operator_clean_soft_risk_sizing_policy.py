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

from analyze_operator_clean_soft_risk_tiers import add_soft_risk_tiers, resolve_holdout_dates
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import TARGET_LADDER, ensure_ladder_outcome_columns, target_label_col, target_mae_col, target_minutes_col


TIER_ORDER = ("A_PLUS", "A", "NORMAL", "CAUTION", "DANGER")
SIDE_ORDER = ("CE", "PE")


@dataclass(frozen=True)
class SizingProfile:
    name: str
    tier_sizes: dict[str, float]
    ce_multiplier: float = 1.0
    pe_multiplier: float = 1.0
    description: str = ""


def default_sizing_profiles() -> list[SizingProfile]:
    return [
        SizingProfile(
            name="lane_a_full_size",
            tier_sizes={"A_PLUS": 1.0, "A": 1.0, "NORMAL": 1.0, "CAUTION": 1.0, "DANGER": 1.0},
            description="Reference: every lane-A row gets full size.",
        ),
        SizingProfile(
            name="hard_block_caution_danger_reference",
            tier_sizes={"A_PLUS": 1.0, "A": 1.0, "NORMAL": 1.0, "CAUTION": 0.0, "DANGER": 0.0},
            description="Rejected reference: shows winner loss from hard blocking risk tiers.",
        ),
        SizingProfile(
            name="graded_balanced_no_zero",
            tier_sizes={"A_PLUS": 1.0, "A": 0.90, "NORMAL": 0.75, "CAUTION": 0.50, "DANGER": 0.20},
            description="No-zero balanced sizing: cut risk tiers without deleting winners.",
        ),
        SizingProfile(
            name="graded_defensive_no_zero",
            tier_sizes={"A_PLUS": 1.0, "A": 0.85, "NORMAL": 0.65, "CAUTION": 0.35, "DANGER": 0.15},
            description="No-zero defensive sizing: stronger capital reduction on CAUTION/DANGER.",
        ),
        SizingProfile(
            name="graded_aplus_focus_no_zero",
            tier_sizes={"A_PLUS": 1.10, "A": 0.90, "NORMAL": 0.65, "CAUTION": 0.35, "DANGER": 0.15},
            description="A_PLUS focus sizing: modestly boosts clean tier while reducing risky tiers.",
        ),
        SizingProfile(
            name="graded_micro_danger_no_zero",
            tier_sizes={"A_PLUS": 1.0, "A": 0.80, "NORMAL": 0.60, "CAUTION": 0.30, "DANGER": 0.10},
            description="Micro danger sizing: keeps all rows alive but heavily shrinks risky exposure.",
        ),
    ]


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


def _num(frame: pd.DataFrame, col: str, default: float = np.nan) -> np.ndarray:
    if col not in frame.columns:
        return np.full(len(frame), float(default), dtype=float)
    return pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return None
    return float(np.average(values[ok], weights=weights[ok]))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return None
    v = values[ok]
    w = weights[ok]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    csum = np.cumsum(w)
    cutoff = 0.5 * float(w.sum())
    return float(v[np.searchsorted(csum, cutoff, side="left")])


def _chosen_labels(frame: pd.DataFrame, side: np.ndarray) -> dict[str, np.ndarray]:
    side_ce = np.asarray(side) == "CE"
    out: dict[str, np.ndarray] = {}
    for tag, _ in TARGET_LADDER:
        ce = pd.to_numeric(frame[target_label_col("ce", tag)], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        pe = pd.to_numeric(frame[target_label_col("pe", tag)], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        out[tag] = np.where(side_ce, ce, pe)
        out[f"ce_{tag}"] = ce
        out[f"pe_{tag}"] = pe
    return out


def _chosen_numeric(frame: pd.DataFrame, side: np.ndarray, ce_col: str, pe_col: str) -> np.ndarray:
    side_ce = np.asarray(side) == "CE"
    ce = _num(frame, ce_col)
    pe = _num(frame, pe_col)
    return np.where(side_ce, ce, pe)


def _profile_sizes(frame: pd.DataFrame, profile: SizingProfile) -> np.ndarray:
    tier = frame["soft_risk_tier"].astype(str)
    side = frame["policy_lane_a_side"].astype(str)
    size = tier.map({k: float(v) for k, v in profile.tier_sizes.items()}).fillna(0.0).to_numpy(dtype=float)
    side_mult = np.where(side.eq("CE").to_numpy(), float(profile.ce_multiplier), float(profile.pe_multiplier))
    return np.clip(size * side_mult, 0.0, None)


def _side_accuracy(frame: pd.DataFrame, weights: np.ndarray) -> dict[str, Any]:
    side = frame["policy_lane_a_side"].astype(str).to_numpy()
    ce15 = pd.to_numeric(frame["y_ce_1p5x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    pe15 = pd.to_numeric(frame["y_pe_1p5x"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
    actual_ce = (ce15 == 1) & (pe15 == 0)
    actual_pe = (pe15 == 1) & (ce15 == 0)
    decisive = actual_ce | actual_pe
    correct = ((side == "CE") & actual_ce) | ((side == "PE") & actual_pe)
    w = np.asarray(weights, dtype=float)
    decisive_w = float(w[decisive].sum())
    actual_ce_w = float(w[actual_ce].sum())
    actual_pe_w = float(w[actual_pe].sum())
    acc = None if decisive_w <= 0 else float(w[decisive & correct].sum() / decisive_w)
    ce_acc = None if actual_ce_w <= 0 else float(w[actual_ce & correct].sum() / actual_ce_w)
    pe_acc = None if actual_pe_w <= 0 else float(w[actual_pe & correct].sum() / actual_pe_w)
    return {
        "weighted_decisive_exposure": decisive_w,
        "weighted_decisive_accuracy": acc,
        "weighted_actual_ce_accuracy": ce_acc,
        "weighted_actual_pe_accuracy": pe_acc,
    }


def evaluate_sizing_profile(frame: pd.DataFrame, profile: SizingProfile) -> dict[str, Any]:
    f = add_soft_risk_tiers(ensure_ladder_outcome_columns(frame)).reset_index(drop=True)
    side = f["policy_lane_a_side"].astype(str).to_numpy()
    weights = _profile_sizes(f, profile)
    baseline_weights = np.ones(len(f), dtype=float)
    labels = _chosen_labels(f, side)
    gross_exposure = float(weights.sum())
    baseline_exposure = float(len(f))
    tier_exposure = {
        tier: float(weights[f["soft_risk_tier"].astype(str).eq(tier).to_numpy()].sum())
        for tier in TIER_ORDER
    }
    tier_rows = {
        tier: int(f["soft_risk_tier"].astype(str).eq(tier).sum())
        for tier in TIER_ORDER
    }
    zero_size = weights <= 0.0
    out: dict[str, Any] = {
        "profile": asdict(profile),
        "rows": int(len(f)),
        "gross_exposure_units": gross_exposure,
        "gross_exposure_rate_vs_full": float(gross_exposure / baseline_exposure) if baseline_exposure else 0.0,
        "average_size": float(np.mean(weights)) if len(weights) else 0.0,
        "zero_size_rows": int(zero_size.sum()),
        "tier_rows": tier_rows,
        "tier_exposure_units": tier_exposure,
        "risk_tier_exposure_units": float(tier_exposure.get("CAUTION", 0.0) + tier_exposure.get("DANGER", 0.0)),
        "risk_tier_exposure_rate_vs_full_risk_rows": float(
            (tier_exposure.get("CAUTION", 0.0) + tier_exposure.get("DANGER", 0.0))
            / max(1.0, float(tier_rows.get("CAUTION", 0) + tier_rows.get("DANGER", 0)))
        ),
    }
    out.update(_side_accuracy(f, weights))

    for tag, _ in TARGET_LADDER:
        chosen = labels[tag].astype(float)
        baseline_hits = float(chosen.sum())
        weighted_hits = float((weights * chosen).sum())
        zero_missed = int((zero_size & (chosen > 0)).sum())
        out[f"baseline_hit_count_{tag}"] = int(baseline_hits)
        out[f"weighted_hit_exposure_{tag}"] = weighted_hits
        out[f"weighted_hit_rate_per_exposure_{tag}"] = float(weighted_hits / gross_exposure) if gross_exposure > 0 else None
        out[f"winner_exposure_retention_{tag}"] = float(weighted_hits / baseline_hits) if baseline_hits > 0 else None
        out[f"winner_exposure_lost_units_{tag}"] = float(baseline_hits - weighted_hits)
        out[f"zero_size_missed_winner_count_{tag}"] = zero_missed

        minutes = _chosen_numeric(f, side, target_minutes_col("ce", tag), target_minutes_col("pe", tag))
        mae = _chosen_numeric(f, side, target_mae_col("ce", tag), target_mae_col("pe", tag))
        hit_w = weights * chosen
        out[f"weighted_median_minutes_to_{tag}_hit"] = _weighted_median(minutes, hit_w)
        out[f"weighted_median_mae_before_{tag}_hit"] = _weighted_median(mae, hit_w)

    chosen_mae_1p5 = _chosen_numeric(f, side, target_mae_col("ce", "1p5x"), target_mae_col("pe", "1p5x"))
    out["weighted_mean_mae_before_1p5x_hit"] = _weighted_mean(chosen_mae_1p5, weights * labels["1p5x"])
    out["weighted_median_mae_before_1p5x_hit"] = _weighted_median(chosen_mae_1p5, weights * labels["1p5x"])
    return out


def evaluate_profiles(frame: pd.DataFrame, profiles: list[SizingProfile]) -> dict[str, Any]:
    return {profile.name: evaluate_sizing_profile(frame, profile) for profile in profiles}


def evaluate_profiles_by_side(frame: pd.DataFrame, profiles: list[SizingProfile]) -> dict[str, Any]:
    f = add_soft_risk_tiers(frame).reset_index(drop=True)
    out: dict[str, Any] = {}
    for side in SIDE_ORDER:
        side_frame = f.loc[f["policy_lane_a_side"].astype(str).eq(side)].copy().reset_index(drop=True)
        out[side] = evaluate_profiles(side_frame, profiles) if not side_frame.empty else {}
    return out


def _delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "gross_exposure_rate_vs_full",
        "average_size",
        "weighted_decisive_accuracy",
        "risk_tier_exposure_rate_vs_full_risk_rows",
        "weighted_median_mae_before_1p5x_hit",
        "weighted_mean_mae_before_1p5x_hit",
        *[f"weighted_hit_rate_per_exposure_{tag}" for tag, _ in TARGET_LADDER],
        *[f"winner_exposure_retention_{tag}" for tag, _ in TARGET_LADDER],
        *[f"winner_exposure_lost_units_{tag}" for tag, _ in TARGET_LADDER],
    ]
    out: dict[str, Any] = {}
    for key in keys:
        a = baseline.get(key)
        b = candidate.get(key)
        out[key] = None if a is None or b is None else float(b) - float(a)
    return out


def rank_profiles(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = metrics["lane_a_full_size"]
    rows: list[dict[str, Any]] = []
    for name, payload in metrics.items():
        no_zero = all(int(payload.get(f"zero_size_missed_winner_count_{tag}") or 0) == 0 for tag, _ in TARGET_LADDER)
        hit15 = float(payload.get("weighted_hit_rate_per_exposure_1p5x") or 0.0)
        hit20 = float(payload.get("weighted_hit_rate_per_exposure_2p0x") or 0.0)
        acc = float(payload.get("weighted_decisive_accuracy") or 0.0)
        exposure_rate = float(payload.get("gross_exposure_rate_vs_full") or 0.0)
        risk_exposure_rate = float(payload.get("risk_tier_exposure_rate_vs_full_risk_rows") or 0.0)
        retention15 = float(payload.get("winner_exposure_retention_1p5x") or 0.0)
        mae = payload.get("weighted_median_mae_before_1p5x_hit")
        base_mae = baseline.get("weighted_median_mae_before_1p5x_hit")
        mae_delta = 0.0 if mae is None or base_mae is None else float(mae) - float(base_mae)
        utility = (
            3.0 * hit15
            + 1.5 * hit20
            + 0.4 * acc
            + 0.20 * retention15
            + 0.02 * mae_delta
            - 0.10 * exposure_rate
            - 0.08 * risk_exposure_rate
        )
        if not no_zero:
            utility -= 1.0
        rows.append(
            {
                "name": name,
                "no_zero_target_misses": no_zero,
                "utility": float(utility),
                "gross_exposure_rate_vs_full": exposure_rate,
                "risk_tier_exposure_rate": risk_exposure_rate,
                "weighted_hit_rate_per_exposure_1p5x": hit15,
                "weighted_hit_rate_per_exposure_2p0x": hit20,
                "winner_exposure_retention_1p5x": retention15,
                "weighted_decisive_accuracy": payload.get("weighted_decisive_accuracy"),
                "weighted_median_mae_before_1p5x_hit": mae,
                "delta_vs_full": _delta(payload, baseline),
            }
        )
    rows.sort(key=lambda item: (item["no_zero_target_misses"], item["utility"]), reverse=True)
    return rows


def _write_report(report: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = out_dir / f"operator_clean_soft_risk_sizing_policy_{ts}.json"
    out_md = out_dir / f"operator_clean_soft_risk_sizing_policy_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Operator-Clean Soft Risk Sizing Policy",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- rows: `{report['scope']['rows']}`",
        f"- holdout_rows: `{report['scope']['holdout_rows']}`",
        "",
        "## Verdict",
        json.dumps(report["verdict"], indent=2),
        "",
        "## Holdout Rank",
        json.dumps(report["holdout_profile_rank"], indent=2),
        "",
        "## Holdout Metrics",
        json.dumps(report["holdout_profile_metrics"], indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_json = out_dir / "operator_clean_soft_risk_sizing_policy_latest.json"
    latest_md = out_dir / "operator_clean_soft_risk_sizing_policy_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")
    return out_json, out_md


def _best_nonzero_profile(rank: list[dict[str, Any]]) -> dict[str, Any] | None:
    for item in rank:
        if item["name"] != "lane_a_full_size" and item["no_zero_target_misses"]:
            return item
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay graded sizing profiles for MTF soft risk tiers.")
    ap.add_argument("--compact-replay-parquet", default="artifacts/research/compact_replay/operator_clean_events_latest.parquet")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--holdout-sessions", type=int, default=26)
    ap.add_argument("--holdout-start-date", default=None)
    ap.add_argument("--holdout-end-date", default=None)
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
        raise RuntimeError("No rows available for sizing policy replay.")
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

    profiles = default_sizing_profiles()
    calibration_metrics = evaluate_profiles(calibration, profiles)
    holdout_metrics = evaluate_profiles(holdout, profiles)
    calibration_side_metrics = evaluate_profiles_by_side(calibration, profiles)
    holdout_side_metrics = evaluate_profiles_by_side(holdout, profiles)
    calibration_rank = rank_profiles(calibration_metrics)
    holdout_rank = rank_profiles(holdout_metrics)
    best = _best_nonzero_profile(holdout_rank)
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
        },
        "verdict": {
            "best_no_zero_profile": best,
            "hard_block_reference_zero_misses": {
                tag: int(holdout_metrics["hard_block_caution_danger_reference"].get(f"zero_size_missed_winner_count_{tag}") or 0)
                for tag, _ in TARGET_LADDER
            },
            "advisory_replay_only": True,
            "runtime_change_allowed": False,
            "reason": "Sizing profiles reduce risk-tier capital without deleting all winners; runtime use still requires live execution-quality wiring and forward validation.",
        },
        "calibration_profile_rank": calibration_rank,
        "holdout_profile_rank": holdout_rank,
        "calibration_profile_metrics": calibration_metrics,
        "holdout_profile_metrics": holdout_metrics,
        "calibration_side_profile_metrics": calibration_side_metrics,
        "holdout_side_profile_metrics": holdout_side_metrics,
    }
    out_json, out_md = _write_report(report)
    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
