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

from analyze_operator_clean_rolling_ablation import (
    _compact_slice_metrics,
    _score_argmax_side,
    build_rolling_folds,
)
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import TARGET_LADDER, ensure_ladder_outcome_columns, target_label_col


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    kind: str
    min_side_net_power: float = -1.0
    min_side_net_over_trap: float = -1.0
    max_trap: float = 1.0
    min_alignment: float = 0.0
    min_score_margin: float = 0.0
    conflict_mode: str = "allow"
    conflict_margin_override: float = 999.0
    min_confirmed_share: float = 0.0
    veto_high_power_high_trap: bool = True


def _safe_num(frame: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(np.full(len(frame), float(default)), index=frame.index, dtype=float)
    return pd.to_numeric(frame[col], errors="coerce").fillna(float(default)).astype(float)


def _lane_side_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    side = _score_argmax_side(out)
    sign = np.where(side == "CE", 1.0, -1.0)
    ce_score = _safe_num(out, "ce_trade_score_final", 50.0).to_numpy(dtype=float)
    pe_score = _safe_num(out, "pe_trade_score_final", 50.0).to_numpy(dtype=float)
    out["policy_lane_a_side"] = side
    out["policy_lane_side_sign"] = sign
    out["policy_score_margin"] = np.abs(ce_score - pe_score)
    out["policy_side_net_power"] = sign * _safe_num(out, "net_power_mtf_signed", 0.0).to_numpy(dtype=float)
    out["policy_side_net_over_trap"] = sign * _safe_num(out, "net_over_trap_mtf_signed", 0.0).to_numpy(dtype=float)
    out["policy_side_power_15m"] = sign * _safe_num(out, "power_15m_signed", 0.0).to_numpy(dtype=float)
    out["policy_side_power_1h"] = sign * _safe_num(out, "power_1h_signed", 0.0).to_numpy(dtype=float)
    out["policy_side_power_4h"] = sign * _safe_num(out, "power_4h_signed", 0.0).to_numpy(dtype=float)
    trap_cols = [
        _safe_num(out, "trap_15m_norm", 0.0).to_numpy(dtype=float),
        _safe_num(out, "trap_1h_norm", 0.0).to_numpy(dtype=float),
        _safe_num(out, "trap_4h_norm", 0.0).to_numpy(dtype=float),
    ]
    out["policy_trap_max"] = np.nanmax(np.vstack(trap_cols), axis=0)
    out["policy_alignment"] = _safe_num(out, "power_alignment_mtf_norm", 0.0).to_numpy(dtype=float)
    out["policy_conflict"] = _safe_num(out, "power_conflict_flag", 0.0).to_numpy(dtype=float) >= 0.5
    out["policy_high_power_high_trap"] = _safe_num(out, "high_power_high_trap_flag", 0.0).to_numpy(dtype=float) >= 0.5
    out["policy_confirmed_share"] = _safe_num(out, "mtf_confirmed_share", 0.0).to_numpy(dtype=float)
    return out


def apply_policy(frame: pd.DataFrame, policy: PolicyConfig) -> np.ndarray:
    f = _lane_side_features(frame)
    n = len(f)
    if policy.kind == "accept_all":
        return np.ones(n, dtype=bool)

    conflict = f["policy_conflict"].to_numpy(dtype=bool)
    margin = f["policy_score_margin"].to_numpy(dtype=float)
    if policy.conflict_mode == "allow":
        conflict_ok = np.ones(n, dtype=bool)
    elif policy.conflict_mode == "veto":
        conflict_ok = ~conflict
    elif policy.conflict_mode == "margin_override":
        conflict_ok = (~conflict) | (margin >= float(policy.conflict_margin_override))
    else:
        raise ValueError(f"Unsupported conflict_mode={policy.conflict_mode!r}")

    mtf_ok = (
        (f["policy_side_net_power"].to_numpy(dtype=float) >= float(policy.min_side_net_power))
        & (f["policy_side_net_over_trap"].to_numpy(dtype=float) >= float(policy.min_side_net_over_trap))
        & (f["policy_trap_max"].to_numpy(dtype=float) <= float(policy.max_trap))
        & (f["policy_alignment"].to_numpy(dtype=float) >= float(policy.min_alignment))
        & (f["policy_confirmed_share"].to_numpy(dtype=float) >= float(policy.min_confirmed_share))
        & conflict_ok
    )
    if policy.veto_high_power_high_trap:
        mtf_ok &= ~f["policy_high_power_high_trap"].to_numpy(dtype=bool)

    if policy.kind == "veto":
        return mtf_ok
    if policy.kind == "confirm":
        return mtf_ok & (margin >= float(policy.min_score_margin))
    if policy.kind == "margin_or_confirm":
        return (margin >= float(policy.min_score_margin)) | mtf_ok
    raise ValueError(f"Unsupported policy kind={policy.kind!r}")


def _chosen_arrays(frame: pd.DataFrame, side: np.ndarray) -> dict[str, np.ndarray]:
    side_ce = np.asarray(side) == "CE"
    out: dict[str, np.ndarray] = {}
    for tag, _ in TARGET_LADDER:
        ce = pd.to_numeric(frame[target_label_col("ce", tag)], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        pe = pd.to_numeric(frame[target_label_col("pe", tag)], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        out[f"ce_{tag}"] = ce
        out[f"pe_{tag}"] = pe
        out[f"chosen_{tag}"] = np.where(side_ce, ce, pe)
    return out


def evaluate_accept_policy(frame: pd.DataFrame, accept_mask: np.ndarray) -> dict[str, Any]:
    f = _lane_side_features(ensure_ladder_outcome_columns(frame)).reset_index(drop=True)
    side = f["policy_lane_a_side"].to_numpy()
    accept = np.asarray(accept_mask, dtype=bool)
    if len(accept) != len(f):
        raise ValueError("accept_mask length mismatch")

    metrics = _compact_slice_metrics(eval_df=f, pred_side=side, mask=accept)
    arr = _chosen_arrays(f, side)
    chosen15 = arr["chosen_1p5x"]
    abstain = ~accept
    abstained_rows = int(abstain.sum())
    accepted_rows = int(accept.sum())

    actual_ce = (arr["ce_1p5x"] == 1) & (arr["pe_1p5x"] == 0)
    actual_pe = (arr["pe_1p5x"] == 1) & (arr["ce_1p5x"] == 0)
    decisive = actual_ce | actual_pe
    lane_correct = ((side == "CE") & actual_ce) | ((side == "PE") & actual_pe)
    abstained_decisive_wrong = int((abstain & decisive & ~lane_correct).sum())
    abstained_decisive_correct = int((abstain & decisive & lane_correct).sum())

    ce_accept = accept & (side == "CE")
    pe_accept = accept & (side == "PE")
    ce_rows = int(ce_accept.sum())
    pe_rows = int(pe_accept.sum())

    metrics.update(
        {
            "accepted_rows": accepted_rows,
            "abstained_rows": abstained_rows,
            "no_trade_rate": float(abstained_rows / len(f)) if len(f) else 0.0,
            "decisive_wrong_side_saves": abstained_decisive_wrong,
            "decisive_correct_side_misses": abstained_decisive_correct,
            "ce_accepted_rows": ce_rows,
            "pe_accepted_rows": pe_rows,
        }
    )
    for tag, _ in TARGET_LADDER:
        chosen = arr[f"chosen_{tag}"]
        baseline_hits = int(chosen.sum())
        accepted_hits = int(chosen[accept].sum()) if len(chosen) else 0
        abstained_hits = int(chosen[abstain].sum()) if len(chosen) else 0
        ce_hits = int(arr[f"ce_{tag}"][ce_accept].sum()) if ce_rows else 0
        pe_hits = int(arr[f"pe_{tag}"][pe_accept].sum()) if pe_rows else 0
        metrics[f"chosen_hit_rate_{tag}"] = float(accepted_hits / accepted_rows) if accepted_rows else None
        metrics[f"baseline_lane_a_hit_count_{tag}"] = baseline_hits
        metrics[f"accepted_hit_count_{tag}"] = accepted_hits
        metrics[f"abstained_hit_count_{tag}"] = abstained_hits
        metrics[f"capture_rate_vs_lane_a_{tag}"] = float(accepted_hits / baseline_hits) if baseline_hits else None
        metrics[f"missed_winner_rate_{tag}"] = float(abstained_hits / abstained_rows) if abstained_rows else 0.0
        metrics[f"no_trade_save_rate_{tag}"] = float((abstained_rows - abstained_hits) / abstained_rows) if abstained_rows else 0.0
        metrics[f"ce_accepted_hit_rate_{tag}"] = float(ce_hits / ce_rows) if ce_rows else None
        metrics[f"pe_accepted_hit_rate_{tag}"] = float(pe_hits / pe_rows) if pe_rows else None
    return metrics


def policy_utility(metrics: dict[str, Any], *, min_coverage: float, min_accepted_rows: int) -> float:
    coverage = float(metrics.get("coverage") or 0.0)
    accepted_rows = int(metrics.get("accepted_rows") or 0)
    if coverage < float(min_coverage) or accepted_rows < int(min_accepted_rows):
        return -1e9
    hit12 = float(metrics.get("chosen_hit_rate_1p2x") or 0.0)
    hit13 = float(metrics.get("chosen_hit_rate_1p3x") or 0.0)
    hit15 = float(metrics.get("chosen_hit_rate_1p5x") or 0.0)
    hit17 = float(metrics.get("chosen_hit_rate_1p7x") or 0.0)
    hit20 = float(metrics.get("chosen_hit_rate_2p0x") or 0.0)
    decisive_acc = float(metrics.get("decisive_accuracy") or 0.0)
    capture15 = float(metrics.get("capture_rate_vs_lane_a_1p5x") or 0.0)
    missed13 = float(metrics.get("missed_winner_rate_1p3x") or 0.0)
    missed15 = float(metrics.get("missed_winner_rate_1p5x") or 0.0)
    no_trade = float(metrics.get("no_trade_rate") or 0.0)
    saves = float(metrics.get("no_trade_save_rate_1p5x") or 0.0)
    ladder_score = 0.10 * hit12 + 0.25 * hit13 + hit15 + 0.55 * hit17 + 0.35 * hit20
    return ladder_score + 0.10 * decisive_acc + 0.10 * capture15 + 0.03 * saves - 0.10 * missed13 - 0.20 * missed15 - 0.05 * no_trade


def build_policy_grid() -> list[PolicyConfig]:
    policies: list[PolicyConfig] = [PolicyConfig(name="lane_a_accept_all", kind="accept_all")]
    min_side_net_power_values = [-0.15, -0.05, 0.0, 0.05, 0.10]
    min_net_over_values = [-0.50, -0.15, 0.0, 0.15]
    max_trap_values = [0.55, 0.65, 0.80, 1.00]
    align_values = [0.0, 0.3333, 0.6666]
    margin_values = [0.0, 3.0, 6.0, 9.0]
    conflict_modes = ["allow", "veto", "margin_override"]
    confirmed_values = [0.0, 0.50, 0.75]
    for kind in ("veto", "confirm", "margin_or_confirm"):
        for min_power in min_side_net_power_values:
            for min_over in min_net_over_values:
                for max_trap in max_trap_values:
                    for align in align_values:
                        for margin in margin_values:
                            for conflict_mode in conflict_modes:
                                for min_confirmed in confirmed_values:
                                    if kind == "veto" and margin > 0:
                                        continue
                                    if kind == "veto" and align > 0.0:
                                        continue
                                    name = (
                                        f"{kind}:p{min_power:+.2f}:o{min_over:+.2f}:t{max_trap:.2f}:"
                                        f"a{align:.2f}:m{margin:.1f}:c{conflict_mode}:q{min_confirmed:.2f}"
                                    )
                                    policies.append(
                                        PolicyConfig(
                                            name=name,
                                            kind=kind,
                                            min_side_net_power=min_power,
                                            min_side_net_over_trap=min_over,
                                            max_trap=max_trap,
                                            min_alignment=align,
                                            min_score_margin=margin,
                                            conflict_mode=conflict_mode,
                                            conflict_margin_override=6.0,
                                            min_confirmed_share=min_confirmed,
                                        )
                                    )
    return policies


def _subset_by_dates(frame: pd.DataFrame, dates: Iterable[str]) -> pd.DataFrame:
    return frame.loc[frame["session_date"].astype(str).isin(list(dates))].copy().reset_index(drop=True)


def select_policy(
    validation_frame: pd.DataFrame,
    policies: list[PolicyConfig],
    *,
    min_coverage: float,
    min_accepted_rows: int,
) -> tuple[PolicyConfig, dict[str, Any], list[dict[str, Any]]]:
    ranked: list[dict[str, Any]] = []
    for policy in policies:
        accept = apply_policy(validation_frame, policy)
        metrics = evaluate_accept_policy(validation_frame, accept)
        utility = policy_utility(metrics, min_coverage=min_coverage, min_accepted_rows=min_accepted_rows)
        ranked.append({"policy": policy, "metrics": metrics, "utility": float(utility)})
    ranked.sort(
        key=lambda item: (
            float(item["utility"]),
            float(item["metrics"].get("chosen_hit_rate_1p5x") or 0.0),
            float(item["metrics"].get("coverage") or 0.0),
        ),
        reverse=True,
    )
    best = ranked[0]
    return best["policy"], best["metrics"], [
        {
            "policy": asdict(item["policy"]),
            "utility": item["utility"],
            "metrics": item["metrics"],
        }
        for item in ranked[:20]
    ]


def _fold_test_union(frame: pd.DataFrame, folds: list[Any]) -> pd.DataFrame:
    parts = []
    for fold in folds:
        test = _subset_by_dates(frame, fold.test_dates)
        if not test.empty:
            parts.append(test.assign(fold_id=int(fold.fold_id)))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values(["event_ts", "symbol", "event_id"]).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Hybrid policy/gating ablation: lane A anchor with MTF veto/confirmation/abstain.")
    ap.add_argument("--compact-replay-parquet", default="artifacts/research/compact_replay/operator_clean_events_latest.parquet")
    ap.add_argument("--start-date", default="2026-03-18")
    ap.add_argument("--end-date", default="2026-04-17")
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--train-sessions", type=int, default=7)
    ap.add_argument("--val-sessions", type=int, default=2)
    ap.add_argument("--test-sessions", type=int, default=2)
    ap.add_argument("--step-sessions", type=int, default=2)
    ap.add_argument("--min-test-decisive-rows", type=int, default=1)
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
        raise RuntimeError("No rows available for hybrid policy ablation.")
    frame = ensure_ladder_outcome_columns(frame)
    frame = _lane_side_features(frame)

    folds = build_rolling_folds(
        frame,
        train_sessions=int(args.train_sessions),
        val_sessions=int(args.val_sessions),
        test_sessions=int(args.test_sessions),
        step_sessions=int(args.step_sessions),
        min_test_decisive_rows=int(args.min_test_decisive_rows),
    )
    if not folds:
        raise RuntimeError("No valid folds produced for hybrid policy ablation.")

    policies = build_policy_grid()
    fold_reports: list[dict[str, Any]] = []
    test_parts: list[pd.DataFrame] = []
    accept_parts: list[np.ndarray] = []

    for fold in folds:
        val = _subset_by_dates(frame, fold.val_dates)
        test = _subset_by_dates(frame, fold.test_dates)
        if val.empty or test.empty:
            continue
        best_policy, val_metrics, val_top20 = select_policy(
            val,
            policies,
            min_coverage=float(args.min_policy_coverage),
            min_accepted_rows=int(args.min_policy_accepted_rows),
        )
        test_accept = apply_policy(test, best_policy)
        test_metrics = evaluate_accept_policy(test, test_accept)
        test_parts.append(test.assign(fold_id=int(fold.fold_id)))
        accept_parts.append(test_accept)
        fold_reports.append(
            {
                "fold_id": int(fold.fold_id),
                "train_dates": list(fold.train_dates),
                "val_dates": list(fold.val_dates),
                "test_dates": list(fold.test_dates),
                "selected_policy": asdict(best_policy),
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "validation_top20": val_top20,
            }
        )

    if not test_parts:
        raise RuntimeError("No test parts survived policy selection.")

    union_test = pd.concat(test_parts, ignore_index=True).sort_values(["event_ts", "symbol", "event_id"]).reset_index(drop=True)
    # Preserve the same order for accept masks by sorting after attaching the mask.
    with_accept = pd.concat(
        [part.assign(policy_accept=mask) for part, mask in zip(test_parts, accept_parts)],
        ignore_index=True,
    ).sort_values(["event_ts", "symbol", "event_id"]).reset_index(drop=True)
    union_accept = with_accept["policy_accept"].to_numpy(dtype=bool)
    union_test = with_accept.drop(columns=["policy_accept"])
    lane_side = _score_argmax_side(union_test)

    lane_a_metrics = evaluate_accept_policy(union_test, np.ones(len(union_test), dtype=bool))
    hybrid_metrics = evaluate_accept_policy(union_test, union_accept)
    rejected_metrics = evaluate_accept_policy(union_test, ~union_accept)

    fixed_policies = [
        PolicyConfig(name="lane_a_accept_all", kind="accept_all"),
        PolicyConfig(name="veto_conflict_trap", kind="veto", min_side_net_power=-0.15, min_side_net_over_trap=-0.50, max_trap=0.65, conflict_mode="veto"),
        PolicyConfig(name="veto_negative_power", kind="veto", min_side_net_power=0.0, min_side_net_over_trap=-0.15, max_trap=0.80, conflict_mode="margin_override", conflict_margin_override=6.0),
        PolicyConfig(name="confirm_clean_mtf", kind="confirm", min_side_net_power=0.0, min_side_net_over_trap=0.0, max_trap=0.65, min_alignment=0.6666, conflict_mode="veto"),
        PolicyConfig(name="margin_or_clean_mtf", kind="margin_or_confirm", min_side_net_power=0.0, min_side_net_over_trap=0.0, max_trap=0.65, min_alignment=0.6666, min_score_margin=6.0, conflict_mode="veto"),
    ]
    fixed_policy_metrics = {}
    for policy in fixed_policies:
        accept = apply_policy(union_test, policy)
        fixed_policy_metrics[policy.name] = {"policy": asdict(policy), "metrics": evaluate_accept_policy(union_test, accept)}

    delta_vs_lane_a = {
        key: (
            None
            if hybrid_metrics.get(key) is None or lane_a_metrics.get(key) is None
            else float(hybrid_metrics[key]) - float(lane_a_metrics[key])
        )
        for key in [
            *[f"chosen_hit_rate_{tag}" for tag, _ in TARGET_LADDER],
            *[f"capture_rate_vs_lane_a_{tag}" for tag, _ in TARGET_LADDER],
            *[f"missed_winner_rate_{tag}" for tag, _ in TARGET_LADDER],
            "decisive_accuracy",
            "balanced_accuracy_side",
            "wrong_pe_when_actual_ce",
            "wrong_ce_when_actual_pe",
            "median_minutes_to_1p5x_hit",
            "median_mae_before_1p5x_hit",
            "coverage",
        ]
    }

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "compact_replay_parquet": str(Path(str(args.compact_replay_parquet)).expanduser().resolve()),
            "start_date": str(args.start_date),
            "end_date": str(args.end_date),
            "symbols": [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()],
            "horizon_bars": int(args.horizon_bars),
            "rolling": {
                "train_sessions": int(args.train_sessions),
                "val_sessions": int(args.val_sessions),
                "test_sessions": int(args.test_sessions),
                "step_sessions": int(args.step_sessions),
                "min_test_decisive_rows": int(args.min_test_decisive_rows),
            },
            "policy_selection": {
                "candidate_count": int(len(policies)),
                "min_policy_coverage": float(args.min_policy_coverage),
                "min_policy_accepted_rows": int(args.min_policy_accepted_rows),
            },
            "fold_count": int(len(fold_reports)),
            "union_test_rows": int(len(union_test)),
            "union_test_decisive_rows": int((union_test["y_ce_1p5x"].astype(int) != union_test["y_pe_1p5x"].astype(int)).sum()),
        },
        "lane_a_accept_all": lane_a_metrics,
        "hybrid_selected_policy_aggregate": hybrid_metrics,
        "rejected_rows_if_traded_by_lane_a": rejected_metrics,
        "delta_vs_lane_a": delta_vs_lane_a,
        "fixed_policy_metrics": fixed_policy_metrics,
        "folds": fold_reports,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = Path("logs") / f"operator_clean_hybrid_policy_ablation_{ts}.json"
    out_md = Path("logs") / f"operator_clean_hybrid_policy_ablation_{ts}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Operator-Clean Hybrid Policy Ablation",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- fold_count: `{report['scope']['fold_count']}`",
        f"- union_test_rows: `{report['scope']['union_test_rows']}`",
        f"- union_test_decisive_rows: `{report['scope']['union_test_decisive_rows']}`",
        "",
        "## Lane A Accept All",
        json.dumps(lane_a_metrics, indent=2),
        "",
        "## Hybrid Selected Policy Aggregate",
        json.dumps(hybrid_metrics, indent=2),
        "",
        "## Rejected Rows If Traded By Lane A",
        json.dumps(rejected_metrics, indent=2),
        "",
        "## Delta Vs Lane A",
        json.dumps(delta_vs_lane_a, indent=2),
        "",
        "## Fixed Policy Metrics",
        json.dumps(fixed_policy_metrics, indent=2),
        "",
        "## Folds",
        json.dumps(fold_reports, indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_json = Path("logs") / "operator_clean_hybrid_policy_ablation_latest.json"
    latest_md = Path("logs") / "operator_clean_hybrid_policy_ablation_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
