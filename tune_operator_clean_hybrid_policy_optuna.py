#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
from analyze_operator_clean_rolling_ablation import build_rolling_folds
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.target_ladder import ensure_ladder_outcome_columns


def _import_optuna() -> Any:
    try:
        import optuna
    except Exception as exc:
        raise RuntimeError(
            "Optuna is required for offline hybrid policy tuning. "
            "Install optuna in the selected Python environment before running this script."
        ) from exc
    return optuna


def _subset_by_dates(frame: pd.DataFrame, dates: Iterable[str]) -> pd.DataFrame:
    return frame.loc[frame["session_date"].astype(str).isin(list(dates))].copy().reset_index(drop=True)


def build_policy_config(
    *,
    kind: str,
    min_side_net_power: float,
    min_side_net_over_trap: float,
    max_trap: float,
    min_alignment: float,
    min_score_margin: float,
    conflict_mode: str,
    conflict_margin_override: float,
    min_confirmed_share: float,
    veto_high_power_high_trap: bool,
) -> PolicyConfig:
    kind_txt = str(kind).strip()
    align = 0.0 if kind_txt == "veto" else float(min_alignment)
    margin = 0.0 if kind_txt == "veto" else float(min_score_margin)
    return PolicyConfig(
        name=(
            f"optuna:{kind_txt}:p{float(min_side_net_power):+.2f}:o{float(min_side_net_over_trap):+.2f}:"
            f"t{float(max_trap):.2f}:a{align:.2f}:m{margin:.1f}:c{str(conflict_mode)}:q{float(min_confirmed_share):.2f}:"
            f"vhpt{int(bool(veto_high_power_high_trap))}"
        ),
        kind=kind_txt,
        min_side_net_power=float(min_side_net_power),
        min_side_net_over_trap=float(min_side_net_over_trap),
        max_trap=float(max_trap),
        min_alignment=align,
        min_score_margin=margin,
        conflict_mode=str(conflict_mode),
        conflict_margin_override=float(conflict_margin_override),
        min_confirmed_share=float(min_confirmed_share),
        veto_high_power_high_trap=bool(veto_high_power_high_trap),
    )


def suggest_policy_config(trial: Any) -> PolicyConfig:
    kind = str(trial.suggest_categorical("kind", ["veto", "confirm", "margin_or_confirm"]))
    conflict_mode = str(trial.suggest_categorical("conflict_mode", ["allow", "veto", "margin_override"]))
    return build_policy_config(
        kind=kind,
        min_side_net_power=float(trial.suggest_float("min_side_net_power", -0.15, 0.10, step=0.05)),
        min_side_net_over_trap=float(trial.suggest_float("min_side_net_over_trap", -0.50, 0.15, step=0.05)),
        max_trap=float(trial.suggest_float("max_trap", 0.55, 1.00, step=0.05)),
        min_alignment=(0.0 if kind == "veto" else float(trial.suggest_float("min_alignment", 0.0, 0.80, step=0.05))),
        min_score_margin=(0.0 if kind == "veto" else float(trial.suggest_float("min_score_margin", 0.0, 10.0, step=1.0))),
        conflict_mode=conflict_mode,
        conflict_margin_override=(
            float(trial.suggest_float("conflict_margin_override", 4.0, 10.0, step=1.0))
            if conflict_mode == "margin_override"
            else 6.0
        ),
        min_confirmed_share=float(trial.suggest_float("min_confirmed_share", 0.0, 0.80, step=0.05)),
        veto_high_power_high_trap=bool(trial.suggest_categorical("veto_high_power_high_trap", [True, False])),
    )


def policy_config_from_params(params: dict[str, Any]) -> PolicyConfig:
    return build_policy_config(
        kind=str(params.get("kind", "veto")),
        min_side_net_power=float(params.get("min_side_net_power", -0.15)),
        min_side_net_over_trap=float(params.get("min_side_net_over_trap", -0.50)),
        max_trap=float(params.get("max_trap", 0.65)),
        min_alignment=float(params.get("min_alignment", 0.0)),
        min_score_margin=float(params.get("min_score_margin", 0.0)),
        conflict_mode=str(params.get("conflict_mode", "allow")),
        conflict_margin_override=float(params.get("conflict_margin_override", 6.0)),
        min_confirmed_share=float(params.get("min_confirmed_share", 0.0)),
        veto_high_power_high_trap=bool(params.get("veto_high_power_high_trap", True)),
    )


def aggregate_policy_metrics(frame: pd.DataFrame, folds: list[Any], policy: PolicyConfig, *, split_name: str) -> dict[str, Any]:
    parts: list[pd.DataFrame] = []
    for fold in folds:
        dates = getattr(fold, f"{split_name}_dates")
        subset = _subset_by_dates(frame, dates)
        if subset.empty:
            continue
        accept = apply_policy(subset, policy)
        parts.append(subset.assign(policy_accept=accept, fold_id=int(fold.fold_id)))
    if not parts:
        return evaluate_accept_policy(frame.iloc[:0].copy(), [])
    combined = pd.concat(parts, ignore_index=True)
    accept = combined.pop("policy_accept").astype(bool).to_numpy()
    return evaluate_accept_policy(combined, accept)


def _top_trials_payload(study: Any, *, top_n: int) -> list[dict[str, Any]]:
    ranked = [t for t in study.trials if t.value is not None]
    ranked.sort(key=lambda trial: float(trial.value), reverse=True)
    payload: list[dict[str, Any]] = []
    for trial in ranked[: max(1, int(top_n))]:
        payload.append(
            {
                "number": int(trial.number),
                "value": float(trial.value),
                "params": dict(trial.params),
                "user_attrs": dict(trial.user_attrs),
            }
        )
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline Optuna tuner for operator-clean hybrid policy thresholds.")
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
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--timeout-sec", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--study-name", default="operator_clean_hybrid_policy_optuna")
    ap.add_argument("--storage", default="", help="Optional Optuna storage URL.")
    ap.add_argument("--top-trials", type=int, default=10)
    args = ap.parse_args()

    optuna = _import_optuna()
    frame = load_compact_replay_events(
        args.compact_replay_parquet,
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
        horizon_bars=int(args.horizon_bars),
        ensure_sample_weights_present=False,
    )
    if frame.empty:
        raise RuntimeError("No rows available for hybrid policy tuning.")
    frame = ensure_ladder_outcome_columns(frame)

    folds = build_rolling_folds(
        frame,
        train_sessions=int(args.train_sessions),
        val_sessions=int(args.val_sessions),
        test_sessions=int(args.test_sessions),
        step_sessions=int(args.step_sessions),
        min_test_decisive_rows=int(args.min_test_decisive_rows),
    )
    if not folds:
        raise RuntimeError("No valid folds produced for requested policy tuning window.")

    sampler = optuna.samplers.TPESampler(seed=int(args.seed))
    study = optuna.create_study(
        direction="maximize",
        study_name=str(args.study_name),
        storage=str(args.storage or "") or None,
        load_if_exists=bool(args.storage),
        sampler=sampler,
    )

    def objective(trial: Any) -> float:
        policy = suggest_policy_config(trial)
        val_metrics = aggregate_policy_metrics(frame, folds, policy, split_name="val")
        value = policy_utility(
            val_metrics,
            min_coverage=float(args.min_policy_coverage),
            min_accepted_rows=int(args.min_policy_accepted_rows),
        )
        trial.set_user_attr("validation_metrics", val_metrics)
        trial.set_user_attr("policy_name", policy.name)
        return float(value)

    study.optimize(objective, n_trials=int(args.trials), timeout=(None if int(args.timeout_sec) <= 0 else int(args.timeout_sec)))

    best_policy = policy_config_from_params(study.best_trial.params)
    val_metrics = aggregate_policy_metrics(frame, folds, best_policy, split_name="val")
    test_metrics = aggregate_policy_metrics(frame, folds, best_policy, split_name="test")
    lane_a_policy = PolicyConfig(name="lane_a_accept_all", kind="accept_all")
    lane_a_val = aggregate_policy_metrics(frame, folds, lane_a_policy, split_name="val")
    lane_a_test = aggregate_policy_metrics(frame, folds, lane_a_policy, split_name="test")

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
                "min_policy_coverage": float(args.min_policy_coverage),
                "min_policy_accepted_rows": int(args.min_policy_accepted_rows),
                "trials": int(args.trials),
                "timeout_sec": int(args.timeout_sec),
            },
            "fold_count": int(len(folds)),
        },
        "best_trial": {
            "number": int(study.best_trial.number),
            "value": float(study.best_trial.value),
            "params": dict(study.best_trial.params),
            "policy": best_policy.__dict__,
            "validation_metrics": study.best_trial.user_attrs.get("validation_metrics", {}),
        },
        "best_policy_eval": {
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        "lane_a_accept_all": {
            "validation_metrics": lane_a_val,
            "test_metrics": lane_a_test,
        },
        "top_trials": _top_trials_payload(study, top_n=int(args.top_trials)),
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = Path("logs") / f"operator_clean_hybrid_policy_optuna_{ts}.json"
    out_md = Path("logs") / f"operator_clean_hybrid_policy_optuna_{ts}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Operator-Clean Hybrid Policy Optuna",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- best_trial: `{report['best_trial']['number']}`",
        f"- best_value: `{report['best_trial']['value']}`",
        f"- policy_name: `{best_policy.name}`",
        "",
        "## Best Policy Params",
        json.dumps(report["best_trial"]["params"], indent=2),
        "",
        "## Validation Metrics",
        json.dumps(report["best_policy_eval"]["validation_metrics"], indent=2),
        "",
        "## Test Metrics",
        json.dumps(report["best_policy_eval"]["test_metrics"], indent=2),
        "",
        "## Lane A Accept All",
        json.dumps(report["lane_a_accept_all"], indent=2),
        "",
        "## Top Trials",
        json.dumps(report["top_trials"], indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("logs/operator_clean_hybrid_policy_optuna_latest.json").write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    Path("logs/operator_clean_hybrid_policy_optuna_latest.md").write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
