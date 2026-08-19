#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_operator_clean_rolling_ablation import _attach_train_labels, _compact_slice_metrics, _predict_side
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_contract import FEATURE_COLUMNS
from operator_clean.target_ladder import ensure_ladder_outcome_columns
from operator_clean.training_dataset import build_operator_clean_training_frame, split_chronological
from train_operator_clean_hybrid import _import_ml_deps, _train_side_model


def _import_optuna() -> Any:
    try:
        import optuna
    except Exception as exc:
        raise RuntimeError(
            "Optuna is required for offline hybrid tuning. "
            "Install optuna in the selected Python environment before running this script."
        ) from exc
    return optuna


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    if not np.isfinite(out):
        return float(default)
    return float(out)


def _mean_existing(values: list[float | None], default: float = 0.0) -> float:
    finite = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not finite:
        return float(default)
    return float(np.mean(finite))


def _speed_bonus(minutes: Any, *, scale: float) -> float:
    mins = _safe_float(minutes, np.nan)
    if not np.isfinite(mins) or mins <= 0.0:
        return 0.0
    return float(1.0 / (1.0 + (mins / float(scale))))


def _adverse_penalty(mae_pct: Any, *, scale: float) -> float:
    adverse = _safe_float(mae_pct, 0.0)
    adverse = abs(min(0.0, adverse))
    return float(min(1.0, adverse / float(scale)))


def suggest_xgb_params(
    trial: Any,
    *,
    allow_dart: bool,
    n_jobs: int,
    profile: str = "full",
) -> dict[str, Any]:
    booster_choices = ["gbtree", "dart"] if allow_dart else ["gbtree"]
    booster = str(trial.suggest_categorical("booster", booster_choices))
    if booster not in booster_choices:
        booster = booster_choices[0]
    if str(profile) == "pilot":
        n_estimators_low = 150
        n_estimators_high = 450
        max_depth_low = 2
        max_depth_high = 3
        max_bin_low = 256
        max_bin_high = 512
    else:
        n_estimators_low = 600
        n_estimators_high = 1800
        max_depth_low = 2
        max_depth_high = 4
        max_bin_low = 256
        max_bin_high = 1536
    params: dict[str, Any] = {
        "n_estimators": int(trial.suggest_int("n_estimators", n_estimators_low, n_estimators_high, step=50 if str(profile) == "pilot" else 100)),
        "learning_rate": float(trial.suggest_float("learning_rate", 0.015, 0.05, log=True)),
        "max_depth": int(trial.suggest_int("max_depth", max_depth_low, max_depth_high)),
        "min_child_weight": float(trial.suggest_float("min_child_weight", 8.0, 20.0)),
        "gamma": float(trial.suggest_float("gamma", 0.10, 0.80)),
        "subsample": float(trial.suggest_float("subsample", 0.55, 0.90)),
        "colsample_bytree": float(trial.suggest_float("colsample_bytree", 0.55, 0.90)),
        "colsample_bylevel": float(trial.suggest_float("colsample_bylevel", 0.75, 1.00)),
        "colsample_bynode": float(trial.suggest_float("colsample_bynode", 0.75, 1.00)),
        "reg_alpha": float(trial.suggest_float("reg_alpha", 0.10, 1.25)),
        "reg_lambda": float(trial.suggest_float("reg_lambda", 4.0, 18.0)),
        "max_delta_step": float(trial.suggest_float("max_delta_step", 0.50, 2.00)),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": int(trial.suggest_int("max_bin", max_bin_low, max_bin_high, step=64 if str(profile) == "pilot" else 128)),
        "random_state": 42,
        "n_jobs": int(n_jobs),
        "booster": booster,
    }
    if booster == "dart":
        params.update(
            {
                "rate_drop": float(trial.suggest_float("dart_rate_drop", 0.05, 0.25)),
                "skip_drop": float(trial.suggest_float("dart_skip_drop", 0.30, 0.70)),
                "sample_type": str(trial.suggest_categorical("dart_sample_type", ["uniform", "weighted"])),
                "normalize_type": str(trial.suggest_categorical("dart_normalize_type", ["tree", "forest"])),
                "one_drop": bool(trial.suggest_categorical("dart_one_drop", [False, True])),
            }
        )
    return params


def buyer_validation_utility(
    selection_metrics: dict[str, Any],
    ce_head_metrics: dict[str, Any],
    pe_head_metrics: dict[str, Any],
    *,
    profile: str,
) -> float:
    hit15 = _safe_float(selection_metrics.get("chosen_hit_rate_1p5x"))
    hit20 = _safe_float(selection_metrics.get("chosen_hit_rate_2p0x"))
    decisive = _safe_float(selection_metrics.get("decisive_accuracy"))
    balanced = _safe_float(selection_metrics.get("balanced_accuracy_side"))
    wrong_side = _mean_existing(
        [
            selection_metrics.get("wrong_pe_when_actual_ce"),
            selection_metrics.get("wrong_ce_when_actual_pe"),
        ]
    )
    avg_logloss = _mean_existing(
        [
            ce_head_metrics.get("val_logloss"),
            pe_head_metrics.get("val_logloss"),
        ],
        default=1.0,
    )
    speed15 = _speed_bonus(selection_metrics.get("median_minutes_to_1p5x_hit"), scale=60.0)
    speed20 = _speed_bonus(selection_metrics.get("median_minutes_to_2p0x_hit"), scale=90.0)
    adverse15 = _adverse_penalty(selection_metrics.get("median_mae_before_1p5x_hit"), scale=10.0)
    adverse20 = _adverse_penalty(selection_metrics.get("median_mae_before_2p0x_hit"), scale=14.0)

    if profile == "buyer_balanced":
        return (
            0.90 * hit15
            + 0.60 * hit20
            + 0.18 * decisive
            + 0.12 * balanced
            + 0.08 * speed15
            + 0.06 * speed20
            - 0.08 * avg_logloss
            - 0.10 * wrong_side
            - 0.06 * adverse15
            - 0.03 * adverse20
        )
    if profile == "logloss_guarded":
        return (
            0.75 * hit15
            + 0.30 * hit20
            + 0.15 * decisive
            + 0.08 * balanced
            + 0.06 * speed15
            - 0.16 * avg_logloss
            - 0.08 * wrong_side
            - 0.05 * adverse15
        )
    return (
        1.00 * hit15
        + 0.45 * hit20
        + 0.18 * decisive
        + 0.10 * balanced
        + 0.08 * speed15
        + 0.04 * speed20
        - 0.08 * avg_logloss
        - 0.10 * wrong_side
        - 0.06 * adverse15
        - 0.02 * adverse20
    )


def _load_frame(args: argparse.Namespace) -> pd.DataFrame:
    if str(args.compact_replay_parquet or "").strip():
        frame = load_compact_replay_events(
            args.compact_replay_parquet,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=args.symbols,
            horizon_bars=int(args.horizon_bars),
            ensure_sample_weights_present=not bool(args.disable_sample_weights),
        )
    else:
        frame = build_operator_clean_training_frame(
            db_path=args.db_path,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=args.symbols,
            horizon_bars=int(args.horizon_bars),
        )
    if frame.empty:
        raise RuntimeError("No training rows available for requested tuning window.")
    return ensure_ladder_outcome_columns(frame)


def _run_side_models(
    split_frames: dict[str, pd.DataFrame],
    *,
    xgb: Any,
    log_loss: Any,
    roc_auc_score: Any,
    model_params: dict[str, Any],
    early_stopping_rounds: int,
    use_sample_weights: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ce_result = _train_side_model(
        side="CE",
        target_tag="1p5x",
        split_frames=split_frames,
        feature_columns=list(FEATURE_COLUMNS),
        xgb=xgb,
        log_loss=log_loss,
        roc_auc_score=roc_auc_score,
        model_params=model_params,
        early_stopping_rounds=early_stopping_rounds,
        use_sample_weights=use_sample_weights,
    )
    pe_result = _train_side_model(
        side="PE",
        target_tag="1p5x",
        split_frames=split_frames,
        feature_columns=list(FEATURE_COLUMNS),
        xgb=xgb,
        log_loss=log_loss,
        roc_auc_score=roc_auc_score,
        model_params=model_params,
        early_stopping_rounds=early_stopping_rounds,
        use_sample_weights=use_sample_weights,
    )
    ce_result = _attach_train_labels(ce_result, split_frames["train"], "y_ce_1p5x")
    pe_result = _attach_train_labels(pe_result, split_frames["train"], "y_pe_1p5x")
    return ce_result, pe_result


def _selection_metrics_for_split(
    split_rows: pd.DataFrame,
    *,
    ce_result: dict[str, Any],
    pe_result: dict[str, Any],
) -> dict[str, Any]:
    pred_side, _, _ = _predict_side(
        feature_columns=list(FEATURE_COLUMNS),
        test_rows=split_rows,
        ce_result=ce_result,
        pe_result=pe_result,
    )
    metrics = _compact_slice_metrics(eval_df=split_rows, pred_side=pred_side)
    metrics["predicted_ce_rows"] = int(np.sum(pred_side == "CE"))
    metrics["predicted_pe_rows"] = int(np.sum(pred_side == "PE"))
    return metrics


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


def _recommended_train_command(args: argparse.Namespace, best_params: dict[str, Any]) -> str:
    cmd: list[str] = [
        "./venv/bin/python",
        "train_operator_clean_hybrid.py",
    ]
    if str(args.compact_replay_parquet or "").strip():
        cmd.extend(["--compact-replay-parquet", str(args.compact_replay_parquet)])
    else:
        cmd.extend(["--db-path", str(args.db_path)])
    for flag, value in (
        ("--start-date", args.start_date),
        ("--end-date", args.end_date),
        ("--symbols", args.symbols),
        ("--horizon-bars", str(args.horizon_bars)),
        ("--embargo-bars", str(args.embargo_bars)),
        ("--output-dir", str(args.output_dir)),
        ("--model-family", str(args.model_family)),
        ("--n-jobs", str(args.n_jobs)),
        ("--booster", str(best_params.get("booster", "gbtree"))),
        ("--learning-rate", str(best_params["learning_rate"])),
        ("--n-estimators", str(best_params["n_estimators"])),
        ("--max-depth", str(best_params["max_depth"])),
        ("--min-child-weight", str(best_params["min_child_weight"])),
        ("--gamma", str(best_params["gamma"])),
        ("--subsample", str(best_params["subsample"])),
        ("--colsample-bytree", str(best_params["colsample_bytree"])),
        ("--colsample-bylevel", str(best_params["colsample_bylevel"])),
        ("--colsample-bynode", str(best_params["colsample_bynode"])),
        ("--reg-alpha", str(best_params["reg_alpha"])),
        ("--reg-lambda", str(best_params["reg_lambda"])),
        ("--max-bin", str(best_params["max_bin"])),
        ("--max-delta-step", str(best_params["max_delta_step"])),
        ("--early-stopping-rounds", str(args.early_stopping_rounds)),
    ):
        if value is not None and str(value) != "":
            cmd.extend([flag, str(value)])
    if bool(args.disable_sample_weights):
        cmd.append("--disable-sample-weights")
    if best_params.get("booster") == "dart":
        cmd.extend(["--dart-rate-drop", str(best_params["rate_drop"])])
        cmd.extend(["--dart-skip-drop", str(best_params["skip_drop"])])
        cmd.extend(["--dart-sample-type", str(best_params["sample_type"])])
        cmd.extend(["--dart-normalize-type", str(best_params["normalize_type"])])
        if bool(best_params.get("one_drop")):
            cmd.append("--dart-one-drop")
    return shlex.join(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline Optuna tuner for operator-clean hybrid CE/PE 1.5x heads.")
    ap.add_argument("--db-path", default="data/nifty_options_master.duckdb")
    ap.add_argument("--compact-replay-parquet", default="", help="Preferred tuning source when compact replay is available.")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--min-train-rows", type=int, default=250)
    ap.add_argument("--embargo-bars", type=int, default=-1)
    ap.add_argument("--disable-sample-weights", action="store_true")
    ap.add_argument("--early-stopping-rounds", type=int, default=80)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--timeout-sec", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-dart", action="store_true", help="Search DART as an offline challenger; baseline remains gbtree.")
    ap.add_argument(
        "--search-profile",
        choices=["full", "pilot"],
        default="full",
        help="Use pilot for a bounded faster Optuna sweep with smaller tree budgets.",
    )
    ap.add_argument(
        "--utility-profile",
        choices=["buyer_1p5x_primary", "buyer_balanced", "logloss_guarded"],
        default="buyer_1p5x_primary",
    )
    ap.add_argument("--study-name", default="operator_clean_hybrid_optuna")
    ap.add_argument("--storage", default="", help="Optional Optuna storage URL.")
    ap.add_argument("--top-trials", type=int, default=10)
    ap.add_argument("--output-dir", default="models/operator_clean_hybrid_optuna_best")
    ap.add_argument("--model-family", default="operator_clean_hybrid_optuna_best")
    args = ap.parse_args()

    optuna = _import_optuna()
    xgb, log_loss, roc_auc_score = _import_ml_deps()

    raw = _load_frame(args)
    embargo_bars = int(args.horizon_bars) if int(args.embargo_bars) < 0 else int(args.embargo_bars)
    split = split_chronological(raw, embargo_bars=embargo_bars)
    if len(split["train"]) < int(args.min_train_rows):
        raise RuntimeError(
            f"Insufficient train rows ({len(split['train'])}) for stable operator-clean tuning."
        )
    if split["val"].empty or split["test"].empty:
        raise RuntimeError("Validation/test split is empty; widen the date window before tuning.")

    sampler = optuna.samplers.TPESampler(seed=int(args.seed))
    study = optuna.create_study(
        direction="maximize",
        study_name=str(args.study_name),
        storage=str(args.storage or "") or None,
        load_if_exists=bool(args.storage),
        sampler=sampler,
    )

    def objective(trial: Any) -> float:
        model_params = suggest_xgb_params(
            trial,
            allow_dart=bool(args.allow_dart),
            n_jobs=int(args.n_jobs),
            profile=str(args.search_profile),
        )
        ce_result, pe_result = _run_side_models(
            split,
            xgb=xgb,
            log_loss=log_loss,
            roc_auc_score=roc_auc_score,
            model_params=model_params,
            early_stopping_rounds=int(args.early_stopping_rounds),
            use_sample_weights=not bool(args.disable_sample_weights),
        )
        selection_metrics = _selection_metrics_for_split(split["val"], ce_result=ce_result, pe_result=pe_result)
        utility = buyer_validation_utility(
            selection_metrics,
            ce_result["metrics"],
            pe_result["metrics"],
            profile=str(args.utility_profile),
        )
        trial.set_user_attr("selection_metrics", selection_metrics)
        trial.set_user_attr("ce_metrics", ce_result["metrics"])
        trial.set_user_attr("pe_metrics", pe_result["metrics"])
        return float(utility)

    study.optimize(objective, n_trials=int(args.trials), timeout=(None if int(args.timeout_sec) <= 0 else int(args.timeout_sec)))

    best_params = suggest_xgb_params(
        type(
            "_BestTrialShim",
            (),
            {
                "suggest_categorical": lambda self, name, choices: study.best_params.get(name, choices[0]),
                "suggest_int": lambda self, name, low, high, step=1: int(study.best_params.get(name, low)),
                "suggest_float": lambda self, name, low, high, step=None, log=False: float(study.best_params.get(name, low)),
            },
        )(),
        allow_dart=bool(args.allow_dart),
        n_jobs=int(args.n_jobs),
        profile=str(args.search_profile),
    )
    ce_best, pe_best = _run_side_models(
        split,
        xgb=xgb,
        log_loss=log_loss,
        roc_auc_score=roc_auc_score,
        model_params=best_params,
        early_stopping_rounds=int(args.early_stopping_rounds),
        use_sample_weights=not bool(args.disable_sample_weights),
    )
    val_metrics = _selection_metrics_for_split(split["val"], ce_result=ce_best, pe_result=pe_best)
    test_metrics = _selection_metrics_for_split(split["test"], ce_result=ce_best, pe_result=pe_best)
    best_utility = buyer_validation_utility(
        val_metrics,
        ce_best["metrics"],
        pe_best["metrics"],
        profile=str(args.utility_profile),
    )

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "db_path": str(Path(str(args.db_path)).expanduser().resolve()),
            "compact_replay_parquet": str(args.compact_replay_parquet),
            "start_date": args.start_date,
            "end_date": args.end_date,
            "symbols": [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()],
            "horizon_bars": int(args.horizon_bars),
            "embargo_bars": int(embargo_bars),
            "split_rows": {name: int(len(rows)) for name, rows in split.items()},
            "sample_weights_enabled": not bool(args.disable_sample_weights),
            "allow_dart": bool(args.allow_dart),
            "search_profile": str(args.search_profile),
            "utility_profile": str(args.utility_profile),
            "trials": int(args.trials),
            "timeout_sec": int(args.timeout_sec),
        },
        "best_trial": {
            "number": int(study.best_trial.number),
            "value": float(study.best_trial.value),
            "params": dict(study.best_trial.params),
            "selection_metrics_val": study.best_trial.user_attrs.get("selection_metrics", {}),
            "ce_head_metrics_val": study.best_trial.user_attrs.get("ce_metrics", {}),
            "pe_head_metrics_val": study.best_trial.user_attrs.get("pe_metrics", {}),
        },
        "best_replay_eval": {
            "utility_val": float(best_utility),
            "selection_metrics_val": val_metrics,
            "selection_metrics_test": test_metrics,
            "ce_head_metrics": ce_best["metrics"],
            "pe_head_metrics": pe_best["metrics"],
        },
        "recommended_train_command": _recommended_train_command(args, best_params),
        "top_trials": _top_trials_payload(study, top_n=int(args.top_trials)),
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = Path("logs") / f"operator_clean_hybrid_optuna_tune_{ts}.json"
    out_md = Path("logs") / f"operator_clean_hybrid_optuna_tune_{ts}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Operator-Clean Hybrid Optuna Tune",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- best_trial: `{report['best_trial']['number']}`",
        f"- best_value: `{report['best_trial']['value']}`",
        f"- booster: `{best_params.get('booster', 'gbtree')}`",
        f"- utility_profile: `{args.utility_profile}`",
        "",
        "## Best Trial Params",
        json.dumps(report["best_trial"]["params"], indent=2),
        "",
        "## Validation Selection Metrics",
        json.dumps(report["best_replay_eval"]["selection_metrics_val"], indent=2),
        "",
        "## Test Selection Metrics",
        json.dumps(report["best_replay_eval"]["selection_metrics_test"], indent=2),
        "",
        "## Recommended Train Command",
        report["recommended_train_command"],
        "",
        "## Top Trials",
        json.dumps(report["top_trials"], indent=2),
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("logs/operator_clean_hybrid_optuna_tune_latest.json").write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    Path("logs/operator_clean_hybrid_optuna_tune_latest.md").write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
