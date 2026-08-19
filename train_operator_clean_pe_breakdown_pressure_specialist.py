#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_contract import FEATURE_COLUMNS, build_feature_frame
from operator_clean.feature_registry import validate_feature_columns
from operator_clean.sample_weights import summarize_sample_weights
from operator_clean.target_ladder import TARGET_LADDER, target_label_col
from operator_clean.training_dataset import build_operator_clean_training_frame, split_chronological
from train_operator_clean_hybrid import _buyer_outcome_summary, _import_ml_deps, _train_side_model


def _ensure_feature_columns(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    missing = [col for col in FEATURE_COLUMNS if col not in work.columns]
    if not missing:
        return work
    feature_frame = build_feature_frame(work.to_dict("records"))
    for col in FEATURE_COLUMNS:
        if col not in work.columns and col in feature_frame.columns:
            work[col] = feature_frame[col].to_numpy()
    return work


def _positive_count(frame: pd.DataFrame, target: str) -> int:
    if target not in frame.columns:
        return 0
    return int(pd.to_numeric(frame[target], errors="coerce").fillna(0).sum())


def _select_threshold(train_rows: pd.DataFrame, quantile: float, floor: float, min_train_rows: int) -> float:
    q = min(0.95, max(0.50, float(quantile)))
    floor_v = min(0.80, max(0.10, float(floor)))
    candidates = []
    score = pd.to_numeric(train_rows.get("pe_breakdown_pressure_score"), errors="coerce").fillna(0.0)
    candidates.append(float(score.quantile(q)))
    candidates.append(max(floor_v, candidates[0] - 0.04))
    candidates.append(max(floor_v, candidates[0] - 0.08))
    candidates.append(floor_v)
    for threshold in candidates:
        rows = int((score >= float(threshold)).sum())
        if rows >= int(min_train_rows):
            return float(threshold)
    return float(floor_v)


def _filtered_splits(split: dict[str, pd.DataFrame], threshold: float) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for key, frame in split.items():
        score = pd.to_numeric(frame.get("pe_breakdown_pressure_score"), errors="coerce").fillna(0.0)
        out[key] = frame.loc[score >= float(threshold)].copy().reset_index(drop=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Train PE breakdown-pressure specialist heads on operator-clean mechanics.")
    ap.add_argument("--db-path", default="data/nifty_options_master.duckdb")
    ap.add_argument("--compact-replay-parquet", default="")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--output-dir", default="models/operator_clean_pe_breakdown_pressure_specialist_v1")
    ap.add_argument("--model-family", default="operator_clean_pe_breakdown_pressure_specialist_v1")
    ap.add_argument("--min-train-rows", type=int, default=100)
    ap.add_argument("--embargo-bars", type=int, default=-1)
    ap.add_argument("--disable-sample-weights", action="store_true")
    ap.add_argument("--top-quantile", type=float, default=0.80)
    ap.add_argument("--score-floor", type=float, default=0.26)
    ap.add_argument("--learning-rate", type=float, default=0.020)
    ap.add_argument("--n-estimators", type=int, default=1400)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--min-child-weight", type=float, default=10.0)
    ap.add_argument("--gamma", type=float, default=0.35)
    ap.add_argument("--subsample", type=float, default=0.74)
    ap.add_argument("--colsample-bytree", type=float, default=0.70)
    ap.add_argument("--colsample-bylevel", type=float, default=0.90)
    ap.add_argument("--colsample-bynode", type=float, default=0.85)
    ap.add_argument("--reg-alpha", type=float, default=0.70)
    ap.add_argument("--reg-lambda", type=float, default=12.0)
    ap.add_argument("--max-bin", type=int, default=1024)
    ap.add_argument("--max-delta-step", type=float, default=1.0)
    ap.add_argument("--early-stopping-rounds", type=int, default=80)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    xgb, log_loss, roc_auc_score = _import_ml_deps()
    output_dir = Path(str(args.output_dir)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if str(args.compact_replay_parquet or "").strip():
        raw = load_compact_replay_events(
            args.compact_replay_parquet,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=args.symbols,
            horizon_bars=args.horizon_bars,
            ensure_sample_weights_present=not bool(args.disable_sample_weights),
        )
    else:
        raw = build_operator_clean_training_frame(
            db_path=args.db_path,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=args.symbols,
            horizon_bars=args.horizon_bars,
        )
    if raw.empty:
        raise RuntimeError("No rows available for PE breakdown-pressure specialist.")

    raw = _ensure_feature_columns(raw)
    if "pe_breakdown_pressure_score" not in raw.columns:
        raise RuntimeError("pe_breakdown_pressure_score missing after feature build.")

    embargo_bars = int(args.horizon_bars) if int(args.embargo_bars) < 0 else int(args.embargo_bars)
    split = split_chronological(raw, embargo_bars=embargo_bars)
    threshold = _select_threshold(
        split["train"],
        quantile=float(args.top_quantile),
        floor=float(args.score_floor),
        min_train_rows=int(args.min_train_rows),
    )
    specialist_split = _filtered_splits(split, threshold)
    if len(specialist_split["train"]) < int(args.min_train_rows):
        raise RuntimeError(
            f"Insufficient PE specialist rows after threshold {threshold:.3f}: {len(specialist_split['train'])}"
        )

    model_params: dict[str, Any] = {
        "n_estimators": int(args.n_estimators),
        "learning_rate": float(args.learning_rate),
        "max_depth": int(args.max_depth),
        "min_child_weight": float(args.min_child_weight),
        "gamma": float(args.gamma),
        "subsample": float(args.subsample),
        "colsample_bytree": float(args.colsample_bytree),
        "colsample_bylevel": float(args.colsample_bylevel),
        "colsample_bynode": float(args.colsample_bynode),
        "reg_alpha": float(args.reg_alpha),
        "reg_lambda": float(args.reg_lambda),
        "max_delta_step": float(args.max_delta_step),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": int(args.max_bin),
        "random_state": 42,
        "n_jobs": int(args.n_jobs),
    }

    model_paths: dict[str, str | None] = {}
    target_results: dict[str, Any] = {}
    for tag, _multiple in TARGET_LADDER:
        result = _train_side_model(
            side="PE",
            target_tag=tag,
            split_frames=specialist_split,
            feature_columns=list(FEATURE_COLUMNS),
            xgb=xgb,
            log_loss=log_loss,
            roc_auc_score=roc_auc_score,
            model_params=model_params,
            early_stopping_rounds=args.early_stopping_rounds,
            use_sample_weights=not bool(args.disable_sample_weights),
            allow_skip=True,
        )
        target_results[tag] = result
        if not bool(result.get("skipped", False)):
            path = output_dir / f"pe_{tag}_model.json"
            result["model"].save_model(str(path))
            model_paths[tag] = str(path)
        else:
            model_paths[tag] = None

    filtered_all = pd.concat(specialist_split.values(), ignore_index=True)
    manifest = {
        "family": str(args.model_family or output_dir.name),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(Path(str(args.db_path)).expanduser().resolve()),
        "compact_replay_parquet": str(Path(str(args.compact_replay_parquet)).expanduser().resolve()) if str(args.compact_replay_parquet or "").strip() else None,
        "source_bounds": {
            "start_date": str(pd.to_datetime(raw["session_date"]).dt.date.min()),
            "end_date": str(pd.to_datetime(raw["session_date"]).dt.date.max()),
        },
        "symbols": sorted(set(str(s) for s in raw["symbol"].dropna().tolist())),
        "horizon_bars": int(args.horizon_bars),
        "embargo_bars": int(embargo_bars),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_registry_validation": validate_feature_columns(FEATURE_COLUMNS).to_dict(),
        "specialist_filter": {
            "lane": "PE_BREAKDOWN_PRESSURE",
            "top_quantile_requested": float(args.top_quantile),
            "score_floor_requested": float(args.score_floor),
            "resolved_threshold": float(threshold),
        },
        "split_rows_before_filter": {name: int(len(frame)) for name, frame in split.items()},
        "split_rows_after_filter": {name: int(len(frame)) for name, frame in specialist_split.items()},
        "label_support_after_filter": {
            target_label_col("pe", tag): _positive_count(filtered_all, target_label_col("pe", tag))
            for tag, _ in TARGET_LADDER
        },
        "buyer_outcome_summary_before_filter": _buyer_outcome_summary(raw),
        "buyer_outcome_summary_after_filter": _buyer_outcome_summary(filtered_all),
        "sample_weight_summary_after_filter": summarize_sample_weights(filtered_all),
        "models": {
            tag: {
                "path": model_paths[tag],
                "skipped": bool(target_results[tag].get("skipped", False)),
                "skip_reason": target_results[tag].get("skip_reason"),
                "metrics": target_results[tag].get("metrics"),
                "monotone_constraints": target_results[tag].get("monotone_constraints"),
                "interaction_constraints": target_results[tag].get("interaction_constraints"),
            }
            for tag, _ in TARGET_LADDER
        },
        "doctrine": {
            "side": "PE",
            "specialist": "breakdown_pressure",
            "promotion_state": "research_only",
            "mirror_logic_state": "removed",
            "formula_state": "experimental_unproven",
            "xgboost_constraints": "monotone + interaction",
        },
    }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print(
        json.dumps(
            {
                "ok": True,
                "manifest": str(manifest_path),
                "threshold": threshold,
                "train_rows": len(specialist_split["train"]),
                "train_positive_1p5x": _positive_count(specialist_split["train"], "y_pe_1p5x"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
