#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_operator_clean_frozen_policy_holdout import resolve_holdout_dates
from analyze_operator_clean_specialist_calibration import (
    _feature_frame,
    _import_ml_deps,
    _isotonic_apply,
    _isotonic_fit,
    _metric_block,
    _recommend_method,
    _resolve_score_field,
    _sigmoid_apply,
    _sigmoid_fit,
    _slug,
    _topk_metrics,
)
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_contract import FEATURE_COLUMNS
from operator_clean.target_ladder import TARGET_LADDER, target_label_col, target_mae_col, target_minutes_col
from train_operator_clean_hybrid import _train_side_model


def _default_model_params(side: str) -> dict[str, Any]:
    if str(side).upper() == "CE":
        return {
            "n_estimators": 1400,
            "learning_rate": 0.022,
            "max_depth": 3,
            "min_child_weight": 10.0,
            "gamma": 0.30,
            "subsample": 0.75,
            "colsample_bytree": 0.72,
            "colsample_bylevel": 0.90,
            "colsample_bynode": 0.85,
            "reg_alpha": 0.60,
            "reg_lambda": 10.0,
            "max_delta_step": 1.0,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_bin": 1024,
            "random_state": 42,
            "n_jobs": 8,
        }
    return {
        "n_estimators": 1400,
        "learning_rate": 0.020,
        "max_depth": 3,
        "min_child_weight": 10.0,
        "gamma": 0.35,
        "subsample": 0.74,
        "colsample_bytree": 0.70,
        "colsample_bylevel": 0.90,
        "colsample_bynode": 0.85,
        "reg_alpha": 0.70,
        "reg_lambda": 12.0,
        "max_delta_step": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": 1024,
        "random_state": 42,
        "n_jobs": 8,
    }


def _split_train_val_dates(calibration_dates: list[str]) -> tuple[list[str], list[str]]:
    if len(calibration_dates) < 4:
        return [], []
    val_n = max(2, min(4, len(calibration_dates) // 4))
    val_n = min(val_n, len(calibration_dates) - 1)
    return calibration_dates[:-val_n], calibration_dates[-val_n:]


def _subset(frame: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    return frame.loc[frame["session_date"].astype(str).isin(dates)].copy().reset_index(drop=True)


def _calibrated_test_probs(
    raw_val: np.ndarray,
    y_val: np.ndarray,
    raw_test: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    _xgb, LogisticRegression, IsotonicRegression, log_loss, roc_auc_score = _import_ml_deps()
    sigmoid_model = _sigmoid_fit(raw_val, y_val, LogisticRegression)
    isotonic_model = _isotonic_fit(raw_val, y_val, IsotonicRegression)
    sig_val = _sigmoid_apply(sigmoid_model, raw_val)
    iso_val = _isotonic_apply(isotonic_model, raw_val)
    val_metrics = {
        "raw": _metric_block(y_val, raw_val, log_loss, roc_auc_score),
        "sigmoid": _metric_block(y_val, sig_val, log_loss, roc_auc_score),
        "isotonic": _metric_block(y_val, iso_val, log_loss, roc_auc_score),
    }
    chosen, selection_reason, best_validation = _recommend_method(
        val_metrics,
        val_rows=int(len(y_val)),
        val_positives=int(np.sum(y_val == 1)),
    )
    calibrated_test = {
        "raw": raw_test,
        "sigmoid": _sigmoid_apply(sigmoid_model, raw_test),
        "isotonic": _isotonic_apply(isotonic_model, raw_test),
    }
    return calibrated_test, {
        "chosen_method": chosen,
        "selection_reason": selection_reason,
        "best_validation_method": best_validation,
        "validation": val_metrics,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Operator Clean Specialist Extended Holdout",
        "",
        f"- Family: `{report['family']}`",
        f"- Side: `{report['side']}`",
        f"- Replay: `{report['scope']['replay_parquet']}`",
        f"- Threshold: `{report['scope']['threshold']:.6f}`",
        "",
    ]
    for fold in report["holdout_windows"]:
        lines.extend(
            [
                f"## Holdout {fold['holdout_sessions']} Sessions",
                f"- Holdout dates: `{fold['holdout_dates']}`",
                f"- Rows after filter: train=`{fold['rows_after_filter']['train']}`, val=`{fold['rows_after_filter']['val']}`, holdout=`{fold['rows_after_filter']['holdout']}`",
            ]
        )
        for tag, block in fold["targets"].items():
            lines.append(
                f"- {tag}: calibration=`{block['calibration']['chosen_method']}` "
                f"holdout logloss=`{block['test_metrics'][block['calibration']['chosen_method']]['logloss']}` "
                f"top3=`{block['topk_selected_side']['top3']['hit_rate']}`"
            )
        lines.append("")
    lines.extend(
        [
            "## Lock",
            "- This is a frozen extended-holdout research proof.",
            "- No live gate or sizing promotion is implied by this report.",
            "",
        ]
    )
    return "\n".join(lines)


def _json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, default=str) + "\n"


def run_audit(
    manifest_path: Path,
    *,
    replay_parquet: Path | None = None,
    output_dir: Path | None = None,
    holdout_sessions_list: list[int] | None = None,
    targets: list[str] | None = None,
) -> dict[str, Any]:
    xgb, _lr, _iso, log_loss, roc_auc_score = _import_ml_deps()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    family = str(manifest.get("family") or manifest_path.parent.name)
    side = str((manifest.get("doctrine") or {}).get("side") or "").upper()
    if side not in {"CE", "PE"}:
        raise RuntimeError(f"Missing side in manifest {manifest_path}")
    replay = replay_parquet or Path(str(manifest.get("compact_replay_parquet") or "")).expanduser()
    if not replay.exists():
        raise RuntimeError(f"Replay parquet not found: {replay}")

    threshold = float((manifest.get("specialist_filter") or {}).get("resolved_threshold"))
    score_field = _resolve_score_field(manifest)
    feature_columns = [str(col) for col in (manifest.get("feature_columns") or FEATURE_COLUMNS)]
    selected_targets = targets or ["1p2x", "1p3x", "1p5x"]
    holdout_windows = holdout_sessions_list or [5, 8, 10, 12]
    raw = load_compact_replay_events(str(replay), horizon_bars=int(manifest.get("horizon_bars") or 4))
    if raw.empty:
        raise RuntimeError("No rows available for extended holdout audit.")

    side_lower = side.lower()
    fold_reports: list[dict[str, Any]] = []
    model_params = _default_model_params(side)
    out_dir = output_dir or Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)

    for holdout_sessions in holdout_windows:
        calibration_dates, holdout_dates = resolve_holdout_dates(raw, holdout_sessions=int(holdout_sessions))
        train_dates, val_dates = _split_train_val_dates(calibration_dates)
        if not train_dates or not val_dates or not holdout_dates:
            continue

        train = _subset(raw, train_dates)
        val = _subset(raw, val_dates)
        holdout = _subset(raw, holdout_dates)
        score_train = pd.to_numeric(train.get(score_field), errors="coerce").fillna(0.0)
        score_val = pd.to_numeric(val.get(score_field), errors="coerce").fillna(0.0)
        score_holdout = pd.to_numeric(holdout.get(score_field), errors="coerce").fillna(0.0)
        train_f = train.loc[score_train >= threshold].copy().reset_index(drop=True)
        val_f = val.loc[score_val >= threshold].copy().reset_index(drop=True)
        holdout_f = holdout.loc[score_holdout >= threshold].copy().reset_index(drop=True)
        if train_f.empty or val_f.empty or holdout_f.empty:
            continue

        fold_payload = {
            "holdout_sessions": int(holdout_sessions),
            "train_dates": train_dates,
            "val_dates": val_dates,
            "holdout_dates": holdout_dates,
            "rows_after_filter": {
                "train": int(len(train_f)),
                "val": int(len(val_f)),
                "holdout": int(len(holdout_f)),
            },
            "targets": {},
        }

        for tag in selected_targets:
            result = _train_side_model(
                side=side,
                target_tag=tag,
                split_frames={"train": train_f, "val": val_f, "test": holdout_f},
                feature_columns=list(feature_columns),
                xgb=xgb,
                log_loss=log_loss,
                roc_auc_score=roc_auc_score,
                model_params=model_params,
                early_stopping_rounds=80,
                use_sample_weights=True,
                allow_skip=True,
            )
            if bool(result.get("skipped", False)):
                fold_payload["targets"][tag] = {
                    "skipped": True,
                    "skip_reason": result.get("skip_reason"),
                    "metrics": result.get("metrics"),
                }
                continue

            model = result["model"]
            target_col = target_label_col(side_lower, tag)
            minutes_col = target_minutes_col(side_lower, tag)
            mae_col = target_mae_col(side_lower, tag)
            X_val = _feature_frame(val_f, feature_columns)
            X_holdout = _feature_frame(holdout_f, feature_columns)
            y_val = pd.to_numeric(val_f[target_col], errors="coerce").fillna(0).astype(int).to_numpy()
            y_holdout = pd.to_numeric(holdout_f[target_col], errors="coerce").fillna(0).astype(int).to_numpy()
            raw_val = model.predict_proba(X_val)[:, 1]
            raw_holdout = model.predict_proba(X_holdout)[:, 1]
            holdout_probs, calibration = _calibrated_test_probs(raw_val, y_val, raw_holdout)
            holdout_ranked = holdout_f.copy()
            holdout_ranked["audit_prob"] = holdout_probs[str(calibration["chosen_method"])]
            selected_rows = holdout_ranked.loc[
                holdout_ranked["baseline_selected_side"].astype(str).str.upper().eq(side)
            ].copy()
            test_metrics = {
                "raw": _metric_block(y_holdout, holdout_probs["raw"], log_loss, roc_auc_score),
                "sigmoid": _metric_block(y_holdout, holdout_probs["sigmoid"], log_loss, roc_auc_score),
                "isotonic": _metric_block(y_holdout, holdout_probs["isotonic"], log_loss, roc_auc_score),
            }

            fold_payload["targets"][tag] = {
                "skipped": False,
                "train_metrics": result.get("metrics"),
                "calibration": calibration,
                "test_metrics": test_metrics,
                "topk_selected_side": _topk_metrics(
                    selected_rows,
                    "audit_prob",
                    target_col,
                    minutes_col,
                    mae_col,
                ),
                "holdout_positive_count": int(np.sum(y_holdout == 1)),
                "holdout_selected_side_rows": int(len(selected_rows)),
            }

        fold_reports.append(fold_payload)

    report = {
        "family": family,
        "side": side,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "manifest_path": str(manifest_path),
            "replay_parquet": str(replay),
            "date_min": str(pd.to_datetime(raw["session_date"]).dt.date.min()),
            "date_max": str(pd.to_datetime(raw["session_date"]).dt.date.max()),
            "threshold": threshold,
            "score_field": score_field,
            "targets": list(selected_targets),
        },
        "holdout_windows": fold_reports,
        "lock": {"mode": "research_only", "promotion": "none"},
    }

    slug = _slug(f"{family}_extended_holdout")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"operator_clean_specialist_extended_holdout_{slug}_{ts}.json"
    md_path = out_dir / f"operator_clean_specialist_extended_holdout_{slug}_{ts}.md"
    json_path.write_text(_json_text(report), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    (out_dir / f"operator_clean_specialist_extended_holdout_{slug}_latest.json").write_text(
        _json_text(report), encoding="utf-8"
    )
    (out_dir / f"operator_clean_specialist_extended_holdout_{slug}_latest.md").write_text(
        _render_markdown(report), encoding="utf-8"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Run extended frozen holdout proof for specialist lanes.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--replay-parquet", default="")
    ap.add_argument("--holdout-sessions-list", default="5,8,10,12")
    ap.add_argument("--targets", default="1p2x,1p3x,1p5x")
    ap.add_argument("--output-dir", default="logs")
    args = ap.parse_args()

    holdout_sessions_list = [int(str(x).strip()) for x in str(args.holdout_sessions_list or "").split(",") if str(x).strip()]
    targets = [str(x).strip() for x in str(args.targets or "").split(",") if str(x).strip()]
    report = run_audit(
        manifest_path=Path(str(args.manifest)).expanduser().resolve(),
        replay_parquet=Path(str(args.replay_parquet)).expanduser().resolve() if str(args.replay_parquet or "").strip() else None,
        output_dir=Path(str(args.output_dir)).expanduser().resolve(),
        holdout_sessions_list=holdout_sessions_list,
        targets=targets,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "family": report["family"],
                "holdout_windows": [item["holdout_sessions"] for item in report["holdout_windows"]],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
