#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import sandbox_cepe_futures_include_exclude_research as idx_cepe
import sandbox_eod15m_side_weight_fusion_research as fusion
import sandbox_mission_loss_ttm_deep_decode as mission
import sandbox_router_specialist_rollback_compare as router
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

CORE_EOD_4 = [
    "eod_prev_ret_pct",
    "eod_prev_abs_ret_pct",
    "eod_prev_range_pct",
    "eod_prev_rv_ratio",
]
FLOW_OI_4 = [
    "eod_prev_vol_jump_5",
    "eod_prev_oi_jump_5",
    "eod_prev_flow_imbalance",
    "eod_prev_oi_imbalance",
]
SHARE_MTE_4 = [
    "eod_prev_ce_share",
    "eod_prev_pe_share",
    "eod_prev_mte_min_near",
    "eod_prev_mte_min_med",
]

CANDIDATE_EOD_SETS: Dict[str, List[str]] = {
    "shadow_full_eod_12": list(fusion.EOD_PREV_FEATURES),
    "shadow_core_eod_4": list(CORE_EOD_4),
    "shadow_flow_oi_4": list(FLOW_OI_4),
    "shadow_share_mte_4": list(SHARE_MTE_4),
    "shadow_core_plus_flow_8": list(CORE_EOD_4 + FLOW_OI_4),
    "shadow_core_plus_share_mte_8": list(CORE_EOD_4 + SHARE_MTE_4),
}


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _patch_db_path(db_path: Path) -> None:
    db_path = Path(db_path)
    fusion.DB_PATH = db_path
    fusion.futreg.DB_PATH = db_path
    fusion.stk_cepe.DB_PATH = db_path
    fusion.mission.DB_PATH = db_path
    mission.DB_PATH = db_path
    idx_cepe.futreg.DB_PATH = db_path


def _build_index_frame() -> pd.DataFrame:
    eod_ctx = fusion._load_prev_eod_context()
    frame = fusion._enrich_with_eod(fusion.build_index_events_extended(), eod_ctx, gap_col="gap_pct")
    frame = frame.loc[frame["symbol"] == "NIFTY"].copy().reset_index(drop=True)
    return frame.sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)


def _score_target(train_df: pd.DataFrame, target_df: pd.DataFrame, eod_cols: Sequence[str]) -> pd.DataFrame:
    out = target_df.copy().reset_index(drop=True)
    out["proba_option_pe"] = fusion._fit_predict_proba(train_df, out, idx_cepe.OPTION_FEATURES)
    out["proba_intraday_pe"] = fusion._fit_predict_proba(train_df, out, fusion.INDEX_INTRADAY_FEATURES)
    out["proba_eod_pe"] = fusion._fit_predict_proba(train_df, out, list(eod_cols))
    return out


def _eval_weights(df: pd.DataFrame, weights: Dict[str, float], *, lane_tag: str) -> Dict[str, Any]:
    pred = router._segment_pred(df, weights)
    lane = np.where(pred == "CE", f"{lane_tag}_CE", f"{lane_tag}_PE").astype(object)
    return router._evaluate_candidate(df, pred, lane)


def _delta(new: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "chosen_side_accuracy",
        "chosen_side_hit_rate_1p3x",
        "chosen_side_hit_rate_1p5x",
        "chosen_side_hit_rate_2p0x",
        "chosen_side_median_minutes_to_1p5x",
        "chosen_side_mae_before_1p5x_median_pct",
        "objective_score",
        "signal_rate",
        "selected",
    )
    out: Dict[str, Any] = {}
    for key in keys:
        a = new.get(key)
        b = old.get(key)
        if a is None or b is None:
            out[key] = None
        else:
            out[key] = roundish(float(a) - float(b))
    return jsonify(out)


def _coverage(frame: pd.DataFrame) -> Dict[str, Any]:
    return jsonify(
        {
            "events": int(len(frame)),
            "date_min": str(frame["date"].min()) if not frame.empty else None,
            "date_max": str(frame["date"].max()) if not frame.empty else None,
            "unique_dates": int(frame["date"].nunique()) if not frame.empty else 0,
            "label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()} if not frame.empty else {},
        }
    )


def _fold_ranges(unique_dates: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> Dict[str, Any]:
    train_dates = unique_dates[train_idx]
    test_dates = unique_dates[test_idx]
    return {
        "train_start": str(train_dates.min()),
        "train_end": str(train_dates.max()),
        "test_start": str(test_dates.min()),
        "test_end": str(test_dates.max()),
        "train_days": int(len(train_dates)),
        "test_days": int(len(test_dates)),
    }


def _aggregate_variant_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    gaps = [float((r.get("overfit_gap_train_minus_test") or {}).get("chosen_side_hit_rate_1p5x") or 0.0) for r in rows]
    deltas_cur_15 = [float((r.get("test_delta_vs_current_like") or {}).get("chosen_side_hit_rate_1p5x") or 0.0) for r in rows]
    deltas_cur_obj = [float((r.get("test_delta_vs_current_like") or {}).get("objective_score") or 0.0) for r in rows]
    deltas_full_15 = [float((r.get("test_delta_vs_shadow_full") or {}).get("chosen_side_hit_rate_1p5x") or 0.0) for r in rows]
    deltas_full_obj = [float((r.get("test_delta_vs_shadow_full") or {}).get("objective_score") or 0.0) for r in rows]
    return jsonify(
        {
            "folds": int(len(rows)),
            "mean_overfit_gap_1p5x": roundish(float(np.mean(gaps))),
            "mean_test_delta_vs_current_like_1p5x": roundish(float(np.mean(deltas_cur_15))),
            "mean_test_delta_vs_current_like_objective": roundish(float(np.mean(deltas_cur_obj))),
            "mean_test_delta_vs_shadow_full_1p5x": roundish(float(np.mean(deltas_full_15))),
            "mean_test_delta_vs_shadow_full_objective": roundish(float(np.mean(deltas_full_obj))),
            "positive_vs_current_like_folds_1p5x": int(sum(1 for x in deltas_cur_15 if x > 0.0)),
            "positive_vs_shadow_full_folds_1p5x": int(sum(1 for x in deltas_full_15 if x > 0.0)),
        }
    )


def _recommend(variants: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    full = variants.get("shadow_full_eod_12") or {}
    full_summary = full.get("walk_forward_summary") or {}
    full_gap = float(full_summary.get("mean_overfit_gap_1p5x") or 0.0)
    viable: List[Dict[str, Any]] = []
    for name, block in variants.items():
        summary = block.get("walk_forward_summary") or {}
        final = block.get("final_holdout") or {}
        score = (
            3.0 * float(summary.get("mean_test_delta_vs_shadow_full_1p5x") or 0.0)
            + 2.0 * float(summary.get("mean_test_delta_vs_shadow_full_objective") or 0.0)
            - 1.0 * max(0.0, float(summary.get("mean_overfit_gap_1p5x") or 0.0) - full_gap)
        )
        viable.append(
            {
                "name": name,
                "feature_count": int(len((block.get("eod_features") or []))),
                "score": roundish(score),
                "mean_test_delta_vs_shadow_full_1p5x": summary.get("mean_test_delta_vs_shadow_full_1p5x"),
                "mean_test_delta_vs_shadow_full_objective": summary.get("mean_test_delta_vs_shadow_full_objective"),
                "mean_overfit_gap_1p5x": summary.get("mean_overfit_gap_1p5x"),
                "final_holdout_1p5x": ((final.get("test") or {}).get("chosen_side_hit_rate_1p5x")),
                "final_holdout_objective": ((final.get("test") or {}).get("objective_score")),
            }
        )
    viable.sort(key=lambda x: (float(x["score"] or 0.0), -int(x["feature_count"])), reverse=True)

    recommended = None
    for row in sorted(viable, key=lambda x: (int(x["feature_count"]), -float(x["score"] or 0.0))):
        if str(row["name"]) == "shadow_full_eod_12":
            continue
        if float(row.get("mean_test_delta_vs_shadow_full_1p5x") or 0.0) >= -0.005 and float(
            row.get("mean_test_delta_vs_shadow_full_objective") or 0.0
        ) >= -0.01:
            recommended = row
            break
    if recommended is None:
        recommended = viable[0] if viable else None

    verdict = {
        "best_score_variant": viable[0]["name"] if viable else None,
        "smallest_non_inferior_variant": (recommended or {}).get("name"),
        "candidates_ranked": viable,
    }
    return jsonify(verdict)


def build_report(*, db_path: Path, holdout_days: int) -> Dict[str, Any]:
    _patch_db_path(db_path)
    frame = _build_index_frame()
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        raise RuntimeError(f"Too few unique dates: {len(unique_dates)}")

    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)

    variants: Dict[str, Dict[str, Any]] = {
        name: {"eod_features": list(cols), "fold_rows": []} for name, cols in CANDIDATE_EOD_SETS.items()
    }

    for fold_no, (train_idx, test_idx) in enumerate(tscv.split(unique_dates), start=1):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue

        baseline_train = _score_target(train_df, train_df, fusion.EOD_PREV_FEATURES)
        baseline_test = _score_target(train_df, test_df, fusion.EOD_PREV_FEATURES)
        current_train = _eval_weights(baseline_train, router.INDEX_CURRENT_LIKE, lane_tag="CURRENT")
        current_test = _eval_weights(baseline_test, router.INDEX_CURRENT_LIKE, lane_tag="CURRENT")

        full_train = _eval_weights(baseline_train, router.INDEX_RESEARCH_BEST, lane_tag="SHADOW_FULL")
        full_test = _eval_weights(baseline_test, router.INDEX_RESEARCH_BEST, lane_tag="SHADOW_FULL")

        common = {"fold": int(fold_no), "date_ranges": _fold_ranges(unique_dates, train_idx, test_idx)}

        for name, cols in CANDIDATE_EOD_SETS.items():
            if name == "shadow_full_eod_12":
                train_scored = baseline_train
                test_scored = baseline_test
                train_metrics = full_train
                test_metrics = full_test
            else:
                train_scored = _score_target(train_df, train_df, cols)
                test_scored = _score_target(train_df, test_df, cols)
                train_metrics = _eval_weights(train_scored, router.INDEX_RESEARCH_BEST, lane_tag=name.upper())
                test_metrics = _eval_weights(test_scored, router.INDEX_RESEARCH_BEST, lane_tag=name.upper())
            variants[name]["fold_rows"].append(
                {
                    **common,
                    "rows": {"train": int(len(train_scored)), "test": int(len(test_scored))},
                    "train": train_metrics,
                    "test": test_metrics,
                    "overfit_gap_train_minus_test": _delta(train_metrics, test_metrics),
                    "test_delta_vs_current_like": _delta(test_metrics, current_test),
                    "test_delta_vs_shadow_full": _delta(test_metrics, full_test),
                }
            )

    test_dates = set(unique_dates[-holdout_days:].tolist())
    train_dates = set(unique_dates[:-holdout_days].tolist())
    train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
    test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise RuntimeError("Invalid final holdout split")

    baseline_train = _score_target(train_df, train_df, fusion.EOD_PREV_FEATURES)
    baseline_test = _score_target(train_df, test_df, fusion.EOD_PREV_FEATURES)
    current_test = _eval_weights(baseline_test, router.INDEX_CURRENT_LIKE, lane_tag="CURRENT")
    full_test = _eval_weights(baseline_test, router.INDEX_RESEARCH_BEST, lane_tag="SHADOW_FULL")

    for name, cols in CANDIDATE_EOD_SETS.items():
        if name == "shadow_full_eod_12":
            train_scored = baseline_train
            test_scored = baseline_test
        else:
            train_scored = _score_target(train_df, train_df, cols)
            test_scored = _score_target(train_df, test_df, cols)
        train_metrics = _eval_weights(train_scored, router.INDEX_RESEARCH_BEST, lane_tag=name.upper())
        test_metrics = _eval_weights(test_scored, router.INDEX_RESEARCH_BEST, lane_tag=name.upper())
        variants[name]["walk_forward_summary"] = _aggregate_variant_rows(variants[name]["fold_rows"])
        variants[name]["final_holdout"] = jsonify(
            {
                "holdout_days": int(holdout_days),
                "train_start": str(min(train_dates)),
                "train_end": str(max(train_dates)),
                "test_start": str(min(test_dates)),
                "test_end": str(max(test_dates)),
                "rows": {"train": int(len(train_df)), "test": int(len(test_df))},
                "train": train_metrics,
                "test": test_metrics,
                "test_delta_vs_current_like": _delta(test_metrics, current_test),
                "test_delta_vs_shadow_full": _delta(test_metrics, full_test),
                "overfit_gap_train_minus_test": _delta(train_metrics, test_metrics),
            }
        )

    report = {
        "generated_at": now_iso(),
        "task": "Repeated walk-forward EOD feature ablation for the shadow-style selective index upgrade.",
        "db_path_used": str(db_path),
        "fixed_shadow_weights": dict(router.INDEX_RESEARCH_BEST),
        "baseline_current_like_weights": dict(router.INDEX_CURRENT_LIKE),
        "coverage": _coverage(frame),
        "holdout_days": int(holdout_days),
        "variants": jsonify(variants),
    }
    report["recommendation"] = _recommend(variants)
    return jsonify(report)


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Index Shadow-Style EOD Feature Ablation")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- DB path used: `{report.get('db_path_used')}`")
    lines.append(f"- Coverage: `{report.get('coverage')}`")
    lines.append(f"- Fixed shadow weights: `{report.get('fixed_shadow_weights')}`")
    lines.append("")
    for name, block in (report.get("variants") or {}).items():
        lines.append(f"## {name}")
        lines.append(f"- EOD features: `{block.get('eod_features')}`")
        lines.append(f"- Walk-forward summary: `{block.get('walk_forward_summary')}`")
        final = block.get("final_holdout") or {}
        test = final.get("test") or {}
        lines.append(
            f"- Final holdout test: 1.5x=`{test.get('chosen_side_hit_rate_1p5x')}` 2.0x=`{test.get('chosen_side_hit_rate_2p0x')}` "
            f"acc=`{test.get('chosen_side_accuracy')}` objective=`{test.get('objective_score')}` "
            f"mins1.5=`{test.get('chosen_side_median_minutes_to_1p5x')}` mae1.5=`{test.get('chosen_side_mae_before_1p5x_median_pct')}`"
        )
        lines.append(f"- Final holdout delta vs current-like: `{final.get('test_delta_vs_current_like')}`")
        lines.append(f"- Final holdout delta vs shadow_full: `{final.get('test_delta_vs_shadow_full')}`")
        lines.append("")
    lines.append("## Recommendation")
    lines.append(f"- `{report.get('recommendation')}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Repeated walk-forward EOD feature ablation for the shadow-style selective index upgrade.")
    ap.add_argument("--db-path", required=True, type=str, help="DuckDB path to use.")
    ap.add_argument("--holdout-days", default=4, type=int, help="Final unseen holdout days.")
    args = ap.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    report = build_report(db_path=Path(args.db_path), holdout_days=max(2, int(args.holdout_days)))
    text_json = json.dumps(report, indent=2)
    text_md = to_markdown(report)

    ts = now_ts()
    out_json = LOGS_DIR / f"index_shadow_style_eod_feature_ablation_{ts}.json"
    out_md = LOGS_DIR / f"index_shadow_style_eod_feature_ablation_{ts}.md"
    latest_json = LOGS_DIR / "index_shadow_style_eod_feature_ablation_latest.json"
    latest_md = LOGS_DIR / "index_shadow_style_eod_feature_ablation_latest.md"

    out_json.write_text(text_json, encoding="utf-8")
    out_md.write_text(text_md, encoding="utf-8")
    latest_json.write_text(text_json, encoding="utf-8")
    latest_md.write_text(text_md, encoding="utf-8")

    print(str(out_json))
    print(str(out_md))


if __name__ == "__main__":
    main()
