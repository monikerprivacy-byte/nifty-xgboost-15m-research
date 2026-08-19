#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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

STRUCTURAL_RULES = {
    "eod_context_shifted_previous_day": True,
    "option_path_features_use_ts_lte_event_ts": True,
    "fold_split_is_unique_date_time_series": True,
    "test_probabilities_fit_on_train_dates_only": True,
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


def _load_same_day_eod_context() -> pd.DataFrame:
    con = duckdb.connect(str(fusion.DB_PATH), read_only=True)
    eod = mission._add_eod_features(mission._load_eod(con))
    con.close()
    if eod.empty:
        return eod
    eod = eod.sort_values(["symbol", "date"]).reset_index(drop=True)
    out = eod[["symbol", "date"]].copy()
    mapping = {
        "ret_pct": "eod_prev_ret_pct",
        "abs_ret_pct": "eod_prev_abs_ret_pct",
        "range_pct": "eod_prev_range_pct",
        "rv_ratio": "eod_prev_rv_ratio",
        "vol_jump_5": "eod_prev_vol_jump_5",
        "oi_jump_5": "eod_prev_oi_jump_5",
        "flow_imbalance": "eod_prev_flow_imbalance",
        "oi_imbalance": "eod_prev_oi_imbalance",
        "ce_share": "eod_prev_ce_share",
        "pe_share": "eod_prev_pe_share",
        "mte_min_near": "eod_prev_mte_min_near",
        "mte_min_med": "eod_prev_mte_min_med",
    }
    for src, dst in mapping.items():
        out[dst] = eod[src]
    return out


def _build_index_frame(*, leaky_same_day_eod: bool) -> pd.DataFrame:
    eod_ctx = _load_same_day_eod_context() if leaky_same_day_eod else fusion._load_prev_eod_context()
    index_events = fusion.build_index_events_extended()
    index_events = fusion._enrich_with_eod(index_events, eod_ctx, gap_col="gap_pct")
    out = index_events.loc[index_events["symbol"] == "NIFTY"].copy().reset_index(drop=True)
    out["eod_context_mode"] = "same_day_leaky" if leaky_same_day_eod else "prev_day_honest"
    return out.sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)


def _score_frame(train_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    out = target_df.copy().reset_index(drop=True)
    out["proba_option_pe"] = fusion._fit_predict_proba(train_df, out, idx_cepe.OPTION_FEATURES)
    out["proba_intraday_pe"] = fusion._fit_predict_proba(train_df, out, fusion.INDEX_INTRADAY_FEATURES)
    out["proba_eod_pe"] = fusion._fit_predict_proba(train_df, out, fusion.EOD_PREV_FEATURES)
    return out


def _evaluate_weights(df: pd.DataFrame, weights: Dict[str, float]) -> Dict[str, Any]:
    pred = router._segment_pred(df, weights)
    lane = np.where(pred == "CE", "INDEX_CE_BROAD", "INDEX_PE_BROAD").astype(object)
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


def _split_ranges(unique_dates: Sequence[Any], train_idx: np.ndarray, test_idx: np.ndarray) -> Dict[str, Any]:
    train_dates = np.asarray(unique_dates)[train_idx]
    test_dates = np.asarray(unique_dates)[test_idx]
    return {
        "train_start": str(train_dates.min()),
        "train_end": str(train_dates.max()),
        "test_start": str(test_dates.min()),
        "test_end": str(test_dates.max()),
        "train_days": int(len(train_dates)),
        "test_days": int(len(test_dates)),
    }


def _fold_audit(frame: pd.DataFrame) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        raise RuntimeError(f"Too few dates for fold audit: {len(unique_dates)}")
    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)

    rows: List[Dict[str, Any]] = []
    current_gap_15: List[float] = []
    shadow_gap_15: List[float] = []
    shadow_test_delta_15: List[float] = []
    shadow_test_delta_obj: List[float] = []

    for fold_no, (train_idx, test_idx) in enumerate(tscv.split(unique_dates), start=1):
        train_dates = set(unique_dates[train_idx].tolist())
        test_dates = set(unique_dates[test_idx].tolist())
        train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
        if train_df.empty or test_df.empty:
            continue

        train_scored = _score_frame(train_df, train_df)
        test_scored = _score_frame(train_df, test_df)

        cur_train = _evaluate_weights(train_scored, router.INDEX_CURRENT_LIKE)
        cur_test = _evaluate_weights(test_scored, router.INDEX_CURRENT_LIKE)
        sh_train = _evaluate_weights(train_scored, router.INDEX_RESEARCH_BEST)
        sh_test = _evaluate_weights(test_scored, router.INDEX_RESEARCH_BEST)

        cur_gap = _delta(cur_train, cur_test)
        sh_gap = _delta(sh_train, sh_test)
        sh_vs_cur_test = _delta(sh_test, cur_test)

        current_gap_15.append(float(cur_gap.get("chosen_side_hit_rate_1p5x") or 0.0))
        shadow_gap_15.append(float(sh_gap.get("chosen_side_hit_rate_1p5x") or 0.0))
        shadow_test_delta_15.append(float(sh_vs_cur_test.get("chosen_side_hit_rate_1p5x") or 0.0))
        shadow_test_delta_obj.append(float(sh_vs_cur_test.get("objective_score") or 0.0))

        rows.append(
            {
                "fold": int(fold_no),
                "date_ranges": _split_ranges(unique_dates, train_idx, test_idx),
                "rows": {"train": int(len(train_df)), "test": int(len(test_df))},
                "current_like_train": cur_train,
                "current_like_test": cur_test,
                "shadow_like_train": sh_train,
                "shadow_like_test": sh_test,
                "current_like_overfit_gap_train_minus_test": cur_gap,
                "shadow_like_overfit_gap_train_minus_test": sh_gap,
                "shadow_like_test_delta_vs_current_like": sh_vs_cur_test,
            }
        )

    summary = {
        "folds": int(len(rows)),
        "mean_current_like_overfit_gap_1p5x": roundish(float(np.mean(current_gap_15))) if current_gap_15 else None,
        "mean_shadow_like_overfit_gap_1p5x": roundish(float(np.mean(shadow_gap_15))) if shadow_gap_15 else None,
        "mean_shadow_like_test_delta_1p5x": roundish(float(np.mean(shadow_test_delta_15))) if shadow_test_delta_15 else None,
        "mean_shadow_like_test_delta_objective": roundish(float(np.mean(shadow_test_delta_obj))) if shadow_test_delta_obj else None,
    }
    return jsonify({"fold_rows": rows, "summary": summary})


def _final_holdout(frame: pd.DataFrame, *, holdout_days: int) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) <= holdout_days + 2:
        raise RuntimeError(f"Too few dates for final holdout {holdout_days}: found={len(unique_dates)}")
    test_dates = set(unique_dates[-holdout_days:].tolist())
    train_dates = set(unique_dates[:-holdout_days].tolist())
    train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
    test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
    if train_df.empty or test_df.empty:
        raise RuntimeError("Invalid final holdout split")

    train_scored = _score_frame(train_df, train_df)
    test_scored = _score_frame(train_df, test_df)

    cur_train = _evaluate_weights(train_scored, router.INDEX_CURRENT_LIKE)
    cur_test = _evaluate_weights(test_scored, router.INDEX_CURRENT_LIKE)
    sh_train = _evaluate_weights(train_scored, router.INDEX_RESEARCH_BEST)
    sh_test = _evaluate_weights(test_scored, router.INDEX_RESEARCH_BEST)

    return jsonify(
        {
            "holdout_days": int(holdout_days),
            "train_start": str(min(train_dates)),
            "train_end": str(max(train_dates)),
            "test_start": str(min(test_dates)),
            "test_end": str(max(test_dates)),
            "rows": {"train": int(len(train_df)), "test": int(len(test_df))},
            "current_like_train": cur_train,
            "current_like_test": cur_test,
            "shadow_like_train": sh_train,
            "shadow_like_test": sh_test,
            "current_like_overfit_gap_train_minus_test": _delta(cur_train, cur_test),
            "shadow_like_overfit_gap_train_minus_test": _delta(sh_train, sh_test),
            "shadow_like_test_delta_vs_current_like": _delta(sh_test, cur_test),
        }
    )


def _risk_flags(honest: Dict[str, Any], leaky: Dict[str, Any]) -> Dict[str, Any]:
    honest_summary = (honest.get("walk_forward") or {}).get("summary") or {}
    honest_final = (honest.get("final_holdout") or {}).get("shadow_like_test_delta_vs_current_like") or {}
    leaky_final = (leaky.get("final_holdout") or {}).get("shadow_like_test_delta_vs_current_like") or {}
    leaky_shadow_test = (leaky.get("final_holdout") or {}).get("shadow_like_test") or {}
    honest_shadow_test = (honest.get("final_holdout") or {}).get("shadow_like_test") or {}

    mean_gap = float(honest_summary.get("mean_shadow_like_overfit_gap_1p5x") or 0.0)
    mean_test_delta = float(honest_summary.get("mean_shadow_like_test_delta_1p5x") or 0.0)
    honest_final_delta = float(honest_final.get("chosen_side_hit_rate_1p5x") or 0.0)
    leaky_final_delta = float(leaky_final.get("chosen_side_hit_rate_1p5x") or 0.0)
    honest_shadow_15 = float(honest_shadow_test.get("chosen_side_hit_rate_1p5x") or 0.0)
    leaky_shadow_15 = float(leaky_shadow_test.get("chosen_side_hit_rate_1p5x") or 0.0)

    return jsonify(
        {
            "overfit_warning": bool(mean_gap >= 0.15),
            "overfit_note": (
                "shadow-like mean train-minus-test 1.5x gap exceeded 0.15"
                if mean_gap >= 0.15
                else "shadow-like mean train-minus-test 1.5x gap stayed below 0.15"
            ),
            "honest_uplift_survives_walk_forward": bool(mean_test_delta > 0.0),
            "honest_uplift_survives_final_holdout": bool(honest_final_delta > 0.0),
            "leakage_suspected": bool((leaky_shadow_15 - honest_shadow_15) <= 0.01 and leaky_final_delta <= honest_final_delta + 0.01),
            "leakage_note": (
                "same-day leaky EOD context did not materially outperform honest prev-day context, which would be suspicious"
                if (leaky_shadow_15 - honest_shadow_15) <= 0.01 and leaky_final_delta <= honest_final_delta + 0.01
                else "same-day leaky EOD context produced a materially larger uplift than honest prev-day context, which supports that the honest path is not already leaking future EOD information"
            ),
        }
    )


def build_report(*, db_path: Path, holdout_days: int) -> Dict[str, Any]:
    _patch_db_path(db_path)

    honest = _build_index_frame(leaky_same_day_eod=False)
    leaky = _build_index_frame(leaky_same_day_eod=True)

    report = {
        "generated_at": now_iso(),
        "task": "Audit overfit and leakage risk for the shadow-style selective index multitimeframe buyer upgrade.",
        "db_path_used": str(db_path),
        "structural_audit": {
            "rules": STRUCTURAL_RULES,
            "code_refs": {
                "prev_day_eod_shift": "sandbox_eod15m_side_weight_fusion_research.py::_load_prev_eod_context",
                "pre_event_option_features": "sandbox_cepe_futures_include_exclude_research.py::_path_feature_block",
                "time_series_outer_split": "sandbox_router_specialist_rollback_compare.py::_prepare_outer_folds",
                "train_only_probability_fit": "sandbox_eod15m_side_weight_fusion_research.py::_fit_predict_proba",
            },
        },
        "coverage": {
            "honest_prev_day": {
                "events": int(len(honest)),
                "date_min": str(honest["date"].min()) if not honest.empty else None,
                "date_max": str(honest["date"].max()) if not honest.empty else None,
                "unique_dates": int(honest["date"].nunique()) if not honest.empty else 0,
                "label_counts": {str(k): int(v) for k, v in honest["label"].value_counts().to_dict().items()} if not honest.empty else {},
            },
            "leaky_same_day": {
                "events": int(len(leaky)),
                "date_min": str(leaky["date"].min()) if not leaky.empty else None,
                "date_max": str(leaky["date"].max()) if not leaky.empty else None,
                "unique_dates": int(leaky["date"].nunique()) if not leaky.empty else 0,
                "label_counts": {str(k): int(v) for k, v in leaky["label"].value_counts().to_dict().items()} if not leaky.empty else {},
            },
        },
        "honest_prev_day_audit": {
            "walk_forward": _fold_audit(honest),
            "final_holdout": _final_holdout(honest, holdout_days=holdout_days),
        },
        "leaky_same_day_stress_test": {
            "walk_forward": _fold_audit(leaky),
            "final_holdout": _final_holdout(leaky, holdout_days=holdout_days),
        },
    }
    report["risk_flags"] = _risk_flags(
        report["honest_prev_day_audit"],
        report["leaky_same_day_stress_test"],
    )
    return jsonify(report)


def _render_final_block(name: str, block: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    lines.append(f"## {name}")
    lines.append(
        f"- Holdout `{block.get('test_start')} -> {block.get('test_end')}` with train `{block.get('train_start')} -> {block.get('train_end')}`"
    )
    lines.append(f"- Rows: `{block.get('rows')}`")
    for key in ("current_like_test", "shadow_like_test"):
        row = block.get(key) or {}
        lines.append(
            f"- {key}: 1.5x=`{row.get('chosen_side_hit_rate_1p5x')}` 2.0x=`{row.get('chosen_side_hit_rate_2p0x')}` "
            f"acc=`{row.get('chosen_side_accuracy')}` objective=`{row.get('objective_score')}` "
            f"mins1.5=`{row.get('chosen_side_median_minutes_to_1p5x')}` mae1.5=`{row.get('chosen_side_mae_before_1p5x_median_pct')}`"
        )
    lines.append(f"- shadow_like_test_delta_vs_current_like: `{block.get('shadow_like_test_delta_vs_current_like')}`")
    lines.append(f"- shadow_like_overfit_gap_train_minus_test: `{block.get('shadow_like_overfit_gap_train_minus_test')}`")
    lines.append("")
    return lines


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Index Shadow-Style Upgrade Risk Audit")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- DB path used: `{report.get('db_path_used')}`")
    lines.append(f"- Structural audit: `{(report.get('structural_audit') or {}).get('rules')}`")
    lines.append(f"- Coverage: `{report.get('coverage')}`")
    lines.append("")

    honest_walk = (((report.get("honest_prev_day_audit") or {}).get("walk_forward")) or {}).get("summary") or {}
    leaky_walk = (((report.get("leaky_same_day_stress_test") or {}).get("walk_forward")) or {}).get("summary") or {}
    lines.append("## Walk-Forward")
    lines.append(f"- honest_prev_day summary: `{honest_walk}`")
    lines.append(f"- leaky_same_day summary: `{leaky_walk}`")
    lines.append("")

    lines.extend(_render_final_block("Final Holdout Honest Prev-Day", ((report.get("honest_prev_day_audit") or {}).get("final_holdout")) or {}))
    lines.extend(_render_final_block("Final Holdout Leaky Same-Day", ((report.get("leaky_same_day_stress_test") or {}).get("final_holdout")) or {}))

    lines.append("## Risk Flags")
    lines.append(f"- `{report.get('risk_flags')}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit overfit/leakage risk for the shadow-style selective index multitimeframe upgrade.")
    ap.add_argument("--db-path", type=str, required=True, help="DuckDB path to use for the audit.")
    ap.add_argument("--holdout-days", type=int, default=8, help="Final unseen holdout days.")
    args = ap.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    report = build_report(db_path=Path(args.db_path), holdout_days=max(2, int(args.holdout_days)))
    text_json = json.dumps(report, indent=2)
    text_md = to_markdown(report)

    ts = now_ts()
    out_json = LOGS_DIR / f"index_shadow_style_upgrade_risk_audit_{ts}.json"
    out_md = LOGS_DIR / f"index_shadow_style_upgrade_risk_audit_{ts}.md"
    latest_json = LOGS_DIR / "index_shadow_style_upgrade_risk_audit_latest.json"
    latest_md = LOGS_DIR / "index_shadow_style_upgrade_risk_audit_latest.md"

    out_json.write_text(text_json, encoding="utf-8")
    out_md.write_text(text_md, encoding="utf-8")
    latest_json.write_text(text_json, encoding="utf-8")
    latest_md.write_text(text_md, encoding="utf-8")

    print(str(out_json))
    print(str(out_md))


if __name__ == "__main__":
    main()
