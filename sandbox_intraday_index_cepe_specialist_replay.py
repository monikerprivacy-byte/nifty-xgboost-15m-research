#!/usr/bin/env python3
"""
Research-only replay/debug runner for the index CE/PE specialist tuner.

Purpose:
- replay the stage-1 specialist heads on old joined event frames
- compare ungated, pooled-threshold, and side-threshold policies
- expose why routing collapses or differs across variants

No deployment / manifest overwrite / live runtime changes.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import sandbox_intraday_index_cepe_specialist_tuner as tuner
from side_buyer_eval_utils import jsonify, roundish, summarize_predicted_side_trades


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if not np.isfinite(fv):
        return None
    return round(float(fv), d)


def _safe_mean(values: Sequence[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.mean(np.asarray(arr, dtype=np.float64)))


def _safe_median(values: Sequence[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.median(np.asarray(arr, dtype=np.float64)))


def _chosen_side_labels(ce_probs: np.ndarray, pe_probs: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(ce_probs) >= np.asarray(pe_probs), "CE", "PE")


def _chosen_side_score(ce_probs: np.ndarray, pe_probs: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(ce_probs, dtype=np.float32), np.asarray(pe_probs, dtype=np.float32))


def _chosen_truth_vector(df: pd.DataFrame, pred_labels: Sequence[str], tag: str) -> np.ndarray:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    ce_col = f"ce_hit_{tag}"
    pe_col = f"pe_hit_{tag}"
    ce = pd.to_numeric(df[ce_col], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    pe = pd.to_numeric(df[pe_col], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    return np.where(pred == "CE", ce, pe).astype(np.float32)


def _chosen_minutes_vector(df: pd.DataFrame, pred_labels: Sequence[str], tag: str) -> np.ndarray:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    ce_col = f"ce_minutes_to_{tag}"
    pe_col = f"pe_minutes_to_{tag}"
    ce = pd.to_numeric(df[ce_col], errors="coerce").to_numpy(dtype=np.float32)
    pe = pd.to_numeric(df[pe_col], errors="coerce").to_numpy(dtype=np.float32)
    return np.where(pred == "CE", ce, pe).astype(np.float32)


def _chosen_mae_vector(df: pd.DataFrame, pred_labels: Sequence[str]) -> np.ndarray:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    ce = pd.to_numeric(df["ce_mae_before_1p5x_pct"], errors="coerce").to_numpy(dtype=np.float32)
    pe = pd.to_numeric(df["pe_mae_before_1p5x_pct"], errors="coerce").to_numpy(dtype=np.float32)
    return np.where(pred == "CE", ce, pe).astype(np.float32)


def _policy_summary(
    df: pd.DataFrame,
    pred_labels: Sequence[str],
    ce_probs: np.ndarray,
    pe_probs: np.ndarray,
    allow_mask: np.ndarray,
    *,
    policy_name: str,
) -> Dict[str, Any]:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    allow = np.asarray(allow_mask, dtype=bool)
    sub = df.loc[allow].copy().reset_index(drop=True)
    labels = pred[allow].tolist()
    if sub.empty:
        return {
            "policy": str(policy_name),
            "trades": 0,
            "summary": {"samples": 0, "selected_counts": {}, "per_side": {}},
            "chosen_side_hit_1p5x": None,
            "chosen_side_hit_2p0x": None,
            "chosen_side_median_minutes_to_1p5x": None,
            "chosen_side_mae_before_1p5x_median_pct": None,
        }
    summary = summarize_predicted_side_trades(sub, labels, tags=("1p5x", "2p0x"), minutes_tag="1p5x")
    chosen_hit_15 = _chosen_truth_vector(sub, labels, "1p5x")
    chosen_hit_20 = _chosen_truth_vector(sub, labels, "2p0x")
    chosen_min = _chosen_minutes_vector(sub, labels, "1p5x")
    chosen_mae = _chosen_mae_vector(sub, labels)
    return jsonify(
        {
            "policy": str(policy_name),
            "trades": int(len(sub)),
            "summary": summary,
            "chosen_side_hit_1p5x": _safe_mean(chosen_hit_15),
            "chosen_side_hit_2p0x": _safe_mean(chosen_hit_20),
            "chosen_side_median_minutes_to_1p5x": _safe_median(chosen_min),
            "chosen_side_mae_before_1p5x_median_pct": _safe_median(chosen_mae),
        }
    )


def _route_diagnostics(df: pd.DataFrame, pred: np.ndarray, ce_probs: np.ndarray, pe_probs: np.ndarray) -> Dict[str, Any]:
    chosen = _chosen_side_score(ce_probs, pe_probs)
    frame = df.reset_index(drop=True).copy()
    true_label = frame["label"].astype(str).str.upper() if "label" in frame.columns else pd.Series([], dtype=str)
    out = {
        "pred_counts": {str(k): int(v) for k, v in pd.Series(pred).value_counts().to_dict().items()},
        "mean_ce_prob": _round(_safe_mean(ce_probs)),
        "mean_pe_prob": _round(_safe_mean(pe_probs)),
        "mean_selected_prob": _round(_safe_mean(chosen)),
        "true_ce_mean_ce_prob": None,
        "true_ce_mean_pe_prob": None,
        "true_pe_mean_ce_prob": None,
        "true_pe_mean_pe_prob": None,
    }
    if len(frame) == len(pred) and not true_label.empty:
        ce_mask = true_label == "CE"
        pe_mask = true_label == "PE"
        if ce_mask.any():
            out["true_ce_mean_ce_prob"] = _round(_safe_mean(np.asarray(ce_probs)[ce_mask.to_numpy()]))
            out["true_ce_mean_pe_prob"] = _round(_safe_mean(np.asarray(pe_probs)[ce_mask.to_numpy()]))
        if pe_mask.any():
            out["true_pe_mean_ce_prob"] = _round(_safe_mean(np.asarray(ce_probs)[pe_mask.to_numpy()]))
            out["true_pe_mean_pe_prob"] = _round(_safe_mean(np.asarray(pe_probs)[pe_mask.to_numpy()]))
    return jsonify(out)


def _top_examples(df: pd.DataFrame, pred: np.ndarray, ce_probs: np.ndarray, pe_probs: np.ndarray, n: int = 6) -> List[Dict[str, Any]]:
    frame = df.reset_index(drop=True).copy()
    chosen = _chosen_side_score(ce_probs, pe_probs)
    chosen_hit_15 = _chosen_truth_vector(frame, pred, "1p5x")
    chosen_hit_20 = _chosen_truth_vector(frame, pred, "2p0x")
    chosen_min = _chosen_minutes_vector(frame, pred, "1p5x")
    chosen_mae = _chosen_mae_vector(frame, pred)
    frame["pred_side"] = pred
    frame["selected_prob"] = chosen
    frame["ce_prob"] = np.asarray(ce_probs, dtype=np.float32)
    frame["pe_prob"] = np.asarray(pe_probs, dtype=np.float32)
    frame["chosen_hit_1p5x"] = chosen_hit_15
    frame["chosen_hit_2p0x"] = chosen_hit_20
    frame["chosen_minutes_to_1p5x"] = chosen_min
    frame["chosen_mae_before_1p5x_pct"] = chosen_mae
    keep_cols = [
        "symbol",
        "date",
        "event_ts",
        "label",
        "pred_side",
        "selected_prob",
        "ce_prob",
        "pe_prob",
        "chosen_hit_1p5x",
        "chosen_hit_2p0x",
        "chosen_minutes_to_1p5x",
        "chosen_mae_before_1p5x_pct",
    ]
    out = frame.sort_values("selected_prob", ascending=False).head(int(n))[keep_cols].to_dict(orient="records")
    return jsonify(out)


def _run_variant_replay(split: Dict[str, Any], variant: tuner.SpecialistVariant) -> Dict[str, Any]:
    train_pool_df = tuner._feature_ready_subframe(split["train_pool_df"], variant.feature_cols)
    test_df = tuner._feature_ready_subframe(split["test_df"], variant.feature_cols)
    if train_pool_df.empty or test_df.empty:
        return {
            "feature_count": int(len(variant.feature_cols)),
            "rows": {"train_pool": int(len(train_pool_df)), "test": int(len(test_df))},
            "error": "empty_feature_ready_split",
        }

    ce_head = tuner._select_head_split(train_pool_df, target_col="y_ce_1p5x", head_name="CE")
    pe_head = tuner._select_head_split(train_pool_df, target_col="y_pe_1p5x", head_name="PE")
    coverage = {
        "train_pool": tuner._side_target_stats(train_pool_df),
        "test": tuner._side_target_stats(test_df),
        "ce_head": jsonify({k: v for k, v in ce_head.items() if k not in ("train_df", "val_df")}),
        "pe_head": jsonify({k: v for k, v in pe_head.items() if k not in ("train_df", "val_df")}),
    }
    if not bool(ce_head.get("ok")) or not bool(pe_head.get("ok")):
        return {
            "feature_count": int(len(variant.feature_cols)),
            "rows": {"train_pool": int(len(train_pool_df)), "test": int(len(test_df))},
            "coverage_guard": jsonify(coverage),
            "error": "insufficient_head_split_coverage",
        }

    ce_train_df = ce_head["train_df"]
    ce_val_df = ce_head["val_df"]
    pe_train_df = pe_head["train_df"]
    pe_val_df = pe_head["val_df"]

    ce_model = tuner._fit_head(ce_train_df, ce_val_df, variant.feature_cols, "y_ce_1p5x")
    pe_model = tuner._fit_head(pe_train_df, pe_val_df, variant.feature_cols, "y_pe_1p5x")

    ce_val_probs = tuner._predict_prob(ce_model, ce_val_df, variant.feature_cols)
    pe_val_probs = tuner._predict_prob(pe_model, pe_val_df, variant.feature_cols)
    ce_test_probs = tuner._predict_prob(ce_model, test_df, variant.feature_cols)
    pe_test_probs = tuner._predict_prob(pe_model, test_df, variant.feature_cols)

    ce_thr = tuner._pick_threshold(
        ce_val_probs,
        ce_val_df["y_ce_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(ce_val_df) * 0.08)),
    )
    pe_thr = tuner._pick_threshold(
        pe_val_probs,
        pe_val_df["y_pe_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(pe_val_df) * 0.08)),
    )

    pooled_val_dates = sorted(set(ce_head.get("val_dates") or []).intersection(set(pe_head.get("val_dates") or [])))
    pooled_val_df = train_pool_df.loc[train_pool_df["date"].astype(str).isin(pooled_val_dates)].copy().reset_index(drop=True)
    pred_val = np.asarray([], dtype=object)
    sel_val = np.asarray([], dtype=np.float32)
    chosen_val_truth = np.asarray([], dtype=np.int32)
    pooled_thr = {"threshold": None, "selected": 0, "hit_rate_1p5x": None}
    if not pooled_val_df.empty:
        pooled_ce_probs = tuner._predict_prob(ce_model, pooled_val_df, variant.feature_cols)
        pooled_pe_probs = tuner._predict_prob(pe_model, pooled_val_df, variant.feature_cols)
        pred_val = _chosen_side_labels(pooled_ce_probs, pooled_pe_probs)
        sel_val = _chosen_side_score(pooled_ce_probs, pooled_pe_probs)
        chosen_val_truth = _chosen_truth_vector(pooled_val_df, pred_val, "1p5x").astype(np.int32)
        pooled_thr = tuner._pick_threshold(sel_val, chosen_val_truth, min_selected=max(1, int(len(pooled_val_df) * 0.08)))

    pred_test = _chosen_side_labels(ce_test_probs, pe_test_probs)

    allow_none = np.ones(len(test_df), dtype=bool)
    allow_pooled = _chosen_side_score(ce_test_probs, pe_test_probs) >= float(pooled_thr.get("threshold") or 99.0)
    if ce_thr.get("threshold") is None and pe_thr.get("threshold") is None:
        allow_side = np.ones(len(test_df), dtype=bool)
    else:
        ce_allow = np.zeros(len(test_df), dtype=bool) if ce_thr.get("threshold") is None else (ce_test_probs >= float(ce_thr["threshold"]))
        pe_allow = np.zeros(len(test_df), dtype=bool) if pe_thr.get("threshold") is None else (pe_test_probs >= float(pe_thr["threshold"]))
        allow_side = np.where(pred_test == "CE", ce_allow, pe_allow)

    return jsonify(
        {
            "feature_count": int(len(variant.feature_cols)),
            "rows": {
                "train_pool": int(len(train_pool_df)),
                "ce_train": int(len(ce_train_df)),
                "ce_val": int(len(ce_val_df)),
                "pe_train": int(len(pe_train_df)),
                "pe_val": int(len(pe_val_df)),
                "pooled_val": int(len(pooled_val_df)),
                "test": int(len(test_df)),
            },
            "coverage_guard": jsonify(coverage),
            "ce_threshold": {k: ce_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
            "pe_threshold": {k: pe_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
            "pooled_threshold": {k: pooled_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
            "diagnostics": _route_diagnostics(test_df, pred_test, ce_test_probs, pe_test_probs),
            "top_examples": _top_examples(test_df, pred_test, ce_test_probs, pe_test_probs),
            "policies": {
                "ungated": _policy_summary(test_df, pred_test, ce_test_probs, pe_test_probs, allow_none, policy_name="ungated"),
                "pooled_threshold": _policy_summary(test_df, pred_test, ce_test_probs, pe_test_probs, allow_pooled, policy_name="pooled_threshold"),
                "side_thresholds": _policy_summary(test_df, pred_test, ce_test_probs, pe_test_probs, allow_side, policy_name="side_thresholds"),
            },
        }
    )


def _variant_objective(payload: Dict[str, Any]) -> tuple[float, float, int]:
    block = ((payload.get("policies") or {}).get("side_thresholds")) or {}
    h15 = block.get("chosen_side_hit_1p5x")
    h20 = block.get("chosen_side_hit_2p0x")
    trades = int(block.get("trades") or 0)
    return (-1.0 if h15 is None else float(h15), -1.0 if h20 is None else float(h20), trades)


def _coverage_digest(frame: pd.DataFrame) -> Dict[str, Any]:
    return jsonify(
        {
            "rows": int(len(frame)),
            "unique_dates": int(frame["date"].nunique()) if not frame.empty else 0,
            "date_min": str(frame["date"].min()) if not frame.empty else None,
            "date_max": str(frame["date"].max()) if not frame.empty else None,
            "symbols": sorted(pd.Series(frame["symbol"]).drop_duplicates().astype(str).tolist()),
            "label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()} if not frame.empty else {},
            "ce_hit_1p5x": roundish(pd.to_numeric(frame["ce_hit_1p5x"], errors="coerce").mean()) if not frame.empty else None,
            "pe_hit_1p5x": roundish(pd.to_numeric(frame["pe_hit_1p5x"], errors="coerce").mean()) if not frame.empty else None,
        }
    )


def _run_holdout(holdout_days: int, scope: str) -> Dict[str, Any]:
    bundle = tuner._build_event_frame_bundle(holdout_days=holdout_days, scope=scope)
    tail_guard = tuner._check_event_frame_tail_coverage(bundle, holdout_days=holdout_days)
    if not bool(tail_guard["ok"]):
        raise RuntimeError(
            "stale_pair_feature_tail:"
            f" expected_holdout_dates={tail_guard['expected_holdout_dates']}"
            f" missing_holdout_dates={tail_guard['missing_holdout_dates']}"
            f" raw_event_date_max={tail_guard['raw_event_date_max']}"
            f" pair_feature_date_max={tail_guard['pair_feature_date_max']}"
            f" merged_date_max={tail_guard['merged_date_max']}"
        )
    frame = bundle["frame"]
    split = tuner._split_frame(frame, holdout_days=holdout_days)
    variants_out: Dict[str, Any] = {}
    best_name = ""
    best_key = (-1.0, -1.0, -1)
    for name, feature_cols in tuner.FEATURE_VARIANTS.items():
        payload = _run_variant_replay(split, tuner.SpecialistVariant(name=name, feature_cols=list(feature_cols)))
        variants_out[name] = payload
        if payload.get("error"):
            continue
        key = _variant_objective(payload)
        if key > best_key:
            best_key = key
            best_name = name
    return jsonify(
        {
            "holdout_days": int(holdout_days),
            "holdout_dates": list(split["holdout_dates"]),
            "coverage": _coverage_digest(frame),
            "variants": variants_out,
            "best_variant": best_name,
            "best_objective": {
                "chosen_side_hit_1p5x": _round(best_key[0]),
                "chosen_side_hit_2p0x": _round(best_key[1]),
                "trades": int(best_key[2]),
            },
        }
    )


def build_report(holdout_days_list: Sequence[int], scope: str) -> Dict[str, Any]:
    windows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for holdout in holdout_days_list:
        try:
            windows.append(_run_holdout(holdout_days=int(holdout), scope=scope))
        except Exception as exc:
            skipped.append({"holdout_days": int(holdout), "error": str(exc)})

    agg: Dict[str, Any] = {}
    for name in tuner.FEATURE_VARIANTS:
        wins = 0
        hit15: List[float] = []
        hit20: List[float] = []
        trades: List[int] = []
        ce_counts: List[int] = []
        pe_counts: List[int] = []
        for win in windows:
            payload = ((win.get("variants") or {}).get(name)) or {}
            policy = ((payload.get("policies") or {}).get("side_thresholds")) or {}
            summary = policy.get("summary") or {}
            counts = summary.get("selected_counts") or {}
            h15 = policy.get("chosen_side_hit_1p5x")
            h20 = policy.get("chosen_side_hit_2p0x")
            tr = int(policy.get("trades") or 0)
            if h15 is not None:
                hit15.append(float(h15))
            if h20 is not None:
                hit20.append(float(h20))
            trades.append(tr)
            ce_counts.append(int(counts.get("CE", 0) or 0))
            pe_counts.append(int(counts.get("PE", 0) or 0))
            if str(win.get("best_variant") or "") == name:
                wins += 1
        agg[name] = {
            "wins": int(wins),
            "mean_chosen_side_hit_1p5x": _round(_safe_mean(hit15)),
            "mean_chosen_side_hit_2p0x": _round(_safe_mean(hit20)),
            "mean_trades": _round(_safe_mean(trades)),
            "mean_selected_ce": _round(_safe_mean(ce_counts)),
            "mean_selected_pe": _round(_safe_mean(pe_counts)),
        }
    return jsonify(
        {
            "generated_at": _now_iso(),
            "mode": "evaluation_only_no_deploy",
            "goal": "index_cepe_specialist_replay_debug",
            "scope": str(scope),
            "holdout_days_list": [int(x) for x in holdout_days_list],
            "completed_holdout_days": [int(win.get("holdout_days") or 0) for win in windows],
            "skipped_holdouts": skipped,
            "variants": list(tuner.FEATURE_VARIANTS.keys()),
            "windows": windows,
            "aggregate_summary": agg,
        }
    )


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Index CE/PE Specialist Replay")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Scope: `{report.get('scope')}`")
    lines.append(f"- Requested holdouts: `{', '.join(str(x) for x in (report.get('holdout_days_list') or []))}`")
    lines.append(f"- Completed holdouts: `{', '.join(str(x) for x in (report.get('completed_holdout_days') or []))}`")
    lines.append("")
    skipped = report.get("skipped_holdouts") or []
    if skipped:
        lines.append("## Skipped Holdouts")
        for item in skipped:
            lines.append(f"- holdout `{item.get('holdout_days')}` skipped: `{item.get('error')}`")
        lines.append("")
    lines.append("## Aggregate")
    for name, block in (report.get("aggregate_summary") or {}).items():
        lines.append(
            f"- `{name}`: wins=`{block.get('wins')}` "
            f"mean_1.5x=`{block.get('mean_chosen_side_hit_1p5x')}` "
            f"mean_2.0x=`{block.get('mean_chosen_side_hit_2p0x')}` "
            f"mean_trades=`{block.get('mean_trades')}` "
            f"mean_CE=`{block.get('mean_selected_ce')}` "
            f"mean_PE=`{block.get('mean_selected_pe')}`"
        )
    lines.append("")
    lines.append("## Windows")
    for win in report.get("windows") or []:
        lines.append(
            f"- holdout `{win.get('holdout_days')}` dates `{', '.join(win.get('holdout_dates') or [])}` "
            f"best `{win.get('best_variant')}` objective `{win.get('best_objective')}` coverage `{win.get('coverage')}`"
        )
        for name, payload in (win.get("variants") or {}).items():
            if payload.get("error"):
                lines.append(
                    f"  - `{name}`: error=`{payload.get('error')}` "
                    f"rows=`{payload.get('rows')}` "
                    f"coverage_guard=`{payload.get('coverage_guard')}`"
                )
                continue
            side = ((payload.get("policies") or {}).get("side_thresholds")) or {}
            diag = payload.get("diagnostics") or {}
            lines.append(
                f"  - `{name}`: trades=`{side.get('trades')}` "
                f"1.5x=`{side.get('chosen_side_hit_1p5x')}` "
                f"2.0x=`{side.get('chosen_side_hit_2p0x')}` "
                f"CEthr=`{(payload.get('ce_threshold') or {}).get('threshold')}` "
                f"PEthr=`{(payload.get('pe_threshold') or {}).get('threshold')}` "
                f"pred_counts=`{diag.get('pred_counts')}`"
            )
        lines.append("")
    lines.append("## Note")
    lines.append("- This runner is replay/debug only and does not touch live runtime.")
    lines.append("- It compares ungated, pooled-threshold, and side-threshold specialist policies on event-centered CE/PE overlay data.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run replay/debug for the index CE/PE specialist tuner.")
    parser.add_argument("--holdout-days-list", type=str, default="2,5,10,20")
    parser.add_argument("--scope", type=str, default="all_index", choices=["all_index", "nifty_only"])
    args = parser.parse_args()
    holdouts = [int(x.strip()) for x in str(args.holdout_days_list).split(",") if x.strip()]
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report(holdout_days_list=holdouts, scope=str(args.scope))
    ts = _now_ts()
    out_json = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_replay_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_replay_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_markdown(report), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
