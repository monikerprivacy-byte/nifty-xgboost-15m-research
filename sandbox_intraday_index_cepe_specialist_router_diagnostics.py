#!/usr/bin/env python3
"""
Router / threshold diagnostics for the full-history index CE/PE specialist lane.

Purpose:
- Explain why current side-threshold routing collapses on longer holdouts.
- Compare alternative no-leak router policies on the same trained heads.

Research only: no deployment / manifest overwrite / live runtime changes.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import sandbox_intraday_index_cepe_specialist_replay as replay
import sandbox_intraday_index_cepe_specialist_tuner as tuner
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
    except Exception:
        return None
    if not np.isfinite(fv):
        return None
    return float(fv)


def _round(v: Any, digits: int = 4) -> Any:
    fv = _safe_float(v)
    if fv is None:
        return None
    return round(float(fv), digits)


def _policy_from_labels(test_df: pd.DataFrame, labels_all: Sequence[str], *, policy_name: str) -> Dict[str, Any]:
    labels = np.asarray(labels_all, dtype=object)
    allow = np.not_equal(labels, "NONE")
    sub = test_df.loc[allow].copy().reset_index(drop=True)
    active = labels[allow]
    return replay._policy_summary(
        sub,
        active,
        np.ones(len(sub), dtype=np.float32),
        np.zeros(len(sub), dtype=np.float32),
        np.ones(len(sub), dtype=bool),
        policy_name=policy_name,
    )


def _score_policy(summary: Dict[str, Any]) -> float:
    hit15 = _safe_float(summary.get("chosen_side_hit_1p5x")) or 0.0
    hit20 = _safe_float(summary.get("chosen_side_hit_2p0x")) or 0.0
    trades = _safe_float(summary.get("trades")) or 0.0
    counts = (summary.get("summary") or {}).get("selected_counts") or {}
    ce = float(counts.get("CE", 0) or 0)
    pe = float(counts.get("PE", 0) or 0)
    balanced = 1.0 if ce > 0 and pe > 0 else 0.0
    return (hit15 * 100.0) + (hit20 * 20.0) + min(trades, 100.0) * 0.05 + balanced * 3.0


def _fit_variant_payload(split: Dict[str, Any], variant_name: str) -> Dict[str, Any]:
    variant = tuner.SpecialistVariant(name=str(variant_name), feature_cols=list(tuner.FEATURE_VARIANTS[str(variant_name)]))
    train_pool_df = tuner._feature_ready_subframe(split["train_pool_df"], variant.feature_cols)
    test_df = tuner._feature_ready_subframe(split["test_df"], variant.feature_cols)
    if train_pool_df.empty or test_df.empty:
        return {"variant": str(variant_name), "error": "empty_feature_ready_split"}

    ce_head = tuner._select_head_split(train_pool_df, target_col="y_ce_1p5x", head_name="CE")
    pe_head = tuner._select_head_split(train_pool_df, target_col="y_pe_1p5x", head_name="PE")
    coverage = {
        "train_pool": tuner._side_target_stats(train_pool_df),
        "test": tuner._side_target_stats(test_df),
        "ce_head": jsonify({k: v for k, v in ce_head.items() if k not in ("train_df", "val_df")}),
        "pe_head": jsonify({k: v for k, v in pe_head.items() if k not in ("train_df", "val_df")}),
    }
    if not bool(ce_head.get("ok")) or not bool(pe_head.get("ok")):
        return {"variant": str(variant_name), "error": "insufficient_head_split_coverage", "coverage": coverage}

    ce_model = tuner._fit_head(ce_head["train_df"], ce_head["val_df"], variant.feature_cols, "y_ce_1p5x")
    pe_model = tuner._fit_head(pe_head["train_df"], pe_head["val_df"], variant.feature_cols, "y_pe_1p5x")

    ce_val_probs = tuner._predict_prob(ce_model, ce_head["val_df"], variant.feature_cols)
    pe_val_probs = tuner._predict_prob(pe_model, pe_head["val_df"], variant.feature_cols)
    ce_test_probs = tuner._predict_prob(ce_model, test_df, variant.feature_cols)
    pe_test_probs = tuner._predict_prob(pe_model, test_df, variant.feature_cols)

    ce_thr = tuner._pick_threshold(
        ce_val_probs,
        ce_head["val_df"]["y_ce_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(ce_head["val_df"]) * 0.08)),
    )
    pe_thr = tuner._pick_threshold(
        pe_val_probs,
        pe_head["val_df"]["y_pe_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(pe_head["val_df"]) * 0.08)),
    )

    pred = np.where(np.asarray(ce_test_probs) >= np.asarray(pe_test_probs), "CE", "PE")
    ce_allow = (
        np.zeros(len(test_df), dtype=bool)
        if ce_thr.get("threshold") is None
        else (np.asarray(ce_test_probs) >= float(ce_thr["threshold"]))
    )
    pe_allow = (
        np.zeros(len(test_df), dtype=bool)
        if pe_thr.get("threshold") is None
        else (np.asarray(pe_test_probs) >= float(pe_thr["threshold"]))
    )

    current_allow = np.where(pred == "CE", ce_allow, pe_allow)
    current = replay._policy_summary(
        test_df,
        pred,
        ce_test_probs,
        pe_test_probs,
        current_allow,
        policy_name="argmax_side_thresholds",
    )

    ce_priority_labels = np.where(ce_allow, "CE", np.where(pe_allow, "PE", "NONE"))
    ce_priority = _policy_from_labels(test_df, ce_priority_labels, policy_name="ce_priority_thresholds")

    ce_surplus = np.where(
        ce_allow,
        (np.asarray(ce_test_probs) - float(ce_thr.get("threshold") or 0.0)) / max(float(ce_thr.get("threshold") or 1.0), 1e-6),
        -np.inf,
    )
    pe_surplus = np.where(
        pe_allow,
        (np.asarray(pe_test_probs) - float(pe_thr.get("threshold") or 0.0)) / max(float(pe_thr.get("threshold") or 1.0), 1e-6),
        -np.inf,
    )
    surplus_labels = np.where(
        np.isfinite(ce_surplus) & ((ce_surplus >= pe_surplus) | ~np.isfinite(pe_surplus)),
        "CE",
        np.where(np.isfinite(pe_surplus), "PE", "NONE"),
    )
    surplus_router = _policy_from_labels(test_df, surplus_labels, policy_name="threshold_surplus_router")

    return jsonify(
        {
            "variant": str(variant_name),
            "feature_count": int(len(variant.feature_cols)),
            "rows": {
                "train_pool": int(len(train_pool_df)),
                "test": int(len(test_df)),
            },
            "coverage": coverage,
            "ce_threshold": {k: ce_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
            "pe_threshold": {k: pe_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
            "diagnostics": {
                "pred_counts": {str(k): int(v) for k, v in pd.Series(pred).value_counts().to_dict().items()},
                "ce_pass_count": int(np.sum(ce_allow)),
                "pe_pass_count": int(np.sum(pe_allow)),
                "mean_ce_prob": _round(np.mean(np.asarray(ce_test_probs, dtype=np.float64))),
                "mean_pe_prob": _round(np.mean(np.asarray(pe_test_probs, dtype=np.float64))),
                "median_ce_prob": _round(np.median(np.asarray(ce_test_probs, dtype=np.float64))),
                "median_pe_prob": _round(np.median(np.asarray(pe_test_probs, dtype=np.float64))),
                "min_ce_prob": _round(np.min(np.asarray(ce_test_probs, dtype=np.float64))),
                "max_ce_prob": _round(np.max(np.asarray(ce_test_probs, dtype=np.float64))),
                "min_pe_prob": _round(np.min(np.asarray(pe_test_probs, dtype=np.float64))),
                "max_pe_prob": _round(np.max(np.asarray(pe_test_probs, dtype=np.float64))),
            },
            "policies": {
                "argmax_side_thresholds": current,
                "ce_priority_thresholds": ce_priority,
                "threshold_surplus_router": surplus_router,
            },
            "policy_scores": {
                "argmax_side_thresholds": _round(_score_policy(current)),
                "ce_priority_thresholds": _round(_score_policy(ce_priority)),
                "threshold_surplus_router": _round(_score_policy(surplus_router)),
            },
        }
    )


def _best_policy_name(item: Dict[str, Any]) -> Optional[str]:
    scores = item.get("policy_scores") or {}
    if not scores:
        return None
    valid = {str(k): _safe_float(v) for k, v in scores.items()}
    valid = {k: v for k, v in valid.items() if v is not None}
    if not valid:
        return None
    return max(valid, key=valid.get)


def run_diagnostics(*, scope: str, holdouts: Sequence[int], variants: Sequence[str]) -> Dict[str, Any]:
    windows: List[Dict[str, Any]] = []
    for holdout in holdouts:
        bundle = tuner._build_event_frame_bundle(holdout_days=int(holdout), scope=str(scope))
        split = tuner._split_frame(bundle["frame"], holdout_days=int(holdout))
        variants_out = [_fit_variant_payload(split, name) for name in variants]
        windows.append(
            jsonify(
                {
                    "holdout_days": int(holdout),
                    "holdout_dates": list(split["holdout_dates"]),
                    "coverage": {
                        "rows": int(len(bundle["frame"])),
                        "unique_dates": int(bundle["frame"]["date"].nunique()) if not bundle["frame"].empty else 0,
                        "label_counts": {str(k): int(v) for k, v in bundle["frame"]["label"].value_counts().to_dict().items()},
                    },
                    "variants": variants_out,
                }
            )
        )
    return jsonify(
        {
            "generated_at": _now_iso(),
            "scope": str(scope),
            "holdouts": [int(h) for h in holdouts],
            "variants": [str(v) for v in variants],
            "windows": windows,
        }
    )


def write_reports(result: Dict[str, Any]) -> Dict[str, str]:
    ts = _now_ts()
    json_path = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_router_diagnostics_{ts}.json"
    md_path = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_router_diagnostics_{ts}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines: List[str] = [
        "# Index CE/PE Specialist Router Diagnostics",
        "",
        f"- Generated: `{result.get('generated_at')}`",
        f"- Scope: `{result.get('scope')}`",
        f"- Holdouts: `{result.get('holdouts')}`",
        f"- Variants: `{result.get('variants')}`",
        "",
    ]
    for window in result.get("windows") or []:
        lines.append(f"## Holdout `{window.get('holdout_days')}`")
        lines.append("")
        lines.append(f"- Dates: `{window.get('holdout_dates')}`")
        lines.append(f"- Coverage: `{window.get('coverage')}`")
        lines.append("")
        for item in window.get("variants") or []:
            lines.append(f"### `{item.get('variant')}`")
            lines.append("")
            if item.get("error"):
                lines.append(f"- error: `{item.get('error')}`")
                lines.append("")
                continue
            lines.append(f"- CE threshold: `{item.get('ce_threshold')}`")
            lines.append(f"- PE threshold: `{item.get('pe_threshold')}`")
            lines.append(f"- Diagnostics: `{item.get('diagnostics')}`")
            lines.append(f"- Best policy by score: `{_best_policy_name(item)}`")
            for name, summary in (item.get("policies") or {}).items():
                counts = (summary.get("summary") or {}).get("selected_counts") or {}
                lines.append(
                    f"- `{name}`: trades=`{summary.get('trades')}` 1.5x=`{roundish(summary.get('chosen_side_hit_1p5x'))}` "
                    f"2.0x=`{roundish(summary.get('chosen_side_hit_2p0x'))}` sides=`CE {int(counts.get('CE', 0) or 0)} / PE {int(counts.get('PE', 0) or 0)}` "
                    f"score=`{roundish((item.get('policy_scores') or {}).get(name))}`"
                )
            lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "md": str(md_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index CE/PE specialist router diagnostics")
    parser.add_argument("--scope", default="all_index", choices=["all_index", "nifty_only"])
    parser.add_argument("--holdouts", nargs="+", type=int, default=[2, 5])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "base_option_only",
            "base_plus_trend_geom",
            "base_plus_pressure",
            "base_plus_trend_pressure",
            "base_plus_trend_pressure_cepe",
        ],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_diagnostics(scope=str(args.scope), holdouts=args.holdouts, variants=args.variants)
    paths = write_reports(result)
    print(json.dumps({"result": result, "paths": paths}, indent=2))


if __name__ == "__main__":
    main()
