#!/usr/bin/env python3
"""
Research-only experiment:
- Does stronger recent-data weighting help current intraday index/stocks behavior?
- Does adaptive recent feature selection help more than plain recency weighting?

No runtime/model deployment changes are made.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl
import xgboost as xgb

from sandbox_ultra_hybrid_signal_capture_tuner import (
    ROOT,
    _delta_metrics,
    _eval_shadow_segment,
    _evaluate_models,
    _normalize_importance,
    _rmse_improve_pct,
    _segment_dataset,
    _train_binary_head,
    _train_reg_head,
)


LOGS_DIR = ROOT / "logs"
SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
HOLDOUT_DAYS = (10, 31)
RESEARCH_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_research_consensus" / "ultra_hybrid_manifest.json"
SHADOW_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _load_manifest(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_base_models(ds: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    seg_dir = ds["seg_dir"]
    dir_model = xgb.XGBClassifier()
    dir_model.load_model(str(seg_dir / "direction_model.json"))
    spk_model = xgb.XGBClassifier()
    spk_model.load_model(str(seg_dir / "spike_model.json"))
    gain_model = xgb.XGBRegressor()
    gain_model.load_model(str(seg_dir / "gain_model.json"))
    stop_model = xgb.XGBRegressor()
    stop_model.load_model(str(seg_dir / "stop_model.json"))
    return dir_model, spk_model, gain_model, stop_model


def _evaluate_base_saved(ds: Dict[str, Any]) -> Dict[str, Any]:
    dir_model, spk_model, gain_model, stop_model = _load_base_models(ds)
    return _evaluate_models(
        test_df=ds["test_df"],
        feature_cols=ds["old_feature_cols"],
        direction_model=dir_model,
        direction_thr=float(ds["baseline_thresholds"]["direction"]),
        spike_model=spk_model,
        spike_thr=float(ds["baseline_thresholds"]["spike"]),
        gain_model=gain_model,
        stop_model=stop_model,
    )


def _recent_only_weights(n: int, profile: str) -> np.ndarray:
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    ranks = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
    if profile == "strong":
        weights = np.where(
            ranks >= 0.90,
            1.75,
            np.where(ranks >= 0.70, 1.28, np.where(ranks >= 0.40, 1.00, 0.72)),
        )
    else:
        weights = np.where(ranks >= 0.80, 1.30, np.where(ranks >= 0.45, 1.00, 0.85))
    return weights.astype(np.float32)


def _recent_only_sample_weight(train_df: pl.DataFrame, profile: str = "strong") -> np.ndarray:
    return _recent_only_weights(int(len(train_df)), profile=profile)


def _probe_recent_feature_sets(
    params: Dict[str, Any],
    feature_cols: List[str],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    keep_ratio: float = 0.72,
    min_keep: int = 24,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, Any]]:
    X_train = train_df.select(feature_cols).to_numpy().astype(np.float32)
    X_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    keep_n = min(len(feature_cols), max(min_keep, int(round(len(feature_cols) * float(keep_ratio)))))

    probe = copy.deepcopy(params or {})
    rounds = int(max(320, min(900, round(float(probe.get("n_estimators", 1200)) * 0.35))))
    probe["n_estimators"] = rounds
    probe.setdefault("n_jobs", 6)
    probe.setdefault("random_state", 42)
    probe.setdefault("tree_method", "hist")

    head_ranked: Dict[str, List[Tuple[str, float]]] = {}
    feature_cols_by_head: Dict[str, List[str]] = {}
    per_head_importance: Dict[str, Dict[str, float]] = {}

    for head_name, y_col, model_kind in (
        ("direction", "y_direction", "clf"),
        ("spike", "y_spike", "clf"),
        ("gain", "y_gain", "reg"),
        ("stop", "y_stop", "reg"),
    ):
        y_train = train_df[y_col].to_numpy()
        y_val = val_df[y_col].to_numpy()
        fit_kwargs: Dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
        fit_kwargs["sample_weight"] = _recent_only_sample_weight(train_df, profile="strong")

        if model_kind == "clf":
            p = copy.deepcopy(probe)
            p["objective"] = "binary:logistic"
            p["eval_metric"] = "logloss"
            pos = float(np.sum(y_train == 1))
            neg = float(np.sum(y_train == 0))
            if pos > 0 and neg > 0:
                p["scale_pos_weight"] = float(neg / pos)
            model = xgb.XGBClassifier(**p)
        else:
            p = copy.deepcopy(probe)
            p["objective"] = "reg:squarederror"
            p["eval_metric"] = "rmse"
            p.pop("scale_pos_weight", None)
            model = xgb.XGBRegressor(**p)

        model.fit(X_train, y_train, **fit_kwargs)
        raw_imp = model.get_booster().get_score(importance_type="gain")
        imp = _normalize_importance(raw_imp, feature_cols)
        per_head_importance[head_name] = imp
        ranked = sorted(((f, float(imp.get(f, 0.0))) for f in feature_cols), key=lambda x: x[1], reverse=True)
        head_ranked[head_name] = ranked
        feature_cols_by_head[head_name] = [f for f, _ in ranked[:keep_n]]

    agg_max = {
        f: float(
            max(
                per_head_importance["direction"].get(f, 0.0),
                per_head_importance["spike"].get(f, 0.0),
                per_head_importance["gain"].get(f, 0.0),
                per_head_importance["stop"].get(f, 0.0),
            )
        )
        for f in feature_cols
    }
    ranked_union = sorted(agg_max.items(), key=lambda x: x[1], reverse=True)
    union_cols = [f for f, _ in ranked_union[:keep_n]]
    summary = {
        "keep_ratio": float(keep_ratio),
        "keep_n": int(keep_n),
        "union_top20": [(f, _round(v, 6)) for f, v in ranked_union[:20]],
        "head_top10": {
            head_name: [(f, _round(v, 6)) for f, v in ranked[:10]]
            for head_name, ranked in head_ranked.items()
        },
        "head_keep_counts": {head_name: int(len(cols)) for head_name, cols in feature_cols_by_head.items()},
    }
    return union_cols, feature_cols_by_head, summary


def _train_variant(
    ds: Dict[str, Any],
    feature_cols: Any,
    params: Dict[str, Any],
    weight_profile: str | None,
) -> Dict[str, Any]:
    if isinstance(feature_cols, dict):
        dir_cols = list(feature_cols["direction"])
        spk_cols = list(feature_cols["spike"])
        gain_cols = list(feature_cols["gain"])
        stop_cols = list(feature_cols["stop"])
    else:
        cols = list(feature_cols)
        dir_cols = cols
        spk_cols = cols
        gain_cols = cols
        stop_cols = cols

    w = _recent_only_sample_weight(ds["train_df"], profile=weight_profile or "strong") if weight_profile else None

    dir_model, dir_thr, dir_train = _train_binary_head(
        params=params,
        feature_cols=dir_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=w,
    )
    spk_model, spk_thr, spk_train = _train_binary_head(
        params=params,
        feature_cols=spk_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=w,
    )
    gain_model, gain_train = _train_reg_head(
        params=params,
        feature_cols=gain_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=w,
    )
    stop_model, stop_train = _train_reg_head(
        params=params,
        feature_cols=stop_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=w,
    )

    metrics = _evaluate_models(
        test_df=ds["test_df"],
        feature_cols=feature_cols,
        direction_model=dir_model,
        direction_thr=float(dir_thr),
        spike_model=spk_model,
        spike_thr=float(spk_thr),
        gain_model=gain_model,
        stop_model=stop_model,
    )
    return {
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "metrics": metrics,
        "training": {
            "direction": dir_train,
            "spike": spk_train,
            "gain": gain_train,
            "stop": stop_train,
        },
    }


def _variant_summary(name: str, payload: Dict[str, Any], base_metrics: Dict[str, Any]) -> Dict[str, Any]:
    metrics = payload["metrics"]
    return {
        "name": name,
        "metrics": metrics,
        "delta_vs_base": _delta_metrics(metrics, base_metrics),
        "rmse_improvement_vs_base_pct": {
            "gain": _rmse_improve_pct(metrics["gain_rmse"], base_metrics["gain_rmse"]),
            "stop": _rmse_improve_pct(metrics["stop_rmse"], base_metrics["stop_rmse"]),
            "combined": _rmse_improve_pct(metrics["combined_rmse"], base_metrics["combined_rmse"]),
        },
    }


def _compare_row(name: str, metrics: Dict[str, Any], base_metrics: Dict[str, Any], shadow_metrics: Dict[str, Any], research_metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": name,
        "class_score": _round(metrics.get("class_score")),
        "direction_balanced_accuracy": _round(metrics.get("direction_balanced_accuracy")),
        "spike_balanced_accuracy": _round(metrics.get("spike_balanced_accuracy")),
        "signal_rate": _round(metrics.get("signal_rate")),
        "big_move_capture_spike_recall": _round(metrics.get("big_move_capture_spike_recall")),
        "combined_rmse": _round(metrics.get("combined_rmse")),
        "delta_vs_base_class": _round(metrics.get("class_score", 0.0) - base_metrics.get("class_score", 0.0), 6),
        "delta_vs_shadow_class": _round(metrics.get("class_score", 0.0) - shadow_metrics.get("class_score", 0.0), 6),
        "delta_vs_research_class": _round(metrics.get("class_score", 0.0) - research_metrics.get("class_score", 0.0), 6),
    }


def run_research() -> Dict[str, Any]:
    shadow_manifest = _load_manifest(SHADOW_MANIFEST_PATH)
    research_manifest = _load_manifest(RESEARCH_MANIFEST_PATH)
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "research_only_no_deploy",
        "question": "Does stronger recent weighting or adaptive recent feature selection outperform base/current shadow on current intraday index/stocks holdouts?",
        "holdouts": list(HOLDOUT_DAYS),
        "segments": {},
        "summary_rows": [],
    }

    for holdout_days in HOLDOUT_DAYS:
        hold_key = f"holdout_{holdout_days}d"
        report["segments"][hold_key] = {}
        for seg_key in SEGMENTS:
            try:
                ds = _segment_dataset(seg_key=seg_key, holdout_days=holdout_days)
            except RuntimeError as exc:
                msg = str(exc)
                report["segments"][hold_key][seg_key] = {
                    "segment": seg_key,
                    "holdout_days_requested": int(holdout_days),
                    "skipped": True,
                    "reason": msg,
                }
                report["summary_rows"].append(
                    {
                        "holdout": hold_key,
                        "segment": seg_key,
                        "class_winner": "SKIPPED",
                        "rmse_winner": "SKIPPED",
                        "signal_winner": "SKIPPED",
                        "recent_vs_base_class": None,
                        "adaptive_head_vs_base_class": None,
                        "adaptive_head_vs_shadow_class": None,
                        "adaptive_head_vs_research_class": None,
                    }
                )
                continue
            base_params = copy.deepcopy((ds["seg_meta"].get("best", {}) or {}).get("params", {}) or {})
            if not base_params:
                raise RuntimeError(f"{seg_key}: missing base params")

            base_metrics = _evaluate_base_saved(ds)
            shadow_eval = _eval_shadow_segment(seg_key, ds["test_df"], ds["old_feature_cols"], shadow_manifest)
            research_eval = _eval_shadow_segment(seg_key, ds["test_df"], ds["old_feature_cols"], research_manifest)
            shadow_metrics = (shadow_eval.get("metrics") or base_metrics) if shadow_eval.get("available") else base_metrics
            research_metrics = (research_eval.get("metrics") or base_metrics) if research_eval.get("available") else base_metrics

            recent_weighted = _train_variant(
                ds=ds,
                feature_cols=ds["old_feature_cols"],
                params=base_params,
                weight_profile="strong",
            )

            union_cols, head_cols, probe_summary = _probe_recent_feature_sets(
                params=base_params,
                feature_cols=list(ds["old_feature_cols"]),
                train_df=ds["train_df"],
                val_df=ds["val_df"],
            )

            adaptive_union = _train_variant(
                ds=ds,
                feature_cols=union_cols,
                params=base_params,
                weight_profile="strong",
            )
            adaptive_head = _train_variant(
                ds=ds,
                feature_cols=head_cols,
                params=base_params,
                weight_profile="strong",
            )

            variants = {
                "base_saved": {"metrics": base_metrics},
                "shadow_current": {"metrics": shadow_metrics},
                "research_consensus": {"metrics": research_metrics},
                "recent_weighted_strong": recent_weighted,
                "adaptive_recent_union": adaptive_union,
                "adaptive_recent_headselect": adaptive_head,
            }

            class_winner = max(variants.items(), key=lambda kv: float(kv[1]["metrics"].get("class_score", 0.0)))[0]
            rmse_winner = min(variants.items(), key=lambda kv: float(kv[1]["metrics"].get("combined_rmse", 1e9)))[0]
            signal_winner = max(variants.items(), key=lambda kv: float(kv[1]["metrics"].get("signal_rate", 0.0)))[0]

            compare_rows = [
                _compare_row(
                    name=name,
                    metrics=payload["metrics"],
                    base_metrics=base_metrics,
                    shadow_metrics=shadow_metrics,
                    research_metrics=research_metrics,
                )
                for name, payload in variants.items()
            ]

            seg_payload = {
                "segment": seg_key,
                "holdout_days_requested": int(holdout_days),
                "holdout_days_effective": int(len(ds["holdout_dates"])),
                "holdout_dates": ds["holdout_dates"],
                "rows": ds["rows"],
                "base_thresholds": ds["baseline_thresholds"],
                "shadow_available": bool(shadow_eval.get("available", False)),
                "research_consensus_available": bool(research_eval.get("available", False)),
                "probe_summary": probe_summary,
                "variants": {
                    "base_saved": {"metrics": base_metrics},
                    "shadow_current": {"metrics": shadow_metrics},
                    "research_consensus": {"metrics": research_metrics},
                    "recent_weighted_strong": _variant_summary("recent_weighted_strong", recent_weighted, base_metrics),
                    "adaptive_recent_union": _variant_summary("adaptive_recent_union", adaptive_union, base_metrics),
                    "adaptive_recent_headselect": _variant_summary("adaptive_recent_headselect", adaptive_head, base_metrics),
                },
                "winners": {
                    "class_score": class_winner,
                    "combined_rmse": rmse_winner,
                    "signal_rate": signal_winner,
                },
                "compare_table": compare_rows,
            }
            report["segments"][hold_key][seg_key] = seg_payload
            report["summary_rows"].append(
                {
                    "holdout": hold_key,
                    "segment": seg_key,
                    "class_winner": class_winner,
                    "rmse_winner": rmse_winner,
                    "signal_winner": signal_winner,
                    "recent_vs_base_class": _round(
                        recent_weighted["metrics"]["class_score"] - base_metrics["class_score"],
                        6,
                    ),
                    "adaptive_head_vs_base_class": _round(
                        adaptive_head["metrics"]["class_score"] - base_metrics["class_score"],
                        6,
                    ),
                    "adaptive_head_vs_shadow_class": _round(
                        adaptive_head["metrics"]["class_score"] - shadow_metrics["class_score"],
                        6,
                    ),
                    "adaptive_head_vs_research_class": _round(
                        adaptive_head["metrics"]["class_score"] - research_metrics["class_score"],
                        6,
                    ),
                }
            )
    return report


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"recent_weight_adaptive_research_{stamp}.json"
    out_md = LOGS_DIR / f"recent_weight_adaptive_research_{stamp}.md"
    out_latest_json = LOGS_DIR / "recent_weight_adaptive_research_latest.json"
    out_latest_md = LOGS_DIR / "recent_weight_adaptive_research_latest.md"

    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    lines: List[str] = [
        "# Recent Weight / Adaptive Feature Research",
        "",
        f"- Generated: `{report.get('generated_at')}`",
        f"- Holdouts: `{', '.join(str(x) for x in report.get('holdouts', []))}` days",
        "",
        "## Summary Rows",
    ]
    for row in report.get("summary_rows", []):
        lines.append(
            f"- `{row['holdout']}` `{row['segment']}`: "
            f"class_winner=`{row['class_winner']}`, rmse_winner=`{row['rmse_winner']}`, "
            f"recent_vs_base_class=`{row['recent_vs_base_class']}`, "
            f"adaptive_head_vs_base_class=`{row['adaptive_head_vs_base_class']}`, "
            f"adaptive_head_vs_shadow_class=`{row['adaptive_head_vs_shadow_class']}`, "
            f"adaptive_head_vs_research_class=`{row['adaptive_head_vs_research_class']}`"
        )

    for hold_key, segs in (report.get("segments", {}) or {}).items():
        lines.extend(["", f"## {hold_key}"])
        for seg_key, payload in (segs or {}).items():
            lines.extend(["", f"### {seg_key}"])
            if bool(payload.get("skipped", False)):
                lines.append(f"- skipped: `{payload.get('reason')}`")
                continue
            lines.append(f"- holdout_dates: `{', '.join(payload.get('holdout_dates', []))}`")
            lines.append(
                f"- winners: class=`{payload['winners']['class_score']}`, "
                f"rmse=`{payload['winners']['combined_rmse']}`, signal=`{payload['winners']['signal_rate']}`"
            )
            lines.append("- compare:")
            for row in payload.get("compare_table", []):
                lines.append(
                    f"  - `{row['name']}` class=`{row['class_score']}` dir_bal=`{row['direction_balanced_accuracy']}` "
                    f"spk_bal=`{row['spike_balanced_accuracy']}` signal=`{row['signal_rate']}` "
                    f"big_move=`{row['big_move_capture_spike_recall']}` rmse=`{row['combined_rmse']}` "
                    f"dv_base=`{row['delta_vs_base_class']}` dv_shadow=`{row['delta_vs_shadow_class']}` "
                    f"dv_research=`{row['delta_vs_research_class']}`"
                )
            lines.append("- adaptive recent top features:")
            for head_name, ranked in (payload.get("probe_summary", {}).get("head_top10", {}) or {}).items():
                joined = ", ".join(f"{name}:{score}" for name, score in ranked)
                lines.append(f"  - `{head_name}`: {joined}")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_latest_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_json, out_md


def main() -> None:
    report = run_research()
    out_json, out_md = write_report(report)
    print(json.dumps({"ok": True, "json": str(out_json), "md": str(out_md)}, indent=2))


if __name__ == "__main__":
    main()
