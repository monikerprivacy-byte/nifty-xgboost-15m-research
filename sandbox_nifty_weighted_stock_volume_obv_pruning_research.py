#!/usr/bin/env python3
"""
Research-only pruning sweep for weighted stock-volume OBV features on NIFTY.

Goal:
- keep the stock-weighted CE/PE OBV feature family
- prune noisy features instead of injecting the whole pack blindly
- compare full pack vs pruned subsets on the same overlap window and split

This does not mutate production models.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import polars as pl

from data_engine import DataEngine
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_segment_meta,
    load_raw_rows,
    resolve_feature_columns,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from utils.intraday_table_router import intraday_research_table

from sandbox_nifty_weighted_stock_volume_obv_xgb_research import (
    FEATURE_PACKS,
    LOGS_DIR,
    ROOT,
    SEG_KEY,
    STOCK_OBV_FEATURES,
    TARGET_SYMBOL,
    TRACKED_STOCK_WEIGHT_NORM,
    TRACKED_STOCK_WEIGHTS,
    TOTAL_TRACKED_WEIGHT,
    _metric_delta,
    _prepare_stock_side_features,
    _train_variant,
    json_safe,
    now_ts,
)


ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
FEATURE_MIN_COUNT = 3
CLASS_EPS = 0.0005
DIR_EPS = 0.0005
SPIKE_EPS = 0.0005
RMSE_EPS = 0.01


def _prepare_frames() -> Dict[str, Any]:
    seg_dir = ULTRA_DIR / SEG_KEY.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(SEG_KEY, seg_meta)
    table = intraday_research_table() if src_type.startswith("INTRA") else "options_data"
    base_features = list(DataEngine().get_feature_columns())

    nifty_raw = load_raw_rows(table, [TARGET_SYMBOL])
    nifty_raw = apply_intraday_quality_filter(nifty_raw, SEG_KEY)
    if nifty_raw.is_empty():
        raise RuntimeError("NIFTY intraday raw data empty after quality filter")

    stock_raw = load_raw_rows(table, list(TRACKED_STOCK_WEIGHTS.keys()))
    stock_raw = apply_intraday_quality_filter(stock_raw, "INTRADAY_STOCKS_15M")
    if stock_raw.is_empty():
        raise RuntimeError("Tracked stock raw data empty after quality filter")

    feature_path = seg_dir / "feature_columns.pkl"
    baseline_feature_cols = resolve_feature_columns(SEG_KEY, src_type, base_features, feature_path)
    augmented_feature_cols = list(baseline_feature_cols) + list(STOCK_OBV_FEATURES)

    de = DataEngine()
    feat = de.engineer_all_features(nifty_raw)
    if feat.is_empty():
        raise RuntimeError("NIFTY engineered feature frame empty")

    time_col = "ts" if ("ts" in feat.columns and bool(feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        SEG_KEY,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 1.5)),
    )
    pair = build_pair_frame(
        df_feat=feat,
        base_features=base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    pair = ensure_feature_cols(pair, baseline_feature_cols)
    if pair.is_empty():
        raise RuntimeError("NIFTY pair frame empty")

    stock_panel = _prepare_stock_side_features(stock_raw)
    stock_pl = pl.from_pandas(stock_panel).with_columns(pl.col("ts").cast(pl.Datetime("us")))
    if time_col == "ts":
        pair_aug = pair.join(stock_pl, on="ts", how="inner")
        pair_aug = pair_aug.filter((pl.col("stockw_ce_cov") > 0.0) & (pl.col("stockw_pe_cov") > 0.0))
    else:
        pair_aug = pair.join(stock_pl.with_columns(pl.col("ts").dt.date().alias("date")).drop("ts"), on="date", how="inner")
    if pair_aug.is_empty():
        raise RuntimeError("No overlap rows after joining stock OBV features")

    pair_aug = ensure_feature_cols(pair_aug, augmented_feature_cols)
    pair_base = pair_aug.select([c for c in pair_aug.columns if c not in STOCK_OBV_FEATURES])
    pair_base = ensure_feature_cols(pair_base, baseline_feature_cols)

    train_base, val_base, test_base = split_time_ordered(pair_base, time_col)
    train_aug, val_aug, test_aug = split_time_ordered(pair_aug, time_col)
    if train_base.is_empty() or val_base.is_empty() or test_base.is_empty():
        raise RuntimeError("Baseline split invalid")
    if train_aug.is_empty() or val_aug.is_empty() or test_aug.is_empty():
        raise RuntimeError("Augmented split invalid")

    params = dict((seg_meta.get("best", {}) or {}).get("params", {}) or {})
    if not params:
        params = {
            "n_estimators": 1080,
            "learning_rate": 0.023,
            "max_depth": 2,
            "min_child_weight": 11,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "gamma": 0.1,
            "early_stopping_rounds": 80,
        }

    overlap_days = sorted({str(x)[:10] for x in pair_aug["ts"].to_list()}) if "ts" in pair_aug.columns else sorted({str(x) for x in pair_aug["date"].to_list()})
    coverage_stats = {
        "ce_cov_mean": float(pair_aug["stockw_ce_cov"].mean()),
        "pe_cov_mean": float(pair_aug["stockw_pe_cov"].mean()),
        "ce_cov_median": float(pair_aug["stockw_ce_cov"].median()),
        "pe_cov_median": float(pair_aug["stockw_pe_cov"].median()),
        "active_names_ce_mean": float(pair_aug["stockw_ce_active_names"].mean()),
        "active_names_pe_mean": float(pair_aug["stockw_pe_active_names"].mean()),
    }

    return {
        "source_table": table,
        "source_type": src_type,
        "seg_meta": seg_meta,
        "time_col": time_col,
        "spike_min_return_pct": spike_min_return_pct,
        "params": params,
        "baseline_feature_cols": baseline_feature_cols,
        "train_base": train_base,
        "val_base": val_base,
        "test_base": test_base,
        "train_aug": train_aug,
        "val_aug": val_aug,
        "test_aug": test_aug,
        "rows": {
            "nifty_raw": int(len(nifty_raw)),
            "nifty_features": int(len(feat)),
            "nifty_pair_prejoin": int(len(pair)),
            "stock_raw": int(len(stock_raw)),
            "stock_panel_rows": int(len(stock_panel)),
            "overlap_pair_rows": int(len(pair_aug)),
            "train": int(len(train_aug)),
            "val": int(len(val_aug)),
            "test": int(len(test_aug)),
        },
        "overlap": {
            "date_min": overlap_days[0] if overlap_days else "",
            "date_max": overlap_days[-1] if overlap_days else "",
            "days": int(len(set(overlap_days))),
            "coverage_stats": coverage_stats,
        },
    }


def _result_score(result: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    metrics = result["metrics"]
    selected = result["selected_actuals"]
    return (
        float(metrics["class_score"]),
        float(metrics["direction_balanced_accuracy"]),
        float(metrics["spike_balanced_accuracy"]),
        -float(metrics["combined_rmse"]),
        float(selected["selected_actual_mean_return_pct"]),
        float(selected["selected_actual_spike_rate"]),
    )


def _is_better(candidate: Dict[str, Any], current: Dict[str, Any]) -> bool:
    c = candidate["metrics"]
    x = current["metrics"]
    if float(c["class_score"]) > float(x["class_score"]) + CLASS_EPS:
        return True
    if abs(float(c["class_score"]) - float(x["class_score"])) <= CLASS_EPS:
        if float(c["direction_balanced_accuracy"]) > float(x["direction_balanced_accuracy"]) + DIR_EPS:
            return True
        if abs(float(c["direction_balanced_accuracy"]) - float(x["direction_balanced_accuracy"])) <= DIR_EPS:
            if float(c["spike_balanced_accuracy"]) > float(x["spike_balanced_accuracy"]) + SPIKE_EPS:
                return True
            if abs(float(c["spike_balanced_accuracy"]) - float(x["spike_balanced_accuracy"])) <= SPIKE_EPS:
                if float(c["combined_rmse"]) < float(x["combined_rmse"]) - RMSE_EPS:
                    return True
    return False


def _delta_vs(base: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, float]:
    return {
        "class_score": _metric_delta(base, result, ("metrics", "class_score")),
        "direction_balanced_accuracy": _metric_delta(base, result, ("metrics", "direction_balanced_accuracy")),
        "spike_balanced_accuracy": _metric_delta(base, result, ("metrics", "spike_balanced_accuracy")),
        "gain_rmse": _metric_delta(base, result, ("metrics", "gain_rmse")),
        "stop_rmse": _metric_delta(base, result, ("metrics", "stop_rmse")),
        "combined_rmse": _metric_delta(base, result, ("metrics", "combined_rmse")),
        "selected_actual_mean_return_pct": _metric_delta(base, result, ("selected_actuals", "selected_actual_mean_return_pct")),
        "selected_actual_spike_rate": _metric_delta(base, result, ("selected_actuals", "selected_actual_spike_rate")),
        "selected_count": _metric_delta(base, result, ("selected_actuals", "selected_count")),
    }


def _eval_subset(
    features: List[str],
    ctx: Dict[str, Any],
    cache: Dict[Tuple[str, ...], Dict[str, Any]],
) -> Dict[str, Any]:
    key = tuple(sorted(features))
    cached = cache.get(key)
    if cached is not None:
        return cached
    cols = list(ctx["baseline_feature_cols"]) + list(features)
    result = _train_variant(
        ctx["train_aug"],
        ctx["val_aug"],
        ctx["test_aug"],
        cols,
        ctx["params"],
        ctx["spike_min_return_pct"],
    )
    payload = {
        "features": list(features),
        "feature_count": int(len(features)),
        "result": result,
        "score_tuple": _result_score(result),
    }
    cache[key] = payload
    return payload


def _screen_single_feature_drops(
    full_features: List[str],
    full_payload: Dict[str, Any],
    baseline: Dict[str, Any],
    ctx: Dict[str, Any],
    cache: Dict[Tuple[str, ...], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for feat in full_features:
        subset = [x for x in full_features if x != feat]
        payload = _eval_subset(subset, ctx, cache)
        rows.append(
            {
                "dropped_feature": feat,
                "feature_count": len(subset),
                "delta_vs_full": _delta_vs(full_payload["result"], payload["result"]),
                "delta_vs_baseline": _delta_vs(baseline, payload["result"]),
                "score_tuple": payload["score_tuple"],
            }
        )
    rows.sort(
        key=lambda x: (
            float(x["delta_vs_full"]["class_score"]),
            float(x["delta_vs_full"]["direction_balanced_accuracy"]),
            float(x["delta_vs_full"]["spike_balanced_accuracy"]),
            -float(x["delta_vs_full"]["combined_rmse"]),
        ),
        reverse=True,
    )
    return rows


def _greedy_backward_prune(
    seed_features: List[str],
    baseline: Dict[str, Any],
    ctx: Dict[str, Any],
    cache: Dict[Tuple[str, ...], Dict[str, Any]],
) -> Dict[str, Any]:
    trace: List[Dict[str, Any]] = []
    current = _eval_subset(seed_features, ctx, cache)
    while len(current["features"]) > FEATURE_MIN_COUNT:
        candidates: List[Dict[str, Any]] = []
        for feat in current["features"]:
            subset = [x for x in current["features"] if x != feat]
            payload = _eval_subset(subset, ctx, cache)
            candidates.append(
                {
                    "dropped_feature": feat,
                    "payload": payload,
                    "delta_vs_current": _delta_vs(current["result"], payload["result"]),
                    "delta_vs_baseline": _delta_vs(baseline, payload["result"]),
                }
            )
        candidates.sort(
            key=lambda x: (
                float(x["payload"]["score_tuple"][0]),
                float(x["payload"]["score_tuple"][1]),
                float(x["payload"]["score_tuple"][2]),
                float(x["payload"]["score_tuple"][3]),
            ),
            reverse=True,
        )
        best = candidates[0]
        if not _is_better(best["payload"]["result"], current["result"]):
            break
        trace.append(
            {
                "action": "drop",
                "feature": best["dropped_feature"],
                "remaining_features": list(best["payload"]["features"]),
                "delta_vs_previous": best["delta_vs_current"],
                "delta_vs_baseline": best["delta_vs_baseline"],
            }
        )
        current = best["payload"]
    return {
        "final": current,
        "trace": trace,
    }


def _greedy_add_back(
    base_features: List[str],
    pool_features: List[str],
    baseline: Dict[str, Any],
    ctx: Dict[str, Any],
    cache: Dict[Tuple[str, ...], Dict[str, Any]],
) -> Dict[str, Any]:
    trace: List[Dict[str, Any]] = []
    current = _eval_subset(base_features, ctx, cache)
    remaining = [x for x in pool_features if x not in current["features"]]
    while remaining:
        candidates: List[Dict[str, Any]] = []
        for feat in remaining:
            subset = list(current["features"]) + [feat]
            payload = _eval_subset(subset, ctx, cache)
            candidates.append(
                {
                    "added_feature": feat,
                    "payload": payload,
                    "delta_vs_current": _delta_vs(current["result"], payload["result"]),
                    "delta_vs_baseline": _delta_vs(baseline, payload["result"]),
                }
            )
        candidates.sort(
            key=lambda x: (
                float(x["payload"]["score_tuple"][0]),
                float(x["payload"]["score_tuple"][1]),
                float(x["payload"]["score_tuple"][2]),
                float(x["payload"]["score_tuple"][3]),
            ),
            reverse=True,
        )
        best = candidates[0]
        if not _is_better(best["payload"]["result"], current["result"]):
            break
        trace.append(
            {
                "action": "add",
                "feature": best["added_feature"],
                "features": list(best["payload"]["features"]),
                "delta_vs_previous": best["delta_vs_current"],
                "delta_vs_baseline": best["delta_vs_baseline"],
            }
        )
        current = best["payload"]
        remaining = [x for x in pool_features if x not in current["features"]]
    return {
        "final": current,
        "trace": trace,
    }


def run_research() -> Dict[str, Any]:
    ctx = _prepare_frames()
    t0 = time.time()
    baseline = _train_variant(
        ctx["train_base"],
        ctx["val_base"],
        ctx["test_base"],
        ctx["baseline_feature_cols"],
        ctx["params"],
        ctx["spike_min_return_pct"],
    )
    full_features = list(STOCK_OBV_FEATURES)
    cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    full_payload = _eval_subset(full_features, ctx, cache)
    single_drop_rows = _screen_single_feature_drops(full_features, full_payload, baseline, ctx, cache)
    noisy_features = [row["dropped_feature"] for row in single_drop_rows if float(row["delta_vs_full"]["class_score"]) > CLASS_EPS]

    backward = _greedy_backward_prune(full_features, baseline, ctx, cache)
    pruned_payload = backward["final"]
    add_back = _greedy_add_back(pruned_payload["features"], full_features, baseline, ctx, cache)
    floating_payload = add_back["final"]

    seed_pack = list(FEATURE_PACKS["spread_conflict"])
    seed_forward = _greedy_add_back(seed_pack, full_features, baseline, ctx, cache)
    seed_payload = seed_forward["final"]

    finalists = {
        "full": full_payload,
        "pruned": pruned_payload,
        "floating": floating_payload,
        "spread_seed": seed_payload,
    }
    best_name = max(
        finalists.keys(),
        key=lambda name: finalists[name]["score_tuple"],
    )
    best_payload = finalists[best_name]

    result = {
        "generated_at": datetime.now().isoformat(),
        "segment": SEG_KEY,
        "target_symbol": TARGET_SYMBOL,
        "source_table": ctx["source_table"],
        "source_type": ctx["source_type"],
        "weights_raw_pct": TRACKED_STOCK_WEIGHTS,
        "weights_tracked_norm_pct": {k: round(v * 100.0, 4) for k, v in TRACKED_STOCK_WEIGHT_NORM.items()},
        "tracked_weight_total_pct": TOTAL_TRACKED_WEIGHT,
        "rows": ctx["rows"],
        "overlap": ctx["overlap"],
        "baseline_feature_count": int(len(ctx["baseline_feature_cols"])),
        "full_stock_feature_count": int(len(full_features)),
        "baseline": baseline,
        "full_pack": {
            "features": full_features,
            "result": full_payload["result"],
            "delta_vs_baseline": _delta_vs(baseline, full_payload["result"]),
        },
        "single_drop_screen": single_drop_rows,
        "noisy_feature_candidates": noisy_features,
        "backward_prune": {
            "trace": backward["trace"],
            "final_features": pruned_payload["features"],
            "result": pruned_payload["result"],
            "delta_vs_baseline": _delta_vs(baseline, pruned_payload["result"]),
            "delta_vs_full": _delta_vs(full_payload["result"], pruned_payload["result"]),
        },
        "floating_add_back": {
            "trace": add_back["trace"],
            "final_features": floating_payload["features"],
            "result": floating_payload["result"],
            "delta_vs_baseline": _delta_vs(baseline, floating_payload["result"]),
            "delta_vs_full": _delta_vs(full_payload["result"], floating_payload["result"]),
        },
        "spread_seed_add_back": {
            "seed_features": seed_pack,
            "trace": seed_forward["trace"],
            "final_features": seed_payload["features"],
            "result": seed_payload["result"],
            "delta_vs_baseline": _delta_vs(baseline, seed_payload["result"]),
            "delta_vs_full": _delta_vs(full_payload["result"], seed_payload["result"]),
        },
        "best_variant": {
            "name": best_name,
            "features": best_payload["features"],
            "feature_count": best_payload["feature_count"],
            "result": best_payload["result"],
            "delta_vs_baseline": _delta_vs(baseline, best_payload["result"]),
            "delta_vs_full": _delta_vs(full_payload["result"], best_payload["result"]),
        },
        "verdict": "improved_over_full_not_baseline" if _is_better(best_payload["result"], full_payload["result"]) and not _is_better(best_payload["result"], baseline) else (
            "improved_over_baseline" if _is_better(best_payload["result"], baseline) else "still_worse_than_baseline"
        ),
        "runtime_sec": round(time.time() - t0, 2),
        "evaluated_subsets": int(len(cache)),
    }
    return result


def render_markdown(report: Dict[str, Any]) -> str:
    best = report["best_variant"]
    best_delta = best["delta_vs_baseline"]
    full_delta = report["full_pack"]["delta_vs_baseline"]
    lines = [
        "# NIFTY Weighted Stock Volume OBV Pruning Research",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Segment: `{report['segment']}` | Target symbol: `{report['target_symbol']}`",
        f"- Source table: `{report['source_table']}` | Source type: `{report['source_type']}`",
        f"- Verdict: `{report['verdict']}`",
        f"- Evaluated subsets: `{report['evaluated_subsets']}`",
        f"- Overlap: `{report['overlap']['date_min']}` -> `{report['overlap']['date_max']}` | days `{report['overlap']['days']}`",
        f"- Rows train/val/test: `{report['rows']['train']}` / `{report['rows']['val']}` / `{report['rows']['test']}`",
        "",
        "## Full Pack",
        f"- Feature count: `{len(report['full_pack']['features'])}`",
        f"- Class score delta vs baseline: `{full_delta['class_score']:.4f}`",
        f"- Direction bal delta vs baseline: `{full_delta['direction_balanced_accuracy']:.4f}`",
        f"- Spike bal delta vs baseline: `{full_delta['spike_balanced_accuracy']:.4f}`",
        f"- Combined RMSE delta vs baseline: `{full_delta['combined_rmse']:.4f}`",
        "",
        "## Noisy Candidates",
    ]
    if report["noisy_feature_candidates"]:
        for name in report["noisy_feature_candidates"]:
            lines.append(f"- `{name}`")
    else:
        lines.append("- `none`")
    lines.extend(
        [
            "",
            "## Best Pruned Variant",
            f"- Variant: `{best['name']}`",
            f"- Feature count: `{best['feature_count']}`",
            f"- Features: `{', '.join(best['features'])}`",
            f"- Class score delta vs baseline: `{best_delta['class_score']:.4f}`",
            f"- Direction bal delta vs baseline: `{best_delta['direction_balanced_accuracy']:.4f}`",
            f"- Spike bal delta vs baseline: `{best_delta['spike_balanced_accuracy']:.4f}`",
            f"- Combined RMSE delta vs baseline: `{best_delta['combined_rmse']:.4f}`",
            f"- Class score delta vs full: `{best['delta_vs_full']['class_score']:.4f}`",
            "",
            "## Single-Drop Ranking",
        ]
    )
    for row in report["single_drop_screen"][:8]:
        d = row["delta_vs_full"]
        lines.append(
            f"- drop `{row['dropped_feature']}` -> class delta vs full `{d['class_score']:.4f}` | "
            f"dir_bal `{d['direction_balanced_accuracy']:.4f}` | spike_bal `{d['spike_balanced_accuracy']:.4f}` | "
            f"rmse `{d['combined_rmse']:.4f}`"
        )
    lines.extend(
        [
            "",
            "## Backward Trace",
        ]
    )
    if report["backward_prune"]["trace"]:
        for row in report["backward_prune"]["trace"]:
            d = row["delta_vs_previous"]
            lines.append(
                f"- drop `{row['feature']}` -> class `{d['class_score']:.4f}` | dir_bal `{d['direction_balanced_accuracy']:.4f}` | "
                f"spike_bal `{d['spike_balanced_accuracy']:.4f}` | rmse `{d['combined_rmse']:.4f}`"
            )
    else:
        lines.append("- `no accepted backward drops`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = now_ts()
    report = run_research()
    out_json = LOGS_DIR / f"nifty_weighted_stock_volume_obv_pruning_research_{run_id}.json"
    out_md = LOGS_DIR / f"nifty_weighted_stock_volume_obv_pruning_research_{run_id}.md"
    latest_json = LOGS_DIR / "nifty_weighted_stock_volume_obv_pruning_research_latest.json"
    latest_md = LOGS_DIR / "nifty_weighted_stock_volume_obv_pruning_research_latest.md"
    text_json = json.dumps(report, indent=2, default=json_safe)
    text_md = render_markdown(report)
    out_json.write_text(text_json, encoding="utf-8")
    out_md.write_text(text_md, encoding="utf-8")
    latest_json.write_text(text_json, encoding="utf-8")
    latest_md.write_text(text_md, encoding="utf-8")
    print(text_json)


if __name__ == "__main__":
    main()
