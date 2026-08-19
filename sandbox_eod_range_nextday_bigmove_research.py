#!/usr/bin/env python3
"""
Deep research: does range-compression on EOD day predict next-day big move?

What this does:
- Builds segment panels from full EOD data (EOD_STOCKS + EOD_INDEX).
- Uses one representative ATM-ish row per symbol/day for features.
- Target = next-day underlying absolute move in top quantile (default q90).
- Tests range-compression hypothesis on holdout windows (q10/q20/q30 range buckets).
- Inside range days, finds stable next-day big-move "symptoms" via threshold rules.

Evaluation-only. No model overwrite.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import polars as pl

from data_engine import DataEngine
from sandbox_eod_symbolwise_head_tuner import (
    SEG_INDEX,
    SEG_STOCKS,
    _build_pair_frame_for_segment,
    _load_segment_runtime,
    _parse_holdouts,
    _split_by_holdout,
)


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEGMENTS = (SEG_STOCKS, SEG_INDEX)

# Compression proxies: lower => tighter/range-like day.
COMPRESSION_FEATURES = (
    "ce_high_low_range",
    "pe_high_low_range",
    "ce_intraday_volatility",
    "pe_intraday_volatility",
    "ce_rolling_std_5",
    "pe_rolling_std_5",
    "ce_atr_normalized",
    "pe_atr_normalized",
    "ce_underlying_volatility_5",
    "pe_underlying_volatility_5",
)

# Candidate symptoms within range-day context.
SYMPTOM_FEATURES = (
    "ce_time_to_expiry_norm",
    "pe_time_to_expiry_norm",
    "ce_implied_leverage",
    "pe_implied_leverage",
    "ce_volume_ma_ratio_3",
    "pe_volume_ma_ratio_3",
    "ce_oi_ma_ratio_3",
    "pe_oi_ma_ratio_3",
    "ce_oi_change_momentum",
    "pe_oi_change_momentum",
    "ce_obv_slope_3",
    "pe_obv_slope_3",
    "ce_force_index",
    "pe_force_index",
    "ce_ease_of_movement",
    "pe_ease_of_movement",
    "ce_close_vs_range",
    "pe_close_vs_range",
    "ce_moneyness",
    "pe_moneyness",
    "ce_ce_otm_divergence",
    "pe_pe_otm_divergence",
    "ce_volume_oi_correlation_5",
    "pe_volume_oi_correlation_5",
    "ce_trend_strength_20",
    "pe_trend_strength_20",
    "ce_trend_strength_30",
    "pe_trend_strength_30",
    "ce_momentum_3",
    "pe_momentum_3",
)


@dataclass
class SignalRule:
    feature: str
    tail: str
    threshold: float
    objective: float


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if not np.isfinite(fv):
        return None
    return round(fv, d)


def _mask_from_rule(x: np.ndarray, rule: SignalRule) -> np.ndarray:
    if rule.tail == "high":
        return x >= float(rule.threshold)
    return x <= float(rule.threshold)


def _rule_metrics(y: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = max(1, int(len(y)))
    pos = int(np.sum(y == 1))
    base_rate = float(pos / n)
    support = int(np.sum(mask))
    if support <= 0:
        return {
            "support": 0,
            "support_rate": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "lift": 0.0,
            "base_rate": base_rate,
        }
    tp = int(np.sum((y == 1) & mask))
    precision = float(tp / max(1, support))
    recall = float(tp / max(1, pos))
    if precision + recall > 1e-12:
        f1 = float((2.0 * precision * recall) / (precision + recall))
    else:
        f1 = 0.0
    lift = float((precision / base_rate) if base_rate > 1e-12 else 0.0)
    return {
        "support": int(support),
        "support_rate": float(support / n),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "lift": lift,
        "base_rate": base_rate,
    }


def _pct_from_train(train_x: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    t = np.nan_to_num(train_x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.nan_to_num(test_x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    s = np.sort(t)
    n = int(len(s))
    if n <= 0:
        return np.zeros_like(x, dtype=np.float64)
    idx = np.searchsorted(s, x, side="right")
    return np.clip(idx.astype(np.float64) / float(n), 0.0, 1.0)


def _build_compression_scores(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    compression_cols: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    used: List[str] = [c for c in compression_cols if c in train_df.columns and c in test_df.columns]
    if not used:
        return np.zeros(len(train_df), dtype=np.float64), np.zeros(len(test_df), dtype=np.float64), used

    tr_parts: List[np.ndarray] = []
    te_parts: List[np.ndarray] = []
    for c in used:
        x_tr = train_df[c].to_numpy().astype(np.float64)
        x_te = test_df[c].to_numpy().astype(np.float64)
        tr_parts.append(_pct_from_train(x_tr, x_tr))
        te_parts.append(_pct_from_train(x_tr, x_te))

    tr_score = np.mean(np.vstack(tr_parts), axis=0)
    te_score = np.mean(np.vstack(te_parts), axis=0)
    return tr_score, te_score, used


def _screen_features(
    x_df: pl.DataFrame,
    y: np.ndarray,
    feature_cols: Sequence[str],
    min_support: int = 20,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for f in feature_cols:
        if f not in x_df.columns:
            continue
        x = np.nan_to_num(x_df[f].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(x) <= 1e-9:
            continue

        qh = float(np.quantile(x, 0.90))
        ql = float(np.quantile(x, 0.10))
        m_hi = x >= qh
        m_lo = x <= ql
        if int(np.sum(m_hi)) < min_support and int(np.sum(m_lo)) < min_support:
            continue

        met_hi = _rule_metrics(y, m_hi)
        met_lo = _rule_metrics(y, m_lo)
        if met_hi["lift"] >= met_lo["lift"]:
            tail = "high"
            met = met_hi
            thr = qh
        else:
            tail = "low"
            met = met_lo
            thr = ql

        score = float(max(0.0, met["lift"] - 1.0) * met["recall"])
        out.append(
            {
                "feature": str(f),
                "tail": tail,
                "threshold_screen": float(thr),
                "score": score,
                "screen_metrics": met,
            }
        )

    out.sort(
        key=lambda r: (
            float(r.get("score", 0.0)),
            float((r.get("screen_metrics") or {}).get("lift", 0.0)),
        ),
        reverse=True,
    )
    return out


def _optimize_rule_on_train(
    x_train: np.ndarray,
    y_train: np.ndarray,
    min_support: int = 20,
) -> SignalRule | None:
    if len(x_train) <= max(30, min_support) or len(np.unique(y_train)) < 2:
        return None
    x = np.nan_to_num(x_train.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = y_train.astype(np.int8)
    if np.std(x) <= 1e-9:
        return None

    best: SignalRule | None = None
    best_obj = -1e18

    for q in np.arange(0.80, 0.991, 0.01):
        thr = float(np.quantile(x, q))
        mask = x >= thr
        met = _rule_metrics(y, mask)
        if met["support"] < min_support:
            continue
        obj = float(met["f1"] + 0.25 * max(0.0, met["lift"] - 1.0) + 0.20 * met["recall"])
        if obj > best_obj:
            best_obj = obj
            best = SignalRule(feature="", tail="high", threshold=thr, objective=obj)

    for q in np.arange(0.20, 0.009, -0.01):
        thr = float(np.quantile(x, q))
        mask = x <= thr
        met = _rule_metrics(y, mask)
        if met["support"] < min_support:
            continue
        obj = float(met["f1"] + 0.25 * max(0.0, met["lift"] - 1.0) + 0.20 * met["recall"])
        if obj > best_obj:
            best_obj = obj
            best = SignalRule(feature="", tail="low", threshold=thr, objective=obj)

    return best


def _aggregate_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "windows_count": 0,
            "avg_lift": 0.0,
            "avg_precision": 0.0,
            "avg_recall": 0.0,
            "avg_f1": 0.0,
            "avg_support_rate": 0.0,
            "lift_gt1_ratio": 0.0,
            "strict_gate_passed": False,
            "relaxed_gate_passed": False,
        }
    n = max(1, len(rows))
    avg_lift = float(np.mean([_to_float(r.get("lift")) for r in rows]))
    avg_precision = float(np.mean([_to_float(r.get("precision")) for r in rows]))
    avg_recall = float(np.mean([_to_float(r.get("recall")) for r in rows]))
    avg_f1 = float(np.mean([_to_float(r.get("f1")) for r in rows]))
    avg_support_rate = float(np.mean([_to_float(r.get("support_rate")) for r in rows]))
    lift_gt1 = int(sum(1 for r in rows if _to_float(r.get("lift")) >= 1.0))
    lift_ratio = float(lift_gt1 / n)

    strict_pass = (
        len(rows) >= 3
        and lift_ratio >= 0.67
        and avg_lift >= 1.20
        and avg_recall >= 0.05
        and avg_precision >= 0.12
    )
    relaxed_pass = (
        len(rows) >= 2
        and lift_ratio >= 0.50
        and avg_lift >= 1.05
        and avg_recall >= 0.03
    )

    return {
        "windows_count": int(len(rows)),
        "avg_lift": avg_lift,
        "avg_precision": avg_precision,
        "avg_recall": avg_recall,
        "avg_f1": avg_f1,
        "avg_support_rate": avg_support_rate,
        "lift_gt1_ratio": lift_ratio,
        "strict_gate_passed": bool(strict_pass),
        "relaxed_gate_passed": bool(relaxed_pass),
    }


def _segment_panel(seg_key: str, target_quantile: float) -> Tuple[Dict[str, Any], pl.DataFrame]:
    runtime = _load_segment_runtime(seg_key)
    de = DataEngine()
    df = _build_pair_frame_for_segment(runtime, data_engine=de)
    if df.is_empty():
        raise RuntimeError(f"{seg_key}: empty pair frame")

    df = df.with_columns(pl.col("date").cast(pl.Date, strict=False).alias("_session_date")).sort(["_session_date", "symbol"])

    selector_cols = [c for c in ("ce_moneyness", "pe_moneyness", "ce_time_to_expiry_norm", "pe_time_to_expiry_norm") if c in df.columns]
    if not selector_cols:
        raise RuntimeError(f"{seg_key}: selector columns missing")

    exprs: List[pl.Expr] = []
    for c in selector_cols:
        exprs.append(pl.col(c).abs())
    selector = pl.sum_horizontal(exprs).alias("_selector_score")

    df_rep = (
        df.with_columns(selector)
        .sort(["_session_date", "symbol", "_selector_score"])
        .group_by(["_session_date", "symbol"]) 
        .first()
    )

    df_under = (
        df.select(["_session_date", "symbol", "underlying_price"])
        .group_by(["_session_date", "symbol"])
        .agg(pl.col("underlying_price").median().alias("underlying_close"))
        .sort(["symbol", "_session_date"])
        .with_columns(
            (((pl.col("underlying_close").shift(-1).over("symbol") / pl.col("underlying_close").clip(1e-9, None)) - 1.0) * 100.0)
            .alias("underlying_ret_next1_pct")
        )
    )

    panel = (
        df_rep.join(
            df_under.select(["_session_date", "symbol", "underlying_ret_next1_pct"]),
            on=["_session_date", "symbol"],
            how="left",
        )
        .filter(pl.col("underlying_ret_next1_pct").is_not_null())
        .sort(["_session_date", "symbol"])
    )
    if panel.is_empty():
        raise RuntimeError(f"{seg_key}: empty panel after target join")

    abs_ret = np.abs(panel["underlying_ret_next1_pct"].to_numpy().astype(np.float64))
    q = float(np.quantile(abs_ret, float(target_quantile)))

    panel = panel.with_columns(
        [
            (pl.col("underlying_ret_next1_pct").abs() >= q).cast(pl.Int8).alias("y_bigmove_next1"),
            pl.lit(seg_key).alias("_segment"),
        ]
    )

    runtime_info = {
        "segment": seg_key,
        "rows_total": int(len(panel)),
        "symbols": int(panel.select(pl.col("symbol").n_unique()).item()),
        "date_start": str(panel["_session_date"].min()),
        "date_end": str(panel["_session_date"].max()),
        "target_quantile": float(target_quantile),
        "target_threshold_abs_ret_pct": float(q),
        "base_event_rate": float(np.mean(panel["y_bigmove_next1"].to_numpy().astype(np.int8))),
        "compression_features_available": [c for c in COMPRESSION_FEATURES if c in panel.columns],
        "symptom_features_available": [c for c in SYMPTOM_FEATURES if c in panel.columns],
    }
    return runtime_info, panel


def _segment_research(
    panel: pl.DataFrame,
    holdouts: Sequence[int],
    top_candidates: int,
) -> Dict[str, Any]:
    y_all = panel["y_bigmove_next1"].to_numpy().astype(np.int8)

    range_windows: Dict[str, List[Dict[str, Any]]] = {
        "q10": [],
        "q20": [],
        "q30": [],
    }
    symptom_windows: Dict[str, List[Dict[str, Any]]] = {}
    symptom_rules_latest: Dict[str, Dict[str, Any]] = {}

    for h in holdouts:
        split = _split_by_holdout(panel, int(h))
        tr = pl.concat([split["train_df"], split["val_df"]], how="vertical_relaxed")
        te = split["test_df"]
        if tr.is_empty() or te.is_empty():
            continue

        y_tr = tr["y_bigmove_next1"].to_numpy().astype(np.int8)
        y_te = te["y_bigmove_next1"].to_numpy().astype(np.int8)

        score_tr, score_te, comp_used = _build_compression_scores(tr, te, COMPRESSION_FEATURES)
        if not comp_used:
            continue

        q_map = {"q10": 0.10, "q20": 0.20, "q30": 0.30}
        range_masks_test: Dict[str, np.ndarray] = {}
        range_masks_train: Dict[str, np.ndarray] = {}

        for qname, qv in q_map.items():
            thr = float(np.quantile(score_tr, qv))
            m_tr = score_tr <= thr
            m_te = score_te <= thr
            range_masks_train[qname] = m_tr
            range_masks_test[qname] = m_te
            met = _rule_metrics(y_te, m_te)
            met.update(
                {
                    "holdout_days": int(h),
                    "holdout_dates": list(split["holdout_dates"]),
                    "rows_test": int(len(te)),
                    "compression_threshold": float(thr),
                    "compression_features_used": list(comp_used),
                }
            )
            range_windows[qname].append(met)

        # Symptom mining inside q20 range context.
        qname = "q20"
        m_tr = range_masks_train[qname]
        m_te = range_masks_test[qname]
        if int(np.sum(m_tr)) < 120:
            continue

        tr_range = tr.filter(pl.Series("_m", m_tr))
        y_tr_range = tr_range["y_bigmove_next1"].to_numpy().astype(np.int8)

        feature_pool = [c for c in SYMPTOM_FEATURES if c in tr_range.columns and c in te.columns]
        screen = _screen_features(tr_range, y_tr_range, feature_pool, min_support=max(18, int(len(tr_range) * 0.03)))
        candidates = screen[: max(6, int(top_candidates))]

        for cand in candidates:
            f = str(cand["feature"])
            x_tr_full = np.nan_to_num(tr[f].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            x_te_full = np.nan_to_num(te[f].to_numpy().astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

            x_tr_sub = x_tr_full[m_tr]
            y_tr_sub = y_tr[m_tr]
            rule = _optimize_rule_on_train(x_tr_sub, y_tr_sub, min_support=max(12, int(np.sum(m_tr) * 0.04)))
            if rule is None:
                continue
            rule.feature = f

            cond_te = _mask_from_rule(x_te_full, rule)
            m_combo_te = m_te & cond_te
            met = _rule_metrics(y_te, m_combo_te)
            met.update(
                {
                    "holdout_days": int(h),
                    "holdout_dates": list(split["holdout_dates"]),
                    "range_bucket": qname,
                    "feature": f,
                    "tail": rule.tail,
                    "threshold": float(rule.threshold),
                    "objective": float(rule.objective),
                }
            )
            symptom_windows.setdefault(f, []).append(met)
            symptom_rules_latest[f] = {"tail": rule.tail, "threshold": float(rule.threshold)}

    range_summary: Dict[str, Any] = {}
    for qname, rows in range_windows.items():
        agg = _aggregate_rows(rows)
        range_summary[qname] = {
            "windows": rows,
            "aggregate": agg,
        }

    # Best range bucket by objective = avg_lift * avg_recall.
    best_bucket = "q20"
    best_obj = -1.0
    for qname in ("q10", "q20", "q30"):
        agg = (range_summary.get(qname) or {}).get("aggregate") or {}
        obj = float(_to_float(agg.get("avg_lift")) * _to_float(agg.get("avg_recall")))
        if obj > best_obj:
            best_obj = obj
            best_bucket = qname

    symptom_payload: List[Dict[str, Any]] = []
    for f, rows in symptom_windows.items():
        agg = _aggregate_rows(rows)
        srow = {
            "feature": f,
            "aggregate": agg,
            "windows": rows,
            "latest_rule": symptom_rules_latest.get(f),
            "screen_tail": None,
        }
        symptom_payload.append(srow)

    symptom_payload.sort(
        key=lambda r: (
            float(((r.get("aggregate") or {}).get("strict_gate_passed") or False)),
            float(((r.get("aggregate") or {}).get("avg_lift") or 0.0) * ((r.get("aggregate") or {}).get("avg_recall") or 0.0)),
            float((r.get("aggregate") or {}).get("avg_lift") or 0.0),
        ),
        reverse=True,
    )

    strict_top = [r for r in symptom_payload if (r.get("aggregate") or {}).get("strict_gate_passed")][:12]
    relaxed_top = [
        r
        for r in symptom_payload
        if ((r.get("aggregate") or {}).get("relaxed_gate_passed") and not (r.get("aggregate") or {}).get("strict_gate_passed"))
    ][:12]

    best_range_agg = ((range_summary.get(best_bucket) or {}).get("aggregate") or {})
    majority_pre_range = bool(_to_float(best_range_agg.get("avg_recall")) >= 0.50)

    return {
        "rows_total": int(len(panel)),
        "base_event_rate": float(np.mean(y_all)),
        "range_hypothesis": {
            "best_bucket": best_bucket,
            "best_objective_lift_x_recall": float(best_obj),
            "majority_events_have_pre_range": majority_pre_range,
            "buckets": range_summary,
        },
        "symptom_rules": {
            "range_bucket_for_mining": "q20",
            "per_feature": symptom_payload,
            "strict_top": strict_top,
            "relaxed_top": relaxed_top,
            "latest_rules": symptom_rules_latest,
        },
    }


def run_research(
    holdouts: Sequence[int],
    target_quantile: float,
    top_candidates: int,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "eod_range_nextday_bigmove_research",
        "target": {
            "name": "y_bigmove_next1_underlying_abs",
            "quantile": float(target_quantile),
        },
        "holdouts": [int(x) for x in holdouts],
        "segments": {},
    }

    for seg in SEGMENTS:
        runtime_info, panel = _segment_panel(seg, target_quantile=target_quantile)
        seg_payload = _segment_research(panel=panel, holdouts=holdouts, top_candidates=top_candidates)
        seg_payload["runtime"] = runtime_info
        report["segments"][seg] = seg_payload

    return report


def _build_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.extend(
        [
            "# EOD Range -> Next-Day Big-Move Research",
            "",
            f"- Generated: {report.get('generated_at')}",
            f"- Target: {((report.get('target') or {}).get('name'))} @ quantile {((report.get('target') or {}).get('quantile'))}",
            f"- Holdouts: {', '.join(str(x) for x in (report.get('holdouts') or []))}",
            "",
        ]
    )

    for seg in SEGMENTS:
        s = (report.get("segments") or {}).get(seg) or {}
        rt = s.get("runtime") or {}
        rh = s.get("range_hypothesis") or {}
        lines.extend(
            [
                f"## {seg}",
                "",
                f"- rows_total: {s.get('rows_total')}",
                f"- symbols: {rt.get('symbols')}",
                f"- date_range: {rt.get('date_start')} -> {rt.get('date_end')}",
                f"- base_event_rate: {_round(s.get('base_event_rate'))}",
                f"- target_abs_move_threshold_pct: {_round(rt.get('target_threshold_abs_ret_pct'))}",
                "",
                "### Range-Hypothesis (day-t compression -> day-(t+1) big move)",
                "",
                "| Bucket | Strict | Relaxed | Avg Lift | Avg Recall | Avg Precision | Avg Support % |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )

        for qname in ("q10", "q20", "q30"):
            agg = ((rh.get("buckets") or {}).get(qname) or {}).get("aggregate") or {}
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} |".format(
                    qname,
                    bool(agg.get("strict_gate_passed")),
                    bool(agg.get("relaxed_gate_passed")),
                    _round(agg.get("avg_lift")),
                    _round(agg.get("avg_recall")),
                    _round(agg.get("avg_precision")),
                    _round(100.0 * _to_float(agg.get("avg_support_rate"))),
                )
            )

        lines.extend(
            [
                "",
                f"- Best bucket: `{rh.get('best_bucket')}`",
                f"- Majority of events had pre-range day: `{bool(rh.get('majority_events_have_pre_range'))}`",
                "",
                "### Symptoms Within Range-Day Context (q20)",
                "",
                "| Feature | Tail | Threshold | Strict | Relaxed | Avg Lift | Avg Recall | Avg Precision | Avg Support % |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )

        shown = 0
        top_rows = list((s.get("symptom_rules") or {}).get("strict_top") or [])
        if len(top_rows) < 12:
            top_rows.extend(list((s.get("symptom_rules") or {}).get("relaxed_top") or []))

        for r in top_rows[:12]:
            agg = r.get("aggregate") or {}
            lr = r.get("latest_rule") or {}
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    r.get("feature"),
                    lr.get("tail"),
                    _round(lr.get("threshold")),
                    bool(agg.get("strict_gate_passed")),
                    bool(agg.get("relaxed_gate_passed")),
                    _round(agg.get("avg_lift")),
                    _round(agg.get("avg_recall")),
                    _round(agg.get("avg_precision")),
                    _round(100.0 * _to_float(agg.get("avg_support_rate"))),
                )
            )
            shown += 1

        if shown == 0:
            lines.append("| _none_ | - | - | False | False | 0 | 0 | 0 | 0 |")

        lines.append("")

    return "\n".join(lines).strip() + "\n"


def write_outputs(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = now_ts()
    p_json = LOGS_DIR / f"sandbox_eod_range_nextday_bigmove_research_{ts}.json"
    p_md = LOGS_DIR / f"sandbox_eod_range_nextday_bigmove_research_{ts}.md"

    p_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    p_md.write_text(_build_md(report), encoding="utf-8")

    (LOGS_DIR / "sandbox_eod_range_nextday_bigmove_research_latest.json").write_text(
        json.dumps(report, indent=2, default=json_safe), encoding="utf-8"
    )
    (LOGS_DIR / "sandbox_eod_range_nextday_bigmove_research_latest.md").write_text(
        _build_md(report), encoding="utf-8"
    )

    return p_json, p_md


def main() -> None:
    ap = argparse.ArgumentParser(description="EOD range day to next-day big-move deep research")
    ap.add_argument("--holdout-days-list", type=str, default="5,10,15,20,30,40,60,80")
    ap.add_argument("--target-quantile", type=float, default=0.90)
    ap.add_argument("--top-candidates", type=int, default=18)
    args = ap.parse_args()

    holdouts = _parse_holdouts(str(args.holdout_days_list))
    report = run_research(
        holdouts=holdouts,
        target_quantile=float(args.target_quantile),
        top_candidates=int(args.top_candidates),
    )
    out_json, out_md = write_outputs(report)
    print(str(out_json))
    print(str(out_md))


if __name__ == "__main__":
    main()
