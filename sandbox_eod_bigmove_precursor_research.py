#!/usr/bin/env python3
"""
Deep precursor-signal research for big moves on full EOD data.

What this does:
- Uses full available EOD data from both segments:
  - EOD_STOCKS
  - EOD_INDEX
- Builds big-move targets from forward return distribution.
- Finds pre-move signals (feature threshold rules) and validates them on holdout windows.
- Produces robust single-signal and multi-signal ("combo") playbook.

Evaluation only. No model overwrite.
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
from sklearn.metrics import f1_score, roc_auc_score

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


@dataclass
class SignalRule:
    feature: str
    tail: str  # "high" or "low"
    threshold: float
    objective: float


def _segment_frame(seg_key: str) -> Tuple[Dict[str, Any], pl.DataFrame]:
    runtime = _load_segment_runtime(seg_key)
    de = DataEngine()
    df = _build_pair_frame_for_segment(runtime, data_engine=de)
    if df.is_empty():
        raise RuntimeError(f"{seg_key}: empty pair frame")

    ret = df["ret_fwd_pct"].to_numpy().astype(np.float64)
    abs_ret = np.abs(ret)
    q90_abs = float(np.quantile(abs_ret, 0.90))
    q95_abs = float(np.quantile(abs_ret, 0.95))
    q90_up = float(np.quantile(ret, 0.90))
    q10_dn = float(np.quantile(ret, 0.10))

    df = df.with_columns(
        [
            pl.col("ret_fwd_pct").abs().alias("_abs_ret"),
            (pl.col("ret_fwd_pct").abs() >= q90_abs).cast(pl.Int8).alias("y_bigmove_abs_q90"),
            (pl.col("ret_fwd_pct").abs() >= q95_abs).cast(pl.Int8).alias("y_bigmove_abs_q95"),
            (pl.col("ret_fwd_pct") >= q90_up).cast(pl.Int8).alias("y_bigmove_up_q90"),
            (pl.col("ret_fwd_pct") <= q10_dn).cast(pl.Int8).alias("y_bigmove_down_q10"),
            pl.lit(seg_key).alias("_segment"),
        ]
    )
    return runtime, df


def _mask_from_rule(x: np.ndarray, rule: SignalRule) -> np.ndarray:
    if rule.tail == "high":
        return x >= float(rule.threshold)
    return x <= float(rule.threshold)


def _rule_metrics(y: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = max(1, int(len(y)))
    pos = int(np.sum(y == 1))
    base_rate = float(pos / max(1, n))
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
    precision = float(tp / support)
    recall = float(tp / max(1, pos))
    pred = np.zeros_like(y, dtype=np.int8)
    pred[mask] = 1
    f1 = float(f1_score(y, pred, zero_division=0))
    lift = float((precision / base_rate) if base_rate > 1e-9 else 0.0)
    return {
        "support": int(support),
        "support_rate": float(support / n),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "lift": lift,
        "base_rate": base_rate,
    }


def _auc_abs(y: np.ndarray, x: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.5
    try:
        auc = float(roc_auc_score(y, x))
    except Exception:
        return 0.5
    return float(max(auc, 1.0 - auc))


def _screen_features(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    min_support: int = 80,
) -> List[Dict[str, Any]]:
    y = df[target_col].to_numpy().astype(np.int8)
    n = int(len(y))
    out: List[Dict[str, Any]] = []
    for f in feature_cols:
        if f not in df.columns:
            continue
        x = df[f].to_numpy().astype(np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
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
            thr = qh
            met = met_hi
        else:
            tail = "low"
            thr = ql
            met = met_lo
        score = float(max(0.0, met["lift"] - 1.0) * met["recall"])
        out.append(
            {
                "feature": str(f),
                "tail": tail,
                "threshold_screen": float(thr),
                "auc_abs": _auc_abs(y, x),
                "score": score,
                "screen_metrics": met,
                "rows": n,
            }
        )
    out.sort(
        key=lambda r: (
            float(r.get("score", 0.0)),
            float((r.get("screen_metrics") or {}).get("lift", 0.0)),
            float(r.get("auc_abs", 0.5)),
        ),
        reverse=True,
    )
    return out


def _optimize_rule_on_train(
    train_df: pl.DataFrame,
    feature: str,
    target_col: str,
    min_support: int = 50,
) -> SignalRule | None:
    if feature not in train_df.columns or target_col not in train_df.columns:
        return None
    y = train_df[target_col].to_numpy().astype(np.int8)
    x = train_df[feature].to_numpy().astype(np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if np.std(x) <= 1e-9 or len(np.unique(y)) < 2:
        return None

    best: SignalRule | None = None
    best_obj = -1e18
    # high-tail scan
    for q in np.arange(0.80, 0.991, 0.01):
        thr = float(np.quantile(x, q))
        mask = x >= thr
        met = _rule_metrics(y, mask)
        if met["support"] < min_support:
            continue
        obj = float(met["f1"] + 0.25 * max(0.0, met["lift"] - 1.0) + 0.20 * met["recall"])
        if obj > best_obj:
            best_obj = obj
            best = SignalRule(feature=feature, tail="high", threshold=thr, objective=obj)
    # low-tail scan
    for q in np.arange(0.20, 0.009, -0.01):
        thr = float(np.quantile(x, q))
        mask = x <= thr
        met = _rule_metrics(y, mask)
        if met["support"] < min_support:
            continue
        obj = float(met["f1"] + 0.25 * max(0.0, met["lift"] - 1.0) + 0.20 * met["recall"])
        if obj > best_obj:
            best_obj = obj
            best = SignalRule(feature=feature, tail="low", threshold=thr, objective=obj)
    return best


def _evaluate_rule(df: pl.DataFrame, rule: SignalRule, target_col: str) -> Dict[str, Any]:
    y = df[target_col].to_numpy().astype(np.int8)
    x = df[rule.feature].to_numpy().astype(np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mask = _mask_from_rule(x, rule)
    out = _rule_metrics(y, mask)
    out["feature"] = rule.feature
    out["tail"] = rule.tail
    out["threshold"] = float(rule.threshold)
    out["objective"] = float(rule.objective)
    return out


def _aggregate_rule_windows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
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
        and avg_recall >= 0.10
        and avg_precision >= 0.12
    )
    relaxed_pass = (
        len(rows) >= 2
        and lift_ratio >= 0.50
        and avg_lift >= 1.05
        and avg_recall >= 0.05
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


def _composite_signal_eval(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame,
    rules: Sequence[SignalRule],
    target_col: str,
) -> Dict[str, Any]:
    if not rules:
        return {}

    def _signal_count(df: pl.DataFrame) -> np.ndarray:
        n = len(df)
        cnt = np.zeros(n, dtype=np.int32)
        for r in rules:
            if r.feature not in df.columns:
                continue
            x = df[r.feature].to_numpy().astype(np.float64)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            cnt += _mask_from_rule(x, r).astype(np.int32)
        return cnt

    y_train = train_df[target_col].to_numpy().astype(np.int8)
    y_test = test_df[target_col].to_numpy().astype(np.int8)
    cnt_train = _signal_count(train_df)
    cnt_test = _signal_count(test_df)

    max_k = max(1, int(np.max(cnt_train)))
    best_k = 1
    best_obj = -1e18
    for k in range(1, max_k + 1):
        mask = cnt_train >= k
        met = _rule_metrics(y_train, mask)
        obj = float(met["f1"] + 0.30 * max(0.0, met["lift"] - 1.0) + 0.20 * met["recall"])
        if obj > best_obj:
            best_obj = obj
            best_k = int(k)

    test_mask = cnt_test >= best_k
    met_test = _rule_metrics(y_test, test_mask)
    met_test["k_threshold"] = int(best_k)
    met_test["rules_count"] = int(len(rules))
    return met_test


def _run_segment(
    seg_key: str,
    holdouts: Sequence[int],
    target_col: str,
    top_candidates: int,
) -> Dict[str, Any]:
    runtime, df = _segment_frame(seg_key)
    feature_cols = list(runtime.get("feature_cols") or [])
    screen = _screen_features(df=df, feature_cols=feature_cols, target_col=target_col, min_support=80)
    candidates = screen[: max(5, int(top_candidates))]

    feature_windows: Dict[str, List[Dict[str, Any]]] = {str(c["feature"]): [] for c in candidates}
    feature_rules: Dict[str, Dict[str, Any]] = {}
    combo_windows: List[Dict[str, Any]] = []

    for holdout in holdouts:
        split = _split_by_holdout(df, int(holdout))
        train_df = pl.concat([split["train_df"], split["val_df"]], how="vertical_relaxed")
        test_df = split["test_df"]
        if train_df.is_empty() or test_df.is_empty():
            continue

        stable_rules: List[SignalRule] = []
        for c in candidates:
            feat = str(c["feature"])
            rule = _optimize_rule_on_train(train_df, feature=feat, target_col=target_col, min_support=50)
            if rule is None:
                continue
            met = _evaluate_rule(test_df, rule=rule, target_col=target_col)
            feature_windows[feat].append(
                {
                    "holdout_days": int(holdout),
                    "holdout_dates": list(split["holdout_dates"]),
                    "rows": dict(split["rows"]),
                    "metrics": met,
                }
            )
            if _to_float(met.get("lift")) >= 1.0:
                stable_rules.append(rule)

        # Build composite from best candidate rules per this window.
        stable_rules_sorted = sorted(stable_rules, key=lambda r: float(r.objective), reverse=True)
        top_rules = stable_rules_sorted[: min(6, len(stable_rules_sorted))]
        combo_met = _composite_signal_eval(train_df, test_df, rules=top_rules, target_col=target_col)
        if combo_met:
            combo_windows.append(
                {
                    "holdout_days": int(holdout),
                    "holdout_dates": list(split["holdout_dates"]),
                    "rows": dict(split["rows"]),
                    "metrics": combo_met,
                    "rules": [
                        {"feature": r.feature, "tail": r.tail, "threshold": float(r.threshold)}
                        for r in top_rules
                    ],
                }
            )

    per_feature: List[Dict[str, Any]] = []
    for c in candidates:
        feat = str(c["feature"])
        rows = list(feature_windows.get(feat) or [])
        agg = _aggregate_rule_windows([dict(r.get("metrics") or {}) for r in rows])
        per_feature.append(
            {
                "feature": feat,
                "screen": c,
                "windows": rows,
                "aggregate": agg,
            }
        )
        if rows:
            latest = dict((rows[-1].get("metrics") or {}))
            feature_rules[feat] = {
                "tail": str(latest.get("tail", c.get("tail", "high"))),
                "threshold": float(latest.get("threshold", c.get("threshold_screen", 0.0))),
            }

    per_feature.sort(
        key=lambda x: (
            int(bool((x.get("aggregate") or {}).get("strict_gate_passed", False))),
            int(bool((x.get("aggregate") or {}).get("relaxed_gate_passed", False))),
            _to_float((x.get("aggregate") or {}).get("avg_lift"), 0.0),
            _to_float((x.get("aggregate") or {}).get("avg_recall"), 0.0),
        ),
        reverse=True,
    )
    combo_agg = _aggregate_rule_windows([dict(w.get("metrics") or {}) for w in combo_windows])

    # Base profile
    y = df[target_col].to_numpy().astype(np.int8)
    base_rate = float(np.mean(y))
    return {
        "segment": seg_key,
        "target_col": target_col,
        "rows_total": int(len(df)),
        "base_event_rate": base_rate,
        "feature_candidates_count": int(len(candidates)),
        "per_feature": per_feature,
        "composite_signal": {
            "windows": combo_windows,
            "aggregate": combo_agg,
        },
        "latest_feature_rules": feature_rules,
    }


def run_research(
    holdouts: Sequence[int],
    target_col: str,
    top_candidates: int,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "mode": "deep_eod_bigmove_precursor_research",
        "holdouts": [int(h) for h in holdouts],
        "target_col": str(target_col),
        "segments": {},
    }
    for seg in SEGMENTS:
        report["segments"][seg] = _run_segment(
            seg_key=seg,
            holdouts=holdouts,
            target_col=target_col,
            top_candidates=top_candidates,
        )
    return report


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# EOD Big-Move Precursor Research",
        "",
        f"- Generated: {report.get('generated_at')}",
        f"- Target: {report.get('target_col')}",
        f"- Holdouts: {', '.join(str(x) for x in (report.get('holdouts') or []))}",
        "",
    ]
    for seg in SEGMENTS:
        segd = (report.get("segments") or {}).get(seg) or {}
        lines.extend(
            [
                f"## {seg}",
                "",
                f"- rows_total: {segd.get('rows_total')}",
                f"- base_event_rate: {_round(segd.get('base_event_rate'))}",
                "",
                "| Feature | Tail | Screen Score | AUC(abs) | Strict | Relaxed | Avg Lift | Avg Recall | Avg Precision | Avg Support % |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in (segd.get("per_feature") or [])[:12]:
            screen = dict(row.get("screen") or {})
            agg = dict(row.get("aggregate") or {})
            lines.append(
                "| {feature} | {tail} | {score} | {auc} | {strict} | {relaxed} | {lift} | {recall} | {precision} | {supp} |".format(
                    feature=row.get("feature"),
                    tail=screen.get("tail"),
                    score=_round(screen.get("score")),
                    auc=_round(screen.get("auc_abs")),
                    strict=bool(agg.get("strict_gate_passed", False)),
                    relaxed=bool(agg.get("relaxed_gate_passed", False)),
                    lift=_round(agg.get("avg_lift")),
                    recall=_round(agg.get("avg_recall")),
                    precision=_round(agg.get("avg_precision")),
                    supp=_round(_to_float(agg.get("avg_support_rate")) * 100.0),
                )
            )
        combo = dict((segd.get("composite_signal") or {}).get("aggregate") or {})
        lines.extend(
            [
                "",
                f"- Composite signal strict gate: {combo.get('strict_gate_passed')}",
                f"- Composite avg lift: {_round(combo.get('avg_lift'))}",
                f"- Composite avg recall: {_round(combo.get('avg_recall'))}",
                f"- Composite avg precision: {_round(combo.get('avg_precision'))}",
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def write_report(report: Dict[str, Any]) -> Tuple[Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now_ts()
    out_json = LOGS_DIR / f"sandbox_eod_bigmove_precursor_research_{stamp}.json"
    out_md = LOGS_DIR / f"sandbox_eod_bigmove_precursor_research_{stamp}.md"
    latest_json = LOGS_DIR / "sandbox_eod_bigmove_precursor_research_latest.json"
    latest_md = LOGS_DIR / "sandbox_eod_bigmove_precursor_research_latest.md"

    txt_json = json.dumps(report, indent=2, default=json_safe)
    out_json.write_text(txt_json, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")

    md = _build_markdown(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    return out_json, out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days-list", type=str, default="5,10,15,20,30,40,60")
    ap.add_argument("--target-col", type=str, default="y_bigmove_abs_q90")
    ap.add_argument("--top-candidates", type=int, default=24)
    args = ap.parse_args()

    holdouts = _parse_holdouts(args.holdout_days_list)
    report = run_research(
        holdouts=holdouts,
        target_col=str(args.target_col),
        top_candidates=int(args.top_candidates),
    )
    out_json, out_md = write_report(report)
    print(out_json)
    print(out_md)


if __name__ == "__main__":
    main()
