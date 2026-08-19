#!/usr/bin/env python3
"""
Research-only actual-live calibration study for the deployed live index model.

Purpose:
- isolate actual live selected index rows from modern archived dumps
- test whether post-hoc confidence calibration improves confidence honesty
- verify whether calibration changes buyer-grade live gating outcomes

No runtime or manifest changes are made here.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

import analyze_live_index_modern_dump_replay as live_replay
import analyze_shadow_ultra_past_compare as past_compare
from analyze_session_normal_shadow_performance import _load_contract_maps_with_fallback
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
EPS = 1e-6


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _clip_prob(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.clip(arr, EPS, 1.0 - EPS)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    q = _clip_prob(p)
    return np.log(q / (1.0 - q))


def _ece(y_true: np.ndarray, probs: np.ndarray, *, bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = _clip_prob(probs)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    total = 0.0
    for idx in range(int(bins)):
        lo = edges[idx]
        hi = edges[idx + 1]
        mask = (p >= lo) & (p < hi if idx < bins - 1 else p <= hi)
        if not np.any(mask):
            continue
        total += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(total)


def _calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = _clip_prob(probs)
    return jsonify(
        {
            "samples": int(len(y)),
            "base_rate": roundish(float(np.mean(y))) if len(y) else None,
            "mean_pred": roundish(float(np.mean(p))) if len(p) else None,
            "brier": roundish(float(brier_score_loss(y, p))) if len(y) else None,
            "log_loss": roundish(float(log_loss(y, p, labels=[0, 1]))) if len(y) else None,
            "ece_10": roundish(_ece(y, p, bins=10)) if len(y) else None,
        }
    )


def _adaptive_min_selected(total: int) -> int:
    return max(15, min(50, int(round(float(total) * 0.10))))


def _threshold_grid(scores: np.ndarray) -> List[float]:
    vals = _clip_prob(scores)
    out = {round(float(x), 4) for x in np.arange(0.01, 0.51, 0.005)}
    if len(vals):
        qs = np.quantile(vals, np.linspace(0.50, 0.995, 100))
        out.update(round(float(x), 4) for x in qs)
    return sorted(x for x in out if 0.0 < x < 1.0)


def _pick_best_threshold(frame: pd.DataFrame, score_col: str, *, min_selected: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for thr in _threshold_grid(frame[score_col].to_numpy(dtype=np.float64)):
        sub = frame.loc[frame[score_col] >= float(thr)].copy()
        summary = live_replay._summarize_selected(sub.to_dict(orient="records"))
        rows.append(
            {
                "threshold": roundish(thr),
                "trades": int(summary.get("trades", 0) or 0),
                "success_rate_1p5x": summary.get("success_rate_1p5x"),
                "success_rate_2p0x": summary.get("success_rate_2p0x"),
                "median_minutes_to_1p5x": summary.get("median_minutes_to_1p5x"),
                "mae_before_1p5x_median_pct": summary.get("mae_before_1p5x_median_pct"),
            }
        )
    best: Dict[str, Any] = {}
    for row in rows:
        if int(row["trades"]) < int(min_selected):
            continue
        candidate_key = (
            float(row.get("success_rate_1p5x") or -1.0),
            float(row.get("success_rate_2p0x") or -1.0),
            -float(row.get("median_minutes_to_1p5x") or 10**9),
            float(row.get("mae_before_1p5x_median_pct") or -10**9),
            int(row.get("trades") or 0),
        )
        best_key = (
            float(best.get("success_rate_1p5x") or -1.0),
            float(best.get("success_rate_2p0x") or -1.0),
            -float(best.get("median_minutes_to_1p5x") or 10**9),
            float(best.get("mae_before_1p5x_median_pct") or -10**9),
            int(best.get("trades") or 0),
        )
        if not best or candidate_key > best_key:
            best = dict(row)
    return jsonify({"best": best, "sweep": rows})


def _jaccard(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    sa = set(str(x) for x in a)
    sb = set(str(x) for x in b)
    if not sa and not sb:
        return None
    return float(len(sa & sb) / max(1, len(sa | sb)))


def _fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = _clip_prob(probs)
    logits = _logit(p)
    best_loss = float("inf")
    best_t = 1.0
    for temp in np.geomspace(0.25, 8.0, 400):
        pred = _sigmoid(logits / float(temp))
        loss = float(log_loss(y, pred, labels=[0, 1]))
        if loss < best_loss:
            best_loss = loss
            best_t = float(temp)
    return {"temperature": roundish(best_t), "train_log_loss": roundish(best_loss)}


def _predict_temperature(model: Dict[str, Any], probs: np.ndarray) -> np.ndarray:
    logits = _logit(probs)
    temp = float(model.get("temperature") or 1.0)
    return _clip_prob(_sigmoid(logits / temp))


def _fit_beta(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = _clip_prob(probs)
    x = np.column_stack([np.log(p), -np.log(1.0 - p)])
    clf = LogisticRegression(
        solver="lbfgs",
        C=1e6,
        max_iter=4000,
    )
    clf.fit(x, y)
    train_pred = clf.predict_proba(x)[:, 1]
    return {
        "coef_log_p": roundish(float(clf.coef_[0][0])),
        "coef_log_inv_p": roundish(float(clf.coef_[0][1])),
        "intercept": roundish(float(clf.intercept_[0])),
        "train_log_loss": roundish(float(log_loss(y, train_pred, labels=[0, 1]))),
    }


def _predict_beta(model: Dict[str, Any], probs: np.ndarray) -> np.ndarray:
    p = _clip_prob(probs)
    z = (
        float(model["coef_log_p"]) * np.log(p)
        + float(model["coef_log_inv_p"]) * (-np.log(1.0 - p))
        + float(model["intercept"])
    )
    return _clip_prob(_sigmoid(z))


def _load_actual_live_frame() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    grouped = {
        date: files
        for date, files in past_compare._iter_dump_files().items()
        if date >= live_replay.MODERN_START_DATE
    }
    rows: List[Dict[str, Any]] = []
    coverage: Dict[str, Any] = {}
    for session_date, files in sorted(grouped.items()):
        try:
            contract_map, _by_sem, db_source = _load_contract_maps_with_fallback(
                live_replay.DB_PATH,
                session_date,
                live_replay.SHADOW_DB_PATH,
            )
        except Exception as exc:
            coverage[session_date] = {"status": "db_error", "error": f"{type(exc).__name__}: {exc}"}
            continue
        if not contract_map:
            coverage[session_date] = {"status": "empty_contract_map", "db_source": db_source}
            continue
        actual_events, actual_meta, _router_events, _router_meta = live_replay._scan_index_dump_rows(files, session_date)
        actual_records = live_replay._records_with_actual_meta(
            live_replay._evaluate_model_events_rich(contract_map, actual_events.values()),
            actual_meta,
            session_date=session_date,
        )
        coverage[session_date] = {
            "status": "covered",
            "db_source": db_source,
            "dump_files": int(len(files)),
            "actual_records": int(len(actual_records)),
        }
        rows.extend(actual_records)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, coverage
    frame = frame.copy().reset_index(drop=True)
    frame["row_id"] = [
        f"{row.session_date}|{row.symbol}|{row.option_type}|{row.expiry_date}|{float(row.strike):.2f}|{row.entry_dt}"
        for row in frame.itertuples(index=False)
    ]
    frame["confidence_pct"] = pd.to_numeric(frame["confidence_pct"], errors="coerce")
    frame["raw_prob_1p5x"] = frame["confidence_pct"] / 100.0
    frame["hit_1p5x"] = frame["hit_1p5x"].astype(bool)
    frame["hit_2p0x"] = frame["hit_2p0x"].astype(bool)
    return frame, coverage


def _split_specs(all_dates: List[str]) -> List[Dict[str, Any]]:
    late_dates = [date for date in all_dates if date >= live_replay.LATE_START_DATE]
    latest3 = all_dates[-3:] if len(all_dates) >= 3 else []
    specs: List[Dict[str, Any]] = []
    if late_dates:
        specs.append(
            {
                "name": "forward_to_late_window",
                "fit_dates": [date for date in all_dates if date < live_replay.LATE_START_DATE],
                "test_dates": late_dates,
            }
        )
    if latest3:
        specs.append(
            {
                "name": "forward_to_latest3",
                "fit_dates": all_dates[:-3],
                "test_dates": latest3,
            }
        )
    return specs


def _method_rows(split_name: str, fit_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fit_y = fit_df["hit_1p5x"].astype(int).to_numpy(dtype=np.int32)
    test_y = test_df["hit_1p5x"].astype(int).to_numpy(dtype=np.int32)
    fit_raw = _clip_prob(fit_df["raw_prob_1p5x"].to_numpy(dtype=np.float64))
    test_raw = _clip_prob(test_df["raw_prob_1p5x"].to_numpy(dtype=np.float64))

    methods: List[Tuple[str, Dict[str, Any], np.ndarray, np.ndarray]] = []
    methods.append(("raw_identity", {"type": "identity"}, fit_raw, test_raw))

    temp_model = _fit_temperature(fit_y, fit_raw)
    methods.append(
        (
            "temperature_1p5x",
            {"type": "temperature", **temp_model},
            _predict_temperature(temp_model, fit_raw),
            _predict_temperature(temp_model, test_raw),
        )
    )

    beta_model = _fit_beta(fit_y, fit_raw)
    methods.append(
        (
            "beta_1p5x",
            {"type": "beta", **beta_model},
            _predict_beta(beta_model, fit_raw),
            _predict_beta(beta_model, test_raw),
        )
    )

    min_selected = _adaptive_min_selected(len(fit_df))
    out_rows: List[Dict[str, Any]] = []
    raw_selected_ids: List[str] = []
    raw_summary: Dict[str, Any] = {}

    for name, params, fit_pred, test_pred in methods:
        fit_scored = fit_df.copy()
        test_scored = test_df.copy()
        fit_scored["calibrated_prob_1p5x"] = fit_pred
        test_scored["calibrated_prob_1p5x"] = test_pred

        threshold_payload = _pick_best_threshold(fit_scored, "calibrated_prob_1p5x", min_selected=min_selected)
        best_thr = (threshold_payload.get("best") or {}).get("threshold")
        selected_test = (
            test_scored.loc[test_scored["calibrated_prob_1p5x"] >= float(best_thr)].copy()
            if best_thr is not None
            else test_scored.iloc[0:0].copy()
        )
        summary = live_replay._summarize_selected(selected_test.to_dict(orient="records"))
        selected_ids = selected_test["row_id"].tolist()
        if name == "raw_identity":
            raw_selected_ids = list(selected_ids)
            raw_summary = summary

        out_rows.append(
            jsonify(
                {
                    "method": name,
                    "split": split_name,
                    "params": params,
                    "fit_calibration": _calibration_metrics(fit_y, fit_pred),
                    "test_calibration": _calibration_metrics(test_y, test_pred),
                    "fit_threshold_pick": threshold_payload.get("best"),
                    "holdout_selected": summary,
                    "holdout_selected_overlap_vs_raw_jaccard": roundish(_jaccard(raw_selected_ids, selected_ids))
                    if raw_selected_ids
                    else None,
                }
            )
        )

    ranking = sorted(
        out_rows,
        key=lambda row: (
            float(((row.get("test_calibration") or {}).get("ece_10")) or 10**9),
            float(((row.get("test_calibration") or {}).get("log_loss")) or 10**9),
            -float((((row.get("holdout_selected") or {}).get("success_rate_1p5x")) or -1.0)),
            -int((((row.get("holdout_selected") or {}).get("trades")) or 0)),
        ),
    )
    return ranking, raw_summary


def build_report() -> Dict[str, Any]:
    frame, coverage = _load_actual_live_frame()
    if frame.empty:
        return jsonify(
            {
                "generated_at": _now_iso(),
                "task": "Actual-live index calibration study for deployed confidence.",
                "error": "no_actual_live_index_rows",
                "coverage": coverage,
            }
        )

    all_dates = sorted(frame["session_date"].astype(str).unique().tolist())
    split_reports: Dict[str, Any] = {}
    for spec in _split_specs(all_dates):
        fit_dates = [date for date in spec["fit_dates"] if date in all_dates]
        test_dates = [date for date in spec["test_dates"] if date in all_dates]
        if not fit_dates or not test_dates:
            continue
        fit_df = frame.loc[frame["session_date"].isin(fit_dates)].copy().reset_index(drop=True)
        test_df = frame.loc[frame["session_date"].isin(test_dates)].copy().reset_index(drop=True)
        ranked_rows, raw_summary = _method_rows(spec["name"], fit_df, test_df)
        split_reports[spec["name"]] = jsonify(
            {
                "fit_dates": fit_dates,
                "test_dates": test_dates,
                "fit_rows": int(len(fit_df)),
                "test_rows": int(len(test_df)),
                "raw_holdout_all_rows": live_replay._summarize_selected(test_df.to_dict(orient="records")),
                "ranked_methods": ranked_rows,
                "raw_identity_holdout_selected": raw_summary,
                "notes": [
                    "Temperature scaling is strictly monotonic, so it can improve confidence honesty without creating new ranking edge.",
                    "Beta calibration is usually monotonic in healthy fits; if holdout selected sets stay near-identical to raw, calibration is an honesty layer rather than a primary buyer-capture lever.",
                ],
            }
        )

    return jsonify(
        {
            "generated_at": _now_iso(),
            "task": "Actual-live index calibration study for deployed confidence.",
            "scope_notes": [
                "Only actual live-selected index dump rows are used here.",
                "Calibration target is `hit_1p5x`; `hit_2p0x` is reported as a secondary buyer outcome.",
                "Forward splits are used so threshold and calibration fitting do not see holdout rows.",
            ],
            "coverage": coverage,
            "all_dates": all_dates,
            "splits": split_reports,
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Index Actual Calibration Study")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    lines.append("")
    lines.append("## Coverage")
    for session_date, meta in sorted((report.get("coverage") or {}).items()):
        lines.append(
            f"- `{session_date}`: status=`{meta.get('status')}` actual=`{meta.get('actual_records')}` db=`{meta.get('db_source')}`"
        )
    lines.append("")
    for split_name, payload in (report.get("splits") or {}).items():
        lines.append(f"## {split_name}")
        lines.append(
            f"- Fit dates: `{payload.get('fit_dates')}` rows=`{payload.get('fit_rows')}` | Test dates: `{payload.get('test_dates')}` rows=`{payload.get('test_rows')}`"
        )
        all_rows = payload.get("raw_holdout_all_rows") or {}
        lines.append(
            f"- Holdout all rows: trades=`{all_rows.get('trades')}` 1.5x=`{all_rows.get('success_rate_1p5x')}` "
            f"2.0x=`{all_rows.get('success_rate_2p0x')}` mins1.5=`{all_rows.get('median_minutes_to_1p5x')}` "
            f"mae1.5=`{all_rows.get('mae_before_1p5x_median_pct')}`"
        )
        for row in payload.get("ranked_methods") or []:
            test_cal = row.get("test_calibration") or {}
            hold = row.get("holdout_selected") or {}
            lines.append(
                f"- `{row.get('method')}`: ece=`{test_cal.get('ece_10')}` logloss=`{test_cal.get('log_loss')}` "
                f"mean_pred=`{test_cal.get('mean_pred')}` base=`{test_cal.get('base_rate')}` "
                f"thr=`{((row.get('fit_threshold_pick') or {}).get('threshold'))}` trades=`{hold.get('trades')}` "
                f"1.5x=`{hold.get('success_rate_1p5x')}` 2.0x=`{hold.get('success_rate_2p0x')}` "
                f"mins1.5=`{hold.get('median_minutes_to_1p5x')}` overlap_vs_raw=`{row.get('holdout_selected_overlap_vs_raw_jaccard')}`"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = _now_ts()
    out_json = LOGS_DIR / f"live_index_actual_calibration_{ts}.json"
    out_md = LOGS_DIR / f"live_index_actual_calibration_{ts}.md"
    latest_json = ARTIFACT_DIR / "live_index_actual_calibration_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
