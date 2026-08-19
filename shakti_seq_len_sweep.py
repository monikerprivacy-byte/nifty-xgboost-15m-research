#!/usr/bin/env python3
"""Checkpointed, research-only seq_len challenger sweep."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from shakti_offmarket_backtest import _agg, _grade, _query_daily_buckets

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_output"
STATE = OUT / "seq_len_sweep_state.json"
REPORT = OUT / "seq_len_sweep_latest.json"
LENGTHS = (8, 12, 20, 32, 48)


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def evaluate_length(seq_len: int, forward_window: int = 3, lookback_days: int = 120, holdout_days: int = 15) -> dict[str, Any]:
    rows = _query_daily_buckets(seq_len, forward_window, lookback_days, ["NIFTY", "BANKNIFTY", "FINNIFTY", "HDFCBANK", "RELIANCE"])
    dates = sorted({str(row.get("date")) for row in rows})
    holdout = set(dates[-max(3, min(holdout_days, len(dates))):])
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row.get(k, "")) for k in ("symbol", "option_type", "hour_bucket", "seq_bucket", "vol_bucket", "oi_bucket"))
        grouped[key].append(row)

    candidates = []
    for key, values in grouped.items():
        train = _agg(row for row in values if str(row.get("date")) not in holdout)
        test = _agg(row for row in values if str(row.get("date")) in holdout)
        if train["rows"] < 100 or train["days"] < 8:
            continue
        candidates.append({
            "key": dict(zip(("symbol", "side", "hour", "seq_bucket", "vol_bucket", "oi_bucket"), key)),
            "train": train, "holdout": test,
        })
    # Freeze candidate selection using train data only. Holdout must not choose the patterns it evaluates.
    candidates.sort(key=lambda row: (row["train"]["hit_rate_1p5x"], row["train"]["avg_fwd_ret"], row["train"]["rows"]), reverse=True)
    candidates = candidates[:20]
    for row in candidates:
        row["grade"] = _grade(row["train"], row["holdout"])
    grade_counts: dict[str, int] = {}
    for row in candidates:
        grade_counts[row["grade"]] = grade_counts.get(row["grade"], 0) + 1
    return {
        "seq_len": seq_len, "forward_window": forward_window, "lookback_days": lookback_days,
        "holdout_days": holdout_days, "date_count": len(dates),
        "holdout_date_range": [min(holdout) if holdout else "", max(holdout) if holdout else ""],
        "candidate_groups": len(candidates), "grade_counts": grade_counts, "top": candidates[:10],
        "selection_contract": "top_20_frozen_by_train_metrics_before_holdout_grading",
        "cost_status": "not_yet_net_costed_no_contract_quantity_path",
        "promotion_allowed": False,
    }


def run_next(max_load: float = 4.0) -> dict[str, Any]:
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    state = _load(STATE)
    results = state.get("results", {}) if isinstance(state.get("results"), dict) else {}
    if load > max_load:
        report = {"generated_at": datetime.now().isoformat(), "status": "skipped_high_load", "load_1m": round(load, 2)}
        _save(REPORT, report)
        return report
    pending = next((length for length in LENGTHS if str(length) not in results), None)
    if pending is None:
        report = _summary(results, status="complete")
        _save(REPORT, report)
        return report
    result = evaluate_length(pending)
    results[str(pending)] = result
    state = {"updated_at": datetime.now().isoformat(), "results": results}
    _save(STATE, state)
    report = _summary(results, status="evaluated")
    report.update({"last_seq_len": pending, "remaining_lengths": [x for x in LENGTHS if str(x) not in results]})
    _save(REPORT, report)
    return report


def _summary(results: dict[str, Any], status: str) -> dict[str, Any]:
    comparable = []
    for length, result in results.items():
        top = (result.get("top") or [{}])[0]
        holdout = top.get("holdout", {}) if isinstance(top, dict) else {}
        comparable.append({
            "seq_len": int(length), "top_grade": top.get("grade", "none"),
            "top_holdout_rows": holdout.get("rows", 0), "top_holdout_days": holdout.get("days", 0),
            "top_holdout_hit_rate_1p5x": holdout.get("hit_rate_1p5x", 0.0),
            "top_holdout_avg_fwd_ret": holdout.get("avg_fwd_ret", 0.0),
        })
    comparable.sort(key=lambda row: (row["top_grade"] in {"candidate", "watch"}, row["top_holdout_hit_rate_1p5x"], row["top_holdout_rows"]), reverse=True)
    return {
        "generated_at": datetime.now().isoformat(), "status": status, "tested_lengths": sorted(int(k) for k in results),
        "comparison": comparable, "winner": comparable[0] if comparable else None,
        "winner_status": "research_challenger_only_requires_untouched_forward_test",
        "rules": [
            "forward_window and holdout remain fixed while seq_len changes",
            "winner needs net-cost virtual replay and current XGBoost challenger retrain",
            "winner selection across seq lengths consumes this holdout; require a later untouched forward test",
            "never mutate system_dna or live feature schema from this sweep",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_next(), indent=2))
