#!/usr/bin/env python3
"""
Rolling holdout comparison for macro v2.1 (15m + EOD) vs baseline (15m only).

Runs segment-wise:
- INTRADAY_INDEX_15M (NIFTY, BANKNIFTY)
- INTRADAY_STOCKS_15M (8 primary stocks)

Outputs:
- logs/sandbox_parquet_macro_15m_eod_rolling_compare_<ts>.json
- logs/sandbox_parquet_macro_15m_eod_rolling_compare_<ts>.md
- logs/sandbox_parquet_macro_15m_eod_rolling_compare_latest.json
- logs/sandbox_parquet_macro_15m_eod_rolling_compare_latest.md
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

import sandbox_parquet_macro_15m_eod_research_test as macro


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

INDEX_SYMBOLS = ["NIFTY", "BANKNIFTY"]
STOCK_SYMBOLS = [s for s in macro.PRIMARY_SYMBOLS if s not in set(INDEX_SYMBOLS)]
SEGMENTS: Dict[str, List[str]] = {
    "INTRADAY_INDEX_15M": INDEX_SYMBOLS,
    "INTRADAY_STOCKS_15M": STOCK_SYMBOLS,
}


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 6) -> Any:
    try:
        if v is None:
            return None
        return round(float(v), d)
    except Exception:
        return v


def _rolling_split_dates(days: List[Any], requested_holdout_days: int) -> Dict[str, Any]:
    req = max(1, int(requested_holdout_days))
    all_days = sorted(days)
    n = len(all_days)
    min_train = 8
    min_val = 4
    min_required = req + min_train + min_val

    if n < (min_train + min_val + 1):
        raise RuntimeError(f"insufficient_unique_dates_found={n}")

    eff = req
    fallback_applied = False
    fallback_reason = None
    if n < min_required:
        eff = max(1, n - (min_train + min_val))
        fallback_applied = True
        fallback_reason = f"insufficient_unique_dates_found={n}"

    holdout_days = all_days[-eff:]
    pool_days = all_days[:-eff]
    if len(pool_days) < (min_train + min_val):
        raise RuntimeError(f"invalid_pool_after_holdout_found={len(pool_days)}")

    val_count = max(min_val, min(20, int(round(len(pool_days) * 0.20))))
    if len(pool_days) - val_count < min_train:
        val_count = max(min_val, len(pool_days) - min_train)
    if val_count <= 0:
        raise RuntimeError("val_split_invalid")

    train_days = pool_days[:-val_count]
    val_days = pool_days[-val_count:]
    if len(train_days) < min_train or len(val_days) < min_val:
        raise RuntimeError(
            f"train_val_split_invalid_train={len(train_days)}_val={len(val_days)}"
        )
    return {
        "requested_holdout_days": int(req),
        "effective_holdout_days": int(eff),
        "fallback_applied": bool(fallback_applied),
        "fallback_reason": fallback_reason,
        "train_days": train_days,
        "val_days": val_days,
        "test_days": holdout_days,
    }


def _evaluate_one(panel: pd.DataFrame, segment: str, holdout_days: int) -> Dict[str, Any]:
    days = sorted(panel["trade_date"].unique().tolist())
    split = _rolling_split_dates(days, holdout_days)

    train = panel[panel["trade_date"].isin(split["train_days"])].copy()
    val = panel[panel["trade_date"].isin(split["val_days"])].copy()
    test = panel[panel["trade_date"].isin(split["test_days"])].copy()
    full = panel.copy()
    if train.empty or val.empty or test.empty:
        raise RuntimeError("empty_split_frame")

    train = macro._apply_labels(train, train)
    val = macro._apply_labels(train, val)
    test = macro._apply_labels(train, test)
    full = macro._apply_labels(train, full)

    baseline = macro._search_baseline(train, val)
    macro_v21 = macro._search_macro_weighted(train, val, baseline)

    base_test_sig = macro._apply_signal(test, baseline.params, macro=False)
    base_full_sig = macro._apply_signal(full, baseline.params, macro=False)
    mac_test_sig = macro._apply_signal_weighted(train, test, macro_v21.params)
    mac_full_sig = macro._apply_signal_weighted(train, full, macro_v21.params)

    base_test = macro._metrics(base_test_sig, test["y_spike"].to_numpy().astype("int32"))
    base_full = macro._metrics(base_full_sig, full["y_spike"].to_numpy().astype("int32"))
    mac_test = macro._metrics(mac_test_sig, test["y_spike"].to_numpy().astype("int32"))
    mac_full = macro._metrics(mac_full_sig, full["y_spike"].to_numpy().astype("int32"))

    delta_test = {
        "signal_rate": float(mac_test["signal_rate"] - base_test["signal_rate"]),
        "big_capture": float(mac_test["big_capture"] - base_test["big_capture"]),
        "noise_rate": float(mac_test["noise_rate"] - base_test["noise_rate"]),
        "spike_precision": float(mac_test["spike_precision"] - base_test["spike_precision"]),
        "objective": float(macro._objective(mac_test) - macro._objective(base_test)),
    }
    delta_full = {
        "signal_rate": float(mac_full["signal_rate"] - base_full["signal_rate"]),
        "big_capture": float(mac_full["big_capture"] - base_full["big_capture"]),
        "noise_rate": float(mac_full["noise_rate"] - base_full["noise_rate"]),
        "spike_precision": float(mac_full["spike_precision"] - base_full["spike_precision"]),
        "objective": float(macro._objective(mac_full) - macro._objective(base_full)),
    }

    hard_gate = {
        "test_big_capture_not_worse_than_70pct_base": bool(
            mac_test["big_capture"] >= 0.70 * base_test["big_capture"]
        ),
        "test_noise_not_higher_than_base_plus_0.05": bool(
            mac_test["noise_rate"] <= base_test["noise_rate"] + 0.05
        ),
        "test_objective_non_negative_delta": bool(delta_test["objective"] >= 0.0),
    }
    hard_gate["all_pass"] = bool(all(hard_gate.values()))

    return {
        "segment": segment,
        "holdout_days_requested": int(split["requested_holdout_days"]),
        "holdout_days_effective": int(split["effective_holdout_days"]),
        "holdout_fallback_applied": bool(split["fallback_applied"]),
        "holdout_fallback_reason": split["fallback_reason"],
        "split_dates": {
            "train": [str(d) for d in split["train_days"]],
            "val": [str(d) for d in split["val_days"]],
            "test": [str(d) for d in split["test_days"]],
        },
        "rows": {
            "train": int(len(train)),
            "val": int(len(val)),
            "test": int(len(test)),
            "full": int(len(full)),
            "unique_days_total": int(len(days)),
        },
        "baseline_intraday_only": {
            "selected": {"name": baseline.name, "params": baseline.params},
            "test": base_test,
            "full": base_full,
        },
        "macro_15m_plus_eod_v2_1": {
            "selected": {"name": macro_v21.name, "params": macro_v21.params},
            "test": mac_test,
            "full": mac_full,
        },
        "delta_macro_minus_baseline": {
            "test": delta_test,
            "full": delta_full,
        },
        "hard_gate": hard_gate,
    }


def _coverage(panel: pd.DataFrame) -> Dict[str, Any]:
    d = sorted(panel["trade_date"].unique().tolist())
    by_sym = (
        panel.groupby("symbol")
        .agg(rows=("trade_date", "size"), days=("trade_date", "nunique"))
        .reset_index()
        .sort_values("symbol")
    )
    return {
        "date_min": str(d[0]) if d else None,
        "date_max": str(d[-1]) if d else None,
        "days_total": int(len(d)),
        "rows_total": int(len(panel)),
        "by_symbol": by_sym.to_dict(orient="records"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--holdouts",
        type=str,
        default="31,52",
        help="Comma-separated rolling holdout days.",
    )
    args = ap.parse_args()

    holdouts = [int(x) for x in str(args.holdouts).split(",") if str(x).strip()]
    holdouts = [h for h in holdouts if h > 0]
    if not holdouts:
        holdouts = [31, 52]

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()

    segment_data: Dict[str, Dict[str, Any]] = {}
    for seg, symbols in SEGMENTS.items():
        pair = macro._load_intraday_pair_df(symbols)
        eod = macro._load_eod_regime_df(symbols)
        panel = macro._build_feature_panel(pair, eod)
        segment_data[seg] = {
            "symbols": list(symbols),
            "panel": panel,
            "coverage": _coverage(panel),
        }

    rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    for seg in SEGMENTS:
        panel = segment_data[seg]["panel"]
        for h in holdouts:
            try:
                rows.append(_evaluate_one(panel, seg, h))
            except Exception as e:
                errors.append(
                    {
                        "segment": seg,
                        "holdout_days_requested": int(h),
                        "error": f"{type(e).__name__}: {e}",
                    }
                )

    pass_rows = [r for r in rows if bool((r.get("hard_gate") or {}).get("all_pass", False))]
    agg = {
        "total_runs": int(len(rows)),
        "pass_runs": int(len(pass_rows)),
        "pass_rate": float(len(pass_rows) / len(rows)) if rows else 0.0,
        "errors": int(len(errors)),
        "by_segment": {},
        "by_holdout": {},
    }
    for seg in SEGMENTS:
        rr = [r for r in rows if str(r.get("segment")) == seg]
        n = len(rr)
        p = sum(1 for r in rr if bool((r.get("hard_gate") or {}).get("all_pass", False)))
        agg["by_segment"][seg] = {
            "runs": int(n),
            "pass": int(p),
            "pass_rate": float(p / n) if n else 0.0,
        }
    for h in holdouts:
        rr = [r for r in rows if int(r.get("holdout_days_requested", 0)) == int(h)]
        n = len(rr)
        p = sum(1 for r in rr if bool((r.get("hard_gate") or {}).get("all_pass", False)))
        agg["by_holdout"][str(h)] = {
            "runs": int(n),
            "pass": int(p),
            "pass_rate": float(p / n) if n else 0.0,
        }

    overall_pass = bool(rows and (len(pass_rows) == len(rows)) and not errors)
    verdict = "PROMOTE_ELIGIBLE" if overall_pass else "KEEP_SHADOW"

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "mode": "parquet_macro_v21_rolling_compare",
        "holdouts_requested": [int(h) for h in holdouts],
        "segments": {k: {"symbols": v["symbols"], "coverage": v["coverage"]} for k, v in segment_data.items()},
        "results": rows,
        "errors": errors,
        "aggregate": agg,
        "hard_gate_summary": {
            "overall_pass": bool(overall_pass),
            "verdict": verdict,
            "rules": [
                "test_big_capture_not_worse_than_70pct_base",
                "test_noise_not_higher_than_base_plus_0.05",
                "test_objective_non_negative_delta",
            ],
        },
    }

    out_json = LOGS_DIR / f"sandbox_parquet_macro_15m_eod_rolling_compare_{ts}.json"
    latest_json = LOGS_DIR / "sandbox_parquet_macro_15m_eod_rolling_compare_latest.json"
    out_md = LOGS_DIR / f"sandbox_parquet_macro_15m_eod_rolling_compare_{ts}.md"
    latest_md = LOGS_DIR / "sandbox_parquet_macro_15m_eod_rolling_compare_latest.md"

    payload = json.dumps(report, indent=2, default=str)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Parquet Macro v2.1 Rolling Compare (Segment-wise)")
    lines.append("")
    lines.append(f"- Generated: {report['generated_at']}")
    lines.append(f"- Holdouts: {', '.join(str(h) for h in holdouts)}")
    lines.append(f"- Overall hard-gate pass: {report['hard_gate_summary']['overall_pass']}")
    lines.append(f"- Verdict: {report['hard_gate_summary']['verdict']}")
    lines.append("")
    lines.append("## Aggregate")
    lines.append(f"- Total runs: {agg['total_runs']}")
    lines.append(f"- Pass runs: {agg['pass_runs']}")
    lines.append(f"- Errors: {agg['errors']}")
    lines.append("")
    lines.append("## Per Run")
    for r in rows:
        d = r.get("delta_macro_minus_baseline", {}).get("test", {})
        lines.append("")
        lines.append(
            f"- {r.get('segment')} | holdout={r.get('holdout_days_requested')} (effective={r.get('holdout_days_effective')}) | pass={r.get('hard_gate', {}).get('all_pass')}"
        )
        lines.append(
            f"  delta_test: signal_rate={_round(d.get('signal_rate'))}, big_capture={_round(d.get('big_capture'))}, noise_rate={_round(d.get('noise_rate'))}, objective={_round(d.get('objective'))}"
        )
    if errors:
        lines.append("")
        lines.append("## Errors")
        for e in errors:
            lines.append(
                f"- {e.get('segment')} | holdout={e.get('holdout_days_requested')} | {e.get('error')}"
            )

    md_text = "\n".join(lines) + "\n"
    out_md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(str(out_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

