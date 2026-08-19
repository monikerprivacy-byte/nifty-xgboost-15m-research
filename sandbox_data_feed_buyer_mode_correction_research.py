#!/usr/bin/env python3
"""
Research-only correction study for local snapshot feeds.

Purpose:
- Re-check the earlier "dead buyer day" verdict for 2026-03-13.
- Separate fast exact-contract 30m outcomes from slower PE-buyer to-EOD outcomes.
- Quantify feed-gap impact from terminal/runtime interruptions.
- Test a live-safe same-day overlay that adapts thresholds/scores without mutating raw model weights.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from sandbox_data_feed_feature_overlay_research import _mny_bucket
from sandbox_data_feed_live_adaptive_research import Event, _clamp, load_feed


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
FEED_DIR = ROOT / "data" / "data feed"
FEED_FILES = (
    FEED_DIR / "live_intraday_snapshots1.jsonl",
    FEED_DIR / "live_intraday_snapshots2.jsonl",
)

ALLOW_THRESHOLD = 0.55
TOP_PCTS = (0.01, 0.02, 0.05, 0.10)
BIG_GAP_SEC = 30.0
FAVORABLE_DRIFT_PCT = 0.20


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def gap_stats(path: Path) -> Dict[str, Any]:
    rows = 0
    ts_values: List[float] = []
    ts_iso_values: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = (line or "").strip()
            if not s:
                continue
            rec = json.loads(s)
            ts = float(rec.get("ts") or 0.0)
            if ts <= 0:
                continue
            rows += 1
            ts_values.append(ts)
            ts_iso_values.append(str(rec.get("ts_iso") or ""))
    gaps = np.diff(np.array(ts_values, dtype=float)) if len(ts_values) > 1 else np.array([], dtype=float)
    big_gap_examples: List[Dict[str, Any]] = []
    for idx, gap in enumerate(gaps):
        if float(gap) <= BIG_GAP_SEC:
            continue
        big_gap_examples.append(
            {
                "gap_sec": _round(float(gap), 3),
                "resume_ts_iso": ts_iso_values[idx + 1],
                "line_idx_1based": idx + 2,
            }
        )
        if len(big_gap_examples) >= 10:
            break
    return {
        "rows": rows,
        "start_ts_iso": ts_iso_values[0] if ts_iso_values else None,
        "end_ts_iso": ts_iso_values[-1] if ts_iso_values else None,
        "gap_p50_sec": _round(np.percentile(gaps, 50), 3) if len(gaps) else None,
        "gap_p95_sec": _round(np.percentile(gaps, 95), 3) if len(gaps) else None,
        "gap_p99_sec": _round(np.percentile(gaps, 99), 3) if len(gaps) else None,
        "max_gap_sec": _round(float(np.max(gaps)), 3) if len(gaps) else None,
        "gaps_gt30_count": int(np.sum(gaps > BIG_GAP_SEC)) if len(gaps) else 0,
        "big_gap_examples": big_gap_examples,
    }


def build_future_indexes(events: Iterable[Event]) -> Tuple[Dict[Tuple[str, str, float, str], List[Event]], Dict[Tuple[str, str, str], List[Event]]]:
    by_contract: Dict[Tuple[str, str, float, str], List[Event]] = defaultdict(list)
    by_symbol_side_expiry: Dict[Tuple[str, str, str], List[Event]] = defaultdict(list)
    for ev in events:
        by_contract[ev.contract_key].append(ev)
        by_symbol_side_expiry[(ev.symbol, ev.side, ev.expiry_date)].append(ev)
    for arr in by_contract.values():
        arr.sort(key=lambda x: x.ts)
    for arr in by_symbol_side_expiry.values():
        arr.sort(key=lambda x: (x.ts, x.strike, x.contract_ltp))
    return by_contract, by_symbol_side_expiry


def event_max_return(
    ev: Event,
    by_contract: Dict[Tuple[str, str, float, str], List[Event]],
    *,
    horizon_sec: Optional[int] = None,
) -> Optional[float]:
    arr = by_contract.get(ev.contract_key) or []
    if not arr:
        return None
    ts_values = [x.ts for x in arr]
    idx = bisect_right(ts_values, ev.ts)
    future = arr[idx:]
    if horizon_sec is not None:
        future = [x for x in future if x.ts <= ev.ts + float(horizon_sec)]
    if not future:
        return None
    best = max(float(x.contract_ltp) for x in future)
    return (best / float(ev.contract_ltp)) - 1.0


def event_max_return_nearby(
    ev: Event,
    by_symbol_side_expiry: Dict[Tuple[str, str, str], List[Event]],
    *,
    horizon_sec: Optional[int] = None,
    strike_steps: int = 1,
) -> Optional[float]:
    arr = by_symbol_side_expiry.get((ev.symbol, ev.side, ev.expiry_date)) or []
    if not arr:
        return None
    strikes = sorted({float(x.strike) for x in arr})
    if not strikes:
        return None
    pos = min(range(len(strikes)), key=lambda i: abs(strikes[i] - float(ev.strike)))
    lo = max(0, pos - int(strike_steps))
    hi = min(len(strikes) - 1, pos + int(strike_steps))
    allowed = set(strikes[lo : hi + 1])
    future = [x for x in arr if x.ts > ev.ts and float(x.strike) in allowed]
    if horizon_sec is not None:
        future = [x for x in future if x.ts <= ev.ts + float(horizon_sec)]
    if not future:
        return None
    best = max(float(x.contract_ltp) for x in future)
    return (best / float(ev.contract_ltp)) - 1.0


def observed_window_sec(
    ev: Event,
    by_contract: Dict[Tuple[str, str, float, str], List[Event]],
    *,
    horizon_sec: int,
) -> Optional[float]:
    arr = by_contract.get(ev.contract_key) or []
    if not arr:
        return None
    ts_values = [x.ts for x in arr]
    idx = bisect_right(ts_values, ev.ts)
    future = [x for x in arr[idx:] if x.ts <= ev.ts + float(horizon_sec)]
    if not future:
        return None
    return float(future[-1].ts) - float(ev.ts)


def _rate_from_returns(returns: List[float], multiplier: float) -> Optional[float]:
    if not returns:
        return None
    return float(np.mean([1.0 if r >= multiplier else 0.0 for r in returns]))


def lens_rate(
    events: Iterable[Event],
    ret_fn,
    *,
    cutoff: Optional[str] = None,
    side: Optional[str] = None,
    symbol_type: Optional[str] = None,
) -> Dict[str, Any]:
    returns: List[float] = []
    for ev in events:
        if cutoff and str(ev.ts_iso)[11:16] > str(cutoff):
            continue
        if side and str(ev.side) != str(side):
            continue
        if symbol_type and str(ev.symbol_type) != str(symbol_type):
            continue
        ret = ret_fn(ev)
        if ret is None:
            continue
        returns.append(float(ret))
    return {
        "samples": len(returns),
        "hit_1p3": _round(_rate_from_returns(returns, 0.30)),
        "hit_1p5": _round(_rate_from_returns(returns, 0.50)),
        "hit_2p0": _round(_rate_from_returns(returns, 1.00)),
        "avg_max_return_pct": _round(float(np.mean([r * 100.0 for r in returns])), 2) if returns else None,
    }


def lens_compare(feed: Dict[str, Any]) -> Dict[str, Any]:
    events: List[Event] = list(feed.get("events") or [])
    by_contract, by_symbol_side_expiry = build_future_indexes(events)
    return {
        "exact_30m": {
            "all": lens_rate(events, lambda ev: event_max_return(ev, by_contract, horizon_sec=1800)),
            "CE": lens_rate(events, lambda ev: event_max_return(ev, by_contract, horizon_sec=1800), side="CE"),
            "PE": lens_rate(events, lambda ev: event_max_return(ev, by_contract, horizon_sec=1800), side="PE"),
        },
        "nearby_30m_1step": {
            "all": lens_rate(events, lambda ev: event_max_return_nearby(ev, by_symbol_side_expiry, horizon_sec=1800, strike_steps=1)),
            "CE": lens_rate(events, lambda ev: event_max_return_nearby(ev, by_symbol_side_expiry, horizon_sec=1800, strike_steps=1), side="CE"),
            "PE": lens_rate(events, lambda ev: event_max_return_nearby(ev, by_symbol_side_expiry, horizon_sec=1800, strike_steps=1), side="PE"),
        },
        "exact_to_eod_le_12": {
            "all": lens_rate(events, lambda ev: event_max_return(ev, by_contract), cutoff="12:00"),
            "CE": lens_rate(events, lambda ev: event_max_return(ev, by_contract), cutoff="12:00", side="CE"),
            "PE": lens_rate(events, lambda ev: event_max_return(ev, by_contract), cutoff="12:00", side="PE"),
            "INDEX_CE": lens_rate(events, lambda ev: event_max_return(ev, by_contract), cutoff="12:00", side="CE", symbol_type="INDEX"),
            "INDEX_PE": lens_rate(events, lambda ev: event_max_return(ev, by_contract), cutoff="12:00", side="PE", symbol_type="INDEX"),
            "STOCK_CE": lens_rate(events, lambda ev: event_max_return(ev, by_contract), cutoff="12:00", side="CE", symbol_type="STOCK"),
            "STOCK_PE": lens_rate(events, lambda ev: event_max_return(ev, by_contract), cutoff="12:00", side="PE", symbol_type="STOCK"),
        },
    }


def coverage_sensitivity(feed: Dict[str, Any], *, side: str, horizon_sec: int = 1800) -> Dict[str, Any]:
    events: List[Event] = list(feed.get("events") or [])
    by_contract, _ = build_future_indexes(events)
    rows: List[Tuple[float, float]] = []
    for ev in events:
        if str(ev.side) != str(side):
            continue
        ret = event_max_return(ev, by_contract, horizon_sec=horizon_sec)
        obs = observed_window_sec(ev, by_contract, horizon_sec=horizon_sec)
        if ret is None or obs is None:
            continue
        rows.append((float(obs), float(ret)))
    out: Dict[str, Any] = {"samples": len(rows)}
    for min_cov in (300, 600, 900, 1200, 1500, 1700):
        subset = [ret for obs, ret in rows if obs >= float(min_cov)]
        out[f"cov_ge_{min_cov}"] = {
            "samples": len(subset),
            "hit_1p3": _round(_rate_from_returns(subset, 0.30)),
            "hit_1p5": _round(_rate_from_returns(subset, 0.50)),
            "avg_max_return_pct": _round(float(np.mean([r * 100.0 for r in subset])), 2) if subset else None,
        }
    return out


def march13_top_exact_to_eod_buckets(feed: Dict[str, Any]) -> Dict[str, Any]:
    events: List[Event] = list(feed.get("events") or [])
    by_contract, _ = build_future_indexes(events)
    rows: List[Tuple[Event, float]] = []
    for ev in events:
        if str(ev.ts_iso)[11:16] > "12:00":
            continue
        ret = event_max_return(ev, by_contract)
        if ret is None:
            continue
        rows.append((ev, float(ret)))

    families = {
        "side": lambda ev: ev.side,
        "symbol_type": lambda ev: ev.symbol_type,
        "symbol": lambda ev: ev.symbol,
        "sym_side": lambda ev: f"{ev.symbol}|{ev.side}",
        "time": lambda ev: ev.time_bucket,
        "mny": lambda ev: _mny_bucket(ev),
        "quality": lambda ev: "PASS" if int(ev.auto_quality_pass) == 1 else "FAIL",
        "quality_mny": lambda ev: ("PASS" if int(ev.auto_quality_pass) == 1 else "FAIL") + "|" + _mny_bucket(ev),
        "side_time": lambda ev: f"{ev.side}|{ev.time_bucket}",
    }

    ranked: Dict[str, List[Dict[str, Any]]] = {}
    for family, fn in families.items():
        family_rows: List[Dict[str, Any]] = []
        values = sorted({fn(ev) for ev, _ in rows})
        for value in values:
            subset = [ret for ev, ret in rows if fn(ev) == value]
            if len(subset) < 100:
                continue
            family_rows.append(
                {
                    "value": value,
                    "samples": len(subset),
                    "hit_1p3": _round(_rate_from_returns(subset, 0.30)),
                    "hit_1p5": _round(_rate_from_returns(subset, 0.50)),
                    "avg_max_return_pct": _round(float(np.mean([r * 100.0 for r in subset])), 2),
                }
            )
        family_rows.sort(
            key=lambda r: (
                float(r.get("hit_1p5") or 0.0),
                float(r.get("hit_1p3") or 0.0),
                float(r.get("avg_max_return_pct") or 0.0),
                int(r.get("samples") or 0),
            ),
            reverse=True,
        )
        ranked[family] = family_rows[:8]
    return ranked


def market_state_overlay_score(
    ev: Event,
    *,
    first_underlying_by_symbol: Dict[str, float],
    latest_underlying_by_symbol: Dict[str, float],
) -> float:
    base = float(ev.base_score)
    sym = str(ev.symbol)
    side = str(ev.side)
    first = float(first_underlying_by_symbol.get(sym) or ev.underlying or 0.0)
    current = float(latest_underlying_by_symbol.get(sym) or ev.underlying or 0.0)
    drift_pct = ((current / first) - 1.0) * 100.0 if first > 0 else 0.0
    signed_drift = drift_pct if side == "CE" else -drift_pct

    drifts = {
        s: (((latest_underlying_by_symbol[s] / first_underlying_by_symbol[s]) - 1.0) * 100.0)
        for s in latest_underlying_by_symbol
        if float(first_underlying_by_symbol.get(s) or 0.0) > 0
    }
    if drifts:
        ce_breadth = sum(1 for v in drifts.values() if v >= FAVORABLE_DRIFT_PCT) / len(drifts)
        pe_breadth = sum(1 for v in drifts.values() if v <= -FAVORABLE_DRIFT_PCT) / len(drifts)
    else:
        ce_breadth = 0.5
        pe_breadth = 0.5

    if (ce_breadth - pe_breadth) >= 0.20:
        day_state = "CE"
    elif (pe_breadth - ce_breadth) >= 0.20:
        day_state = "PE"
    else:
        day_state = "NEUTRAL"

    score = base
    score += 0.10 * _clamp(signed_drift / 0.70, -1.0, 1.0)

    if day_state != "NEUTRAL":
        score += 0.12 if side == day_state else -0.18

    mny = _mny_bucket(ev)
    if mny == "ATM":
        score += 0.06
    elif mny == "NEAR":
        score += 0.015
    else:
        score -= 0.06

    if ev.symbol_type == "INDEX" and side == day_state:
        score += 0.08
        if sym == "NIFTY" and mny == "ATM":
            score += 0.06

    if int(ev.auto_quality_pass) == 1:
        score += 0.01

    return _clamp(score, 0.0, 1.0)


def top_metrics(scores: List[float], labels: List[Optional[float]]) -> Dict[str, Any]:
    paired = [(float(s), float(l)) for s, l in zip(scores, labels) if l is not None]
    if not paired:
        return {"samples": 0}
    arr = np.array(paired, dtype=float)
    s = arr[:, 0]
    y = arr[:, 1]
    order = np.argsort(-s)
    top_rows: Dict[str, Any] = {}
    for pct in TOP_PCTS:
        k = max(1, int(len(s) * float(pct)))
        idx = order[:k]
        top_rows[f"{int(pct * 100)}pct"] = {
            "selected": int(k),
            "hit_rate": _round(float(np.mean(y[idx]))),
        }
    allow = y[s >= ALLOW_THRESHOLD]
    return {
        "samples": int(len(s)),
        "overall_hit_rate": _round(float(np.mean(y))),
        "threshold_allow": {
            "selected": int(np.sum(s >= ALLOW_THRESHOLD)),
            "hit_rate": _round(float(np.mean(allow))) if len(allow) else None,
        },
        "top": top_rows,
    }


def evaluate_overlay(feed: Dict[str, Any]) -> Dict[str, Any]:
    events: List[Event] = list(feed.get("events") or [])
    by_contract, _ = build_future_indexes(events)

    first_underlying_by_symbol: Dict[str, float] = {}
    latest_underlying_by_symbol: Dict[str, float] = {}
    base_scores: List[float] = []
    overlay_scores: List[float] = []
    fast_30m_1p5: List[Optional[float]] = []
    hold_to_eod_1p3: List[Optional[float]] = []
    hold_to_eod_1p5: List[Optional[float]] = []
    hold_to_eod_pe_1p5: List[Optional[float]] = []
    hold_meta: List[Tuple[str, str, str, str, str]] = []

    for ev in events:
        sym = str(ev.symbol)
        if sym not in first_underlying_by_symbol:
            first_underlying_by_symbol[sym] = float(ev.underlying)
        latest_underlying_by_symbol[sym] = float(ev.underlying)

        base_scores.append(float(ev.base_score))
        overlay_scores.append(
            float(
                market_state_overlay_score(
                    ev,
                    first_underlying_by_symbol=first_underlying_by_symbol,
                    latest_underlying_by_symbol=latest_underlying_by_symbol,
                )
            )
        )

        fast_ret = event_max_return(ev, by_contract, horizon_sec=1800)
        fast_30m_1p5.append(None if fast_ret is None else (1.0 if fast_ret >= 0.50 else 0.0))

        if str(ev.ts_iso)[11:16] <= "12:00":
            hold_ret = event_max_return(ev, by_contract)
            hold_to_eod_1p3.append(None if hold_ret is None else (1.0 if hold_ret >= 0.30 else 0.0))
            hold_to_eod_1p5.append(None if hold_ret is None else (1.0 if hold_ret >= 0.50 else 0.0))
            hold_to_eod_pe_1p5.append(
                None
                if hold_ret is None or str(ev.side) != "PE"
                else (1.0 if hold_ret >= 0.50 else 0.0)
            )
            hold_meta.append((ev.symbol, ev.side, _mny_bucket(ev), str(ev.time_bucket), str(ev.symbol_type)))
        else:
            hold_to_eod_1p3.append(None)
            hold_to_eod_1p5.append(None)
            hold_to_eod_pe_1p5.append(None)
            hold_meta.append((ev.symbol, ev.side, _mny_bucket(ev), str(ev.time_bucket), str(ev.symbol_type)))

    overlay_top_composition: Dict[str, Any] = {}
    paired_hold = [
        (overlay_scores[i], hold_to_eod_1p5[i], hold_meta[i])
        for i in range(len(overlay_scores))
        if hold_to_eod_1p5[i] is not None
    ]
    paired_hold.sort(key=lambda x: x[0], reverse=True)
    for pct in TOP_PCTS:
        k = max(1, int(len(paired_hold) * float(pct)))
        subset = paired_hold[:k]
        counts: Dict[str, int] = defaultdict(int)
        for _, _, meta in subset:
            counts["|".join(meta[:3])] += 1
        overlay_top_composition[f"{int(pct * 100)}pct"] = [
            {"bucket": key, "count": int(count)}
            for key, count in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:8]
        ]

    return {
        "base": {
            "fast_exact_30m_1p5": top_metrics(base_scores, fast_30m_1p5),
            "hold_exact_to_eod_le_12_1p3": top_metrics(base_scores, hold_to_eod_1p3),
            "hold_exact_to_eod_le_12_1p5": top_metrics(base_scores, hold_to_eod_1p5),
            "hold_exact_to_eod_le_12_pe_only_1p5": top_metrics(base_scores, hold_to_eod_pe_1p5),
        },
        "overlay": {
            "fast_exact_30m_1p5": top_metrics(overlay_scores, fast_30m_1p5),
            "hold_exact_to_eod_le_12_1p3": top_metrics(overlay_scores, hold_to_eod_1p3),
            "hold_exact_to_eod_le_12_1p5": top_metrics(overlay_scores, hold_to_eod_1p5),
            "hold_exact_to_eod_le_12_pe_only_1p5": top_metrics(overlay_scores, hold_to_eod_pe_1p5),
            "hold_top_composition": overlay_top_composition,
        },
    }


def build_report(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Data Feed Buyer-Mode Correction Research")
    lines.append("")
    lines.append(f"- Generated: `{results['generated_at']}`")
    lines.append("- Objective: debug why `2026-03-13` looked dead in the earlier exact `30m` research even though the user observed strong PE buying.")
    lines.append("- Important distinction:")
    lines.append("  - proven: `2026-03-13` was weak for exact-contract `30m 1.5x/2.0x`")
    lines.append("  - proven: `2026-03-13` was materially better for slower PE-buying / hold-to-EOD")
    lines.append("  - inference: the earlier report overgeneralized a fast exact-contract metric into a whole-day PE-buyer verdict")
    lines.append("")

    for day in results["days"]:
        date = day["date"]
        gap = day["gap_stats"]
        lines.append(f"## {date}")
        lines.append(f"- feed window: `{gap['start_ts_iso']}` -> `{gap['end_ts_iso']}`")
        lines.append(
            f"- raw gap stats: `p95={gap['gap_p95_sec']}s` `p99={gap['gap_p99_sec']}s` `max={gap['max_gap_sec']}s` `gaps>30s={gap['gaps_gt30_count']}`"
        )
        if gap["big_gap_examples"]:
            first_gap = gap["big_gap_examples"][0]
            lines.append(
                f"- first big-gap resume: `{first_gap['resume_ts_iso']}` after `{first_gap['gap_sec']}s`"
            )

        exact_30m = day["lens_compare"]["exact_30m"]
        exact_eod = day["lens_compare"]["exact_to_eod_le_12"]
        lines.append(
            f"- exact `30m` hit rates:"
            f" `CE 1.5x={exact_30m['CE']['hit_1p5']}`"
            f" `PE 1.5x={exact_30m['PE']['hit_1p5']}`"
            f" `all 1.5x={exact_30m['all']['hit_1p5']}`"
        )
        lines.append(
            f"- exact to-EOD for entries `<=12:00`:"
            f" `CE 1.5x={exact_eod['CE']['hit_1p5']}`"
            f" `PE 1.5x={exact_eod['PE']['hit_1p5']}`"
            f" `all 1.5x={exact_eod['all']['hit_1p5']}`"
        )
        lines.append(
            f"- index vs stock to-EOD PE for entries `<=12:00`:"
            f" `INDEX_PE 1.5x={exact_eod['INDEX_PE']['hit_1p5']}`"
            f" `STOCK_PE 1.5x={exact_eod['STOCK_PE']['hit_1p5']}`"
        )

        overlay = day["overlay_eval"]
        lines.append(
            f"- overlay vs base on hold-to-EOD `1.5x`:"
            f" `base top1={overlay['base']['hold_exact_to_eod_le_12_1p5']['top']['1pct']['hit_rate']}`"
            f" `overlay top1={overlay['overlay']['hold_exact_to_eod_le_12_1p5']['top']['1pct']['hit_rate']}`"
            f" `base top10={overlay['base']['hold_exact_to_eod_le_12_1p5']['top']['10pct']['hit_rate']}`"
            f" `overlay top10={overlay['overlay']['hold_exact_to_eod_le_12_1p5']['top']['10pct']['hit_rate']}`"
        )
        lines.append(
            f"- overlay vs base on fast exact `30m 1.5x`:"
            f" `base top10={overlay['base']['fast_exact_30m_1p5']['top']['10pct']['hit_rate']}`"
            f" `overlay top10={overlay['overlay']['fast_exact_30m_1p5']['top']['10pct']['hit_rate']}`"
        )
        lines.append("")

    march13 = next((day for day in results["days"] if day["date"] == "2026-03-13"), None)
    if march13:
        lines.append("## 2026-03-13 Correction")
        lines.append(
            "- Root cause of earlier mistake: the previous report treated"
            " `exact same contract + 30m + all sides pooled` as if it described the entire PE-buying quality of the day."
        )
        lines.append(
            "- Correct reading:"
            " `CE` was poor."
            " `PE` was poor for fast exact-contract `30m 1.5x`."
            " `PE` was materially better for slower hold-to-EOD outcomes, especially in index names."
        )
        coverage = march13["coverage_sensitivity_pe"]
        lines.append(
            f"- Feed-gap impact check on March 13 exact `30m` PE:"
            f" `cov>=1500s -> 1.5x={coverage['cov_ge_1500']['hit_1p5']}`"
            f" `avg maxret={coverage['cov_ge_1500']['avg_max_return_pct']}%`"
            " so data breaks added noise but did not convert this into a true fast exact-contract `1.5x` day."
        )
        lines.append(
            f"- Nearby-strike `30m` PE only slightly improved on March 13:"
            f" `nearby_1step 1.5x={march13['lens_compare']['nearby_30m_1step']['PE']['hit_1p5']}`"
            " which again points to a slower PE grind, not a missing exact-contract spike."
        )
        lines.append("")
        lines.append("## 2026-03-13 Best Feature Buckets For Hold-To-EOD")
        buckets = march13["top_buckets"]
        for family in ("sym_side", "mny", "symbol_type", "quality_mny"):
            rows = buckets.get(family) or []
            if not rows:
                continue
            row = rows[0]
            lines.append(
                f"- `{family}` top bucket:"
                f" `{row['value']}`"
                f" `samples={row['samples']}`"
                f" `1.3x={row['hit_1p3']}`"
                f" `1.5x={row['hit_1p5']}`"
                f" `avg_maxret={row['avg_max_return_pct']}%`"
            )
        lines.append("")
        lines.append("## Overlay Suggestion")
        lines.append(
            "- Better live-safe adaptation is not raw feature-weight mutation."
            " Use a same-day score/threshold overlay with daily reset, side-aware breadth, signed underlying drift, and ATM/index preference."
        )
        lines.append(
            "- Tested overlay behavior on March 13 hold-to-EOD:"
            f" `base top1 1.5x={march13['overlay_eval']['base']['hold_exact_to_eod_le_12_1p5']['top']['1pct']['hit_rate']}`"
            f" `overlay top1 1.5x={march13['overlay_eval']['overlay']['hold_exact_to_eod_le_12_1p5']['top']['1pct']['hit_rate']}`"
            f" `base top5 1.5x={march13['overlay_eval']['base']['hold_exact_to_eod_le_12_1p5']['top']['5pct']['hit_rate']}`"
            f" `overlay top5 1.5x={march13['overlay_eval']['overlay']['hold_exact_to_eod_le_12_1p5']['top']['5pct']['hit_rate']}`"
        )
        lines.append(
            "- But the same overlay still does not create a fast exact-contract `30m` edge on March 13."
            " So the correct design is dual-mode:"
            " `fast explosion mode` separate from `slow grind hold mode`."
        )
        lines.append("")
        lines.append("## Practical Verdict")
        lines.append("- Do not call March 13 a generic dead buyer day.")
        lines.append("- Do call it a weak `exact-contract 30m` day and a much stronger `PE hold / grind` day.")
        lines.append("- Terminal/feed breaks matter, but they are not the main reason the fast exact `30m` metrics were low.")
        lines.append("- Best adaptive features from the feed lane are:")
        lines.append("  - side-aware market breadth from live underlying drift")
        lines.append("  - signed underlying drift for the candidate side")
        lines.append("  - ATM / near-ATM preference")
        lines.append("  - index-vs-stock split")
        lines.append("  - quality pass as a light bonus, not a hard truth")
        lines.append("- Avoid one global day-health suppressor based only on aggregate `30m 1.5x` outcomes.")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    results: Dict[str, Any] = {
        "generated_at": now_iso(),
        "days": [],
    }

    for path in FEED_FILES:
        feed = load_feed(path)
        date = str(feed.get("date") or path.stem)
        day_result: Dict[str, Any] = {
            "feed_file": str(path),
            "date": date,
            "gap_stats": gap_stats(path),
            "lens_compare": lens_compare(feed),
            "overlay_eval": evaluate_overlay(feed),
        }
        if date == "2026-03-13":
            day_result["coverage_sensitivity_pe"] = coverage_sensitivity(feed, side="PE", horizon_sec=1800)
            day_result["top_buckets"] = march13_top_exact_to_eod_buckets(feed)
        results["days"].append(day_result)

    results["days"].sort(key=lambda r: str(r.get("date") or ""))

    stamp = now_ts()
    json_path = LOGS_DIR / f"data_feed_buyer_mode_correction_research_{stamp}.json"
    md_path = LOGS_DIR / f"data_feed_buyer_mode_correction_research_{stamp}.md"
    json_path.write_text(json.dumps(json_safe(results), indent=2), encoding="utf-8")
    md_path.write_text(build_report(results), encoding="utf-8")
    print(str(md_path))
    print(str(json_path))


if __name__ == "__main__":
    main()
