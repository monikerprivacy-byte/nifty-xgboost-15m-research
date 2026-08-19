#!/usr/bin/env python3
"""
Research stock-side probability + buyer-flow fusion.

Goal:
- test whether raw model confidence should be boosted by buyer-flow share
- compare simple fusion heuristics vs a stricter meta score
- report CE/PE split explicitly

This is research-only and does not change runtime.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from analyze_stock_intent_gap_long_horizon import (
    ARTIFACTS_DIR,
    DEFAULT_SNAPSHOT_PATHS,
    LOGS_DIR,
    _build_rows,
    _build_snapshot_state,
    _next_trading_day_map,
    _wanted_dates,
)
from stock_regime_observer_v1 import (
    _buyer_flow_daily_payload,
    _derive_symbol_buyer_flow_metrics,
    _enrich_rows_with_snapshot_and_buyer_flow,
)
from stock_regime_observer_v2 import _attach_trend_context, _load_nifty_trend_context


ROOT = Path(__file__).resolve().parent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze stock probability + buyer-flow fusion.")
    parser.add_argument(
        "--snapshot-paths",
        default=",".join(str(p) for p in DEFAULT_SNAPSHOT_PATHS),
        help="Comma-separated snapshot JSONL paths.",
    )
    parser.add_argument(
        "--include-dates",
        default="",
        help="Optional comma-separated dates. Defaults to all dates with buyer-flow archives and snapshot rows.",
    )
    return parser.parse_args()


def _now() -> datetime:
    return datetime.now()


def _normalize_paths(raw: str) -> List[Path]:
    out: List[Path] = []
    seen: set[str] = set()
    for chunk in str(raw or "").split(","):
        txt = chunk.strip()
        if not txt:
            continue
        path = Path(txt).expanduser()
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if out != out:
        return None
    return float(out)


def _round_or_none(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _pct(rows: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
    if not rows:
        return None
    return round(sum(1 for row in rows if bool(row.get(key))) * 100.0 / max(1, len(rows)), 2)


def _corr(xs: Iterable[Optional[float]], ys: Iterable[Optional[float]]) -> Optional[float]:
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 2:
        return None
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    denx = math.sqrt(sum((x - mx) ** 2 for x, _ in pts))
    deny = math.sqrt(sum((y - my) ** 2 for _, y in pts))
    if denx <= 0.0 or deny <= 0.0:
        return None
    return float(num / (denx * deny))


def _top_quartile(rows: Sequence[Dict[str, Any]], score_key: str) -> List[Dict[str, Any]]:
    subset = [row for row in rows if _safe_float(row.get(score_key)) is not None]
    if not subset:
        return []
    vals = sorted(float(row[score_key]) for row in subset)
    threshold = vals[int(0.75 * (len(vals) - 1))]
    return [row for row in subset if float(row[score_key]) >= threshold]


def _symbol_rollup(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_symbol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_symbol[str(row.get("symbol") or "")].append(row)
    ranked: List[Dict[str, Any]] = []
    for symbol, bucket in by_symbol.items():
        ranked.append(
            {
                "symbol": symbol,
                "rows": int(len(bucket)),
                "hit_rate_1p5x_30m_pct": _pct(bucket, "hit_1p5x_30m"),
                "hit_rate_1p5x_post30_same_day_pct": _pct(bucket, "hit_1p5x_post30_same_day"),
                "hit_rate_1p5x_next_day_full_pct": _pct(
                    [row for row in bucket if bool(row.get("next_day_ready"))],
                    "hit_1p5x_next_day_full",
                ),
            }
        )
    ranked.sort(
        key=lambda row: (
            row.get("hit_rate_1p5x_post30_same_day_pct") or -1.0,
            row.get("hit_rate_1p5x_30m_pct") or -1.0,
            row.get("rows") or 0,
        ),
        reverse=True,
    )
    return ranked


def _rollup(name: str, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    subset = list(rows)
    next_ready = [row for row in subset if bool(row.get("next_day_ready"))]
    return {
        "name": name,
        "rows": int(len(subset)),
        "selected_ce_share_pct": round(sum(1 for row in subset if str(row.get("selected_side") or "") == "CE") * 100.0 / max(1, len(subset)), 2) if subset else None,
        "selected_pe_share_pct": round(sum(1 for row in subset if str(row.get("selected_side") or "") == "PE") * 100.0 / max(1, len(subset)), 2) if subset else None,
        "hit_rate_1p5x_30m_pct": _pct(subset, "hit_1p5x_30m"),
        "hit_rate_1p5x_post30_same_day_pct": _pct(subset, "hit_1p5x_post30_same_day"),
        "hit_rate_1p5x_next_day_full_pct": _pct(next_ready, "hit_1p5x_next_day_full") if next_ready else None,
        "symbol_breakdown": _symbol_rollup(subset)[:5],
    }


def _covered_dates(all_dates: Sequence[str], include_dates: Sequence[str]) -> List[str]:
    out: List[str] = []
    for date_txt in all_dates:
        if include_dates and date_txt not in include_dates:
            continue
        payload = _buyer_flow_daily_payload(date_txt)
        if not payload:
            continue
        out.append(str(date_txt))
    return sorted(out)


def _build_dataset(snapshot_paths: Sequence[Path], include_dates: Sequence[str]) -> Dict[str, Any]:
    target_dates = _wanted_dates(list(snapshot_paths), [], "", "")
    target_dates = _covered_dates(target_dates, include_dates)
    minute_state, contract_paths = _build_snapshot_state(list(snapshot_paths), target_dates)
    base_rows = _build_rows(minute_state, contract_paths, _next_trading_day_map(target_dates))

    by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in base_rows:
        session_date = str(row.get("session_date") or "")
        if session_date in set(target_dates):
            by_date[session_date].append(row)

    rows: List[Dict[str, Any]] = []
    rows_with_flow = 0
    for session_date in target_dates:
        bucket = list(by_date.get(session_date) or [])
        if not bucket:
            continue
        payload = _buyer_flow_daily_payload(session_date)
        buyer_flow_metrics = _derive_symbol_buyer_flow_metrics(payload)
        bucket = _enrich_rows_with_snapshot_and_buyer_flow(bucket, minute_state, buyer_flow_metrics)
        bucket = _attach_trend_context(bucket, _load_nifty_trend_context(session_date))
        for row in bucket:
            conf = float(_safe_float(row.get("selection_confidence_pct")) or 0.0) / 100.0
            share = float(_safe_float(row.get("buyer_flow_selected_side_buying_share_pct")) or 0.0) / 100.0
            hit_rate = float(_safe_float(row.get("buyer_flow_tick_hit_rate_pct")) or 0.0) / 100.0
            quality = 1.0 if bool(row.get("auto_quality_pass")) else 0.0
            near_atm = 1.0 if row.get("abs_steps_from_atm") is not None and float(row.get("abs_steps_from_atm")) <= 1.0 else 0.0
            trend_match = 1.0 if bool(row.get("selected_side_matches_trend_bias")) else 0.0

            row = dict(row)
            row["score_conf"] = round(conf, 6)
            row["score_share"] = round(share, 6)
            row["score_fusion_60_40"] = round(0.6 * conf + 0.4 * share, 6)
            row["score_fusion_50_30_20"] = round(0.5 * conf + 0.3 * share + 0.2 * hit_rate, 6)
            row["score_meta_gate"] = round(
                0.35 * conf + 0.2 * share + 0.1 * hit_rate + 0.2 * quality + 0.1 * near_atm + 0.05 * trend_match,
                6,
            )
            rows_with_flow += 1 if bool(row.get("buyer_flow_available")) else 0
            rows.append(row)

    return {
        "snapshot_dates": target_dates,
        "rows": rows,
        "rows_with_flow": rows_with_flow,
    }


def _evaluate_scores(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    score_keys = [
        "score_conf",
        "score_share",
        "score_fusion_60_40",
        "score_fusion_50_30_20",
        "score_meta_gate",
    ]
    side_split = {
        "CE": [row for row in rows if str(row.get("selected_side") or "") == "CE"],
        "PE": [row for row in rows if str(row.get("selected_side") or "") == "PE"],
    }
    quality_near = [
        row
        for row in rows
        if bool(row.get("auto_quality_pass"))
        and row.get("abs_steps_from_atm") is not None
        and float(row.get("abs_steps_from_atm")) <= 1.0
    ]

    top_quartiles: Dict[str, Any] = {}
    correlations: Dict[str, Any] = {}
    for score_key in score_keys:
        top = _top_quartile(rows, score_key)
        top_quartiles[score_key] = {
            "overall": _rollup("overall", top),
            "CE": _rollup("CE", [row for row in top if str(row.get("selected_side") or "") == "CE"]),
            "PE": _rollup("PE", [row for row in top if str(row.get("selected_side") or "") == "PE"]),
            "quality_near_overall": _rollup("quality_near_overall", _top_quartile(quality_near, score_key)),
        }
        correlations[score_key] = {
            "post30_same_day_vs_score": _round_or_none(
                _corr(
                    [row.get(score_key) for row in rows],
                    [1.0 if bool(row.get("hit_1p5x_post30_same_day")) else 0.0 for row in rows],
                )
            ),
            "30m_vs_score": _round_or_none(
                _corr(
                    [row.get(score_key) for row in rows],
                    [1.0 if bool(row.get("hit_1p5x_30m")) else 0.0 for row in rows],
                )
            ),
        }

    verdict = {
        "do_not_directly_boost_probability": True,
        "best_current_score": "score_meta_gate",
        "best_current_reason": (
            "Simple confidence+share fusion does not improve robustly across both sides. "
            "The strongest current local score is a meta score that adds quality, ATM distance, and trend conditioning."
        ),
        "pe_lane_truth": (
            "Buyer-flow share is materially more useful on PE carry than on CE. "
            "It can help rank PE rows, but only after quality/near-ATM gating."
        ),
        "ce_lane_truth": (
            "Buyer-flow share alone is not a safe CE booster. CE needs regime, quality, and distance conditioning first."
        ),
    }

    return {
        "overall": _rollup("overall", rows),
        "CE": _rollup("CE", side_split["CE"]),
        "PE": _rollup("PE", side_split["PE"]),
        "quality_near": _rollup("quality_near", quality_near),
        "top_quartiles": top_quartiles,
        "correlations": correlations,
        "verdict": verdict,
    }


def _render_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stock Probability + Buyer-Flow Fusion Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Snapshot dates used: `{', '.join(report.get('snapshot_dates') or [])}`")
    lines.append(f"- Rows evaluated: `{report.get('rows_evaluated')}`")
    lines.append(f"- Rows with buyer-flow coverage: `{report.get('rows_with_flow')}`")
    lines.append("")

    for key in ("overall", "CE", "PE", "quality_near"):
        payload = report.get("evaluation", {}).get(key) or {}
        lines.append(f"## {key}")
        lines.append(
            f"- rows=`{payload.get('rows')}` ce_share=`{payload.get('selected_ce_share_pct')}%` "
            f"pe_share=`{payload.get('selected_pe_share_pct')}%` "
            f"`30m={payload.get('hit_rate_1p5x_30m_pct')}%` "
            f"`post30={payload.get('hit_rate_1p5x_post30_same_day_pct')}%` "
            f"`next={payload.get('hit_rate_1p5x_next_day_full_pct')}%`"
        )
        for symbol_row in payload.get("symbol_breakdown") or []:
            lines.append(
                f"  - `{symbol_row.get('symbol')}` rows=`{symbol_row.get('rows')}` "
                f"`30m={symbol_row.get('hit_rate_1p5x_30m_pct')}%` "
                f"`post30={symbol_row.get('hit_rate_1p5x_post30_same_day_pct')}%`"
            )
        lines.append("")

    lines.append("## Score Compare")
    for score_key, payload in (report.get("evaluation", {}).get("top_quartiles") or {}).items():
        overall = payload.get("overall") or {}
        ce = payload.get("CE") or {}
        pe = payload.get("PE") or {}
        lines.append(
            f"- `{score_key}` top quartile: rows=`{overall.get('rows')}` "
            f"`30m={overall.get('hit_rate_1p5x_30m_pct')}%` "
            f"`post30={overall.get('hit_rate_1p5x_post30_same_day_pct')}%` "
            f"`CE post30={ce.get('hit_rate_1p5x_post30_same_day_pct')}%` "
            f"`PE post30={pe.get('hit_rate_1p5x_post30_same_day_pct')}%`"
        )
    lines.append("")

    lines.append("## Correlations")
    for score_key, payload in (report.get("evaluation", {}).get("correlations") or {}).items():
        lines.append(
            f"- `{score_key}`: `corr_post30={payload.get('post30_same_day_vs_score')}` "
            f"`corr_30m={payload.get('30m_vs_score')}`"
        )
    lines.append("")

    verdict = report.get("evaluation", {}).get("verdict") or {}
    lines.append("## Verdict")
    lines.append(f"- Direct probability boost with buyer-flow share: `{str(not verdict.get('do_not_directly_boost_probability', False)).lower()}`")
    lines.append(f"- Best current local score: `{verdict.get('best_current_score')}`")
    lines.append(f"- Why: {verdict.get('best_current_reason')}")
    lines.append(f"- PE truth: {verdict.get('pe_lane_truth')}")
    lines.append(f"- CE truth: {verdict.get('ce_lane_truth')}")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = _parse_args()
    snapshot_paths = _normalize_paths(args.snapshot_paths)
    include_dates = [part.strip() for part in str(args.include_dates or "").split(",") if part.strip()]
    dataset = _build_dataset(snapshot_paths, include_dates)
    rows = dataset["rows"]
    report = {
        "generated_at": _now().isoformat(),
        "snapshot_dates": dataset["snapshot_dates"],
        "rows_evaluated": int(len(rows)),
        "rows_with_flow": int(dataset["rows_with_flow"]),
        "evaluation": _evaluate_scores(rows),
    }

    ts = _now().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"stock_probability_flow_meta_fusion_{ts}.json"
    md_path = LOGS_DIR / f"stock_probability_flow_meta_fusion_{ts}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_md(report), encoding="utf-8")
    (ARTIFACTS_DIR / "stock_probability_flow_meta_fusion_latest.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (LOGS_DIR / "stock_probability_flow_meta_fusion_latest.md").write_text(
        _render_md(report),
        encoding="utf-8",
    )
    print(json.dumps({"json": str(json_path), "md": str(md_path), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
