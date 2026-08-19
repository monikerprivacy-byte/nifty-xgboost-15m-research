#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


ROOT = Path(__file__).resolve().parent
DEFAULT_SNAPSHOTS = ROOT / "data" / "live_intraday_snapshots.jsonl"


def _safe_float(raw: Any) -> float | None:
    try:
        if raw is None:
            return None
        return float(raw)
    except Exception:
        return None


def _load_rows(path: Path, target_date: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ts_iso = str(row.get("ts_iso") or "").strip()
            if not ts_iso.startswith(f"{target_date}T"):
                continue
            symbol = str(row.get("symbol") or "").strip().upper()
            side = str(row.get("side") or "").strip().upper()
            if not symbol or side not in {"CE", "PE"}:
                continue
            rows.append(row)
    return rows


def _counter_top(counter: Counter[str], limit: int = 10) -> List[Dict[str, Any]]:
    return [{"key": key, "count": count} for key, count in counter.most_common(limit)]


def _num_or_default(raw: Any, default: float) -> float:
    value = _safe_float(raw)
    return value if value is not None else default


def _winner_by_timestamp(rows: Iterable[Dict[str, Any]]) -> Counter[str]:
    by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (str(row.get("ts_iso") or ""), str(row.get("symbol") or "").upper())
        by_key[key].append(row)
    winners: Counter[str] = Counter()
    for items in by_key.values():
        best = max(items, key=lambda item: (_safe_float(item.get("confidence_pct")) or -1.0))
        winners[str(best.get("side") or "").upper()] += 1
    return winners


def _latest_rows(rows: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    latest: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        latest[(str(row.get("symbol") or "").upper(), str(row.get("side") or "").upper())] = row
    return latest


def _symbol_summary(symbol: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    selected_at_unique = len({str(row.get("signal_selected_at") or "") for row in rows if row.get("signal_selected_at")})
    signal_updated_unique = len({str(row.get("signal_updated_at") or "") for row in rows if row.get("signal_updated_at")})
    entry_blocks = Counter(str(row.get("entry_block_reason") or "") for row in rows if row.get("entry_block_reason"))
    auto_gates = Counter(
        str(reason)
        for row in rows
        for reason in (row.get("auto_gate_reasons") or [])
        if str(reason or "").strip()
    )
    winners = _winner_by_timestamp(rows)
    latest = _latest_rows(rows)
    latest_pe = latest.get((symbol, "PE"), {})
    latest_ce = latest.get((symbol, "CE"), {})
    hold_rows = sum(1 for row in rows if "_HOLD" in str(row.get("contract_source") or "").upper())
    fallback_rows = sum(1 for row in rows if "FALLBACK" in str(row.get("contract_source") or "").upper())
    rows_total = max(1, sum(winners.values()))
    dominant_side, dominant_count = ("", 0)
    if winners:
        dominant_side, dominant_count = winners.most_common(1)[0]
    pair_snapshots = sum(winners.values())
    return {
        "symbol": symbol,
        "pair_snapshots": int(pair_snapshots),
        "selected_at_unique_count": int(selected_at_unique),
        "signal_updated_unique_count": int(signal_updated_unique),
        "dominant_side_counts": dict(winners),
        "dominant_side": dominant_side,
        "dominant_side_share_pct": round((float(dominant_count) / float(rows_total)) * 100.0, 2) if dominant_count else 0.0,
        "top_entry_block_reasons": _counter_top(entry_blocks, limit=5),
        "top_auto_gate_reasons": _counter_top(auto_gates, limit=8),
        "hold_contract_rows": int(hold_rows),
        "fallback_contract_rows": int(fallback_rows),
        "latest_signal_selected_at": latest_pe.get("signal_selected_at") or latest_ce.get("signal_selected_at"),
        "latest_signal_updated_at": latest_pe.get("signal_updated_at") or latest_ce.get("signal_updated_at"),
        "latest_signal_refresh_age_sec": _safe_float(
            latest_pe.get("signal_refresh_age_sec")
            if latest_pe
            else latest_ce.get("signal_refresh_age_sec")
        )
        or _safe_float(latest_pe.get("signal_age_sec") if latest_pe else latest_ce.get("signal_age_sec")),
        "latest_signal_origin_age_sec": _safe_float(
            latest_pe.get("signal_origin_age_sec") if latest_pe else latest_ce.get("signal_origin_age_sec")
        ),
        "latest_signal_seq": int(latest_pe.get("signal_seq") or latest_ce.get("signal_seq") or 0),
        "latest_confidence_pct": {
            "PE": _safe_float(latest_pe.get("confidence_pct")),
            "CE": _safe_float(latest_ce.get("confidence_pct")),
        },
        "latest_allowed": {
            "PE": bool(latest_pe.get("is_allowed", False)),
            "CE": bool(latest_ce.get("is_allowed", False)),
        },
        "latest_contract_source": {
            "PE": str(latest_pe.get("contract_source") or ""),
            "CE": str(latest_ce.get("contract_source") or ""),
        },
        "latest_entry_block_reason": str(latest_pe.get("entry_block_reason") or latest_ce.get("entry_block_reason") or ""),
    }


def build_report(rows: List[Dict[str, Any]], target_date: str) -> Dict[str, Any]:
    by_symbol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    global_entry_blocks: Counter[str] = Counter()
    global_auto_gates: Counter[str] = Counter()

    for row in rows:
        symbol = str(row.get("symbol") or "").strip().upper()
        by_symbol[symbol].append(row)
        block = str(row.get("entry_block_reason") or "").strip()
        if block:
            global_entry_blocks[block] += 1
        for reason in (row.get("auto_gate_reasons") or []):
            reason_text = str(reason or "").strip()
            if reason_text:
                global_auto_gates[reason_text] += 1

    symbols = sorted(by_symbol.keys())
    summaries = [_symbol_summary(symbol, by_symbol[symbol]) for symbol in symbols]
    bias_stuck_candidates = [
        {
            "symbol": item["symbol"],
            "dominant_side": item["dominant_side"],
            "dominant_side_share_pct": item["dominant_side_share_pct"],
            "selected_at_unique_count": item["selected_at_unique_count"],
            "latest_signal_origin_age_sec": item["latest_signal_origin_age_sec"],
            "latest_signal_selected_at": item["latest_signal_selected_at"],
        }
        for item in summaries
        if item["pair_snapshots"] >= 10
        and item["selected_at_unique_count"] <= 4
        and item["dominant_side_share_pct"] >= 80.0
    ]
    long_anchor_candidates = [
        {
            "symbol": item["symbol"],
            "latest_signal_origin_age_sec": item["latest_signal_origin_age_sec"],
            "latest_signal_refresh_age_sec": item.get("latest_signal_refresh_age_sec"),
            "latest_signal_selected_at": item["latest_signal_selected_at"],
            "latest_signal_updated_at": item["latest_signal_updated_at"],
        }
        for item in summaries
        if (item.get("latest_signal_origin_age_sec") or 0.0) >= 1800.0
    ]
    age_clash_candidates = [
        {
            "symbol": item["symbol"],
            "latest_signal_refresh_age_sec": item.get("latest_signal_refresh_age_sec"),
            "latest_signal_origin_age_sec": item.get("latest_signal_origin_age_sec"),
            "latest_signal_selected_at": item.get("latest_signal_selected_at"),
            "latest_signal_updated_at": item.get("latest_signal_updated_at"),
        }
        for item in summaries
        if _num_or_default(item.get("latest_signal_refresh_age_sec"), 999999.0) <= 5.0
        and _num_or_default(item.get("latest_signal_origin_age_sec"), 0.0) >= 1800.0
    ]
    return {
        "date": target_date,
        "snapshot_row_count": len(rows),
        "symbol_count": len(symbols),
        "symbols": symbols,
        "global_top_entry_block_reasons": _counter_top(global_entry_blocks, limit=12),
        "global_top_auto_gate_reasons": _counter_top(global_auto_gates, limit=20),
        "bias_stuck_candidates": bias_stuck_candidates,
        "long_anchor_candidates": long_anchor_candidates,
        "fresh_refresh_stale_anchor_candidates": age_clash_candidates,
        "per_symbol": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize live snapshot issue evidence for one trading date.")
    parser.add_argument("--date", required=True, help="Trading date in YYYY-MM-DD format")
    parser.add_argument("--input", default=str(DEFAULT_SNAPSHOTS), help="Path to live_intraday_snapshots.jsonl")
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()

    input_path = Path(str(args.input)).expanduser().resolve()
    rows = _load_rows(input_path, str(args.date))
    report = build_report(rows, str(args.date))
    rendered = json.dumps(report, indent=2)
    if args.output:
        output_path = Path(str(args.output)).expanduser().resolve()
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(output_path)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
