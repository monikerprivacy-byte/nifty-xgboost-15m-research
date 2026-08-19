from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

from utils.live_dump_reader import load_session_rows


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "live_intraday_snapshots.jsonl"


@dataclass(frozen=True)
class SnapshotKey:
    symbol: str
    option_type: str
    strike: float
    expiry_date: str
    signal_seq: int


def _safe_float(raw: Any) -> float | None:
    try:
        val = float(raw)
    except Exception:
        return None
    return val


def _load_latest_rows(rows: Iterable[dict[str, Any]], session_date: str) -> list[dict[str, Any]]:
    latest: dict[SnapshotKey, dict[str, Any]] = {}
    for row in rows:
        ts_iso = str(row.get("ts_iso", "") or "")
        if not ts_iso.startswith(session_date):
            continue
        symbol = str(row.get("symbol", "") or "").strip().upper()
        option_type = str(row.get("option_type") or row.get("side") or "").strip().upper()
        expiry_date = str(row.get("expiry_date", "") or "").strip()
        strike = _safe_float(row.get("strike"))
        seq = row.get("signal_seq")
        if not symbol or option_type not in {"CE", "PE"} or not expiry_date or strike is None or seq is None:
            continue
        key = SnapshotKey(
            symbol=symbol,
            option_type=option_type,
            strike=float(strike),
            expiry_date=expiry_date,
            signal_seq=int(seq),
        )
        prev = latest.get(key)
        if prev is None or str(row.get("ts_iso", "") or "") >= str(prev.get("ts_iso", "") or ""):
            latest[key] = row
    return list(latest.values())


def _norm_reason(raw: Any) -> str:
    txt = str(raw or "").strip()
    return txt or "unknown"


def _counter_to_sorted(counter: Counter[str]) -> list[dict[str, Any]]:
    return [
        {"key": key, "count": int(count)}
        for key, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    ]


def _nested_counter_to_sorted(counter_map: dict[str, Counter[str]]) -> dict[str, list[dict[str, Any]]]:
    return {key: _counter_to_sorted(counter) for key, counter in sorted(counter_map.items())}


def _iter_reasons(values: Iterable[Any]) -> Iterable[str]:
    for raw in values:
        txt = str(raw or "").strip()
        if txt:
            yield txt


def analyze(path: Path | None, session_date: str) -> dict[str, Any]:
    source, session_rows = load_session_rows(session_date, explicit_input=path, root=ROOT)
    rows = _load_latest_rows(session_rows, session_date)
    summary: dict[str, Any] = {
        "session_date": session_date,
        "input_path": source.path,
        "input_kind": source.kind,
        "input_auto_resolved": bool(source.auto_resolved),
        "rows": int(len(rows)),
        "allowed_count": 0,
        "blocked_count": 0,
        "allowed_rate_pct": 0.0,
        "entry_block_reason_histogram": [],
        "auto_gate_reason_histogram": [],
        "atm_corr_gate_reason_histogram": [],
        "threshold_fail_histogram": [],
        "symbols": {},
        "key_findings": [],
    }
    if not rows:
        summary["key_findings"].append("no_session_rows")
        return summary

    block_counter: Counter[str] = Counter()
    auto_reason_counter: Counter[str] = Counter()
    atm_reason_counter: Counter[str] = Counter()
    threshold_fail_counter: Counter[str] = Counter()
    symbol_block_counter: dict[str, Counter[str]] = defaultdict(Counter)
    symbol_threshold_counter: dict[str, Counter[str]] = defaultdict(Counter)
    symbol_allow_counter: Counter[str] = Counter()
    symbol_total_counter: Counter[str] = Counter()

    for row in rows:
        symbol = str(row.get("symbol", "") or "").strip().upper() or "UNKNOWN"
        allowed = bool(row.get("is_allowed", False))
        symbol_total_counter[symbol] += 1
        if allowed:
            summary["allowed_count"] += 1
            symbol_allow_counter[symbol] += 1
        else:
            summary["blocked_count"] += 1
            reason = _norm_reason(row.get("entry_block_reason"))
            block_counter[reason] += 1
            symbol_block_counter[symbol][reason] += 1

        for reason in _iter_reasons(row.get("auto_gate_reasons") or []):
            auto_reason_counter[reason] += 1
        for reason in _iter_reasons(row.get("atm_corr_gate_reasons") or []):
            atm_reason_counter[reason] += 1

        breakdown = row.get("threshold_pass_breakdown") or {}
        if isinstance(breakdown, dict):
            for key, passed in breakdown.items():
                if not bool(passed):
                    threshold_fail_counter[str(key)] += 1
                    symbol_threshold_counter[symbol][str(key)] += 1

    total = max(1, int(len(rows)))
    summary["allowed_rate_pct"] = round((100.0 * summary["allowed_count"]) / total, 2)
    summary["entry_block_reason_histogram"] = _counter_to_sorted(block_counter)
    summary["auto_gate_reason_histogram"] = _counter_to_sorted(auto_reason_counter)
    summary["atm_corr_gate_reason_histogram"] = _counter_to_sorted(atm_reason_counter)
    summary["threshold_fail_histogram"] = _counter_to_sorted(threshold_fail_counter)

    per_symbol: dict[str, Any] = {}
    for symbol in sorted(symbol_total_counter):
        n = int(symbol_total_counter[symbol])
        allowed_n = int(symbol_allow_counter[symbol])
        per_symbol[symbol] = {
            "rows": n,
            "allowed_count": allowed_n,
            "allowed_rate_pct": round((100.0 * allowed_n) / max(1, n), 2),
            "entry_block_reason_histogram": _counter_to_sorted(symbol_block_counter.get(symbol, Counter())),
            "threshold_fail_histogram": _counter_to_sorted(symbol_threshold_counter.get(symbol, Counter())),
        }
    summary["symbols"] = per_symbol

    if summary["allowed_count"] == 0:
        summary["key_findings"].append("allowed_count_zero")
    top_block = summary["entry_block_reason_histogram"][0]["key"] if summary["entry_block_reason_histogram"] else ""
    if top_block:
        summary["key_findings"].append(f"top_block_reason={top_block}")
    top_fail = summary["threshold_fail_histogram"][0]["key"] if summary["threshold_fail_histogram"] else ""
    if top_fail:
        summary["key_findings"].append(f"top_threshold_fail={top_fail}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a post-close gate-starvation histogram from live snapshot/dump rows.")
    ap.add_argument("--input", default="", help="Optional snapshot/dump/parquet path. Empty auto-resolves by session date.")
    ap.add_argument("--date", required=True, help="Session date YYYY-MM-DD")
    ap.add_argument("--json-out", default="", help="Optional output json path.")
    args = ap.parse_args()

    input_path = Path(args.input).expanduser().resolve() if str(args.input or "").strip() else None
    result = analyze(input_path, args.date)
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
