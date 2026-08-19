#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parent
DEFAULT_LOG = ROOT / "logs" / "shadow_intraday_index_15m_predictions.jsonl"


def _to_float(raw: Any) -> float | None:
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
            ts = str(row.get("ts") or row.get("timestamp") or "").strip()
            if target_date not in ts:
                continue
            rows.append(row)
    return rows


def build_report(rows: List[Dict[str, Any]], target_date: str) -> Dict[str, Any]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        symbol = str(row.get("symbol") or "").strip().upper()
        challenger = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
        side = str(challenger.get("option_type") or row.get("option_type") or "").strip().upper()
        if not symbol or side not in {"CE", "PE"}:
            continue
        grouped[(symbol, side)].append(row)

    per_slot: List[Dict[str, Any]] = []
    frozen_candidates: List[Dict[str, Any]] = []
    for (symbol, side), items in sorted(grouped.items()):
        strikes = set()
        prices = set()
        confs = set()
        allowed_values = set()
        first_sample: Dict[str, Any] = {}
        latest_sample: Dict[str, Any] = {}
        prev_tuple: Tuple[Any, ...] | None = None
        value_change_count = 0
        first_ts = ""
        last_ts = ""
        latest_segment = ""
        latest_run_type = ""
        latest_expiry = ""
        for row in items:
            ts = str(row.get("ts") or row.get("timestamp") or "")
            challenger = row.get("challenger") if isinstance(row.get("challenger"), dict) else {}
            strike = _to_float(challenger.get("strike") or row.get("strike"))
            price = _to_float(challenger.get("current_price") or row.get("current_price"))
            conf = _to_float(challenger.get("confidence_pct"))
            allowed = challenger.get("is_trade_allowed")
            if strike is not None:
                strikes.add(round(float(strike), 4))
            if price is not None:
                prices.add(round(float(price), 4))
            if conf is not None:
                confs.add(round(float(conf), 6))
            allowed_values.add(bool(allowed))
            current_sample = {
                "strike": strike,
                "current_price": price,
                "confidence_pct": conf,
                "is_trade_allowed": bool(allowed),
                "selected_expiry": str(challenger.get("selected_expiry") or ""),
            }
            if not first_sample:
                first_sample = dict(current_sample)
            latest_sample = dict(current_sample)
            current_tuple = (
                current_sample["strike"],
                current_sample["current_price"],
                current_sample["confidence_pct"],
                current_sample["is_trade_allowed"],
                current_sample["selected_expiry"],
            )
            if prev_tuple is not None and current_tuple != prev_tuple:
                value_change_count += 1
            prev_tuple = current_tuple
            if not first_ts:
                first_ts = ts
            last_ts = ts
            latest_segment = str(challenger.get("segment_key") or "")
            latest_run_type = str(challenger.get("run_type") or "")
            latest_expiry = str(challenger.get("selected_expiry") or "")
        slot = {
            "symbol": symbol,
            "side": side,
            "samples": len(items),
            "unique_strikes": len(strikes),
            "unique_prices": len(prices),
            "unique_confidences": len(confs),
            "unique_allowed_states": len(allowed_values),
            "first_ts": first_ts,
            "last_ts": last_ts,
            "latest_segment_key": latest_segment,
            "latest_run_type": latest_run_type,
            "latest_selected_expiry": latest_expiry,
            "value_change_count": int(value_change_count),
            "first_sample": first_sample,
            "latest_sample": latest_sample,
        }
        per_slot.append(slot)
        if (
            len(items) >= 20
            and len(strikes) <= 1
            and len(prices) <= 1
            and len(confs) <= 1
            and len(allowed_values) <= 1
            and value_change_count == 0
        ):
            frozen_candidates.append(slot)

    return {
        "date": target_date,
        "row_count": len(rows),
        "slot_count": len(per_slot),
        "frozen_candidates": frozen_candidates,
        "per_slot": per_slot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze shadow prediction log for frozen / stuck slots.")
    parser.add_argument("--date", required=True, help="Date string, e.g. 2026-03-16")
    parser.add_argument("--input", default=str(DEFAULT_LOG), help="Path to shadow prediction JSONL log")
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()

    rows = _load_rows(Path(str(args.input)).expanduser().resolve(), str(args.date))
    report = build_report(rows, str(args.date))
    rendered = json.dumps(report, indent=2)
    if args.output:
        out = Path(str(args.output)).expanduser().resolve()
        out.write_text(rendered + "\n", encoding="utf-8")
        print(out)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
