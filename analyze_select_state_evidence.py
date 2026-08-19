#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")
DEFAULT_CAPTURE = ROOT / "logs" / "live_panel_error_capture_latest.json"


def _safe_float(raw: Any) -> float | None:
    try:
        if raw is None:
            return None
        return float(raw)
    except Exception:
        return None


def _safe_int(raw: Any) -> int:
    try:
        return int(raw)
    except Exception:
        return 0


def _selection_status(row: Dict[str, Any]) -> str:
    raw = str(row.get("selection_status") or row.get("switch_reason") or "").strip().strip("|")
    refresh_count = _safe_int(row.get("same_contract_refresh_count"))
    anchor_age = _safe_float(row.get("signal_anchor_age_sec"))
    if anchor_age is None:
        anchor_age = _safe_float(row.get("signal_origin_age_sec"))
    parts: List[str] = []
    seen: set[str] = set()
    for token in raw.split("|"):
        token = token.strip()
        if token and token not in seen:
            seen.add(token)
            parts.append(token)
    if refresh_count > 0 and ("REFRESH" in raw.upper() or raw.upper() == "HOLD"):
        token = f"R#{refresh_count}"
        if token not in seen:
            parts.append(token)
            seen.add(token)
    if anchor_age is not None and anchor_age >= 300.0:
        token = f"A{int(round(anchor_age))}s"
        if token not in seen:
            parts.append(token)
    return "|".join(parts)


def build_report(path: Path) -> Dict[str, Any]:
    capture = json.loads(path.read_text(encoding="utf-8"))
    latest = capture.get("latest") or {}
    state = latest.get("api_state_compact") or {}
    market = state.get("market") or {}
    rows: List[Dict[str, Any]] = []
    issue_counter: Counter[str] = Counter()

    for symbol in sorted(market):
        row = market.get(symbol)
        if not isinstance(row, dict):
            continue
        status = _selection_status(row)
        refresh_count = _safe_int(row.get("same_contract_refresh_count"))
        anchor_age = _safe_float(row.get("signal_anchor_age_sec"))
        if anchor_age is None:
            anchor_age = _safe_float(row.get("signal_origin_age_sec"))
        selected_side = str(row.get("selected_side") or row.get("bias") or "").strip().upper()
        issues: List[str] = []
        raw_switch = str(row.get("switch_reason") or "").strip()
        if not str(row.get("selected_side") or "").strip():
            issues.append("selected_side_missing")
        if refresh_count >= 10:
            issues.append("same_contract_refresh_high")
        if anchor_age is not None and anchor_age >= 1800.0:
            issues.append("anchor_stale")
        if raw_switch.upper() == "REFRESH":
            issues.append("generic_refresh_label")
        if "allowed_sync_lost" in raw_switch:
            issues.append("sync_guard_in_select")
        if "index_contract_drift" in raw_switch:
            issues.append("drift_guard_in_select")
        if "low_liquidity" in raw_switch:
            issues.append("liquidity_guard_in_select")
        for issue in issues:
            issue_counter[issue] += 1
        rows.append(
            {
                "symbol": symbol,
                "selected_side": selected_side,
                "selection_status": status,
                "switch_reason": raw_switch,
                "same_contract_refresh_count": refresh_count,
                "signal_refresh_age_sec": _safe_float(row.get("signal_refresh_age_sec", row.get("signal_age_sec"))),
                "signal_anchor_age_sec": anchor_age,
                "trade": row.get("trade"),
                "entry_block_reason": row.get("entry_block_reason"),
                "contract_source": row.get("contract_source"),
                "issues": issues,
            }
        )

    return {
        "generated_at": datetime.now(tz=IST).isoformat(),
        "capture_path": str(path),
        "state_ts": state.get("ts"),
        "row_count": len(rows),
        "issue_counts": dict(issue_counter),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize current Select-column state and issues from live panel capture.")
    parser.add_argument("--input", default=str(DEFAULT_CAPTURE), help="Path to live_panel_error_capture JSON")
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()

    report = build_report(Path(str(args.input)).expanduser().resolve())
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
