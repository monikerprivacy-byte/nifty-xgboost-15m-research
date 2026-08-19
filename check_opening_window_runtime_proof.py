#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen


DEFAULT_API_BASE = "http://127.0.0.1:8900"
OPENING_SCOPE = "opening_window_pair_truth_v1"
OPENING_LABEL = "09:15-10:30"


def _auth_header() -> str:
    user = str(os.getenv("LIVE_PANEL_AUTH_USER", "") or "").strip()
    password = str(os.getenv("LIVE_PANEL_AUTH_PASSWORD", "") or "").strip()
    if not user or not password:
        return ""
    token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def _fetch_state(api_base: str) -> Dict[str, Any]:
    headers: Dict[str, str] = {}
    auth = _auth_header()
    if auth:
        headers["Authorization"] = auth
    req = Request(f"{api_base.rstrip('/')}/api/state?compact=1", headers=headers)
    with urlopen(req, timeout=3) as resp:  # nosec B310
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else {}


def _safe_int(raw: Any, default: int = 0) -> int:
    try:
        return int(raw)
    except Exception:
        return default


def _safe_float(raw: Any) -> Optional[float]:
    try:
        if raw is None:
            return None
        return float(raw)
    except Exception:
        return None


def _top_symbol_names(items: Any) -> str:
    rows = items if isinstance(items, list) else []
    names = [
        str(item.get("symbol", "") or "").strip().upper()
        for item in rows
        if isinstance(item, dict) and str(item.get("symbol", "") or "").strip()
    ]
    return ",".join(names[:5]) if names else "-"


def _sensex_row_check(row: Optional[Dict[str, Any]]) -> Dict[str, List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []

    if not isinstance(row, dict) or not row:
        return {"errors": ["sensex_row_missing"], "warnings": warnings, "info": info}

    underlying = _safe_float(row.get("underlying"))
    strike = _safe_float(
        row.get("strike", row.get("selected_strike", row.get("adjusted_strike")))
    )
    selected_side = str(row.get("selected_side", row.get("bias", "")) or "").strip().upper()
    underlying_source = str(row.get("underlying_source", "") or "").strip().upper()
    contract_source = str(row.get("contract_source", "") or "").strip().upper()
    truth_tier = str(row.get("source_alignment_truth_tier", "") or "").strip().upper()

    info.append(f"sensex_selected_side={selected_side or '-'}")
    info.append(f"sensex_underlying_source={underlying_source or '-'}")
    info.append(f"sensex_contract_source={contract_source or '-'}")
    info.append(f"sensex_truth_tier={truth_tier or '-'}")

    if underlying is None:
        errors.append("sensex_underlying_missing")
    else:
        info.append(f"sensex_underlying={round(underlying, 2)}")
        if underlying < 10000.0:
            errors.append(f"sensex_underlying_too_low:{round(underlying, 2)}")

    if strike is None:
        warnings.append("sensex_strike_missing")
    else:
        info.append(f"sensex_strike={round(strike, 2)}")
        if strike < 10000.0:
            errors.append(f"sensex_strike_too_low:{round(strike, 2)}")

    if underlying is not None and strike is not None and min(abs(underlying), abs(strike)) > 0:
        ratio = max(abs(underlying), abs(strike)) / min(abs(underlying), abs(strike))
        info.append(f"sensex_underlying_strike_ratio={round(ratio, 4)}")
        if ratio > 1.8:
            errors.append(f"sensex_underlying_strike_ratio_high:{round(ratio, 4)}")

    if truth_tier == "MIXED_PAIR":
        warnings.append("sensex_truth_tier_mixed_pair")

    return {"errors": errors, "warnings": warnings, "info": info}


def evaluate_snapshot(
    *,
    state: Dict[str, Any],
    min_samples: int,
    require_sensex: bool,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    now_dt = now_dt or datetime.now().astimezone()
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []

    panel_meta = state.get("panel_meta", {}) if isinstance(state.get("panel_meta", {}), dict) else {}
    panel_market = panel_meta.get("market", {}) if isinstance(panel_meta.get("market", {}), dict) else {}
    opening = (
        panel_market.get("opening_window_pair_truth", {})
        if isinstance(panel_market.get("opening_window_pair_truth", {}), dict)
        else {}
    )
    if not opening:
        errors.append("opening_window_pair_truth_missing")
    else:
        scope = str(opening.get("scope", "") or "").strip()
        session_date = str(opening.get("session_date", "") or "").strip()
        samples = _safe_int(opening.get("samples", 0))
        latest_rows_total = _safe_int(opening.get("latest_rows_total", 0))
        max_rows_total = _safe_int(opening.get("max_rows_total", 0))
        latest_one_sided = _safe_int(opening.get("latest_one_sided_live_rows", 0))
        max_one_sided = _safe_int(opening.get("max_one_sided_live_rows", 0))
        latest_pair_truth = _safe_int(opening.get("latest_pair_truth_fail_rows", 0))
        max_pair_truth = _safe_int(opening.get("max_pair_truth_fail_rows", 0))
        latest_source_mixed = _safe_int(opening.get("latest_source_mixed_rows", 0))
        max_source_mixed = _safe_int(opening.get("max_source_mixed_rows", 0))

        info.extend(
            [
                f"opening_scope={scope or '-'}",
                f"opening_session_date={session_date or '-'}",
                f"opening_window_label={str(opening.get('window_label', '') or '').strip() or '-'}",
                f"opening_active_now={int(bool(opening.get('active_now', False)))}",
                f"opening_window_complete={int(bool(opening.get('window_complete', False)))}",
                f"opening_samples={samples}",
                f"opening_latest_rows_total={latest_rows_total}",
                f"opening_max_rows_total={max_rows_total}",
                f"opening_latest_one_sided_live_rows={latest_one_sided}",
                f"opening_max_one_sided_live_rows={max_one_sided}",
                f"opening_latest_pair_truth_fail_rows={latest_pair_truth}",
                f"opening_max_pair_truth_fail_rows={max_pair_truth}",
                f"opening_latest_source_mixed_rows={latest_source_mixed}",
                f"opening_max_source_mixed_rows={max_source_mixed}",
                "opening_top_one_sided_symbols="
                + _top_symbol_names(opening.get("top_one_sided_symbols")),
                "opening_top_pair_truth_symbols="
                + _top_symbol_names(opening.get("top_pair_truth_symbols")),
                "opening_top_source_mixed_symbols="
                + _top_symbol_names(opening.get("top_source_mixed_symbols")),
            ]
        )

        if scope != OPENING_SCOPE:
            errors.append(f"opening_scope_unexpected:{scope or '-'}")
        if str(opening.get("window_label", "") or "").strip() != OPENING_LABEL:
            warnings.append(
                "opening_window_label_unexpected:"
                + str(opening.get("window_label", "") or "").strip()
            )
        if session_date != now_dt.date().isoformat():
            errors.append(f"opening_session_date_mismatch:{session_date or '-'}")
        if samples < max(1, int(min_samples)):
            errors.append(f"opening_samples_below_min:{samples}/{max(1, int(min_samples))}")
        if max_rows_total <= 0:
            errors.append("opening_rows_missing")
        if max_one_sided > 0:
            warnings.append(f"opening_one_sided_live_rows_seen:{max_one_sided}")
        if max_pair_truth > 0:
            warnings.append(f"opening_pair_truth_fail_rows_seen:{max_pair_truth}")
        if max_source_mixed > 0:
            warnings.append(f"opening_source_mixed_rows_seen:{max_source_mixed}")

    if require_sensex:
        market = state.get("market", {}) if isinstance(state.get("market", {}), dict) else {}
        sensex_result = _sensex_row_check(market.get("SENSEX"))
        errors.extend(sensex_result["errors"])
        warnings.extend(sensex_result["warnings"])
        info.extend(sensex_result["info"])

    return {"errors": errors, "warnings": warnings, "info": info}


def evaluate(
    *,
    api_base: str,
    min_samples: int,
    wait_sec: int,
    poll_sec: float,
    require_sensex: bool,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []
    attempts = 0
    deadline = time.time() + max(0, int(wait_sec))
    last_result: Dict[str, Any] = {"errors": ["opening_window_state_unavailable"], "warnings": [], "info": []}
    fetch_error: Optional[str] = None

    while True:
        attempts += 1
        try:
            state = _fetch_state(api_base)
            fetch_error = None
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            fetch_error = f"api_state_unreachable:{type(exc).__name__}:{exc}"
            last_result = {"errors": [fetch_error], "warnings": [], "info": []}
        else:
            last_result = evaluate_snapshot(
                state=state,
                min_samples=min_samples,
                require_sensex=require_sensex,
            )
            if not last_result["errors"]:
                break

        if time.time() >= deadline:
            break
        time.sleep(max(0.1, float(poll_sec)))

    errors.extend(last_result["errors"])
    warnings.extend(last_result["warnings"])
    info.extend(last_result["info"])
    info.append(f"opening_check_attempts={attempts}")
    if fetch_error is None and attempts > 1 and not errors:
        warnings.append(f"opening_window_proof_recovered_after_retry:{attempts}")

    status = "FAIL" if errors else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    return {"status": status, "errors": errors, "warnings": warnings, "info": info}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate opening-window pair-truth accumulation and SENSEX row sanity from compact runtime state."
    )
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="Live gateway API base URL")
    parser.add_argument("--min-samples", type=int, default=1, help="Minimum required opening-window samples")
    parser.add_argument("--wait-sec", type=int, default=180, help="Max wait for proof accumulation")
    parser.add_argument("--poll-sec", type=float, default=5.0, help="Sleep between compact probes")
    parser.add_argument(
        "--skip-sensex",
        action="store_true",
        help="Skip SENSEX row sanity validation.",
    )
    args = parser.parse_args()

    result = evaluate(
        api_base=str(args.api_base),
        min_samples=max(1, int(args.min_samples)),
        wait_sec=max(0, int(args.wait_sec)),
        poll_sec=max(0.1, float(args.poll_sec)),
        require_sensex=not bool(args.skip_sensex),
    )
    print("OPENING_WINDOW_RUNTIME_PROOF")
    print(f"status: {result['status']}")
    for line in result["info"]:
        print(f"info: {line}")
    for line in result["warnings"]:
        print(f"warn: {line}")
    for line in result["errors"]:
        print(f"error: {line}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
