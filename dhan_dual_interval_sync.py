#!/usr/bin/env python3
"""
Dhan noob sync runner for multi-interval sync (default set includes 1m + 15m + 60m).

Design notes based on Dhan v2 docs:
- Intraday historical candles support 1/5/15/25/60 minute intervals.
- Per historical call date window should not exceed 90 days.
- Data is available for active instruments; expired contracts may require
  separate rolling expired-options APIs.

This runner reuses `dhan_intraday_backfill.py` and executes it once per
requested interval, then writes a consolidated sync report in logs/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent
BACKFILL_SCRIPT = ROOT / "dhan_intraday_backfill.py"
LOGS_DIR = ROOT / "logs"

ALLOWED_INTERVALS = {1, 5, 15, 25, 60}
INTERVAL_ALIASES = {
    "1": 1,
    "1m": 1,
    "1min": 1,
    "1minute": 1,
    "5": 5,
    "5m": 5,
    "5min": 5,
    "5minute": 5,
    "15": 15,
    "15m": 15,
    "15min": 15,
    "15minute": 15,
    "25": 25,
    "25m": 25,
    "25min": 25,
    "25minute": 25,
    "60": 60,
    "60m": 60,
    "60min": 60,
    "60minute": 60,
    "1h": 60,
    "1hr": 60,
    "1hour": 60,
}

MODE_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "intervals": "1,15,60",
        "max_expiries_per_symbol": 2,
        "include_monthly_expiry": True,
        "max_monthly_expiries_per_symbol": 1,
        "max_strikes_per_side": 4,
        "max_future_expiry_days": 75,
        "contract_history_lookback_days": 120,
        "max_days_per_call": 90,
        "max_retries": 2,
        "min_gap_sec": 0.05,
        "timeout_sec": 20.0,
    },
    "balanced": {
        "intervals": "1,15,60",
        "max_expiries_per_symbol": 3,
        "include_monthly_expiry": True,
        "max_monthly_expiries_per_symbol": 1,
        "max_strikes_per_side": 6,
        "max_future_expiry_days": 120,
        "contract_history_lookback_days": 120,
        "max_days_per_call": 90,
        "max_retries": 3,
        "min_gap_sec": 0.10,
        "timeout_sec": 25.0,
    },
    "deep": {
        "intervals": "1,15,60",
        "max_expiries_per_symbol": 4,
        "include_monthly_expiry": True,
        "max_monthly_expiries_per_symbol": 1,
        "max_strikes_per_side": 8,
        "max_future_expiry_days": 180,
        "contract_history_lookback_days": 150,
        "max_days_per_call": 90,
        "max_retries": 4,
        "min_gap_sec": 0.15,
        "timeout_sec": 30.0,
    },
}


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _tail_lines(text: str, n: int = 20) -> List[str]:
    lines = [str(x) for x in str(text or "").splitlines()]
    return lines[-n:] if len(lines) > n else lines


def _parse_interval_token(token: str) -> int:
    t = str(token or "").strip().lower()
    if not t:
        raise ValueError("empty interval token")
    if t not in INTERVAL_ALIASES:
        raise ValueError(
            f"unsupported interval token '{token}'. "
            "Allowed aliases: 1m,5m,15m,25m,60m,1h."
        )
    iv = int(INTERVAL_ALIASES[t])
    if iv not in ALLOWED_INTERVALS:
        raise ValueError(f"interval '{iv}' is not in allowed set {sorted(ALLOWED_INTERVALS)}")
    return iv


def _parse_intervals(raw: str) -> List[int]:
    out: List[int] = []
    seen: set[int] = set()
    for tok in str(raw or "").split(","):
        t = str(tok or "").strip()
        if not t:
            continue
        iv = _parse_interval_token(t)
        if iv in seen:
            continue
        seen.add(iv)
        out.append(iv)
    if not out:
        out = [1, 60]
    return out


def _extract_kv(stdout: str, key: str) -> str:
    pref = f"{key}="
    for line in str(stdout or "").splitlines():
        ln = str(line).strip()
        if ln.startswith(pref):
            return ln.split("=", 1)[1].strip()
    return ""


def _build_source_tag(prefix: str, interval_min: int, backfill_days: int) -> str:
    p = str(prefix or "dhan_api").strip() or "dhan_api"
    return f"{p}_{int(interval_min)}m_{int(backfill_days)}d"


def _effective_cfg(args: argparse.Namespace) -> Dict[str, Any]:
    mode = str(args.mode or "balanced").strip().lower()
    if mode not in MODE_PRESETS:
        raise ValueError(f"Unsupported mode '{mode}'. Allowed: {sorted(MODE_PRESETS.keys())}")
    preset = dict(MODE_PRESETS[mode])

    cfg: Dict[str, Any] = {
        "mode": mode,
        "backfill_days": int(args.backfill_days),
        "symbols": str(args.symbols or "").strip(),
        "client_id": str(args.client_id or "").strip(),
        "access_token": str(args.access_token or "").strip(),
        "api_base_url": str(args.api_base_url or "").strip(),
        "db_path": str(args.db_path or "").strip(),
        "source_prefix": str(args.source_prefix or "dhan_api").strip() or "dhan_api",
        "dry_run": bool(args.dry_run),
        "continue_on_error": bool(args.continue_on_error),
    }

    intervals_raw = str(args.intervals or "").strip() or str(preset["intervals"])
    cfg["intervals"] = _parse_intervals(intervals_raw)

    tunable_fields = (
        "max_expiries_per_symbol",
        "max_strikes_per_side",
        "max_future_expiry_days",
        "contract_history_lookback_days",
        "max_days_per_call",
        "max_retries",
        "min_gap_sec",
        "timeout_sec",
    )
    for field in tunable_fields:
        explicit = getattr(args, field)
        if explicit is None:
            cfg[field] = preset[field]
        else:
            cfg[field] = explicit

    cfg["max_expiries_per_symbol"] = int(cfg["max_expiries_per_symbol"])
    cfg["max_strikes_per_side"] = int(cfg["max_strikes_per_side"])
    cfg["max_future_expiry_days"] = int(cfg["max_future_expiry_days"])
    cfg["contract_history_lookback_days"] = int(cfg["contract_history_lookback_days"])
    cfg["max_days_per_call"] = int(cfg["max_days_per_call"])
    cfg["max_retries"] = int(cfg["max_retries"])
    cfg["min_gap_sec"] = float(cfg["min_gap_sec"])
    cfg["timeout_sec"] = float(cfg["timeout_sec"])
    if args.include_monthly_expiry is None:
        cfg["include_monthly_expiry"] = bool(preset.get("include_monthly_expiry", True))
    else:
        cfg["include_monthly_expiry"] = bool(args.include_monthly_expiry)
    if args.max_monthly_expiries_per_symbol is None:
        cfg["max_monthly_expiries_per_symbol"] = int(preset.get("max_monthly_expiries_per_symbol", 1))
    else:
        cfg["max_monthly_expiries_per_symbol"] = int(args.max_monthly_expiries_per_symbol)
    return cfg


def _run_interval(cfg: Dict[str, Any], interval_min: int) -> Dict[str, Any]:
    if not BACKFILL_SCRIPT.exists():
        return {
            "interval_min": int(interval_min),
            "ok": False,
            "error": f"missing backfill script: {BACKFILL_SCRIPT}",
        }

    source_tag = _build_source_tag(str(cfg["source_prefix"]), interval_min, int(cfg["backfill_days"]))
    cmd: List[str] = [
        sys.executable,
        str(BACKFILL_SCRIPT),
        "--backfill-days",
        str(int(cfg["backfill_days"])),
        "--interval",
        str(int(interval_min)),
        "--max-expiries-per-symbol",
        str(int(cfg["max_expiries_per_symbol"])),
        "--max-monthly-expiries-per-symbol",
        str(int(cfg["max_monthly_expiries_per_symbol"])),
        "--max-strikes-per-side",
        str(int(cfg["max_strikes_per_side"])),
        "--max-future-expiry-days",
        str(int(cfg["max_future_expiry_days"])),
        "--contract-history-lookback-days",
        str(int(cfg["contract_history_lookback_days"])),
        "--max-days-per-call",
        str(int(cfg["max_days_per_call"])),
        "--max-retries",
        str(int(cfg["max_retries"])),
        "--min-gap-sec",
        str(float(cfg["min_gap_sec"])),
        "--timeout-sec",
        str(float(cfg["timeout_sec"])),
        "--source-tag",
        source_tag,
    ]
    cmd.append("--include-monthly-expiry" if bool(cfg["include_monthly_expiry"]) else "--no-include-monthly-expiry")

    symbols_csv = str(cfg["symbols"] or "").strip()
    if symbols_csv:
        cmd.extend(["--symbols", symbols_csv])
    client_id = str(cfg["client_id"] or "").strip()
    if client_id:
        cmd.extend(["--client-id", client_id])
    access_token = str(cfg["access_token"] or "").strip()
    if access_token:
        cmd.extend(["--access-token", access_token])
    api_base_url = str(cfg["api_base_url"] or "").strip()
    if api_base_url:
        cmd.extend(["--api-base-url", api_base_url])
    db_path = str(cfg["db_path"] or "").strip()
    if db_path:
        cmd.extend(["--db-path", db_path])
    if bool(cfg["dry_run"]):
        cmd.append("--dry-run")

    started = _now_iso()
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    out_lines: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        out_lines.append(str(line))
        print(str(line), end="", flush=True)
    proc.wait()
    finished = _now_iso()
    stdout = "".join(out_lines)
    stderr = ""

    rows_upserted = 0
    rows_raw = _extract_kv(stdout, "ROWS_UPSERTED")
    if rows_raw:
        try:
            rows_upserted = int(float(rows_raw))
        except Exception:
            rows_upserted = 0

    summary_json = _extract_kv(stdout, "SUMMARY_JSON")
    latest_json = _extract_kv(stdout, "LATEST_JSON")
    ok = int(proc.returncode) == 0
    return {
        "interval_min": int(interval_min),
        "source_tag": source_tag,
        "started_at": started,
        "finished_at": finished,
        "ok": bool(ok),
        "return_code": int(proc.returncode),
        "rows_upserted": int(rows_upserted),
        "summary_json": summary_json,
        "latest_json": latest_json,
        "cmd": cmd,
        "stdout_tail": _tail_lines(stdout, n=20),
        "stderr_tail": _tail_lines(stderr, n=20),
        "error": None if ok else f"interval {interval_min} failed with return code {proc.returncode}",
    }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run Dhan intraday sync across multiple intervals (mode presets include 1m+15m+60m)."
    )
    ap.add_argument("--mode", type=str, default="balanced", choices=sorted(MODE_PRESETS.keys()))
    ap.add_argument("--backfill-days", type=int, default=90)
    ap.add_argument(
        "--intervals",
        type=str,
        default="",
        help="CSV: 1,5,15,25,60 or aliases like 1m,1h. Empty => mode default.",
    )
    ap.add_argument("--symbols", type=str, default="", help="CSV symbols. Empty => use live config symbols.")
    ap.add_argument("--max-expiries-per-symbol", type=int, default=None)
    ap.add_argument(
        "--include-monthly-expiry",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force include/disable monthly expiry contracts in selection.",
    )
    ap.add_argument("--max-monthly-expiries-per-symbol", type=int, default=None)
    ap.add_argument("--max-strikes-per-side", type=int, default=None)
    ap.add_argument("--max-future-expiry-days", type=int, default=None)
    ap.add_argument("--contract-history-lookback-days", type=int, default=None)
    ap.add_argument("--max-days-per-call", type=int, default=None)
    ap.add_argument("--max-retries", type=int, default=None)
    ap.add_argument("--min-gap-sec", type=float, default=None)
    ap.add_argument("--timeout-sec", type=float, default=None)
    ap.add_argument("--source-prefix", type=str, default="dhan_api")
    ap.add_argument("--client-id", type=str, default="")
    ap.add_argument("--access-token", type=str, default="")
    ap.add_argument("--api-base-url", type=str, default="")
    ap.add_argument("--db-path", type=str, default="")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main() -> int:
    args = _build_parser().parse_args()
    cfg = _effective_cfg(args)
    intervals = list(cfg["intervals"])

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()
    results: List[Dict[str, Any]] = []

    for iv in intervals:
        res = _run_interval(cfg, iv)
        results.append(res)
        status = "OK" if bool(res.get("ok")) else "FAIL"
        print(
            f"[{status}] interval={iv}m "
            f"rows_upserted={int(res.get('rows_upserted', 0))} "
            f"summary={res.get('summary_json') or '-'}"
        )
        if (not bool(res.get("ok"))) and (not bool(cfg["continue_on_error"])):
            break

    overall_ok = bool(results) and all(bool(r.get("ok")) for r in results)
    payload = {
        "generated_at": _now_iso(),
        "mode": "dhan_dual_interval_sync",
        "args": {
            "sync_mode": str(cfg["mode"]),
            "backfill_days": int(cfg["backfill_days"]),
            "intervals_requested": [int(x) for x in intervals],
            "symbols": str(cfg["symbols"] or ""),
            "max_expiries_per_symbol": int(cfg["max_expiries_per_symbol"]),
            "include_monthly_expiry": bool(cfg["include_monthly_expiry"]),
            "max_monthly_expiries_per_symbol": int(cfg["max_monthly_expiries_per_symbol"]),
            "max_strikes_per_side": int(cfg["max_strikes_per_side"]),
            "max_future_expiry_days": int(cfg["max_future_expiry_days"]),
            "contract_history_lookback_days": int(cfg["contract_history_lookback_days"]),
            "max_days_per_call": int(cfg["max_days_per_call"]),
            "max_retries": int(cfg["max_retries"]),
            "min_gap_sec": float(cfg["min_gap_sec"]),
            "timeout_sec": float(cfg["timeout_sec"]),
            "source_prefix": str(cfg["source_prefix"] or ""),
            "dry_run": bool(cfg["dry_run"]),
            "continue_on_error": bool(cfg["continue_on_error"]),
        },
        "result": {
            "overall_ok": bool(overall_ok),
            "intervals_total": int(len(results)),
            "intervals_ok": int(sum(1 for r in results if bool(r.get("ok")))),
            "rows_upserted_total": int(sum(int(r.get("rows_upserted", 0) or 0) for r in results)),
        },
        "interval_runs": results,
    }

    out_json = LOGS_DIR / f"dhan_dual_interval_sync_{ts}.json"
    latest_json = LOGS_DIR / "dhan_dual_interval_sync_latest.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"REPORT_JSON={out_json}")
    print(f"LATEST_JSON={latest_json}")
    print(f"OVERALL_OK={int(overall_ok)}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
