#!/usr/bin/env python3
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import duckdb

from settings import NSE_HOLIDAYS


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
STATE_PATH = LOG_DIR / "shadow_startup_bootstrap_state.json"
SAFE_BACKFILL_SCRIPT = ROOT / "run_safe_recent_shadow_live_backfill.sh"
START_SCRIPT = ROOT / "run_live_shadow_mode.sh"
CHECK_RUNTIME_SCRIPT = ROOT / "check_runtime_readiness.py"
VENV_PY = ROOT / "venv" / "bin" / "python"
PRIMARY_DB = ROOT / "data" / "nifty_options_master.duckdb"
RESEARCH_1M_DB = ROOT / "data" / "backfill_stage" / "nifty_options_master.research_1m.duckdb"
SHADOW_DB = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"

HOST = str(os.getenv("HOST", "127.0.0.1") or "127.0.0.1").strip()
PORT = str(os.getenv("PORT", "8900") or "8900").strip()
API_BASE = str(os.getenv("LIVE_GATEWAY_API_BASE", f"http://{HOST}:{PORT}") or f"http://{HOST}:{PORT}").strip()
AUTH_USER = str(os.getenv("LIVE_PANEL_AUTH_USER", "") or "").strip()
AUTH_PASSWORD = str(os.getenv("LIVE_PANEL_AUTH_PASSWORD", "") or "").strip()
WAIT_API_SEC = max(10, int(float(os.getenv("BOOTSTRAP_WAIT_API_SEC", "90") or 90)))
AUTO_DOWNLOAD_MISSING = str(os.getenv("BOOTSTRAP_AUTO_DOWNLOAD_MISSING", "1") or "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
AUTO_REPAIR_EOD = str(os.getenv("BOOTSTRAP_AUTO_REPAIR_EOD", "1") or "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _now_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()


def _base_steps() -> List[Dict[str, Any]]:
    return [
        {"id": "gateway", "label": "Gateway", "status": "pending", "detail": "Waiting for API"},
        {"id": "readiness", "label": "Runtime Checks", "status": "pending", "detail": "Not started"},
        {"id": "data", "label": "Missing Data", "status": "pending", "detail": "Not inspected"},
        {"id": "shadow", "label": "Shadow Launch", "status": "pending", "detail": "Not started"},
    ]


def _load_state() -> Dict[str, Any]:
    if not STATE_PATH.exists():
        return {
            "status": "starting",
            "phase": "bootstrap_init",
            "message": "Preparing bootstrap workflow",
            "progress_pct": 2.0,
            "started_at": _now_iso(),
            "updated_at": _now_iso(),
            "steps": _base_steps(),
            "auth_enabled": bool(AUTH_USER and AUTH_PASSWORD),
        }
    try:
        raw = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_state(payload: Dict[str, Any]) -> None:
    payload = dict(payload)
    payload["updated_at"] = _now_iso()
    payload.setdefault("started_at", payload["updated_at"])
    payload.setdefault("steps", _base_steps())
    payload["auth_enabled"] = bool(AUTH_USER and AUTH_PASSWORD)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    tmp.replace(STATE_PATH)


def _update_step(step_id: str, status: str, detail: str, *, phase: str, message: Optional[str] = None, progress_pct: Optional[float] = None) -> None:
    payload = _load_state()
    steps = payload.get("steps", _base_steps())
    if not isinstance(steps, list):
        steps = _base_steps()
    found = False
    for step in steps:
        if isinstance(step, dict) and str(step.get("id", "")) == step_id:
            step["status"] = status
            step["detail"] = detail
            found = True
            break
    if not found:
        steps.append({"id": step_id, "label": step_id, "status": status, "detail": detail})
    payload["steps"] = steps
    payload["status"] = "running" if status not in {"failed", "ready"} else status
    payload["phase"] = phase
    if message is not None:
        payload["message"] = message
    if progress_pct is not None:
        payload["progress_pct"] = float(progress_pct)
    _write_state(payload)


def _fail(phase: str, message: str, *, step_id: Optional[str] = None) -> int:
    payload = _load_state()
    payload["status"] = "failed"
    payload["phase"] = phase
    payload["message"] = message
    payload["progress_pct"] = float(payload.get("progress_pct", 0.0) or 0.0)
    if step_id:
        steps = payload.get("steps", _base_steps())
        if not isinstance(steps, list):
            steps = _base_steps()
        for step in steps:
            if isinstance(step, dict) and str(step.get("id", "")) == step_id:
                step["status"] = "failed"
                step["detail"] = message
                break
        payload["steps"] = steps
    _write_state(payload)
    return 1


def _auth_header() -> Dict[str, str]:
    if not (AUTH_USER and AUTH_PASSWORD):
        return {}
    token = base64.b64encode(f"{AUTH_USER}:{AUTH_PASSWORD}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _http_json(url: str, timeout: float = 3.0) -> Dict[str, Any]:
    headers = {"Accept": "application/json"}
    headers.update(_auth_header())
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:  # nosec B310
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    return raw if isinstance(raw, dict) else {}


def _wait_for_api() -> bool:
    started = time.time()
    while (time.time() - started) < WAIT_API_SEC:
        try:
            _http_json(f"{API_BASE.rstrip('/')}/api/health", timeout=2.0)
            return True
        except Exception:
            time.sleep(1.0)
    return False


def _is_market_open_now() -> bool:
    now_dt = datetime.now(ZoneInfo("Asia/Kolkata"))
    if now_dt.date().isoformat() in set(NSE_HOLIDAYS):
        return False
    if now_dt.weekday() >= 5:
        return False
    return dt_time(9, 15) <= now_dt.time().replace(tzinfo=None) <= dt_time(15, 30)


def _previous_trading_day(anchor: date) -> date:
    holidays = {str(d).strip() for d in (NSE_HOLIDAYS or []) if str(d).strip()}
    cursor = anchor - timedelta(days=1)
    while cursor.weekday() >= 5 or cursor.isoformat() in holidays:
        cursor -= timedelta(days=1)
    return cursor


def _expected_eod_date() -> date:
    now_dt = datetime.now(ZoneInfo("Asia/Kolkata"))
    if _is_market_open_now() or now_dt.time().replace(tzinfo=None) < dt_time(16, 0):
        return _previous_trading_day(now_dt.date())
    return now_dt.date()


def _db_scalar(path: Path, sql: str) -> Any:
    if not path.exists():
        return None
    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            row = con.execute(sql).fetchone()
            return row[0] if row else None
        finally:
            con.close()
    except Exception:
        return None


def _inspect_data_gaps() -> Dict[str, Any]:
    primary_15m_max = _db_scalar(PRIMARY_DB, "select max(ts) from intraday_options_data")
    primary_60m_max = _db_scalar(PRIMARY_DB, "select max(ts) from intraday_options_data_60m")
    primary_eod_max = _db_scalar(PRIMARY_DB, "select max(Date) from options_data")
    shadow_15m_max = _db_scalar(SHADOW_DB, "select max(ts) from intraday_options_data")
    shadow_60m_max = _db_scalar(SHADOW_DB, "select max(ts) from intraday_options_data_60m")
    expected_eod = _expected_eod_date()
    gaps = {
        "research_1m_missing": not RESEARCH_1M_DB.exists(),
        "shadow_15m_behind": bool(primary_15m_max and shadow_15m_max and shadow_15m_max < primary_15m_max),
        "shadow_60m_behind": bool(primary_60m_max and shadow_60m_max and shadow_60m_max < primary_60m_max),
        "expected_eod_date": expected_eod.isoformat(),
        "eod_missing_expected": bool(primary_eod_max is None or str(primary_eod_max) < expected_eod.isoformat()),
        "primary_15m_max_ts": str(primary_15m_max) if primary_15m_max is not None else "",
        "primary_60m_max_ts": str(primary_60m_max) if primary_60m_max is not None else "",
        "shadow_15m_max_ts": str(shadow_15m_max) if shadow_15m_max is not None else "",
        "shadow_60m_max_ts": str(shadow_60m_max) if shadow_60m_max is not None else "",
        "primary_eod_max_date": str(primary_eod_max) if primary_eod_max is not None else "",
    }
    gaps["needs_shadow_refresh"] = bool(gaps["shadow_15m_behind"] or gaps["shadow_60m_behind"])
    return gaps


def _run_subprocess(args: List[str], *, extra_env: Optional[Dict[str, str]] = None, timeout: Optional[float] = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    return subprocess.run(
        args,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _run_safe_backfill(extra_env: Dict[str, str]) -> subprocess.CompletedProcess[str]:
    return _run_subprocess(
        ["/bin/bash", str(SAFE_BACKFILL_SCRIPT)],
        extra_env=extra_env,
        timeout=7200,
    )


def _detail_from_proc(proc: subprocess.CompletedProcess[str]) -> str:
    tail = "\n".join([x for x in (proc.stdout or "").splitlines()[-6:] if x.strip()])
    err = "\n".join([x for x in (proc.stderr or "").splitlines()[-6:] if x.strip()])
    parts = [f"rc={proc.returncode}"]
    if tail:
        parts.append(tail)
    if err:
        parts.append(err)
    return " | ".join(parts)


def main() -> int:
    initial = {
        "status": "starting",
        "phase": "bootstrap_init",
        "message": "Starting shadow bootstrap checks",
        "progress_pct": 2.0,
        "started_at": _now_iso(),
        "updated_at": _now_iso(),
        "steps": _base_steps(),
        "auth_enabled": bool(AUTH_USER and AUTH_PASSWORD),
    }
    _write_state(initial)

    _update_step("gateway", "running", f"Waiting for {API_BASE}", phase="gateway_wait", message="Waiting for live gateway", progress_pct=8.0)
    if not _wait_for_api():
        return _fail("gateway_wait", f"API not reachable within {WAIT_API_SEC}s", step_id="gateway")
    _update_step("gateway", "done", f"Gateway reachable at {API_BASE}", phase="gateway_ready", progress_pct=20.0)

    _update_step("readiness", "running", "Running readiness checks", phase="runtime_checks", message="Validating runtime safety", progress_pct=32.0)
    readiness = _run_subprocess(
        [str(VENV_PY), str(CHECK_RUNTIME_SCRIPT), "--api-base", API_BASE, "--mode", "auto", "--latency-samples", "0"],
        timeout=180,
    )
    if readiness.returncode != 0:
        return _fail("runtime_checks", f"Readiness failed: {_detail_from_proc(readiness)}", step_id="readiness")
    readiness_tail = (readiness.stdout or "").strip().splitlines()
    readiness_msg = readiness_tail[-1] if readiness_tail else "Runtime readiness passed"
    _update_step("readiness", "done", readiness_msg, phase="runtime_checks_done", progress_pct=48.0)

    _update_step("data", "running", "Inspecting missing data and snapshots", phase="data_inspect", message="Checking data freshness gaps", progress_pct=58.0)
    gaps = _inspect_data_gaps()
    market_open = _is_market_open_now()
    data_notes: List[str] = []
    if gaps["research_1m_missing"]:
        data_notes.append("research_1m_missing")
    if gaps["needs_shadow_refresh"]:
        data_notes.append("shadow_snapshot_behind")
    if gaps["eod_missing_expected"]:
        data_notes.append(f"eod_missing:{gaps['expected_eod_date']}")

    if AUTO_DOWNLOAD_MISSING and not market_open:
        if gaps["research_1m_missing"] or gaps["needs_shadow_refresh"]:
            proc = _run_safe_backfill(
                {
                    "RUN_EOD": "0",
                    "RUN_DHAN_PRIMARY": "0",
                    "RUN_DHAN_RESEARCH_1M": "1" if gaps["research_1m_missing"] else "0",
                    "RUN_UPSTOX_15M": "0",
                    "RUN_SHADOW_REFRESH": "1",
                }
            )
            if proc.returncode != 0:
                return _fail("data_repair", f"Research/shadow repair failed: {_detail_from_proc(proc)}", step_id="data")
        if AUTO_REPAIR_EOD and gaps["eod_missing_expected"]:
            proc = _run_safe_backfill(
                {
                    "RUN_EOD": "1",
                    "RUN_DHAN_PRIMARY": "0",
                    "RUN_DHAN_RESEARCH_1M": "0",
                    "RUN_UPSTOX_15M": "0",
                    "RUN_SHADOW_REFRESH": "0",
                }
            )
            if proc.returncode != 0:
                data_notes.append("eod_still_missing_after_retry")
        gaps = _inspect_data_gaps()
    elif AUTO_DOWNLOAD_MISSING and market_open:
        data_notes.append("heavy_repair_deferred_market_open")

    unresolved: List[str] = []
    if gaps["research_1m_missing"]:
        unresolved.append("research_1m_missing")
    if gaps["needs_shadow_refresh"]:
        unresolved.append("shadow_snapshot_behind")
    if gaps["eod_missing_expected"]:
        unresolved.append(f"eod_missing:{gaps['expected_eod_date']}")
    data_detail = ", ".join(unresolved or data_notes or ["no_missing_gaps"])
    _update_step("data", "done", data_detail, phase="data_checked", progress_pct=74.0, message="Bootstrap data checks completed")

    _update_step("shadow", "running", "Launching shadow runner", phase="shadow_launch", message="Starting shadow engine", progress_pct=86.0)
    launch_proc = _run_subprocess(
        ["/bin/bash", str(START_SCRIPT)],
        extra_env={
            "FORCE_RESTART": "0",
            "SHADOW_DEFER_START_UNTIL_BOOTSTRAP": "0",
        },
        timeout=180,
    )
    if launch_proc.returncode != 0:
        return _fail("shadow_launch", f"Shadow launch failed: {_detail_from_proc(launch_proc)}", step_id="shadow")
    _update_step("shadow", "done", "Shadow runner active", phase="shadow_ready", progress_pct=100.0)

    ready_payload = _load_state()
    ready_payload["status"] = "ready"
    ready_payload["phase"] = "ready"
    ready_payload["message"] = "Shadow startup checks completed"
    ready_payload["progress_pct"] = 100.0
    _write_state(ready_payload)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(_fail("timeout", f"Bootstrap timeout: {exc}", step_id="shadow"))
