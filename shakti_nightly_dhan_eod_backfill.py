#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
LOGS_DIR = PROJECT_ROOT / "logs"
DATA_DIR = PROJECT_ROOT / "data"
STATE_PATH = LOGS_DIR / "nightly_dhan_eod_backfill_state.json"
REPORT_JSON = OUTPUT_DIR / "nightly_dhan_eod_backfill_latest.json"
REPORT_MD = OUTPUT_DIR / "nightly_dhan_eod_backfill_latest.md"
LOCK_PATH = LOGS_DIR / "nightly_dhan_eod_backfill.lock"
API_BASE = os.environ.get("SHAKTI_LIVE_API", "http://127.0.0.1:8900").rstrip("/")
IST = ZoneInfo("Asia/Kolkata")

SCHEDULE_TIME = dtime(21, 0)
POST_AUDIT_DELAY_MIN = int(os.environ.get("SHAKTI_NIGHTLY_POST_AUDIT_DELAY_MIN", "30") or 30)
MAX_BACKFILL_RETRIES = int(os.environ.get("SHAKTI_NIGHTLY_BACKFILL_MAX_RETRIES", "3") or 3)
BACKFILL_RETRY_DELAY_MIN = int(os.environ.get("SHAKTI_NIGHTLY_BACKFILL_RETRY_DELAY_MIN", "30") or 30)
POST_AUDIT_RETRY_DELAY_MIN = int(os.environ.get("SHAKTI_NIGHTLY_POST_AUDIT_RETRY_DELAY_MIN", "15") or 15)
MAX_LOAD_FOR_POST_AUDIT = float(os.environ.get("SHAKTI_NIGHTLY_POST_AUDIT_MAX_LOAD", "4.0") or 4.0)
DEFAULT_SYMBOLS = ["NIFTY", "BANKNIFTY", "SENSEX"]
PRIMARY_DB = DATA_DIR / "nifty_options_master.duckdb"
STAGE_DB = DATA_DIR / "backfill_stage" / "nifty_options_master.backfill_stage.duckdb"

_worker_guard = threading.Lock()
_worker_running = False


def _now() -> datetime:
    return datetime.now(IST)


def _iso(dt: datetime) -> str:
    return dt.astimezone(IST).isoformat()


def _parse_iso(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=IST)
        return parsed.astimezone(IST)
    except Exception:
        return None


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _load_state() -> Dict[str, Any]:
    state = _load_json(STATE_PATH)
    if "sessions" not in state or not isinstance(state.get("sessions"), dict):
        state["sessions"] = {}
    return state


def _save_state(state: Dict[str, Any]) -> None:
    state["updated_at"] = _iso(_now())
    _write_json(STATE_PATH, state)


def _settings_holidays() -> Tuple[set[str], str]:
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from settings import NSE_HOLIDAYS  # type: ignore

        return {str(x) for x in NSE_HOLIDAYS}, "/Users/shakti/shakti_project/settings.py:NSE_HOLIDAYS"
    except Exception as exc:
        return set(), f"fallback_weekdays_only:{type(exc).__name__}"


def _is_trading_day(day: date, holidays: set[str]) -> bool:
    return day.weekday() < 5 and day.isoformat() not in holidays


def _previous_trading_day(day: date, holidays: set[str]) -> date:
    cur = day - timedelta(days=1)
    for _ in range(14):
        if _is_trading_day(cur, holidays):
            return cur
        cur -= timedelta(days=1)
    return day


def _session_status(now: datetime) -> Dict[str, Any]:
    holidays, source = _settings_holidays()
    today = now.date()
    is_trading = _is_trading_day(today, holidays)
    return {
        "today": today.isoformat(),
        "is_trading_day": is_trading,
        "holiday": today.isoformat() in holidays,
        "weekend": today.weekday() >= 5,
        "holiday_source": source,
        "configured_holidays": sorted(holidays),
        "session_date": today.isoformat() if is_trading else "",
        "previous_trading_day": _previous_trading_day(today, holidays).isoformat(),
        "schedule_time_ist": "21:00",
        "post_audit_delay_min": POST_AUDIT_DELAY_MIN,
    }


def _api_json(route: str, timeout: float = 6.0) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{API_BASE}{route}", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _mask_client_id(value: Any) -> str:
    text = str(value or "").strip()
    if len(text) <= 4:
        return "***" if text else ""
    return f"{text[:3]}***{text[-3:]}"


def _decode_jwt_payload(token: str) -> Dict[str, Any]:
    parts = str(token or "").split(".")
    if len(parts) < 2:
        return {}
    raw = parts[1]
    raw += "=" * (-len(raw) % 4)
    try:
        decoded = base64.urlsafe_b64decode(raw.encode("utf-8"))
        return json.loads(decoded.decode("utf-8"))
    except Exception:
        return {}


def _dhan_token_snapshot() -> Dict[str, Any]:
    cfg = _load_json(DATA_DIR / "live_gateway_config.json")
    dhan = cfg.get("dhan", {}) if isinstance(cfg.get("dhan"), dict) else {}
    client_id = str(dhan.get("client_id") or cfg.get("dhan_client_id") or "").strip()
    token = str(dhan.get("access_token") or cfg.get("dhan_access_token") or "").strip()
    payload = _decode_jwt_payload(token)
    exp_raw = payload.get("exp")
    iat_raw = payload.get("iat")
    exp_ist = ""
    iat_ist = ""
    expired = None
    try:
        exp_dt = datetime.fromtimestamp(int(exp_raw), IST)
        exp_ist = _iso(exp_dt)
        expired = exp_dt <= _now()
    except Exception:
        pass
    try:
        iat_dt = datetime.fromtimestamp(int(iat_raw), IST)
        iat_ist = _iso(iat_dt)
    except Exception:
        pass
    token_client = str(payload.get("dhanClientId") or payload.get("dhanClientID") or "").strip()
    return {
        "configured_client_id_masked": _mask_client_id(client_id),
        "token_client_id_masked": _mask_client_id(token_client),
        "client_id_match": bool(client_id and token_client and client_id == token_client),
        "token_present": bool(token),
        "token_length": len(token),
        "token_expiry_ist": exp_ist,
        "token_issued_ist": iat_ist,
        "token_expired": expired,
    }


SECRET_PATTERNS = [
    re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
    re.compile(r"(access[-_ ]?token[\"'=:\s]+)([A-Za-z0-9._-]{24,})", re.IGNORECASE),
]


def _mask_secrets(text: str) -> str:
    masked = str(text or "")
    for pattern in SECRET_PATTERNS:
        if pattern.groups >= 2:
            masked = pattern.sub(r"\1<redacted>", masked)
        else:
            masked = pattern.sub("<redacted-jwt>", masked)
    return masked


def _tail(text: str, lines: int = 80, chars: int = 12000) -> str:
    text = _mask_secrets(text or "")
    selected = "\n".join(text.splitlines()[-lines:])
    if len(selected) > chars:
        selected = selected[-chars:]
    return selected


def _low_cpu_env() -> Dict[str, str]:
    env = os.environ.copy()
    defaults = {
        "OMP_NUM_THREADS": "2",
        "POLARS_MAX_THREADS": "2",
        "DUCKDB_THREADS": "1",
        "DUCKDB_RW_THREADS": "1",
        "DUCKDB_MEMORY_LIMIT": "3GB",
        "DB_SAFE_INSERT_MODE": "1",
        "DB_SAFE_INSERT_CHUNK_ROWS": "300",
        "PYTHONUNBUFFERED": "1",
    }
    for key, value in defaults.items():
        env.setdefault(key, value)
    return env


def _load_symbols() -> List[str]:
    raw = str(os.environ.get("SHAKTI_NIGHTLY_DHAN_SYMBOLS", "") or "").strip()
    if raw:
        symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]
        return symbols or DEFAULT_SYMBOLS
    cfg = _load_json(DATA_DIR / "live_gateway_config.json")
    configured = cfg.get("symbols")
    if isinstance(configured, list):
        symbols = [str(s).strip().upper() for s in configured if str(s).strip()]
        if symbols:
            return symbols
    dhan = cfg.get("dhan", {}) if isinstance(cfg.get("dhan"), dict) else {}
    configured = dhan.get("websocket_symbols")
    if isinstance(configured, list):
        symbols = [str(s).strip().upper() for s in configured if str(s).strip()]
        if symbols:
            return symbols
    return list(DEFAULT_SYMBOLS)


def _run_command(name: str, cmd: List[str], timeout_sec: int, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    started = _now()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env or _low_cpu_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return {
            "name": name,
            "started_at": _iso(started),
            "finished_at": _iso(_now()),
            "returncode": int(proc.returncode),
            "ok": proc.returncode == 0,
            "timeout_sec": timeout_sec,
            "cmd": _safe_cmd(cmd),
            "stdout_tail": _tail(proc.stdout),
            "stderr_tail": _tail(proc.stderr),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "started_at": _iso(started),
            "finished_at": _iso(_now()),
            "returncode": 124,
            "ok": False,
            "timeout_sec": timeout_sec,
            "cmd": _safe_cmd(cmd),
            "stdout_tail": _tail(exc.stdout or ""),
            "stderr_tail": _tail(exc.stderr or "timeout"),
            "classification": "timeout",
        }
    except Exception as exc:
        return {
            "name": name,
            "started_at": _iso(started),
            "finished_at": _iso(_now()),
            "returncode": 1,
            "ok": False,
            "timeout_sec": timeout_sec,
            "cmd": _safe_cmd(cmd),
            "stdout_tail": "",
            "stderr_tail": _tail(f"{type(exc).__name__}: {exc}"),
            "classification": "exception",
        }


def _safe_cmd(cmd: List[str]) -> List[str]:
    out: List[str] = []
    skip_next = False
    for item in cmd:
        if skip_next:
            out.append("<redacted>")
            skip_next = False
            continue
        if item in {"--access-token", "--token"}:
            out.append(item)
            skip_next = True
            continue
        out.append(_mask_secrets(item))
    return out


def _classify_failure(result: Dict[str, Any]) -> str:
    if result.get("ok"):
        return "ok"
    text = f"{result.get('stdout_tail', '')}\n{result.get('stderr_tail', '')}".lower()
    if any(x in text for x in ("401", "403", "unauthorized", "invalid token", "session expired", "access denied")):
        return "blocked_auth"
    if any(x in text for x in ("404", "not found", "no data", "empty", "holiday", "not available")):
        return "provider_data_missing"
    if "timeout" in text or result.get("classification") == "timeout":
        return "timeout"
    return "failed"


def _dhan_command(session_date: str) -> List[str]:
    symbols = _load_symbols()
    backfill_days = str(os.environ.get("SHAKTI_NIGHTLY_DHAN_BACKFILL_DAYS", "1") or "1")
    max_strikes = str(os.environ.get("SHAKTI_NIGHTLY_DHAN_MAX_STRIKES_PER_SIDE", "6") or "6")
    max_expiries = str(os.environ.get("SHAKTI_NIGHTLY_DHAN_MAX_EXPIRIES", "2") or "2")
    return [
        "/bin/bash",
        str(PROJECT_ROOT / "run_safe_dhan_backfill.sh"),
        "--backfill-days",
        backfill_days,
        "--interval",
        "15",
        "--symbols",
        ",".join(symbols),
        "--max-expiries-per-symbol",
        max_expiries,
        "--max-monthly-expiries-per-symbol",
        "1",
        "--max-strikes-per-side",
        max_strikes,
        "--max-future-expiry-days",
        "75",
        "--contract-history-lookback-days",
        "45",
        "--source-tag",
        f"dhan_nightly_15m_{session_date}",
        "--max-days-per-call",
        "2",
        "--max-retries",
        "2",
        "--min-gap-sec",
        "0.30",
        "--timeout-sec",
        "25",
    ]


def _eod_command(session_date: str) -> List[str]:
    return [
        "/bin/bash",
        str(PROJECT_ROOT / "run_eod_bhavcopy_backfill.sh"),
        session_date,
        session_date,
    ]


def _merge_stage_command() -> List[str]:
    return [
        sys.executable,
        str(PROJECT_ROOT / "merge_staged_intraday_backfill.py"),
        "--primary-db",
        str(PRIMARY_DB),
        "--stage-db",
        str(STAGE_DB),
        "--cleanup-stage",
    ]


def _duckdb_coverage() -> Dict[str, Any]:
    try:
        import duckdb  # type: ignore

        db_path = DATA_DIR / "nifty_options_master.duckdb"
        con = duckdb.connect(str(db_path), read_only=True)
        con.execute("SET threads TO 1")
        tables = {}
        for table in ("intraday_options_data", "options_data"):
            try:
                cols = {r[1] for r in con.execute(f"PRAGMA table_info('{table}')").fetchall()}
                max_ts_expr = "max(ts)" if "ts" in cols else "NULL"
                row = con.execute(
                    f"SELECT count(*) AS rows, min(date) AS min_date, max(date) AS max_date, {max_ts_expr} AS max_ts FROM {table}"
                ).fetchone()
                tables[table] = {
                    "rows": int(row[0] or 0),
                    "min_date": str(row[1] or ""),
                    "max_date": str(row[2] or ""),
                    "max_ts": str(row[3] or ""),
                }
            except Exception as exc:
                tables[table] = {"error": f"{type(exc).__name__}: {exc}"}
        con.close()
        return {"db_path": str(db_path), "tables": tables}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _model_behavior() -> Dict[str, Any]:
    dna = _load_json(PROJECT_ROOT / "system_dna.json")
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    metrics = mh.get("metrics", {}) if isinstance(mh, dict) else {}
    intraday = metrics.get("intraday", {}) if isinstance(metrics.get("intraday"), dict) else {}
    eod = metrics.get("eod", {}) if isinstance(metrics.get("eod"), dict) else {}
    return {
        "seq_len": mh.get("seq_len"),
        "forward_window": mh.get("forward_window"),
        "training_timestamp": mh.get("training_timestamp"),
        "intraday_direction_balanced_accuracy": intraday.get("direction_balanced_accuracy"),
        "eod_direction_balanced_accuracy": eod.get("direction_balanced_accuracy"),
        "summary_direction_balanced_accuracy": metrics.get("direction_balanced_accuracy"),
        "verdict": _model_verdict(intraday.get("direction_balanced_accuracy"), eod.get("direction_balanced_accuracy")),
    }


def _model_verdict(intraday_ba: Any, eod_ba: Any) -> str:
    try:
        intraday = float(intraday_ba)
    except Exception:
        intraday = 0.0
    try:
        eod = float(eod_ba)
    except Exception:
        eod = 0.0
    if intraday >= 0.60 and eod < 0.48:
        return "intraday_usable_eod_weak_no_live_promotion"
    if intraday >= 0.60:
        return "intraday_usable_keep_guarded"
    return "research_only_until_replay_improves"


def _artifact_status(paths: List[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            rows.append({"path": str(path), "exists": False})
            continue
        stat = path.stat()
        rows.append({
            "path": str(path),
            "exists": True,
            "bytes": int(stat.st_size),
            "mtime": datetime.fromtimestamp(stat.st_mtime, IST).isoformat(),
        })
    return rows


def _base_report(status: str, session: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "generated_at": _iso(_now()),
        "status": status,
        "schedule": session,
        "state_path": str(STATE_PATH),
        "state_summary": {
            "latest_session_date": state.get("latest_session_date"),
            "latest_status": state.get("latest_status"),
            "latest_post_audit_status": state.get("latest_post_audit_status"),
        },
        "runtime_health": _api_json("/api/health"),
        "dhan_token": _dhan_token_snapshot(),
        "duckdb_coverage": _duckdb_coverage(),
        "model_behavior": _model_behavior(),
        "safety": {
            "live_model_promotion": "blocked",
            "broker_order_config_changes": "blocked",
            "auto_trade_changes": "blocked",
            "dhan_backfill_interval": "15m_only",
            "eod_backfill": "enabled_for_resolved_trading_session",
            "weekend_holiday_policy": "skip_backfill_and_do_not_retry_non_trading_days",
            "missing_data_policy": f"bounded_retry_{MAX_BACKFILL_RETRIES}_attempts_then_wait_for_manual_or_next_session",
        },
    }


def _write_report(payload: Dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(REPORT_JSON, payload)
    lines = [
        "# SHAKTI Nightly Dhan + EOD Backfill",
        "",
        f"Generated: `{payload.get('generated_at')}`",
        f"Status: `{payload.get('status')}`",
        "",
        "## Schedule",
    ]
    schedule = payload.get("schedule", {}) or {}
    for key in ("today", "session_date", "is_trading_day", "weekend", "holiday", "previous_trading_day", "schedule_time_ist"):
        lines.append(f"- {key}: `{schedule.get(key)}`")
    lines.append(f"- holiday_source: `{schedule.get('holiday_source')}`")
    lines.extend(["", "## Backfill"])
    run = payload.get("backfill_run", {}) or {}
    if run:
        lines.append(f"- attempts: `{run.get('attempts')}`")
        lines.append(f"- next_retry_at: `{run.get('next_retry_at')}`")
        for result in run.get("commands", []) or []:
            lines.append(f"- {result.get('name')}: rc=`{result.get('returncode')}` ok=`{result.get('ok')}` class=`{result.get('classification', '')}`")
    else:
        lines.append("- no backfill command in this report")
    lines.extend(["", "## Post Audit"])
    post = payload.get("post_audit", {}) or {}
    if post:
        lines.append(f"- status: `{post.get('status')}`")
        for item in post.get("steps", []) or []:
            lines.append(f"- {item.get('name')}: `{item.get('status')}`")
    else:
        lines.append(f"- latest: `{(payload.get('state_summary', {}) or {}).get('latest_post_audit_status')}`")
    lines.extend(["", "## Model Behavior"])
    for key, value in (payload.get("model_behavior", {}) or {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## DuckDB Coverage"])
    for table, row in ((payload.get("duckdb_coverage", {}) or {}).get("tables", {}) or {}).items():
        lines.append(f"- {table}: rows=`{row.get('rows')}` max_date=`{row.get('max_date')}` max_ts=`{row.get('max_ts')}`")
    lines.extend(["", "## Safety"])
    for key, value in (payload.get("safety", {}) or {}).items():
        lines.append(f"- {key}: `{value}`")
    REPORT_MD.write_text("\n".join(lines) + "\n")


def _lock_is_active() -> bool:
    if not LOCK_PATH.exists():
        return False
    try:
        payload = json.loads(LOCK_PATH.read_text())
        pid = int(payload.get("pid", 0) or 0)
        started = _parse_iso(payload.get("started_at"))
        if pid > 0:
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                pass
        if started and (_now() - started) < timedelta(hours=6):
            return True
    except Exception:
        pass
    try:
        LOCK_PATH.unlink()
    except Exception:
        pass
    return False


def _write_lock(kind: str, session_date: str) -> None:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    _write_json(LOCK_PATH, {
        "pid": os.getpid(),
        "kind": kind,
        "session_date": session_date,
        "started_at": _iso(_now()),
    })


def _clear_lock() -> None:
    try:
        LOCK_PATH.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


def _session_record(state: Dict[str, Any], session_date: str) -> Dict[str, Any]:
    sessions = state.setdefault("sessions", {})
    if session_date not in sessions or not isinstance(sessions.get(session_date), dict):
        sessions[session_date] = {"session_date": session_date}
    return sessions[session_date]


def _should_retry(record: Dict[str, Any], now: datetime) -> bool:
    attempts = int(record.get("backfill_attempts", 0) or 0)
    if attempts >= MAX_BACKFILL_RETRIES:
        return False
    next_retry = _parse_iso(record.get("next_retry_at"))
    return next_retry is None or now >= next_retry


def _start_worker(kind: str, session_date: str) -> bool:
    global _worker_running
    with _worker_guard:
        if _worker_running or _lock_is_active():
            return False
        _worker_running = True

    def run() -> None:
        global _worker_running
        try:
            if kind == "backfill":
                _backfill_worker(session_date)
            elif kind == "post_audit":
                _post_audit_worker(session_date)
        finally:
            with _worker_guard:
                _worker_running = False

    thread = threading.Thread(target=run, name=f"nightly-{kind}", daemon=True)
    thread.start()
    return True


def maybe_run_nightly_dhan_eod_backfill(cycle: int = 0) -> Dict[str, Any]:
    now = _now()
    state = _load_state()
    session = _session_status(now)

    if _lock_is_active():
        return {"status": "worker_running", "cycle": cycle, "session": session}

    session_date = str(session.get("session_date") or "")
    if not session.get("is_trading_day"):
        state["latest_status"] = "skipped_non_trading_day"
        state["latest_non_trading_day"] = session.get("today")
        state["latest_non_trading_reason"] = "weekend_or_configured_holiday"
        _save_state(state)
        report = _base_report("skipped_non_trading_day", session, state)
        _write_report(report)
        return {"status": "skipped_non_trading_day", "cycle": cycle, "session": session}

    record = _session_record(state, session_date)
    if record.get("backfill_status") == "completed":
        post_status = str(record.get("post_audit_status") or "")
        due_at = _parse_iso(record.get("post_audit_due_at"))
        next_post_retry = _parse_iso(record.get("post_audit_next_retry_at"))
        post_due = due_at is not None and now >= due_at
        retry_due = next_post_retry is None or now >= next_post_retry
        if post_status != "completed" and post_due and retry_due:
            started = _start_worker("post_audit", session_date)
            return {"status": "started_post_audit" if started else "worker_running", "cycle": cycle, "session": session}
        return {"status": "completed_waiting_post_audit" if post_status != "completed" else "done_for_session", "cycle": cycle, "session": session}

    if now.time() < SCHEDULE_TIME:
        return {"status": "waiting_for_21_ist", "cycle": cycle, "session": session}

    blocked = str(record.get("backfill_status") or "") in {"blocked_auth", "failed_final"}
    if blocked:
        return {"status": record.get("backfill_status"), "cycle": cycle, "session": session}

    if not _should_retry(record, now):
        record["backfill_status"] = "failed_final"
        state["latest_status"] = "failed_final"
        _save_state(state)
        report = _base_report("failed_final", session, state)
        report["backfill_run"] = {
            "attempts": int(record.get("backfill_attempts", 0) or 0),
            "reason": "max_retry_count_reached",
            "next_retry_at": "",
        }
        _write_report(report)
        return {"status": "failed_final", "cycle": cycle, "session": session}

    started = _start_worker("backfill", session_date)
    return {"status": "started_backfill" if started else "worker_running", "cycle": cycle, "session": session}


def _backfill_worker(session_date: str) -> None:
    _write_lock("backfill", session_date)
    try:
        now = _now()
        state = _load_state()
        session = _session_status(now)
        record = _session_record(state, session_date)
        attempts = int(record.get("backfill_attempts", 0) or 0) + 1
        record["backfill_attempts"] = attempts
        record["backfill_started_at"] = _iso(now)
        record["backfill_status"] = "running"
        record.pop("next_retry_at", None)
        state["latest_session_date"] = session_date
        state["latest_status"] = "running"
        _save_state(state)

        health = _api_json("/api/health")
        market_open = bool(health.get("market_open_now", False))
        open_positions = int(health.get("open_positions", 0) or 0)
        if market_open or open_positions > 0:
            record["backfill_status"] = "deferred_market_or_positions_active"
            record["next_retry_at"] = _iso(_now() + timedelta(minutes=BACKFILL_RETRY_DELAY_MIN))
            state["latest_status"] = record["backfill_status"]
            _save_state(state)
            report = _base_report(record["backfill_status"], session, state)
            report["backfill_run"] = {
                "attempts": attempts,
                "reason": "market_open_or_positions_active",
                "market_open_now": market_open,
                "open_positions": open_positions,
                "next_retry_at": record.get("next_retry_at"),
            }
            _write_report(report)
            return

        env = _low_cpu_env()
        env["ALLOW_DB_READERS_DURING_EOD"] = "1"
        commands: List[Dict[str, Any]] = []
        dhan = _run_command(
            "dhan_15m_backfill",
            _dhan_command(session_date),
            timeout_sec=int(os.environ.get("SHAKTI_NIGHTLY_DHAN_TIMEOUT_SEC", "3600") or 3600),
            env=env,
        )
        dhan["classification"] = _classify_failure(dhan)
        commands.append(dhan)

        merge_stage = str(os.environ.get("SHAKTI_NIGHTLY_MERGE_STAGE", "1") or "1") == "1"
        if dhan.get("ok") and merge_stage and STAGE_DB.exists():
            merge = _run_command(
                "merge_staged_dhan_into_primary",
                _merge_stage_command(),
                timeout_sec=int(os.environ.get("SHAKTI_NIGHTLY_STAGE_MERGE_TIMEOUT_SEC", "900") or 900),
                env=env,
            )
            merge["classification"] = _classify_failure(merge)
            commands.append(merge)

        eod = _run_command(
            "eod_bhavcopy_backfill",
            _eod_command(session_date),
            timeout_sec=int(os.environ.get("SHAKTI_NIGHTLY_EOD_TIMEOUT_SEC", "1800") or 1800),
            env=env,
        )
        eod["classification"] = _classify_failure(eod)
        commands.append(eod)

        all_ok = all(bool(c.get("ok")) for c in commands)
        classes = {str(c.get("classification") or "") for c in commands}
        if all_ok:
            status = "completed"
            next_retry = ""
            record["post_audit_due_at"] = _iso(_now() + timedelta(minutes=POST_AUDIT_DELAY_MIN))
        elif "blocked_auth" in classes:
            status = "blocked_auth"
            next_retry = ""
        elif attempts >= MAX_BACKFILL_RETRIES:
            status = "failed_final"
            next_retry = ""
        else:
            status = "waiting_retry_provider_or_runtime"
            next_retry = _iso(_now() + timedelta(minutes=BACKFILL_RETRY_DELAY_MIN))
            record["next_retry_at"] = next_retry

        record["backfill_finished_at"] = _iso(_now())
        record["backfill_status"] = status
        record["backfill_last_classes"] = sorted(classes)
        if not next_retry:
            record.pop("next_retry_at", None)
        state["latest_status"] = status
        state["latest_session_date"] = session_date
        _save_state(state)

        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "generate_brain_details.py")],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )

        report = _base_report(status, session, state)
        report["backfill_run"] = {
            "attempts": attempts,
            "started_at": record.get("backfill_started_at"),
            "finished_at": record.get("backfill_finished_at"),
            "next_retry_at": record.get("next_retry_at", ""),
            "post_audit_due_at": record.get("post_audit_due_at", ""),
            "commands": commands,
            "symbols": _load_symbols(),
        }
        report["artifact_status"] = _artifact_status([
            PROJECT_ROOT / "brain_details" / "07_ACTIVE_CONTEXT.md",
            PROJECT_ROOT / "brain_details" / "duckdb_chunk_manifest.json",
            OUTPUT_DIR / "model_hermes_audit_latest.json",
            OUTPUT_DIR / "offmarket_backtest_latest.json",
        ])
        _write_report(report)
    finally:
        _clear_lock()


def _post_audit_worker(session_date: str) -> None:
    _write_lock("post_audit", session_date)
    try:
        state = _load_state()
        session = _session_status(_now())
        record = _session_record(state, session_date)
        load_ok, load_reason = _load_ok(MAX_LOAD_FOR_POST_AUDIT)
        if not load_ok:
            record["post_audit_status"] = "skipped_high_load"
            record["post_audit_next_retry_at"] = _iso(_now() + timedelta(minutes=POST_AUDIT_RETRY_DELAY_MIN))
            state["latest_post_audit_status"] = record["post_audit_status"]
            _save_state(state)
            report = _base_report("post_audit_skipped_high_load", session, state)
            report["post_audit"] = {
                "status": "skipped_high_load",
                "reason": load_reason,
                "next_retry_at": record.get("post_audit_next_retry_at"),
            }
            _write_report(report)
            return

        record["post_audit_started_at"] = _iso(_now())
        record["post_audit_status"] = "running"
        state["latest_post_audit_status"] = "running"
        _save_state(state)

        steps: List[Dict[str, Any]] = []
        env = _low_cpu_env()
        refresh = _run_command(
            "refresh_brain_details",
            [sys.executable, str(PROJECT_ROOT / "generate_brain_details.py")],
            timeout_sec=120,
            env=env,
        )
        steps.append({
            "name": "refresh_brain_details",
            "status": "ok" if refresh.get("ok") else "failed",
            "returncode": refresh.get("returncode"),
            "stderr_tail": refresh.get("stderr_tail"),
        })

        steps.extend(_run_python_report_builders())
        record["post_audit_finished_at"] = _iso(_now())
        record["post_audit_status"] = "completed" if all(s.get("status") in {"ok", "skipped"} for s in steps) else "partial"
        record.pop("post_audit_next_retry_at", None)
        state["latest_post_audit_status"] = record["post_audit_status"]
        _save_state(state)

        report = _base_report(f"post_audit_{record['post_audit_status']}", session, state)
        report["post_audit"] = {
            "status": record["post_audit_status"],
            "started_at": record.get("post_audit_started_at"),
            "finished_at": record.get("post_audit_finished_at"),
            "steps": steps,
        }
        report["artifact_status"] = _artifact_status([
            OUTPUT_DIR / "smart_research_latest.json",
            OUTPUT_DIR / "model_hermes_audit_latest.json",
            OUTPUT_DIR / "auto_backtest_ops_latest.json",
            OUTPUT_DIR / "skill_candidates_latest.json",
            OUTPUT_DIR / "chunked_dump_research_latest.json",
            REPORT_JSON,
        ])
        _write_report(report)
    finally:
        _clear_lock()


def _load_ok(max_load: float) -> Tuple[bool, str]:
    try:
        load_1m = os.getloadavg()[0]
        return load_1m <= max_load, f"load_1m={load_1m:.2f}, max={max_load:.2f}"
    except Exception as exc:
        return True, f"load_unknown:{type(exc).__name__}"


def _run_python_report_builders() -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    sys.path.insert(0, str(PROJECT_ROOT))
    builders = [
        ("smart_research", lambda: __import__("shakti_smart_research").build_smart_research(lookback_days=5, min_rows=20)),
        ("offmarket_backtest", lambda: __import__("shakti_offmarket_backtest").build_all_reports()),
        ("model_hermes_audit", lambda: __import__("shakti_model_hermes_audit").build_model_hermes_audit()),
        ("skill_candidates", lambda: __import__("shakti_skill_factory").build_skill_candidates(max_load=MAX_LOAD_FOR_POST_AUDIT)),
        ("chunked_dump_research", lambda: __import__("shakti_chunked_dump_research").build_chunked_dump_research(max_load=MAX_LOAD_FOR_POST_AUDIT)),
    ]
    for name, builder in builders:
        started = _now()
        try:
            result = builder()
            status = str(result.get("status", "ok") if isinstance(result, dict) else "ok")
            if status == "skipped_high_load":
                step_status = "skipped"
            else:
                step_status = "ok"
            steps.append({
                "name": name,
                "status": step_status,
                "result_status": status,
                "started_at": _iso(started),
                "finished_at": _iso(_now()),
            })
        except Exception as exc:
            steps.append({
                "name": name,
                "status": "failed",
                "started_at": _iso(started),
                "finished_at": _iso(_now()),
                "error": _tail(f"{type(exc).__name__}: {exc}", lines=8, chars=1200),
            })
        finally:
            gc.collect()
    return steps


def run_status() -> Dict[str, Any]:
    now = _now()
    state = _load_state()
    session = _session_status(now)
    payload = _base_report("status", session, state)
    _write_report(payload)
    return payload


def run_once_sync(kind: str = "auto") -> Dict[str, Any]:
    now = _now()
    session = _session_status(now)
    if kind == "status":
        return run_status()
    if not session.get("is_trading_day"):
        return run_status()
    session_date = str(session.get("session_date"))
    if kind == "backfill":
        _backfill_worker(session_date)
    elif kind == "post_audit":
        _post_audit_worker(session_date)
    else:
        maybe_run_nightly_dhan_eod_backfill(cycle=0)
        time.sleep(0.2)
    return _load_json(REPORT_JSON)


def main() -> int:
    parser = argparse.ArgumentParser(description="Nightly SHAKTI Dhan 15m + EOD backfill coordinator.")
    parser.add_argument("--status", action="store_true", help="Write and print current scheduler status only.")
    parser.add_argument("--run-backfill-now", action="store_true", help="Run the Dhan/EOD backfill synchronously for today's trading session.")
    parser.add_argument("--run-post-audit-now", action="store_true", help="Run the post-backfill audit synchronously for today's trading session.")
    args = parser.parse_args()

    if args.status:
        payload = run_status()
    elif args.run_backfill_now:
        payload = run_once_sync("backfill")
    elif args.run_post_audit_now:
        payload = run_once_sync("post_audit")
    else:
        payload = run_once_sync("auto")
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
