#!/usr/bin/env python3
from __future__ import annotations

import base64
import argparse
import json
import os
import re
import signal
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DATA_DIR = ROOT / "data"
LATEST_PATH = LOGS_DIR / "live_panel_error_capture_latest.json"
DEFAULT_PID_PATH = LOGS_DIR / "live_panel_error_capture.pid"

WATCH_LOGS = [
    LOGS_DIR / "live_gateway.out",
    LOGS_DIR / "upstox_intraday_sync.out",
    LOGS_DIR / "streamlit.out",
]

WATCH_JSON = {
    "live_health": LOGS_DIR / "live_health.json",
    "last_sync_status": DATA_DIR / "last_sync_status.json",
    "last_sync_status_live": DATA_DIR / "last_sync_status_live.json",
}

LOG_KEYWORDS = re.compile(
    r"(\[sync\]\[warn\]|error|exception|traceback|segmentation fault|failed|rc=\d+|imbalance)",
    re.IGNORECASE,
)
LOG_NOISE_PATTERNS = [
    re.compile(r'"error"\s*:\s*""', re.IGNORECASE),
    re.compile(r'"error"\s*:\s*0\b', re.IGNORECASE),
    re.compile(r'"error"\s*:\s*\d+\b', re.IGNORECASE),
    re.compile(r'"errors"\s*:\s*\[\s*\]', re.IGNORECASE),
    re.compile(r'"checkpoint_error_count"\s*:\s*0\b', re.IGNORECASE),
    re.compile(r'"checkpoint_errors"\s*:\s*\[\s*\]', re.IGNORECASE),
    re.compile(r'"status"\s*:\s*"error"\s*,?\s*$', re.IGNORECASE),
    re.compile(r'"insert_error_contracts"\s*:\s*0\b', re.IGNORECASE),
]


def default_api_base() -> str:
    env_base = str(os.getenv("LIVE_GATEWAY_API_BASE", "") or "").strip()
    if env_base:
        return env_base
    port = str(os.getenv("PORT", "8088") or "8088").strip()
    if not port.isdigit():
        port = "8088"
    return f"http://127.0.0.1:{port}"


def now_iso() -> str:
    return datetime.now().isoformat()


def local_today(tz_name: str) -> date:
    return datetime.now(ZoneInfo(tz_name)).date()


def parse_local_datetime(raw: Any, tz_name: str) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(tz_name))
    return dt.astimezone(ZoneInfo(tz_name))


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    tmp.replace(path)


def parse_deadline(deadline_hhmm: str, tz_name: str) -> datetime:
    tz = ZoneInfo(tz_name)
    now_tz = datetime.now(tz)
    hh, mm = [int(x) for x in deadline_hhmm.strip().split(":", 1)]
    target = now_tz.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now_tz:
        target = target + timedelta(days=1)
    return target


def file_mtime(path: Path) -> float:
    try:
        return float(path.stat().st_mtime)
    except Exception:
        return 0.0


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        return None
    return None


def capture_session_date(payload: Dict[str, Any], tz_name: str) -> Optional[date]:
    if not isinstance(payload, dict):
        return None
    dt = parse_local_datetime(payload.get("start_at"), tz_name)
    return dt.date() if dt is not None else None


def resumable_capture_payload(payload: Optional[Dict[str, Any]], tz_name: str) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return None
    if str(payload.get("capture_name", "") or "").strip() != "live_panel_error_capture":
        return None
    if bool(payload.get("finished", False)):
        return None
    if capture_session_date(payload, tz_name) != local_today(tz_name):
        return None
    output_s = str(payload.get("output_path") or payload.get("summary_path") or "").strip()
    if not output_s:
        return None
    return payload


def resolve_output_path(output_arg: str, tz_name: str) -> tuple[Path, Optional[Dict[str, Any]]]:
    output_s = str(output_arg or "").strip()
    if output_s:
        out_path = Path(output_s).expanduser().resolve()
        return out_path, resumable_capture_payload(load_json(out_path), tz_name)
    latest_payload = resumable_capture_payload(load_json(LATEST_PATH), tz_name)
    if latest_payload is not None:
        out_path = Path(
            str(latest_payload.get("output_path") or latest_payload.get("summary_path") or LATEST_PATH)
        ).expanduser().resolve()
        return out_path, latest_payload
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (LOGS_DIR / f"live_panel_error_capture_{stamp}.json").resolve(), None


def auth_headers() -> Dict[str, str]:
    user = str(os.getenv("LIVE_PANEL_AUTH_USER", "") or "").strip()
    password = str(os.getenv("LIVE_PANEL_AUTH_PASSWORD", "") or "").strip()
    if not user or not password:
        return {}
    token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def http_json(url: str, timeout: float) -> Dict[str, Any]:
    headers = {"Accept": "application/json"}
    headers.update(auth_headers())
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    obj = json.loads(body.decode("utf-8", errors="replace"))
    if isinstance(obj, dict):
        return obj
    raise RuntimeError(f"non_dict_response:{type(obj).__name__}")


def is_error_status(status: str) -> bool:
    s = str(status or "").strip().upper()
    return s in {"ERROR", "FAILED", "FAIL", "ABORTED"}


def sync_status_level(payload: Dict[str, Any]) -> str:
    status_txt = str(payload.get("sync_completion_status", "") or "").strip().upper()
    err = str(payload.get("error", "") or "").strip()
    if err or is_error_status(status_txt):
        return "ERROR"
    if status_txt == "STALE":
        return "WARN"
    if not bool(payload.get("ok", True)):
        return "ERROR"
    return "INFO"


def recommended_panel_poll_sec(base_poll_sec: float, mode: str) -> float:
    raw = str(mode or "normal").strip().lower()
    if raw == "emergency_cool":
        return max(float(base_poll_sec), 60.0)
    if raw == "low_cpu":
        return max(float(base_poll_sec), 45.0)
    return max(3.0, float(base_poll_sec))


def line_level(line: str) -> str:
    s = line.lower()
    if re.search(r'"status"\s*:\s*"error"', s):
        return "WARN"
    if re.search(r'"error"\s*:\s*(\d+)', s):
        return "WARN"
    if "segmentation fault" in s or "traceback" in s or "exception" in s or "error" in s:
        return "ERROR"
    if "[warn]" in s or "warning" in s or "imbalance" in s:
        return "WARN"
    return "INFO"


def is_noise_log_line(line: str) -> bool:
    text = str(line or "")
    txt = text.strip().lower()
    if txt in {"{", "}", "[", "]"}:
        return True
    if txt in {'"errors": [', '"checkpoint_errors": [', '"side_imbalance_warnings": ['}:
        return True
    for pat in LOG_NOISE_PATTERNS:
        if pat.search(text):
            return True
    return False


class LogFollower:
    def __init__(self, path: Path, bootstrap_bytes: int) -> None:
        self.path = path
        self.offset = 0
        self.bootstrap_bytes = max(0, int(bootstrap_bytes))

    def init_offset(self) -> None:
        try:
            size = int(self.path.stat().st_size)
            self.offset = max(0, size - self.bootstrap_bytes)
        except Exception:
            self.offset = 0

    def read_new_lines(self) -> List[str]:
        if not self.path.exists():
            return []
        try:
            size = int(self.path.stat().st_size)
            if size < self.offset:
                self.offset = 0
            with self.path.open("rb") as fh:
                fh.seek(self.offset)
                data = fh.read()
                self.offset = fh.tell()
            if not data:
                return []
            text = data.decode("utf-8", errors="replace")
            return [ln.rstrip("\n") for ln in text.splitlines() if ln.strip()]
        except Exception:
            return []


class Collector:
    def __init__(
        self,
        *,
        output_path: Path,
        deadline: datetime,
        poll_sec: float,
        api_base: str,
        api_timeout_sec: float,
        api_startup_grace_sec: float,
        bootstrap_bytes: int,
        pid_path: Path,
        tz_name: str,
        resume_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.output_path = output_path
        self.deadline = deadline
        self.poll_sec = max(3.0, float(poll_sec))
        self.current_poll_sec = max(3.0, float(poll_sec))
        self.api_base = api_base.rstrip("/")
        self.api_timeout_sec = max(1.0, float(api_timeout_sec))
        self.api_startup_grace_sec = max(0.0, float(api_startup_grace_sec))
        self.pid_path = pid_path
        self.tz_name = tz_name
        self.stop_flag = False
        self.start_at = now_iso()
        self.start_ts = time.time()
        self.events: List[Dict[str, Any]] = []
        self.seen_state_errors: set[str] = set()
        self.seen_api_notices: set[str] = set()
        self.last_api_error = ""
        self.resumed = False
        self.last_file_mtime: Dict[str, float] = {name: 0.0 for name in WATCH_JSON}
        self.latest: Dict[str, Any] = {
            "api_health": None,
            "api_state_compact": None,
            "live_health": None,
            "last_sync_status": None,
            "last_sync_status_live": None,
        }
        self._restore_resume_payload(resume_payload)
        self.followers = [LogFollower(p, bootstrap_bytes=bootstrap_bytes) for p in WATCH_LOGS]
        for follower in self.followers:
            follower.init_offset()

    def _restore_resume_payload(self, payload: Optional[Dict[str, Any]]) -> None:
        base = resumable_capture_payload(payload, self.tz_name)
        if base is None:
            return
        start_at = str(base.get("start_at", "") or "").strip()
        if start_at:
            self.start_at = start_at
            start_dt = parse_local_datetime(start_at, self.tz_name)
            if start_dt is not None:
                self.start_ts = float(start_dt.timestamp())
        latest = base.get("latest")
        if isinstance(latest, dict):
            merged_latest = dict(self.latest)
            merged_latest.update(latest)
            self.latest = merged_latest
        prior_events = base.get("events")
        if isinstance(prior_events, list):
            self.events = [dict(evt) for evt in prior_events if isinstance(evt, dict)]
        for evt in self.events:
            if str(evt.get("source", "") or "").strip() != "api:/api/state":
                continue
            msg = str(evt.get("message", "") or "").strip()
            if msg:
                self.seen_state_errors.add(msg)
        self.resumed = bool(self.events)

    def append_event(
        self,
        *,
        source: str,
        level: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        evt = {
            "ts": now_iso(),
            "source": source,
            "level": level,
            "message": str(message),
        }
        if isinstance(details, dict) and details:
            evt["details"] = details
        self.events.append(evt)

    def payload(self, finished: bool = False, stop_reason: str = "") -> Dict[str, Any]:
        sample_errors = sum(1 for evt in self.events if str(evt.get("level", "") or "").upper() == "ERROR")
        current_now = now_iso()
        last_event_ts = ""
        if self.events:
            last_event_ts = str((self.events[-1] or {}).get("ts", "") or "")
        end_at = last_event_ts if (finished and last_event_ts) else (current_now if finished else "")
        return {
            "capture_name": "live_panel_error_capture",
            "captured_for": "live_market_panel",
            "start_at": self.start_at,
            "end_at": end_at,
            "now": current_now,
            "deadline": self.deadline.isoformat(),
            "timezone": self.tz_name,
            "poll_sec": self.poll_sec,
            "current_poll_sec": round(float(self.current_poll_sec), 3),
            "api_base": self.api_base,
            "output_path": str(self.output_path),
            "latest_alias": str(LATEST_PATH),
            "event_count": int(len(self.events)),
            "samples_collected": int(len(self.events)),
            "sample_errors": int(sample_errors),
            "summary_path": str(self.output_path),
            "finished": bool(finished),
            "stop_reason": str(stop_reason),
            "latest": self.latest,
            "events": self.events,
        }

    def flush(self, finished: bool = False, stop_reason: str = "") -> None:
        p = self.payload(finished=finished, stop_reason=stop_reason)
        atomic_write_json(self.output_path, p)
        atomic_write_json(LATEST_PATH, p)

    def check_json_files(self) -> None:
        for name, path in WATCH_JSON.items():
            mt = file_mtime(path)
            if mt <= 0.0:
                continue
            if mt <= self.last_file_mtime.get(name, 0.0):
                continue
            self.last_file_mtime[name] = mt
            obj = load_json(path)
            if obj is None:
                self.append_event(
                    source=f"file:{path.name}",
                    level="ERROR",
                    message="JSON parse failed",
                )
                continue

            current_payload = dict(obj)
            stale_sync_artifact = False
            stale_reason = ""
            if name in {"last_sync_status", "last_sync_status_live"}:
                written_dt = parse_local_datetime(obj.get("written_at"), self.tz_name)
                if written_dt is not None and written_dt.date() != local_today(self.tz_name):
                    stale_sync_artifact = True
                    stale_reason = "written_date_mismatch"
                    current_payload["stale_artifact"] = True
                    current_payload["stale_reason"] = stale_reason
                    current_payload["stale_checked_at"] = now_iso()

            self.latest[name] = current_payload
            if stale_sync_artifact:
                self.append_event(
                    source=f"file:{path.name}",
                    level="WARN",
                    message=f"stale_sync_artifact:{name}",
                    details={
                        "written_at": obj.get("written_at"),
                        "stale_reason": stale_reason,
                    },
                )
                continue

            if name == "live_health":
                if bool(obj.get("lag_detected", False)):
                    self.append_event(
                        source=f"file:{path.name}",
                        level="WARN",
                        message="lag_detected=true",
                        details={
                            "lagging_symbol_count": int(obj.get("lagging_symbol_count", 0) or 0),
                            "intraday_data_age_sec": obj.get("intraday_data_age_sec"),
                        },
                    )
                hard_stop_reason = str(obj.get("hard_stop_reason", "") or "").strip()
                if hard_stop_reason:
                    self.append_event(
                        source=f"file:{path.name}",
                        level="ERROR",
                        message=f"hard_stop_reason={hard_stop_reason}",
                    )
            else:
                ok = bool(obj.get("ok", True))
                status = str(obj.get("sync_completion_status", "") or "")
                err = str(obj.get("error", "") or "")
                level = sync_status_level(obj)
                if level != "INFO":
                    self.append_event(
                        source=f"file:{path.name}",
                        level=level,
                        message=f"sync_status={status or 'UNKNOWN'} ok={ok}",
                        details={
                            "sync_pending_message": obj.get("sync_pending_message"),
                            "error": err,
                            "error_type": obj.get("error_type"),
                            "written_at": obj.get("written_at"),
                        },
                    )

    def check_logs(self) -> None:
        for follower in self.followers:
            lines = follower.read_new_lines()
            if not lines:
                continue
            for ln in lines:
                if is_noise_log_line(ln):
                    continue
                if not LOG_KEYWORDS.search(ln):
                    continue
                self.append_event(
                    source=f"log:{follower.path.name}",
                    level=line_level(ln),
                    message=ln[-1200:],
                )

    def check_api(self) -> None:
        try:
            health = http_json(f"{self.api_base}/api/health", timeout=self.api_timeout_sec)
            state = http_json(f"{self.api_base}/api/state?compact=true", timeout=self.api_timeout_sec)
            self.latest["api_health"] = health
            self.latest["api_state_compact"] = state
            self.last_api_error = ""
            runtime = state.get("runtime_health", {}) if isinstance(state.get("runtime_health", {}), dict) else {}
            cfg = state.get("config", {}) if isinstance(state.get("config", {}), dict) else {}
            perf_mode = str(
                runtime.get("performance_mode")
                or cfg.get("performance_mode")
                or "normal"
            ).strip().lower()
            self.current_poll_sec = recommended_panel_poll_sec(self.poll_sec, perf_mode)

            health_errors = int(health.get("errors_count", 0) or 0)
            error_backlog = health.get("error_backlog", {}) if isinstance(health.get("error_backlog"), dict) else {}
            serving_backlog = health.get("serving_backlog", {}) if isinstance(health.get("serving_backlog"), dict) else {}
            backlog_count = int(error_backlog.get("count", health_errors) or 0)
            backlog_capped = bool(error_backlog.get("capped", False))
            recent_timeout_count = int(error_backlog.get("prediction_timeout_count_recent", 0) or 0)
            serving_timeout_count = int(serving_backlog.get("timeout_count_recent", 0) or 0)
            ws_serving_timeout_count = int(serving_backlog.get("ws_live_timeout_count_recent", 0) or 0)
            api_serving_timeout_count = int(serving_backlog.get("api_state_timeout_count_recent", 0) or 0)
            serving_busy_count = int(serving_backlog.get("busy_count_recent", 0) or 0)
            if recent_timeout_count > 0:
                sig = f"prediction_timeouts_recent={recent_timeout_count}"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/health",
                        level="ERROR",
                        message=sig,
                    )
            elif backlog_count > 0:
                sig = f"error_backlog_count={backlog_count}"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/health",
                        level="WARN",
                        message=sig,
                    )
            if backlog_capped:
                sig = "error_backlog_capped"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/health",
                        level="WARN",
                        message=sig,
                    )
            elif health_errors > 0 and backlog_count <= 0:
                self.append_event(
                    source="api:/api/health",
                    level="WARN",
                    message=f"errors_count={health_errors}",
                )
            if serving_timeout_count > 0:
                sig = f"serving_timeouts_recent={serving_timeout_count}"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/health",
                        level="WARN",
                        message=sig,
                    )
            if api_serving_timeout_count > 0:
                sig = f"api_state_timeouts_recent={api_serving_timeout_count}"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/health",
                        level="WARN",
                        message=sig,
                    )
            if ws_serving_timeout_count > 0:
                sig = f"ws_live_timeouts_recent={ws_serving_timeout_count}"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/health",
                        level="WARN",
                        message=sig,
                    )
            if serving_busy_count > 0:
                sig = f"serving_busy_recent={serving_busy_count}"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/health",
                        level="WARN",
                        message=sig,
                    )

            stale_count = int(health.get("stale_symbols_count", 0) or 0)
            if stale_count > 0:
                self.append_event(
                    source="api:/api/health",
                    level="WARN",
                    message=f"stale_symbols_count={stale_count}",
                )

            live_feed = health.get("live_feed", {}) if isinstance(health.get("live_feed", {}), dict) else {}
            live_feed_err = str(live_feed.get("error", "") or "").strip()
            if live_feed_err:
                self.append_event(
                    source="api:/api/health",
                    level="ERROR",
                    message=f"live_feed_error={live_feed_err}",
                )

            for provider_key in ("dhan_ws", "upstox_ws"):
                provider = runtime.get(provider_key, {}) if isinstance(runtime.get(provider_key), dict) else {}
                health_state = str(provider.get("health_state", "") or "").strip().upper()
                if health_state in {"CONNECTED_NO_VALID_QUOTES", "CONNECTED_NO_PRICE_CACHE"}:
                    sig = f"{provider_key}_degraded:{health_state}"
                    if sig not in self.seen_api_notices:
                        self.seen_api_notices.add(sig)
                        self.append_event(
                            source="api:/api/state",
                            level="WARN",
                            message=sig,
                        )

            shadow = state.get("shadow_execution", {}) if isinstance(state.get("shadow_execution"), dict) else {}
            stale_symbols = [
                str(sym or "").strip().upper()
                for sym in (shadow.get("stale_symbols") or [])
                if str(sym or "").strip()
            ]
            if stale_symbols:
                sig = f"shadow_stale_symbols={','.join(sorted(stale_symbols))}"
                if sig not in self.seen_api_notices:
                    self.seen_api_notices.add(sig)
                    self.append_event(
                        source="api:/api/state",
                        level="WARN",
                        message=sig,
                    )

            errs = state.get("errors", [])
            if isinstance(errs, list):
                for e in errs:
                    msg = str(e).strip()
                    if not msg or msg in self.seen_state_errors:
                        continue
                    self.seen_state_errors.add(msg)
                    self.append_event(
                        source="api:/api/state",
                        level="ERROR",
                        message=msg,
                    )
        except Exception as e:
            err = f"{type(e).__name__}:{e}"
            if err != self.last_api_error:
                self.last_api_error = err
                elapsed_sec = max(0.0, time.time() - float(self.start_ts))
                warmup = elapsed_sec < float(self.api_startup_grace_sec)
                self.append_event(
                    source="api",
                    level="WARN" if warmup else "ERROR",
                    message=f"{'api_warmup_unreachable' if warmup else 'api_unreachable'}:{err}",
                )

    def on_signal(self, signum: int, _frame: Any) -> None:
        self.stop_flag = True
        self.append_event(
            source="collector",
            level="WARN",
            message=f"received_signal:{signum}",
        )

    def check_existing_pid(self) -> None:
        if not self.pid_path.exists():
            return
        try:
            raw = self.pid_path.read_text(encoding="utf-8").strip()
            old_pid = int(raw)
            os.kill(old_pid, 0)
        except Exception:
            return
        raise RuntimeError(f"collector_already_running pid={old_pid}")

    def write_pid(self) -> None:
        self.pid_path.parent.mkdir(parents=True, exist_ok=True)
        self.pid_path.write_text(str(os.getpid()), encoding="utf-8")

    def remove_pid(self) -> None:
        try:
            if self.pid_path.exists():
                self.pid_path.unlink()
        except Exception:
            pass

    def closed_session_stop_reason(self, now_local: Optional[datetime] = None) -> str:
        live_health = self.latest.get("live_health", {})
        if not isinstance(live_health, dict):
            return ""
        phase = str(live_health.get("market_session_phase", "") or "").strip().upper()
        market_open_now = bool(live_health.get("market_open_now", False))
        if market_open_now:
            return ""
        if phase not in {"CLOSED", "POST_CLOSE", "POSTCLOSE", "SESSION_CLOSED"}:
            return ""
        now_local = now_local or datetime.now(ZoneInfo(self.tz_name))
        checked_at = parse_local_datetime(live_health.get("checked_at"), self.tz_name)
        if checked_at is not None and checked_at.date() != now_local.date():
            return ""
        return "market_closed_session"

    def run(self) -> int:
        self.check_existing_pid()
        self.write_pid()

        signal.signal(signal.SIGINT, self.on_signal)
        signal.signal(signal.SIGTERM, self.on_signal)

        self.append_event(
            source="collector",
            level="INFO",
            message="capture_resumed" if self.resumed else "capture_started",
            details={
                "deadline": self.deadline.isoformat(),
                "poll_sec": self.poll_sec,
                "api_base": self.api_base,
                "resumed": bool(self.resumed),
            },
        )
        self.check_json_files()
        immediate_stop_reason = self.closed_session_stop_reason(datetime.now(self.deadline.tzinfo))
        if immediate_stop_reason:
            self.append_event(
                source="collector",
                level="INFO",
                message=f"capture_finished:{immediate_stop_reason}",
            )
            self.flush(finished=True, stop_reason=immediate_stop_reason)
            return 0
        self.flush()

        stop_reason = ""
        try:
            while True:
                now_local = datetime.now(self.deadline.tzinfo)
                if now_local >= self.deadline:
                    stop_reason = "deadline_reached"
                    break
                if self.stop_flag:
                    stop_reason = "signal_stop"
                    break

                self.check_json_files()
                stop_reason = self.closed_session_stop_reason(now_local)
                if stop_reason:
                    break
                self.check_logs()
                self.check_api()
                self.flush()
                time.sleep(self.current_poll_sec)

            if not stop_reason:
                stop_reason = "stopped"
            self.append_event(
                source="collector",
                level="INFO",
                message=f"capture_finished:{stop_reason}",
            )
            self.flush(finished=True, stop_reason=stop_reason)
            return 0
        finally:
            self.remove_pid()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Temporary live panel error capture until target time.",
    )
    p.add_argument("--deadline", default="15:30", help="Local target clock time HH:MM (default: 15:30)")
    p.add_argument("--tz", default="Asia/Kolkata", help="Timezone for deadline (default: Asia/Kolkata)")
    p.add_argument("--poll-sec", type=float, default=15.0, help="Polling interval seconds (default: 15)")
    p.add_argument("--api-base", default=default_api_base(), help="Live gateway API base URL")
    p.add_argument("--api-timeout-sec", type=float, default=2.5, help="HTTP timeout seconds")
    p.add_argument("--api-startup-grace-sec", type=float, default=120.0, help="Treat API unreachable as warmup warning for this many seconds")
    p.add_argument("--bootstrap-bytes", type=int, default=0, help="Read this many bytes from end of watched logs at startup")
    p.add_argument("--output", default="", help="Output JSON file path")
    p.add_argument("--pid-file", default=str(DEFAULT_PID_PATH), help="PID file path")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        deadline = parse_deadline(str(args.deadline), str(args.tz))
    except Exception as e:
        print(f"Invalid --deadline/--tz: {e}", file=sys.stderr)
        return 2

    out_path, resume_payload = resolve_output_path(str(args.output), str(args.tz))

    collector = Collector(
        output_path=out_path,
        deadline=deadline,
        poll_sec=float(args.poll_sec),
        api_base=str(args.api_base),
        api_timeout_sec=float(args.api_timeout_sec),
        api_startup_grace_sec=float(args.api_startup_grace_sec),
        bootstrap_bytes=int(args.bootstrap_bytes),
        pid_path=Path(str(args.pid_file)).expanduser().resolve(),
        tz_name=str(args.tz),
        resume_payload=resume_payload,
    )

    try:
        return collector.run()
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 3
    except URLError as e:
        print(f"URL error: {e}", file=sys.stderr)
        return 4
    except Exception as e:
        print(f"collector_failed:{type(e).__name__}:{e}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
