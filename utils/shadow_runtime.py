from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def _parse_iso_dt(value: Any) -> Optional[datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return None


def _best_iso_dt(*values: Any) -> Optional[datetime]:
    best: Optional[datetime] = None
    for raw in values:
        parsed = _parse_iso_dt(raw)
        if parsed is None:
            continue
        if best is None or parsed.timestamp() > best.timestamp():
            best = parsed
    return best


def _best_iso_text(*values: Any) -> str:
    best = _best_iso_dt(*values)
    return best.isoformat() if best is not None else ""


def iso_age_sec(value: Any, *, now_ts: Optional[float] = None) -> Optional[float]:
    dt = _parse_iso_dt(value)
    if dt is None:
        return None
    cur = float(time.time() if now_ts is None else now_ts)
    try:
        return max(0.0, float(cur) - float(dt.timestamp()))
    except Exception:
        return None


def read_json_dict(path: Path) -> Dict[str, Any]:
    attempts = 3
    for attempt in range(attempts):
        if not path.exists():
            if attempt < attempts - 1:
                time.sleep(0.02)
                continue
            return {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            if attempt < attempts - 1:
                time.sleep(0.02)
                continue
            return {}
        if isinstance(loaded, dict):
            return loaded
        if attempt < attempts - 1:
            time.sleep(0.02)
            continue
        return {}
    return {}


def read_pid_file(path: Path) -> Optional[int]:
    attempts = 3
    for attempt in range(attempts):
        if not path.exists():
            if attempt < attempts - 1:
                time.sleep(0.02)
                continue
            return None
        try:
            raw = str(path.read_text(encoding="utf-8")).strip()
        except Exception:
            if attempt < attempts - 1:
                time.sleep(0.02)
                continue
            return None
        if raw.isdigit():
            pid = int(raw)
            return pid if pid > 0 else None
        if attempt < attempts - 1:
            time.sleep(0.02)
            continue
        return None
    return None


def _candidate_pid_files(path: Path) -> list[Path]:
    candidates: list[Path] = [path]
    try:
        sibling_matches = sorted(path.parent.glob(f"{path.stem}_*{path.suffix}"))
    except Exception:
        sibling_matches = []
    for candidate in sibling_matches:
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _pid_is_zombie(pid: Optional[int]) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    try:
        result = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return False
    stat = str(result.stdout or "").strip().upper()
    if not stat:
        return False
    token = stat.split()[0]
    return "Z" in token


def pid_alive(pid: Optional[int]) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
    except Exception:
        return False
    if _pid_is_zombie(int(pid)):
        return False
    return True


def build_shadow_heartbeat_payload(
    *,
    daemon_pid: Optional[int],
    status: str,
    status_reason: str = "",
    market_session_active: bool = False,
    daemon_started_at: str = "",
    last_cycle_at: str = "",
    last_input_ts: str = "",
    last_prediction_ts: str = "",
    last_write_ts: str = "",
    frozen_slot_count: int = 0,
    auto_reset_pending_count: int = 0,
    watchdog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    now_iso = datetime.now().astimezone().isoformat()
    write_ts = str(last_write_ts or now_iso)
    payload: Dict[str, Any] = {
        "updated_at": write_ts,
        "daemon_pid": int(daemon_pid) if daemon_pid is not None else None,
        "daemon_started_at": str(daemon_started_at or ""),
        "status": str(status or "").strip().upper(),
        "status_reason": str(status_reason or "").strip(),
        "market_session_active": bool(market_session_active),
        "last_cycle_at": str(last_cycle_at or ""),
        "last_input_ts": str(last_input_ts or ""),
        "last_prediction_ts": str(last_prediction_ts or ""),
        "last_progress_at": _best_iso_text(last_cycle_at, last_prediction_ts, last_input_ts),
        "last_write_ts": write_ts,
        "frozen_slot_count": int(max(0, int(frozen_slot_count or 0))),
        "auto_reset_pending_count": int(max(0, int(auto_reset_pending_count or 0))),
    }
    if isinstance(watchdog, dict) and watchdog:
        payload["watchdog"] = dict(watchdog)
    return payload


def shadow_runtime_status_from_files(
    pid_file: Path,
    heartbeat_path: Path,
    *,
    stale_after_sec: float,
    startup_grace_sec: Optional[float] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    heartbeat = read_json_dict(heartbeat_path)
    heartbeat_pid_raw = heartbeat.get("daemon_pid")
    heartbeat_pid: Optional[int] = None
    try:
        if heartbeat_pid_raw not in (None, ""):
            heartbeat_pid = int(heartbeat_pid_raw)
    except Exception:
        heartbeat_pid = None
    resolved_pid_file = pid_file
    pid = read_pid_file(pid_file)
    if heartbeat_pid is not None and (pid is None or heartbeat_pid != pid):
        for candidate in _candidate_pid_files(pid_file):
            if candidate == pid_file:
                continue
            candidate_pid = read_pid_file(candidate)
            if candidate_pid is None or candidate_pid != heartbeat_pid:
                continue
            resolved_pid_file = candidate
            pid = candidate_pid
            break
    elif pid is None:
        sibling_candidates = [candidate for candidate in _candidate_pid_files(pid_file) if candidate != pid_file]
        if len(sibling_candidates) == 1:
            candidate_pid = read_pid_file(sibling_candidates[0])
            if candidate_pid is not None:
                resolved_pid_file = sibling_candidates[0]
                pid = candidate_pid
    running = pid_alive(pid)
    if not running and heartbeat_pid is not None and heartbeat_pid != pid and pid_alive(heartbeat_pid):
        pid = int(heartbeat_pid)
        running = True
    heartbeat_status = str(heartbeat.get("status", "") or "").strip().upper()
    heartbeat_last_at = _best_iso_text(
        heartbeat.get("last_write_ts"),
        heartbeat.get("updated_at"),
        heartbeat.get("last_cycle_at"),
    )
    heartbeat_age_sec = iso_age_sec(heartbeat_last_at, now_ts=now_ts)
    progress_last_at = _best_iso_text(
        heartbeat.get("last_progress_at"),
        heartbeat.get("last_cycle_at"),
        heartbeat.get("last_prediction_ts"),
        heartbeat.get("last_input_ts"),
    )
    progress_age_sec = iso_age_sec(progress_last_at, now_ts=now_ts)
    stale_after = max(15.0, float(stale_after_sec or 0.0))
    startup_grace = max(stale_after, float(startup_grace_sec or max(stale_after * 8.0, 720.0)))
    heartbeat_fresh = bool(
        heartbeat_last_at
        and heartbeat_age_sec is not None
        and float(heartbeat_age_sec) <= stale_after
    )
    bootstrap_age_sec = iso_age_sec(str(heartbeat.get("daemon_started_at", "") or "").strip(), now_ts=now_ts)
    bootstrap_grace_active = bool(
        running
        and heartbeat_status == "STARTING"
        and bootstrap_age_sec is not None
        and float(bootstrap_age_sec) <= startup_grace
    )
    should_restart = False
    restart_reason = ""
    if not running:
        if pid is not None or heartbeat:
            should_restart = True
            restart_reason = "shadow_pid_not_running"
    elif heartbeat_status == "STARTING" and heartbeat:
        if not heartbeat_fresh:
            should_restart = True
            restart_reason = f"shadow_heartbeat_age_gt_{int(round(stale_after))}s"
        elif (
            bootstrap_age_sec is not None
            and float(bootstrap_age_sec) > startup_grace
            and progress_age_sec is not None
            and float(progress_age_sec) > startup_grace
        ):
            should_restart = True
            restart_reason = f"shadow_startup_age_gt_{int(round(startup_grace))}s"
    elif heartbeat and not heartbeat_fresh:
        should_restart = True
        restart_reason = f"shadow_heartbeat_age_gt_{int(round(stale_after))}s"
    return {
        "daemon_pid": int(pid) if pid is not None else None,
        "daemon_running": bool(running),
        "pid_file_present": bool(resolved_pid_file.exists()),
        "pid_file_path": str(resolved_pid_file),
        "heartbeat_file_present": bool(heartbeat_path.exists()),
        "heartbeat_last_at": heartbeat_last_at,
        "heartbeat_age_sec": round(float(heartbeat_age_sec), 3) if heartbeat_age_sec is not None else None,
        "heartbeat_fresh": bool(heartbeat_fresh),
        "heartbeat_status": heartbeat_status,
        "heartbeat_status_reason": str(heartbeat.get("status_reason", "") or "").strip(),
        "market_session_active": bool(heartbeat.get("market_session_active", False)),
        "daemon_started_at": str(heartbeat.get("daemon_started_at", "") or "").strip(),
        "last_input_ts": str(heartbeat.get("last_input_ts", "") or "").strip(),
        "last_prediction_ts": str(heartbeat.get("last_prediction_ts", "") or "").strip(),
        "last_progress_at": progress_last_at,
        "progress_age_sec": round(float(progress_age_sec), 3) if progress_age_sec is not None else None,
        "bootstrap_age_sec": round(float(bootstrap_age_sec), 3) if bootstrap_age_sec is not None else None,
        "startup_grace_sec": round(float(startup_grace), 3),
        "bootstrap_grace_active": bool(bootstrap_grace_active),
        "last_write_ts": str(heartbeat.get("last_write_ts", "") or "").strip(),
        "frozen_slot_count": int(heartbeat.get("frozen_slot_count", 0) or 0),
        "auto_reset_pending_count": int(heartbeat.get("auto_reset_pending_count", 0) or 0),
        "should_restart": bool(should_restart),
        "restart_reason": str(restart_reason or ""),
    }


def write_shadow_heartbeat(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = payload if isinstance(payload, dict) else {}
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(safe, indent=2), encoding="utf-8")
    tmp_path.replace(path)
