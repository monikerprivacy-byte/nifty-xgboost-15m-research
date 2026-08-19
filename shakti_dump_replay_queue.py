#!/usr/bin/env python3
"""Resumable, off-market queue for the existing historical replay/audit scripts.

This queue never changes model files, system_dna, broker settings, or live
execution state. It is deliberately one process at a time so a 16 GB Mac can
finish evidence collection without competing with the live gateway.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_output"
STATE = OUT / "dump_replay_runner_state.json"
REPORT = OUT / "dump_replay_runner_latest.json"
MARKER_DIR = OUT / "dump_replay_markers"
API_BASE = os.environ.get("SHAKTI_LIVE_API", "http://127.0.0.1:8900").rstrip("/")
MAX_RUNTIME_SEC = max(300, int(os.environ.get("SHAKTI_DUMP_REPLAY_TIMEOUT_SEC", "1800")))

JOBS = (
    "analyze_shadow_ultra_past_compare.py",
    "analyze_ultra_tree_inspection.py",
    "analyze_live_index_modern_dump_replay.py",
    "sandbox_cepe_specialist_old_dump_compare.py",
    "sandbox_cepe_specialist_dump_router_compare.py",
)


def _now() -> str:
    return datetime.now().isoformat()


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _health() -> dict[str, Any]:
    try:
        req = urllib.request.Request(f"{API_BASE}/api/health", method="GET")
        with urllib.request.urlopen(req, timeout=3) as response:
            value = json.loads(response.read().decode("utf-8"))
            return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _runtime_ok(max_load: float) -> tuple[bool, str]:
    load_1m = float(os.getloadavg()[0]) if hasattr(os, "getloadavg") else 0.0
    if load_1m > float(max_load):
        return False, f"load_1m={load_1m:.2f}>{float(max_load):.2f}"
    try:
        import psutil

        available_gb = float(psutil.virtual_memory().available) / (1024 ** 3)
    except Exception:
        available_gb = 0.0
    if available_gb <= 0.0:
        return False, "memory_unknown_fail_closed"
    if available_gb < 3.0:
        return False, f"available_gb={available_gb:.2f}<3.00"
    return True, f"load_1m={load_1m:.2f},available_gb={available_gb:.2f}"


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def _job_key(name: str) -> str:
    return Path(name).stem


def _initial_state() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": _now(),
        "queue": list(JOBS),
        "completed": [],
        "failed": [],
        "active": {},
        "promotion_allowed": False,
        "claim_guard": "runner completion is evidence only; each output still needs source/sample/cost/holdout validation",
    }


def _poll_active(state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    active = state.get("active") if isinstance(state.get("active"), dict) else {}
    if not active:
        return state, False
    pid = active.get("pid")
    marker = Path(str(active.get("marker") or ""))
    name = str(active.get("job") or "")
    started = float(active.get("started_epoch", 0.0) or 0.0)
    if marker.exists():
        result = _load(marker)
        result.update({"job": name, "finished_at": _now()})
        if int(result.get("returncode", 1) or 1) == 0:
            state.setdefault("completed", []).append(result)
        else:
            state.setdefault("failed", []).append(result)
        state["active"] = {}
        return state, True
    if not _pid_alive(pid):
        state.setdefault("failed", []).append({
            "job": name,
            "status": "worker_exit_without_marker",
            "returncode": None,
            "finished_at": _now(),
        })
        state["active"] = {}
        return state, True
    if started and time.time() - started > MAX_RUNTIME_SEC:
        try:
            os.killpg(int(pid), signal.SIGTERM)
        except Exception:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except Exception:
                pass
        state.setdefault("failed", []).append({
            "job": name,
            "status": "timeout_killed",
            "timeout_sec": MAX_RUNTIME_SEC,
            "finished_at": _now(),
        })
        state["active"] = {}
        return state, True
    return state, False


def _worker(job: str, marker: Path, log_path: Path) -> int:
    started = _now()
    script = ROOT / job
    result: dict[str, Any] = {
        "job": job,
        "script": str(script),
        "started_at": started,
        "status": "started",
        "promotion_allowed": False,
    }
    try:
        if not script.exists():
            raise FileNotFoundError(str(script))
        env = os.environ.copy()
        env.update({
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "VECLIB_MAXIMUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "POLARS_MAX_THREADS": "2",
            "SHAKTI_DUCKDB_THREADS": "1",
            "SHAKTI_DUCKDB_MEMORY_LIMIT": "3GB",
            "DUCKDB_READ_MODE": "readonly",
        })
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as handle:
            proc = subprocess.run(
                [sys.executable, "-u", str(script)],
                cwd=str(ROOT),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        result.update({
            "returncode": int(proc.returncode),
            "status": "completed" if proc.returncode == 0 else "failed",
            "log": str(log_path),
        })
    except Exception as exc:
        result.update({"returncode": 1, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    result["finished_at"] = _now()
    _save(marker, result)
    return int(result.get("returncode", 1) or 1)


def run_next(max_load: float = 4.0) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    MARKER_DIR.mkdir(parents=True, exist_ok=True)
    state = _load(STATE) or _initial_state()
    state.setdefault("queue", list(JOBS))
    state.setdefault("completed", [])
    state.setdefault("failed", [])
    state.setdefault("active", {})
    state["promotion_allowed"] = False
    state, changed = _poll_active(state)
    active = state.get("active") if isinstance(state.get("active"), dict) else {}
    if active:
        result = {"status": "running", "active": active}
        state["updated_at"] = _now()
        _save(STATE, state)
        _save(REPORT, {"generated_at": _now(), **result, "promotion_allowed": False})
        return result

    health = _health()
    if not health:
        result = {"status": "blocked_no_gateway_health", "reason": "gateway health unavailable"}
    elif bool(health.get("market_open_now")) or str(health.get("market_session_phase", "")).upper() in {"MARKET", "OPEN"}:
        result = {"status": "blocked_market_open", "reason": "historical replay is off-market only"}
    else:
        ok, reason = _runtime_ok(max_load)
        if not ok:
            result = {"status": "skipped_low_resource", "reason": reason}
        else:
            completed_names = {str(item.get("job")) for item in state.get("completed", []) if isinstance(item, dict)}
            failed_counts = Counter(
                str(item.get("job"))
                for item in state.get("failed", [])
                if isinstance(item, dict) and str(item.get("job") or "")
            )
            retryable = {
                name for name in state["queue"]
                if name not in completed_names and int(failed_counts.get(name, 0)) < 3
            }
            job = next((name for name in state["queue"] if name in retryable), None)
            if job is None:
                result = {
                    "status": "complete" if len(completed_names) >= len(state["queue"]) else "blocked_failures",
                    "completed": sorted(completed_names),
                    "failed": sorted(name for name, count in failed_counts.items() if int(count) >= 3),
                    "retryable_failures": sorted(name for name, count in failed_counts.items() if int(count) < 3),
                }
            else:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                marker = MARKER_DIR / f"{_job_key(job)}_{stamp}.json"
                log_path = OUT / f"dump_replay_{_job_key(job)}.out"
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", job, "--marker", str(marker), "--log", str(log_path)]
                proc = subprocess.Popen(cmd, cwd=str(ROOT), env=os.environ.copy(), start_new_session=True)
                state["active"] = {
                    "job": job,
                    "pid": int(proc.pid),
                    "marker": str(marker),
                    "log": str(log_path),
                    "started_at": _now(),
                    "started_epoch": time.time(),
                    "timeout_sec": MAX_RUNTIME_SEC,
                }
                result = {"status": "started", "active": state["active"]}

    state["updated_at"] = _now()
    _save(STATE, state)
    _save(REPORT, {"generated_at": _now(), **result, "promotion_allowed": False})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default="")
    parser.add_argument("--marker", default="")
    parser.add_argument("--log", default="")
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(_worker(args.worker, Path(args.marker), Path(args.log)))
    print(json.dumps(run_next(), indent=2, default=str))


if __name__ == "__main__":
    main()
