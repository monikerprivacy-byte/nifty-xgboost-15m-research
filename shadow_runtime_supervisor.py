from __future__ import annotations

import argparse
import contextlib
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from utils.shadow_runtime import pid_alive, read_pid_file, shadow_runtime_status_from_files


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_now_iso()} {message.rstrip()}\n")


def _terminate_pid(pid: Optional[int], *, timeout_sec: float = 8.0) -> None:
    if pid is None or int(pid) <= 0:
        return
    try:
        os.kill(int(pid), signal.SIGTERM)
    except Exception:
        return
    deadline = time.time() + max(1.0, float(timeout_sec))
    while time.time() < deadline:
        if not pid_alive(int(pid)):
            return
        time.sleep(0.2)
    with contextlib.suppress(Exception):
        os.kill(int(pid), signal.SIGKILL)


class ShadowRuntimeSupervisor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root_dir = Path(args.root_dir).resolve()
        self.supervisor_pid_file = Path(args.supervisor_pid_file).resolve()
        self.shadow_pid_file = Path(args.shadow_pid_file).resolve()
        self.snapshot_pid_file = Path(args.snapshot_pid_file).resolve()
        self.heartbeat_file = Path(args.heartbeat_file).resolve()
        self.shadow_script = Path(args.shadow_script).resolve()
        self.snapshot_script = Path(args.snapshot_script).resolve()
        self.shadow_log_file = Path(args.shadow_log_file).resolve()
        self.snapshot_log_file = Path(args.snapshot_log_file).resolve()
        self.supervisor_log_file = Path(args.supervisor_log_file).resolve()
        self.snapshot_enabled = bool(args.snapshot_enabled)
        self.poll_sec = max(2.0, float(args.poll_sec))
        self.restart_cooldown_sec = max(5.0, float(args.restart_cooldown_sec))
        self.heartbeat_stale_sec = max(15.0, float(args.heartbeat_stale_sec))
        self.snapshot_watch_sec = max(30.0, float(args.snapshot_watch_sec))
        self.snapshot_src_db = str(Path(args.snapshot_src_db).resolve())
        self.snapshot_dst_dir = str(Path(args.snapshot_dst_dir).resolve())
        self.snapshot_dst_db = str(Path(args.snapshot_dst_db).resolve())
        self.shadow_args = list(args.shadow_args or [])
        self.shadow_proc: Optional[subprocess.Popen] = None
        self.snapshot_proc: Optional[subprocess.Popen] = None
        self.stop_requested = False
        self.last_shadow_restart_at = 0.0
        self.last_snapshot_restart_at = 0.0

    def log(self, message: str) -> None:
        _append_log(self.supervisor_log_file, message)

    def _popen_with_log(
        self,
        cmd: list[str],
        *,
        env: Optional[dict[str, str]] = None,
        log_path: Path,
    ) -> subprocess.Popen:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("a", encoding="utf-8")
        return subprocess.Popen(
            cmd,
            cwd=str(self.root_dir),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            close_fds=True,
        )

    def _read_shadow_pid(self) -> Optional[int]:
        return read_pid_file(self.shadow_pid_file)

    def _read_snapshot_pid(self) -> Optional[int]:
        return read_pid_file(self.snapshot_pid_file)

    def _reap_children(self) -> None:
        for attr_name, label in (("shadow_proc", "shadow"), ("snapshot_proc", "snapshot")):
            proc = getattr(self, attr_name)
            if proc is None:
                continue
            rc = proc.poll()
            if rc is None:
                continue
            self.log(f"{label}_exit pid={proc.pid} rc={rc}")
            setattr(self, attr_name, None)

    def _clear_shadow_files(self) -> None:
        with contextlib.suppress(Exception):
            self.shadow_pid_file.unlink()
        with contextlib.suppress(Exception):
            self.heartbeat_file.unlink()

    def _clear_snapshot_files(self) -> None:
        with contextlib.suppress(Exception):
            self.snapshot_pid_file.unlink()

    def _launch_shadow(self) -> int:
        self.shadow_log_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(self.shadow_script), *self.shadow_args]
        self.shadow_proc = self._popen_with_log(cmd, env=os.environ.copy(), log_path=self.shadow_log_file)
        self.shadow_pid_file.write_text(f"{self.shadow_proc.pid}\n", encoding="utf-8")
        self.last_shadow_restart_at = time.time()
        self.log(f"shadow_launch pid={self.shadow_proc.pid} cmd={cmd}")
        return int(self.shadow_proc.pid)

    def _launch_snapshot(self) -> int:
        env = os.environ.copy()
        env.update(
            {
                "SRC_DB": self.snapshot_src_db,
                "DST_DIR": self.snapshot_dst_dir,
                "DST_DB": self.snapshot_dst_db,
                "WATCH_SEC": str(int(self.snapshot_watch_sec)),
                "SHADOW_PID_FILE": str(self.shadow_pid_file),
            }
        )
        cmd = ["/bin/bash", str(self.snapshot_script)]
        self.snapshot_proc = self._popen_with_log(cmd, env=env, log_path=self.snapshot_log_file)
        self.snapshot_pid_file.write_text(f"{self.snapshot_proc.pid}\n", encoding="utf-8")
        self.last_snapshot_restart_at = time.time()
        self.log(f"snapshot_launch pid={self.snapshot_proc.pid} watch_sec={self.snapshot_watch_sec}")
        return int(self.snapshot_proc.pid)

    def ensure_shadow_running(self, *, force_restart: bool = False) -> Optional[int]:
        self._reap_children()
        runtime = shadow_runtime_status_from_files(
            self.shadow_pid_file,
            self.heartbeat_file,
            stale_after_sec=self.heartbeat_stale_sec,
        )
        current_pid = runtime.get("daemon_pid")
        healthy = bool(runtime.get("daemon_running")) and not bool(runtime.get("should_restart"))
        if healthy and not force_restart:
            return int(current_pid) if current_pid else None
        if current_pid:
            self.log(
                "shadow_restart "
                f"pid={current_pid} reason={runtime.get('restart_reason') or 'force_restart'}"
            )
            _terminate_pid(int(current_pid))
        self._clear_shadow_files()
        return self._launch_shadow()

    def ensure_snapshot_running(self, *, force_restart: bool = False) -> Optional[int]:
        self._reap_children()
        if not self.snapshot_enabled:
            return None
        shadow_pid = self._read_shadow_pid()
        if not pid_alive(shadow_pid):
            existing_snapshot_pid = self._read_snapshot_pid()
            if existing_snapshot_pid:
                _terminate_pid(existing_snapshot_pid)
                self._clear_snapshot_files()
            return None
        current_pid = self._read_snapshot_pid()
        if current_pid and pid_alive(current_pid) and not force_restart:
            return int(current_pid)
        if current_pid:
            self.log(f"snapshot_restart pid={current_pid} reason=force_or_dead")
            _terminate_pid(int(current_pid))
            self._clear_snapshot_files()
        return self._launch_snapshot()

    def request_stop(self, signum: int, _frame: object) -> None:
        self.stop_requested = True
        self.log(f"supervisor_signal signum={signum}")

    def shutdown(self) -> None:
        snapshot_pid = self._read_snapshot_pid()
        if snapshot_pid:
            _terminate_pid(snapshot_pid)
        self._clear_snapshot_files()
        shadow_pid = self._read_shadow_pid()
        if shadow_pid:
            _terminate_pid(shadow_pid)
        self._clear_shadow_files()
        with contextlib.suppress(Exception):
            self.supervisor_pid_file.unlink()
        self.log("supervisor_stopped")

    def run(self) -> int:
        self.supervisor_pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        self.log(
            "supervisor_started "
            f"snapshot_enabled={int(self.snapshot_enabled)} stale_after_sec={self.heartbeat_stale_sec}"
        )
        self.ensure_shadow_running(force_restart=False)
        self.ensure_snapshot_running(force_restart=False)
        while not self.stop_requested:
            self._reap_children()
            now = time.time()
            runtime = shadow_runtime_status_from_files(
                self.shadow_pid_file,
                self.heartbeat_file,
                stale_after_sec=self.heartbeat_stale_sec,
            )
            shadow_unhealthy = not bool(runtime.get("daemon_running")) or bool(runtime.get("should_restart"))
            if shadow_unhealthy and now - float(self.last_shadow_restart_at or 0.0) >= self.restart_cooldown_sec:
                self.ensure_shadow_running(force_restart=True)
                # Snapshot follows daemon pid file. Restart it after daemon restart.
                self.ensure_snapshot_running(force_restart=True)
            elif self.snapshot_enabled and now - float(self.last_snapshot_restart_at or 0.0) >= self.restart_cooldown_sec:
                self.ensure_snapshot_running(force_restart=False)
            time.sleep(self.poll_sec)
        self.shutdown()
        return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Supervise shadow daemon + snapshot refresher.")
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--supervisor-pid-file", required=True)
    parser.add_argument("--shadow-pid-file", required=True)
    parser.add_argument("--snapshot-pid-file", required=True)
    parser.add_argument("--heartbeat-file", required=True)
    parser.add_argument("--shadow-script", required=True)
    parser.add_argument("--snapshot-script", required=True)
    parser.add_argument("--shadow-log-file", required=True)
    parser.add_argument("--snapshot-log-file", required=True)
    parser.add_argument("--supervisor-log-file", required=True)
    parser.add_argument("--heartbeat-stale-sec", type=float, default=120.0)
    parser.add_argument("--poll-sec", type=float, default=5.0)
    parser.add_argument("--restart-cooldown-sec", type=float, default=12.0)
    parser.add_argument("--snapshot-enabled", type=int, default=1)
    parser.add_argument("--snapshot-watch-sec", type=float, default=180.0)
    parser.add_argument("--snapshot-src-db", required=True)
    parser.add_argument("--snapshot-dst-dir", required=True)
    parser.add_argument("--snapshot-dst-db", required=True)
    parser.add_argument("--shadow-args", nargs=argparse.REMAINDER)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    supervisor = ShadowRuntimeSupervisor(args)
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
