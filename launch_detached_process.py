from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch a process in a detached session and print its pid."
    )
    parser.add_argument("--cwd", default=".", help="Working directory for the child process.")
    parser.add_argument(
        "--log-file",
        required=True,
        help="File to receive combined stdout/stderr from the child process.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute after '--'.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cmd = list(args.command or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("missing command", file=sys.stderr)
        return 2

    cwd = Path(args.cwd).resolve()
    log_path = Path(args.log_file).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    with log_path.open("ab") as log_fh, open(os.devnull, "rb") as devnull:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=devnull,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    print(proc.pid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
