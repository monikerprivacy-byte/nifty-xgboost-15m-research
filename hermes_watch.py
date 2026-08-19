#!/usr/bin/env python3
"""
Hermes Watch - SHAKTI Project File Change Monitor
Monitors critical files and notifies Hermes when important changes occur.
Runs as background process with --watch flag.
"""

import os, sys, time, json, hashlib
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
WATCH_STATE_FILE = PROJECT_ROOT / ".hermes_watch_state.json"
WATCH_OUTPUT_FILE = PROJECT_ROOT / ".hermes_watch_output.txt"

WATCH_TARGETS = {
    "model_health": {
        "paths": ["system_dna.json"],
        "check": "hash",
        "alert": "Model metrics changed - evaluation or retrain detected"
    },
    "live_health": {
        "paths": ["logs/live_health.json"],
        "check": "hash",
        "alert": "Live gateway health changed"
    },
    "active_context": {
        "paths": ["brain_details/07_ACTIVE_CONTEXT.md"],
        "check": "hash",
        "alert": "Brain active context updated"
    },
    "important_findings": {
        "paths": ["brain_details/IMPORTANT_FINDINGS.md"],
        "check": "size_grow",
        "alert": "New important findings detected"
    },
    "training_manifests": {
        "paths": [],
        "glob": "models/*/manifest.json",
        "check": "new_file",
        "alert": "New training run completed"
    },
    "error_logs": {
        "paths": [],
        "glob": "logs/*.log",
        "check": "error_pattern",
        "alert": "New errors detected in logs"
    },
    "trade_ledger": {
        "paths": ["data/live_trade_log.jsonl"],
        "check": "size_grow",
        "alert": "New trades recorded"
    },
    "config_changes": {
        "paths": ["settings.py", "live_gateway.py", "data/live_gateway_config.json"],
        "check": "hash",
        "alert": "Critical config/code file changed"
    }
}

def check_changes():
    state = {}
    if WATCH_STATE_FILE.exists():
        try:
            state = json.loads(WATCH_STATE_FILE.read_text())
        except (json.JSONDecodeError, ValueError):
            state = {}

    changes = []
    new_state = {}

    for key, cfg in WATCH_TARGETS.items():
        if cfg.get("glob"):
            paths = sorted(PROJECT_ROOT.glob(cfg["glob"]))
            cfg["paths"] = [str(p.relative_to(PROJECT_ROOT)) for p in paths]

        entry_states = {}
        for rel_path in cfg.get("paths", []):
            full = PROJECT_ROOT / rel_path
            if not full.exists():
                continue
            info = _check_file(full, cfg, state.get(key, {}).get(rel_path, {}))
            if info.get("changed"):
                changes.append({
                    "key": key,
                    "path": rel_path,
                    "reason": info["reason"],
                    "alert": cfg["alert"],
                    "timestamp": datetime.now().isoformat()
                })
            entry_states[rel_path] = info.get("state", {})

        new_state[key] = {
            "paths": entry_states,
            "last_check": time.time()
        }

    WATCH_STATE_FILE.write_text(json.dumps(new_state, indent=2, default=str))
    return changes

def _check_file(full_path, cfg, prev_state):
    try:
        stat = full_path.stat()
        content = full_path.read_bytes() if stat.st_size < 10_000_000 else b""
    except (OSError, PermissionError):
        return {"changed": False, "state": prev_state, "reason": "read_error"}

    current = {
        "mtime": stat.st_mtime,
        "size": stat.st_size,
        "hash": hashlib.md5(content).hexdigest() if cfg["check"] in ("hash", "size_grow") else ""
    }

    changed = False
    reason = ""

    if not prev_state:
        changed = True
        reason = "new file tracked"
    elif cfg["check"] == "hash" and current["hash"] != prev_state.get("hash", ""):
        changed = True
        reason = f"content changed (hash diff)"
    elif cfg["check"] == "size_grow" and current["size"] > prev_state.get("size", 0):
        growth = current["size"] - prev_state.get("size", 0)
        changed = True
        reason = f"file grew by {growth:,} bytes ({prev_state.get('size', 0):,} -> {current['size']:,})"
    elif cfg["check"] == "error_pattern":
        error_count = content.decode(errors="ignore").count("ERROR")
        if error_count > prev_state.get("error_count", 0):
            new_errors = error_count - prev_state.get("error_count", 0)
            changed = True
            reason = f"{new_errors} new ERROR lines found"
            current["error_count"] = error_count

    return {"changed": changed, "reason": reason, "state": current}

def notify(changes):
    lines = []
    lines.append(f"=== HERMES WATCH: {len(changes)} change(s) at {datetime.now().isoformat()} ===")
    for c in changes:
        lines.append(f"[{c['timestamp']}] {c['alert']}")
        lines.append(f"  File: {c['path']}")
        lines.append(f"  Why: {c['reason']}")
        lines.append("")
    if not changes:
        lines.append(f"[{datetime.now().isoformat()}] No changes detected.")
    output = "\n".join(lines)
    print(output)
    WATCH_OUTPUT_FILE.write_text(output + "\n")

if __name__ == "__main__":
    changes = check_changes()
    notify(changes)

    if "--watch" in sys.argv:
        interval = int(os.getenv("WATCH_INTERVAL", "60"))
        print(f"Watching every {interval}s. PID={os.getpid()}")
        while True:
            time.sleep(interval)
            try:
                changes = check_changes()
                if changes:
                    notify(changes)
            except KeyboardInterrupt:
                print("\nWatch stopped.")
                break
            except Exception as e:
                print(f"Watch error: {e}", file=sys.stderr)
