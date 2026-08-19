#!/usr/bin/env python3
"""Low-resource, resumable evidence profiling for SHAKTI historical data."""
from __future__ import annotations

import gzip
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_output"
INVENTORY = OUT / "chunked_dump_research_latest.json"
STATE = OUT / "historical_research_queue_state.json"
REPORT = OUT / "historical_research_queue_latest.json"


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def _queue() -> list[dict[str, Any]]:
    inventory = _load(INVENTORY)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in inventory.get("chunks", []) if isinstance(inventory.get("chunks"), list) else []:
        for name in chunk.get("files", []) if isinstance(chunk, dict) else []:
            if name in seen:
                continue
            seen.add(name)
            rows.append({"path": name, "group": chunk.get("group"), "chunk_id": chunk.get("chunk_id")})
    return rows


def _json_lines(path: Path) -> Iterable[str]:
    if path.name.lower().endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            yield from handle
    else:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            yield from handle


def _profile_jsonl(path: Path, max_lines: int) -> dict[str, Any]:
    keys: Counter[str] = Counter()
    event_types: Counter[str] = Counter()
    dates: Counter[str] = Counter()
    valid = invalid = 0
    for idx, line in enumerate(_json_lines(path)):
        if idx >= max_lines:
            break
        try:
            row = json.loads(line)
        except Exception:
            invalid += 1
            continue
        if not isinstance(row, dict):
            invalid += 1
            continue
        valid += 1
        keys.update(str(k) for k in row.keys())
        event = row.get("event") or row.get("type") or row.get("event_type") or row.get("kind")
        if event:
            event_types[str(event)[:80]] += 1
        raw_date = row.get("date") or row.get("ts_iso") or row.get("generated_at") or row.get("timestamp") or row.get("ts")
        if raw_date:
            if isinstance(raw_date, (int, float)) or (isinstance(raw_date, str) and raw_date.isdigit()):
                try:
                    value = float(raw_date)
                    if value > 10_000_000_000:
                        value /= 1000.0
                    date_key = datetime.fromtimestamp(value).date().isoformat()
                except Exception:
                    date_key = "unparsed_epoch"
            else:
                date_key = str(raw_date)[:10]
            dates[date_key] += 1
    return {
        "mode": "bounded_stream_profile",
        "max_lines": max_lines,
        "valid_rows": valid,
        "invalid_rows": invalid,
        "top_keys": keys.most_common(40),
        "event_types": event_types.most_common(30),
        "date_hints": sorted(dates.keys())[:100],
        "complete_file_scan": valid + invalid < max_lines,
    }


def _profile_duckdb(path: Path) -> dict[str, Any]:
    import duckdb

    con = duckdb.connect(str(path), read_only=True)
    try:
        con.execute("SET threads TO 1")
        con.execute("SET memory_limit = '2GB'")
        tables = [str(row[0]) for row in con.execute("SHOW TABLES").fetchall()]
        profiles = []
        for table in tables[:30]:
            quoted = '"' + table.replace('"', '""') + '"'
            columns = [str(row[1]) for row in con.execute(f"PRAGMA table_info({quoted})").fetchall()]
            item: dict[str, Any] = {"table": table, "column_count": len(columns), "columns": columns[:80]}
            date_col = next((c for c in ("date", "ts", "timestamp", "datetime") if c in columns), None)
            if date_col:
                qcol = '"' + date_col.replace('"', '""') + '"'
                try:
                    lo, hi = con.execute(f"SELECT min({qcol}), max({qcol}) FROM {quoted}").fetchone()
                    item.update({"coverage_column": date_col, "min": str(lo), "max": str(hi)})
                except Exception as exc:
                    item["coverage_error"] = type(exc).__name__
            profiles.append(item)
        return {"mode": "read_only_schema_coverage", "tables": profiles}
    finally:
        con.close()


def _profile(path: Path, max_lines: int) -> dict[str, Any]:
    if path.suffix == ".duckdb":
        return _profile_duckdb(path)
    if path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        return _profile_jsonl(path, max_lines=max_lines)
    return {"mode": "metadata_only", "size_bytes": path.stat().st_size}


def run_next(max_load: float = 4.0, max_lines: int = 50000) -> dict[str, Any]:
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    state = _load(STATE)
    queue = _queue()
    if load > max_load:
        result = {"generated_at": datetime.now().isoformat(), "status": "skipped_high_load", "load_1m": round(load, 2)}
        _save(REPORT, result)
        return result

    completed = set(state.get("completed", []))
    failed = state.get("failed", {}) if isinstance(state.get("failed"), dict) else {}
    item = next((row for row in queue if row["path"] not in completed and int(failed.get(row["path"], 0)) < 3), None)
    if item is None:
        status = "complete" if len(completed) >= len(queue) else "blocked_failures"
        result = {"generated_at": datetime.now().isoformat(), "status": status, "queue_total": len(queue), "completed": len(completed), "failed": failed}
        _save(REPORT, result)
        return result

    path = Path(item["path"])
    try:
        profile = _profile(path, max_lines=max(1000, min(max_lines, 100000)))
        completed.add(str(path))
        status = "profiled"
        error = ""
    except Exception as exc:
        failed[str(path)] = int(failed.get(str(path), 0)) + 1
        profile = {}
        status = "failed_retryable" if failed[str(path)] < 3 else "failed_bounded"
        error = f"{type(exc).__name__}: {str(exc)[:240]}"

    state.update({
        "updated_at": datetime.now().isoformat(),
        "inventory_generated_at": _load(INVENTORY).get("generated_at"),
        "completed": sorted(completed),
        "failed": failed,
        "last_path": str(path),
        "last_status": status,
    })
    _save(STATE, state)
    result = {
        "generated_at": state["updated_at"], "status": status, "load_1m": round(load, 2),
        "queue_total": len(queue), "completed": len(completed), "remaining": max(0, len(queue) - len(completed)),
        "item": item, "profile": profile, "error": error,
        "claim_guard": "profiling coverage is not pattern validation or model improvement proof",
    }
    _save(REPORT, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run_next(), indent=2))
