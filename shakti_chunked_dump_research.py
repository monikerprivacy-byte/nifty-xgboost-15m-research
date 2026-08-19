#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
REPORT_JSON = OUTPUT_DIR / "chunked_dump_research_latest.json"
REPORT_MD = OUTPUT_DIR / "chunked_dump_research_latest.md"
STATUS_JSON = OUTPUT_DIR / "chunked_dump_research_status_latest.json"

SCAN_ROOTS = [
    PROJECT_ROOT / "data",
    PROJECT_ROOT / "logs",
    PROJECT_ROOT / "artifacts",
    PROJECT_ROOT / "models" / "archive",
]

FAST_PATTERNS = [
    "data/*.duckdb",
    "data/shadow_db_runtime/*.duckdb",
    "data/backfill_stage/*.duckdb",
    "data/recovery_test/*.duckdb",
    "data/recovery_archives/*/*.duckdb",
    "data/live_intraday_snapshots.jsonl",
    "data/data feed/*.jsonl",
    "data/live_market_archive/date=*/session=*/*.jsonl*",
    "data/option_chain_archive/raw/date=*/*.jsonl",
    "artifacts/research/*.parquet",
    "artifacts/pre_big_change_freeze/*/*.duckdb",
    "logs/live_market_dump_*.jsonl.gz",
    "logs/shadow_intraday_index_15m_predictions*.jsonl",
    "logs/reversal_diagnostics_*.jsonl",
]

SUFFIX_KINDS = {
    ".duckdb": "duckdb",
    ".parquet": "parquet",
    ".jsonl": "jsonl",
    ".gz": "compressed_jsonl",
    ".csv": "csv",
}


def _low_cpu_ok(max_load: float = 4.0) -> tuple[bool, str]:
    try:
        load_1m = os.getloadavg()[0]
        return load_1m <= max_load, f"load_1m={load_1m:.2f}, max={max_load:.2f}"
    except Exception as exc:
        return True, f"load_unknown:{type(exc).__name__}"


def _kind(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".jsonl.gz"):
        return "compressed_jsonl"
    for suffix, kind in SUFFIX_KINDS.items():
        if name.endswith(suffix):
            return kind
    if "dump" in name:
        return "dump"
    if "snapshot" in name:
        return "snapshot"
    return "other"


def _date_hint(path: Path) -> str:
    text = str(path)
    patterns = [
        r"date=(20\d{2}-\d{2}-\d{2})",
        r"(20\d{2}-\d{2}-\d{2})",
        r"(20\d{6})",
    ]
    for pattern in patterns:
        m = re.search(pattern, text)
        if not m:
            continue
        value = m.group(1)
        if len(value) == 8 and value.isdigit():
            return f"{value[:4]}-{value[4:6]}-{value[6:8]}"
        return value
    return ""


def _interesting(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith((".duckdb", ".parquet", ".jsonl", ".jsonl.gz", ".csv")):
        return True
    return "dump" in name or "snapshot" in name


def _candidate_paths(deep_scan: bool = False) -> List[Path]:
    if deep_scan:
        paths: List[Path] = []
        for root in SCAN_ROOTS:
            if root.exists():
                paths.extend([p for p in root.rglob("*") if p.is_file() and _interesting(p)])
        return paths
    seen: set[str] = set()
    paths = []
    for pattern in FAST_PATTERNS:
        for path in PROJECT_ROOT.glob(pattern):
            key = str(path)
            if key in seen or not path.is_file() or not _interesting(path):
                continue
            seen.add(key)
            paths.append(path)
    return paths


def _inventory(max_files: int = 240, deep_scan: bool = False) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in _candidate_paths(deep_scan=deep_scan):
        try:
            st = path.stat()
        except OSError:
            continue
        rows.append({
            "path": str(path),
            "kind": _kind(path),
            "bytes": int(st.st_size),
            "size_mb": round(st.st_size / (1024 * 1024), 2),
            "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(),
            "date_hint": _date_hint(path),
        })
    rows.sort(key=lambda r: int(r.get("bytes", 0)), reverse=True)
    return rows[:max_files]


def _chunk_plan(files: Iterable[Dict[str, Any]], max_chunk_mb: float = 256.0) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in files:
        key = row.get("kind", "other")
        if row.get("date_hint"):
            key = f"{key}:{str(row['date_hint'])[:7]}"
        grouped[key].append(row)

    for key, rows in sorted(grouped.items()):
        cur: List[Dict[str, Any]] = []
        cur_mb = 0.0
        for row in rows:
            size_mb = float(row.get("size_mb", 0.0) or 0.0)
            if cur and cur_mb + size_mb > max_chunk_mb:
                chunks.append({
                    "chunk_id": f"chunk_{len(chunks) + 1:03d}",
                    "group": key,
                    "file_count": len(cur),
                    "size_mb": round(cur_mb, 2),
                    "files": [r["path"] for r in cur],
                    "action": _action_for_group(key),
                })
                cur = []
                cur_mb = 0.0
            cur.append(row)
            cur_mb += size_mb
        if cur:
            chunks.append({
                "chunk_id": f"chunk_{len(chunks) + 1:03d}",
                "group": key,
                "file_count": len(cur),
                "size_mb": round(cur_mb, 2),
                "files": [r["path"] for r in cur],
                "action": _action_for_group(key),
            })
    return chunks


def _action_for_group(group: str) -> str:
    if group.startswith("duckdb"):
        return "metadata_first: table coverage, date range, row counts; never full fetch"
    if group.startswith("compressed_jsonl"):
        return "session_replay: stream line-by-line, cap per chunk, classify clean/dirty session"
    if group.startswith("jsonl"):
        return "stream_jsonl: read bounded line windows, update session metrics, avoid full RAM load"
    if group.startswith("parquet"):
        return "parquet_metadata: schema and row-group stats before sampling"
    return "inventory_only_until_specific_question"


def _duckdb_meta(path: str) -> Dict[str, Any]:
    try:
        size_mb = Path(path).stat().st_size / (1024 * 1024)
        if os.environ.get("SHAKTI_DUMP_DUCKDB_META", "0") != "1":
            return {
                "path": path,
                "ok": True,
                "size_mb": round(size_mb, 2),
                "metadata_mode": "skipped_default_fast_mode",
                "reason": "auto loop uses inventory only; run with SHAKTI_DUMP_DUCKDB_META=1 for focused metadata",
            }
        if size_mb > 512:
            return {
                "path": path,
                "ok": True,
                "size_mb": round(size_mb, 2),
                "metadata_mode": "skipped_large_db_connect",
                "reason": "large DuckDB; use duckdb_chunk_query.py or manifest for focused metadata",
            }
        import duckdb

        con = duckdb.connect(path, read_only=True)
        con.execute(f"SET threads TO {max(1, min(2, int(os.environ.get('SHAKTI_DUCKDB_THREADS', '1') or 1)))}")
        con.execute(f"SET memory_limit = '{os.environ.get('SHAKTI_DUCKDB_MEMORY_LIMIT', '3GB')}'")
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        table_stats = []
        for table in tables[:8]:
            stat: Dict[str, Any] = {"table": table, "count_mode": "schema_only_large_db" if size_mb > 512 else "count_small_db"}
            try:
                cols = con.execute(f"PRAGMA table_info('{table}')").fetchall()
                stat["columns"] = [str(r[1]) for r in cols[:30]]
                stat["column_count"] = len(cols)
            except Exception as exc:
                stat["schema_error"] = type(exc).__name__
            if size_mb <= 512:
                try:
                    stat["rows"] = int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                except Exception as exc:
                    stat["rows_error"] = type(exc).__name__
                for col in ("date", "ts"):
                    try:
                        lo, hi = con.execute(f"SELECT MIN({col}), MAX({col}) FROM {table}").fetchone()
                        stat[f"{col}_min"] = str(lo)
                        stat[f"{col}_max"] = str(hi)
                        break
                    except Exception:
                        continue
            table_stats.append(stat)
        con.close()
        return {"path": path, "ok": True, "size_mb": round(size_mb, 2), "tables": tables[:20], "table_stats": table_stats}
    except Exception as exc:
        return {"path": path, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}


def build_chunked_dump_research(max_load: float = 4.0, force: bool = False) -> Dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ok, load_reason = _low_cpu_ok(max_load=max_load)
    if not force and not ok:
        payload = {
            "generated_at": datetime.now().isoformat(),
            "status": "skipped_high_load",
            "force": force,
            "reason": load_reason,
            "next_step": "retry when low CPU",
        }
        STATUS_JSON.write_text(json.dumps(payload, indent=2) + "\n")
        if not REPORT_JSON.exists():
            REPORT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
            REPORT_MD.write_text(f"# Chunked Dump Research\n\nStatus: skipped_high_load\n\nReason: {load_reason}\n")
        return payload

    deep_scan = os.environ.get("SHAKTI_DUMP_DEEP_SCAN", "0") == "1"
    files = _inventory(deep_scan=deep_scan)
    chunks = _chunk_plan(files)
    duckdb_files = [row for row in files if row.get("kind") == "duckdb"][:5]
    duckdb_meta = [_duckdb_meta(str(row["path"])) for row in duckdb_files]

    by_kind: Dict[str, Dict[str, Any]] = {}
    for row in files:
        kind = str(row.get("kind", "other"))
        item = by_kind.setdefault(kind, {"count": 0, "size_mb": 0.0})
        item["count"] += 1
        item["size_mb"] = round(float(item["size_mb"]) + float(row.get("size_mb", 0.0) or 0.0), 2)

    payload = {
        "generated_at": datetime.now().isoformat(),
        "status": "ok",
        "force": force,
        "load": load_reason,
        "scan_roots": [str(p) for p in SCAN_ROOTS if p.exists()],
        "scan_mode": "deep" if deep_scan else "fast_patterns",
        "file_count_scanned": len(files),
        "total_size_mb_top_files": round(sum(float(r.get("size_mb", 0.0) or 0.0) for r in files), 2),
        "by_kind": by_kind,
        "top_files": files[:30],
        "duckdb_metadata": duckdb_meta,
        "chunk_count": len(chunks),
        "chunks": chunks[:60],
        "rules": [
            "read metadata before rows",
            "process jsonl/gz line-by-line",
            "cap chunks around 256MB or one session",
            "use DuckDB threads<=2 and memory_limit<=3GB",
            "separate old archive evidence from current model truth",
            "never promote old dump findings without current replay",
        ],
    }
    REPORT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    REPORT_MD.write_text(_render_md(payload))
    return payload


def _render_md(payload: Dict[str, Any]) -> str:
    lines = [
        "# Chunked Dump Research",
        "",
        f"Generated: {payload.get('generated_at')}",
        f"Status: {payload.get('status')}",
        f"Load: {payload.get('load')}",
        "",
        "## Inventory",
        f"- top_files_scanned: `{payload.get('file_count_scanned')}`",
        f"- top_files_total_mb: `{payload.get('total_size_mb_top_files')}`",
        f"- chunk_count: `{payload.get('chunk_count')}`",
        "",
        "## Kinds",
    ]
    for kind, row in sorted((payload.get("by_kind") or {}).items()):
        lines.append(f"- `{kind}`: files `{row.get('count')}`, size_mb `{row.get('size_mb')}`")
    lines.extend(["", "## Top Files"])
    for row in (payload.get("top_files") or [])[:12]:
        lines.append(f"- `{row.get('size_mb')} MB` `{row.get('kind')}` `{row.get('path')}`")
    lines.extend(["", "## Step Plan"])
    for chunk in (payload.get("chunks") or [])[:12]:
        lines.append(
            f"- `{chunk.get('chunk_id')}` `{chunk.get('group')}` files `{chunk.get('file_count')}` "
            f"size_mb `{chunk.get('size_mb')}` action: {chunk.get('action')}"
        )
    lines.extend([
        "",
        "## Safety Rules",
        "- Metadata first, rows later.",
        "- JSONL/GZ streaming only; never full-file RAM load.",
        "- DuckDB threads <= 2, memory <= 3GB.",
        "- Old data is teacher/caution evidence until current replay confirms it.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(json.dumps(build_chunked_dump_research(force=True), indent=2, default=str))
