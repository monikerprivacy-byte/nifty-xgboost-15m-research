from __future__ import annotations

import contextlib
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import fcntl

from utils.live_dump_reader import SessionDumpSource, load_session_rows


ROOT = Path(__file__).resolve().parent.parent
IST = ZoneInfo("Asia/Kolkata")
DEFAULT_ARCHIVE_ROOT = ROOT / "data" / "live_market_archive"
DEFAULT_DUMP_SUMMARY_PATH = ROOT / "logs" / "live_market_dump_latest.json"
SCHEMA_VERSION = "live_market_archive_v1"
ELIGIBLE_STOP_REASONS = {"market_closed_session", "deadline_reached"}


def _now_ist() -> datetime:
    return datetime.now(tz=IST)


def _sql_quote(text: str) -> str:
    return str(text or "").replace("'", "''")


def _archive_dir(output_root: Path, session_date: str) -> Path:
    return output_root / f"date={session_date}" / "session=market"


def _manifest_path(archive_dir: Path) -> Path:
    return archive_dir / "manifest.json"


def _lock_path(archive_dir: Path) -> Path:
    return archive_dir / ".build.lock"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return raw if isinstance(raw, dict) else None


def _summary_session_date(summary: dict[str, Any]) -> str:
    snapshot_truth = summary.get("snapshot_source_truth") if isinstance(summary.get("snapshot_source_truth"), dict) else {}
    latest_session_date = str(snapshot_truth.get("latest_session_date") or "").strip()
    if latest_session_date:
        return latest_session_date
    start_at = str(summary.get("start_at") or "").strip()
    if len(start_at) >= 10:
        return start_at[:10]
    return ""


def _complete_manifest(path: Path) -> dict[str, Any] | None:
    raw = _load_json(path)
    if not isinstance(raw, dict):
        return None
    if str(raw.get("archive_status") or "").strip().upper() != "COMPLETE":
        return None
    return raw


@contextlib.contextmanager
def _session_build_lock(archive_dir: Path):
    archive_dir.mkdir(parents=True, exist_ok=True)
    lock_path = _lock_path(archive_dir)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield lock_path
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _session_bounds(rows: list[dict[str, Any]]) -> tuple[str, str]:
    ts_list = sorted(str(row.get("ts_iso") or "").strip() for row in rows if str(row.get("ts_iso") or "").strip())
    if not ts_list:
        return "", ""
    return ts_list[0], ts_list[-1]


def _symbol_count(rows: list[dict[str, Any]]) -> int:
    return len(
        {
            str(row.get("symbol") or "").strip().upper()
            for row in rows
            if str(row.get("symbol") or "").strip()
        }
    )


def _build_empty_manifest(
    *,
    session_date: str,
    source: SessionDumpSource,
    archive_dir: Path,
    compression: str,
) -> dict[str, Any]:
    return {
        "generated_at": _now_ist().isoformat(),
        "schema_version": SCHEMA_VERSION,
        "archive_status": "EMPTY",
        "session_date": session_date,
        "archive_dir": str(archive_dir),
        "manifest_path": str(_manifest_path(archive_dir)),
        "lock_path": str(_lock_path(archive_dir)),
        "source_path": source.path,
        "source_kind": source.kind,
        "source_auto_resolved": bool(source.auto_resolved),
        "input_row_count": 0,
        "archived_row_count": 0,
        "symbol_count": 0,
        "session_first_ts_iso": "",
        "session_last_ts_iso": "",
        "parquet_files": [],
        "compression": compression,
        "reused_existing": False,
        "validation": {
            "row_count_match": True,
        },
    }


def build_session_archive(
    session_date: str,
    *,
    explicit_input: str | Path | None = None,
    output_root: Path = DEFAULT_ARCHIVE_ROOT,
    compression: str = "zstd",
    force: bool = False,
    root: Path = ROOT,
) -> dict[str, Any]:
    output_root = Path(output_root).expanduser().resolve()
    archive_dir = _archive_dir(output_root, session_date)
    manifest_path = _manifest_path(archive_dir)
    compression_norm = str(compression or "zstd").strip().lower() or "zstd"

    if not force:
        existing = _complete_manifest(manifest_path)
        if existing is not None:
            existing = dict(existing)
            existing["reused_existing"] = True
            return existing

    with _session_build_lock(archive_dir):
        if not force:
            existing = _complete_manifest(manifest_path)
            if existing is not None:
                existing = dict(existing)
                existing["reused_existing"] = True
                return existing

        source, rows = load_session_rows(session_date, explicit_input=explicit_input, root=root)

        if not rows:
            payload = _build_empty_manifest(
                session_date=session_date,
                source=source,
                archive_dir=archive_dir,
                compression=compression_norm,
            )
            _atomic_write_json(manifest_path, payload)
            return payload

        first_ts_iso, last_ts_iso = _session_bounds(rows)
        part_path = archive_dir / "part-000.parquet"
        tmp_part_path = archive_dir / ".tmp_part-000.parquet"
        if tmp_part_path.exists():
            tmp_part_path.unlink()

        with tempfile.TemporaryDirectory(prefix="live_market_archive_") as tmp_dir:
            tmp_jsonl = Path(tmp_dir) / f"session_{session_date}.jsonl"
            with tmp_jsonl.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=True, default=str))
                    handle.write("\n")

            conn = duckdb.connect()
            try:
                conn.execute(
                    f"""
                    COPY (
                      SELECT *
                      FROM read_json_auto(
                        '{_sql_quote(str(tmp_jsonl))}',
                        format='newline_delimited',
                        ignore_errors=true
                      )
                    )
                    TO '{_sql_quote(str(tmp_part_path))}'
                    (FORMAT PARQUET, COMPRESSION {compression_norm.upper()})
                    """
                )
                archived_row_count = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM read_parquet('{_sql_quote(str(tmp_part_path))}', union_by_name=true)"
                    ).fetchone()[0]
                    or 0
                )
            finally:
                conn.close()

        if part_path.exists():
            part_path.unlink()
        tmp_part_path.replace(part_path)

        payload = {
            "generated_at": _now_ist().isoformat(),
            "schema_version": SCHEMA_VERSION,
            "archive_status": "COMPLETE",
            "session_date": session_date,
            "archive_dir": str(archive_dir),
            "manifest_path": str(manifest_path),
            "lock_path": str(_lock_path(archive_dir)),
            "source_path": source.path,
            "source_kind": source.kind,
            "source_auto_resolved": bool(source.auto_resolved),
            "input_row_count": int(len(rows)),
            "archived_row_count": int(archived_row_count),
            "symbol_count": int(_symbol_count(rows)),
            "session_first_ts_iso": first_ts_iso,
            "session_last_ts_iso": last_ts_iso,
            "parquet_files": [str(part_path)],
            "compression": compression_norm,
            "reused_existing": False,
            "validation": {
                "row_count_match": bool(int(len(rows)) == int(archived_row_count)),
            },
        }
        _atomic_write_json(manifest_path, payload)
        return payload


def maybe_archive_from_dump_summary(
    *,
    summary_path: Path = DEFAULT_DUMP_SUMMARY_PATH,
    output_root: Path = DEFAULT_ARCHIVE_ROOT,
    force: bool = False,
    root: Path = ROOT,
) -> dict[str, Any]:
    summary_path = Path(summary_path).expanduser().resolve()
    if not summary_path.exists():
        return {"action": "skip", "reason": "summary_missing", "summary_path": str(summary_path)}

    summary = _load_json(summary_path)
    if not isinstance(summary, dict):
        return {"action": "skip", "reason": "summary_invalid", "summary_path": str(summary_path)}
    if not bool(summary.get("finished", False)):
        return {"action": "skip", "reason": "summary_not_finished", "summary_path": str(summary_path)}

    stop_reason = str(summary.get("stop_reason") or "").strip()
    if stop_reason not in ELIGIBLE_STOP_REASONS:
        return {
            "action": "skip",
            "reason": "stop_reason_not_eligible",
            "summary_path": str(summary_path),
            "stop_reason": stop_reason,
        }

    session_date = _summary_session_date(summary)
    if not session_date:
        return {
            "action": "skip",
            "reason": "session_date_missing",
            "summary_path": str(summary_path),
        }

    snapshot_source_path = Path(str(summary.get("snapshot_source_path") or "").strip()).expanduser()
    explicit_input = snapshot_source_path.resolve() if snapshot_source_path.exists() else None
    archive = build_session_archive(
        session_date,
        explicit_input=explicit_input,
        output_root=output_root,
        force=force,
        root=root,
    )
    return {
        "action": "reused" if bool(archive.get("reused_existing", False)) else "archived",
        "summary_path": str(summary_path),
        "session_date": session_date,
        "stop_reason": stop_reason,
        "archive": archive,
    }
