from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import duckdb


ROOT = Path(__file__).resolve().parent.parent
IST = ZoneInfo("Asia/Kolkata")
DEFAULT_SNAPSHOT_JSONL = ROOT / "data" / "live_intraday_snapshots.jsonl"
DEFAULT_LOGS_DIR = ROOT / "logs"
DEFAULT_LEGACY_DUMP_GLOB = "live_market_dump_*.jsonl"
DEFAULT_ARCHIVE_ROOT = ROOT / "data" / "live_market_archive"


@dataclass(frozen=True)
class SessionDumpSource:
    path: str
    kind: str
    session_date: str
    row_count: int
    auto_resolved: bool


def _safe_float(raw: Any) -> float | None:
    try:
        if raw is None:
            return None
        return float(raw)
    except Exception:
        return None


def _row_session_date(row: dict[str, Any]) -> str:
    ts_iso = str(row.get("ts_iso") or "").strip()
    if len(ts_iso) >= 10:
        return ts_iso[:10]
    ts = _safe_float(row.get("ts"))
    if ts is None:
        return ""
    return datetime.fromtimestamp(float(ts), tz=IST).date().isoformat()


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            if isinstance(record, dict):
                yield record


def _load_jsonl_rows(path: Path, session_date: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in _iter_jsonl(path):
        if _row_session_date(row) == session_date:
            rows.append(row)
    return rows


def _sql_quote(text: str) -> str:
    return str(text or "").replace("'", "''")


def _session_epoch_bounds(session_date: str) -> tuple[float, float] | None:
    text = str(session_date or "").strip()
    if len(text) != 10:
        return None
    try:
        start_dt = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=IST)
    except Exception:
        return None
    end_dt = start_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() + 86400.0
    return float(start_dt.timestamp()), float(end_dt)


def _parquet_files(path: Path) -> list[Path]:
    if path.is_file() and path.suffix.lower() == ".parquet":
        return [path]
    if not path.exists():
        return []
    return sorted(p for p in path.rglob("*.parquet") if p.is_file())


def _load_parquet_rows(path: Path, session_date: str) -> list[dict[str, Any]]:
    files = _parquet_files(path)
    if not files:
        return []
    file_expr = "[" + ",".join(f"'{_sql_quote(str(file_path))}'" for file_path in files) + "]"
    epoch_bounds = _session_epoch_bounds(session_date)
    ts_predicate = "FALSE"
    if epoch_bounds is not None:
        ts_predicate = f"""
            (
              TRY_CAST(ts AS DOUBLE) IS NOT NULL
              AND TRY_CAST(ts AS DOUBLE) >= {epoch_bounds[0]}
              AND TRY_CAST(ts AS DOUBLE) < {epoch_bounds[1]}
            )
        """
    session_text = _sql_quote(session_date)
    query = f"""
        SELECT *
        FROM read_parquet({file_expr}, union_by_name=true)
        WHERE (
          SUBSTR(TRIM(COALESCE(CAST(ts_iso AS VARCHAR), '')), 1, 10) = '{session_text}'
          OR {ts_predicate}
        )
    """
    conn = duckdb.connect()
    try:
        cursor = conn.execute(query)
        cols = [str(col[0]) for col in (cursor.description or [])]
        return [dict(zip(cols, raw)) for raw in cursor.fetchall()]
    finally:
        conn.close()


def _archive_candidates(root: Path, session_date: str) -> list[Path]:
    archive_root = root / "data" / "live_market_archive"
    return [
        archive_root / f"date={session_date}" / "session=market",
        archive_root / f"date={session_date}",
    ]


def _legacy_dump_candidates(root: Path, session_date: str) -> list[Path]:
    logs_dir = root / "logs"
    slug = session_date.replace("-", "")
    ordered: list[Path] = []
    seen: set[str] = set()
    candidates = sorted(
        logs_dir.glob(DEFAULT_LEGACY_DUMP_GLOB),
        key=lambda path: path.stat().st_mtime if path.exists() else 0.0,
        reverse=True,
    )
    preferred = [p for p in candidates if slug in p.name]
    for path in preferred + candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(path)
    return ordered


def _discover_archive_session_dates(root: Path) -> set[str]:
    archive_root = root / "data" / "live_market_archive"
    out: set[str] = set()
    if not archive_root.exists():
        return out
    for path in archive_root.glob("date=*"):
        name = str(path.name or "")
        if not name.startswith("date="):
            continue
        session_date = name.replace("date=", "", 1).strip()
        if len(session_date) == 10 and session_date[4:5] == "-" and session_date[7:8] == "-":
            out.add(session_date)
    return out


def _discover_snapshot_session_dates(path: Path) -> set[str]:
    out: set[str] = set()
    if not path.exists():
        return out
    for row in _iter_jsonl(path):
        session_date = _row_session_date(row)
        if session_date:
            out.add(session_date)
    return out


def _discover_legacy_session_dates(logs_dir: Path) -> set[str]:
    out: set[str] = set()
    if not logs_dir.exists():
        return out
    for path in logs_dir.glob(DEFAULT_LEGACY_DUMP_GLOB):
        parts = path.stem.split("_")
        if len(parts) < 4:
            continue
        stamp = str(parts[3] or "").strip()
        if len(stamp) != 8 or not stamp.isdigit():
            continue
        out.add(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}")
    return out


def discover_session_dates(
    *,
    root: Path = ROOT,
    min_date: str | None = None,
) -> list[str]:
    session_dates = set()
    session_dates.update(_discover_archive_session_dates(root))
    session_dates.update(_discover_snapshot_session_dates(root / "data" / "live_intraday_snapshots.jsonl"))
    session_dates.update(_discover_legacy_session_dates(root / "logs"))
    ordered = sorted(
        session_date
        for session_date in session_dates
        if not min_date or session_date >= str(min_date)
    )
    return ordered


def _resolve_explicit_source(path: Path, session_date: str) -> tuple[SessionDumpSource, list[dict[str, Any]]]:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Session dump input not found: {resolved}")
    if resolved.is_dir() or resolved.suffix.lower() == ".parquet":
        rows = _load_parquet_rows(resolved, session_date)
        return (
            SessionDumpSource(
                path=str(resolved),
                kind="explicit_parquet",
                session_date=session_date,
                row_count=len(rows),
                auto_resolved=False,
            ),
            rows,
        )
    rows = _load_jsonl_rows(resolved, session_date)
    return (
        SessionDumpSource(
            path=str(resolved),
            kind="explicit_jsonl",
            session_date=session_date,
            row_count=len(rows),
            auto_resolved=False,
        ),
        rows,
    )


def load_session_rows(
    session_date: str,
    *,
    explicit_input: str | Path | None = None,
    root: Path = ROOT,
) -> tuple[SessionDumpSource, list[dict[str, Any]]]:
    if explicit_input:
        explicit_path = Path(str(explicit_input))
        return _resolve_explicit_source(explicit_path, session_date)

    for candidate in _archive_candidates(root, session_date):
        rows = _load_parquet_rows(candidate, session_date)
        if rows:
            return (
                SessionDumpSource(
                    path=str(candidate),
                    kind="archive_parquet",
                    session_date=session_date,
                    row_count=len(rows),
                    auto_resolved=True,
                ),
                rows,
            )

    snapshot_path = root / "data" / "live_intraday_snapshots.jsonl"
    if snapshot_path.exists():
        rows = _load_jsonl_rows(snapshot_path, session_date)
        if rows:
            return (
                SessionDumpSource(
                    path=str(snapshot_path),
                    kind="snapshot_jsonl",
                    session_date=session_date,
                    row_count=len(rows),
                    auto_resolved=True,
                ),
                rows,
            )

    for candidate in _legacy_dump_candidates(root, session_date):
        rows = _load_jsonl_rows(candidate, session_date)
        if rows:
            return (
                SessionDumpSource(
                    path=str(candidate),
                    kind="legacy_dump_jsonl",
                    session_date=session_date,
                    row_count=len(rows),
                    auto_resolved=True,
                ),
                rows,
            )

    return (
        SessionDumpSource(
            path=str(snapshot_path),
            kind="none",
            session_date=session_date,
            row_count=0,
            auto_resolved=True,
        ),
        [],
    )
