from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb


_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SUPPORTED_COMPRESSIONS = {"zstd", "snappy", "gzip", "uncompressed"}
_DAY_FILE_RE = re.compile(r"^date=(\d{4}-\d{2}-\d{2})\.parquet$")


def _safe_ident(name: str) -> str:
    s = str(name or "").strip()
    if not _ID_RE.fullmatch(s):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return s


def _sql_quote(text: str) -> str:
    return str(text or "").replace("'", "''")


def _table_exists(conn: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    row = conn.execute(
        """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE lower(table_schema) = 'main'
          AND lower(table_name) = lower(?)
        """,
        [table_name],
    ).fetchone()
    return bool(row and int(row[0] or 0) > 0)


def _date_bounds(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    date_column: str,
) -> Tuple[Optional[date], Optional[date]]:
    q = f"""
    SELECT
      MIN(CAST({_safe_ident(date_column)} AS DATE)),
      MAX(CAST({_safe_ident(date_column)} AS DATE))
    FROM {_safe_ident(table_name)}
    """
    row = conn.execute(q).fetchone()
    if not row:
        return None, None
    return row[0], row[1]


def _list_dates(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    date_column: str,
    start_date: date,
) -> List[date]:
    q = f"""
    SELECT DISTINCT CAST({_safe_ident(date_column)} AS DATE) AS d
    FROM {_safe_ident(table_name)}
    WHERE CAST({_safe_ident(date_column)} AS DATE) >= DATE '{_sql_quote(str(start_date))}'
    ORDER BY d ASC
    """
    out: List[date] = []
    for (dval,) in conn.execute(q).fetchall():
        if isinstance(dval, datetime):
            out.append(dval.date())
        elif isinstance(dval, date):
            out.append(dval)
    return out


def _write_day_file(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    date_column: str,
    day: date,
    out_file: Path,
    compression: str,
) -> int:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_name(f".tmp_{out_file.name}")
    if tmp_file.exists():
        tmp_file.unlink()

    q = f"""
    COPY (
      SELECT *
      FROM {_safe_ident(table_name)}
      WHERE CAST({_safe_ident(date_column)} AS DATE) = DATE '{_sql_quote(str(day))}'
    )
    TO '{_sql_quote(str(tmp_file))}'
    (FORMAT PARQUET, COMPRESSION {_safe_ident(compression.upper())})
    """
    conn.execute(q)

    if out_file.exists():
        out_file.unlink()
    tmp_file.replace(out_file)
    return 1


def _existing_day_files(out_dir: Path) -> Dict[date, Path]:
    out: Dict[date, Path] = {}
    for p in out_dir.glob("date=*.parquet"):
        m = _DAY_FILE_RE.fullmatch(p.name)
        if not m:
            continue
        try:
            d = date.fromisoformat(m.group(1))
        except Exception:
            continue
        out[d] = p
    return out


def _mirror_table(
    conn: duckdb.DuckDBPyConnection,
    *,
    table_name: str,
    date_column: str,
    out_dir: Path,
    compression: str,
    incremental_days: int,
    bootstrap_full_export: bool,
    force_full: bool,
) -> Dict[str, Any]:
    table_name = _safe_ident(table_name)
    date_column = _safe_ident(date_column)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not _table_exists(conn, table_name):
        return {
            "table_exists": False,
            "rows_total": 0,
            "dates_exported": 0,
            "files_total": 0,
            "export_start_date": None,
            "table_min_date": None,
            "table_max_date": None,
        }

    rows_total = int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0] or 0)
    min_date, max_date = _date_bounds(conn, table_name=table_name, date_column=date_column)
    if min_date is None or max_date is None or rows_total <= 0:
        return {
            "table_exists": True,
            "rows_total": rows_total,
            "dates_exported": 0,
            "files_total": 0,
            "export_start_date": None,
            "table_min_date": None,
            "table_max_date": None,
        }

    existing_files = _existing_day_files(out_dir)
    has_any_files = bool(existing_files)
    existing_dates = sorted(existing_files.keys())
    inferred_force_full = bool(force_full)
    if existing_dates and not inferred_force_full:
        # If parquet date envelope is outside DB date envelope,
        # treat it as reset/shrink and rebuild this mirror partition fully.
        if existing_dates[0] < min_date or existing_dates[-1] > max_date:
            inferred_force_full = True
    inc_days = max(1, int(incremental_days))
    rolling_floor = max_date - timedelta(days=inc_days - 1)
    if inferred_force_full:
        export_start = min_date
    elif (not has_any_files) and bool(bootstrap_full_export):
        export_start = min_date
    else:
        export_start = max(min_date, rolling_floor)

    day_list = _list_dates(
        conn=conn,
        table_name=table_name,
        date_column=date_column,
        start_date=export_start,
    )

    exported = 0
    exported_set = set(day_list)
    for d in day_list:
        exported += _write_day_file(
            conn=conn,
            table_name=table_name,
            date_column=date_column,
            day=d,
            out_file=out_dir / f"date={d.isoformat()}.parquet",
            compression=compression,
        )

    stale_removed = 0
    if inferred_force_full and existing_files:
        for d, p in existing_files.items():
            if d in exported_set:
                continue
            try:
                p.unlink(missing_ok=True)
                stale_removed += 1
            except Exception:
                pass

    files_total = sum(1 for _ in out_dir.glob("date=*.parquet"))
    return {
        "table_exists": True,
        "rows_total": rows_total,
        "dates_exported": int(exported),
        "files_total": int(files_total),
        "stale_files_removed": int(stale_removed),
        "export_start_date": str(export_start),
        "table_min_date": str(min_date),
        "table_max_date": str(max_date),
        "force_full_effective": bool(inferred_force_full),
    }


def _write_state_file(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def mirror_duckdb_to_parquet(
    conn: duckdb.DuckDBPyConnection,
    *,
    config: Dict[str, Any],
    force_full: bool = False,
) -> Dict[str, Any]:
    """
    Build/update parquet mirror from DuckDB tables.
    DuckDB is the source of truth. This helper is best-effort and non-destructive.
    """
    cfg = dict(config or {})
    enabled = bool(cfg.get("enabled", False))
    base_dir = Path(str(cfg.get("base_dir", ""))).expanduser()
    state_file = str(cfg.get("state_file", "_mirror_state.json")).strip() or "_mirror_state.json"
    compression = str(cfg.get("compression", "zstd")).strip().lower()
    if compression not in _SUPPORTED_COMPRESSIONS:
        compression = "zstd"

    summary: Dict[str, Any] = {
        "enabled": enabled,
        "ok": False,
        "base_dir": str(base_dir),
        "compression": compression,
        "state_file": state_file,
        "force_full": bool(force_full),
        "intraday": {},
        "eod": {},
        "errors": [],
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if not enabled:
        summary["ok"] = True
        summary["message"] = "parquet_mirror_disabled"
        return summary

    base_dir.mkdir(parents=True, exist_ok=True)

    intraday_cfg = dict(cfg.get("intraday", {}) or {})
    if bool(intraday_cfg.get("enabled", True)):
        try:
            intraday_table = str(intraday_cfg.get("table_name", "intraday_options_data"))
            intraday_date_col = str(intraday_cfg.get("date_column", "date"))
            intraday_inc_days = int(intraday_cfg.get("incremental_days", 14))
            intraday_bootstrap = bool(intraday_cfg.get("bootstrap_full_export", True))
            summary["intraday"] = _mirror_table(
                conn=conn,
                table_name=intraday_table,
                date_column=intraday_date_col,
                out_dir=base_dir / "intraday",
                compression=compression,
                incremental_days=intraday_inc_days,
                bootstrap_full_export=intraday_bootstrap,
                force_full=bool(force_full),
            )
        except Exception as e:
            summary["errors"].append(f"intraday: {e}")
    else:
        summary["intraday"] = {"enabled": False}

    eod_cfg = dict(cfg.get("eod", {}) or {})
    if bool(eod_cfg.get("enabled", True)):
        try:
            eod_table = str(eod_cfg.get("table_name", "options_data"))
            eod_date_col = str(eod_cfg.get("date_column", "date"))
            eod_inc_days = int(eod_cfg.get("incremental_days", 45))
            eod_bootstrap = bool(eod_cfg.get("bootstrap_full_export", True))
            summary["eod"] = _mirror_table(
                conn=conn,
                table_name=eod_table,
                date_column=eod_date_col,
                out_dir=base_dir / "eod",
                compression=compression,
                incremental_days=eod_inc_days,
                bootstrap_full_export=eod_bootstrap,
                force_full=bool(force_full),
            )
        except Exception as e:
            summary["errors"].append(f"eod: {e}")
    else:
        summary["eod"] = {"enabled": False}

    summary["ok"] = len(summary["errors"]) == 0
    try:
        _write_state_file(base_dir / state_file, summary)
    except Exception as e:
        summary["errors"].append(f"state_write: {e}")
        summary["ok"] = False
    return summary
