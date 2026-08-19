from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Iterator, Optional

import duckdb

_LOCK_WARN_LOCK = threading.Lock()
_LOCK_WARN_LAST_TS: dict[str, float] = {}
_SNAPSHOT_CACHE_LOCK = threading.Lock()
_SNAPSHOT_CACHE: dict[str, dict[str, object]] = {}
_ACTIVE_READ_CONN = threading.local()
_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_lock_error(err: Exception) -> bool:
    msg = str(err).lower()
    return (
        "could not set lock on file" in msg
        or "conflicting lock is held" in msg
        or "database is locked" in msg
        or "same database file with a different configuration" in msg
        or "can't open a connection to same database file" in msg
    )


def is_same_process_config_error(err: Exception) -> bool:
    msg = str(err).lower()
    return (
        "same database file with a different configuration" in msg
        or "can't open a connection to same database file" in msg
    )


def _copy_db_snapshot(db_path: str) -> tuple[str, str]:
    src = Path(db_path)
    if not src.exists():
        raise FileNotFoundError(f"DuckDB file not found: {db_path}")

    tmp_dir = tempfile.mkdtemp(prefix="duckdb_ro_snap_")
    snap_db = Path(tmp_dir) / src.name
    shutil.copy2(src, snap_db)

    wal_src = src.with_suffix(src.suffix + ".wal")
    wal_dst = Path(str(snap_db) + ".wal")
    if wal_src.exists():
        shutil.copy2(wal_src, wal_dst)
    return str(snap_db), tmp_dir


def _snapshot_ttl_sec() -> float:
    raw = str(os.getenv("DUCKDB_RO_SNAPSHOT_TTL_SEC", "60.0") or "60.0").strip()
    try:
        return max(0.2, float(raw))
    except Exception:
        return 60.0


def _lock_warn_interval_sec() -> float:
    raw = str(os.getenv("DUCKDB_LOCK_WARN_INTERVAL_SEC", "120.0") or "120.0").strip()
    try:
        return max(5.0, float(raw))
    except Exception:
        return 120.0


def _fast_retry_context_prefixes() -> tuple[str, ...]:
    raw = str(
        os.getenv("DUCKDB_READ_LOCK_FAST_CONTEXT_PREFIXES", "predictor.") or "predictor."
    ).strip()
    parts = [part.strip().lower() for part in raw.split(",") if part.strip()]
    return tuple(parts)


def _lock_retry_count(context: str = "") -> int:
    raw = str(os.getenv("DUCKDB_READ_LOCK_RETRY_COUNT", "3") or "3").strip()
    try:
        base = max(0, min(10, int(raw)))
    except Exception:
        base = 3
    ctx = str(context or "").strip().lower()
    if ctx and any(ctx.startswith(prefix) for prefix in _fast_retry_context_prefixes()):
        fast_raw = str(os.getenv("DUCKDB_READ_LOCK_FAST_RETRY_COUNT", "0") or "0").strip()
        try:
            fast_count = max(0, min(base, int(fast_raw)))
        except Exception:
            fast_count = 0
        return fast_count
    return base


def _lock_retry_sleep_sec() -> float:
    raw = str(os.getenv("DUCKDB_READ_LOCK_RETRY_SLEEP_SEC", "0.3") or "0.3").strip()
    try:
        return max(0.05, min(2.0, float(raw)))
    except Exception:
        return 0.3


def _cleanup_dir(path: str) -> None:
    if path and os.path.isdir(path):
        with suppress(Exception):
            shutil.rmtree(path, ignore_errors=True)


def _active_read_conn_stacks() -> dict[str, list[duckdb.DuckDBPyConnection]]:
    stacks = getattr(_ACTIVE_READ_CONN, "stacks", None)
    if not isinstance(stacks, dict):
        stacks = {}
        _ACTIVE_READ_CONN.stacks = stacks
    return stacks


def get_active_read_connection(db_path: str | Path) -> Optional[duckdb.DuckDBPyConnection]:
    stack = _active_read_conn_stacks().get(str(db_path), [])
    if stack:
        return stack[-1]
    return None


def _push_active_read_connection(db_path: str, conn: duckdb.DuckDBPyConnection) -> None:
    stacks = _active_read_conn_stacks()
    stacks.setdefault(db_path, []).append(conn)


def _pop_active_read_connection(db_path: str, conn: duckdb.DuckDBPyConnection) -> None:
    stacks = _active_read_conn_stacks()
    stack = stacks.get(db_path)
    if not stack:
        return
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx] is conn:
            stack.pop(idx)
            break
    if not stack:
        stacks.pop(db_path, None)


def _get_or_create_snapshot(db_path: str) -> tuple[str, str, bool]:
    now_ts = time.time()
    ttl = _snapshot_ttl_sec()
    stale_dirs: list[str] = []
    with _SNAPSHOT_CACHE_LOCK:
        entry = _SNAPSHOT_CACHE.get(db_path)
        if entry:
            snap_db = str(entry.get("snap_db") or "")
            tmp_dir = str(entry.get("tmp_dir") or "")
            created_at = float(entry.get("created_at", 0.0) or 0.0)
            if (now_ts - created_at) <= ttl and snap_db and os.path.exists(snap_db):
                return snap_db, tmp_dir, True
            if tmp_dir:
                stale_dirs.append(tmp_dir)
            _SNAPSHOT_CACHE.pop(db_path, None)

        snap_db, tmp_dir = _copy_db_snapshot(db_path)
        _SNAPSHOT_CACHE[db_path] = {
            "snap_db": snap_db,
            "tmp_dir": tmp_dir,
            "created_at": now_ts,
        }

        for k, v in list(_SNAPSHOT_CACHE.items()):
            if k == db_path:
                continue
            v_tmp = str(v.get("tmp_dir") or "")
            v_created = float(v.get("created_at", 0.0) or 0.0)
            if (now_ts - v_created) > ttl and v_tmp:
                stale_dirs.append(v_tmp)
                _SNAPSHOT_CACHE.pop(k, None)

    for d in stale_dirs:
        _cleanup_dir(d)
    return snap_db, tmp_dir, False


def _safe_ident(name: str) -> str:
    s = str(name or "").strip()
    if not _ID_RE.fullmatch(s):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return s


def _sql_string_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _parquet_view_specs() -> list[tuple[str, str, str]]:
    """
    Returns [(table_name, parquet_glob, label), ...] for enabled parquet mirrors.
    """
    try:
        # Local import avoids config coupling during module import.
        from settings import PARQUET_MIRROR_CONFIG  # type: ignore
    except Exception:
        return []

    cfg = dict(PARQUET_MIRROR_CONFIG or {})
    if not bool(cfg.get("enabled", False)):
        return []
    base_dir = Path(str(cfg.get("base_dir", "")).strip() or ".").expanduser()
    specs: list[tuple[str, str, str]] = []

    intraday_cfg = dict(cfg.get("intraday", {}) or {})
    if bool(intraday_cfg.get("enabled", True)):
        table_name = str(intraday_cfg.get("table_name", "intraday_options_data") or "").strip()
        glob = str((base_dir / "intraday" / "date=*.parquet").resolve())
        if table_name and list((base_dir / "intraday").glob("date=*.parquet")):
            specs.append((table_name, glob, "intraday"))

    eod_cfg = dict(cfg.get("eod", {}) or {})
    if bool(eod_cfg.get("enabled", True)):
        table_name = str(eod_cfg.get("table_name", "options_data") or "").strip()
        glob = str((base_dir / "eod" / "date=*.parquet").resolve())
        if table_name and list((base_dir / "eod").glob("date=*.parquet")):
            specs.append((table_name, glob, "eod"))

    return specs


def _open_parquet_mirror_connection(
    *,
    logger: Optional[object] = None,
    context: str = "",
    reason: str = "",
) -> Optional[duckdb.DuckDBPyConnection]:
    specs = _parquet_view_specs()
    if not specs:
        return None
    conn = duckdb.connect(":memory:")
    created: list[str] = []
    for table_name, parquet_glob, label in specs:
        ident = _safe_ident(table_name)
        parquet_glob_lit = _sql_string_literal(parquet_glob)
        conn.execute(
            f"CREATE OR REPLACE VIEW {ident} AS SELECT * FROM read_parquet({parquet_glob_lit})"
        )
        created.append(f"{label}:{table_name}")
    if logger is not None:
        with suppress(Exception):
            where = f" ({context})" if context else ""
            extra = f" | reason={reason}" if reason else ""
            logger.warning(
                f"DuckDB read fallback{where}: using parquet mirror views [{', '.join(created)}]{extra}"
            )
    return conn


def _open_primary_connection(db_path_s: str, read_mode: str, context: str = "") -> duckdb.DuckDBPyConnection:
    retries = _lock_retry_count(context=context)
    sleep_sec = _lock_retry_sleep_sec()
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            if read_mode in {"rw_prefer", "read_write_prefer", "prefer_rw"}:
                return duckdb.connect(db_path_s)
            return duckdb.connect(db_path_s, read_only=True)
        except Exception as e:
            last_err = e
            if not is_lock_error(e):
                raise
            if attempt >= retries:
                raise
            time.sleep(sleep_sec)
    if last_err is not None:
        raise last_err
    raise RuntimeError(f"Failed to open DuckDB connection for {db_path_s}")


def _open_rw_fallback_connection(db_path_s: str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(db_path_s)


@contextmanager
def open_read_connection(
    db_path: str | Path,
    *,
    logger: Optional[object] = None,
    context: str = "",
) -> Iterator[duckdb.DuckDBPyConnection]:
    """
    Open a read connection to DuckDB.
    If a write lock blocks read-open, transparently query a DB+WAL snapshot.
    """
    conn: Optional[duckdb.DuckDBPyConnection] = None
    db_path_s = str(db_path)
    fallback_err: Optional[Exception] = None
    read_mode = str(os.getenv("DUCKDB_READ_MODE", "") or "").strip().lower()
    pushed_active = False
    try:
        try:
            # Retry lock contention briefly before paying the cost of snapshot/parquet fallback.
            conn = _open_primary_connection(db_path_s, read_mode, context=context)
        except Exception as e:
            try:
                if not is_lock_error(e):
                    raise
                if is_same_process_config_error(e):
                    try:
                        conn = _open_rw_fallback_connection(db_path_s)
                        if logger is not None:
                            with suppress(Exception):
                                where = f" ({context})" if context else ""
                                logger.warning(
                                    f"DuckDB read-open config conflict{where}; using shared rw fallback: {db_path_s}"
                                )
                    except Exception:
                        conn = None
                if conn is None:
                    snap_db, _tmp_dir, reused = _get_or_create_snapshot(db_path_s)
                    if logger is not None:
                        try:
                            where = f" ({context})" if context else ""
                            key = db_path_s
                            now_ts = time.time()
                            should_log = False
                            with _LOCK_WARN_LOCK:
                                last_ts = float(_LOCK_WARN_LAST_TS.get(key, 0.0))
                                if (now_ts - last_ts) >= _lock_warn_interval_sec():
                                    _LOCK_WARN_LAST_TS[key] = now_ts
                                    should_log = True
                            if should_log:
                                reuse_note = " (cached)" if reused else ""
                                logger.warning(
                                    f"DuckDB read lock detected{where}; using snapshot fallback{reuse_note}: {snap_db}"
                                )
                        except Exception:
                            pass
                    conn = duckdb.connect(snap_db, read_only=True)
            except Exception as inner:
                fallback_err = inner

        if conn is None:
            pq = _open_parquet_mirror_connection(
                logger=logger,
                context=context,
                reason=str(fallback_err or "db_connect_failed"),
            )
            if pq is None:
                if fallback_err is not None:
                    raise fallback_err
                raise RuntimeError(f"Failed to open read connection for {db_path_s}")
            conn = pq
        _push_active_read_connection(db_path_s, conn)
        pushed_active = True
        yield conn
    finally:
        if pushed_active and conn is not None:
            _pop_active_read_connection(db_path_s, conn)
        if conn is not None:
            with suppress(Exception):
                conn.close()
