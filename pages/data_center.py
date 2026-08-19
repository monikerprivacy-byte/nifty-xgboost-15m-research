"""
data_center.py - PRODUCTION v3.0 - Data Upload Center with Sanitization
=========================================================================
Multi-file Bhavcopy Upload + Mapping + Expiry + Sanitization + Safe Insert

v3.0 ENHANCEMENTS:
  [NEW] Integrated pre-insert sanitization
  [NEW] Sanitization report display
  [NEW] Health check dashboard
  [NEW] One-time migration option
  [NEW] Rejection rate monitoring
"""

import streamlit as st
import pandas as pd
import polars as pl
import sys
import os
import json
import subprocess
from pathlib import Path
from datetime import datetime, timedelta
import duckdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from db_manager import BhavcopyProcessor, DatabaseManager, MIN_PRICE
from column_mapper import ColumnMapper
from auto_bhavcopy_updater import NSEBhavcopyDownloader
from upstox_intraday_sync import get_upstox_intraday_sync_progress
from settings import INTRADAY_TABLE_NAME, UPSTOX_INTRADAY_SYNC_CONFIG
from ui_theme import apply_premium_theme, render_trading_cards, render_trading_runbook


# ================================================================
# UI HEADER
# ================================================================
apply_premium_theme(
    title="Data Command Center",
    subtitle="Upload -> map -> process -> validate -> store in DuckDB with clean black-blue visual stack.",
    chips=[
        "Auto Bhavcopy",
        "Schema Mapping",
        "Sanitization Health",
    ],
    badge="PREMIUM DATA HUB",
    art_variant="data",
)

render_trading_runbook(
    title="Data Center Starter Flow",
    steps=[
        "Check Data Freshness first and confirm lag is acceptable.",
        "Run Auto Bhavcopy update for missing daily files.",
        "Run Upstox 15m sync to inject intraday contracts.",
        "Only then upload manual files if any gap is still visible.",
        "Use sanitization carefully and confirm before destructive actions.",
    ],
    hint="Beginner-safe default: keep ingestion mode on Relaxed Backfill unless you are fixing data quality issues.",
)

render_trading_cards(
    title="What Each Section Controls",
    intro="UI is aligned top-to-bottom so operations follow data hygiene -> sync -> upload -> stats.",
    cards=[
        ("Data Freshness", "Shows latest DB and intraday timestamps so you know current coverage.", "Health"),
        ("Database Health", "Checks duplicates, invalid OHLC and cleanup profile behavior.", "Quality"),
        ("Auto Bhavcopy", "Pulls official archive files and appends validated rows.", "Daily"),
        ("Upstox 15m Sync", "Fills intraday historical candles contract-wise with resume state.", "Intraday"),
        ("Upload Zone", "Manual fallback when file-specific repair is required.", "Manual"),
        ("Database Stats", "Final validation view after each ingestion cycle.", "Verify"),
    ],
)

DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
UPSTOX_SYNC_SCRIPT = ROOT / "run_upstox_intraday_sync.sh"
UPSTOX_SYNC_STATUS_FILE = ROOT / "data" / "last_sync_status.json"
UPSTOX_SYNC_LOCK_FILE = ROOT / "data" / "upstox_intraday_sync.lock"
UPSTOX_SYNC_PID_FILE = ROOT / "logs" / "upstox_intraday_sync_data_center.pid"
UPSTOX_SYNC_LOG_FILE = ROOT / "logs" / "upstox_intraday_sync_data_center.out"


# ================================================================
# DATABASE INIT
# ================================================================
@st.cache_resource
def get_db_manager():
    """Initialize database manager (cached)"""
    return DatabaseManager()

db = get_db_manager()

if "last_sync_summary" not in st.session_state:
    st.session_state.last_sync_summary = {
        "fetched_files": 0,
        "success_files": 0,
        "failed_files": 0,
        "rows_added": 0,
        "run_at": None,
    }
if "show_sanitize_confirm" not in st.session_state:
    st.session_state.show_sanitize_confirm = False
if "ingestion_mode" not in st.session_state:
    st.session_state.ingestion_mode = "Relaxed Backfill (Recommended)"
if "cleanup_profile_ui" not in st.session_state:
    st.session_state.cleanup_profile_ui = "strict"


def get_latest_db_date():
    try:
        stats = db.get_statistics()
        _, mx = stats.get("date_range", (None, None))
        return mx
    except Exception:
        return None


def _pid_is_running(pid: int, expected_substrings: tuple[str, ...] = ()) -> bool:
    pid_int = int(pid or 0)
    if pid_int <= 0:
        return False
    # os.kill(pid, 0) can report success for zombie processes.
    # Explicitly check process state and treat 'Z' as not running.
    try:
        ps = subprocess.run(
            ["ps", "-p", str(pid_int), "-o", "stat="],
            capture_output=True,
            text=True,
            check=False,
            timeout=1.5,
        )
        stat = str(ps.stdout or "").strip().upper()
        if ps.returncode == 0 and stat and "Z" in stat:
            return False
    except Exception:
        pass
    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False
    if expected_substrings:
        try:
            ps_cmd = subprocess.run(
                ["ps", "-p", str(pid_int), "-o", "command="],
                capture_output=True,
                text=True,
                check=False,
                timeout=1.5,
            )
            cmd = str(ps_cmd.stdout or "").strip().lower()
            if ps_cmd.returncode != 0 or not cmd:
                return False
            needles = tuple(str(x or "").strip().lower() for x in expected_substrings if str(x or "").strip())
            if needles and not any(n in cmd for n in needles):
                return False
        except Exception:
            return False
    return True


def _read_sync_pid() -> int:
    try:
        raw = str(UPSTOX_SYNC_PID_FILE.read_text(encoding="utf-8")).strip()
        return int(raw)
    except Exception:
        return 0


def _read_lock_owner_pid() -> int:
    try:
        raw = str(UPSTOX_SYNC_LOCK_FILE.read_text(encoding="utf-8")).strip()
    except Exception:
        return 0
    # format: pid=38997 acquired_at=...
    for token in raw.split():
        if token.startswith("pid="):
            try:
                return int(token.split("=", 1)[1].strip())
            except Exception:
                return 0
    return 0


def _any_external_upstox_sync_process() -> bool:
    try:
        out = subprocess.check_output(
            ["ps", "-ax", "-o", "command="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return False
    lines = [str(x or "").strip().lower() for x in out.splitlines() if str(x or "").strip()]
    for line in lines:
        if "upstox_intraday_sync.py" in line or "run_upstox_intraday_sync.sh" in line:
            # Ignore this Streamlit process command line.
            if "streamlit run app.py" in line:
                continue
            return True
    return False


def _recover_stale_local_lock() -> tuple[bool, str]:
    """
    If old in-process sync left a lock in this same Streamlit PID, drop lock file path
    so background sync can recreate a fresh lock inode.
    """
    owner_pid = _read_lock_owner_pid()
    if owner_pid <= 0:
        return False, ""
    if owner_pid != int(os.getpid()):
        return False, ""
    if _any_external_upstox_sync_process():
        return False, ""
    try:
        if UPSTOX_SYNC_LOCK_FILE.exists():
            UPSTOX_SYNC_LOCK_FILE.unlink()
        return True, f"Recovered stale in-page lock owned by current Streamlit PID {owner_pid}."
    except Exception as e:
        return False, f"Could not recover stale lock: {e}"


def _clear_sync_pid() -> None:
    try:
        if UPSTOX_SYNC_PID_FILE.exists():
            UPSTOX_SYNC_PID_FILE.unlink()
    except Exception:
        pass


def _sync_runner_state() -> dict:
    pid = _read_sync_pid()
    sync_needles = ("upstox_intraday_sync.py", "run_upstox_intraday_sync.sh")
    running = _pid_is_running(pid, expected_substrings=sync_needles)
    # Lock owner pid can be stale and even reused by an unrelated process.
    # Clean lock eagerly when it is not owned by an actual sync process.
    lock_owner = _read_lock_owner_pid()
    if lock_owner and not _pid_is_running(lock_owner, expected_substrings=sync_needles):
        if not _any_external_upstox_sync_process():
            try:
                if UPSTOX_SYNC_LOCK_FILE.exists():
                    UPSTOX_SYNC_LOCK_FILE.unlink()
            except Exception:
                pass
    if pid and not running:
        lock_owner_after = _read_lock_owner_pid()
        if lock_owner_after == int(pid):
            try:
                if UPSTOX_SYNC_LOCK_FILE.exists():
                    UPSTOX_SYNC_LOCK_FILE.unlink()
            except Exception:
                pass
        _clear_sync_pid()
        pid = 0
    return {
        "pid": int(pid or 0),
        "running": bool(running),
        "pid_file": str(UPSTOX_SYNC_PID_FILE),
        "log_file": str(UPSTOX_SYNC_LOG_FILE),
        "status_file": str(UPSTOX_SYNC_STATUS_FILE),
    }


def _read_sync_status_file() -> dict:
    try:
        if not UPSTOX_SYNC_STATUS_FILE.exists():
            return {}
        return json.loads(UPSTOX_SYNC_STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _active_duckdb_reader_conflicts() -> list[str]:
    try:
        out = subprocess.check_output(
            ["ps", "-ax", "-o", "pid=,command="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    lines: list[str] = []
    for raw in out.splitlines():
        line = str(raw or "").strip()
        if not line:
            continue
        low = line.lower()
        if "upstox_intraday_sync.py" in low or "run_upstox_intraday_sync.sh" in low:
            continue
        if "uvicorn live_gateway:app" in low or "run_live_gateway.sh" in low:
            lines.append(line)
            continue
        if "streamlit run app.py" in low:
            lines.append(line)
            continue
    return lines


def _start_upstox_sync_background(
    *,
    backfill_days: int,
    days_per_request: int,
    max_contracts_per_run: int,
    sleep_sec: float,
    max_retries: int,
    cycles: int,
    max_runtime_sec: int,
    symbols_csv: str,
    provider: str,
    mirror_main: bool,
    disable_live_contract_filter: bool,
    prune_intraday: bool,
    wipe_eod: bool,
    start_fresh: bool,
    confirm_destructive: bool,
    extra_env: dict | None = None,
) -> tuple[int, str]:
    UPSTOX_SYNC_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    UPSTOX_SYNC_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["/bin/bash", str(UPSTOX_SYNC_SCRIPT)]
    if symbols_csv.strip():
        cmd += ["--symbols", symbols_csv.strip()]
    if prune_intraday:
        cmd.append("--prune-non-priority-intraday")
    if wipe_eod:
        cmd.append("--wipe-options-data")
    if start_fresh:
        cmd.append("--reset-intraday-state")
    if not mirror_main:
        cmd.append("--no-mirror-main-options")
    if disable_live_contract_filter:
        cmd.append("--disable-live-contract-filter")
    if confirm_destructive and (prune_intraday or wipe_eod or start_fresh):
        cmd.append("--confirm-destructive")

    env = os.environ.copy()
    safe_provider = "upstox"
    env.update(
        {
            "BACKFILL_DAYS": str(int(backfill_days)),
            "DAYS_PER_REQUEST": str(int(days_per_request)),
            "MAX_CONTRACTS_PER_RUN": str(int(max_contracts_per_run)),
            "SLEEP_SEC": f"{float(sleep_sec):.2f}",
            "MAX_RETRIES": str(int(max_retries)),
            "CYCLES": str(int(cycles)),
            "PAUSE_BETWEEN_CYCLES": "0",
            "MAX_RUNTIME_SEC": str(max(60, int(max_runtime_sec))),
            "STATUS_FILE": str(UPSTOX_SYNC_STATUS_FILE),
            "PROVIDER": safe_provider,
            "DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK": "1",
            # Keep API calls responsive in interactive mode; avoids long "stuck" cycles.
            "UPSTOX_HISTORICAL_TIMEOUT_SEC": "6.0",
            "UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC": "8.0",
            "UPSTOX_HISTORICAL_MAX_WAIT_SEC": "12.0",
            "UPSTOX_HISTORICAL_RETRY_SEC": "0.6",
            "LIVE_HTTP_TIMEOUT_SEC": "6.0",
            # Hard safety profile for Streamlit-launched sync.
            "UPSTOX_DUCKDB_THREADS": "1",
            "UPSTOX_SYNC_DUCKDB_UPSERT_MODE": "insert_only",
            "UPSTOX_DISABLE_INTRADAY_COMPACTION": "1",
            # Manual sync must not run while Streamlit/live gateway are connected.
            "ALLOW_DB_READERS_DURING_SYNC": "0",
            "BLOCK_STREAMLIT_DURING_SYNC": "1",
        }
    )
    if isinstance(extra_env, dict):
        for k, v in extra_env.items():
            kk = str(k or "").strip()
            if not kk:
                continue
            env[kk] = str(v)
    recovered, recovery_msg = _recover_stale_local_lock()
    if recovered:
        try:
            with open(UPSTOX_SYNC_LOG_FILE, "ab") as log_fh:
                log_fh.write(f"[data_center] {recovery_msg}\n".encode("utf-8"))
        except Exception:
            pass
    with open(UPSTOX_SYNC_LOG_FILE, "ab") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    UPSTOX_SYNC_PID_FILE.write_text(str(int(proc.pid)), encoding="utf-8")
    return int(proc.pid), " ".join(cmd)


def render_data_freshness_bar():
    latest_date = get_latest_db_date()
    today = datetime.now().date()
    if latest_date:
        lag_days = (today - latest_date).days
    else:
        lag_days = None
    intraday_stats = db.get_intraday_statistics()
    intraday_last = intraday_stats.get("max_ts")

    sync = st.session_state.last_sync_summary

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("DB Latest Date", str(latest_date) if latest_date else "N/A")
    with c2:
        if lag_days is None:
            st.metric("Today - DB Lag", "N/A")
        else:
            st.metric("Today - DB Lag", f"{lag_days} day(s)")
    with c3:
        st.metric("New Files Fetched (Last Sync)", int(sync.get("success_files", 0)))
    with c4:
        st.metric("Intraday Last TS", str(intraday_last) if intraday_last else "N/A")

    if sync.get("run_at"):
        st.caption(
            f"Last sync: {sync['run_at']} | "
            f"files={sync.get('fetched_files', 0)}, success={sync.get('success_files', 0)}, "
            f"failed={sync.get('failed_files', 0)}, rows_added={sync.get('rows_added', 0):,}"
        )


# ================================================================
# DATA FRESHNESS BAR
# ================================================================
st.subheader("🕒 Data Freshness")
render_data_freshness_bar()
st.write("---")


# ================================================================
# SIDEBAR: DATABASE HEALTH
# ================================================================
with st.sidebar:
    active_cleanup_profile = st.session_state.get("cleanup_profile_ui", "strict")
    st.header("🏥 Database Health")
    cleanup_mode_ui = st.radio(
        "Cleanup mode",
        options=["Strict Cleanup", "Relaxed Cleanup"],
        index=0 if active_cleanup_profile == "strict" else 1,
        key="cleanup_mode_ui",
        help="Strict removes deep OTM, invalid vol/OI, and far-expiry rows. Relaxed keeps them.",
    )
    active_cleanup_profile = "strict" if cleanup_mode_ui.startswith("Strict") else "relaxed_backfill"
    st.session_state.cleanup_profile_ui = active_cleanup_profile
    st.caption(f"Cleanup profile: `{active_cleanup_profile}`")
    
    if st.button("🔍 Check Health"):
        with st.spinner("Analyzing database..."):
            health = db.get_health_report()
            
            st.metric("Health Score", f"{health['health_score']:.0f}/100")
            st.metric("Total Rows", f"{health['total_rows']:,}")
            
            if health['zero_ohlc_rows'] > 0:
                st.error(f"❌ Zero OHLC: {health['zero_ohlc_rows']:,}")
            else:
                st.success("✅ No zero OHLC")
            
            if health['duplicate_rows'] > 0:
                st.error(f"❌ Duplicates: {health['duplicate_rows']:,}")
            else:
                st.success("✅ No duplicates")

            if health.get("otm_violation_rows", 0) > 0:
                st.warning(f"⚠️ Deep OTM violations: {health['otm_violation_rows']:,}")
            if health.get("invalid_volume_oi_rows", 0) > 0:
                st.warning(f"⚠️ Invalid vol/OI rows: {health['invalid_volume_oi_rows']:,}")
            if health.get("far_expiry_rows", 0) > 0:
                st.warning(f"⚠️ Far-expiry rows: {health['far_expiry_rows']:,}")
            
            with st.expander("📋 Full Report"):
                st.json(health)
    
    st.write("---")
    
    # One-time migration option
    st.subheader("🧹 Database Cleanup")
    if st.button("⚠️ Run Sanitization"):
        st.session_state.show_sanitize_confirm = True

    if st.session_state.show_sanitize_confirm:
        st.warning(f"""
        **This will delete dirty rows from your database!**
        
        - Invalid prices (close ≤ {MIN_PRICE:g}₹)
        - Zero OHLC candles
        - Duplicates
        - Strict mode also removes: zero vol/OI, deep OTM (>25%), far expiry (>180 days), small expiry groups
        """)
        confirm = st.checkbox("I understand and want to proceed", key="sanitize_ack")
        c_ok, c_cancel = st.columns(2)
        if c_ok.button("🔴 CONFIRM SANITIZATION", disabled=not confirm):
            with st.spinner("Sanitizing database..."):
                try:
                    migration_report = db.sanitize_existing_data(profile=active_cleanup_profile)
                    st.success(f"✅ Sanitization complete ({migration_report.get('profile', active_cleanup_profile)})")
                    col1, col2 = st.columns(2)
                    col1.metric("Removed", f"{migration_report['removed_rows']:,}")
                    col2.metric("Rate", f"{migration_report['removal_rate']*100:.1f}%")
                    st.info(f"💾 Estimated size reduction: {migration_report['estimated_size_reduction']}")
                except Exception as e:
                    st.error(f"❌ Sanitization failed: {str(e)}")
            st.session_state.show_sanitize_confirm = False
        if c_cancel.button("Cancel"):
            st.session_state.show_sanitize_confirm = False


# ================================================================
# INGESTION MODE
# ================================================================
st.subheader("⚙️ Ingestion Mode")
_INGEST_OPTIONS = ["Relaxed Backfill (Recommended)", "Strict Quality"]
_current_mode = st.session_state.get("ingestion_mode", _INGEST_OPTIONS[0])
_default_idx = _INGEST_OPTIONS.index(_current_mode) if _current_mode in _INGEST_OPTIONS else 0
ingestion_mode = st.radio(
    "Choose data quality mode",
    options=_INGEST_OPTIONS,
    index=_default_idx,
    key="ingestion_mode",
    horizontal=True,
    help="Relaxed mode keeps old/new Bhavcopy compatible and preserves all expiries. Strict mode applies hard sanitization filters.",
)
sanitize_profile = "relaxed_backfill" if ingestion_mode.startswith("Relaxed") else "strict"


# ================================================================
# AUTO UPDATE SECTION
# ================================================================
st.subheader("🤖 Auto Bhavcopy Update")
st.caption("Download from NSE archives and insert automatically.")

au_col1, au_col2, au_col3 = st.columns(3)
with au_col1:
    last_n_days = st.number_input("Last N days", min_value=1, max_value=365, value=7, step=1)
with au_col2:
    from_date = st.date_input("From date", value=datetime.now().date() - timedelta(days=7))
with au_col3:
    to_date = st.date_input("To date", value=datetime.now().date())

btn1, btn2, btn3 = st.columns(3)
if btn1.button("⬇️ Auto Update Today"):
    with st.spinner("Downloading and updating today's Bhavcopy..."):
        updater = NSEBhavcopyDownloader(sanitize_profile=sanitize_profile)
        result = updater.update_today(allow_fallback=False)
        if result.get("success"):
            st.session_state.last_sync_summary = {
                "fetched_files": 1,
                "success_files": 1,
                "failed_files": 0,
                "rows_added": int(result.get("rows_accepted", 0)),
                "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            st.success(f"✅ Added {result.get('rows_accepted', 0):,} rows")
        else:
            st.session_state.last_sync_summary = {
                "fetched_files": 1,
                "success_files": 0,
                "failed_files": 1,
                "rows_added": 0,
                "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            if result.get("no_new_data"):
                db_latest = result.get("db_latest_date") or "N/A"
                requested_date = result.get("requested_date") or datetime.now().date().strftime("%Y-%m-%d")
                prev_trading_date = result.get("previous_trading_date")
                if result.get("db_is_current"):
                    st.info(
                        f"ℹ️ Today's archive ({requested_date}) is not published yet. "
                        f"DB is already up to date till last trading day ({db_latest})."
                    )
                else:
                    lag_hint = f"Expected at least {prev_trading_date}" if prev_trading_date else "DB may be behind"
                    st.warning(
                        f"⚠️ {result.get('error', 'No new data')} (requested: {requested_date}) | "
                        f"DB latest: {db_latest} | {lag_hint}"
                    )
            else:
                st.error(f"❌ Auto update failed: {result.get('error', 'Unknown error')}")
            if result.get("detail"):
                st.caption(f"Detail: {result.get('detail')}")

if btn2.button("⬇️ Auto Update Last N Days"):
    with st.spinner(f"Downloading and updating last {int(last_n_days)} days..."):
        updater = NSEBhavcopyDownloader(sanitize_profile=sanitize_profile)
        results = updater.update_last_n_days(int(last_n_days), strict_window=True)
        ok = [r for r in results if r.get("success")]
        fail = [r for r in results if not r.get("success")]
        st.session_state.last_sync_summary = {
            "fetched_files": len(results),
            "success_files": len(ok),
            "failed_files": len(fail),
            "rows_added": int(sum(r.get("rows_accepted", 0) for r in ok)),
            "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        st.success(f"✅ Success: {len(ok)} files | ❌ Failed: {len(fail)} files")
        if ok:
            st.info(f"Rows added: {sum(r.get('rows_accepted', 0) for r in ok):,}")
        if fail:
            reasons = [f"{r.get('date_str','?')}: {r.get('detail') or r.get('error')}" for r in fail[:5]]
            st.warning("Top failure reasons:\n" + "\n".join(reasons))

if btn3.button("⬇️ Auto Update Date Range"):
    if from_date > to_date:
        st.error("❌ Invalid date range: From date cannot be after To date.")
    else:
        with st.spinner(f"Downloading and updating {from_date} to {to_date}..."):
            updater = NSEBhavcopyDownloader(sanitize_profile=sanitize_profile)
            results = []
            d = from_date
            while d <= to_date:
                if d.weekday() < 5:  # skip weekends
                    results.append(updater.update_date(datetime.combine(d, datetime.min.time())))
                d += timedelta(days=1)
            ok = [r for r in results if r.get("success")]
            fail = [r for r in results if not r.get("success")]
            st.session_state.last_sync_summary = {
                "fetched_files": len(results),
                "success_files": len(ok),
                "failed_files": len(fail),
                "rows_added": int(sum(r.get("rows_accepted", 0) for r in ok)),
                "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            st.success(f"✅ Success: {len(ok)} files | ❌ Failed: {len(fail)} files")
            if ok:
                st.info(f"Rows added: {sum(r.get('rows_accepted', 0) for r in ok):,}")
            if fail:
                reasons = [f"{r.get('date_str','?')}: {r.get('detail') or r.get('error')}" for r in fail[:5]]
                st.warning("Top failure reasons:\n" + "\n".join(reasons))

if st.button("🔄 Sync New Data (from DB latest date)", type="primary"):
    with st.spinner("Syncing incremental data from latest DB date..."):
        updater = NSEBhavcopyDownloader(sanitize_profile=sanitize_profile)
        results = updater.update_since_last_db(max_days=45)
        ok = [r for r in results if r.get("success")]
        fail = [r for r in results if not r.get("success")]
        st.session_state.last_sync_summary = {
            "fetched_files": len(results),
            "success_files": len(ok),
            "failed_files": len(fail),
            "rows_added": int(sum(r.get("rows_accepted", 0) for r in ok)),
            "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        st.success(f"Incremental sync done. ✅ Success: {len(ok)} | ❌ Failed: {len(fail)}")
        if ok:
            st.info(f"Rows added: {sum(r.get('rows_accepted', 0) for r in ok):,}")
        else:
            st.warning("No new archive data downloaded. Check if NSE has published newer files.")
        if fail:
            reasons = [f"{r.get('date_str','?')}: {r.get('detail') or r.get('error')}" for r in fail[:5]]
            st.warning("Top failure reasons:\n" + "\n".join(reasons))

st.write("---")


# ================================================================
# UPSTOX API INTRADAY (15M) SYNC
# ================================================================
st.subheader("☁️ Upstox API Intraday Sync (15m)")
st.caption(f"Data Center driven sync: Upstox API -> chunk fetch -> DuckDB `{INTRADAY_TABLE_NAME}`.")

intraday_stats = db.get_intraday_statistics()
i1, i2, i3 = st.columns(3)
i1.metric("Intraday Rows", f"{int(intraday_stats.get('total_rows', 0)):,}")
i2.metric("Intraday Symbols", int(intraday_stats.get("unique_symbols", 0)))
i3.metric("Intraday Last TS", str(intraday_stats.get("max_ts") or "N/A"))
st.caption(f"DuckDB Path: `{DB_PATH}`")
st.info(
    "Safe sync mode active: destructive/wipe/reset actions are blocked, provider is locked to Upstox, "
    "crash-safe DuckDB write profile is enforced, and adaptive strike-cap mode auto-expands on fast moves then shrinks."
)

i4, i5, i6, i7 = st.columns(4)
with i4:
    # Interactive defaults should complete quickly; user can increase for deep catch-up.
    cfg_backfill = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("backfill_days", 180))
    up_backfill_default = max(1, min(3650, min(7, cfg_backfill)))
    up_backfill_days = st.number_input(
        "Backfill Days (API)",
        min_value=1,
        max_value=3650,
        value=up_backfill_default,
        step=1,
    )
with i5:
    cfg_days_req = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("days_per_request", 30))
    up_days_per_req = st.number_input(
        "Days/Request (chunk)",
        min_value=1,
        max_value=30,
        value=max(1, min(30, min(2, cfg_days_req))),
        step=1,
    )
with i6:
    cfg_contracts = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_contracts_per_run", 120))
    up_contracts_per_run = st.number_input(
        "Contracts/Run",
        min_value=1,
        max_value=500,
        value=max(1, min(500, min(40, cfg_contracts))),
        step=1,
    )
with i7:
    up_sleep_sec = st.number_input(
        "Sleep sec/chunk",
        min_value=0.0,
        max_value=5.0,
        value=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("sleep_sec", 0.10)),
        step=0.05,
        format="%.2f",
    )

progress_snapshot = get_upstox_intraday_sync_progress(backfill_days=int(up_backfill_days))
days_target = progress_snapshot.get("days_target")
state_days_done = progress_snapshot.get("days_completed_avg")
state_days_left = progress_snapshot.get("days_remaining_avg")
pending_contracts = int(progress_snapshot.get("pending_contracts", 0) or 0)
active_contracts = int(progress_snapshot.get("active_contracts", 0) or 0)
pending_contract_pct = float(progress_snapshot.get("pending_contract_pct", 0.0) or 0.0)
critical_missing_contracts = int(progress_snapshot.get("critical_missing_contracts", 0) or 0)
pending_p95_days = int(progress_snapshot.get("pending_p95_days", 0) or 0)
max_pending_days = int(progress_snapshot.get("max_pending_days", 0) or 0)
db_days_done = progress_snapshot.get("db_span_days_done_avg")
db_days_left = progress_snapshot.get("db_span_days_pending_avg")
db_trading_days_avg = progress_snapshot.get("db_trading_days_avg")
db_symbols_with_data = int(progress_snapshot.get("db_symbols_with_data", 0) or 0)
db_symbols_missing_data = int(progress_snapshot.get("db_symbols_missing_data", 0) or 0)
db_priority_min_ts = str(progress_snapshot.get("db_priority_min_ts") or "N/A")
priority_scope_count = len(list(progress_snapshot.get("priority_symbols") or []))
scope_label = (
    f"{priority_scope_count} syms / {active_contracts} ctrs"
    if active_contracts > 0
    else f"{priority_scope_count} syms"
)

p1, p2, p3, p4 = st.columns(4)
p1.metric(
    "State Days Done (avg)",
    f"{float(state_days_done):.1f}/{int(days_target)}"
    if (state_days_done is not None and days_target is not None and int(days_target) > 0)
    else "N/A",
)
p2.metric(
    "Pending Contracts",
    f"{pending_contracts}/{active_contracts}" if active_contracts > 0 else str(pending_contracts),
    f"{pending_contract_pct:.2f}%",
)
p3.metric(
    "Critical Missing",
    str(critical_missing_contracts),
    "full 180d/no-candle" if critical_missing_contracts > 0 else None,
)
p4.metric("State Last Sync", str(progress_snapshot.get("state_last_sync_at") or "N/A"))

q1, q2, q3, q4 = st.columns(4)
q1.metric(
    "DB Span Done (avg)",
    f"{float(db_days_done):.1f}/{int(days_target)}"
    if (db_days_done is not None and days_target is not None and int(days_target) > 0)
    else "N/A",
)
q2.metric("DB Span Pending (avg)", f"{float(db_days_left):.1f}" if db_days_left is not None else "N/A")
q3.metric("DB Trading Days (avg)", f"{float(db_trading_days_avg):.1f}" if db_trading_days_avg is not None else "N/A")
q4.metric("DB Symbols", f"{db_symbols_with_data}/{priority_scope_count}", f"missing {db_symbols_missing_data}")

r1, r2, r3, r4 = st.columns(4)
r1.metric("Pending P95", f"{pending_p95_days}d")
r2.metric("Worst-case Pending", f"{max_pending_days}d")
r3.metric(
    "Contract Completion",
    f"{float(progress_snapshot.get('sync_completion_pct', 0.0) or 0.0):.2f}%",
)
r4.metric("DB Earliest TS", db_priority_min_ts)

if progress_snapshot.get("days_progress_pct") is not None:
    pct = float(progress_snapshot.get("days_progress_pct", 0.0) or 0.0)
    st.progress(max(0.0, min(100.0, pct)) / 100.0)
    st.caption(
        "State Days = sync-state freshness/resume metric. "
        "DB Span = actual loaded history depth in intraday table for the current priority basket. "
        f"Contract completion is {float(progress_snapshot.get('sync_completion_pct', 0.0) or 0.0):.2f}% "
        f"for the current priority basket ({scope_label}); top intraday totals remain whole DuckDB "
        f"({int(progress_snapshot.get('intraday_symbols', 0) or 0)} symbols)."
    )
if str(progress_snapshot.get("sync_pending_message", "")).strip():
    st.caption(str(progress_snapshot.get("sync_pending_message")))

i8, i9, i10, i11 = st.columns(4)
with i8:
    up_symbols_raw = st.text_input(
        "Priority Symbols (optional CSV)",
        value="",
        help="Blank = use live gateway priority symbols.",
    )
with i9:
    up_max_retries = st.number_input(
        "Max Retries/Chunk",
        min_value=0,
        max_value=8,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_retries", 2)),
        step=1,
    )
with i10:
    up_full_past_backfill = st.checkbox(
        "Full Past Backfill",
        value=False,
        help="Deep catch-up mode for maximum past coverage with safe settings.",
    )
with i11:
    cfg_cycles = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("cycles", 2000))
    up_cycles = st.number_input(
        "Cycles",
        min_value=1,
        max_value=20000,
        value=max(1, min(20000, min(3, cfg_cycles))),
        step=1,
        help="Interactive default is low for fast feedback. Increase only for unattended deep backfill.",
    )

pending_contract_rows = list(progress_snapshot.get("pending_contracts_list") or [])
pending_day_threshold = int(progress_snapshot.get("pending_day_threshold", 1) or 1)
if pending_contract_rows:
    issue_rows = []
    critical_count = 0
    warning_count = 0
    for row in pending_contract_rows:
        symbol = str(row.get("symbol", "") or "").strip().upper()
        status_txt = str(row.get("status", "") or "").strip().lower()
        pending_days = int(row.get("pending_days", 0) or 0)
        issue_level = "INFO"
        if status_txt == "error":
            issue_level = "CRITICAL"
            critical_count += 1
        elif status_txt in {"empty_chunk", "no_data"} or pending_days > pending_day_threshold:
            issue_level = "WARNING"
            warning_count += 1
        issue_rows.append(
            {
                "issue_level": issue_level,
                "symbol": symbol,
                "option_type": str(row.get("option_type", "") or "").strip().upper(),
                "strike": float(row.get("strike", 0.0) or 0.0),
                "expiry_date": str(row.get("expiry_date", "") or ""),
                "pending_days": pending_days,
                "status": status_txt or "unknown",
                "last_candle_ts": str(row.get("last_candle_ts") or ""),
                "last_sync_at": str(row.get("last_sync_at") or ""),
            }
        )
    if critical_count > 0:
        st.error(
            f"Pending contract issues detected: {critical_count} critical, {warning_count} warning. "
            "Use auto backfill repair below."
        )
    elif warning_count > 0:
        st.warning(f"Pending contract issues detected: {warning_count} warning.")
    st.dataframe(pd.DataFrame(issue_rows), use_container_width=True, hide_index=True)

    repair_symbols = sorted(
        {
            str(r.get("symbol", "") or "").strip().upper()
            for r in pending_contract_rows
            if str(r.get("symbol", "") or "").strip()
        }
    )
    repair_symbols_csv = ",".join(repair_symbols)
    repair_c1, repair_c2 = st.columns([2, 1])
    with repair_c2:
        repair_allow_openchart_fallback = st.checkbox(
            "Allow OpenChart fallback (repair only)",
            value=False,
            help="Keep disabled by default; enable only if Upstox repeatedly returns empty/error for pending contracts.",
        )
    with repair_c1:
        if st.button("🛠 Auto Backfill Pending Contracts", type="secondary", disabled=(len(repair_symbols) == 0)):
            try:
                runner = _sync_runner_state()
                if runner["running"]:
                    st.warning(f"Upstox sync already running (PID {runner['pid']}). Wait for completion, then retry repair.")
                elif _active_duckdb_reader_conflicts():
                    conflicts = _active_duckdb_reader_conflicts()
                    st.error(
                        "Auto repair sync blocked because DuckDB reader processes are active. "
                        "Close Streamlit/live gateway first, then run sync from terminal."
                    )
                    st.code("\n".join(conflicts[:8]), language="text")
                    st.caption(
                        f"Terminal command: cd \"{ROOT}\" && ./run_upstox_intraday_sync.sh --symbols {repair_symbols_csv}"
                    )
                else:
                    repair_backfill_days = int(max(7, int(up_backfill_days)))
                    repair_days_per_req = 1
                    repair_contracts_per_run = int(max(12, min(200, len(repair_symbols) * 10)))
                    repair_cycles = 3
                    repair_max_runtime_sec = 1200
                    repair_env = {
                        "UPSTOX_HISTORICAL_TIMEOUT_SEC": "15.0",
                        "UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC": "25.0",
                        "UPSTOX_HISTORICAL_MAX_WAIT_SEC": "60.0",
                        "UPSTOX_HISTORICAL_RETRY_SEC": "1.2",
                        "MAX_RETRIES": str(max(2, int(up_max_retries))),
                        "DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK": (
                            "0" if bool(repair_allow_openchart_fallback) else "1"
                        ),
                    }
                    pid, cmd_text = _start_upstox_sync_background(
                        backfill_days=repair_backfill_days,
                        days_per_request=repair_days_per_req,
                        max_contracts_per_run=repair_contracts_per_run,
                        sleep_sec=float(up_sleep_sec),
                        max_retries=max(2, int(up_max_retries)),
                        cycles=repair_cycles,
                        max_runtime_sec=repair_max_runtime_sec,
                        symbols_csv=repair_symbols_csv,
                        provider="upstox",
                        mirror_main=False,
                        disable_live_contract_filter=True,
                        prune_intraday=False,
                        wipe_eod=False,
                        start_fresh=False,
                        confirm_destructive=False,
                        extra_env=repair_env,
                    )
                    st.success(
                        f"✅ Auto repair sync started (PID {pid}) for symbols: {repair_symbols_csv}. "
                        "This run uses strict safe mode + stronger timeout/retry profile."
                    )
                    st.caption(f"Command: `{cmd_text}`")
                    st.caption(f"Log file: `{UPSTOX_SYNC_LOG_FILE}`")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Could not start auto repair sync: {e}")

f1, f2, f3 = st.columns(3)
with f1:
    up_full_past_days = st.number_input(
        "Full Past Window (days)",
        min_value=30,
        max_value=3650,
        value=365,
        step=5,
        disabled=not bool(up_full_past_backfill),
        help="Used only when Full Past Backfill is enabled.",
    )
with f2:
    up_max_runtime_sec = st.number_input(
        "Max Runtime / Cycle (sec)",
        min_value=120,
        max_value=7200,
        value=1800 if bool(up_full_past_backfill) else 240,
        step=60,
    )
with f3:
    up_data_provider = st.selectbox(
        "Historical Provider",
        options=["upstox"],
        index=0,
        disabled=True,
        help="Locked for safety/stability.",
    )

for _k in ("dc_sync_prune_intraday", "dc_sync_wipe_eod", "dc_sync_start_fresh", "dc_sync_confirm_destructive"):
    if st.session_state.get(_k):
        st.session_state[_k] = False

up_prune_intraday = st.checkbox(
    "Prune non-priority intraday symbols (Blocked)",
    value=False,
    disabled=True,
    help="Blocked in safe mode.",
    key="dc_sync_prune_intraday",
)
up_wipe_eod = st.checkbox(
    "Wipe options_data (Blocked)",
    value=False,
    disabled=True,
    help="Blocked in safe mode.",
    key="dc_sync_wipe_eod",
)
up_mirror_main = st.checkbox(
    "Mirror into options_data (Blocked for safety)",
    value=False,
    disabled=True,
    help="Blocked in safe mode to avoid extra write pressure.",
)
up_start_fresh = st.checkbox(
    "Start from scratch (Blocked)",
    value=False,
    disabled=True,
    help="Blocked in safe mode.",
    key="dc_sync_start_fresh",
)
destructive_requested = bool(up_prune_intraday or up_wipe_eod or up_start_fresh)
up_confirm_destructive = st.checkbox(
    "Confirm destructive sync actions (Blocked)",
    value=False,
    disabled=True,
    key="dc_sync_confirm_destructive",
    help="Blocked in safe mode.",
)

effective_backfill_days = int(up_backfill_days)
effective_days_per_req = int(up_days_per_req)
effective_contracts_per_run = int(up_contracts_per_run)
effective_cycles = int(up_cycles)
effective_max_runtime_sec = int(up_max_runtime_sec)
effective_disable_live_contract_filter = False

if bool(up_full_past_backfill):
    effective_backfill_days = int(max(30, int(up_full_past_days)))
    effective_days_per_req = 1
    effective_contracts_per_run = int(max(20, int(up_contracts_per_run)))
    effective_cycles = int(max(10, int(up_cycles)))
    effective_max_runtime_sec = int(max(900, int(up_max_runtime_sec)))
    effective_disable_live_contract_filter = True
    st.caption(
        f"Full Past mode active -> backfill_days={effective_backfill_days}, "
        f"days/request={effective_days_per_req}, contracts/run={effective_contracts_per_run}, "
        f"cycles={effective_cycles}, max_runtime_sec={effective_max_runtime_sec}, "
        "live_contract_filter=disabled"
    )

if st.button("🚀 Sync Upstox 15m to DuckDB", type="primary"):
    if destructive_requested and not up_confirm_destructive:
        st.error("Destructive flags selected. Enable confirm checkbox first, then run sync.")
    else:
        try:
            runner = _sync_runner_state()
            if runner["running"]:
                st.warning(f"Upstox sync already running (PID {runner['pid']}).")
            elif _active_duckdb_reader_conflicts():
                conflicts = _active_duckdb_reader_conflicts()
                st.error(
                    "Manual Upstox sync blocked because DuckDB reader processes are active. "
                    "Close Streamlit/live gateway first, then run sync from terminal."
                )
                st.code("\n".join(conflicts[:8]), language="text")
                st.caption(
                    f"Terminal command: cd \"{ROOT}\" && ./run_upstox_intraday_sync.sh --symbols "
                    + ",".join([s.strip().upper() for s in up_symbols_raw.split(",") if s.strip()])
                )
            else:
                pid, cmd_text = _start_upstox_sync_background(
                    backfill_days=int(effective_backfill_days),
                    days_per_request=int(effective_days_per_req),
                    max_contracts_per_run=int(effective_contracts_per_run),
                    sleep_sec=float(up_sleep_sec),
                    max_retries=int(up_max_retries),
                    cycles=int(effective_cycles),
                    max_runtime_sec=int(effective_max_runtime_sec),
                    symbols_csv=",".join([s.strip().upper() for s in up_symbols_raw.split(",") if s.strip()]),
                    provider=str(up_data_provider),
                    mirror_main=bool(up_mirror_main),
                    disable_live_contract_filter=bool(effective_disable_live_contract_filter),
                    prune_intraday=bool(up_prune_intraday),
                    wipe_eod=bool(up_wipe_eod),
                    start_fresh=bool(up_start_fresh),
                    confirm_destructive=bool(up_confirm_destructive),
                )
                st.success(f"✅ Upstox sync started in background (PID {pid}).")
                st.caption(f"Command: `{cmd_text}`")
                st.caption(f"Log file: `{UPSTOX_SYNC_LOG_FILE}`")
                if destructive_requested:
                    st.session_state["dc_sync_prune_intraday"] = False
                    st.session_state["dc_sync_wipe_eod"] = False
                    st.session_state["dc_sync_start_fresh"] = False
                    st.session_state["dc_sync_confirm_destructive"] = False
                st.rerun()
        except Exception as e:
            if destructive_requested:
                st.session_state["dc_sync_prune_intraday"] = False
                st.session_state["dc_sync_wipe_eod"] = False
                st.session_state["dc_sync_start_fresh"] = False
                st.session_state["dc_sync_confirm_destructive"] = False
            st.error(f"❌ Could not start background sync: {e}")

sync_runner = _sync_runner_state()
sr1, sr2, sr3 = st.columns([1.4, 1, 1])
with sr1:
    st.metric("Sync Runner", "RUNNING" if sync_runner["running"] else "IDLE")
    if sync_runner["running"]:
        st.caption(f"PID: {sync_runner['pid']}")
with sr2:
    if st.button("🔄 Refresh Sync Status"):
        st.rerun()
with sr3:
    if st.button("🛑 Stop Background Sync", disabled=not sync_runner["running"]):
        try:
            os.kill(int(sync_runner["pid"]), 15)
            st.warning(f"Stop signal sent to PID {sync_runner['pid']}.")
            _clear_sync_pid()
            st.rerun()
        except Exception as e:
            st.error(f"Unable to stop sync: {e}")

sync_status_file_data = _read_sync_status_file()
if sync_status_file_data:
    st.caption(
        "Heartbeat: "
        + str(sync_status_file_data.get("written_at") or "N/A")
        + f" | status={sync_status_file_data.get('sync_completion_status', 'N/A')}"
        + f" | rows={int(sync_status_file_data.get('rows_inserted', 0) or 0)}"
        + f" | contracts={int(sync_status_file_data.get('contracts_processed', 0) or 0)}"
        + f" | pending={int(sync_status_file_data.get('pending_contracts', 0) or 0)}"
    )
    with st.expander("Last Sync Heartbeat JSON", expanded=False):
        st.json(sync_status_file_data)
st.caption(f"Runner log: `{UPSTOX_SYNC_LOG_FILE}`")

st.write("---")


# ================================================================
# FILE UPLOAD SECTION
# ================================================================
st.subheader("📤 Upload Bhavcopy Files")

st.info("""
Current mode applies to both upload and auto-update:
- `Relaxed Backfill`: keeps old/new Bhavcopy compatibility, preserves all expiries, removes duplicates
- `Strict Quality`: applies full sanitization filters (price/OHLC/volume/OTM/expiry)
""")

uploaded = st.file_uploader(
    "Upload NSE Bhavcopy CSV files",
    type=["csv"],
    accept_multiple_files=True,
    help="Select one or more Bhavcopy files to process"
)

if uploaded:
    all_dfs = []
    all_scopes = []
    all_reports = []
    processor = BhavcopyProcessor(sanitize_profile=sanitize_profile)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, file in enumerate(uploaded):
        status_text.write(f"Processing {idx+1}/{len(uploaded)}: {file.name}")
        progress_bar.progress((idx + 1) / len(uploaded))
        
        try:
            # Read CSV
            df_pd = pd.read_csv(file)
            df_pd.columns = [c.strip() for c in df_pd.columns]
            df = pl.from_pandas(df_pd)
            
            # Column mapping
            mapper = ColumnMapper()
            df = mapper.map_columns(df)
            
            if not mapper.validate_dataframe(df):
                st.error(f"❌ {file.name}: Validation failed")
                continue

            scope_cols = [c for c in ["date", "symbol", "option_type"] if c in df.columns]
            if "date" in scope_cols and "symbol" in scope_cols:
                all_scopes.append(df.select(scope_cols))
            
            # Expiry processing with sanitization
            df_processed, sanitization_report = processor.process(df)
            
            all_dfs.append(df_processed)
            all_reports.append({
                "filename": file.name,
                **sanitization_report
            })
            
            # Show sanitization results
            with st.expander(f"📊 {file.name} - Sanitization Report"):
                col1, col2, col3 = st.columns(3)
                col1.metric("Input Rows", f"{sanitization_report['total_input']:,}")
                col2.metric("Accepted", f"{sanitization_report['total_accepted']:,}")
                col3.metric("Rejected", f"{sanitization_report['total_rejected']:,}")
                
                if sanitization_report['rejection_rate'] > 0.10:
                    st.warning(f"⚠️ High rejection rate: {sanitization_report['rejection_rate']*100:.1f}%")
                
                # Breakdown
                st.write("**Rejection Breakdown:**")
                breakdown = pd.DataFrame({
                    "Reason": [
                        "Invalid Price",
                        "Invalid OHLC",
                        "Zero Volume/OI",
                        "Deep OTM",
                        "Far Expiry",
                        "Duplicates",
                        "Small Expiry Group"
                    ],
                    "Count": [
                        sanitization_report['rejected_price'],
                        sanitization_report['rejected_ohlc'],
                        sanitization_report['rejected_volume'],
                        sanitization_report['rejected_otm'],
                        sanitization_report['rejected_expiry'],
                        sanitization_report['rejected_duplicate'],
                        sanitization_report['rejected_small_expiry_group'],
                    ]
                })
                # FIX: use use_container_width=True instead of use_container_width
                st.dataframe(breakdown[breakdown['Count'] > 0], use_container_width=True)
        
        except Exception as e:
            st.error(f"❌ {file.name}: {str(e)}")
            continue
    
    progress_bar.empty()
    status_text.empty()
    
    if not all_dfs:
        st.error("❌ No valid files processed")
        st.stop()
    
    # ================================================================
    # MERGE FILES
    # ================================================================
    try:
        df = pl.concat(all_dfs, how="diagonal")
        scope_df = pl.concat(all_scopes, how="diagonal").unique() if all_scopes else None
        
        # Force selection of only required table columns
        _TABLE_COLUMNS = [
            "date", "symbol", "strike", "option_type",
            "open", "high", "low", "close", "vol", "oi", "oi_change",
            "expiry_date", "raw_expiry", "final_expiry", "minutes_to_expiry",
            "underlying_price",
        ]
        available_cols = [c for c in _TABLE_COLUMNS if c in df.columns]
        df = df.select(available_cols)
    except Exception as e:
        st.error(f"❌ Merge failed: {e}")
        st.stop()
    
    # Remove duplicate rows
    df = df.unique(subset=["date","symbol","strike","option_type","expiry_date"])
    
    st.success(f"✅ Total sanitized rows ready for insert: {df.height:,}")
    
    # ================================================================
    # AGGREGATE SANITIZATION REPORT
    # ================================================================
    st.write("---")
    st.subheader("📊 Aggregate Sanitization Report")
    
    total_input = sum(r['total_input'] for r in all_reports)
    total_accepted = sum(r['total_accepted'] for r in all_reports)
    total_rejected = sum(r['total_rejected'] for r in all_reports)
    avg_rejection_rate = total_rejected / total_input if total_input > 0 else 0.0
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Input", f"{total_input:,}")
    col2.metric("Total Accepted", f"{total_accepted:,}", delta=f"+{total_accepted}")
    col3.metric("Total Rejected", f"{total_rejected:,}", delta=f"-{total_rejected}")
    col4.metric("Rejection Rate", f"{avg_rejection_rate*100:.1f}%")
    
    if avg_rejection_rate > 0.20:
        st.warning(f"⚠️ High overall rejection rate: {avg_rejection_rate*100:.1f}%")
        st.info("Consider reviewing source data quality")
    elif avg_rejection_rate > 0.10:
        st.info(f"Moderate rejection rate: {avg_rejection_rate*100:.1f}%")
    else:
        st.success(f"✅ Low rejection rate: {avg_rejection_rate*100:.1f}%")
    
    # ================================================================
    # PREVIEW DATA
    # ================================================================
    st.write("---")
    st.subheader("📄 Data Preview")
    # FIX: use use_container_width=True instead of use_container_width
    st.dataframe(df.head(20).to_pandas(), use_container_width=True)
    
    # ================================================================
    # VALIDATION CHECKS
    # ================================================================
    st.write("---")
    st.subheader("✅ Validation Checks")
    
    # Underlying price validation
    null_underlying = df.filter(
        pl.col("underlying_price").is_null() | (pl.col("underlying_price") == 0)
    ).height
    
    if null_underlying > 0:
        st.error(f"❌ {null_underlying} rows have NULL/ZERO underlying_price")
    else:
        st.success("✅ All rows have valid underlying_price")
    
    # Price validation
    low_price = df.filter(pl.col("close") <= float(MIN_PRICE)).height
    if low_price > 0:
        st.warning(f"⚠️ {low_price} rows with close ≤ {MIN_PRICE:g}₹ (should be 0 after sanitization)")
    else:
        st.success(f"✅ No penny options (close > {MIN_PRICE:g}₹)")
    
    # OHLC validation
    zero_ohlc = df.filter(pl.col("high") <= pl.col("low")).height
    if zero_ohlc > 0:
        st.warning(f"⚠️ {zero_ohlc} zero-range candles (should be 0)")
    else:
        st.success("✅ All candles have valid OHLC range")
    
    # ================================================================
    # INSERT BUTTON
    # ================================================================
    st.write("---")
    
    if st.button("💾 Confirm Upload to Database", type="primary"):
        with st.spinner(f"Inserting {df.height:,} rows into database..."):
            try:
                insert_bar = st.progress(0, text="Preparing insert...")
                insert_bar.progress(30, text=f"Inserting {df.height:,} sanitized rows...")
                total_rows = db.insert_data(
                    df,
                    purge_existing_scope=True,
                    scope_df=scope_df,
                )
                insert_bar.progress(100, text="✅ Done!")
                insert_bar.empty()

                st.success(f"✅ Upload Successful! {df.height:,} rows inserted.")
                st.info(f"📊 Database now contains {total_rows:,} total rows")
                
                # Show post-insert health
                st.write("---")
                st.subheader("🏥 Post-Insert Health Check")
                health = db.get_health_report()
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Health Score", f"{health['health_score']:.0f}/100")
                col2.metric("Total Rows", f"{health['total_rows']:,}")
                col3.metric("Unique Symbols", health['unique_symbols'])
                
                if health['health_score'] >= 90:
                    st.success("✅ Database health excellent!")
                elif health['health_score'] >= 70:
                    st.info("⚠️ Database health moderate")
                else:
                    st.warning("⚠️ Database health poor - consider running sanitization")
                
                st.rerun()
            
            except Exception as e:
                st.error(f"❌ Insert failed: {str(e)}")


# ================================================================
# DATABASE STATS
# ================================================================
st.write("---")
st.subheader("📊 Database Statistics")

try:
    stats = db.get_statistics()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", f"{stats['total_rows']:,}")
    col2.metric("Unique Symbols", stats['unique_symbols'])
    
    date_range = stats['date_range']
    if date_range[0] and date_range[1]:
        col3.metric("Date Range", f"{date_range[0]} to {date_range[1]}")
    
    # Symbol distribution
    if stats.get('strikes_per_symbol'):
        st.write("**Symbol Distribution:**")
        dist_df = pd.DataFrame([
            {"Symbol": sym, "Unique Strikes": count}
            for sym, count in stats['strikes_per_symbol'].items()
        ])
        # FIX: use use_container_width=True instead of use_container_width
        st.dataframe(dist_df, use_container_width=True)

except Exception as e:
    st.error(f"Error loading statistics: {e}")


# ================================================================
# FOOTER INFO
# ================================================================
st.write("---")
st.info("""
**💡 Ingestion Notes (v3.1):**

- Use **Relaxed Backfill** for historical uploads (including pre-2024 files) and full-expiry coverage.
- Use **Strict Quality** when you want aggressive filtering on noisy files.
- Both modes keep schema and dedupe key unchanged.
""")
