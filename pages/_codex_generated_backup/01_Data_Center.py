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
from pathlib import Path
from datetime import datetime, timedelta
import duckdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from db_manager import BhavcopyProcessor, DatabaseManager, MIN_PRICE
from column_mapper import ColumnMapper
from auto_bhavcopy_updater import NSEBhavcopyDownloader
from upstox_intraday_sync import get_upstox_intraday_sync_progress, sync_upstox_intraday_15m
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

i4, i5, i6, i7 = st.columns(4)
with i4:
    up_backfill_default = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("backfill_days", 180))
    up_backfill_default = max(1, min(365, up_backfill_default))
    up_backfill_days = st.number_input(
        "Backfill Days (API)",
        min_value=1,
        max_value=365,
        value=up_backfill_default,
        step=1,
    )
with i5:
    up_days_per_req = st.number_input(
        "Days/Request (chunk)",
        min_value=1,
        max_value=30,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("days_per_request", 30)),
        step=1,
    )
with i6:
    up_contracts_per_run = st.number_input(
        "Contracts/Run",
        min_value=1,
        max_value=500,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_contracts_per_run", 120)),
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
p1, p2, p3, p4 = st.columns(4)
days_target = progress_snapshot.get("days_target")
days_done = progress_snapshot.get("days_completed_avg")
days_left = progress_snapshot.get("days_remaining_avg")
p1.metric(
    "15m Days Done (avg)",
    f"{float(days_done):.1f}/{int(days_target)}"
    if (days_done is not None and days_target is not None and int(days_target) > 0)
    else "N/A",
)
p2.metric(
    "15m Days Pending (avg)",
    f"{float(days_left):.1f}" if days_left is not None else "N/A",
)
p3.metric(
    "15m Days Progress",
    f"{float(progress_snapshot.get('days_progress_pct', 0.0) or 0.0):.2f}%"
    if progress_snapshot.get("days_progress_pct") is not None
    else "N/A",
)
p4.metric("State Last Sync", str(progress_snapshot.get("state_last_sync_at") or "N/A"))
if progress_snapshot.get("days_progress_pct") is not None:
    pct = float(progress_snapshot.get("days_progress_pct", 0.0) or 0.0)
    st.progress(max(0.0, min(100.0, pct)) / 100.0)
if str(progress_snapshot.get("sync_pending_message", "")).strip():
    st.caption(str(progress_snapshot.get("sync_pending_message")))
if progress_snapshot.get("max_pending_days") is not None:
    st.caption(f"Worst-case pending lag: {int(progress_snapshot.get('max_pending_days', 0) or 0)} day(s)")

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
    up_prune_intraday = st.checkbox(
        "Prune non-priority intraday symbols",
        value=False,
        help="Deletes intraday rows of symbols outside priority list.",
        key="dc_sync_prune_intraday",
    )
with i11:
    up_cycles = st.number_input(
        "Cycles",
        min_value=1,
        max_value=20000,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("cycles", 2000)),
        step=1,
        help="Catch-up recommendation: 2000 cycles. Use 20000 only for unattended long backfill.",
    )

up_wipe_eod = st.checkbox(
    "Danger: wipe options_data (EOD Bhavcopy table)",
    value=False,
    help="Only enable if you intentionally want EOD table cleared.",
    key="dc_sync_wipe_eod",
)
up_mirror_main = st.checkbox(
    "Mirror latest daily snapshot into options_data (main)",
    value=bool(UPSTOX_INTRADAY_SYNC_CONFIG.get("mirror_to_options_data", True)),
    help="Stores latest 15m candle snapshot per contract/day into main table without replacing historical Bhavcopy rows.",
)
up_start_fresh = st.checkbox(
    "Start from scratch (clear intraday + sync state)",
    value=False,
    help="First cycle only: clears intraday_options_data and upstox_intraday_sync_state, then starts fresh backfill.",
    key="dc_sync_start_fresh",
)
destructive_requested = bool(up_prune_intraday or up_wipe_eod or up_start_fresh)
up_confirm_destructive = st.checkbox(
    "Confirm destructive sync actions (required for reset/prune/wipe)",
    value=False,
    key="dc_sync_confirm_destructive",
    help="Blocks accidental data deletion. Keep OFF unless you intentionally want reset/prune/wipe.",
)
provider_options = ["upstox", "auto", "openchart"]
default_provider = str(UPSTOX_INTRADAY_SYNC_CONFIG.get("data_provider", "upstox")).strip().lower()
if default_provider not in provider_options:
    default_provider = "upstox"
up_data_provider = st.selectbox(
    "Historical Provider",
    options=provider_options,
    index=provider_options.index(default_provider),
    help="`auto` = Upstox first, OpenChart fallback.",
)

if st.button("🚀 Sync Upstox 15m to DuckDB", type="primary"):
    if destructive_requested and not up_confirm_destructive:
        st.error("Destructive flags selected. Enable confirm checkbox first, then run sync.")
    else:
        with st.spinner("Running Upstox chunk sync into DuckDB..."):
            try:
                db.ensure_intraday_table()
                symbols_override = [s.strip().upper() for s in up_symbols_raw.split(",") if s.strip()]
                cycles = max(1, int(up_cycles))
                agg_rows = 0
                agg_contracts = 0
                summary = {}
                cycle_details = []
                for ci in range(cycles):
                    summary = sync_upstox_intraday_15m(
                        backfill_days=int(up_backfill_days),
                        interval="15minute",
                        days_per_request=int(up_days_per_req),
                        max_contracts_per_run=int(up_contracts_per_run),
                        sleep_sec=float(up_sleep_sec),
                        max_retries=int(up_max_retries),
                        symbols=symbols_override,
                        prune_non_priority_intraday=bool(up_prune_intraday),
                        wipe_options_data=bool(up_wipe_eod) if ci == 0 else False,
                        mirror_to_options_data=bool(up_mirror_main),
                        data_provider=str(up_data_provider),
                        reset_intraday_state=bool(up_start_fresh) if ci == 0 else False,
                        confirm_destructive_ops=bool(up_confirm_destructive),
                    )
                    agg_rows += int(summary.get("rows_inserted", 0) or 0)
                    agg_contracts += int(summary.get("contracts_processed", 0) or 0)
                    cycle_details.append(
                        {
                            "cycle": ci + 1,
                            "contracts_processed": int(summary.get("contracts_processed", 0) or 0),
                            "rows_inserted": int(summary.get("rows_inserted", 0) or 0),
                        }
                    )
                    if int(summary.get("contracts_processed", 0) or 0) <= 0:
                        break
                sync_status = str(summary.get("sync_completion_status", "") or "").upper()
                if sync_status == "SKIPPED_LOCK_HELD" or bool(summary.get("lock_skipped", False)):
                    lock_owner = str(summary.get("lock_owner", "") or "").strip()
                    owner_txt = f" | owner={lock_owner}" if lock_owner else ""
                    st.warning(f"Upstox sync skipped: another run is already active{owner_txt}.")
                elif sync_status in {"PENDING", "UNKNOWN"}:
                    st.warning("⚠️ Upstox intraday sync finished with pending backlog.")
                else:
                    st.success("✅ Upstox intraday sync complete.")
                st.json(
                    {
                        "contract_discovery_source": summary.get("contract_discovery_source"),
                        "api_interval_used": summary.get("api_interval_used"),
                        "aggregate_minutes": summary.get("aggregate_minutes"),
                        "data_provider_requested": summary.get("data_provider_requested"),
                        "data_provider_effective": summary.get("data_provider_effective"),
                        "provider_usage_upstox": summary.get("provider_usage_upstox"),
                        "provider_usage_openchart": summary.get("provider_usage_openchart"),
                        "contracts_discovered": summary.get("contracts_discovered"),
                        "contracts_processed": summary.get("contracts_processed"),
                        "rows_inserted": summary.get("rows_inserted"),
                        "rows_input_raw": summary.get("rows_input_raw"),
                        "rows_clean": summary.get("rows_clean"),
                        "rows_dropped_filtered": summary.get("rows_dropped_filtered"),
                        "insert_error_contracts": summary.get("insert_error_contracts"),
                        "rows_total_intraday": summary.get("rows_total_intraday"),
                        "rows_total_main": summary.get("rows_total_main"),
                        "mirror_to_options_data": summary.get("mirror_to_options_data"),
                        "main_rows_bootstrap_prepared": summary.get("main_rows_bootstrap_prepared"),
                        "main_rows_bootstrap_new": summary.get("main_rows_bootstrap_new"),
                        "main_rows_bootstrap_upserted_live": summary.get("main_rows_bootstrap_upserted_live"),
                        "main_rows_prepared_from_intraday": summary.get("main_rows_prepared_from_intraday"),
                        "main_rows_inserted_new": summary.get("main_rows_inserted_new"),
                        "main_rows_upserted_live": summary.get("main_rows_upserted_live"),
                        "checkpoint_status": summary.get("checkpoint_status"),
                        "checkpoint_ok_count": summary.get("checkpoint_ok_count"),
                        "checkpoint_error_count": summary.get("checkpoint_error_count"),
                        "reset_intraday_state": summary.get("reset_intraday_state"),
                        "confirm_destructive_ops": summary.get("confirm_destructive_ops"),
                        "reset_removed_intraday_rows": summary.get("reset_removed_intraday_rows"),
                        "reset_removed_state_rows": summary.get("reset_removed_state_rows"),
                        "repair_tail_days": summary.get("repair_tail_days"),
                        "checkpoint_every_contracts": summary.get("checkpoint_every_contracts"),
                        "intraday_min_ts": summary.get("intraday_min_ts"),
                        "intraday_max_ts": summary.get("intraday_max_ts"),
                        "sync_completion_status": summary.get("sync_completion_status"),
                        "sync_completion_pct": summary.get("sync_completion_pct"),
                        "pending_contracts": summary.get("pending_contracts"),
                        "pending_symbols": summary.get("pending_symbols"),
                        "max_pending_days": summary.get("max_pending_days"),
                        "days_target": summary.get("days_target"),
                        "days_completed_est": summary.get("days_completed_est"),
                        "days_remaining_est": summary.get("days_remaining_est"),
                        "days_completed_avg": summary.get("days_completed_avg"),
                        "days_remaining_avg": summary.get("days_remaining_avg"),
                        "days_progress_pct": summary.get("days_progress_pct"),
                        "sync_pending_message": summary.get("sync_pending_message"),
                        "cycles_requested": cycles,
                        "cycles_run": len(cycle_details),
                        "contracts_processed_total": agg_contracts,
                        "rows_inserted_total": agg_rows,
                        "removed_intraday_rows": summary.get("removed_intraday_rows"),
                        "removed_eod_rows": summary.get("removed_eod_rows"),
                        "priority_symbols": summary.get("priority_symbols"),
                    }
                )
                if str(summary.get("sync_completion_status", "")).upper() == "COMPLETE":
                    st.success(str(summary.get("sync_pending_message") or "Upstox sync completed with no pending contracts."))
                else:
                    st.warning(str(summary.get("sync_pending_message") or "Pending contracts still remain."))
                if len(cycle_details) > 1:
                    st.dataframe(pd.DataFrame(cycle_details), use_container_width=True, height=180)
                details = summary.get("details") or []
                if details:
                    st.dataframe(pd.DataFrame(details), use_container_width=True, height=260)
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
                st.error(f"❌ Upstox sync failed: {e}")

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
