"""
Intraday Optimizer page
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from intraday_optimizer import IntradayOptimizer
from upstox_intraday_sync import get_upstox_intraday_sync_progress
from settings import UPSTOX_INTRADAY_SYNC_CONFIG
from symbol_universe import resolve_symbol_universe
from ui_theme import apply_premium_theme, render_trading_cards, render_trading_runbook

BEST_CFG_PATH = ROOT / "models" / "intraday_optimizer_config.json"


def _load_best_payload() -> dict:
    if not BEST_CFG_PATH.exists():
        return {}
    try:
        return json.loads(BEST_CFG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


apply_premium_theme(
    title="Intraday Move Optimizer",
    subtitle="Optimize fast-move option specs from intraday candles or EOD proxy and auto-save best profile.",
    chips=[
        "Preset Engine",
        "Auto Fallback",
        "Best Config Save",
    ],
    badge="PREMIUM OPTIMIZER",
    art_variant="data",
)

render_trading_runbook(
    title="Optimizer Workflow",
    steps=[
        "Confirm intraday data status and latest timestamp coverage.",
        "Run Upstox 15m sync if pending-days are still high.",
        "Upload intraday CSV only when API coverage has gaps.",
        "Run optimization and inspect best-profile metrics.",
        "Push selected config to Smart Strategy and Option Desk.",
    ],
    hint="Keep cycles high for catch-up sync and avoid start-fresh unless you explicitly need a clean rebuild.",
)

render_trading_cards(
    title="Optimizer Panel Map",
    intro="This page is aligned for data readiness first, then optimization, then deployment to trading panels.",
    cards=[
        ("Intraday Data Status", "Quick health snapshot of rows, symbols, and time range.", "Status"),
        ("Upstox 15m Sync", "Incremental contract sync with resume-state and progress stats.", "Sync"),
        ("CSV Upload", "Manual injection path for broker/API gaps.", "Fallback"),
        ("Fast-Move Optimize", "Finds robust thresholds for intraday signal precision.", "Core"),
        ("Best Config Save", "Stores top profile into model config for reuse.", "Save"),
        ("Train + Quick Predict", "Immediate validation loop after optimization.", "Validate"),
    ],
)

opt = IntradayOptimizer()
AVAILABLE_SYMBOLS = resolve_symbol_universe(use_db=True, min_rows=1, limit=300)

st.subheader("📦 Intraday Data Status")
stats = opt.get_intraday_stats()
c1, c2, c3 = st.columns(3)
c1.metric("Total Intraday Rows", f"{stats['total_rows']:,}")
c2.metric("From", stats["min_ts"] or "N/A")
c3.metric("To", stats["max_ts"] or "N/A")
if stats.get("read_only_mode"):
    st.warning(
        "Database lock detected. Intraday uploads are disabled in read-only mode. "
        "Stop the lock-holder process, then refresh this page."
    )
    if stats.get("lock_message"):
        st.caption(f"Lock detail: {stats['lock_message']}")
if not stats.get("intraday_table_available", True):
    st.info("Intraday table is unavailable in current read-only session. EOD Proxy mode can still run.")
if stats.get("by_symbol"):
    st.caption("Rows by symbol: " + ", ".join([f"{k}={v:,}" for k, v in stats["by_symbol"].items()]))
st.caption(f"Best-config file: {stats['config_path']}")
st.caption(f"DuckDB Path: `{Path(opt.db_path)}`")

st.write("---")
st.subheader("☁️ Sync Upstox 15m (API)")
u1, u2, u3, u4 = st.columns(4)
with u1:
    up_backfill_days = st.number_input(
        "Backfill Days",
        min_value=30,
        max_value=365,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("backfill_days", 180)),
        step=5,
    )
with u2:
    up_days_per_req = st.number_input(
        "Days/Request",
        min_value=1,
        max_value=30,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("days_per_request", 30)),
        step=1,
    )
with u3:
    up_contracts_per_run = st.number_input(
        "Contracts/Run",
        min_value=1,
        max_value=200,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_contracts_per_run", 120)),
        step=1,
    )
with u4:
    up_sleep_sec = st.number_input(
        "Sleep (sec)",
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

g1, g2, g3, g4 = st.columns(4)
g1.metric(
    "State Days Done (avg)",
    f"{float(state_days_done):.1f}/{int(days_target)}"
    if (state_days_done is not None and days_target is not None and int(days_target) > 0)
    else "N/A",
)
g2.metric(
    "Pending Contracts",
    f"{pending_contracts}/{active_contracts}" if active_contracts > 0 else str(pending_contracts),
    f"{pending_contract_pct:.2f}%",
)
g3.metric(
    "Critical Missing",
    str(critical_missing_contracts),
    "full 180d/no-candle" if critical_missing_contracts > 0 else None,
)
g4.metric("State Last Sync", str(progress_snapshot.get("state_last_sync_at") or "N/A"))

h1, h2, h3, h4 = st.columns(4)
h1.metric(
    "DB Span Done (avg)",
    f"{float(db_days_done):.1f}/{int(days_target)}"
    if (db_days_done is not None and days_target is not None and int(days_target) > 0)
    else "N/A",
)
h2.metric("DB Span Pending (avg)", f"{float(db_days_left):.1f}" if db_days_left is not None else "N/A")
h3.metric("DB Trading Days (avg)", f"{float(db_trading_days_avg):.1f}" if db_trading_days_avg is not None else "N/A")
h4.metric("DB Symbols", f"{db_symbols_with_data}/{priority_scope_count}", f"missing {db_symbols_missing_data}")

j1, j2, j3, j4 = st.columns(4)
j1.metric("Pending P95", f"{pending_p95_days}d")
j2.metric("Worst-case Pending", f"{max_pending_days}d")
j3.metric(
    "Contract Completion",
    f"{float(progress_snapshot.get('sync_completion_pct', 0.0) or 0.0):.2f}%",
)
j4.metric("DB Earliest TS", db_priority_min_ts)

if progress_snapshot.get("days_progress_pct") is not None:
    pct = float(progress_snapshot.get("days_progress_pct", 0.0) or 0.0)
    st.progress(max(0.0, min(100.0, pct)) / 100.0)
    st.caption(
        "State Days = sync-state freshness/resume metric. "
        "DB Span = actual loaded history depth in intraday table for the current priority basket. "
        f"Contract completion is {float(progress_snapshot.get('sync_completion_pct', 0.0) or 0.0):.2f}% "
        f"for the current priority basket ({scope_label}); intraday totals at the top remain whole DuckDB "
        f"({int(progress_snapshot.get('intraday_symbols', 0) or 0)} symbols)."
    )
if str(progress_snapshot.get("sync_pending_message", "")).strip():
    st.caption(str(progress_snapshot.get("sync_pending_message")))

u5, u6, u7, u8 = st.columns(4)
with u5:
    up_symbols_raw = st.text_input(
        "Symbols (optional CSV)",
        value="",
        help="Blank = use configured priority symbols from live gateway config.",
    )
with u6:
    up_prune_intraday = st.checkbox(
        "Prune non-priority intraday rows",
        value=False,
        help="Deletes intraday rows for symbols outside priority list.",
        key="io_sync_prune_intraday",
    )
with u7:
    up_wipe_eod = st.checkbox(
        "Wipe options_data (danger)",
        value=False,
        help="Deletes full EOD bhavcopy table only when enabled.",
        key="io_sync_wipe_eod",
    )
with u8:
    up_cycles = st.number_input(
        "Cycles",
        min_value=1,
        max_value=20000,
        value=int(UPSTOX_INTRADAY_SYNC_CONFIG.get("cycles", 2000)),
        step=1,
        help="Catch-up recommendation: 2000 cycles. Use 20000 only for unattended long backfill.",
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
    key="io_sync_start_fresh",
)
destructive_requested = bool(up_prune_intraday or up_wipe_eod or up_start_fresh)
up_confirm_destructive = st.checkbox(
    "Confirm destructive sync actions (required for reset/prune/wipe)",
    value=False,
    key="io_sync_confirm_destructive",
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

if st.button("🚀 Sync Upstox 15m Now", type="primary"):
    if destructive_requested and not up_confirm_destructive:
        st.error("Destructive flags selected. Enable confirm checkbox first, then run sync.")
    else:
        st.warning(
            "In-page sync disabled to prevent DuckDB lock conflicts. "
            "Run sync from Data Center page (background runner) for stable tracking/backfill."
        )
        st.page_link("pages/data_center.py", label="Open Data Center Sync Runner", icon="🚀")

st.write("---")
st.subheader("📥 Upload Intraday CSV")
uploaded = st.file_uploader(
    "Upload 1m/5m CSV (required cols: ts/date, symbol, strike, option_type, expiry_date, OHLC, vol, oi, underlying_price)",
    type=["csv"],
    accept_multiple_files=True,
    disabled=bool(stats.get("read_only_mode")),
)

if uploaded:
    total_added = 0
    for f in uploaded:
        try:
            df = pd.read_csv(f)
            res = opt.insert_intraday_df(df)
            if res.get("success"):
                total_added += int(res.get("rows", 0))
                st.success(f"{f.name}: added {res.get('rows', 0):,} rows")
            else:
                st.error(f"{f.name}: {res.get('error', 'insert failed')}")
        except Exception as e:
            st.error(f"{f.name}: {e}")
    if total_added > 0:
        st.info(f"Total inserted this run: {total_added:,}")
        st.rerun()

st.write("---")
st.subheader("🧠 Optimize Fast-Move Logic")
presets = {
    "Aggressive": {"target_move": 30.0, "hold_mins": 120, "lookback": 120, "min_samples": 150, "hold_sessions": 2},
    "Balanced (Recommended)": {"target_move": 25.0, "hold_mins": 120, "lookback": 150, "min_samples": 300, "hold_sessions": 2},
    "Safe": {"target_move": 20.0, "hold_mins": 90, "lookback": 180, "min_samples": 500, "hold_sessions": 2},
}
preset_name = st.selectbox("Optimization Preset", list(presets.keys()), index=1)
if st.button("Apply Preset"):
    p = presets[preset_name]
    st.session_state.opt_target_move = p["target_move"]
    st.session_state.opt_hold_mins = p["hold_mins"]
    st.session_state.opt_lookback = p["lookback"]
    st.session_state.opt_min_samples = p["min_samples"]
    st.session_state.opt_hold_sessions = p["hold_sessions"]
    st.rerun()

data_mode = st.radio(
    "Data Source",
    ["Uploaded Intraday (1m/5m)", "Use Existing DB (EOD Proxy)"],
    horizontal=True,
)
auto_fallback = st.checkbox(
    "Auto fallback to EOD Proxy if intraday rows are missing",
    value=True,
)

col1, col2, col3, col4 = st.columns(4)
with col1:
    target_move = st.number_input(
        "Target Move %",
        min_value=5.0,
        max_value=150.0,
        value=float(st.session_state.get("opt_target_move", 30.0)),
        step=1.0,
        key="opt_target_move",
    )
with col2:
    hold_mins = st.number_input(
        "Max Hold (minutes)",
        min_value=15,
        max_value=240,
        value=int(st.session_state.get("opt_hold_mins", 120)),
        step=5,
        key="opt_hold_mins",
    )
with col3:
    lookback = st.number_input(
        "Lookback Days",
        min_value=15,
        max_value=365,
        value=int(st.session_state.get("opt_lookback", 120)),
        step=5,
        key="opt_lookback",
    )
with col4:
    min_samples = st.number_input(
        "Min Samples / Spec",
        min_value=50,
        max_value=5000,
        value=int(st.session_state.get("opt_min_samples", 200)),
        step=50,
        key="opt_min_samples",
    )

hold_sessions = 2
if data_mode == "Use Existing DB (EOD Proxy)":
    hold_sessions = st.number_input(
        "Forward Sessions (EOD Proxy)",
        min_value=1,
        max_value=5,
        value=int(st.session_state.get("opt_hold_sessions", 2)),
        step=1,
        key="opt_hold_sessions",
    )

exclude_p1 = st.checkbox("Exclude day-after-expiry entries", value=True)

if st.button("🚀 Run Intraday Optimization", type="primary"):
    with st.spinner("Scanning all parameter combinations..."):
        try:
            if data_mode == "Uploaded Intraday (1m/5m)":
                try:
                    result = opt.optimize_for_fast_move(
                        target_move_pct=float(target_move),
                        max_hold_minutes=int(hold_mins),
                        lookback_days=int(lookback),
                        exclude_day_after_expiry=bool(exclude_p1),
                        min_samples=int(min_samples),
                    )
                except Exception as intraday_err:
                    err_txt = str(intraday_err)
                    if auto_fallback and "No intraday rows found" in err_txt:
                        st.warning("No intraday rows found. Auto-fallback activated: running EOD Proxy optimization.")
                        result = opt.optimize_from_eod_options(
                            target_move_pct=float(target_move),
                            horizon_sessions=int(hold_sessions),
                            lookback_days=int(lookback),
                            exclude_day_after_expiry=bool(exclude_p1),
                            min_samples=int(min_samples),
                        )
                    else:
                        raise
            else:
                result = opt.optimize_from_eod_options(
                    target_move_pct=float(target_move),
                    horizon_sessions=int(hold_sessions),
                    lookback_days=int(lookback),
                    exclude_day_after_expiry=bool(exclude_p1),
                    min_samples=int(min_samples),
                )
            st.success("Optimization complete. Best config auto-saved.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Hit Rate", f"{result.best_metrics['hit_rate_pct']:.2f}%")
            m2.metric("Safe DD Rate", f"{result.best_metrics['safe_dd_pct']:.2f}%")
            m3.metric("Samples", f"{result.best_metrics['samples']:,}")
            m4, m5 = st.columns(2)
            m4.metric("CE-PE Corr", f"{(result.best_metrics.get('ce_pe_corr') if result.best_metrics.get('ce_pe_corr') is not None else 0):.3f}")
            m5.metric("Bar Size", f"{result.bar_minutes} min")

            st.json(result.best_config)
            st.caption(
                f"Scanned {result.tested:,} spec-combos on {result.rows_scanned:,} entry rows. "
                f"Saved to: {opt.best_config_path}"
            )
            st.info(
                f"Auto Risk: min SL={result.best_config.get('auto_min_sl_pct', 0):.2f}% | "
                f"trail trigger={result.best_config.get('auto_trail_trigger_pct', 0):.2f}% | "
                f"trail buffer={result.best_config.get('auto_trail_buffer_pct', 0):.2f}%"
            )
            if data_mode == "Use Existing DB (EOD Proxy)":
                st.warning("EOD Proxy mode active: 2-hour move is approximated via forward sessions, not exact intraday candles.")
        except Exception as e:
            st.error(f"Optimization failed: {e}")

st.write("---")
st.subheader("🤖 Train + Quick Predict From Best Config")
payload = _load_best_payload()
best_cfg = payload.get("best_config") if payload else None
if not best_cfg:
    st.caption("Run optimizer first to generate best config.")
else:
    st.caption("Best config detected. You can train model and run quick prediction using this profile.")
    t1, t2, t3 = st.columns(3)
    with t1:
        qp_symbol = st.selectbox("Quick Predict Symbol", AVAILABLE_SYMBOLS, index=0)
    with t2:
        qp_type = st.selectbox("Option Type", ["CE", "PE"], index=0)
    with t3:
        forward_for_train = int(best_cfg.get("target_horizon_sessions", 2) or 2)

    if st.button("🚀 Train On Best + Run Quick Predict", type="primary"):
        with st.spinner("Training model and generating quick prediction..."):
            try:
                from trainer import XGBTrainer
                trainer = XGBTrainer(seq_len=20, forward_window=max(1, min(10, forward_for_train)), test_size=0.2)
                metrics = trainer.train(data_source="AUTO", continue_from_existing=True)
                st.success("Training completed with best-profile forward window.")
                st.caption(str(metrics))
            except Exception as e:
                st.error(f"Training failed: {e}")
            try:
                from predictor import PredictionEngine
                eng = PredictionEngine()
                pred = eng.predict_auto(symbol=qp_symbol, option_type=qp_type)
                st.success("Quick prediction generated.")
                st.json(
                    {
                        "symbol": pred.get("symbol"),
                        "option_type": pred.get("option_type"),
                        "selected_expiry": pred.get("selected_expiry"),
                        "target_gain_%": pred.get("target_gain_%"),
                        "stoploss_%": pred.get("stoploss_%"),
                        "auto_min_sl_pct": pred.get("auto_min_sl_pct"),
                        "auto_trail_trigger_pct": pred.get("auto_trail_trigger_pct"),
                        "auto_trail_buffer_pct": pred.get("auto_trail_buffer_pct"),
                        "is_trade_allowed": pred.get("is_trade_allowed"),
                        "auto_gate_reasons": pred.get("auto_gate_reasons"),
                    }
                )
            except Exception as e:
                st.error(f"Quick predict failed: {e}")

with st.expander("ℹ️ How this works"):
    st.markdown(
        """
- System computes future max gain within your max-hold window (e.g. 120 min).
- It tests DTE, moneyness, entry-price zone, volume-rank, OI-rank, and candle-range caps.
- Best spec is selected by composite score: hit-rate + drawdown safety + upside percentile.
- Config is saved automatically and can be reused in live filter logic.
        """
    )
