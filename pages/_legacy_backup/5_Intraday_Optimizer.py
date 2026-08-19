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
from upstox_intraday_sync import get_upstox_intraday_sync_progress, sync_upstox_intraday_15m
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
g1, g2, g3, g4 = st.columns(4)
days_target = progress_snapshot.get("days_target")
days_done = progress_snapshot.get("days_completed_avg")
days_left = progress_snapshot.get("days_remaining_avg")
g1.metric(
    "15m Days Done (avg)",
    f"{float(days_done):.1f}/{int(days_target)}"
    if (days_done is not None and days_target is not None and int(days_target) > 0)
    else "N/A",
)
g2.metric("15m Days Pending (avg)", f"{float(days_left):.1f}" if days_left is not None else "N/A")
g3.metric(
    "15m Days Progress",
    f"{float(progress_snapshot.get('days_progress_pct', 0.0) or 0.0):.2f}%"
    if progress_snapshot.get("days_progress_pct") is not None
    else "N/A",
)
g4.metric("State Last Sync", str(progress_snapshot.get("state_last_sync_at") or "N/A"))
if progress_snapshot.get("days_progress_pct") is not None:
    pct = float(progress_snapshot.get("days_progress_pct", 0.0) or 0.0)
    st.progress(max(0.0, min(100.0, pct)) / 100.0)
if str(progress_snapshot.get("sync_pending_message", "")).strip():
    st.caption(str(progress_snapshot.get("sync_pending_message")))
if progress_snapshot.get("max_pending_days") is not None:
    st.caption(f"Worst-case pending lag: {int(progress_snapshot.get('max_pending_days', 0) or 0)} day(s)")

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
        symbols_override = [s.strip().upper() for s in up_symbols_raw.split(",") if s.strip()]
        with st.spinner("Fetching Upstox historical 15m data in chunks..."):
            try:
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
                st.success("Upstox sync completed.")
                top_summary = {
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
                    "removed_intraday_rows": summary.get("removed_intraday_rows"),
                    "removed_eod_rows": summary.get("removed_eod_rows"),
                    "priority_symbols": summary.get("priority_symbols"),
                }
                st.json(top_summary)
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
                    st.session_state["io_sync_prune_intraday"] = False
                    st.session_state["io_sync_wipe_eod"] = False
                    st.session_state["io_sync_start_fresh"] = False
                    st.session_state["io_sync_confirm_destructive"] = False
                st.rerun()
            except Exception as e:
                if destructive_requested:
                    st.session_state["io_sync_prune_intraday"] = False
                    st.session_state["io_sync_wipe_eod"] = False
                    st.session_state["io_sync_start_fresh"] = False
                    st.session_state["io_sync_confirm_destructive"] = False
                st.error(f"Upstox sync failed: {e}")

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
