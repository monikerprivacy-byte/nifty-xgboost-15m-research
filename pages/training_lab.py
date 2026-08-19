"""
training_lab.py - SMART PRODUCTION v11.0
=========================================
Streamlit UI for training with smart strategy panel integration.

PRODUCTION-SAFE:
✅ Robust JSON loading with error handling
✅ Graceful degradation on corrupted metadata
✅ Never crashes on JSON errors
✅ Clear user feedback
"""

import streamlit as st
import polars as pl
import numpy as np
import sys
import subprocess
from pathlib import Path
import json
from datetime import datetime, timedelta

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
ULTRA_MANIFEST_PATH = ROOT / "models" / "ultra_hybrid" / "ultra_hybrid_manifest.json"

from trainer import XGBTrainer
from db_manager import DatabaseManager
from ui_theme import apply_premium_theme, render_trading_cards, render_trading_runbook
from settings import (
    BEST_MODEL_PATH,
    METADATA_PATH,
    XGB_TRAINING_CONFIG,
    STRICT_TRADING_CONFIG,
    SMART_STRATEGY_CONFIG,
    RETRAIN_PROFILES,
    XGB_MODEL_PATHS,
)

st.set_page_config(page_title="AI Training Lab v11.0", layout="wide")

apply_premium_theme(
    title="AI Training Lab",
    subtitle="Train and validate XGBoost models with rolling-window control and adaptive threshold metadata.",
    chips=[
        "Smart Retrain",
        "AUTO/INTRADAY/EOD Source",
        "Model Diagnostics",
    ],
    badge="PREMIUM MODEL LAB",
    art_variant="strategy",
)

render_trading_runbook(
    title="Model Training Runbook",
    steps=[
        "Verify data source in sidebar (AUTO is safest for beginners).",
        "Choose retrain profile like LAST_180D_DEEP_SCAN for balanced drift + anti-underfit tuning.",
        "Run training and wait for diagnostics + metrics to populate.",
        "Review adaptive spike threshold and feature importance before save.",
        "Only then move to Option Desk for live inference.",
    ],
    hint="If metrics drop suddenly, switch profile to LAST_120D and retrain once before changing strategy settings.",
)

render_trading_cards(
    title="Training Panel Map",
    intro="This page is structured from config -> execution -> diagnostics so decision flow stays consistent.",
    cards=[
        ("Sidebar Config", "Sequence, split, retrain profile, and data-source selection.", "Input"),
        ("Training Action", "Starts full XGBoost pipeline with safe fallback handling.", "Run"),
        ("Distribution View", "Checks output ranges for gain/stop/direction sanity.", "Check"),
        ("Performance View", "Validates score, win-rate proxies, and model stability.", "Validate"),
        ("Diagnostics", "Explains feature behavior and adaptive spike calibration.", "Deep Dive"),
        ("System Info", "Final status before moving to strategy or desk.", "Exit Gate"),
    ],
)

db = DatabaseManager()

_PREFERRED_PROFILE_ORDER = [
    "LAST_365D",
    "LAST_180D_DEEP_SCAN (Best)",
    "LAST_180D (Recommended)",
    "LAST_120D",
]
DEFAULT_RETRAIN_PROFILE = next(
    (p for p in _PREFERRED_PROFILE_ORDER if p in RETRAIN_PROFILES),
    next(iter(RETRAIN_PROFILES.keys()), "FULL_HISTORY"),
)


# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

def load_model_metadata():
    """
    Load model metadata with production-safe error handling.
    
    Returns:
        dict | None: Metadata dict if successful, None if missing/corrupted
    
    PRODUCTION-SAFE:
    - Returns None on any error (missing file, corrupt JSON, etc.)
    - Never crashes the app
    - Logs warnings for debugging
    """
    metadata_path = Path(METADATA_PATH)
    
    # Check if file exists
    if not metadata_path.exists():
        return None
    
    try:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        # Validate basic structure
        if not isinstance(metadata, dict):
            st.warning("⚠️ Metadata file has invalid format. Please retrain the model.")
            return None
        
        return metadata
        
    except json.JSONDecodeError as e:
        st.error(f"❌ Metadata file is corrupted (JSON error). Please retrain the model.")
        st.caption(f"Technical details: {str(e)}")
        return None
        
    except Exception as e:
        st.error(f"❌ Failed to load metadata: {str(e)}")
        return None


def load_ultra_manifest():
    """Load ultra-hybrid manifest if present and valid."""
    if not ULTRA_MANIFEST_PATH.exists():
        return None
    try:
        with open(ULTRA_MANIFEST_PATH, "r") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return payload
    except Exception as e:
        st.warning(f"⚠️ Could not load ultra-hybrid manifest: {e}")
    return None


def pick_latest_training_view():
    """
    Prefer the most recently updated training artifact between:
    - legacy global metadata (models/xgb_meta.json)
    - ultra-hybrid segmented manifest
    """
    meta = load_model_metadata()
    ultra = load_ultra_manifest()

    def _mtime(path: Path) -> float:
        try:
            return float(path.stat().st_mtime)
        except Exception:
            return -1.0

    meta_mtime = _mtime(Path(METADATA_PATH))
    ultra_mtime = _mtime(ULTRA_MANIFEST_PATH)

    if ultra is not None and ultra_mtime >= meta_mtime:
        return {"kind": "ultra", "payload": ultra}
    if meta is not None:
        return {"kind": "global", "payload": meta}
    if ultra is not None:
        return {"kind": "ultra", "payload": ultra}
    return None


def display_model_distribution(metadata):
    """Display model output distributions."""
    if not metadata:
        st.info("📊 Train the model first to see distributions")
        return
    
    st.subheader("📊 Model Output Distribution")
    
    outputs = metadata.get("model_outputs", {})
    
    if not outputs:
        st.warning("⚠️ Model outputs not found in metadata. Retrain recommended.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Gain Predictions**")
        gain = outputs.get("gain", {})
        st.metric("Range", f"[{gain.get('min', 0):.2f}, {gain.get('max', 0):.2f}]%")
        st.metric("Mean", f"{gain.get('mean', 0):.2f}%")
        st.metric("P50", f"{gain.get('p50', 0):.2f}%")
    
    with col2:
        st.markdown("**Stop Predictions**")
        stop = outputs.get("stop", {})
        st.metric("Range", f"[{stop.get('min', 0):.2f}, {stop.get('max', 0):.2f}]%")
        st.metric("Mean", f"{stop.get('mean', 0):.2f}%")
        st.metric("P50", f"{stop.get('p50', 0):.2f}%")
    
    col3, col4, col5 = st.columns(3)
    
    with col3:
        st.markdown("**Direction**")
        dir_prob = outputs.get("direction", {})
        st.metric("Mean", f"{dir_prob.get('mean', 0):.3f}")
    
    with col4:
        st.markdown("**Spike**")
        spike = outputs.get("spike", {})
        st.metric("Mean", f"{spike.get('mean', 0):.3f}")
    
    with col5:
        st.markdown("**Score**")
        score = outputs.get("spike_score", {})
        st.metric("Mean", f"{score.get('mean', 0):.2f}")


# ===========================================================================
# SIDEBAR - TRAINING CONFIG
# ===========================================================================

st.sidebar.header("⚙️ Training Configuration")

seq_len = st.sidebar.number_input(
    "Sequence Length",
    min_value=10,
    max_value=30,
    value=int(XGB_TRAINING_CONFIG.get("seq_len", 20)),
)

forward_window = st.sidebar.number_input(
    "Forward Window",
    min_value=1,
    max_value=10,
    value=int(XGB_TRAINING_CONFIG.get("forward_window", 5)),
)

test_size = st.sidebar.slider(
    "Test Split %",
    min_value=10,
    max_value=40,
    value=int((1.0 - XGB_TRAINING_CONFIG.get("train_split", 0.8)) * 100),
) / 100.0

adaptive_spike_fallback_pct = st.sidebar.number_input(
    "Adaptive Spike Fallback (%)",
    min_value=1.0,
    max_value=30.0,
    value=float(XGB_TRAINING_CONFIG.get("adaptive_spike_fallback_pct", 8.0)),
    step=0.5,
    help="ATR-based threshold unavailable ho to ye fallback threshold use hoga.",
)

adaptive_spike_min_samples = st.sidebar.number_input(
    "ATR Min Samples",
    min_value=5,
    max_value=500,
    value=int(XGB_TRAINING_CONFIG.get("adaptive_spike_min_samples", 20)),
    step=5,
    help="Itne valid ATR samples ke baad hi volatility-based threshold apply hoga.",
)

st.sidebar.write("---")

# XGBoost settings display
with st.sidebar.expander("🔧 XGBoost Settings", expanded=False):
    xgb_params = XGB_TRAINING_CONFIG.get("xgb_params", {})
    st.markdown("*Edit in settings.py*")
    st.json(xgb_params)

st.sidebar.write("---")

st.sidebar.subheader("🔄 Auto-Retrain Profile")
profile_options = list(RETRAIN_PROFILES.keys())
default_profile_index = profile_options.index(DEFAULT_RETRAIN_PROFILE) if DEFAULT_RETRAIN_PROFILE in profile_options else 0
retrain_profile = st.sidebar.selectbox(
    "Data Window Profile",
    options=profile_options,
    index=default_profile_index,
    help="Rolling window for daily fresh training to reduce concept drift.",
)
rolling_days = RETRAIN_PROFILES[retrain_profile]["rolling_days"]
if rolling_days is None:
    train_min_date = None
    st.sidebar.caption("Using full available history.")
else:
    train_min_date = (datetime.now().date() - timedelta(days=int(rolling_days))).strftime("%Y-%m-%d")
    st.sidebar.caption(f"Training window: from {train_min_date} to today")

delete_old_models = st.sidebar.checkbox(
    "Delete old model files before training",
    value=True,
    help="Useful for daily fresh training runs.",
)

data_source_label = st.sidebar.selectbox(
    "Training Data Source",
    options=[
        "AUTO (Recommended)",
        "HYBRID (Intraday + EOD)",
        "INTRADAY (Uploaded 1m/5m)",
        "EOD (Bhavcopy)",
    ],
    index=0,
    help="AUTO uses HYBRID (intraday+EOD) first, then INTRADAY, then safely falls back to EOD.",
)
DATA_SOURCE_MAP = {
    "AUTO (Recommended)": "AUTO",
    "HYBRID (Intraday + EOD)": "HYBRID",
    "INTRADAY (Uploaded 1m/5m)": "INTRADAY",
    "EOD (Bhavcopy)": "EOD",
}
selected_data_source = DATA_SOURCE_MAP[data_source_label]

if retrain_profile == "FULL_HISTORY":
    st.sidebar.warning("FULL_HISTORY can cause drift/underfit. Prefer LAST_180D_DEEP_SCAN or LAST_120D.")
if bool((RETRAIN_PROFILES.get(retrain_profile, {}) or {}).get("dual_source_pipeline", False)):
    st.sidebar.info("Dual-source profile: training runs INTRADAY first, then EOD. Live prediction blends both.")

continue_from_existing = st.sidebar.checkbox(
    "Continue From Existing Model (Incremental)",
    value=True,
    help=(
        "Warm-start XGBoost from existing saved models for same-model re-training. "
        "If incompatible, training safely falls back to fresh fit."
    ),
)


def _run_training(
    selected_profile: str,
    remove_old: bool,
    data_source: str,
    continue_existing: bool,
) -> None:
    chosen_rolling = RETRAIN_PROFILES[selected_profile]["rolling_days"]
    chosen_min_date = None if chosen_rolling is None else (
        datetime.now().date() - timedelta(days=int(chosen_rolling))
    ).strftime("%Y-%m-%d")
    if remove_old:
        for p in XGB_MODEL_PATHS.values():
            fp = Path(p)
            if fp.exists():
                fp.unlink(missing_ok=True)
    trainer = XGBTrainer(
        seq_len=seq_len,
        forward_window=forward_window,
        test_size=test_size,
    )
    trainer.train(
        min_date=chosen_min_date,
        max_date=None,
        retrain_profile=selected_profile,
        data_source=data_source,
        adaptive_spike_fallback_pct=float(adaptive_spike_fallback_pct),
        adaptive_spike_min_samples=int(adaptive_spike_min_samples),
        continue_from_existing=bool(continue_existing),
    )


def _run_ultra_hybrid_training() -> str:
    script_path = ROOT / "train_ultra_hybrid_fresh.py"
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    combined_output = "\n".join(
        [x for x in [proc.stdout.strip(), proc.stderr.strip()] if x]
    ).strip()
    st.session_state["ultra_hybrid_last_run_log"] = combined_output
    if proc.returncode != 0:
        tail = "\n".join(combined_output.splitlines()[-20:]).strip()
        raise RuntimeError(tail or f"Ultra-Hybrid retrain failed (exit={proc.returncode})")
    return combined_output

# Training button
if st.sidebar.button("🚀 Start Training", type="primary"):
    with st.spinner("Training models..."):
        try:
            _run_training(
                retrain_profile,
                delete_old_models,
                selected_data_source,
                continue_from_existing,
            )
            st.sidebar.success("✅ Training complete!")
            st.balloons()
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"❌ Training failed: {e}")
            st.exception(e)

if st.sidebar.button("🧹 Hard Reset + Train Best", type="secondary"):
    with st.spinner(f"Resetting model files and training with {DEFAULT_RETRAIN_PROFILE} profile..."):
        try:
            best_profile = DEFAULT_RETRAIN_PROFILE if DEFAULT_RETRAIN_PROFILE in RETRAIN_PROFILES else retrain_profile
            _run_training(best_profile, True, selected_data_source, False)
            st.sidebar.success(f"✅ Hard reset complete. Trained with {best_profile}.")
            st.balloons()
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"❌ Hard reset training failed: {e}")
            st.exception(e)

st.sidebar.write("---")
st.sidebar.subheader("⚡ Real Ultra-Hybrid")
st.sidebar.caption(
    "Ye dedicated segmented retrain hai: EOD_INDEX, EOD_STOCKS, "
    "INTRADAY_INDEX_15M, INTRADAY_STOCKS_15M."
)
if st.sidebar.button("⚡ Run Ultra-Hybrid Retrain", type="primary"):
    with st.spinner("Running real Ultra-Hybrid segmented retrain..."):
        try:
            _run_ultra_hybrid_training()
            st.sidebar.success("✅ Ultra-Hybrid retrain complete!")
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"❌ Ultra-Hybrid retrain failed: {e}")
            log_tail = str(st.session_state.get("ultra_hybrid_last_run_log", "")).strip()
            if log_tail:
                with st.sidebar.expander("Ultra-Hybrid retrain log", expanded=False):
                    st.code(log_tail[-6000:])


# ===========================================================================
# MAIN PANEL
# ===========================================================================

training_view = pick_latest_training_view()
ultra_rendered = False

if training_view and training_view.get("kind") == "ultra":
    ultra = training_view.get("payload") or {}
    segments = ultra.get("segments", {}) or {}
    ultra_rendered = True

    st.success(
        "✅ Latest artifact loaded from Ultra-Hybrid manifest "
        f"({ultra.get('updated_at', 'unknown')})"
    )
    st.caption(
        "Note: This page used to show only models/xgb_meta.json. "
        "Now it auto-picks the latest between global metadata and ultra-hybrid manifest."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Artifact Source", "Ultra-Hybrid")
    c2.metric("Segments", f"{len(segments)}")
    c3.metric("Fresh Retrain", str(ultra.get("fresh_retrain_at", "N/A")))

    st.write("---")
    st.subheader("📈 Segment Performance (Latest)")
    rows = []
    for seg_name, seg in segments.items():
        hm = seg.get("head_metrics", {}) or {}
        th = seg.get("segment_thresholds", {}) or {}
        rows.append(
            {
                "segment": seg_name,
                "direction_test_acc": float(seg.get("best_test_acc", 0.0)),
                "direction_bal_acc": float(seg.get("best_test_bal_acc", 0.0)),
                "direction_thr": float(th.get("direction", 0.0)),
                "spike_thr": float(th.get("spike", 0.0)),
                "gain_rmse": float(hm.get("gain_rmse", 0.0)),
                "stop_rmse": float(hm.get("stop_rmse", 0.0)),
                "spike_bal_acc": float(hm.get("spike_balanced_accuracy", 0.0)),
            }
        )
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)

    st.write("---")
    st.subheader("🧾 Segment Artifacts")
    st.json(
        {
            seg_name: {
                "model": seg.get("model"),
                "meta": seg.get("meta"),
                "heads": seg.get("heads"),
            }
            for seg_name, seg in segments.items()
        }
    )

metadata = training_view.get("payload") if training_view and training_view.get("kind") == "global" else None

if metadata:
    
    # Training info
    st.success(f"✅ Model trained on {metadata.get('training_timestamp', 'Unknown')}")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Model Version", metadata.get('model_version', 'Unknown'))
    col2.metric("Test Samples", f"{metadata.get('test_samples', 0):,}")
    col3.metric("Forward Window", f"{metadata.get('forward_window', 5)} candles")
    
    st.write("---")
    
    # Metrics
    st.subheader("📈 Model Performance")
    
    metrics = metadata.get('metrics', {})
    
    if not metrics:
        st.warning("⚠️ Metrics not found. Retrain recommended.")
    else:
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        
        with mcol1:
            st.metric("Gain RMSE", f"{metrics.get('gain_rmse', 0):.3f}")
            st.metric("Gain MAE", f"{metrics.get('gain_mae', 0):.3f}")
        
        with mcol2:
            st.metric("Stop RMSE", f"{metrics.get('stop_rmse', 0):.3f}")
            st.metric("Stop MAE", f"{metrics.get('stop_mae', 0):.3f}")
        
        with mcol3:
            st.metric("Direction Acc", f"{metrics.get('direction_accuracy', 0):.1%}")
        
        with mcol4:
            st.metric("Spike Acc", f"{metrics.get('spike_accuracy', 0):.1%}")
    
    st.write("---")
    
    # Distributions
    display_model_distribution(metadata)
    
    st.write("---")
    
    # Training diagnostics
    st.subheader("🩺 Training Diagnostics")
    diag = metadata.get("training_diagnostics", {})
    if diag:
        def _safe_int(value, default=9999):
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        direction_best_iter = diag.get("direction_effective_best_iteration", diag.get("direction_best_iteration", "N/A"))
        spike_best_iter = diag.get("spike_best_iteration", "N/A")
        direction_underfit_recovered = bool(diag.get("direction_underfit_recovered", False))
        direction_initial_best_iter = _safe_int(diag.get("direction_best_iteration_initial"))

        d1, d2, d3 = st.columns(3)
        d1.metric("No Leakage", "Yes" if diag.get("chronological_no_leakage", True) else "No")
        d2.metric("Direction Best Iter", str(direction_best_iter))
        d3.metric("Spike Best Iter", str(spike_best_iter))
        if direction_underfit_recovered:
            st.success("Direction underfit recovered via tuned retry.")
            if direction_initial_best_iter < 10:
                st.info("Direction first pass underfit tha; final model tuned retry ka recovered version hai.")
        if diag.get("spike_underfit_recovered", False):
            st.success("Spike underfit recovered via tuned retry.")
        if not direction_underfit_recovered and _safe_int(direction_best_iter) < 10:
            st.warning("Direction model very low best_iteration detected. Underfit guard may have retrained; review diagnostics below.")
        if _safe_int(spike_best_iter) < 10:
            st.warning("Spike model very low best_iteration detected. Underfit guard may have retrained; review diagnostics below.")
        st.json(diag)
    else:
        st.caption("No diagnostics found in metadata (older model). Retrain recommended.")

    st.write("---")
    
    # Adaptive spike threshold
    st.subheader("🎯 Adaptive Spike Threshold")
    
    adaptive_spike = metadata.get('adaptive_spike_threshold', 8.0)
    st.metric(
        "Volatility-Based Threshold",
        f"{adaptive_spike:.2f}%",
        help="Computed as k × ATR_normalized (median)"
    )
    
    st.write("---")
    
    # Feature importances
    st.subheader("🔍 Feature Importance (Top 20)")
    
    importances = metadata.get('feature_importances', {})
    
    if importances:
        tabs = st.tabs(list(importances.keys()))
        
        for tab, (model_name, features) in zip(tabs, importances.items()):
            with tab:
                if features:
                    import pandas as pd
                    df_imp = pd.DataFrame([
                        {"Feature": k, "Importance": v}
                        for k, v in sorted(features.items(), key=lambda x: x[1], reverse=True)
                    ])
                    st.dataframe(df_imp, use_container_width=True, height=400)
                else:
                    st.info("No importance data available")
    else:
        st.info("No feature importance data. Retrain recommended.")
    
    st.write("---")
    
    # Strategy modes
    st.subheader("⚙️ Strategy Mode Recommendations")
    
    recs = metadata.get('threshold_recommendations', {})
    
    if not recs:
        st.warning("⚠️ Threshold recommendations not found. Retrain recommended.")
    else:
        mode_cols = st.columns(3)
        
        for i, (mode, config) in enumerate(recs.items()):
            with mode_cols[i]:
                st.markdown(f"**{mode}**")
                st.metric("Direction ≥", f"{config.get('direction_prob', 0):.3f}")
                st.metric("Spike ≥", f"{config.get('spike_prob', 0):.3f}")
                st.metric("Score ≥", f"{config.get('spike_score', 0):.2f}")
                st.metric("Min Gain", f"{config.get('min_gain', 0):.1f}%")
                st.metric("RR Ratio", f"{config.get('rr_ratio', 0):.1f}x")
    
    st.write("---")
    
    # Smart strategy config
    st.subheader("🎛️ Smart Strategy Configuration")
    
    with st.expander("View Current Smart Strategy Config", expanded=False):
        st.json(SMART_STRATEGY_CONFIG)
    
    st.info("""
    **Smart Features Active:**
    
    ✅ Adaptive spike threshold (volatility-based)
    ✅ Early stopping + underfit recovery retry
    ✅ Spike class rebalancing
    ✅ Feature importance tracking
    ✅ Mode-specific recommendations
    ✅ Atomic file writes (corruption-proof)
    ✅ JSON-safe serialization
    ✅ Hard reset + best-profile retrain button
    """)

elif not ultra_rendered:
    # No model trained yet
    st.info("""
    📋 **No Model Trained**
    
    Click **Start Training** in the sidebar to:
    
    - Train XGBoost models
    - Generate adaptive thresholds
    - Extract feature importances
    - Get strategy recommendations
    
    Training includes:
    - Early stopping
    - Class rebalancing
    - Time-series validation
    - Comprehensive metrics
    - Production-safe metadata writing
    """)

# Architecture info
st.write("---")
st.subheader("ℹ️ System Information")

st.markdown("""
**v11.0 Smart Production Features:**

1. **Adaptive Spike Threshold**
   - Volatility-based (k × ATR_normalized)
   - Percentile-based fallback
   - Configurable in SMART_STRATEGY_CONFIG

2. **Early Stopping**
   - All models use early stopping
   - Default: 50 rounds
   - Prevents overfitting

3. **Spike Rebalancing**
   - Auto-computes scale_pos_weight
   - Applied when imbalance > 2:1
   - Logged in training output

4. **Feature Importance**
   - Top 20 features per model
   - Exported to metadata
   - Available in UI

5. **Risk Management**
   - Risk-based position sizing
   - Daily loss limits
   - Max trades per day
   - Confidence scaling

6. **Smart Exits**
   - Trailing stops
   - Time decay
   - Probability flip
   - Partial booking

7. **Production Safety** 🆕
   - Atomic file writes (no corruption)
   - JSON-safe serialization (handles numpy types)
   - Robust error handling
   - Graceful degradation
""")
