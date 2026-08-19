"""
smart_strategy_panel.py - Smart Strategy Control Panel
======================================================
Interactive UI for configuring trading strategies with real-time updates
"""

import streamlit as st
from typing import Dict, Any
import sys
from pathlib import Path

# Ensure settings can be imported
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from settings import (
    SMART_STRATEGY_CONFIG,
    MODE_STRATEGY_PROFILES,
    SMART_ENTRY_CONFIG,
    SMART_EXIT_CONFIG,
    SMART_CAPITAL_CONFIG,
)


def initialize_session_state():
    """Initialize session state variables if not present."""
    
    # Initialize volatility_multiplier
    if 'volatility_multiplier' not in st.session_state:
        st.session_state.volatility_multiplier = SMART_STRATEGY_CONFIG.get('volatility_multiplier', 2.5)
    
    # Initialize other strategy parameters
    if 'strategy_mode' not in st.session_state:
        st.session_state.strategy_mode = SMART_STRATEGY_CONFIG.get('mode', 'INTRADAY')
    
    if 'threshold_mode' not in st.session_state:
        st.session_state.threshold_mode = SMART_STRATEGY_CONFIG.get('threshold_mode', 'ADAPTIVE')
    
    if 'adaptive_spike_method' not in st.session_state:
        st.session_state.adaptive_spike_method = SMART_STRATEGY_CONFIG.get('adaptive_spike_method', 'VOLATILITY')

    if 'use_optimized_settings' not in st.session_state:
        st.session_state.use_optimized_settings = SMART_STRATEGY_CONFIG.get('use_optimized_settings', True)

    if 'atm_corr_profile' not in st.session_state:
        st.session_state.atm_corr_profile = SMART_STRATEGY_CONFIG.get('atm_corr_profile', 'balanced')
    
    if 'trailing_stop_enabled' not in st.session_state:
        st.session_state.trailing_stop_enabled = SMART_STRATEGY_CONFIG.get('trailing_stop_enabled', True)
    
    if 'trailing_stop_buffer_pct' not in st.session_state:
        st.session_state.trailing_stop_buffer_pct = SMART_STRATEGY_CONFIG.get('trailing_stop_buffer_pct', 8.0)
    
    if 'max_daily_trades' not in st.session_state:
        st.session_state.max_daily_trades = SMART_STRATEGY_CONFIG.get('max_daily_trades', 10)
    
    if 'partial_booking_enabled' not in st.session_state:
        st.session_state.partial_booking_enabled = SMART_STRATEGY_CONFIG.get('partial_booking_enabled', True)


def update_config_from_session():
    """Update SMART_STRATEGY_CONFIG with values from session state."""
    SMART_STRATEGY_CONFIG['volatility_multiplier'] = st.session_state.volatility_multiplier
    SMART_STRATEGY_CONFIG['mode'] = st.session_state.strategy_mode
    SMART_STRATEGY_CONFIG['threshold_mode'] = st.session_state.threshold_mode
    SMART_STRATEGY_CONFIG['adaptive_spike_method'] = st.session_state.adaptive_spike_method
    SMART_STRATEGY_CONFIG['use_optimized_settings'] = st.session_state.use_optimized_settings
    SMART_STRATEGY_CONFIG['atm_corr_profile'] = st.session_state.atm_corr_profile
    SMART_STRATEGY_CONFIG['trailing_stop_enabled'] = st.session_state.trailing_stop_enabled
    SMART_STRATEGY_CONFIG['trailing_stop_buffer_pct'] = st.session_state.trailing_stop_buffer_pct
    SMART_STRATEGY_CONFIG['max_daily_trades'] = st.session_state.max_daily_trades
    SMART_STRATEGY_CONFIG['partial_booking_enabled'] = st.session_state.partial_booking_enabled


def render_strategy_mode_section():
    """Render strategy mode selection."""
    st.subheader("📊 Strategy Mode")
    
    col1, col2 = st.columns([2, 3])
    
    with col1:
        mode = st.selectbox(
            "Trading Strategy",
            options=["SCALPER", "INTRADAY", "SWING"],
            index=["SCALPER", "INTRADAY", "SWING"].index(st.session_state.strategy_mode),
            key="strategy_mode_select",
            help="Select your trading timeframe and risk profile"
        )
        st.session_state.strategy_mode = mode
    
    with col2:
        # Display mode profile
        profile = MODE_STRATEGY_PROFILES.get(mode, {})
        st.info(f"""
        **{mode} Profile:**
        - Min Hold: {profile.get('min_hold_minutes', 'N/A')} min
        - Max Hold: {profile.get('max_hold_minutes', 'N/A')} min
        - Min Gain: {profile.get('min_gain_threshold', 'N/A')}%
        - R:R Ratio: {profile.get('rr_ratio', 'N/A')}
        """)


def render_threshold_controls():
    """Render threshold configuration controls."""
    st.subheader("🎯 Threshold Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        threshold_mode = st.selectbox(
            "Threshold Mode",
            options=["ADAPTIVE", "PERCENTILE", "FIXED"],
            index=["ADAPTIVE", "PERCENTILE", "FIXED"].index(st.session_state.threshold_mode),
            key="threshold_mode_select",
            help="ADAPTIVE: Dynamic based on market conditions\nPERCENTILE: Based on historical distribution\nFIXED: Static values"
        )
        st.session_state.threshold_mode = threshold_mode
    
    with col2:
        adaptive_method = st.selectbox(
            "Adaptive Spike Method",
            options=["VOLATILITY", "PERCENTILE"],
            index=["VOLATILITY", "PERCENTILE"].index(st.session_state.adaptive_spike_method),
            key="adaptive_spike_method_select",
            help="Method for computing adaptive spike threshold"
        )
        st.session_state.adaptive_spike_method = adaptive_method
    
    # VOLATILITY MULTIPLIER CONTROL (NEW FEATURE)
    st.markdown("---")
    st.markdown("### 🔥 Spike Sensitivity Control")
    
    volatility_multiplier = st.slider(
        "Volatility Multiplier (Spike Sensitivity)",
        min_value=1.0,
        max_value=3.5,
        value=st.session_state.volatility_multiplier,
        step=0.1,
        key="volatility_multiplier_slider",
        help="""
        Controls how sensitive the model is to price spikes.
        
        - Lower values (1.0-2.0): More conservative, fewer signals
        - Medium values (2.0-2.5): Balanced approach (default: 2.5)
        - Higher values (2.5-3.5): More aggressive, more signals
        
        This multiplier is applied to ATR (Average True Range) to compute
        the adaptive spike threshold during training.
        """
    )
    st.session_state.volatility_multiplier = volatility_multiplier
    
    # Visual indicator
    col1, col2, col3 = st.columns(3)
    with col1:
        if volatility_multiplier < 2.0:
            st.success("🛡️ Conservative")
    with col2:
        if 2.0 <= volatility_multiplier <= 2.7:
            st.info("⚖️ Balanced")
    with col3:
        if volatility_multiplier > 2.7:
            st.warning("⚡ Aggressive")
    
    st.caption(f"Current value: **{volatility_multiplier:.1f}x** ATR")

    st.markdown("### 🔗 ATM Correlation Gate")
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.use_optimized_settings = st.checkbox(
            "Use Optimized Settings",
            value=st.session_state.use_optimized_settings,
            help="Use optimizer-calibrated filters and risk controls in prediction.",
        )
    with c2:
        st.session_state.atm_corr_profile = st.selectbox(
            "ATM Corr Profile",
            options=["off", "balanced", "strict"],
            index=["off", "balanced", "strict"].index(str(st.session_state.atm_corr_profile).lower())
            if str(st.session_state.atm_corr_profile).lower() in {"off", "balanced", "strict"} else 1,
            help="CE/PE ATM correlation gate profile used by Trading Desk.",
        )


def render_exit_controls():
    """Render exit strategy controls."""
    st.subheader("🚪 Exit Strategy")
    
    col1, col2 = st.columns(2)
    
    with col1:
        trailing_enabled = st.checkbox(
            "Enable Trailing Stop",
            value=st.session_state.trailing_stop_enabled,
            key="trailing_stop_checkbox",
            help="Automatically adjust stop loss as position moves in profit"
        )
        st.session_state.trailing_stop_enabled = trailing_enabled
        
        if trailing_enabled:
            trailing_buffer = st.slider(
                "Trailing Stop Buffer (%)",
                min_value=3.0,
                max_value=15.0,
                value=st.session_state.trailing_stop_buffer_pct,
                step=0.5,
                key="trailing_stop_buffer_slider",
                help="Distance from peak to trigger trailing stop"
            )
            st.session_state.trailing_stop_buffer_pct = trailing_buffer
    
    with col2:
        partial_enabled = st.checkbox(
            "Enable Partial Profit Booking",
            value=st.session_state.partial_booking_enabled,
            key="partial_booking_checkbox",
            help="Take partial profits at key levels"
        )
        st.session_state.partial_booking_enabled = partial_enabled
        
        if partial_enabled:
            first_book = SMART_STRATEGY_CONFIG.get('first_book_at_pct', 50.0)
            second_book = SMART_STRATEGY_CONFIG.get('second_book_at_pct', 100.0)
            st.info(f"""
            **Booking Levels:**
            - First: {first_book}% at 1R
            - Second: {second_book}% at 2R
            """)


def render_risk_controls():
    """Render risk management controls."""
    st.subheader("🛡️ Risk Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_trades = st.number_input(
            "Max Daily Trades",
            min_value=1,
            max_value=50,
            value=st.session_state.max_daily_trades,
            step=1,
            key="max_trades_input",
            help="Maximum number of trades allowed per day"
        )
        st.session_state.max_daily_trades = max_trades
    
    with col2:
        max_daily_risk = SMART_STRATEGY_CONFIG.get('max_daily_risk_pct', 10.0)
        daily_loss_limit = SMART_STRATEGY_CONFIG.get('daily_loss_limit_pct', 8.0)
        st.metric("Max Daily Risk", f"{max_daily_risk}%")
        st.metric("Daily Loss Limit", f"{daily_loss_limit}%")


def render_current_config_summary():
    """Render a summary of current configuration."""
    st.subheader("📋 Current Configuration Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Strategy Mode", st.session_state.strategy_mode)
        st.metric("Threshold Mode", st.session_state.threshold_mode)
    
    with col2:
        st.metric("Volatility Multiplier", f"{st.session_state.volatility_multiplier:.1f}x")
        st.metric("Trailing Stop", "✓" if st.session_state.trailing_stop_enabled else "✗")

    with col3:
        st.metric("Max Daily Trades", st.session_state.max_daily_trades)
        st.metric("ATM Corr", str(st.session_state.atm_corr_profile).upper())


def render_smart_strategy_panel():
    """
    Main render function for the Smart Strategy Panel.
    Returns the panel state for external use.
    """
    
    # Initialize session state
    initialize_session_state()

    st.caption(
        "Control hierarchy: Mode -> Threshold -> Exit -> Risk. "
        "Keep this sequence for predictable behavior."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mode", st.session_state.strategy_mode)
    k2.metric("Vol Mult", f"{st.session_state.volatility_multiplier:.1f}x")
    k3.metric("ATM Corr", str(st.session_state.atm_corr_profile).upper())
    k4.metric("Max Trades", int(st.session_state.max_daily_trades))

    tab_mode, tab_threshold, tab_exit, tab_risk, tab_summary = st.tabs(
        [
            "1. Strategy Mode",
            "2. Threshold",
            "3. Exit Rules",
            "4. Risk",
            "5. Summary",
        ]
    )

    with tab_mode:
        render_strategy_mode_section()
        st.info("Choose mode first. It controls hold-time and risk profile used downstream.")

    with tab_threshold:
        render_threshold_controls()
        st.info("Adjust sensitivity once and verify no extreme aggressive profile unless intentional.")

    with tab_exit:
        render_exit_controls()
        st.info("Exit rules should protect capital before maximizing gain.")

    with tab_risk:
        render_risk_controls()
        st.info("Cap max daily trades to avoid overtrading during noisy sessions.")

    with tab_summary:
        render_current_config_summary()
        st.caption("Use this snapshot as final validation before saving.")

    # Update config from session state
    update_config_from_session()

    save_col, note_col = st.columns([1.2, 1.8])
    with save_col:
        if st.button("💾 Save Configuration", type="primary", use_container_width=True):
            st.success("✅ Configuration saved successfully!")
    with note_col:
        st.caption(
            "Config applies immediately for new predictions. "
            "Threshold-side effects are strongest after next training cycle."
        )
    
    # Return current state
    return {
        'strategy_mode': st.session_state.strategy_mode,
        'threshold_mode': st.session_state.threshold_mode,
        'volatility_multiplier': st.session_state.volatility_multiplier,
        'trailing_stop_enabled': st.session_state.trailing_stop_enabled,
        'partial_booking_enabled': st.session_state.partial_booking_enabled,
    }


if __name__ == "__main__":
    # For standalone testing
    st.set_page_config(page_title="Smart Strategy Panel", layout="wide")
    st.title("🚀 Smart Strategy Control Panel")
    
    try:
        panel_state = render_smart_strategy_panel()
        st.sidebar.success("Panel loaded successfully!")
        st.sidebar.json(panel_state)
    except Exception as e:
        st.error(f"Error: {e}")
        import traceback
        st.code(traceback.format_exc())
