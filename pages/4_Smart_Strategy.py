# pages/4_Smart_Strategy.py
# Streamlit UI page for Smart Strategy Panel

import streamlit as st
from pathlib import Path
import sys

# Ensure root project path is accessible
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from smart_strategy_panel import render_smart_strategy_panel
from ui_theme import apply_premium_theme, render_trading_cards, render_trading_runbook

st.set_page_config(
    page_title="Smart Strategy",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_premium_theme(
    title="Smart Strategy Panel",
    subtitle=(
        "Configure adaptive thresholds, spike sensitivity, and execution preferences "
        "under one premium control panel."
    ),
    chips=[
        "Volatility Multiplier",
        "ATM Corr Profiles",
        "Risk Controls",
    ],
    badge="PREMIUM STRATEGY",
    art_variant="strategy",
)

render_trading_runbook(
    title="Strategy Tuning Flow",
    steps=[
        "Pick strategy mode first (Scalper, Intraday, Swing).",
        "Adjust volatility multiplier before touching exit rules.",
        "Set ATM correlation profile to Balanced unless advanced testing.",
        "Review risk limits and max daily trades.",
        "Save config, then validate behavior in Option Desk.",
    ],
    hint="Beginner-safe default: keep trailing stop ON and partial booking ON while learning model behavior.",
)

render_trading_cards(
    title="Strategy Controls Map",
    intro="Panel is ordered from model sensitivity -> exits -> risk so tuning remains predictable.",
    cards=[
        ("Strategy Mode", "Defines holding horizon and baseline risk style.", "Mode"),
        ("Threshold Controls", "Main engine for spike sensitivity and filtering.", "Core"),
        ("ATM Correlation Gate", "Rejects weak CE/PE alignment setups.", "Filter"),
        ("Exit Strategy", "Trailing and partial booking behavior.", "Exit"),
        ("Risk Controls", "Daily trade limits and capital discipline.", "Risk"),
        ("Config Summary", "Final sanity check before save.", "Review"),
    ],
)

try:
    panel_state = render_smart_strategy_panel()
    
    # Display success message in sidebar
    with st.sidebar:
        st.success("✅ Smart Strategy Panel Loaded")
        st.markdown("### Quick Info")
        st.info("""
        **Volatility Multiplier** controls spike sensitivity:
        - Training: Used to compute adaptive spike threshold
        - Prediction: Affects signal filtering
        
        Adjust based on market conditions and your risk tolerance.
        """)

except Exception as e:
    st.error(f"❌ Error loading Smart Strategy Panel: {e}")
    with st.expander("🔍 Error Details"):
        import traceback
        st.code(traceback.format_exc())
