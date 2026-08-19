from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui_theme import apply_premium_theme, render_trading_cards, render_trading_runbook

ROOT = Path(__file__).resolve().parent
PAGES_DIR = ROOT / "pages"

st.set_page_config(
    page_title="Shakti Trading Workspace",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_premium_theme(
    title="Shakti Trading Workspace",
    subtitle="Use Streamlit pages for training, data workflows, strategy controls, and analytics. Live execution remains on the Live Gateway panel.",
    chips=[
        "Training Lab",
        "Data Center",
        "Smart Strategy",
    ],
    badge="WORKSPACE HOME",
    art_variant="market",
)

render_trading_runbook(
    title="Workspace Routing",
    steps=[
        "Use Data Center for ingestion and sync operations.",
        "Use Training Lab for model training and diagnostics.",
        "Use Smart Strategy for risk and threshold controls.",
        "Use Intraday Option Desk for Streamlit-based signal workflows.",
        "Use Live Gateway web panel for actual live terminal monitoring.",
    ],
    hint="Live Gateway UI is separate from Streamlit and has not been modified in this rollback.",
)

pages = []
for path in sorted(PAGES_DIR.glob("*.py")):
    if path.name.startswith("_"):
        continue
    if path.name == "__init__.py":
        continue
    pages.append(path)

render_trading_cards(
    title="Available Pages",
    intro="The original functional Streamlit pages are restored below.",
    cards=[
        (p.stem.replace("_", " "), f"Open {p.name}", "Page")
        for p in pages
    ],
)

cols = st.columns(3)
for idx, path in enumerate(pages):
    with cols[idx % 3]:
        st.page_link(str(path), label=path.stem.replace("_", " "))
