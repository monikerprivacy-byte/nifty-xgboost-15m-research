from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from components.cards import render_badge_row, render_data_grid, render_glow_divider, render_page_banner, render_section_heading
from components.metrics import render_metric_grid
from ui_theme import apply_sci_fi_bloomberg_theme

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "data" / "live_gateway_config.json"
HEALTH_PATH = ROOT / "logs" / "live_health.json"
SYNC_PATH = ROOT / "data" / "last_sync_status.json"

st.set_page_config(page_title="System Status", page_icon="08", layout="wide", initial_sidebar_state="expanded")
apply_sci_fi_bloomberg_theme()


def _load_json(path: Path) -> dict:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {}


cfg = _load_json(CONFIG_PATH)
health = _load_json(HEALTH_PATH)
sync = _load_json(SYNC_PATH)

render_page_banner(
    title="System Status",
    subtitle="Config posture, live health, lag indicators, and sync state in a single operational diagnostics page.",
    chips=["Config", "Health", "Lag Indicators"],
    kicker="SYSTEM DIAGNOSTICS",
    side_title="Operational Safety",
    side_caption="Use this page to confirm the desk is running inside expected guardrails before market use.",
)
render_badge_row(
    [
        ("Gateway Config Loaded", "good" if cfg else "danger"),
        (f"Errors {health.get('errors_count', 0)}", "warn" if health.get('errors_count', 0) else "good"),
        (str(sync.get('sync_completion_status', 'WAITING')), "info"),
    ]
)
render_glow_divider()

render_metric_grid(
    [
        {"label": "Market Open", "value": "YES" if health.get('market_open_now') else "NO", "delta": health.get('prediction_loop_mode', 'MARKET'), "tone": "positive" if health.get('market_open_now') else "neutral"},
        {"label": "Stale Symbols", "value": str(health.get('stale_symbols_count', 0)), "delta": "Lag indicator", "tone": "negative" if int(health.get('stale_symbols_count', 0) or 0) else "positive"},
        {"label": "Pending Contracts", "value": str(sync.get('pending_contracts', 0)), "delta": str(sync.get('sync_completion_status', 'WAITING')), "tone": "neutral"},
    ]
)

c1, c2 = st.columns([1.0, 1.0])
with c1:
    render_section_heading("LIVE HEALTH", "Lag indicators", "Current runtime health summarized from the latest live health payload.")
    rows = [
        ("Intraday Max TS", str(health.get('intraday_max_ts', '-'))),
        ("Intraday Age Sec", str(health.get('intraday_age_sec', '-'))),
        ("Errors", str(health.get('errors_count', 0))),
        ("Prediction Loop", str(health.get('prediction_loop_mode', 'MARKET'))),
    ]
    render_data_grid("Health Snapshot", ["Metric", "Value"], rows, eyebrow="HEALTH")

with c2:
    render_section_heading("SYNC STATUS", "Current sync posture", "Operational sync status with lag and completion context.")
    rows = [
        ("Written At", str(sync.get('written_at', '-'))),
        ("Rows Inserted", str(sync.get('rows_inserted_total', sync.get('rows_inserted', 0)))),
        ("Contracts Processed", str(sync.get('contracts_processed_total', sync.get('contracts_processed', 0)))),
        ("Pending Contracts", str(sync.get('pending_contracts', 0))),
    ]
    render_data_grid("Sync Snapshot", ["Metric", "Value"], rows, eyebrow="SYNC")

render_glow_divider()
config_rows = [
    ("Auto Sync Enabled", str(cfg.get('auto_intraday_sync_enabled', False))),
    ("Sync Interval", str(cfg.get('auto_intraday_sync_interval_sec', '-'))),
    ("Market Open Only", str(cfg.get('auto_intraday_sync_market_open_only', True))),
    ("Max Contracts/Run", str(cfg.get('auto_intraday_sync_max_contracts_per_run', '-'))),
    ("Cycles", str(cfg.get('auto_intraday_sync_cycles', '-'))),
]
render_data_grid("Config Surface", ["Key", "Value"], config_rows, eyebrow="CONFIG")
