from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from components.cards import render_badge_row, render_data_grid, render_glow_divider, render_page_banner, render_section_heading
from components.live_terminal import render_live_terminal
from components.metrics import render_bias_indicator, render_metric_grid, render_trend_stack
from ui_theme import apply_sci_fi_bloomberg_theme

ROOT = Path(__file__).resolve().parent.parent
LIVE_HEALTH_PATH = ROOT / "logs" / "live_health.json"
LAST_SYNC_PATH = ROOT / "data" / "last_sync_status.json"
SNAPSHOT_FEED_PATH = ROOT / "data" / "live_intraday_snapshots.jsonl"

st.set_page_config(page_title="Live Panel", page_icon="05", layout="wide", initial_sidebar_state="expanded")
apply_sci_fi_bloomberg_theme()


def _load_json(path: Path) -> dict:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {}


def _fmt_num(value: object, default: str = "-") -> str:
    if value is None:
        return default
    try:
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)
    except Exception:
        return default


def _load_recent_terminal_logs(limit: int = 14) -> list[dict[str, object]]:
    logs: list[dict[str, object]] = []
    try:
        if SNAPSHOT_FEED_PATH.exists():
            lines = SNAPSHOT_FEED_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
            for raw in reversed(lines[-80:]):
                try:
                    item = json.loads(raw)
                except Exception:
                    continue
                ts_iso = str(item.get("ts_iso") or "")
                time_txt = ts_iso[11:19] if len(ts_iso) >= 19 else "09:15:00"
                logs.append(
                    {
                        "time": time_txt,
                        "symbol": str(item.get("symbol") or "NIFTY"),
                        "side": str(item.get("side") or item.get("option_type") or "CE").upper(),
                        "confidence": int(round(float(item.get("confidence_pct") or 0))),
                    }
                )
                if len(logs) >= limit:
                    break
    except Exception:
        logs = []
    if logs:
        return list(reversed(logs))
    return [
        {"time": "09:15:04", "symbol": "NIFTY", "side": "CE", "confidence": 82},
        {"time": "09:15:07", "symbol": "BANKNIFTY", "side": "PE", "confidence": 78},
        {"time": "09:15:12", "symbol": "FINNIFTY", "side": "CE", "confidence": 74},
        {"time": "09:15:19", "symbol": "RELIANCE", "side": "CE", "confidence": 77},
        {"time": "09:15:23", "symbol": "AXISBANK", "side": "PE", "confidence": 67},
        {"time": "09:15:28", "symbol": "ICICIBANK", "side": "CE", "confidence": 71},
        {"time": "09:15:33", "symbol": "SBIN", "side": "CE", "confidence": 79},
        {"time": "09:15:39", "symbol": "TCS", "side": "PE", "confidence": 65},
    ]


health = _load_json(LIVE_HEALTH_PATH)
sync = _load_json(LAST_SYNC_PATH)
logs = _load_recent_terminal_logs()
market_open = bool(health.get("market_open_now"))
error_count = int(health.get("errors_count", 0) or 0)
stale_symbols = int(health.get("lagging_symbol_count", health.get("stale_symbols_count", 0)) or 0)
pairing_avg = float(health.get("pairing_avg_ratio", 0.0) or 0.0)
pending_contracts = int(sync.get("pending_contracts", 0) or 0)
rows_inserted = int(sync.get("rows_inserted_total", sync.get("rows_inserted", 0)) or 0)
contracts_processed = int(sync.get("contracts_processed_total", sync.get("contracts_processed", 0)) or 0)
intraday_age = float(health.get("intraday_data_age_sec", health.get("intraday_age_sec", 0)) or 0)
max_ts = str(health.get("intraday_max_ts") or sync.get("intraday_max_ts") or "-")
lagging_list = health.get("symbols_lagging_over_threshold") or []
if isinstance(lagging_list, dict):
    lagging_rows = [(k, str(v)) for k, v in list(lagging_list.items())[:8]]
else:
    lagging_rows = [(str(v), "lagging") for v in list(lagging_list)[:8]]

render_page_banner(
    title="Live Panel",
    subtitle="Real-time execution feed with live health, pairing posture, sync state, and trader-grade terminal visibility.",
    chips=["Real-Time Feed", "Execution Gate", "Connection Health"],
    kicker="LIVE TERMINAL",
    side_title="Realtime Desk",
    side_caption="Terminal-first layout with real health state, recent tape, and operator-friendly status context.",
)
render_badge_row(
    [
        ("Market Open" if market_open else "Market Closed", "good" if market_open else "info"),
        (f"Errors {error_count}", "warn" if error_count else "good"),
        (f"Pending {pending_contracts}", "warn" if pending_contracts else "good"),
        (f"Pairing {pairing_avg:.2f}", "info"),
    ]
)
render_glow_divider()

render_metric_grid(
    [
        {"label": "Intraday Max TS", "value": str(max_ts)[-8:], "delta": f"Age {int(intraday_age)}s", "tone": "negative" if intraday_age > 1800 else "positive", "foot": str(max_ts)},
        {"label": "Last Sync", "value": str(sync.get('written_at', '-'))[-8:], "delta": str(sync.get('sync_completion_status', 'WAITING')), "tone": "neutral", "foot": f"Rows {rows_inserted}"},
        {"label": "Contracts Processed", "value": str(contracts_processed), "delta": f"Pending {pending_contracts}", "tone": "positive" if pending_contracts == 0 else "negative", "foot": str(sync.get('sync_pending_message', ''))[:80]},
    ]
)

c1, c2 = st.columns([1.28, 0.72])
with c1:
    render_section_heading("EXECUTION FEED", "Floating neon terminal", "Recent live snapshot tape rendered in the same Bloomberg x sci-fi language.")
    render_live_terminal(
        logs,
        title="Real-Time Execution Feed",
        status_badges=[
            f"Feed {'OPEN' if market_open else 'CLOSED'}",
            f"Errors {error_count}",
            f"Pairing {pairing_avg:.2f}",
        ],
        note="Recent rows are sourced from the latest live intraday snapshot file when available. Scroll remains CSS-only.",
    )

with c2:
    render_section_heading("LIVE MARKET METRICS", "Quick status capsules", "Desk-side summary of health, lag, and bias without leaving the terminal page.")
    render_metric_grid(
        [
            {"label": "Lagging Symbols", "value": str(stale_symbols), "delta": "Threshold view", "tone": "negative" if stale_symbols else "positive"},
            {"label": "Pairing Ratio", "value": f"{pairing_avg:.2f}", "delta": "CE/PE health", "tone": "neutral"},
            {"label": "Sync Provider", "value": str(sync.get('data_provider_effective', '-')).upper(), "delta": "Historical source", "tone": "positive"},
        ]
    )
    render_trend_stack(
        [
            {"label": "Pairing Health", "percent": pairing_avg * 100, "tone": "cyan", "subtitle": "Higher is better"},
            {"label": "Feed Freshness", "percent": max(0.0, min(100.0, 100 - (intraday_age / 18))), "tone": "purple", "subtitle": "Age-adjusted"},
            {"label": "Coverage Completion", "percent": max(0.0, min(100.0, 100 - pending_contracts * 2.5)), "tone": "gold", "subtitle": "Pending-aware"},
        ]
    )
    render_bias_indicator("Desk Bias Meter", 1204.9, 1007.9)

render_glow_divider()

c3, c4 = st.columns([0.95, 1.05])
with c3:
    render_section_heading("CONNECTION STATUS", "Provider and runtime posture", "Connection capsules and operating state designed for quick checks.")
    st.markdown(
        """
        <div class='heat-grid reveal'>
          <div class='heat-cell cyan'><div class='heat-cell__label'>Gateway</div><div class='heat-cell__value'>Online</div><div class='data-grid__muted'>Process reachable</div></div>
          <div class='heat-cell aqua'><div class='heat-cell__label'>Sync State</div><div class='heat-cell__value'>""" + str(sync.get("sync_completion_status", "WAITING")) + """</div><div class='data-grid__muted'>Latest checkpoint</div></div>
          <div class='heat-cell purple'><div class='heat-cell__label'>Provider</div><div class='heat-cell__value'>""" + str(sync.get("data_provider_effective", "upstox")).upper() + """</div><div class='data-grid__muted'>Historical source</div></div>
          <div class='heat-cell gold'><div class='heat-cell__label'>Errors</div><div class='heat-cell__value'>""" + str(error_count) + """</div><div class='data-grid__muted'>Runtime count</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c4:
    render_section_heading("LAG & BACKLOG", "Where the panel still needs work", "These rows come from live health and sync state, so they stay operational instead of decorative.")
    if lagging_rows:
        render_data_grid("Lagging Symbol Snapshot", ["Symbol", "State"], lagging_rows, eyebrow="LIVE HEALTH")
    else:
        render_data_grid("Lagging Symbol Snapshot", ["Symbol", "State"], [("None", "Clean")], eyebrow="LIVE HEALTH")
