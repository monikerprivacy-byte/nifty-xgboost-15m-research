"""
analytics.py - v3.0
Advanced CE/PE market-flow dashboard with separated Index and Sector views.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List

import polars as pl
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from db_manager import DatabaseManager
from settings import INDEX_SYMBOLS
from symbol_universe import resolve_symbol_universe
from ui_theme import apply_premium_theme, render_trading_cards, render_trading_runbook


apply_premium_theme(
    title="Analytics Dashboard",
    subtitle=(
        "Market-wide flow with dedicated index and sector option lenses, "
        "plus symbol-level contract deep dive."
    ),
    chips=[
        "Index Flow",
        "Sector Flow",
        "Contract Snapshot",
    ],
    badge="PREMIUM ANALYTICS",
    art_variant="market",
)

render_trading_runbook(
    title="Analytics Decision Flow",
    steps=[
        "Start with market-wide flow to identify CE/PE bias direction.",
        "Check index-vs-sector spread before focusing on one symbol.",
        "Open contract snapshot and verify strike-level behavior.",
        "Confirm signal quality trend across lookback window.",
        "Use this output as final confirmation before execution desk.",
    ],
    hint="Noob rule: never trade from one chart only. Bias + spread + contract confirmation should align together.",
)

render_trading_cards(
    title="Analytics Layout Guide",
    intro="Cards and charts are grouped by macro -> sector -> contract for quick top-down reading.",
    cards=[
        ("Market-Wide Flow", "Shows combined CE/PE momentum and directional pressure.", "Macro"),
        ("Index Lens", "Tracks NIFTY-family behavior for primary benchmark context.", "Index"),
        ("Sector Lens", "Separates stock-option clusters to avoid single-symbol bias.", "Sector"),
        ("Contract Deep Dive", "Strike and expiry level diagnostics for selected symbols.", "Contract"),
        ("Trend Comparison", "Cross-check CE/PE deltas over the same horizon.", "Compare"),
        ("Execution Filter", "Use final validated symbols in Option Desk signal board.", "Hand-off"),
    ],
)

db = DatabaseManager()
AVAILABLE_SYMBOLS = resolve_symbol_universe(use_db=True, min_rows=1, limit=300)
INDEX_SET = {str(s).strip().upper() for s in INDEX_SYMBOLS}

# High-level sector map for options flow view.
SECTOR_BY_SYMBOL: Dict[str, str] = {
    "HDFCBANK": "BANKING_FINANCE",
    "ICICIBANK": "BANKING_FINANCE",
    "SBIN": "BANKING_FINANCE",
    "AXISBANK": "BANKING_FINANCE",
    "KOTAKBANK": "BANKING_FINANCE",
    "BAJFINANCE": "BANKING_FINANCE",
    "BAJAJFINSV": "BANKING_FINANCE",
    "SBILIFE": "BANKING_FINANCE",
    "HDFCLIFE": "BANKING_FINANCE",
    "JIOFIN": "BANKING_FINANCE",
    "SHRIRAMFIN": "BANKING_FINANCE",
    "TCS": "IT",
    "INFY": "IT",
    "HCLTECH": "IT",
    "TECHM": "IT",
    "WIPRO": "IT",
    "RELIANCE": "ENERGY_UTILITIES",
    "ONGC": "ENERGY_UTILITIES",
    "POWERGRID": "ENERGY_UTILITIES",
    "NTPC": "ENERGY_UTILITIES",
    "COALINDIA": "ENERGY_UTILITIES",
    "M&M": "AUTO",
    "MARUTI": "AUTO",
    "TATAMOTORS": "AUTO",
    "BAJAJ-AUTO": "AUTO",
    "EICHERMOT": "AUTO",
    "TATASTEEL": "METALS",
    "HINDALCO": "METALS",
    "JSWSTEEL": "METALS",
    "SUNPHARMA": "PHARMA_HEALTHCARE",
    "DRREDDY": "PHARMA_HEALTHCARE",
    "CIPLA": "PHARMA_HEALTHCARE",
    "APOLLOHOSP": "PHARMA_HEALTHCARE",
    "MAXHEALTH": "PHARMA_HEALTHCARE",
    "ITC": "CONSUMER_FMCG",
    "HINDUNILVR": "CONSUMER_FMCG",
    "NESTLEIND": "CONSUMER_FMCG",
    "TATACONSUM": "CONSUMER_FMCG",
    "ASIANPAINT": "CONSUMER_FMCG",
    "TITAN": "CONSUMER_FMCG",
    "TRENT": "CONSUMER_FMCG",
    "LT": "INDUSTRIALS_INFRA",
    "ULTRACEMCO": "INDUSTRIALS_INFRA",
    "GRASIM": "INDUSTRIALS_INFRA",
    "BEL": "INDUSTRIALS_INFRA",
    "ADANIPORTS": "INDUSTRIALS_INFRA",
    "ADANIENT": "INDUSTRIALS_INFRA",
    "BHARTIARTL": "TELECOM",
    "INDIGO": "AVIATION",
    "ETERNAL": "MISC",
}


def _sanitize_symbols(symbols: List[str]) -> List[str]:
    pool = set(AVAILABLE_SYMBOLS)
    safe = [str(s).strip().upper() for s in symbols if str(s).strip().upper() in pool]
    if not safe:
        safe = [AVAILABLE_SYMBOLS[0] if AVAILABLE_SYMBOLS else "NIFTY"]
    return safe


def _default_symbols() -> List[str]:
    idx = [s for s in INDEX_SYMBOLS if s in AVAILABLE_SYMBOLS]
    stocks = [s for s in AVAILABLE_SYMBOLS if s not in set(idx)]
    return (idx + stocks[: max(0, 10 - len(idx))])[:10]


def _sector_for_symbol(symbol: str) -> str:
    sym = str(symbol or "").strip().upper()
    if sym in INDEX_SET:
        return "INDEX"
    return SECTOR_BY_SYMBOL.get(sym, "OTHER_STOCKS")


def _default_strike(symbol: str) -> float:
    conn = db.connect()
    try:
        row = conn.execute(
            """
            SELECT strike
            FROM options_data
            WHERE symbol = ?
              AND option_type IN ('CE', 'PE')
            ORDER BY date DESC, ABS(strike - underlying_price) ASC
            LIMIT 1
            """,
            [symbol],
        ).fetchone()
        if row and row[0] is not None:
            return float(row[0])
    except Exception:
        pass
    finally:
        conn.close()
    return 1000.0


def _symbol_color(symbol: str) -> str:
    palette = [
        "#00D9FF",
        "#FFD166",
        "#7AE582",
        "#FF8FAB",
        "#BDE0FE",
        "#A0E7E5",
        "#F9C74F",
        "#90BE6D",
        "#F94144",
        "#577590",
    ]
    h = hashlib.md5(symbol.encode("utf-8")).hexdigest()
    idx = int(h, 16) % len(palette)
    return palette[idx]


def _sector_color(sector: str) -> str:
    palette = [
        "#00D9FF",
        "#F9C74F",
        "#90BE6D",
        "#F94144",
        "#577590",
        "#FF8FAB",
        "#A0E7E5",
        "#B5179E",
        "#43AA8B",
    ]
    h = hashlib.sha1(sector.encode("utf-8")).hexdigest()
    idx = int(h, 16) % len(palette)
    return palette[idx]


def load_combined_flow(symbols: List[str], lookback_days: int) -> pl.DataFrame:
    safe_symbols = _sanitize_symbols(symbols)
    placeholders = ",".join(["?"] * len(safe_symbols))
    query = f"""
        SELECT date, symbol, option_type, close, oi, vol
        FROM options_data
        WHERE symbol IN ({placeholders})
          AND option_type IN ('CE', 'PE')
          AND date >= CURRENT_DATE - INTERVAL '{int(lookback_days)} days'
        ORDER BY date ASC
    """
    conn = db.connect()
    try:
        return conn.execute(query, safe_symbols).pl()
    finally:
        conn.close()


def load_contract(symbol: str, strike: float, option_type: str, limit: int) -> pl.DataFrame:
    conn = db.connect()
    try:
        out = conn.execute(
            """
            SELECT *
            FROM options_data
            WHERE symbol = ?
              AND strike = ?
              AND option_type = ?
            ORDER BY date DESC
            LIMIT ?
            """,
            [symbol, strike, option_type, int(limit)],
        ).pl()
    finally:
        conn.close()
    return out.sort("date") if out.height > 0 else out


def build_symbol_flow(by_contract: pl.DataFrame) -> pl.DataFrame:
    ce = (
        by_contract.filter(pl.col("option_type") == "CE")
        .select(["date", "symbol", "close_avg", "oi_sum", "vol_sum"])
        .rename(
            {
                "close_avg": "ce_close",
                "oi_sum": "ce_oi",
                "vol_sum": "ce_vol",
            }
        )
    )
    pe = (
        by_contract.filter(pl.col("option_type") == "PE")
        .select(["date", "symbol", "close_avg", "oi_sum", "vol_sum"])
        .rename(
            {
                "close_avg": "pe_close",
                "oi_sum": "pe_oi",
                "vol_sum": "pe_vol",
            }
        )
    )
    flow = ce.join(pe, on=["date", "symbol"], how="inner")
    if flow.height == 0:
        return flow
    return flow.with_columns(
        (
            ((pl.col("ce_close") - pl.col("pe_close")) / (pl.col("pe_close").abs() + 1e-9)) * 100.0
        ).alias("ce_pe_premium_spread_pct"),
        (pl.col("ce_oi") - pl.col("pe_oi")).alias("net_oi_flow"),
        (pl.col("ce_vol") - pl.col("pe_vol")).alias("net_vol_flow"),
        pl.col("symbol").map_elements(_sector_for_symbol, return_dtype=pl.Utf8).alias("sector"),
        pl.col("symbol").is_in(list(INDEX_SET)).alias("is_index"),
    ).sort(["symbol", "date"])


mode = st.sidebar.radio("Dashboard Mode", ["Combined Market Flow", "Single Contract Deep Dive"])

if mode == "Combined Market Flow":
    st.sidebar.header("🎛️ Flow Filters")
    default_symbols = _default_symbols()
    symbols = st.sidebar.multiselect("Symbols", AVAILABLE_SYMBOLS, default=default_symbols)
    lookback_days = st.sidebar.slider("Lookback Days", 15, 365, 120)
    smooth_window = st.sidebar.slider("Smoothing Window", 2, 20, 5)

    if st.sidebar.button("Load Combined Flow", type="primary"):
        raw = load_combined_flow(symbols, lookback_days)
        if raw.height == 0:
            st.error("❌ No combined data found for selected filters.")
            st.stop()

        by_contract = (
            raw.group_by(["date", "symbol", "option_type"])
            .agg(
                pl.mean("close").alias("close_avg"),
                pl.sum("oi").alias("oi_sum"),
                pl.sum("vol").alias("vol_sum"),
            )
            .sort(["symbol", "option_type", "date"])
        )

        by_contract = by_contract.with_columns(
            pl.coalesce(
                [
                    pl.col("close_avg")
                    .rolling_mean(window_size=smooth_window, min_periods=1)
                    .over(["symbol", "option_type"]),
                    pl.col("close_avg"),
                ]
            ).alias("close_smooth")
        )

        flow_symbol = build_symbol_flow(by_contract)
        if flow_symbol.height == 0:
            st.error("❌ CE/PE paired points could not be built for selected symbols.")
            st.stop()

        market_flow = (
            flow_symbol.group_by("date")
            .agg(
                pl.mean("ce_pe_premium_spread_pct").alias("market_spread_pct"),
                pl.sum("net_oi_flow").alias("market_net_oi"),
                pl.sum("net_vol_flow").alias("market_net_vol"),
            )
            .sort("date")
        )

        latest_market = market_flow.tail(1).to_dicts()[0]
        bias = "CE Strength" if float(latest_market["market_spread_pct"]) >= 0 else "PE Strength"
        c1, c2, c3 = st.columns(3)
        c1.metric("Market CE-PE Spread", f"{float(latest_market['market_spread_pct']):+.2f}%")
        c2.metric("Market Net OI Flow", f"{float(latest_market['market_net_oi']):,.0f}")
        c3.metric("Market Bias", bias)

        st.success(
            f"Loaded {raw.height:,} rows | Combined points: {by_contract.height:,} | "
            f"Paired flow points: {flow_symbol.height:,}"
        )

        st.subheader("🧭 Market-Wide CE/PE Flow")
        fig_market = go.Figure()
        fig_market.add_trace(
            go.Scatter(
                x=market_flow["date"].to_pandas(),
                y=market_flow["market_spread_pct"].to_pandas(),
                mode="lines",
                name="Market Spread %",
                line=dict(color="#00D9FF", width=3, shape="spline", smoothing=0.5),
                fill="tozeroy",
                fillcolor="rgba(0,217,255,0.12)",
            )
        )
        fig_market.add_hline(y=0, line_dash="dash", line_color="#999999")
        fig_market.update_layout(
            height=340,
            template="plotly_dark",
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="Date",
            yaxis_title="CE-PE Spread (%)",
        )
        st.plotly_chart(fig_market, use_container_width=True)

        idx_tab, sector_tab, snap_tab = st.tabs(
            ["📈 Index Options View", "🏭 Sector Options View", "📋 Symbol Snapshot"]
        )

        with idx_tab:
            index_flow = flow_symbol.filter(pl.col("is_index"))
            if index_flow.height == 0:
                st.info("No index symbols in current selection.")
            else:
                st.subheader("Index CE/PE Spread by Symbol")
                fig_idx = go.Figure()
                index_symbols = sorted(index_flow["symbol"].unique().to_list())
                for sym in index_symbols:
                    sdf = index_flow.filter(pl.col("symbol") == sym)
                    fig_idx.add_trace(
                        go.Scatter(
                            x=sdf["date"].to_pandas(),
                            y=sdf["ce_pe_premium_spread_pct"].to_pandas(),
                            mode="lines",
                            name=sym,
                            line=dict(color=_symbol_color(sym), width=2.8, shape="spline", smoothing=0.4),
                        )
                    )
                fig_idx.add_hline(y=0, line_dash="dash", line_color="#999999")
                fig_idx.update_layout(
                    height=420,
                    template="plotly_dark",
                    margin=dict(l=20, r=20, t=20, b=20),
                    xaxis_title="Date",
                    yaxis_title="Index CE-PE Spread (%)",
                )
                st.plotly_chart(fig_idx, use_container_width=True)

                idx_snap = (
                    index_flow.sort(["symbol", "date"])
                    .group_by("symbol")
                    .agg(
                        pl.last("ce_pe_premium_spread_pct").alias("latest_spread_pct"),
                        pl.last("net_oi_flow").alias("latest_net_oi"),
                        pl.last("net_vol_flow").alias("latest_net_vol"),
                    )
                    .sort("latest_spread_pct", descending=True)
                )
                st.dataframe(idx_snap.to_pandas(), use_container_width=True)

        with sector_tab:
            stock_flow = flow_symbol.filter(~pl.col("is_index"))
            if stock_flow.height == 0:
                st.info("No stock symbols in current selection for sector view.")
            else:
                sector_daily = (
                    stock_flow.group_by(["date", "sector"])
                    .agg(
                        pl.mean("ce_pe_premium_spread_pct").alias("sector_spread_pct"),
                        pl.sum("net_oi_flow").alias("sector_net_oi"),
                        pl.sum("net_vol_flow").alias("sector_net_vol"),
                        pl.n_unique("symbol").alias("symbols_count"),
                    )
                    .sort(["sector", "date"])
                )

                st.subheader("Sector-Wise CE/PE Spread Trend")
                fig_sector = go.Figure()
                sectors = sorted(sector_daily["sector"].unique().to_list())
                for sec in sectors:
                    sdf = sector_daily.filter(pl.col("sector") == sec)
                    fig_sector.add_trace(
                        go.Scatter(
                            x=sdf["date"].to_pandas(),
                            y=sdf["sector_spread_pct"].to_pandas(),
                            mode="lines",
                            name=sec,
                            line=dict(color=_sector_color(sec), width=2.4, shape="spline", smoothing=0.4),
                        )
                    )
                fig_sector.add_hline(y=0, line_dash="dash", line_color="#999999")
                fig_sector.update_layout(
                    height=420,
                    template="plotly_dark",
                    margin=dict(l=20, r=20, t=20, b=20),
                    xaxis_title="Date",
                    yaxis_title="Sector CE-PE Spread (%)",
                )
                st.plotly_chart(fig_sector, use_container_width=True)

                latest_sector = (
                    sector_daily.sort(["sector", "date"])
                    .group_by("sector")
                    .agg(
                        pl.last("sector_spread_pct").alias("latest_spread_pct"),
                        pl.last("sector_net_oi").alias("latest_net_oi"),
                        pl.last("sector_net_vol").alias("latest_net_vol"),
                        pl.last("symbols_count").alias("tracked_symbols"),
                    )
                    .sort("latest_spread_pct", descending=True)
                )

                fig_sector_bar = go.Figure()
                fig_sector_bar.add_trace(
                    go.Bar(
                        x=latest_sector["sector"].to_pandas(),
                        y=latest_sector["latest_spread_pct"].to_pandas(),
                        marker_color=[_sector_color(s) for s in latest_sector["sector"].to_list()],
                        name="Latest Spread %",
                    )
                )
                fig_sector_bar.add_hline(y=0, line_dash="dash", line_color="#999999")
                fig_sector_bar.update_layout(
                    height=320,
                    template="plotly_dark",
                    margin=dict(l=20, r=20, t=20, b=20),
                    xaxis_title="Sector",
                    yaxis_title="Latest CE-PE Spread (%)",
                )
                st.plotly_chart(fig_sector_bar, use_container_width=True)
                st.dataframe(latest_sector.to_pandas(), use_container_width=True)

        with snap_tab:
            latest_symbol = (
                flow_symbol.sort(["symbol", "date"])
                .group_by(["symbol", "sector", "is_index"])
                .agg(
                    pl.last("ce_pe_premium_spread_pct").alias("latest_spread_pct"),
                    pl.last("net_oi_flow").alias("latest_net_oi"),
                    pl.last("net_vol_flow").alias("latest_net_vol"),
                    pl.last("ce_close").alias("ce_premium"),
                    pl.last("pe_close").alias("pe_premium"),
                )
                .with_columns(
                    pl.when(pl.col("latest_spread_pct") >= 0)
                    .then(pl.lit("CE_BIAS"))
                    .otherwise(pl.lit("PE_BIAS"))
                    .alias("bias")
                )
                .sort("latest_spread_pct", descending=True)
            )
            st.dataframe(latest_symbol.to_pandas(), use_container_width=True)

            st.subheader("CE/PE Combined Trend (Selected Symbols)")
            fig_all = go.Figure()
            for sym in _sanitize_symbols(symbols):
                for typ in ["CE", "PE"]:
                    sdf = by_contract.filter((pl.col("symbol") == sym) & (pl.col("option_type") == typ))
                    if sdf.height == 0:
                        continue
                    fig_all.add_trace(
                        go.Scatter(
                            x=sdf["date"].to_pandas(),
                            y=sdf["close_smooth"].to_pandas(),
                            mode="lines",
                            name=f"{sym} {typ}",
                            line={
                                "color": _symbol_color(sym),
                                "width": 2.5 if typ == "CE" else 2.0,
                                "dash": "solid" if typ == "CE" else "dot",
                                "shape": "spline",
                                "smoothing": 0.6,
                            },
                            opacity=0.95 if typ == "CE" else 0.75,
                        )
                    )

            fig_all.update_layout(
                height=480,
                template="plotly_dark",
                legend_title_text="Symbol / Option Type",
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Date",
                yaxis_title="Smoothed Premium",
            )
            st.plotly_chart(fig_all, use_container_width=True)

else:
    st.sidebar.header("🎛️ Contract Filters")
    symbol = st.sidebar.selectbox("Symbol", AVAILABLE_SYMBOLS)
    strike_default = _default_strike(symbol)
    strike = st.sidebar.number_input(
        "Strike",
        min_value=1.0,
        max_value=1_000_000.0,
        step=1.0,
        value=float(strike_default),
    )
    option_type = st.sidebar.selectbox("Type", ["CE", "PE"])
    limit = st.sidebar.slider("Candles to load", 50, 500, 220)

    if st.sidebar.button("Load Contract", type="primary"):
        df = load_contract(symbol, strike, option_type, limit)
        if df.height == 0:
            st.error("❌ No data for selected contract.")
            st.stop()

        sector = _sector_for_symbol(symbol)
        st.success(f"Loaded {df.height} rows for {symbol} {strike} {option_type} | Sector: {sector}")
        st.dataframe(df.tail(25).to_pandas(), use_container_width=True)

        st.subheader("📈 Price")
        f1 = go.Figure()
        f1.add_trace(go.Scatter(x=df["date"].to_pandas(), y=df["close"].to_pandas(), mode="lines", name="Close"))
        f1.update_layout(height=320, template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(f1, use_container_width=True)

        st.subheader("📘 OI and 📗 Volume")
        c1, c2 = st.columns(2)
        with c1:
            f2 = go.Figure()
            f2.add_trace(go.Bar(x=df["date"].to_pandas(), y=df["oi"].to_pandas(), name="OI"))
            f2.update_layout(height=300, template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(f2, use_container_width=True)
        with c2:
            f3 = go.Figure()
            f3.add_trace(go.Bar(x=df["date"].to_pandas(), y=df["vol"].to_pandas(), name="Volume"))
            f3.update_layout(height=300, template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(f3, use_container_width=True)
