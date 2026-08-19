"""
3_Intradsay_Option_Desk.py — PRODUCTION v4.0 — Institutional Auto-Sync
=======================================================================
Institutional auto-sync trading desk.

Changes from v3.x:
- Removed: manual strike input
- Removed: manual expiry selection
- Added:   predict_auto(symbol, option_type) — full auto-resolution
- Added:   auto-sync info panel (expiry, ATM, adjusted strike, bucket, flags)
- Updated: Historical Data preview (no strike filter; uses symbol + option_type)
- Updated: How-It-Works description

Architecture:
  User selects  -> symbol + option_type
  Engine auto   -> expiry, ATM strike, nearest valid bucket
  Engine pads   -> if 10 <= actual_days < SEQ_LEN
  Engine fails  -> if actual_days < 10
"""

import streamlit as st
import polars as pl
import json as _json
import traceback
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
MSTOCK_TOKEN_CACHE_PATH = ROOT / "data" / "mstock_tokens_cache.json"
LIVE_GATEWAY_CFG_PATH = ROOT / "data" / "live_gateway_config.json"

from predictor import PredictionEngine
from db_manager import DatabaseManager
from upstox_intraday_sync import sync_upstox_intraday_15m
from settings import BEST_MODEL_PATH
from settings import INTRADAY_TABLE_NAME, SMART_STRATEGY_CONFIG, UPSTOX_INTRADAY_SYNC_CONFIG
from symbol_universe import resolve_symbol_universe
from ui_theme import apply_premium_theme, render_trading_cards, render_trading_runbook
from utils.live_market import (
    build_contract_key,
    fetch_zerodha_ltp,
    fetch_fyers_ltp,
    fetch_mstock_ltp,
    fetch_mstock_ltp_typea,
    fetch_mstock_ltp_typeb,
    fyers_app_id_hash,
    fyers_generate_authcode_url,
    fyers_extract_auth_code,
    fyers_exchange_auth_code_for_token,
    fyers_sdk_available,
    fyers_default_symbol,
    fyers_option_symbol_candidates,
    fetch_upstox_ltp,
    normalize_fyers_credentials,
    mstock_typea_login,
    mstock_typea_session_token,
    mstock_typea_verify_totp,
    mstock_typeb_login,
    mstock_typeb_session_token,
    mstock_typeb_verify_totp,
    mstock_resolve_exchange_token,
    normalize_provider_priority,
    upstox_generate_auth_url,
    upstox_extract_auth_code,
    upstox_exchange_auth_code_for_token,
    upstox_resolve_underlying_instrument_key,
    upstox_resolve_option_instrument_key,
    build_virtual_trade_from_prediction,
    zerodha_default_instrument,
    zerodha_option_instrument_candidates,
)


def _load_mstock_tokens_cache() -> dict:
    try:
        if MSTOCK_TOKEN_CACHE_PATH.exists():
            return _json.loads(MSTOCK_TOKEN_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_mstock_tokens_cache(tokens: dict) -> None:
    try:
        MSTOCK_TOKEN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        safe = {k: v for k, v in (tokens or {}).items() if isinstance(v, str) and v.strip()}
        MSTOCK_TOKEN_CACHE_PATH.write_text(_json.dumps(safe, indent=2), encoding="utf-8")
    except Exception:
        # Token persistence failure should not break trading desk UI.
        pass


def _is_placeholder_secret(value: str, provider: str = "", field: str = "") -> bool:
    s = str(value or "").strip()
    if not s:
        return True
    u = s.upper()
    if u in {"REALKEY123", "REALSECRET123", "REALTOKEN123"}:
        return True
    for pref in ("YOUR_", "ENTER_", "PASTE_", "EXAMPLE_", "DEMO_", "SAMPLE_", "REPLACE_"):
        if u.startswith(pref):
            return True
    # Upstox access token is JWT-like. Reject obvious placeholders/garbage.
    if str(provider or "").lower() == "upstox" and str(field or "").lower() == "access_token":
        if "." not in s or len(s) < 40:
            return True
    return False


def _sync_live_gateway_config_from_tokens(tokens: dict) -> None:
    try:
        if not isinstance(tokens, dict):
            return
        cfg = {}
        if LIVE_GATEWAY_CFG_PATH.exists():
            try:
                raw = _json.loads(LIVE_GATEWAY_CFG_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg = raw
            except Exception:
                cfg = {}
        changed = False

        def _set(section: str, key: str, value: str, provider: str = "", field: str = "") -> None:
            nonlocal changed
            sval = str(value or "").strip()
            if not sval:
                return
            if ("***" in sval) or (set(sval) == {"*"}):
                return
            if _is_placeholder_secret(sval, provider=(provider or section), field=(field or key)):
                return
            sec = cfg.get(section, {})
            if not isinstance(sec, dict):
                sec = {}
                cfg[section] = sec
            if str(sec.get(key, "") or "").strip() != sval:
                sec[key] = sval
                changed = True

        _set("mstock_typea", "api_key", str(tokens.get("typea_api_key", "") or ""), provider="mstock_typea", field="api_key")
        _set("mstock_typea", "access_token", str(tokens.get("typea_access_token", "") or ""), provider="mstock_typea", field="access_token")

        fy_cid, fy_tok = normalize_fyers_credentials(
            str(tokens.get("fyers_client_id", "") or ""),
            str(tokens.get("fyers_access_token", "") or ""),
        )
        _set("fyers", "client_id", fy_cid, provider="fyers", field="client_id")
        _set("fyers", "access_token", fy_tok, provider="fyers", field="access_token")
        fy_mode = str(tokens.get("fyers_quote_mode", "") or "").strip().lower()
        if fy_mode in {"auto", "sdk", "http"}:
            sec_f = cfg.get("fyers", {})
            if not isinstance(sec_f, dict):
                sec_f = {}
                cfg["fyers"] = sec_f
            if str(sec_f.get("quote_mode", "") or "").strip().lower() != fy_mode:
                sec_f["quote_mode"] = fy_mode
                changed = True

        _set("upstox", "api_key", str(tokens.get("upstox_api_key", "") or ""), provider="upstox", field="api_key")
        _set("upstox", "api_secret", str(tokens.get("upstox_api_secret", "") or ""), provider="upstox", field="api_secret")
        _set("upstox", "access_token", str(tokens.get("upstox_access_token", "") or ""), provider="upstox", field="access_token")

        _set("zerodha", "api_key", str(tokens.get("zerodha_api_key", "") or ""), provider="zerodha", field="api_key")
        _set("zerodha", "access_token", str(tokens.get("zerodha_access_token", "") or ""), provider="zerodha", field="access_token")

        if changed:
            LIVE_GATEWAY_CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
            LIVE_GATEWAY_CFG_PATH.write_text(_json.dumps(cfg, indent=2), encoding="utf-8")
    except Exception:
        # Credential propagation failure should not break Streamlit UI.
        pass


def _file_mtime(path: Path) -> float:
    try:
        if path.exists():
            return float(path.stat().st_mtime or 0.0)
    except Exception:
        return 0.0
    return 0.0


def _hydrate_tokens_from_live_gateway_config() -> None:
    """
    Keep Streamlit token cache and live gateway config in sync.

    Rule:
    - If live_gateway_config.json is newer than mstock_tokens_cache.json, prefer
      valid credential values from live config.
    - Otherwise keep current token cache values.
    - Always push resulting tokens back to live config to fill missing fields.
    """
    try:
        cfg = {}
        if LIVE_GATEWAY_CFG_PATH.exists():
            raw = _json.loads(LIVE_GATEWAY_CFG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg = raw
        if not cfg:
            _sync_live_gateway_config_from_tokens(st.session_state.get("mstock_tokens", {}))
            return

        cache_mtime = _file_mtime(MSTOCK_TOKEN_CACHE_PATH)
        cfg_mtime = _file_mtime(LIVE_GATEWAY_CFG_PATH)
        prefer_cfg = bool(cfg_mtime > (cache_mtime + 0.001))

        tokens = dict(st.session_state.get("mstock_tokens", {}) or {})
        changed = False

        def _clean_secret(v: str, provider: str, field: str) -> str:
            sval = str(v or "").strip()
            if not sval:
                return ""
            if ("***" in sval) or (set(sval) == {"*"}):
                return ""
            if _is_placeholder_secret(sval, provider=provider, field=field):
                return ""
            return sval

        def _pull(token_key: str, section: str, key: str) -> None:
            nonlocal changed
            sec = cfg.get(section, {})
            if not isinstance(sec, dict):
                return
            incoming = _clean_secret(sec.get(key, ""), provider=section, field=key)
            if not incoming:
                return
            current = _clean_secret(tokens.get(token_key, ""), provider=section, field=key)
            if current == incoming:
                return
            if prefer_cfg or not current:
                tokens[token_key] = incoming
                changed = True

        _pull("typea_api_key", "mstock_typea", "api_key")
        _pull("typea_access_token", "mstock_typea", "access_token")
        _pull("fyers_client_id", "fyers", "client_id")
        _pull("fyers_access_token", "fyers", "access_token")
        _pull("upstox_api_key", "upstox", "api_key")
        _pull("upstox_api_secret", "upstox", "api_secret")
        _pull("upstox_access_token", "upstox", "access_token")
        _pull("zerodha_api_key", "zerodha", "api_key")
        _pull("zerodha_access_token", "zerodha", "access_token")

        fy_mode = str(((cfg.get("fyers", {}) or {}).get("quote_mode", "") if isinstance(cfg.get("fyers", {}), dict) else "") or "").strip().lower()
        if fy_mode in {"auto", "sdk", "http"}:
            cur_mode = str(tokens.get("fyers_quote_mode", "") or "").strip().lower()
            if (prefer_cfg or not cur_mode) and cur_mode != fy_mode:
                tokens["fyers_quote_mode"] = fy_mode
                changed = True

        if changed:
            st.session_state.mstock_tokens = tokens
            _save_mstock_tokens_cache(tokens)

        _sync_live_gateway_config_from_tokens(tokens)
    except Exception:
        # Sync fallback should never block Streamlit.
        pass


# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
apply_premium_theme(
    title="Intradsay Option Desk",
    subtitle="Auto-resolved expiry and ATM contracts with CE/PE signal quality gates and live quote integration.",
    chips=[
        "Signal Board",
        "Multi Broker Feed",
        "Virtual Trade Flow",
    ],
    badge="PREMIUM EXECUTION DESK",
    art_variant="market",
)

render_trading_runbook(
    title="Execution Desk Flow",
    steps=[
        "Choose underlying and option side from sidebar first.",
        "Keep optimized settings ON unless testing manual behavior.",
        "Sync historical/15m data if confidence or price feed looks stale.",
        "Run prediction and read signal-board trade-allowed status.",
        "Start virtual trade before any live execution decision.",
    ],
    hint="Noob-safe approach: trade only when confidence, ATM correlation gate, and live quote source all align.",
)

render_trading_cards(
    title="Desk Panels At A Glance",
    intro="Execution surface is grouped by context -> prediction -> market feed -> trade tracking.",
    cards=[
        ("Sidebar Context", "Symbol, CE/PE side, optimized profile, and universe selection.", "Setup"),
        ("Signal Board", "Batch market scan with trade-allowed filtering.", "Scanner"),
        ("AI Prediction", "Auto expiry + ATM strike resolution with confidence output.", "Core"),
        ("Live Integration", "Broker token, feed priority, and real-time LTP fallback chain.", "Live"),
        ("Virtual Trades", "Entry/exit simulation with MTM and discipline checks.", "Practice"),
        ("Historical Preview", "Fast contract-data health check before signal use.", "Validate"),
    ],
)

# ─────────────────────────────────────────────────────────────────────────────
# DB Manager
# ─────────────────────────────────────────────────────────────────────────────
db = DatabaseManager()

# ─────────────────────────────────────────────────────────────────────────────
# Model existence guard
# ─────────────────────────────────────────────────────────────────────────────
if not Path(BEST_MODEL_PATH).exists():
    st.error("""
    ### ❌ Model Not Found

    No trained model detected. Please train the model first:

    1. Go to **🧪 AI Training Lab**
    2. Click **Start Training**
    3. Wait for training to complete
    4. Return here to generate predictions
    """)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — two controls only
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.header("📌 Intradsay Option Desk")

VALID_SYMBOLS = resolve_symbol_universe(use_db=True, min_rows=1, limit=300)
DEFAULT_SCAN_SYMBOLS = VALID_SYMBOLS[: min(54, len(VALID_SYMBOLS))]
UNDERLYING_ALIASES = {
    "NIFTY": ["NIFTY 50", "NIFTY50", "NIFTY"],
    "BANKNIFTY": ["NIFTY BANK", "NIFTYBANK", "BANKNIFTY"],
    "FINNIFTY": ["NIFTY FIN SERVICE", "NIFTYFINSERVICE", "FINNIFTY"],
    "MIDCPNIFTY": ["NIFTY MID SELECT", "NIFTYMIDSELECT", "MIDCPNIFTY"],
}
UNDERLYING_ABS_BOUNDS = {
    "NIFTY": (5000.0, 100000.0),
    "BANKNIFTY": (10000.0, 200000.0),
    "FINNIFTY": (5000.0, 100000.0),
    "MIDCPNIFTY": (1000.0, 100000.0),
}

if "selected_symbol" not in st.session_state:
    st.session_state.selected_symbol = VALID_SYMBOLS[0] if VALID_SYMBOLS else "NIFTY"
if VALID_SYMBOLS and st.session_state.selected_symbol not in VALID_SYMBOLS:
    st.session_state.selected_symbol = VALID_SYMBOLS[0]
if "selected_option_type" not in st.session_state:
    st.session_state.selected_option_type = "CE"

symbol = st.sidebar.selectbox(
    "Underlying Symbol",
    VALID_SYMBOLS,
    key="selected_symbol",
    help="Select underlying symbol from available F&O universe",
)

option_type = st.sidebar.selectbox(
    "Option Type",
    ["CE", "PE"],
    key="selected_option_type",
    help="Call (CE) or Put (PE)",
)

scan_symbols = st.sidebar.multiselect(
    "Signal Board Universe",
    VALID_SYMBOLS,
    default=DEFAULT_SCAN_SYMBOLS if DEFAULT_SCAN_SYMBOLS else VALID_SYMBOLS[:1],
    help="Batch CE/PE predictor universe. Default is full 54-symbol set.",
)
if not scan_symbols:
    scan_symbols = [symbol]

st.sidebar.info(
    "Strike and expiry are resolved automatically.\n\n"
    "The engine selects the most recent expiry with >= 20 trading days "
    "and the nearest available ATM strike."
)

use_optimized_settings = st.sidebar.toggle(
    "Use Optimized Settings",
    value=bool(SMART_STRATEGY_CONFIG.get("use_optimized_settings", True)),
    help="Use intraday optimizer calibrated gates/risk values when available.",
)

atm_corr_profile = st.sidebar.selectbox(
    "ATM Corr Gate",
    ["off", "balanced", "strict"],
    index=["off", "balanced", "strict"].index(
        str(SMART_STRATEGY_CONFIG.get("atm_corr_profile", "balanced")).lower()
    ) if str(SMART_STRATEGY_CONFIG.get("atm_corr_profile", "balanced")).lower() in {"off", "balanced", "strict"} else 1,
    help="ATM CE/PE correlation filter using price, OBV, EMA.",
)

st.info(
    "Active Context -> "
    f"Symbol: {symbol} | Option: {option_type} | "
    f"Optimized: {'ON' if use_optimized_settings else 'OFF'} | "
    f"ATM Corr: {str(atm_corr_profile).upper()}"
)

if "broker_prices" not in st.session_state:
    st.session_state.broker_prices = {}
if "virtual_positions" not in st.session_state:
    st.session_state.virtual_positions = []
if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None
if "mstock_tokens" not in st.session_state:
    st.session_state.mstock_tokens = _load_mstock_tokens_cache()
if "mstock_typea_last_raw" not in st.session_state:
    st.session_state.mstock_typea_last_raw = {}
if "mstock_typea_verify_raw" not in st.session_state:
    st.session_state.mstock_typea_verify_raw = {}
if "live_snapshot" not in st.session_state:
    st.session_state.live_snapshot = {}
if "confidence_snapshot" not in st.session_state:
    st.session_state.confidence_snapshot = {}
if "last_live_sync_ts" not in st.session_state:
    st.session_state.last_live_sync_ts = 0.0
if "last_auto_trade_contract_key" not in st.session_state:
    st.session_state.last_auto_trade_contract_key = ""
if "auto_virtual_enabled" not in st.session_state:
    st.session_state.auto_virtual_enabled = True
if "live_tick_counter" not in st.session_state:
    st.session_state.live_tick_counter = 0
if "last_prediction_sync_ts" not in st.session_state:
    st.session_state.last_prediction_sync_ts = 0.0
if "last_conf_sync_ts" not in st.session_state:
    st.session_state.last_conf_sync_ts = 0.0
if "provider_priority" not in st.session_state:
    st.session_state.provider_priority = ["fyers", "upstox", "mstock", "db"]
if "active_entry_source" not in st.session_state:
    st.session_state.active_entry_source = "NONE"
if "signal_board_snapshot" not in st.session_state:
    st.session_state.signal_board_snapshot = {}
if "signal_board_last_sync_ts" not in st.session_state:
    st.session_state.signal_board_last_sync_ts = 0.0
if "signal_board_auto_cursor" not in st.session_state:
    st.session_state.signal_board_auto_cursor = 0
if "signal_board_errors" not in st.session_state:
    st.session_state.signal_board_errors = []
if "signal_board_selected_key" not in st.session_state:
    st.session_state.signal_board_selected_key = ""
if "auto_signal_board_sync" not in st.session_state:
    st.session_state.auto_signal_board_sync = True
if "signal_board_align_mode" not in st.session_state:
    st.session_state.signal_board_align_mode = "Universe Order"
if "auto_live_sync" not in st.session_state:
    st.session_state.auto_live_sync = True
if "live_sync_sec" not in st.session_state:
    st.session_state.live_sync_sec = 5
if "pred_sync_sec" not in st.session_state:
    st.session_state.pred_sync_sec = 90
if "cpu_eco_mode" not in st.session_state:
    st.session_state.cpu_eco_mode = True
if "auto_board_max_symbols" not in st.session_state:
    st.session_state.auto_board_max_symbols = 18


def _persist_tokens() -> None:
    tokens = st.session_state.get("mstock_tokens", {})
    _save_mstock_tokens_cache(tokens)
    _sync_live_gateway_config_from_tokens(tokens)


def _set_token_field(field: str, value: str) -> None:
    if value is not None and str(value).strip():
        new_val = str(value).strip()
        if st.session_state.mstock_tokens.get(field) != new_val:
            st.session_state.mstock_tokens[field] = new_val
            _persist_tokens()


def _clear_token_field(field: str) -> None:
    if field in st.session_state.mstock_tokens:
        st.session_state.mstock_tokens.pop(field, None)
        _persist_tokens()


_hydrate_tokens_from_live_gateway_config()


def _fyers_quote_mode() -> str:
    raw = st.session_state.get(
        "fyers_quote_mode",
        st.session_state.mstock_tokens.get("fyers_quote_mode", "auto"),
    )
    mode = str(raw or "auto").strip().lower()
    return mode if mode in {"auto", "sdk", "http"} else "auto"


def _is_fyers_option_symbol(raw: str) -> bool:
    s = str(raw or "").strip().upper()
    return bool(s and (s.endswith("CE") or s.endswith("PE")))


def _auto_fyers_auth_input_from_query(expected_state: str = "") -> str:
    try:
        qp = st.query_params
        q_state = str(qp.get("state", "") or "").strip()
        for key in ("auth_code", "authCode", "code"):
            val = qp.get(key, "")
            if isinstance(val, list):
                val = val[0] if val else ""
            sval = str(val or "").strip()
            if sval:
                if key == "code" and expected_state and q_state and q_state != str(expected_state).strip():
                    continue
                return f"{key}={sval}"
    except Exception:
        return ""
    return ""


def _auto_upstox_auth_input_from_query(expected_state: str = "") -> str:
    try:
        qp = st.query_params
        q_state = str(qp.get("state", "") or "").strip()
        if expected_state and q_state and q_state != str(expected_state).strip():
            return ""
        val = qp.get("code", "")
        if isinstance(val, list):
            val = val[0] if val else ""
        sval = str(val or "").strip()
        if sval:
            return f"code={sval}"
    except Exception:
        return ""
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# LIVE INTEGRATION
# ─────────────────────────────────────────────────────────────────────────────
st.write("---")
st.subheader("🔌 Live Integration + Virtual Live Market")

st.info("""
**Noob Friendly Setup**
1. Connect any/all brokers below and click **Connect & Test LTP**
2. Generate AI prediction
3. Click **Start Virtual Live Trade** to launch paper trade
4. Use **Refresh Live Prices** to sync PnL across brokers
""")

provider_priority_raw = st.text_input(
    "Price Source Order (multi API fallback)",
    value=",".join(st.session_state.get("provider_priority", ["fyers", "upstox", "mstock", "db"])),
    help="Example: fyers,upstox,mstock,db. First available source will be used for entry/MTM.",
)
st.session_state.provider_priority = normalize_provider_priority(provider_priority_raw)
st.caption(f"Active order: {', '.join(st.session_state.provider_priority)}")

btab1, btab2, btab3, btab4 = st.tabs(["mStock", "Zerodha", "Fyers", "Upstox"])

with btab1:
    st.caption("mStock integration (Type A / Type B / Custom URL)")
    ms_mode = st.radio(
        "mStock API Mode",
        ["Type A (Recommended)", "Type B", "Custom URL"],
        horizontal=True,
    )
    if ms_mode.startswith("Type A"):
        st.markdown(
            "Use `api_key + access_token + exchange token`.\n"
            "[Type A User Docs](https://tradingapi.mstock.com/docs/v1/typeA/User/)"
        )
        ms_a_key = st.text_input(
            "mStock Type A API Key",
            value=st.session_state.mstock_tokens.get("typea_api_key", ""),
        )
        ms_a_token = st.text_input(
            "mStock Type A Access Token",
            value=st.session_state.mstock_tokens.get("typea_access_token", ""),
            type="password",
        )
        _set_token_field("typea_api_key", ms_a_key)
        _set_token_field("typea_access_token", ms_a_token)
        ms_a_segment = st.selectbox("Exchange Segment", ["NSE", "NFO"], index=0)
        ms_a_exchange_token = st.text_input(
            "Exchange Token (instrument id)",
            value=st.session_state.get("ms_a_exchange_token", st.session_state.mstock_tokens.get("typea_exchange_token", "")),
            key="ms_a_exchange_token_input",
        )
        _set_token_field("typea_exchange_token", ms_a_exchange_token)
        if st.button("Auto Fetch Exchange Token (Type A)"):
            if not ms_a_key or not ms_a_token:
                st.error("Provide Type A API Key and Access Token first.")
            else:
                pred = st.session_state.get("latest_prediction") or {}
                tok, terr = mstock_resolve_exchange_token(
                    api_key=ms_a_key,
                    access_token=ms_a_token,
                    exchange_segment=ms_a_segment,
                    symbol=str(pred.get("symbol", symbol)),
                    option_type=str(pred.get("option_type", option_type)),
                    strike=float(pred.get("adjusted_strike")) if pred.get("adjusted_strike") is not None else None,
                    expiry_date=pred.get("selected_expiry"),
                )
                if terr:
                    st.error(f"Token fetch failed: {terr}")
                else:
                    st.session_state["ms_a_exchange_token"] = tok
                    _set_token_field("typea_exchange_token", tok)
                    st.success(f"Exchange token auto-filled: {tok}")
                    st.rerun()
        with st.expander("Generate Type A Token (Login/Session)"):
            a_user = st.text_input("Type A Username")
            a_pass = st.text_input("Type A Password", type="password")
            a_req = st.text_input("Type A Request Token (if available)")
            a_checksum = st.text_input("Type A Checksum (sha256 api_key+request_token+api_secret)")
            a_totp = st.text_input("Type A TOTP (optional)")
            ca1, ca2, ca3 = st.columns(3)
            if ca1.button("Type A Login"):
                if not ms_a_key:
                    st.error("Type A login failed: enter mStock Type A API Key first.")
                elif not a_user or not a_pass:
                    st.error("Type A login failed: username/password required.")
                else:
                    out, err = mstock_typea_login(a_user, a_pass, ms_a_key)
                    if err:
                        st.error(f"Type A login failed: {err}")
                    else:
                        req_tok = out.get("request_token") or ""
                        if req_tok:
                            _set_token_field("typea_request_token", req_tok)
                        acc = out.get("access_token") or out.get("jwt_token") or ""
                        if acc:
                            _set_token_field("typea_access_token", acc)
                        st.session_state.mstock_typea_last_raw = out.get("raw") or {}
                        st.success("Type A login done.")
                        st.caption(
                            f"Captured -> request_token: {'yes' if bool(req_tok) else 'no'}, "
                            f"access_token: {'yes' if bool(acc) else 'no'}"
                        )
            if ca2.button("Type A Verify TOTP"):
                req_tok = a_req or st.session_state.mstock_tokens.get("typea_request_token", "")
                if not ms_a_key or not a_totp:
                    st.error("Type A verify totp failed: api_key and totp are required.")
                else:
                    out, err = mstock_typea_verify_totp(ms_a_key, a_totp, req_tok)
                    if err:
                        st.error(f"Type A verify totp failed: {err}")
                    else:
                        acc = out.get("access_token") or out.get("jwt_token") or out.get("enctoken")
                        if acc:
                            _set_token_field("typea_access_token", acc)
                        st.session_state.mstock_typea_verify_raw = out.get("raw") or {}
                        st.success("Type A verify totp success.")
                        st.caption(f"Captured access token: {'yes' if bool(acc) else 'no'}")
            if ca3.button("Type A Session Token"):
                req_tok = a_req or st.session_state.mstock_tokens.get("typea_request_token", "")
                if not ms_a_key or not req_tok or not a_checksum:
                    st.error("Type A session token failed: api_key, request_token and checksum are required.")
                else:
                    out, err = mstock_typea_session_token(ms_a_key, req_tok, a_checksum)
                    if err:
                        st.error(f"Type A session token failed: {err}")
                    else:
                        acc = out.get("access_token") or out.get("jwt_token")
                        if acc:
                            _set_token_field("typea_access_token", acc)
                        st.success("Type A access token generated.")
            if st.session_state.mstock_typea_last_raw:
                st.caption("Type A Login Raw Response (Debug)")
                st.code(_json.dumps(st.session_state.mstock_typea_last_raw, indent=2), language="json")
            if st.session_state.mstock_typea_verify_raw:
                st.caption("Type A Verify Raw Response (Debug)")
                st.code(_json.dumps(st.session_state.mstock_typea_verify_raw, indent=2), language="json")
    elif ms_mode == "Type B":
        st.markdown(
            "Use `api_key + jwt token + exchange instrument id`.\n"
            "[Type B User Docs](https://tradingapi.mstock.com/docs/v1/typeB/User/)"
        )
        ms_b_key = st.text_input("mStock Type B API Key", value=st.session_state.mstock_tokens.get("typeb_api_key", ""))
        ms_b_jwt = st.text_input(
            "mStock Type B JWT Token",
            value=st.session_state.mstock_tokens.get("typeb_jwt_token", ""),
            type="password",
        )
        _set_token_field("typeb_api_key", ms_b_key)
        _set_token_field("typeb_jwt_token", ms_b_jwt)
        ms_b_segment = st.selectbox("Exchange Segment", ["NSE", "NFO"], index=0, key="ms_b_segment")
        ms_b_exchange_instrument = st.text_input(
            "Exchange Instrument ID",
            value=st.session_state.mstock_tokens.get("typeb_exchange_instrument", ""),
        )
        ms_b_source = st.text_input("Source ID", value=st.session_state.mstock_tokens.get("typeb_source_id", "WEBAPI"))
        _set_token_field("typeb_exchange_instrument", ms_b_exchange_instrument)
        _set_token_field("typeb_source_id", ms_b_source)
        with st.expander("Generate Type B Token (Login/Session)"):
            b_user = st.text_input("Type B Username")
            b_pass = st.text_input("Type B Password", type="password")
            b_refresh = st.text_input("Type B Refresh Token (if available)")
            b_otp = st.text_input("Type B OTP (if using OTP flow)")
            b_totp = st.text_input("Type B TOTP (if using TOTP flow)")
            cb1, cb2, cb3 = st.columns(3)
            if cb1.button("Type B Login"):
                out, err = mstock_typeb_login(b_user, b_pass, ms_b_key)
                if err:
                    st.error(f"Type B login failed: {err}")
                else:
                    if out.get("refresh_token"):
                        _set_token_field("typeb_refresh_token", out.get("refresh_token"))
                    st.success("Type B login done. Refresh token captured (if returned).")
            if cb2.button("Type B OTP Session"):
                rtok = b_refresh or st.session_state.mstock_tokens.get("typeb_refresh_token", "")
                out, err = mstock_typeb_session_token(ms_b_key, rtok, b_otp)
                if err:
                    st.error(f"Type B OTP session failed: {err}")
                else:
                    tok = out.get("jwt_token") or out.get("access_token")
                    if tok:
                        _set_token_field("typeb_jwt_token", tok)
                    st.success("Type B JWT generated via OTP.")
            if cb3.button("Type B Verify TOTP"):
                rtok = b_refresh or st.session_state.mstock_tokens.get("typeb_refresh_token", "")
                out, err = mstock_typeb_verify_totp(ms_b_key, rtok, b_totp)
                if err:
                    st.error(f"Type B verify totp failed: {err}")
                else:
                    tok = out.get("jwt_token") or out.get("access_token")
                    if tok:
                        _set_token_field("typeb_jwt_token", tok)
                    st.success("Type B JWT generated via TOTP.")
    else:
        st.caption("Fallback mode when account-specific endpoint is different.")
        ms_url = st.text_input("mStock Quote URL", value="", placeholder="https://.../quote?symbol=NIFTY")
        ms_auth_header = st.text_input("mStock Auth Header (optional)", value="Authorization")
        ms_token = st.text_input("mStock Token (optional)", value="", type="password")

    def _fetch_mstock_selected():
        if ms_mode.startswith("Type A"):
            pred = _latest_pred_for_quote()
            if ms_a_key and ms_a_token and pred:
                try:
                    ckey = build_contract_key(
                        symbol=str(pred.get("symbol", symbol)),
                        option_type=str(pred.get("option_type", option_type)),
                        expiry=pred.get("selected_expiry"),
                        strike=pred.get("adjusted_strike"),
                    )
                    token_field = f"typea_option_token_{ckey.replace('|', '_')}"
                    cached_tok = str(st.session_state.mstock_tokens.get(token_field, "")).strip()
                    if cached_tok:
                        ltp_c, err_c = fetch_mstock_ltp_typea(
                            api_key=ms_a_key,
                            access_token=ms_a_token,
                            exchange_token=cached_tok,
                            exchange_segment="NFO",
                        )
                        if not err_c and isinstance(ltp_c, (int, float)) and float(ltp_c) > 0:
                            _set_token_field("typea_exchange_token", cached_tok)
                            return float(ltp_c), ""
                        _clear_token_field(token_field)
                    tok, terr = mstock_resolve_exchange_token(
                        api_key=ms_a_key,
                        access_token=ms_a_token,
                        exchange_segment="NFO",
                        symbol=str(pred.get("symbol", symbol)),
                        option_type=str(pred.get("option_type", option_type)),
                        strike=float(pred.get("adjusted_strike")) if pred.get("adjusted_strike") is not None else None,
                        expiry_date=pred.get("selected_expiry"),
                    )
                    if not terr and tok:
                        _set_token_field(token_field, tok)
                        _set_token_field("typea_exchange_token", tok)
                        ltp_a, err_a = fetch_mstock_ltp_typea(
                            api_key=ms_a_key,
                            access_token=ms_a_token,
                            exchange_token=tok,
                            exchange_segment="NFO",
                        )
                        if not err_a and isinstance(ltp_a, (int, float)) and float(ltp_a) > 0:
                            return float(ltp_a), ""
                except Exception:
                    pass
            return fetch_mstock_ltp_typea(
                api_key=ms_a_key,
                access_token=ms_a_token,
                exchange_token=ms_a_exchange_token,
                exchange_segment=ms_a_segment,
            )
        if ms_mode == "Type B":
            return fetch_mstock_ltp_typeb(
                api_key=ms_b_key,
                jwt_token=ms_b_jwt,
                exchange_instrument_id=ms_b_exchange_instrument,
                exchange_segment=ms_b_segment,
                source_id=ms_b_source,
            )
        return fetch_mstock_ltp(ms_url, ms_auth_header, ms_token)

    def _latest_pred_for_quote() -> dict:
        pred = st.session_state.get("latest_prediction") or {}
        if not isinstance(pred, dict) or not pred:
            return {}
        if str(pred.get("symbol", "")).upper() != str(symbol).upper():
            return {}
        return pred

    def _try_fyers_ltp_auto() -> tuple[float | None, str]:
        if not fy_client_id or not fy_access_token:
            return None, "Missing client_id/access_token"
        pred = _latest_pred_for_quote()
        manual = str(fy_symbol or "").strip()
        candidates: list[str] = []
        if manual:
            if _is_fyers_option_symbol(manual):
                candidates.append(manual)
            else:
                return None, "Fyers option-only mode: symbol must be option contract ending with CE/PE."
        if pred:
            candidates.extend(
                fyers_option_symbol_candidates(
                    symbol=str(pred.get("symbol", symbol)),
                    option_type=str(pred.get("option_type", option_type)),
                    expiry=pred.get("selected_expiry"),
                    strike=pred.get("adjusted_strike"),
                )
            )
        if not candidates:
            return None, "Unable to resolve FYERS option symbol. Generate latest prediction first."
        seen: set[str] = set()
        dedup = []
        for c in candidates:
            cc = str(c or "").strip()
            if cc and cc not in seen:
                seen.add(cc)
                dedup.append(cc)
        last_err = "Quote failed"
        for cand in dedup:
            ltp, err = fetch_fyers_ltp(
                fy_client_id,
                fy_access_token,
                cand,
                mode=_fyers_quote_mode(),
            )
            if not err and ltp is not None:
                _set_token_field("fyers_symbol", cand)
                return float(ltp), ""
            last_err = err or "Quote failed"
        return None, last_err

    def _try_zerodha_ltp_auto() -> tuple[float | None, str]:
        if not ze_api_key or not ze_access_token:
            return None, "Missing api_key/access_token"
        pred = _latest_pred_for_quote()
        manual = str(ze_instrument or "").strip()
        candidates: list[str] = []
        if manual:
            candidates.append(manual)
        if pred:
            candidates.extend(
                zerodha_option_instrument_candidates(
                    symbol=str(pred.get("symbol", symbol)),
                    option_type=str(pred.get("option_type", option_type)),
                    expiry=pred.get("selected_expiry"),
                    strike=pred.get("adjusted_strike"),
                )
            )
        if not candidates:
            candidates.append(zerodha_default_instrument(symbol))
        seen: set[str] = set()
        dedup = []
        for c in candidates:
            cc = str(c or "").strip()
            if cc and cc not in seen:
                seen.add(cc)
                dedup.append(cc)
        last_err = "Quote failed"
        for cand in dedup:
            ltp, err = fetch_zerodha_ltp(ze_api_key, ze_access_token, cand)
            if not err and ltp is not None:
                _set_token_field("zerodha_instrument", cand)
                return float(ltp), ""
            last_err = err or "Quote failed"
        return None, last_err

    def _try_upstox_ltp_auto() -> tuple[float | None, str]:
        if not up_access_token:
            return None, "Missing upstox access_token"
        pred = _latest_pred_for_quote()
        manual = str(up_instrument_key or "").strip()
        candidates: list[str] = []
        if manual:
            if manual.upper().startswith("NSE_FO|"):
                candidates.append(manual)
            else:
                return None, "Upstox option-only mode: instrument must start with NSE_FO| (OPTIDX/OPTSTK)."
        if pred:
            key, kerr = upstox_resolve_option_instrument_key(
                symbol=str(pred.get("symbol", symbol)),
                option_type=str(pred.get("option_type", option_type)),
                expiry=pred.get("selected_expiry"),
                strike=pred.get("adjusted_strike"),
            )
            if not kerr and key:
                candidates.append(str(key))
        if not candidates:
            return None, "Unable to resolve Upstox option instrument. Generate latest prediction first."
        seen: set[str] = set()
        dedup = []
        for c in candidates:
            cc = str(c or "").strip()
            if cc and cc not in seen:
                seen.add(cc)
                dedup.append(cc)
        last_err = "Quote failed"
        for cand in dedup:
            ltp, err = fetch_upstox_ltp(up_api_key, up_access_token, cand)
            if not err and ltp is not None:
                _set_token_field("upstox_instrument_key", cand)
                return float(ltp), ""
            last_err = err or "Quote failed"
        return None, last_err

    def _best_live_price_by_priority(default_price: float = 0.0) -> tuple[float, str]:
        for src in st.session_state.get("provider_priority", ["fyers", "upstox", "mstock", "db"]):
            px = st.session_state.broker_prices.get(src)
            if isinstance(px, (int, float)) and float(px) > 0:
                return float(px), str(src).upper()
        if default_price > 0:
            return float(default_price), "MODEL"
        return 0.0, "NONE"

    if st.button("Connect & Test LTP (mStock)"):
        ltp, err = _fetch_mstock_selected()
        if err:
            st.error(f"mStock connect failed: {err}")
            if "401" in str(err):
                st.caption(
                    "Type-A auth rejected (401). Regenerate token from Type-A Login/TOTP/Session and paste plain API Key + Access Token."
                )
        else:
            st.session_state.broker_prices["mstock"] = ltp
            st.success(f"mStock connected. LTP: {ltp:.2f}")

with btab2:
    st.caption("Create Kite app -> generate access token -> use NSE/NFO instrument.")
    ze_api_key = st.text_input("Zerodha API Key", value=st.session_state.mstock_tokens.get("zerodha_api_key", ""))
    ze_access_token = st.text_input(
        "Zerodha Access Token",
        value=st.session_state.mstock_tokens.get("zerodha_access_token", ""),
        type="password",
    )
    ze_instrument = st.text_input(
        "Zerodha Instrument",
        value=st.session_state.mstock_tokens.get(
            "zerodha_instrument",
            zerodha_default_instrument(symbol),
        ),
    )
    _set_token_field("zerodha_api_key", ze_api_key)
    _set_token_field("zerodha_access_token", ze_access_token)
    _set_token_field("zerodha_instrument", ze_instrument)
    if st.button("Connect & Test LTP (Zerodha)"):
        ltp, err = _try_zerodha_ltp_auto()
        if err:
            st.error(f"Zerodha connect failed: {err}")
        else:
            st.session_state.broker_prices["zerodha"] = ltp
            st.success(f"Zerodha connected. LTP: {ltp:.2f}")

with btab3:
    st.caption(
        "Noob mode: paste Fyers credentials and test. "
        "Option-only mode example: NSE:NIFTY26FEB25700CE or NFO:NIFTY26FEB25700CE"
    )
    st.markdown(
        "[fyers-apiv3 (PyPI)](https://pypi.org/project/fyers-apiv3/) · "
        "[Fyers App Creation Docs](https://myapi.fyers.in/docsv3#tag/App-Creation/Individual-Apps)"
    )
    if fyers_sdk_available():
        st.caption("SDK status: fyers-apiv3 installed (recommended: Auto mode)")
    else:
        st.caption("SDK status: fyers-apiv3 not installed (HTTP fallback only)")
    with st.expander("Fyers setup (Individual App)"):
        st.markdown(
            "- App Type: `Individual`\n"
            "- Save your `Client ID (App ID)` and `Secret Key`\n"
            "- Redirect URL in app settings must exactly match your auth flow URL\n"
            "- Generate `access_token` via auth-code flow, then paste below\n"
            "- Quick paste format supported: `client_id:access_token`\n"
            "- You can keep symbol empty; app will auto-try live option symbols from latest prediction"
        )
    st.caption("App ID format usually: `XXXXX-100` | Redirect URL must be exact same as FYERS app config.")
    fy_quick = st.text_input(
        "Fyers Quick Paste (optional)",
        value=st.session_state.get("fyers_quick_paste", ""),
        type="password",
        help="Paste as client_id:access_token for one-shot setup.",
    )
    st.session_state["fyers_quick_paste"] = fy_quick
    parsed_client_id, parsed_access_token = normalize_fyers_credentials("", fy_quick)
    default_client_id = parsed_client_id or st.session_state.mstock_tokens.get("fyers_client_id", "")
    default_access_token = parsed_access_token or st.session_state.mstock_tokens.get("fyers_access_token", "")
    fy_client_id = st.text_input("Fyers Client ID", value=default_client_id)
    fy_secret = st.text_input(
        "Fyers Secret Key (optional, for appIdHash helper)",
        value=st.session_state.mstock_tokens.get("fyers_secret_key", ""),
        type="password",
    )
    pending_access_token = str(st.session_state.pop("fyers_access_token_pending", "") or "").strip()
    if pending_access_token:
        st.session_state["fyers_access_token_input"] = pending_access_token
    if "fyers_access_token_input" not in st.session_state:
        st.session_state["fyers_access_token_input"] = default_access_token
    elif (
        parsed_access_token
        and not str(st.session_state.get("fyers_access_token_input", "")).strip()
    ):
        st.session_state["fyers_access_token_input"] = parsed_access_token
    fy_access_token = st.text_input(
        "Fyers Access Token",
        key="fyers_access_token_input",
        type="password",
    )
    token_notice = str(st.session_state.pop("fyers_token_saved_notice", "") or "").strip()
    if token_notice:
        st.success(token_notice)
    fy_redirect_uri = st.text_input(
        "Fyers Redirect URL",
        value=st.session_state.mstock_tokens.get("fyers_redirect_uri", "http://127.0.0.1:8501/"),
        help="FYERS app me exactly same redirect URL configured hona chahiye.",
    )
    fy_state = st.text_input(
        "Fyers Auth State",
        value=st.session_state.mstock_tokens.get("fyers_auth_state", "shakti_live"),
    )
    fy_scope = st.text_input(
        "Fyers Scope (optional)",
        value=st.session_state.mstock_tokens.get("fyers_scope", ""),
        help="Blank usually fine.",
    )
    auto_auth_input = _auto_fyers_auth_input_from_query(expected_state=fy_state)
    auth_input_seed = str(st.session_state.get("fyers_auth_input", "") or "")
    if not auth_input_seed and auto_auth_input:
        auth_input_seed = auto_auth_input
    fy_auth_input = st.text_input(
        "Auth Code / Full Redirect URL",
        value=auth_input_seed,
        type="password",
        help="Login ke baad redirect URL ya auth_code yahan paste karo, phir Auto Fetch Access Token dabao.",
    )
    st.session_state["fyers_auth_input"] = fy_auth_input
    fy_mode_labels = {
        "Auto (SDK -> HTTP fallback)": "auto",
        "SDK only (fast + strict)": "sdk",
        "HTTP only (legacy)": "http",
    }
    mode_reverse = {v: k for k, v in fy_mode_labels.items()}
    current_mode = _fyers_quote_mode()
    fy_mode_label = st.selectbox(
        "Fyers Quote Mode",
        list(fy_mode_labels.keys()),
        index=list(fy_mode_labels.keys()).index(mode_reverse.get(current_mode, "Auto (SDK -> HTTP fallback)")),
        help="Auto is safest: tries fyers-apiv3 first, then HTTP fallback.",
    )
    fy_quote_mode = fy_mode_labels[fy_mode_label]
    st.session_state["fyers_quote_mode"] = fy_quote_mode
    _set_token_field("fyers_quote_mode", fy_quote_mode)
    if fy_quote_mode == "sdk" and not fyers_sdk_available():
        st.warning("SDK-only selected but fyers-apiv3 is not installed.")
    fy_symbol_seed = str(st.session_state.mstock_tokens.get("fyers_symbol", "") or "").strip()
    if fy_symbol_seed and not _is_fyers_option_symbol(fy_symbol_seed):
        fy_symbol_seed = ""
        _clear_token_field("fyers_symbol")
    fy_symbol = st.text_input(
        "Fyers Option Symbol (optional)",
        value=fy_symbol_seed,
        help="Option-only mode. Example: NSE:NIFTY26FEB25700CE",
    )
    _set_token_field("fyers_client_id", fy_client_id)
    _set_token_field("fyers_secret_key", fy_secret)
    _set_token_field("fyers_access_token", fy_access_token)
    _set_token_field("fyers_redirect_uri", fy_redirect_uri)
    _set_token_field("fyers_auth_state", fy_state)
    _set_token_field("fyers_scope", fy_scope)
    _set_token_field("fyers_symbol", fy_symbol)
    auto_parsed_code = fyers_extract_auth_code(auto_auth_input) if auto_auth_input else ""
    last_auto_code = str(st.session_state.get("fyers_last_auto_auth_code", "") or "")
    if auto_parsed_code and auto_parsed_code != last_auto_code:
        if fy_client_id and fy_secret and fy_redirect_uri:
            token, raw, terr = fyers_exchange_auth_code_for_token(
                client_id=fy_client_id,
                secret_key=fy_secret,
                redirect_uri=fy_redirect_uri,
                auth_input=auto_auth_input,
                state=fy_state,
                scope=fy_scope,
            )
            if terr:
                st.warning(f"FYERS auto token fetch failed: {terr}")
            else:
                _set_token_field("fyers_access_token", token)
                st.session_state["fyers_access_token_pending"] = token
                st.session_state["fyers_token_saved_notice"] = "FYERS token auto-fetched from redirect and saved."
                st.session_state["fyers_last_auto_auth_code"] = auto_parsed_code
                st.session_state["fyers_auth_input"] = ""
                st.session_state["fyers_last_token_response"] = raw
                try:
                    qp = st.query_params
                    for qk in ("auth_code", "code", "authCode", "state"):
                        if qk in qp:
                            del qp[qk]
                except Exception:
                    pass
                st.rerun()
    if fy_client_id and fy_secret:
        st.caption(f"appIdHash (sha256 app_id+secret): `{fyers_app_id_hash(fy_client_id, fy_secret)}`")
    auth_col1, auth_col2 = st.columns(2)
    with auth_col1:
        if st.button("Generate FYERS Login URL"):
            auth_url, aerr = fyers_generate_authcode_url(
                client_id=fy_client_id,
                redirect_uri=fy_redirect_uri,
                state=fy_state,
                scope=fy_scope,
                secret_key=fy_secret,
            )
            if aerr:
                st.error(f"FYERS login URL failed: {aerr}")
            else:
                st.session_state["fyers_login_url"] = auth_url
                st.success("FYERS login URL generated.")
    with auth_col2:
        if st.button("Auto Fetch Access Token"):
            token, raw, terr = fyers_exchange_auth_code_for_token(
                client_id=fy_client_id,
                secret_key=fy_secret,
                redirect_uri=fy_redirect_uri,
                auth_input=fy_auth_input,
                state=fy_state,
                scope=fy_scope,
            )
            if terr:
                st.error(f"FYERS access token fetch failed: {terr}")
            else:
                _set_token_field("fyers_access_token", token)
                st.session_state["fyers_access_token_pending"] = token
                st.session_state["fyers_token_saved_notice"] = "FYERS access token fetched and saved."
                st.session_state["fyers_auth_input"] = ""
                st.session_state["fyers_last_token_response"] = raw
                st.rerun()
    login_url = str(st.session_state.get("fyers_login_url", "") or "").strip()
    if login_url:
        st.markdown(f"[Open FYERS Login]({login_url})")
    parsed_code = fyers_extract_auth_code(fy_auth_input)
    if auto_auth_input:
        st.caption("Auth code auto-detected from current URL query.")
    if fy_auth_input and parsed_code and parsed_code != fy_auth_input:
        st.caption("Auth code auto-detected from pasted redirect URL.")
    if st.button("Connect & Test LTP (Fyers)"):
        ltp, err = _try_fyers_ltp_auto()
        if err:
            st.error(f"Fyers connect failed: {err}")
        else:
            st.session_state.broker_prices["fyers"] = ltp
            st.success(f"Fyers connected. LTP: {ltp:.2f}")

with btab4:
    st.caption("Noob mode: Upstox OAuth login URL + auto token fetch + LTP test.")
    st.markdown(
        "[Upstox Authorize Docs](https://upstox.com/developer/api-documentation/authorize) · "
        "[Upstox Get Token Docs](https://upstox.com/developer/api-documentation/get-token)"
    )
    up_api_key = st.text_input(
        "Upstox API Key (client_id)",
        value=st.session_state.mstock_tokens.get("upstox_api_key", ""),
    )
    up_api_secret = st.text_input(
        "Upstox API Secret",
        value=st.session_state.mstock_tokens.get("upstox_api_secret", ""),
        type="password",
    )
    pending_up_token = str(st.session_state.pop("upstox_access_token_pending", "") or "").strip()
    if pending_up_token:
        st.session_state["upstox_access_token_input"] = pending_up_token
    if "upstox_access_token_input" not in st.session_state:
        st.session_state["upstox_access_token_input"] = st.session_state.mstock_tokens.get("upstox_access_token", "")
    up_access_token = st.text_input(
        "Upstox Access Token",
        key="upstox_access_token_input",
        type="password",
    )
    up_notice = str(st.session_state.pop("upstox_token_saved_notice", "") or "").strip()
    if up_notice:
        st.success(up_notice)
    up_redirect_uri = st.text_input(
        "Upstox Redirect URL",
        value=st.session_state.mstock_tokens.get("upstox_redirect_uri", "http://127.0.0.1:8501/"),
    )
    up_state = st.text_input(
        "Upstox Auth State",
        value=st.session_state.mstock_tokens.get("upstox_auth_state", "shakti_upstox"),
    )
    up_auto_auth_input = _auto_upstox_auth_input_from_query(expected_state=up_state)
    up_auth_seed = str(st.session_state.get("upstox_auth_input", "") or "")
    if not up_auth_seed and up_auto_auth_input:
        up_auth_seed = up_auto_auth_input
    up_auth_input = st.text_input(
        "Upstox Code / Full Redirect URL",
        value=up_auth_seed,
        type="password",
        help="Login ke baad redirect URL ya code paste karo.",
    )
    st.session_state["upstox_auth_input"] = up_auth_input
    up_instrument_key = st.text_input(
        "Upstox Instrument Key",
        value=st.session_state.mstock_tokens.get("upstox_instrument_key", ""),
        help="Option-only mode. Example: NSE_FO|... (OPTIDX/OPTSTK contract key).",
    )

    _set_token_field("upstox_api_key", up_api_key)
    _set_token_field("upstox_api_secret", up_api_secret)
    _set_token_field("upstox_access_token", up_access_token)
    _set_token_field("upstox_redirect_uri", up_redirect_uri)
    _set_token_field("upstox_auth_state", up_state)
    _set_token_field("upstox_instrument_key", up_instrument_key)

    up_auto_code = upstox_extract_auth_code(up_auto_auth_input) if up_auto_auth_input else ""
    up_last_auto = str(st.session_state.get("upstox_last_auto_code", "") or "")
    if up_auto_code and up_auto_code != up_last_auto and up_api_key and up_api_secret and up_redirect_uri:
        token, raw, terr = upstox_exchange_auth_code_for_token(
            api_key=up_api_key,
            api_secret=up_api_secret,
            redirect_uri=up_redirect_uri,
            auth_input=up_auto_auth_input,
        )
        if terr:
            st.warning(f"Upstox auto token fetch failed: {terr}")
        else:
            _set_token_field("upstox_access_token", token)
            st.session_state["upstox_access_token_pending"] = token
            st.session_state["upstox_token_saved_notice"] = "Upstox token auto-fetched from redirect and saved."
            st.session_state["upstox_last_auto_code"] = up_auto_code
            st.session_state["upstox_auth_input"] = ""
            st.session_state["upstox_last_token_response"] = raw
            try:
                qp = st.query_params
                for qk in ("code", "state"):
                    if qk in qp:
                        del qp[qk]
            except Exception:
                pass
            st.rerun()

    upc1, upc2, upc3 = st.columns(3)
    with upc1:
        if st.button("Generate Upstox Login URL"):
            uurl, uerr = upstox_generate_auth_url(
                api_key=up_api_key,
                redirect_uri=up_redirect_uri,
                state=up_state,
            )
            if uerr:
                st.error(f"Upstox login URL failed: {uerr}")
            else:
                st.session_state["upstox_login_url"] = uurl
                st.success("Upstox login URL generated.")
    with upc2:
        if st.button("Auto Fetch Access Token (Upstox)"):
            token, raw, terr = upstox_exchange_auth_code_for_token(
                api_key=up_api_key,
                api_secret=up_api_secret,
                redirect_uri=up_redirect_uri,
                auth_input=up_auth_input,
            )
            if terr:
                st.error(f"Upstox access token fetch failed: {terr}")
            else:
                _set_token_field("upstox_access_token", token)
                st.session_state["upstox_access_token_pending"] = token
                st.session_state["upstox_token_saved_notice"] = "Upstox access token fetched and saved."
                st.session_state["upstox_auth_input"] = ""
                st.session_state["upstox_last_token_response"] = raw
                st.rerun()
    with upc3:
        if st.button("Auto Resolve Instrument Key (Upstox)"):
            pred = _latest_pred_for_quote()
            key = ""
            err = ""
            if not pred:
                err = "Prediction not found. Pehle Generate Prediction run karo."
            else:
                key, err = upstox_resolve_option_instrument_key(
                    symbol=str(pred.get("symbol", symbol)),
                    option_type=str(pred.get("option_type", option_type)),
                    expiry=pred.get("selected_expiry"),
                    strike=pred.get("adjusted_strike"),
                )
            if err or not key:
                st.error(f"Upstox instrument resolve failed: {err or 'no match'}")
            else:
                _set_token_field("upstox_instrument_key", key)
                st.success(f"Instrument key saved: {key}")
                st.rerun()

    up_url = str(st.session_state.get("upstox_login_url", "") or "").strip()
    if up_url:
        st.markdown(f"[Open Upstox Login]({up_url})")
    if up_auto_auth_input:
        st.caption("Upstox code auto-detected from current URL query.")
    up_parsed_code = upstox_extract_auth_code(up_auth_input)
    if up_auth_input and up_parsed_code and up_parsed_code != up_auth_input:
        st.caption("Upstox code auto-detected from pasted redirect URL.")
    if st.button("Connect & Test LTP (Upstox)"):
        ltp, err = _try_upstox_ltp_auto()
        if err:
            st.error(f"Upstox connect failed: {err}")
            if "429" in str(err) or "rate limit" in str(err).lower() or "too many" in str(err).lower():
                st.caption(
                    "Upstox rate-limit hit. 10-20 sec rukkar retry karo, "
                    "ya temporary provider order `fyers,mstock,upstox,db` set karke load split karo."
                )
        else:
            st.session_state.broker_prices["upstox"] = ltp
            st.success(f"Upstox connected. LTP: {ltp:.2f}")

if st.button("⚡ Live Integrate (All Brokers)", type="primary"):
    connected = 0
    failed = []

    if ms_mode.startswith("Type A"):
        can_try_mstock = bool(ms_a_key and ms_a_token)
    elif ms_mode == "Type B":
        can_try_mstock = bool(ms_b_key and ms_b_jwt and ms_b_exchange_instrument)
    else:
        can_try_mstock = bool(ms_url)

    if can_try_mstock:
        ltp, err = _fetch_mstock_selected()
        if err:
            failed.append(f"mStock: {err}")
        else:
            st.session_state.broker_prices["mstock"] = ltp
            connected += 1

    if ze_api_key and ze_access_token:
        ltp, err = _try_zerodha_ltp_auto()
        if err:
            failed.append(f"Zerodha: {err}")
        else:
            st.session_state.broker_prices["zerodha"] = ltp
            connected += 1

    if fy_client_id and fy_access_token:
        ltp, err = _try_fyers_ltp_auto()
        if err:
            failed.append(f"Fyers: {err}")
        else:
            st.session_state.broker_prices["fyers"] = ltp
            connected += 1

    if up_access_token:
        ltp, err = _try_upstox_ltp_auto()
        if err:
            failed.append(f"Upstox: {err}")
        else:
            st.session_state.broker_prices["upstox"] = ltp
            connected += 1

    if connected > 0:
        st.success(f"Live integration complete. Connected brokers: {connected}")
    if failed:
        st.warning("Some brokers failed:\n" + "\n".join(failed[:3]))

def _refresh_connected_brokers() -> list[str]:
    failed = []
    if ms_mode.startswith("Type A"):
        can_try_mstock = bool(ms_a_key and ms_a_token)
    elif ms_mode == "Type B":
        can_try_mstock = bool(ms_b_key and ms_b_jwt and ms_b_exchange_instrument)
    else:
        can_try_mstock = bool(ms_url)

    if can_try_mstock:
        ltp, err = _fetch_mstock_selected()
        if err:
            failed.append(f"mStock: {err}")
        else:
            st.session_state.broker_prices["mstock"] = ltp

    if ze_api_key and ze_access_token:
        ltp, err = _try_zerodha_ltp_auto()
        if err:
            failed.append(f"Zerodha: {err}")
        else:
            st.session_state.broker_prices["zerodha"] = ltp

    if fy_client_id and fy_access_token:
        ltp, err = _try_fyers_ltp_auto()
        if err:
            failed.append(f"Fyers: {err}")
        else:
            st.session_state.broker_prices["fyers"] = ltp

    if up_access_token:
        ltp, err = _try_upstox_ltp_auto()
        if err:
            failed.append(f"Upstox: {err}")
        else:
            st.session_state.broker_prices["upstox"] = ltp
    st.session_state.last_live_sync_ts = time.time()
    _, src = _best_live_price_by_priority(0.0)
    st.session_state.active_entry_source = src
    return failed


def _db_latest_underlying(sym: str) -> float | None:
    try:
        conn = db.connect()
        row = conn.execute(
            """
            SELECT underlying_price
            FROM options_data
            WHERE symbol = ?
            ORDER BY date DESC
            LIMIT 1
            """,
            [sym],
        ).fetchone()
        conn.close()
        return float(row[0]) if row and row[0] is not None else None
    except Exception:
        return None


def _is_plausible_underlying(sym: str, px: float | int | None, db_ref: float | None = None) -> bool:
    try:
        if px is None:
            return False
        val = float(px)
        if val <= 0:
            return False
        lo, hi = UNDERLYING_ABS_BOUNDS.get(sym, (1.0, 1_000_000_000.0))
        if val < lo or val > hi:
            return False
        ref = float(db_ref) if db_ref not in (None, 0) else _db_latest_underlying(sym)
        if ref is not None and ref > 0:
            ratio = val / float(ref)
            # Reject obvious wrong tokens/quotes (e.g. 631 for NIFTY ~25k).
            if ratio < 0.60 or ratio > 1.40:
                return False
        return True
    except Exception:
        return False


def _fetch_underlying_with_priority(sym: str) -> tuple[float | None, str]:
    providers = st.session_state.get("provider_priority", ["fyers", "upstox", "mstock", "db"])
    for provider in providers:
        if provider == "mstock":
            if ms_mode.startswith("Type A") and ms_a_key and ms_a_token:
                cache_key = f"typea_underlying_token_{sym}"
                db_ref = _db_latest_underlying(sym)
                tok = st.session_state.mstock_tokens.get(cache_key, "")
                if tok:
                    live_u, uerr = fetch_mstock_ltp_typea(
                        api_key=ms_a_key,
                        access_token=ms_a_token,
                        exchange_token=tok,
                        exchange_segment="NSE",
                    )
                    if not uerr and isinstance(live_u, (int, float)) and _is_plausible_underlying(sym, live_u, db_ref):
                        return float(live_u), "MSTOCK"
                    _clear_token_field(cache_key)
                    tok = ""
                # Fast path: direct index alias works better than stale token caches.
                for alias in UNDERLYING_ALIASES.get(sym, [sym]):
                    live_u, uerr = fetch_mstock_ltp_typea(
                        api_key=ms_a_key,
                        access_token=ms_a_token,
                        exchange_token=alias,
                        exchange_segment="NSE",
                    )
                    if not uerr and isinstance(live_u, (int, float)) and _is_plausible_underlying(sym, live_u, db_ref):
                        return float(live_u), "MSTOCK"
                tok, terr = mstock_resolve_exchange_token(
                    api_key=ms_a_key,
                    access_token=ms_a_token,
                    exchange_segment="NSE",
                    symbol=sym,
                    option_type="",
                    strike=None,
                    expiry_date=None,
                    prefer_spot=True,
                )
                if not terr and tok:
                    _set_token_field(cache_key, tok)
                    live_u, uerr = fetch_mstock_ltp_typea(
                        api_key=ms_a_key,
                        access_token=ms_a_token,
                        exchange_token=tok,
                        exchange_segment="NSE",
                    )
                    if not uerr and isinstance(live_u, (int, float)) and _is_plausible_underlying(sym, live_u, db_ref):
                        return float(live_u), "MSTOCK"
                    _clear_token_field(cache_key)
        elif provider == "fyers":
            if fy_client_id and fy_access_token:
                live_u, uerr = fetch_fyers_ltp(
                    client_id=fy_client_id,
                    access_token=fy_access_token,
                    symbol=fyers_default_symbol(sym),
                    mode=_fyers_quote_mode(),
                )
                if not uerr and isinstance(live_u, (int, float)):
                    return float(live_u), "FYERS"
        elif provider == "upstox":
            if up_access_token:
                cache_key = f"upstox_underlying_key_{sym}"
                ikey = str(st.session_state.mstock_tokens.get(cache_key, "")).strip()
                if not ikey:
                    ikey, ierr = upstox_resolve_underlying_instrument_key(sym)
                    if not ierr and ikey:
                        _set_token_field(cache_key, ikey)
                if ikey:
                    live_u, uerr = fetch_upstox_ltp(
                        api_key=up_api_key,
                        access_token=up_access_token,
                        instrument_key=ikey,
                    )
                    if not uerr and isinstance(live_u, (int, float)):
                        return float(live_u), "UPSTOX"
        elif provider == "zerodha":
            if ze_api_key and ze_access_token:
                live_u, uerr = fetch_zerodha_ltp(
                    api_key=ze_api_key,
                    access_token=ze_access_token,
                    instrument=zerodha_default_instrument(sym),
                )
                if not uerr and isinstance(live_u, (int, float)):
                    return float(live_u), "ZERODHA"
        elif provider == "db":
            db_u = _db_latest_underlying(sym)
            if isinstance(db_u, (int, float)):
                return float(db_u), "DB"
    return None, "NONE"


def _signal_status_from_prediction(pred: dict | None) -> str:
    if not pred:
        return "NA"
    return "GO" if bool(pred.get("is_trade_allowed", False)) else "STOP"


def _predict_with_signal_fallback(eng: PredictionEngine, sym: str, side: str) -> tuple[dict | None, str, bool]:
    """
    Run predictor for one symbol-side with a wider lookback fallback.
    Fallback helps symbols that temporarily have no rows in default 60d window.
    """
    try:
        pred = eng.predict_auto(
            symbol=sym,
            option_type=side,
            use_optimized_settings=use_optimized_settings,
            atm_corr_profile=atm_corr_profile,
        )
        return pred, "", False
    except Exception as e:
        first_err = str(e)
        first_err_l = first_err.lower()
        fallback_needed = (
            "no data found" in first_err_l
            or "insufficient trading days" in first_err_l
            or "feature engineering failed" in first_err_l
        )
        if not fallback_needed:
            return None, first_err, False

        try:
            pred = eng.predict_auto(
                symbol=sym,
                option_type=side,
                lookback_days=365,
                use_optimized_settings=use_optimized_settings,
                atm_corr_profile=atm_corr_profile,
            )
            return pred, first_err, True
        except Exception as e2:
            return None, str(e2), False


def _refresh_signal_board_snapshot(target_symbols: list[str] | None = None) -> dict:
    universe = [str(s).strip().upper() for s in (target_symbols or scan_symbols) if str(s).strip()]
    if not universe:
        universe = [symbol]
    # Preserve input order but remove duplicates.
    seen: set[str] = set()
    ordered_universe = []
    for s in universe:
        if s not in seen:
            seen.add(s)
            ordered_universe.append(s)

    snapshot = {}
    errors: list[str] = []

    try:
        eng = PredictionEngine()
    except Exception as e:
        st.session_state.signal_board_errors = [f"engine_init: {e}"]
        return {}

    for sym in ordered_universe:
        per_side: dict[str, dict] = {}
        best_pred = None
        best_side = "NA"
        for side in ["CE", "PE"]:
            side_item = {
                "status": "NA",
                "confidence": 0.0,
                "trade": "NA",
                "strike": None,
                "expiry": None,
                "prediction": None,
                "error": "",
                "fallback_used": False,
                "fallback_reason": "",
            }
            try:
                pred, fallback_reason, used_fallback = _predict_with_signal_fallback(eng, sym, side)
                if not isinstance(pred, dict) or not pred:
                    raise RuntimeError(fallback_reason or "prediction_failed")
                conf_pct = float(pred.get("blast_probability", 0.0) or 0.0) * 100.0
                status = _signal_status_from_prediction(pred)
                side_item.update(
                    {
                        "status": status,
                        "confidence": conf_pct,
                        "trade": "ALLOWED" if status == "GO" else "AVOID",
                        "strike": pred.get("adjusted_strike"),
                        "expiry": pred.get("selected_expiry"),
                        "prediction": pred,
                        "fallback_used": bool(used_fallback),
                        "fallback_reason": str(fallback_reason or ""),
                    }
                )
                cand_allowed = bool(pred.get("is_trade_allowed", False))
                best_allowed = bool(best_pred.get("is_trade_allowed", False)) if best_pred else False
                cand_prob = float(pred.get("blast_probability", 0.0) or 0.0)
                best_prob = float(best_pred.get("blast_probability", 0.0) or 0.0) if best_pred else -1.0
                if (
                    best_pred is None
                    or (cand_allowed and not best_allowed)
                    or (cand_allowed == best_allowed and cand_prob > best_prob)
                ):
                    best_pred = pred
                    best_side = side
            except Exception as e:
                side_item["status"] = "ERROR"
                side_item["trade"] = "ERROR"
                side_item["error"] = str(e)
                errors.append(f"{sym} {side}: {e}")
            per_side[side] = side_item

        ltp_underlying, underlying_src = _fetch_underlying_with_priority(sym)
        if ltp_underlying is None:
            ltp_underlying = _db_latest_underlying(sym)
            underlying_src = "DB" if ltp_underlying is not None else "NA"

        best_status = _signal_status_from_prediction(best_pred)
        best_conf = float(best_pred.get("blast_probability", 0.0) or 0.0) * 100.0 if best_pred else 0.0

        snapshot[sym] = {
            "symbol": sym,
            "underlying": ltp_underlying,
            "underlying_src": underlying_src,
            "CE": per_side.get("CE", {}),
            "PE": per_side.get("PE", {}),
            "best_side": best_side,
            "best_status": best_status,
            "best_confidence": best_conf,
            "best_prediction": best_pred,
            "trade": "ALLOWED" if best_status == "GO" else ("AVOID" if best_status == "STOP" else "NA"),
        }

    st.session_state.signal_board_snapshot = snapshot
    st.session_state.signal_board_last_sync_ts = time.time()
    st.session_state.signal_board_errors = errors[:20]

    # Keep legacy confidence meter state in sync.
    out = {}
    for sym, item in snapshot.items():
        best_pred = item.get("best_prediction") or {}
        out[sym] = {
            "confidence": float(item.get("best_confidence", 0.0)),
            "side": item.get("best_side", "NA"),
            "underlying": item.get("underlying"),
            "underlying_src": item.get("underlying_src", "NA"),
            "trade": item.get("trade", "NA"),
            "strike": best_pred.get("adjusted_strike"),
            "expiry": best_pred.get("selected_expiry"),
        }
    st.session_state.confidence_snapshot = out
    return snapshot


def _refresh_confidence_snapshot() -> dict:
    _refresh_signal_board_snapshot()
    return st.session_state.get("confidence_snapshot", {})


def _refresh_latest_prediction_selected() -> dict:
    try:
        eng = PredictionEngine()
        pred = eng.predict_auto(
            symbol=symbol,
            option_type=option_type,
            use_optimized_settings=use_optimized_settings,
            atm_corr_profile=atm_corr_profile,
        )
        st.session_state.latest_prediction = pred
        return pred
    except Exception:
        return {}


def _calc_entry_price(pred: dict) -> float:
    px, src = _best_live_price_by_priority(float(pred.get("current_price", 0.0) or 0.0))
    st.session_state.active_entry_source = src
    return float(px or 0.0)


def _build_virtual_trade_fixed_capital(pred: dict, entry_price: float, capital: float = 200000.0) -> dict:
    vt = build_virtual_trade_from_prediction(pred, entry_price=entry_price)
    lot_size = max(1, int(vt.lot_size))
    per_lot_cost = max(1.0, float(entry_price) * lot_size)
    lots = max(1, int(float(capital) // per_lot_cost))
    vt.lots = lots
    vt.qty = lots * lot_size
    row = vt.as_dict()
    row["capital_used"] = round(float(capital), 2)
    row["selected_expiry"] = pred.get("selected_expiry")
    row["mode"] = "AUTO_ATM_SHIFT"
    row["contract_key"] = build_contract_key(
        symbol=str(pred.get("symbol", "")),
        option_type=str(pred.get("option_type", "")),
        expiry=pred.get("selected_expiry"),
        strike=pred.get("adjusted_strike"),
    )
    return row


def _activate_signal_from_board(sym: str, side: str) -> bool:
    board = st.session_state.get("signal_board_snapshot", {})
    item = (board.get(sym) or {}).get(side, {})
    pred = item.get("prediction")
    if not isinstance(pred, dict) or not pred:
        return False
    st.session_state.latest_prediction = pred
    st.session_state.selected_symbol = str(sym).upper()
    st.session_state.selected_option_type = str(side).upper()
    st.session_state.signal_board_selected_key = f"{sym}|{side}"
    return True


def _signal_chip_class(status: str) -> str:
    s = str(status or "").upper()
    if s == "GO":
        return "sig-go"
    if s == "STOP":
        return "sig-stop"
    if s == "ERROR":
        return "sig-err"
    return "sig-na"


def _is_nse_market_hours_now() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    mins = (now.hour * 60) + now.minute
    return (9 * 60 + 15) <= mins <= (15 * 60 + 35)


st.write("### 📡 Broker LTP Board")
sync1, sync2, sync3, sync4, sync5, sync6 = st.columns(6)
with sync1:
    if st.button("🔄 Refresh Live Prices"):
        _refresh_latest_prediction_selected()
        fails = _refresh_connected_brokers()
        if fails:
            st.warning("\n".join(fails[:3]))
with sync2:
    auto_live_sync = st.toggle(
        "Auto Live Sync",
        value=bool(st.session_state.get("auto_live_sync", True)),
        key="auto_live_sync",
        help="Tick updater without full page reload (fragment-based).",
    )
with sync3:
    live_sync_sec = st.slider(
        "Sync sec",
        min_value=1,
        max_value=20,
        value=int(st.session_state.get("live_sync_sec", 5)),
        step=1,
        key="live_sync_sec",
    )
with sync4:
    pred_sync_sec = st.slider(
        "Pred sync sec",
        min_value=15,
        max_value=300,
        value=int(st.session_state.get("pred_sync_sec", 90)),
        step=15,
        key="pred_sync_sec",
        help="Auto refresh interval for selected prediction and board sync.",
    )
with sync5:
    auto_signal_board_sync = st.toggle(
        "Auto Signal Board",
        value=bool(st.session_state.get("auto_signal_board_sync", True)),
        key="auto_signal_board_sync",
        help="Run CE/PE board sync automatically on prediction interval (Eco mode refreshes top-N symbols).",
    )
with sync6:
    cpu_eco_mode = st.toggle(
        "CPU Eco Mode",
        value=bool(st.session_state.get("cpu_eco_mode", True)),
        key="cpu_eco_mode",
        help="Lower CPU by slower off-hours refresh and capped auto board scan.",
    )

auto_board_max_symbols = st.slider(
    "Auto Board Symbols (Eco)",
    min_value=6,
    max_value=max(6, len(scan_symbols)),
    value=min(int(st.session_state.get("auto_board_max_symbols", 18)), max(6, len(scan_symbols))),
    step=1,
    key="auto_board_max_symbols",
    help="Auto mode refreshes only top N symbols. Manual batch button refreshes full universe.",
)

auto_virtual_enabled = st.toggle(
    "Auto Virtual Trade (Rs.2,00,000, ATM-shift aware)",
    value=bool(st.session_state.auto_virtual_enabled),
    help="Auto-create/rotate virtual trade on latest ATM contract when signal is allowed.",
)
st.session_state.auto_virtual_enabled = auto_virtual_enabled

if st.button("🧠 Run CE/PE Signal Board (Batch)", type="primary"):
    snapshot = _refresh_signal_board_snapshot()
    if snapshot:
        go_count = sum(1 for x in snapshot.values() if x.get("best_status") == "GO")
        stop_count = sum(1 for x in snapshot.values() if x.get("best_status") == "STOP")
        st.success(
            f"Signal board synced: {len(snapshot):,} symbols | GO={go_count:,} | STOP={stop_count:,}"
        )
    if st.session_state.get("signal_board_errors"):
        st.warning("Some symbols failed: " + " | ".join(st.session_state.signal_board_errors[:3]))

if st.button("⚡ Flash Fetch Prices"):
    _refresh_connected_brokers()


@st.experimental_fragment(run_every="3s")
def _live_ticker_fragment():
    auto_mode = bool(st.session_state.get("auto_live_sync", False))
    interval = int(st.session_state.get("live_sync_sec", 3))
    pred_interval = int(st.session_state.get("pred_sync_sec", 60))
    eco_mode = bool(st.session_state.get("cpu_eco_mode", True))
    board_max_symbols = max(1, int(st.session_state.get("auto_board_max_symbols", 18)))
    market_hours = _is_nse_market_hours_now()
    if eco_mode:
        if market_hours:
            interval = max(interval, 4)
            pred_interval = max(pred_interval, 60)
            board_interval = max(90, pred_interval)
        else:
            interval = max(interval, 10)
            pred_interval = max(pred_interval, 180)
            board_interval = max(240, pred_interval)
    else:
        board_interval = max(30, pred_interval)
    now_ts = time.time()
    if auto_mode and (time.time() - float(st.session_state.last_live_sync_ts or 0.0)) >= max(1, interval):
        latest_pred = st.session_state.latest_prediction or {}
        _refresh_connected_brokers()
        st.session_state.live_tick_counter = int(st.session_state.live_tick_counter or 0) + 1

        # Prediction refresh is intentionally slower than price ticks to avoid UI churn/log spam.
        if (now_ts - float(st.session_state.last_prediction_sync_ts or 0.0)) >= max(15, pred_interval):
            latest_pred = _refresh_latest_prediction_selected()
            st.session_state.last_prediction_sync_ts = now_ts

        # Full CE/PE board refresh is expensive; keep it optional and sparse.
        if bool(st.session_state.get("auto_signal_board_sync", False)):
            if (now_ts - float(st.session_state.last_conf_sync_ts or 0.0)) >= board_interval:
                target_symbols = list(scan_symbols)
                if eco_mode and board_max_symbols > 0:
                    n = len(target_symbols)
                    k = max(1, min(int(board_max_symbols), n))
                    cursor = int(st.session_state.get("signal_board_auto_cursor", 0) or 0) % max(1, n)
                    if k >= n:
                        target_symbols = target_symbols
                    else:
                        end = cursor + k
                        if end <= n:
                            target_symbols = target_symbols[cursor:end]
                        else:
                            target_symbols = target_symbols[cursor:] + target_symbols[: (end % n)]
                    st.session_state.signal_board_auto_cursor = (cursor + k) % max(1, n)
                _refresh_signal_board_snapshot(target_symbols=target_symbols)
                st.session_state.last_conf_sync_ts = now_ts

        if bool(st.session_state.get("auto_virtual_enabled", False)) and latest_pred and bool(latest_pred.get("is_trade_allowed", False)):
            contract_key = build_contract_key(
                symbol=str(latest_pred.get("symbol", "")),
                option_type=str(latest_pred.get("option_type", "")),
                expiry=latest_pred.get("selected_expiry"),
                strike=latest_pred.get("adjusted_strike"),
            )
            if contract_key != str(st.session_state.last_auto_trade_contract_key or ""):
                entry = _calc_entry_price(latest_pred)
                if entry > 0:
                    row = _build_virtual_trade_fixed_capital(latest_pred, entry_price=entry, capital=200000.0)
                    st.session_state.virtual_positions = [
                        p for p in st.session_state.virtual_positions if p.get("mode") != "AUTO_ATM_SHIFT"
                    ]
                    st.session_state.virtual_positions.append(row)
                    st.session_state.last_auto_trade_contract_key = contract_key

    pred = st.session_state.latest_prediction or {}
    contract_label = (
        f"{pred.get('symbol', symbol)} {pred.get('option_type', option_type)} "
        f"{int(float(pred.get('adjusted_strike', 0) or 0)) if pred else 'ATM'} "
        f"EXP {pred.get('selected_expiry', 'auto')}"
        if pred
        else f"{symbol} {option_type} (generate prediction for exact strike/expiry)"
    )
    st.caption(f"Current contract context: {contract_label}")
    t1, t2 = st.columns(2)
    with t1:
        st.caption(f"Tick updates: {int(st.session_state.live_tick_counter or 0)}")
    with t2:
        if st.session_state.last_live_sync_ts:
            st.caption(f"Last sync: {time.strftime('%H:%M:%S', time.localtime(float(st.session_state.last_live_sync_ts)))}")
        else:
            st.caption("Last sync: --")
    st.caption(
        f"Auto tick={int(interval)}s | "
        f"Prediction sync={int(pred_interval)}s | "
        f"Board sync={int(board_interval)}s | "
        f"Market={'OPEN' if market_hours else 'OFF-HOURS'} | "
        f"Eco={'ON' if eco_mode else 'OFF'}"
    )
    if eco_mode and bool(st.session_state.get("auto_signal_board_sync", False)):
        st.caption(f"Eco auto-board scope: {min(len(scan_symbols), board_max_symbols)} / {len(scan_symbols)} symbols")
    st.caption(f"Active entry source: {st.session_state.get('active_entry_source', 'NONE')}")
    broker_order = ["mstock", "fyers", "upstox", "zerodha"]
    ltp_cols = st.columns(len(broker_order))
    for idx, broker in enumerate(broker_order):
        ltp_val = st.session_state.broker_prices.get(broker)
        with ltp_cols[idx]:
            if ltp_val is None:
                st.metric(broker.title(), "Not Connected")
            else:
                st.metric(broker.title(), f"Rs.{ltp_val:.2f}", delta=contract_label)

    signal_board = st.session_state.get("signal_board_snapshot", {})
    if signal_board:
        st.write("### 🟩🟥 CE/PE Sync Signal Board")
        st.caption("Green = GO signal | Red = STOP signal | Click `Open` to load contract in main predictor panel.")

        shown_symbols = [s for s in scan_symbols if s in signal_board]
        if not shown_symbols:
            shown_symbols = list(signal_board.keys())

        align_mode = st.selectbox(
            "Board Align",
            [
                "Universe Order",
                "CE -> PE",
                "PE -> CE",
                "Confidence High -> Low",
                "Confidence Low -> High",
                "CE Confidence High -> Low",
                "PE Confidence High -> Low",
            ],
            key="signal_board_align_mode",
            help="Arrange board by side bias (CE/PE) or by confidence.",
        )

        def _align_rank(item: dict) -> int:
            side = str(item.get("best_side", "NA")).upper()
            if align_mode == "CE -> PE":
                return 0 if side == "CE" else (1 if side == "PE" else 2)
            if align_mode == "PE -> CE":
                return 0 if side == "PE" else (1 if side == "CE" else 2)
            return 0

        def _sort_key(sym_name: str):
            item = signal_board.get(sym_name, {})
            best_conf = float(item.get("best_confidence", 0.0) or 0.0)
            ce_conf = float((item.get("CE", {}) or {}).get("confidence", 0.0) or 0.0)
            pe_conf = float((item.get("PE", {}) or {}).get("confidence", 0.0) or 0.0)
            side_rank = _align_rank(item)
            if align_mode == "Confidence High -> Low":
                return (-best_conf, side_rank, sym_name)
            if align_mode == "Confidence Low -> High":
                return (best_conf, side_rank, sym_name)
            if align_mode == "CE Confidence High -> Low":
                return (-ce_conf, side_rank, sym_name)
            if align_mode == "PE Confidence High -> Low":
                return (-pe_conf, side_rank, sym_name)
            return (side_rank, sym_name)

        shown_symbols = sorted(shown_symbols, key=_sort_key)

        go_count = sum(1 for s in shown_symbols if (signal_board.get(s, {}).get("best_status") == "GO"))
        stop_count = sum(1 for s in shown_symbols if (signal_board.get(s, {}).get("best_status") == "STOP"))
        err_count = sum(
            1
            for s in shown_symbols
            if (
                signal_board.get(s, {}).get("CE", {}).get("status") == "ERROR"
                and signal_board.get(s, {}).get("PE", {}).get("status") == "ERROR"
            )
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Symbols", len(shown_symbols))
        m2.metric("GO", go_count)
        m3.metric("STOP", stop_count)
        m4.metric("Errors", err_count)

        ce_total = 0.0
        pe_total = 0.0
        ce_count = 0
        pe_count = 0
        ce_go = 0
        pe_go = 0
        for s in shown_symbols:
            item = signal_board.get(s, {}) or {}
            ce = item.get("CE", {}) or {}
            pe = item.get("PE", {}) or {}
            ce_conf = float(ce.get("confidence", 0.0) or 0.0)
            pe_conf = float(pe.get("confidence", 0.0) or 0.0)
            if ce_conf > 0:
                ce_total += ce_conf
                ce_count += 1
            if pe_conf > 0:
                pe_total += pe_conf
                pe_count += 1
            if str(ce.get("status", "")).upper() == "GO":
                ce_go += 1
            if str(pe.get("status", "")).upper() == "GO":
                pe_go += 1

        ratio_val = None
        ratio_txt = "N/A"
        if pe_total > 0:
            ratio_val = ce_total / pe_total
            ratio_txt = f"{ratio_val:.2f}x"
        elif ce_total > 0:
            ratio_txt = "INF"
        diff = ce_total - pe_total
        if abs(diff) < 1.0:
            live_bias = "BALANCED"
        else:
            live_bias = "CE" if diff > 0 else "PE"

        b1, b2, b3, b4, b5, b6 = st.columns(6)
        b1.metric("CE Total Conf", f"{ce_total:.1f}", delta=f"rows {ce_count}")
        b2.metric("PE Total Conf", f"{pe_total:.1f}", delta=f"rows {pe_count}")
        b3.metric("CE:PE Ratio", ratio_txt, delta=f"{ce_total:.1f}:{pe_total:.1f}")
        b4.metric("Live Bias", live_bias, delta=f"diff {diff:+.1f}")
        b5.metric("CE GO", ce_go)
        b6.metric("PE GO", pe_go)
        st.caption(
            "Live side totals from current board symbols. "
            "Ratio updates on every board refresh."
        )

        board_sync_ts = float(st.session_state.get("signal_board_last_sync_ts", 0.0) or 0.0)
        if board_sync_ts > 0:
            st.caption(
                f"Last board sync: {time.strftime('%H:%M:%S', time.localtime(board_sync_ts))} "
                f"| auto-sync={'ON' if st.session_state.get('auto_signal_board_sync') else 'OFF'}"
            )
        if st.session_state.get("signal_board_errors"):
            st.caption("Recent board errors: " + " | ".join(st.session_state.signal_board_errors[:2]))

        st.markdown(
            """
            <style>
            .sig-card {
                border: 1px solid rgba(127,127,127,0.25);
                border-radius: 10px;
                padding: 8px 8px 6px 8px;
                margin-bottom: 8px;
                min-height: 96px;
            }
            .sig-head {
                font-size: 0.78rem;
                font-weight: 700;
                margin-bottom: 6px;
            }
            .sig-chip {
                display: inline-block;
                border-radius: 6px;
                padding: 2px 6px;
                margin-right: 4px;
                margin-bottom: 4px;
                font-size: 0.68rem;
                font-weight: 700;
                color: #ffffff;
            }
            .sig-go { background: #15803d; }
            .sig-stop { background: #b91c1c; }
            .sig-err { background: #6b7280; }
            .sig-na { background: #334155; }
            .sig-meta {
                font-size: 0.66rem;
                color: #6b7280;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        per_row = 6
        for start in range(0, len(shown_symbols), per_row):
            row_syms = shown_symbols[start : start + per_row]
            ccols = st.columns(len(row_syms))
            for col, sym in zip(ccols, row_syms):
                item = signal_board.get(sym, {})
                ce = item.get("CE", {})
                pe = item.get("PE", {})
                best_side = str(item.get("best_side", "NA"))
                best_status = str(item.get("best_status", "NA"))
                und = item.get("underlying")
                und_src = item.get("underlying_src", "NA")
                ce_status = str(ce.get("status", "NA")).upper()
                pe_status = str(pe.get("status", "NA")).upper()
                ce_conf = float(ce.get("confidence", 0.0) or 0.0)
                pe_conf = float(pe.get("confidence", 0.0) or 0.0)
                ce_fb = bool(ce.get("fallback_used", False))
                pe_fb = bool(pe.get("fallback_used", False))
                with col:
                    st.markdown(
                        f"""
                        <div class="sig-card">
                          <div class="sig-head">{sym}</div>
                          <span class="sig-chip {_signal_chip_class(ce_status)}">CE {ce_status} {ce_conf:.0f}%{' FB' if ce_fb else ''}</span>
                          <span class="sig-chip {_signal_chip_class(pe_status)}">PE {pe_status} {pe_conf:.0f}%{' FB' if pe_fb else ''}</span>
                          <div class="sig-meta">Best: {best_side} {best_status}</div>
                          <div class="sig-meta">U: {"Rs." + format(float(und), ".2f") if und is not None else "N/A"} [{und_src}]</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    can_open = bool(item.get("best_prediction"))
                    if st.button(
                        f"Open {best_side}",
                        key=f"signal_open_{sym}",
                        use_container_width=True,
                        disabled=not can_open,
                    ):
                        if _activate_signal_from_board(sym, best_side):
                            st.rerun()

        sel_key = str(st.session_state.get("signal_board_selected_key", "") or "").strip()
        if "|" in sel_key:
            sel_sym, sel_side = sel_key.split("|", 1)
            sel_pred = ((signal_board.get(sel_sym) or {}).get(sel_side, {}) or {}).get("prediction")
            if isinstance(sel_pred, dict) and sel_pred:
                st.caption(
                    f"Selected: {sel_sym} {sel_side} | "
                    f"EXP {sel_pred.get('selected_expiry')} | "
                    f"Strike {sel_pred.get('adjusted_strike')} | "
                    f"Signal {'GO' if sel_pred.get('is_trade_allowed') else 'STOP'}"
                )

    if st.session_state.virtual_positions:
        st.write("### 🧾 Virtual Live Positions")
        pnl_live = []
        mtm_price, mtm_src = _best_live_price_by_priority(0.0)
        mtm_price = mtm_price if mtm_price > 0 else None
        if mtm_price is not None:
            st.caption(f"MTM source: {mtm_src}")
        for pos in st.session_state.virtual_positions:
            row = dict(pos)
            if mtm_price is not None:
                row["ltp"] = round(mtm_price, 2)
                row["mtm_pnl"] = round((mtm_price - pos["entry_price"]) * pos["qty"], 2)
            else:
                row["ltp"] = None
                row["mtm_pnl"] = None
            pnl_live.append(row)
        st.dataframe(pl.DataFrame(pnl_live).to_pandas(), use_container_width=True)


_live_ticker_fragment()

if st.button("🚀 Start Virtual Live Trade (Manual)", type="secondary"):
    pred = st.session_state.latest_prediction
    if not pred:
        st.error("Generate prediction first.")
    else:
        entry = _calc_entry_price(pred)
        if entry <= 0:
            st.error("No valid entry price found. Connect a broker or load valid market data.")
        else:
            row = _build_virtual_trade_fixed_capital(pred, entry_price=entry, capital=200000.0)
            row["mode"] = "MANUAL_200K"
            st.session_state.virtual_positions.append(row)
            st.success(
                f"Virtual trade started manually at Rs.{entry:.2f} | "
                f"{pred.get('symbol')} {pred.get('option_type')} {int(float(pred.get('adjusted_strike', 0) or 0))} "
                f"EXP {pred.get('selected_expiry')} | Capital: Rs.200000 | "
                f"Source: {st.session_state.get('active_entry_source', 'MODEL')}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# HISTORICAL DATA PREVIEW
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("📊 Historical Data")

with st.expander("☁️ Sync Upstox 15m (Quick)", expanded=False):
    h1, h2, h3 = st.columns(3)
    with h1:
        quick_backfill_default = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("backfill_days", 180))
        quick_backfill_default = max(1, min(365, quick_backfill_default))
        quick_backfill_days = st.number_input(
            "Backfill Days",
            min_value=1,
            max_value=365,
            value=quick_backfill_default,
            step=1,
            key="quick_sync_backfill",
        )
    with h2:
        quick_contracts = st.number_input(
            "Contracts/Run",
            min_value=1,
            max_value=200,
            value=min(200, int(UPSTOX_INTRADAY_SYNC_CONFIG.get("max_contracts_per_run", 32))),
            step=1,
            key="quick_sync_contracts",
        )
    with h3:
        quick_days_req_default = int(UPSTOX_INTRADAY_SYNC_CONFIG.get("days_per_request", 2))
        quick_days_req_default = max(1, min(30, quick_days_req_default))
        quick_days_req = st.number_input(
            "Days/Req",
            min_value=1,
            max_value=30,
            value=quick_days_req_default,
            step=1,
            key="quick_sync_days_req",
        )
    quick_symbols = st.text_input(
        "Symbols CSV (optional)",
        value=f"{symbol}",
        key="quick_sync_symbols",
        help="Example: NIFTY,BANKNIFTY,RELIANCE",
    )
    quick_provider = st.selectbox(
        "Provider",
        options=["upstox", "auto", "openchart"],
        index=0,
        key="quick_sync_provider",
        help="`auto` uses OpenChart fallback when Upstox chunk fails.",
    )
    if st.button("🚀 Run Upstox Sync (Quick)", key="run_quick_upstox_sync"):
        with st.spinner("Syncing Upstox intraday data..."):
            try:
                syms = [s.strip().upper() for s in str(quick_symbols or "").split(",") if s.strip()]
                summary = sync_upstox_intraday_15m(
                    backfill_days=int(quick_backfill_days),
                    interval="15minute",
                    days_per_request=int(quick_days_req),
                    max_contracts_per_run=int(quick_contracts),
                    sleep_sec=float(UPSTOX_INTRADAY_SYNC_CONFIG.get("sleep_sec", 0.35)),
                    symbols=syms,
                    prune_non_priority_intraday=False,
                    wipe_options_data=False,
                    data_provider=str(quick_provider),
                )
                sync_status = str(summary.get("sync_completion_status", "") or "").upper()
                summary_line = (
                    f"Sync done: provider={summary.get('data_provider_effective') or summary.get('data_provider_requested')} | "
                    f"api={summary.get('api_interval_used')}->{summary.get('aggregate_minutes')}m | "
                    f"contracts={summary.get('contracts_processed')} | rows+={summary.get('rows_inserted')} | "
                    f"total={summary.get('rows_total_intraday')}"
                )
                if sync_status == "SKIPPED_LOCK_HELD" or bool(summary.get("lock_skipped", False)):
                    lock_owner = str(summary.get("lock_owner", "") or "").strip()
                    owner_txt = f" | owner={lock_owner}" if lock_owner else ""
                    st.warning(f"Sync skipped: another intraday sync already running{owner_txt}. {summary_line}")
                elif sync_status in {"PENDING", "UNKNOWN"}:
                    pending_msg = str(summary.get("sync_pending_message", "") or "").strip()
                    msg_tail = f" ({pending_msg})" if pending_msg else ""
                    st.warning(f"{summary_line} | status={sync_status}{msg_tail}")
                else:
                    st.success(summary_line)
                days_target = summary.get("days_target")
                days_done = summary.get("days_completed_avg")
                days_left = summary.get("days_remaining_avg")
                days_pct = summary.get("days_progress_pct")
                if days_target is not None and days_done is not None and days_left is not None:
                    pct_txt = f"{float(days_pct):.2f}%" if days_pct is not None else "N/A"
                    st.caption(
                        f"15m progress(avg): done~{float(days_done):.1f}/{int(days_target)} day(s), "
                        f"pending~{float(days_left):.1f} day(s), progress={pct_txt}"
                    )
                pending_contracts = int(summary.get("pending_contracts", 0) or 0)
                if pending_contracts > 0:
                    st.warning(
                        f"Pending sync backlog: contracts={pending_contracts}, "
                        f"symbols={summary.get('pending_symbols', 0)}, "
                        f"max_pending_days={summary.get('max_pending_days', 0)}"
                    )
                else:
                    st.caption("Upstox sync status: COMPLETE (no active pending contracts).")
            except Exception as e:
                st.error(f"Upstox quick sync failed: {e}")

if st.button("📋 Load Recent Candles"):
    try:
        conn = db.connect()
        source_used = "EOD_BHAVCOPY"
        try:
            df = conn.execute(
                f"""
                WITH base AS (
                    SELECT
                        CAST(ts AS TIMESTAMP) AS ts,
                        CAST(date AS DATE) AS date,
                        UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                        CAST(strike AS DOUBLE) AS strike,
                        UPPER(TRIM(CAST(option_type AS VARCHAR))) AS option_type,
                        CAST(expiry_date AS DATE) AS expiry_date,
                        CAST(open AS DOUBLE) AS open,
                        CAST(high AS DOUBLE) AS high,
                        CAST(low AS DOUBLE) AS low,
                        CAST(close AS DOUBLE) AS close,
                        CAST(vol AS DOUBLE) AS vol,
                        CAST(oi AS DOUBLE) AS oi,
                        CAST(underlying_price AS DOUBLE) AS underlying_price
                    FROM {INTRADAY_TABLE_NAME}
                    WHERE UPPER(TRIM(CAST(symbol AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                      AND UPPER(TRIM(CAST(option_type AS VARCHAR))) = UPPER(TRIM(CAST(? AS VARCHAR)))
                ),
                ranked AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (
                            PARTITION BY date, symbol, strike, option_type, expiry_date
                            ORDER BY ts ASC
                        ) AS rn_open,
                        ROW_NUMBER() OVER (
                            PARTITION BY date, symbol, strike, option_type, expiry_date
                            ORDER BY ts DESC
                        ) AS rn_close
                    FROM base
                ),
                daily AS (
                    SELECT
                        date,
                        symbol,
                        strike,
                        option_type,
                        MAX(CASE WHEN rn_open = 1 THEN open END) AS open,
                        MAX(high) AS high,
                        MIN(low) AS low,
                        MAX(CASE WHEN rn_close = 1 THEN close END) AS close,
                        SUM(COALESCE(vol, 0.0)) AS vol,
                        MAX(COALESCE(oi, 0.0)) AS oi,
                        AVG(COALESCE(underlying_price, strike)) AS underlying_price
                    FROM ranked
                    GROUP BY date, symbol, strike, option_type, expiry_date
                )
                SELECT *
                FROM daily
                WHERE close > 0
                  AND high > low
                ORDER BY date DESC
                LIMIT 40
                """,
                [symbol, option_type],
            ).pl()
            if df.height > 0:
                source_used = "UPSTOX_INTRADAY_AGG"
            else:
                raise RuntimeError("intraday_empty")
        except Exception:
            df = conn.execute(
                """
                SELECT date, symbol, strike, option_type,
                       open, high, low, close, vol, oi,
                       underlying_price
                FROM   options_data
                WHERE  symbol      = ?
                AND    option_type = ?
                ORDER  BY date DESC
                LIMIT  40
                """,
                [symbol, option_type],
            ).pl()
            source_used = "EOD_BHAVCOPY"
        conn.close()

        if df.height == 0:
            st.warning(
                f"No historical data found for **{symbol} {option_type}**. "
                "Run Upstox sync or upload Bhavcopy files first."
            )
        else:
            st.success(
                f"✅ Loaded {df.height} recent candles for {symbol} {option_type} ({source_used})"
            )
            col1, col2, col3 = st.columns(3)
            col1.metric("Rows", int(df.height))
            col2.metric("From", str(df["date"].min()))
            col3.metric("To",   str(df["date"].max()))

            st.dataframe(
                df.sort("date", descending=True).head(30).to_pandas(),
                use_container_width=True,
            )

    except Exception as e:
        st.error(f"❌ Error loading data: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION SECTION
# ─────────────────────────────────────────────────────────────────────────────
st.write("---")
st.subheader("🔮 AI Prediction — Auto-Sync")

st.info("""
**How Auto-Sync Prediction Works:**
1. Auto-selects the latest expiry with >= 20 trading days of history
2. Fetches underlying price and computes ATM strike automatically
3. Fetches last 60 calendar days of full bucket-level data (no strike pre-filter)
4. Engineers 44 features per day across all ATM +/-5 strikes
5. Selects ATM bucket (0); adjusts to nearest available if ATM is missing
6. Filters by selected bucket + option type after feature engineering
7. Pads with first-row repetition if 10 <= days < 20 (sequence length)
8. Builds sequences (20 days x 44 features = 880)
9. Runs XGBoost models (gain, stop, direction, spike)
10. Applies institutional risk rules and recommends position size
""")


if st.button("🎯 Generate Auto-Sync Prediction", type="primary"):

    with st.spinner("🤖 Running institutional auto-sync prediction..."):
        try:
            engine = PredictionEngine()

            result = engine.predict_auto(
                symbol=symbol,
                option_type=option_type,
                use_optimized_settings=use_optimized_settings,
                atm_corr_profile=atm_corr_profile,
            )
            st.session_state.latest_prediction = result
            live_refresh_errors = _refresh_connected_brokers()
            live_premium = _calc_entry_price(result)
            model_premium = float(result.get("current_price", 0.0) or 0.0)
            effective_premium = float(live_premium if live_premium > 0 else model_premium)
            premium_source = str(st.session_state.get("active_entry_source", "MODEL")) if live_premium > 0 else "MODEL"
            target_gain_pct = float(result.get("target_gain_%", 0.0) or 0.0)
            stoploss_pct = float(result.get("stoploss_%", -15.0) or -15.0)
            is_trade_allowed = bool(result.get("is_trade_allowed", False))
            lot_size_live = max(1, int(result.get("lot_size", 1) or 1))
            if effective_premium > 0:
                target_price_live = float(effective_premium * (1.0 + target_gain_pct / 100.0))
                stop_price_live = float(effective_premium * (1.0 + stoploss_pct / 100.0))
                rec_lots_live = max(1, int(200000.0 // max(1.0, effective_premium * lot_size_live)))
                position_value_live = float(effective_premium * lot_size_live * rec_lots_live)
            else:
                target_price_live = 0.0
                stop_price_live = 0.0
                rec_lots_live = int(result.get("recommended_lots", 1) or 1)
                position_value_live = float(result.get("position_value", 0.0) or 0.0)
            if not is_trade_allowed:
                rec_lots_live = 0
                position_value_live = 0.0

            # ─────────────────────────────────────────────────────────────────
            # AUTO-SYNC RESOLUTION PANEL
            # ─────────────────────────────────────────────────────────────────
            st.success("✅ Prediction Generated — Auto-Sync Complete")
            st.caption(f"Prediction data source: {result.get('data_source_used', 'UNKNOWN')}")

            st.write("### 🔍 Auto-Sync Resolution")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Selected Expiry", result["selected_expiry"])

            with col2:
                st.metric("ATM Strike", f"Rs.{result['atm_strike']:.0f}")

            with col3:
                adj_tag = " (Adjusted)" if result["was_strike_adjusted"] else " (ATM)"
                st.metric(
                    "Strike Used",
                    f"Rs.{result['adjusted_strike']:.0f}{adj_tag}",
                )

            with col4:
                bucket     = result["moneyness_bucket"]
                bucket_str = f"ATM{bucket:+d}" if bucket != 0 else "ATM"
                pad_tag    = " + Padded" if result["was_padded"] else ""
                st.metric(
                    "Moneyness Bucket",
                    f"{bucket_str}{pad_tag}",
                    delta=f"{result['actual_days']} real trading days",
                )

            # Flags row
            flag1, flag2, flag3 = st.columns(3)
            with flag1:
                if result["was_strike_adjusted"]:
                    st.warning(
                        "⚠️ Strike adjusted — ATM bucket unavailable in data"
                    )
                else:
                    st.success("✅ ATM bucket resolved exactly")

            with flag2:
                if result["was_padded"]:
                    st.warning(
                        f"⚠️ Sequence padded — "
                        f"{result['actual_days']} real days < 20 (SEQ_LEN). "
                        f"Prediction is valid but based on partial history."
                    )
                else:
                    st.success(
                        f"✅ Full sequence — {result['actual_days']} trading days"
                    )

            with flag3:
                st.metric("Underlying", f"Rs.{result['underlying_price']:.2f}")

            st.write("---")

            # ─────────────────────────────────────────────────────────────────
            # KEY METRICS
            # ─────────────────────────────────────────────────────────────────
            st.write("### 📊 Key Metrics")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Risk Mode", result["risk_mode"])

            with col2:
                st.metric(
                    "Trade Signal",
                    "✅ ALLOWED" if is_trade_allowed else "❌ AVOID",
                    delta=None if is_trade_allowed else "No Trade Zone",
                )

            with col3:
                st.metric(
                    "Blast Probability",
                    f"{result['blast_probability'] * 100:.1f}%",
                )

            with col4:
                st.metric(
                    "Current Premium",
                    f"Rs.{effective_premium:.2f}",
                    delta=f"{premium_source}",
                )
                if model_premium > 0:
                    st.caption(f"Model premium: Rs.{model_premium:.2f}")
            if live_refresh_errors:
                st.caption("Live refresh warnings: " + " | ".join(live_refresh_errors[:2]))

            st.write("### 🔗 ATM Correlation Diagnostics")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("CE-PE Price Corr", f"{result.get('atm_ce_pe_price_corr', 0.0):+.3f}")
            c2.metric("CE-PE OBV Corr", f"{result.get('atm_ce_pe_obv_corr', 0.0):+.3f}")
            c3.metric("CE-PE EMA Corr", f"{result.get('atm_ce_pe_ema_corr', 0.0):+.3f}")
            c4.metric("Corr Obs", int(result.get("atm_corr_observations", 0)))
            corr_gate_text = "✅ PASS" if result.get("atm_corr_gate_pass", True) else "❌ FAIL"
            st.caption(
                f"ATM Corr Gate: {result.get('atm_corr_profile', 'off')} · {corr_gate_text} · "
                f"Optimized Settings: {result.get('use_optimized_settings', False)}"
            )

            # ─────────────────────────────────────────────────────────────────
            # MODEL PREDICTIONS
            # ─────────────────────────────────────────────────────────────────
            st.write("### 🎲 Model Predictions")

            col1, col2 = st.columns(2)

            if is_trade_allowed:
                with col1:
                    st.metric(
                        "Target Gain",
                        f"{target_gain_pct:+.2f}%",
                        delta=(
                            f"Rs.{target_price_live:.2f}"
                            if target_price_live > 0
                            else None
                        ),
                    )

                with col2:
                    st.metric(
                        "Stop Loss",
                        f"{stoploss_pct:+.2f}%",
                        delta=(f"Rs.{stop_price_live:.2f}" if stop_price_live > 0 else None),
                    )
            else:
                with col1:
                    st.metric("Target Gain", "BLOCKED", delta="No Trade Zone")
                with col2:
                    st.metric("Stop Loss", "BLOCKED", delta="No Trade Zone")
                st.caption(
                    f"Diagnostic only (execution blocked): target={target_gain_pct:+.2f}% | stop={stoploss_pct:+.2f}%"
                )

            # ─────────────────────────────────────────────────────────────────
            # POSITION SIZING
            # ─────────────────────────────────────────────────────────────────
            st.write("### 📦 Position Sizing")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Lot Size", lot_size_live)

            with col2:
                st.metric("Recommended Lots", rec_lots_live)

            with col3:
                st.metric(
                    "Position Value",
                    f"Rs.{position_value_live:,.0f}",
                )
            if is_trade_allowed:
                st.caption(f"Sizing based on live premium source: {premium_source}")
            else:
                st.caption("Execution blocked by risk gates (No Trade Zone).")

            # ─────────────────────────────────────────────────────────────────
            # FULL JSON
            # ─────────────────────────────────────────────────────────────────
            st.write("---")
            with st.expander("📋 Full Prediction Details (JSON)"):
                st.code(
                    _json.dumps(
                        {
                            k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in result.items()
                        },
                        indent=2,
                    ),
                    language="json",
                )

            # ─────────────────────────────────────────────────────────────────
            # TRADE RECOMMENDATION SUMMARY
            # ─────────────────────────────────────────────────────────────────
            if not result["is_trade_allowed"]:
                fail_reasons = list(result.get("auto_gate_reasons", [])) + list(result.get("atm_corr_gate_reasons", []))
                reasons_text = ", ".join(fail_reasons) if fail_reasons else "core model risk filters"
                st.error("""
                ### ⚠️ Trade Not Recommended

                The model's risk assessment indicates this trade should be avoided.

                **Possible Reasons:**
                - Low confidence (blast probability < 40%)
                - High stop loss (> 10%)
                - Unfavourable risk/reward ratio (< 1.5)
                """)
                st.caption(f"Gate Reasons: {reasons_text}")
            else:
                st.success(f"""
                ### ✅ Trade Recommendation

                Based on AI analysis, this trade meets institutional risk criteria:

                - **Expiry:** {result['selected_expiry']}
                - **Strike:** Rs.{result['adjusted_strike']:.0f} ({result['moneyness_label']})
                - **Confidence:** {result['blast_probability'] * 100:.1f}% ({result['risk_mode']})
                - **Expected Move:** {result['target_gain_%']:+.2f}%
                - **Risk Control:** {result['stoploss_%']:+.2f}% stop loss
                - **Capital:** Rs.{position_value_live:,.0f} ({rec_lots_live} lots @ {premium_source})
                """)

        # ─────────────────────────────────────────────────────────────────────
        # ERROR HANDLING
        # ─────────────────────────────────────────────────────────────────────
        except FileNotFoundError:
            st.error("""
            ### ❌ Model File Missing

            Could not load trained model. Please train the model first.
            """)

        except ValueError as e:
            st.error(f"""
            ### ❌ Prediction Error

            {e}

            **Common Causes:**
            - Insufficient historical data (need >= 10 real trading days after feature engineering)
            - No data for this option type in the selected moneyness bucket
            - Missing underlying_price values in the database
            - Expiry not yet in database — upload more Bhavcopy files
            """)

        except Exception as e:
            st.error(f"""
            ### ❌ Unexpected Error

            {e}
            """)
            with st.expander("🔍 Error Details"):
                st.code(traceback.format_exc())


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.write("---")
st.caption(
    "⚠️ Disclaimer: AI-powered prediction tool for educational purposes. "
    "Options trading involves substantial risk. Always conduct your own analysis."
)
