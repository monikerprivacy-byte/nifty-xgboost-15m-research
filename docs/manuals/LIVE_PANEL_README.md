# Live Gateway (Zerodha-style Auto Panel)

This adds a non-Streamlit live dashboard with tick updates and auto virtual trading.

## What it does
- Tick-by-tick WebSocket updates (1s loop).
- Multi-index live board: `NIFTY`, `BANKNIFTY`, `FINNIFTY`, `MIDCPNIFTY`.
- Auto signal refresh via `PredictionEngine`.
- Auto virtual trade with fixed capital `Rs.200000`.
- Auto entry/exit rules:
  - Entry when signal is `ALLOWED`
  - Exit on `TARGET_HIT`, `STOP_HIT`, `SIGNAL_FLIP`, `ATM_SHIFT`

## Files
- `live_gateway.py` - FastAPI + WebSocket engine
- `web/live_panel.html` - Zerodha-style web panel
- `data/live_gateway_config.json` - persisted API/runtime config (auto-created)

## Install deps
Add and install:
- `fastapi`
- `uvicorn`

Example:
```bash
./venv/bin/pip install fastapi uvicorn
```

## Run
```bash
./venv/bin/uvicorn live_gateway:app --host 0.0.0.0 --port 8088 --reload
```
Open: `http://127.0.0.1:8088`

## Use (Noob-friendly)
1. Open panel.
2. Paste mStock Type-A `API Key` and `Access Token` in top bar.
3. Click `Save API`.
4. Auto trading is ON by default (toggle with `Toggle Auto`).
5. Watch:
   - Live index board
   - Open virtual positions
   - Closed trades with reason/PnL

## Notes
- For live option premium fetch, gateway resolves contract tokens from scrip master.
- If token resolution fails, it falls back to model current premium for continuity.
- This is virtual trading only (no real order placement).
