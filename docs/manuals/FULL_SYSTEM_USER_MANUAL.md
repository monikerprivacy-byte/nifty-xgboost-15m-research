# Shakti Full User Manual (Streamlit + Live Auto Trader)

Last updated: 2026-02-18

This document explains:
- har Streamlit page ka core feature
- har important button press karne par backend me kya hota hai
- training ka exact behavior (XGBoost rounds, early stopping, underfit guard)
- live prediction aur live auto trader ka full execution flow
- common issues ka reason-only troubleshooting

---

## 1) Quick Start

### 1.1 Run Streamlit app
```bash
cd "/Volumes/Untitled/shakti xgboost with 15m"
./venv/bin/streamlit run app.py
```

### 1.2 Run Live Auto Trader panel
```bash
cd "/Volumes/Untitled/shakti xgboost with 15m"
./run_live_gateway.sh
```
Open: `http://127.0.0.1:8088`

---

## 2) End-to-End System Architecture

1. Bhavcopy CSV ingest hota hai `Data Command Center` se.
2. Data clean/sanitize hokar DuckDB table `options_data` me insert hota hai.
3. `AI Training Lab` me 4 XGBoost models train hote hain:
   - gain regressor
   - stop regressor
   - direction classifier
   - spike classifier
4. Model artifacts save hote hain `models/` me (`gain_model.json`, `stop_model.json`, `direction_model.json`, `spike_model.json`, `scaler.pkl`, `feature_columns.pkl`, `xgb_meta.json`).
5. `PredictionEngine.predict_auto()` runtime me latest contract context resolve karta hai (expiry, ATM, strike shift), inference run karta hai, risk gates apply karta hai.
6. `Pro Trading Desk` aur `LiveGateway` dono same prediction core use karte hain.
7. Live trader market/API quotes ke saath signal combine karke virtual entry/exit execute karta hai.

---

## 3) Symbol Universe and F&O Scope

Current config (`settings.py`):
- `SYMBOL_UNIVERSE_MODE = "CUSTOM_LIST"`
- `CUSTOM_SYMBOL_UNIVERSE = INDEX_SYMBOLS + NIFTY50_SYMBOLS`
- `INDEX_SYMBOLS = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"]`

Meaning:
- system me index options + Nifty50 FNO symbols target kiye ja rahe hain
- symbol list runtime me `resolve_symbol_universe()` se load hoti hai
- DB me CE/PE rows available hone par pages me automatically symbol appear hota hai

---

## 4) Streamlit Pages - Complete Manual

## 4.1 Home (`app.py`)

Purpose:
- landing dashboard + navigation
- operational logic yahan minimal hai

Core output:
- system/model/db status cards
- sidebar se multipage navigation

---

## 4.2 Data Command Center (`pages/data_center.py`)

Purpose:
- Bhavcopy upload, auto download, sanitize, DB insert, DB health.

### A) Sidebar: Database Health

Button: `Check Health`
- Calls `db.get_health_report()`
- Shows:
  - health score
  - total rows
  - zero OHLC rows
  - duplicate rows
  - deep OTM violations
  - invalid volume/OI rows
  - far expiry rows

Button: `Run Sanitization` -> `CONFIRM SANITIZATION`
- Calls `db.sanitize_existing_data(profile=...)`
- Deletes dirty rows from existing DB.
- Profiles:
  - `strict`: price/OHLC/vol/OI/deep OTM/far expiry/small expiry groups + duplicates
  - `relaxed_backfill`: strict filters me se aggressive rules skip, compatibility-friendly cleanup

### B) Ingestion Mode

`Relaxed Backfill (Recommended)`:
- old/new bhavcopy compatibility
- strict reject rules ko soft karta hai

`Strict Quality`:
- full sanitization filters

### C) Auto Bhavcopy Update Buttons

`Auto Update Today`
- updater `update_today()`

`Auto Update Last N Days`
- updater `update_last_n_days(n)`

`Auto Update Date Range`
- loop date-wise `update_date(...)` weekdays only

`Sync New Data (from DB latest date)`
- incremental `update_since_last_db(max_days=45)`

### D) Manual Upload Flow

`Upload NSE Bhavcopy CSV files`:
- CSV read
- column mapping (`ColumnMapper`)
- `BhavcopyProcessor.process()`:
  - date parse
  - expiry processing
  - minutes_to_expiry
  - underlying repair fallback
  - sanitization

Button: `Confirm Upload to Database`
- calls `db.insert_data(...)`
- `purge_existing_scope=True` means incoming date/symbol scope ke old rows pehle purge hote hain, then sanitized rows insert.

Important:
- sanitization ke baad rows same rehna possible hai agar rejectable rows nahi the.

---

## 4.3 AI Training Lab (`pages/training_lab.py`)

Purpose:
- XGBoost training controls + diagnostics + metadata view.

### Training Controls

- `Sequence Length` (default from config, usually 20)
- `Forward Window` (default 5)
- `Test Split %` (default 20% test)
- `Data Window Profile`:
  - `FULL_HISTORY`
  - `LAST_365D`
  - `LAST_180D (Recommended)`
  - `LAST_120D`
  - `LAST_90D (Aggressive Drift Control)`
- `Delete old model files before training`

### Training Buttons and Exact Action

Button: `Start Training`
- Runs `_run_training(selected_profile, delete_old_models)`
- If delete_old enabled:
  - existing model files remove from `XGB_MODEL_PATHS`
- Creates `XGBTrainer(seq_len, forward_window, test_size)`
- Calls:
  - `trainer.train(min_date=profile_start_date, max_date=None, retrain_profile=selected_profile)`

Button: `Hard Reset + Train Best`
- Force profile: `LAST_180D (Recommended)` (if available)
- Always removes old model files
- Fresh retrain run

### Training Internals (Important)

There is no epoch concept here. XGBoost uses boosting rounds.

Default config (`settings.py`):
- regressor `n_estimators = 1200`
- classifier `n_estimators = 1600`
- `early_stopping_rounds = 120`
- `min_best_iteration = 30`
- model override: `stop` min best iteration 20

Warning you saw:
`underfit guard triggered: best_iter=19 < min_best_iteration=30`

Meaning:
- model ka best iteration bahut early stop hua (underfit risk)
- pipeline automatically retrains on `train+val` without early stopping (with guard logic)
- this is protection behavior, not crash.

### Output Panels

Page shows:
- model metrics (RMSE/MAE/accuracy)
- training diagnostics JSON
- adaptive spike threshold
- feature importances
- strategy recommendations

---

## 4.4 Smart Strategy Panel (`pages/4_Smart_Strategy.py`, `smart_strategy_panel.py`)

Purpose:
- runtime strategy knobs jo predictor/training behavior influence karte hain.

### Key Controls

- `Trading Strategy`: SCALPER / INTRADAY / SWING
- `Threshold Mode`: ADAPTIVE / PERCENTILE / FIXED
- `Adaptive Spike Method`: VOLATILITY / PERCENTILE
- `Volatility Multiplier`: spike sensitivity
- `Use Optimized Settings`
- `ATM Corr Profile`: off / balanced / strict
- `Enable Trailing Stop` + buffer
- `Enable Partial Profit Booking`
- `Max Daily Trades`

Button: `Save Configuration`
- Session config update hoti hai
- note:
  - new predictions me immediately effect
  - threshold-related training effects next retrain me reflect hote hain

---

## 4.5 Intraday Optimizer (`pages/5_Intraday_Optimizer.py`, `intraday_optimizer.py`)

Purpose:
- intraday fast-move filters optimize karna, then best config save karna.

### Lock-safe behavior

Agar DB lock hai:
- optimizer read-only mode me chala jata hai
- uploads disable hoti hain
- page warning deta hai

### Upload

`Upload 1m/5m CSV`
- required core columns normalize karta hai
- clean rows ko `intraday_options_data` me insert karta hai

### Optimization Controls

- Presets: Aggressive / Balanced / Safe
- Data source:
  - Uploaded Intraday
  - EOD Proxy
- Auto fallback to EOD Proxy
- Target Move %
- Max Hold (minutes)
- Lookback Days
- Min Samples / Spec
- Forward Sessions (EOD mode)
- Exclude day-after-expiry

Button: `Run Intraday Optimization`
- `optimize_for_fast_move(...)` ya `optimize_from_eod_options(...)`
- best config auto-save: `models/intraday_optimizer_config.json`

Button: `Train On Best + Run Quick Predict`
- best config ke forward horizon se quick trainer run
- then `PredictionEngine.predict_auto(...)` quick output

---

## 4.6 Intradsay Option Desk (`pages/3_Intradsay_Option_Desk.py`)

Purpose:
- manual + semi-auto live prediction desk
- broker integrations
- CE/PE signal board
- virtual live positions

### Sidebar

- Underlying Symbol
- Option Type CE/PE
- Signal Board Universe (default up to 54 symbols)
- `Use Optimized Settings`
- `ATM Corr Gate` profile

### Live Integration Section

`Price Source Order`:
- fallback order set karta hai (`fyers,upstox,mstock,db` etc).

Broker tabs:
- mStock (Type A / Type B / Custom URL)
- Zerodha
- Fyers
- Upstox

Key actions:
- `Connect & Test LTP` per broker
- Fyers:
  - login URL generate
  - auth code parse
  - access token fetch/save
- Upstox:
  - login URL generate
  - auth code parse
  - token fetch/save
  - option instrument auto resolve

Button: `Live Integrate (All Brokers)`
- available brokers sequentially test/update
- success and fail summary

### Broker LTP Board Controls

- `Refresh Live Prices`: selected prediction + connected broker refresh
- `Auto Live Sync` toggle
- `Sync sec` (price tick interval)
- `Pred sync sec` (prediction refresh interval)
- `Auto Signal Board` toggle
- `Auto Virtual Trade (Rs.2,00,000...)` toggle
- `Run CE/PE Signal Board (Batch)`: full board prediction snapshot
- `Flash Fetch Prices`: fast broker fetch only

### Fragment Loop Behavior

Internal fragment runs every 2s, then:
- live quotes refresh based on `Sync sec`
- prediction refresh based on `Pred sync sec`
- optional full signal board refresh
- if auto virtual enabled and allowed signal and contract changed:
  - opens/replaces auto virtual position

### CE/PE Sync Signal Board

Shows per symbol:
- CE status, PE status
- confidence
- best side
- underlying and source
- switch/fallback markers

Board align options:
- universe order
- CE->PE
- PE->CE
- confidence sort modes

`Open <side>`:
- that symbol/side prediction main panel me load karta hai.

### Virtual Trading

Button: `Start Virtual Live Trade (Manual)`
- latest prediction se fixed capital 200k virtual position create

Open positions table:
- MTM broker live source ke basis par update hota hai

### Historical Data

Button: `Load Recent Candles`
- selected symbol + option_type ke latest 40 candles fetch/show

### Prediction Button

Button: `Generate Auto-Sync Prediction`
- calls `PredictionEngine.predict_auto(...)`
- then broker refresh + live premium derive
- result cards:
  - expiry
  - ATM strike
  - strike used
  - bucket
  - blast probability
  - target/stop
  - lot sizing
  - gate pass/fail reasons
  - ATM correlation diagnostics

---

## 4.7 Analytics Dashboard (`pages/analytics.py`)

Modes:
- `Combined Market Flow`
- `Single Contract Deep Dive`

### Combined Mode

Controls:
- symbols multiselect
- lookback days
- smoothing window

Button: `Load Combined Flow`
- CE/PE aggregated trend charts
- CE-PE premium spread, net OI flow, net volume flow
- latest symbol snapshot table

### Single Contract Mode

Controls:
- symbol
- strike
- type CE/PE
- candles limit

Button: `Load Contract`
- contract candles table
- close chart
- OI and volume charts

---

## 5) Prediction Logic (Core)

`PredictionEngine.predict_auto()` summary:

1. Models/scaler load.
2. symbol+side data fetch (lookback default 60d, sparse fallback logic).
3. Bucket selection:
   - ATM preferred if basic sanity pass
   - else highest spike_score bucket
4. latest market snapshot resolve:
   - latest trade date
   - nearest expiry
   - ATM strike + adjusted strike
   - current premium
   - vol rank and oi rank
5. Core thresholds check:
   - direction >= threshold
   - spike >= threshold
   - score >= threshold
   - gain >= min_gain
   - rr_ratio >= min rr
   - stop abs <= max stop
6. Optional auto-quality gates (optimized settings):
   - DTE window
   - moneyness distance
   - premium zone
   - vol rank
   - OI rank
   - day-after-expiry block
7. ATM correlation gate (off/balanced/strict).
8. final `is_trade_allowed = core && auto_quality && atm_corr`.
9. returns full dict used by Trading Desk and Live Gateway.

---

## 6) Live Auto Trader (FastAPI + Web Panel)

Files:
- backend: `live_gateway.py`
- UI: `web/live_panel.html`

### Loop timing model

Main loop ~ every 1 sec:
1. token sync
2. underlying refresh
3. contract refresh
4. open-from-market-snapshot attempt
5. open position LTP refresh
6. prediction cycle trigger (on `pred_sync_sec`)

Prediction cycle:
- batched symbols (`prediction_batch_size`)
- per-symbol timeout (`prediction_call_timeout_sec`)
- timeout error logs like:
  - `step_prediction_symbol:SYMBOL:Timeout(12.0s)`

### Default runtime settings (important)

From `LiveGateway.__init__`:
- `auto_trade_enabled = True`
- `pred_sync_sec = 60`
- `prediction_batch_size = 10`
- `prediction_call_timeout_sec = 12.0`
- `prediction_cold_sync_sec = 300`
- `prediction_hot_confidence_pct = 80.0`
- `quote_call_timeout_sec = 1.2`
- `quote_bootstrap_timeout_sec = 4.5`
- `show_allowed_only = True`
- `min_signal_confidence_pct = 0.0`
- `require_live_price_for_entry = True`
- `entry_max_quote_age_sec = 8`
- `max_open_positions = 8`
- `strike_switch_min_delta_pct = 0.6`
- `reentry_cooldown_after_stop_sec = 75`

### Entry conditions (auto trade)

Position open tabhi:
1. signal exists and `is_trade_allowed = true`
2. max open positions limit pass
3. re-entry block pass
4. quote live + fresh (if required)
5. live-sync filter pass
6. side conflict check pass

### Exit conditions

Open position close on:
- `TARGET_HIT`
- `STOP_HIT`
- `CONFIDENCE_REVERSAL`
- `SIGNAL_FLIP`
- `ATM_SHIFT`

### Why board me ALLOWED symbol kabhi disappear hota hai

Possible reasons:
- `show_allowed_only=true` and signal next cycle `AVOID`
- `min_signal_confidence_pct` gate
- symbol prediction timeout/cooldown
- stale/non-live quote path

### Why `MSTOCK_DB_FALLBACK` / `DB_FALLBACK` dikhta hai

When live quote for that contract/provider fail ya timeout:
- system fallback price use karta hai (DB close or signal fallback)
- board me source fallback show hota hai

---

## 7) Web Panel Buttons - Exact Actions

`Save API`
- POST `/api/config`:
  - provider priority
  - broker creds/maps
  - timeout and strike switching settings

`mStock AI Preset`
- pre-tuned config push karta hai (`pred_sync_sec=5`, `underlying_sync_sec=1`, etc)

`Toggle Auto`
- `auto_trade_enabled` true/false flip

`Clear Open`
- `/api/control` -> `clear_positions`

`Clear Errors`
- `/api/control` -> `clear_errors`

`Clear Logs`
- `/api/control` -> `clear_persisted_logs` (closed trades + learning logs clear)

---

## 8) DB Lock and Concurrency Manual

Error example:
`Could not set lock on file ... Conflicting lock is held ...`

Reason:
- DuckDB single-writer behavior
- ek process write mode me DB hold kar raha hota hai

Where seen:
- Streamlit pages
- intraday optimizer
- database manager

System behavior:
- some modules read-only fallback me shift kar dete hain
- uploads/writes disable ho jati hain

Fix flow:
1. lock-holder process identify karo
2. unnecessary writer process stop karo
3. page refresh/restart

---

## 9) Training/Evaluation FAQ

### Q1. "Epochs kitne hain?"
- XGBoost training me epoch term use nahi hota.
- Boosting rounds used hote hain (`n_estimators` + early stopping).

### Q2. Default best rounds kya hain?
- fixed best rounds nahi; dataset pe depend karta hai.
- diagnostics me `best_iteration` model-wise show hota hai.

### Q3. Underfit warning ka matlab?
- model too early stop hua.
- guard retrain run karta hai to recover.

---

## 10) Operational Best Practice (No Core Logic Change)

1. Data ingest ke baad health check zarur run karo.
2. Daily retrain profile: `LAST_180D (Recommended)`.
3. Live mode me pehle broker `Connect & Test` verify karo.
4. `provider_priority` me live APIs first rakho, `db` last.
5. Agar noise zyada ho:
   - `show_allowed_only=true`
   - `min_signal_confidence_pct` set karo (e.g. 80)
6. CPU high ho to:
   - `prediction_batch_size` reduce
   - `pred_sync_sec` increase
   - `PREDICT_N_JOBS=1` keep

---

## 11) Core Files Reference

- Streamlit Home: `app.py`
- Data Center: `pages/data_center.py`
- Training Lab: `pages/training_lab.py`
- Trading Desk: `pages/3_Intradsay_Option_Desk.py`
- Smart Strategy: `pages/4_Smart_Strategy.py`, `smart_strategy_panel.py`
- Intraday Optimizer: `pages/5_Intraday_Optimizer.py`, `intraday_optimizer.py`
- Analytics: `pages/analytics.py`
- Predictor: `predictor.py`
- Trainer: `trainer.py`
- Live Gateway backend: `live_gateway.py`
- Live panel frontend: `web/live_panel.html`
- Core config: `settings.py`
