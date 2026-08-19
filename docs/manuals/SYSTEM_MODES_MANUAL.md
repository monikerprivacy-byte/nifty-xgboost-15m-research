# Shakti System Modes Manual

This document lists the major modes available across the project.

## 1) Compute and Hardware Modes

### 1.1 PyTorch backend mode
- CPU mode: always available.
- MPS mode (Apple GPU): available only if `torch.backends.mps.is_available()` is true.
- CUDA mode (NVIDIA): available only when CUDA build + NVIDIA stack exists.

Current check command:
```bash
./venv/bin/python - <<'PY'
import torch
print("cuda:", torch.cuda.is_available())
print("mps_built:", torch.backends.mps.is_built())
print("mps_available:", torch.backends.mps.is_available())
PY
```

### 1.2 XGBoost execution mode
- Current project runs XGBoost in CPU mode by default.
- Inference thread control exists via `PREDICT_N_JOBS`.
- No active XGBoost GPU params are configured in training config.

References:
- `predictor.py` (`_predict_n_jobs`, `model.set_params(n_jobs=...)`)
- `settings.py` (`XGB_TRAINING_CONFIG["xgb_params"]`)

## 2) Universe and Data Modes

### 2.1 Symbol universe mode
Source: `settings.py`
- `ALL_FNO`: all CE/PE symbols from DB/Bhavcopy.
- `CUSTOM_LIST`: only `CUSTOM_SYMBOL_UNIVERSE`.

### 2.2 Trading mode (feature prep)
Source: `settings.py`
- `TRADING_MODE = "INTRADAY"` or `TRADING_MODE = "WEEKLY"`
- Affects rolling windows and minimum expiry rows.

### 2.3 Retrain profile mode
Source: `settings.py`, `pages/training_lab.py`
- `FULL_HISTORY`
- `LAST_365D`
- `LAST_180D (Recommended)`
- `LAST_120D`
- `LAST_90D (Aggressive Drift Control)`

## 3) Strategy and Prediction Modes

### 3.1 Strategy mode
Source: `SMART_STRATEGY_CONFIG["mode"]`, `MODE_STRATEGY_PROFILES`
- `SCALPER`
- `INTRADAY`
- `SWING`

### 3.2 Threshold mode
Source: `SMART_STRATEGY_CONFIG["threshold_mode"]`
- `PERCENTILE`
- `ADAPTIVE`
- `FIXED`

### 3.3 Adaptive spike method
Source: `SMART_STRATEGY_CONFIG["adaptive_spike_method"]`
- `PERCENTILE`
- `VOLATILITY`

### 3.4 Optimized gates mode
Source: `SMART_STRATEGY_CONFIG["use_optimized_settings"]`, `predictor.py`
- `true`: strict auto-entry optimization gates enabled.
- `false`: strict auto-entry optimization gates disabled.

### 3.5 ATM correlation gate profile
Source: `ATM_CORRELATION_GATE_CONFIG["profiles"]`
- `off`
- `balanced`
- `strict`

### 3.6 Model risk output mode
Source: `predictor.py`
- `LOW_RISK`
- `MEDIUM_RISK`
- `HIGH_RISK`

## 4) Live Gateway Modes

Source: `live_gateway.py` + `data/live_gateway_config.json`

### 4.1 Auto trade mode
- `auto_trade_enabled = true/false`

### 4.2 Visibility mode
- `show_allowed_only = true/false`
- `true`: only ALLOWED rows (plus open positions) shown in live board snapshot.

### 4.3 Relaxed signal mode
- `live_relaxed_signals = true/false`
- `true`: allows soft-gate relaxation in live loop for more entries.

### 4.4 Entry quote safety mode
- `require_live_price_for_entry = true/false`
- `entry_max_quote_age_sec`: freshness gate.

### 4.5 Exit-on-fallback mode
- `exit_on_fallback_quotes = true/false`
- `false`: fallback quotes do not drive hard exit decisions.

### 4.6 Live sync filter mode
- `live_sync_filter_enabled = true/false`
- If enabled, entry requires live tick/move checks for contract + underlying.

### 4.7 Position management mode
- `ai_position_manager.enabled = true/false`
- Controls breakeven/trailing/target extension automation.

## 5) Trading Desk UI Modes

Source: `pages/3_Intradsay_Option_Desk.py`

### 5.1 Broker API mode (mStock)
- `Type A (Recommended)`
- `Type B`
- `Custom URL`

### 5.2 ATM correlation UI mode
- `off`
- `balanced`
- `strict`

### 5.3 Signal board alignment mode
- `Universe Order`
- `CE -> PE`
- `PE -> CE`
- `Confidence High -> Low`
- `Confidence Low -> High`
- `CE Confidence High -> Low`
- `PE Confidence High -> Low`

### 5.4 Virtual trade initiation mode
- `AUTO_ATM_SHIFT` (auto-virtual from allowed signals in desk flow)
- `MANUAL_200K` (manual virtual start button)

## 6) Live Panel Alignment Modes

Source: `web/live_panel.html`
- Side align:
  - `Default`
  - `CE -> PE`
  - `PE -> CE`
- Confidence align:
  - `Default`
  - `High -> Low`
  - `Low -> High`

## 7) Professional Training/Backtest Engine Modes

Source: `run_professional_training.py`
- Engine mode:
  - `v4.0 (Intraday mode + Full features)` when v4 available.
  - `v3.0 (Legacy mode)` fallback.
- Backtest operational mode:
  - `intraday_mode = true`
  - Same-day exit controls: entry cutoff + EOD forced exit.
