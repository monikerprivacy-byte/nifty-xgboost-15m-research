# Shakti Live Auto Trader Manual

## 1) System ka core flow
1. Gateway har second loop chalata hai.
2. Underlying live/API price update hota hai.
3. Contract (selected CE/PE strike) live/API price update hota hai.
4. Predictor cycle me symbols scan hote hain aur `ALLOWED/AVOID` banta hai.
5. Entry sirf tab hoti hai jab predictor + live-sync + risk checks pass hon.
6. Position open hone ke baad AI stop/target/trailing manage karta hai.
7. Exit reason ke saath trade close hota hai aur learning CSV me row append hoti hai.

## 2) Trade kab lega (current smart conditions)
Trade open tabhi hoga jab:
1. `auto_trade_enabled=true`
2. Signal `trade=ALLOWED`
3. Max open positions limit hit na ho (`max_open_positions`)
4. Re-entry cooldown active na ho
5. Entry quote live ho (`*_LIVE`) aur stale na ho (`entry_max_quote_age_sec`)
6. Live-sync filter pass ho:
   - contract live ticks enough
   - contract move % minimum
   - underlying ticks enough
   - CE/PE side ke hisaab se underlying direction align

## 3) Exit kaise hota hai
Open position par exit ye reasons se hota hai:
1. `TARGET_HIT`
2. `STOP_HIT`
3. `SIGNAL_FLIP` (opposite side stronger)
4. `ATM_SHIFT` (selected contract change)

Note: `exit_on_fallback_quotes=false` hone par fallback quote pe hard exit logic apply nahi hota, taaki stale DB quote se false stop na lage.

## 4) Entry block reasons (UI me dikhenge)
1. `signal_not_allowed`
2. `entry_quote_not_live_or_stale`
3. `live_sync_contract_ticks<...`
4. `live_sync_contract_move<...`
5. `live_sync_underlying_ticks<...`
6. `live_sync_underlying_not_ce(...)`
7. `live_sync_underlying_not_pe(...)`
8. `reentry_blocked`
9. `max_open_positions_reached`
10. `candidate_side_conflict`
11. `missing_contract_fields`

## 5) Settings reference (har setting ka meaning)

### A) Main loop and speed
| Setting | Meaning | Typical Effect |
|---|---|---|
| `pred_sync_sec` | Predictor cycle interval (sec) | kam value = fast update, high CPU |
| `prediction_batch_size` | Ek predictor cycle me kitne symbols | kam value = low CPU, slow full-universe refresh |
| `prediction_call_timeout_sec` | Per-symbol predictor max wait | freeze/hang se cycle protect hota hai |
| `prediction_cold_sync_sec` | Low-confidence symbols ka refresh interval | high value = CPU save (e.g. 300s) |
| `prediction_hot_confidence_pct` | Is confidence se upar symbol fast lane me | hot symbols pe jaldi update |
| `auto_sync_shared_tokens` | Trading Desk token cache se auto credential sync | manual API save ki zarurat kam |
| `provider_distribution_mode` | `balanced` me FYERS/Upstox load split | primary APIs par pressure divide hota hai |
| `underlying_sync_sec` | Underlying refresh interval | kam value = fresher underlying |
| `underlying_quote_batch_size` | Underlying API batch per loop | kam value = low API pressure |
| `contract_quote_batch_size` | Contract API batch per loop | kam value = low API pressure |
| `quote_call_timeout_sec` | Per API call timeout | badhao to failures kam, latency badhegi |
| `quote_bootstrap_timeout_sec` | New contract resolve timeout | new strike token resolve me useful |
| `provider_priority` | Broker fallback order | ex: `["mstock","db"]` |

### B) Signal and display
| Setting | Meaning | Typical Effect |
|---|---|---|
| `show_allowed_only` | Board me sirf ALLOWED rows | noise kam |
| `min_signal_confidence_pct` | Minimum confidence for board + auto-trade gate | low-confidence symbols hide/block |
| `use_optimized_settings` | Optimized strict entry gates ON/OFF | ON = strict filter, OFF = core-model only |
| `atm_corr_profile` | ATM correlation gate (`off/balanced/strict`) | off = less filtering |
| `live_relaxed_signals` | Soft override ALLOWED* | OFF recommended for strict mode |
| `relaxed_min_blast_prob` | Relaxed override min probability | relaxed mode me use hota hai |
| `relaxed_min_gain_pct` | Relaxed override min gain | relaxed mode |
| `relaxed_min_rr_ratio` | Relaxed override min RR | relaxed mode |
| `live_min_history_days` | Side-level min trading days | low history symbols skip |
| `live_history_lookback_days` | Predictor lookback | higher = more history |

### C) Entry safety
| Setting | Meaning | Typical Effect |
|---|---|---|
| `require_live_price_for_entry` | Entry only on live quote | DB fallback entry block |
| `entry_max_quote_age_sec` | Max stale age for entry | low value = strict freshness |
| `max_open_positions` | Concurrent open positions cap | risk/control |
| `reentry_cooldown_sec` | Generic reentry cooldown | churning kam |
| `reentry_cooldown_after_stop_sec` | Stop ke baad extra cooldown | revenge re-entry kam |
| `exit_on_confidence_reversal` | Confidence reverse par auto exit | weak setup me fast protection |
| `confidence_reversal_delta_pct` | Peak confidence se kitna drop par exit | higher = less sensitive |
| `confidence_reversal_floor_pct` | Absolute confidence floor for hold | floor ke neeche hold avoid |
| `confidence_reversal_min_hold_sec` | Reversal check before exit min hold | micro-noise exits kam |

### D) Live sync filter (predictor + live market confirmation)
| Setting | Meaning | Typical Effect |
|---|---|---|
| `live_sync_filter_enabled` | Sync gate ON/OFF | ON = high quality entry |
| `live_sync_window_sec` | Tick analysis window | short = faster but noisy |
| `live_sync_min_contract_ticks` | Min contract live ticks | low liquidity block |
| `live_sync_min_contract_move_pct` | Min contract move % | dead contract block |
| `live_sync_min_underlying_ticks` | Min underlying ticks | stale underlying block |
| `live_sync_min_underlying_move_pct` | Min underlying move % | direction confirmation |
| `live_sync_require_underlying_alignment` | CE/PE with underlying alignment | false entries kam |

### E) Position management (AI auto SL/Target/Trail)
| Setting | Meaning |
|---|---|
| `ai_position_manager.enabled` | AI manager ON/OFF |
| `breakeven_trigger_pct` | Gain pe stop breakeven shift |
| `breakeven_buffer_pct` | Breakeven ke upar buffer |
| `trail_trigger_pct` | Trail activation gain |
| `trail_gap_pct` | Trail stop gap |
| `target_extend_trigger_pct` | High gain par target extend |
| `target_extend_gap_pct` | Extended target gap |
| `min_hold_sec` | Min hold for signal-flip exits |

### F) Strike switching and side logic
| Setting | Meaning |
|---|---|
| `strike_switch_min_delta_pct` | New candidate pe switch confidence delta |
| `strike_force_refresh_sec` | Force refresh time |
| `side_flip_avoid_min_delta_pct` | Opposite-side flip threshold |

### G) Trade sizing
| Setting | Meaning |
|---|---|
| `capital_per_trade` | Per trade capital budget |
| `auto_trade_enabled` | Auto execution master switch |

### H) Broker credential blocks
| Block | Purpose |
|---|---|
| `mstock_typea.api_key/access_token` | mStock live quotes |
| `fyers.client_id/access_token` | Fyers credentials |
| `fyers.quote_mode` | `auto` (SDK->HTTP), `sdk`, `http` |
| `fyers.underlying_symbols/option_symbols` | Fyers custom mapping |
| `upstox.api_key/api_secret/access_token` | Upstox auth + live quotes |
| `upstox.underlying_instruments/option_instruments` | Upstox custom instrument-key mapping |
| `zerodha.*` | Zerodha live quotes + custom instrument mapping |
| `symbols` | Optional explicit symbol universe override |

## 6) FYERS noob-friendly setup
1. Trading Desk me `Fyers` tab kholo.
2. `Fyers Quick Paste` me `client_id:access_token` paste kar sakte ho (optional).
3. Agar token nahi hai: `Fyers Redirect URL` + `Secret Key` bharo.
4. `Generate FYERS Login URL` dabao, login complete karo.
5. Redirect URL copy karke `Auth Code / Full Redirect URL` me paste karo.
   Agar redirect same Streamlit URL par hai to auth code auto-detect ho sakta hai.
   New: query me auth code aate hi token auto-fetch + auto-save ho jata hai.
6. `Auto Fetch Access Token` dabao (token auto save hoga).
7. `Fyers Quote Mode` ko `Auto (SDK -> HTTP fallback)` rakho.
8. Option-only mode: manual symbol do to CE/PE contract do (underlying/index symbol mat do).
9. `Connect & Test LTP (Fyers)` click karo.
10. Success ke baad `provider_priority` me `fyers` include karo.

## 7) Upstox noob-friendly setup
1. Trading Desk me `Upstox` tab kholo.
2. `API Key`, `API Secret`, `Redirect URL` fill karo.
3. `Generate Upstox Login URL` dabao.
4. Login complete karke redirected URL paste karo (ya auto query detect hone do).
5. `Auto Fetch Access Token (Upstox)` dabao.
6. Optional: `Auto Resolve Instrument Key (Upstox)` dabao.
7. `Connect & Test LTP (Upstox)` karo.
8. `provider_priority` me `upstox` include karo.
9. Live Auto Trader web panel me bhi `U API`, `U Secret`, `U Token` fill karke `Save API` karo (same config backend me persist hoti hai).

## 8) CPU high (700%) fix guide
Current implementation me CPU reduction already add hai:
1. Predictor batching (`prediction_batch_size`)
2. Predictor threading cap (`PREDICT_N_JOBS`, default 1 in run script)
3. Quote batching (`underlying_quote_batch_size`, `contract_quote_batch_size`)

Recommended low-CPU profile:
1. `pred_sync_sec=10`
2. `prediction_batch_size=6` to `8`
3. `underlying_quote_batch_size=6` to `8`
4. `contract_quote_batch_size=4` to `6`
5. `PREDICT_N_JOBS=1`

## 9) Useful run command
```bash
cd "/Volumes/Untitled/shakti xgboost with 15m"
./run_live_gateway.sh
```

Optional tighter CPU run:
```bash
cd "/Volumes/Untitled/shakti xgboost with 15m"
PREDICT_N_JOBS=1 OMP_NUM_THREADS=1 ./run_live_gateway.sh
```

## 10) Practical note
Agar board me ALLOWED aa raha ho lekin trade open nahi ho rahi, last column reason dekho (`entry_block_reason`).  
Wahi exact blocker hota hai.
