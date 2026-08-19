# Project Instructions for Shakti XGBoost with 15m

## Mission
Work on this project as an accuracy-first options trading system.
Default lens is `option buyer`, not option seller.
Optimize for:
- correct side
- clean contract selection
- `1.5x` / `2.0x` contract capture
- lower false confidence
- capital protection

## Mandatory Read Order Before Major Work
1. `brain_details/00_BRAIN_START.md`
2. `brain_details/01_BRAIN_STATE.md`
3. `brain_details/05_PROJECT_DNA_QUICKMAP.md`
4. `brain_details/06_OPTION_BUYER_AI_GUARDRAILS.md`
5. `brain_details/03_AI_INSTRUCTION_INDEX.md`
6. Then relevant code/log files

## Hard Behavior Rules
- Do not hallucinate.
- Do not guess live truth when logs/data can answer it.
- Do not call a change "permanent" unless:
  - root cause is evidenced
  - regression or sanity verification exists
  - brain memory is updated the same session
- Do not blame the model before checking:
  1. provider/runtime health
  2. quote freshness
  3. signal freshness
  4. gate/runtime selection logic

## Option Buyer Lens
- Evaluate changes from the perspective of premium expansion.
- Prefer research/reporting that answers:
  - did the contract move reach `1.5x`?
  - did it reach `2.0x`?
  - how fast?
  - what adverse excursion happened before target?
  - was the setup too late for a buyer because of decay or stale signal?
- Do not optimize around seller-style comfort metrics first.

## Evidence Ladder
- First trust:
  - `logs/live_health.json`
  - `data/live_intraday_snapshots.jsonl`
  - current DB/config
  - focused tests
- Then trust:
  - panel rendering
  - summaries
  - memory notes
- If evidence conflicts, say so explicitly.

## File Safety
- Do not bulk-move root files casually.
- Safe move classes:
  - manuals
  - examples
  - archives
  - stray logs
  - empty misc files
- Unsafe classes unless fully audited:
  - `run_*.sh`
  - `sandbox_*.py`
  - `probe_*.py`
  - live analyzers and scripts referenced by brain/log workflows

## Required Close-Out
- After material work, update:
  - `brain_details/01_BRAIN_STATE.md`
  - `brain_details/IMPORTANT_FINDINGS.md`
  - `brain_details/IMPORTANT_FINDINGS_INDEX.json`
  - `brain_details/04_DAILY_OPERATIONS_LOG.md`
  - `brain_details/02_BRAIN_PLAN.md` if next-step priorities changed

## Current Project Status (Based on Brain Details)
- Live runtime posture: `dhan -> upstox -> db`
- Market-mode runtime override: `dhan -> upstox -> db`
- `provider_disable_dhan = false`
- `provider_disable_mstock = true`
- `provider_disable_fyers = true`
- `auto_intraday_sync_enabled = false`
- `off_session_eod_predictions_enabled = false`
- `duckdb_enforce_read_only_for_reads = true`
- `live_intraday_persist_enabled = true`
- Off-market Analyst posture: visible read-only snapshot mode
- Live symbol list: NIFTY, BANKNIFTY, SENSEX, RELIANCE, HDFCBANK, BHARTIARTL, ICICIBANK, BAJFINANCE, SBIN, AXISBANK, KOTAKBANK
- Shadow comparative lane active with challenger pack in `models/ultra_hybrid_shadow/`

## Key Findings from Recent Activity
1. Live snapshot pair reason drift fixed (PAIR_FULL/THIN confusion hardening) - 2026-05-27
2. Underlying label columns + smoke train verified - 2026-05-24
3. Gateway restarted with accuracy fixes active - 2026-05-24
4. Model retrained: replaced 3-month stale Feb 26 model with fresh May 24 model - 2026-05-24
5. Accuracy fixes shipped: max_pay loosened + snapshot rollup unfrozen + config tuned - 2026-05-24
6. Dump audit: found & fixed 9 dump issues across project, ~6GB freed - 2026-05-24
7. Panel cleanup: removed analyst/research UI, kept Fresh Desk + Live Board - 2026-05-24
8. Shifted-folder path audit repaired active old-root pointers - 2026-05-20
9. Live mixed-source and timeout-pressure auto-relief fixes shipped - 2026-05-20
10. Same-day live prediction issue is data/runtime contamination first, not proven model failure - 2026-05-18

## Current Blockers
1. Gate starvation plus residual predictor timeout on `NIFTY`
2. Stock-side stickiness / thin breadth
3. Predictor responsiveness / timeout cadence

## Highest Trust Areas
- `INTRADAY_INDEX_15M` (highest trust)
- `EOD_INDEX` (usable but lower trust)
- `INTRADAY_STOCKS_15M` (cautious)
- Stock rows marked `THIN` (lowest trust)
- Stale/gate-capped shadow confidence (lowest trust)

## Current Research Direction (Locked)
- One single operator-first system
- Liquidity-first, not indicator-first
- Rolling multitimeframe alignment, not one pooled confidence blend
- `4H` supreme active regime, `1H` session control, `15M` anchor, `1M` trigger, tick execution-only
- `ATR` as a range/speed normalizer, not a directional predictor
- `velocity` interpreted with liquidity, effort, result, and location
- Separate `CE` and `PE` trade scores all the way through the stack

## Active Doctrine (as of 2026-04-20)
- Underlying auction mechanics decide side, path, range, and ETA
- Option contract economics decide buyer tradability (`max_pay`, spread, DTE, moneyness, IV/theta, quote freshness)
- XGBoost is a thin constrained calibration layer over mechanics outputs
- System should not return to CE/PE chart-first side ownership
- System should not make a blind pure-underlying-only production cutover

## Next Steps for New Project Design
1. Read all brain detail files in the mandatory order
2. Identify issues from logs, runtime, and configuration
3. Fix identified issues following evidence-first approach
4. Save checkpoints regularly
5. Update brain memory after material changes
6. Design new project architecture based on locked research direction
7. Implement underlying-first mechanics with option contract economics as translation layer
8. Use XGBoost only as thin constrained calibration layer
9. Ensure CE/PE separation in evaluation and trade scores
10. Focus on 1.5x/2.0x contract capture as primary objective

## Verification Requirements
- All changes must be backed by evidence from logs/data/runtime
- No permanent changes without root-cause proof and regression verification
- Brain memory must be updated same session as material changes
- Option buyer lens must be applied to all evaluations
- Never blame model before checking provider/runtime health, quote/signal freshness, and gate/runtime selection logic