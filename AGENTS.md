# Project AI Guardrails

## Mission
- Work on this project as an accuracy-first options trading system.
- Default lens is `option buyer`, not option seller.
- Optimize for:
  - correct side
  - clean contract selection
  - `1.5x` / `2.0x` contract capture
  - lower false confidence
  - capital protection

## Mandatory read order before major work
1. `brain_details/00_BRAIN_START.md`
2. `brain_details/01_BRAIN_STATE.md`
3. `brain_details/05_PROJECT_DNA_QUICKMAP.md`
4. `brain_details/06_OPTION_BUYER_AI_GUARDRAILS.md`
5. `brain_details/03_AI_INSTRUCTION_INDEX.md`
6. then relevant code/log files

## Hard behavior rules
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

## Option buyer lens
- Evaluate changes from the perspective of premium expansion.
- Prefer research/reporting that answers:
  - did the contract move reach `1.5x`?
  - did it reach `2.0x`?
  - how fast?
  - what adverse excursion happened before target?
  - was the setup too late for a buyer because of decay or stale signal?
- Do not optimize around seller-style comfort metrics first.

## Evidence ladder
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

## File safety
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

## Required close-out
- After material work, update:
  - `brain_details/01_BRAIN_STATE.md`
  - `brain_details/IMPORTANT_FINDINGS.md`
  - `brain_details/IMPORTANT_FINDINGS_INDEX.json`
  - `brain_details/04_DAILY_OPERATIONS_LOG.md`
  - `brain_details/02_BRAIN_PLAN.md` if next-step priorities changed

## Hermes Agent Integration (added 2026-07-11)
- Hermes Agent + Ollama (qwen3.5:9b) setup for research automation
- Telegram gateway active — message @SHAKTI bot directly
- Workspace: `/Volumes/Untitled 3/shakti xgboost with 15m/` (auto-set)
- When a user messages you asking about the project, READ FIRST before responding:
  - `brain_details/07_ACTIVE_CONTEXT.md` (compact current state)
  - `brain_details/00_BRAIN_START.md` (project overview)
  - `brain_details/01_BRAIN_STATE.md` (full state, use index)
  - `brain_details/02_BRAIN_PLAN.md` (work plan)
  - `brain_details/05_PROJECT_DNA_QUICKMAP.md` (architecture map)
  - `brain_details/duckdb_chunk_manifest.json` (data map)
  - `system_dna.json` (model health)
- Use `hermes send --to telegram` to push alerts from the 1-min loop
- Skills available: `~/.hermes/skills/shakti_*.md` (health check, XGB analysis, training tracking, feature audit, research synth, DuckDB analysis, brain retrieve, 4h research)
- Project memory: `~/.hermes/projects/shakti/memory.md`
- Experiment log: `~/.hermes/projects/shakti/experiment_log.md`
- Uses IMPORTANT_FINDINGS_INDEX.json for structured retrieval (988 entries)
- Priority 1 files always loaded: 07_ACTIVE_CONTEXT.md, RESEARCH_OBJECTIVE_LOCK.json, IMPORTANT_FINDINGS_INDEX.json, 06_GUARDRAILS.md, 05_DNA_QUICKMAP.md, 03_INSTRUCTION_INDEX.md
- Priority 2 files summary-only: IMPORTANT_FINDINGS.md, 02_BRAIN_PLAN.md, 04_DAILY_OPS.md
- Priority 3 never auto-load: 01_BRAIN_STATE.md (32K lines - index retrieval only)
