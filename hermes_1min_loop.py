#!/usr/bin/env python3
"""
HERMES 1-MIN ENHANCED LOOP v2.0
=================================
- Runs every 1 minute (fast Python analysis)
- Every 5th cycle: calls Hermes CLI for deep analysis + brain_details review
- Generates model improvement plan based on brain_details gaps
- PC Safe (16GB RAM), auto-GC, memory guard
"""

import json, os, re, sys, time, gc, subprocess, threading, socket
import urllib.request
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
OUTPUT_DIR.mkdir(exist_ok=True)
LOOP_STATE_FILE = PROJECT_ROOT / ".hermes_loop_state.json"
PID_FILE = PROJECT_ROOT / ".hermes_1min_loop.pid"
BRAIN_DETAILS = PROJECT_ROOT / "brain_details"
AUTO_STATE_FILE = PROJECT_ROOT / ".hermes_auto_ops_state.json"
API_BASE = os.environ.get("SHAKTI_LIVE_API", "http://127.0.0.1:8900").rstrip("/")

sys.path.insert(0, str(PROJECT_ROOT))
from shakti_apple_silicon_ops import apply_process_defaults, apply_cycle_policy
apply_process_defaults()
from duckdb_chunk_query import DuckDBChunkQuery
from shakti_smart_research import build_smart_research
from shakti_skill_factory import build_skill_candidates
from shakti_model_hermes_audit import build_model_hermes_audit
from shakti_offmarket_backtest import build_all_reports as build_offmarket_ops_reports, build_live_pick_guard_report
from shakti_chunked_dump_research import build_chunked_dump_research
from shakti_nightly_dhan_eod_backfill import maybe_run_nightly_dhan_eod_backfill
from build_ultra_shadow_regime_research import build_report as build_ultra_shadow_report, write_report as write_ultra_shadow_report
from shakti_research_queue import run_next as run_next_historical_research
from shakti_seq_len_sweep import run_next as run_next_seq_len_sweep
from shakti_dump_replay_queue import run_next as run_next_dump_replay

# Import existing components
from hermes_autonomous_loop import (
    RegimeDetector, OptionsAnalyzer, ModelDriftAnalyzer,
    DigestGenerator, MemoryGuardian, CHUNK_LIMITS
)

# Log file
LOG_FILE = OUTPUT_DIR / "loop_1min.log"


def log(msg: str, cycle: int = 0):
    ts = datetime.now().isoformat()
    line = f"[C{cycle}] {ts} — {msg}" if cycle else f"[{ts}] — {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def load_cycle() -> int:
    if LOOP_STATE_FILE.exists():
        try:
            state = json.loads(LOOP_STATE_FILE.read_text())
            return state.get("cycle", 0) + 1
        except:
            pass
    return 1


def save_state(cycle: int):
    LOOP_STATE_FILE.write_text(json.dumps({
        "cycle": cycle,
        "last_run": datetime.now().isoformat(),
        "pid": os.getpid(),
    }, indent=2))


def load_auto_state() -> Dict[str, Any]:
    if AUTO_STATE_FILE.exists():
        try:
            return json.loads(AUTO_STATE_FILE.read_text())
        except Exception:
            return {}
    return {}


def save_auto_state(state: Dict[str, Any]):
    raw = json.dumps(state, indent=2, default=str)
    tmp = AUTO_STATE_FILE.with_name(f".{AUTO_STATE_FILE.name}.{os.getpid()}.tmp")
    tmp.write_text(raw)
    os.replace(tmp, AUTO_STATE_FILE)


# Shared cache for async Hermes results
_hermes_cache: Dict[str, Any] = {"result": None, "cycle": 0, "running": False, "consumed": True}


def _load_system_dna() -> Dict[str, Any]:
    try:
        return json.loads((PROJECT_ROOT / "system_dna.json").read_text())
    except Exception:
        return {}


def _actual_feature_gaps() -> list[str]:
    dna = _load_system_dna()
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    features = {str(x) for x in (dna.get("features_list", []) or [])}
    rolling_windows = {
        int(x) for x in (mh.get("rolling_windows", []) or [])
        if str(x).isdigit()
    }
    gaps: list[str] = []
    if not {"rsi_14", "macd_hist"}.issubset(features):
        gaps.append("oscillators: RSI_14 and/or MACD_HIST still missing from live feature set")
    if "iv_change_1d" not in features:
        gaps.append("iv_change_1d: missing from live feature set")
    if not {10, 20}.issubset(rolling_windows):
        gaps.append("rolling_windows: medium windows 10/20 not fully present")
    if 30 not in rolling_windows:
        gaps.append("rolling_windows: long window 30 not present")
    return gaps


def _implemented_feature_summary() -> str:
    dna = _load_system_dna()
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    features = {str(x) for x in (dna.get("features_list", []) or [])}
    rolling_windows = list(mh.get("rolling_windows", []) or [])
    return ", ".join([
        f"rolling_windows={rolling_windows or ['?']}",
        f"rsi_14={'yes' if 'rsi_14' in features else 'no'}",
        f"macd_hist={'yes' if 'macd_hist' in features else 'no'}",
        f"iv_change_1d={'yes' if 'iv_change_1d' in features else 'no'}",
    ])


def _sanitize_hermes_response(text: str) -> str:
    if not text:
        return ""
    for anchor in ("1. MODEL HEALTH DIAGNOSIS", "MODEL HEALTH DIAGNOSIS"):
        idx = text.upper().find(anchor)
        if idx > 0:
            return text[idx:].strip()
    bad_prefixes = (
        "analyze the request",
        "role:",
        "objective:",
        "thinking process",
    )
    cleaned: list[str] = []
    for line in text.splitlines():
        if not cleaned and any(line.strip().lower().startswith(prefix) for prefix in bad_prefixes):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _compact_runtime_memory():
    gc.collect()
    if hasattr(gc, 'garbage'):
        del gc.garbage[:]
    try:
        import ctypes
        ctypes.CDLL('libc.dylib').malloc_trim(0)
    except Exception:
        pass


def _unload_ollama_model(model: str = "qwen3.5:9b") -> bool:
    try:
        payload = {
            "model": os.environ.get("SHAKTI_OLLAMA_MODEL", model),
            "prompt": "",
            "stream": False,
            "keep_alive": 0,
        }
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
        return True
    except Exception:
        return False


def _detect_stale_claims(text: str) -> list[str]:
    if not text:
        return []
    summary = _implemented_feature_summary().lower()
    low = text.lower()
    checks = [
        ("rsi_14=yes", "rsi", "RSI_14 already present"),
        ("macd_hist=yes", "macd", "MACD_HIST already present"),
        ("iv_change_1d=yes", "iv", "IV_CHANGE_1D already present"),
    ]
    stale: list[str] = []
    missing_terms = r"(missing|not present|absent|lack|add|needs?|should add)"
    for summary_token, feature_token, reason in checks:
        if summary_token not in summary:
            continue
        if re.search(rf"{missing_terms}.{{0,80}}{feature_token}|{feature_token}.{{0,80}}{missing_terms}", low):
            stale.append(reason)
    if "rolling_windows=" in summary and re.search(r"(short windows|10/20|medium windows).{0,80}(missing|absent|not present|lack)", low):
        if not _actual_feature_gaps():
            stale.append("rolling window gap claim conflicts with current system_dna")
    if re.search(r"(true order[- ]flow|aggressor side|queue position|hidden liquidity)", low):
        if "proxy" not in low and "unavailable" not in low:
            stale.append("order-flow claim lacks proxy/unavailable qualifier")
    stale.extend(_detect_governor_conflicts(text))
    return stale


def _ollama_chat(prompt: str, strict: bool = False) -> str:
    import urllib.request

    system_content = (
        "You are SHAKTI Trading Desk's AI research analyst. "
        "Return only the final structured improvement plan in plain text. "
        "Do not include meta-reasoning, role-play, or 'analyze the request' text. "
        "If a feature is explicitly listed as already present, do not recommend adding it again. "
        "Treat OHLCV/OI order-flow language as proxy unless bid/ask/depth/tick-side data is explicitly verified. "
        "Follow SHAKTI model governor: do not call anything live-ready when live-pick guard blocks, "
        "do not promote draft skills, do not promote old archive weights, and separate model mistakes from feed/runtime/gate/cost issues."
    )
    if strict:
        system_content += (
            " This is a hallucination-guard retry. Use only facts in the prompt. "
            "If evidence is missing, say UNVERIFIED instead of inventing. "
            "Do not claim RSI, MACD, IV_CHANGE, or rolling windows are missing when the prompt lists them as present."
        )
    payload = {
        "model": "qwen3.5:9b",
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"num_predict": 900, "temperature": 0.15 if strict else 0.2, "presence_penalty": 1.1, "top_k": 30, "top_p": 0.8},
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode())

    msg = result.get("message", {})
    response = (msg.get("content") or "").strip()
    thinking = (msg.get("thinking") or "").strip()

    if response:
        response = response.strip()
    elif thinking:
        parts = thinking.split("\n---\n")
        if len(parts) > 1:
            response = parts[-1].strip()
        else:
            lines = thinking.split("\n")
            resp_lines = []
            in_resp = False
            for line in lines:
                if in_resp:
                    resp_lines.append(line)
                elif line.strip().startswith("---") or line.strip().startswith("**") or line.strip().startswith("1."):
                    in_resp = True
                    resp_lines.append(line)
            response = "\n".join(resp_lines).strip() if resp_lines else thinking[-1000:]

    for artifact in ("hermes --resume", "```bash", "```sh", "find .", "ls -la", "cat "):
        if artifact in response:
            lines = response.split("\n")
            response = "\n".join(l for l in lines if not l.strip().startswith(artifact)).strip()
    return _sanitize_hermes_response(response.strip())


def _api_json(method: str, route: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    try:
        req = urllib.request.Request(
            f"{API_BASE}{route}",
            data=(json.dumps(payload).encode("utf-8") if payload is not None else None),
            headers={"Content-Type": "application/json"},
            method=method.upper(),
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def maybe_recover_live_gateway(cycle: int) -> None:
    """Restart only a closed 8900 listener; do not restart on a slow API."""
    auto_state = load_auto_state()
    try:
        with socket.create_connection(("127.0.0.1", 8900), timeout=0.7):
            if auto_state.get("gateway_port_failure_streak"):
                auto_state["gateway_port_failure_streak"] = 0
                save_auto_state(auto_state)
            return
    except Exception:
        pass
    streak = int(auto_state.get("gateway_port_failure_streak", 0) or 0) + 1
    auto_state["gateway_port_failure_streak"] = streak
    now = time.time()
    last_restart = float(auto_state.get("gateway_last_recovery_epoch", 0.0) or 0.0)
    if streak < 2 or (now - last_restart) < 120.0:
        save_auto_state(auto_state)
        return
    script = PROJECT_ROOT / "ops_scripts" / "shakti_autostart_runtime.sh"
    try:
        proc = subprocess.run(
            ["/bin/bash", str(script)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=25,
        )
        auto_state["gateway_last_recovery_epoch"] = now
        auto_state["gateway_last_recovery_at"] = datetime.now().isoformat()
        auto_state["gateway_recovery_status"] = "started" if proc.returncode == 0 else f"failed_rc_{proc.returncode}"
        auto_state["gateway_recovery_output_tail"] = (proc.stdout or proc.stderr or "")[-300:]
        save_auto_state(auto_state)
        log(f"Gateway watchdog: {auto_state['gateway_recovery_status']}", cycle)
    except Exception as exc:
        auto_state["gateway_recovery_status"] = f"error_{type(exc).__name__}"
        save_auto_state(auto_state)
        log(f"Gateway watchdog failed: {exc}", cycle)


def _load_latest_research_artifact(name: str) -> Dict[str, Any]:
    path = OUTPUT_DIR / name
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _governor_context() -> Dict[str, Any]:
    return _load_latest_research_artifact("hermes_model_governor_review_latest.json")


def _governor_prompt_summary() -> str:
    gov = _governor_context()
    if not gov:
        return "Model governor report missing: treat model/trading claims as UNVERIFIED unless direct files prove them."
    runtime = gov.get("current_runtime_evidence", {}) or {}
    model = gov.get("current_model_evidence", {}) or {}
    config = gov.get("current_config_risk_flags", {}) or {}
    allowed = gov.get("allowed_action_class", {}) or {}
    mistake = gov.get("current_model_mistake_watch", {}) or {}
    watch = []
    for row in (mistake.get("watch", []) or [])[:4]:
        if isinstance(row, dict):
            watch.append(f"{row.get('symbol')} {row.get('side')} win={row.get('win_rate')} pnl={row.get('total_pnl')}")
    return (
        "MODEL_GOVERNOR: "
        f"verdict={gov.get('overall_verdict', 'unknown')}; "
        f"live_pick_allowed={runtime.get('live_pick_allowed')}; "
        f"market_phase={runtime.get('market_session_phase')}; "
        f"feed_poor={runtime.get('feed_quality_poor_count')}; "
        f"intraday_bal_acc={model.get('intraday_direction_balanced_accuracy')}; "
        f"eod_bal_acc={model.get('eod_direction_balanced_accuracy')}; "
        f"simple_confidence={config.get('simple_confidence_allow_enabled')}@{config.get('simple_confidence_allow_min_confidence_pct')}; "
        f"relaxed_virtual={config.get('auto_trade_relaxed_index_virtual_enabled')}@{config.get('auto_trade_relaxed_index_min_confidence_pct')}; "
        f"live_action={allowed.get('live_pick')}; "
        f"watch={'; '.join(watch) if watch else 'none'}."
    )


def _detect_governor_conflicts(text: str) -> list[str]:
    if not text:
        return []
    gov = _governor_context()
    low = text.lower()
    conflicts: list[str] = []
    runtime = gov.get("current_runtime_evidence", {}) if isinstance(gov, dict) else {}
    config = gov.get("current_config_risk_flags", {}) if isinstance(gov, dict) else {}
    skill_status = gov.get("offmarket_and_skill_status", {}) if isinstance(gov, dict) else {}
    old = gov.get("old_model_alignment", {}) if isinstance(gov, dict) else {}

    live_ready_words = r"(live[- ]ready|safe to trade|safe for live|enable auto|auto[- ]trade.*safe|execute live|live execution)"
    if runtime.get("live_pick_allowed") == 0 and re.search(live_ready_words, low):
        conflicts.append("live-ready claim conflicts with model governor live_pick_allowed=0")
    if str(runtime.get("market_session_phase", "")).upper() == "CLOSED" and re.search(r"(execute live|take live trade|live entry now)", low):
        conflicts.append("live execution claim while market is closed")
    if config.get("simple_confidence_allow_enabled") is True and re.search(r"(simple confidence|relaxed).{0,120}(safe|enable|loosen|live)", low):
        conflicts.append("relaxed/simple-confidence claim lacks extra proof")
    if skill_status.get("skill_promotion_allowed") is False and re.search(r"(promote|activate|install).{0,80}(skill|candidate|watchlist).*?(live|active|ready)", low):
        conflicts.append("skill promotion claim conflicts with promotion_allowed=false")
    if old.get("direct_weight_promotion_allowed") is False and re.search(r"(old model|old archive|forward_window=8|pre_fresh).{0,160}(promote|replace|override|live)", low):
        conflicts.append("old model direct promotion conflicts with governor")
    if re.search(r"(virtual|paper|backtest).{0,120}(profitable|successful|safe|ready)", low):
        if not all(token in low for token in ("cost", "slippage")) and "brokerage" not in low and "charges" not in low:
            conflicts.append("virtual/backtest success claim lacks cost/slippage/brokerage qualifier")
    if re.search(r"(restart|run).{0,80}(shadow_execution_intraday_index_15m|old shadow execution)", low):
        conflicts.append("retired shadow execution restart claim conflicts with governor")
    if re.search(r"(model mistake|model failed|model wrong)", low):
        if not any(token in low for token in ("feed", "runtime", "stale", "gate", "cost")):
            conflicts.append("model mistake claim lacks feed/runtime/gate/cost separation")
    return conflicts


def maybe_run_smart_research(cycle: int):
    auto_state = load_auto_state()
    last_cycle = int(auto_state.get("smart_research_cycle", 0) or 0)
    if cycle != 1 and (cycle - last_cycle) < 15:
        return
    try:
        report = build_smart_research(lookback_days=5, min_rows=20)
        auto_state["smart_research_cycle"] = cycle
        auto_state["smart_research_at"] = datetime.now().isoformat()
        auto_state["smart_research_patterns"] = len((report.get("pattern_report", {}) or {}).get("patterns", []) or [])
        auto_state["effort_result_patterns"] = len((report.get("effort_result_report", {}) or {}).get("patterns", []) or [])
        audit = build_model_hermes_audit()
        auto_state["model_hermes_audit_at"] = audit.get("generated_at")
        auto_state["model_hermes_audit_findings"] = len(audit.get("findings", []) or [])
        save_auto_state(auto_state)
        log(
            f"Smart research updated: patterns={auto_state.get('smart_research_patterns', 0)} "
            f"effort_result={auto_state.get('effort_result_patterns', 0)} "
            f"tree_models={len((report.get('tree_report', {}) or {}).get('audits', {}) or {})}",
            cycle,
        )
    except Exception as e:
        log(f"smart research failed: {e}", cycle)


def maybe_run_live_self_training(cycle: int):
    auto_state = load_auto_state()
    state_payload = _api_json("GET", "/api/state")
    health_payload = _api_json("GET", "/api/health")
    if not state_payload or not health_payload:
        return
    learning = state_payload.get("learning", {}) if isinstance(state_payload.get("learning"), dict) else {}
    session_phase = str(health_payload.get("market_session_phase", "") or "").upper()
    session_date = str(health_payload.get("checked_at", "") or "")[:10] or datetime.now().date().isoformat()
    if session_phase not in {"CLOSED", "POST", "POST_MARKET", "AFTER_HOURS"}:
        return
    if auto_state.get("live_self_training_session_date") == session_date:
        return
    if cycle != 1 and cycle % 15 != 0:
        return
    if str(learning.get("live_last_training_status", "") or "").startswith("UPDATED"):
        auto_state["live_self_training_session_date"] = session_date
        save_auto_state(auto_state)
        return
    result = _api_json("POST", "/api/control", {"action": "run_live_self_training_now"})
    status = str(result.get("status", "") or result.get("error", "unknown"))
    auto_state["live_self_training_session_date"] = session_date
    auto_state["live_self_training_status"] = status
    auto_state["live_self_training_at"] = datetime.now().isoformat()
    save_auto_state(auto_state)
    log(f"Auto live self-training trigger: {status}", cycle)


def maybe_generate_skill_candidates(cycle: int):
    auto_state = load_auto_state()
    last_cycle = int(auto_state.get("skill_candidate_cycle", 0) or 0)
    if cycle != 1 and (cycle - last_cycle) < 60:
        return
    try:
        result = build_skill_candidates(max_load=float(os.environ.get("SHAKTI_SKILL_FACTORY_MAX_LOAD", "4.0")))
        auto_state["skill_candidate_at"] = datetime.now().isoformat()
        auto_state["skill_candidate_status"] = result.get("status", "unknown")
        auto_state["skill_candidate_count"] = result.get("candidate_count", 0)
        if auto_state["skill_candidate_status"] == "skipped_high_load":
            auto_state["skill_candidate_skip_cycle"] = cycle
        else:
            auto_state["skill_candidate_cycle"] = cycle
        save_auto_state(auto_state)
        log(
            f"Skill factory: status={auto_state['skill_candidate_status']} "
            f"candidates={auto_state.get('skill_candidate_count', 0)}",
            cycle,
        )
    except Exception as e:
        log(f"skill factory failed: {e}", cycle)


def maybe_run_chunked_dump_research(cycle: int):
    auto_state = load_auto_state()
    last_cycle = int(auto_state.get("chunked_dump_research_cycle", 0) or 0)
    if cycle != 1 and (cycle - last_cycle) < 120:
        return
    try:
        report = build_chunked_dump_research(
            max_load=float(os.environ.get("SHAKTI_DUMP_RESEARCH_MAX_LOAD", "4.0"))
        )
        auto_state["chunked_dump_research_cycle"] = cycle
        auto_state["chunked_dump_research_at"] = report.get("generated_at")
        auto_state["chunked_dump_research_status"] = report.get("status", "unknown")
        auto_state["chunked_dump_research_chunks"] = report.get("chunk_count", 0)
        auto_state["chunked_dump_research_files"] = report.get("file_count_scanned", 0)
        save_auto_state(auto_state)
        log(
            f"Chunked dump research: status={auto_state['chunked_dump_research_status']} "
            f"files={auto_state.get('chunked_dump_research_files', 0)} "
            f"chunks={auto_state.get('chunked_dump_research_chunks', 0)}",
            cycle,
        )
    except Exception as e:
        log(f"chunked dump research failed: {e}", cycle)


def maybe_refresh_ultra_shadow_report(cycle: int):
    """Cheap composition pass; heavyweight replay remains an off-market task."""
    auto_state = load_auto_state()
    last_cycle = int(auto_state.get("ultra_shadow_report_cycle", 0) or 0)
    if cycle != 1 and (cycle - last_cycle) < 30:
        return
    try:
        report = build_ultra_shadow_report()
        write_ultra_shadow_report(report)
        auto_state["ultra_shadow_report_cycle"] = cycle
        auto_state["ultra_shadow_report_at"] = report.get("generated_at")
        auto_state["ultra_shadow_report_status"] = report.get("status", "unknown")
        save_auto_state(auto_state)
        log(
            f"Ultra/shadow evidence report: status={report.get('status')} "
            f"dump_files={(report.get('dump_coverage') or {}).get('files_scanned', 0)}",
            cycle,
        )
    except Exception as e:
        log(f"ultra/shadow report refresh failed: {e}", cycle)


def maybe_run_historical_research_queue(cycle: int):
    auto_state = load_auto_state()
    health = _api_json("GET", "/api/health")
    if bool(health.get("market_open_now")) or str(health.get("market_session_phase", "")).upper() == "OPEN":
        return
    last_cycle = int(auto_state.get("historical_research_queue_cycle", 0) or 0)
    if cycle != 1 and (cycle - last_cycle) < 10:
        return
    try:
        result = run_next_historical_research(
            max_load=float(os.environ.get("SHAKTI_HISTORICAL_RESEARCH_MAX_LOAD", "4.0")),
            max_lines=int(os.environ.get("SHAKTI_HISTORICAL_RESEARCH_MAX_LINES", "50000")),
        )
        auto_state["historical_research_queue_cycle"] = cycle
        auto_state["historical_research_queue_at"] = result.get("generated_at")
        auto_state["historical_research_queue_status"] = result.get("status")
        auto_state["historical_research_queue_completed"] = result.get("completed", 0)
        auto_state["historical_research_queue_remaining"] = result.get("remaining", 0)
        save_auto_state(auto_state)
        log(
            f"Historical queue: status={result.get('status')} completed={result.get('completed', 0)} "
            f"remaining={result.get('remaining', 0)}",
            cycle,
        )
    except Exception as e:
        log(f"historical research queue failed: {e}", cycle)


def maybe_run_seq_len_sweep(cycle: int):
    auto_state = load_auto_state()
    health = _api_json("GET", "/api/health")
    if bool(health.get("market_open_now")) or str(health.get("market_session_phase", "")).upper() == "OPEN":
        return
    last_cycle = int(auto_state.get("seq_len_sweep_cycle", 0) or 0)
    if cycle != 1 and (cycle - last_cycle) < 120:
        return
    try:
        result = run_next_seq_len_sweep(max_load=float(os.environ.get("SHAKTI_SEQ_SWEEP_MAX_LOAD", "3.5")))
        auto_state["seq_len_sweep_cycle"] = cycle
        auto_state["seq_len_sweep_at"] = result.get("generated_at")
        auto_state["seq_len_sweep_status"] = result.get("status")
        auto_state["seq_len_sweep_tested"] = result.get("tested_lengths", [])
        save_auto_state(auto_state)
        log(
            f"Seq-len sweep: status={result.get('status')} tested={result.get('tested_lengths', [])} "
            f"winner={(result.get('winner') or {}).get('seq_len')}", cycle,
        )
    except Exception as e:
        log(f"seq-len sweep failed: {e}", cycle)


def maybe_run_dump_replay_queue(cycle: int):
    """Advance one real historical replay job only after market close."""
    auto_state = load_auto_state()
    queue_state_path = OUTPUT_DIR / "dump_replay_runner_state.json"
    queue_state = {}
    try:
        queue_state = json.loads(queue_state_path.read_text()) if queue_state_path.exists() else {}
    except Exception:
        queue_state = {}
    active = queue_state.get("active") if isinstance(queue_state.get("active"), dict) else {}
    if not active and cycle != 1 and cycle % 10 != 0:
        return
    try:
        result = run_next_dump_replay(
            max_load=float(os.environ.get("SHAKTI_DUMP_REPLAY_MAX_LOAD", "4.0"))
        )
        auto_state["dump_replay_queue_cycle"] = cycle
        auto_state["dump_replay_queue_at"] = datetime.now().isoformat()
        auto_state["dump_replay_queue_status"] = result.get("status", "unknown")
        auto_state["dump_replay_queue_active"] = result.get("active", {})
        auto_state["dump_replay_queue_promotion_allowed"] = False
        save_auto_state(auto_state)
        log(
            f"Dump replay queue: status={result.get('status')} "
            f"job={(result.get('active') or {}).get('job', '')}",
            cycle,
        )
    except Exception as e:
        log(f"dump replay queue failed: {e}", cycle)


def maybe_run_offmarket_backtesting(cycle: int):
    auto_state = load_auto_state()
    health_payload = _api_json("GET", "/api/health")
    session_phase = str(health_payload.get("market_session_phase", "") or "").upper()
    market_open = bool(health_payload.get("market_open_now", False))
    last_cycle = int(auto_state.get("offmarket_backtest_cycle", 0) or 0)
    if market_open or session_phase == "OPEN":
        if cycle % 5 == 0:
            try:
                live = build_live_pick_guard_report()
                auto_state["live_pick_guard_at"] = live.get("generated_at")
                auto_state["live_pick_guard_allowed"] = sum(
                    1 for p in (live.get("picks", []) or []) if p.get("allowed_for_live_pick")
                )
                save_auto_state(auto_state)
                log(f"Live pick guard updated: allowed={auto_state['live_pick_guard_allowed']}", cycle)
            except Exception as e:
                log(f"live pick guard failed: {e}", cycle)
        return
    if cycle != 1 and (cycle - last_cycle) < 30:
        return
    try:
        report = build_offmarket_ops_reports()
        auto_state["offmarket_backtest_cycle"] = cycle
        auto_state["offmarket_backtest_at"] = report.get("generated_at")
        auto_state["offmarket_backtest_watchlist"] = (report.get("offmarket_backtest", {}) or {}).get("watchlist_count", 0)
        auto_state["model_mistake_watch_count"] = (report.get("mistakes", {}) or {}).get("mistake_watch_count", 0)
        auto_state["live_pick_guard_allowed"] = (report.get("live_pick", {}) or {}).get("allowed", 0)
        save_auto_state(auto_state)
        log(
            f"Offmarket backtest updated: watchlist={auto_state['offmarket_backtest_watchlist']} "
            f"mistakes={auto_state['model_mistake_watch_count']} "
            f"live_allowed={auto_state['live_pick_guard_allowed']}",
            cycle,
        )
    except Exception as e:
        log(f"offmarket backtest failed: {e}", cycle)


def _hermes_worker(prompt: str, cycle: int):
    """Run Ollama directly in background thread, store result in cache"""
    global _hermes_cache
    try:
        response = _ollama_chat(prompt, strict=False)
        stale_claims = _detect_stale_claims(response)
        if stale_claims:
            log(f"HALLUCINATION_GUARD retry: {', '.join(stale_claims)}", cycle)
            _compact_runtime_memory()
            retry_prompt = (
                prompt
                + "\n\nHALLUCINATION_GUARD_RETRY:\n"
                + "Previous output conflicted with verified project files. "
                + "Use only the evidence in this prompt. Mark unsupported claims as UNVERIFIED. "
                + f"Implemented feature summary: {_implemented_feature_summary()}.\n"
            )
            response = _ollama_chat(retry_prompt, strict=True)
            stale_retry = _detect_stale_claims(response)
            if stale_retry:
                auto_state = load_auto_state()
                auto_state["hermes_guard_reject_cycle"] = cycle
                auto_state["hermes_guard_reject_at"] = datetime.now().isoformat()
                auto_state["hermes_guard_conflicts"] = stale_retry
                auto_state["hermes_guard_ollama_unloaded"] = _unload_ollama_model()
                save_auto_state(auto_state)
                response = (
                    "HALLUCINATION_GUARD: rejected LLM output after retry. "
                    f"Conflicts: {', '.join(stale_retry)}. "
                    "Use deterministic fallback plan and verified files only."
                )

        _hermes_cache.update({
            "result": response[:3000],
            "cycle": cycle,
            "running": False,
            "consumed": False,
        })
    except Exception as e:
        _hermes_cache.update({"result": f"ERROR: {str(e)[:200]}", "cycle": cycle, "running": False, "consumed": False})


def call_hermes_async(prompt: str, cycle: int):
    """Start Hermes in background thread"""
    global _hermes_cache
    if _hermes_cache.get("running"):
        return  # Already running
    _hermes_cache.update({"result": None, "cycle": cycle, "running": True, "consumed": True})
    t = threading.Thread(target=_hermes_worker, args=(prompt, cycle), daemon=True)
    t.start()


def get_hermes_result() -> Optional[str]:
    """Get cached Hermes result if ready"""
    global _hermes_cache
    if not _hermes_cache.get("running") and _hermes_cache.get("result") and not _hermes_cache.get("consumed"):
        return _hermes_cache["result"]
    return None


def mark_hermes_result_consumed():
    global _hermes_cache
    _hermes_cache["consumed"] = True


def _extract_tree_insights(model_path: str, model_label: str, sample_size: int = 150) -> str:
    """Sample trees from XGBoost JSON model and extract structural insights."""
    try:
        import xgboost as xgb
        import numpy as np
        from collections import Counter

        if not os.path.exists(model_path):
            return f"  {model_label}: model file not found"

        bst = xgb.Booster()
        bst.load_model(model_path)
        total = len(bst.get_dump(with_stats=True))

        dump = bst.get_dump(with_stats=True, dump_format='json')
        total_trees = len(dump)
        n = min(sample_size, total_trees)
        idxs = np.linspace(0, total_trees - 1, n, dtype=int)

        depths = []
        leaf_vals = []
        f0_splits = Counter()
        all_splits = Counter()
        max_depth_seen = 0

        for i in idxs:
            tree = json.loads(dump[i])
            stack = [tree]
            while stack:
                node = stack.pop()
                if 'leaf' in node:
                    leaf_vals.append(node['leaf'])
                else:
                    d = node.get('depth', 0)
                    depths.append(d)
                    if d > max_depth_seen:
                        max_depth_seen = d
                    feat = node.get('split', '?')
                    all_splits[feat] += 1
                    if d == 0:
                        f0_splits[feat] += 1
                    for c in node.get('children', []):
                        stack.append(c)

        avg_d = float(np.mean(depths)) if depths else 0
        std_d = float(np.std(depths)) if depths else 0
        leaf_mu = float(np.mean(leaf_vals)) if leaf_vals else 0
        leaf_sd = float(np.std(leaf_vals)) if leaf_vals else 0

        top_f0 = f0_splits.most_common(5)
        top_all = all_splits.most_common(5)

        # Leaf distribution summary
        pct_pos = sum(1 for v in leaf_vals if v > 0) / max(len(leaf_vals), 1) * 100
        pct_neg = sum(1 for v in leaf_vals if v < 0) / max(len(leaf_vals), 1) * 100

        # Feature index → name mapping (57 features × 20 lags = 1140)
        _BASE_FEATURES = [
            "sma_9", "ema_9", "ema_21", "trend_strength_20",
            "momentum_3", "momentum_5", "sma_20", "momentum_10",
            "rsi_14", "macd_hist", "iv_change_1d",
            "atr_5", "atr_normalized", "rolling_std_5", "high_low_range",
            "close_vs_range", "volatility_regime", "intraday_volatility",
            "obv_5", "obv_slope_3", "force_index", "ease_of_movement",
            "volume_price_trend",
            "iv_rank_ce", "iv_rank_pe", "iv_percentile_ce", "iv_percentile_pe",
            "iv_skew", "pcr_volume", "pcr_oi",
            "ce_atm_corr_5", "pe_atm_corr_5", "ce_otm_divergence", "pe_otm_divergence",
            "volume_ma_ratio_3", "oi_ma_ratio_3", "volume_spike", "oi_spike",
            "volume_oi_correlation_5", "oi_change_momentum",
            "underlying_return_1d", "underlying_volatility_5", "underlying_trend_5",
            "option_underlying_beta_5", "moneyness", "time_to_expiry_norm",
            "strike_underlying_ratio", "implied_leverage", "delta_proxy",
            "late_day_momentum_4", "intraday_volatility_15m", "close_vwap_gap_15m",
            "trend_alignment_15m_daily",
            "obi_dhan", "obi_proxy",
            "hour_sin", "hour_cos",
        ]
        _N_FEAT = len(_BASE_FEATURES)  # 57

        def _feat_name(fid: str) -> str:
            """Convert 'f1134' to 'lag19_close_vwap_gap_15m'"""
            if not fid.startswith('f'):
                return fid
            try:
                idx = int(fid[1:])
                lag = idx // _N_FEAT
                fi = idx % _N_FEAT
                return f"lag{lag:02d}_{_BASE_FEATURES[fi]}"
            except:
                return fid

        def _fmt_splits(splits):
            return ", ".join(f"{_feat_name(f)}({c})" for f, c in splits)

        lines = [
            f"  {model_label}: {total_trees}trees, sampled={n}",
            f"    avg_depth={avg_d:.2f}±{std_d:.2f}, max_depth={max_depth_seen}",
            f"    leaf_val: μ={leaf_mu:.4f}±{leaf_sd:.4f}  (+{pct_pos:.0f}% / -{pct_neg:.0f}%)",
            f"    top_1st_splits: {_fmt_splits(top_f0)}",
            f"    top_all_splits: {_fmt_splits(top_all)}",
        ]
        return "\n".join(lines)
    except Exception as e:
        return f"  {model_label}: error — {str(e)[:100]}"


def analyze_brain_gaps() -> Dict[str, Any]:
    """Read brain_details key files and extract gaps"""
    gaps = {"features": [], "models": [], "signals": [], "execution": []}
    live_feature_gaps = _actual_feature_gaps()
    needs_medium_windows = any("medium windows" in gap for gap in live_feature_gaps)

    manifest = BRAIN_DETAILS / "duckdb_chunk_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        issues = data.get("known_issues", {})
        for k, v in issues.items():
            issue_text = f"{k}: {v}"
            lowered = issue_text.lower()
            if "oscillator" in lowered and not any("oscillators" in gap for gap in live_feature_gaps):
                continue
            if "iv change" in lowered and not any("iv_change_1d" in gap for gap in live_feature_gaps):
                continue
            if (
                any(token in lowered for token in ("short windows", "short_windows", "10-20-30", "medium-long"))
                and not needs_medium_windows
            ):
                continue
            gaps["features"].append(issue_text)

    gaps["features"].extend(live_feature_gaps)

    ff = BRAIN_DETAILS / "FILTER_FINDINGS_latest.json"
    if ff.exists():
        try:
            data = json.loads(ff.read_text())
            if isinstance(data, dict):
                gaps["signals"].append(f"Total findings: {data.get('total_findings', '?')}")
                gaps["signals"].append(f"Denoise pass: {data.get('denoise_pass_rate', '?')}%")
        except:
            pass

    ctx = BRAIN_DETAILS / "07_ACTIVE_CONTEXT.md"
    if ctx.exists():
        text = ctx.read_text()
        for line in text.split("\n")[:50]:
            if any(w in line.lower() for w in ["issue", "gap", "problem", "fix", "todo"]):
                gaps["execution"].append(line.strip()[:120])

    return gaps


def hermes_deep_analysis(cycle: int, regimes: Dict, options: Dict,
                          drift: Dict, brain_gaps: Dict) -> Dict:
    """Call Hermes for deep analysis + improvement plan (full context)"""
    import json, glob

    regimes_summary = ", ".join([
        f"{k.replace('_regime','')}={v.get('regime','?')}"
        for k, v in regimes.items() if isinstance(v, dict) and "regime" in v
    ])
    metrics = drift.get("metrics", {})
    sym_count = len(options.get("symbol_analysis", {}))

    # --- Load full system state ---
    try:
        dna = json.load(open(PROJECT_ROOT / "system_dna.json"))
        mh = dna.get("model_health", {})
        m = mh.get("metrics", {})
    except:
        mh = {}
        m = {}
    intraday = m.get("intraday", {})
    eod = m.get("eod", {})

    # --- Model details (prefer live intraday metrics when available) ---
    src = "intraday" if intraday else str(mh.get("data_source_used", "eod")).lower()
    src_metrics = intraday if intraday else (eod if eod else m)
    src_seq = mh.get("seq_len", 20)
    metrics_str = "; ".join(f"{k}={v:.4f}" for k, v in sorted(src_metrics.items())
                             if isinstance(v, float) and k != "seq_len")

    # --- Feature importances top 5 per model ---
    fi = mh.get("feature_importances", {})
    fi_lines = []
    for mk in ["direction", "spike", "gain", "stop"]:
        imp = fi.get(mk, {})
        top = sorted(imp.items(), key=lambda x: -x[1])[:5]
        if top:
            fi_lines.append(f"  {mk}: " + ", ".join(f"{n}={v:.4f}" for n, v in top))
    fi_text = "\n".join(fi_lines)

    # --- Brain gaps ---
    all_gaps = []
    for k, v in brain_gaps.items():
        if isinstance(v, list) and v:
            all_gaps.append(f"{k}: {v[:3]}")
    gaps_text = "; ".join(all_gaps) if all_gaps else "none"

    # --- Tree structure insights ---
    tree_insights = _extract_tree_insights(
        str(PROJECT_ROOT / "models" / "direction_model.json"), "direction"
    )
    smart_patterns = _load_latest_research_artifact("auto_pattern_report_latest.json")
    effort_result = _load_latest_research_artifact("effort_result_report_latest.json")
    offmarket_backtest = _load_latest_research_artifact("offmarket_backtest_latest.json")
    mistake_report = _load_latest_research_artifact("model_mistake_report_latest.json")
    governor_summary = _governor_prompt_summary()
    pattern_lines = []
    for row in (smart_patterns.get("patterns", []) or [])[:3]:
        if not isinstance(row, dict):
            continue
        pattern_lines.append(
            f"  {row.get('symbol','?')} {row.get('side','?')} "
            f"{row.get('seq_bucket','?')} {row.get('vol_bucket','?')} {row.get('oi_bucket','?')} "
            f"hour={row.get('hour','?')} hit1p5={row.get('hit_rate_1p5x','?')}"
        )
    pattern_text = "\n".join(pattern_lines) if pattern_lines else "  no recent smart patterns"
    effort_lines = []
    for row in (effort_result.get("patterns", []) or [])[:3]:
        if not isinstance(row, dict):
            continue
        effort_lines.append(
            f"  {row.get('symbol','?')} {row.get('side','?')} "
            f"{row.get('label','?')} {row.get('effort','?')} {row.get('result','?')} "
            f"hour={row.get('hour','?')} cont={row.get('continuation_rate_1p5','?')}"
        )
    effort_text = "\n".join(effort_lines) if effort_lines else "  no recent effort-result patterns"
    backtest_lines = []
    for row in (offmarket_backtest.get("top_watchlist", []) or [])[:3]:
        if not isinstance(row, dict):
            continue
        key = row.get("key", {}) or {}
        holdout = row.get("holdout", {}) or {}
        backtest_lines.append(
            f"  {key.get('symbol','?')} {key.get('side','?')} "
            f"{key.get('seq_bucket','?')} {key.get('vol_bucket','?')} {key.get('oi_bucket','?')} "
            f"hour={key.get('hour','?')} grade={row.get('grade','?')} "
            f"holdout_rows={holdout.get('rows','?')} hit1p5={holdout.get('hit_rate_1p5x','?')}"
        )
    backtest_text = "\n".join(backtest_lines) if backtest_lines else "  no walk-forward watchlist candidates"
    mistake_lines = []
    for row in (mistake_report.get("mistake_watch", []) or [])[:3]:
        if not isinstance(row, dict):
            continue
        mistake_lines.append(
            f"  {row.get('symbol','?')} {row.get('side','?')} "
            f"trades={row.get('trades','?')} win_rate={row.get('win_rate','?')} "
            f"avg_pnl={row.get('avg_pnl','?')}"
        )
    mistake_text = "\n".join(mistake_lines) if mistake_lines else "  no current model mistake watchlist"

    prompt = f"""System data for analysis:

Cycle {cycle} | Data source: {src} (seq_len={src_seq})
Regimes: {regimes_summary}
Symbols: {sym_count} | Drift: {drift.get('drift_score', 0)}
Gaps: {gaps_text}

Model metrics: {metrics_str}

Top features:
{fi_text}

Tree analysis:
{tree_insights}

Recent seq-length pattern mining:
{pattern_text}

Recent effort-result proxy mining:
{effort_text}

Off-market walk-forward validation:
{backtest_text}

Model mistake feedback:
{mistake_text}

Model governor:
{governor_summary}

Trained: {mh.get('training_timestamp', '?')[:10]} | Profile: {mh.get('retrain_profile', '?')} | N_FEAT: {mh.get('n_de_features', 55)}
Already implemented features: {_implemented_feature_summary()}

Hard rule: do not recommend adding RSI_14, MACD_HIST, IV_CHANGE_1D, or rolling windows already listed above.
Hard rule: true order-flow, hidden liquidity, aggressor side, and absorption require bid/ask/depth/tick-side evidence; otherwise call them proxies.
Hard rule: walk-forward validation beats recent discovery; do not promote rejected patterns.
Hard rule: model governor beats model confidence. No live-ready, auto-trade-safe, active-skill, or old-model-promotion claim unless the governor summary permits it.
Hard rule: virtual/backtest success must be net-after-cost with brokerage, charges, and slippage stress.
Hard rule: if calling a model mistake, separate clean-model failure from feed, runtime, gate, stale context, and cost/slippage issues.

=== PRODUCE IMPROVEMENT PLAN ===
Respond in this exact structure:

1. MODEL HEALTH DIAGNOSIS — For each model (direction, spike, gain, stop), assess:
   - Is the CV metric above random? Above min threshold?
   - Are top features meaningful or just noise?
   - Overfitting signs (test vs CV gap)?

   TREE ANALYSIS — Use the TREE STRUCTURE section to assess:
   - avg_depth > 5 + max_depth > 8 → model memorizing noise
   - leaf_val mu near 0 with large +/-sd → low conviction predictions
   - top_1st_splits concentrated in 1-2 features → fragile, over-relies on single signal
   - all_splits diversity (many features used) vs concentration (same 3-5 features)

2. FEATURE ENGINEERING AUDIT — Based on feature importances:
   - Which features are most predictive?
   - Which low-importance features could be removed?
   - What's missing (new features to add)?

3. DATA CHUNK GAPS — Based on available DuckDB chunks:
   - Are there symbol groups or time horizons we're not using?
   - Should we expand training data?

4. TOP 3 IMPROVEMENTS — Ranked by expected impact:
   - 1. (highest impact)
   - 2. (medium impact) 
   - 3. (lower impact)

5. RETRAIN RECOMMENDATION — Specific params to change:
   - For which model?
   - Change what parameters?
   - Expected effect?

6. MONITORING — What to watch in the next 24h cycles?

Keep the analysis concise (under 500 words). Focus on actionable items."""

    log(f"Hermes deep analysis triggered...", cycle)

    # Clear RAM before Hermes call (prevents OOM with local model).
    _compact_runtime_memory()
    log(f"RAM cleared before Hermes", cycle)

    # Generate immediate fallback plan (always available)
    plan = generate_fallback_plan(cycle, regimes, brain_gaps, drift)

    # FIRST read previous result, THEN start new thread
    hermes_result = get_hermes_result()
    debug_cache = dict(_hermes_cache)
    log(f"Hermes cache: running={debug_cache.get('running')} prev_result={debug_cache.get('result') is not None}", cycle)

    if hermes_result and not hermes_result.startswith("TIMEOUT"):
        # We have a response from the PREVIOUS Hermes call
        plan["hermes_response"] = hermes_result
        plan["response_cycle"] = debug_cache.get("cycle", "?")
        log(f"Hermes response from cycle {plan.get('response_cycle')}: {hermes_result[:100]}...", cycle)
    else:
        plan["hermes_response"] = "Hermes running in background — will be ready next deep cycle"

    # Start NEW Hermes call for NEXT deep cycle
    auto_state = load_auto_state()
    guard_cycle = int(auto_state.get("hermes_guard_reject_cycle", 0) or 0)
    guard_cooldown = int(os.environ.get("SHAKTI_HERMES_GUARD_COOLDOWN_CYCLES", "30") or 30)
    if guard_cycle and (cycle - guard_cycle) < guard_cooldown:
        remaining = guard_cooldown - (cycle - guard_cycle)
        plan["hermes_guard"] = {
            "status": "cooldown",
            "reject_cycle": guard_cycle,
            "cycles_remaining": remaining,
            "conflicts": auto_state.get("hermes_guard_conflicts", []),
        }
        plan["hermes_response"] = (
            "HALLUCINATION_GUARD cooldown active — skipping LLM deep call and using deterministic fallback."
        )
        log(f"HALLUCINATION_GUARD cooldown active: remaining_cycles={remaining}", cycle)
        return plan

    call_hermes_async(prompt, cycle)

    return plan


def generate_fallback_plan(cycle: int, regimes: Dict,
                            brain_gaps: Dict, drift: Dict) -> Dict:
    """Generate an improvement plan without LLM"""
    direction_below_random = drift.get("metrics", {}).get("direction_balanced_accuracy", 0.5) < 0.5
    spikes_weak = drift.get("metrics", {}).get("spike_f1", 0.5) < 0.35
    smart_patterns = _load_latest_research_artifact("auto_pattern_report_latest.json")
    effort_result = _load_latest_research_artifact("effort_result_report_latest.json")
    tree_audit = _load_latest_research_artifact("model_tree_audit_latest.json")
    offmarket_backtest = _load_latest_research_artifact("offmarket_backtest_latest.json")
    mistake_report = _load_latest_research_artifact("model_mistake_report_latest.json")

    recommendations = []
    if direction_below_random:
        recommendations.append("RETRAIN direction model with relaxed regularization (min_child_weight=12→6, reg_alpha=1.6→0.5)")
    if spikes_weak:
        recommendations.append("RETRAIN spike model with more spike samples — current 0.307 F1 needs 2x training data")
    for row in (offmarket_backtest.get("top_watchlist", []) or [])[:2]:
        key = row.get("key", {}) if isinstance(row, dict) else {}
        holdout = row.get("holdout", {}) if isinstance(row, dict) else {}
        if key:
            recommendations.append(
                "WALK_FORWARD watchlist: "
                f"{key.get('symbol')} {key.get('side')} {key.get('seq_bucket')} "
                f"{key.get('vol_bucket')} {key.get('oi_bucket')} hour={key.get('hour')} "
                f"holdout_hit={holdout.get('hit_rate_1p5x')}"
            )
    for row in (mistake_report.get("mistake_watch", []) or [])[:2]:
        if isinstance(row, dict):
            recommendations.append(
                f"MISTAKE_GUARD {row.get('symbol')} {row.get('side')}: "
                f"win_rate={row.get('win_rate')} avg_pnl={row.get('avg_pnl')} "
                "require walk-forward confirmation"
            )
    for rec in (smart_patterns.get("recommendations", []) or [])[:2]:
        recommendations.append(f"RESEARCH_ONLY smart discovery until walk-forward confirms: {rec}")
    for rec in (effort_result.get("recommendations", []) or [])[:2]:
        recommendations.append(f"RESEARCH_ONLY effort-result proxy until cost/replay confirms: {rec}")
    for model_name, audit in list((tree_audit.get("audits", {}) or {}).items())[:4]:
        if not isinstance(audit, dict):
            continue
        for rec in (audit.get("recommendations", []) or [])[:1]:
            if rec != "tree_health_ok: no obvious structural overfit signal from sampled trees":
                recommendations.append(f"{model_name}: {rec}")
    recommendations.extend(_actual_feature_gaps())
    recommendations.append("AUDIT redundant or placeholder features before retrain and keep only gaps still missing in system_dna.json")

    return {
        "cycle": cycle,
        "timestamp": datetime.now().isoformat(),
        "recommendations": recommendations[:6],
        "priority": "RETRAIN > ADD FEATURES > FIX SIGNALS",
        "retrain_profile": "LAST_180D_DEEP_SCAN (Best)",
        "retrain_params": "Direction: lr=0.02, max_depth=4, min_child_weight=6, reg_alpha=0.5, reg_lambda=3.0",
    }


def refresh_brain_details():
    """Refresh brain_details files with latest system data"""
    try:
        subprocess.run(
            ["python3", str(PROJECT_ROOT / "generate_brain_details.py")],
            capture_output=True, timeout=30, cwd=str(PROJECT_ROOT)
        )
    except Exception as e:
        log(f"brain_details refresh failed: {e}", 0)

def run_cycle(cycle: int, brain_gaps: Dict, memory: MemoryGuardian) -> Dict:
    """Run one 1-min analysis cycle"""
    log(f"=== CYCLE {cycle} ===", cycle)
    maybe_recover_live_gateway(cycle)
    memory.wait_if_needed()
    try:
        apple_policy = apply_cycle_policy(cycle=cycle, write_report=(cycle == 1 or cycle % 30 == 0))
        policy = apple_policy.get("policy", {}) if isinstance(apple_policy, dict) else {}
        if policy:
            log(
                f"Apple Silicon policy: mode={policy.get('mode')} "
                f"duckdb_threads={policy.get('duckdb_threads')} reason={policy.get('reason')}",
                cycle,
            )
            if policy.get("mode") == "cooldown" and float(
                ((apple_policy.get("capabilities") or {}).get("runtime") or {}).get("memory", {}).get("available_gb", 0.0) or 0.0
            ) < 3.0:
                unloaded = _unload_ollama_model()
                log(f"Apple Silicon cooldown: Ollama unload={'ok' if unloaded else 'not_running_or_failed'}", cycle)
    except Exception as e:
        log(f"Apple Silicon policy skipped: {type(e).__name__}: {str(e)[:120]}", cycle)

    # Refresh brain_details every cycle
    refresh_brain_details()
    nightly_status = maybe_run_nightly_dhan_eod_backfill(cycle)
    if nightly_status.get("status") in {"started_backfill", "started_post_audit", "skipped_non_trading_day", "failed_final", "blocked_auth"}:
        log(f"Nightly Dhan/EOD lane: {nightly_status.get('status')}", cycle)
    maybe_run_smart_research(cycle)
    maybe_run_offmarket_backtesting(cycle)
    maybe_run_chunked_dump_research(cycle)
    maybe_run_historical_research_queue(cycle)
    maybe_run_seq_len_sweep(cycle)
    maybe_run_dump_replay_queue(cycle)
    maybe_refresh_ultra_shadow_report(cycle)
    maybe_generate_skill_candidates(cycle)
    maybe_run_live_self_training(cycle)

    dq = DuckDBChunkQuery()
    try:
        # Phase 1: Regime detection
        detector = RegimeDetector(dq)
        regimes = detector.detect_all()
        regime_str = DigestGenerator()._summarize_regimes(regimes)
        log(f"Regimes: {regime_str}", cycle)

        # Phase 2: Options analysis
        analyzer = OptionsAnalyzer(dq)
        options = analyzer.analyze_all()
        log(f"Analyzed {len(options.get('symbol_analysis',{}))} symbols", cycle)

        # Phase 3: Model drift
        drift = ModelDriftAnalyzer().analyze()
        model_str = DigestGenerator()._summarize_model(drift)
        log(f"Models: {model_str}", cycle)

        # Phase 4: Generate digest + morning plan
        digest_gen = DigestGenerator()
        digest = digest_gen.generate(cycle, regimes, options, drift)
        for w in digest["warnings"]:
            log(f"WARNING: {w}", cycle)
        digest_gen.write_digest(cycle, digest)
        digest_gen.generate_morning_plan(cycle, regimes, options, drift)
        log(f"Morning plan updated", cycle)

        # Phase 5: Every 5th cycle — Hermes deep analysis
        plan = {}
        if cycle % 5 == 0:
            log(f"=== DEEP ANALYSIS (every 5th cycle) ===", cycle)
            plan = hermes_deep_analysis(cycle, regimes, options, drift, brain_gaps)

            # Save improvement plan
            plan_path = OUTPUT_DIR / f"improvement_plan_c{cycle:04d}.json"
            plan_path.write_text(json.dumps(plan, indent=2, default=str))

            # Log top recommendations
            for i, rec in enumerate(plan.get("recommendations", [])[:3]):
                log(f"REC #{i+1}: {rec}", cycle)

            # Check if Hermes result ready — if so, also save a real plan
            hres = get_hermes_result()
            if hres and not hres.startswith("Hermes running"):
                real_plan = dict(plan)
                real_plan["hermes_response"] = hres
                real_plan["response_cycle"] = cycle
                real_plan_path = OUTPUT_DIR / f"improvement_plan_c{cycle:04d}_hermes.json"
                real_plan_path.write_text(json.dumps(real_plan, indent=2, default=str))
                mark_hermes_result_consumed()
                log(f"Hermes result saved for cycle {cycle}", cycle)

        # Non-deep cycles: check if previous Hermes result came in late
        else:
            hres = get_hermes_result()
            if hres and not hres.startswith("Hermes running") and not hres.startswith("ERROR"):
                last_deep = (cycle // 5) * 5
                real_plan_path = OUTPUT_DIR / f"improvement_plan_c{last_deep:04d}_hermes.json"
                if not real_plan_path.exists():
                    # Load the original plan and add Hermes response
                    orig_path = OUTPUT_DIR / f"improvement_plan_c{last_deep:04d}.json"
                    if orig_path.exists():
                        import copy
                        try:
                            orig = json.loads(orig_path.read_text())
                            real_plan = dict(orig)
                            real_plan["hermes_response"] = hres
                            real_plan["response_cycle"] = cycle
                            real_plan_path.write_text(json.dumps(real_plan, indent=2, default=str))
                            mark_hermes_result_consumed()
                            log(f"Hermes result saved late for cycle {last_deep}", cycle)
                        except:
                            pass
                else:
                    mark_hermes_result_consumed()

        return {"regimes": regime_str, "models": model_str, "plan": plan}

    except Exception as e:
        log(f"CYCLE FAILED: {e}", cycle)
        import traceback
        traceback.print_exc()
        return {"error": str(e)[:100]}
    finally:
        dq.close()
        memory.auto_gc()


def run_1min_loop(max_cycles: int = 0):
    """Run loop every 1 minute"""
    cycle = load_cycle()
    memory = MemoryGuardian(max_ram_gb=float(os.environ.get("SHAKTI_LOOP_MAX_RAM_GB", "10.0")))

    # Pre-load brain gaps once
    log("Loading brain_details gaps...")
    brain_gaps = analyze_brain_gaps()
    gaps_count = sum(len(v) for v in brain_gaps.values())
    log(f"Found {gaps_count} gaps across {len(brain_gaps)} categories")
    for cat, items in brain_gaps.items():
        if items:
            log(f"  {cat}: {len(items)} items — {items[0][:80]}")

    log(f"=== 1-MIN LOOP STARTED (max_cycles={max_cycles or 'infinite'}) ===")
    cycles_run = 0

    while True:
        if max_cycles and cycles_run >= max_cycles:
            log(f"Reached {max_cycles} cycles — stopping")
            break

        result = run_cycle(cycle, brain_gaps, memory)
        save_state(cycle)
        # Update heartbeat for watchdog
        try:
            (PROJECT_ROOT / ".hermes_loop_heartbeat").write_text(datetime.now().isoformat())
        except Exception:
            pass
        cycle += 1
        cycles_run += 1

        # Check if we need to stop
        if max_cycles and cycles_run >= max_cycles:
            break

        # Wait 1 minute (in 10s increments for responsive shutdown)
        next_run = datetime.now() + timedelta(minutes=1)
        log(f"Next cycle at {next_run.strftime('%H:%M:%S')}", cycle)
        try:
            for _ in range(6):
                time.sleep(10)
        except BaseException:
            log(f"Sleep interrupted, exiting loop")
            raise

    log(f"=== LOOP COMPLETE: {cycles_run} cycles ===")


if __name__ == "__main__":
    import argparse
    import fcntl
    parser = argparse.ArgumentParser(description="1-Min Enhanced Loop")
    parser.add_argument("--cycles", type=int, default=0, help="Run N cycles then stop (0=infinite)")
    args = parser.parse_args()

    # Prevent launchd/screen/manual starts from creating competing state writers.
    lock_path = PROJECT_ROOT / ".hermes_1min_loop.lock"
    lock_handle = lock_path.open("a+")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("Another 1-min loop already holds the singleton lock; exiting")
        raise SystemExit(0)

    PID_FILE.write_text(str(os.getpid()))

    try:
        run_1min_loop(max_cycles=args.cycles)
    except KeyboardInterrupt:
        log("Interrupted by user")
    finally:
        if PID_FILE.exists():
            PID_FILE.unlink()
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()
