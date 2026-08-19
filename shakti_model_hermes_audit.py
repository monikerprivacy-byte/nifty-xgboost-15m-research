#!/usr/bin/env python3
from __future__ import annotations

import json
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
API_BASE = "http://127.0.0.1:8900"


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _api_json(route: str) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{API_BASE}{route}", timeout=8) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _tail_jsonl(path: Path, n: int = 5) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: deque[str] = deque(maxlen=n)
    try:
        with path.open("r", errors="replace") as f:
            for line in f:
                if line.strip():
                    rows.append(line)
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for line in rows:
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def _metric_flag(value: Any, good: float, weak: float, higher_is_better: bool = True) -> str:
    try:
        v = float(value)
    except Exception:
        return "unknown"
    if higher_is_better:
        if v >= good:
            return "good"
        if v >= weak:
            return "borderline"
        return "weak"
    if v <= good:
        return "good"
    if v <= weak:
        return "borderline"
    return "weak"


def build_model_hermes_audit() -> Dict[str, Any]:
    health = _api_json("/api/health")
    state = _api_json("/api/state")
    dna = _load_json(PROJECT_ROOT / "system_dna.json")
    smart = _load_json(OUTPUT_DIR / "smart_research_latest.json")
    tree = _load_json(OUTPUT_DIR / "model_tree_audit_latest.json")
    candidates = _load_json(OUTPUT_DIR / "skill_candidates_latest.json")
    offmarket = _load_json(OUTPUT_DIR / "offmarket_backtest_latest.json")
    mistake_report = _load_json(OUTPUT_DIR / "model_mistake_report_latest.json")
    live_pick = _load_json(OUTPUT_DIR / "live_pick_guard_latest.json")
    auto = _load_json(PROJECT_ROOT / ".hermes_auto_ops_state.json")

    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    metrics = mh.get("metrics", {}) if isinstance(mh, dict) else {}
    intraday = metrics.get("intraday", {}) if isinstance(metrics.get("intraday"), dict) else {}
    eod = metrics.get("eod", {}) if isinstance(metrics.get("eod"), dict) else {}
    learning = state.get("learning", {}) if isinstance(state.get("learning"), dict) else {}

    snapshot_path = Path(str(learning.get("live_intraday_snapshot_path") or PROJECT_ROOT / "data/live_intraday_snapshots.jsonl"))
    snapshot_tail = _tail_jsonl(snapshot_path, n=3)
    latest_snapshot_iso = ""
    if snapshot_tail:
        latest_snapshot_iso = str(snapshot_tail[-1].get("ts_iso") or "")

    findings: List[Dict[str, Any]] = []
    intraday_dir_ba = intraday.get("direction_balanced_accuracy")
    summary_dir_ba = metrics.get("direction_balanced_accuracy")
    eod_dir_ba = eod.get("direction_balanced_accuracy")
    spike_audit = (tree.get("audits", {}) or {}).get("spike", {}) if isinstance(tree, dict) else {}
    spike_conc = float(spike_audit.get("first_split_concentration", 0.0) or 0.0)

    findings.append({
        "severity": "info",
        "area": "model",
        "finding": "intraday_direction_signal",
        "status": _metric_flag(intraday_dir_ba, good=0.60, weak=0.53),
        "evidence": {"intraday_direction_balanced_accuracy": intraday_dir_ba},
    })
    findings.append({
        "severity": "warn" if _metric_flag(summary_dir_ba, good=0.58, weak=0.52) != "good" else "info",
        "area": "model",
        "finding": "summary_direction_signal_borderline",
        "status": _metric_flag(summary_dir_ba, good=0.58, weak=0.52),
        "evidence": {"summary_direction_balanced_accuracy": summary_dir_ba},
    })
    findings.append({
        "severity": "warn" if _metric_flag(eod_dir_ba, good=0.53, weak=0.48) == "weak" else "info",
        "area": "model",
        "finding": "eod_direction_signal_weak",
        "status": _metric_flag(eod_dir_ba, good=0.53, weak=0.48),
        "evidence": {"eod_direction_balanced_accuracy": eod_dir_ba},
    })
    findings.append({
        "severity": "warn" if spike_conc > 0.45 else "info",
        "area": "tree",
        "finding": "spike_root_split_concentration",
        "status": "fragile" if spike_conc > 0.45 else "ok",
        "evidence": {
            "first_split_concentration": spike_conc,
            "top_first_splits": spike_audit.get("top_first_splits", [])[:3],
        },
    })

    same_day_samples = int(learning.get("live_last_samples", 0) or 0)
    live_model_loaded = bool(learning.get("live_model_loaded", False))
    findings.append({
        "severity": "warn" if not live_model_loaded or same_day_samples == 0 else "info",
        "area": "live_learning",
        "finding": "live_adaptive_model_not_loaded_today",
        "status": "not_loaded" if not live_model_loaded else "loaded",
        "evidence": {
            "live_last_training_status": learning.get("live_last_training_status"),
            "live_last_samples": same_day_samples,
            "latest_snapshot_iso": latest_snapshot_iso,
            "snapshot_path": str(snapshot_path),
        },
    })

    guard_cycle = int(auto.get("hermes_guard_reject_cycle", 0) or 0)
    current_cycle = int(_load_json(PROJECT_ROOT / ".hermes_loop_state.json").get("cycle", 0) or 0)
    cooldown_remaining = max(0, 30 - max(0, current_cycle - guard_cycle)) if guard_cycle else 0
    findings.append({
        "severity": "info" if cooldown_remaining else "warn",
        "area": "hermes",
        "finding": "hallucination_guard",
        "status": "cooldown" if cooldown_remaining else "ready",
        "evidence": {
            "reject_cycle": guard_cycle,
            "current_cycle": current_cycle,
            "cooldown_remaining": cooldown_remaining,
            "conflicts": auto.get("hermes_guard_conflicts", []),
        },
    })

    candidate_count = int(candidates.get("candidate_count", 0) or 0)
    findings.append({
        "severity": "info",
        "area": "skills",
        "finding": "skill_factory_drafts",
        "status": "drafts_available" if candidate_count else "no_candidate",
        "evidence": {
            "candidate_count": candidate_count,
            "draft_files": candidates.get("draft_files", []),
            "promotion_allowed": candidates.get("promotion_allowed", False),
        },
    })

    watchlist_count = len(offmarket.get("top_watchlist", []) or []) if isinstance(offmarket, dict) else 0
    findings.append({
        "severity": "info" if watchlist_count else "warn",
        "area": "backtest",
        "finding": "offmarket_walk_forward_watchlist",
        "status": "watchlist_available" if watchlist_count else "no_validated_watchlist",
        "evidence": {
            "watchlist_count": watchlist_count,
            "top_watchlist": (offmarket.get("top_watchlist", []) or [])[:2] if isinstance(offmarket, dict) else [],
        },
    })
    mistake_count = len(mistake_report.get("mistake_watch", []) or []) if isinstance(mistake_report, dict) else 0
    findings.append({
        "severity": "warn" if mistake_count else "info",
        "area": "mistake_feedback",
        "finding": "model_mistake_watchlist",
        "status": "mistakes_detected" if mistake_count else "clean",
        "evidence": {
            "mistake_watch_count": mistake_count,
            "mistake_watch": (mistake_report.get("mistake_watch", []) or [])[:3] if isinstance(mistake_report, dict) else [],
        },
    })
    live_allowed = sum(1 for p in (live_pick.get("picks", []) or []) if isinstance(p, dict) and p.get("allowed_for_live_pick"))
    findings.append({
        "severity": "info",
        "area": "live_pick",
        "finding": "live_pick_guard_allowed",
        "status": "allowed_candidates" if live_allowed else "blocked_or_market_closed",
        "evidence": {
            "allowed": live_allowed,
            "top_picks": (live_pick.get("picks", []) or [])[:3] if isinstance(live_pick, dict) else [],
        },
    })

    actions = [
        "Backtest the NIFTY CE sequence candidate on walk-forward days before promotion.",
        "Reduce spike model root-split fragility around lag19_close_vwap_gap_15m using colsample/subsample or feature-family ablation.",
        "Fix live same-day snapshot capture before expecting live_adaptive_model.json to update.",
        "Keep Hermes LLM in cooldown when it fails proxy wording; use deterministic fallback reports meanwhile.",
    ]

    payload = {
        "generated_at": datetime.now().isoformat(),
        "runtime": {
            "health_checked_at": health.get("checked_at"),
            "market_session_phase": health.get("market_session_phase"),
            "errors_count": health.get("errors_count"),
            "performance_mode": health.get("performance_mode"),
            "prediction_loop_mode": health.get("prediction_loop_mode"),
            "feed_quality_poor_count": health.get("feed_quality_poor_count"),
        },
        "model_metrics": {
            "intraday": intraday,
            "eod": eod,
            "summary": {k: metrics.get(k) for k in (
                "direction_balanced_accuracy", "direction_f1", "spike_f1",
                "spike_balanced_accuracy", "gain_rmse", "stop_rmse"
            )},
            "seq_len": mh.get("seq_len"),
            "forward_window": mh.get("forward_window"),
            "training_timestamp": mh.get("training_timestamp"),
        },
        "smart_research": {
            "patterns": len((smart.get("pattern_report", {}) or {}).get("patterns", []) or []),
            "effort_result_patterns": len((smart.get("effort_result_report", {}) or {}).get("patterns", []) or []),
            "top_pattern": ((smart.get("pattern_report", {}) or {}).get("patterns", []) or [None])[0],
        },
        "offmarket_backtest": {
            "watchlist_count": watchlist_count,
            "top_watchlist": (offmarket.get("top_watchlist", []) or [])[:3] if isinstance(offmarket, dict) else [],
        },
        "model_mistakes": {
            "mistake_watch_count": mistake_count,
            "mistake_watch": (mistake_report.get("mistake_watch", []) or [])[:5] if isinstance(mistake_report, dict) else [],
        },
        "live_pick_guard": {
            "allowed": live_allowed,
            "top_picks": (live_pick.get("picks", []) or [])[:5] if isinstance(live_pick, dict) else [],
        },
        "findings": findings,
        "actions": actions,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "model_hermes_audit_latest.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    _write_markdown(payload)
    return payload


def _write_markdown(payload: Dict[str, Any]) -> None:
    lines = [
        "# SHAKTI Model + Hermes Audit",
        "",
        f"Generated: `{payload.get('generated_at')}`",
        "",
        "## Runtime",
    ]
    for k, v in (payload.get("runtime", {}) or {}).items():
        lines.append(f"- {k}: `{v}`")
    lines.extend(["", "## Findings"])
    for item in payload.get("findings", []) or []:
        lines.append(
            f"- [{item.get('severity')}] {item.get('area')} / {item.get('finding')}: "
            f"`{item.get('status')}`"
        )
    lines.extend(["", "## Actions"])
    for action in payload.get("actions", []) or []:
        lines.append(f"- {action}")
    (OUTPUT_DIR / "model_hermes_audit_latest.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    print(json.dumps(build_model_hermes_audit(), indent=2, default=str))
