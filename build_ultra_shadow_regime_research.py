#!/usr/bin/env python3
"""Compose current and archived ultra/shadow evidence into one read-only report."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_output"
ART = ROOT / "artifacts" / "research"

SOURCES = {
    "system_dna": ROOT / "system_dna.json",
    "current_ultra_manifest": ROOT / "models/ultra_hybrid/ultra_hybrid_manifest.json",
    "shadow_manifest": ROOT / "models/ultra_hybrid_shadow/ultra_hybrid_manifest_shadow.json",
    "active_context": ROOT / "brain_details/07_ACTIVE_CONTEXT.md",
    "dump_inventory": OUT / "chunked_dump_research_latest.json",
    "dump_replay_queue": OUT / "dump_replay_runner_state.json",
    "walk_forward": OUT / "offmarket_backtest_latest.json",
    "tree_audit": OUT / "model_tree_audit_latest.json",
    "model_mistakes": OUT / "model_mistake_report_latest.json",
    "shadow_ultra_compare": ART / "shadow_ultra_past_compare_latest.json",
    "ultra_tree_inspection": ART / "ultra_tree_inspection_latest.json",
    "modern_dump_replay": ART / "live_index_modern_dump_replay_latest.json",
    "cepe_old_dump_compare": ART / "cepe_specialist_old_dump_compare_latest.json",
    "cepe_dump_router_compare": ART / "cepe_specialist_dump_router_compare_latest.json",
}


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def source_meta(path: Path, now: datetime) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    modified = datetime.fromtimestamp(path.stat().st_mtime)
    payload = load_json(path) if path.suffix == ".json" else {}
    generated = payload.get("generated_at")
    age_days = max(0.0, (now - modified).total_seconds() / 86400.0)
    return {
        "path": str(path),
        "exists": True,
        "modified_at": modified.isoformat(),
        "generated_at": generated,
        "age_days": round(age_days, 2),
        "evidence_class": "historical_replay_only" if path.is_relative_to(ART) else "current_or_operational",
    }


def build_report() -> dict[str, Any]:
    now = datetime.now()
    dna = load_json(SOURCES["system_dna"])
    health = dna.get("model_health", {}) if isinstance(dna.get("model_health"), dict) else {}
    dump = load_json(SOURCES["dump_inventory"])
    replay = load_json(SOURCES["dump_replay_queue"])
    walk = load_json(SOURCES["walk_forward"])
    trees = load_json(SOURCES["tree_audit"])
    sources = {name: source_meta(path, now) for name, path in SOURCES.items()}

    validated = walk.get("validated", []) if isinstance(walk.get("validated"), list) else []
    by_grade: dict[str, int] = {}
    for row in validated:
        grade = str(row.get("grade", "unknown")) if isinstance(row, dict) else "unknown"
        by_grade[grade] = by_grade.get(grade, 0) + 1

    tree_watch = []
    for name, audit in (trees.get("audits", {}) or {}).items():
        if not isinstance(audit, dict):
            continue
        recs = [str(x) for x in audit.get("recommendations", [])]
        if any("fragility" in rec or "depth_high" in rec or "conviction_low" in rec for rec in recs):
            tree_watch.append({
                "model": name,
                "first_split_concentration": audit.get("first_split_concentration"),
                "recommendations": recs,
            })

    historical = [name for name, meta in sources.items() if meta.get("evidence_class") == "historical_replay_only"]
    stale_historical = [name for name in historical if float(sources[name].get("age_days", 0)) > 30]
    replay_completed = replay.get("completed", []) if isinstance(replay.get("completed"), list) else []
    replay_failed = replay.get("failed", []) if isinstance(replay.get("failed"), list) else []
    replay_active = replay.get("active", {}) if isinstance(replay.get("active"), dict) else {}
    replay_total = len(replay.get("queue", []) if isinstance(replay.get("queue"), list) else [])
    verdict = {
        "current_model": "keep_guarded",
        "historical_dump_findings": "replayed_not_promoted" if replay_total and len(replay_completed) >= replay_total else "replay_pending",
        "tree_changes": "calibrate_or_ablate_then_walk_forward",
        "live_promotion": "reject_without_current_replay_and_cost_proof",
    }
    return {
        "generated_at": now.isoformat(),
        "status": "ok" if all(sources[k].get("exists") for k in ("system_dna", "dump_inventory", "walk_forward", "tree_audit")) else "partial",
        "safety": "read_only_research_no_model_or_broker_change",
        "model_contract": {
            "seq_len": int(health.get("seq_len", 20) or 20),
            "forward_window": int(health.get("forward_window", 3) or 3),
        },
        "source_inventory": sources,
        "dump_coverage": {
            "status": dump.get("status"),
            "scan_mode": dump.get("scan_mode"),
            "files_scanned": dump.get("file_count_scanned", 0),
            "size_mb": dump.get("total_size_mb_top_files", 0),
            "by_kind": dump.get("by_kind", {}),
            "meaning": "inventory and chunk plan; not proof every dump was replayed",
        },
        "dump_replay": {
            "queue_total": replay_total,
            "completed": len(replay_completed),
            "failed": len(replay_failed),
            "active_job": replay_active.get("job"),
            "promotion_allowed": False,
            "meaning": "completed runner evidence only; still requires clean-session, sample, holdout, and cost validation",
        },
        "walk_forward": {
            "lookback_days": walk.get("lookback_days"),
            "holdout_days": walk.get("holdout_days"),
            "date_count": walk.get("date_count"),
            "holdout_date_range": walk.get("holdout_date_range"),
            "candidate_count": walk.get("candidate_count"),
            "grades": by_grade,
            "meaning": "current DuckDB seq_len/forward_window pattern validation; separate from archived dump replay",
        },
        "tree_forensics": {"models_flagged": tree_watch, "meaning": "structural diagnostics, not causal or trading proof"},
        "historical_replay": {
            "artifacts": historical,
            "stale_over_30_days": stale_historical,
            "meaning": "old-output replay and router evidence must be rerun/aligned before current-model conclusions",
        },
        "verdict": verdict,
        "next_steps": [
            "Finish the checkpointed archived-session replay queue in date chunks and retain clean/dirty masks.",
            "Split CE/PE, time bucket, 1.5x/2.0x, regime, and execution-cost metrics.",
            "Compare current model predictions on the same rows; do not compare raw old/new feature indices.",
            "Ablate flagged tree features or regularize only in a challenger, then use purged walk-forward validation.",
            "Promote nothing until current holdout, slippage/brokerage stress, and live feed gates agree.",
        ],
    }


def write_report(report: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ultra_shadow_regime_research_latest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    d = report["dump_coverage"]
    w = report["walk_forward"]
    lines = [
        "# Ultra-Shadow Regime Research",
        "",
        f"Generated: {report['generated_at']}",
        f"Status: {report['status']}",
        f"Contract: seq_len={report['model_contract']['seq_len']}, forward_window={report['model_contract']['forward_window']}",
        "",
        "## Coverage",
        f"- Dump inventory: {d['files_scanned']} files, {d['size_mb']} MB, mode={d['scan_mode']}.",
        "- Inventory does not mean every dump has been replayed.",
        f"- Replay queue: {report['dump_replay']['completed']}/{report['dump_replay']['queue_total']} completed; active={report['dump_replay']['active_job'] or 'none'}; promotion=false.",
        f"- DuckDB walk-forward: {w['date_count']} dates, holdout={w['holdout_date_range']}, grades={w['grades']}.",
        "- Archived replay artifacts older than 30 days are historical evidence only.",
        "",
        "## Verdict",
    ]
    lines.extend(f"- {k}: {v}" for k, v in report["verdict"].items())
    lines.extend(["", "## Next Steps"])
    lines.extend(f"- {step}" for step in report["next_steps"])
    (OUT / "ultra_shadow_regime_research_latest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    result = build_report()
    write_report(result)
    print(json.dumps(result, indent=2))
