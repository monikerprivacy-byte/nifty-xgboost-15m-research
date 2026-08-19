#!/usr/bin/env python3
from __future__ import annotations

import gc
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
SYSTEM_DNA = PROJECT_ROOT / "system_dna.json"
SKILL_DRAFT_DIR = Path.home() / ".hermes" / "skill-drafts"
CANDIDATE_INDEX = OUTPUT_DIR / "skill_candidates_latest.json"
GOVERNOR_REVIEW = OUTPUT_DIR / "hermes_model_governor_review_latest.json"


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _low_cpu_ok(max_load: float = 4.0) -> tuple[bool, str]:
    try:
        load_1m = os.getloadavg()[0]
        return load_1m <= max_load, f"load_1m={load_1m:.2f}, max={max_load:.2f}"
    except Exception as e:
        return True, f"load_unknown:{type(e).__name__}"


def _current_feature_names() -> set[str]:
    dna = _load_json(SYSTEM_DNA)
    return {str(x).lower() for x in (dna.get("features_list", []) or [])}


def _artifact_status(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    return {
        "path": str(path),
        "exists": True,
        "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
        "bytes": path.stat().st_size,
    }


def _governor_status() -> Dict[str, Any]:
    gov = _load_json(GOVERNOR_REVIEW)
    if not gov:
        return {"exists": False, "path": str(GOVERNOR_REVIEW), "promotion_allowed": False}
    return {
        "exists": True,
        "path": str(GOVERNOR_REVIEW),
        "overall_verdict": gov.get("overall_verdict", "unknown"),
        "live_pick_allowed": ((gov.get("current_runtime_evidence", {}) or {}).get("live_pick_allowed")),
        "skill_candidate_status": ((gov.get("offmarket_and_skill_status", {}) or {}).get("skill_candidate_status")),
        "skill_promotion_allowed": bool((gov.get("offmarket_and_skill_status", {}) or {}).get("skill_promotion_allowed", False)),
        "promotion_allowed": False,
    }


def _candidate_from_pattern(pattern: Dict[str, Any], effort: Dict[str, Any]) -> Dict[str, Any]:
    label = str(effort.get("label") or "sequence-pattern").lower().replace("_", "-")
    symbol = str(pattern.get("symbol") or effort.get("symbol") or "market").lower()
    side = str(pattern.get("side") or effort.get("side") or "option").lower()
    skill_name = f"candidate-shakti-{symbol}-{side}-{label}"
    title = skill_name[:58].strip("-")
    trigger_label = label.replace("-", " ")
    return {
        "name": title,
        "status": "draft",
        "reason": "validated_report_candidate",
        "trigger": f"research {symbol.upper()} {side.upper()} {trigger_label}",
        "pattern": pattern,
        "effort_result": effort,
        "evidence": [
            str(OUTPUT_DIR / "auto_pattern_report_latest.json"),
            str(OUTPUT_DIR / "effort_result_report_latest.json"),
            str(OUTPUT_DIR / "model_tree_audit_latest.json"),
            str(GOVERNOR_REVIEW),
            str(SYSTEM_DNA),
        ],
        "promotion_allowed": False,
        "promotion_rule": "manual validation required before active Hermes skill promotion",
    }


def _candidate_from_backtest(row: Dict[str, Any]) -> Dict[str, Any]:
    key = row.get("key", {}) or {}
    symbol = str(key.get("symbol") or "market").lower()
    side = str(key.get("side") or "option").lower()
    grade = str(row.get("grade") or "watch").lower()
    name = f"candidate-shakti-{symbol}-{side}-walk-forward-{grade}"[:58].strip("-")
    return {
        "name": name,
        "status": "draft",
        "reason": "walk_forward_validated_candidate",
        "trigger": f"research {symbol.upper()} {side.upper()} walk-forward {grade}",
        "pattern": {
            "symbol": key.get("symbol", ""),
            "side": key.get("side", ""),
            "hour": key.get("hour", ""),
            "seq_bucket": key.get("seq_bucket", ""),
            "vol_bucket": key.get("vol_bucket", ""),
            "oi_bucket": key.get("oi_bucket", ""),
            "rows": (row.get("holdout", {}) or {}).get("rows", 0),
            "hit_rate_1p5x": (row.get("holdout", {}) or {}).get("hit_rate_1p5x", 0.0),
            "avg_fwd_ret": (row.get("holdout", {}) or {}).get("avg_fwd_ret", 0.0),
        },
        "effort_result": {},
        "backtest": row,
        "evidence": [
            str(OUTPUT_DIR / "offmarket_backtest_latest.json"),
            str(OUTPUT_DIR / "auto_pattern_report_latest.json"),
            str(OUTPUT_DIR / "model_tree_audit_latest.json"),
            str(GOVERNOR_REVIEW),
            str(SYSTEM_DNA),
        ],
        "promotion_allowed": False,
        "promotion_rule": "manual validation required before active Hermes skill promotion",
    }


def _render_draft(candidate: Dict[str, Any]) -> str:
    pattern = candidate.get("pattern", {}) or {}
    effort = candidate.get("effort_result", {}) or {}
    backtest = candidate.get("backtest", {}) or {}
    train = backtest.get("train", {}) if isinstance(backtest, dict) else {}
    holdout = backtest.get("holdout", {}) if isinstance(backtest, dict) else {}
    name = candidate.get("name", "candidate-shakti-pattern")
    generated_at = datetime.now().isoformat()
    evidence_paths = "\n".join(f"- `{path}`" for path in candidate.get("evidence", []) or [])
    return f"""---
name: {name}
description: Draft-only SHAKTI research candidate generated from verified pattern reports. Do not activate until validation and manual promotion are complete.
---

# {name}

## Status
- generated_at: `{generated_at}`
- promotion_status: `draft`
- promotion_allowed: `false`

## Trigger
Use only for: `{candidate.get("trigger", "research this pattern")}`.

## Evidence
{evidence_paths}

## Observed Pattern
- symbol: `{pattern.get("symbol", effort.get("symbol", "?"))}`
- side: `{pattern.get("side", effort.get("side", "?"))}`
- hour: `{pattern.get("hour", effort.get("hour", "?"))}`
- sequence_bucket: `{pattern.get("seq_bucket", "?")}`
- volume_bucket: `{pattern.get("vol_bucket", effort.get("effort", "?"))}`
- oi_bucket: `{pattern.get("oi_bucket", effort.get("oi", "?"))}`
- rows: `{pattern.get("rows", effort.get("rows", 0))}`
- hit_rate_1p5x: `{pattern.get("hit_rate_1p5x", "?")}`
- effort_result_label: `{effort.get("label", "proxy_unavailable")}`
- continuation_rate_1p5: `{effort.get("continuation_rate_1p5", "?")}`

## Walk-Forward Validation
- grade: `{backtest.get("grade", "not_available")}`
- train_rows: `{train.get("rows", "?")}`
- train_hit_rate_1p5x: `{train.get("hit_rate_1p5x", "?")}`
- holdout_rows: `{holdout.get("rows", "?")}`
- holdout_hit_rate_1p5x: `{holdout.get("hit_rate_1p5x", "?")}`
- holdout_avg_fwd_ret: `{holdout.get("avg_fwd_ret", "?")}`

## Procedure
1. Re-read the evidence files and confirm timestamps are current.
2. Verify fields in DuckDB schema before using any column.
3. Treat effort-result and order-flow language as proxy unless bid/ask/depth/tick-side data exists.
4. Backtest with `seq_len` and `forward_window` from `system_dna.json`.
5. Reject if sample size drops below the configured minimum or forward result weakens.
6. Read `shakti-model-governor` and keep this draft inactive while live-pick or promotion guards block.

## Stop Rules
- Stop if live API and project files disagree.
- Stop if a feature is already present but this draft says to add it.
- Stop if this draft becomes a live trading instruction.
- Stop if evidence files are stale or missing.
- Stop if `/Users/shakti/shakti_project/research_output/hermes_model_governor_review_latest.json` says live execution is locked or promotion is not allowed.
"""


def build_skill_candidates(max_load: float = 4.0, force: bool = False) -> Dict[str, Any]:
    ok, load_reason = _low_cpu_ok(max_load=max_load)
    if not force and not ok:
        result = {
            "generated_at": datetime.now().isoformat(),
            "status": "skipped_high_load",
            "reason": load_reason,
            "candidates": [],
        }
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        CANDIDATE_INDEX.write_text(json.dumps(result, indent=2) + "\n")
        return result

    smart = _load_json(OUTPUT_DIR / "smart_research_latest.json")
    offmarket = _load_json(OUTPUT_DIR / "offmarket_backtest_latest.json")
    pattern_report = smart.get("pattern_report", {}) if isinstance(smart, dict) else {}
    effort_report = smart.get("effort_result_report", {}) if isinstance(smart, dict) else {}
    patterns: List[Dict[str, Any]] = [
        p for p in (pattern_report.get("patterns", []) or [])
        if isinstance(p, dict) and int(p.get("rows", 0) or 0) >= 20
    ]
    efforts: List[Dict[str, Any]] = [
        e for e in (effort_report.get("patterns", []) or [])
        if isinstance(e, dict)
        and str(e.get("label", "")) != "NO_EDGE"
        and int(e.get("rows", 0) or 0) >= 20
        and float(e.get("continuation_rate_1p5", 0.0) or 0.0) >= 0.55
    ]

    candidates: List[Dict[str, Any]] = []
    watchlist = [
        row for row in (offmarket.get("top_watchlist", []) or [])
        if isinstance(row, dict) and row.get("grade") in {"candidate", "watch"}
    ]
    if watchlist:
        candidates.append(_candidate_from_backtest(watchlist[0]))
    elif patterns:
        best_pattern = patterns[0]
        matching_efforts = [
            e for e in efforts
            if e.get("symbol") == best_pattern.get("symbol")
            and e.get("side") == best_pattern.get("side")
        ]
        best_effort = matching_efforts[0] if matching_efforts else {}
        candidates.append(_candidate_from_pattern(best_pattern, best_effort))

    features = _current_feature_names()
    rejected: List[Dict[str, Any]] = []
    validated: List[Dict[str, Any]] = []
    for candidate in candidates:
        text = json.dumps(candidate).lower()
        if ("add rsi" in text or "missing rsi" in text) and "rsi_14" in features:
            rejected.append({**candidate, "status": "rejected", "reason": "stale_rsi_claim"})
            continue
        if ("add macd" in text or "missing macd" in text) and "macd_hist" in features:
            rejected.append({**candidate, "status": "rejected", "reason": "stale_macd_claim"})
            continue
        validated.append(candidate)

    SKILL_DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    draft_files: List[str] = []
    for candidate in validated:
        draft_path = SKILL_DRAFT_DIR / f"{candidate['name']}.md"
        draft_path.write_text(_render_draft(candidate))
        draft_files.append(str(draft_path))

    result = {
        "generated_at": datetime.now().isoformat(),
        "status": "ok",
        "load": load_reason,
        "artifact_status": {
            "smart_research": _artifact_status(OUTPUT_DIR / "smart_research_latest.json"),
            "pattern_report": _artifact_status(OUTPUT_DIR / "auto_pattern_report_latest.json"),
            "effort_result_report": _artifact_status(OUTPUT_DIR / "effort_result_report_latest.json"),
            "tree_audit": _artifact_status(OUTPUT_DIR / "model_tree_audit_latest.json"),
            "model_governor": _artifact_status(GOVERNOR_REVIEW),
        },
        "model_governor": _governor_status(),
        "candidate_count": len(validated),
        "rejected_count": len(rejected),
        "draft_files": draft_files,
        "candidates": validated,
        "rejected": rejected,
        "promotion_allowed": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_INDEX.write_text(json.dumps(result, indent=2) + "\n")
    gc.collect()
    return result


if __name__ == "__main__":
    print(json.dumps(build_skill_candidates(force=True), indent=2))
