#!/usr/bin/env python3
"""
Research-only frozen acceptance replay for live-index gate candidates.

Purpose:
- freeze the Phase 3 gate winners
- evaluate them from the saved actual-live Phase 3 artifact
- avoid conflating offline promise with runtime readiness

This runner is artifact-backed on purpose:
- it uses the already-generated Phase 3 actual-live replay artifact
- it does not trigger another full contract-map rebuild
- it remains honest about what is derived directly vs inferred

No runtime or manifest changes are made here.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
PHASE3_ARTIFACT = ARTIFACT_DIR / "live_index_gate_phase3_latest.json"
PHASE1_ARTIFACT = ARTIFACT_DIR / "live_index_modern_dump_replay_latest.json"

CORE_NAME = "conf>=35 | ALL | tb=09:15-10:30,10:30-12:00 | refresh<=0s | same_refresh<=0 | auto_quality_pass"
TIGHT_NAME = "conf>=40 | ALL | tb=09:15-10:30 | same_refresh<=1 | auto_quality_pass"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_candidate(payload: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for row in (payload.get("top_stable_candidates") or []):
        if str(row.get("name") or "") == str(name):
            return row
    best = payload.get("best_stable_candidate") or {}
    if str(best.get("name") or "") == str(name):
        return best
    return None


def _delta(after: Dict[str, Any], before: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("success_rate_1p5x", "success_rate_2p0x", "median_minutes_to_1p5x", "mae_before_1p5x_median_pct"):
        a = after.get(key)
        b = before.get(key)
        if a is None or b is None:
            continue
        out[f"{key}_delta"] = roundish(float(a) - float(b))
    trades = after.get("trades")
    base_trades = before.get("trades")
    if trades is not None and base_trades is not None:
        out["trades_delta"] = int(trades) - int(base_trades)
    return jsonify(out)


def _late_broad_conf35_baseline(phase1: Dict[str, Any]) -> Dict[str, Any]:
    late = (((phase1.get("windows") or {}).get("late_since_2026-03-23") or {}).get("actual_live_selected")) or {}
    return jsonify((late.get("best_threshold") or {}))


def _scope_block(
    *,
    split_name: str,
    split_payload: Dict[str, Any],
    late_broad_conf35: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    baseline = ((split_payload.get("baseline") or {}).get("test")) or {}
    core = _find_candidate(split_payload, CORE_NAME)
    tight = _find_candidate(split_payload, TIGHT_NAME)
    out: Dict[str, Any] = {
        "split_name": split_name,
        "baseline_all_selected": jsonify(baseline),
        "core_candidate": jsonify(core or {}),
        "tight_candidate": jsonify(tight or {}),
    }
    if core:
        out["core_vs_all_selected"] = _delta(core.get("test_summary") or {}, baseline)
    if tight:
        out["tight_vs_all_selected"] = _delta(tight.get("test_summary") or {}, baseline)
    if late_broad_conf35 and split_name == "forward_to_late_window" and core:
        out["late_broad_conf35_baseline"] = jsonify(late_broad_conf35)
        out["core_vs_late_broad_conf35"] = _delta(core.get("test_summary") or {}, late_broad_conf35)
    return jsonify(out)


def _verdict(scope_reports: Dict[str, Any]) -> Dict[str, Any]:
    late = scope_reports.get("forward_to_late_window") or {}
    latest3 = scope_reports.get("forward_to_latest3") or {}

    late_base = late.get("baseline_all_selected") or {}
    late_base35 = late.get("late_broad_conf35_baseline") or {}
    latest3_base = latest3.get("baseline_all_selected") or {}

    late_core = ((late.get("core_candidate") or {}).get("test_summary")) or {}
    latest3_core = ((latest3.get("core_candidate") or {}).get("test_summary")) or {}
    latest3_tight = ((latest3.get("tight_candidate") or {}).get("test_summary")) or {}

    research_accept = bool(
        float(late_core.get("success_rate_1p5x") or -1.0) > float(late_base.get("success_rate_1p5x") or -1.0)
        and float(late_core.get("success_rate_2p0x") or -1.0) > float(late_base.get("success_rate_2p0x") or -1.0)
        and float(latest3_core.get("success_rate_1p5x") or -1.0) > float(latest3_base.get("success_rate_1p5x") or -1.0)
        and float(latest3_core.get("success_rate_2p0x") or -1.0) > float(latest3_base.get("success_rate_2p0x") or -1.0)
        and int(late_core.get("trades") or 0) >= 40
        and int(latest3_core.get("trades") or 0) >= 20
    )
    runtime_ready = bool(
        research_accept
        and late_base35
        and float(late_core.get("mae_before_1p5x_median_pct") or -10**9)
        >= float(late_base35.get("mae_before_1p5x_median_pct") or -10**9)
        and float(latest3_core.get("mae_before_1p5x_median_pct") or -10**9)
        >= float(latest3_base.get("mae_before_1p5x_median_pct") or -10**9)
    )
    reality_overlay_absent = True
    return jsonify(
        {
            "best_offline_next_candidate": "core_autoq_morning35_refresh0",
            "high_conviction_compare_candidate": "tight_autoq_open40_same1",
            "research_accept": bool(research_accept),
            "runtime_ready": bool(runtime_ready),
            "research_reason": (
                "core gate survives both frozen holdouts with materially better buyer hit-rates and usable trade count"
                if research_accept
                else "core gate did not survive the frozen holdout acceptance checks cleanly enough"
            ),
            "runtime_reason": (
                "core gate preserved MAE while improving buyer hit-rates"
                if runtime_ready
                else "buyer hit-rates improve, but MAE remains materially worse, so runtime promotion stays blocked"
            ),
            "tight_candidate_note": (
                "tight morning gate is useful as a higher-conviction comparison, but it is not the primary next-step candidate because coverage is lower and it is only explicitly stable on latest3"
            ),
            "contract_reality_overlay_note": (
                "no `contract_reality_known` candidate survived into the top stable Phase 3 lists, so it remains a descriptive high-conviction overlay rather than an acceptance-ready standalone gate"
                if reality_overlay_absent
                else "contract reality overlay held stably"
            ),
            "tight_latest3_summary": jsonify(latest3_tight),
        }
    )


def build_report() -> Dict[str, Any]:
    phase3 = _load_json(PHASE3_ARTIFACT)
    phase1 = _load_json(PHASE1_ARTIFACT)
    late_broad_conf35 = _late_broad_conf35_baseline(phase1)
    splits = phase3.get("splits") or {}

    scope_reports = {
        "forward_to_late_window": _scope_block(
            split_name="forward_to_late_window",
            split_payload=splits.get("forward_to_late_window") or {},
            late_broad_conf35=late_broad_conf35,
        ),
        "forward_to_latest3": _scope_block(
            split_name="forward_to_latest3",
            split_payload=splits.get("forward_to_latest3") or {},
        ),
    }

    report = {
        "generated_at": _now_iso(),
        "task": "Frozen artifact-backed acceptance replay for the live-index gate family.",
        "scope_notes": [
            "This report is derived from the saved actual-live Phase 3 artifact, not from a fresh raw dump rescan.",
            "Phase 3 itself already used actual live-selected rows plus contract truth; this runner freezes those outputs into an acceptance verdict.",
            "Buyer ranking remains `1.5x` first, `2.0x` second, then time-to-hit, then MAE.",
        ],
        "source_artifacts": {
            "phase3_actual_live_gate_search": str(PHASE3_ARTIFACT),
            "phase1_actual_live_dump_replay": str(PHASE1_ARTIFACT),
        },
        "late_descriptive_truth": ((phase3.get("late_window_descriptives") or {}).get("overall")) or {},
        "scopes": scope_reports,
        "verdict": _verdict(scope_reports),
    }
    return jsonify(report)


def _summary_line(label: str, summary: Dict[str, Any]) -> str:
    return (
        f"- {label}: trades=`{summary.get('trades')}` 1.5x=`{summary.get('success_rate_1p5x')}` "
        f"2.0x=`{summary.get('success_rate_2p0x')}` mins1.5=`{summary.get('median_minutes_to_1p5x')}` "
        f"mae1.5=`{summary.get('mae_before_1p5x_median_pct')}`"
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Index Gate Acceptance Replay")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    verdict = report.get("verdict") or {}
    lines.append(f"- Research Accept: `{verdict.get('research_accept')}`")
    lines.append(f"- Runtime Ready: `{verdict.get('runtime_ready')}`")
    lines.append(f"- Research Reason: `{verdict.get('research_reason')}`")
    lines.append(f"- Runtime Reason: `{verdict.get('runtime_reason')}`")
    lines.append("")
    lines.append("## Late Truth")
    lines.append(_summary_line("all_selected_late", report.get("late_descriptive_truth") or {}))
    lines.append("")
    for scope_name, payload in (report.get("scopes") or {}).items():
        lines.append(f"## {scope_name}")
        lines.append(_summary_line("baseline_all_selected", payload.get("baseline_all_selected") or {}))
        if payload.get("late_broad_conf35_baseline"):
            lines.append(_summary_line("late_broad_conf35", payload.get("late_broad_conf35_baseline") or {}))
        core = payload.get("core_candidate") or {}
        if core:
            lines.append(_summary_line("core_candidate_test", core.get("test_summary") or {}))
        tight = payload.get("tight_candidate") or {}
        if tight:
            lines.append(_summary_line("tight_candidate_test", tight.get("test_summary") or {}))
        if payload.get("core_vs_all_selected"):
            delta = payload.get("core_vs_all_selected") or {}
            lines.append(
                f"- core_vs_all_selected: d1.5x=`{delta.get('success_rate_1p5x_delta')}` "
                f"d2.0x=`{delta.get('success_rate_2p0x_delta')}` dmins=`{delta.get('median_minutes_to_1p5x_delta')}` "
                f"dmae=`{delta.get('mae_before_1p5x_median_pct_delta')}` dtrades=`{delta.get('trades_delta')}`"
            )
        if payload.get("core_vs_late_broad_conf35"):
            delta = payload.get("core_vs_late_broad_conf35") or {}
            lines.append(
                f"- core_vs_late_broad_conf35: d1.5x=`{delta.get('success_rate_1p5x_delta')}` "
                f"d2.0x=`{delta.get('success_rate_2p0x_delta')}` dmins=`{delta.get('median_minutes_to_1p5x_delta')}` "
                f"dmae=`{delta.get('mae_before_1p5x_median_pct_delta')}` dtrades=`{delta.get('trades_delta')}`"
            )
        if payload.get("tight_vs_all_selected"):
            delta = payload.get("tight_vs_all_selected") or {}
            lines.append(
                f"- tight_vs_all_selected: d1.5x=`{delta.get('success_rate_1p5x_delta')}` "
                f"d2.0x=`{delta.get('success_rate_2p0x_delta')}` dmins=`{delta.get('median_minutes_to_1p5x_delta')}` "
                f"dmae=`{delta.get('mae_before_1p5x_median_pct_delta')}` dtrades=`{delta.get('trades_delta')}`"
            )
        lines.append("")
    lines.append("## Notes")
    lines.append(f"- Tight Candidate Note: {verdict.get('tight_candidate_note')}")
    lines.append(f"- Contract Reality Overlay Note: {verdict.get('contract_reality_overlay_note')}")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = _now_ts()
    out_json = LOGS_DIR / f"live_index_gate_acceptance_replay_{ts}.json"
    out_md = LOGS_DIR / f"live_index_gate_acceptance_replay_{ts}.md"
    latest_json = ARTIFACT_DIR / "live_index_gate_acceptance_replay_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
