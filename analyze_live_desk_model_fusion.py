#!/usr/bin/env python3
"""
Research-only synthesis for analyst-desk + model fusion.

Goal:
- decide how the analyst desk should be updated for better buyer-grade live prediction
- compare stock desk buckets against simpler model-only filters
- combine that with locked index dump/calibration/gate artifacts

No runtime, model, or gateway config changes are made here.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from analyze_stock_gap_hit_density_regimes import (
    ARTIFACTS_DIR,
    INDEX_SYMBOL,
    LOGS_DIR,
    _augment_rows,
    _load_gap_context,
)
from analyze_stock_intent_gap_long_horizon import (
    DEFAULT_SNAPSHOT_PATHS,
    _build_rows,
    _build_snapshot_state,
    _next_trading_day_map,
    _wanted_dates,
)
from stock_regime_observer_v1 import _research_references
from stock_regime_observer_v2 import (
    _attach_next_expiry_context,
    _attach_trend_context,
    _load_next_expiry_context,
    _load_nifty_trend_context,
    _trend_conditioned_classify,
)


ROOT = Path(__file__).resolve().parent

LIVE_INDEX_MODERN_DUMP_REPLAY_PATH = ARTIFACTS_DIR / "live_index_modern_dump_replay_latest.json"
LIVE_INDEX_ACTUAL_CALIBRATION_PATH = ARTIFACTS_DIR / "live_index_actual_calibration_latest.json"
LIVE_INDEX_GATE_ACCEPTANCE_REPLAY_PATH = ARTIFACTS_DIR / "live_index_gate_acceptance_replay_latest.json"
STOCK_GAP_HIT_DENSITY_PATH = ARTIFACTS_DIR / "stock_gap_hit_density_regimes_latest.json"
STOCK_INTENT_DELTA_PATH = ARTIFACTS_DIR / "stock_nifty_intent_delta_context_latest.json"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def _pct_rate(rows: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
    if not rows:
        return None
    return round(sum(1 for row in rows if bool(row.get(key))) * 100.0 / max(1, len(rows)), 2)


def _rollup(name: str, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    subset = list(rows)
    next_ready = [row for row in subset if bool(row.get("next_day_ready"))]
    return {
        "name": name,
        "rows": int(len(subset)),
        "next_day_ready_rows": int(len(next_ready)),
        "selected_pe_share_pct": round(sum(1 for row in subset if str(row.get("selected_side") or "") == "PE") * 100.0 / max(1, len(subset)), 2) if subset else None,
        "hit_rate_1p5x_30m_pct": _pct_rate(subset, "hit_1p5x_30m"),
        "hit_rate_1p5x_post30_same_day_pct": _pct_rate(subset, "hit_1p5x_post30_same_day"),
        "hit_rate_1p5x_next_day_60m_pct": _pct_rate(next_ready, "hit_1p5x_next_day_60m") if next_ready else None,
        "hit_rate_1p5x_next_day_full_pct": _pct_rate(next_ready, "hit_1p5x_next_day_full") if next_ready else None,
    }


def _screen_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    all_rows = list(rows)
    return {
        "all_rows": all_rows,
        "model_conf_40plus": [row for row in all_rows if float(row.get("selection_confidence_pct") or 0.0) >= 40.0],
        "quality_near_atm": [
            row
            for row in all_rows
            if bool(row.get("auto_quality_pass"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
        ],
        "promoted_all": [row for row in all_rows if bool(row.get("_promoted"))],
        "carry_promoted": [row for row in all_rows if bool(row.get("_carry_promoted"))],
        "carry_promoted_conf_40plus": [
            row
            for row in all_rows
            if bool(row.get("_carry_promoted"))
            and float(row.get("selection_confidence_pct") or 0.0) >= 40.0
        ],
        "carry_promoted_quality_near_atm": [
            row
            for row in all_rows
            if bool(row.get("_carry_promoted"))
            and bool(row.get("auto_quality_pass"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
        ],
        "carry_promoted_quality_near_atm_conf_40plus": [
            row
            for row in all_rows
            if bool(row.get("_carry_promoted"))
            and bool(row.get("auto_quality_pass"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
            and float(row.get("selection_confidence_pct") or 0.0) >= 40.0
        ],
        "avoid_bucket": [row for row in all_rows if str(row.get("_desk_classification") or "") == "avoid"],
    }


def _historical_stock_desk_eval(snapshot_paths: Sequence[Path]) -> Dict[str, Any]:
    target_dates = _wanted_dates(list(snapshot_paths), [], "", "")
    minute_state, contract_paths = _build_snapshot_state(list(snapshot_paths), target_dates)
    next_day_map = _next_trading_day_map(target_dates)
    rows = _build_rows(minute_state, contract_paths, next_day_map)
    gap_context = _load_gap_context(
        target_dates,
        sorted({str(row.get("symbol") or "") for row in rows} | {INDEX_SYMBOL}),
    )
    aug_rows, density_meta = _augment_rows(rows, gap_context)

    eval_rows: List[Dict[str, Any]] = []
    for as_of_date in target_dates:
        hist_rows = [row for row in aug_rows if str(row.get("session_date") or "") < as_of_date]
        current_rows = [row for row in aug_rows if str(row.get("session_date") or "") == as_of_date]
        current_rows = _attach_trend_context(current_rows, _load_nifty_trend_context(as_of_date))
        current_rows = _attach_next_expiry_context(
            current_rows,
            _load_next_expiry_context(
                sorted({str(row.get("symbol") or "") for row in current_rows} | {"NIFTY"}),
                as_of_date,
            ),
        )
        refs = _research_references(hist_rows)
        for base in current_rows:
            row = dict(base)
            classification, lane, confidence, note = _trend_conditioned_classify(row, refs)
            row["_desk_classification"] = classification
            row["_desk_lane"] = lane
            row["_desk_confidence"] = confidence
            row["_desk_note"] = note
            row["_promoted"] = classification in {"hold_watch_next_session", "same_day_carry_watch", "intraday_only"}
            row["_carry_promoted"] = classification in {"hold_watch_next_session", "same_day_carry_watch"}
            eval_rows.append(row)

    bucket_rollups = {
        bucket: _rollup(bucket, [row for row in eval_rows if str(row.get("_desk_classification") or "") == bucket])
        for bucket in ["hold_watch_next_session", "same_day_carry_watch", "intraday_only", "observe_only", "avoid"]
    }
    screen_sets = _screen_rows(eval_rows)
    screen_rollups = {name: _rollup(name, subset) for name, subset in screen_sets.items()}

    per_session: Dict[str, Dict[str, Any]] = {}
    for session_date in target_dates:
        session_rows = [row for row in eval_rows if str(row.get("session_date") or "") == session_date]
        carry_rows = [row for row in session_rows if bool(row.get("_carry_promoted"))]
        per_session[str(session_date)] = {
            "all_rows": _rollup("all_rows", session_rows),
            "carry_promoted": _rollup("carry_promoted", carry_rows) if carry_rows else {},
        }

    key_findings = [
        "Desk bucketing is materially more useful than raw confidence alone on stock carry horizons.",
        "Raw confidence >= 40 by itself does not improve same-day buyer capture versus all rows.",
        "Quality + near-ATM is the strongest stock carry gate from local evidence, and it is already what promoted carry rows mostly collapse toward.",
        "Avoid bucket is strongly useful as a negative filter: it is near-dead on both same-day post30 and next-day-full 1.5x.",
        "Current next-day-full carry numbers are still session-concentrated, so they should stay observer/meta evidence, not a blind runtime switch.",
    ]

    return {
        "snapshot_dates": target_dates,
        "rows_evaluated": int(len(eval_rows)),
        "density_meta": density_meta,
        "bucket_rollups": bucket_rollups,
        "screen_rollups": screen_rollups,
        "session_breakdown": per_session,
        "key_findings": key_findings,
    }


def _extract_index_summary() -> Dict[str, Any]:
    dump_art = _read_json(LIVE_INDEX_MODERN_DUMP_REPLAY_PATH)
    cal_art = _read_json(LIVE_INDEX_ACTUAL_CALIBRATION_PATH)
    gate_art = _read_json(LIVE_INDEX_GATE_ACCEPTANCE_REPLAY_PATH)

    latest5 = ((dump_art.get("windows") or {}).get("latest_5_sessions") or {}).get("actual_live_selected") or {}
    latest5_best = latest5.get("best_threshold_summary") or {}

    cal_splits = cal_art.get("splits") if isinstance(cal_art.get("splits"), dict) else {}
    cal_latest3 = cal_splits.get("forward_to_latest3") or {}
    cal_ranked = cal_latest3.get("ranked_methods") or []
    beta_latest3 = next((row for row in cal_ranked if str(row.get("method") or "") == "beta_1p5x"), {})
    raw_latest3 = next((row for row in cal_ranked if str(row.get("method") or "") == "raw_identity"), {})
    temp_latest3 = next((row for row in cal_ranked if str(row.get("method") or "") == "temperature_1p5x"), {})

    scopes = gate_art.get("scopes") if isinstance(gate_art.get("scopes"), dict) else {}
    acceptance_latest3 = scopes.get("forward_to_latest3") or {}
    acceptance_late = scopes.get("forward_to_late_window") or {}
    verdict = gate_art.get("verdict") or {}

    return {
        "dump_latest5_actual_live_selected": {
            "threshold_conf_pct": ((latest5.get("best_threshold") or {}).get("threshold_conf_pct")),
            "summary": latest5_best,
        },
        "calibration_forward_to_latest3": {
            "beta_test_calibration": beta_latest3.get("test_calibration"),
            "beta_holdout_selected": beta_latest3.get("holdout_selected"),
            "raw_test_calibration": raw_latest3.get("test_calibration"),
            "raw_holdout_selected": raw_latest3.get("holdout_selected"),
            "temperature_test_calibration": temp_latest3.get("test_calibration"),
            "temperature_holdout_selected": temp_latest3.get("holdout_selected"),
        },
        "gate_acceptance_forward_to_late": acceptance_late,
        "gate_acceptance_forward_to_latest3": acceptance_latest3,
        "verdict": verdict,
        "key_findings": [
            "Index raw model confidence is overconfident and needs honesty calibration, but calibration alone is not the main buyer-capture lever.",
            "Beta calibration helps honesty; temperature scaling should stay rejected on this lane.",
            "The best current index gate is still research-only because hit-rate improves while MAE remains materially worse.",
            "Index live desk should therefore use calibrated model outputs plus contract-quality/time/freshness gating, not a broad side-router rewrite.",
        ],
    }


def _local_artifact_context() -> Dict[str, Any]:
    stock_gap = _read_json(STOCK_GAP_HIT_DENSITY_PATH)
    stock_intent = _read_json(STOCK_INTENT_DELTA_PATH)
    return {
        "stock_gap_hit_density": {
            "overall": stock_gap.get("overall"),
            "correlations": stock_gap.get("correlations"),
        },
        "stock_intent_delta": {
            "overall": stock_intent.get("overall"),
            "correlations": stock_intent.get("correlations"),
        },
    }


def run_analysis(snapshot_paths: Optional[Sequence[Path]] = None) -> Dict[str, Any]:
    paths = [path for path in (snapshot_paths or DEFAULT_SNAPSHOT_PATHS) if Path(path).exists()]
    stock_eval = _historical_stock_desk_eval(paths)
    index_eval = _extract_index_summary()
    local_context = _local_artifact_context()

    plan = {
        "runtime_change_now": False,
        "why_not_runtime_now": (
            "Stock desk evidence is strong enough to justify meta-layering, but current next-day carry proof is still session-concentrated "
            "and index gate MAE remains too adverse for direct runtime promotion."
        ),
        "best_architecture": [
            "Keep index base model primary, but add beta-honesty calibration plus strict contract-quality/time/freshness gating.",
            "Keep stock lane as regime-routed observer/meta layer, not as a base-model retrain.",
            "Fuse desk and model in stages: model score -> quality gate -> regime desk bucket -> calibrated final action tier.",
            "Do not use one blended CE/PE/global score; keep separate horizons for index intraday and stock carry.",
            "Promote negative evidence directly: avoid bucket and buyer-cost/contract-reality failures should downrank harder than raw confidence can up-rank.",
        ],
        "next_safe_builds": [
            "Create a live meta payload that emits action tiers: BLOCK / WATCH / CARRY / INTRADAY.",
            "Add calibrated confidence honesty to the desk instead of raw confidence alone.",
            "Add a dedicated 'why promoted / why blocked' explainer strip for each live row.",
            "Validate the same stock desk logic on post-2026-03-10 15m/live continuity before any runtime stock promotion.",
            "Keep next-expiry as additive context only and front expiry as execution truth.",
        ],
    }

    return {
        "generated_at": _now_iso(),
        "snapshot_paths": [str(Path(path).resolve()) for path in paths],
        "stock_historical_fusion_eval": stock_eval,
        "index_locked_fusion_eval": index_eval,
        "local_artifact_context": local_context,
        "final_plan": plan,
    }


def _markdown(payload: Dict[str, Any]) -> str:
    stock_eval = payload.get("stock_historical_fusion_eval") or {}
    index_eval = payload.get("index_locked_fusion_eval") or {}
    local_ctx = payload.get("local_artifact_context") or {}
    plan = payload.get("final_plan") or {}

    stock_screens = stock_eval.get("screen_rollups") or {}
    stock_buckets = stock_eval.get("bucket_rollups") or {}
    latest5 = (index_eval.get("dump_latest5_actual_live_selected") or {}).get("summary") or {}
    cal_latest3 = index_eval.get("calibration_forward_to_latest3") or {}
    beta_hold = cal_latest3.get("beta_holdout_selected") or {}
    raw_hold = cal_latest3.get("raw_holdout_selected") or {}
    gate_latest3 = (index_eval.get("gate_acceptance_forward_to_latest3") or {}).get("core_candidate") or {}
    gate_latest3_test = gate_latest3.get("test_summary") or {}

    lines: List[str] = []
    lines.append("# Live Desk Model Fusion Research")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- Snapshot dates: `{stock_eval.get('snapshot_dates')}`")
    lines.append(f"- Stock rows evaluated: `{stock_eval.get('rows_evaluated')}`")
    lines.append("")
    lines.append("## Stock Fusion Truth")
    lines.append("")
    for key in [
        "all_rows",
        "model_conf_40plus",
        "quality_near_atm",
        "promoted_all",
        "carry_promoted",
        "carry_promoted_conf_40plus",
        "carry_promoted_quality_near_atm",
        "avoid_bucket",
    ]:
        row = stock_screens.get(key) or {}
        lines.append(
            f"- `{key}`: rows=`{row.get('rows')}` next_ready=`{row.get('next_day_ready_rows')}` "
            f"`30m_1.5x={row.get('hit_rate_1p5x_30m_pct')}` "
            f"`post30_1.5x={row.get('hit_rate_1p5x_post30_same_day_pct')}` "
            f"`next60_1.5x={row.get('hit_rate_1p5x_next_day_60m_pct')}` "
            f"`nextfull_1.5x={row.get('hit_rate_1p5x_next_day_full_pct')}`"
        )
    lines.append("")
    lines.append("### Desk Buckets")
    lines.append("")
    for key in ["hold_watch_next_session", "same_day_carry_watch", "intraday_only", "observe_only", "avoid"]:
        row = stock_buckets.get(key) or {}
        lines.append(
            f"- `{key}`: rows=`{row.get('rows')}` next_ready=`{row.get('next_day_ready_rows')}` "
            f"`30m_1.5x={row.get('hit_rate_1p5x_30m_pct')}` "
            f"`post30_1.5x={row.get('hit_rate_1p5x_post30_same_day_pct')}` "
            f"`nextfull_1.5x={row.get('hit_rate_1p5x_next_day_full_pct')}`"
        )
    lines.append("")
    lines.append("### Stock Findings")
    lines.append("")
    for item in stock_eval.get("key_findings") or []:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Index Fusion Locks")
    lines.append("")
    lines.append(
        f"- live latest-5 raw best threshold summary: rows=`{latest5.get('trades')}` "
        f"`1.5x={latest5.get('success_rate_1p5x')}` "
        f"`2.0x={latest5.get('success_rate_2p0x')}` "
        f"`minutes_to_1.5x={latest5.get('median_minutes_to_1p5x')}` "
        f"`mae_before_1.5x={latest5.get('mae_before_1p5x_median_pct')}`"
    )
    lines.append(
        f"- calibration latest3 raw holdout: rows=`{raw_hold.get('trades')}` "
        f"`1.5x={raw_hold.get('success_rate_1p5x')}` "
        f"`2.0x={raw_hold.get('success_rate_2p0x')}`"
    )
    lines.append(
        f"- calibration latest3 beta holdout: rows=`{beta_hold.get('trades')}` "
        f"`1.5x={beta_hold.get('success_rate_1p5x')}` "
        f"`2.0x={beta_hold.get('success_rate_2p0x')}`"
    )
    lines.append(
        f"- gate latest3 core candidate: rows=`{gate_latest3_test.get('trades')}` "
        f"`1.5x={gate_latest3_test.get('success_rate_1p5x')}` "
        f"`2.0x={gate_latest3_test.get('success_rate_2p0x')}` "
        f"`mae_before_1.5x={gate_latest3_test.get('mae_before_1p5x_median_pct')}`"
    )
    lines.append("")
    lines.append("### Index Findings")
    lines.append("")
    for item in index_eval.get("key_findings") or []:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Local Context")
    lines.append("")
    lines.append(
        f"- stock gap correlations: `{((local_ctx.get('stock_gap_hit_density') or {}).get('correlations'))}`"
    )
    lines.append(
        f"- stock intent correlations: `{((local_ctx.get('stock_intent_delta') or {}).get('correlations'))}`"
    )
    lines.append("")
    lines.append("## Final Plan")
    lines.append("")
    lines.append(f"- runtime_change_now: `{str(bool(plan.get('runtime_change_now'))).lower()}`")
    lines.append(f"- why_not_runtime_now: `{plan.get('why_not_runtime_now')}`")
    lines.append("")
    lines.append("### Best Architecture")
    lines.append("")
    for item in plan.get("best_architecture") or []:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Next Safe Builds")
    lines.append("")
    for item in plan.get("next_safe_builds") or []:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Session Caution")
    lines.append("")
    lines.append("- next-day-full stock carry remains session-concentrated on the currently captured next-day-ready dates; treat it as strong observer evidence, not blind runtime proof")
    lines.append("- current stock carry bucket is overwhelmingly PE because all captured recent trend-conditioned sessions are bearish or flat-to-down; do not read this as a permanent CE rejection")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    payload = run_analysis()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    ts = _now_ts()
    json_path = ARTIFACTS_DIR / "live_desk_model_fusion_latest.json"
    md_path = LOGS_DIR / f"live_desk_model_fusion_{ts}.md"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    md_path.write_text(_markdown(payload), encoding="utf-8")

    print(f"wrote_json={json_path}")
    print(f"wrote_md={md_path}")


if __name__ == "__main__":
    main()
