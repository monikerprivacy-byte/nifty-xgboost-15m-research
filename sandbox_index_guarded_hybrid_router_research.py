#!/usr/bin/env python3
"""
Research-only guarded hybrid router search for the index CE/PE specialist lane.

Purpose:
- test whether a guarded CE-rescue router can preserve strong short-window behavior
  while rescuing medium-window old-event collapse
- require the same candidate to survive archived dump replay before considering
  any shadow/live discussion

No deployment / manifest overwrite / live runtime changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

import sandbox_cepe_specialist_dump_router_compare as dump_compare
import sandbox_intraday_index_cepe_specialist_replay as replay
import sandbox_intraday_index_cepe_specialist_tuner as tuner
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        fv = float(v)
    except Exception:
        return None
    if not np.isfinite(fv):
        return None
    return float(fv)


def _round(v: Any, digits: int = 4) -> Any:
    fv = _safe_float(v)
    if fv is None:
        return None
    return round(float(fv), digits)


@dataclass(frozen=True)
class HybridPolicy:
    name: str
    delta_pts: float = 0.0
    min_ce_conf_pct: Optional[float] = None


POLICIES: List[HybridPolicy] = [
    HybridPolicy(name="argmax_side_thresholds"),
    HybridPolicy(name="ce_priority_thresholds"),
    HybridPolicy(name="ce_dual_pass_rescue"),
    HybridPolicy(name="ce_dual_pass_rescue_floor90", min_ce_conf_pct=90.0),
    HybridPolicy(name="ce_dual_pass_rescue_floor95", min_ce_conf_pct=95.0),
    HybridPolicy(name="ce_dual_pass_rescue_delta5", delta_pts=5.0),
    HybridPolicy(name="ce_dual_pass_rescue_delta10", delta_pts=10.0),
    HybridPolicy(name="ce_dual_pass_rescue_floor90_delta5", delta_pts=5.0, min_ce_conf_pct=90.0),
]


def _score_old(summary: Dict[str, Any]) -> float:
    hit15 = _safe_float(summary.get("chosen_side_hit_1p5x")) or 0.0
    hit20 = _safe_float(summary.get("chosen_side_hit_2p0x")) or 0.0
    trades = _safe_float(summary.get("trades")) or 0.0
    counts = (summary.get("summary") or {}).get("selected_counts") or {}
    ce = float(counts.get("CE", 0) or 0)
    pe = float(counts.get("PE", 0) or 0)
    balanced = 1.0 if ce > 0 and pe > 0 else 0.0
    return (hit15 * 100.0) + (hit20 * 20.0) + min(trades, 100.0) * 0.05 + balanced * 3.0


def _score_dump(summary: Dict[str, Any]) -> float:
    return float(dump_compare._policy_score(summary))


def _old_event_payload(*, scope: str, holdout_days: int, variant_name: str) -> Dict[str, Any]:
    bundle = tuner._build_event_frame_bundle(holdout_days=int(holdout_days), scope=str(scope))
    split = tuner._split_frame(bundle["frame"], holdout_days=int(holdout_days))
    variant = tuner.SpecialistVariant(name=str(variant_name), feature_cols=list(tuner.FEATURE_VARIANTS[str(variant_name)]))

    train_pool_df = tuner._feature_ready_subframe(split["train_pool_df"], variant.feature_cols)
    test_df = tuner._feature_ready_subframe(split["test_df"], variant.feature_cols)
    if train_pool_df.empty or test_df.empty:
        return {
            "ok": False,
            "error": "empty_feature_ready_split",
            "rows": {"train_pool": int(len(train_pool_df)), "test": int(len(test_df))},
        }

    ce_head = tuner._select_head_split(train_pool_df, target_col="y_ce_1p5x", head_name="CE")
    pe_head = tuner._select_head_split(train_pool_df, target_col="y_pe_1p5x", head_name="PE")
    if not bool(ce_head.get("ok")) or not bool(pe_head.get("ok")):
        return {
            "ok": False,
            "error": "insufficient_head_split_coverage",
            "coverage": {
                "train_pool": tuner._side_target_stats(train_pool_df),
                "test": tuner._side_target_stats(test_df),
                "ce_head": jsonify({k: v for k, v in ce_head.items() if k not in ("train_df", "val_df")}),
                "pe_head": jsonify({k: v for k, v in pe_head.items() if k not in ("train_df", "val_df")}),
            },
        }

    ce_model = tuner._fit_head(ce_head["train_df"], ce_head["val_df"], variant.feature_cols, "y_ce_1p5x")
    pe_model = tuner._fit_head(pe_head["train_df"], pe_head["val_df"], variant.feature_cols, "y_pe_1p5x")

    ce_val_probs = tuner._predict_prob(ce_model, ce_head["val_df"], variant.feature_cols)
    pe_val_probs = tuner._predict_prob(pe_model, pe_head["val_df"], variant.feature_cols)
    ce_test_probs = tuner._predict_prob(ce_model, test_df, variant.feature_cols)
    pe_test_probs = tuner._predict_prob(pe_model, test_df, variant.feature_cols)

    ce_thr = tuner._pick_threshold(
        ce_val_probs,
        ce_head["val_df"]["y_ce_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(ce_head["val_df"]) * 0.08)),
    )
    pe_thr = tuner._pick_threshold(
        pe_val_probs,
        pe_head["val_df"]["y_pe_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(pe_head["val_df"]) * 0.08)),
    )

    return {
        "ok": True,
        "variant": str(variant_name),
        "scope": str(scope),
        "holdout_days": int(holdout_days),
        "test_df": test_df,
        "ce_probs": np.asarray(ce_test_probs, dtype=np.float32),
        "pe_probs": np.asarray(pe_test_probs, dtype=np.float32),
        "ce_thr": _safe_float(ce_thr.get("threshold")),
        "pe_thr": _safe_float(pe_thr.get("threshold")),
        "ce_threshold_meta": {k: ce_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
        "pe_threshold_meta": {k: pe_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
    }


def _old_apply_policy(payload: Dict[str, Any], policy: HybridPolicy) -> Dict[str, Any]:
    test_df = payload["test_df"]
    ce_probs = np.asarray(payload["ce_probs"], dtype=np.float32)
    pe_probs = np.asarray(payload["pe_probs"], dtype=np.float32)
    ce_thr = _safe_float(payload.get("ce_thr"))
    pe_thr = _safe_float(payload.get("pe_thr"))

    pred = replay._chosen_side_labels(ce_probs, pe_probs)
    ce_pass = np.zeros(len(test_df), dtype=bool) if ce_thr is None else (ce_probs >= float(ce_thr))
    pe_pass = np.zeros(len(test_df), dtype=bool) if pe_thr is None else (pe_probs >= float(pe_thr))
    argmax_allow = np.where(pred == "CE", ce_pass, pe_pass)

    if policy.name == "argmax_side_thresholds":
        return replay._policy_summary(test_df, pred, ce_probs, pe_probs, argmax_allow, policy_name=policy.name)

    if policy.name == "ce_priority_thresholds":
        labels = np.where(ce_pass, "CE", np.where(pe_pass, "PE", "NONE"))
        allow = np.not_equal(labels, "NONE")
        return replay._policy_summary(test_df, labels, ce_probs, pe_probs, allow, policy_name=policy.name)

    labels = pred.copy()
    allow = argmax_allow.copy()
    rescue = ce_pass & pe_pass
    if policy.min_ce_conf_pct is not None:
        rescue &= ce_probs >= float(policy.min_ce_conf_pct) / 100.0
    if policy.delta_pts > 0.0 and ce_thr is not None:
        rescue &= ce_probs >= (float(ce_thr) + (float(policy.delta_pts) / 100.0))
    labels[rescue] = "CE"
    allow[rescue] = True
    return replay._policy_summary(test_df, labels, ce_probs, pe_probs, allow, policy_name=policy.name)


def _dump_apply_policy(
    groups: List[Dict[str, Any]],
    policy: HybridPolicy,
    *,
    ce_thr: Optional[float],
    pe_thr: Optional[float],
) -> List[Dict[str, Any]]:
    if policy.name == "argmax_side_thresholds":
        return dump_compare._policy_argmax(groups, ce_thr=ce_thr, pe_thr=pe_thr)
    if policy.name == "ce_priority_thresholds":
        return dump_compare._policy_ce_priority(groups, ce_thr=ce_thr, pe_thr=pe_thr)

    selected: List[Dict[str, Any]] = []
    for group in groups:
        ce = group.get("CE")
        pe = group.get("PE")
        if ce is None and pe is None:
            continue
        if ce is None or pe is None:
            chosen = ce if pe is None else pe
            side = str(chosen.get("option_type") or "").upper()
            conf = float(chosen.get("router_confidence_pct") or 0.0)
            thr = ce_thr if side == "CE" else pe_thr
            if thr is not None and conf >= float(thr):
                selected.append(chosen)
            continue

        ce_conf = float(ce.get("router_confidence_pct") or 0.0)
        pe_conf = float(pe.get("router_confidence_pct") or 0.0)
        ce_pass = ce_thr is not None and ce_conf >= float(ce_thr)
        pe_pass = pe_thr is not None and pe_conf >= float(pe_thr)

        rescue = bool(ce_pass and pe_pass)
        if rescue and policy.min_ce_conf_pct is not None:
            rescue = ce_conf >= float(policy.min_ce_conf_pct)
        if rescue and policy.delta_pts > 0.0 and ce_thr is not None:
            rescue = ce_conf >= (float(ce_thr) + float(policy.delta_pts))
        if rescue:
            selected.append(ce)
            continue

        chosen = ce if ce_conf >= pe_conf else pe
        side = str(chosen.get("option_type") or "").upper()
        conf = float(chosen.get("router_confidence_pct") or 0.0)
        thr = ce_thr if side == "CE" else pe_thr
        if thr is None or conf < float(thr):
            continue
        selected.append(chosen)
    return selected


def _dump_payload(records: List[Dict[str, Any]], *, min_side_trades: int) -> Dict[str, Any]:
    groups = dump_compare._pair_groups(records)
    ce_rows = [g["CE"] for g in groups if g.get("CE") is not None]
    pe_rows = [g["PE"] for g in groups if g.get("PE") is not None]
    ce_sweep = dump_compare._side_threshold_rows(ce_rows)
    pe_sweep = dump_compare._side_threshold_rows(pe_rows)
    ce_best = dump_compare._best_threshold(ce_sweep, min_trades=int(min_side_trades))
    pe_best = dump_compare._best_threshold(pe_sweep, min_trades=int(min_side_trades))
    return {
        "groups": groups,
        "coverage": dump_compare._coverage(groups),
        "ce_best": ce_best,
        "pe_best": pe_best,
    }


def _rank_candidates(candidate_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        candidate_rows,
        key=lambda row: (
            _safe_float(row.get("aggregate_score")) or float("-inf"),
            _safe_float(row.get("safety_floor")) or float("-inf"),
        ),
        reverse=True,
    )


def run_research() -> Dict[str, Any]:
    old_specs = [
        ("all_index", 2, "base_option_only"),
        ("all_index", 5, "base_option_only"),
        ("all_index", 2, "base_plus_trend_pressure"),
        ("all_index", 5, "base_plus_trend_pressure"),
    ]
    old_payloads: Dict[str, Dict[str, Any]] = {}
    for scope, holdout_days, variant_name in old_specs:
        key = f"{scope}_h{holdout_days}_{variant_name}"
        old_payloads[key] = _old_event_payload(scope=scope, holdout_days=holdout_days, variant_name=variant_name)

    dump_sets = dump_compare._load_dump_record_sets()
    dump_payloads = {
        "ultra_index": _dump_payload(dump_sets["ultra_index"], min_side_trades=8),
        "shadow_index_challenger": _dump_payload(dump_sets["shadow_index_challenger"], min_side_trades=5),
        "ultra_stocks_safety": _dump_payload(dump_sets["ultra_stocks"], min_side_trades=8),
    }

    old_results: Dict[str, Dict[str, Any]] = {}
    dump_results: Dict[str, Dict[str, Any]] = {}
    candidates: List[Dict[str, Any]] = []

    for policy in POLICIES:
        policy_key = policy.name
        policy_old: Dict[str, Any] = {}
        policy_dump: Dict[str, Any] = {}
        score_parts: List[float] = []
        safety_parts: List[float] = []

        for key, payload in old_payloads.items():
            if not payload.get("ok"):
                policy_old[key] = {"error": payload.get("error"), "coverage": payload.get("coverage")}
                continue
            summary = _old_apply_policy(payload, policy)
            score = _score_old(summary)
            policy_old[key] = {
                "summary": summary,
                "score": _round(score),
                "ce_threshold": payload.get("ce_threshold_meta"),
                "pe_threshold": payload.get("pe_threshold_meta"),
            }
            score_parts.append(float(score))
            safety_parts.append(float(score))

        for key, payload in dump_payloads.items():
            selected = _dump_apply_policy(
                payload["groups"],
                policy,
                ce_thr=(payload.get("ce_best") or {}).get("threshold_conf_pct"),
                pe_thr=(payload.get("pe_best") or {}).get("threshold_conf_pct"),
            )
            summary = dump_compare._summarize_selected(selected)
            score = _score_dump(summary)
            policy_dump[key] = {
                "coverage": payload.get("coverage"),
                "side_thresholds": {
                    "CE": payload.get("ce_best"),
                    "PE": payload.get("pe_best"),
                },
                "summary": summary,
                "score": _round(score),
            }
            if key != "ultra_stocks_safety":
                score_parts.append(float(score))
                safety_parts.append(float(score))
            else:
                safety_parts.append(float(score))

        aggregate = float(np.mean(np.asarray(score_parts, dtype=np.float64))) if score_parts else None
        safety_floor = float(np.min(np.asarray(safety_parts, dtype=np.float64))) if safety_parts else None
        candidates.append(
            jsonify(
                {
                    "policy": policy_key,
                    "delta_pts": float(policy.delta_pts),
                    "min_ce_conf_pct": policy.min_ce_conf_pct,
                    "aggregate_score": _round(aggregate),
                    "safety_floor": _round(safety_floor),
                }
            )
        )
        old_results[policy_key] = jsonify(policy_old)
        dump_results[policy_key] = jsonify(policy_dump)

    ranked = _rank_candidates(candidates)
    best = ranked[0] if ranked else None
    return jsonify(
        {
            "generated_at": _now_iso(),
            "task": "Research-only guarded-hybrid CE/PE router search across old-event holdouts and archived dump replay.",
            "scope_notes": [
                "Hybrid candidates are index-first router studies; no live/runtime changes are made here.",
                "Guarded candidates only rescue CE on dual-pass cases and do not add PE fallback beyond argmax behavior.",
                "Stocks are included only as a safety spillover read, not as a promotion target.",
            ],
            "old_event_windows": old_results,
            "dump_windows": dump_results,
            "ranked_candidates": ranked,
            "best_candidate": best,
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Guarded Hybrid Router Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    lines.append("")
    lines.append("## Candidate Ranking")
    for item in report.get("ranked_candidates") or []:
        lines.append(
            f"- `{item.get('policy')}`: aggregate=`{item.get('aggregate_score')}` "
            f"safety_floor=`{item.get('safety_floor')}` "
            f"delta_pts=`{item.get('delta_pts')}` "
            f"min_ce_conf_pct=`{item.get('min_ce_conf_pct')}`"
        )
    lines.append("")

    best = report.get("best_candidate") or {}
    if best:
        lines.append("## Best Candidate")
        lines.append(
            f"- `{best.get('policy')}`: aggregate=`{best.get('aggregate_score')}` "
            f"safety_floor=`{best.get('safety_floor')}`"
        )
        lines.append("")

    lines.append("## Old Event Windows")
    for policy_name, windows in (report.get("old_event_windows") or {}).items():
        lines.append(f"### {policy_name}")
        for window_key, payload in (windows or {}).items():
            summary = payload.get("summary") or {}
            inner = summary.get("summary") or {}
            counts = inner.get("selected_counts") or {}
            lines.append(
                f"- `{window_key}`: trades=`{summary.get('trades')}` "
                f"1.5x=`{summary.get('chosen_side_hit_1p5x')}` "
                f"2.0x=`{summary.get('chosen_side_hit_2p0x')}` "
                f"score=`{payload.get('score')}` "
                f"sides=`CE {counts.get('CE', 0)} / PE {counts.get('PE', 0)}`"
            )
        lines.append("")

    lines.append("## Dump Windows")
    for policy_name, windows in (report.get("dump_windows") or {}).items():
        lines.append(f"### {policy_name}")
        for window_key, payload in (windows or {}).items():
            summary = payload.get("summary") or {}
            counts = summary.get("per_side") or {}
            lines.append(
                f"- `{window_key}`: trades=`{summary.get('trades')}` "
                f"1.5x=`{summary.get('success_rate_1p5x')}` "
                f"2.0x=`{summary.get('success_rate_2p0x')}` "
                f"score=`{payload.get('score')}` "
                f"sides=`CE {((counts.get('CE') or {}).get('trades'))} / PE {((counts.get('PE') or {}).get('trades'))}`"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = run_research()
    ts = _now_ts()
    out_json = LOGS_DIR / f"sandbox_index_guarded_hybrid_router_research_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_index_guarded_hybrid_router_research_{ts}.md"
    latest_json = ARTIFACT_DIR / "index_guarded_hybrid_router_research_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
