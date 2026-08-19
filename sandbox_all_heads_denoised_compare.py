#!/usr/bin/env python3
"""
Unified denoised all-head comparison across recent research artifacts.

Goals:
- Merge latest multi-timeframe findings (1m, 15m, EOD) into one view.
- Compare against pure ultra-hybrid baselines.
- Apply explicit denoise filters (support, stability, gate pass).
- Allow symbol exclusions (default: AXISBANK,HDFCBANK).

Outputs:
- logs/sandbox_all_heads_denoised_compare_YYYYMMDD_HHMMSS.json
- logs/sandbox_all_heads_denoised_compare_YYYYMMDD_HHMMSS.md
- logs/sandbox_all_heads_denoised_compare_latest.json
- logs/sandbox_all_heads_denoised_compare_latest.md
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb

import sandbox_stocks_1m_bigmove_precursor_research as stocks1m


ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"

TUNER_H2 = LOGS / "sandbox_ultra_hybrid_signal_capture_tuner_20260307_091855.json"
TUNER_H5 = LOGS / "sandbox_ultra_hybrid_signal_capture_tuner_20260307_092439.json"
EOD_HEAD = LOGS / "sandbox_eod_head_optimization_research_latest.json"
EOD_SYMBOL = LOGS / "sandbox_eod_symbolwise_head_tuner_latest.json"
RELAXED = LOGS / "sandbox_relaxed_gate_signal_allowed_latest.json"
EOD_BIG = LOGS / "sandbox_eod_bigmove_precursor_research_latest.json"
EOD_RANGE = LOGS / "sandbox_eod_range_nextday_bigmove_research_latest.json"
IDX_1M_EXH = LOGS / "sandbox_index_1m_move_exhaustion_research_latest.json"
IDX_1M_MULTI = LOGS / "ultra_index_multiscale_smoke_20260307_092504.json"
SMOKE_1M = LOGS / "smoke_1m_session_gate_20260307.json"
GAP = LOGS / "sandbox_gap_open_direction_force_research_latest.json"
EXPIRY = LOGS / "sandbox_expiry_to_next_expiry_signal_research_latest.json"


def _now() -> str:
    return datetime.now().isoformat()


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _round(v: Any, d: int = 4) -> Any:
    try:
        if v is None:
            return None
        return round(float(v), d)
    except Exception:
        return None


def _parse_exclusions() -> List[str]:
    raw = str(os.getenv("EXCLUDE_SYMBOLS", "AXISBANK,HDFCBANK") or "").strip()
    out: List[str] = []
    for tok in raw.split(","):
        s = tok.strip().upper()
        if s and s not in out:
            out.append(s)
    return out


def _segment_decision(
    r2: Dict[str, Any],
    r5: Dict[str, Any],
) -> Tuple[str, float]:
    c2 = _safe_float(r2.get("class_score_delta_vs_ultra"))
    c5 = _safe_float(r5.get("class_score_delta_vs_ultra"))
    rm2 = _safe_float(r2.get("combined_rmse_improve_vs_ultra_pct"))
    rm5 = _safe_float(r5.get("combined_rmse_improve_vs_ultra_pct"))
    of2 = str(r2.get("overfit_risk") or "").upper()
    of5 = str(r5.get("overfit_risk") or "").upper()
    no_sig = bool(r2.get("no_signal_flag")) or bool(r5.get("no_signal_flag"))

    score = 0.0
    score += 1.0 if rm2 > 0 else -1.0
    score += 1.0 if rm5 > 0 else -1.0
    score += 1.0 if c2 >= -0.01 else -1.0
    score += 1.0 if c5 >= -0.01 else -1.0
    score += 1.0 if (of2 not in {"HIGH"} and of5 not in {"HIGH"}) else -1.0
    score += -2.0 if no_sig else 0.0

    if score >= 3.0:
        return "PROMOTE_CANDIDATE", score
    if score >= 1.0:
        return "PARTIAL_OR_SHADOW", score
    return "HOLD_BASE", score


def _denoise_tuner(h2: Dict[str, Any], h5: Dict[str, Any]) -> Dict[str, Any]:
    rows2 = {str(r.get("segment")): r for r in (h2.get("final_verdict_table") or []) if isinstance(r, dict)}
    rows5 = {str(r.get("segment")): r for r in (h5.get("final_verdict_table") or []) if isinstance(r, dict)}
    segs = sorted(set(rows2.keys()) | set(rows5.keys()))

    out_rows: List[Dict[str, Any]] = []
    for seg in segs:
        r2 = rows2.get(seg, {})
        r5 = rows5.get(seg, {})
        decision, stability_score = _segment_decision(r2, r5)
        out_rows.append(
            {
                "segment": seg,
                "decision": decision,
                "stability_score": _round(stability_score),
                "holdout_2": {
                    "class_delta": _round(r2.get("class_score_delta_vs_ultra")),
                    "rmse_improve_pct": _round(r2.get("combined_rmse_improve_vs_ultra_pct")),
                    "overfit": r2.get("overfit_risk"),
                    "signal_rate_delta": _round(r2.get("signal_rate_delta_vs_ultra")),
                },
                "holdout_5": {
                    "class_delta": _round(r5.get("class_score_delta_vs_ultra")),
                    "rmse_improve_pct": _round(r5.get("combined_rmse_improve_vs_ultra_pct")),
                    "overfit": r5.get("overfit_risk"),
                    "signal_rate_delta": _round(r5.get("signal_rate_delta_vs_ultra")),
                },
            }
        )
    return {"rows": out_rows}


def _denoise_eod_heads(eod_head: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for seg, seg_payload in (eod_head.get("segments") or {}).items():
        pha = (seg_payload or {}).get("per_head_aggregate") or {}
        rows: List[Dict[str, Any]] = []
        for head, agg in pha.items():
            avg = (agg or {}).get("avg") or {}
            ratio = (agg or {}).get("ratios") or {}
            strict_ok = bool((agg or {}).get("strict_gate_passed"))
            relaxed_ok = bool((agg or {}).get("relaxed_gate_passed"))
            class_delta = _safe_float(avg.get("class_score_delta"))
            rmse = _safe_float(avg.get("combined_rmse_improve_pct"))
            class_ratio = _safe_float(ratio.get("class_score_delta"))
            rmse_ratio = _safe_float(ratio.get("combined_rmse_improve_pct"))

            denoise_pass = bool(
                relaxed_ok
                and rmse > 0.0
                and rmse_ratio >= 0.60
                and (head not in {"direction", "spike"} or class_delta >= -0.001)
            )
            rows.append(
                {
                    "head": head,
                    "strict_gate": strict_ok,
                    "relaxed_gate": relaxed_ok,
                    "avg_class_delta": _round(class_delta),
                    "avg_signal_delta": _round(avg.get("signal_rate_delta")),
                    "avg_combined_rmse_improve_pct": _round(rmse),
                    "class_nonneg_ratio": _round(class_ratio),
                    "rmse_nonneg_ratio": _round(rmse_ratio),
                    "denoise_pass": denoise_pass,
                }
            )
        out[seg] = rows
    return out


def _denoise_symbolwise(
    eod_symbol: Dict[str, Any],
    relaxed: Dict[str, Any],
    excluded: List[str],
) -> Dict[str, Any]:
    sym_payload = (((eod_symbol.get("segments") or {}).get("EOD_STOCKS") or {}).get("symbols") or {})
    rel_rows = (((relaxed.get("segments") or {}).get("EOD_STOCKS") or {}).get("rows") or [])
    rel_map = {str(r.get("symbol")).upper(): r for r in rel_rows if isinstance(r, dict)}

    survivors: List[Dict[str, Any]] = []
    dropped_excluded: List[str] = []
    dropped_noise: List[str] = []

    for sym, payload in sym_payload.items():
        s = str(sym).upper()
        if s in excluded:
            dropped_excluded.append(s)
            continue

        agg = (payload or {}).get("aggregate") or {}
        rel = rel_map.get(s, {})
        windows = int(agg.get("windows_count") or 0)
        rows = int(agg.get("test_rows_total") or 0)
        evidence = bool(agg.get("evidence_gate_passed"))
        cls = _safe_float(agg.get("avg_class_score_delta"))
        rmse = _safe_float(agg.get("avg_combined_rmse_improve_pct"))
        class_ratio = _safe_float(((agg.get("ratios") or {}).get("class_score")))
        rmse_ratio = _safe_float(((agg.get("ratios") or {}).get("combined_rmse_improve_pct")))
        relaxed_gate = bool(rel.get("relaxed_gate_passed"))
        feed_gate = bool(rel.get("feed_gate_passed", True))
        data_gate = bool(rel.get("data_gate_passed", True))
        score = _safe_float(rel.get("relaxed_signal_score"))

        denoise_pass = bool(
            evidence
            and windows >= 3
            and rows >= 900
            and rmse > 0
            and rmse_ratio >= 0.66
            and class_ratio >= 0.66
            and relaxed_gate
            and feed_gate
            and data_gate
        )
        row = {
            "symbol": s,
            "windows": windows,
            "test_rows": rows,
            "avg_class_delta": _round(cls),
            "avg_rmse_improve_pct": _round(rmse),
            "class_ratio": _round(class_ratio),
            "rmse_ratio": _round(rmse_ratio),
            "relaxed_gate": relaxed_gate,
            "feed_gate": feed_gate,
            "data_gate": data_gate,
            "relaxed_score": _round(score),
            "denoise_pass": denoise_pass,
        }
        if denoise_pass:
            survivors.append(row)
        else:
            dropped_noise.append(s)

    survivors = sorted(survivors, key=lambda x: (_safe_float(x.get("relaxed_score")), _safe_float(x.get("avg_rmse_improve_pct"))), reverse=True)
    return {
        "excluded_symbols": excluded,
        "survivors": survivors,
        "dropped_excluded": sorted(dropped_excluded),
        "dropped_noise": sorted(set(dropped_noise)),
    }


def _recompute_stocks_1m_excluded(excluded: List[str]) -> Dict[str, Any]:
    symbols = [s for s in list(stocks1m.SYMBOLS) if str(s).upper() not in set(excluded)]
    if not symbols:
        return {"error": "no_symbols_after_exclusion", "excluded_symbols": excluded}

    old_symbols = list(stocks1m.SYMBOLS)
    stocks1m.SYMBOLS = list(symbols)
    try:
        with duckdb.connect(stocks1m.DB_PATH, read_only=True) as con:
            intraday_table = stocks1m.intraday_research_table()
            hist_raw = stocks1m._load_historical_option_lane(con, intraday_table)
            hist_feat = stocks1m._build_historical_features(hist_raw) if not hist_raw.empty else None
            live_raw = stocks1m._load_live_snapshot_lane(con)
            live_feat = stocks1m._build_live_features(live_raw) if not live_raw.empty else None

        hist_studies: Dict[str, Any] = {}
        if hist_feat is not None and not hist_feat.empty:
            for q in (0.90, 0.95, 0.97):
                hist_studies[f"p{int(q * 100)}"] = stocks1m._study_historical_lane(hist_feat, q=q)

        live = stocks1m._study_live_lane(live_feat, q=0.90) if (live_feat is not None and not live_feat.empty) else {}
        consolidated = stocks1m._consolidated_findings(
            hist_studies.get("p95", {}),
            hist_studies.get("p97", {}),
            live,
        )

        # Denoise: keep strong findings and stable robust features present in p95+p97.
        ranked = (consolidated or {}).get("findings_ranked") or []
        strong = [
            r for r in ranked
            if str(r.get("status")) == "strong"
            and int(r.get("signals") or 0) >= 400
            and _safe_float(r.get("lift")) >= 1.30
        ]

        p95_top = {f"{r.get('feature')}|{r.get('tail')}": r for r in ((hist_studies.get("p95") or {}).get("top_robust_signatures") or [])}
        p97_top = {f"{r.get('feature')}|{r.get('tail')}": r for r in ((hist_studies.get("p97") or {}).get("top_robust_signatures") or [])}
        common_keys = sorted(set(p95_top.keys()) & set(p97_top.keys()))
        stable_features: List[Dict[str, Any]] = []
        min_symbols = max(4, len(symbols) - 2)
        for k in common_keys:
            a = p95_top[k]
            b = p97_top[k]
            signals = min(int(a.get("signals") or 0), int(b.get("signals") or 0))
            symbols_hit = min(int(a.get("symbols_hit") or 0), int(b.get("symbols_hit") or 0))
            lift_floor = min(_safe_float(a.get("lift")), _safe_float(b.get("lift")))
            if signals >= 1200 and symbols_hit >= min_symbols and lift_floor >= 1.20:
                stable_features.append(
                    {
                        "feature": str(a.get("feature")),
                        "tail": str(a.get("tail")),
                        "lift_floor_p95_p97": _round(lift_floor),
                        "signals_floor_p95_p97": signals,
                        "symbols_hit_floor": symbols_hit,
                    }
                )
        stable_features = sorted(stable_features, key=lambda x: _safe_float(x.get("lift_floor_p95_p97")), reverse=True)

        return {
            "symbols_used": symbols,
            "excluded_symbols": excluded,
            "coverage": {
                "historical_rows": int(len(hist_feat)) if hist_feat is not None and not hist_feat.empty else 0,
                "historical_days": int(hist_feat["trade_date"].nunique()) if hist_feat is not None and not hist_feat.empty else 0,
                "live_rows": int(len(live_feat)) if live_feat is not None and not live_feat.empty else 0,
                "live_days": int(live_feat["trade_date"].nunique()) if live_feat is not None and not live_feat.empty else 0,
            },
            "strong_findings": strong,
            "stable_features_p95_p97": stable_features[:10],
        }
    finally:
        stocks1m.SYMBOLS = old_symbols


def _denoise_index_1m_exhaust(idx1m: Dict[str, Any]) -> Dict[str, Any]:
    studies = idx1m.get("event_studies") or {}
    out: Dict[str, Any] = {"stable_parameters": [], "stable_combos": []}

    feature_hits: Dict[str, List[Dict[str, Any]]] = {}
    combo_hits: Dict[str, List[Dict[str, Any]]] = {}

    for name, st in studies.items():
        top = st.get("top_robust_parameters") or []
        for r in top:
            lift = _safe_float(r.get("lift"))
            signals = int(r.get("signals") or 0)
            days_hit = int(r.get("days_hit") or 0)
            if lift >= 1.12 and signals >= 120 and days_hit >= 40:
                key = f"{r.get('feature')}|{r.get('tail')}"
                feature_hits.setdefault(key, []).append(
                    {
                        "study": name,
                        "lift": lift,
                        "signals": signals,
                        "days_hit": days_hit,
                        "feature": r.get("feature"),
                        "tail": r.get("tail"),
                    }
                )

        combos = st.get("combo_rule_stats") or {}
        temporal = st.get("combo_temporal_consistency") or {}
        for cname, cstat in combos.items():
            lift = _safe_float(cstat.get("lift"))
            signals = int(cstat.get("signals") or 0)
            t_last = _safe_float((((temporal.get(cname) or {}).get("last_30pct_days") or {}).get("lift")))
            if lift >= 1.10 and signals >= 20 and t_last >= 1.0:
                combo_hits.setdefault(cname, []).append(
                    {
                        "study": name,
                        "lift": lift,
                        "signals": signals,
                        "last30_lift": t_last,
                    }
                )

    for key, rows in feature_hits.items():
        if len(rows) >= 2:
            out["stable_parameters"].append(
                {
                    "key": key,
                    "studies": sorted([r["study"] for r in rows]),
                    "lift_min": _round(min(r["lift"] for r in rows)),
                    "lift_max": _round(max(r["lift"] for r in rows)),
                    "signals_min": min(r["signals"] for r in rows),
                    "days_hit_min": min(r["days_hit"] for r in rows),
                }
            )
    out["stable_parameters"] = sorted(out["stable_parameters"], key=lambda x: _safe_float(x.get("lift_min")), reverse=True)

    for key, rows in combo_hits.items():
        if len(rows) >= 2:
            out["stable_combos"].append(
                {
                    "combo": key,
                    "studies": sorted([r["study"] for r in rows]),
                    "lift_min": _round(min(r["lift"] for r in rows)),
                    "last30_lift_min": _round(min(r["last30_lift"] for r in rows)),
                    "signals_min": min(r["signals"] for r in rows),
                }
            )
    out["stable_combos"] = sorted(out["stable_combos"], key=lambda x: _safe_float(x.get("lift_min")), reverse=True)
    return out


def _summarize_eod_big(eod_big: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for seg, payload in (eod_big.get("segments") or {}).items():
        rows = []
        for pf in (payload.get("per_feature") or []):
            feat = str(pf.get("feature"))
            agg = (pf.get("aggregate") or {})
            if not agg:
                continue
            strict_ok = bool(agg.get("strict_gate_passed"))
            relaxed_ok = bool(agg.get("relaxed_gate_passed"))
            lift = _safe_float(agg.get("avg_lift"))
            support = _safe_float(agg.get("avg_support_rate"))
            if relaxed_ok and lift >= 1.5 and support >= 0.02:
                rows.append(
                    {
                        "feature": feat,
                        "tail": ((pf.get("screen") or {}).get("tail")),
                        "strict": strict_ok,
                        "relaxed": relaxed_ok,
                        "avg_lift": _round(lift),
                        "avg_recall": _round(agg.get("avg_recall")),
                        "avg_precision": _round(agg.get("avg_precision")),
                        "avg_support_rate": _round(support),
                    }
                )
        rows = sorted(rows, key=lambda x: _safe_float(x.get("avg_lift")), reverse=True)
        comp = (payload.get("composite_signal") or {}).get("aggregate") or {}
        out[seg] = {
            "top_features": rows[:8],
            "composite": {
                "strict_gate": bool(comp.get("strict_gate_passed")),
                "relaxed_gate": bool(comp.get("relaxed_gate_passed")),
                "avg_lift": _round(comp.get("avg_lift")),
                "avg_recall": _round(comp.get("avg_recall")),
                "avg_precision": _round(comp.get("avg_precision")),
            },
        }
    return out


def _summarize_eod_range(eod_range: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for seg, payload in (eod_range.get("segments") or {}).items():
        rh = (payload.get("range_hypothesis") or {})
        buckets = (rh.get("buckets") or {})
        best_rows = []
        for bname, b in buckets.items():
            agg = (b.get("aggregate") or {})
            best_rows.append(
                {
                    "bucket": bname,
                    "strict_gate": bool(agg.get("strict_gate_passed")),
                    "relaxed_gate": bool(agg.get("relaxed_gate_passed")),
                    "avg_lift": _round(agg.get("avg_lift")),
                    "avg_recall": _round(agg.get("avg_recall")),
                    "avg_precision": _round(agg.get("avg_precision")),
                    "avg_support_rate": _round(agg.get("avg_support_rate")),
                }
            )
        best_rows = sorted(best_rows, key=lambda x: _safe_float(x.get("avg_lift")), reverse=True)
        out[seg] = {
            "best_bucket": rh.get("best_bucket"),
            "majority_events_have_pre_range": rh.get("majority_events_have_pre_range"),
            "buckets": best_rows,
        }
    return out


def _summarize_gap(gap: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for seg, payload in (gap.get("segment_studies") or {}).items():
        top_force = []
        for r in (payload.get("top_robust_force_parameters") or []):
            if int(r.get("signals") or 0) >= 10 and int(r.get("days_hit") or 0) >= 10 and _safe_float(r.get("lift")) >= 1.20:
                top_force.append(
                    {
                        "feature": r.get("feature"),
                        "tail": r.get("tail"),
                        "lift": _round(r.get("lift")),
                        "signals": int(r.get("signals") or 0),
                        "days_hit": int(r.get("days_hit") or 0),
                    }
                )
        top_force = sorted(top_force, key=lambda x: _safe_float(x.get("lift")), reverse=True)
        out[seg] = {
            "sample_days": payload.get("sample_days"),
            "baseline_cont_0930_close": _round(((payload.get("baselines") or {}).get("continue_0930_close_rate"))),
            "baseline_strong_force": _round(((payload.get("baselines") or {}).get("strong_force_rate"))),
            "top_force_denoised": top_force[:5],
        }
    return out


def _summarize_expiry(expiry: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for study, payload in (expiry.get("event_studies") or {}).items():
        top = []
        for r in (payload.get("top_robust_parameters") or []):
            if int(r.get("signals") or 0) >= 7 and int(r.get("days_hit") or 0) >= 7 and _safe_float(r.get("lift")) >= 1.40:
                top.append(
                    {
                        "feature": r.get("feature"),
                        "tail": r.get("tail"),
                        "quantile": r.get("quantile"),
                        "lift": _round(r.get("lift")),
                        "signals": int(r.get("signals") or 0),
                        "days_hit": int(r.get("days_hit") or 0),
                    }
                )
        top = sorted(top, key=lambda x: _safe_float(x.get("lift")), reverse=True)
        out[study] = {
            "sample_rows": payload.get("sample_rows"),
            "baseline_event_rate": _round(payload.get("baseline_event_rate")),
            "top_denoised": top[:5],
            "confidence": "LOW_SAMPLE" if int(payload.get("sample_rows") or 0) < 60 else "MEDIUM",
        }
    return out


def _build_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# All-Heads Denoised Comparison")
    lines.append("")
    lines.append(f"- Generated: {report.get('generated_at')}")
    lines.append(f"- Excluded symbols (requested): {', '.join(report.get('excluded_symbols') or [])}")
    lines.append("")

    lines.append("## Ultra-Hybrid vs Pure Baseline (15m+EOD)")
    lines.append("")
    lines.append("| Segment | Decision | Stability Score | H2 Class Δ | H5 Class Δ | H2 RMSE% | H5 RMSE% | Overfit H2/H5 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for r in (report.get("segment_compare") or {}).get("rows", []):
        h2 = r.get("holdout_2") or {}
        h5 = r.get("holdout_5") or {}
        lines.append(
            f"| {r.get('segment')} | {r.get('decision')} | {r.get('stability_score')} | "
            f"{h2.get('class_delta')} | {h5.get('class_delta')} | {h2.get('rmse_improve_pct')} | "
            f"{h5.get('rmse_improve_pct')} | {h2.get('overfit')}/{h5.get('overfit')} |"
        )
    lines.append("")

    lines.append("## EOD Head Tuning (Denoised)")
    for seg, rows in (report.get("eod_head_denoised") or {}).items():
        lines.append("")
        lines.append(f"### {seg}")
        for r in rows:
            lines.append(
                f"- {r.get('head')}: pass={r.get('denoise_pass')}, strict={r.get('strict_gate')}, "
                f"relaxed={r.get('relaxed_gate')}, classΔ={r.get('avg_class_delta')}, "
                f"rmse%={r.get('avg_combined_rmse_improve_pct')}"
            )
    lines.append("")

    sym = report.get("symbolwise_denoised") or {}
    lines.append("## EOD Symbol Overrides (After Exclusion + Denoise)")
    lines.append("")
    lines.append(f"- Excluded: {', '.join(sym.get('excluded_symbols') or [])}")
    lines.append(f"- Survivors: {', '.join([r.get('symbol') for r in (sym.get('survivors') or [])]) or 'None'}")
    lines.append("")

    s1 = report.get("stocks_1m_denoised_recompute") or {}
    lines.append("## Stocks 1m (Fresh Recompute, Excluded Symbols Removed)")
    lines.append("")
    lines.append(f"- Symbols used: {', '.join(s1.get('symbols_used') or [])}")
    cov = s1.get("coverage") or {}
    lines.append(
        f"- Coverage: historical_rows={cov.get('historical_rows')}, historical_days={cov.get('historical_days')}, "
        f"live_rows={cov.get('live_rows')}, live_days={cov.get('live_days')}"
    )
    lines.append("- Strong findings:")
    for r in (s1.get("strong_findings") or []):
        lines.append(f"  - {r.get('pattern')}: lift={r.get('lift')}, signals={r.get('signals')}, evidence={r.get('evidence')}")
    lines.append("- Stable p95/p97 features:")
    for r in (s1.get("stable_features_p95_p97") or [])[:6]:
        lines.append(
            f"  - {r.get('feature')} ({r.get('tail')}): lift_floor={r.get('lift_floor_p95_p97')}, "
            f"signals_floor={r.get('signals_floor_p95_p97')}, symbols={r.get('symbols_hit_floor')}"
        )
    lines.append("")

    idx = report.get("index_1m_exhaust_denoised") or {}
    lines.append("## Index 1m Exhaustion (Denoised)")
    lines.append("")
    lines.append(f"- Stable parameters: {len(idx.get('stable_parameters') or [])}")
    for r in (idx.get("stable_parameters") or [])[:8]:
        lines.append(
            f"  - {r.get('key')}: studies={','.join(r.get('studies') or [])}, "
            f"lift_min={r.get('lift_min')}, signals_min={r.get('signals_min')}"
        )
    lines.append(f"- Stable combos: {len(idx.get('stable_combos') or [])}")
    for r in (idx.get("stable_combos") or [])[:6]:
        lines.append(
            f"  - {r.get('combo')}: studies={','.join(r.get('studies') or [])}, "
            f"lift_min={r.get('lift_min')}, last30_min={r.get('last30_lift_min')}"
        )
    lines.append("")

    eb = report.get("eod_bigmove_summary") or {}
    lines.append("## EOD Big-Move Precursors (Denoised)")
    lines.append("")
    for seg, payload in eb.items():
        comp = payload.get("composite") or {}
        lines.append(
            f"- {seg}: composite strict={comp.get('strict_gate')}, relaxed={comp.get('relaxed_gate')}, "
            f"lift={comp.get('avg_lift')}, recall={comp.get('avg_recall')}, precision={comp.get('avg_precision')}"
        )
        topf = payload.get("top_features") or []
        for r in topf[:4]:
            lines.append(
                f"  - {r.get('feature')} ({r.get('tail')}): lift={r.get('avg_lift')}, "
                f"support={r.get('avg_support_rate')}, recall={r.get('avg_recall')}"
            )
    lines.append("")

    er = report.get("eod_range_summary") or {}
    lines.append("## EOD Range->Next-Day Big Move (Denoised)")
    lines.append("")
    for seg, payload in er.items():
        lines.append(
            f"- {seg}: best_bucket={payload.get('best_bucket')}, "
            f"majority_events_have_pre_range={payload.get('majority_events_have_pre_range')}"
        )
        for r in (payload.get("buckets") or [])[:3]:
            lines.append(
                f"  - {r.get('bucket')}: strict={r.get('strict_gate')}, relaxed={r.get('relaxed_gate')}, "
                f"lift={r.get('avg_lift')}, recall={r.get('avg_recall')}"
            )
    lines.append("")

    gp = report.get("gap_open_summary") or {}
    lines.append("## Gap-Open Direction/Force (Denoised)")
    lines.append("")
    for seg, payload in gp.items():
        lines.append(
            f"- {seg}: days={payload.get('sample_days')}, baseline_cont={payload.get('baseline_cont_0930_close')}, "
            f"baseline_force={payload.get('baseline_strong_force')}"
        )
        for r in (payload.get("top_force_denoised") or [])[:3]:
            lines.append(
                f"  - force {r.get('feature')} ({r.get('tail')}): lift={r.get('lift')}, "
                f"signals={r.get('signals')}, days={r.get('days_hit')}"
            )
    lines.append("")

    ex = report.get("expiry_transfer_summary") or {}
    lines.append("## Expiry->Next Expiry (Denoised)")
    lines.append("")
    for study, payload in ex.items():
        lines.append(
            f"- {study}: sample_rows={payload.get('sample_rows')}, base_rate={payload.get('baseline_event_rate')}, "
            f"confidence={payload.get('confidence')}"
        )
        for r in (payload.get("top_denoised") or [])[:3]:
            lines.append(
                f"  - {r.get('feature')} ({r.get('tail')} q{r.get('quantile')}): "
                f"lift={r.get('lift')}, signals={r.get('signals')}"
            )
    lines.append("")

    g1 = report.get("one_minute_smokes") or {}
    lines.append("## 1m Smoke Status")
    lines.append("")
    lines.append(
        f"- stocks_1m_session_gate: {g1.get('stocks_1m_verdict')} | reasons: "
        f"{'; '.join(g1.get('stocks_1m_reasons') or [])}"
    )
    lines.append(
        f"- index_multiscale_intraday: baseline={g1.get('idx_multi_intraday_baseline')}, "
        f"candidate={g1.get('idx_multi_intraday_candidate')}"
    )
    lines.append(
        f"- index_multiscale_eod: baseline={g1.get('idx_multi_eod_baseline')}, "
        f"candidate={g1.get('idx_multi_eod_candidate')}"
    )
    lines.append("")

    lines.append("## Research Verdict")
    lines.append("")
    lines.append(f"- Final recommendation: {report.get('final_recommendation')}")
    lines.append("- Rule: high-overfit / unstable heads remain base; only denoised, evidence-passing pieces are allowed.")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    excluded = _parse_exclusions()

    h2 = _load_json(TUNER_H2)
    h5 = _load_json(TUNER_H5)
    eod_head = _load_json(EOD_HEAD)
    eod_symbol = _load_json(EOD_SYMBOL)
    relaxed = _load_json(RELAXED)
    eod_big = _load_json(EOD_BIG)
    eod_range = _load_json(EOD_RANGE)
    idx_exh = _load_json(IDX_1M_EXH)
    idx_multi = _load_json(IDX_1M_MULTI)
    smoke_1m = _load_json(SMOKE_1M)
    gap = _load_json(GAP)
    expiry = _load_json(EXPIRY)

    segment_compare = _denoise_tuner(h2, h5)
    eod_head_denoised = _denoise_eod_heads(eod_head)
    symbolwise_denoised = _denoise_symbolwise(eod_symbol, relaxed, excluded=excluded)
    stocks_1m_recompute = _recompute_stocks_1m_excluded(excluded=excluded)
    index_1m_denoised = _denoise_index_1m_exhaust(idx_exh)
    eod_big_summary = _summarize_eod_big(eod_big)
    eod_range_summary = _summarize_eod_range(eod_range)
    gap_summary = _summarize_gap(gap)
    expiry_summary = _summarize_expiry(expiry)

    idx_intraday = ((idx_multi.get("segments") or {}).get("INTRADAY_INDEX_15M") or {})
    idx_eod = ((idx_multi.get("segments") or {}).get("EOD_INDEX") or {})
    idx_intraday_base = _safe_float(((idx_intraday.get("baseline") or {}).get("class_score")))
    idx_intraday_cand = _safe_float(
        (((idx_intraday.get("tuning") or {}).get("selected") or {}).get("mixed_eval") or {}).get("class_score")
    )
    idx_eod_base = _safe_float(((idx_eod.get("baseline") or {}).get("class_score")))
    idx_eod_cand = _safe_float(
        (((idx_eod.get("tuning") or {}).get("selected") or {}).get("mixed_eval") or {}).get("class_score")
    )

    # Final global recommendation summary.
    seg_rows = segment_compare.get("rows") or []
    promoted = [r["segment"] for r in seg_rows if r.get("decision") == "PROMOTE_CANDIDATE"]
    hold_base = [r["segment"] for r in seg_rows if r.get("decision") == "HOLD_BASE"]
    partial = [r["segment"] for r in seg_rows if r.get("decision") == "PARTIAL_OR_SHADOW"]

    one_minute_fail = str(smoke_1m.get("verdict") or "").upper() != "PASS"
    idx_multi_weaker = (idx_intraday_cand < idx_intraday_base) or (idx_eod_cand < idx_eod_base)

    eod_index_head_rows = (eod_head_denoised.get("EOD_INDEX") or [])
    eod_index_combined_pass = any(
        bool(r.get("denoise_pass")) and str(r.get("head")) == "combined" for r in eod_index_head_rows
    )
    survivors = [r.get("symbol") for r in (symbolwise_denoised.get("survivors") or []) if r.get("symbol")]

    production_promote_segments: List[str] = []
    shadow_candidates: List[str] = []
    for seg in promoted:
        if str(seg).startswith("INTRADAY_"):
            # Intraday promotion is blocked while 1m guards are failing.
            if one_minute_fail or idx_multi_weaker:
                shadow_candidates.append(seg)
            else:
                production_promote_segments.append(seg)
            continue
        if seg == "EOD_INDEX":
            # EOD index promotion requires positive head-level evidence too.
            if eod_index_combined_pass:
                production_promote_segments.append(seg)
            else:
                shadow_candidates.append(seg)
            continue
        production_promote_segments.append(seg)

    production_partial: List[str] = []
    if "EOD_STOCKS" in partial:
        if survivors:
            production_partial.append("EOD_STOCKS_SYMBOL_OVERRIDES")
        else:
            shadow_candidates.append("EOD_STOCKS_SYMBOL_OVERRIDES")

    final_rec = {
        "production_promote_segments": production_promote_segments,
        "production_partial": production_partial,
        "shadow_candidates": sorted(set(shadow_candidates)),
        "hold_base_segments": hold_base,
        "symbol_overrides_survivors": survivors,
        "one_minute_guard": {
            "stocks_1m_gate_pass": not one_minute_fail,
            "index_1m_multiscale_candidate_beats_baseline": not idx_multi_weaker,
        },
    }

    report: Dict[str, Any] = {
        "generated_at": _now(),
        "excluded_symbols": excluded,
        "sources": {
            "tuner_holdout_2": str(TUNER_H2),
            "tuner_holdout_5": str(TUNER_H5),
            "eod_head_optimization": str(EOD_HEAD),
            "eod_symbolwise_tuner": str(EOD_SYMBOL),
            "relaxed_gate": str(RELAXED),
            "stocks_1m_base": str(ROOT / "sandbox_stocks_1m_bigmove_precursor_research.py"),
        },
        "segment_compare": segment_compare,
        "eod_head_denoised": eod_head_denoised,
        "symbolwise_denoised": symbolwise_denoised,
        "stocks_1m_denoised_recompute": stocks_1m_recompute,
        "index_1m_exhaust_denoised": index_1m_denoised,
        "eod_bigmove_summary": eod_big_summary,
        "eod_range_summary": eod_range_summary,
        "gap_open_summary": gap_summary,
        "expiry_transfer_summary": expiry_summary,
        "one_minute_smokes": {
            "stocks_1m_verdict": smoke_1m.get("verdict"),
            "stocks_1m_reasons": smoke_1m.get("verdict_reasons") or [],
            "idx_multi_intraday_baseline": _round(idx_intraday_base),
            "idx_multi_intraday_candidate": _round(idx_intraday_cand),
            "idx_multi_eod_baseline": _round(idx_eod_base),
            "idx_multi_eod_candidate": _round(idx_eod_cand),
        },
        "final_recommendation": final_rec,
    }

    ts = _stamp()
    out_json = LOGS / f"sandbox_all_heads_denoised_compare_{ts}.json"
    out_md = LOGS / f"sandbox_all_heads_denoised_compare_{ts}.md"
    latest_json = LOGS / "sandbox_all_heads_denoised_compare_latest.json"
    latest_md = LOGS / "sandbox_all_heads_denoised_compare_latest.md"

    blob = json.dumps(report, indent=2, default=str)
    out_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _build_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
