#!/usr/bin/env python3
"""
Build research-fusion dual ultra models (stocks/index) and compare vs base.

This is a sandbox evidence combiner:
- Uses latest 1m + 15m + EOD research outputs.
- Produces separate model blueprints for STOCKS and INDEX.
- Quantifies expected delta vs current base ultra-hybrid.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"

TUNER_H2 = LOGS / "sandbox_ultra_hybrid_signal_capture_tuner_20260307_091855.json"
TUNER_H5 = LOGS / "sandbox_ultra_hybrid_signal_capture_tuner_20260307_092439.json"
EOD_HEAD = LOGS / "sandbox_eod_head_optimization_research_latest.json"
RELAXED = LOGS / "sandbox_relaxed_gate_signal_allowed_latest.json"
STOCKS_1M = LOGS / "sandbox_stocks_1m_bigmove_precursor_research_latest.json"
IDX_1M_EXH = LOGS / "sandbox_index_1m_move_exhaustion_research_latest.json"
IDX_MULTI = LOGS / "ultra_index_multiscale_smoke_20260307_092504.json"
SMOKE_1M = LOGS / "smoke_1m_session_gate_20260307.json"


def _load(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _f(v: Any, d: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(d)


def _r(v: Any, d: int = 4) -> Any:
    try:
        return round(float(v), d)
    except Exception:
        return None


def _weighted(values: List[float], weights: List[float]) -> float:
    num = 0.0
    den = 0.0
    for v, w in zip(values, weights):
        if w <= 0:
            continue
        num += float(v) * float(w)
        den += float(w)
    return (num / den) if den > 0 else 0.0


def _segment_from_tuner(payload: Dict[str, Any], seg: str) -> Dict[str, Any]:
    return ((payload.get("segments") or {}).get(seg) or {})


def _best_delta(seg_payload: Dict[str, Any]) -> Dict[str, float]:
    best = seg_payload.get("best_candidate") or {}
    d = best.get("delta_vs_baseline") or {}
    rmse = best.get("rmse_improvement_vs_baseline_pct") or {}
    rows = seg_payload.get("rows") or {}
    return {
        "class_delta": _f(d.get("class_score")),
        "signal_rate_delta": _f(d.get("signal_rate")),
        "rmse_improve_combined_pct": _f(rmse.get("combined")),
        "test_rows": _f(rows.get("test"), 0.0),
    }


def _stocks_1m_strength(stocks_1m: Dict[str, Any]) -> Dict[str, Any]:
    findings = (((stocks_1m.get("consolidated_findings") or {}).get("findings_ranked")) or [])
    strong = [x for x in findings if str(x.get("status")) == "strong"]
    return {
        "strong_count": len(strong),
        "top_strong": strong[:4],
    }


def _index_1m_strength(idx_exh: Dict[str, Any]) -> Dict[str, Any]:
    studies = idx_exh.get("event_studies") or {}
    key_hits: Dict[str, int] = {}
    for _, st in studies.items():
        for row in (st.get("top_robust_parameters") or []):
            if _f(row.get("lift")) >= 1.12 and int(row.get("signals") or 0) >= 120:
                k = f"{row.get('feature')}|{row.get('tail')}"
                key_hits[k] = key_hits.get(k, 0) + 1
    stable = [k for k, v in key_hits.items() if v >= 2]
    return {"stable_marker_count": len(stable), "stable_markers": stable[:8]}


def _eod_head_summary(eod_head: Dict[str, Any], seg: str) -> Dict[str, Any]:
    agg = (((eod_head.get("segments") or {}).get(seg) or {}).get("per_head_aggregate") or {})
    out: Dict[str, Any] = {}
    for head, payload in agg.items():
        avg = (payload or {}).get("avg") or {}
        out[head] = {
            "strict_gate": bool((payload or {}).get("strict_gate_passed")),
            "relaxed_gate": bool((payload or {}).get("relaxed_gate_passed")),
            "class_delta": _f(avg.get("class_score_delta")),
            "rmse_improve_pct": _f(avg.get("combined_rmse_improve_pct")),
            "signal_delta": _f(avg.get("signal_rate_delta")),
        }
    return out


def _build_report() -> Dict[str, Any]:
    h2 = _load(TUNER_H2)
    h5 = _load(TUNER_H5)
    eod = _load(EOD_HEAD)
    relaxed = _load(RELAXED)
    s1m = _load(STOCKS_1M)
    i1m = _load(IDX_1M_EXH)
    im = _load(IDX_MULTI)
    smoke = _load(SMOKE_1M)

    # 15m deltas from tuner (best candidate vs baseline), weighted by test rows.
    s15_h2 = _best_delta(_segment_from_tuner(h2, "INTRADAY_STOCKS_15M"))
    s15_h5 = _best_delta(_segment_from_tuner(h5, "INTRADAY_STOCKS_15M"))
    i15_h2 = _best_delta(_segment_from_tuner(h2, "INTRADAY_INDEX_15M"))
    i15_h5 = _best_delta(_segment_from_tuner(h5, "INTRADAY_INDEX_15M"))
    ei_h2 = _best_delta(_segment_from_tuner(h2, "EOD_INDEX"))
    ei_h5 = _best_delta(_segment_from_tuner(h5, "EOD_INDEX"))
    es_h2 = _best_delta(_segment_from_tuner(h2, "EOD_STOCKS"))
    es_h5 = _best_delta(_segment_from_tuner(h5, "EOD_STOCKS"))

    s15_class = _weighted([s15_h2["class_delta"], s15_h5["class_delta"]], [s15_h2["test_rows"], s15_h5["test_rows"]])
    s15_rmse = _weighted([s15_h2["rmse_improve_combined_pct"], s15_h5["rmse_improve_combined_pct"]], [s15_h2["test_rows"], s15_h5["test_rows"]])

    i15_class = _weighted([i15_h2["class_delta"], i15_h5["class_delta"]], [i15_h2["test_rows"], i15_h5["test_rows"]])
    i15_rmse = _weighted([i15_h2["rmse_improve_combined_pct"], i15_h5["rmse_improve_combined_pct"]], [i15_h2["test_rows"], i15_h5["test_rows"]])

    ei_class = _weighted([ei_h2["class_delta"], ei_h5["class_delta"]], [ei_h2["test_rows"], ei_h5["test_rows"]])
    ei_rmse = _weighted([ei_h2["rmse_improve_combined_pct"], ei_h5["rmse_improve_combined_pct"]], [ei_h2["test_rows"], ei_h5["test_rows"]])

    es_class = _weighted([es_h2["class_delta"], es_h5["class_delta"]], [es_h2["test_rows"], es_h5["test_rows"]])
    es_rmse = _weighted([es_h2["rmse_improve_combined_pct"], es_h5["rmse_improve_combined_pct"]], [es_h2["test_rows"], es_h5["test_rows"]])

    eod_stocks_heads = _eod_head_summary(eod, "EOD_STOCKS")
    eod_index_heads = _eod_head_summary(eod, "EOD_INDEX")

    stocks_1m_strength = _stocks_1m_strength(s1m)
    index_1m_strength = _index_1m_strength(i1m)

    idx_intraday = ((im.get("segments") or {}).get("INTRADAY_INDEX_15M") or {})
    idx_eod = ((im.get("segments") or {}).get("EOD_INDEX") or {})
    idx_intraday_base = _f(((idx_intraday.get("baseline") or {}).get("class_score")))
    idx_intraday_cand = _f(
        (((idx_intraday.get("tuning") or {}).get("selected") or {}).get("mixed_eval") or {}).get("class_score")
    )
    idx_eod_base = _f(((idx_eod.get("baseline") or {}).get("class_score")))
    idx_eod_cand = _f(
        (((idx_eod.get("tuning") or {}).get("selected") or {}).get("mixed_eval") or {}).get("class_score")
    )

    relaxed_rows = (((relaxed.get("segments") or {}).get("EOD_STOCKS") or {}).get("rows") or [])
    best_allowed = [str(r.get("symbol")) for r in relaxed_rows if bool(r.get("best_signal_allowed"))]
    relaxed_pass = [str(r.get("symbol")) for r in relaxed_rows if bool(r.get("relaxed_gate_passed"))]

    stocks_blueprint = {
        "name": "ULTRA_STOCKS_RESEARCH_V1_SANDBOX",
        "design": {
            "INTRADAY_STOCKS_15M": {
                "head_pack": "ultrastable_nonoise",
                "source": "sandbox_ultra_hybrid_signal_capture_tuner (h2+h5 weighted)",
                "expected_class_delta_vs_base": _r(s15_class),
                "expected_rmse_improve_pct_vs_base": _r(s15_rmse),
            },
            "EOD_STOCKS": {
                "direction_head": "base (direction tuned not gated)",
                "spike_head": "relaxed_tuned",
                "gain_head": "relaxed_tuned",
                "stop_head": "relaxed_tuned",
                "source": "sandbox_eod_head_optimization_research",
                "combined_head_avg_class_delta": _r((eod_stocks_heads.get("combined") or {}).get("class_delta")),
                "combined_head_avg_rmse_improve_pct": _r((eod_stocks_heads.get("combined") or {}).get("rmse_improve_pct")),
                "relaxed_gate_symbols": relaxed_pass,
                "best_signal_allowed_symbols": best_allowed,
            },
            "ONE_MIN_STOCKS_NOISE_FILTER": {
                "strong_findings_count": stocks_1m_strength.get("strong_count"),
                "top_findings": stocks_1m_strength.get("top_strong"),
            },
        },
    }

    # Index model keeps base heads where tuned evidence is unstable.
    index_blueprint = {
        "name": "ULTRA_INDEX_RESEARCH_V1_SANDBOX",
        "design": {
            "INTRADAY_INDEX_15M": {
                "head_pack": "base",
                "reason": "tuned candidate unstable (h2 positive, h5 negative)",
                "tuned_class_delta_h2h5_weighted": _r(i15_class),
                "tuned_rmse_improve_h2h5_weighted_pct": _r(i15_rmse),
            },
            "EOD_INDEX": {
                "head_pack": "base",
                "reason": "EOD head optimization combined gate failed",
                "tuned_class_delta_h2h5_weighted": _r(ei_class),
                "tuned_rmse_improve_h2h5_weighted_pct": _r(ei_rmse),
            },
            "ONE_MIN_INDEX_NOISE_FILTER": {
                "stable_marker_count": index_1m_strength.get("stable_marker_count"),
                "stable_markers": index_1m_strength.get("stable_markers"),
                "multiscale_intraday_base_vs_candidate": {"base": _r(idx_intraday_base), "candidate": _r(idx_intraday_cand)},
                "multiscale_eod_base_vs_candidate": {"base": _r(idx_eod_base), "candidate": _r(idx_eod_cand)},
            },
        },
    }

    # Quantified compare vs base (sandbox expected deltas).
    # Stocks overall: blend intraday 15m tuned + eod stocks combined head.
    stocks_overall_class = (s15_class + _f((eod_stocks_heads.get("combined") or {}).get("class_delta"))) / 2.0
    stocks_overall_rmse = (s15_rmse + _f((eod_stocks_heads.get("combined") or {}).get("rmse_improve_pct"))) / 2.0

    # Index overall: base-selected means 0 deployment delta.
    index_overall_class = 0.0
    index_overall_rmse = 0.0

    guard = {
        "stocks_1m_session_gate_verdict": str(smoke.get("verdict")),
        "stocks_1m_session_gate_reasons": smoke.get("verdict_reasons") or [],
        "index_multiscale_candidate_beats_baseline": bool((idx_intraday_cand >= idx_intraday_base) and (idx_eod_cand >= idx_eod_base)),
    }

    final = {
        "stocks_model_expected_vs_base": {
            "class_delta": _r(stocks_overall_class),
            "rmse_improve_pct": _r(stocks_overall_rmse),
            "interpretation": "positive_expected_if_1m_noise_filters_used_as_guard_not_hard_entry_trigger",
        },
        "index_model_expected_vs_base": {
            "class_delta": _r(index_overall_class),
            "rmse_improve_pct": _r(index_overall_rmse),
            "interpretation": "base_kept_due_tuned_instability; 1m markers used for risk control only",
        },
        "guard_status": guard,
    }

    return {
        "generated_at": datetime.now().isoformat(),
        "mode": "dual_ultra_model_builder_compare_sandbox",
        "stocks_blueprint": stocks_blueprint,
        "index_blueprint": index_blueprint,
        "baseline_reference_metrics": {
            "EOD_STOCKS_h2h5_weighted_class_delta": _r(es_class),
            "EOD_STOCKS_h2h5_weighted_rmse_improve_pct": _r(es_rmse),
            "EOD_INDEX_h2h5_weighted_class_delta": _r(ei_class),
            "EOD_INDEX_h2h5_weighted_rmse_improve_pct": _r(ei_rmse),
            "INTRADAY_STOCKS_15M_h2h5_weighted_class_delta": _r(s15_class),
            "INTRADAY_STOCKS_15M_h2h5_weighted_rmse_improve_pct": _r(s15_rmse),
            "INTRADAY_INDEX_15M_h2h5_weighted_class_delta": _r(i15_class),
            "INTRADAY_INDEX_15M_h2h5_weighted_rmse_improve_pct": _r(i15_rmse),
        },
        "final_compare": final,
    }


def _to_md(report: Dict[str, Any]) -> str:
    s = report.get("stocks_blueprint") or {}
    i = report.get("index_blueprint") or {}
    f = report.get("final_compare") or {}
    g = (f.get("guard_status") or {})

    lines: List[str] = []
    lines.append("# Dual Ultra Model Builder Compare (Sandbox)")
    lines.append("")
    lines.append(f"- Generated: {report.get('generated_at')}")
    lines.append("")

    lines.append("## Stocks Model (Separate)")
    lines.append(f"- Name: {s.get('name')}")
    d = (s.get("design") or {})
    is15 = d.get("INTRADAY_STOCKS_15M") or {}
    es = d.get("EOD_STOCKS") or {}
    o1 = d.get("ONE_MIN_STOCKS_NOISE_FILTER") or {}
    lines.append(
        f"- INTRADAY_STOCKS_15M tuned expected delta: class {is15.get('expected_class_delta_vs_base')}, "
        f"rmse% {is15.get('expected_rmse_improve_pct_vs_base')}"
    )
    lines.append(
        f"- EOD_STOCKS combined tuned delta: class {es.get('combined_head_avg_class_delta')}, "
        f"rmse% {es.get('combined_head_avg_rmse_improve_pct')}"
    )
    lines.append(f"- Relaxed pass symbols: {', '.join(es.get('relaxed_gate_symbols') or [])}")
    lines.append(f"- Best-signal symbols: {', '.join(es.get('best_signal_allowed_symbols') or [])}")
    lines.append(f"- 1m strong finding count: {o1.get('strong_findings_count')}")
    lines.append("")

    lines.append("## Index Model (Separate)")
    lines.append(f"- Name: {i.get('name')}")
    di = (i.get("design") or {})
    ii15 = di.get("INTRADAY_INDEX_15M") or {}
    ei = di.get("EOD_INDEX") or {}
    oi = di.get("ONE_MIN_INDEX_NOISE_FILTER") or {}
    lines.append(
        f"- INTRADAY_INDEX_15M decision: {ii15.get('head_pack')} "
        f"(tuned weighted class {ii15.get('tuned_class_delta_h2h5_weighted')}, "
        f"rmse% {ii15.get('tuned_rmse_improve_h2h5_weighted_pct')})"
    )
    lines.append(
        f"- EOD_INDEX decision: {ei.get('head_pack')} "
        f"(tuned weighted class {ei.get('tuned_class_delta_h2h5_weighted')}, "
        f"rmse% {ei.get('tuned_rmse_improve_h2h5_weighted_pct')})"
    )
    lines.append(f"- 1m stable index markers: {oi.get('stable_marker_count')}")
    lines.append("")

    lines.append("## Compare Vs Base")
    lines.append("")
    sf = f.get("stocks_model_expected_vs_base") or {}
    inf = f.get("index_model_expected_vs_base") or {}
    lines.append(
        f"- Stocks model expected improvement: class {sf.get('class_delta')}, rmse% {sf.get('rmse_improve_pct')}"
    )
    lines.append(
        f"- Index model expected improvement: class {inf.get('class_delta')}, rmse% {inf.get('rmse_improve_pct')}"
    )
    lines.append("")

    lines.append("## Noise/Guard Status")
    lines.append(f"- stocks_1m_session_gate: {g.get('stocks_1m_session_gate_verdict')}")
    lines.append(f"- index_multiscale_candidate_beats_baseline: {g.get('index_multiscale_candidate_beats_baseline')}")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    report = _build_report()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS / f"sandbox_dual_ultra_model_builder_compare_{ts}.json"
    out_md = LOGS / f"sandbox_dual_ultra_model_builder_compare_{ts}.md"
    latest_json = LOGS / "sandbox_dual_ultra_model_builder_compare_latest.json"
    latest_md = LOGS / "sandbox_dual_ultra_model_builder_compare_latest.md"

    blob = json.dumps(report, indent=2, default=str)
    out_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _to_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
