#!/usr/bin/env python3
"""
Findings fine-tune + denoise ranker.

Reads latest consolidated research outputs:
- sandbox_best_findings_multiframe_perfection_audit_latest.json
- sandbox_nifty_banknifty_8stocks_multiframe_relation_research_latest.json

Builds unified finding candidates across:
1) Signal findings (lift/support/event-rate based)
2) Relation findings (corr/sign-agreement based)
3) Prediction findings (delta directional accuracy based)

Then applies strict denoise gates and reports:
- where findings run best ("bestest chalti hai")
- noise before vs after denoise
- top tuned finding set by timeframe/family
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"

AUDIT_JSON = LOG_DIR / "sandbox_best_findings_multiframe_perfection_audit_latest.json"
REL_JSON = LOG_DIR / "sandbox_nifty_banknifty_8stocks_multiframe_relation_research_latest.json"


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v) or np.isinf(v):
            return None
        return round(float(v), d)
    return v


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _round(float(obj), 6)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        fv = float(v)
        if np.isnan(fv) or np.isinf(fv):
            return default
        return fv
    except Exception:
        return default


def _tf_from_key(k: str) -> str:
    if k == "one_m":
        return "1m"
    if k == "fifteen_m":
        return "15m"
    if k == "eod":
        return "eod"
    return k


def _signal_score(lift: float, event_rate: float, baseline: float, support: int) -> float:
    edge = max(0.0, lift - 1.0)
    precision_gain = max(0.0, event_rate - baseline)
    support_factor = math.log1p(max(0, support))
    return edge * (event_rate + precision_gain) * support_factor


def _relation_score(corr_abs: float, sign_agree: float, rows: int, lead_corr_abs: float) -> float:
    support_factor = math.log1p(max(0, rows))
    return (0.75 * corr_abs + 0.25 * lead_corr_abs) * sign_agree * support_factor


def _prediction_score(delta_dir: float, full_dir: float, rows: int) -> float:
    edge = max(0.0, delta_dir)
    support_factor = math.log1p(max(0, rows))
    return edge * max(0.0, full_dir) * support_factor


def _signal_gate(tf: str, lift: float, support: int, event_rate: float, baseline: float) -> bool:
    if tf == "1m":
        return lift >= 1.30 and support >= 40 and event_rate >= baseline + 0.02
    if tf == "15m":
        return lift >= 1.25 and support >= 40 and event_rate >= baseline + 0.015
    return lift >= 1.20 and support >= 20 and event_rate >= baseline + 0.01


def _relation_gate(tf: str, corr_abs: float, sign_agree: float, rows: int, lead_corr_abs: float) -> bool:
    if tf == "1m":
        return corr_abs >= 0.50 and sign_agree >= 0.67 and rows >= 300
    if tf == "15m":
        return corr_abs >= 0.45 and sign_agree >= 0.64 and rows >= 300
    return corr_abs >= 0.40 and sign_agree >= 0.64 and rows >= 120 and lead_corr_abs >= 0.06


def _prediction_gate(tf: str, delta_dir: float, full_dir: float, rows: int) -> bool:
    if tf == "1m":
        return delta_dir >= 0.02 and full_dir >= 0.52 and rows >= 600
    if tf == "15m":
        return delta_dir >= 0.01 and full_dir >= 0.53 and rows >= 500
    return delta_dir >= 0.03 and full_dir >= 0.47 and rows >= 180


def _extract_signal_candidates(audit: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    validation = audit.get("validation", {})
    if not isinstance(validation, dict):
        return out
    for tf_key, tf_obj in validation.items():
        if not isinstance(tf_obj, dict):
            continue
        tf = _tf_from_key(tf_key)
        for segment in ["stocks", "index"]:
            seg_obj = tf_obj.get(segment, {})
            if not isinstance(seg_obj, dict):
                continue
            for g in seg_obj.get("global_rules", []) or []:
                if not isinstance(g, dict):
                    continue
                lift = _safe_float(g.get("lift"))
                support = int(_safe_float(g.get("signals")))
                event_rate = _safe_float(g.get("event_rate"))
                baseline = _safe_float(g.get("baseline_event_rate"))
                score = _signal_score(lift, event_rate, baseline, support)
                noise = 1.0 - event_rate
                out.append(
                    {
                        "family": "signal",
                        "timeframe": tf,
                        "segment": segment,
                        "target": None,
                        "name": str(g.get("rule")),
                        "support": support,
                        "lift": lift,
                        "event_rate": event_rate,
                        "baseline": baseline,
                        "noise": noise,
                        "score": score,
                        "is_denoised_pass": _signal_gate(tf, lift, support, event_rate, baseline),
                        "meta": {
                            "event_col": g.get("event_col"),
                        },
                    }
                )
    return out


def _extract_relation_candidates(rel: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    tfs = rel.get("timeframes", {})
    if not isinstance(tfs, dict):
        return out
    for tf_key, tf_obj in tfs.items():
        if not isinstance(tf_obj, dict):
            continue
        tf = _tf_from_key(tf_key)
        targets = tf_obj.get("targets", {})
        if not isinstance(targets, dict):
            continue
        for target, t_obj in targets.items():
            if not isinstance(t_obj, dict):
                continue
            pr = t_obj.get("pair_relation", {})
            for pair in pr.get("pairs", []) or []:
                if not isinstance(pair, dict):
                    continue
                ps = pair.get("pair_stats", {}) if isinstance(pair.get("pair_stats"), dict) else {}
                ll = pair.get("lead_lag", {}) if isinstance(pair.get("lead_lag"), dict) else {}
                lead = ll.get("best_feature_leads", {}) if isinstance(ll.get("best_feature_leads"), dict) else {}
                corr = abs(_safe_float(ps.get("corr")))
                sign = _safe_float(ps.get("sign_agree_rate"))
                rows = int(_safe_float(ps.get("rows")))
                lead_corr = abs(_safe_float(lead.get("corr")))
                score = _relation_score(corr, sign, rows, lead_corr)
                noise = 1.0 - sign
                out.append(
                    {
                        "family": "relation",
                        "timeframe": tf,
                        "segment": "mixed",
                        "target": target,
                        "name": f"pair:{pair.get('stock')}",
                        "support": rows,
                        "lift": corr,
                        "event_rate": sign,
                        "baseline": lead_corr,
                        "noise": noise,
                        "score": score,
                        "is_denoised_pass": _relation_gate(tf, corr, sign, rows, lead_corr),
                        "meta": {
                            "corr_abs": corr,
                            "lead_corr_abs": lead_corr,
                            "stock": pair.get("stock"),
                        },
                    }
                )
            br = t_obj.get("basket_relation", {})
            if isinstance(br, dict):
                for bname, b in br.items():
                    if not isinstance(b, dict):
                        continue
                    ps = b.get("pair_stats", {}) if isinstance(b.get("pair_stats"), dict) else {}
                    ll = b.get("lead_lag", {}) if isinstance(b.get("lead_lag"), dict) else {}
                    lead = ll.get("best_feature_leads", {}) if isinstance(ll.get("best_feature_leads"), dict) else {}
                    corr = abs(_safe_float(ps.get("corr")))
                    sign = _safe_float(ps.get("sign_agree_rate"))
                    rows = int(_safe_float(ps.get("rows")))
                    lead_corr = abs(_safe_float(lead.get("corr")))
                    score = _relation_score(corr, sign, rows, lead_corr)
                    noise = 1.0 - sign
                    out.append(
                        {
                            "family": "relation",
                            "timeframe": tf,
                            "segment": "basket",
                            "target": target,
                            "name": f"basket:{bname}",
                            "support": rows,
                            "lift": corr,
                            "event_rate": sign,
                            "baseline": lead_corr,
                            "noise": noise,
                            "score": score,
                            "is_denoised_pass": _relation_gate(tf, corr, sign, rows, lead_corr),
                            "meta": {
                                "corr_abs": corr,
                                "lead_corr_abs": lead_corr,
                            },
                        }
                    )
    return out


def _extract_prediction_candidates(rel: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    tfs = rel.get("timeframes", {})
    if not isinstance(tfs, dict):
        return out
    for tf_key, tf_obj in tfs.items():
        if not isinstance(tf_obj, dict):
            continue
        tf = _tf_from_key(tf_key)
        targets = tf_obj.get("targets", {})
        if not isinstance(targets, dict):
            continue
        for target, t_obj in targets.items():
            if not isinstance(t_obj, dict):
                continue
            pred = t_obj.get("prediction", {})
            if not isinstance(pred, dict):
                continue
            for hk, pv in pred.items():
                if not isinstance(pv, dict):
                    continue
                rows = int(_safe_float(pv.get("rows")))
                full = pv.get("full_model", {}) if isinstance(pv.get("full_model"), dict) else {}
                delta = pv.get("delta_full_minus_baseline", {}) if isinstance(pv.get("delta_full_minus_baseline"), dict) else {}
                full_dir = _safe_float(full.get("directional_accuracy"))
                delta_dir = _safe_float(delta.get("directional_accuracy"))
                corr = _safe_float(full.get("corr_pred_actual"))
                score = _prediction_score(delta_dir, full_dir, rows)
                noise = 1.0 - max(0.0, full_dir)
                out.append(
                    {
                        "family": "prediction",
                        "timeframe": tf,
                        "segment": "mixed",
                        "target": target,
                        "name": f"pred:{hk}",
                        "support": rows,
                        "lift": delta_dir,
                        "event_rate": full_dir,
                        "baseline": corr,
                        "noise": noise,
                        "score": score,
                        "is_denoised_pass": _prediction_gate(tf, delta_dir, full_dir, rows),
                        "meta": {
                            "full_corr": corr,
                        },
                    }
                )
    return out


def _summarize(cands: pd.DataFrame) -> Dict[str, Any]:
    if cands.empty:
        return {}
    total = len(cands)
    passed = cands[cands["is_denoised_pass"]].copy()
    def _grp(df: pd.DataFrame) -> List[Dict[str, Any]]:
        if df.empty:
            return []
        g = (
            df.groupby(["family", "timeframe"], dropna=False)
            .agg(
                findings=("name", "count"),
                avg_score=("score", "mean"),
                avg_noise=("noise", "mean"),
                avg_support=("support", "mean"),
            )
            .reset_index()
            .sort_values(["avg_score", "findings"], ascending=[False, False])
        )
        return g.to_dict(orient="records")

    before = _grp(cands)
    after = _grp(passed)

    best_by_tf: Dict[str, Any] = {}
    for tf in sorted(cands["timeframe"].dropna().unique().tolist()):
        p = passed[passed["timeframe"] == tf].copy()
        if p.empty:
            best_by_tf[tf] = {"best_overall": None, "top5": []}
            continue
        p = p.sort_values(["score", "support"], ascending=[False, False])
        best_by_tf[tf] = {
            "best_overall": p.iloc[0].to_dict(),
            "top5": p.head(5).to_dict(orient="records"),
        }

    best_global = (
        passed.sort_values(["score", "support"], ascending=[False, False]).head(12).to_dict(orient="records")
        if not passed.empty
        else []
    )

    noise_before = float(cands["noise"].mean()) if total else None
    noise_after = float(passed["noise"].mean()) if not passed.empty else None
    noise_reduction = (noise_before - noise_after) if (noise_before is not None and noise_after is not None) else None

    return {
        "findings_total": int(total),
        "denoise_pass_total": int(len(passed)),
        "denoise_pass_rate": _round(len(passed) / max(1, total)),
        "noise_before_avg": _round(noise_before),
        "noise_after_avg": _round(noise_after),
        "noise_reduction_abs": _round(noise_reduction),
        "by_family_timeframe_before": before,
        "by_family_timeframe_after": after,
        "best_by_timeframe": best_by_tf,
        "best_global_top12": best_global,
    }


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Findings Fine-tune + Denoise Report")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    s = report.get("summary", {})
    if isinstance(s, dict):
        lines.append(
            f"- Findings total `{s.get('findings_total')}` | denoise pass `{s.get('denoise_pass_total')}` "
            f"({s.get('denoise_pass_rate')})"
        )
        lines.append(
            f"- Noise avg before `{s.get('noise_before_avg')}` -> after `{s.get('noise_after_avg')}` "
            f"(reduction `{s.get('noise_reduction_abs')}`)"
        )
    lines.append("")

    lines.append("## Bestest Where It Runs")
    btf = s.get("best_by_timeframe", {}) if isinstance(s, dict) else {}
    if isinstance(btf, dict):
        for tf in ["1m", "15m", "eod"]:
            b = btf.get(tf, {})
            bo = b.get("best_overall") if isinstance(b, dict) else None
            if isinstance(bo, dict):
                lines.append(
                    f"- `{tf}` best: `{bo.get('family')} | {bo.get('target')} | {bo.get('name')}` "
                    f"score `{_round(bo.get('score'))}`, noise `{_round(bo.get('noise'))}`"
                )
            top5 = b.get("top5", []) if isinstance(b, dict) else []
            for r in top5[:3]:
                lines.append(
                    f"  - `{r.get('family')} | {r.get('target')} | {r.get('name')}` "
                    f"score `{_round(r.get('score'))}`, support `{r.get('support')}`"
                )
    lines.append("")

    lines.append("## Global Top 12")
    for r in s.get("best_global_top12", [])[:12]:
        lines.append(
            f"- `{r.get('timeframe')} | {r.get('family')} | {r.get('target')} | {r.get('name')}` "
            f"score `{_round(r.get('score'))}`, noise `{_round(r.get('noise'))}`, support `{r.get('support')}`"
        )
    lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    if not AUDIT_JSON.exists():
        raise FileNotFoundError(f"Missing audit report: {AUDIT_JSON}")
    if not REL_JSON.exists():
        raise FileNotFoundError(f"Missing relation report: {REL_JSON}")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    rel = json.loads(REL_JSON.read_text(encoding="utf-8"))

    rows = []
    rows.extend(_extract_signal_candidates(audit))
    rows.extend(_extract_relation_candidates(rel))
    rows.extend(_extract_prediction_candidates(rel))
    cands = pd.DataFrame(rows)
    if cands.empty:
        report = {
            "generated_at": datetime.now().isoformat(),
            "note": "No candidates found from input reports.",
            "summary": {},
        }
    else:
        report = {
            "generated_at": datetime.now().isoformat(),
            "inputs": {
                "audit_json": str(AUDIT_JSON),
                "relation_json": str(REL_JSON),
            },
            "denoise_gates": {
                "signal": {
                    "1m": "lift>=1.30, support>=40, event_rate>=baseline+0.02",
                    "15m": "lift>=1.25, support>=40, event_rate>=baseline+0.015",
                    "eod": "lift>=1.20, support>=20, event_rate>=baseline+0.01",
                },
                "relation": {
                    "1m": "corr>=0.50, sign>=0.67, rows>=300",
                    "15m": "corr>=0.45, sign>=0.64, rows>=300",
                    "eod": "corr>=0.40, sign>=0.64, rows>=120, lead_corr>=0.06",
                },
                "prediction": {
                    "1m": "delta_dir>=0.02, full_dir>=0.52, rows>=600",
                    "15m": "delta_dir>=0.01, full_dir>=0.53, rows>=500",
                    "eod": "delta_dir>=0.03, full_dir>=0.47, rows>=180",
                },
            },
            "summary": _summarize(cands),
            "candidates_top200_by_score": (
                cands.sort_values(["is_denoised_pass", "score", "support"], ascending=[False, False, False])
                .head(200)
                .to_dict(orient="records")
            ),
        }
    report = _jsonify(report)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_findings_finetune_denoise_ranker_{ts}.json"
    out_md = LOG_DIR / f"sandbox_findings_finetune_denoise_ranker_{ts}.md"
    latest_json = LOG_DIR / "sandbox_findings_finetune_denoise_ranker_latest.json"
    latest_md = LOG_DIR / "sandbox_findings_finetune_denoise_ranker_latest.md"

    blob = json.dumps(report, indent=2, default=str)
    out_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _to_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "report_json": str(out_json),
                "report_md": str(out_md),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
