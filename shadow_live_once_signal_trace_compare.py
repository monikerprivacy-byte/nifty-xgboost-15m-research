#!/usr/bin/env python3
"""
One-shot shadow live signal trace compare:
- baseline (ultra_hybrid base manifest)
- old shadow challenger manifest
- new/current shadow challenger manifest

Outputs:
- logs/shadow_live_once_signal_trace_compare_YYYYMMDD_HHMMSS.json
- logs/shadow_live_once_signal_trace_compare_YYYYMMDD_HHMMSS.md
- logs/shadow_live_once_signal_trace_compare_latest.json
- logs/shadow_live_once_signal_trace_compare_latest.md
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import shadow_execution_intraday_index_15m as shadow


ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
DEFAULT_OLD = LOGS / "ultra_hybrid_manifest_shadow_backup_before_threshold_tune_20260308_160714.json"
DEFAULT_NEW = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"
DEFAULT_RUNTIME = ROOT / "data" / "shadow_runtime_v21.json"


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _to_float(v: Any, d: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(d)


def _avg(vals: List[float]) -> float:
    if not vals:
        return 0.0
    return float(sum(vals) / max(1, len(vals)))


def _delta(old_sig: Dict[str, Any], new_sig: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "direction_probability": float(_to_float(new_sig.get("direction_probability")) - _to_float(old_sig.get("direction_probability"))),
        "spike_probability": float(_to_float(new_sig.get("spike_probability")) - _to_float(old_sig.get("spike_probability"))),
        "target_gain_pct": float(_to_float(new_sig.get("target_gain_pct")) - _to_float(old_sig.get("target_gain_pct"))),
        "stoploss_pct": float(_to_float(new_sig.get("stoploss_pct")) - _to_float(old_sig.get("stoploss_pct"))),
        "rr_ratio": float(_to_float(new_sig.get("rr_ratio")) - _to_float(old_sig.get("rr_ratio"))),
        "confidence_pct": float(_to_float(new_sig.get("confidence_pct")) - _to_float(old_sig.get("confidence_pct"))),
        "runtime_v21_score_threshold": float(
            _to_float(new_sig.get("runtime_v21_score_threshold")) - _to_float(old_sig.get("runtime_v21_score_threshold"))
        ),
        "trade_allowed_flip_new_minus_old": int(bool(new_sig.get("is_trade_allowed", False))) - int(
            bool(old_sig.get("is_trade_allowed", False))
        ),
        "target_gain_model_raw_pct": float(
            _to_float(new_sig.get("target_gain_model_raw_pct")) - _to_float(old_sig.get("target_gain_model_raw_pct"))
        ),
        "stoploss_model_raw_pct": float(
            _to_float(new_sig.get("stoploss_model_raw_pct")) - _to_float(old_sig.get("stoploss_model_raw_pct"))
        ),
    }


def _to_md(report: Dict[str, Any]) -> str:
    s = report.get("summary") or {}
    p = report.get("target_policy_summary") or {}
    lines: List[str] = []
    lines.append("# Shadow Live Once Signal Trace Compare")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Runtime config: `{report.get('runtime_v21_config')}`")
    lines.append(f"- Runtime forced enabled: `{report.get('runtime_v21_forced_enabled')}`")
    lines.append(f"- Symbols: `{','.join(report.get('symbols') or [])}`")
    lines.append(f"- Old manifest: `{report.get('old_manifest')}`")
    lines.append(f"- New manifest: `{report.get('new_manifest')}`")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- pairs: `{s.get('pairs', 0)}`")
    lines.append(f"- old trade_allowed count: `{s.get('old_trade_allowed_count', 0)}`")
    lines.append(f"- new trade_allowed count: `{s.get('new_trade_allowed_count', 0)}`")
    lines.append(f"- avg delta target_gain_pct: `{_to_float((s.get('avg_delta') or {}).get('target_gain_pct')):.6f}`")
    lines.append(f"- avg delta stoploss_pct: `{_to_float((s.get('avg_delta') or {}).get('stoploss_pct')):.6f}`")
    lines.append("")
    lines.append("## Target Policy")
    lines.append(f"- old policy-enabled pairs: `{p.get('old_policy_enabled_pairs', 0)}`")
    lines.append(f"- new policy-enabled pairs: `{p.get('new_policy_enabled_pairs', 0)}`")
    lines.append(
        f"- old avg(model_raw->applied target): `{_to_float(p.get('old_avg_target_model_raw_pct')):.4f}% -> {_to_float(p.get('old_avg_target_applied_pct')):.4f}%`"
    )
    lines.append(
        f"- new avg(model_raw->applied target): `{_to_float(p.get('new_avg_target_model_raw_pct')):.4f}% -> {_to_float(p.get('new_avg_target_applied_pct')):.4f}%`"
    )
    lines.append(
        f"- new avg(model_raw->applied stop): `{_to_float(p.get('new_avg_stop_model_raw_abs_pct')):.4f}% -> {_to_float(p.get('new_avg_stop_applied_abs_pct')):.4f}%`"
    )
    return "\n".join(lines)


def _by_side(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        side = str(r.get("option_type", "")).upper()
        if side in {"CE", "PE"}:
            out[side] = r
    return out


def _collect_policy_stats(sig: Dict[str, Any]) -> Tuple[bool, float, float, float, float]:
    enabled = bool(sig.get("shadow_target_policy_enabled", False))
    target_raw = _to_float(sig.get("target_gain_model_raw_pct"))
    target_applied = _to_float(sig.get("target_gain_pct"))
    stop_raw_abs = abs(_to_float(sig.get("stoploss_model_raw_pct")))
    stop_applied_abs = abs(_to_float(sig.get("stoploss_pct")))
    return enabled, target_raw, target_applied, stop_raw_abs, stop_applied_abs


def main() -> int:
    p = argparse.ArgumentParser(description="Compare old/new shadow challenger signal trace in one shot.")
    p.add_argument("--symbols", type=str, default="NIFTY,BANKNIFTY")
    p.add_argument("--old-manifest", type=str, default=str(DEFAULT_OLD))
    p.add_argument("--new-manifest", type=str, default=str(DEFAULT_NEW))
    p.add_argument("--runtime-config", type=str, default=str(DEFAULT_RUNTIME))
    p.add_argument("--runtime-v21", action="store_true", default=True)
    args = p.parse_args()

    symbols = shadow._normalize_symbols(args.symbols)
    old_manifest = Path(args.old_manifest).resolve()
    new_manifest = Path(args.new_manifest).resolve()
    runtime_cfg_path = Path(args.runtime_config).resolve()

    if not old_manifest.exists():
        raise FileNotFoundError(f"old manifest missing: {old_manifest}")
    if not new_manifest.exists():
        raise FileNotFoundError(f"new manifest missing: {new_manifest}")

    baseline_engine = shadow._load_engine(manifest_path=None)
    old_engine = shadow._load_engine(manifest_path=old_manifest)
    new_engine = shadow._load_engine(manifest_path=new_manifest)
    runtime_cfg = shadow._load_runtime_v21_config(path=runtime_cfg_path, force_enabled=bool(args.runtime_v21))

    rows: List[Dict[str, Any]] = []
    deltas: Dict[str, List[float]] = {
        "direction_probability": [],
        "spike_probability": [],
        "target_gain_pct": [],
        "stoploss_pct": [],
        "rr_ratio": [],
        "confidence_pct": [],
    }
    old_allowed = 0
    new_allowed = 0

    old_policy_enabled = 0
    new_policy_enabled = 0
    old_target_raw: List[float] = []
    old_target_applied: List[float] = []
    new_target_raw: List[float] = []
    new_target_applied: List[float] = []
    new_stop_raw: List[float] = []
    new_stop_applied: List[float] = []

    for sym in symbols:
        old_snap = shadow._snapshot_pair(
            baseline_engine=baseline_engine,
            challenger_engine=old_engine,
            symbol=sym,
            runtime_v21_cfg=runtime_cfg,
            runtime_v21_state={},
        )
        new_snap = shadow._snapshot_pair(
            baseline_engine=baseline_engine,
            challenger_engine=new_engine,
            symbol=sym,
            runtime_v21_cfg=runtime_cfg,
            runtime_v21_state={},
        )
        old_map = _by_side(old_snap)
        new_map = _by_side(new_snap)
        for side in ("CE", "PE"):
            o = old_map.get(side)
            n = new_map.get(side)
            if not o or not n:
                continue
            baseline = o.get("baseline") if isinstance(o.get("baseline"), dict) else {}
            old_sig = o.get("challenger") if isinstance(o.get("challenger"), dict) else {}
            new_sig = n.get("challenger") if isinstance(n.get("challenger"), dict) else {}
            d = _delta(old_sig=old_sig, new_sig=new_sig)
            rows.append(
                {
                    "symbol": sym,
                    "option_type": side,
                    "baseline": baseline,
                    "old_challenger": old_sig,
                    "new_challenger": new_sig,
                    "delta_new_minus_old": d,
                }
            )
            for k in list(deltas.keys()):
                deltas[k].append(_to_float(d.get(k)))
            old_allowed += int(bool(old_sig.get("is_trade_allowed", False)))
            new_allowed += int(bool(new_sig.get("is_trade_allowed", False)))

            o_en, o_tr, o_ta, _o_sr, _o_sa = _collect_policy_stats(old_sig)
            n_en, n_tr, n_ta, n_sr, n_sa = _collect_policy_stats(new_sig)
            old_policy_enabled += int(o_en)
            new_policy_enabled += int(n_en)
            old_target_raw.append(o_tr)
            old_target_applied.append(o_ta)
            new_target_raw.append(n_tr)
            new_target_applied.append(n_ta)
            new_stop_raw.append(n_sr)
            new_stop_applied.append(n_sa)

    summary = {
        "pairs": int(len(rows)),
        "new_trade_allowed_count": int(new_allowed),
        "old_trade_allowed_count": int(old_allowed),
        "avg_delta": {k: _avg(v) for k, v in deltas.items()},
    }
    policy_summary = {
        "old_policy_enabled_pairs": int(old_policy_enabled),
        "new_policy_enabled_pairs": int(new_policy_enabled),
        "old_avg_target_model_raw_pct": _avg(old_target_raw),
        "old_avg_target_applied_pct": _avg(old_target_applied),
        "new_avg_target_model_raw_pct": _avg(new_target_raw),
        "new_avg_target_applied_pct": _avg(new_target_applied),
        "new_avg_stop_model_raw_abs_pct": _avg(new_stop_raw),
        "new_avg_stop_applied_abs_pct": _avg(new_stop_applied),
    }

    report = {
        "generated_at": _now_iso(),
        "mode": "shadow_live_once_signal_trace_compare",
        "runtime_v21_config": str(runtime_cfg_path),
        "runtime_v21_forced_enabled": bool(args.runtime_v21),
        "symbols": symbols,
        "old_manifest": str(old_manifest),
        "new_manifest": str(new_manifest),
        "summary": summary,
        "target_policy_summary": policy_summary,
        "rows": rows,
    }

    ts = _now_ts()
    LOGS.mkdir(parents=True, exist_ok=True)
    out_json = LOGS / f"shadow_live_once_signal_trace_compare_{ts}.json"
    out_md = LOGS / f"shadow_live_once_signal_trace_compare_{ts}.md"
    latest_json = LOGS / "shadow_live_once_signal_trace_compare_latest.json"
    latest_md = LOGS / "shadow_live_once_signal_trace_compare_latest.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_to_md(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(_to_md(report), encoding="utf-8")
    print(f"[ok] wrote {out_json}")
    print(f"[ok] wrote {out_md}")
    print(f"[ok] wrote {latest_json}")
    print(f"[ok] wrote {latest_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
