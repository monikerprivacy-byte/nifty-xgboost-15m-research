#!/usr/bin/env python3
"""
Big-move focused comparison for INTRADAY_STOCKS_15M over recent holdout days.

Outputs:
- logs/sandbox_intraday_stocks_15m_bigmove_compare_YYYYMMDD_HHMMSS.json
- logs/sandbox_intraday_stocks_15m_bigmove_compare_YYYYMMDD_HHMMSS.md
- logs/sandbox_intraday_stocks_15m_bigmove_compare_latest.json
- logs/sandbox_intraday_stocks_15m_bigmove_compare_latest.md
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import polars as pl
from sklearn.metrics import balanced_accuracy_score, mean_squared_error

import sandbox_ultra_hybrid_signal_capture_tuner as tuner
from sandbox_intraday_stocks_15m_old_vs_new_compare import _load_segment_pack
from tune_intraday_stocks_15m_research_all import _augment_research_features


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
BASE_SEG_DIR = ROOT / "models" / "ultra_hybrid" / "intraday_stocks_15m"
SHADOW_SEG_DIR = ROOT / "models" / "ultra_hybrid_shadow" / "intraday_stocks_15m_signal_capture"


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if np.isnan(fv):
        return None
    return round(fv, d)


def _safe_bal_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    if len(np.unique(y_true)) < 2:
        return float(np.mean(y_pred == y_true))
    return float(balanced_accuracy_score(y_true, y_pred))


def _safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _pred_pack(df: pl.DataFrame, pack: Dict[str, Any]) -> Dict[str, np.ndarray]:
    cols = [str(c) for c in list(pack["feature_columns"]) if str(c).strip()]
    d = tuner.ensure_feature_cols(df, cols)
    x = d.select(cols).to_numpy().astype(np.float32)
    dir_thr = float((pack.get("thresholds") or {}).get("direction", 0.5))
    spk_thr = float((pack.get("thresholds") or {}).get("spike", 0.5))
    dir_p = pack["models"]["direction"].predict_proba(x)[:, 1]
    spk_p = pack["models"]["spike"].predict_proba(x)[:, 1]
    dir_pred = (dir_p >= dir_thr).astype(np.int32)
    spk_pred = (spk_p >= spk_thr).astype(np.int32)
    gain_pred = pack["models"]["gain"].predict(x).astype(np.float32)
    stop_pred = pack["models"]["stop"].predict(x).astype(np.float32)
    return {
        "dir_pred": dir_pred,
        "spk_pred": spk_pred,
        "gain_pred": gain_pred,
        "stop_pred": stop_pred,
    }


def _metrics(
    y_dir: np.ndarray,
    y_spk: np.ndarray,
    y_gain: np.ndarray,
    y_stop: np.ndarray,
    ret_fwd_pct: np.ndarray,
    pred: Dict[str, np.ndarray],
    mask_big: np.ndarray,
) -> Dict[str, Any]:
    dir_pred = pred["dir_pred"]
    spk_pred = pred["spk_pred"]
    gain_pred = pred["gain_pred"]
    stop_pred = pred["stop_pred"]
    class_score = float(tuner._class_score(y_dir, dir_pred, y_spk, spk_pred))
    big_n = int(np.sum(mask_big))
    if big_n > 0:
        y_big_dir = (ret_fwd_pct[mask_big] > 0.0).astype(np.int32)
        big_cap = float(np.mean(spk_pred[mask_big] == 1))
        big_dir_hit = float(np.mean(dir_pred[mask_big] == y_big_dir))
        big_signal_rate = float(np.mean(((dir_pred == 1) & (spk_pred == 1))[mask_big]))
        gain_rmse_big = _safe_rmse(y_gain[mask_big], gain_pred[mask_big])
        stop_rmse_big = _safe_rmse(y_stop[mask_big], stop_pred[mask_big])
    else:
        big_cap = 0.0
        big_dir_hit = 0.0
        big_signal_rate = 0.0
        gain_rmse_big = 0.0
        stop_rmse_big = 0.0
    return {
        "rows": int(len(y_dir)),
        "big_rows": big_n,
        "class_score": float(class_score),
        "direction_balanced_accuracy": _safe_bal_acc(y_dir, dir_pred),
        "spike_balanced_accuracy": _safe_bal_acc(y_spk, spk_pred),
        "big_move_capture_spike_recall": float(big_cap),
        "big_move_direction_hit_rate": float(big_dir_hit),
        "big_move_signal_rate": float(big_signal_rate),
        "big_move_gain_rmse": float(gain_rmse_big),
        "big_move_stop_rmse": float(stop_rmse_big),
        "big_move_combined_rmse": float(gain_rmse_big + stop_rmse_big),
    }


def _delta(new_m: Dict[str, Any], old_m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "class_score": _round(float(new_m["class_score"]) - float(old_m["class_score"])),
        "direction_balanced_accuracy": _round(
            float(new_m["direction_balanced_accuracy"]) - float(old_m["direction_balanced_accuracy"])
        ),
        "spike_balanced_accuracy": _round(float(new_m["spike_balanced_accuracy"]) - float(old_m["spike_balanced_accuracy"])),
        "big_move_capture_spike_recall": _round(
            float(new_m["big_move_capture_spike_recall"]) - float(old_m["big_move_capture_spike_recall"])
        ),
        "big_move_direction_hit_rate": _round(
            float(new_m["big_move_direction_hit_rate"]) - float(old_m["big_move_direction_hit_rate"])
        ),
        "big_move_signal_rate": _round(float(new_m["big_move_signal_rate"]) - float(old_m["big_move_signal_rate"])),
        "big_move_combined_rmse_improvement_pct": _round(
            tuner._rmse_improve_pct(float(new_m["big_move_combined_rmse"]), float(old_m["big_move_combined_rmse"]))
        ),
    }


def _compact(m: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _round(v) for k, v in m.items()}


def _build_dataset_with_fallback(requested_holdout_days: int) -> Dict[str, Any]:
    req = max(1, int(requested_holdout_days))
    try:
        ds = tuner._segment_dataset("INTRADAY_STOCKS_15M", holdout_days=req)
        ds["_requested_holdout_days"] = int(req)
        ds["_effective_holdout_days"] = int(req)
        ds["_fallback_applied"] = False
        ds["_fallback_reason"] = None
        return ds
    except RuntimeError as e:
        msg = str(e)
        m = re.search(r"found=(\d+)", msg)
        if not m:
            raise
        found = int(m.group(1))
        eff = max(1, found - 2)
        if eff >= req:
            raise
        ds = tuner._segment_dataset("INTRADAY_STOCKS_15M", holdout_days=eff)
        ds["_requested_holdout_days"] = int(req)
        ds["_effective_holdout_days"] = int(eff)
        ds["_fallback_applied"] = True
        ds["_fallback_reason"] = f"insufficient_unique_dates_found={found}"
        return ds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-days", type=int, default=53)
    ap.add_argument("--bigmove-quantile", type=float, default=0.90)
    ap.add_argument("--max-symbol-rows", type=int, default=0, help="Optional cap for symbol rows in report (0=all).")
    args = ap.parse_args()

    holdout_days = max(1, int(args.holdout_days))
    q = float(args.bigmove_quantile)
    q = min(0.99, max(0.50, q))

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()

    ds = _build_dataset_with_fallback(holdout_days)
    test_df_raw = ds["test_df"]
    test_df = _augment_research_features(test_df_raw)

    base_thr = dict(ds["baseline_thresholds"])
    base_pack = _load_segment_pack(BASE_SEG_DIR, fallback_thresholds=base_thr)
    shadow_pack = _load_segment_pack(SHADOW_SEG_DIR, fallback_thresholds=base_thr)

    if test_df.is_empty():
        raise RuntimeError("Empty test split")

    y_dir = test_df["y_direction"].to_numpy().astype(np.int32)
    y_spk = test_df["y_spike"].to_numpy().astype(np.int32)
    y_gain = test_df["y_gain"].to_numpy().astype(np.float32)
    y_stop = test_df["y_stop"].to_numpy().astype(np.float32)
    ret_fwd = test_df["ret_fwd_pct"].to_numpy().astype(np.float32)
    ret_abs = np.abs(ret_fwd)
    big_thr = float(np.quantile(ret_abs, q)) if len(ret_abs) else 0.0
    mask_big = ret_abs >= big_thr

    base_pred = _pred_pack(test_df, base_pack)
    shadow_pred = _pred_pack(test_df, shadow_pack)
    base_m = _metrics(y_dir, y_spk, y_gain, y_stop, ret_fwd, base_pred, mask_big)
    shadow_m = _metrics(y_dir, y_spk, y_gain, y_stop, ret_fwd, shadow_pred, mask_big)

    symbol_rows: List[Dict[str, Any]] = []
    if "symbol" in test_df.columns:
        syms = [str(s) for s in sorted(set(test_df["symbol"].to_list()))]
        sym_col = np.array([str(x) for x in test_df["symbol"].to_list()], dtype=object)
        day_col = np.array([str(x) for x in test_df["_session_date"].to_list()], dtype=object)
        for sym in syms:
            m_sym = sym_col == sym
            if int(np.sum(m_sym)) <= 0:
                continue
            m_big = m_sym & mask_big
            big_rows = int(np.sum(m_big))
            if big_rows <= 0:
                continue
            days = sorted(set(day_col[m_big].tolist()))
            b = _metrics(y_dir[m_sym], y_spk[m_sym], y_gain[m_sym], y_stop[m_sym], ret_fwd[m_sym], {
                "dir_pred": base_pred["dir_pred"][m_sym],
                "spk_pred": base_pred["spk_pred"][m_sym],
                "gain_pred": base_pred["gain_pred"][m_sym],
                "stop_pred": base_pred["stop_pred"][m_sym],
            }, mask_big[m_sym])
            s = _metrics(y_dir[m_sym], y_spk[m_sym], y_gain[m_sym], y_stop[m_sym], ret_fwd[m_sym], {
                "dir_pred": shadow_pred["dir_pred"][m_sym],
                "spk_pred": shadow_pred["spk_pred"][m_sym],
                "gain_pred": shadow_pred["gain_pred"][m_sym],
                "stop_pred": shadow_pred["stop_pred"][m_sym],
            }, mask_big[m_sym])
            symbol_rows.append(
                {
                    "symbol": sym,
                    "rows": int(np.sum(m_sym)),
                    "big_rows": big_rows,
                    "big_days_count": int(len(days)),
                    "big_days_first": days[0] if days else None,
                    "big_days_last": days[-1] if days else None,
                    "base": _compact(b),
                    "shadow": _compact(s),
                    "delta_shadow_minus_base": _delta(s, b),
                }
            )

    symbol_rows = sorted(symbol_rows, key=lambda r: (int(r["big_rows"]), str(r["symbol"])), reverse=True)
    cap = int(args.max_symbol_rows)
    if cap > 0:
        symbol_rows = symbol_rows[:cap]

    report: Dict[str, Any] = {
        "generated_at": _now_iso(),
        "segment": "INTRADAY_STOCKS_15M",
        "holdout_days_requested": int(ds.get("_requested_holdout_days", holdout_days)),
        "holdout_days_effective": int(ds.get("_effective_holdout_days", holdout_days)),
        "holdout_fallback_applied": bool(ds.get("_fallback_applied", False)),
        "holdout_fallback_reason": ds.get("_fallback_reason"),
        "holdout_dates": list(ds.get("holdout_dates") or []),
        "rows": int(len(test_df)),
        "symbols_count_in_test": int(len(set(test_df["symbol"].to_list()))) if "symbol" in test_df.columns else 0,
        "big_move_quantile": float(q),
        "big_move_threshold_abs_ret_pct": _round(big_thr, 6),
        "big_rows": int(np.sum(mask_big)),
        "big_rows_pct": _round(float(np.mean(mask_big)) * 100.0, 4),
        "base": _compact(base_m),
        "shadow": _compact(shadow_m),
        "delta_shadow_minus_base": _delta(shadow_m, base_m),
        "symbol_bigmove_breakdown": symbol_rows,
    }

    out_json = LOGS_DIR / f"sandbox_intraday_stocks_15m_bigmove_compare_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_intraday_stocks_15m_bigmove_compare_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_intraday_stocks_15m_bigmove_compare_latest.json"
    latest_md = LOGS_DIR / "sandbox_intraday_stocks_15m_bigmove_compare_latest.md"

    payload = json.dumps(report, indent=2)
    out_json.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

    md: List[str] = []
    md.append("# INTRADAY_STOCKS_15M Big-Move Compare")
    md.append("")
    md.append(f"- Generated: {report['generated_at']}")
    md.append(f"- Holdout days requested: {report['holdout_days_requested']}")
    md.append(f"- Holdout days effective: {report['holdout_days_effective']}")
    md.append(f"- Fallback applied: {report['holdout_fallback_applied']}")
    md.append(f"- Holdout dates: {', '.join(report['holdout_dates'])}")
    md.append(f"- Rows: {report['rows']}")
    md.append(f"- Big move quantile: {report['big_move_quantile']}")
    md.append(f"- Big move threshold abs ret (%): {report['big_move_threshold_abs_ret_pct']}")
    md.append(f"- Big rows: {report['big_rows']} ({report['big_rows_pct']}%)")
    md.append("")
    md.append("## Global Delta (Shadow - Base)")
    d = report["delta_shadow_minus_base"]
    md.append(f"- class_score: {d['class_score']}")
    md.append(f"- direction_balanced_accuracy: {d['direction_balanced_accuracy']}")
    md.append(f"- spike_balanced_accuracy: {d['spike_balanced_accuracy']}")
    md.append(f"- big_move_capture_spike_recall: {d['big_move_capture_spike_recall']}")
    md.append(f"- big_move_direction_hit_rate: {d['big_move_direction_hit_rate']}")
    md.append(f"- big_move_signal_rate: {d['big_move_signal_rate']}")
    md.append(f"- big_move_combined_rmse_improvement_pct: {d['big_move_combined_rmse_improvement_pct']}%")
    md.append("")
    md.append("## Symbol Breakdown (Big-Move Days)")
    md.append("")
    md.append("| Symbol | Big Rows | Big Days | Delta Capture | Delta Dir-Hit | Delta Signal | Delta RMSE% |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in symbol_rows:
        dd = r["delta_shadow_minus_base"]
        md.append(
            "| {s} | {br} | {bd} | {cap:+.4f} | {hit:+.4f} | {sig:+.4f} | {rm:+.2f}% |".format(
                s=r["symbol"],
                br=int(r["big_rows"]),
                bd=int(r["big_days_count"]),
                cap=float(dd.get("big_move_capture_spike_recall") or 0.0),
                hit=float(dd.get("big_move_direction_hit_rate") or 0.0),
                sig=float(dd.get("big_move_signal_rate") or 0.0),
                rm=float(dd.get("big_move_combined_rmse_improvement_pct") or 0.0),
            )
        )

    text = "\n".join(md)
    out_md.write_text(text, encoding="utf-8")
    latest_md.write_text(text, encoding="utf-8")
    print(str(out_json))


if __name__ == "__main__":
    main()
