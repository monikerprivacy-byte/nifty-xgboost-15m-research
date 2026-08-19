#!/usr/bin/env python3
"""
Deep research for strict shadow lock:
- 15m model confidence gate (direction/spike/gain/rr)
- 15m pattern context
- 1m micro timing context
- EOD trend context

Outputs:
- logs/sandbox_shadow_triplex_bigsignal_lock_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_shadow_triplex_bigsignal_lock_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_shadow_triplex_bigsignal_lock_research_latest.json
- logs/sandbox_shadow_triplex_bigsignal_lock_research_latest.md
"""

from __future__ import annotations

import itertools
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("LOGURU_LEVEL", "ERROR")

import duckdb
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

import sandbox_mission_loss_ttm_deep_decode as mission
import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
MANIFEST_PATH = ROOT / "models" / "ultra_hybrid_shadow" / "ultra_hybrid_manifest_shadow.json"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"

SEGMENTS = ("INTRADAY_INDEX_15M", "INTRADAY_STOCKS_15M")
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 6) -> Any:
    try:
        if v is None:
            return None
        fv = float(v)
        if not np.isfinite(fv):
            return None
        return round(fv, d)
    except Exception:
        return v


def _safe_sign(s: pd.Series) -> pd.Series:
    return np.sign(pd.to_numeric(s, errors="coerce").fillna(0.0))


def _segment_of_symbol(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.upper()
    return np.where(x.isin(INDEX_SYMBOLS), "index", "stocks")


def _quant(s: pd.Series, q: float, default: float) -> float:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if x.empty:
        return float(default)
    return float(x.quantile(q))


def _resolve_path(raw: Any) -> Path:
    p = Path(str(raw or "").strip())
    if p.is_absolute():
        return p
    return (ROOT / p).resolve()


def _load_manifest() -> Dict[str, Any]:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f) or {}


def _load_feature_cols(path_like: Any, fallback: List[str]) -> List[str]:
    p = _resolve_path(path_like)
    if p.exists():
        try:
            cols = [str(c) for c in list(joblib.load(p) or []) if str(c).strip()]
            if cols:
                return cols
        except Exception:
            pass
    return list(fallback)


def _prepare_segment_df(seg_key: str, holdout_days: int) -> Dict[str, Any]:
    ds = tuner._segment_dataset(seg_key, holdout_days=max(1, int(holdout_days)))
    df = ds["test_df"].to_pandas()
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    if "_session_date" in df.columns:
        df["session_date"] = pd.to_datetime(df["_session_date"], errors="coerce").dt.date
    else:
        df["session_date"] = pd.to_datetime(df["ts"], errors="coerce").dt.date
    df["segment_key"] = str(seg_key)
    df["segment"] = np.where(df["symbol"].astype(str).str.upper().isin(INDEX_SYMBOLS), "index", "stocks")
    return {
        "segment_key": seg_key,
        "rows": int(len(df)),
        "symbols": sorted({str(x).upper() for x in df["symbol"].dropna().astype(str).tolist()}),
        "dates": sorted({d for d in df["session_date"].dropna().tolist()}),
        "df": df,
        "old_feature_cols": list(ds.get("old_feature_cols") or []),
        "holdout_dates": [str(x) for x in list(ds.get("holdout_dates") or [])],
    }


def _ensure_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = 0.0
    return out


def _predict_segment(
    df: pd.DataFrame,
    seg_cfg: Dict[str, Any],
    fallback_feature_cols: List[str],
) -> pd.DataFrame:
    heads = dict(seg_cfg.get("heads") or {})
    head_fc = dict(seg_cfg.get("head_feature_columns") or {})
    shared_fc = _load_feature_cols(seg_cfg.get("feature_columns"), fallback_feature_cols)

    dir_cols = _load_feature_cols(head_fc.get("direction"), shared_fc)
    spk_cols = _load_feature_cols(head_fc.get("spike"), shared_fc)
    gain_cols = _load_feature_cols(head_fc.get("gain"), shared_fc)
    stop_cols = _load_feature_cols(head_fc.get("stop"), shared_fc)

    work = _ensure_cols(df, list(dict.fromkeys(dir_cols + spk_cols + gain_cols + stop_cols)))

    m_dir = xgb.XGBClassifier()
    m_spk = xgb.XGBClassifier()
    m_gain = xgb.XGBRegressor()
    m_stop = xgb.XGBRegressor()
    m_dir.load_model(str(_resolve_path(heads.get("direction"))))
    m_spk.load_model(str(_resolve_path(heads.get("spike"))))
    m_gain.load_model(str(_resolve_path(heads.get("gain"))))
    m_stop.load_model(str(_resolve_path(heads.get("stop"))))

    X_dir = work[dir_cols].to_numpy(dtype=np.float32)
    X_spk = work[spk_cols].to_numpy(dtype=np.float32)
    X_gain = work[gain_cols].to_numpy(dtype=np.float32)
    X_stop = work[stop_cols].to_numpy(dtype=np.float32)

    out = work[
        [
            "symbol",
            "ts",
            "session_date",
            "segment_key",
            "segment",
            "y_direction",
            "y_spike",
            "y_gain",
            "y_stop",
            "ret_fwd_pct",
        ]
    ].copy()
    out["direction_prob"] = m_dir.predict_proba(X_dir)[:, 1].astype(np.float64)
    out["spike_prob"] = m_spk.predict_proba(X_spk)[:, 1].astype(np.float64)
    out["gain_pred"] = m_gain.predict(X_gain).astype(np.float64)
    out["stop_pred"] = m_stop.predict(X_stop).astype(np.float64)
    out["rr_ratio"] = np.abs(out["gain_pred"]) / (np.abs(out["stop_pred"]) + 1e-9)
    return out


def _build_eod_context(symbols: List[str], min_date: Any, max_date: Any) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    eod = mission._load_eod(con)
    con.close()
    if eod.empty:
        return pd.DataFrame(columns=["symbol", "session_date", "eod_trend_score", "eod_dir"])
    eod = eod[eod["symbol"].isin(symbols)].copy()
    eod = mission._add_eod_features(eod)
    x = eod.sort_values(["symbol", "date"]).reset_index(drop=True)
    d_ret = _safe_sign(x["ret_pct"])
    d_flow = _safe_sign(x["flow_imbalance"])
    d_oi = _safe_sign(x["oi_imbalance"])
    vol_hot = (pd.to_numeric(x["vol_jump_5"], errors="coerce").fillna(0.0) >= 1.0).astype(float)
    rv_hot = (pd.to_numeric(x["rv_ratio"], errors="coerce").fillna(0.0) >= 1.0).astype(float)
    x["trend_score"] = 0.35 * d_ret + 0.25 * d_flow + 0.20 * d_oi + 0.10 * vol_hot + 0.10 * rv_hot
    x["apply_date"] = x.groupby("symbol", group_keys=False)["date"].shift(-1)
    out = x.dropna(subset=["apply_date"])[["symbol", "apply_date", "trend_score"]].copy()
    out["session_date"] = pd.to_datetime(out["apply_date"], errors="coerce").dt.date
    out = out.drop(columns=["apply_date"])
    out = out[(out["session_date"] >= min_date) & (out["session_date"] <= max_date)].copy()
    out["eod_trend_score"] = pd.to_numeric(out["trend_score"], errors="coerce").fillna(0.0)
    out["eod_dir"] = np.sign(out["eod_trend_score"])
    return out[["symbol", "session_date", "eod_trend_score", "eod_dir"]]


def _build_15m_pattern(symbols: List[str], min_date: Any, max_date: Any) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = mission._load_intraday(con, mission.FIFTEEN_M_PATTERN, 15)
    con.close()
    if df.empty:
        return pd.DataFrame(columns=["symbol", "session_date", "bar15_ts", "pattern_score", "pattern_dir"])
    df = df[df["symbol"].isin(symbols)].copy()
    df = df[(df["date"] >= min_date) & (df["date"] <= max_date)].copy()
    df = mission._add_intraday_features(df)
    if df.empty:
        return pd.DataFrame(columns=["symbol", "session_date", "bar15_ts", "pattern_score", "pattern_dir"])

    flow_abs = np.abs(pd.to_numeric(df["flow_imbalance"], errors="coerce").fillna(0.0))
    q_oi80 = _quant(df["oi_jump_5"], 0.80, 1.0)
    q_oi90 = _quant(df["oi_jump_5"], 0.90, 1.0)
    q_v70 = _quant(df["vol_jump_5"], 0.70, 1.0)
    q_r70 = _quant(df["rv_ratio"], 0.70, 1.0)
    q_f70 = _quant(flow_abs, 0.70, 0.0)

    score = (
        (pd.to_numeric(df["oi_jump_5"], errors="coerce").fillna(0.0) >= q_oi80).astype(int)
        + (pd.to_numeric(df["oi_jump_5"], errors="coerce").fillna(0.0) >= q_oi90).astype(int)
        + (flow_abs >= q_f70).astype(int)
        + (pd.to_numeric(df["vol_jump_5"], errors="coerce").fillna(0.0) >= q_v70).astype(int)
        + (pd.to_numeric(df["rv_ratio"], errors="coerce").fillna(0.0) >= q_r70).astype(int)
    )
    seg = _segment_of_symbol(df["symbol"])
    mte = df["mte_bucket"].astype(str)
    score = score + (((seg == "index") & (mte == "mte_1_3h")).astype(int))
    score = score + (((seg == "stocks") & (mte == "mte_16_30d")).astype(int))

    pdir = _safe_sign(df["flow_imbalance"])
    rdir = _safe_sign(df["ret_pct"])
    pattern_dir = np.where(pdir != 0, pdir, rdir)
    pattern_dir_s = pd.Series(pattern_dir, index=df.index, dtype="float64")

    out = pd.DataFrame(
        {
            "symbol": df["symbol"].astype(str),
            "session_date": pd.to_datetime(df["date"]).dt.date,
            "bar15_ts": pd.to_datetime(df["bar_ts"]),
            "pattern_score": pd.to_numeric(score, errors="coerce").fillna(0).astype(int),
            "pattern_dir": pd.to_numeric(pattern_dir_s, errors="coerce").fillna(0.0).astype(float),
        }
    )
    return out


def _build_1m_micro(symbols: List[str], min_date: Any, max_date: Any) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    one = mission._load_intraday(con, mission.ONE_M_PATTERN, 1)
    con.close()
    if one.empty:
        return pd.DataFrame(columns=["symbol", "session_date", "bar_ts", "micro_score", "micro_dir"])
    one = one[one["symbol"].isin(symbols)].copy()
    one = one[(one["date"] >= min_date) & (one["date"] <= max_date)].copy()
    one = mission._add_intraday_features(one)
    if one.empty:
        return pd.DataFrame(columns=["symbol", "session_date", "bar_ts", "micro_score", "micro_dir"])

    flow_abs = np.abs(pd.to_numeric(one["flow_imbalance"], errors="coerce").fillna(0.0))
    q_v60 = _quant(one["vol_jump_5"], 0.60, 1.0)
    q_oi70 = _quant(one["oi_jump_5"], 0.70, 1.0)
    q_f60 = _quant(flow_abs, 0.60, 0.0)
    q_r60 = _quant(one["rv_ratio"], 0.60, 1.0)
    q_flip40 = _quant(one["flip_rate_10"], 0.40, 1.0)

    score = (
        (pd.to_numeric(one["vol_jump_5"], errors="coerce").fillna(0.0) >= q_v60).astype(int)
        + (pd.to_numeric(one["oi_jump_5"], errors="coerce").fillna(0.0) >= q_oi70).astype(int)
        + (flow_abs >= q_f60).astype(int)
        + (pd.to_numeric(one["rv_ratio"], errors="coerce").fillna(0.0) >= q_r60).astype(int)
        + (pd.to_numeric(one["flip_rate_10"], errors="coerce").fillna(1.0) <= q_flip40).astype(int)
    )
    pdir = _safe_sign(one["flow_imbalance"])
    rdir = _safe_sign(one["ret_pct"])
    mdir = np.where(pdir != 0, pdir, rdir)
    mdir_s = pd.Series(mdir, index=one.index, dtype="float64")

    out = pd.DataFrame(
        {
            "symbol": one["symbol"].astype(str),
            "session_date": pd.to_datetime(one["date"]).dt.date,
            "bar_ts": pd.to_datetime(one["bar_ts"]),
            "micro_score": pd.to_numeric(score, errors="coerce").fillna(0).astype(int),
            "micro_dir": pd.to_numeric(mdir_s, errors="coerce").fillna(0.0).astype(float),
        }
    )
    return out.sort_values(["symbol", "session_date", "bar_ts"]).reset_index(drop=True)


def _attach_context(
    pred_df: pd.DataFrame,
    patt15: pd.DataFrame,
    micro1: pd.DataFrame,
    eod_ctx: pd.DataFrame,
) -> pd.DataFrame:
    x = pred_df.copy()
    x["ts"] = pd.to_datetime(x["ts"])
    x["bar15_ts"] = x["ts"].dt.floor("15min")
    x = x.merge(
        patt15,
        on=["symbol", "session_date", "bar15_ts"],
        how="left",
    )
    left = x.sort_values(["symbol", "session_date", "ts"]).reset_index(drop=True)
    right = micro1.sort_values(["symbol", "session_date", "bar_ts"]).reset_index(drop=True)
    joined_parts: List[pd.DataFrame] = []
    for (sym, sdate), g in left.groupby(["symbol", "session_date"], sort=False):
        g0 = g.sort_values("ts").copy()
        r = right[(right["symbol"] == sym) & (right["session_date"] == sdate)].copy()
        if r.empty:
            g0["bar_ts"] = pd.NaT
            g0["micro_score"] = np.nan
            g0["micro_dir"] = np.nan
            joined_parts.append(g0)
            continue
        r = r[["bar_ts", "micro_score", "micro_dir"]].sort_values("bar_ts").copy()
        mg = pd.merge_asof(
            g0,
            r,
            left_on="ts",
            right_on="bar_ts",
            direction="backward",
            tolerance=pd.Timedelta(minutes=20),
        )
        joined_parts.append(mg)
    x = pd.concat(joined_parts, axis=0, ignore_index=True) if joined_parts else left
    x = x.merge(eod_ctx, on=["symbol", "session_date"], how="left")
    for c, d in (
        ("pattern_score", 0),
        ("pattern_dir", 0.0),
        ("micro_score", 0),
        ("micro_dir", 0.0),
        ("eod_trend_score", 0.0),
        ("eod_dir", 0.0),
    ):
        x[c] = pd.to_numeric(x[c], errors="coerce").fillna(d)
    return x


def _metrics(mask: pd.Series, df: pd.DataFrame) -> Dict[str, Any]:
    m = mask.fillna(False)
    sub = df.loc[m].copy()
    rows = int(len(df))
    allowed = int(len(sub))
    if allowed <= 0:
        return {
            "rows": rows,
            "allowed": 0,
            "signal_rate": 0.0,
            "correct": 0,
            "wrong": 0,
            "sl_proxy": 0,
            "correct_rate": 0.0,
            "sl_rate": 0.0,
            "net_edge": 0.0,
            "avg_ret": 0.0,
        }
    y = pd.to_numeric(sub["y_direction"], errors="coerce").fillna(0.0)
    correct = int((y > 0.5).sum())
    wrong = int(max(0, allowed - correct))
    ret = pd.to_numeric(sub["ret_fwd_pct"], errors="coerce").fillna(0.0) * 100.0
    correct_rate = float(correct / allowed)
    sl_rate = float(wrong / allowed)
    return {
        "rows": rows,
        "allowed": allowed,
        "signal_rate": float(allowed / max(1, rows)),
        "correct": correct,
        "wrong": wrong,
        "sl_proxy": wrong,
        "correct_rate": correct_rate,
        "sl_rate": sl_rate,
        "net_edge": float(correct_rate - sl_rate),
        "avg_ret": float(ret.mean()),
    }


def _objective(overall: Dict[str, Any]) -> float:
    allowed = int(overall.get("allowed", 0) or 0)
    if allowed <= 0:
        return 0.0
    net = float(overall.get("net_edge", 0.0) or 0.0)
    hit = float(overall.get("correct_rate", 0.0) or 0.0)
    return float(max(0.0, net) * max(0.0, hit) * math.log1p(max(1, allowed)))


def _eval_gate(df: pd.DataFrame, p: Dict[str, Any], triplex: bool) -> Dict[str, Any]:
    mask = (
        (df["direction_prob"] >= float(p["dir_conf"]))
        & (df["spike_prob"] >= float(p["spk_conf"]))
        & (df["gain_pred"] >= float(p["gain_min"]))
        & (df["rr_ratio"] >= float(p["rr_min"]))
    )
    if triplex:
        mask = mask & (df["pattern_score"] >= int(p["pattern_thr"]))
        mask = mask & (df["micro_score"] >= int(p["micro_thr"]))
        mask = mask & (np.abs(df["eod_trend_score"]) >= float(p["eod_deadband"]))
        if bool(p.get("align_pattern", False)):
            mask = mask & (df["pattern_dir"] >= 0.0)
        if bool(p.get("align_micro", False)):
            mask = mask & (df["micro_dir"] >= 0.0)
        mask = mask & (df["eod_dir"] >= 0.0)

    overall = _metrics(mask, df)
    by_segment = {}
    for seg in SEGMENTS:
        sub = df[df["segment_key"] == seg]
        by_segment[seg] = _metrics(mask.loc[sub.index], sub)
    return {
        "params": dict(p),
        "overall": overall,
        "by_segment": by_segment,
        "objective": _objective(overall),
    }


def _baseline_current_profile(df: pd.DataFrame, manifest: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for seg in SEGMENTS:
        cfg = ((manifest.get("segments") or {}).get(seg) or {}).get("segment_thresholds", {}) or {}
        d_thr = float(cfg.get("direction", 0.5) or 0.5)
        s_thr = float(cfg.get("spike", 0.5) or 0.5)
        sub = df[df["segment_key"] == seg].copy()
        mask = (sub["direction_prob"] >= d_thr) & (sub["spike_prob"] >= s_thr)
        out[seg] = _metrics(mask, sub)
    return out


def _pick_best(cands: List[Dict[str, Any]], min_allowed: int) -> Dict[str, Any]:
    valid = [c for c in cands if int((c.get("overall") or {}).get("allowed", 0)) >= int(min_allowed)]
    if not valid:
        valid = list(cands)
    valid.sort(
        key=lambda c: (
            float((c.get("objective") or 0.0)),
            float((c.get("overall") or {}).get("correct_rate", 0.0)),
            -float((c.get("overall") or {}).get("sl_rate", 1.0)),
            float((c.get("overall") or {}).get("allowed", 0)),
        ),
        reverse=True,
    )
    return valid[0] if valid else {}


def _pick_low_sl(cands: List[Dict[str, Any]], min_allowed: int) -> Dict[str, Any]:
    valid = [c for c in cands if int((c.get("overall") or {}).get("allowed", 0)) >= int(min_allowed)]
    if not valid:
        valid = list(cands)
    valid.sort(
        key=lambda c: (
            -float((c.get("overall") or {}).get("sl_rate", 1.0)),
            float((c.get("overall") or {}).get("correct_rate", 0.0)),
            float((c.get("objective") or 0.0)),
        ),
        reverse=True,
    )
    return valid[0] if valid else {}


def _pick_best_both_segments(
    cands: List[Dict[str, Any]],
    min_allowed_total: int,
    min_allowed_per_segment: int,
) -> Dict[str, Any]:
    valid: List[Dict[str, Any]] = []
    for c in cands:
        ov = c.get("overall") or {}
        if int(ov.get("allowed", 0) or 0) < int(min_allowed_total):
            continue
        by = c.get("by_segment") or {}
        ok = True
        for seg in SEGMENTS:
            m = (by.get(seg) or {})
            if int(m.get("allowed", 0) or 0) < int(min_allowed_per_segment):
                ok = False
                break
        if ok:
            valid.append(c)
    if not valid:
        return {}
    valid.sort(
        key=lambda c: (
            float((c.get("objective") or 0.0)),
            float((c.get("overall") or {}).get("correct_rate", 0.0)),
            -float((c.get("overall") or {}).get("sl_rate", 1.0)),
            float((c.get("overall") or {}).get("allowed", 0)),
        ),
        reverse=True,
    )
    return valid[0]


def _to_md(report: Dict[str, Any]) -> str:
    b = report.get("best_triplex_balanced", {})
    bb = report.get("best_triplex_both_segments", {})
    u = report.get("best_triplex_ultra_low_sl", {})
    nb = report.get("best_no_triplex_balanced", {})
    lines: List[str] = []
    lines.append("# Shadow Triplex Big-Signal Lock Research (30D)")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Candidates no-triplex: `{report.get('candidate_count_no_triplex')}`")
    lines.append(f"- Candidates triplex: `{report.get('candidate_count_triplex')}`")
    lines.append("")
    lines.append("## Baseline Current Profile")
    for seg, m in (report.get("baseline_current_profile") or {}).items():
        lines.append(
            f"- `{seg}`: allowed `{m.get('allowed')}`, sahi `{m.get('correct')}`, sl `{m.get('sl_proxy')}`, sahi_rate `{_round(m.get('correct_rate'),4)}`, sl_rate `{_round(m.get('sl_rate'),4)}`"
        )
    lines.append("")
    lines.append("## Best No-Triplex (15m model-only)")
    lines.append(f"- params: `{(nb.get('params') or {})}`")
    no = nb.get("overall") or {}
    lines.append(
        f"- allowed `{no.get('allowed')}` | sahi `{no.get('correct')}` | sl `{no.get('sl_proxy')}` | sahi_rate `{_round(no.get('correct_rate'),4)}` | sl_rate `{_round(no.get('sl_rate'),4)}` | edge `{_round(no.get('net_edge'),4)}`"
    )
    lines.append("")
    lines.append("## Best Triplex Balanced (1m+15m+EOD)")
    lines.append(f"- params: `{(b.get('params') or {})}`")
    bo = b.get("overall") or {}
    lines.append(
        f"- allowed `{bo.get('allowed')}` | sahi `{bo.get('correct')}` | sl `{bo.get('sl_proxy')}` | sahi_rate `{_round(bo.get('correct_rate'),4)}` | sl_rate `{_round(bo.get('sl_rate'),4)}` | edge `{_round(bo.get('net_edge'),4)}`"
    )
    lines.append("")
    lines.append("## Best Triplex With Both Segments Active")
    if bb:
        lines.append(f"- params: `{(bb.get('params') or {})}`")
        bbo = bb.get("overall") or {}
        lines.append(
            f"- allowed `{bbo.get('allowed')}` | sahi `{bbo.get('correct')}` | sl `{bbo.get('sl_proxy')}` | sahi_rate `{_round(bbo.get('correct_rate'),4)}` | sl_rate `{_round(bbo.get('sl_rate'),4)}` | edge `{_round(bbo.get('net_edge'),4)}`"
        )
    else:
        lines.append("- No triplex candidate found with both segments active under current grid.")
    lines.append("")
    lines.append("## Best Triplex Ultra-Low-SL")
    lines.append(f"- params: `{(u.get('params') or {})}`")
    uo = u.get("overall") or {}
    lines.append(
        f"- allowed `{uo.get('allowed')}` | sahi `{uo.get('correct')}` | sl `{uo.get('sl_proxy')}` | sahi_rate `{_round(uo.get('correct_rate'),4)}` | sl_rate `{_round(uo.get('sl_rate'),4)}` | edge `{_round(uo.get('net_edge'),4)}`"
    )
    lines.append("")
    lines.append("## Verdict")
    for v in report.get("verdict", []):
        lines.append(f"- {v}")
    return "\n".join(lines)


def main() -> int:
    manifest = _load_manifest()
    seg_cfgs = dict(manifest.get("segments") or {})

    seg_data: Dict[str, Dict[str, Any]] = {}
    all_frames: List[pd.DataFrame] = []
    for seg in SEGMENTS:
        pack = _prepare_segment_df(seg, holdout_days=30)
        pred = _predict_segment(
            pack["df"],
            seg_cfg=seg_cfgs.get(seg) or {},
            fallback_feature_cols=pack["old_feature_cols"],
        )
        seg_data[seg] = {
            "rows": pack["rows"],
            "symbols": pack["symbols"],
            "dates": pack["dates"],
            "holdout_dates": pack["holdout_dates"],
        }
        all_frames.append(pred)

    full = pd.concat(all_frames, axis=0, ignore_index=True)
    symbols = sorted({str(x).upper() for x in full["symbol"].astype(str).tolist()})
    min_date = min(full["session_date"].dropna().tolist())
    max_date = max(full["session_date"].dropna().tolist())

    patt15 = _build_15m_pattern(symbols, min_date, max_date)
    micro1 = _build_1m_micro(symbols, min_date, max_date)
    eod_ctx = _build_eod_context(symbols, min_date, max_date)
    full = _attach_context(full, patt15=patt15, micro1=micro1, eod_ctx=eod_ctx)

    baseline = _baseline_current_profile(full, manifest)

    dir_vals = [0.60, 0.65, 0.70]
    spk_vals = [0.60, 0.65, 0.70]
    gain_vals = [2.5, 3.0, 3.5]
    rr_vals = [1.1, 1.2, 1.3]

    no_triplex_rows: List[Dict[str, Any]] = []
    for d, s, g, rr in itertools.product(dir_vals, spk_vals, gain_vals, rr_vals):
        p = {"dir_conf": d, "spk_conf": s, "gain_min": g, "rr_min": rr}
        no_triplex_rows.append(_eval_gate(full, p, triplex=False))

    pattern_vals = [1, 2, 3]
    micro_vals = [1, 2, 3]
    eod_vals = [0.10, 0.20, 0.30]
    align_vals = [False, True]

    triplex_rows: List[Dict[str, Any]] = []
    for d, s, g, rr, p_thr, m_thr, e_dead, a_p, a_m in itertools.product(
        dir_vals,
        spk_vals,
        gain_vals,
        rr_vals,
        pattern_vals,
        micro_vals,
        eod_vals,
        align_vals,
        align_vals,
    ):
        p = {
            "dir_conf": d,
            "spk_conf": s,
            "gain_min": g,
            "rr_min": rr,
            "pattern_thr": p_thr,
            "micro_thr": m_thr,
            "eod_deadband": e_dead,
            "align_pattern": bool(a_p),
            "align_micro": bool(a_m),
        }
        triplex_rows.append(_eval_gate(full, p, triplex=True))

    no_triplex_rows.sort(key=lambda r: float(r.get("objective", 0.0)), reverse=True)
    triplex_rows.sort(key=lambda r: float(r.get("objective", 0.0)), reverse=True)

    best_no_triplex = _pick_best(no_triplex_rows, min_allowed=30)
    best_triplex_balanced = _pick_best(triplex_rows, min_allowed=20)
    best_triplex_low_sl = _pick_low_sl(triplex_rows, min_allowed=15)
    best_triplex_both = _pick_best_both_segments(
        triplex_rows,
        min_allowed_total=20,
        min_allowed_per_segment=3,
    )

    verdict: List[str] = []
    n0 = best_no_triplex.get("overall") or {}
    n1 = best_triplex_balanced.get("overall") or {}
    if float(n1.get("correct_rate", 0.0)) > float(n0.get("correct_rate", 0.0)):
        verdict.append("Triplex improves sahi-rate vs no-triplex best.")
    else:
        verdict.append("Triplex does not improve sahi-rate vs no-triplex best.")
    if float(n1.get("sl_rate", 1.0)) < float(n0.get("sl_rate", 1.0)):
        verdict.append("Triplex reduces SL-rate vs no-triplex best.")
    else:
        verdict.append("Triplex does not reduce SL-rate vs no-triplex best.")
    verdict.append("Use triplex gate only in shadow and keep production unchanged.")

    report = {
        "generated_at": _now_iso(),
        "mode": "shadow_triplex_bigsignal_lock_research",
        "holdout_days": 30,
        "coverage": {
            "rows_total": int(len(full)),
            "symbols": int(full["symbol"].nunique()),
            "date_min": str(min_date),
            "date_max": str(max_date),
            "segment_rows": {k: int(v["rows"]) for k, v in seg_data.items()},
            "segment_symbols": {k: list(v["symbols"]) for k, v in seg_data.items()},
            "pattern_rows": int(len(patt15)),
            "micro_rows": int(len(micro1)),
            "eod_ctx_rows": int(len(eod_ctx)),
        },
        "baseline_current_profile": baseline,
        "candidate_count_no_triplex": int(len(no_triplex_rows)),
        "candidate_count_triplex": int(len(triplex_rows)),
        "best_no_triplex_balanced": best_no_triplex,
        "best_triplex_balanced": best_triplex_balanced,
        "best_triplex_both_segments": best_triplex_both,
        "best_triplex_ultra_low_sl": best_triplex_low_sl,
        "top10_no_triplex": no_triplex_rows[:10],
        "top10_triplex": triplex_rows[:10],
        "verdict": verdict,
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = _now_ts()
    out_json = LOG_DIR / f"sandbox_shadow_triplex_bigsignal_lock_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_shadow_triplex_bigsignal_lock_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_shadow_triplex_bigsignal_lock_research_latest.json"
    latest_md = LOG_DIR / "sandbox_shadow_triplex_bigsignal_lock_research_latest.md"

    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    out_md.write_text(_to_md(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    latest_md.write_text(_to_md(report), encoding="utf-8")

    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
