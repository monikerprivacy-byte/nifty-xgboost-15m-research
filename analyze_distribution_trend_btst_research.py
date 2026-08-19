#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd

from sandbox_mission_loss_ttm_deep_decode import (
    DB_PATH,
    FIFTEEN_M_PATTERN,
    _add_eod_features,
    _add_intraday_features,
    _load_eod,
    _load_intraday,
)


ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts" / "research"
INDEX_SYMBOLS = ("NIFTY", "BANKNIFTY", "SENSEX")


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        if np.isnan(v) or np.isinf(v):
            return None
        return round(float(v), d)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return _round(obj, 6)


def _safe_sign(v: pd.Series) -> pd.Series:
    return np.sign(pd.to_numeric(v, errors="coerce").fillna(0.0))


def _clip_series(v: pd.Series, lo: float = -1.0, hi: float = 1.0) -> pd.Series:
    return pd.to_numeric(v, errors="coerce").fillna(0.0).clip(lo, hi)


def _late_session_features(intraday15: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (symbol, date), g0 in intraday15.groupby(["symbol", "date"], sort=True):
        g = g0.sort_values("bar_ts").copy()
        if g.empty:
            continue
        late = g[g["bar_ts"].dt.time >= datetime.strptime("13:30", "%H:%M").time()].copy()
        if late.empty:
            late = g.tail(min(len(g), 4)).copy()
        if late.empty:
            continue
        late["ret_sign"] = np.sign(pd.to_numeric(late["ret_pct"], errors="coerce").fillna(0.0))
        late_dir = np.sign(pd.to_numeric(late["close"].iloc[-1], errors="coerce") - pd.to_numeric(late["open"].iloc[0], errors="coerce"))
        if late_dir == 0:
            late_dir = np.sign(pd.to_numeric(late["ret_pct"], errors="coerce").fillna(0.0).sum())
        if late_dir == 0:
            late_dir = np.sign(pd.to_numeric(g["ret_pct"], errors="coerce").fillna(0.0).sum())
        match = (late["ret_sign"] == late_dir).astype(float)
        rows.append(
            {
                "symbol": str(symbol).upper(),
                "date": pd.to_datetime(date).date(),
                "bars_15m": int(len(g)),
                "late_bars_15m": int(len(late)),
                "late_flow_imbalance": float(
                    (late["ce_vol"].fillna(0.0).sum() - late["pe_vol"].fillna(0.0).sum())
                    / (late["ce_vol"].fillna(0.0).sum() + late["pe_vol"].fillna(0.0).sum() + 1.0)
                ),
                "late_oi_imbalance": float(
                    (late["ce_oi"].fillna(0.0).sum() - late["pe_oi"].fillna(0.0).sum())
                    / (late["ce_oi"].fillna(0.0).sum() + late["pe_oi"].fillna(0.0).sum() + 1.0)
                ),
                "late_return_pct": float((float(late["close"].iloc[-1]) / (float(late["open"].iloc[0]) + 1e-9) - 1.0) * 100.0),
                "late_flip_rate": float(pd.to_numeric(late["flip"], errors="coerce").fillna(0.0).mean()),
                "late_trend_consistency": float(match.mean()) if len(match) else 0.0,
                "late_dir": float(late_dir),
                "last_15m_underlying": float(late["close"].iloc[-1]),
            }
        )
    return pd.DataFrame(rows)


def _next_open_proxy(intraday15: pd.DataFrame) -> pd.DataFrame:
    firsts = (
        intraday15.sort_values(["symbol", "date", "bar_ts"])
        .groupby(["symbol", "date"], as_index=False)
        .first()[["symbol", "date", "open", "close", "bar_ts"]]
        .rename(columns={"open": "day_first_open_15m", "close": "day_first_close_15m", "bar_ts": "day_first_bar_ts"})
    )
    return firsts


def _prepare_dataset() -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    eod = _add_eod_features(_load_eod(con))
    intraday15 = _add_intraday_features(_load_intraday(con, FIFTEEN_M_PATTERN, 15))
    con.close()

    eod = eod[eod["symbol"].isin(INDEX_SYMBOLS)].copy()
    intraday15 = intraday15[intraday15["symbol"].isin(INDEX_SYMBOLS)].copy()

    late = _late_session_features(intraday15)
    nxt = _next_open_proxy(intraday15)

    base = eod.merge(late, on=["symbol", "date"], how="left")
    base = base.merge(nxt, on=["symbol", "date"], how="left")
    base = base.sort_values(["symbol", "date"]).reset_index(drop=True)

    grp = base.groupby("symbol", group_keys=False)
    base["next_close"] = grp["close"].shift(-1)
    base["next_ret_1d_pct"] = ((base["next_close"] / (base["close"] + 1e-9)) - 1.0) * 100.0
    base["next_open_proxy_15m"] = grp["day_first_open_15m"].shift(-1)
    base["next_open_proxy_ret_pct"] = ((base["next_open_proxy_15m"] / (base["close"] + 1e-9)) - 1.0) * 100.0

    oi_change_proxy = grp["total_oi"].diff()
    ce_oi_delta = grp["ce_oi"].diff()
    pe_oi_delta = grp["pe_oi"].diff()
    base["oi_change_proxy"] = oi_change_proxy
    base["oi_change_imbalance"] = (ce_oi_delta - pe_oi_delta) / (ce_oi_delta.abs() + pe_oi_delta.abs() + 1.0)

    vol_hot = _clip_series((pd.to_numeric(base["vol_jump_5"], errors="coerce") - 1.0) / 0.5)
    rv_hot = _clip_series((pd.to_numeric(base["rv_ratio"], errors="coerce") - 1.0) / 0.5)
    late_consistency = _clip_series((pd.to_numeric(base["late_trend_consistency"], errors="coerce") - 0.5) * 2.0)
    late_flip_penalty = _clip_series(1.0 - pd.to_numeric(base["late_flip_rate"], errors="coerce").fillna(1.0) * 2.0)
    late_ret_sign = _safe_sign(base["late_return_pct"])
    day_ret_sign = _safe_sign(base["ret_pct"])
    flow = _clip_series(base["flow_imbalance"])
    late_flow = _clip_series(base["late_flow_imbalance"])
    oi_imb = _clip_series(base["oi_imbalance"])
    oi_change_imb = _clip_series(base["oi_change_imbalance"])

    base["distribution_score"] = _clip_series(
        0.35 * flow + 0.25 * oi_change_imb + 0.20 * oi_imb + 0.20 * late_flow
    )
    base["trend_score"] = _clip_series(
        0.30 * day_ret_sign
        + 0.25 * late_ret_sign
        + 0.20 * late_consistency
        + 0.15 * late_flip_penalty
        + 0.10 * vol_hot
    )
    base["btst_score"] = _clip_series(
        0.55 * base["trend_score"] + 0.45 * base["distribution_score"] + 0.05 * rv_hot
    )
    base["next_dir_close"] = _safe_sign(base["next_ret_1d_pct"])
    base["next_dir_open_proxy"] = _safe_sign(base["next_open_proxy_ret_pct"])
    return base


def _threshold_metrics(df: pd.DataFrame, score_col: str, label_col: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    valid = df[pd.to_numeric(df[label_col], errors="coerce").fillna(0.0) != 0].copy()
    valid = valid[pd.to_numeric(valid[score_col], errors="coerce").notna()].copy()
    thresholds = (0.10, 0.20, 0.30, 0.40, 0.50)
    for thr in thresholds:
        sub = valid[pd.to_numeric(valid[score_col], errors="coerce").abs() >= thr].copy()
        if sub.empty:
            out[f"{thr:.2f}"] = {"samples": 0, "hit_rate": None}
            continue
        pred = np.sign(pd.to_numeric(sub[score_col], errors="coerce").fillna(0.0))
        actual = np.sign(pd.to_numeric(sub[label_col], errors="coerce").fillna(0.0))
        hit = float((pred == actual).mean()) if len(sub) else 0.0
        pos = sub[pred > 0]
        neg = sub[pred < 0]
        out[f"{thr:.2f}"] = {
            "samples": int(len(sub)),
            "hit_rate": float(hit),
            "long_samples": int(len(pos)),
            "long_hit_rate": float((pd.to_numeric(pos[label_col], errors="coerce").fillna(0.0) > 0).mean()) if len(pos) else None,
            "short_samples": int(len(neg)),
            "short_hit_rate": float((pd.to_numeric(neg[label_col], errors="coerce").fillna(0.0) < 0).mean()) if len(neg) else None,
        }
    return out


def _bucket_probability_table(df: pd.DataFrame, score_col: str, label_col: str) -> List[Dict[str, Any]]:
    valid = df[pd.to_numeric(df[label_col], errors="coerce").fillna(0.0) != 0].copy()
    valid = valid[pd.to_numeric(valid[score_col], errors="coerce").notna()].copy()
    bins: List[Tuple[float, float]] = [(0.0, 0.15), (0.15, 0.30), (0.30, 0.45), (0.45, 1.01)]
    rows: List[Dict[str, Any]] = []
    for side_name, side_sign in (("LONG", 1.0), ("SHORT", -1.0)):
        side_df = valid[np.sign(pd.to_numeric(valid[score_col], errors="coerce").fillna(0.0)) == side_sign].copy()
        for lo, hi in bins:
            bucket = side_df[
                (pd.to_numeric(side_df[score_col], errors="coerce").abs() >= lo)
                & (pd.to_numeric(side_df[score_col], errors="coerce").abs() < hi)
            ].copy()
            if bucket.empty:
                rows.append(
                    {
                        "side": side_name,
                        "abs_bucket": f"{lo:.2f}-{hi:.2f}",
                        "samples": 0,
                        "probability": None,
                        "median_next_ret_pct": None,
                    }
                )
                continue
            if side_sign > 0:
                prob = float((pd.to_numeric(bucket[label_col], errors="coerce").fillna(0.0) > 0).mean())
            else:
                prob = float((pd.to_numeric(bucket[label_col], errors="coerce").fillna(0.0) < 0).mean())
            med = float(pd.to_numeric(bucket[label_col], errors="coerce").median())
            rows.append(
                {
                    "side": side_name,
                    "abs_bucket": f"{lo:.2f}-{hi:.2f}",
                    "samples": int(len(bucket)),
                    "probability": prob,
                    "median_next_ret_pct": med,
                }
            )
    return rows


def _per_symbol_summary(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for symbol, sub in df.groupby("symbol", sort=True):
        rec: Dict[str, Any] = {
            "days": int(len(sub)),
            "next_close_days": int(pd.to_numeric(sub["next_ret_1d_pct"], errors="coerce").notna().sum()),
            "next_open_proxy_days": int(pd.to_numeric(sub["next_open_proxy_ret_pct"], errors="coerce").notna().sum()),
            "late_15m_days": int(pd.to_numeric(sub["late_return_pct"], errors="coerce").notna().sum()),
        }
        for score_col in ("distribution_score", "trend_score", "btst_score"):
            valid = sub[
                pd.to_numeric(sub["next_ret_1d_pct"], errors="coerce").fillna(0.0) != 0
            ].copy()
            pred = np.sign(pd.to_numeric(valid[score_col], errors="coerce").fillna(0.0))
            actual = np.sign(pd.to_numeric(valid["next_ret_1d_pct"], errors="coerce").fillna(0.0))
            rec[f"{score_col}_close_hit"] = float((pred == actual).mean()) if len(valid) else None
        out[str(symbol)] = rec
    return out


def _feasibility_verdict(df: pd.DataFrame) -> Dict[str, Any]:
    close_btst = _threshold_metrics(df, "btst_score", "next_ret_1d_pct")
    open_btst = _threshold_metrics(df, "btst_score", "next_open_proxy_ret_pct")
    strong_close = close_btst.get("0.30", {}) if isinstance(close_btst, dict) else {}
    strong_open = open_btst.get("0.30", {}) if isinstance(open_btst, dict) else {}

    distribution_proxy_warning = (
        "current daily distribution_score is directional-flow proxy only; "
        "it does not separate true buyer vs seller inventory because historical options_data is EOD aggregate, not trade-side classified"
    )
    verdict = {
        "distribution_score_buildable": True,
        "distribution_score_scope": "buildable_as_proxy_not_true_buyer_distribution",
        "trend_score_buildable": True,
        "btst_probability_buildable": True,
        "best_initial_scope": ["NIFTY", "BANKNIFTY"],
        "avoid_initial_scope": ["SENSEX"],
        "distribution_warning": distribution_proxy_warning,
        "btst_close_thr_0p30_samples": strong_close.get("samples"),
        "btst_close_thr_0p30_hit_rate": strong_close.get("hit_rate"),
        "btst_open_thr_0p30_samples": strong_open.get("samples"),
        "btst_open_thr_0p30_hit_rate": strong_open.get("hit_rate"),
    }
    return verdict


def run() -> Dict[str, Any]:
    df = _prepare_dataset()
    pooled = df[df["symbol"].isin(("NIFTY", "BANKNIFTY"))].copy()
    result = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(DB_PATH),
        "coverage": {
            "symbols": sorted(df["symbol"].dropna().astype(str).unique().tolist()),
            "rows_total": int(len(df)),
            "rows_index_focus": int(len(pooled)),
            "date_min": str(df["date"].min()) if not df.empty else None,
            "date_max": str(df["date"].max()) if not df.empty else None,
            "late_15m_nonnull": int(pd.to_numeric(df["late_return_pct"], errors="coerce").notna().sum()),
            "next_close_nonnull": int(pd.to_numeric(df["next_ret_1d_pct"], errors="coerce").notna().sum()),
            "next_open_proxy_nonnull": int(pd.to_numeric(df["next_open_proxy_ret_pct"], errors="coerce").notna().sum()),
        },
        "pooled_index_thresholds_close": {
            "distribution_score": _threshold_metrics(pooled, "distribution_score", "next_ret_1d_pct"),
            "trend_score": _threshold_metrics(pooled, "trend_score", "next_ret_1d_pct"),
            "btst_score": _threshold_metrics(pooled, "btst_score", "next_ret_1d_pct"),
        },
        "pooled_index_thresholds_open_proxy": {
            "distribution_score": _threshold_metrics(pooled, "distribution_score", "next_open_proxy_ret_pct"),
            "trend_score": _threshold_metrics(pooled, "trend_score", "next_open_proxy_ret_pct"),
            "btst_score": _threshold_metrics(pooled, "btst_score", "next_open_proxy_ret_pct"),
        },
        "pooled_index_btst_probability_table_close": _bucket_probability_table(pooled, "btst_score", "next_ret_1d_pct"),
        "pooled_index_btst_probability_table_open_proxy": _bucket_probability_table(pooled, "btst_score", "next_open_proxy_ret_pct"),
        "per_symbol_summary": _per_symbol_summary(df),
        "feasibility_verdict": _feasibility_verdict(pooled),
    }
    return result


def main() -> None:
    result = run()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = ARTIFACT_DIR / f"distribution_trend_btst_research_{stamp}.json"
    latest_path = ARTIFACT_DIR / "distribution_trend_btst_research_latest.json"
    out_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
    print(json.dumps(_jsonify(result), indent=2))


if __name__ == "__main__":
    main()
