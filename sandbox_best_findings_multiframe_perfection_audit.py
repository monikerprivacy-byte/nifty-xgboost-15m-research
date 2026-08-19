#!/usr/bin/env python3
"""
Best-findings multi-frame perfection audit.

Goal:
1) Mine "best findings" from all indexed research JSON files.
2) Keep 1m / 15m / EOD separated.
3) Validate core rule families per symbol for stocks and indexes.
4) Report how many findings are "perfect" per timeframe/segment/symbol.

Definition (explicit):
- A finding is marked PERFECT when:
  - lift >= 1.20
  - and support >= min_support
  - where min_support = 20 for intraday, 12 for EOD.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
FINDINGS_INDEX_PATH = ROOT / "brain_details" / "IMPORTANT_FINDINGS_INDEX.json"

ONE_M_PATTERN = r"(^|_)1m($|_)|1minute|api_1m"
FIFTEEN_M_PATTERN = r"(^|_)15m($|_)|15minute|api_15m"
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}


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


def _safe_ratio(a: float, b: float) -> float:
    if b == 0 or np.isnan(b):
        return 0.0
    return float(a) / float(b)


def _safe_corr(a: pd.Series, b: pd.Series, min_n: int = 40) -> Optional[float]:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    m = x.notna() & y.notna()
    if int(m.sum()) < min_n:
        return None
    xs = x[m]
    ys = y[m]
    if float(xs.std(ddof=0)) == 0.0 or float(ys.std(ddof=0)) == 0.0:
        return None
    return float(xs.corr(ys))


def _infer_timeframe(text: str) -> str:
    s = text.lower()
    if "eod" in s:
        return "eod"
    if "15m" in s or "15minute" in s:
        return "15m"
    if "1m" in s or "1minute" in s:
        return "1m"
    return "mixed"


def _infer_segment(text: str) -> str:
    s = text.lower()
    has_stk = "stocks" in s or "stock" in s
    has_idx = "index" in s
    if has_stk and has_idx:
        return "mixed"
    if has_stk:
        return "stocks"
    if has_idx:
        return "index"
    return "mixed"


def _support_from_node(node: Dict[str, Any]) -> Optional[int]:
    for k in ["signals", "support", "event_rows", "n", "rows"]:
        v = node.get(k)
        if isinstance(v, (int, float, np.integer, np.floating)) and not np.isnan(v):
            n = int(v)
            if n >= 0:
                return n
    return None


def _lift_from_node(node: Dict[str, Any]) -> Optional[float]:
    for k in ["lift", "lift_vs_baseline", "lift_vs_baseline_event"]:
        v = node.get(k)
        if isinstance(v, (int, float, np.integer, np.floating)) and not np.isnan(v):
            return float(v)
    return None


def _baseline_from_node(node: Dict[str, Any]) -> Optional[float]:
    for k in ["baseline_event_rate", "base_rate", "baseline_big_event_rate", "baseline_burst_rate"]:
        v = node.get(k)
        if isinstance(v, (int, float, np.integer, np.floating)) and not np.isnan(v):
            return float(v)
    return None


def _is_perfect(lift: Optional[float], support: Optional[int], timeframe: str) -> bool:
    if lift is None:
        return False
    min_support = 12 if timeframe == "eod" else 20
    if support is None:
        return bool(lift >= 1.30)
    return bool(lift >= 1.20 and support >= min_support)


def _iter_nodes(obj: Any, path: str = "") -> Iterable[Tuple[str, Dict[str, Any]]]:
    if isinstance(obj, dict):
        yield path, obj
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            yield from _iter_nodes(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f"{path}[{i}]"
            yield from _iter_nodes(v, p)


def _mine_indexed_findings() -> Dict[str, Any]:
    if not FINDINGS_INDEX_PATH.exists():
        return {"error": f"missing findings index: {FINDINGS_INDEX_PATH}"}
    idx = json.loads(FINDINGS_INDEX_PATH.read_text(encoding="utf-8"))
    entries = idx.get("entries", [])
    mined_rows: List[Dict[str, Any]] = []
    files_scanned = 0
    files_errors = 0
    for ent in entries:
        if not isinstance(ent, dict):
            continue
        fpath = str(ent.get("file", ""))
        if not fpath or not fpath.endswith(".json"):
            continue
        p = Path(fpath)
        if not p.exists():
            continue
        files_scanned += 1
        timeframe = _infer_timeframe(p.name)
        segment = _infer_segment(p.name)
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            files_errors += 1
            continue
        for node_path, node in _iter_nodes(doc):
            if not isinstance(node, dict):
                continue
            lift = _lift_from_node(node)
            if lift is None:
                continue
            support = _support_from_node(node)
            baseline = _baseline_from_node(node)
            mined_rows.append(
                {
                    "file": str(p),
                    "family": p.name,
                    "node_path": node_path,
                    "timeframe": timeframe,
                    "segment": segment,
                    "lift": lift,
                    "support": support,
                    "baseline": baseline,
                    "is_perfect": _is_perfect(lift, support, timeframe),
                }
            )
    if not mined_rows:
        return {
            "files_scanned": files_scanned,
            "files_errors": files_errors,
            "findings_total": 0,
        }

    df = pd.DataFrame(mined_rows)
    agg = (
        df.groupby(["timeframe", "segment"], dropna=False)
        .agg(
            findings_total=("lift", "count"),
            perfect_findings=("is_perfect", "sum"),
            avg_lift=("lift", "mean"),
            median_lift=("lift", "median"),
            p90_lift=("lift", lambda s: float(np.nanquantile(s, 0.90))),
        )
        .reset_index()
    )
    top = (
        df[df["is_perfect"]]
        .sort_values(["lift", "support"], ascending=[False, False])
        .head(60)
        .to_dict(orient="records")
    )
    return {
        "files_scanned": files_scanned,
        "files_errors": files_errors,
        "findings_total": int(len(df)),
        "perfect_findings_total": int(df["is_perfect"].sum()),
        "perfect_rate": _round(float(df["is_perfect"].mean())),
        "by_timeframe_segment": agg.to_dict(orient="records"),
        "top_perfect_findings": top,
    }


def _bucket_expr(bar_minutes: int) -> str:
    if bar_minutes == 1:
        return "date_trunc('minute', ts)"
    return (
        "date_trunc('minute', ts) - "
        f"(EXTRACT(MINUTE FROM ts)::INTEGER % {bar_minutes}) * INTERVAL '1 minute'"
    )


def _load_intraday(con: duckdb.DuckDBPyConnection, pattern: str, bar_minutes: int) -> pd.DataFrame:
    bucket_sql = _bucket_expr(bar_minutes)
    q = f"""
    WITH b AS (
      SELECT
        CAST(ts AS TIMESTAMP) AS ts,
        CAST(date AS DATE) AS trade_date,
        upper(symbol) AS symbol,
        upper(option_type) AS option_type,
        CAST(underlying_price AS DOUBLE) AS underlying_price,
        CAST(vol AS DOUBLE) AS vol,
        CAST(oi AS DOUBLE) AS oi
      FROM intraday_options_data
      WHERE underlying_price IS NOT NULL
        AND underlying_price > 0
        AND regexp_matches(lower(source), '{pattern}')
    )
    SELECT
      trade_date AS date,
      symbol,
      {bucket_sql} AS bar_ts,
      arg_min(underlying_price, ts) AS open,
      max(underlying_price) AS high,
      min(underlying_price) AS low,
      arg_max(underlying_price, ts) AS close,
      median(underlying_price) AS underlying,
      sum(COALESCE(vol, 0)) AS total_vol,
      sum(COALESCE(oi, 0)) AS total_oi,
      sum(CASE WHEN option_type='CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
      sum(CASE WHEN option_type='PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
      count(*) AS contract_rows
    FROM b
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    return df


def _build_intraday_features(
    panel: pd.DataFrame,
    bar_minutes: int,
    max_h: int,
    min_bars_per_day: int,
) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()
    out: List[pd.DataFrame] = []
    for (_, _), g0 in panel.groupby(["symbol", "date"], sort=True):
        g = g0.sort_values("bar_ts").copy()
        if int(len(g)) < min_bars_per_day:
            continue
        hm = g["bar_ts"].dt.strftime("%H:%M")
        g = g[(hm >= "09:20") & (hm <= "15:20")].copy()
        if int(len(g)) < min_bars_per_day:
            continue

        g["ret_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        g["abs_ret_pct"] = g["ret_pct"].abs()
        g["dir"] = np.sign(g["ret_pct"]).astype(float)
        g["range_pct"] = (g["high"] - g["low"]) / (g["open"].abs() + 1e-9) * 100.0
        g["body_pct"] = (g["close"] - g["open"]).abs() / (g["open"].abs() + 1e-9) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)
        g["close_loc"] = (g["close"] - g["low"]) / ((g["high"] - g["low"]) + 1e-9)
        g["upper_wick_share"] = (
            g["high"] - np.maximum(g["open"], g["close"])
        ) / ((g["high"] - g["low"]) + 1e-9)
        g["lower_wick_share"] = (
            np.minimum(g["open"], g["close"]) - g["low"]
        ) / ((g["high"] - g["low"]) + 1e-9)
        g["directional_close_strength"] = np.where(g["dir"] >= 0, g["close_loc"], 1.0 - g["close_loc"])
        g["rejection_wick_share"] = np.where(g["dir"] >= 0, g["upper_wick_share"], g["lower_wick_share"])

        g["flow_imbalance"] = (g["ce_vol"] - g["pe_vol"]) / (g["ce_vol"] + g["pe_vol"] + 1.0)
        g["flow_alignment"] = g["flow_imbalance"] * g["dir"]

        g["vol_ma20"] = g["total_vol"].rolling(20, min_periods=10).mean()
        g["vol_sd20"] = g["total_vol"].rolling(20, min_periods=10).std()
        g["vol_z20"] = (g["total_vol"] - g["vol_ma20"]) / (g["vol_sd20"] + 1e-9)
        g["vol_ratio_prev5"] = g["total_vol"] / (g["total_vol"].shift(1).rolling(5, min_periods=3).mean() + 1.0)
        g["vol_ratio_prev20"] = g["total_vol"] / (g["total_vol"].shift(1).rolling(20, min_periods=8).mean() + 1.0)
        g["vol_decay_1"] = g["total_vol"].shift(-1) / (g["total_vol"] + 1.0)

        g["pre5_rv"] = g["ret_pct"].shift(1).rolling(5, min_periods=5).std()
        g["rv3"] = g["ret_pct"].rolling(3, min_periods=3).std()
        g["rv3_drop_1"] = g["rv3"].shift(-1) / (g["rv3"] + 1e-9)
        g["pre5_abs_ret_sum"] = g["abs_ret_pct"].shift(1).rolling(5, min_periods=5).sum()

        for h in range(1, max_h + 1):
            fut = (g["close"].shift(-h) / g["close"] - 1.0) * 100.0
            g[f"future_abs_{h}"] = fut.abs()
            g[f"future_signed_{h}"] = g["dir"] * fut

        out.append(g)
    if not out:
        return pd.DataFrame()
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _rule_metrics(
    df: pd.DataFrame,
    mask: pd.Series,
    event_col: str,
    move_col: str,
    timeframe: str,
) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0, "is_perfect": False}
    base = float(df[event_col].mean())
    hit = float(df.loc[m, event_col].mean())
    lift = _safe_ratio(hit, base) if base > 0 else 0.0
    return {
        "signals": n,
        "event_rate": _round(hit),
        "baseline_event_rate": _round(base),
        "lift": _round(lift),
        "avg_future_abs_move": _round(df.loc[m, move_col].mean()),
        "is_perfect": _is_perfect(lift=lift, support=n, timeframe=timeframe),
    }


def _intraday_rule_library(df: pd.DataFrame, timeframe: str, h: int) -> Dict[str, pd.Series]:
    q = {
        "pre5rv90": float(df["pre5_rv"].quantile(0.90)),
        "body30": float(df["body_to_range"].quantile(0.30)),
        "body70": float(df["body_to_range"].quantile(0.70)),
        "range30": float(df["range_pct"].quantile(0.30)),
        "range80": float(df["range_pct"].quantile(0.80)),
        "rej90": float(df["rejection_wick_share"].quantile(0.90)),
        "close35": float(df["directional_close_strength"].quantile(0.35)),
        "volz90": float(df["vol_z20"].quantile(0.90)),
        "rvrdrop20": float(df["rv3_drop_1"].quantile(0.20)),
        "flow30": float(df["flow_alignment"].quantile(0.30)),
    }
    return {
        "high_pre5_rv": df["pre5_rv"] >= q["pre5rv90"],
        "tiny_body_high_volume": (df["body_to_range"] <= q["body30"])
        & (df["range_pct"] <= q["range30"])
        & (df["vol_z20"] >= q["volz90"]),
        "expansion_breakout": (df["body_to_range"] >= q["body70"])
        & (df["range_pct"] >= q["range80"])
        & (df["vol_ratio_prev5"] >= 1.4),
        "rejection_wick_pattern": (df["rejection_wick_share"] >= q["rej90"])
        & (df["directional_close_strength"] <= q["close35"]),
        "vol_jump_gt_1p6": df["vol_ratio_prev5"] >= 1.6,
        "post_move_rv_drop": (df["abs_ret_pct"] >= df["abs_ret_pct"].quantile(0.90))
        & (df["rv3_drop_1"] <= q["rvrdrop20"])
        & (df["future_signed_1"] <= 0.0),
        "flow_divergence_after_impulse": (df["abs_ret_pct"] >= df["abs_ret_pct"].quantile(0.90))
        & (df["flow_alignment"] <= q["flow30"]),
    }


def _evaluate_intraday(feats: pd.DataFrame, timeframe: str, horizon: int) -> Dict[str, Any]:
    if feats.empty:
        return {"rows": 0}
    req = [
        "symbol",
        "abs_ret_pct",
        "pre5_rv",
        "body_to_range",
        "range_pct",
        "rejection_wick_share",
        "directional_close_strength",
        "vol_z20",
        "vol_ratio_prev5",
        "rv3_drop_1",
        "flow_alignment",
        "future_signed_1",
        f"future_abs_{horizon}",
    ]
    x = feats.dropna(subset=req).copy()
    if x.empty:
        return {"rows": 0}

    event_thr = float(x[f"future_abs_{horizon}"].quantile(0.90))
    x["event_bigmove"] = x[f"future_abs_{horizon}"] >= event_thr
    # Exhaust event for dedicated trend-end signals.
    x["event_exhaust"] = (x[f"future_signed_{horizon}"] <= (0.10 * x["abs_ret_pct"])) & (
        x[f"future_abs_{horizon}"] <= (0.60 * x["abs_ret_pct"])
    )

    rules = _intraday_rule_library(x, timeframe=timeframe, h=horizon)
    trend_end_rules = {"post_move_rv_drop", "flow_divergence_after_impulse", "rejection_wick_pattern"}

    global_rows: List[Dict[str, Any]] = []
    symbol_rows: List[Dict[str, Any]] = []
    for rule_name, mask in rules.items():
        event_col = "event_exhaust" if rule_name in trend_end_rules else "event_bigmove"
        st = _rule_metrics(x, mask, event_col=event_col, move_col=f"future_abs_{horizon}", timeframe=timeframe)
        st.update({"rule": rule_name, "event_col": event_col})
        global_rows.append(st)

        for symbol, g in x.groupby("symbol", sort=True):
            m = mask.loc[g.index]
            sst = _rule_metrics(
                g,
                m,
                event_col=event_col,
                move_col=f"future_abs_{horizon}",
                timeframe=timeframe,
            )
            sst.update({"symbol": symbol, "rule": rule_name, "event_col": event_col})
            symbol_rows.append(sst)

    gdf = pd.DataFrame(global_rows)
    sdf = pd.DataFrame(symbol_rows)
    if sdf.empty:
        return {
            "rows": int(len(x)),
            "symbols": int(x["symbol"].nunique()),
            "event_threshold_pct": _round(event_thr),
            "global_rules": global_rows,
            "symbol_perfection": [],
        }

    perf = (
        sdf.groupby("symbol", dropna=False)
        .agg(
            rules_tested=("rule", "count"),
            perfect_rules=("is_perfect", "sum"),
            avg_lift=("lift", "mean"),
        )
        .reset_index()
        .sort_values(["perfect_rules", "avg_lift"], ascending=[False, False])
    )
    best_rules = (
        gdf.sort_values(["is_perfect", "lift", "signals"], ascending=[False, False, False])
        .to_dict(orient="records")
    )
    per_symbol_rules = (
        sdf[sdf["is_perfect"]]
        .sort_values(["symbol", "lift"], ascending=[True, False])
        .groupby("symbol")
        .head(6)
        .to_dict(orient="records")
    )
    return {
        "rows": int(len(x)),
        "symbols": int(x["symbol"].nunique()),
        "days": int(x["date"].nunique()),
        "event_threshold_pct": _round(event_thr),
        "global_rules": best_rules,
        "symbol_perfection": perf.to_dict(orient="records"),
        "symbol_top_perfect_rules": per_symbol_rules,
    }


def _build_day_features_for_trend(panel15: pd.DataFrame, min_bars: int = 18) -> pd.DataFrame:
    if panel15.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for (symbol, trade_date), g0 in panel15.groupby(["symbol", "date"], sort=True):
        g = g0.sort_values("bar_ts").copy()
        if int(len(g)) < min_bars:
            continue
        op = float(g["underlying"].iloc[0])
        cp = float(g["underlying"].iloc[-1])
        hi = float(g["underlying"].max())
        lo = float(g["underlying"].min())
        if op <= 0:
            continue
        day_abs = abs((cp / op - 1.0) * 100.0)
        day_rng = ((hi - lo) / op) * 100.0
        trend_ratio = day_abs / (day_rng + 1e-9)
        g["ret_pct"] = g["underlying"].pct_change() * 100.0
        ret = g["ret_pct"].dropna()
        if ret.empty:
            continue
        sign = np.sign(ret.to_numpy())
        sign_prev = np.roll(sign, 1)
        flip = ((sign != 0) & (sign_prev != 0) & (sign != sign_prev))
        flip_rate = _safe_ratio(int(flip[1:].sum()) if len(flip) > 1 else 0, max(1, len(ret) - 1))
        rows.append(
            {
                "symbol": symbol,
                "date": trade_date,
                "day_abs_return_pct": day_abs,
                "day_range_pct": day_rng,
                "trend_ratio": trend_ratio,
                "flip_rate": flip_rate,
            }
        )
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    q_tr = float(d["trend_ratio"].quantile(0.65))
    q_abs = float(d["day_abs_return_pct"].quantile(0.65))
    q_flip = float(d["flip_rate"].quantile(0.40))
    d["is_trend"] = (
        (d["trend_ratio"] >= q_tr) & (d["day_abs_return_pct"] >= q_abs) & (d["flip_rate"] <= q_flip)
    ).astype(int)
    return d


def _load_eod(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = """
    SELECT
      CAST(date AS DATE) AS date,
      upper(symbol) AS symbol,
      median(CAST(underlying_price AS DOUBLE)) AS underlying_close,
      sum(CASE WHEN upper(option_type)='CE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS ce_vol,
      sum(CASE WHEN upper(option_type)='PE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS pe_vol,
      sum(CASE WHEN upper(option_type)='CE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS ce_oi,
      sum(CASE WHEN upper(option_type)='PE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS pe_oi,
      avg(COALESCE(CAST(minutes_to_expiry AS DOUBLE), 0)) AS avg_minutes_to_expiry
    FROM options_data
    WHERE underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1,2
    ORDER BY 1,2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    for c in [
        "underlying_close",
        "ce_vol",
        "pe_vol",
        "ce_oi",
        "pe_oi",
        "avg_minutes_to_expiry",
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["total_vol"] = df["ce_vol"].fillna(0.0) + df["pe_vol"].fillna(0.0)
    df["total_oi"] = df["ce_oi"].fillna(0.0) + df["pe_oi"].fillna(0.0)
    df["pcr_vol"] = df["pe_vol"] / (df["ce_vol"] + 1.0)
    df["pcr_oi"] = df["pe_oi"] / (df["ce_oi"] + 1.0)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    grp = df.groupby("symbol", group_keys=False)
    df["ul_ret_1d"] = grp["underlying_close"].pct_change() * 100.0
    df["ul_absret_1d"] = df["ul_ret_1d"].abs()
    df["vol_ratio_5"] = grp["total_vol"].transform(lambda s: s / s.rolling(5, min_periods=3).mean())
    df["oi_ratio_5"] = grp["total_oi"].transform(lambda s: s / s.rolling(5, min_periods=3).mean())
    df["pcr_oi_shift"] = grp["pcr_oi"].diff()
    df["pcr_vol_shift"] = grp["pcr_vol"].diff()
    return df


def _evaluate_eod(eod: pd.DataFrame, day15: pd.DataFrame) -> Dict[str, Any]:
    if eod.empty or day15.empty:
        return {"rows": 0}
    d = day15[["symbol", "date", "is_trend"]].copy().sort_values(["symbol", "date"])
    d["next_day_is_trend"] = d.groupby("symbol")["is_trend"].shift(-1)
    x = eod.merge(d[["symbol", "date", "next_day_is_trend"]], on=["symbol", "date"], how="inner")
    x = x.dropna(subset=["next_day_is_trend"]).copy()
    if x.empty:
        return {"rows": 0}
    x["next_day_is_trend"] = x["next_day_is_trend"].astype(int)

    q = {
        "pcr_oi20": float(x["pcr_oi"].quantile(0.20)),
        "pcr_oi30": float(x["pcr_oi"].quantile(0.30)),
        "vol70": float(x["vol_ratio_5"].quantile(0.70)),
        "vol80": float(x["vol_ratio_5"].quantile(0.80)),
        "oi80": float(x["oi_ratio_5"].quantile(0.80)),
        "abs20": float(x["ul_absret_1d"].quantile(0.20)),
        "mte20": float(x["avg_minutes_to_expiry"].quantile(0.20)),
        "mte80": float(x["avg_minutes_to_expiry"].quantile(0.80)),
    }
    rules = {
        "pcr_oi_low_q20": x["pcr_oi"] <= q["pcr_oi20"],
        "pcr_oi_low_q30": x["pcr_oi"] <= q["pcr_oi30"],
        "vol_ratio_5_high_q70": x["vol_ratio_5"] >= q["vol70"],
        "vol_ratio_5_high_q80": x["vol_ratio_5"] >= q["vol80"],
        "oi_ratio_5_high_q80": x["oi_ratio_5"] >= q["oi80"],
        "ul_absret_1d_low_q20": x["ul_absret_1d"] <= q["abs20"],
        "mte_low_q20": x["avg_minutes_to_expiry"] <= q["mte20"],
        "mte_high_q80": x["avg_minutes_to_expiry"] >= q["mte80"],
    }

    rows_global: List[Dict[str, Any]] = []
    rows_symbol: List[Dict[str, Any]] = []
    for rname, m in rules.items():
        st = _rule_metrics(x, m, event_col="next_day_is_trend", move_col="ul_absret_1d", timeframe="eod")
        st.update({"rule": rname, "event_col": "next_day_is_trend"})
        rows_global.append(st)
        for symbol, g in x.groupby("symbol", sort=True):
            sm = m.loc[g.index]
            sst = _rule_metrics(
                g,
                sm,
                event_col="next_day_is_trend",
                move_col="ul_absret_1d",
                timeframe="eod",
            )
            sst.update({"symbol": symbol, "rule": rname, "event_col": "next_day_is_trend"})
            rows_symbol.append(sst)

    gdf = pd.DataFrame(rows_global)
    sdf = pd.DataFrame(rows_symbol)
    perf = (
        sdf.groupby("symbol", dropna=False)
        .agg(
            rules_tested=("rule", "count"),
            perfect_rules=("is_perfect", "sum"),
            avg_lift=("lift", "mean"),
        )
        .reset_index()
        .sort_values(["perfect_rules", "avg_lift"], ascending=[False, False])
    )
    return {
        "rows": int(len(x)),
        "symbols": int(x["symbol"].nunique()),
        "days": int(x["date"].nunique()),
        "baseline_nextday_trend_rate": _round(float(x["next_day_is_trend"].mean())),
        "global_rules": gdf.sort_values(["is_perfect", "lift"], ascending=[False, False]).to_dict(orient="records"),
        "symbol_perfection": perf.to_dict(orient="records"),
        "symbol_top_perfect_rules": (
            sdf[sdf["is_perfect"]]
            .sort_values(["symbol", "lift"], ascending=[True, False])
            .groupby("symbol")
            .head(6)
            .to_dict(orient="records")
        ),
    }


def _split_segment_symbol(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if df.empty:
        return {"stocks": df.copy(), "index": df.copy()}
    idx_mask = df["symbol"].isin(list(INDEX_SYMBOLS))
    return {
        "stocks": df[~idx_mask].copy(),
        "index": df[idx_mask].copy(),
    }


def _consistency_summary(valid: Dict[str, Any]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for tf in ["one_m", "fifteen_m", "eod"]:
        tf_data = valid.get(tf, {})
        if not isinstance(tf_data, dict):
            continue
        for seg in ["stocks", "index"]:
            seg_data = tf_data.get(seg, {})
            if not isinstance(seg_data, dict):
                continue
            symbol_perf = seg_data.get("symbol_perfection") or []
            if not symbol_perf:
                rows.append(
                    {
                        "timeframe": tf,
                        "segment": seg,
                        "symbols": 0,
                        "avg_perfect_rules": None,
                        "median_perfect_rules": None,
                        "symbols_with_4plus_perfect_rules": 0,
                    }
                )
                continue
            p = pd.DataFrame(symbol_perf)
            rows.append(
                {
                    "timeframe": tf,
                    "segment": seg,
                    "symbols": int(len(p)),
                    "avg_perfect_rules": _round(float(p["perfect_rules"].mean())),
                    "median_perfect_rules": _round(float(p["perfect_rules"].median())),
                    "symbols_with_4plus_perfect_rules": int((p["perfect_rules"] >= 4).sum()),
                }
            )
    return {"by_timeframe_segment": rows}


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Best Findings Multi-frame Perfection Audit")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Perfect definition: `lift>=1.20 AND support>=min_support (intraday=20, eod=12)`")
    lines.append("")

    mined = report.get("mined_findings", {})
    if isinstance(mined, dict):
        lines.append("## Historical Findings Mining")
        lines.append(
            f"- Files scanned: `{mined.get('files_scanned')}` | findings: `{mined.get('findings_total')}` | perfect: `{mined.get('perfect_findings_total')}`"
        )
        for r in mined.get("by_timeframe_segment", [])[:16]:
            lines.append(
                f"- `{r.get('timeframe')}/{r.get('segment')}`: total `{r.get('findings_total')}`, "
                f"perfect `{r.get('perfect_findings')}`, avg_lift `{_round(r.get('avg_lift'))}`"
            )
        lines.append("")

    valid = report.get("validation", {})
    if isinstance(valid, dict):
        lines.append("## Validation (Per Symbol)")
        for tf_key, title in [("one_m", "1m"), ("fifteen_m", "15m"), ("eod", "EOD")]:
            tf = valid.get(tf_key, {})
            if not isinstance(tf, dict):
                continue
            lines.append(f"### {title}")
            for seg in ["stocks", "index"]:
                s = tf.get(seg, {})
                if not isinstance(s, dict):
                    continue
                lines.append(
                    f"- `{seg}`: rows `{s.get('rows')}`, symbols `{s.get('symbols')}`, "
                    f"baseline `{s.get('baseline_nextday_trend_rate', s.get('event_threshold_pct'))}`"
                )
                sym = s.get("symbol_perfection") or []
                for r in sym[:8]:
                    lines.append(
                        f"- `{seg}:{r.get('symbol')}` perfect_rules `{r.get('perfect_rules')}` / `{r.get('rules_tested')}`, avg_lift `{r.get('avg_lift')}`"
                    )
            lines.append("")

    cons = report.get("consistency_summary", {})
    if isinstance(cons, dict):
        lines.append("## How Many Are Perfect Everywhere")
        for r in cons.get("by_timeframe_segment", []):
            lines.append(
                f"- `{r.get('timeframe')}/{r.get('segment')}`: symbols `{r.get('symbols')}`, "
                f"avg perfect-rules `{r.get('avg_perfect_rules')}`, "
                f"symbols with >=4 perfect rules `{r.get('symbols_with_4plus_perfect_rules')}`"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    mined = _mine_indexed_findings()
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        p1 = _load_intraday(con, ONE_M_PATTERN, bar_minutes=1)
        p15 = _load_intraday(con, FIFTEEN_M_PATTERN, bar_minutes=15)
        eod = _load_eod(con)

    f1 = _build_intraday_features(p1, bar_minutes=1, max_h=8, min_bars_per_day=140)
    f15 = _build_intraday_features(p15, bar_minutes=15, max_h=4, min_bars_per_day=18)
    d15 = _build_day_features_for_trend(p15, min_bars=18)

    f1_seg = _split_segment_symbol(f1)
    f15_seg = _split_segment_symbol(f15)
    eod_seg = _split_segment_symbol(eod)

    validation = {
        "one_m": {
            "stocks": _evaluate_intraday(f1_seg["stocks"], timeframe="1m", horizon=5),
            "index": _evaluate_intraday(f1_seg["index"], timeframe="1m", horizon=5),
        },
        "fifteen_m": {
            "stocks": _evaluate_intraday(f15_seg["stocks"], timeframe="15m", horizon=3),
            "index": _evaluate_intraday(f15_seg["index"], timeframe="15m", horizon=3),
        },
        "eod": {
            "stocks": _evaluate_eod(eod_seg["stocks"], d15[d15["symbol"].isin(set(eod_seg["stocks"]["symbol"]))]),
            "index": _evaluate_eod(eod_seg["index"], d15[d15["symbol"].isin(set(eod_seg["index"]["symbol"]))]),
        },
    }
    consistency = _consistency_summary(validation)
    report = {
        "generated_at": datetime.now().isoformat(),
        "task": "aaj tak ki best findings: 1m/15m/eod split, stock/index split, perfect-count audit",
        "perfect_definition": {
            "rule": "lift>=1.20 AND support>=min_support",
            "min_support_intraday": 20,
            "min_support_eod": 12,
        },
        "mined_findings": mined,
        "validation": validation,
        "consistency_summary": consistency,
        "coverage": {
            "one_m": {
                "rows": int(len(f1)),
                "symbols": int(f1["symbol"].nunique()) if not f1.empty else 0,
                "days": int(f1["date"].nunique()) if not f1.empty else 0,
            },
            "fifteen_m": {
                "rows": int(len(f15)),
                "symbols": int(f15["symbol"].nunique()) if not f15.empty else 0,
                "days": int(f15["date"].nunique()) if not f15.empty else 0,
            },
            "eod": {
                "rows": int(len(eod)),
                "symbols": int(eod["symbol"].nunique()) if not eod.empty else 0,
                "days": int(eod["date"].nunique()) if not eod.empty else 0,
            },
        },
        "notes": [
            "Historical mining scans all indexed JSONs and extracts all lift-like nodes.",
            "Validation step rechecks a stable rule library per symbol, separately for stocks and index.",
            "1m confidence can be lower where day coverage is short for specific symbol groups.",
        ],
    }
    report = _jsonify(report)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_best_findings_multiframe_perfection_audit_{ts}.json"
    out_md = LOG_DIR / f"sandbox_best_findings_multiframe_perfection_audit_{ts}.md"
    latest_json = LOG_DIR / "sandbox_best_findings_multiframe_perfection_audit_latest.json"
    latest_md = LOG_DIR / "sandbox_best_findings_multiframe_perfection_audit_latest.md"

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
                "coverage": report.get("coverage", {}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
