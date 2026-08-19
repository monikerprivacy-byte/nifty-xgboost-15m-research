#!/usr/bin/env python3
"""
Deep multi-timeframe relation research:
- NIFTY/BANKNIFTY relation with 8 core stocks.
- Correlation, sign-agreement, beta, lead-lag.
- Basket relation (bank basket, non-bank basket).
- Predictive study (stocks -> index next move) for 1m / 15m / EOD.

Outputs:
- logs/sandbox_nifty_banknifty_8stocks_multiframe_relation_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_nifty_banknifty_8stocks_multiframe_relation_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_nifty_banknifty_8stocks_multiframe_relation_research_latest.json
- logs/sandbox_nifty_banknifty_8stocks_multiframe_relation_research_latest.md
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

INDEXES = ["NIFTY", "BANKNIFTY"]
STOCKS = [
    "AXISBANK",
    "BAJFINANCE",
    "BHARTIARTL",
    "HDFCBANK",
    "ICICIBANK",
    "KOTAKBANK",
    "RELIANCE",
    "SBIN",
]
SYMBOLS = INDEXES + STOCKS

BANK_STOCKS = ["AXISBANK", "HDFCBANK", "ICICIBANK", "KOTAKBANK", "SBIN"]
NONBANK_STOCKS = ["BAJFINANCE", "BHARTIARTL", "RELIANCE"]

ONE_M_PATTERN = r"(^|_)1m($|_)|1minute|api_1m"
FIFTEEN_M_PATTERN = r"(^|_)15m($|_)|15minute|api_15m"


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


def _safe_corr(a: pd.Series, b: pd.Series, min_n: int = 30) -> Optional[float]:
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


def _in_clause(values: List[str]) -> str:
    escaped = [v.replace("'", "''") for v in values]
    return ",".join(f"'{v}'" for v in escaped)


def _bucket_expr(bar_minutes: int) -> str:
    if bar_minutes == 1:
        return "date_trunc('minute', ts)"
    return (
        "date_trunc('minute', ts) - "
        f"(EXTRACT(MINUTE FROM ts)::INTEGER % {bar_minutes}) * INTERVAL '1 minute'"
    )


def _load_intraday_panel(
    con: duckdb.DuckDBPyConnection,
    source_pattern: str,
    bar_minutes: int,
) -> pd.DataFrame:
    bucket_sql = _bucket_expr(bar_minutes)
    sym_sql = _in_clause(SYMBOLS)
    q = f"""
    WITH base AS (
      SELECT
        CAST(ts AS TIMESTAMP) AS ts,
        CAST(date AS DATE) AS trade_date,
        upper(symbol) AS symbol,
        CAST(underlying_price AS DOUBLE) AS underlying_price
      FROM intraday_options_data
      WHERE underlying_price IS NOT NULL
        AND underlying_price > 0
        AND regexp_matches(lower(source), '{source_pattern}')
        AND upper(symbol) IN ({sym_sql})
    )
    SELECT
      trade_date AS date,
      symbol,
      {bucket_sql} AS bar_ts,
      arg_max(underlying_price, ts) AS close,
      median(underlying_price) AS median_underlying,
      count(*) AS contract_rows
    FROM base
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    return df


def _load_eod_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    sym_sql = _in_clause(SYMBOLS)
    q = f"""
    SELECT
      CAST(date AS DATE) AS date,
      upper(symbol) AS symbol,
      median(CAST(underlying_price AS DOUBLE)) AS close,
      count(*) AS contract_rows
    FROM options_data
    WHERE underlying_price IS NOT NULL
      AND underlying_price > 0
      AND upper(symbol) IN ({sym_sql})
    GROUP BY 1,2
    ORDER BY 1,2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def _intraday_returns(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return panel
    out: List[pd.DataFrame] = []
    for (symbol, trade_date), g0 in panel.groupby(["symbol", "date"], sort=True):
        g = g0.sort_values("bar_ts").copy()
        hm = g["bar_ts"].dt.strftime("%H:%M")
        g = g[(hm >= "09:20") & (hm <= "15:20")].copy()
        if len(g) < 20:
            continue
        g["ret_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        out.append(g)
    if not out:
        return pd.DataFrame()
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _eod_returns(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return panel
    out: List[pd.DataFrame] = []
    for symbol, g0 in panel.groupby("symbol", sort=True):
        g = g0.sort_values("date").copy()
        g["ret_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        out.append(g)
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _pivot_intraday(ret_df: pd.DataFrame) -> pd.DataFrame:
    if ret_df.empty:
        return pd.DataFrame()
    p = ret_df.pivot_table(index=["date", "bar_ts"], columns="symbol", values="ret_pct", aggfunc="mean")
    p = p.sort_index()
    p.columns.name = None
    return p


def _pivot_eod(ret_df: pd.DataFrame) -> pd.DataFrame:
    if ret_df.empty:
        return pd.DataFrame()
    p = ret_df.pivot_table(index=["date"], columns="symbol", values="ret_pct", aggfunc="mean")
    p = p.sort_index()
    p.columns.name = None
    return p


def _pair_stats(series_x: pd.Series, series_y: pd.Series, min_n: int) -> Dict[str, Any]:
    df = pd.DataFrame({"x": series_x, "y": series_y}).dropna()
    n = int(len(df))
    if n < min_n:
        return {"rows": n}
    x = df["x"].astype(float)
    y = df["y"].astype(float)
    corr = x.corr(y)
    beta = np.cov(x, y, ddof=0)[0, 1] / (np.var(x) + 1e-9)
    sx = np.sign(x)
    sy = np.sign(y)
    mask = (sx != 0) & (sy != 0)
    sign_agree = float((sx[mask] == sy[mask]).mean()) if bool(mask.any()) else np.nan
    return {
        "rows": n,
        "corr": _round(corr),
        "beta": _round(beta),
        "sign_agree_rate": _round(sign_agree),
        "x_vol": _round(x.std(ddof=0)),
        "y_vol": _round(y.std(ddof=0)),
    }


def _lead_lag_stats(target: pd.Series, feature: pd.Series, max_lag: int, min_n: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    # lag > 0 means feature leads target by lag bars:
    # corr(target_t, feature_{t-lag})
    for lag in range(-max_lag, max_lag + 1):
        shifted = feature.shift(lag)
        df = pd.DataFrame({"y": target, "x": shifted}).dropna()
        n = int(len(df))
        if n < min_n:
            continue
        corr = float(df["y"].corr(df["x"]))
        rows.append({"lag": lag, "corr": corr, "abs_corr": abs(corr), "rows": n})
    if not rows:
        return {"lags": [], "best_abs": None, "best_feature_leads": None, "best_target_leads": None}
    lag_df = pd.DataFrame(rows)
    best_abs = lag_df.sort_values("abs_corr", ascending=False).iloc[0].to_dict()
    leads = lag_df[lag_df["lag"] > 0]
    follows = lag_df[lag_df["lag"] < 0]
    best_lead = leads.sort_values("abs_corr", ascending=False).iloc[0].to_dict() if not leads.empty else None
    best_follow = follows.sort_values("abs_corr", ascending=False).iloc[0].to_dict() if not follows.empty else None
    return {
        "lags": [
            {"lag": int(r["lag"]), "corr": _round(r["corr"]), "rows": int(r["rows"])}
            for _, r in lag_df.sort_values("lag").iterrows()
        ],
        "best_abs": {
            "lag": int(best_abs["lag"]),
            "corr": _round(best_abs["corr"]),
            "rows": int(best_abs["rows"]),
        },
        "best_feature_leads": (
            {
                "lag": int(best_lead["lag"]),
                "corr": _round(best_lead["corr"]),
                "rows": int(best_lead["rows"]),
            }
            if isinstance(best_lead, dict)
            else None
        ),
        "best_target_leads": (
            {
                "lag": int(best_follow["lag"]),
                "corr": _round(best_follow["corr"]),
                "rows": int(best_follow["rows"]),
            }
            if isinstance(best_follow, dict)
            else None
        ),
    }


def _fit_linear(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    Xc = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    pred = Xc @ coef
    return pred, float(coef[0])


def _reg_metrics(y: pd.Series, pred: pd.Series) -> Dict[str, Any]:
    yy = pd.to_numeric(y, errors="coerce")
    pp = pd.to_numeric(pred, errors="coerce")
    m = yy.notna() & pp.notna()
    if int(m.sum()) < 20:
        return {"rows": int(m.sum())}
    yv = yy[m].to_numpy(dtype=float)
    pv = pp[m].to_numpy(dtype=float)
    sse = float(np.sum((yv - pv) ** 2))
    sst = float(np.sum((yv - yv.mean()) ** 2)) + 1e-12
    r2 = 1.0 - sse / sst
    corr = np.corrcoef(yv, pv)[0, 1] if np.std(yv) > 0 and np.std(pv) > 0 else np.nan
    sy = np.sign(yv)
    sp = np.sign(pv)
    nz = (sy != 0) & (sp != 0)
    dir_acc = float((sy[nz] == sp[nz]).mean()) if bool(np.any(nz)) else np.nan
    return {
        "rows": int(len(yv)),
        "r2": _round(r2),
        "corr_pred_actual": _round(corr),
        "directional_accuracy": _round(dir_acc),
    }


def _prediction_study(
    wide: pd.DataFrame,
    target: str,
    features: List[str],
    horizon: int,
    min_rows: int = 220,
    min_feature_obs: int = 3,
) -> Dict[str, Any]:
    if wide.empty or target not in wide.columns:
        return {"rows": 0}
    use_cols = [target] + [c for c in features if c in wide.columns]
    if len(use_cols) < 2:
        return {"rows": 0}
    x = wide[use_cols].copy()
    y = x[target].shift(-horizon)
    X = pd.DataFrame(index=x.index)
    for c in features:
        if c in x.columns:
            X[f"{c}_t"] = x[c]
            X[f"{c}_l1"] = x[c].shift(1)
    X["target_l1"] = x[target].shift(1)
    ds = pd.concat([X, y.rename("y")], axis=1)
    feature_t_cols = [c for c in X.columns if c.endswith("_t")]
    if feature_t_cols:
        ds["feature_obs_count"] = ds[feature_t_cols].notna().sum(axis=1)
        ds = ds[ds["feature_obs_count"] >= int(min_feature_obs)].copy()
    # For sparse intraday alignment, keep target rows and zero-fill missing feature legs.
    ds = ds.dropna(subset=["y"]).copy()
    if "feature_obs_count" in ds.columns:
        ds = ds.drop(columns=["feature_obs_count"])
    feat_cols = [c for c in ds.columns if c != "y"]
    ds[feat_cols] = ds[feat_cols].fillna(0.0)
    if len(ds) < min_rows:
        return {"rows": int(len(ds))}

    split = int(len(ds) * 0.70)
    tr = ds.iloc[:split].copy()
    te = ds.iloc[split:].copy()
    Xtr = tr.drop(columns=["y"]).to_numpy(dtype=float)
    ytr = tr["y"].to_numpy(dtype=float)
    Xte = te.drop(columns=["y"]).to_numpy(dtype=float)
    yte = te["y"].to_numpy(dtype=float)

    # Full model
    Xtr_c = np.column_stack([np.ones(len(Xtr)), Xtr])
    coef, *_ = np.linalg.lstsq(Xtr_c, ytr, rcond=None)
    Xte_c = np.column_stack([np.ones(len(Xte)), Xte])
    pred_te = Xte_c @ coef
    full_metrics = _reg_metrics(pd.Series(yte), pd.Series(pred_te))

    # Baseline (target_l1 only)
    bcols = ["target_l1"]
    btr = tr[bcols].to_numpy(dtype=float)
    bte = te[bcols].to_numpy(dtype=float)
    btr_c = np.column_stack([np.ones(len(btr)), btr])
    bcoef, *_ = np.linalg.lstsq(btr_c, ytr, rcond=None)
    bte_c = np.column_stack([np.ones(len(bte)), bte])
    bpred_te = bte_c @ bcoef
    base_metrics = _reg_metrics(pd.Series(yte), pd.Series(bpred_te))

    coef_map = dict(zip(["intercept"] + list(tr.drop(columns=["y"]).columns), coef.tolist()))
    top_coef = sorted(
        [
            {"feature": k, "coef": _round(v)}
            for k, v in coef_map.items()
            if k != "intercept"
        ],
        key=lambda r: abs(float(r["coef"] or 0.0)),
        reverse=True,
    )[:10]
    return {
        "rows": int(len(ds)),
        "train_rows": int(len(tr)),
        "test_rows": int(len(te)),
        "horizon": int(horizon),
        "full_model": full_metrics,
        "baseline_target_l1": base_metrics,
        "delta_full_minus_baseline": {
            "r2": _round((full_metrics.get("r2") or 0.0) - (base_metrics.get("r2") or 0.0)),
            "corr_pred_actual": _round(
                (full_metrics.get("corr_pred_actual") or 0.0) - (base_metrics.get("corr_pred_actual") or 0.0)
            ),
            "directional_accuracy": _round(
                (full_metrics.get("directional_accuracy") or 0.0) - (base_metrics.get("directional_accuracy") or 0.0)
            ),
        },
        "top_coefficients": top_coef,
    }


def _relation_thresholds(tf: str) -> Dict[str, Any]:
    if tf == "1m":
        return {"corr_abs": 0.25, "sign_agree": 0.56, "min_rows": 400, "lead_corr": 0.14}
    if tf == "15m":
        return {"corr_abs": 0.30, "sign_agree": 0.58, "min_rows": 250, "lead_corr": 0.14}
    return {"corr_abs": 0.35, "sign_agree": 0.60, "min_rows": 120, "lead_corr": 0.16}


def _is_pair_perfect(pair: Dict[str, Any], lead: Dict[str, Any], tf: str) -> bool:
    thr = _relation_thresholds(tf)
    n = int(pair.get("rows") or 0)
    corr = abs(float(pair.get("corr") or 0.0))
    sign = float(pair.get("sign_agree_rate") or 0.0)
    if n >= thr["min_rows"] and corr >= thr["corr_abs"] and sign >= thr["sign_agree"]:
        return True
    bl = lead.get("best_feature_leads") if isinstance(lead, dict) else None
    if isinstance(bl, dict):
        ln = int(bl.get("rows") or 0)
        lc = abs(float(bl.get("corr") or 0.0))
        min_pair_corr_for_lead = max(0.15, thr["corr_abs"] * 0.60)
        min_sign_for_lead = max(0.52, thr["sign_agree"] - 0.08)
        if (
            ln >= thr["min_rows"]
            and lc >= thr["lead_corr"]
            and corr >= min_pair_corr_for_lead
            and sign >= min_sign_for_lead
        ):
            return True
    return False


def _analyze_target_vs_stocks(
    wide: pd.DataFrame,
    target: str,
    tf: str,
    max_lag: int,
    min_rows_pair: int,
) -> Dict[str, Any]:
    if wide.empty or target not in wide.columns:
        return {"target": target, "pairs": [], "perfect_pairs": []}
    pairs: List[Dict[str, Any]] = []
    for s in STOCKS:
        if s not in wide.columns:
            continue
        p = _pair_stats(wide[target], wide[s], min_n=min_rows_pair)
        l = _lead_lag_stats(wide[target], wide[s], max_lag=max_lag, min_n=min_rows_pair)
        row = {"stock": s, "pair_stats": p, "lead_lag": l}
        row["is_perfect_relation"] = _is_pair_perfect(p, l, tf=tf)
        pairs.append(row)
    perfect = [r for r in pairs if r.get("is_perfect_relation")]
    pairs_sorted = sorted(
        pairs,
        key=lambda r: abs(float((r.get("pair_stats") or {}).get("corr") or 0.0)),
        reverse=True,
    )
    return {
        "target": target,
        "pairs": pairs_sorted,
        "perfect_pairs": perfect,
        "perfect_pair_count": int(len(perfect)),
    }


def _basket_relations(wide: pd.DataFrame, target: str, tf: str, max_lag: int, min_rows_pair: int) -> Dict[str, Any]:
    if wide.empty or target not in wide.columns:
        return {}
    w = wide.copy()
    bank_cols = [c for c in BANK_STOCKS if c in w.columns]
    nonbank_cols = [c for c in NONBANK_STOCKS if c in w.columns]
    out: Dict[str, Any] = {}
    if bank_cols:
        w["bank_basket"] = w[bank_cols].mean(axis=1)
        p = _pair_stats(w[target], w["bank_basket"], min_n=min_rows_pair)
        l = _lead_lag_stats(w[target], w["bank_basket"], max_lag=max_lag, min_n=min_rows_pair)
        out["bank_basket"] = {
            "pair_stats": p,
            "lead_lag": l,
            "is_perfect_relation": _is_pair_perfect(p, l, tf=tf),
            "components": bank_cols,
        }
    if nonbank_cols:
        w["nonbank_basket"] = w[nonbank_cols].mean(axis=1)
        p = _pair_stats(w[target], w["nonbank_basket"], min_n=min_rows_pair)
        l = _lead_lag_stats(w[target], w["nonbank_basket"], max_lag=max_lag, min_n=min_rows_pair)
        out["nonbank_basket"] = {
            "pair_stats": p,
            "lead_lag": l,
            "is_perfect_relation": _is_pair_perfect(p, l, tf=tf),
            "components": nonbank_cols,
        }
    return out


def _timeframe_block(
    tf: str,
    wide: pd.DataFrame,
    max_lag: int,
    horizons: List[int],
    min_rows_pair: int,
    min_rows_pred: int,
) -> Dict[str, Any]:
    if wide.empty:
        return {"rows": 0}
    coverage = {
        "rows": int(len(wide)),
        "symbols_available": [c for c in SYMBOLS if c in wide.columns],
    }
    target_blocks = {}
    for target in INDEXES:
        pair_block = _analyze_target_vs_stocks(wide, target=target, tf=tf, max_lag=max_lag, min_rows_pair=min_rows_pair)
        basket_block = _basket_relations(wide, target=target, tf=tf, max_lag=max_lag, min_rows_pair=min_rows_pair)
        pred = {
            f"h{h}": _prediction_study(wide, target=target, features=STOCKS, horizon=h, min_rows=min_rows_pred)
            for h in horizons
        }
        target_blocks[target] = {
            "pair_relation": pair_block,
            "basket_relation": basket_block,
            "prediction": pred,
        }

    perfect_counts = {
        t: int(target_blocks[t]["pair_relation"].get("perfect_pair_count", 0))
        for t in INDEXES
        if t in target_blocks
    }
    common_perfect = sorted(
        set(x["stock"] for x in target_blocks["NIFTY"]["pair_relation"]["perfect_pairs"])
        & set(x["stock"] for x in target_blocks["BANKNIFTY"]["pair_relation"]["perfect_pairs"])
    )
    return {
        "coverage": coverage,
        "targets": target_blocks,
        "summary": {
            "perfect_pair_count_by_target": perfect_counts,
            "common_perfect_stocks_for_both_indexes": common_perfect,
        },
    }


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# NIFTY-BANKNIFTY vs 8 Stocks Relation Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    cov = report.get("coverage", {})
    if isinstance(cov, dict):
        for k in ["one_m", "fifteen_m", "eod"]:
            c = cov.get(k, {})
            if isinstance(c, dict):
                lines.append(
                    f"- {k}: rows `{c.get('rows')}`, symbols `{c.get('symbols')}`, days `{c.get('days')}`"
                )
    lines.append("")

    for tf_key, title in [("one_m", "1m"), ("fifteen_m", "15m"), ("eod", "EOD")]:
        block = report.get("timeframes", {}).get(tf_key, {})
        if not isinstance(block, dict):
            continue
        lines.append(f"## {title}")
        lines.append(f"- Common perfect stocks for NIFTY + BANKNIFTY: `{block.get('summary', {}).get('common_perfect_stocks_for_both_indexes')}`")
        for tgt in INDEXES:
            tb = block.get("targets", {}).get(tgt, {})
            if not isinstance(tb, dict):
                continue
            lines.append(f"### {tgt}")
            pr = tb.get("pair_relation", {})
            if isinstance(pr, dict):
                lines.append(f"- Perfect pair count: `{pr.get('perfect_pair_count')}`")
                pairs = pr.get("pairs", [])
                for row in pairs[:6]:
                    ps = row.get("pair_stats", {})
                    lines.append(
                        f"- `{row.get('stock')}` corr `{ps.get('corr')}`, sign_agree `{ps.get('sign_agree_rate')}`, perfect `{row.get('is_perfect_relation')}`"
                    )
            br = tb.get("basket_relation", {})
            if isinstance(br, dict):
                for name in ["bank_basket", "nonbank_basket"]:
                    b = br.get(name)
                    if isinstance(b, dict):
                        lines.append(
                            f"- Basket `{name}` corr `{b.get('pair_stats', {}).get('corr')}`, perfect `{b.get('is_perfect_relation')}`"
                        )
            pred = tb.get("prediction", {})
            if isinstance(pred, dict):
                for hk, pv in pred.items():
                    if not isinstance(pv, dict):
                        continue
                    full = pv.get("full_model", {})
                    base = pv.get("baseline_target_l1", {})
                    dlt = pv.get("delta_full_minus_baseline", {})
                    lines.append(
                        f"- Pred `{hk}`: full_dir_acc `{full.get('directional_accuracy')}`, base_dir_acc `{base.get('directional_accuracy')}`, delta `{dlt.get('directional_accuracy')}`"
                    )
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        p1 = _load_intraday_panel(con, ONE_M_PATTERN, bar_minutes=1)
        p15 = _load_intraday_panel(con, FIFTEEN_M_PATTERN, bar_minutes=15)
        eod = _load_eod_panel(con)

    r1 = _intraday_returns(p1)
    r15 = _intraday_returns(p15)
    reod = _eod_returns(eod)
    w1 = _pivot_intraday(r1)
    w15 = _pivot_intraday(r15)
    weod = _pivot_eod(reod)

    report = {
        "generated_at": datetime.now().isoformat(),
        "task": "NIFTY/BANKNIFTY vs 8 core stocks relation deep research across 1m/15m/EOD",
        "symbols": {"indexes": INDEXES, "stocks": STOCKS},
        "coverage": {
            "one_m": {
                "rows": int(len(w1)),
                "symbols": int(len([c for c in SYMBOLS if c in w1.columns])) if not w1.empty else 0,
                "days": int(r1["date"].nunique()) if not r1.empty else 0,
            },
            "fifteen_m": {
                "rows": int(len(w15)),
                "symbols": int(len([c for c in SYMBOLS if c in w15.columns])) if not w15.empty else 0,
                "days": int(r15["date"].nunique()) if not r15.empty else 0,
            },
            "eod": {
                "rows": int(len(weod)),
                "symbols": int(len([c for c in SYMBOLS if c in weod.columns])) if not weod.empty else 0,
                "days": int(reod["date"].nunique()) if not reod.empty else 0,
            },
        },
        "timeframes": {
            "one_m": _timeframe_block(
                tf="1m", wide=w1, max_lag=10, horizons=[1, 5], min_rows_pair=180, min_rows_pred=30
            ),
            "fifteen_m": _timeframe_block(
                tf="15m", wide=w15, max_lag=6, horizons=[1, 2], min_rows_pair=180, min_rows_pred=180
            ),
            "eod": _timeframe_block(
                tf="eod", wide=weod, max_lag=5, horizons=[1], min_rows_pair=90, min_rows_pred=120
            ),
        },
        "notes": [
            "Positive lag means stock/basket leads index by lag bars.",
            "Perfect relation uses fixed thresholds per timeframe (corr/sign/rows or lead-corr).",
            "1m inference should be used carefully if day coverage is short.",
        ],
    }
    report = _jsonify(report)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_nifty_banknifty_8stocks_multiframe_relation_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_nifty_banknifty_8stocks_multiframe_relation_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_nifty_banknifty_8stocks_multiframe_relation_research_latest.json"
    latest_md = LOG_DIR / "sandbox_nifty_banknifty_8stocks_multiframe_relation_research_latest.md"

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
