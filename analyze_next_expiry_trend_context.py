#!/usr/bin/env python3
"""
Study whether next-expiry option structure gives useful multi-day trend context.

Scope:
- current-vs-next expiry comparison at daily level
- CE/PE structure across ATM / ITM / OTM buckets
- next 1d / 3d / 5d underlying returns

This is an offline research analyzer only.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

from analyze_duckdb_stock_index_1m_relations import CFG_PATH, DB_PATH, INDEX_SYMBOLS, LOGS_DIR


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts" / "research"
ATM_THRESHOLD_PCT = 0.75
FORWARD_WINDOWS = (1, 3, 5)


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if np.isnan(out) or np.isinf(out):
        return None
    return float(out)


def _round_or_none(value: Any, digits: int = 4) -> Optional[float]:
    out = _safe_float(value)
    if out is None:
        return None
    return round(out, digits)


def _pct(num: float, den: float) -> Optional[float]:
    if den <= 0.0:
        return None
    return float(num) / float(den) * 100.0


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in values if _safe_float(v) is not None]
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = sorted(float(v) for v in values if _safe_float(v) is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    if len(xs) % 2:
        return float(xs[mid])
    return float((xs[mid - 1] + xs[mid]) / 2.0)


def _corr(a: Iterable[Optional[float]], b: Iterable[Optional[float]]) -> Optional[float]:
    x = pd.to_numeric(pd.Series(list(a)), errors="coerce")
    y = pd.to_numeric(pd.Series(list(b)), errors="coerce")
    mask = x.notna() & y.notna()
    if int(mask.sum()) < 20:
        return None
    xv = x[mask]
    yv = y[mask]
    if float(xv.std(ddof=0)) == 0.0 or float(yv.std(ddof=0)) == 0.0:
        return None
    return float(xv.corr(yv))


def _load_symbols() -> List[str]:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    symbols = [str(x).strip().upper() for x in (cfg.get("symbols") or []) if str(x).strip()]
    out = []
    for sym in symbols:
        if sym == "SENSEX":
            continue
        out.append(sym)
    if "NIFTY" not in out:
        out.insert(0, "NIFTY")
    return out


def _month_half(trade_date: Any) -> str:
    day = int(pd.Timestamp(trade_date).day)
    return "AFTER_15" if day > 15 else "UPTO_15"


def _front_dte_bucket(value: Optional[float]) -> str:
    x = _safe_float(value)
    if x is None:
        return "NA"
    if x <= 3:
        return "LTE_3D"
    if x <= 7:
        return "D4_7"
    if x <= 15:
        return "D8_15"
    return "GT_15"


def _load_daily_option_rows(con: duckdb.DuckDBPyConnection, symbols: Sequence[str]) -> pd.DataFrame:
    slots = ",".join(["?"] * len(symbols))
    sql = f"""
    with base as (
        select
            cast(date as date) as trade_date,
            upper(symbol) as symbol,
            cast(expiry_date as date) as expiry_date,
            cast(strike as double) as strike,
            upper(option_type) as option_type,
            cast(close as double) as close_px,
            cast(vol as double) as vol,
            cast(oi as double) as oi,
            cast(oi_change as double) as oi_change,
            cast(underlying_price as double) as underlying_price
        from options_data
        where upper(symbol) in ({slots})
          and expiry_date is not null
          and strike is not null
          and underlying_price is not null
    ),
    ranked as (
        select
            *,
            dense_rank() over (
                partition by trade_date, symbol
                order by expiry_date asc
            ) as expiry_rank
        from base
        where expiry_date >= trade_date
    )
    select
        *,
        datediff('day', trade_date, expiry_date) as dte_days
    from ranked
    where expiry_rank <= 2
    order by symbol, trade_date, expiry_rank, option_type, strike
    """
    df = con.execute(sql, list(symbols)).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _add_moneyness_bucket(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["mny_pct_signed"] = np.where(
        work["underlying_price"] > 0,
        (work["strike"] / work["underlying_price"] - 1.0) * 100.0,
        np.nan,
    )
    work["abs_mny_pct"] = work["mny_pct_signed"].abs()

    def _bucket(row: pd.Series) -> str:
        abs_m = _safe_float(row["abs_mny_pct"])
        signed = _safe_float(row["mny_pct_signed"])
        side = str(row["option_type"] or "")
        if abs_m is None or signed is None:
            return "NA"
        if abs_m <= ATM_THRESHOLD_PCT:
            return "ATM"
        if side == "CE":
            return "OTM" if signed > 0 else "ITM"
        return "OTM" if signed < 0 else "ITM"

    work["mny_bucket"] = work.apply(_bucket, axis=1)
    work["month_half"] = work["trade_date"].apply(_month_half)
    work["front_dte_bucket"] = np.where(work["expiry_rank"] == 1, work["dte_days"].apply(_front_dte_bucket), None)
    return work


def _aggregate_expiry_features(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (trade_date, symbol, expiry_rank), g in df.groupby(["trade_date", "symbol", "expiry_rank"], sort=True):
        record: Dict[str, Any] = {
            "trade_date": trade_date,
            "symbol": symbol,
            "universe": "index" if symbol in INDEX_SYMBOLS else "tracked_stock",
            "expiry_rank": int(expiry_rank),
            "expiry_bucket": "front" if int(expiry_rank) == 1 else "next",
            "expiry_date": g["expiry_date"].iloc[0],
            "dte_days": int(g["dte_days"].iloc[0]),
            "underlying_price": _round_or_none(g["underlying_price"].median(), 2),
            "month_half": g["month_half"].iloc[0],
        }

        ce_all = g[g["option_type"] == "CE"]
        pe_all = g[g["option_type"] == "PE"]
        ce_vol = float(ce_all["vol"].fillna(0).sum())
        pe_vol = float(pe_all["vol"].fillna(0).sum())
        ce_oi = float(ce_all["oi"].fillna(0).sum())
        pe_oi = float(pe_all["oi"].fillna(0).sum())
        ce_oi_chg = float(ce_all["oi_change"].fillna(0).sum())
        pe_oi_chg = float(pe_all["oi_change"].fillna(0).sum())
        total_vol = ce_vol + pe_vol
        total_oi = ce_oi + pe_oi

        record.update(
            {
                "total_vol": _round_or_none(total_vol),
                "total_oi": _round_or_none(total_oi),
                "pcr_vol": _round_or_none(pe_vol / (ce_vol + 1e-9)),
                "pcr_oi": _round_or_none(pe_oi / (ce_oi + 1e-9)),
                "oi_chg_bias": _round_or_none((ce_oi_chg - pe_oi_chg) / (abs(ce_oi_chg) + abs(pe_oi_chg) + 1e-9)),
            }
        )

        for bucket in ("ITM", "ATM", "OTM"):
            ce_sub = ce_all[ce_all["mny_bucket"] == bucket]
            pe_sub = pe_all[pe_all["mny_bucket"] == bucket]
            ce_sub_vol = float(ce_sub["vol"].fillna(0).sum())
            pe_sub_vol = float(pe_sub["vol"].fillna(0).sum())
            ce_sub_oi = float(ce_sub["oi"].fillna(0).sum())
            pe_sub_oi = float(pe_sub["oi"].fillna(0).sum())
            total_sub_vol = ce_sub_vol + pe_sub_vol
            total_sub_oi = ce_sub_oi + pe_sub_oi
            name = bucket.lower()
            record[f"{name}_pcr_vol"] = _round_or_none(pe_sub_vol / (ce_sub_vol + 1e-9))
            record[f"{name}_pcr_oi"] = _round_or_none(pe_sub_oi / (ce_sub_oi + 1e-9))
            record[f"{name}_ce_share_vol_pct"] = _round_or_none(_pct(ce_sub_vol, total_vol)) if total_vol > 0 else None
            record[f"{name}_pe_share_vol_pct"] = _round_or_none(_pct(pe_sub_vol, total_vol)) if total_vol > 0 else None
            record[f"{name}_ce_share_oi_pct"] = _round_or_none(_pct(ce_sub_oi, total_oi)) if total_oi > 0 else None
            record[f"{name}_pe_share_oi_pct"] = _round_or_none(_pct(pe_sub_oi, total_oi)) if total_oi > 0 else None
            record[f"{name}_bias_vol"] = _round_or_none((ce_sub_vol - pe_sub_vol) / (total_sub_vol + 1e-9))
            record[f"{name}_bias_oi"] = _round_or_none((ce_sub_oi - pe_sub_oi) / (total_sub_oi + 1e-9))

        rows.append(record)
    return pd.DataFrame(rows).sort_values(["symbol", "trade_date", "expiry_rank"]).reset_index(drop=True)


def _attach_forward_returns(df: pd.DataFrame) -> pd.DataFrame:
    close_df = (
        df[df["expiry_rank"] == 1][["trade_date", "symbol", "underlying_price"]]
        .drop_duplicates(subset=["trade_date", "symbol"])
        .sort_values(["symbol", "trade_date"])
        .copy()
    )
    out = df.merge(close_df, on=["trade_date", "symbol"], suffixes=("", "_front_close"), how="left")
    out = out.sort_values(["symbol", "trade_date", "expiry_rank"]).reset_index(drop=True)
    for window in FORWARD_WINDOWS:
        future = close_df.copy()
        future[f"fwd_{window}d_close"] = future.groupby("symbol", sort=True)["underlying_price"].shift(-window)
        future = future[["trade_date", "symbol", f"fwd_{window}d_close"]]
        out = out.merge(future, on=["trade_date", "symbol"], how="left")
        out[f"fwd_{window}d_ret_pct"] = np.where(
            out["underlying_price_front_close"] > 0,
            (out[f"fwd_{window}d_close"] / out["underlying_price_front_close"] - 1.0) * 100.0,
            np.nan,
        )
        out[f"fwd_{window}d_up"] = out[f"fwd_{window}d_ret_pct"] > 0.0
        out[f"fwd_{window}d_down"] = out[f"fwd_{window}d_ret_pct"] < 0.0
    return out


def _attach_front_next_context(df: pd.DataFrame) -> pd.DataFrame:
    front = df[df["expiry_rank"] == 1].copy()
    next_df = df[df["expiry_rank"] == 2].copy()
    keep_cols = [
        "trade_date", "symbol", "month_half",
        "underlying_price", "dte_days", "total_vol", "total_oi", "pcr_vol", "pcr_oi",
        "itm_pcr_vol", "atm_pcr_vol", "otm_pcr_vol",
        "itm_pcr_oi", "atm_pcr_oi", "otm_pcr_oi",
        "itm_bias_vol", "atm_bias_vol", "otm_bias_vol",
        "itm_bias_oi", "atm_bias_oi", "otm_bias_oi",
        "oi_chg_bias",
        "fwd_1d_ret_pct", "fwd_3d_ret_pct", "fwd_5d_ret_pct",
        "fwd_1d_up", "fwd_3d_up", "fwd_5d_up",
        "fwd_1d_down", "fwd_3d_down", "fwd_5d_down",
    ]
    front = front[keep_cols].copy().add_prefix("front_")
    next_df = next_df[keep_cols].copy().add_prefix("next_")
    merged = front.merge(
        next_df,
        left_on=["front_trade_date", "front_symbol", "front_month_half"],
        right_on=["next_trade_date", "next_symbol", "next_month_half"],
        how="inner",
    )
    if merged.empty:
        return merged

    merged["trade_date"] = merged["front_trade_date"]
    merged["symbol"] = merged["front_symbol"]
    merged["month_half"] = merged["front_month_half"]
    merged["universe"] = np.where(merged["symbol"].isin(list(INDEX_SYMBOLS)), "index", "tracked_stock")
    merged["front_dte_bucket"] = merged["front_dte_days"].apply(_front_dte_bucket)
    merged["next_front_total_vol_ratio"] = np.where(
        merged["front_total_vol"] > 0,
        merged["next_total_vol"] / merged["front_total_vol"],
        np.nan,
    )
    merged["next_front_total_oi_ratio"] = np.where(
        merged["front_total_oi"] > 0,
        merged["next_total_oi"] / merged["front_total_oi"],
        np.nan,
    )
    merged["next_front_otm_pcr_vol_shift"] = merged["next_otm_pcr_vol"] - merged["front_otm_pcr_vol"]
    merged["next_front_otm_pcr_oi_shift"] = merged["next_otm_pcr_oi"] - merged["front_otm_pcr_oi"]
    merged["next_front_atm_pcr_oi_shift"] = merged["next_atm_pcr_oi"] - merged["front_atm_pcr_oi"]
    merged["next_front_itm_pcr_oi_shift"] = merged["next_itm_pcr_oi"] - merged["front_itm_pcr_oi"]
    merged["fwd_1d_ret_pct"] = merged["front_fwd_1d_ret_pct"]
    merged["fwd_3d_ret_pct"] = merged["front_fwd_3d_ret_pct"]
    merged["fwd_5d_ret_pct"] = merged["front_fwd_5d_ret_pct"]
    merged["fwd_1d_up"] = merged["front_fwd_1d_up"]
    merged["fwd_3d_up"] = merged["front_fwd_3d_up"]
    merged["fwd_5d_up"] = merged["front_fwd_5d_up"]
    merged["fwd_1d_down"] = merged["front_fwd_1d_down"]
    merged["fwd_3d_down"] = merged["front_fwd_3d_down"]
    merged["fwd_5d_down"] = merged["front_fwd_5d_down"]
    return merged


def _feature_summary(df: pd.DataFrame, feature: str, ret_col: str, event_col: str, min_rows: int = 30) -> Optional[Dict[str, Any]]:
    s = pd.to_numeric(df[feature], errors="coerce")
    r = pd.to_numeric(df[ret_col], errors="coerce")
    e = pd.to_numeric(df[event_col].astype(float), errors="coerce")
    mask = s.notna() & r.notna() & e.notna()
    if int(mask.sum()) < min_rows:
        return None

    s = s[mask]
    r = r[mask]
    e = e[mask]
    high_thr = float(s.quantile(0.75))
    low_thr = float(s.quantile(0.25))
    high = s >= high_thr
    low = s <= low_thr

    return {
        "feature": feature,
        "rows": int(mask.sum()),
        "corr_ret": _round_or_none(_corr(s, r)),
        "high_q75_event_rate": _round_or_none(_pct(float(e[high].sum()), int(high.sum()))) if int(high.sum()) >= 15 else None,
        "low_q25_event_rate": _round_or_none(_pct(float(e[low].sum()), int(low.sum()))) if int(low.sum()) >= 15 else None,
        "high_q75_mean_ret_pct": _round_or_none(_mean(r[high])),
        "low_q25_mean_ret_pct": _round_or_none(_mean(r[low])),
        "high_q75_threshold": _round_or_none(high_thr),
        "low_q25_threshold": _round_or_none(low_thr),
    }


def _top_summaries(df: pd.DataFrame, features: Sequence[str], ret_col: str, event_col: str, top_n: int = 8) -> List[Dict[str, Any]]:
    rows = []
    for feature in features:
        result = _feature_summary(df, feature, ret_col, event_col)
        if result:
            rows.append(result)
    rows.sort(key=lambda x: abs(float(x.get("corr_ret") or 0.0)), reverse=True)
    return rows[:top_n]


def _render_table(rows: List[Dict[str, Any]], columns: Sequence[str]) -> List[str]:
    if not rows:
        return ["- none"]
    out: List[str] = []
    for row in rows:
        out.append("- " + " ".join(f"{col}=`{row.get(col)}`" for col in columns))
    return out


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Next Expiry Trend Context")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- DB: `{report['db_path']}`")
    lines.append(f"- Study window: `{report['study_window']['min_date']}` -> `{report['study_window']['max_date']}`")
    lines.append(f"- Daily rows with front+next context: `{report['coverage']['paired_days']}`")
    lines.append("")
    lines.append("## Main Verdict")
    for item in report["verdict_lines"]:
        lines.append(f"- {item}")
    lines.append("")
    for block_name, rows in report["top_feature_tables"].items():
        lines.append(f"## {block_name}")
        lines.extend(_render_table(
            rows,
            ["feature", "rows", "corr_ret", "high_q75_event_rate", "low_q25_event_rate", "high_q75_mean_ret_pct", "low_q25_mean_ret_pct"],
        ))
        lines.append("")
    lines.append("## Notes")
    for item in report["notes"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def _build_verdict_lines(report: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    for key in ("NIFTY next-expiry predictors for next 3d up", "Stocks next-expiry predictors for next 3d up", "Stocks next-expiry predictors for next 5d down"):
        rows = report["top_feature_tables"].get(key) or []
        if rows:
            best = rows[0]
            lines.append(
                f"{key}: top feature `{best['feature']}` with corr `{best.get('corr_ret')}` and q75 event rate `{best.get('high_q75_event_rate')}`."
            )
    return lines


def main() -> None:
    symbols = _load_symbols()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        base = _load_daily_option_rows(con, symbols)
    finally:
        con.close()
    if base.empty:
        raise RuntimeError("No daily options data available for next-expiry trend analysis.")

    base = _add_moneyness_bucket(base)
    agg = _aggregate_expiry_features(base)
    merged = _attach_forward_returns(agg)
    paired = _attach_front_next_context(merged)
    if paired.empty:
        raise RuntimeError("No paired front+next daily context available.")

    candidate_features = [
        "next_pcr_vol", "next_pcr_oi",
        "next_otm_pcr_vol", "next_otm_pcr_oi",
        "next_atm_pcr_vol", "next_atm_pcr_oi",
        "next_itm_pcr_vol", "next_itm_pcr_oi",
        "next_otm_bias_vol", "next_otm_bias_oi",
        "next_atm_bias_vol", "next_atm_bias_oi",
        "next_itm_bias_vol", "next_itm_bias_oi",
        "next_oi_chg_bias",
        "next_front_total_vol_ratio", "next_front_total_oi_ratio",
        "next_front_otm_pcr_vol_shift", "next_front_otm_pcr_oi_shift",
        "next_front_atm_pcr_oi_shift", "next_front_itm_pcr_oi_shift",
    ]

    top_feature_tables = {
        "NIFTY next-expiry predictors for next 3d up": _top_summaries(
            paired[paired["symbol"] == "NIFTY"], candidate_features, "fwd_3d_ret_pct", "fwd_3d_up"
        ),
        "NIFTY next-expiry predictors for next 5d down": _top_summaries(
            paired[paired["symbol"] == "NIFTY"], candidate_features, "fwd_5d_ret_pct", "fwd_5d_down"
        ),
        "Stocks next-expiry predictors for next 3d up": _top_summaries(
            paired[paired["universe"] == "tracked_stock"], candidate_features, "fwd_3d_ret_pct", "fwd_3d_up"
        ),
        "Stocks next-expiry predictors for next 5d down": _top_summaries(
            paired[paired["universe"] == "tracked_stock"], candidate_features, "fwd_5d_ret_pct", "fwd_5d_down"
        ),
        "Stocks after-15 next-expiry predictors for next 3d up": _top_summaries(
            paired[(paired["universe"] == "tracked_stock") & (paired["month_half"] == "AFTER_15")],
            candidate_features,
            "fwd_3d_ret_pct",
            "fwd_3d_up",
        ),
    }

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(DB_PATH),
        "study_window": {
            "min_date": str(paired["trade_date"].min()),
            "max_date": str(paired["trade_date"].max()),
        },
        "coverage": {
            "symbols": sorted(set(str(x) for x in paired["symbol"].unique().tolist())),
            "paired_days": int(len(paired)),
        },
        "top_feature_tables": top_feature_tables,
        "notes": [
            "This is a daily trend-context study, not a contract-selection study.",
            "Features use next-expiry structure plus front-vs-next shifts across ITM/ATM/OTM buckets.",
            "Positive PCR means PE-heavy structure; positive bias features mean CE-heavy structure.",
            "Use as additive context only unless later live/15m continuity confirms it.",
        ],
    }
    report["verdict_lines"] = _build_verdict_lines(report)

    stamp = _now_ts()
    json_path = LOGS_DIR / f"next_expiry_trend_context_{stamp}.json"
    md_path = LOGS_DIR / f"next_expiry_trend_context_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "next_expiry_trend_context_latest.json"
    latest_md = LOGS_DIR / "next_expiry_trend_context_latest.md"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(_build_markdown(report), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json), "latest_md": str(latest_md)}, indent=2))


if __name__ == "__main__":
    main()
