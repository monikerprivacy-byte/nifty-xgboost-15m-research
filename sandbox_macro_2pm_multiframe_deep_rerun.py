#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"

SYMBOLS = [
    "NIFTY",
    "BANKNIFTY",
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "BAJFINANCE",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
]
STOCKS_8 = [
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "BAJFINANCE",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
]
BANK_STOCKS = ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK"]
NONBANK_STOCKS = ["RELIANCE", "BHARTIARTL", "BAJFINANCE"]
SRC_1M = "dhan_api_1m_180d"


def _to_sign(x: float) -> int:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def _safe_div(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return float(a) / float(b)


def _nearest_px(g: pd.DataFrame, lo: int, hi: int, first: bool = True) -> Optional[float]:
    hm = (g["ts"].dt.hour * 60 + g["ts"].dt.minute).astype(int)
    w = g.loc[(hm >= lo) & (hm <= hi)]
    if w.empty:
        return None
    return float(w.iloc[0]["px"] if first else w.iloc[-1]["px"])


def _resample_slot(ts: pd.Series, mins: int) -> pd.Series:
    # Session-aligned slots: 09:15, 10:15, ... for 60m, and 15m aligned to :00/:15/:30/:45 naturally.
    if mins == 60:
        return (ts - pd.Timedelta(minutes=15)).dt.floor("60min") + pd.Timedelta(minutes=15)
    return ts.dt.floor(f"{mins}min")


def _pattern_stats(df: pd.DataFrame, mask: pd.Series, event_col: str, direction_col: str) -> Dict[str, Any]:
    base = df
    sel = df.loc[mask].copy()
    out: Dict[str, Any] = {
        "signals": int(len(sel)),
        "sample": int(len(base)),
        "event_rate": 0.0,
        "baseline_event_rate": float(base[event_col].mean()) if len(base) else 0.0,
        "lift_vs_baseline": 0.0,
        "avg_post2pm_abs_pct": 0.0,
        "dir_hit_rate": 0.0,
    }
    if sel.empty:
        return out
    er = float(sel[event_col].mean())
    out["event_rate"] = er
    out["lift_vs_baseline"] = _safe_div(er, out["baseline_event_rate"])
    out["avg_post2pm_abs_pct"] = float(sel["post2pm_abs_pct"].mean())
    nz = sel[sel[direction_col] != 0]
    if not nz.empty:
        out["dir_hit_rate"] = float((nz[direction_col] == nz["post2pm_sign"]).mean())
    return out


def run() -> Dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        placeholders = ",".join(["?"] * len(SYMBOLS))
        q1 = f"""
        SELECT
          ts,
          CAST(ts AS DATE) AS d,
          symbol,
          median(underlying_price) AS px,
          sum(coalesce(vol, 0.0)) AS opt_vol
        FROM intraday_options_data
        WHERE source = ?
          AND symbol IN ({placeholders})
          AND underlying_price IS NOT NULL
          AND underlying_price > 0
        GROUP BY 1,2,3
        ORDER BY symbol, ts
        """
        df = con.execute(q1, [SRC_1M, *SYMBOLS]).df()
        if df.empty:
            return {"ok": False, "error": f"No rows for source={SRC_1M}"}

        df["ts"] = pd.to_datetime(df["ts"])
        df["d"] = pd.to_datetime(df["d"]).dt.date
        hm = (df["ts"].dt.hour * 60 + df["ts"].dt.minute).astype(int)
        df = df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 30)].copy()
        df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
        df["ret1_pct"] = df.groupby("symbol")["px"].pct_change().fillna(0.0) * 100.0

        # 1m day features with 2PM target.
        rows: List[Dict[str, Any]] = []
        for (sym, day), g in df.groupby(["symbol", "d"], sort=False):
            g = g.sort_values("ts").reset_index(drop=True)
            if len(g) < 120:
                continue
            p_open = _nearest_px(g, 9 * 60 + 15, 9 * 60 + 20, True)
            p_1000 = _nearest_px(g, 9 * 60 + 55, 10 * 60 + 5, False)
            p_1115 = _nearest_px(g, 11 * 60 + 10, 11 * 60 + 20, False)
            p_1300 = _nearest_px(g, 12 * 60 + 58, 13 * 60 + 2, True)
            p_1400 = _nearest_px(g, 13 * 60 + 58, 14 * 60 + 2, True)
            p_1530 = _nearest_px(g, 15 * 60 + 25, 15 * 60 + 30, False)
            if None in (p_open, p_1000, p_1115, p_1300, p_1400, p_1530):
                continue

            hm_local = (g["ts"].dt.hour * 60 + g["ts"].dt.minute).astype(int)
            pre2 = g.loc[(hm_local >= 13 * 60) & (hm_local <= 13 * 60 + 59)].copy()
            if pre2.empty:
                continue
            pre_sign = _to_sign((float(p_1400) / float(p_1300) - 1.0) * 100.0)
            nz = pre2["ret1_pct"].map(_to_sign)
            nz = nz[nz != 0]
            pre_persist = float((nz == pre_sign).mean()) if (len(nz) and pre_sign != 0) else 0.0

            morning_ret = (float(p_1000) / float(p_open) - 1.0) * 100.0
            first2h_ret = (float(p_1115) / float(p_open) - 1.0) * 100.0
            pre2pm_ret = (float(p_1400) / float(p_1300) - 1.0) * 100.0
            post2pm_ret = (float(p_1530) / float(p_1400) - 1.0) * 100.0

            rows.append(
                {
                    "symbol": sym,
                    "d": day,
                    "bars": int(len(g)),
                    "morning_ret_pct": float(morning_ret),
                    "first2h_ret_pct": float(first2h_ret),
                    "pre2pm_ret_pct": float(pre2pm_ret),
                    "post2pm_ret_pct": float(post2pm_ret),
                    "post2pm_abs_pct": float(abs(post2pm_ret)),
                    "post2pm_sign": int(_to_sign(post2pm_ret)),
                    "pre2pm_sign": int(pre_sign),
                    "pre2pm_rv": float(pre2["ret1_pct"].std(ddof=0)),
                    "pre2pm_vol": float(pre2["opt_vol"].sum()),
                    "pre2pm_persistence": float(pre_persist),
                }
            )

        day_df = pd.DataFrame(rows)
        if day_df.empty:
            return {"ok": False, "error": "No day-level sample after time-window filters."}

        # 15m derived features from 1m lane.
        f15_rows: List[Dict[str, Any]] = []
        for sym, g in df.groupby("symbol", sort=False):
            x = g.sort_values("ts").copy()
            x["slot"] = _resample_slot(x["ts"], 15)
            b = (
                x.groupby(["symbol", "slot"], as_index=False)
                .agg(
                    d=("d", "last"),
                    open=("px", "first"),
                    high=("px", "max"),
                    low=("px", "min"),
                    close=("px", "last"),
                    vol=("opt_vol", "sum"),
                )
                .sort_values("slot")
            )
            b["ret_pct"] = (b["close"] / b["open"] - 1.0) * 100.0
            b["abs_ret"] = b["ret_pct"].abs()
            for d, gd in b.groupby("d", sort=False):
                gd = gd.sort_values("slot").reset_index(drop=True)
                t1330 = gd.loc[gd["slot"].dt.hour.eq(13) & gd["slot"].dt.minute.eq(30)]
                t1345 = gd.loc[gd["slot"].dt.hour.eq(13) & gd["slot"].dt.minute.eq(45)]
                t1400 = gd.loc[gd["slot"].dt.hour.eq(14) & gd["slot"].dt.minute.eq(0)]
                if t1345.empty:
                    continue
                r1330 = float(t1330.iloc[0]["ret_pct"]) if not t1330.empty else 0.0
                r1345 = float(t1345.iloc[0]["ret_pct"])
                r1400 = float(t1400.iloc[0]["ret_pct"]) if not t1400.empty else 0.0
                day_med_vol = float(gd["vol"].median()) if len(gd) else 0.0
                v1345 = float(t1345.iloc[0]["vol"])
                vol_ratio = _safe_div(v1345, day_med_vol) if day_med_vol > 0 else 0.0
                f15_rows.append(
                    {
                        "symbol": sym,
                        "d": d,
                        "ret15_1330": r1330,
                        "ret15_1345": r1345,
                        "ret15_1400": r1400,
                        "abs15_1345": abs(r1345),
                        "vol15_ratio_1345": float(vol_ratio),
                        "push2_1330_1345": int(_to_sign(r1330) == _to_sign(r1345) and _to_sign(r1345) != 0),
                        "sign15_1345": int(_to_sign(r1345)),
                    }
                )
        f15 = pd.DataFrame(f15_rows)
        if not f15.empty:
            day_df = day_df.merge(f15, on=["symbol", "d"], how="left")

        # 60m derived features from 1m lane.
        f60_rows: List[Dict[str, Any]] = []
        for sym, g in df.groupby("symbol", sort=False):
            x = g.sort_values("ts").copy()
            x["slot"] = _resample_slot(x["ts"], 60)
            h = (
                x.groupby(["symbol", "slot"], as_index=False)
                .agg(d=("d", "last"), open=("px", "first"), close=("px", "last"), vol=("opt_vol", "sum"))
                .sort_values("slot")
            )
            h["ret_pct"] = (h["close"] / h["open"] - 1.0) * 100.0
            for d, gd in h.groupby("d", sort=False):
                gd = gd.sort_values("slot").reset_index(drop=True)
                r1115 = gd.loc[gd["slot"].dt.hour.eq(11) & gd["slot"].dt.minute.eq(15)]
                r1215 = gd.loc[gd["slot"].dt.hour.eq(12) & gd["slot"].dt.minute.eq(15)]
                r1315 = gd.loc[gd["slot"].dt.hour.eq(13) & gd["slot"].dt.minute.eq(15)]
                if r1315.empty:
                    continue
                v = {
                    "symbol": sym,
                    "d": d,
                    "ret60_1115": float(r1115.iloc[0]["ret_pct"]) if not r1115.empty else 0.0,
                    "ret60_1215": float(r1215.iloc[0]["ret_pct"]) if not r1215.empty else 0.0,
                    "ret60_1315": float(r1315.iloc[0]["ret_pct"]),
                }
                v["sign60_1315"] = int(_to_sign(v["ret60_1315"]))
                v["accel_1115_1315"] = int(
                    _to_sign(v["ret60_1115"]) == _to_sign(v["ret60_1215"]) == _to_sign(v["ret60_1315"])
                    and abs(v["ret60_1315"]) > abs(v["ret60_1215"])
                )
                f60_rows.append(v)
        f60 = pd.DataFrame(f60_rows)
        if not f60.empty:
            day_df = day_df.merge(f60, on=["symbol", "d"], how="left")

        # EOD prev-day macro context.
        q2 = f"""
        SELECT
          date AS d,
          symbol,
          median(underlying_price) AS px
        FROM options_data
        WHERE symbol IN ({placeholders})
          AND underlying_price IS NOT NULL
          AND underlying_price > 0
        GROUP BY 1,2
        ORDER BY symbol, d
        """
        eod = con.execute(q2, SYMBOLS).df()
        eod["d"] = pd.to_datetime(eod["d"]).dt.date
        eod = eod.sort_values(["symbol", "d"]).reset_index(drop=True)
        eod["ret1"] = eod.groupby("symbol")["px"].pct_change() * 100.0
        eod["ma5"] = eod.groupby("symbol")["px"].transform(lambda s: s.rolling(5, min_periods=5).mean())
        eod["ma20"] = eod.groupby("symbol")["px"].transform(lambda s: s.rolling(20, min_periods=20).mean())
        eod["trend_sign"] = np.sign(eod["ma5"] - eod["ma20"]).fillna(0).astype(int)
        eod["prev_absret"] = eod.groupby("symbol")["ret1"].shift(1).abs()
        eod["prev_trend_sign"] = eod.groupby("symbol")["trend_sign"].shift(1)
        eod_small = eod[["symbol", "d", "prev_absret", "prev_trend_sign"]].copy()
        day_df = day_df.merge(eod_small, on=["symbol", "d"], how="left")

        # Breadth / 8-stock relation by date.
        bsrc = day_df[day_df["symbol"].isin(STOCKS_8)].copy()
        idx_src = day_df[day_df["symbol"].isin(["NIFTY", "BANKNIFTY"])].copy()
        breadth_rows: List[Dict[str, Any]] = []
        for d, g in bsrc.groupby("d", sort=False):
            pre_signs = g["pre2pm_sign"].values
            pos_share = float(np.mean(pre_signs > 0)) if len(pre_signs) else 0.0
            neg_share = float(np.mean(pre_signs < 0)) if len(pre_signs) else 0.0
            consensus = max(pos_share, neg_share)
            bank = g[g["symbol"].isin(BANK_STOCKS)]["pre2pm_ret_pct"]
            nonbank = g[g["symbol"].isin(NONBANK_STOCKS)]["pre2pm_ret_pct"]
            bank_ret = float(bank.mean()) if len(bank) else 0.0
            nonbank_ret = float(nonbank.mean()) if len(nonbank) else 0.0
            breadth_rows.append(
                {
                    "d": d,
                    "breadth_consensus": float(consensus),
                    "breadth_pos_share": pos_share,
                    "breadth_neg_share": neg_share,
                    "bank_pre2pm_ret_mean": bank_ret,
                    "nonbank_pre2pm_ret_mean": nonbank_ret,
                    "bank_nonbank_divergence": float(bank_ret - nonbank_ret),
                    "bank_nonbank_sign_opp": int(_to_sign(bank_ret) != _to_sign(nonbank_ret) and _to_sign(bank_ret) != 0 and _to_sign(nonbank_ret) != 0),
                }
            )
        breadth = pd.DataFrame(breadth_rows)
        day_df = day_df.merge(breadth, on="d", how="left")

        # Targets and quantiles.
        q_post70 = float(day_df["post2pm_abs_pct"].quantile(0.70))
        q_post80 = float(day_df["post2pm_abs_pct"].quantile(0.80))
        day_df["event_post2pm_q70"] = (day_df["post2pm_abs_pct"] >= q_post70).astype(int)
        day_df["event_post2pm_q80"] = (day_df["post2pm_abs_pct"] >= q_post80).astype(int)

        q_rv80 = float(day_df["pre2pm_rv"].quantile(0.80))
        q_rv30 = float(day_df["pre2pm_rv"].quantile(0.30))
        q_preabs20 = float(day_df["pre2pm_ret_pct"].abs().quantile(0.20))
        q_prevabs30 = float(day_df["prev_absret"].dropna().quantile(0.30)) if day_df["prev_absret"].notna().any() else 0.0
        q_prevabs70 = float(day_df["prev_absret"].dropna().quantile(0.70)) if day_df["prev_absret"].notna().any() else 0.0
        q_breadth80 = float(day_df["breadth_consensus"].dropna().quantile(0.80)) if day_df["breadth_consensus"].notna().any() else 0.0
        q_div80 = float(day_df["bank_nonbank_divergence"].abs().dropna().quantile(0.80)) if day_df["bank_nonbank_divergence"].notna().any() else 0.0
        q_abs15_80 = float(day_df["abs15_1345"].dropna().quantile(0.80)) if day_df["abs15_1345"].notna().any() else 0.0
        q_ret60_30 = float(day_df["ret60_1315"].abs().dropna().quantile(0.30)) if day_df["ret60_1315"].notna().any() else 0.0

        day_df["pred_sign_pre2pm"] = day_df["pre2pm_sign"]
        day_df["pred_sign_15m1345"] = day_df["sign15_1345"].fillna(0).astype(int)
        day_df["pred_sign_60m1315"] = day_df["sign60_1315"].fillna(0).astype(int)

        signals = {
            "1m_pre2pm_rv_high_q80": (day_df["pre2pm_rv"] >= q_rv80),
            "1m_pre2pm_compression_abs_q20": (day_df["pre2pm_ret_pct"].abs() <= q_preabs20),
            "1m_pre2pm_compression_plus_rv_low": ((day_df["pre2pm_ret_pct"].abs() <= q_preabs20) & (day_df["pre2pm_rv"] <= q_rv30)),
            "15m_1345_impulse_abs_q80": (day_df["abs15_1345"] >= q_abs15_80),
            "15m_double_push_1330_1345": (day_df["push2_1330_1345"] == 1),
            "1h_1315_compression_abs_q30": (day_df["ret60_1315"].abs() <= q_ret60_30),
            "1h_accel_1115_1315": (day_df["accel_1115_1315"] == 1),
            "eod_prev_absret_low_q30": (day_df["prev_absret"] <= q_prevabs30),
            "eod_prev_absret_high_q70": (day_df["prev_absret"] >= q_prevabs70),
            "breadth_consensus_high_q80": (day_df["breadth_consensus"] >= q_breadth80),
            "bank_nonbank_divergence_abs_q80": (day_df["bank_nonbank_divergence"].abs() >= q_div80),
            "bank_nonbank_sign_opp": (day_df["bank_nonbank_sign_opp"] == 1),
            "combo_compress_breakout_2pm": ((day_df["pre2pm_ret_pct"].abs() <= q_preabs20) & (day_df["pre2pm_rv"] <= q_rv30) & (day_df["abs15_1345"] >= q_abs15_80)),
            "combo_macro_alignment": ((day_df["prev_absret"] <= q_prevabs30) & (day_df["breadth_consensus"] >= q_breadth80) & (day_df["push2_1330_1345"] == 1)),
        }

        overall_stats: Dict[str, Any] = {}
        index_df = day_df[day_df["symbol"].isin(["NIFTY", "BANKNIFTY"])].copy()
        stocks_df = day_df[day_df["symbol"].isin(STOCKS_8)].copy()
        for name, mask in signals.items():
            overall_stats[name] = {
                "all": _pattern_stats(day_df, mask, "event_post2pm_q70", "pred_sign_pre2pm"),
                "index": _pattern_stats(index_df, mask.loc[index_df.index], "event_post2pm_q70", "pred_sign_pre2pm"),
                "stocks8": _pattern_stats(stocks_df, mask.loc[stocks_df.index], "event_post2pm_q70", "pred_sign_pre2pm"),
            }

        # 8-stock -> index relation on post-2pm.
        rel_rows: List[Dict[str, Any]] = []
        idx_map = {}
        for idx in ("NIFTY", "BANKNIFTY"):
            z = day_df[day_df["symbol"] == idx][["d", "post2pm_ret_pct", "post2pm_sign", "pre2pm_ret_pct"]].copy()
            z = z.rename(
                columns={
                    "post2pm_ret_pct": f"{idx}_post2pm_ret",
                    "post2pm_sign": f"{idx}_post2pm_sign",
                    "pre2pm_ret_pct": f"{idx}_pre2pm_ret",
                }
            )
            idx_map[idx] = z

        stock_frame = day_df[day_df["symbol"].isin(STOCKS_8)][["d", "symbol", "pre2pm_ret_pct", "pre2pm_sign"]].copy()
        for idx in ("NIFTY", "BANKNIFTY"):
            m = stock_frame.merge(idx_map[idx], on="d", how="inner")
            for s, g in m.groupby("symbol", sort=False):
                if len(g) < 20:
                    continue
                corr = float(np.corrcoef(g["pre2pm_ret_pct"], g[f"{idx}_post2pm_ret"])[0, 1]) if g["pre2pm_ret_pct"].std(ddof=0) > 0 and g[f"{idx}_post2pm_ret"].std(ddof=0) > 0 else 0.0
                nz = g[g["pre2pm_sign"] != 0]
                hit = float((nz["pre2pm_sign"] == nz[f"{idx}_post2pm_sign"]).mean()) if not nz.empty else 0.0
                rel_rows.append(
                    {
                        "index": idx,
                        "stock": s,
                        "sample": int(len(g)),
                        "corr_stock_pre2pm_vs_index_post2pm": corr,
                        "sign_hit_rate": hit,
                        "leader_score": float(abs(corr) * hit),
                    }
                )
        rel = pd.DataFrame(rel_rows).sort_values(["index", "leader_score"], ascending=[True, False]) if rel_rows else pd.DataFrame()

        top_rel: Dict[str, Any] = {}
        for idx in ("NIFTY", "BANKNIFTY"):
            if rel.empty:
                top_rel[idx] = []
            else:
                top_rel[idx] = rel[rel["index"] == idx].head(5).to_dict(orient="records")

        # Missing macro-level candidates: strongest high-support patterns.
        missing_macro: List[Dict[str, Any]] = []
        for name, section in overall_stats.items():
            st = section["index"]
            if st["signals"] >= 20 and st["lift_vs_baseline"] >= 1.15:
                missing_macro.append(
                    {
                        "pattern": name,
                        "signals": st["signals"],
                        "lift_vs_baseline": st["lift_vs_baseline"],
                        "event_rate": st["event_rate"],
                        "dir_hit_rate": st["dir_hit_rate"],
                    }
                )
        missing_macro = sorted(missing_macro, key=lambda x: (x["lift_vs_baseline"], x["signals"]), reverse=True)[:10]

        out: Dict[str, Any] = {
            "ok": True,
            "generated_at": datetime.now().isoformat(),
            "mode": "macro_2pm_multiframe_deep_rerun",
            "source_1m": SRC_1M,
            "symbols": SYMBOLS,
            "coverage": {
                "one_m_rows": int(len(df)),
                "one_m_symbols": int(df["symbol"].nunique()),
                "one_m_days": int(df["d"].nunique()),
                "day_sample_rows": int(len(day_df)),
                "index_rows": int(len(index_df)),
                "stocks8_rows": int(len(stocks_df)),
            },
            "target_definition": {
                "post2pm_window": "14:00-15:30",
                "big_move_q70_abs_pct": q_post70,
                "big_move_q80_abs_pct": q_post80,
            },
            "quantiles": {
                "pre2pm_rv_q80": q_rv80,
                "pre2pm_rv_q30": q_rv30,
                "pre2pm_absret_q20": q_preabs20,
                "prev_eod_absret_q30": q_prevabs30,
                "prev_eod_absret_q70": q_prevabs70,
                "breadth_consensus_q80": q_breadth80,
                "bank_nonbank_div_abs_q80": q_div80,
                "abs15_1345_q80": q_abs15_80,
                "ret60_1315_abs_q30": q_ret60_30,
            },
            "signals_post2pm_q70": overall_stats,
            "top_stock_leaders_for_index_post2pm": top_rel,
            "missing_macro_level_candidates": missing_macro,
        }
        return out
    finally:
        con.close()


def _to_md(r: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Macro 2PM Multiframe Deep Rerun")
    lines.append("")
    lines.append(f"- Generated: {r.get('generated_at')}")
    lines.append(f"- Source 1m: {r.get('source_1m')}")
    c = dict(r.get("coverage") or {})
    lines.append(
        "- Coverage: "
        f"1m_rows={c.get('one_m_rows')} "
        f"1m_symbols={c.get('one_m_symbols')} "
        f"1m_days={c.get('one_m_days')} "
        f"day_rows={c.get('day_sample_rows')}"
    )
    t = dict(r.get("target_definition") or {})
    lines.append(
        "- Target: "
        f"window={t.get('post2pm_window')} "
        f"q70={t.get('big_move_q70_abs_pct')} "
        f"q80={t.get('big_move_q80_abs_pct')}"
    )
    lines.append("")
    lines.append("## Missing Macro Candidates (Index)")
    for x in list(r.get("missing_macro_level_candidates") or []):
        lines.append(
            f"- {x.get('pattern')}: signals={x.get('signals')} "
            f"lift={x.get('lift_vs_baseline'):.4f} "
            f"event_rate={x.get('event_rate'):.4f} "
            f"dir_hit={x.get('dir_hit_rate'):.4f}"
        )
    lines.append("")
    lines.append("## Top Leaders (Pre-2PM Stock -> Post-2PM Index)")
    top = dict(r.get("top_stock_leaders_for_index_post2pm") or {})
    for idx in ("NIFTY", "BANKNIFTY"):
        lines.append(f"- {idx}:")
        for row in list(top.get(idx) or []):
            lines.append(
                f"  {row.get('stock')} "
                f"score={row.get('leader_score'):.4f} "
                f"corr={row.get('corr_stock_pre2pm_vs_index_post2pm'):.4f} "
                f"hit={row.get('sign_hit_rate'):.4f} "
                f"n={row.get('sample')}"
            )
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"sandbox_macro_2pm_multiframe_deep_rerun_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_macro_2pm_multiframe_deep_rerun_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_macro_2pm_multiframe_deep_rerun_latest.json"
    latest_md = LOGS_DIR / "sandbox_macro_2pm_multiframe_deep_rerun_latest.md"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    out_md.write_text(_to_md(out), encoding="utf-8")
    latest_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    latest_md.write_text(_to_md(out), encoding="utf-8")
    print(f"OUT_JSON={out_json}")
    print(f"OUT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"OK={out.get('ok')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
