#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOG_DIR = ROOT / "logs"

SRC_1M = "dhan_api_1m_180d"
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
INDEX_SYMBOLS = ["NIFTY", "BANKNIFTY"]


def _sign(x: float) -> int:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def _safe_div(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return float(a) / float(b)


def _to_hm(ts: pd.Series) -> pd.Series:
    return (ts.dt.hour * 60 + ts.dt.minute).astype(int)


def _px_at(g: pd.DataFrame, target_hm: int, tol_min: int = 2, last: bool = True) -> Optional[float]:
    hm = _to_hm(g["ts"])
    idx = np.where((hm >= target_hm - tol_min) & (hm <= target_hm + tol_min))[0]
    if len(idx) <= 0:
        return None
    pick = idx[-1] if last else idx[0]
    return float(g.iloc[pick]["px"])


def _load_panel_1m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    placeholders = ",".join(["?"] * len(SYMBOLS))
    q = f"""
    SELECT
      ts,
      CAST(ts AS DATE) AS d,
      symbol,
      MEDIAN(underlying_price) AS px,
      SUM(COALESCE(vol, 0.0)) AS opt_vol,
      SUM(CASE WHEN option_type = 'CE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS ce_vol,
      SUM(CASE WHEN option_type = 'PE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS pe_vol
    FROM intraday_options_data
    WHERE source = ?
      AND symbol IN ({placeholders})
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1,2,3
    ORDER BY symbol, ts
    """
    df = con.execute(q, [SRC_1M, *SYMBOLS]).df()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["d"] = pd.to_datetime(df["d"]).dt.date
    hm = _to_hm(df["ts"])
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy()


def _build_day_frame(panel: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (sym, day), g in panel.groupby(["symbol", "d"], sort=False):
        g = g.sort_values("ts").reset_index(drop=True)
        open_w = g.loc[(_to_hm(g["ts"]) >= 9 * 60 + 15) & (_to_hm(g["ts"]) <= 9 * 60 + 29)].copy()
        confirm_w = g.loc[(_to_hm(g["ts"]) >= 9 * 60 + 30) & (_to_hm(g["ts"]) <= 9 * 60 + 45)].copy()
        if len(open_w) < 10 or confirm_w.empty:
            continue

        p_open = float(open_w.iloc[0]["px"])
        p_929 = float(open_w.iloc[-1]["px"])
        if p_open <= 0 or p_929 <= 0:
            continue

        p_1100 = _px_at(g, 11 * 60, tol_min=2, last=True)
        p_1400 = _px_at(g, 14 * 60, tol_min=2, last=True)
        p_close = _px_at(g, 15 * 60 + 29, tol_min=2, last=True)
        if None in (p_1100, p_1400, p_close):
            continue

        open_hi = float(open_w["px"].max())
        open_lo = float(open_w["px"].min())
        open_ret = (p_929 / p_open - 1.0) * 100.0
        open_range = (open_hi - open_lo) / p_open * 100.0
        open_eff = abs(open_ret) / max(1e-9, open_range)

        open_min_ret = (open_w["px"] / open_w["px"].shift(1) - 1.0).dropna() * 100.0
        open_min_sign = open_min_ret.map(_sign)
        nz = open_min_sign[open_min_sign != 0]
        if len(nz) <= 1:
            flip_rate = 1.0
        else:
            flips = int((nz.iloc[1:].to_numpy() != nz.iloc[:-1].to_numpy()).sum())
            flip_rate = _safe_div(flips, len(nz) - 1)

        ce = float(open_w["ce_vol"].sum())
        pe = float(open_w["pe_vol"].sum())
        tv = float(open_w["opt_vol"].sum())
        open_imb_abs = abs((ce - pe) / (ce + pe + 1.0))

        break_side = 0
        break_hm: Optional[str] = None
        for _, r in confirm_w.iterrows():
            px = float(r["px"])
            if px > open_hi:
                break_side = 1
                break_hm = pd.to_datetime(r["ts"]).strftime("%H:%M")
                break
            if px < open_lo:
                break_side = -1
                break_hm = pd.to_datetime(r["ts"]).strftime("%H:%M")
                break

        ret_1100 = (float(p_1100) / p_929 - 1.0) * 100.0
        ret_1400 = (float(p_1400) / p_929 - 1.0) * 100.0
        ret_close = (float(p_close) / p_929 - 1.0) * 100.0

        rows.append(
            {
                "symbol": sym,
                "d": day,
                "open_ret_pct": float(open_ret),
                "open_abs_pct": float(abs(open_ret)),
                "open_range_pct": float(open_range),
                "open_efficiency": float(open_eff),
                "open_flip_rate": float(flip_rate),
                "open_opt_vol": float(tv),
                "open_imb_abs": float(open_imb_abs),
                "sign_open": int(_sign(open_ret)),
                "break_side": int(break_side),
                "break_time_hm": break_hm,
                "ret_0930_1100_pct": float(ret_1100),
                "ret_0930_1400_pct": float(ret_1400),
                "ret_0930_close_pct": float(ret_close),
                "sign_1100": int(_sign(ret_1100)),
                "sign_1400": int(_sign(ret_1400)),
                "sign_close": int(_sign(ret_close)),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["symbol", "d"]).reset_index(drop=True)
    return out


def _with_rolling_thresholds(day_df: pd.DataFrame) -> pd.DataFrame:
    x = day_df.copy().sort_values(["symbol", "d"]).reset_index(drop=True)
    x["open_abs_q70"] = x.groupby("symbol")["open_abs_pct"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70)
    )
    x["open_flip_q30"] = x.groupby("symbol")["open_flip_rate"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.30)
    )
    x["open_range_q70"] = x.groupby("symbol")["open_range_pct"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70)
    )
    return x


def _rule_masks(df: pd.DataFrame) -> Dict[str, pd.Series]:
    break_any = df["break_side"] != 0
    high_abs = df["open_abs_pct"] >= df["open_abs_q70"]
    low_flip = df["open_flip_rate"] <= df["open_flip_q30"]
    high_range = df["open_range_pct"] >= df["open_range_q70"]
    return {
        "open_sign_high_abs": high_abs,
        "break_any": break_any,
        "break_high_abs": break_any & high_abs,
        "break_high_abs_lowflip": break_any & high_abs & low_flip,
        "break_high_abs_lowflip_highrange": break_any & high_abs & low_flip & high_range,
    }


def _rule_pred_side(df: pd.DataFrame, rule_name: str) -> pd.Series:
    if rule_name == "open_sign_high_abs":
        return df["sign_open"]
    return df["break_side"]


def _eval_scope(df_scope: pd.DataFrame) -> Dict[str, Any]:
    if df_scope.empty:
        return {"rows": 0}

    rules = _rule_masks(df_scope)
    target_abs = pd.to_numeric(df_scope["ret_0930_1400_pct"], errors="coerce").abs()
    thr_q60 = float(target_abs.quantile(0.60))
    base_event = float((target_abs >= thr_q60).mean())

    rule_stats: Dict[str, Any] = {}
    for rule_name, raw_mask in rules.items():
        mask = raw_mask.fillna(False)
        n = int(mask.sum())
        if n <= 0:
            rule_stats[rule_name] = {"signals": 0}
            continue

        pred = _rule_pred_side(df_scope, rule_name)
        sel = df_scope.loc[mask].copy()
        pred_sel = pred.loc[mask]

        dir_hit_1100 = float((pred_sel == sel["sign_1100"]).mean())
        dir_hit_1400 = float((pred_sel == sel["sign_1400"]).mean())
        dir_hit_close = float((pred_sel == sel["sign_close"]).mean())
        ev = float((sel["ret_0930_1400_pct"].abs() >= thr_q60).mean())

        rule_stats[rule_name] = {
            "signals": n,
            "signal_rate": _safe_div(n, len(df_scope)),
            "dir_hit_1100": dir_hit_1100,
            "dir_hit_1400": dir_hit_1400,
            "dir_hit_close": dir_hit_close,
            "avg_abs_ret_0930_1400_pct": float(sel["ret_0930_1400_pct"].abs().mean()),
            "q60_event_rate_1400": ev,
            "q60_event_lift_1400": _safe_div(ev, base_event),
        }

    # Prefer strict denoise rules first; fallback to broader rules only if support is too low.
    preferred = [
        "break_high_abs_lowflip_highrange",
        "break_high_abs_lowflip",
        "break_high_abs",
        "break_any",
        "open_sign_high_abs",
    ]
    best_name: Optional[str] = None
    best_score = -1.0
    for rule_name in preferred:
        st = rule_stats.get(rule_name, {})
        sig = int(st.get("signals", 0))
        if sig < 8:
            continue
        score = float(st.get("dir_hit_1400", 0.0)) * float(st.get("q60_event_lift_1400", 0.0))
        if score > best_score:
            best_name = rule_name
            best_score = score

    return {
        "rows": int(len(df_scope)),
        "days": int(df_scope["d"].nunique()),
        "symbols": int(df_scope["symbol"].nunique()),
        "q60_abs_ret_0930_1400_pct": float(thr_q60),
        "baseline_q60_event_rate": float(base_event),
        "rules": rule_stats,
        "selected_rule": best_name,
        "selected_rule_score": float(best_score) if best_name else None,
    }


def _selected_tracking(df_scope: pd.DataFrame, selected_rule: Optional[str], tail_rows: int = 24) -> List[Dict[str, Any]]:
    if df_scope.empty or not selected_rule:
        return []
    mask = _rule_masks(df_scope).get(selected_rule, pd.Series(False, index=df_scope.index)).fillna(False)
    pred = _rule_pred_side(df_scope, selected_rule)

    t = df_scope.copy()
    t["selected_signal"] = mask
    t["raw_break_label"] = t["break_side"].map({1: "UP", -1: "DOWN", 0: "NONE"})
    t["pred_side"] = np.where(mask, pred, 0).astype(int)
    t["pred_side_label"] = t["pred_side"].map({1: "UP", -1: "DOWN", 0: "NONE"})
    t["hit_1400"] = np.where(
        t["selected_signal"],
        t["pred_side"] == t["sign_1400"],
        np.nan,
    )
    t["hit_close"] = np.where(
        t["selected_signal"],
        t["pred_side"] == t["sign_close"],
        np.nan,
    )

    cols = [
        "d",
        "symbol",
        "open_ret_pct",
        "open_abs_pct",
        "open_flip_rate",
        "break_side",
        "break_time_hm",
        "open_abs_q70",
        "open_flip_q30",
        "raw_break_label",
        "selected_signal",
        "pred_side_label",
        "ret_0930_1100_pct",
        "ret_0930_1400_pct",
        "ret_0930_close_pct",
        "hit_1400",
        "hit_close",
    ]
    t = t.sort_values(["d", "symbol"]).tail(tail_rows)[cols]
    return json.loads(t.to_json(orient="records", date_format="iso"))


def _to_num(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _normalize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize(v) for v in obj]
    return _to_num(obj)


def _md_rule_block(scope: str, sec: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    out.append(f"## {scope}")
    out.append(f"- Rows: `{sec.get('rows', 0)}` | Days: `{sec.get('days', 0)}` | Symbols: `{sec.get('symbols', 0)}`")
    out.append(f"- Baseline q60 abs(09:30->14:00): `{_to_num(sec.get('q60_abs_ret_0930_1400_pct'))}`%")
    out.append(f"- Baseline event rate: `{_to_num(sec.get('baseline_q60_event_rate'))}`")
    out.append(f"- Selected rule: `{sec.get('selected_rule')}`")
    out.append("")
    out.append("Rule stats:")
    for rn, st in (sec.get("rules", {}) or {}).items():
        if int(st.get("signals", 0)) <= 0:
            out.append(f"- `{rn}`: no signals")
            continue
        out.append(
            f"- `{rn}`: signals={st.get('signals')} | dir_hit_14:00={_to_num(st.get('dir_hit_1400'))} | "
            f"dir_hit_close={_to_num(st.get('dir_hit_close'))} | "
            f"q60_lift_14:00={_to_num(st.get('q60_event_lift_1400'))} | "
            f"avg_abs_14:00={_to_num(st.get('avg_abs_ret_0930_1400_pct'))}%"
        )
    out.append("")
    return out


def _build_markdown(report: Dict[str, Any]) -> str:
    md: List[str] = []
    md.append("# 09:15-09:30 Momentum Capture Tracker")
    md.append("")
    md.append(f"- Generated at: `{report.get('generated_at')}`")
    md.append(f"- DB: `{report.get('db_path')}`")
    md.append(f"- Source: `{report.get('source_1m')}`")
    md.append("")
    cov = report.get("coverage", {})
    md.append("## Coverage")
    md.append(
        f"- 1m rows: `{cov.get('panel_rows', 0)}` | day rows: `{cov.get('day_rows', 0)}` | "
        f"days: `{cov.get('days', 0)}` | symbols: `{cov.get('symbols', 0)}`"
    )
    md.append("")
    md.append("## Capture Logic (Production-safe)")
    md.append("- Step 1 (09:30): opening momentum strength = `open_abs_pct >= open_abs_q70`.")
    md.append("- Step 2 (noise cut): opening churn must be low = `open_flip_rate <= open_flip_q30`.")
    md.append("- Step 3 (entry side): wait 09:30-09:45 first breakout of opening range high/low.")
    md.append("- Base rule: `break_high_abs_lowflip` (direction = breakout side).")
    md.append("- Stricter index rule: `break_high_abs_lowflip_highrange` (extra opening-range strength filter).")
    md.append("")

    scopes = report.get("scopes", {})
    md.extend(_md_rule_block("All Symbols", scopes.get("all", {})))
    md.extend(_md_rule_block("Index Only (NIFTY + BANKNIFTY)", scopes.get("index", {})))
    md.extend(_md_rule_block("Stocks-8 Only", scopes.get("stocks8", {})))

    md.append("## Latest Index Tracking Rows")
    latest_rows = report.get("index_tracking_tail", [])
    if not latest_rows:
        md.append("- No rows")
    else:
        show = latest_rows[-12:]
        for r in show:
            md.append(
                "- "
                + f"{r.get('d')} {r.get('symbol')} | open_ret={_to_num(r.get('open_ret_pct'))}% | "
                + f"flip={_to_num(r.get('open_flip_rate'))} | raw_break={r.get('raw_break_label')}@{r.get('break_time_hm')} | "
                + f"signal={r.get('selected_signal')} ({r.get('pred_side_label')}) | ret14={_to_num(r.get('ret_0930_1400_pct'))}% | "
                + f"hit14={r.get('hit_1400')}"
            )
    md.append("")
    return "\n".join(md) + "\n"


def run() -> Dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        panel = _load_panel_1m(con)
    finally:
        con.close()

    if panel.empty:
        return {"ok": False, "error": f"No 1m panel rows for source={SRC_1M}"}

    day = _build_day_frame(panel)
    if day.empty:
        return {"ok": False, "error": "No day rows built from 09:15-15:29 windows."}
    day = _with_rolling_thresholds(day)

    idx = day[day["symbol"].isin(INDEX_SYMBOLS)].copy()
    st8 = day[~day["symbol"].isin(INDEX_SYMBOLS)].copy()
    scopes = {
        "all": _eval_scope(day),
        "index": _eval_scope(idx),
        "stocks8": _eval_scope(st8),
    }

    idx_selected = scopes.get("index", {}).get("selected_rule")
    idx_tracking_tail = _selected_tracking(idx, idx_selected, tail_rows=32)

    report = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "db_path": str(DB_PATH),
        "source_1m": SRC_1M,
        "coverage": {
            "panel_rows": int(len(panel)),
            "day_rows": int(len(day)),
            "days": int(day["d"].nunique()),
            "symbols": int(day["symbol"].nunique()),
            "period_start": str(day["d"].min()),
            "period_end": str(day["d"].max()),
        },
        "scopes": scopes,
        "index_tracking_tail": idx_tracking_tail,
    }
    return _normalize(report)


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = run()

    json_path = LOG_DIR / f"sandbox_open_915_930_momentum_tracker_{stamp}.json"
    md_path = LOG_DIR / f"sandbox_open_915_930_momentum_tracker_{stamp}.md"
    latest_json = LOG_DIR / "sandbox_open_915_930_momentum_tracker_latest.json"
    latest_md = LOG_DIR / "sandbox_open_915_930_momentum_tracker_latest.md"

    json_txt = json.dumps(report, ensure_ascii=True, indent=2, default=str)
    md_txt = _build_markdown(report if report.get("ok") else {"generated_at": datetime.now().isoformat(), "db_path": str(DB_PATH), "source_1m": SRC_1M, "coverage": {}, "scopes": {}, "index_tracking_tail": []})

    json_path.write_text(json_txt, encoding="utf-8")
    md_path.write_text(md_txt, encoding="utf-8")
    latest_json.write_text(json_txt, encoding="utf-8")
    latest_md.write_text(md_txt, encoding="utf-8")

    print(f"REPORT_JSON={json_path}")
    print(f"REPORT_MD={md_path}")
    print(f"REPORT_JSON_LATEST={latest_json}")
    print(f"REPORT_MD_LATEST={latest_md}")
    print(f"OK={report.get('ok')}")


if __name__ == "__main__":
    main()
