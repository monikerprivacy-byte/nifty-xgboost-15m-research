#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from sandbox_contract_1p3_1p5_2x_findings_research import (
    DB_PATH,
    INDEX_SET,
    _add_breadth,
    _build_day_features,
    _load_contract_panel,
    _load_prev_eod,
    _load_underlying_panel,
)


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
SRC = "dhan_api_1m_180d"
HORIZONS_MIN = [5, 10, 15, 30, 60]


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v) or np.isinf(v):
            return None
        return round(float(v), d)
    return v


def _jsonify(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _jsonify(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_jsonify(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return _round(float(o), 6)
    if isinstance(o, (datetime, pd.Timestamp)):
        return o.isoformat()
    if pd.isna(o):
        return None
    return o


def _safe_ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _segment(sym: str) -> str:
    return "index" if str(sym).upper().strip() in INDEX_SET else "stocks8"


def _first_notnull(s: pd.Series) -> Optional[float]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.iloc[0]) if not s.empty else None


def _load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        panel = _load_underlying_panel(con)
        opt = _load_contract_panel(con)
        prev = _load_prev_eod(con)
    finally:
        con.close()
    return panel, opt, prev


def _build_underlying_breakout_events(panel: pd.DataFrame, prev: pd.DataFrame) -> pd.DataFrame:
    day = _build_day_features(panel)
    if day.empty:
        return day
    day = day.merge(prev, on=["symbol", "d"], how="left")
    day = _add_breadth(day)
    day["segment"] = day["symbol"].apply(_segment)
    ev = day.loc[pd.to_numeric(day["break_side"], errors="coerce").fillna(0).astype(int) != 0].copy()
    return ev.reset_index(drop=True)


def _underlying_horizon_stats(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    by_sd = {k: g.sort_values("ts").reset_index(drop=True) for k, g in panel.groupby(["symbol", "d"], sort=False)}
    for _, e in events.iterrows():
        sym, d = str(e["symbol"]), e["d"]
        g = by_sd.get((sym, d))
        if g is None or g.empty:
            continue
        break_ts = pd.to_datetime(e["break_ts"])
        break_px = _round(e["break_px"], 8)
        break_side = int(e["break_side"])
        if break_ts is None or break_px is None or break_side == 0:
            continue
        p = g.loc[g["ts"] >= break_ts].copy()
        if p.empty:
            continue
        out: Dict[str, Any] = {
            "symbol": sym,
            "d": d,
            "segment": str(e["segment"]),
            "break_ts": break_ts,
            "break_side": break_side,
            "break_px": float(break_px),
            "reentry_1015": int(pd.to_numeric(pd.Series([e.get("reentry_1015")]), errors="coerce").fillna(0).iloc[0]),
            "open_abs_pct": _round(e.get("open_abs_pct"), 6),
            "open_vol_ratio20": _round(e.get("open_vol_ratio20"), 6),
            "accel_1h": int(pd.to_numeric(pd.Series([e.get("accel_1h")]), errors="coerce").fillna(0).iloc[0]),
        }
        for h in HORIZONS_MIN:
            t = break_ts + timedelta(minutes=int(h))
            sub = p.loc[p["ts"] <= t].copy()
            if sub.empty:
                out[f"ret_{h}m_pct"] = None
                out[f"persist_{h}m"] = None
                out[f"worst_dir_{h}m_pct"] = None
                continue
            px_h = _first_notnull(sub["px"].tail(1))
            dir_ret = None if (px_h is None or break_px == 0) else float(break_side * ((float(px_h) / float(break_px) - 1.0) * 100.0))
            # Worst directional move inside horizon: side-adjusted drawdown from break.
            min_dir = None
            if break_side > 0:
                lo = _first_notnull(pd.Series([pd.to_numeric(sub["px"], errors="coerce").min()]))
                if lo is not None and break_px != 0:
                    min_dir = float(((float(lo) / float(break_px)) - 1.0) * 100.0)
            else:
                hi = _first_notnull(pd.Series([pd.to_numeric(sub["px"], errors="coerce").max()]))
                if hi is not None and break_px != 0:
                    min_dir = float((1.0 - (float(hi) / float(break_px))) * 100.0)
            out[f"ret_{h}m_pct"] = dir_ret
            out[f"persist_{h}m"] = int(dir_ret > 0) if dir_ret is not None else None
            out[f"worst_dir_{h}m_pct"] = min_dir
        rows.append(out)
    return pd.DataFrame(rows)


def _front_expiry(opt: pd.DataFrame) -> pd.DataFrame:
    return opt.groupby(["symbol", "d"], as_index=False)["expiry_date"].min().rename(columns={"expiry_date": "front_expiry"})


def _nearest_row_at_or_after(g: pd.DataFrame, ts: pd.Timestamp) -> Optional[pd.Series]:
    s = g.loc[g["ts"] >= ts].sort_values("ts")
    if s.empty:
        return None
    return s.iloc[0]


def _closest_atm_contract(contract_slice: pd.DataFrame, ul: float) -> Optional[pd.Series]:
    if contract_slice.empty:
        return None
    x = contract_slice.copy()
    x["dist"] = (pd.to_numeric(x["strike"], errors="coerce") - float(ul)).abs()
    x = x.sort_values(["dist", "ts", "strike"])
    if x.empty:
        return None
    return x.iloc[0]


def _contract_horizon_stats(opt: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    fex = _front_expiry(opt)
    x = opt.merge(fex, on=["symbol", "d"], how="inner")
    x = x.loc[x["expiry_date"] == x["front_expiry"]].copy()
    rows: List[Dict[str, Any]] = []

    # Group cache to keep it fast.
    by_sd = {k: g.sort_values("ts").reset_index(drop=True) for k, g in x.groupby(["symbol", "d"], sort=False)}
    by_contract: Dict[Tuple[str, Any, Any, str, float], pd.DataFrame] = {
        k: g.sort_values("ts").reset_index(drop=True)
        for k, g in x.groupby(["symbol", "d", "expiry_date", "option_type", "strike"], sort=False)
    }

    for _, e in events.iterrows():
        sym, d = str(e["symbol"]), e["d"]
        g = by_sd.get((sym, d))
        if g is None or g.empty:
            continue
        break_ts = pd.to_datetime(e["break_ts"])
        break_side = int(e["break_side"])
        if break_ts is None or break_side == 0:
            continue
        side = "CE" if break_side > 0 else "PE"

        # Candidate rows around breakout timestamp (+0/+1 min window).
        cand = g.loc[(g["option_type"] == side) & (g["ts"] >= break_ts) & (g["ts"] <= (break_ts + timedelta(minutes=1)))].copy()
        if cand.empty:
            # fallback to first available after break.
            cand = g.loc[(g["option_type"] == side) & (g["ts"] >= break_ts)].copy()
        if cand.empty:
            continue

        ul = _first_notnull(cand["ul_px"])
        if ul is None:
            ul = _round(e.get("break_px"), 8)
        if ul is None:
            continue
        pick = _closest_atm_contract(cand, float(ul))
        if pick is None:
            continue

        entry_ts = pd.to_datetime(pick["ts"])
        expiry = pick["expiry_date"]
        strike = float(pick["strike"])
        key = (sym, d, expiry, side, strike)
        path = by_contract.get(key)
        if path is None or path.empty:
            continue
        p = path.loc[path["ts"] >= entry_ts].copy()
        if p.empty:
            continue
        entry_px = _first_notnull(pd.Series([pick["close_px"]]))
        if entry_px is None or entry_px <= 0:
            continue

        out: Dict[str, Any] = {
            "symbol": sym,
            "d": d,
            "segment": str(e["segment"]),
            "break_ts": break_ts,
            "entry_ts": entry_ts,
            "option_type": side,
            "strike": strike,
            "entry_px": float(entry_px),
            "reentry_1015": int(pd.to_numeric(pd.Series([e.get("reentry_1015")]), errors="coerce").fillna(0).iloc[0]),
            "open_abs_pct": _round(e.get("open_abs_pct"), 6),
            "open_vol_ratio20": _round(e.get("open_vol_ratio20"), 6),
            "accel_1h": int(pd.to_numeric(pd.Series([e.get("accel_1h")]), errors="coerce").fillna(0).iloc[0]),
        }
        for h in HORIZONS_MIN:
            t = entry_ts + timedelta(minutes=int(h))
            sub = p.loc[p["ts"] <= t].copy()
            if sub.empty:
                out[f"ret_{h}m_pct"] = None
                out[f"persist_{h}m"] = None
                out[f"worst_{h}m_pct"] = None
                out[f"best_{h}m_pct"] = None
                continue
            c = _first_notnull(sub["close_px"].tail(1))
            hi = _first_notnull(pd.Series([pd.to_numeric(sub["high_px"], errors="coerce").max()]))
            lo = _first_notnull(pd.Series([pd.to_numeric(sub["low_px"], errors="coerce").min()]))
            ret = None if c is None else ((float(c) / float(entry_px) - 1.0) * 100.0)
            best = None if hi is None else ((float(hi) / float(entry_px) - 1.0) * 100.0)
            worst = None if lo is None else ((float(lo) / float(entry_px) - 1.0) * 100.0)
            out[f"ret_{h}m_pct"] = ret
            out[f"persist_{h}m"] = int(ret > 0) if ret is not None else None
            out[f"best_{h}m_pct"] = best
            out[f"worst_{h}m_pct"] = worst
        rows.append(out)
    return pd.DataFrame(rows)


def _summary_block(df: pd.DataFrame, label: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"label": label, "by_segment": {}}
    if df.empty:
        return out
    for seg, g in df.groupby("segment", sort=False):
        row: Dict[str, Any] = {"sample": int(len(g))}
        for h in HORIZONS_MIN:
            pr = pd.to_numeric(g[f"persist_{h}m"], errors="coerce").dropna()
            rt = pd.to_numeric(g[f"ret_{h}m_pct"], errors="coerce").dropna()
            row[f"persist_{h}m_rate"] = float(pr.mean()) if not pr.empty else None
            row[f"ret_{h}m_median"] = float(rt.median()) if not rt.empty else None
            row[f"ret_{h}m_p25"] = float(rt.quantile(0.25)) if not rt.empty else None
            row[f"ret_{h}m_p75"] = float(rt.quantile(0.75)) if not rt.empty else None
        # False-break proxy: starts good in 5m but turns negative by 15m.
        r5 = pd.to_numeric(g["ret_5m_pct"], errors="coerce")
        r15 = pd.to_numeric(g["ret_15m_pct"], errors="coerce")
        val = ((r5 > 0) & (r15 < 0))
        row["early_flip_5_to_15_rate"] = float(val.mean()) if len(val) else None
        row["reentry_1015_rate"] = float(pd.to_numeric(g["reentry_1015"], errors="coerce").fillna(0).mean())
        row["accel_1h_rate"] = float(pd.to_numeric(g["accel_1h"], errors="coerce").fillna(0).mean())
        row["open_abs_median"] = float(pd.to_numeric(g["open_abs_pct"], errors="coerce").median())
        row["open_vol_ratio20_median"] = float(pd.to_numeric(g["open_vol_ratio20"], errors="coerce").median())
        out["by_segment"][str(seg)] = _jsonify(row)

    # Relative deltas (stocks - index).
    s = out["by_segment"].get("stocks8")
    i = out["by_segment"].get("index")
    if s and i:
        delta: Dict[str, Any] = {}
        for h in HORIZONS_MIN:
            k = f"persist_{h}m_rate"
            if s.get(k) is not None and i.get(k) is not None:
                delta[k] = float(s.get(k) - i.get(k))
            k2 = f"ret_{h}m_median"
            if s.get(k2) is not None and i.get(k2) is not None:
                delta[k2] = float(s.get(k2) - i.get(k2))
        if s.get("early_flip_5_to_15_rate") is not None and i.get("early_flip_5_to_15_rate") is not None:
            delta["early_flip_5_to_15_rate"] = float(s["early_flip_5_to_15_rate"] - i["early_flip_5_to_15_rate"])
        out["stocks_minus_index_delta"] = _jsonify(delta)
    return _jsonify(out)


def _hold_sensitivity(contract_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Proxy sensitivity at minute granularity:
    if stock persistence decays faster than index between 10m and 15m,
    lower stock hold is justified.
    """
    out: Dict[str, Any] = {}
    if contract_df.empty:
        return out
    for seg, g in contract_df.groupby("segment", sort=False):
        p10 = float(pd.to_numeric(g["persist_10m"], errors="coerce").dropna().mean())
        p15 = float(pd.to_numeric(g["persist_15m"], errors="coerce").dropna().mean())
        p30 = float(pd.to_numeric(g["persist_30m"], errors="coerce").dropna().mean())
        decay_10_15 = p10 - p15
        decay_15_30 = p15 - p30
        out[str(seg)] = {
            "persist_10m": p10,
            "persist_15m": p15,
            "persist_30m": p30,
            "decay_10_to_15": decay_10_15,
            "decay_15_to_30": decay_15_30,
        }
    if "stocks8" in out and "index" in out:
        out["stocks_vs_index"] = {
            "decay_10_to_15_delta": float(out["stocks8"]["decay_10_to_15"] - out["index"]["decay_10_to_15"]),
            "decay_15_to_30_delta": float(out["stocks8"]["decay_15_to_30"] - out["index"]["decay_15_to_30"]),
            "interpretation": (
                "stocks_decay_faster_between_10_15m"
                if out["stocks8"]["decay_10_to_15"] > out["index"]["decay_10_to_15"]
                else "index_decay_faster_or_equal_between_10_15m"
            ),
        }
    return _jsonify(out)


def _exit_timing_tradeoff(contract_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Proxy tradeoff for earlier exit window:
    - lost_if_exit_early: early window negative/flat but later positive (winner miss risk)
    - saved_if_exit_early: early window negative/flat and later still negative/flat (loss control benefit)
    """
    out: Dict[str, Any] = {}
    if contract_df.empty:
        return out
    for seg, g in contract_df.groupby("segment", sort=False):
        r10 = pd.to_numeric(g["ret_10m_pct"], errors="coerce")
        r15 = pd.to_numeric(g["ret_15m_pct"], errors="coerce")
        r30 = pd.to_numeric(g["ret_30m_pct"], errors="coerce")
        lost_10_15 = ((r10 <= 0) & (r15 > 0)).mean()
        saved_10_15 = ((r10 <= 0) & (r15 <= 0)).mean()
        lost_15_30 = ((r15 <= 0) & (r30 > 0)).mean()
        saved_15_30 = ((r15 <= 0) & (r30 <= 0)).mean()
        out[str(seg)] = {
            "sample": int(len(g)),
            "lost_if_exit_10m_vs_wait_15m": float(lost_10_15),
            "saved_if_exit_10m_vs_wait_15m": float(saved_10_15),
            "net_10m_exit_edge": float(saved_10_15 - lost_10_15),
            "lost_if_exit_15m_vs_wait_30m": float(lost_15_30),
            "saved_if_exit_15m_vs_wait_30m": float(saved_15_30),
            "net_15m_exit_edge": float(saved_15_30 - lost_15_30),
        }
    if "stocks8" in out and "index" in out:
        out["stocks_minus_index"] = {
            "net_10m_exit_edge_delta": float(out["stocks8"]["net_10m_exit_edge"] - out["index"]["net_10m_exit_edge"]),
            "net_15m_exit_edge_delta": float(out["stocks8"]["net_15m_exit_edge"] - out["index"]["net_15m_exit_edge"]),
        }
    return _jsonify(out)


def run() -> Dict[str, Any]:
    panel, opt, prev = _load_data()
    if panel.empty or opt.empty:
        return {"ok": False, "error": "missing panel/contract data"}
    events = _build_underlying_breakout_events(panel, prev)
    if events.empty:
        return {"ok": False, "error": "no breakout events"}
    u = _underlying_horizon_stats(panel, events)
    c = _contract_horizon_stats(opt, events)
    if u.empty or c.empty:
        return {"ok": False, "error": "no horizon stats generated"}
    out = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "index vs stocks trend-hold sensitivity research",
        "source": SRC,
        "coverage": {
            "period_start": str(events["d"].min()),
            "period_end": str(events["d"].max()),
            "days": int(events["d"].nunique()),
            "symbols": int(events["symbol"].nunique()),
            "breakout_events": int(len(events)),
            "underlying_event_rows": int(len(u)),
            "contract_event_rows": int(len(c)),
        },
        "underlying_summary": _summary_block(u, "underlying_breakout_persistence"),
        "contract_summary": _summary_block(c, "directional_atm_contract_persistence"),
        "hold_sensitivity_proxy": _hold_sensitivity(c),
        "exit_timing_tradeoff_proxy": _exit_timing_tradeoff(c),
    }
    return _jsonify(out)


def _to_md(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        return f"# Index vs Stocks Trend-Hold Research\n\n- Failed\n- error: `{r.get('error')}`\n"
    lines: List[str] = []
    lines.append("# Index vs Stocks Trend-Hold Research")
    lines.append("")
    lines.append(f"- Generated: `{r.get('generated_at')}`")
    lines.append(f"- Source: `{r.get('source')}`")
    lines.append(f"- Coverage: `{r.get('coverage')}`")
    lines.append("")
    u = r.get("underlying_summary", {})
    c = r.get("contract_summary", {})
    hs = r.get("hold_sensitivity_proxy", {})
    tr = r.get("exit_timing_tradeoff_proxy", {})
    lines.append("## Underlying Persistence")
    lines.append(f"- `{u.get('by_segment')}`")
    if u.get("stocks_minus_index_delta"):
        lines.append(f"- stocks-minus-index delta: `{u.get('stocks_minus_index_delta')}`")
    lines.append("")
    lines.append("## Contract Persistence (Directional ATM-near)")
    lines.append(f"- `{c.get('by_segment')}`")
    if c.get("stocks_minus_index_delta"):
        lines.append(f"- stocks-minus-index delta: `{c.get('stocks_minus_index_delta')}`")
    lines.append("")
    lines.append("## Hold Sensitivity Proxy")
    lines.append(f"- `{hs}`")
    lines.append("")
    lines.append("## Exit Timing Tradeoff Proxy")
    lines.append(f"- `{tr}`")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    r = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_index_vs_stocks_trendhold_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_index_vs_stocks_trendhold_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_index_vs_stocks_trendhold_research_latest.json"
    latest_md = LOG_DIR / "sandbox_index_vs_stocks_trendhold_research_latest.md"
    out_json.write_text(json.dumps(r, ensure_ascii=True, indent=2), encoding="utf-8")
    out_md.write_text(_to_md(r), encoding="utf-8")
    latest_json.write_text(json.dumps(r, ensure_ascii=True, indent=2), encoding="utf-8")
    latest_md.write_text(_to_md(r), encoding="utf-8")
    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"OK={r.get('ok')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
