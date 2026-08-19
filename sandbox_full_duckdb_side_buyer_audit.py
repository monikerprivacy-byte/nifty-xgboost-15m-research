#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

import sandbox_cepe_open_bias_issue_research as open_bias
import sandbox_futures_ma_regime_research as futreg
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"

MIN_SYMBOL_DATES = 15
ENTRY_WINDOW_START = time(9, 30)
ENTRY_WINDOW_END = time(9, 32)
FAST_HORIZON_MIN = 30
TARGET_MULTS = (1.3, 1.5, 2.0)
INDEX_SET = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}

SOURCE_PRIORITY = {
    "dhan_api_1m_360d": 1,
    "dhan_api_1m_180d": 2,
    "upstox_api_1m_backfill_20260308_v2": 3,
    "upstox_api_1m": 4,
    "shadow_autobackfill_1m_start": 5,
    "HYBRID_UPSTOX_1M": 6,
    "HYBRID_MSTOCK_1M": 10,
    "LIVE_GATEWAY": 20,
}

SCENARIOS = {
    "all_usable_1m": {
        "where_sql": "lower(coalesce(source,'')) like '%1m%'",
        "note": "All usable 1m-like intraday sources, deduped by source priority.",
    },
    "dhan_only_1m": {
        "where_sql": "lower(coalesce(source,'')) like 'dhan_api_1m%'",
        "note": "Only Dhan 1m sources, used as a source-stability cross-check.",
    },
}


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _source_rank_expr(column: str = "source") -> str:
    parts = ["CASE"]
    for src, rank in SOURCE_PRIORITY.items():
        parts.append(f"WHEN {column} = '{src}' THEN {int(rank)}")
    parts.append("ELSE 99 END")
    return " ".join(parts)


def load_options_1m(where_sql: str) -> pd.DataFrame:
    rank_expr = _source_rank_expr("source")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    q = f"""
    with ranked as (
      select
        cast(ts as timestamp) as ts,
        cast(date as date) as date,
        symbol,
        option_type,
        cast(strike as double) as strike,
        cast(expiry_date as date) as expiry_date,
        cast(open as double) as open,
        cast(high as double) as high,
        cast(low as double) as low,
        cast(close as double) as close,
        cast(vol as double) as vol,
        cast(oi as double) as oi,
        cast(underlying_price as double) as underlying_price,
        source,
        {rank_expr} as src_rank
      from intraday_options_data
      where {where_sql}
        and option_type in ('CE', 'PE')
        and ts is not null
        and strike is not null
        and expiry_date is not null
        and close is not null
        and close > 0
        and high is not null
        and low is not null
        and underlying_price is not null
        and underlying_price > 0
    ),
    dedup as (
      select *
      from (
        select *,
               row_number() over (
                 partition by ts, symbol, option_type, expiry_date, strike
                 order by src_rank asc, source asc
               ) as rn
        from ranked
      )
      where rn = 1
    )
    select *
    from dedup
    order by symbol, ts, option_type, expiry_date, strike
    """
    df = con.execute(q).fetchdf()
    con.close()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    df = df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy().reset_index(drop=True)
    return df


def _first_touch_horizon(
    path: pd.DataFrame,
    *,
    entry_ts: pd.Timestamp,
    entry_px: float,
    mult: float,
    horizon_min: Optional[int],
) -> Tuple[bool, Optional[float], Optional[pd.Timestamp]]:
    if path.empty or entry_px <= 0:
        return False, None, None
    p = path.loc[path["ts"] >= entry_ts].sort_values("ts").copy()
    if horizon_min is not None:
        end_ts = entry_ts + timedelta(minutes=int(horizon_min))
        p = p.loc[p["ts"] <= end_ts].copy()
    if p.empty:
        return False, None, None
    hit = p.loc[p["high"] >= float(entry_px) * float(mult)]
    if hit.empty:
        return False, None, None
    t = pd.Timestamp(hit.iloc[0]["ts"])
    mins = float((t - entry_ts).total_seconds() / 60.0)
    return True, mins, t


def _mae_before_horizon(
    path: pd.DataFrame,
    *,
    entry_ts: pd.Timestamp,
    entry_px: float,
    until_ts: Optional[pd.Timestamp],
    horizon_min: Optional[int],
) -> Optional[float]:
    if path.empty or entry_px <= 0:
        return None
    p = path.loc[path["ts"] >= entry_ts].sort_values("ts").copy()
    if horizon_min is not None:
        end_ts = entry_ts + timedelta(minutes=int(horizon_min))
        p = p.loc[p["ts"] <= end_ts].copy()
    if until_ts is not None:
        p = p.loc[p["ts"] <= until_ts].copy()
    if p.empty:
        return None
    min_low = float(pd.to_numeric(p["low"], errors="coerce").min())
    if not np.isfinite(min_low):
        return None
    return ((min_low / float(entry_px)) - 1.0) * 100.0


def _summarize_side(df: pd.DataFrame, side: str, prefix: str) -> Dict[str, Any]:
    side = str(side).upper()
    out: Dict[str, Any] = {"samples": int(len(df))}
    for mult in TARGET_MULTS:
        tag = str(mult).replace(".", "p")
        col = f"{side.lower()}_{prefix}_hit_{tag}x"
        if col in df.columns:
            out[f"hit_rate_{tag}x"] = roundish(pd.to_numeric(df[col], errors="coerce").mean())
    tcol = f"{side.lower()}_{prefix}_minutes_to_1p5x"
    if tcol in df.columns:
        t = pd.to_numeric(df[tcol], errors="coerce").dropna()
        out["median_minutes_to_1p5x"] = float(t.median()) if not t.empty else None
    mcol = f"{side.lower()}_{prefix}_mae_before_1p5x_pct"
    if mcol in df.columns:
        m = pd.to_numeric(df[mcol], errors="coerce").dropna()
        out["mae_before_1p5x_median_pct"] = float(m.median()) if not m.empty else None
    return jsonify(out)


def _symbol_rank(df: pd.DataFrame, side: str, prefix: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sym, g in df.groupby("symbol", sort=False):
        block = _summarize_side(g, side, prefix)
        rows.append(
            {
                "symbol": str(sym),
                "samples": int(block.get("samples", 0)),
                "hit_rate_1p3x": block.get("hit_rate_1p3x"),
                "hit_rate_1p5x": block.get("hit_rate_1p5x"),
                "hit_rate_2p0x": block.get("hit_rate_2p0x"),
            }
        )
    rows = sorted(
        rows,
        key=lambda r: (
            float(r.get("hit_rate_1p5x") or 0.0),
            float(r.get("hit_rate_1p3x") or 0.0),
            float(r.get("hit_rate_2p0x") or 0.0),
            int(r.get("samples") or 0),
        ),
        reverse=True,
    )
    return jsonify(rows[:10])


def build_entry_frame(options: pd.DataFrame, day_features: pd.DataFrame) -> pd.DataFrame:
    option_groups: Dict[Tuple[str, date, str, date], pd.DataFrame] = {}
    day_groups: Dict[Tuple[str, date], pd.DataFrame] = {}
    for key, grp in options.groupby(["symbol", "date", "option_type", "expiry_date"], sort=False):
        option_groups[(str(key[0]), key[1], str(key[2]), key[3])] = grp.sort_values("ts").reset_index(drop=True)
    for key, grp in options.groupby(["symbol", "date"], sort=False):
        day_groups[(str(key[0]), key[1])] = grp.sort_values("ts").reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    event_ts_template = time(9, 31)
    for _, r in day_features.iterrows():
        sym = str(r["symbol"])
        d = r["date"]
        event_ts = pd.Timestamp.combine(pd.Timestamp(d), event_ts_template)
        ul_px = float(r["entry_underlying"]) if pd.notna(r["entry_underlying"]) else None
        if ul_px is None or not np.isfinite(ul_px):
            continue

        day_all = day_groups.get((sym, d))
        if day_all is None or day_all.empty:
            continue
        front_expiry = open_bias._best_front_expiry(day_all, d)
        if front_expiry is None:
            continue

        side_payload: Dict[str, Dict[str, Any]] = {}
        for side in ("CE", "PE"):
            side_pool = option_groups.get((sym, d, side, front_expiry))
            if side_pool is None or side_pool.empty:
                side_payload[side] = {}
                continue

            filtered = side_pool.loc[
                (side_pool["ts"].dt.hour == event_ts_template.hour)
                & (side_pool["ts"].dt.minute.between(ENTRY_WINDOW_START.minute, ENTRY_WINDOW_END.minute))
                & (pd.to_numeric(side_pool["close"], errors="coerce").between(3.0, 150.0))
                & (pd.to_numeric(side_pool["vol"], errors="coerce").fillna(0.0) >= 50.0)
            ].copy()
            if filtered.empty:
                filtered = side_pool
            opt_row = futreg._nearest_atm_row(filtered, event_ts=event_ts, fut_px=ul_px, event_day=d)
            if opt_row is None:
                side_payload[side] = {}
                continue

            strike = float(opt_row["strike"])
            path = side_pool.loc[pd.to_numeric(side_pool["strike"], errors="coerce") == strike].sort_values("ts").copy()
            entry_px = float(opt_row["close"]) if float(opt_row["close"]) > 0 else float(opt_row["open"])
            if path.empty or entry_px <= 0:
                side_payload[side] = {}
                continue

            payload: Dict[str, Any] = {
                "entry_ts": pd.Timestamp(opt_row["ts"]),
                "entry_px": entry_px,
                "strike": strike,
                "expiry_date": opt_row["expiry_date"],
                "source": str(opt_row.get("source") or ""),
            }
            for prefix, horizon in (("fast", FAST_HORIZON_MIN), ("hold", None)):
                for mult in TARGET_MULTS:
                    tag = str(mult).replace(".", "p")
                    hit, mins, hit_ts = _first_touch_horizon(
                        path,
                        entry_ts=pd.Timestamp(opt_row["ts"]),
                        entry_px=entry_px,
                        mult=mult,
                        horizon_min=horizon,
                    )
                    payload[f"{prefix}_hit_{tag}x"] = int(hit)
                    payload[f"{prefix}_minutes_to_{tag}x"] = mins
                    if mult == 1.5:
                        payload[f"{prefix}_mae_before_1p5x_pct"] = _mae_before_horizon(
                            path,
                            entry_ts=pd.Timestamp(opt_row["ts"]),
                            entry_px=entry_px,
                            until_ts=hit_ts,
                            horizon_min=horizon,
                        )
            side_payload[side] = payload

        if not side_payload.get("CE") or not side_payload.get("PE"):
            continue

        row = r.to_dict()
        for side in ("CE", "PE"):
            s = side.lower()
            row[f"{s}_source"] = side_payload[side]["source"]
            row[f"{s}_entry_px"] = side_payload[side]["entry_px"]
            row[f"{s}_strike"] = side_payload[side]["strike"]
            row[f"{s}_expiry_date"] = side_payload[side]["expiry_date"]
            for prefix in ("fast", "hold"):
                for mult in TARGET_MULTS:
                    tag = str(mult).replace(".", "p")
                    row[f"{s}_{prefix}_hit_{tag}x"] = int(side_payload[side][f"{prefix}_hit_{tag}x"])
                    row[f"{s}_{prefix}_minutes_to_{tag}x"] = side_payload[side][f"{prefix}_minutes_to_{tag}x"]
                row[f"{s}_{prefix}_mae_before_1p5x_pct"] = side_payload[side][f"{prefix}_mae_before_1p5x_pct"]
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)
    out["segment"] = np.where(out["symbol"].isin(INDEX_SET), "index", "stocks")
    return out


def analyze_frame(frame: pd.DataFrame, *, scenario_name: str, scenario_note: str, raw_options: pd.DataFrame) -> Dict[str, Any]:
    if frame.empty:
        return {"error": "empty frame"}
    dates_sorted = sorted(pd.Series(frame["date"]).drop_duplicates().tolist())
    cutoff = dates_sorted[max(0, len(dates_sorted) // 2 - 1)] if dates_sorted else None
    frame = frame.copy()
    frame["time_slice"] = np.where(pd.to_datetime(frame["date"]) <= pd.Timestamp(cutoff), "older_half", "recent_half")

    def _by_slice(prefix: str) -> Dict[str, Any]:
        return {
            "overall": {
                "ce_buyer": _summarize_side(frame, "CE", prefix),
                "pe_buyer": _summarize_side(frame, "PE", prefix),
            },
            "by_segment": {
                str(seg): {
                    "ce_buyer": _summarize_side(g, "CE", prefix),
                    "pe_buyer": _summarize_side(g, "PE", prefix),
                }
                for seg, g in frame.groupby("segment", sort=False)
            },
            "by_gap_regime": {
                str(reg): {
                    "sample": int(len(g)),
                    "ce_buyer": _summarize_side(g, "CE", prefix),
                    "pe_buyer": _summarize_side(g, "PE", prefix),
                }
                for reg, g in frame.groupby("gap_regime", sort=False)
            },
            "by_time_slice": {
                str(tslice): {
                    "ce_buyer": _summarize_side(g, "CE", prefix),
                    "pe_buyer": _summarize_side(g, "PE", prefix),
                }
                for tslice, g in frame.groupby("time_slice", sort=False)
            },
            "top_ce_symbols": _symbol_rank(frame, "CE", prefix),
            "top_pe_symbols": _symbol_rank(frame, "PE", prefix),
        }

    source_mix = {
        "raw_rows_by_source": {str(k): int(v) for k, v in raw_options["source"].value_counts().to_dict().items()},
        "ce_entry_source_mix": {str(k): int(v) for k, v in frame["ce_source"].value_counts().to_dict().items()},
        "pe_entry_source_mix": {str(k): int(v) for k, v in frame["pe_source"].value_counts().to_dict().items()},
    }

    return jsonify(
        {
            "scenario": scenario_name,
            "note": scenario_note,
            "coverage": {
                "events": int(len(frame)),
                "date_min": str(frame["date"].min()),
                "date_max": str(frame["date"].max()),
                "symbols": int(frame["symbol"].nunique()),
                "events_by_symbol": {str(k): int(v) for k, v in frame["symbol"].value_counts().to_dict().items()},
                "events_by_segment": {str(k): int(v) for k, v in frame["segment"].value_counts().to_dict().items()},
            },
            "source_mix": source_mix,
            "fast_30m": _by_slice("fast"),
            "hold_to_eod": _by_slice("hold"),
        }
    )


def compare_scenarios(results: Dict[str, Any]) -> Dict[str, Any]:
    all_block = results.get("all_usable_1m") or {}
    dhan_block = results.get("dhan_only_1m") or {}
    out: Dict[str, Any] = {}
    for horizon in ("fast_30m", "hold_to_eod"):
        out[horizon] = {
            "all_ce_1p5x": (((all_block.get(horizon) or {}).get("overall") or {}).get("ce_buyer") or {}).get("hit_rate_1p5x"),
            "all_pe_1p5x": (((all_block.get(horizon) or {}).get("overall") or {}).get("pe_buyer") or {}).get("hit_rate_1p5x"),
            "dhan_ce_1p5x": (((dhan_block.get(horizon) or {}).get("overall") or {}).get("ce_buyer") or {}).get("hit_rate_1p5x"),
            "dhan_pe_1p5x": (((dhan_block.get(horizon) or {}).get("overall") or {}).get("pe_buyer") or {}).get("hit_rate_1p5x"),
        }
    return jsonify(out)


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Full DuckDB Side-Buyer Audit")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Scope: full usable DuckDB intraday `1m` option universe with quality filters, side-buyer split, and source-stability cross-check.")
    lines.append("")
    scope = report.get("db_scope") or {}
    lines.append(f"- DB scope: `{scope}`")
    lines.append("")
    for name in ("all_usable_1m", "dhan_only_1m"):
        block = (report.get("scenario_results") or {}).get(name) or {}
        if not block:
            continue
        lines.append(f"## {name}")
        lines.append(f"- Coverage: `{block.get('coverage')}`")
        fast = ((block.get("fast_30m") or {}).get("overall") or {})
        hold = ((block.get("hold_to_eod") or {}).get("overall") or {})
        lines.append(
            f"- Overall fast `30m`: CE1.5=`{((fast.get('ce_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"PE1.5=`{((fast.get('pe_buyer') or {}).get('hit_rate_1p5x'))}`"
        )
        lines.append(
            f"- Overall hold-to-EOD: CE1.5=`{((hold.get('ce_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"PE1.5=`{((hold.get('pe_buyer') or {}).get('hit_rate_1p5x'))}`"
        )
        idx_hold = ((block.get("hold_to_eod") or {}).get("by_segment") or {}).get("index") or {}
        stk_hold = ((block.get("hold_to_eod") or {}).get("by_segment") or {}).get("stocks") or {}
        lines.append(
            f"- Hold segment split: index CE1.5=`{((idx_hold.get('ce_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"index PE1.5=`{((idx_hold.get('pe_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"| stocks CE1.5=`{((stk_hold.get('ce_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"stocks PE1.5=`{((stk_hold.get('pe_buyer') or {}).get('hit_rate_1p5x'))}`"
        )
        lines.append(f"- Top hold CE symbols: `{((block.get('hold_to_eod') or {}).get('top_ce_symbols'))}`")
        lines.append(f"- Top hold PE symbols: `{((block.get('hold_to_eod') or {}).get('top_pe_symbols'))}`")
        lines.append("")
    lines.append("## Scenario Compare")
    lines.append(f"- `{report.get('scenario_compare')}`")
    lines.append("")
    lines.append("## Verdict")
    lines.append(f"- `{report.get('verdict')}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run() -> Dict[str, Any]:
    db_scope = {
        "table": "intraday_options_data",
        "filters": {
            "option_type": ["CE", "PE"],
            "usable_sources": "1m-like only",
            "quality": {
                "close_gt": 0,
                "high_low_present": True,
                "strike_present": True,
                "expiry_present": True,
                "underlying_present_gt0": True,
            },
            "eligible_symbol_min_dates": MIN_SYMBOL_DATES,
        },
    }

    scenario_results: Dict[str, Any] = {}
    for name, cfg in SCENARIOS.items():
        options = load_options_1m(cfg["where_sql"])
        if options.empty:
            scenario_results[name] = {"error": "no options"}
            continue
        eligible = (
            options.groupby("symbol")["date"].nunique().reset_index(name="dates").loc[lambda x: x["dates"] >= MIN_SYMBOL_DATES, "symbol"].astype(str).tolist()
        )
        options = options.loc[options["symbol"].isin(eligible)].copy().reset_index(drop=True)
        panel = open_bias.build_underlying_panel(options)
        day = open_bias.build_day_features(panel)
        day = day.loc[day["symbol"].isin(eligible)].copy().reset_index(drop=True)
        frame = build_entry_frame(options, day)
        scenario_results[name] = analyze_frame(frame, scenario_name=name, scenario_note=cfg["note"], raw_options=options)
        scenario_results[name]["eligible_symbols"] = eligible

    compare = compare_scenarios(scenario_results)
    hold_cmp = compare.get("hold_to_eod") or {}
    fast_cmp = compare.get("fast_30m") or {}
    verdict = {
        "hold_to_eod": {
            "all_usable": {
                "CE_1p5x": hold_cmp.get("all_ce_1p5x"),
                "PE_1p5x": hold_cmp.get("all_pe_1p5x"),
            },
            "dhan_only": {
                "CE_1p5x": hold_cmp.get("dhan_ce_1p5x"),
                "PE_1p5x": hold_cmp.get("dhan_pe_1p5x"),
            },
            "takeaway": "PE broader than CE" if float(hold_cmp.get("all_pe_1p5x") or 0.0) > float(hold_cmp.get("all_ce_1p5x") or 0.0) else "CE not weaker than PE",
        },
        "fast_30m": {
            "all_usable": {
                "CE_1p5x": fast_cmp.get("all_ce_1p5x"),
                "PE_1p5x": fast_cmp.get("all_pe_1p5x"),
            },
            "dhan_only": {
                "CE_1p5x": fast_cmp.get("dhan_ce_1p5x"),
                "PE_1p5x": fast_cmp.get("dhan_pe_1p5x"),
            },
        },
    }
    return jsonify(
        {
            "generated_at": now_iso(),
            "task": "Full DuckDB side-buyer audit on all usable intraday 1m options data.",
            "db_scope": db_scope,
            "scenario_results": scenario_results,
            "scenario_compare": compare,
            "verdict": verdict,
        }
    )


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    ts = now_ts()
    out_json = LOGS_DIR / f"full_duckdb_side_buyer_audit_{ts}.json"
    out_md = LOGS_DIR / f"full_duckdb_side_buyer_audit_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
