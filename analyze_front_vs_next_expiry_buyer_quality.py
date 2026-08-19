#!/usr/bin/env python3
"""
Compare front vs next expiry for option-buyer quality.

Questions:
- Is next expiry better than front expiry for exact-contract buyer targets?
- Does that change after the 15th of the month or when front expiry DTE is small?
- Can next/front ATM volume migration be used as a context feature?

This is offline research only. It does not change runtime or models.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

from analyze_duckdb_stock_index_1m_relations import (
    ARTIFACTS_DIR,
    DB_PATH,
    INDEX_SYMBOL,
    INDEX_SYMBOLS,
    LOGS_DIR,
    THRESHOLDS,
    _build_contract_groups,
    _eval_window,
    _future_slice_for_minutes,
    _future_slice_next_day,
    _future_slice_same_day,
    _load_dedup_contract_rows,
    _load_live_stock_symbols,
    _median,
    _one_min_base_sql,
    _pct,
    _round_or_none,
    _safe_float,
)


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare front vs next expiry buyer quality.")
    parser.add_argument("--max-expiry-rank", type=int, default=2, help="How many expiry ranks to keep.")
    return parser.parse_args()


def _dte_bucket(dte: Optional[float]) -> str:
    value = _safe_float(dte)
    if value is None:
        return "NA"
    if value <= 3.0:
        return "LTE_3D"
    if value <= 7.0:
        return "D4_7"
    if value <= 15.0:
        return "D8_15"
    if value <= 30.0:
        return "D16_30"
    return "GT_30"


def _month_half(trade_date: Any) -> str:
    try:
        day = int(pd.Timestamp(trade_date).day)
    except Exception:
        return "NA"
    return "AFTER_15" if day > 15 else "UPTO_15"


def _expiry_bucket(rank: Any) -> str:
    value = int(rank)
    if value == 1:
        return "front"
    if value == 2:
        return "next"
    return f"rank_{value}"


def _pair_vol_bucket(ratio: Optional[float]) -> str:
    value = _safe_float(ratio)
    if value is None:
        return "NA"
    if value >= 1.0:
        return "NEXT_GE_FRONT"
    return "FRONT_GT_NEXT"


def _load_expiry_ranked_atm_pairs(con: duckdb.DuckDBPyConnection, symbols: Sequence[str], max_expiry_rank: int) -> pd.DataFrame:
    slots = ",".join(["?"] * len(symbols))
    base_sql = _one_min_base_sql(slots)
    sql = f"""
    with dedup as (
        {base_sql}
    ),
    pair_candidates as (
        select
            ts,
            trade_date,
            symbol,
            expiry_date,
            strike,
            avg(underlying_price) as underlying_price,
            sum(case when option_type='CE' then 1 else 0 end) as ce_count,
            sum(case when option_type='PE' then 1 else 0 end) as pe_count,
            max(case when option_type='CE' then close end) as ce_close,
            max(case when option_type='CE' then high end) as ce_high,
            max(case when option_type='CE' then low end) as ce_low,
            max(case when option_type='CE' then vol end) as ce_vol,
            max(case when option_type='PE' then close end) as pe_close,
            max(case when option_type='PE' then high end) as pe_high,
            max(case when option_type='PE' then low end) as pe_low,
            max(case when option_type='PE' then vol end) as pe_vol
        from dedup
        group by 1,2,3,4,5
        having sum(case when option_type='CE' then 1 else 0 end) > 0
           and sum(case when option_type='PE' then 1 else 0 end) > 0
    ),
    ranked as (
        select
            *,
            dense_rank() over (
                partition by ts, symbol
                order by expiry_date asc
            ) as expiry_rank,
            row_number() over (
                partition by ts, symbol, expiry_date
                order by abs(strike - underlying_price) asc, strike asc
            ) - 1 as atm_steps_expiry
        from pair_candidates
    )
    select
        *,
        datediff('day', trade_date, expiry_date) as dte_days
    from ranked
    where expiry_rank <= ?
      and atm_steps_expiry = 0
    order by symbol, trade_date, ts, expiry_rank
    """
    df = con.execute(sql, list(symbols) + [max_expiry_rank]).fetchdf()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _build_side_rows(pair_df: pd.DataFrame, contract_groups: Dict[Any, Any], tracked_stock_symbols: Sequence[str]) -> pd.DataFrame:
    tracked = set(tracked_stock_symbols)
    out_rows: List[Dict[str, Any]] = []
    pair_df = pair_df.sort_values(["symbol", "trade_date", "ts", "expiry_rank"]).copy()

    for row in pair_df.itertuples(index=False):
        universe = "index" if str(row.symbol) in INDEX_SYMBOLS else ("tracked_stock" if str(row.symbol) in tracked else "broad_stock")
        pair_total_vol = (_safe_float(row.ce_vol) or 0.0) + (_safe_float(row.pe_vol) or 0.0)

        for side in ("CE", "PE"):
            entry_price = _safe_float(getattr(row, f"{side.lower()}_close"))
            side_vol = _safe_float(getattr(row, f"{side.lower()}_vol"))
            contract_key = (str(row.symbol), row.expiry_date, float(row.strike), side)
            group = contract_groups.get(contract_key)
            if entry_price is None or entry_price <= 0.0 or group is None:
                continue
            idx = int(np.searchsorted(group.ts, np.datetime64(row.ts), side="left"))
            if idx >= len(group.ts) or group.ts[idx] != np.datetime64(row.ts):
                continue

            win30 = _eval_window(group, idx, entry_price, *_future_slice_for_minutes(group, idx, 30))
            same_day = _eval_window(group, idx, entry_price, *_future_slice_same_day(group, idx))
            next_day = _eval_window(group, idx, entry_price, *_future_slice_next_day(group, idx, first_hour_only=False))

            item: Dict[str, Any] = {
                "ts": row.ts,
                "trade_date": row.trade_date,
                "symbol": str(row.symbol),
                "universe": universe,
                "side": side,
                "expiry_rank": int(row.expiry_rank),
                "expiry_bucket": _expiry_bucket(int(row.expiry_rank)),
                "expiry_date": row.expiry_date,
                "strike": float(row.strike),
                "entry_price": entry_price,
                "dte_days": int(row.dte_days),
                "dte_bucket": _dte_bucket(row.dte_days),
                "month_half": _month_half(row.trade_date),
                "underlying_price": _safe_float(row.underlying_price),
                "pair_total_vol": _round_or_none(pair_total_vol),
                "side_minute_vol": _round_or_none(side_vol),
                "side_minute_vol_share_pct": _round_or_none(_pct(side_vol or 0.0, pair_total_vol)) if pair_total_vol > 0 else None,
            }
            for prefix, stats in (("win30", win30), ("same_day", same_day), ("next_day", next_day)):
                item[f"{prefix}_rows"] = int(stats["rows"])
                item[f"{prefix}_max_return_pct"] = _round_or_none(stats["max_return_pct"])
                item[f"{prefix}_mae_full_pct"] = _round_or_none(stats["mae_full_pct"])
                for threshold in THRESHOLDS:
                    key = str(threshold).replace(".", "p")
                    item[f"{prefix}_hit_{key}"] = bool(stats[f"hit_{key}"])
                    item[f"{prefix}_time_to_{key}_min"] = _round_or_none(stats[f"time_to_{key}_min"])
                    item[f"{prefix}_mae_before_{key}_pct"] = _round_or_none(stats[f"mae_before_{key}_pct"])
            out_rows.append(item)
    return pd.DataFrame(out_rows)


def _rollup(rows: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    total = int(len(rows))
    if total <= 0:
        return {
            "n": 0,
            "hit_rate_1p5x": None,
            "hit_rate_2p0x": None,
            "median_minutes_to_1p5x": None,
            "median_minutes_to_2p0x": None,
            "median_adverse_excursion_before_1p5x": None,
            "median_max_return_pct": None,
            "median_entry_price": None,
            "median_pair_total_vol": None,
        }
    hit_15 = int(rows[f"{prefix}_hit_1p5"].sum())
    hit_20 = int(rows[f"{prefix}_hit_2p0"].sum())
    return {
        "n": total,
        "hit_rate_1p5x": _round_or_none(_pct(hit_15, total)),
        "hit_rate_2p0x": _round_or_none(_pct(hit_20, total)),
        "median_minutes_to_1p5x": _round_or_none(_median(rows[f"{prefix}_time_to_1p5_min"])),
        "median_minutes_to_2p0x": _round_or_none(_median(rows[f"{prefix}_time_to_2p0_min"])),
        "median_adverse_excursion_before_1p5x": _round_or_none(_median(rows[f"{prefix}_mae_before_1p5_pct"])),
        "median_max_return_pct": _round_or_none(_median(rows[f"{prefix}_max_return_pct"])),
        "median_entry_price": _round_or_none(_median(rows["entry_price"])),
        "median_pair_total_vol": _round_or_none(_median(rows["pair_total_vol"])),
    }


def _group_rollups(df: pd.DataFrame, group_cols: Sequence[str], prefixes: Sequence[str], min_rows: int = 20) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if df.empty:
        return out
    for keys, g in df.groupby(list(group_cols), dropna=False, sort=True):
        if len(g) < min_rows:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: keys[i] for i, col in enumerate(group_cols)}
        row["n"] = int(len(g))
        for prefix in prefixes:
            summary = _rollup(g, prefix)
            for key, value in summary.items():
                if key == "n":
                    continue
                row[f"{prefix}_{key}"] = value
        out.append(row)
    return out


def _build_paired_compare(side_rows: pd.DataFrame) -> pd.DataFrame:
    if side_rows.empty:
        return pd.DataFrame()
    cols = [
        "trade_date", "ts", "symbol", "universe", "side", "expiry_rank", "expiry_bucket", "entry_price",
        "pair_total_vol", "dte_days", "dte_bucket", "month_half",
        "same_day_hit_1p5", "same_day_hit_2p0", "same_day_time_to_1p5_min", "same_day_mae_before_1p5_pct",
        "next_day_hit_1p5", "next_day_hit_2p0", "next_day_time_to_1p5_min", "next_day_mae_before_1p5_pct",
        "win30_hit_1p5", "win30_hit_2p0",
    ]
    work = side_rows[cols].copy()
    front = work[work["expiry_rank"] == 1].copy()
    next_df = work[work["expiry_rank"] == 2].copy()
    merged = front.merge(
        next_df,
        on=["trade_date", "ts", "symbol", "universe", "side", "month_half"],
        suffixes=("_front", "_next"),
        how="inner",
    )
    if merged.empty:
        return merged

    merged["front_dte_bucket"] = merged["dte_bucket_front"]
    merged["front_dte_days"] = merged["dte_days_front"]
    merged["next_to_front_entry_ratio"] = np.where(
        merged["entry_price_front"] > 0,
        merged["entry_price_next"] / merged["entry_price_front"],
        np.nan,
    )
    merged["next_to_front_pair_vol_ratio"] = np.where(
        merged["pair_total_vol_front"] > 0,
        merged["pair_total_vol_next"] / merged["pair_total_vol_front"],
        np.nan,
    )
    merged["pair_vol_bucket"] = merged["next_to_front_pair_vol_ratio"].apply(_pair_vol_bucket)
    merged["next_better_same_day_1p5"] = (
        merged["same_day_hit_1p5_next"].astype(int) > merged["same_day_hit_1p5_front"].astype(int)
    )
    merged["front_better_same_day_1p5"] = (
        merged["same_day_hit_1p5_front"].astype(int) > merged["same_day_hit_1p5_next"].astype(int)
    )
    merged["next_better_next_day_1p5"] = (
        merged["next_day_hit_1p5_next"].astype(int) > merged["next_day_hit_1p5_front"].astype(int)
    )
    merged["front_better_next_day_1p5"] = (
        merged["next_day_hit_1p5_front"].astype(int) > merged["next_day_hit_1p5_next"].astype(int)
    )
    merged["both_hit_same_day_1p5"] = merged["same_day_hit_1p5_front"] & merged["same_day_hit_1p5_next"]
    merged["both_hit_next_day_1p5"] = merged["next_day_hit_1p5_front"] & merged["next_day_hit_1p5_next"]
    return merged


def _paired_summary(df: pd.DataFrame, group_cols: Sequence[str], min_rows: int = 20) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if df.empty:
        return out
    for keys, g in df.groupby(list(group_cols), dropna=False, sort=True):
        if len(g) < min_rows:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: keys[i] for i, col in enumerate(group_cols)}
        total = int(len(g))
        row.update(
            {
                "n": total,
                "next_better_same_day_1p5_share": _round_or_none(_pct(int(g["next_better_same_day_1p5"].sum()), total)),
                "front_better_same_day_1p5_share": _round_or_none(_pct(int(g["front_better_same_day_1p5"].sum()), total)),
                "both_hit_same_day_1p5_share": _round_or_none(_pct(int(g["both_hit_same_day_1p5"].sum()), total)),
                "next_better_next_day_1p5_share": _round_or_none(_pct(int(g["next_better_next_day_1p5"].sum()), total)),
                "front_better_next_day_1p5_share": _round_or_none(_pct(int(g["front_better_next_day_1p5"].sum()), total)),
                "both_hit_next_day_1p5_share": _round_or_none(_pct(int(g["both_hit_next_day_1p5"].sum()), total)),
                "median_next_to_front_entry_ratio": _round_or_none(_median(g["next_to_front_entry_ratio"])),
                "median_next_to_front_pair_vol_ratio": _round_or_none(_median(g["next_to_front_pair_vol_ratio"])),
            }
        )
        out.append(row)
    return out


def _render_table(rows: List[Dict[str, Any]], columns: Sequence[str]) -> List[str]:
    if not rows:
        return ["- none"]
    lines: List[str] = []
    for row in rows:
        parts = [f"{col}=`{row.get(col)}`" for col in columns]
        lines.append("- " + " ".join(parts))
    return lines


def _verdict_lines(report: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    overall = {(row["universe"], row["side"], row["expiry_bucket"]): row for row in report["overall_rollups"]}

    def _hit(key: tuple[str, str, str], prefix: str) -> Optional[float]:
        row = overall.get(key)
        return _safe_float((row or {}).get(f"{prefix}_hit_rate_1p5x"))

    n_front_sd = _hit(("index", "CE", "front"), "same_day")
    n_next_sd = _hit(("index", "CE", "next"), "same_day")
    if n_front_sd is not None and n_next_sd is not None:
        lines.append(f"NIFTY CE same-day `1.5x`: front `{n_front_sd}%` vs next `{n_next_sd}%`.")
    n_front_nd = _hit(("index", "PE", "front"), "next_day")
    n_next_nd = _hit(("index", "PE", "next"), "next_day")
    if n_front_nd is not None and n_next_nd is not None:
        lines.append(f"NIFTY PE next-day `1.5x`: front `{n_front_nd}%` vs next `{n_next_nd}%`.")

    pair_lookup = {(row["universe"], row["side"]): row for row in report["paired_compare_overall"]}
    for key in [("index", "CE"), ("index", "PE"), ("tracked_stock", "CE"), ("tracked_stock", "PE")]:
        row = pair_lookup.get(key)
        if not row:
            continue
        lines.append(
            f"{key[0]} {key[1]} paired compare: next-better same-day `1.5x` `{row.get('next_better_same_day_1p5_share')}%`, "
            f"front-better `{row.get('front_better_same_day_1p5_share')}%`, median next/front entry ratio `{row.get('median_next_to_front_entry_ratio')}`."
        )
    return lines


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Front Vs Next Expiry Buyer Quality")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- DB: `{report['db_path']}`")
    lines.append(f"- Study window: `{report['study_window']['min_date']}` -> `{report['study_window']['max_date']}`")
    lines.append(f"- Symbols: `{report['coverage']['symbol_count']}`")
    lines.append(f"- ATM expiry-rank pair rows: `{report['coverage']['atm_pair_rows']}`")
    lines.append(f"- Side rows: `{report['coverage']['side_rows']}`")
    lines.append(f"- Paired front-vs-next rows: `{report['coverage']['paired_rows']}`")
    lines.append("")
    lines.append("## Main Verdict")
    lines.extend([f"- {x}" for x in report["verdict_lines"]])
    lines.append("")
    lines.append("## Overall Rollups")
    lines.extend(_render_table(
        report["overall_rollups"],
        ["universe", "side", "expiry_bucket", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x", "same_day_median_entry_price", "same_day_median_pair_total_vol"],
    ))
    lines.append("")
    lines.append("## DTE Split")
    lines.extend(_render_table(
        report["dte_rollups"],
        ["universe", "side", "expiry_bucket", "dte_bucket", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x"],
    ))
    lines.append("")
    lines.append("## Month-Half Split")
    lines.extend(_render_table(
        report["month_half_rollups"],
        ["universe", "side", "expiry_bucket", "month_half", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x"],
    ))
    lines.append("")
    lines.append("## Paired Front Vs Next")
    lines.extend(_render_table(
        report["paired_compare_overall"],
        ["universe", "side", "n", "next_better_same_day_1p5_share", "front_better_same_day_1p5_share", "next_better_next_day_1p5_share", "front_better_next_day_1p5_share", "median_next_to_front_entry_ratio", "median_next_to_front_pair_vol_ratio"],
    ))
    lines.append("")
    lines.append("## Paired DTE Split")
    lines.extend(_render_table(
        report["paired_compare_dte"],
        ["universe", "side", "front_dte_bucket", "n", "next_better_same_day_1p5_share", "front_better_same_day_1p5_share", "next_better_next_day_1p5_share", "front_better_next_day_1p5_share", "median_next_to_front_pair_vol_ratio"],
    ))
    lines.append("")
    lines.append("## Paired Volume-Migration Split")
    lines.extend(_render_table(
        report["paired_compare_volume"],
        ["universe", "side", "pair_vol_bucket", "month_half", "n", "next_better_same_day_1p5_share", "front_better_same_day_1p5_share", "next_better_next_day_1p5_share", "front_better_next_day_1p5_share"],
    ))
    lines.append("")
    lines.append("## Notes")
    for item in report["notes"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    args = _parse_args()
    tracked = _load_live_stock_symbols()
    study_symbols = [INDEX_SYMBOL] + tracked

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        dedup_df = _load_dedup_contract_rows(con, study_symbols)
        pair_df = _load_expiry_ranked_atm_pairs(con, study_symbols, max_expiry_rank=max(2, int(args.max_expiry_rank)))
    finally:
        con.close()

    if dedup_df.empty or pair_df.empty:
        raise RuntimeError("No front/next expiry ATM pair data found.")

    contract_groups = _build_contract_groups(dedup_df)
    side_rows = _build_side_rows(pair_df, contract_groups, tracked)
    paired = _build_paired_compare(side_rows)

    overall_rollups = _group_rollups(side_rows, ["universe", "side", "expiry_bucket"], ["win30", "same_day", "next_day"], min_rows=20)
    dte_rollups = _group_rollups(side_rows, ["universe", "side", "expiry_bucket", "dte_bucket"], ["same_day", "next_day"], min_rows=20)
    month_half_rollups = _group_rollups(side_rows, ["universe", "side", "expiry_bucket", "month_half"], ["same_day", "next_day"], min_rows=20)
    paired_compare_overall = _paired_summary(paired, ["universe", "side"], min_rows=20)
    paired_compare_dte = _paired_summary(paired, ["universe", "side", "front_dte_bucket"], min_rows=20)
    paired_compare_volume = _paired_summary(paired, ["universe", "side", "pair_vol_bucket", "month_half"], min_rows=20)

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(DB_PATH),
        "params": {"max_expiry_rank": int(args.max_expiry_rank)},
        "study_window": {
            "min_date": str(side_rows["trade_date"].min()),
            "max_date": str(side_rows["trade_date"].max()),
        },
        "coverage": {
            "symbol_count": int(len(sorted(set(side_rows["symbol"])))),
            "atm_pair_rows": int(len(pair_df)),
            "side_rows": int(len(side_rows)),
            "paired_rows": int(len(paired)),
        },
        "overall_rollups": overall_rollups,
        "dte_rollups": dte_rollups,
        "month_half_rollups": month_half_rollups,
        "paired_compare_overall": paired_compare_overall,
        "paired_compare_dte": paired_compare_dte,
        "paired_compare_volume": paired_compare_volume,
        "notes": [
            "This uses exact-contract `1m` DuckDB rows only, so late-March live/snapshot sessions are not included.",
            "Expiry compare is ATM common-strike pair per expiry rank (`front` vs `next`), not the model's current selected contract path.",
            "Minute `pair_total_vol` is a migration proxy, not a full-day rollover measure.",
            "Use buyer-first interpretation: `1.5x/2.0x`, time-to-hit, and MAE matter more than direction alone.",
        ],
    }
    report["verdict_lines"] = _verdict_lines(report)

    stamp = _now_ts()
    json_path = LOGS_DIR / f"front_vs_next_expiry_buyer_quality_{stamp}.json"
    md_path = LOGS_DIR / f"front_vs_next_expiry_buyer_quality_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "front_vs_next_expiry_buyer_quality_latest.json"
    latest_md = LOGS_DIR / "front_vs_next_expiry_buyer_quality_latest.md"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(_build_markdown(report), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json), "latest_md": str(latest_md)}, indent=2))


if __name__ == "__main__":
    main()
