#!/usr/bin/env python3
"""
Research stock option buyer behavior under same-day gap regimes.

Focus:
- whether stock gap up / gap down helps fast or carry windows
- whether stock-vs-NIFTY gap relation matters
- whether side-specific hit-density clustering is concentrated in certain regimes
- how to convert descriptive findings into live-usable roadmap without label leakage
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import duckdb
from utils.duckdb_readonly import open_read_connection

from analyze_stock_intent_gap_long_horizon import (
    ARTIFACTS_DIR,
    DEFAULT_SNAPSHOT_PATHS,
    INDEX_SYMBOL,
    IST,
    LOGS_DIR,
    ROOT,
    _build_rows,
    _build_snapshot_state,
    _corr,
    _mean,
    _median,
    _next_trading_day_map,
    _normalize_paths,
    _now_ist,
    _round_or_none,
    _rollup,
    _wanted_dates,
)


DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
GAP_FLAT_THRESHOLD_PCT = 0.75
GAP_STRONG_THRESHOLD_PCT = 1.5
MORNING_OPEN_MIN = time(9, 0)
MORNING_OPEN_MAX = time(9, 45)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze stock gap regimes and hit-density clustering.")
    parser.add_argument(
        "--snapshot-paths",
        default=",".join(str(p) for p in DEFAULT_SNAPSHOT_PATHS),
        help="Comma-separated snapshot JSONL paths.",
    )
    parser.add_argument("--include-dates", default="", help="Optional comma-separated session dates.")
    parser.add_argument("--min-date", default="", help="Optional inclusive minimum date.")
    parser.add_argument("--max-date", default="", help="Optional inclusive maximum date.")
    return parser.parse_args()


def _percentile(values: Iterable[Optional[float]], pct: float) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None)
    if not nums:
        return None
    if len(nums) == 1:
        return nums[0]
    pct = max(0.0, min(1.0, float(pct)))
    pos = pct * (len(nums) - 1)
    low = int(pos)
    high = min(len(nums) - 1, low + 1)
    frac = pos - low
    return float(nums[low] * (1.0 - frac) + nums[high] * frac)


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if out != out:
        return None
    return float(out)


def _gap_regime(gap_pct: Optional[float]) -> str:
    if gap_pct is None:
        return "gap_unknown"
    if gap_pct >= GAP_FLAT_THRESHOLD_PCT:
        return "gap_up"
    if gap_pct <= -GAP_FLAT_THRESHOLD_PCT:
        return "gap_down"
    return "flat_gap"


def _gap_strength(gap_pct: Optional[float]) -> str:
    if gap_pct is None:
        return "unknown"
    mag = abs(float(gap_pct))
    if mag < GAP_FLAT_THRESHOLD_PCT:
        return "flat"
    if mag < GAP_STRONG_THRESHOLD_PCT:
        return "mild"
    return "strong"


def _gap_side(regime: str) -> Optional[str]:
    if regime == "gap_up":
        return "CE"
    if regime == "gap_down":
        return "PE"
    return None


def _load_gap_context(session_dates: List[str], symbols: List[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    context: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not DB_PATH.exists():
        return context
    with open_read_connection(DB_PATH, context="analyze_stock_gap_hit_density_regimes._load_gap_context") as con:
        for symbol in symbols:
            for session_date in session_dates:
                prev_row = con.execute(
                    """
                    with prev_day as (
                      select max(date) as prev_date
                      from options_data
                      where symbol = ? and date < cast(? as date)
                    )
                    select
                      prev_day.prev_date,
                      (
                        select avg(underlying_price)
                        from options_data o
                        where o.symbol = ? and o.date = prev_day.prev_date
                      ) as prev_close
                    from prev_day
                    """,
                    [symbol, session_date, symbol],
                ).fetchone()
                prev_date = str(prev_row[0]) if prev_row and prev_row[0] is not None else ""
                prev_close = _safe_float(prev_row[1]) if prev_row else None
                open_row = con.execute(
                    """
                    select underlying_price, ts
                    from intraday_options_data
                    where symbol = ?
                      and date = cast(? as date)
                      and cast(ts as time) between ? and ?
                      and underlying_price is not null
                    order by ts
                    limit 1
                    """,
                    [symbol, session_date, MORNING_OPEN_MIN, MORNING_OPEN_MAX],
                ).fetchone()
                if open_row is None:
                    open_row = con.execute(
                        """
                        select underlying_price, ts
                        from intraday_options_data
                        where symbol = ? and date = cast(? as date) and underlying_price is not null
                        order by ts
                        limit 1
                        """,
                        [symbol, session_date],
                    ).fetchone()
                open_price = _safe_float(open_row[0]) if open_row else None
                open_ts = str(open_row[1]) if open_row and open_row[1] is not None else ""
                gap_pct = None
                if prev_close is not None and prev_close > 0.0 and open_price is not None:
                    gap_pct = ((float(open_price) / float(prev_close)) - 1.0) * 100.0
                context[(session_date, symbol)] = {
                    "prev_close": prev_close,
                    "prev_date": prev_date,
                    "open_price": open_price,
                    "open_ts": open_ts,
                    "gap_pct": _round_or_none(gap_pct),
                    "gap_regime": _gap_regime(gap_pct),
                    "gap_strength": _gap_strength(gap_pct),
                }
    return context


def _augment_rows(rows: List[Dict[str, Any]], gap_context: Dict[Tuple[str, str], Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    counts: Dict[Tuple[str, str, str], Dict[str, float]] = defaultdict(
        lambda: {
            "rows": 0.0,
            "hits_30m": 0.0,
            "hits_carry": 0.0,
            "hits_any": 0.0,
        }
    )

    for row in rows:
        key = (str(row.get("session_date") or ""), str(row.get("symbol") or ""), str(row.get("selected_side") or ""))
        counts[key]["rows"] += 1.0
        hit_30 = bool(row.get("hit_1p5x_30m"))
        hit_carry = bool(row.get("hit_1p5x_post30_same_day") or row.get("hit_1p5x_next_day_full"))
        counts[key]["hits_30m"] += 1.0 if hit_30 else 0.0
        counts[key]["hits_carry"] += 1.0 if hit_carry else 0.0
        counts[key]["hits_any"] += 1.0 if (hit_30 or hit_carry) else 0.0

    group_fast_densities: List[float] = []
    group_carry_densities: List[float] = []
    for bucket in counts.values():
        n = float(bucket["rows"])
        if n >= 3.0:
            group_fast_densities.append(bucket["hits_30m"] / n)
            group_carry_densities.append(bucket["hits_carry"] / n)

    fast_q75 = _percentile(group_fast_densities, 0.75)
    carry_q75 = _percentile(group_carry_densities, 0.75)

    augmented: List[Dict[str, Any]] = []
    for base in rows:
        row = dict(base)
        session_date = str(row.get("session_date") or "")
        symbol = str(row.get("symbol") or "")
        selected_side = str(row.get("selected_side") or "")
        stock_ctx = gap_context.get((session_date, symbol), {})
        nifty_ctx = gap_context.get((session_date, INDEX_SYMBOL), {})

        group = counts[(session_date, symbol, selected_side)]
        n = int(group["rows"])
        hit_30 = 1.0 if bool(row.get("hit_1p5x_30m")) else 0.0
        hit_carry = 1.0 if bool(row.get("hit_1p5x_post30_same_day") or row.get("hit_1p5x_next_day_full")) else 0.0

        fast_density = (group["hits_30m"] / group["rows"]) if group["rows"] > 0.0 else None
        carry_density = (group["hits_carry"] / group["rows"]) if group["rows"] > 0.0 else None
        any_density = (group["hits_any"] / group["rows"]) if group["rows"] > 0.0 else None
        loo_fast_density = ((group["hits_30m"] - hit_30) / (group["rows"] - 1.0)) if group["rows"] > 1.0 else None
        loo_carry_density = ((group["hits_carry"] - hit_carry) / (group["rows"] - 1.0)) if group["rows"] > 1.0 else None

        stock_gap_pct = _safe_float(stock_ctx.get("gap_pct"))
        stock_gap_regime = str(stock_ctx.get("gap_regime") or "gap_unknown")
        nifty_gap_pct = _safe_float(nifty_ctx.get("gap_pct"))
        nifty_gap_regime = str(nifty_ctx.get("gap_regime") or "gap_unknown")
        stock_gap_side = _gap_side(stock_gap_regime)
        nifty_gap_side = _gap_side(nifty_gap_regime)

        row.update(
            {
                "stock_prev_close": stock_ctx.get("prev_close"),
                "stock_prev_date": stock_ctx.get("prev_date"),
                "stock_open_price": stock_ctx.get("open_price"),
                "stock_gap_pct": stock_gap_pct,
                "stock_gap_regime": stock_gap_regime,
                "stock_gap_strength": stock_ctx.get("gap_strength"),
                "nifty_gap_pct": nifty_gap_pct,
                "nifty_gap_regime": nifty_gap_regime,
                "nifty_gap_strength": nifty_ctx.get("gap_strength"),
                "gap_aligned_selected_side": bool(stock_gap_side and selected_side == stock_gap_side),
                "gap_counter_selected_side": bool(stock_gap_side and selected_side != stock_gap_side),
                "stock_gap_same_as_nifty": bool(stock_gap_side and nifty_gap_side and stock_gap_side == nifty_gap_side),
                "stock_gap_opposite_nifty": bool(stock_gap_side and nifty_gap_side and stock_gap_side != nifty_gap_side),
                "selected_side_matches_nifty_gap": bool(nifty_gap_side and selected_side == nifty_gap_side),
                "selected_side_opposes_nifty_gap": bool(nifty_gap_side and selected_side != nifty_gap_side),
                "symbol_side_group_rows": n,
                "symbol_side_fast_density": _round_or_none(fast_density),
                "symbol_side_carry_density": _round_or_none(carry_density),
                "symbol_side_any_density": _round_or_none(any_density),
                "loo_fast_density": _round_or_none(loo_fast_density),
                "loo_carry_density": _round_or_none(loo_carry_density),
                "fast_density_hi": bool(fast_q75 is not None and fast_density is not None and n >= 3 and fast_density >= fast_q75),
                "carry_density_hi": bool(carry_q75 is not None and carry_density is not None and n >= 3 and carry_density >= carry_q75),
            }
        )
        augmented.append(row)

    density_meta = {
        "group_count": int(len(counts)),
        "fast_q75": _round_or_none(fast_q75),
        "carry_q75": _round_or_none(carry_q75),
        "eligible_group_count": int(sum(1 for bucket in counts.values() if int(bucket["rows"]) >= 3)),
    }
    return augmented, density_meta


def _screen_rollups(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}

    def _add(name: str, subset: List[Dict[str, Any]]) -> None:
        if len(subset) >= 10:
            out[name] = _rollup(subset)

    _add("gap_down_all", [row for row in rows if row.get("stock_gap_regime") == "gap_down"])
    _add("flat_gap_all", [row for row in rows if row.get("stock_gap_regime") == "flat_gap"])
    _add("gap_up_all", [row for row in rows if row.get("stock_gap_regime") == "gap_up"])
    _add("gap_down_pe", [row for row in rows if row.get("stock_gap_regime") == "gap_down" and row.get("selected_side") == "PE"])
    _add("gap_down_ce", [row for row in rows if row.get("stock_gap_regime") == "gap_down" and row.get("selected_side") == "CE"])
    _add("gap_up_ce", [row for row in rows if row.get("stock_gap_regime") == "gap_up" and row.get("selected_side") == "CE"])
    _add("gap_up_pe", [row for row in rows if row.get("stock_gap_regime") == "gap_up" and row.get("selected_side") == "PE"])
    _add("gap_aligned", [row for row in rows if bool(row.get("gap_aligned_selected_side"))])
    _add("gap_counter", [row for row in rows if bool(row.get("gap_counter_selected_side"))])
    _add("gap_same_as_nifty", [row for row in rows if bool(row.get("stock_gap_same_as_nifty"))])
    _add("gap_opposite_nifty", [row for row in rows if bool(row.get("stock_gap_opposite_nifty"))])
    _add("nifty_gap_down_day", [row for row in rows if row.get("nifty_gap_regime") == "gap_down"])
    _add("selected_side_matches_nifty_gap", [row for row in rows if bool(row.get("selected_side_matches_nifty_gap"))])
    _add("selected_side_opposes_nifty_gap", [row for row in rows if bool(row.get("selected_side_opposes_nifty_gap"))])
    _add("carry_density_hi", [row for row in rows if bool(row.get("carry_density_hi"))])
    _add("fast_density_hi", [row for row in rows if bool(row.get("fast_density_hi"))])
    _add(
        "gap_down_against_step_le_1",
        [
            row
            for row in rows
            if row.get("stock_gap_regime") == "gap_down"
            and bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
        ],
    )
    _add(
        "gap_down_against_step_le_1_pe",
        [
            row
            for row in rows
            if row.get("stock_gap_regime") == "gap_down"
            and row.get("selected_side") == "PE"
            and bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
        ],
    )
    _add(
        "gap_down_against_step_le_1_pe_raw_gap_widening_pos",
        [
            row
            for row in rows
            if row.get("stock_gap_regime") == "gap_down"
            and row.get("selected_side") == "PE"
            and bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
            and row.get("selected_raw_edge_change") is not None
            and float(row["selected_raw_edge_change"]) > 0.0
        ],
    )
    _add(
        "gap_down_against_step_le_1_pe_carry_density_hi",
        [
            row
            for row in rows
            if row.get("stock_gap_regime") == "gap_down"
            and row.get("selected_side") == "PE"
            and bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
            and bool(row.get("carry_density_hi"))
        ],
    )
    _add(
        "gap_up_ce_step_le_1",
        [
            row
            for row in rows
            if row.get("stock_gap_regime") == "gap_up"
            and row.get("selected_side") == "CE"
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
        ],
    )
    _add(
        "gap_up_ce_step_le_1_fast_density_hi",
        [
            row
            for row in rows
            if row.get("stock_gap_regime") == "gap_up"
            and row.get("selected_side") == "CE"
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
            and bool(row.get("fast_density_hi"))
        ],
    )
    _add(
        "gap_down_pe_selected_side_opposes_nifty_gap",
        [
            row
            for row in rows
            if row.get("stock_gap_regime") == "gap_down"
            and row.get("selected_side") == "PE"
            and bool(row.get("selected_side_opposes_nifty_gap"))
        ],
    )
    return out


def _correlations(rows: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    next_ready = [row for row in rows if bool(row.get("next_day_ready"))]
    return {
        "stock_gap_pct_vs_hit_1p5x_30m": _round_or_none(
            _corr([row.get("stock_gap_pct") for row in rows], [1.0 if bool(row.get("hit_1p5x_30m")) else 0.0 for row in rows])
        ),
        "stock_gap_pct_vs_hit_1p5x_post30_same_day": _round_or_none(
            _corr(
                [row.get("stock_gap_pct") for row in rows],
                [1.0 if bool(row.get("hit_1p5x_post30_same_day")) else 0.0 for row in rows],
            )
        ),
        "stock_gap_pct_vs_hit_1p5x_next_day_full": _round_or_none(
            _corr(
                [row.get("stock_gap_pct") for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
        "selected_gap_aligned_vs_hit_1p5x_post30_same_day": _round_or_none(
            _corr(
                [1.0 if bool(row.get("gap_aligned_selected_side")) else 0.0 for row in rows],
                [1.0 if bool(row.get("hit_1p5x_post30_same_day")) else 0.0 for row in rows],
            )
        ),
        "selected_gap_aligned_vs_hit_1p5x_next_day_full": _round_or_none(
            _corr(
                [1.0 if bool(row.get("gap_aligned_selected_side")) else 0.0 for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
        "stock_gap_opposite_nifty_vs_hit_1p5x_next_day_full": _round_or_none(
            _corr(
                [1.0 if bool(row.get("stock_gap_opposite_nifty")) else 0.0 for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
        "loo_fast_density_vs_hit_1p5x_30m": _round_or_none(
            _corr([row.get("loo_fast_density") for row in rows], [1.0 if bool(row.get("hit_1p5x_30m")) else 0.0 for row in rows])
        ),
        "loo_carry_density_vs_hit_1p5x_post30_same_day": _round_or_none(
            _corr(
                [row.get("loo_carry_density") for row in rows],
                [1.0 if bool(row.get("hit_1p5x_post30_same_day")) else 0.0 for row in rows],
            )
        ),
        "loo_carry_density_vs_hit_1p5x_next_day_full": _round_or_none(
            _corr(
                [row.get("loo_carry_density") for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
    }


def _session_gap_summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_date[str(row.get("session_date") or "")].append(row)
    for session_date in sorted(by_date):
        bucket = by_date[session_date]
        out.append(
            {
                "session_date": session_date,
                "rows": int(len(bucket)),
                "nifty_gap_pct": _round_or_none(_mean(row.get("nifty_gap_pct") for row in bucket)),
                "nifty_gap_regime": str(next((row.get("nifty_gap_regime") for row in bucket if row.get("nifty_gap_regime")), "gap_unknown")),
                "stock_gap_up_rows": int(sum(1 for row in bucket if row.get("stock_gap_regime") == "gap_up")),
                "stock_gap_down_rows": int(sum(1 for row in bucket if row.get("stock_gap_regime") == "gap_down")),
                "flat_gap_rows": int(sum(1 for row in bucket if row.get("stock_gap_regime") == "flat_gap")),
                "selected_pe_share": _round_or_none(sum(1 for row in bucket if row.get("selected_side") == "PE") / max(1, len(bucket))),
                "hit_rate_1p5x_30m": _round_or_none(sum(1 for row in bucket if bool(row.get("hit_1p5x_30m"))) / max(1, len(bucket))),
                "hit_rate_1p5x_post30_same_day": _round_or_none(sum(1 for row in bucket if bool(row.get("hit_1p5x_post30_same_day"))) / max(1, len(bucket))),
                "next_day_ready_rows": int(sum(1 for row in bucket if bool(row.get("next_day_ready")))),
                "hit_rate_1p5x_next_day_full": _round_or_none(
                    sum(1 for row in bucket if bool(row.get("next_day_ready")) and bool(row.get("hit_1p5x_next_day_full")))
                    / max(1, sum(1 for row in bucket if bool(row.get("next_day_ready"))))
                )
                if any(bool(row.get("next_day_ready")) for row in bucket)
                else None,
            }
        )
    return out


def _markdown_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stock Gap + Hit Density Regime Research")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- Session dates: `{', '.join(payload.get('session_dates') or [])}`")
    lines.append(f"- Row sample: `{payload.get('rows_count')}`")
    lines.append(
        f"- Gap thresholds: flat `<{GAP_FLAT_THRESHOLD_PCT}%`, strong `>={GAP_STRONG_THRESHOLD_PCT}%`"
    )
    lines.append("")
    lines.append("## Density Meta")
    lines.append("")
    density_meta = payload.get("density_meta") or {}
    lines.append(
        f"- side-group eligible=`{density_meta.get('eligible_group_count')}` "
        f"fast_q75=`{density_meta.get('fast_q75')}` carry_q75=`{density_meta.get('carry_q75')}`"
    )
    lines.append("")
    lines.append("## Session Gap Summary")
    lines.append("")
    for row in payload.get("session_gap_summary") or []:
        lines.append(
            f"- `{row.get('session_date')}` nifty_gap=`{row.get('nifty_gap_pct')}` "
            f"regime=`{row.get('nifty_gap_regime')}` stock_gap_up_rows=`{row.get('stock_gap_up_rows')}` "
            f"stock_gap_down_rows=`{row.get('stock_gap_down_rows')}` post30_1.5x=`{row.get('hit_rate_1p5x_post30_same_day')}` "
            f"next_day_full_1.5x=`{row.get('hit_rate_1p5x_next_day_full')}`"
        )
    lines.append("")
    lines.append("## Correlations")
    lines.append("")
    for key, value in list((payload.get("correlations") or {}).items()):
        lines.append(f"- `{key}` = `{value}`")
    lines.append("")
    lines.append("## Screens")
    lines.append("")
    for key, row in list((payload.get("screen_rollups") or {}).items()):
        lines.append(
            f"- `{key}`: rows=`{row.get('rows')}` 30m_1.5x=`{row.get('hit_rate_1p5x_30m')}` "
            f"post30_same_day_1.5x=`{row.get('hit_rate_1p5x_post30_same_day')}` "
            f"next_day_full_1.5x=`{row.get('hit_rate_1p5x_next_day_full')}` "
            f"late_or_next_rescue_1.5x=`{row.get('late_or_next_rescue_rate_1p5x_after_miss30')}`"
        )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_analysis(snapshot_paths: List[Path], include_dates: List[str], min_date: str, max_date: str) -> Dict[str, Any]:
    target_dates = _wanted_dates(snapshot_paths, include_dates, min_date, max_date)
    minute_state, contract_paths = _build_snapshot_state(snapshot_paths, target_dates)
    next_day_map = _next_trading_day_map(target_dates)
    rows = _build_rows(minute_state, contract_paths, next_day_map)
    symbols = sorted({str(row.get("symbol") or "") for row in rows} | {INDEX_SYMBOL})
    gap_context = _load_gap_context(target_dates, symbols)
    augmented_rows, density_meta = _augment_rows(rows, gap_context)

    payload: Dict[str, Any] = {
        "generated_at": _now_ist().isoformat(),
        "snapshot_paths": [str(path.resolve()) for path in snapshot_paths if path.exists()],
        "db_path": str(DB_PATH.resolve()) if DB_PATH.exists() else str(DB_PATH),
        "session_dates": target_dates,
        "rows_count": int(len(augmented_rows)),
        "gap_thresholds": {
            "flat_lt_abs_pct": GAP_FLAT_THRESHOLD_PCT,
            "strong_ge_abs_pct": GAP_STRONG_THRESHOLD_PCT,
        },
        "overall": _rollup(augmented_rows),
        "density_meta": density_meta,
        "session_gap_summary": _session_gap_summary(augmented_rows),
        "screen_rollups": _screen_rollups(augmented_rows),
        "correlations": _correlations(augmented_rows),
    }
    return payload


def main() -> None:
    args = _parse_args()
    snapshot_paths = _normalize_paths(args.snapshot_paths)
    include_dates = [x.strip() for x in str(args.include_dates or "").split(",") if x.strip()]
    payload = run_analysis(snapshot_paths, include_dates, str(args.min_date or "").strip(), str(args.max_date or "").strip())

    stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"stock_gap_hit_density_regimes_{stamp}.json"
    md_path = LOGS_DIR / f"stock_gap_hit_density_regimes_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "stock_gap_hit_density_regimes_latest.json"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_report(payload), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json)}, indent=2))


if __name__ == "__main__":
    main()
