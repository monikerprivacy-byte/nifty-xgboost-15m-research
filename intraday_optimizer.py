"""
intraday_optimizer.py
Intraday 5m/1m optimizer for fast-move option setups.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import duckdb
import numpy as np
import pandas as pd

from settings import (
    CUSTOM_SYMBOL_UNIVERSE,
    DB_PATH,
    SYMBOL_UNIVERSE_MODE,
    INTRADAY_TABLE_NAME,
)


INTRADAY_TABLE = INTRADAY_TABLE_NAME


def _configured_symbol_set() -> set[str]:
    mode = str(SYMBOL_UNIVERSE_MODE or "").strip().upper()
    custom = {
        str(s).strip().upper()
        for s in (CUSTOM_SYMBOL_UNIVERSE or [])
        if str(s).strip()
    }
    if mode == "CUSTOM_LIST" and custom:
        return custom
    return set()


ALLOWED_SYMBOLS = _configured_symbol_set()


@dataclass
class OptimizeResult:
    best_config: Dict
    best_metrics: Dict
    tested: int
    rows_scanned: int
    bar_minutes: int


class IntradayOptimizer:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.models_dir = Path(__file__).resolve().parent / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.best_config_path = self.models_dir / "intraday_optimizer_config.json"
        self.read_only_mode = False
        self.lock_message: Optional[str] = None
        self.intraday_table_available = False
        self._initialize_storage()

    @staticmethod
    def _is_lock_error(err: Exception) -> bool:
        s = str(err).lower()
        return (
            "could not set lock on file" in s
            or "conflicting lock is held" in s
            or "database is locked" in s
            or "same database file with a different configuration" in s
            or "can't open a connection to same database file" in s
        )

    @staticmethod
    def _is_missing_table_error(err: Exception, table_name: str) -> bool:
        s = str(err).lower()
        return (table_name.lower() in s) and ("does not exist" in s)

    def _connect_read(self):
        # Keep one mode per process; if lock appears later, switch process to read-only mode.
        if self.read_only_mode:
            return duckdb.connect(self.db_path, read_only=True)
        try:
            return duckdb.connect(self.db_path)
        except Exception as e:
            if self._is_lock_error(e):
                self.read_only_mode = True
                self.lock_message = str(e)
                return duckdb.connect(self.db_path, read_only=True)
            raise

    def _connect_rw(self):
        if self.read_only_mode:
            raise RuntimeError(
                "Database is in read-only mode because another process holds a write lock. "
                "Stop the other process and retry."
            )
        return duckdb.connect(self.db_path)

    def _table_exists(self, table_name: str) -> bool:
        conn = None
        try:
            conn = duckdb.connect(self.db_path, read_only=True)
            exists = conn.execute(
                """
                SELECT COUNT(*) FROM information_schema.tables
                WHERE lower(table_schema) = 'main' AND lower(table_name) = lower(?)
                """,
                [table_name],
            ).fetchone()[0]
            return bool(exists and int(exists) > 0)
        except Exception:
            return False
        finally:
            if conn is not None:
                conn.close()

    def _initialize_storage(self) -> None:
        try:
            self._ensure_table()
            self.intraday_table_available = True
        except Exception as e:
            if self._is_lock_error(e):
                self.read_only_mode = True
                self.lock_message = str(e)
                self.intraday_table_available = self._table_exists(INTRADAY_TABLE)
            else:
                raise

    def _ensure_table(self) -> None:
        conn = self._connect_rw()
        try:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {INTRADAY_TABLE} (
                    ts TIMESTAMP,
                    date DATE,
                    symbol VARCHAR,
                    strike DOUBLE,
                    option_type VARCHAR,
                    expiry_date DATE,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    vol DOUBLE,
                    oi DOUBLE,
                    underlying_price DOUBLE,
                    source VARCHAR,
                    PRIMARY KEY (ts, symbol, strike, option_type, expiry_date)
                )
                """
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_intraday_core ON {INTRADAY_TABLE} (symbol, option_type, expiry_date, ts)"
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_intraday_date ON {INTRADAY_TABLE} (date)"
            )
        finally:
            conn.close()

    @staticmethod
    def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        mapping = {
            "timestamp": "ts",
            "datetime": "ts",
            "time": "ts",
            "tradetime": "ts",
            "trade_time": "ts",
            "date": "date",
            "symbol": "symbol",
            "ticker": "symbol",
            "tckrsymb": "symbol",
            "strike": "strike",
            "strkpric": "strike",
            "option_type": "option_type",
            "optntp": "option_type",
            "type": "option_type",
            "expiry": "expiry_date",
            "expiry_date": "expiry_date",
            "xprydt": "expiry_date",
            "open": "open",
            "opnpric": "open",
            "high": "high",
            "hghpric": "high",
            "low": "low",
            "lwpric": "low",
            "close": "close",
            "clspric": "close",
            "volume": "vol",
            "vol": "vol",
            "ttltradgvol": "vol",
            "oi": "oi",
            "open_interest": "oi",
            "opnintrst": "oi",
            "underlying": "underlying_price",
            "underlying_price": "underlying_price",
            "undrlygpric": "underlying_price",
        }

        norm = {c: c.strip().lower() for c in df.columns}
        df = df.rename(columns=norm)

        rename_map = {}
        for c in df.columns:
            if c in mapping:
                rename_map[c] = mapping[c]
        df = df.rename(columns=rename_map)

        required = [
            "ts",
            "symbol",
            "strike",
            "option_type",
            "expiry_date",
            "open",
            "high",
            "low",
            "close",
            "vol",
            "oi",
            "underlying_price",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required intraday columns: {missing}")

        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
        df["date"] = pd.to_datetime(df.get("date", df["ts"].dt.date), errors="coerce").dt.date
        df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce").dt.date
        df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
        df["option_type"] = df["option_type"].astype(str).str.strip().str.upper()

        for c in ["strike", "open", "high", "low", "close", "vol", "oi", "underlying_price"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        if "source" not in df.columns:
            df["source"] = "manual_upload"

        df = df[
            [
                "ts",
                "date",
                "symbol",
                "strike",
                "option_type",
                "expiry_date",
                "open",
                "high",
                "low",
                "close",
                "vol",
                "oi",
                "underlying_price",
                "source",
            ]
        ].dropna(subset=["ts", "symbol", "strike", "option_type", "expiry_date", "close"])

        if ALLOWED_SYMBOLS:
            df = df[df["symbol"].isin(ALLOWED_SYMBOLS)]
        df = df[df["option_type"].isin(["CE", "PE"])]
        df = df[(df["close"] > 1.0) & (df["underlying_price"] > 0)]
        df = df[(df["high"] > df["low"]) & (df["high"] > 0) & (df["low"] > 0)]
        return df

    def insert_intraday_df(self, df: pd.DataFrame) -> Dict:
        if self.read_only_mode:
            return {
                "success": False,
                "error": "Database lock active: read-only mode enabled. Stop the lock-holder process to upload intraday CSV.",
                "rows": 0,
            }

        if not self.intraday_table_available:
            self._ensure_table()
            self.intraday_table_available = True

        clean = self._standardize_columns(df)
        if clean.empty:
            return {"success": False, "error": "No valid rows after cleaning", "rows": 0}

        conn = self._connect_rw()
        try:
            conn.register("_intraday_df", clean)
            conn.execute(
                f"""
                INSERT OR REPLACE INTO {INTRADAY_TABLE}
                SELECT * FROM _intraday_df
                """
            )
            conn.unregister("_intraday_df")

            total = conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0]
            minmax = conn.execute(f"SELECT MIN(ts), MAX(ts) FROM {INTRADAY_TABLE}").fetchone()
        finally:
            conn.close()

        return {
            "success": True,
            "rows": int(len(clean)),
            "total_rows": int(total),
            "min_ts": str(minmax[0]) if minmax and minmax[0] else None,
            "max_ts": str(minmax[1]) if minmax and minmax[1] else None,
        }

    def _load_base_frame(self, lookback_days: int = 120) -> pd.DataFrame:
        if not self.intraday_table_available:
            return pd.DataFrame()

        conn = self._connect_read()
        q = f"""
        WITH base AS (
            SELECT
                ts,
                date,
                symbol,
                strike,
                option_type,
                expiry_date,
                open,
                high,
                low,
                close,
                vol,
                oi,
                underlying_price,
                date_diff('day', date, expiry_date) AS dte_days,
                date_diff('day', expiry_date, date) AS post_exp_days,
                ABS(strike - underlying_price) / (underlying_price + 1e-9) AS moneyness_dist,
                LAG(close) OVER (PARTITION BY symbol, strike, option_type, expiry_date, date ORDER BY ts) AS prev_close,
                LAG(underlying_price) OVER (PARTITION BY symbol, strike, option_type, expiry_date, date ORDER BY ts) AS prev_underlying
            FROM {INTRADAY_TABLE}
            WHERE date >= CURRENT_DATE - INTERVAL '{int(lookback_days)} days'
        )
        SELECT * FROM base
        WHERE close > 1
        """
        try:
            pdf = conn.execute(q).fetchdf()
        except Exception as e:
            if self._is_missing_table_error(e, INTRADAY_TABLE):
                self.intraday_table_available = False
                return pd.DataFrame()
            raise
        finally:
            conn.close()
        if pdf.empty:
            return pdf

        pdf = pdf.sort_values(["symbol", "strike", "option_type", "expiry_date", "date", "ts"]).reset_index(drop=True)

        grp = ["symbol", "strike", "option_type", "expiry_date", "date"]
        pdf["opt_ret"] = np.where(pdf["prev_close"] > 0, (pdf["close"] / pdf["prev_close"] - 1.0) * 100.0, np.nan)
        pdf["und_ret"] = np.where(pdf["prev_underlying"] > 0, (pdf["underlying_price"] / pdf["prev_underlying"] - 1.0) * 100.0, np.nan)
        pdf["range_pct"] = ((pdf["high"] - pdf["low"]) / (pdf["close"].abs() + 1e-9)) * 100.0
        pdf["body_pct"] = ((pdf["close"] - pdf["open"]) / (pdf["open"].abs() + 1e-9)) * 100.0

        # Signature ranks per symbol/type/day
        pdf["vol_rank"] = pdf.groupby(["symbol", "option_type", "date"]) ["vol"].rank(pct=True)
        pdf["oi_rank"] = pdf.groupby(["symbol", "option_type", "date"]) ["oi"].rank(pct=True)

        return pdf

    @staticmethod
    def _estimate_bar_minutes(df: pd.DataFrame) -> int:
        if df.empty:
            return 5
        s = (
            df.sort_values("ts")
            .groupby(["symbol", "option_type", "date"]) ["ts"]
            .apply(lambda x: x.diff().dropna().dt.total_seconds().median() if len(x) > 2 else np.nan)
            .dropna()
        )
        if s.empty:
            return 5
        mins = int(round(float(np.nanmedian(s)) / 60.0))
        return max(1, mins)

    def optimize_for_fast_move(
        self,
        target_move_pct: float = 30.0,
        max_hold_minutes: int = 120,
        lookback_days: int = 120,
        exclude_day_after_expiry: bool = True,
        min_samples: int = 200,
    ) -> OptimizeResult:
        df = self._load_base_frame(lookback_days=lookback_days)
        if df.empty:
            raise ValueError("No intraday rows found. Upload 1m/5m data first.")

        bar_mins = self._estimate_bar_minutes(df)
        horizon = max(1, int(round(max_hold_minutes / bar_mins)))

        def _true_forward_rolling_extreme(series: pd.Series, *, window: int, kind: str) -> pd.Series:
            shifted = series.shift(-1)
            rev = shifted.iloc[::-1]
            if kind == "max":
                out = rev.rolling(window, min_periods=1).max()
            else:
                out = rev.rolling(window, min_periods=1).min()
            return out.iloc[::-1]

        grp = ["symbol", "strike", "option_type", "expiry_date", "date"]
        df["future_max_high"] = df.groupby(grp)["high"].transform(
            lambda s: _true_forward_rolling_extreme(s, window=horizon, kind="max")
        )
        df["future_min_low"] = df.groupby(grp)["low"].transform(
            lambda s: _true_forward_rolling_extreme(s, window=horizon, kind="min")
        )
        df["fwd_gain_pct"] = ((df["future_max_high"] / (df["close"] + 1e-9)) - 1.0) * 100.0
        df["fwd_dd_pct"] = ((df["future_min_low"] / (df["close"] + 1e-9)) - 1.0) * 100.0

        base = df[df["fwd_gain_pct"].notna()].copy()
        if exclude_day_after_expiry:
            base = base[base["post_exp_days"] != 1]

        base = base[(base["dte_days"] >= 0) & (base["close"] > 0)]
        base["hit_target"] = (base["fwd_gain_pct"] >= target_move_pct).astype(int)
        base["safe_dd"] = (base["fwd_dd_pct"] >= -20.0).astype(int)

        # CE/PE correlation context at same timestamp (symbol + expiry).
        pair_cols = ["symbol", "date", "ts", "expiry_date"]
        pair = (
            base.groupby(pair_cols + ["option_type"], as_index=False)["opt_ret"]
            .mean()
            .pivot_table(index=pair_cols, columns="option_type", values="opt_ret", aggfunc="mean")
            .reset_index()
            .rename(columns={"CE": "ce_ret", "PE": "pe_ret"})
        )
        base = base.merge(pair, on=pair_cols, how="left")

        dte_windows = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 6)]
        mny_caps = [0.005, 0.01, 0.015, 0.02]
        price_bands = [(20, 120), (30, 180), (50, 250), (80, 320)]
        vol_ranks = [0.50, 0.60, 0.70, 0.80]
        oi_ranks = [0.50, 0.60, 0.70, 0.80]
        range_caps = [2.0, 4.0, 6.0, 10.0]

        rows: List[Tuple] = []
        tested = 0
        for dte_lo, dte_hi in dte_windows:
            for mny in mny_caps:
                for p_lo, p_hi in price_bands:
                    for vr in vol_ranks:
                        for orank in oi_ranks:
                            for rg in range_caps:
                                tested += 1
                                s = base[
                                    (base["dte_days"] >= dte_lo)
                                    & (base["dte_days"] <= dte_hi)
                                    & (base["moneyness_dist"] <= mny)
                                    & (base["close"] >= p_lo)
                                    & (base["close"] <= p_hi)
                                    & (base["vol_rank"] >= vr)
                                    & (base["oi_rank"] >= orank)
                                    & (base["range_pct"] <= rg)
                                ]
                                n = len(s)
                                if n < min_samples:
                                    continue
                                hit = float(s["hit_target"].mean() * 100.0)
                                safe = float(s["safe_dd"].mean() * 100.0)
                                median_gain = float(np.nanmedian(s["fwd_gain_pct"]))
                                p75_gain = float(np.nanpercentile(s["fwd_gain_pct"], 75))
                                wins = s[s["hit_target"] == 1]
                                if len(wins) >= 20:
                                    auto_min_sl = float(max(2.0, abs(np.nanpercentile(wins["fwd_dd_pct"], 25))))
                                    trail_trigger = float(max(5.0, np.nanpercentile(wins["fwd_gain_pct"], 50)))
                                    trail_buffer = float(max(2.0, trail_trigger * 0.35))
                                else:
                                    auto_min_sl, trail_trigger, trail_buffer = 8.0, 12.0, 4.0
                                pair_s = s[pair_cols + ["ce_ret", "pe_ret"]].dropna(subset=["ce_ret", "pe_ret"]).drop_duplicates(pair_cols)
                                if len(pair_s) >= 30:
                                    ce_pe_corr = float(pair_s["ce_ret"].corr(pair_s["pe_ret"]))
                                else:
                                    ce_pe_corr = np.nan
                                cepe_quality = max(0.0, min(1.0, -ce_pe_corr if np.isfinite(ce_pe_corr) else 0.0)) * 100.0
                                score = (
                                    hit * 0.52
                                    + safe * 0.23
                                    + min(30.0, p75_gain) * 0.15
                                    + cepe_quality * 0.10
                                )
                                rows.append((
                                    score,
                                    n,
                                    hit,
                                    safe,
                                    median_gain,
                                    p75_gain,
                                    auto_min_sl,
                                    trail_trigger,
                                    trail_buffer,
                                    ce_pe_corr,
                                    cepe_quality,
                                    dte_lo,
                                    dte_hi,
                                    mny,
                                    p_lo,
                                    p_hi,
                                    vr,
                                    orank,
                                    rg,
                                ))

        if not rows:
            raise ValueError("No parameter set met minimum sample threshold. Increase lookback or reduce constraints.")

        cols = [
            "score",
            "samples",
            "hit_rate_pct",
            "safe_dd_pct",
            "median_gain_pct",
            "p75_gain_pct",
            "auto_min_sl_pct",
            "auto_trail_trigger_pct",
            "auto_trail_buffer_pct",
            "ce_pe_corr",
            "cepe_quality_score",
            "dte_min",
            "dte_max",
            "max_moneyness_dist",
            "entry_price_min",
            "entry_price_max",
            "min_vol_rank",
            "min_oi_rank",
            "max_range_pct",
        ]
        out = pd.DataFrame(rows, columns=cols).sort_values(["score", "hit_rate_pct", "samples"], ascending=[False, False, False])
        top = out.iloc[0].to_dict()

        best_cfg = {
            "enabled": True,
            "target_move_pct": float(target_move_pct),
            "target_horizon_minutes": int(max_hold_minutes),
            "estimated_bar_minutes": int(bar_mins),
            "exclude_day_after_expiry": bool(exclude_day_after_expiry),
            "ce_pe_corr_required_negative": True,
            "auto_min_sl_pct": float(top["auto_min_sl_pct"]),
            "auto_trail_trigger_pct": float(top["auto_trail_trigger_pct"]),
            "auto_trail_buffer_pct": float(top["auto_trail_buffer_pct"]),
            "dte_min": int(top["dte_min"]),
            "dte_max": int(top["dte_max"]),
            "max_moneyness_dist": float(top["max_moneyness_dist"]),
            "entry_price_min": float(top["entry_price_min"]),
            "entry_price_max": float(top["entry_price_max"]),
            "min_vol_rank": float(top["min_vol_rank"]),
            "min_oi_rank": float(top["min_oi_rank"]),
            "max_range_pct": float(top["max_range_pct"]),
            "min_samples": int(min_samples),
            "calibrated_at": datetime.now().isoformat(timespec="seconds"),
            "lookback_days": int(lookback_days),
            "objective": "maximize_hit_rate_for_fast_move_with_drawdown_control",
        }
        best_metrics = {
            "score": float(top["score"]),
            "samples": int(top["samples"]),
            "hit_rate_pct": float(top["hit_rate_pct"]),
            "safe_dd_pct": float(top["safe_dd_pct"]),
            "median_gain_pct": float(top["median_gain_pct"]),
            "p75_gain_pct": float(top["p75_gain_pct"]),
            "auto_min_sl_pct": float(top["auto_min_sl_pct"]),
            "auto_trail_trigger_pct": float(top["auto_trail_trigger_pct"]),
            "auto_trail_buffer_pct": float(top["auto_trail_buffer_pct"]),
            "ce_pe_corr": float(top["ce_pe_corr"]) if np.isfinite(top["ce_pe_corr"]) else None,
            "cepe_quality_score": float(top["cepe_quality_score"]),
        }

        payload = {
            "best_config": best_cfg,
            "best_metrics": best_metrics,
            "target_move_pct": float(target_move_pct),
            "max_hold_minutes": int(max_hold_minutes),
            "tested_parameter_sets": int(tested),
            "rows_scanned": int(len(base)),
            "top_10": out.head(10).to_dict(orient="records"),
        }
        self.best_config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return OptimizeResult(
            best_config=best_cfg,
            best_metrics=best_metrics,
            tested=int(tested),
            rows_scanned=int(len(base)),
            bar_minutes=int(bar_mins),
        )

    def optimize_from_eod_options(
        self,
        target_move_pct: float = 30.0,
        horizon_sessions: int = 2,
        lookback_days: int = 365,
        exclude_day_after_expiry: bool = True,
        min_samples: int = 400,
    ) -> OptimizeResult:
        """
        Fallback optimizer using existing daily options_data (EOD proxy mode).
        Useful when intraday 1m/5m candles are not uploaded yet.
        """
        conn = self._connect_read()
        start_date = (datetime.now().date() - pd.Timedelta(days=int(lookback_days))).strftime("%Y-%m-%d")
        where_parts = [
            "date >= ?",
            "option_type IN ('CE','PE')",
            "close > 1",
        ]
        params: list = [start_date]
        if ALLOWED_SYMBOLS:
            placeholders = ",".join(["?"] * len(ALLOWED_SYMBOLS))
            where_parts.append(f"symbol IN ({placeholders})")
            params.extend(sorted(ALLOWED_SYMBOLS))

        q = f"""
        SELECT
            date,
            symbol,
            strike,
            option_type,
            COALESCE(final_expiry, expiry_date) AS expiry_date,
            open, high, low, close, vol, oi, underlying_price,
            date_diff('day', date, COALESCE(final_expiry, expiry_date)) AS dte_days,
            date_diff('day', COALESCE(final_expiry, expiry_date), date) AS post_exp_days,
            ABS(strike - underlying_price)/(underlying_price + 1e-9) AS moneyness_dist
        FROM options_data
        WHERE {" AND ".join(where_parts)}
        ORDER BY symbol, strike, option_type, expiry_date, date
        """
        try:
            base = conn.execute(q, params).fetchdf()
        finally:
            conn.close()
        if base.empty:
            raise ValueError("No rows found in options_data for selected lookback.")

        base["ts"] = pd.to_datetime(base["date"]) + pd.Timedelta(hours=15, minutes=30)
        base["opt_ret"] = (
            base.groupby(["symbol", "strike", "option_type", "expiry_date"])["close"]
            .pct_change()
            .mul(100.0)
        )
        base["und_ret"] = (
            base.groupby(["symbol", "strike", "option_type", "expiry_date"])["underlying_price"]
            .pct_change()
            .mul(100.0)
        )
        base["range_pct"] = ((base["high"] - base["low"]) / (base["close"].abs() + 1e-9)) * 100.0
        base["vol_rank"] = base.groupby(["symbol", "option_type", "date"])["vol"].rank(pct=True)
        base["oi_rank"] = base.groupby(["symbol", "option_type", "date"])["oi"].rank(pct=True)

        grp = ["symbol", "strike", "option_type", "expiry_date"]
        horizons = list(range(1, max(1, int(horizon_sessions)) + 1))
        max_cols, min_cols = [], []
        for h in horizons:
            cmax = f"fmax_{h}"
            cmin = f"fmin_{h}"
            base[cmax] = base.groupby(grp)["high"].shift(-h)
            base[cmin] = base.groupby(grp)["low"].shift(-h)
            max_cols.append(cmax)
            min_cols.append(cmin)
        base["future_max_high"] = base[max_cols].max(axis=1, skipna=True)
        base["future_min_low"] = base[min_cols].min(axis=1, skipna=True)
        base["fwd_gain_pct"] = ((base["future_max_high"] / (base["close"] + 1e-9)) - 1.0) * 100.0
        base["fwd_dd_pct"] = ((base["future_min_low"] / (base["close"] + 1e-9)) - 1.0) * 100.0
        base = base[base["fwd_gain_pct"].notna()].copy()
        if exclude_day_after_expiry:
            base = base[base["post_exp_days"] != 1]
        base = base[(base["dte_days"] >= 0) & (base["close"] > 0)]
        base["hit_target"] = (base["fwd_gain_pct"] >= target_move_pct).astype(int)
        base["safe_dd"] = (base["fwd_dd_pct"] >= -20.0).astype(int)

        pair_cols = ["symbol", "date", "expiry_date"]
        pair = (
            base.groupby(pair_cols + ["option_type"], as_index=False)["opt_ret"]
            .mean()
            .pivot_table(index=pair_cols, columns="option_type", values="opt_ret", aggfunc="mean")
            .reset_index()
            .rename(columns={"CE": "ce_ret", "PE": "pe_ret"})
        )
        base = base.merge(pair, on=pair_cols, how="left")

        dte_windows = [(0, 2), (0, 4), (1, 6), (2, 8)]
        mny_caps = [0.01, 0.02, 0.03, 0.05]
        price_bands = [(20, 120), (30, 180), (50, 250), (80, 320)]
        vol_ranks = [0.50, 0.60, 0.70]
        oi_ranks = [0.50, 0.60, 0.70]
        range_caps = [4.0, 8.0, 12.0, 20.0]

        rows: List[Tuple] = []
        tested = 0
        for dte_lo, dte_hi in dte_windows:
            for mny in mny_caps:
                for p_lo, p_hi in price_bands:
                    for vr in vol_ranks:
                        for orank in oi_ranks:
                            for rg in range_caps:
                                tested += 1
                                s = base[
                                    (base["dte_days"] >= dte_lo)
                                    & (base["dte_days"] <= dte_hi)
                                    & (base["moneyness_dist"] <= mny)
                                    & (base["close"] >= p_lo)
                                    & (base["close"] <= p_hi)
                                    & (base["vol_rank"] >= vr)
                                    & (base["oi_rank"] >= orank)
                                    & (base["range_pct"] <= rg)
                                ]
                                n = len(s)
                                if n < min_samples:
                                    continue
                                hit = float(s["hit_target"].mean() * 100.0)
                                safe = float(s["safe_dd"].mean() * 100.0)
                                med = float(np.nanmedian(s["fwd_gain_pct"]))
                                p75 = float(np.nanpercentile(s["fwd_gain_pct"], 75))
                                wins = s[s["hit_target"] == 1]
                                if len(wins) >= 20:
                                    auto_min_sl = float(max(2.0, abs(np.nanpercentile(wins["fwd_dd_pct"], 25))))
                                    trail_trigger = float(max(5.0, np.nanpercentile(wins["fwd_gain_pct"], 50)))
                                    trail_buffer = float(max(2.0, trail_trigger * 0.35))
                                else:
                                    auto_min_sl, trail_trigger, trail_buffer = 8.0, 12.0, 4.0
                                pair_s = s[pair_cols + ["ce_ret", "pe_ret"]].dropna(subset=["ce_ret", "pe_ret"]).drop_duplicates(pair_cols)
                                ce_corr = float(pair_s["ce_ret"].corr(pair_s["pe_ret"])) if len(pair_s) >= 30 else np.nan
                                ce_q = max(0.0, min(1.0, -ce_corr if np.isfinite(ce_corr) else 0.0)) * 100.0
                                score = hit * 0.52 + safe * 0.23 + min(30.0, p75) * 0.15 + ce_q * 0.10
                                rows.append((score, n, hit, safe, med, p75, auto_min_sl, trail_trigger, trail_buffer, ce_corr, ce_q, dte_lo, dte_hi, mny, p_lo, p_hi, vr, orank, rg))

        if not rows:
            # Relaxed fallback pass for sparse windows.
            eff_min_samples = max(50, int(min_samples // 2))
            dte_windows = [(0, 6), (0, 10), (1, 12)]
            mny_caps = [0.03, 0.05, 0.08]
            price_bands = [(10, 250), (20, 320), (30, 400)]
            vol_ranks = [0.40, 0.50, 0.60]
            oi_ranks = [0.40, 0.50, 0.60]
            range_caps = [8.0, 12.0, 20.0, 30.0]
            for dte_lo, dte_hi in dte_windows:
                for mny in mny_caps:
                    for p_lo, p_hi in price_bands:
                        for vr in vol_ranks:
                            for orank in oi_ranks:
                                for rg in range_caps:
                                    tested += 1
                                    s = base[
                                        (base["dte_days"] >= dte_lo)
                                        & (base["dte_days"] <= dte_hi)
                                        & (base["moneyness_dist"] <= mny)
                                        & (base["close"] >= p_lo)
                                        & (base["close"] <= p_hi)
                                        & (base["vol_rank"] >= vr)
                                        & (base["oi_rank"] >= orank)
                                        & (base["range_pct"] <= rg)
                                    ]
                                    n = len(s)
                                    if n < eff_min_samples:
                                        continue
                                    hit = float(s["hit_target"].mean() * 100.0)
                                    safe = float(s["safe_dd"].mean() * 100.0)
                                    med = float(np.nanmedian(s["fwd_gain_pct"]))
                                    p75 = float(np.nanpercentile(s["fwd_gain_pct"], 75))
                                    wins = s[s["hit_target"] == 1]
                                    if len(wins) >= 20:
                                        auto_min_sl = float(max(2.0, abs(np.nanpercentile(wins["fwd_dd_pct"], 25))))
                                        trail_trigger = float(max(5.0, np.nanpercentile(wins["fwd_gain_pct"], 50)))
                                        trail_buffer = float(max(2.0, trail_trigger * 0.35))
                                    else:
                                        auto_min_sl, trail_trigger, trail_buffer = 8.0, 12.0, 4.0
                                    pair_s = s[pair_cols + ["ce_ret", "pe_ret"]].dropna(subset=["ce_ret", "pe_ret"]).drop_duplicates(pair_cols)
                                    ce_corr = float(pair_s["ce_ret"].corr(pair_s["pe_ret"])) if len(pair_s) >= 30 else np.nan
                                    ce_q = max(0.0, min(1.0, -ce_corr if np.isfinite(ce_corr) else 0.0)) * 100.0
                                    score = hit * 0.52 + safe * 0.23 + min(30.0, p75) * 0.15 + ce_q * 0.10
                                    rows.append((score, n, hit, safe, med, p75, auto_min_sl, trail_trigger, trail_buffer, ce_corr, ce_q, dte_lo, dte_hi, mny, p_lo, p_hi, vr, orank, rg))

        if not rows:
            raise ValueError("No EOD proxy parameter set met minimum threshold. Increase lookback or reduce target move.")

        cols = [
            "score", "samples", "hit_rate_pct", "safe_dd_pct", "median_gain_pct", "p75_gain_pct",
            "auto_min_sl_pct", "auto_trail_trigger_pct", "auto_trail_buffer_pct",
            "ce_pe_corr", "cepe_quality_score", "dte_min", "dte_max", "max_moneyness_dist",
            "entry_price_min", "entry_price_max", "min_vol_rank", "min_oi_rank", "max_range_pct",
        ]
        out = pd.DataFrame(rows, columns=cols).sort_values(["score", "hit_rate_pct", "samples"], ascending=[False, False, False])
        top = out.iloc[0].to_dict()

        best_cfg = {
            "enabled": True,
            "mode": "eod_proxy",
            "target_move_pct": float(target_move_pct),
            "target_horizon_sessions": int(horizon_sessions),
            "exclude_day_after_expiry": bool(exclude_day_after_expiry),
            "ce_pe_corr_required_negative": True,
            "auto_min_sl_pct": float(top["auto_min_sl_pct"]),
            "auto_trail_trigger_pct": float(top["auto_trail_trigger_pct"]),
            "auto_trail_buffer_pct": float(top["auto_trail_buffer_pct"]),
            "dte_min": int(top["dte_min"]),
            "dte_max": int(top["dte_max"]),
            "max_moneyness_dist": float(top["max_moneyness_dist"]),
            "entry_price_min": float(top["entry_price_min"]),
            "entry_price_max": float(top["entry_price_max"]),
            "min_vol_rank": float(top["min_vol_rank"]),
            "min_oi_rank": float(top["min_oi_rank"]),
            "max_range_pct": float(top["max_range_pct"]),
            "min_samples": int(min_samples),
            "calibrated_at": datetime.now().isoformat(timespec="seconds"),
            "lookback_days": int(lookback_days),
            "objective": "maximize_hit_rate_from_eod_proxy_with_drawdown_control",
        }
        best_metrics = {
            "score": float(top["score"]),
            "samples": int(top["samples"]),
            "hit_rate_pct": float(top["hit_rate_pct"]),
            "safe_dd_pct": float(top["safe_dd_pct"]),
            "median_gain_pct": float(top["median_gain_pct"]),
            "p75_gain_pct": float(top["p75_gain_pct"]),
            "auto_min_sl_pct": float(top["auto_min_sl_pct"]),
            "auto_trail_trigger_pct": float(top["auto_trail_trigger_pct"]),
            "auto_trail_buffer_pct": float(top["auto_trail_buffer_pct"]),
            "ce_pe_corr": float(top["ce_pe_corr"]) if np.isfinite(top["ce_pe_corr"]) else None,
            "cepe_quality_score": float(top["cepe_quality_score"]),
        }

        payload = {
            "best_config": best_cfg,
            "best_metrics": best_metrics,
            "target_move_pct": float(target_move_pct),
            "target_horizon_sessions": int(horizon_sessions),
            "tested_parameter_sets": int(tested),
            "rows_scanned": int(len(base)),
            "mode": "eod_proxy",
            "top_10": out.head(10).to_dict(orient="records"),
        }
        self.best_config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return OptimizeResult(
            best_config=best_cfg,
            best_metrics=best_metrics,
            tested=int(tested),
            rows_scanned=int(len(base)),
            bar_minutes=375,
        )

    def get_intraday_stats(self) -> Dict:
        if not self.intraday_table_available:
            return {
                "total_rows": 0,
                "min_ts": None,
                "max_ts": None,
                "by_symbol": {},
                "config_path": str(self.best_config_path),
                "read_only_mode": bool(self.read_only_mode),
                "lock_message": self.lock_message,
                "intraday_table_available": False,
            }

        conn = self._connect_read()
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM {INTRADAY_TABLE}").fetchone()[0]
            minmax = conn.execute(f"SELECT MIN(ts), MAX(ts) FROM {INTRADAY_TABLE}").fetchone()
            by_symbol = conn.execute(
                f"SELECT symbol, COUNT(*) c FROM {INTRADAY_TABLE} GROUP BY 1 ORDER BY c DESC"
            ).fetchall()
        except Exception as e:
            if self._is_missing_table_error(e, INTRADAY_TABLE):
                self.intraday_table_available = False
                return {
                    "total_rows": 0,
                    "min_ts": None,
                    "max_ts": None,
                    "by_symbol": {},
                    "config_path": str(self.best_config_path),
                    "read_only_mode": bool(self.read_only_mode),
                    "lock_message": self.lock_message,
                    "intraday_table_available": False,
                }
            raise
        finally:
            conn.close()
        return {
            "total_rows": int(total),
            "min_ts": str(minmax[0]) if minmax and minmax[0] else None,
            "max_ts": str(minmax[1]) if minmax and minmax[1] else None,
            "by_symbol": {k: int(v) for k, v in by_symbol},
            "config_path": str(self.best_config_path),
            "read_only_mode": bool(self.read_only_mode),
            "lock_message": self.lock_message,
            "intraday_table_available": True,
        }


if __name__ == "__main__":
    opt = IntradayOptimizer()
    stats = opt.get_intraday_stats()
    print(stats)
