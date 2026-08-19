#!/usr/bin/env python3
"""
DuckDB Chunk Query Engine - Retrieve data by symbol groups, feature families,
time horizons, and custom slices for model analysis and feature engineering.
"""

import contextlib
import duckdb, json, sys, os, re
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any
from utils.duckdb_readonly import open_read_connection

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "data" / "nifty_options_master.duckdb"
MANIFEST_PATH = PROJECT_ROOT / "brain_details" / "duckdb_chunk_manifest.json"

SYMBOL_GROUPS = {
    "INDEX_MAJOR":  {"symbols": ["NIFTY", "BANKNIFTY", "FINNIFTY"], "desc": "Index options"},
    "STOCK_HEAVY":  {"symbols": ["RELIANCE", "SBIN", "HDFCBANK", "TCS", "ICICIBANK", "AXISBANK", "KOTAKBANK", "INFY", "BHARTIARTL", "LT", "ITC", "M&M"], "desc": "High-volume stocks"},
    "STOCK_LIGHT":  {"symbols": ["ADANIENT", "BAJFINANCE", "HINDALCO", "JSWSTEEL", "ONGC", "TATASTEEL", "SUNPHARMA", "TATAMOTORS", "TATACONSUM", "MIDCPNIFTY"], "desc": "Lower-volume stocks"},
}

FEATURE_FAMILIES = {
    "TREND":      ["sma_9","sma_21","sma_30","ema_9","ema_21","trend_strength_20","trend_strength_30","momentum_3","momentum_5"],
    "VOLATILITY": ["atr_5","atr_normalized","rolling_std_5","high_low_range","close_vs_range","volatility_regime","intraday_volatility"],
    "VOLUME_OI":  ["obv_5","obv_slope_3","force_index","ease_of_movement","volume_price_trend","volume_ma_ratio_3","oi_ma_ratio_3","volume_spike","oi_spike","volume_oi_correlation_5","oi_change_momentum"],
    "CE_PE":      ["iv_rank_ce","iv_rank_pe","iv_skew","ce_atm_corr_5","pe_atm_corr_5","ce_otm_divergence","pe_otm_divergence"],
    "MONEYNESS":  ["moneyness","time_to_expiry_norm","strike_underlying_ratio","implied_leverage","delta_proxy"],
    "INTRADAY":   ["late_day_momentum_4","intraday_volatility_15m","close_vwap_gap_15m","trend_alignment_15m_daily"],
}


class DuckDBChunkQuery:
    def __init__(self, db_path: Optional[str] = None, retries: int = 5):
        self.db_path = str(db_path or DB_PATH)
        self._read_context = None
        import time
        last_err = None
        for attempt in range(retries):
            try:
                self.conn = duckdb.connect(self.db_path, read_only=True)
                break
            except Exception as e:
                last_err = e
                if "different configuration" in str(e).lower():
                    try:
                        self.conn = duckdb.connect(self.db_path)
                        break
                    except Exception as e2:
                        last_err = e2
                if attempt < retries - 1:
                    time.sleep(3)
                else:
                    # Defer to open_read_connection below; it can create a
                    # bounded DB+WAL snapshot when the live gateway is writing.
                    break
        if not hasattr(self, "conn"):
            # The live gateway intentionally keeps a writer connection open
            # for snapshots. Use the bounded copy/parquet fallback instead of
            # crashing the one-minute analysis loop on that expected lock.
            self._read_context = open_read_connection(self.db_path, context="duckdb_chunk_query")
            self.conn = self._read_context.__enter__()
        self._configure_connection()

    def _configure_connection(self):
        threads_raw = os.environ.get("SHAKTI_DUCKDB_THREADS", "1")
        try:
            threads = max(1, min(4, int(threads_raw)))
        except Exception:
            threads = 1
        memory_limit = os.environ.get("SHAKTI_DUCKDB_MEMORY_LIMIT", "3GB").strip()
        if not re.match(r"^\d+(\.\d+)?\s*(KB|MB|GB|TB|KiB|MiB|GiB|TiB)$", memory_limit, re.IGNORECASE):
            memory_limit = "3GB"
        try:
            self.conn.execute(f"SET threads TO {threads}")
            self.conn.execute(f"SET memory_limit = '{memory_limit}'")
        except Exception:
            pass

    def close(self):
        if self._read_context is not None:
            with contextlib.suppress(Exception):
                self._read_context.__exit__(None, None, None)
            self._read_context = None
            return
        self.conn.close()

    def table_stats(self, table: str = "options_data") -> Dict[str, Any]:
        q = self.conn.execute(f"""
            SELECT COUNT(*) as rows, COUNT(DISTINCT symbol) as symbols,
                   COUNT(DISTINCT date) as trading_days,
                   MIN(date) as min_date, MAX(date) as max_date,
                   COUNT(DISTINCT strike) as strikes,
                   COUNT(DISTINCT expiry_date) as expiries
            FROM {table}
        """).fetchone()
        return {"table": table, "rows": q[0], "symbols": q[1],
                "trading_days": q[2], "min_date": str(q[3]), "max_date": str(q[4]),
                "strikes": q[5], "expiries": q[6]}

    def by_symbol_group(self, group: str, table: str = "options_data",
                        limit: Optional[int] = None) -> List[Dict]:
        if group not in SYMBOL_GROUPS:
            syms_str = ", ".join(SYMBOL_GROUPS.keys())
            raise ValueError(f"Invalid group '{group}'. Choose: {syms_str}")
        symbols_literal = ", ".join(f"'{s}'" for s in SYMBOL_GROUPS[group]["symbols"])
        q = f"SELECT * FROM {table} WHERE symbol IN ({symbols_literal}) ORDER BY date"
        if limit:
            q += f" LIMIT {limit}"
        return self.conn.execute(q).fetchdf().to_dict(orient="records")

    def by_symbol(self, symbol: str, table: str = "options_data",
                  limit: Optional[int] = None) -> List[Dict]:
        q = f"SELECT * FROM {table} WHERE symbol = ? ORDER BY date"
        if limit:
            q += f" LIMIT {limit}"
        return self.conn.execute(q, [symbol]).fetchdf().to_dict(orient="records")

    def by_date_range(self, start: str, end: str, table: str = "options_data",
                      symbols: Optional[List[str]] = None) -> List[Dict]:
        q = f"SELECT * FROM {table} WHERE date >= ? AND date <= ?"
        params = [start, end]
        if symbols:
            placeholders = ", ".join("?" for _ in symbols)
            q += f" AND symbol IN ({placeholders})"
            params.extend(symbols)
        q += " ORDER BY date, symbol"
        return self.conn.execute(q, params).fetchdf().to_dict(orient="records")

    def by_expiry(self, symbol: str, expiry: str, table: str = "options_data") -> List[Dict]:
        q = f"SELECT * FROM {table} WHERE symbol = ? AND expiry_date = ? ORDER BY date, strike"
        return self.conn.execute(q, [symbol, expiry]).fetchdf().to_dict(orient="records")

    def option_chain_snapshot(self, symbol: str, date: str,
                              table: str = "options_data") -> List[Dict]:
        q = f"""
        SELECT * FROM {table}
        WHERE symbol = ? AND date = ?
        ORDER BY expiry_date, strike, option_type
        """
        return self.conn.execute(q, [symbol, date]).fetchdf().to_dict(orient="records")

    def expiry_list(self, symbol: str, table: str = "options_data") -> List[str]:
        q = f"""
        SELECT DISTINCT expiry_date FROM {table}
        WHERE symbol = ? ORDER BY expiry_date
        """
        return [str(r[0]) for r in self.conn.execute(q, [symbol]).fetchall()]

    def at_the_money(self, symbol: str, date: str,
                     table: str = "options_data") -> List[Dict]:
        q = f"""
        WITH underlying AS (
            SELECT AVG(underlying_price) as up
            FROM {table}
            WHERE symbol = ? AND date = ?
        )
        SELECT t.* FROM {table} t, underlying u
        WHERE t.symbol = ? AND t.date = ?
          AND ABS(t.strike - u.up) / u.up <= 0.02
        ORDER BY t.expiry_date, t.strike, t.option_type
        """
        return self.conn.execute(q, [symbol, date, symbol, date]).fetchdf().to_dict(orient="records")

    def model_training_slice(self, symbol: str, start: str, end: str,
                              strike: float, option_type: str,
                              seq_len: int = 20) -> List[Dict]:
        q = f"""
        SELECT * FROM options_data
        WHERE symbol = ? AND date >= ? AND date <= ?
          AND strike = ? AND option_type = ?
        ORDER BY date
        """
        rows = self.conn.execute(q, [symbol, start, end, strike, option_type]).fetchdf()
        return rows.to_dict(orient="records")

    def intraday_by_session(self, symbol: str, date: str) -> List[Dict]:
        q = """
        SELECT ts, symbol, strike, option_type, expiry_date,
               open, high, low, close, vol, oi, underlying_price
        FROM intraday_options_data
        WHERE symbol = ? AND date = ?
        ORDER BY ts, strike, option_type
        """
        return self.conn.execute(q, [symbol, date]).fetchdf().to_dict(orient="records")

    def summary(self) -> Dict[str, Any]:
        eod = self.table_stats("options_data")
        id_q = self.conn.execute("""
            SELECT COUNT(*) FROM intraday_options_data
        """).fetchone()[0]
        id_range = self.conn.execute("""
            SELECT MIN(ts), MAX(ts) FROM intraday_options_data
        """).fetchone()
        return {
            "eod": eod,
            "intraday": {
                "table": "intraday_options_data",
                "rows": id_q,
                "min_ts": str(id_range[0]) if id_range[0] else None,
                "max_ts": str(id_range[1]) if id_range[1] else None,
            },
            "symbol_groups": {k: {"symbols": v["symbols"], "desc": v["desc"]}
                              for k, v in SYMBOL_GROUPS.items()}
        }

    def rows_by_option_type(self, symbol: str, table: str = "options_data") -> Dict:
        q = f"""
        SELECT option_type, COUNT(*) as c, AVG(close) as avg_close,
               AVG(vol) as avg_vol, AVG(oi) as avg_oi
        FROM {table} WHERE symbol = ?
        GROUP BY option_type
        """
        return {r[0]: {"rows": r[1], "avg_close": round(r[2], 2),
                        "avg_vol": int(r[3]), "avg_oi": int(r[4])}
                for r in self.conn.execute(q, [symbol]).fetchall()}

    def top_expiries_by_volume(self, symbol: str, n: int = 5,
                                table: str = "options_data") -> List[Dict]:
        q = f"""
        SELECT expiry_date, COUNT(*) as rows, SUM(vol) as total_vol,
               AVG(close) as avg_close
        FROM {table} WHERE symbol = ?
        GROUP BY expiry_date ORDER BY total_vol DESC LIMIT ?
        """
        return [{"expiry_date": str(r[0]), "rows": r[1], "total_vol": int(r[2]),
                 "avg_close": round(r[3], 2)}
                for r in self.conn.execute(q, [symbol, n]).fetchall()]


if __name__ == "__main__":
    dq = DuckDBChunkQuery()
    action = sys.argv[1] if len(sys.argv) > 1 else "summary"

    if action == "summary":
        s = dq.summary()
        print(json.dumps(s, indent=2, default=str))
    elif action == "group" and len(sys.argv) > 2:
        rows = dq.by_symbol_group(sys.argv[2], limit=int(sys.argv[3]) if len(sys.argv) > 3 else None)
        print(json.dumps({"group": sys.argv[2], "rows": len(rows),
                          "data": rows[:5]}, indent=2, default=str))
    elif action == "symbol" and len(sys.argv) > 2:
        rows = dq.by_symbol(sys.argv[2], limit=int(sys.argv[3]) if len(sys.argv) > 3 else None)
        print(json.dumps({"symbol": sys.argv[2], "rows": len(rows),
                          "data": rows[:3]}, indent=2, default=str))
    elif action == "chain" and len(sys.argv) > 3:
        rows = dq.option_chain_snapshot(sys.argv[2], sys.argv[3])
        print(json.dumps({"symbol": sys.argv[2], "date": sys.argv[3],
                          "rows": len(rows), "data": rows[:5]}, indent=2, default=str))
    elif action == "at_the_money" and len(sys.argv) > 3:
        rows = dq.at_the_money(sys.argv[2], sys.argv[3])
        print(json.dumps({"symbol": sys.argv[2], "date": sys.argv[3],
                          "rows": len(rows), "data": rows[:5]}, indent=2, default=str))
    elif action == "stats":
        print(json.dumps(dq.table_stats(sys.argv[2] if len(sys.argv) > 2 else "options_data"),
                         indent=2, default=str))
    elif action == "expiries" and len(sys.argv) > 2:
        print(json.dumps(dq.expiry_list(sys.argv[2]), default=str))
    else:
        print(f"DuckDB Chunk Query Engine")
        print(f"  summary               - database summary")
        print(f"  stats [table]         - table statistics")
        print(f"  group <name> [limit]  - query by symbol group")
        print(f"  symbol <name> [limit] - query by symbol")
        print(f"  chain <sym> <date>    - option chain snapshot")
        print(f"  at_the_money <sym> <date> - ATM contracts")
        print(f"  expiries <symbol>     - list expiries")
    dq.close()
