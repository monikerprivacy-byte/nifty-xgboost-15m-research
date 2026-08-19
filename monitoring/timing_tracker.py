import time
import duckdb
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from monitoring.schema import TIMING_TABLE, ensure_monitoring_schema


class PredictionTimingTracker:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        ensure_monitoring_schema(db_path)

    def record(
        self,
        symbol: str,
        option_type: str,
        duration_sec: float,
        *,
        success: bool = True,
        error_msg: Optional[str] = None,
        n_buckets: Optional[int] = None,
        n_features: Optional[int] = None,
        lookback_days: Optional[int] = None,
        source: str = "live_gateway",
    ) -> None:
        ts = datetime.fromtimestamp(time.time(), tz=timezone.utc)
        opt = (option_type or "CE").upper()[:2]
        duration_sec = max(0.0, duration_sec)

        with self._lock:
            conn = duckdb.connect(self.db_path)
            try:
                conn.execute(
                    f"""
                    INSERT INTO {TIMING_TABLE} (
                        ts, symbol, option_type, duration_sec,
                        success, error_msg, n_buckets, n_features,
                        lookback_days, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ts, symbol, opt, duration_sec,
                        success, error_msg, n_buckets, n_features,
                        lookback_days, source,
                    ],
                )
            finally:
                conn.close()

    def compute_summary(self, symbol: Optional[str] = None, window_minutes: int = 60) -> Dict[str, Any]:
        conn = duckdb.connect(self.db_path)
        try:
            time_filter = f"ts >= NOW() - INTERVAL '{window_minutes}' MINUTE"
            if symbol:
                where = f"WHERE symbol = ? AND {time_filter}"
                params = [symbol]
            else:
                where = f"WHERE {time_filter}"
                params = []

            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) as total_calls,
                    AVG(duration_sec) as avg_duration,
                    MEDIAN(duration_sec) as p50_duration,
                    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_sec) as p95_duration,
                    PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY duration_sec) as p99_duration,
                    MAX(duration_sec) as max_duration,
                    MIN(duration_sec) as min_duration,
                    SUM(CASE WHEN success THEN 0 ELSE 1 END) as error_count,
                    COUNT(DISTINCT symbol) as symbols_seen
                FROM {TIMING_TABLE}
                {where}
                """,
                params,
            ).fetchone()

            if not row:
                return {}
            return {
                "total_calls": int(row[0] or 0),
                "avg_duration_sec": float(row[1] or 0.0),
                "p50_duration_sec": float(row[2] or 0.0),
                "p95_duration_sec": float(row[3] or 0.0),
                "p99_duration_sec": float(row[4] or 0.0),
                "max_duration_sec": float(row[5] or 0.0),
                "min_duration_sec": float(row[6] or 0.0),
                "error_count": int(row[7] or 0),
                "symbols_seen": int(row[8] or 0),
            }
        finally:
            conn.close()
