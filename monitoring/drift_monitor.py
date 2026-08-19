"""
Feature Drift Monitor — tracks distributional drift in prediction metrics.

Computes Population Stability Index (PSI) between a reference window
(recent training data) and the current streaming window of prediction outputs.

PSI = sum((p_i - q_i) * ln(p_i / q_i)) over bins
- PSI < 0.10: no significant change
- PSI 0.10-0.25: moderate drift (monitor)
- PSI > 0.25: significant drift (alert)

Currently monitors prediction-level metrics (confidence, direction, spike).
Extensible to raw features when integrated with feature engineering pipeline.
"""

import time
import duckdb
import math
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from monitoring.schema import DRIFT_TABLE, ensure_monitoring_schema


_PSI_BINS = 10
_PSI_EPSILON = 1e-6


def _compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = _PSI_BINS) -> float:
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    combined = np.concatenate([reference, current])
    min_val, max_val = float(np.min(combined)), float(np.max(combined))
    if max_val - min_val < 1e-8:
        return 0.0
    bins = np.linspace(min_val, max_val, n_bins + 1)

    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)

    ref_pct = ref_counts / max(len(reference), 1)
    cur_pct = cur_counts / max(len(current), 1)

    psi = 0.0
    for r, c in zip(ref_pct, cur_pct):
        r = max(r, _PSI_EPSILON)
        c = max(c, _PSI_EPSILON)
        psi += (c - r) * math.log(c / r)
    return psi


def _alert_level(psi: float) -> str:
    if psi >= 0.25:
        return "CRITICAL"
    if psi >= 0.10:
        return "WARNING"
    return "OK"


_METRICS_TO_TRACK = [
    "blast_probability",
    "direction_probability",
    "spike_probability",
    "predicted_gain_pct",
    "predicted_stop_pct",
    "predicted_rr_ratio",
]


class FeatureDriftMonitor:
    def __init__(self, db_path: str, reference_window_days: int = 90):
        self.db_path = db_path
        self.reference_window_days = max(7, reference_window_days)
        self._lock = threading.Lock()
        ensure_monitoring_schema(db_path)

    def compute_and_log(
        self,
        symbol: str,
        *,
        current_window_minutes: int = 60,
    ) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        conn = duckdb.connect(self.db_path)
        try:
            metrics = _METRICS_TO_TRACK
            for metric in metrics:
                col = metric.replace("_pct", "").replace("probability", "")
                ref = conn.execute(
                    f"""
                    SELECT {metric} FROM prediction_calibration
                    WHERE symbol = ?
                      AND {metric} IS NOT NULL
                      AND {metric} BETWEEN -100 AND 100
                      AND ts >= NOW() - INTERVAL '{self.reference_window_days}' DAY
                    ORDER BY ts DESC
                    LIMIT 5000
                    """,
                    [symbol],
                ).fetchdf()[metric].dropna().values

                cur = conn.execute(
                    f"""
                    SELECT {metric} FROM prediction_calibration
                    WHERE symbol = ?
                      AND {metric} IS NOT NULL
                      AND {metric} BETWEEN -100 AND 100
                      AND ts >= NOW() - INTERVAL '{current_window_minutes}' MINUTE
                    ORDER BY ts DESC
                    """,
                    [symbol],
                ).fetchdf()[metric].dropna().values

                if len(ref) < 10 or len(cur) < 5:
                    results[metric] = {
                        "psi": 0.0,
                        "alert": "INSUFFICIENT_DATA",
                        "ref_count": len(ref),
                        "cur_count": len(cur),
                    }
                    continue

                psi = _compute_psi(ref.astype(float), cur.astype(float))
                alert = _alert_level(psi)
                ts = datetime.fromtimestamp(time.time(), tz=timezone.utc)

                with self._lock:
                    wconn = duckdb.connect(self.db_path)
                    try:
                        wconn.execute(
                            f"""
                            INSERT INTO {DRIFT_TABLE} (
                                ts, symbol, metric_name,
                                reference_mean, reference_std,
                                current_mean, current_std,
                                psi_score, sample_count, alert_level
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            [
                                ts, symbol, metric,
                                float(np.mean(ref)), float(np.std(ref)),
                                float(np.mean(cur)), float(np.std(cur)),
                                psi, len(cur), alert,
                            ],
                        )
                    finally:
                        wconn.close()

                results[metric] = {
                    "psi": round(psi, 4),
                    "alert": alert,
                    "ref_count": len(ref),
                    "cur_count": len(cur),
                    "ref_mean": round(float(np.mean(ref)), 4),
                    "cur_mean": round(float(np.mean(cur)), 4),
                }
        finally:
            conn.close()
        return results

    def latest_drift_summary(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        conn = duckdb.connect(self.db_path)
        try:
            time_filter = "ts >= NOW() - INTERVAL '1' DAY"
            if symbol:
                where = f"WHERE symbol = ? AND {time_filter}"
                params = [symbol]
            else:
                where = f"WHERE {time_filter}"
                params = []

            rows = conn.execute(
                f"""
                SELECT symbol, metric_name, psi_score, alert_level, ts
                FROM {DRIFT_TABLE}
                {where}
                ORDER BY ts DESC
                LIMIT 100
                """,
                params,
            ).fetchall()

            metrics_drift: Dict[str, List[Dict[str, Any]]] = {}
            for row in rows:
                sym = str(row[0])
                metric = str(row[1])
                psi = float(row[2] or 0.0)
                alert = str(row[3] or "OK")
                dt = str(row[4]) if row[4] else ""
                entry = {"psi": psi, "alert": alert, "ts": dt}
                metrics_drift.setdefault(f"{sym}:{metric}", []).append(entry)

            return metrics_drift
        finally:
            conn.close()
