import time
import duckdb
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from monitoring.schema import CALIBRATION_TABLE, ensure_monitoring_schema


class PredictionCalibrationTracker:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        ensure_monitoring_schema(db_path)

    def log_prediction(
        self,
        symbol: str,
        side: str,
        result: Dict[str, Any],
        *,
        now_ts: Optional[float] = None,
        prediction_duration_sec: Optional[float] = None,
        underlying_at_call_time: Optional[float] = None,
    ) -> None:
        ts = datetime.fromtimestamp(now_ts or time.time(), tz=timezone.utc)
        if not result:
            return

        sym = str(result.get("symbol", symbol))
        opt = str(result.get("option_type", side)).upper()
        if opt not in ("CE", "PE"):
            opt = side.upper()

        blast = float(result.get("blast_probability", 0.0) or 0.0)
        direction = float(result.get("direction_probability", 0.0) or 0.0)
        spike = float(result.get("spike_probability", 0.0) or 0.0)

        core = result.get("core_prediction") or {}
        meta = core.get("meta") or {}
        predictions = core.get("predictions") or {}
        side_preds = predictions.get(opt) or {}
        best_bucket_pred = None
        for b in sorted(side_preds.keys(), key=lambda x: abs(int(x or 0))):
            bp = side_preds.get(b)
            if bp is not None:
                best_bucket_pred = bp
                break

        ensemble_mode = ""
        bucket_selection_mode = ""
        if best_bucket_pred:
            ensemble_mode = str(best_bucket_pred.get("ensemble_mode", "") or "")
        if result.get("core_prediction") and result["core_prediction"].get("meta"):
            bucket_selection_mode = str(result.get("bucket_selection_mode", "") or "")

        selected_strike = float(result.get("adjusted_strike", 0.0) or 0.0)
        selected_expiry = str(result.get("selected_expiry", "") or "")
        underlying_price = float(result.get("underlying_price", 0.0) or 0.0)
        contract_ltp = float(result.get("current_price", 0.0) or 0.0)

        is_allowed = bool(result.get("is_trade_allowed", False))
        gate_reasons = result.get("auto_gate_reasons") or result.get("entry_block_reason", "")
        if isinstance(gate_reasons, list):
            gate_reasons = "; ".join(str(r) for r in gate_reasons if r)
        gate_reasons = str(gate_reasons or "").strip()

        stoploss_pct = abs(float(result.get("stoploss_%", 0.0) or 0.0))
        gain_pct = float(result.get("target_gain_%", 0.0) or 0.0)
        rr = float(result.get("rr_ratio", 0.0) or 0.0)

        model_ver = ""
        if "meta" in core:
            m = core["meta"]
            if isinstance(m, dict):
                seg = m.get("ultra_segment") or m.get("segment") or ""
                model_ver = str(seg or "").strip()

        duration = prediction_duration_sec
        if duration is None and "prediction_duration_sec" in result:
            duration = float(result["prediction_duration_sec"] or 0.0)
        if duration is not None and (duration < 0 or duration > 3600):
            duration = None

        underlying_now = underlying_at_call_time if underlying_at_call_time is not None else underlying_price

        with self._lock:
            conn = duckdb.connect(self.db_path)
            try:
                conn.execute(
                    f"""
                    INSERT INTO {CALIBRATION_TABLE} (
                        ts, symbol, side, option_type,
                        selected_strike, selected_expiry,
                        underlying_price, contract_ltp,
                        blast_probability, direction_probability,
                        spike_probability, predicted_gain_pct,
                        predicted_stop_pct, predicted_rr_ratio,
                        ensemble_mode, bucket_selection_mode,
                        is_trade_allowed, entry_block_reason,
                        prediction_duration_sec, underlying_at_call_time,
                        model_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ts, sym, opt, opt,
                        selected_strike, selected_expiry,
                        underlying_price, contract_ltp,
                        blast, direction, spike,
                        gain_pct, stoploss_pct, rr,
                        ensemble_mode, bucket_selection_mode,
                        is_allowed, gate_reasons,
                        duration, underlying_now,
                        model_ver,
                    ],
                )
            finally:
                conn.close()
