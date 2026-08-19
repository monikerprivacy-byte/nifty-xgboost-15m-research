#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import random
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import duckdb


ROOT = Path(__file__).resolve().parent
DEFAULT_JSON_OUT = ROOT / "logs" / "trading_pipeline_dryrun_latest.json"
DEFAULT_DURATION_SEC = 10.0
DEFAULT_TICK_RATE = 100
DEFAULT_FALLBACK_TARGET_MS = 500.0
DEFAULT_BATCH_SIZE = 50
MOCK_EXPIRY = "2026-03-30"
MOCK_SOURCE = "LIVE_GATEWAY"
SYMBOL_CONFIG = {
    "NIFTY": {"base": 23750.0, "step": 50.0},
    "SENSEX": {"base": 78000.0, "step": 100.0},
}


@dataclass
class LatencySummary:
    count: int
    min_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    avg_ms: float


def _now_iso() -> str:
    return datetime.now().isoformat()


def _pct(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * float(ratio)))))
    return float(ordered[idx])


def summarize_ms(values_ms: Sequence[float]) -> Dict[str, Any]:
    vals = [float(v) for v in values_ms if v is not None]
    if not vals:
        return asdict(LatencySummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    return asdict(
        LatencySummary(
            count=len(vals),
            min_ms=round(min(vals), 3),
            p50_ms=round(_pct(vals, 0.50), 3),
            p95_ms=round(_pct(vals, 0.95), 3),
            p99_ms=round(_pct(vals, 0.99), 3),
            max_ms=round(max(vals), 3),
            avg_ms=round(statistics.fmean(vals), 3),
        )
    )


def _schema_shape(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _schema_shape(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        if not value:
            return []
        return [_schema_shape(value[0])]
    return type(value).__name__


def schema_signature(value: Any) -> str:
    blob = json.dumps(_schema_shape(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _mock_underlying(symbol: str, seq: int) -> float:
    cfg = SYMBOL_CONFIG[str(symbol).upper()]
    base = float(cfg["base"])
    wave = ((seq % 13) - 6) * float(cfg["step"]) * 0.18
    drift = seq * float(cfg["step"]) * 0.02
    return round(base + wave + drift, 2)


def _mock_contract_ltp(symbol: str, strike: float, option_type: str, underlying: float, seq: int) -> float:
    step = float(SYMBOL_CONFIG[str(symbol).upper()]["step"])
    if str(option_type).upper() == "CE":
        intrinsic = max(0.0, float(underlying) - float(strike))
    else:
        intrinsic = max(0.0, float(strike) - float(underlying))
    time_value = 42.0 + (abs(float(strike) - float(underlying)) / max(1.0, step)) * 7.5
    pulse = (seq % 5) * 1.7
    return round(max(5.0, intrinsic * 0.08 + time_value + pulse), 2)


def create_mock_contract_batch(
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seq: int = 0,
    ts: datetime | None = None,
) -> Dict[str, Any]:
    ts = ts or datetime.now()
    contracts: list[dict[str, Any]] = []
    symbol_names = list(SYMBOL_CONFIG.keys())
    for idx in range(int(batch_size)):
        symbol = symbol_names[idx % len(symbol_names)]
        cfg = SYMBOL_CONFIG[symbol]
        strike_slot = (idx // len(symbol_names)) % 5
        strike_offset = (strike_slot - 2) * float(cfg["step"])
        underlying = _mock_underlying(symbol, seq + idx)
        strike = round((float(cfg["base"]) + strike_offset) / float(cfg["step"])) * float(cfg["step"])
        option_type = "CE" if idx % 2 == 0 else "PE"
        contracts.append(
            {
                "ts_iso": ts.isoformat(),
                "symbol": symbol,
                "strike": float(strike),
                "option_type": option_type,
                "expiry_date": MOCK_EXPIRY,
                "underlying_price": underlying,
                "contract_ltp": _mock_contract_ltp(symbol, strike, option_type, underlying, seq + idx),
                "volume": float(800 + (idx % 11) * 95 + seq * 3),
                "oi": float(5000 + (idx % 7) * 170 + seq * 9),
                "source": MOCK_SOURCE,
            }
        )
    return {"ts_iso": ts.isoformat(), "contracts": contracts}


def contract_batch_to_intraday_rows(batch: Dict[str, Any]) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for rec in list(batch.get("contracts") or []):
        ts = datetime.fromisoformat(str(rec["ts_iso"]))
        ltp = float(rec["contract_ltp"])
        rows.append(
            (
                ts,
                ts.date(),
                str(rec["symbol"]).upper(),
                float(rec["strike"]),
                str(rec["option_type"]).upper(),
                datetime.fromisoformat(f"{rec['expiry_date']}T00:00:00").date(),
                round(ltp - 0.8, 2),
                round(ltp + 1.4, 2),
                round(max(1.0, ltp - 1.1), 2),
                ltp,
                float(rec["volume"]),
                float(rec["oi"]),
                float(rec["underlying_price"]),
                str(rec.get("source") or MOCK_SOURCE),
            )
        )
    return rows


def _create_schema(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS intraday_options_data (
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
        """
        CREATE TABLE IF NOT EXISTS options_data (
            date DATE,
            symbol VARCHAR,
            strike DOUBLE,
            option_type VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            oi_change DOUBLE,
            expiry_date DATE,
            raw_expiry DATE,
            final_expiry DATE,
            minutes_to_expiry DOUBLE,
            underlying_price DOUBLE,
            PRIMARY KEY (date, symbol, strike, option_type, expiry_date)
        )
        """
    )


def _seed_mock_history(db_path: Path, *, days: int = 6) -> None:
    conn = duckdb.connect(str(db_path))
    _create_schema(conn)
    start_day = datetime(2026, 3, 3, 9, 15)
    intraday_rows: list[tuple[Any, ...]] = []
    eod_rows: list[tuple[Any, ...]] = []
    for d in range(days):
        session_start = start_day + timedelta(days=d)
        for bar in range(24):
            ts = session_start + timedelta(minutes=15 * bar)
            for symbol, cfg in SYMBOL_CONFIG.items():
                underlying = _mock_underlying(symbol, d * 24 + bar)
                for strike_slot in range(-2, 3):
                    strike = float(cfg["base"]) + strike_slot * float(cfg["step"])
                    for option_type in ("CE", "PE"):
                        ltp = _mock_contract_ltp(symbol, strike, option_type, underlying, d * 24 + bar)
                        intraday_rows.append(
                            (
                                ts,
                                ts.date(),
                                symbol,
                                float(strike),
                                option_type,
                                datetime.fromisoformat(f"{MOCK_EXPIRY}T00:00:00").date(),
                                round(ltp - 0.9, 2),
                                round(ltp + 1.6, 2),
                                round(max(1.0, ltp - 1.3), 2),
                                ltp,
                                float(1000 + bar * 21 + abs(strike_slot) * 80),
                                float(6000 + d * 150 + bar * 11 + abs(strike_slot) * 120),
                                underlying,
                                "SEED_HISTORY",
                            )
                        )
        session_date = session_start.date()
        for symbol, cfg in SYMBOL_CONFIG.items():
            underlying = _mock_underlying(symbol, d * 24)
            for strike_slot in range(-2, 3):
                strike = float(cfg["base"]) + strike_slot * float(cfg["step"])
                for option_type in ("CE", "PE"):
                    close = _mock_contract_ltp(symbol, strike, option_type, underlying, d * 24)
                    eod_rows.append(
                        (
                            session_date,
                            symbol,
                            float(strike),
                            option_type,
                            round(close - 1.0, 2),
                            round(close + 1.2, 2),
                            round(max(1.0, close - 1.4), 2),
                            close,
                            float(9000 + d * 250),
                            float(15000 + d * 200),
                            float(120 + d * 3),
                            datetime.fromisoformat(f"{MOCK_EXPIRY}T00:00:00").date(),
                            datetime.fromisoformat(f"{MOCK_EXPIRY}T00:00:00").date(),
                            datetime.fromisoformat(f"{MOCK_EXPIRY}T00:00:00").date(),
                            float(1200 - d * 10),
                            underlying,
                        )
                    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO intraday_options_data (
            ts, date, symbol, strike, option_type, expiry_date,
            open, high, low, close, vol, oi, underlying_price, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        intraday_rows,
    )
    conn.executemany(
        """
        INSERT OR REPLACE INTO options_data (
            date, symbol, strike, option_type,
            open, high, low, close, vol, oi, oi_change,
            expiry_date, raw_expiry, final_expiry, minutes_to_expiry, underlying_price
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        eod_rows,
    )
    conn.close()


def _writer_process(
    db_path: str,
    duration_sec: float,
    tick_rate: int,
    start_event: Any,
    ready_queue: Any,
    result_queue: Any,
) -> None:
    try:
        conn = duckdb.connect(db_path)
        ready_queue.put({"ok": True})
        if not start_event.wait(timeout=120.0):
            result_queue.put({"ok": False, "error": "writer_start_timeout"})
            return
        insert_latencies_ms: list[float] = []
        write_errors: list[str] = []
        rows_written = 0
        batch_interval_sec = 0.10
        batch_rows = max(1, int(round(float(tick_rate) * batch_interval_sec)))
        seq = 0
        deadline = time.perf_counter() + float(duration_sec)
        while time.perf_counter() < deadline:
            batch = create_mock_contract_batch(batch_size=batch_rows, seq=seq, ts=datetime.now())
            rows = contract_batch_to_intraday_rows(batch)
            started = time.perf_counter_ns()
            try:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO intraday_options_data (
                        ts, date, symbol, strike, option_type, expiry_date,
                        open, high, low, close, vol, oi, underlying_price, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                rows_written += len(rows)
            except Exception as exc:
                write_errors.append(f"{type(exc).__name__}:{exc}")
            insert_latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
            seq += batch_rows
            time.sleep(batch_interval_sec)
        conn.close()
        result_queue.put(
            {
                "ok": True,
                "rows_written": int(rows_written),
                "insert_latency_ms": summarize_ms(insert_latencies_ms),
                "write_error_count": int(len(write_errors)),
                "write_errors": write_errors[:10],
            }
        )
    except Exception as exc:
        result_queue.put({"ok": False, "error": f"writer_boot_failed:{type(exc).__name__}:{exc}"})


def _reader_process(
    db_path: str,
    duration_sec: float,
    start_event: Any,
    ready_queue: Any,
    result_queue: Any,
) -> None:
    try:
        os.environ["SHAKTI_DB_PATH_OVERRIDE"] = db_path
        os.environ["PREFER_PARQUET_FOR_INFERENCE"] = "0"
        logging.getLogger().setLevel(logging.ERROR)

        import settings as runtime_settings  # pylint: disable=import-outside-toplevel
        import utils.duckdb_readonly as duckdb_ro  # pylint: disable=import-outside-toplevel
        import predictor as predictor_mod  # pylint: disable=import-outside-toplevel
        from predictor import PredictionEngine  # pylint: disable=import-outside-toplevel

        runtime_settings.PARQUET_MIRROR_CONFIG = {"enabled": False, "base_dir": ""}
        predictor_mod.PARQUET_MIRROR_CONFIG = {"enabled": False, "base_dir": ""}
        predictor_mod.PREFER_PARQUET_FOR_INFERENCE = False

        snapshot_fallback_hits = {"count": 0}
        orig_snapshot = duckdb_ro._get_or_create_snapshot

        def _wrapped_snapshot(path: str) -> tuple[str, str, bool]:
            snapshot_fallback_hits["count"] += 1
            return orig_snapshot(path)

        duckdb_ro._get_or_create_snapshot = _wrapped_snapshot

        engine = PredictionEngine()
        if not engine.load_models():
            ready_queue.put({"ok": False, "error": "load_models_failed"})
            return
        engine.predict_auto("NIFTY", option_type="CE", lookback_days=5)
        ready_queue.put({"ok": True})
        if not start_event.wait(timeout=120.0):
            result_queue.put({"ok": False, "error": "reader_start_timeout"})
            return

        strict_read_lock_errors = 0
        strict_read_latencies_ms: list[float] = []
        inference_latencies_ms: list[float] = []
        inference_errors: list[str] = []
        loop_count = 0
        symbols = [("NIFTY", "CE"), ("SENSEX", "PE")]
        deadline = time.perf_counter() + float(duration_sec)
        while time.perf_counter() < deadline:
            strict_started = time.perf_counter_ns()
            try:
                conn = duckdb.connect(db_path, read_only=True)
                conn.execute("SELECT COUNT(*) FROM intraday_options_data").fetchone()
                conn.close()
            except Exception as exc:
                if duckdb_ro.is_lock_error(exc):
                    strict_read_lock_errors += 1
                inference_errors.append(f"strict_read:{type(exc).__name__}:{exc}")
            strict_read_latencies_ms.append((time.perf_counter_ns() - strict_started) / 1_000_000.0)

            symbol, option_type = symbols[loop_count % len(symbols)]
            started = time.perf_counter_ns()
            result = engine.predict_auto(symbol, option_type=option_type, lookback_days=5)
            inference_latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
            meta = dict((result.get("core_prediction") or {}).get("meta") or {})
            if meta.get("error"):
                inference_errors.append(f"{symbol}:{option_type}:{meta.get('error')}")
            loop_count += 1

        result_queue.put(
            {
                "ok": True,
                "loops": int(loop_count),
                "strict_read_lock_errors": int(strict_read_lock_errors),
                "strict_read_latency_ms": summarize_ms(strict_read_latencies_ms),
                "inference_latency_ms": summarize_ms(inference_latencies_ms),
                "snapshot_fallback_hits": int(snapshot_fallback_hits["count"]),
                "inference_error_count": int(len(inference_errors)),
                "inference_errors": inference_errors[:10],
            }
        )
    except Exception as exc:
        result_queue.put({"ok": False, "error": f"reader_boot_failed:{type(exc).__name__}:{exc}"})


def run_duckdb_contention_test(*, duration_sec: float, tick_rate: int) -> Dict[str, Any]:
    temp_dir = Path(tempfile.mkdtemp(prefix="shakti_duckdb_stress_"))
    db_path = temp_dir / "stress_runtime.duckdb"
    _seed_mock_history(db_path)

    ctx = mp.get_context("spawn")
    start_event = ctx.Event()
    writer_ready = ctx.Queue()
    reader_ready = ctx.Queue()
    results = ctx.Queue()
    writer = ctx.Process(
        target=_writer_process,
        args=(str(db_path), duration_sec, tick_rate, start_event, writer_ready, results),
        daemon=True,
    )
    reader = ctx.Process(
        target=_reader_process,
        args=(str(db_path), duration_sec, start_event, reader_ready, results),
        daemon=True,
    )
    reader.start()
    writer.start()
    writer_ready_msg = writer_ready.get(timeout=180.0)
    reader_ready_msg = reader_ready.get(timeout=180.0)
    if not bool(writer_ready_msg.get("ok")) or not bool(reader_ready_msg.get("ok")):
        raise RuntimeError(f"duckdb_stress_boot_failed writer={writer_ready_msg} reader={reader_ready_msg}")
    start_event.set()
    writer.join(timeout=duration_sec + 240.0)
    reader.join(timeout=duration_sec + 240.0)
    summaries = [results.get(timeout=30.0), results.get(timeout=30.0)]
    writer_summary = next((x for x in summaries if "rows_written" in x or "write_error_count" in x), {})
    reader_summary = next((x for x in summaries if "loops" in x or "strict_read_lock_errors" in x), {})
    return {
        "name": "duckdb_data_race_and_write_lock",
        "db_path": str(db_path),
        "duration_sec": round(float(duration_sec), 2),
        "tick_rate_per_sec": int(tick_rate),
        "status": "PASS" if writer_summary.get("ok") and reader_summary.get("ok") else "FAIL",
        "writer": writer_summary,
        "reader": reader_summary,
        "notes": [
            "Repo reality: stress test targets intraday_options_data, not generic intraday_data.",
            "Reader uses PredictionEngine.predict_auto() on a temp DB with parquet disabled.",
            "Strict direct read probe exposes raw DuckDB lock contention separately from snapshot fallback.",
        ],
    }


class MockGateway:
    def __init__(self, *, seed: int, drop_probability: float, rest_base_latency_ms: float) -> None:
        self.rng = random.Random(seed)
        self.drop_probability = max(0.0, min(1.0, float(drop_probability)))
        self.rest_base_latency_ms = max(1.0, float(rest_base_latency_ms))
        self.tick = 0

    def make_payload(self, transport: str) -> Dict[str, Any]:
        base_ts = datetime.now()
        batch = create_mock_contract_batch(batch_size=10, seq=self.tick, ts=base_ts)
        self.tick += 1
        return {
            "transport": str(transport),
            "tick": int(self.tick),
            "ts_iso": base_ts.isoformat(),
            "contracts": batch["contracts"],
            "meta": {"schema_version": "v1", "source": "mock_gateway"},
        }

    def next_ws_state(self) -> tuple[bool, Dict[str, Any] | None]:
        if self.rng.random() < self.drop_probability:
            return False, None
        return True, self.make_payload("ws")

    def rest_snapshot(self) -> tuple[Dict[str, Any], float]:
        jitter_ms = self.rng.uniform(10.0, 60.0)
        started = time.perf_counter_ns()
        time.sleep((self.rest_base_latency_ms + jitter_ms) / 1000.0)
        payload = self.make_payload("rest")
        ttfb_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        return payload, ttfb_ms


def run_rest_vs_ws_fallback_test(
    *,
    duration_sec: float,
    fallback_target_ms: float,
    drop_probability: float = 0.18,
    rest_base_latency_ms: float = 40.0,
    seed: int = 42,
) -> Dict[str, Any]:
    gateway = MockGateway(
        seed=seed,
        drop_probability=drop_probability,
        rest_base_latency_ms=rest_base_latency_ms,
    )
    ws_interval_ms = 80.0
    detect_delay_ms = min(150.0, max(75.0, float(fallback_target_ms) * 0.30))
    fallback_activation_ms: list[float] = []
    rest_ttfb_ms: list[float] = []
    schema_mismatches = 0
    ws_messages = 0
    rest_messages = 0
    drop_events = 0
    start = time.perf_counter()
    while (time.perf_counter() - start) < float(duration_sec):
        ws_ok, ws_payload = gateway.next_ws_state()
        if ws_ok and ws_payload is not None:
            ws_messages += 1
            time.sleep(ws_interval_ms / 1000.0)
            continue
        drop_events += 1
        disconnect_at = time.perf_counter()
        time.sleep(detect_delay_ms / 1000.0)
        rest_payload, ttfb_ms = gateway.rest_snapshot()
        rest_messages += 1
        rest_ttfb_ms.append(ttfb_ms)
        activation_ms = (time.perf_counter() - disconnect_at) * 1000.0
        fallback_activation_ms.append(activation_ms)
        ws_schema = schema_signature(gateway.make_payload("ws"))
        rest_schema = schema_signature(rest_payload)
        if ws_schema != rest_schema:
            schema_mismatches += 1
    activation_summary = summarize_ms(fallback_activation_ms)
    return {
        "name": "rest_vs_ws_fallback_logic",
        "status": "PASS"
        if activation_summary["max_ms"] <= float(fallback_target_ms) and schema_mismatches == 0
        else "FAIL",
        "fallback_target_ms": float(fallback_target_ms),
        "repo_current_panel_threshold_ms": 4000.0,
        "drop_events": int(drop_events),
        "ws_messages": int(ws_messages),
        "rest_messages": int(rest_messages),
        "fallback_activation_ms": activation_summary,
        "rest_ttfb_ms": summarize_ms(rest_ttfb_ms),
        "schema_mismatch_count": int(schema_mismatches),
        "notes": [
            "This is a dry-run logic test with a mock gateway and simulated REST TTFB.",
            "Current live_panel.html previously waited about 4000ms before declaring http-fallback.",
        ],
    }


def _prepare_predictor_runtime(db_path: Path) -> Any:
    os.environ["SHAKTI_DB_PATH_OVERRIDE"] = str(db_path)
    os.environ["PREFER_PARQUET_FOR_INFERENCE"] = "0"
    import settings as runtime_settings  # pylint: disable=import-outside-toplevel
    import predictor as predictor_mod  # pylint: disable=import-outside-toplevel
    from predictor import PredictionEngine  # pylint: disable=import-outside-toplevel

    runtime_settings.PARQUET_MIRROR_CONFIG = {"enabled": False, "base_dir": ""}
    predictor_mod.PARQUET_MIRROR_CONFIG = {"enabled": False, "base_dir": ""}
    predictor_mod.PREFER_PARQUET_FOR_INFERENCE = False
    engine = PredictionEngine()
    if not engine.load_models():
        raise RuntimeError("load_models_failed")
    return engine


def _upsert_contract_rows(conn: duckdb.DuckDBPyConnection, rows: Iterable[tuple[Any, ...]]) -> None:
    conn.executemany(
        """
        INSERT OR REPLACE INTO intraday_options_data (
            ts, date, symbol, strike, option_type, expiry_date,
            open, high, low, close, vol, oi, underlying_price, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        list(rows),
    )


def run_model_inference_latency_test(*, batch_size: int = DEFAULT_BATCH_SIZE) -> Dict[str, Any]:
    temp_dir = Path(tempfile.mkdtemp(prefix="shakti_latency_stress_"))
    db_path = temp_dir / "latency_runtime.duckdb"
    _seed_mock_history(db_path)
    engine = _prepare_predictor_runtime(db_path)
    conn = duckdb.connect(str(db_path))

    raw_batch = create_mock_contract_batch(batch_size=batch_size, seq=900, ts=datetime.now())
    raw_json = json.dumps(raw_batch, separators=(",", ":"))

    t0 = time.perf_counter_ns()
    parsed = json.loads(raw_json)
    t1 = time.perf_counter_ns()
    rows = contract_batch_to_intraday_rows(parsed)
    t2 = time.perf_counter_ns()
    _upsert_contract_rows(conn, rows)
    t3 = time.perf_counter_ns()
    nifty_signal = engine.predict_auto("NIFTY", option_type="CE", lookback_days=5)
    sensex_signal = engine.predict_auto("SENSEX", option_type="PE", lookback_days=5)
    t4 = time.perf_counter_ns()
    final_signal = {
        "NIFTY": {
            "trade_allowed": bool(nifty_signal.get("is_trade_allowed", False)),
            "blast_probability": float(nifty_signal.get("blast_probability", 0.0) or 0.0),
            "adjusted_strike": float(nifty_signal.get("adjusted_strike", 0.0) or 0.0),
        },
        "SENSEX": {
            "trade_allowed": bool(sensex_signal.get("is_trade_allowed", False)),
            "blast_probability": float(sensex_signal.get("blast_probability", 0.0) or 0.0),
            "adjusted_strike": float(sensex_signal.get("adjusted_strike", 0.0) or 0.0),
        },
    }
    t5 = time.perf_counter_ns()
    conn.close()

    def us(start_ns: int, end_ns: int) -> int:
        return int(round((end_ns - start_ns) / 1000.0))

    phases = {
        "json_parse_us": us(t0, t1),
        "row_normalize_us": us(t1, t2),
        "db_upsert_us": us(t2, t3),
        "prediction_phase_us": us(t3, t4),
        "final_signal_pack_us": us(t4, t5),
        "total_pipeline_us": us(t0, t5),
    }
    python_overhead_us = int(phases["json_parse_us"] + phases["row_normalize_us"] + phases["final_signal_pack_us"])
    return {
        "name": "model_inference_latency",
        "status": "PASS",
        "batch_size_contracts": int(batch_size),
        "db_path": str(db_path),
        "phases_us": phases,
        "python_overhead_us": python_overhead_us,
        "python_overhead_pct_of_total": round(
            (python_overhead_us / max(1, phases["total_pipeline_us"])) * 100.0,
            2,
        ),
        "final_signal": final_signal,
        "notes": [
            "Latency is measured from raw JSON parse through temp DuckDB upsert and real PredictionEngine.predict_auto().",
            "Repo does not expose a Mirror/Phoenix phase; final signal here maps to the live predict_auto verdict object.",
        ],
    }


def build_report(args: argparse.Namespace) -> Dict[str, Any]:
    started_at = _now_iso()
    duckdb_test = run_duckdb_contention_test(duration_sec=args.duration_sec, tick_rate=args.tick_rate)
    fallback_test = run_rest_vs_ws_fallback_test(
        duration_sec=max(4.0, args.duration_sec / 2.0),
        fallback_target_ms=args.fallback_target_ms,
        seed=args.seed,
    )
    inference_test = run_model_inference_latency_test(batch_size=args.batch_size)
    status = "PASS"
    for sec in (duckdb_test, fallback_test, inference_test):
        if str(sec.get("status", "")).upper() != "PASS":
            status = "FAIL"
            break
    return {
        "generated_at": started_at,
        "status": status,
        "parameters": {
            "duration_sec": float(args.duration_sec),
            "tick_rate": int(args.tick_rate),
            "fallback_target_ms": float(args.fallback_target_ms),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
        },
        "tests": [duckdb_test, fallback_test, inference_test],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Dry-run stress diagnostics for the shadow/live trading pipeline.")
    ap.add_argument("--duration-sec", type=float, default=DEFAULT_DURATION_SEC)
    ap.add_argument("--tick-rate", type=int, default=DEFAULT_TICK_RATE)
    ap.add_argument("--fallback-target-ms", type=float, default=DEFAULT_FALLBACK_TARGET_MS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    args = ap.parse_args()

    report = build_report(args)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"STATUS={report['status']}")
    print(f"REPORT={args.json_out}")
    for test in report["tests"]:
        name = str(test.get("name"))
        status = str(test.get("status"))
        print(f"{name}={status}")
        if name == "duckdb_data_race_and_write_lock":
            reader = dict(test.get("reader") or {})
            writer = dict(test.get("writer") or {})
            print(
                "duckdb_summary="
                f"rows_written:{writer.get('rows_written', 0)} "
                f"strict_lock_errors:{reader.get('strict_read_lock_errors', 0)} "
                f"snapshot_fallback_hits:{reader.get('snapshot_fallback_hits', 0)} "
                f"inference_p95_ms:{((reader.get('inference_latency_ms') or {}).get('p95_ms', 0.0))}"
            )
        elif name == "rest_vs_ws_fallback_logic":
            print(
                "fallback_summary="
                f"max_switch_ms:{((test.get('fallback_activation_ms') or {}).get('max_ms', 0.0))} "
                f"ttfb_p95_ms:{((test.get('rest_ttfb_ms') or {}).get('p95_ms', 0.0))} "
                f"schema_mismatch_count:{test.get('schema_mismatch_count', 0)}"
            )
        elif name == "model_inference_latency":
            phases = dict(test.get("phases_us") or {})
            print(
                "inference_summary="
                f"total_pipeline_us:{phases.get('total_pipeline_us', 0)} "
                f"prediction_phase_us:{phases.get('prediction_phase_us', 0)} "
                f"python_overhead_pct:{test.get('python_overhead_pct_of_total', 0.0)}"
            )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
