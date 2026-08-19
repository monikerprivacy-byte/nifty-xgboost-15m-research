#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DATA_DIR = ROOT / "data"
CFG_PATH = DATA_DIR / "live_gateway_config.json"
LATEST_PATH = LOGS_DIR / "live_market_dump_latest.json"
DEFAULT_PID_PATH = LOGS_DIR / "live_market_dump.pid"
SNAPSHOT_PATH = DATA_DIR / "live_intraday_snapshots.jsonl"

WATCH_JSON = {
    "live_health": LOGS_DIR / "live_health.json",
    "last_sync_status": DATA_DIR / "last_sync_status.json",
    "last_sync_status_live": DATA_DIR / "last_sync_status_live.json",
}
CAPTURE_MODE_SET = {"full_rows", "events_only", "mechanics_compact"}


def default_api_base() -> str:
    env_base = str(os.getenv("LIVE_GATEWAY_API_BASE", "") or "").strip()
    if env_base:
        return env_base
    port = str(os.getenv("PORT", "8088") or "8088").strip()
    if not port.isdigit():
        port = "8088"
    return f"http://127.0.0.1:{port}"


def default_capture_mode() -> str:
    raw = str(
        os.getenv("LIVE_MARKET_DUMP_CAPTURE_MODE", "mechanics_compact") or "mechanics_compact"
    ).strip().lower()
    if raw not in CAPTURE_MODE_SET:
        return "mechanics_compact"
    return raw


def now_tz(tz_name: str) -> datetime:
    return datetime.now(ZoneInfo(tz_name))


def parse_local_datetime(raw: Any, tz_name: str) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(tz_name))
    return dt.astimezone(ZoneInfo(tz_name))


def parse_clock_today(clock_hhmm: str, tz_name: str) -> datetime:
    now_local = now_tz(tz_name)
    hh, mm = [int(x) for x in str(clock_hhmm).strip().split(":", 1)]
    return now_local.replace(hour=hh, minute=mm, second=0, microsecond=0)


def parse_deadline(clock_hhmm: str, tz_name: str) -> datetime:
    now_local = now_tz(tz_name)
    target = parse_clock_today(clock_hhmm, tz_name)
    if target <= now_local:
        target = target + timedelta(days=1)
    return target


def resolve_output_paths(
    *,
    output_jsonl_arg: str,
    output_summary_arg: str,
    output_dir_arg: str,
    tz_name: str,
    stamp: Optional[str] = None,
) -> tuple[Path, Path]:
    resolved_stamp = str(stamp or now_tz(tz_name).strftime("%Y%m%d_%H%M%S"))
    base_dir = (
        Path(str(output_dir_arg)).expanduser().resolve()
        if str(output_dir_arg).strip()
        else LOGS_DIR.resolve()
    )
    output_jsonl = (
        Path(str(output_jsonl_arg)).expanduser().resolve()
        if str(output_jsonl_arg).strip()
        else (base_dir / f"live_market_dump_{resolved_stamp}.jsonl").resolve()
    )
    output_summary = (
        Path(str(output_summary_arg)).expanduser().resolve()
        if str(output_summary_arg).strip()
        else (base_dir / f"live_market_dump_{resolved_stamp}.json").resolve()
    )
    return output_jsonl, output_summary


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        return None
    return None


def read_performance_mode_from_config() -> str:
    cfg = load_json(CFG_PATH)
    raw = str((cfg or {}).get("performance_mode", "normal") or "normal").strip().lower()
    if raw not in {"normal", "low_cpu", "emergency_cool"}:
        return "normal"
    return raw


def recommended_dump_poll_sec(base_poll_sec: float, mode: str) -> float:
    raw = str(mode or "normal").strip().lower()
    if raw == "emergency_cool":
        return max(float(base_poll_sec), 30.0)
    if raw == "low_cpu":
        return max(float(base_poll_sec), 15.0)
    return max(3.0, float(base_poll_sec))


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True, default=str), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True, default=str))
        f.write("\n")


class SnapshotFollower:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0

    def init_to_eof(self) -> None:
        try:
            self.offset = int(self.path.stat().st_size)
        except Exception:
            self.offset = 0

    def read_new_lines(self) -> list[str]:
        if not self.path.exists():
            return []
        try:
            size = int(self.path.stat().st_size)
            if size < self.offset:
                self.offset = 0
            with self.path.open("rb") as fh:
                fh.seek(self.offset)
                raw = fh.read()
                self.offset = fh.tell()
            if not raw:
                return []
            return [ln.strip() for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
        except Exception:
            return []


class DumpRecorder:
    def __init__(
        self,
        *,
        output_jsonl: Path,
        output_summary: Path,
        start_at: datetime,
        deadline: datetime,
        poll_sec: float,
        api_base: str,
        pid_path: Path,
        tz_name: str,
        snapshot_path: Path,
        capture_mode: str = "events_only",
    ) -> None:
        self.output_jsonl = output_jsonl
        self.output_summary = output_summary
        self.start_at = start_at
        self.deadline = deadline
        self.poll_sec = max(3.0, float(poll_sec))
        self.current_poll_sec = max(3.0, float(poll_sec))
        self.api_base = api_base.rstrip("/")
        self.pid_path = pid_path
        self.tz_name = tz_name
        self.capture_mode = str(capture_mode or "events_only").strip().lower()
        if self.capture_mode not in CAPTURE_MODE_SET:
            self.capture_mode = "mechanics_compact"
        self.row_copy_enabled = self.capture_mode == "full_rows"
        self.mechanics_compact_enabled = self.capture_mode == "mechanics_compact"
        self.stop_flag = False
        self.records_written = 0
        self.compact_records_written = 0
        self.observed_snapshot_rows = 0
        self.parse_failures = 0
        self.last_record: Optional[Dict[str, Any]] = None
        self.latest_files: Dict[str, Any] = {}
        self.symbols_seen_today: set[str] = set()
        self.follower = SnapshotFollower(snapshot_path)
        self.event_records_written = 0
        self.runtime_gap_events: list[Dict[str, Any]] = []
        self.last_runtime_event: Optional[Dict[str, Any]] = None
        self.last_snapshot_dt: Optional[datetime] = None
        self.break_gap_sec = max(15.0, float(os.getenv("LIVE_MARKET_DUMP_BREAK_GAP_SEC", "30") or 30))

    def _compact_snapshot_payload(self, row: Dict[str, Any], dt: datetime) -> Dict[str, Any]:
        return {
            "record_type": "snapshot_mechanics_compact",
            "ts": round(float(dt.timestamp()), 3),
            "ts_iso": dt.isoformat(),
            "symbol": str(row.get("symbol", "") or "").strip().upper(),
            "side": str(row.get("side") or row.get("option_type") or "").strip().upper(),
            "selected_side": str(row.get("selected_side", "") or "").strip().upper(),
            "bias_side": str(row.get("bias_side", "") or "").strip().upper(),
            "trade": str(row.get("trade", "") or ""),
            "is_allowed": bool(row.get("is_allowed", False)),
            "entry_block_reason": str(row.get("entry_block_reason", "") or ""),
            "confidence_pct": row.get("confidence_pct"),
            "selection_confidence_pct": row.get("selection_confidence_pct"),
            "composite_confidence_pct": row.get("composite_confidence_pct"),
            "selected_contract_key": str(row.get("selected_contract_key", "") or ""),
            "strike": row.get("strike"),
            "expiry_date": row.get("expiry_date"),
            "underlying": row.get("underlying"),
            "contract_ltp": row.get("contract_ltp"),
            "underlying_source": str(row.get("underlying_source", "") or ""),
            "contract_source": str(row.get("contract_source", "") or ""),
            "signal_age_sec": row.get("signal_age_sec"),
            "signal_refresh_age_sec": row.get("signal_refresh_age_sec"),
            "signal_origin_age_sec": row.get("signal_origin_age_sec"),
            "prediction_contract_engine_mode": str(
                row.get("prediction_contract_engine_mode", "") or ""
            ),
            "prediction_contract_publish_grade": str(
                row.get("prediction_contract_publish_grade", "") or ""
            ),
            "prediction_contract_publish_score_pct": row.get("prediction_contract_publish_score_pct"),
            "prediction_contract_gate_state": str(row.get("prediction_contract_gate_state", "") or ""),
            "prediction_contract_gate_reason": str(row.get("prediction_contract_gate_reason", "") or ""),
            "side_confidence_pct": row.get("side_confidence_pct"),
            "path_confidence_pct": row.get("path_confidence_pct"),
            "execution_confidence_pct": row.get("execution_confidence_pct"),
            "timing_confidence_pct": row.get("timing_confidence_pct"),
            "target_confidence_1p3x_pct": row.get("target_confidence_1p3x_pct"),
            "target_confidence_1p5x_pct": row.get("target_confidence_1p5x_pct"),
            "target_confidence_2p0x_pct": row.get("target_confidence_2p0x_pct"),
            "eta_1p3x_p50_min": row.get("eta_1p3x_p50_min"),
            "eta_1p5x_p50_min": row.get("eta_1p5x_p50_min"),
            "eta_2p0x_p50_min": row.get("eta_2p0x_p50_min"),
            "entry_option_fair_price": row.get("entry_option_fair_price"),
            "entry_option_max_pay": row.get("entry_option_max_pay"),
            "mechanics_impact_flow_signed": row.get("mechanics_impact_flow_signed"),
            "mechanics_impact_depth_stress_pct": row.get("mechanics_impact_depth_stress_pct"),
            "mechanics_stress_score_pct": row.get("mechanics_stress_score_pct"),
            "mechanics_replenishment_pct": row.get("mechanics_replenishment_pct"),
            "mechanics_fragility_pct": row.get("mechanics_fragility_pct"),
            "mechanics_inventory_pressure_signed": row.get("mechanics_inventory_pressure_signed"),
            "mechanics_execution_friction_pct": row.get("mechanics_execution_friction_pct"),
            "mechanics_pin_risk_pct": row.get("mechanics_pin_risk_pct"),
            "mechanics_cross_asset_agreement_pct": row.get("mechanics_cross_asset_agreement_pct"),
            "mechanics_selected_side_alignment_signed": row.get("mechanics_selected_side_alignment_signed"),
            "mechanics_session_regime": str(row.get("mechanics_session_regime", "") or ""),
            "soft_risk_tier": str(row.get("soft_risk_tier", "") or ""),
            "soft_risk_score": row.get("soft_risk_score"),
            "soft_risk_score_pct": row.get("soft_risk_score_pct"),
            "suggested_size_mult": row.get("suggested_size_mult"),
            "tier_action_note": str(row.get("tier_action_note", "") or ""),
            "soft_risk_profile_name": str(row.get("soft_risk_profile_name", "") or ""),
            "soft_risk_observer_only": bool(row.get("soft_risk_observer_only", False)),
            "auto_virtual_trade_class": str(row.get("auto_virtual_trade_class", "") or ""),
            "auto_virtual_trade_state": str(row.get("auto_virtual_trade_state", "") or ""),
            "auto_virtual_trade_reason": str(row.get("auto_virtual_trade_reason", "") or ""),
            "dump_quality_class": str(row.get("dump_quality_class", "") or ""),
            "dump_quality_allow_learning": bool(row.get("dump_quality_allow_learning", False)),
            "source_alignment_truth_tier": str(row.get("source_alignment_truth_tier", "") or ""),
        }

    def check_existing_pid(self) -> None:
        if not self.pid_path.exists():
            return
        try:
            raw = self.pid_path.read_text(encoding="utf-8").strip()
            old_pid = int(raw)
            os.kill(old_pid, 0)
        except Exception:
            return
        raise RuntimeError(f"dump_recorder_already_running pid={old_pid}")

    def write_pid(self) -> None:
        self.pid_path.parent.mkdir(parents=True, exist_ok=True)
        self.pid_path.write_text(str(os.getpid()), encoding="utf-8")

    def remove_pid(self) -> None:
        try:
            if self.pid_path.exists():
                self.pid_path.unlink()
        except Exception:
            pass

    def on_signal(self, signum: int, _frame: Any) -> None:
        self.stop_flag = True

    def refresh_watch_json(self) -> None:
        out: Dict[str, Any] = {}
        for name, path in WATCH_JSON.items():
            obj = load_json(path)
            if obj is not None:
                out[name] = obj
        self.latest_files = out

    def closed_session_stop_reason(self, now_local: Optional[datetime] = None) -> str:
        live_health = self.latest_files.get("live_health", {})
        if not isinstance(live_health, dict):
            return ""
        phase = str(live_health.get("market_session_phase", "") or "").strip().upper()
        market_open_now = bool(live_health.get("market_open_now", False))
        if market_open_now:
            return ""
        if phase not in {"CLOSED", "POST_CLOSE", "POSTCLOSE", "SESSION_CLOSED"}:
            return ""
        now_local = now_local or now_tz(self.tz_name)
        checked_at = parse_local_datetime(live_health.get("checked_at"), self.tz_name)
        if checked_at is not None and checked_at.date() != now_local.date():
            return ""
        if now_local < self.start_at:
            return ""
        return "market_closed_session"

    def _parse_snapshot_time(self, row: Dict[str, Any]) -> Optional[datetime]:
        ts_iso = str(row.get("ts_iso", "") or "").strip()
        if not ts_iso:
            return None
        try:
            dt = datetime.fromisoformat(ts_iso)
        except Exception:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo(self.tz_name))
        return dt.astimezone(ZoneInfo(self.tz_name))

    def _append_runtime_event(self, event: str, *, ts_dt: Optional[datetime] = None, **extra: Any) -> None:
        dt = ts_dt or now_tz(self.tz_name)
        payload: Dict[str, Any] = {
            "record_type": "runtime_event",
            "event": str(event or "").strip() or "runtime_event",
            "ts": round(float(dt.timestamp()), 3),
            "ts_iso": dt.isoformat(),
            "note": str(extra.pop("note", "") or ""),
        }
        payload.update(extra)
        append_jsonl(self.output_jsonl, payload)
        self.event_records_written += 1
        self.last_runtime_event = dict(payload)
        self.runtime_gap_events.append(
            {
                "event": payload.get("event"),
                "ts_iso": payload.get("ts_iso"),
                "note": payload.get("note"),
                "gap_sec": payload.get("gap_sec"),
            }
        )
        if len(self.runtime_gap_events) > 20:
            self.runtime_gap_events = self.runtime_gap_events[-20:]

    def _snapshot_source_truth(self) -> Dict[str, Any]:
        path = self.follower.path
        out: Dict[str, Any] = {
            "path_exists": bool(path.exists()),
            "latest_session_date": "",
            "session_rows": 0,
            "unique_symbol_ts_rows": 0,
            "duplicate_symbol_ts_rows": 0,
            "symbols_seen_count": 0,
            "latest_record_at": "",
            "latest_symbol": "",
        }
        if not path.exists():
            return out
        sessions: Dict[str, Dict[str, Any]] = {}
        try:
            with path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    line = str(raw_line or "").strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(item, dict):
                        continue
                    ts_iso = str(item.get("ts_iso") or item.get("ts") or "").strip()
                    if len(ts_iso) < 10 or ts_iso[4:5] != "-" or ts_iso[7:8] != "-":
                        continue
                    session_date = ts_iso[:10]
                    symbol = str(item.get("symbol") or "").strip().upper()
                    bucket = sessions.setdefault(
                        session_date,
                        {
                            "rows": 0,
                            "keys": set(),
                            "symbols": set(),
                            "latest_record_at": "",
                            "latest_symbol": "",
                        },
                    )
                    bucket["rows"] = int(bucket.get("rows", 0) or 0) + 1
                    if symbol:
                        bucket["symbols"].add(symbol)
                        bucket["keys"].add(f"{ts_iso}|{symbol}")
                    if ts_iso >= str(bucket.get("latest_record_at") or ""):
                        bucket["latest_record_at"] = ts_iso
                        bucket["latest_symbol"] = symbol
        except Exception as e:
            out["error"] = f"{type(e).__name__}:{e}"
            return out
        if not sessions:
            return out
        latest_session_date = sorted(sessions.keys())[-1]
        latest_bucket = sessions.get(latest_session_date) or {}
        rows = int(latest_bucket.get("rows", 0) or 0)
        unique_rows = int(len(latest_bucket.get("keys") or set()))
        duplicate_rows = max(0, rows - unique_rows)
        out.update(
            {
                "latest_session_date": str(latest_session_date or ""),
                "session_rows": int(rows),
                "unique_symbol_ts_rows": int(unique_rows),
                "duplicate_symbol_ts_rows": int(duplicate_rows),
                "symbols_seen_count": int(len(latest_bucket.get("symbols") or set())),
                "latest_record_at": str(latest_bucket.get("latest_record_at") or ""),
                "latest_symbol": str(latest_bucket.get("latest_symbol") or ""),
            }
        )
        return out

    def capture_new_snapshot_lines(self) -> None:
        for line in self.follower.read_new_lines():
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    self.parse_failures += 1
                    continue
                dt = self._parse_snapshot_time(row)
                if dt is None:
                    self.parse_failures += 1
                    continue
                if dt < self.start_at or dt > self.deadline:
                    continue
                if self.last_snapshot_dt is not None:
                    gap_sec = max(0.0, (dt - self.last_snapshot_dt).total_seconds())
                    if gap_sec >= self.break_gap_sec:
                        self._append_runtime_event(
                            "runtime_gap_marker",
                            ts_dt=dt,
                            note="live_snapshot_gap_detected_possible_panel_restart_or_runtime_break",
                            gap_sec=round(float(gap_sec), 3),
                        )
                self.observed_snapshot_rows += 1
                if self.row_copy_enabled:
                    append_jsonl(self.output_jsonl, row)
                    self.records_written += 1
                elif self.mechanics_compact_enabled:
                    compact_row = self._compact_snapshot_payload(row, dt)
                    append_jsonl(self.output_jsonl, compact_row)
                    self.records_written += 1
                    self.compact_records_written += 1
                sym = str(row.get("symbol", "") or "").strip().upper()
                if sym:
                    self.symbols_seen_today.add(sym)
                self.last_record = {
                    "ts_iso": row.get("ts_iso"),
                    "symbol": row.get("symbol"),
                    "side": row.get("side") or row.get("option_type"),
                    "confidence_pct": row.get("confidence_pct"),
                    "underlying": row.get("underlying"),
                    "underlying_source": row.get("underlying_source"),
                    "contract_source": row.get("contract_source"),
                }
                self.last_snapshot_dt = dt
            except Exception:
                self.parse_failures += 1

    def summary_payload(self, finished: bool = False, stop_reason: str = "") -> Dict[str, Any]:
        live_health = self.latest_files.get("live_health", {}) if isinstance(self.latest_files.get("live_health", {}), dict) else {}
        last_sync_live = self.latest_files.get("last_sync_status_live", {}) if isinstance(self.latest_files.get("last_sync_status_live", {}), dict) else {}
        snapshot_truth = self._snapshot_source_truth()
        now_local = now_tz(self.tz_name)
        now_iso = now_local.isoformat()
        sync_written_dt = parse_local_datetime(last_sync_live.get("written_at"), self.tz_name)
        sync_age_sec = (
            max(0.0, (now_local - sync_written_dt).total_seconds())
            if sync_written_dt is not None
            else None
        )
        sync_stale_reason = str(last_sync_live.get("stale_reason", "") or "").strip()
        sync_stale_artifact = bool(last_sync_live.get("stale_artifact", False))
        if not sync_stale_artifact and sync_written_dt is not None and sync_written_dt.date() != now_local.date():
            sync_stale_artifact = True
            if not sync_stale_reason:
                sync_stale_reason = "written_date_mismatch"
        sync_stale_checked_at = str(
            last_sync_live.get("stale_checked_at")
            or (now_iso if sync_stale_artifact else "")
        )
        last_write_at = str((self.last_record or {}).get("ts_iso", "") or "")
        last_activity_at = str((self.last_runtime_event or {}).get("ts_iso", "") or last_write_at or "")
        end_at = last_activity_at if (finished and last_activity_at) else (now_iso if finished else "")
        if self.records_written > 0:
            capture_activity_status = "CAPTURED"
        elif self.observed_snapshot_rows > 0 and not self.row_copy_enabled:
            capture_activity_status = "EVENTS_ONLY_CAPTURED"
        elif int(snapshot_truth.get("session_rows", 0) or 0) > 0:
            capture_activity_status = "SOURCE_PREEXISTING_ROWS"
        else:
            capture_activity_status = "BLIND"
        return {
            "capture_name": "live_market_dump",
            "captured_for": "today_live_panel_session",
            "timezone": self.tz_name,
            "api_base": self.api_base,
            "capture_mode": self.capture_mode,
            "row_copy_enabled": bool(self.row_copy_enabled),
            "mechanics_compact_enabled": bool(self.mechanics_compact_enabled),
            "performance_mode": read_performance_mode_from_config(),
            "current_poll_sec": round(float(self.current_poll_sec), 3),
            "start_at": self.start_at.isoformat(),
            "end_at": end_at,
            "deadline": self.deadline.isoformat(),
            "now": now_iso,
            "snapshot_source_path": str(self.follower.path),
            "jsonl_path": str(self.output_jsonl),
            "summary_path": str(self.output_summary),
            "latest_alias": str(LATEST_PATH),
            "records_written": int(self.records_written),
            "compact_records_written": int(self.compact_records_written),
            "observed_snapshot_rows": int(self.observed_snapshot_rows),
            "event_records_written": int(self.event_records_written),
            "last_write_at": last_write_at,
            "last_activity_at": last_activity_at,
            "capture_activity_status": capture_activity_status,
            "parse_failures": int(self.parse_failures),
            "symbols_seen_today": sorted(self.symbols_seen_today),
            "finished": bool(finished),
            "stop_reason": str(stop_reason),
            "last_record": self.last_record,
            "runtime_gap_event_count": int(len(self.runtime_gap_events)),
            "last_runtime_event": self.last_runtime_event,
            "runtime_gap_events": list(self.runtime_gap_events[-10:]),
            "latest_live_health": {
                "checked_at": live_health.get("checked_at"),
                "market_open_now": live_health.get("market_open_now"),
                "market_session_phase": live_health.get("market_session_phase"),
                "prediction_loop_mode": live_health.get("prediction_loop_mode"),
                "quote_capture_live": live_health.get("quote_capture_live"),
                "intraday_max_ts": live_health.get("intraday_max_ts"),
                "intraday_data_age_sec": live_health.get("intraday_data_age_sec"),
                "lag_detected": live_health.get("lag_detected"),
                "lagging_symbol_count": live_health.get("lagging_symbol_count"),
                "feed_quality_poor_count": live_health.get("feed_quality_poor_count"),
                "errors_count": live_health.get("errors_count"),
            },
            "latest_sync_live": {
                "sync_completion_status": last_sync_live.get("sync_completion_status"),
                "sync_pending_message": last_sync_live.get("sync_pending_message"),
                "rows_inserted": last_sync_live.get("rows_inserted"),
                "contracts_processed": last_sync_live.get("contracts_processed"),
                "pending_contracts": last_sync_live.get("pending_contracts"),
                "written_at": last_sync_live.get("written_at"),
                "age_sec": round(float(sync_age_sec), 3) if sync_age_sec is not None else None,
                "stale_artifact": bool(sync_stale_artifact),
                "stale_reason": str(sync_stale_reason),
                "stale_checked_at": sync_stale_checked_at,
            },
            "snapshot_source_truth": snapshot_truth,
        }

    def flush_summary(self, finished: bool = False, stop_reason: str = "") -> None:
        payload = self.summary_payload(finished=finished, stop_reason=stop_reason)
        atomic_write_json(self.output_summary, payload)
        atomic_write_json(LATEST_PATH, payload)

    def run(self) -> int:
        self.check_existing_pid()
        self.write_pid()
        self.follower.init_to_eof()

        signal.signal(signal.SIGINT, self.on_signal)
        signal.signal(signal.SIGTERM, self.on_signal)

        self.refresh_watch_json()
        immediate_stop_reason = self.closed_session_stop_reason(now_tz(self.tz_name))
        if immediate_stop_reason:
            self.flush_summary(finished=True, stop_reason=immediate_stop_reason)
            return 0
        self.flush_summary()
        self._append_runtime_event(
            "recorder_session_started",
            ts_dt=now_tz(self.tz_name),
            note="market_dump_session_started_new_runtime_window",
            capture_mode=self.capture_mode,
        )
        stop_reason = ""
        try:
            while True:
                now_local = now_tz(self.tz_name)
                if now_local >= self.deadline:
                    stop_reason = "deadline_reached"
                    break
                if self.stop_flag:
                    stop_reason = "signal_stop"
                    break

                self.refresh_watch_json()
                stop_reason = self.closed_session_stop_reason(now_local)
                if stop_reason:
                    break
                if now_local >= self.start_at:
                    self.capture_new_snapshot_lines()
                self.current_poll_sec = recommended_dump_poll_sec(
                    self.poll_sec,
                    read_performance_mode_from_config(),
                )
                self.flush_summary()
                time.sleep(self.current_poll_sec)

            if not stop_reason:
                stop_reason = "stopped"
            self._append_runtime_event(
                "recorder_session_finished",
                ts_dt=now_tz(self.tz_name),
                note="market_dump_session_finished",
                stop_reason=stop_reason,
                capture_mode=self.capture_mode,
            )
            self.refresh_watch_json()
            self.flush_summary(finished=True, stop_reason=stop_reason)
            return 0
        finally:
            self.remove_pid()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Capture full-day live market dump from the snapshot file.")
    p.add_argument("--start-clock", default="09:15", help="Local market dump start clock HH:MM")
    p.add_argument("--deadline", default="15:30", help="Local target clock time HH:MM")
    p.add_argument("--tz", default="Asia/Kolkata", help="Timezone name")
    p.add_argument("--poll-sec", type=float, default=5.0, help="Polling interval in seconds")
    p.add_argument("--api-base", default=default_api_base(), help="Live gateway API base (metadata only)")
    p.add_argument("--output-dir", default="", help="Optional directory for generated dump json/jsonl files")
    p.add_argument("--output-jsonl", default="", help="JSONL output path")
    p.add_argument("--output-summary", default="", help="Summary JSON output path")
    p.add_argument("--pid-file", default=str(DEFAULT_PID_PATH), help="PID file path")
    p.add_argument(
        "--capture-mode",
        default=default_capture_mode(),
        choices=sorted(CAPTURE_MODE_SET),
        help=(
            "Recorder mode: full_rows duplicates all snapshot rows, "
            "mechanics_compact writes lightweight contract/mechanics rows, "
            "events_only writes only runtime/session events."
        ),
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    tz_name = str(args.tz)
    start_at = parse_clock_today(str(args.start_clock), tz_name)
    deadline = parse_deadline(str(args.deadline), tz_name)
    if deadline <= start_at:
        deadline = start_at + timedelta(hours=7)

    stamp = now_tz(tz_name).strftime("%Y%m%d_%H%M%S")
    output_jsonl, output_summary = resolve_output_paths(
        output_jsonl_arg=str(args.output_jsonl),
        output_summary_arg=str(args.output_summary),
        output_dir_arg=str(args.output_dir),
        tz_name=tz_name,
        stamp=stamp,
    )

    recorder = DumpRecorder(
        output_jsonl=output_jsonl,
        output_summary=output_summary,
        start_at=start_at,
        deadline=deadline,
        poll_sec=float(args.poll_sec),
        api_base=str(args.api_base),
        pid_path=Path(str(args.pid_file)).expanduser().resolve(),
        tz_name=tz_name,
        snapshot_path=SNAPSHOT_PATH,
        capture_mode=str(args.capture_mode),
    )
    try:
        return recorder.run()
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 3
    except Exception as e:
        print(f"dump_recorder_failed:{type(e).__name__}:{e}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
