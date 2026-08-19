from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from capture_live_market_dump import DumpRecorder, recommended_dump_poll_sec, resolve_output_paths


IST = ZoneInfo("Asia/Kolkata")


def test_capture_new_snapshot_lines_writes_runtime_gap_marker(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    output_jsonl = tmp_path / "live_market_dump.jsonl"
    output_summary = tmp_path / "live_market_dump.json"
    pid_path = tmp_path / "live_market_dump.pid"

    t1 = datetime(2026, 3, 16, 9, 15, 0, tzinfo=IST)
    t2 = t1 + timedelta(seconds=55)
    rows = [
        {
            "ts": round(t1.timestamp(), 3),
            "ts_iso": t1.isoformat(),
            "symbol": "NIFTY",
            "side": "PE",
            "confidence_pct": 51.4,
        },
        {
            "ts": round(t2.timestamp(), 3),
            "ts_iso": t2.isoformat(),
            "symbol": "NIFTY",
            "side": "PE",
            "confidence_pct": 52.1,
        },
    ]
    snapshot_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    recorder = DumpRecorder(
        output_jsonl=output_jsonl,
        output_summary=output_summary,
        start_at=t1 - timedelta(minutes=1),
        deadline=t2 + timedelta(minutes=5),
        poll_sec=5.0,
        api_base="http://127.0.0.1:8900",
        pid_path=pid_path,
        tz_name="Asia/Kolkata",
        snapshot_path=snapshot_path,
        capture_mode="full_rows",
    )
    recorder.break_gap_sec = 30.0
    recorder.follower.offset = 0

    recorder.capture_new_snapshot_lines()

    lines = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0]["symbol"] == "NIFTY"
    assert lines[1]["record_type"] == "runtime_event"
    assert lines[1]["event"] == "runtime_gap_marker"
    assert lines[1]["gap_sec"] == 55.0
    assert lines[2]["confidence_pct"] == 52.1
    assert recorder.event_records_written == 1
    assert recorder.records_written == 2


def test_resolve_output_paths_uses_output_dir_when_explicit_files_missing(tmp_path: Path) -> None:
    out_dir = tmp_path / "session_dumps"
    output_jsonl, output_summary = resolve_output_paths(
        output_jsonl_arg="",
        output_summary_arg="",
        output_dir_arg=str(out_dir),
        tz_name="Asia/Kolkata",
        stamp="20260321_153000",
    )
    assert output_jsonl == (out_dir / "live_market_dump_20260321_153000.jsonl").resolve()
    assert output_summary == (out_dir / "live_market_dump_20260321_153000.json").resolve()


def test_resolve_output_paths_prefers_explicit_files_over_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "session_dumps"
    explicit_jsonl = tmp_path / "custom" / "a.jsonl"
    explicit_summary = tmp_path / "custom" / "a.json"
    output_jsonl, output_summary = resolve_output_paths(
        output_jsonl_arg=str(explicit_jsonl),
        output_summary_arg=str(explicit_summary),
        output_dir_arg=str(out_dir),
        tz_name="Asia/Kolkata",
        stamp="20260321_153000",
    )
    assert output_jsonl == explicit_jsonl.resolve()
    assert output_summary == explicit_summary.resolve()


def test_recommended_dump_poll_sec_follows_performance_mode() -> None:
    assert recommended_dump_poll_sec(5.0, "normal") == 5.0
    assert recommended_dump_poll_sec(5.0, "low_cpu") == 15.0
    assert recommended_dump_poll_sec(5.0, "emergency_cool") == 30.0


def test_summary_payload_reports_preexisting_snapshot_source_rows(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    output_jsonl = tmp_path / "live_market_dump.jsonl"
    output_summary = tmp_path / "live_market_dump.json"
    pid_path = tmp_path / "live_market_dump.pid"

    t1 = datetime(2026, 3, 29, 9, 15, 0, tzinfo=IST)
    rows = [
        {
            "ts": round(t1.timestamp(), 3),
            "ts_iso": t1.isoformat(),
            "symbol": "NIFTY",
            "side": "CE",
            "confidence_pct": 41.2,
        },
        {
            "ts": round((t1 + timedelta(seconds=5)).timestamp(), 3),
            "ts_iso": (t1 + timedelta(seconds=5)).isoformat(),
            "symbol": "BANKNIFTY",
            "side": "PE",
            "confidence_pct": 52.8,
        },
    ]
    snapshot_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    recorder = DumpRecorder(
        output_jsonl=output_jsonl,
        output_summary=output_summary,
        start_at=t1 - timedelta(minutes=1),
        deadline=t1 + timedelta(minutes=5),
        poll_sec=5.0,
        api_base="http://127.0.0.1:8900",
        pid_path=pid_path,
        tz_name="Asia/Kolkata",
        snapshot_path=snapshot_path,
    )

    payload = recorder.summary_payload()

    assert payload["records_written"] == 0
    assert payload["capture_activity_status"] == "SOURCE_PREEXISTING_ROWS"
    assert payload["snapshot_source_path"] == str(snapshot_path)
    assert payload["snapshot_source_truth"]["session_rows"] == 2
    assert payload["snapshot_source_truth"]["unique_symbol_ts_rows"] == 2
    assert payload["snapshot_source_truth"]["latest_symbol"] == "BANKNIFTY"


def test_events_only_mode_observes_rows_without_copying_snapshot_payloads(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    output_jsonl = tmp_path / "live_market_dump.jsonl"
    output_summary = tmp_path / "live_market_dump.json"
    pid_path = tmp_path / "live_market_dump.pid"

    t1 = datetime(2026, 3, 29, 9, 15, 0, tzinfo=IST)
    t2 = t1 + timedelta(seconds=35)
    rows = [
        {
            "ts": round(t1.timestamp(), 3),
            "ts_iso": t1.isoformat(),
            "symbol": "NIFTY",
            "side": "CE",
            "confidence_pct": 41.2,
        },
        {
            "ts": round(t2.timestamp(), 3),
            "ts_iso": t2.isoformat(),
            "symbol": "BANKNIFTY",
            "side": "PE",
            "confidence_pct": 52.8,
        },
    ]
    snapshot_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    recorder = DumpRecorder(
        output_jsonl=output_jsonl,
        output_summary=output_summary,
        start_at=t1 - timedelta(minutes=1),
        deadline=t2 + timedelta(minutes=5),
        poll_sec=5.0,
        api_base="http://127.0.0.1:8900",
        pid_path=pid_path,
        tz_name="Asia/Kolkata",
        snapshot_path=snapshot_path,
        capture_mode="events_only",
    )
    recorder.break_gap_sec = 30.0
    recorder.follower.offset = 0

    recorder.capture_new_snapshot_lines()
    payload = recorder.summary_payload()

    lines = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert recorder.records_written == 0
    assert recorder.observed_snapshot_rows == 2
    assert recorder.event_records_written == 1
    assert payload["capture_mode"] == "events_only"
    assert payload["row_copy_enabled"] is False
    assert payload["mechanics_compact_enabled"] is False
    assert payload["compact_records_written"] == 0
    assert payload["capture_activity_status"] == "EVENTS_ONLY_CAPTURED"
    assert lines[0]["record_type"] == "runtime_event"
    assert lines[0]["event"] == "runtime_gap_marker"
    assert lines[0]["gap_sec"] == 35.0


def test_mechanics_compact_mode_writes_compact_snapshot_rows(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    output_jsonl = tmp_path / "live_market_dump.jsonl"
    output_summary = tmp_path / "live_market_dump.json"
    pid_path = tmp_path / "live_market_dump.pid"

    t1 = datetime(2026, 4, 20, 9, 23, 0, tzinfo=IST)
    rows = [
        {
            "ts": round(t1.timestamp(), 3),
            "ts_iso": t1.isoformat(),
            "symbol": "NIFTY",
            "side": "CE",
            "selected_side": "CE",
            "trade": "ALLOWED",
            "is_allowed": True,
            "confidence_pct": 53.2,
            "underlying": 24355.4,
            "contract_ltp": 188.4,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "UPSTOX_LIVE",
            "prediction_contract_engine_mode": "mechanics_first_hybrid_v1",
            "prediction_contract_publish_grade": "A",
            "prediction_contract_publish_score_pct": 72.6,
            "side_confidence_pct": 68.2,
            "path_confidence_pct": 61.4,
            "execution_confidence_pct": 57.0,
            "timing_confidence_pct": 54.9,
            "mechanics_stress_score_pct": 28.5,
            "mechanics_selected_side_alignment_signed": 0.72,
            "mechanics_session_regime": "OPEN_DRIVE",
            "soft_risk_tier": "A",
            "soft_risk_score_pct": 34.0,
            "suggested_size_mult": 0.90,
            "tier_action_note": "normal_quality_advisory",
            "soft_risk_profile_name": "graded_aplus_focus_no_zero",
            "soft_risk_observer_only": True,
        }
    ]
    snapshot_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    recorder = DumpRecorder(
        output_jsonl=output_jsonl,
        output_summary=output_summary,
        start_at=t1 - timedelta(minutes=1),
        deadline=t1 + timedelta(minutes=5),
        poll_sec=5.0,
        api_base="http://127.0.0.1:8900",
        pid_path=pid_path,
        tz_name="Asia/Kolkata",
        snapshot_path=snapshot_path,
        capture_mode="mechanics_compact",
    )
    recorder.follower.offset = 0

    recorder.capture_new_snapshot_lines()
    payload = recorder.summary_payload()

    lines = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    compact = lines[0]
    assert compact["record_type"] == "snapshot_mechanics_compact"
    assert compact["symbol"] == "NIFTY"
    assert compact["prediction_contract_engine_mode"] == "mechanics_first_hybrid_v1"
    assert compact["prediction_contract_publish_grade"] == "A"
    assert compact["side_confidence_pct"] == 68.2
    assert compact["execution_confidence_pct"] == 57.0
    assert compact["mechanics_stress_score_pct"] == 28.5
    assert compact["mechanics_selected_side_alignment_signed"] == 0.72
    assert compact["soft_risk_tier"] == "A"
    assert compact["soft_risk_score_pct"] == 34.0
    assert compact["suggested_size_mult"] == 0.90
    assert compact["tier_action_note"] == "normal_quality_advisory"
    assert compact["soft_risk_observer_only"] is True

    assert recorder.records_written == 1
    assert recorder.compact_records_written == 1
    assert payload["capture_mode"] == "mechanics_compact"
    assert payload["row_copy_enabled"] is False
    assert payload["mechanics_compact_enabled"] is True
    assert payload["compact_records_written"] == 1
    assert payload["capture_activity_status"] == "CAPTURED"


def test_dump_recorder_seals_immediately_when_market_closed(monkeypatch, tmp_path: Path) -> None:
    output_jsonl = tmp_path / "live_market_dump.jsonl"
    output_summary = tmp_path / "live_market_dump.json"
    pid_path = tmp_path / "live_market_dump.pid"
    latest_path = tmp_path / "live_market_dump_latest.json"
    now_local = datetime(2026, 4, 3, 16, 5, 0, tzinfo=IST)
    recorder = DumpRecorder(
        output_jsonl=output_jsonl,
        output_summary=output_summary,
        start_at=datetime(2026, 4, 3, 9, 15, 0, tzinfo=IST),
        deadline=datetime(2026, 4, 4, 15, 30, 0, tzinfo=IST),
        poll_sec=5.0,
        api_base="http://127.0.0.1:8900",
        pid_path=pid_path,
        tz_name="Asia/Kolkata",
        snapshot_path=tmp_path / "live_intraday_snapshots.jsonl",
    )

    monkeypatch.setattr("capture_live_market_dump.LATEST_PATH", latest_path)
    monkeypatch.setattr("capture_live_market_dump.now_tz", lambda _tz: now_local)
    monkeypatch.setattr("capture_live_market_dump.signal.signal", lambda *_args, **_kwargs: None)

    def _refresh() -> None:
        recorder.latest_files = {
            "live_health": {
                "checked_at": now_local.isoformat(),
                "market_open_now": False,
                "market_session_phase": "CLOSED",
                "intraday_max_ts": "2026-04-03 15:28:58.986000",
            }
        }

    monkeypatch.setattr(recorder, "refresh_watch_json", _refresh)

    rc = recorder.run()

    payload = json.loads(output_summary.read_text(encoding="utf-8"))
    assert rc == 0
    assert payload["finished"] is True
    assert payload["stop_reason"] == "market_closed_session"
    assert latest_path.exists()


def test_dump_recorder_does_not_treat_preopen_as_closed_session(tmp_path: Path) -> None:
    recorder = DumpRecorder(
        output_jsonl=tmp_path / "live_market_dump.jsonl",
        output_summary=tmp_path / "live_market_dump.json",
        start_at=datetime(2026, 4, 4, 9, 15, 0, tzinfo=IST),
        deadline=datetime(2026, 4, 4, 15, 30, 0, tzinfo=IST),
        poll_sec=5.0,
        api_base="http://127.0.0.1:8900",
        pid_path=tmp_path / "live_market_dump.pid",
        tz_name="Asia/Kolkata",
        snapshot_path=tmp_path / "live_intraday_snapshots.jsonl",
    )
    recorder.latest_files = {
        "live_health": {
            "checked_at": datetime(2026, 4, 4, 8, 55, 0, tzinfo=IST).isoformat(),
            "market_open_now": False,
            "market_session_phase": "PREOPEN",
        }
    }

    assert recorder.closed_session_stop_reason(datetime(2026, 4, 4, 8, 56, 0, tzinfo=IST)) == ""


def test_summary_payload_surfaces_stale_sync_artifact_flags(tmp_path: Path) -> None:
    recorder = DumpRecorder(
        output_jsonl=tmp_path / "live_market_dump.jsonl",
        output_summary=tmp_path / "live_market_dump.json",
        start_at=datetime(2026, 4, 8, 9, 15, 0, tzinfo=IST),
        deadline=datetime(2026, 4, 8, 15, 30, 0, tzinfo=IST),
        poll_sec=5.0,
        api_base="http://127.0.0.1:8900",
        pid_path=tmp_path / "live_market_dump.pid",
        tz_name="Asia/Kolkata",
        snapshot_path=tmp_path / "live_intraday_snapshots.jsonl",
    )
    recorder.latest_files = {
        "last_sync_status_live": {
            "sync_completion_status": "RUNNING",
            "written_at": "2026-04-03T21:45:26",
            "stale_artifact": True,
            "stale_reason": "written_date_mismatch",
            "stale_checked_at": "2026-04-08T09:41:50.250427",
        }
    }

    payload = recorder.summary_payload()
    latest_sync_live = payload["latest_sync_live"]

    assert latest_sync_live["sync_completion_status"] == "RUNNING"
    assert latest_sync_live["stale_artifact"] is True
    assert latest_sync_live["stale_reason"] == "written_date_mismatch"
    assert latest_sync_live["stale_checked_at"] == "2026-04-08T09:41:50.250427"
    assert latest_sync_live["age_sec"] is not None
