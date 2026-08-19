from __future__ import annotations

import json
from datetime import datetime, timedelta

import capture_live_panel_errors as cap


def _collector(tmp_path, monkeypatch):
    status_path = tmp_path / "last_sync_status.json"
    monkeypatch.setattr(cap, "WATCH_JSON", {"last_sync_status": status_path})
    monkeypatch.setattr(cap, "WATCH_LOGS", [])
    return (
        cap.Collector(
            output_path=tmp_path / "out.json",
            deadline=datetime.now() + timedelta(minutes=5),
            poll_sec=5,
            api_base="http://127.0.0.1:8900",
            api_timeout_sec=1,
            api_startup_grace_sec=0,
            bootstrap_bytes=0,
            pid_path=tmp_path / "collector.pid",
            tz_name="Asia/Kolkata",
        ),
        status_path,
    )


def test_stale_sync_status_is_warn_not_error(tmp_path, monkeypatch) -> None:
    collector, status_path = _collector(tmp_path, monkeypatch)
    written_at = datetime.now(cap.ZoneInfo("Asia/Kolkata")).replace(hour=9, minute=20, second=0, microsecond=0)
    status_path.write_text(
        json.dumps(
            {
                "ok": True,
                "sync_completion_status": "STALE",
                "sync_pending_message": "Ignoring old RUNNING batch state.",
                "written_at": written_at.isoformat(),
            }
        ),
        encoding="utf-8",
    )

    collector.check_json_files()

    assert len(collector.events) == 1
    assert collector.events[0]["level"] == "WARN"
    assert collector.events[0]["message"] == "sync_status=STALE ok=True"


def test_failed_sync_status_stays_error(tmp_path, monkeypatch) -> None:
    collector, status_path = _collector(tmp_path, monkeypatch)
    written_at = datetime.now(cap.ZoneInfo("Asia/Kolkata")).replace(hour=9, minute=25, second=0, microsecond=0)
    status_path.write_text(
        json.dumps(
            {
                "ok": False,
                "sync_completion_status": "ERROR",
                "sync_pending_message": "Sync failed.",
                "error": "timeout",
                "written_at": written_at.isoformat(),
            }
        ),
        encoding="utf-8",
    )

    collector.check_json_files()

    assert len(collector.events) == 1
    assert collector.events[0]["level"] == "ERROR"
    assert collector.events[0]["message"] == "sync_status=ERROR ok=False"


def test_recommended_panel_poll_sec_follows_performance_mode() -> None:
    assert cap.recommended_panel_poll_sec(15.0, "normal") == 15.0
    assert cap.recommended_panel_poll_sec(15.0, "low_cpu") == 45.0
    assert cap.recommended_panel_poll_sec(15.0, "emergency_cool") == 60.0


def test_collector_seals_immediately_when_market_closed(tmp_path, monkeypatch) -> None:
    tz = cap.ZoneInfo("Asia/Kolkata")
    now_local = datetime.now(tz).replace(hour=16, minute=10, second=0, microsecond=0)
    latest_path = tmp_path / "live_panel_error_capture_latest.json"
    output_path = tmp_path / "out.json"
    collector = cap.Collector(
        output_path=output_path,
        deadline=now_local + timedelta(days=1),
        poll_sec=5,
        api_base="http://127.0.0.1:8900",
        api_timeout_sec=1,
        api_startup_grace_sec=0,
        bootstrap_bytes=0,
        pid_path=tmp_path / "collector.pid",
        tz_name="Asia/Kolkata",
    )

    monkeypatch.setattr(cap, "LATEST_PATH", latest_path)
    monkeypatch.setattr(cap.signal, "signal", lambda *_args, **_kwargs: None)

    def _check_json_files() -> None:
        collector.latest["live_health"] = {
            "checked_at": now_local.isoformat(),
            "market_open_now": False,
            "market_session_phase": "CLOSED",
        }

    monkeypatch.setattr(collector, "check_json_files", _check_json_files)

    rc = collector.run()

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert rc == 0
    assert payload["finished"] is True
    assert payload["stop_reason"] == "market_closed_session"
    assert payload["summary_path"] == str(output_path)
    assert payload["samples_collected"] >= 1
    assert payload["sample_errors"] == 0
    assert latest_path.exists()


def test_collector_does_not_treat_preopen_as_closed_session(tmp_path, monkeypatch) -> None:
    collector, _status_path = _collector(tmp_path, monkeypatch)
    tz = cap.ZoneInfo("Asia/Kolkata")
    checked_at = datetime.now(tz).replace(hour=8, minute=55, second=0, microsecond=0)
    collector.latest["live_health"] = {
        "checked_at": checked_at.isoformat(),
        "market_open_now": False,
        "market_session_phase": "PREOPEN",
    }

    assert collector.closed_session_stop_reason(checked_at.replace(minute=56)) == ""


def test_stale_last_sync_status_live_is_marked_as_stale_artifact(tmp_path, monkeypatch) -> None:
    status_path = tmp_path / "last_sync_status_live.json"
    monkeypatch.setattr(cap, "WATCH_JSON", {"last_sync_status_live": status_path})
    monkeypatch.setattr(cap, "WATCH_LOGS", [])
    collector = cap.Collector(
        output_path=tmp_path / "out.json",
        deadline=datetime.now() + timedelta(minutes=5),
        poll_sec=5,
        api_base="http://127.0.0.1:8900",
        api_timeout_sec=1,
        api_startup_grace_sec=0,
        bootstrap_bytes=0,
        pid_path=tmp_path / "collector.pid",
        tz_name="Asia/Kolkata",
    )
    written_at = datetime.now(cap.ZoneInfo("Asia/Kolkata")) - timedelta(days=2)
    status_path.write_text(
        json.dumps(
            {
                "ok": True,
                "sync_completion_status": "RUNNING",
                "written_at": written_at.isoformat(),
            }
        ),
        encoding="utf-8",
    )

    collector.check_json_files()

    latest = collector.latest["last_sync_status_live"]
    assert latest["stale_artifact"] is True
    assert latest["stale_reason"] == "written_date_mismatch"
    assert collector.events[0]["message"] == "stale_sync_artifact:last_sync_status_live"


def test_resolve_output_path_reuses_same_day_unfinished_latest_capture(tmp_path, monkeypatch) -> None:
    latest_path = tmp_path / "live_panel_error_capture_latest.json"
    output_path = tmp_path / "live_panel_error_capture_20260406_091500.json"
    monkeypatch.setattr(cap, "LATEST_PATH", latest_path)
    start_at = datetime.now(cap.ZoneInfo("Asia/Kolkata")).replace(hour=9, minute=15, second=0, microsecond=0)
    payload = {
        "capture_name": "live_panel_error_capture",
        "start_at": start_at.isoformat(),
        "output_path": str(output_path),
        "summary_path": str(output_path),
        "finished": False,
        "latest": {"api_health": {"ok": True}},
        "events": [{"source": "collector", "level": "INFO", "message": "capture_started"}],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    resolved_path, resume_payload = cap.resolve_output_path("", "Asia/Kolkata")

    assert resolved_path == output_path.resolve()
    assert resume_payload is not None
    assert resume_payload["start_at"] == payload["start_at"]


def test_check_api_warns_on_error_backlog_and_degraded_provider(tmp_path, monkeypatch) -> None:
    collector, _status_path = _collector(tmp_path, monkeypatch)

    def _fake_http_json(url: str, timeout: float):
        assert timeout == 1
        if url.endswith("/api/health"):
            return {
                "errors_count": 200,
                "error_backlog": {
                    "count": 200,
                    "capped": True,
                    "prediction_timeout_count_recent": 0,
                },
                "serving_backlog": {
                    "count": 3,
                    "timeout_count_recent": 2,
                    "api_state_timeout_count_recent": 1,
                    "ws_live_timeout_count_recent": 1,
                    "busy_count_recent": 1,
                },
                "stale_symbols_count": 0,
                "live_feed": {},
            }
        return {
            "runtime_health": {
                "upstox_ws": {"health_state": "CONNECTED_NO_VALID_QUOTES"},
                "dhan_ws": {"health_state": "LIVE_QUOTES"},
            },
            "shadow_execution": {
                "stale_symbols": ["NIFTY", "SENSEX"],
            },
            "errors": [],
        }

    monkeypatch.setattr(cap, "http_json", _fake_http_json)

    collector.check_api()

    events = {(item["level"], item["message"]) for item in collector.events}
    assert ("WARN", "error_backlog_count=200") in events
    assert ("WARN", "error_backlog_capped") in events
    assert ("WARN", "serving_timeouts_recent=2") in events
    assert ("WARN", "api_state_timeouts_recent=1") in events
    assert ("WARN", "ws_live_timeouts_recent=1") in events
    assert ("WARN", "serving_busy_recent=1") in events
    assert ("WARN", "upstox_ws_degraded:CONNECTED_NO_VALID_QUOTES") in events
    assert ("WARN", "shadow_stale_symbols=NIFTY,SENSEX") in events


def test_check_api_escalates_recent_prediction_timeouts(tmp_path, monkeypatch) -> None:
    collector, _status_path = _collector(tmp_path, monkeypatch)

    def _fake_http_json(url: str, timeout: float):
        assert timeout == 1
        if url.endswith("/api/health"):
            return {
                "errors_count": 2,
                "error_backlog": {
                    "count": 2,
                    "capped": False,
                    "prediction_timeout_count_recent": 2,
                },
                "stale_symbols_count": 0,
                "live_feed": {},
            }
        return {
            "runtime_health": {},
            "shadow_execution": {},
            "errors": [],
        }

    monkeypatch.setattr(cap, "http_json", _fake_http_json)

    collector.check_api()

    assert any(
        item["level"] == "ERROR" and item["message"] == "prediction_timeouts_recent=2"
        for item in collector.events
    )
