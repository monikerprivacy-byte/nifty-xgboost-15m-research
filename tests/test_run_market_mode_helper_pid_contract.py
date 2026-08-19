from pathlib import Path


def test_run_market_mode_uses_helper_owned_pid_contract() -> None:
    text = Path("run_market_mode.sh").read_text(encoding="utf-8")

    assert "helper_pid_from_file()" in text
    assert "helper_pid_matches_cmd()" in text
    assert "helper_pid_file_alive()" in text
    assert "helper_pid_file_reset_if_stale()" in text
    assert 'running_pid="$(helper_pid_file_alive "${LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py" || true)"' in text
    assert 'running_pid="$(helper_pid_file_alive "${LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py" || true)"' in text
    assert 'running_dump_pid="$(helper_pid_file_alive "${LIVE_DUMP_PID_FILE}" "${ROOT_DIR}/capture_live_market_dump.py" || true)"' in text
    assert 'running_error_pid="$(helper_pid_file_alive "${LIVE_ERROR_PID_FILE}" "${ROOT_DIR}/capture_live_panel_errors.py" || true)"' in text
    assert 'helper_txt = str(obj.get("start_at", "") or obj.get("now", "") or "").strip()' in text
    assert 'helper_dt.timetz().replace(tzinfo=None) < time(9, 15)' in text
    assert 'printf "%s\\n" "${dump_pid}" > "${LIVE_DUMP_PID_FILE}"' not in text
    assert 'printf "%s\\n" "${error_pid}" > "${LIVE_ERROR_PID_FILE}"' not in text
