from __future__ import annotations

import pytest

from utils import duckdb_readonly


class _FakeConn:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_open_read_connection_uses_rw_fallback_for_same_process_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_conn = _FakeConn()

    def _raise_config_error(db_path_s: str, read_mode: str, context: str = ""):
        raise RuntimeError("Can't open a connection to same database file with a different configuration than existing connections")

    monkeypatch.setattr(duckdb_readonly, "_open_primary_connection", _raise_config_error)
    monkeypatch.setattr(duckdb_readonly, "_open_rw_fallback_connection", lambda db_path_s: fake_conn)
    monkeypatch.setattr(
        duckdb_readonly,
        "_get_or_create_snapshot",
        lambda db_path: (_ for _ in ()).throw(AssertionError("snapshot fallback should not run")),
    )

    with duckdb_readonly.open_read_connection("/tmp/test.duckdb") as conn:
        assert conn is fake_conn

    assert fake_conn.closed is True


def test_open_read_connection_keeps_snapshot_fallback_for_real_lock_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_conn = _FakeConn()
    connect_calls: list[tuple[str, bool]] = []

    def _raise_lock_error(db_path_s: str, read_mode: str, context: str = ""):
        raise RuntimeError("database is locked")

    def _fake_connect(path: str, read_only: bool = False):
        connect_calls.append((path, bool(read_only)))
        return fake_conn

    monkeypatch.setattr(duckdb_readonly, "_open_primary_connection", _raise_lock_error)
    monkeypatch.setattr(
        duckdb_readonly,
        "_open_rw_fallback_connection",
        lambda db_path_s: (_ for _ in ()).throw(AssertionError("rw fallback should not run")),
    )
    monkeypatch.setattr(
        duckdb_readonly,
        "_get_or_create_snapshot",
        lambda db_path: ("/tmp/snap.duckdb", "/tmp/duckdb_ro_snap", False),
    )
    monkeypatch.setattr(duckdb_readonly.duckdb, "connect", _fake_connect)

    with duckdb_readonly.open_read_connection("/tmp/test.duckdb") as conn:
        assert conn is fake_conn

    assert connect_calls == [("/tmp/snap.duckdb", True)]
    assert fake_conn.closed is True


def test_open_read_connection_exposes_active_connection_inside_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_conn = _FakeConn()

    monkeypatch.setattr(
        duckdb_readonly,
        "_open_primary_connection",
        lambda db_path_s, read_mode, context="": fake_conn,
    )

    assert duckdb_readonly.get_active_read_connection("/tmp/test.duckdb") is None

    with duckdb_readonly.open_read_connection("/tmp/test.duckdb") as conn:
        assert conn is fake_conn
        assert duckdb_readonly.get_active_read_connection("/tmp/test.duckdb") is fake_conn

    assert duckdb_readonly.get_active_read_connection("/tmp/test.duckdb") is None
    assert fake_conn.closed is True


def test_lock_retry_count_uses_fast_defaults_for_predictor_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DUCKDB_READ_LOCK_FAST_CONTEXT_PREFIXES", raising=False)
    monkeypatch.delenv("DUCKDB_READ_LOCK_FAST_RETRY_COUNT", raising=False)
    monkeypatch.setenv("DUCKDB_READ_LOCK_RETRY_COUNT", "3")

    assert duckdb_readonly._lock_retry_count("predictor.table_exists:options_data") == 0
    assert duckdb_readonly._lock_retry_count("live_gateway.runtime") == 3
