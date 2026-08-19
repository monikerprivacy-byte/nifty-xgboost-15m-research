from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pytest

import upstox_intraday_sync as sync_mod


def _make_option_row(ts: datetime) -> dict[str, object]:
    return {
        "ts": ts,
        "date": ts.date(),
        "symbol": "BANKNIFTY",
        "strike": 52800.0,
        "option_type": "CE",
        "expiry_date": ts.date() + timedelta(days=13),
        "open": 100.0,
        "high": 110.0,
        "low": 95.0,
        "close": 105.0,
        "vol": 10.0,
        "oi": 20.0,
        "underlying_price": 52450.0,
        "source": "upstox_api_15m",
    }


def test_insert_intraday_rows_reuses_existing_connection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sync.duckdb"
    monkeypatch.setattr(sync_mod, "DB_PATH", str(db_path))

    con = duckdb.connect(str(db_path))
    try:
        sync_mod._ensure_intraday_table(con)

        def _fail_reconnect(*args, **kwargs):
            raise AssertionError("unexpected reconnect")

        monkeypatch.setattr(sync_mod, "_safe_insert_with_retry", _fail_reconnect)

        inserted, last_ts, meta, err = sync_mod._insert_intraday_rows(
            conn=con,
            rows=[_make_option_row(datetime(2026, 3, 17, 12, 0, 0))],
        )

        assert err == ""
        assert inserted == 1
        assert last_ts == datetime(2026, 3, 17, 12, 0, 0)
        assert meta["rows_clean"] == 1
        assert con.execute(
            f"SELECT COUNT(*) FROM {sync_mod.INTRADAY_TABLE}"
        ).fetchone()[0] == 1
    finally:
        con.close()


def test_mirror_intraday_rows_to_main_reuses_existing_connection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sync.duckdb"
    monkeypatch.setattr(sync_mod, "DB_PATH", str(db_path))

    con = duckdb.connect(str(db_path))
    try:
        sync_mod._ensure_options_table(con)

        def _fail_reconnect(*args, **kwargs):
            raise AssertionError("unexpected reconnect")

        monkeypatch.setattr(sync_mod, "_connect_duckdb_rw", _fail_reconnect)

        out = sync_mod._mirror_intraday_rows_to_main_options(
            conn=con,
            rows=[_make_option_row(datetime.now().replace(hour=12, minute=0, second=0, microsecond=0))],
        )

        assert out["rows_prepared"] == 1
        assert con.execute(
            f"SELECT COUNT(*) FROM {sync_mod.DB_TABLE_NAME}"
        ).fetchone()[0] == 1
    finally:
        con.close()
