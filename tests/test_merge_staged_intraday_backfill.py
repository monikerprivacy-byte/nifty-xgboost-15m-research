from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import os
import subprocess
import sys

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dhan_intraday_backfill import _ensure_tables
from merge_staged_intraday_backfill import merge_stage_into_primary


def test_merge_stage_into_primary_moves_intraday_and_rolling_rows(tmp_path) -> None:
    primary_db = tmp_path / "primary.duckdb"
    stage_db = tmp_path / "stage.duckdb"

    with duckdb.connect(str(primary_db)) as con:
        _ensure_tables(con)
    with duckdb.connect(str(stage_db)) as con:
        _ensure_tables(con)
        con.execute(
            """
            INSERT INTO intraday_options_data VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                datetime(2026, 3, 12, 10, 15),
                date(2026, 3, 12),
                "NIFTY",
                22500.0,
                "CE",
                date(2026, 3, 26),
                100.0,
                105.0,
                99.0,
                104.0,
                10.0,
                11.0,
                22340.0,
                "dhan_api_15m_today",
            ],
        )
        con.execute(
            """
            INSERT INTO intraday_option_rolling_data VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                datetime(2026, 3, 12, 10, 15),
                date(2026, 3, 12),
                "NIFTY",
                "CE",
                15,
                "WEEKLY",
                1,
                22500.0,
                12.4,
                22340.0,
                "dhan_api_15m_today",
            ],
        )

    summary = merge_stage_into_primary(primary_db=primary_db, stage_db=stage_db, cleanup_stage=False)
    assert summary["ok"] is True
    assert summary["tables"]["intraday_options_data"]["rows_merged"] == 1
    assert summary["tables"]["intraday_option_rolling_data"]["rows_merged"] == 1

    with duckdb.connect(str(primary_db), read_only=True) as con:
        intraday_count = con.execute("SELECT COUNT(*) FROM intraday_options_data").fetchone()[0]
        rolling_count = con.execute("SELECT COUNT(*) FROM intraday_option_rolling_data").fetchone()[0]

    assert intraday_count == 1
    assert rolling_count == 1


def test_safe_backfill_dry_run_skips_stage_merge(tmp_path) -> None:
    stage_db = tmp_path / "stage.duckdb"
    primary_db = tmp_path / "primary.duckdb"
    shadow_pid_file = tmp_path / "shadow.pid"
    market_pid_file = tmp_path / "market.pid"

    with duckdb.connect(str(stage_db)) as con:
        _ensure_tables(con)

    script_path = PROJECT_ROOT / "run_safe_dhan_backfill.sh"
    env = os.environ.copy()
    env.update(
        {
            "BACKFILL_MODE": "primary",
            "LIVE_PORT": "9999",
            "PRIMARY_DB": str(primary_db),
            "STAGE_DB": str(stage_db),
            "SHADOW_PID_FILE": str(shadow_pid_file),
            "MARKET_PID_FILE": str(market_pid_file),
        }
    )
    proc = subprocess.run(
        ["/bin/bash", str(script_path), "--dry-run", "--help"],
        cwd=str(PROJECT_ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "Stage merge skipped: wrapper invoked with --dry-run." in proc.stdout
    assert primary_db.exists() is False
