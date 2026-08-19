from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_run_safe_dhan_backfill_blocks_primary_1m_mix() -> None:
    env = dict(os.environ)
    env.update(
        {
            "BACKFILL_MODE": "primary",
            "MERGE_STAGE_WHEN_SAFE": "0",
            "ALLOW_PRIMARY_1M_MIX": "0",
        }
    )
    proc = subprocess.run(
        [
            "/bin/bash",
            str(ROOT / "run_safe_dhan_backfill.sh"),
            "--interval",
            "1",
            "--dry-run",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    assert "Refusing to write 1m candles into primary DuckDB" in proc.stderr
