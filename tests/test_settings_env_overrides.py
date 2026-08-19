from __future__ import annotations

import importlib
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import settings


def test_settings_respect_runtime_path_overrides(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "shadow.duckdb"
    pq_dir = tmp_path / "shadow_parquet"

    monkeypatch.setenv("SHAKTI_DB_PATH_OVERRIDE", str(db_path))
    monkeypatch.setenv("SHAKTI_PARQUET_MIRROR_DIR_OVERRIDE", str(pq_dir))

    mod = importlib.reload(settings)
    try:
        assert mod.DB_PATH == str(db_path)
        assert mod.PARQUET_MIRROR_DIR == pq_dir
        assert mod.PARQUET_MIRROR_CONFIG["base_dir"] == str(pq_dir)
    finally:
        monkeypatch.delenv("SHAKTI_DB_PATH_OVERRIDE", raising=False)
        monkeypatch.delenv("SHAKTI_PARQUET_MIRROR_DIR_OVERRIDE", raising=False)
        importlib.reload(settings)
