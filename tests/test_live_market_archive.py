from __future__ import annotations

import fcntl
import json
import multiprocessing as mp
import time
from pathlib import Path

import duckdb

from utils.live_market_archive import build_session_archive, maybe_archive_from_dump_summary


def _build_archive_worker(session_date: str, output_root: str, root: str, queue: mp.Queue) -> None:
    try:
        payload = build_session_archive(session_date, output_root=Path(output_root), root=Path(root))
        queue.put({"ok": True, "payload": payload})
    except Exception as exc:  # pragma: no cover - defensive failure reporting for child process
        queue.put({"ok": False, "error": repr(exc)})


def test_build_session_archive_from_snapshot_jsonl(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        "\n".join(
            [
                json.dumps({"ts_iso": "2026-03-13T09:15:00+05:30", "ts": 1741837500, "symbol": "NIFTY", "side": "CE"}),
                json.dumps({"ts_iso": "2026-03-13T09:15:05+05:30", "ts": 1741837505, "symbol": "BANKNIFTY", "side": "PE"}),
                json.dumps({"ts_iso": "2026-03-14T09:15:00+05:30", "ts": 1741923900, "symbol": "SBIN", "side": "CE"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    payload = build_session_archive(
        "2026-03-13",
        output_root=tmp_path / "archive",
        root=tmp_path,
    )

    assert payload["archive_status"] == "COMPLETE"
    assert payload["source_kind"] == "snapshot_jsonl"
    assert payload["input_row_count"] == 2
    assert payload["archived_row_count"] == 2
    assert payload["validation"]["row_count_match"] is True
    parquet_path = Path(payload["parquet_files"][0])
    manifest_path = Path(payload["manifest_path"])
    assert parquet_path.exists()
    assert manifest_path.exists()

    conn = duckdb.connect()
    try:
        quoted_path = str(parquet_path).replace("'", "''")
        count = int(conn.execute(f"SELECT COUNT(*) FROM read_parquet('{quoted_path}')").fetchone()[0] or 0)
    finally:
        conn.close()
    assert count == 2


def test_build_session_archive_reuses_complete_manifest(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps({"ts_iso": "2026-03-13T09:15:00+05:30", "ts": 1741837500, "symbol": "NIFTY", "side": "CE"}) + "\n",
        encoding="utf-8",
    )

    first = build_session_archive("2026-03-13", output_root=tmp_path / "archive", root=tmp_path)
    second = build_session_archive("2026-03-13", output_root=tmp_path / "archive", root=tmp_path)

    assert first["archive_status"] == "COMPLETE"
    assert second["archive_status"] == "COMPLETE"
    assert second["reused_existing"] is True


def test_build_session_archive_writes_empty_manifest_when_no_rows(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text("", encoding="utf-8")

    payload = build_session_archive("2026-03-13", output_root=tmp_path / "archive", root=tmp_path)

    assert payload["archive_status"] == "EMPTY"
    assert payload["input_row_count"] == 0
    assert payload["parquet_files"] == []
    assert Path(payload["manifest_path"]).exists()


def test_maybe_archive_from_dump_summary_skips_unfinished_summary(tmp_path: Path) -> None:
    summary_path = tmp_path / "live_market_dump_latest.json"
    summary_path.write_text(json.dumps({"finished": False}), encoding="utf-8")

    payload = maybe_archive_from_dump_summary(summary_path=summary_path, output_root=tmp_path / "archive", root=tmp_path)

    assert payload["action"] == "skip"
    assert payload["reason"] == "summary_not_finished"


def test_maybe_archive_from_dump_summary_builds_from_sealed_summary(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps({"ts_iso": "2026-03-13T09:15:00+05:30", "ts": 1741837500, "symbol": "NIFTY", "side": "CE"}) + "\n",
        encoding="utf-8",
    )
    summary_path = tmp_path / "live_market_dump_latest.json"
    summary_path.write_text(
        json.dumps(
            {
                "finished": True,
                "stop_reason": "market_closed_session",
                "snapshot_source_path": str(snapshot_path),
                "snapshot_source_truth": {"latest_session_date": "2026-03-13"},
                "start_at": "2026-03-13T09:15:00+05:30",
            }
        ),
        encoding="utf-8",
    )

    payload = maybe_archive_from_dump_summary(summary_path=summary_path, output_root=tmp_path / "archive", root=tmp_path)

    assert payload["action"] == "archived"
    assert payload["session_date"] == "2026-03-13"
    assert payload["archive"]["archive_status"] == "COMPLETE"
    assert payload["archive"]["archived_row_count"] == 1


def test_build_session_archive_waits_for_session_lock(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps({"ts_iso": "2026-03-13T09:15:00+05:30", "ts": 1741837500, "symbol": "NIFTY", "side": "CE"}) + "\n",
        encoding="utf-8",
    )
    archive_dir = tmp_path / "archive" / "date=2026-03-13" / "session=market"
    archive_dir.mkdir(parents=True, exist_ok=True)
    lock_path = archive_dir / ".build.lock"

    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        proc = ctx.Process(
            target=_build_archive_worker,
            args=("2026-03-13", str(tmp_path / "archive"), str(tmp_path), queue),
        )
        proc.start()
        time.sleep(0.4)
        assert proc.is_alive()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    proc.join(timeout=10)
    assert proc.exitcode == 0
    result = queue.get(timeout=5)
    assert result["ok"] is True
    payload = result["payload"]
    assert payload["archive_status"] == "COMPLETE"
    assert payload["archived_row_count"] == 1
