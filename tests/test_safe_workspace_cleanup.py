from __future__ import annotations

import json
from pathlib import Path

import safe_workspace_cleanup as cleanup


def test_collect_shadow_tmp_only_picks_temp_files(tmp_path, monkeypatch):
    root = tmp_path
    shadow_dir = root / "data" / "shadow_db_runtime"
    shadow_dir.mkdir(parents=True)
    keep = shadow_dir / "nifty_options_master.shadow.duckdb"
    keep.write_text("main")
    tmp_a = shadow_dir / "nifty_options_master.shadow.duckdb.tmp.123"
    tmp_b = shadow_dir / "nifty_options_master.shadow.duckdb.tmp.456"
    tmp_a.write_text("a")
    tmp_b.write_text("b")

    monkeypatch.setattr(cleanup, "ROOT", root)
    monkeypatch.setattr(cleanup, "DATA_DIR", root / "data")

    args = type("Args", (), {})()
    got = cleanup.collect_shadow_tmp(args)
    assert [p.name for p in got] == [tmp_a.name, tmp_b.name]


def test_collect_unref_live_dumps_keeps_brain_referenced_and_latest(tmp_path, monkeypatch):
    root = tmp_path
    logs_dir = root / "logs"
    brain_dir = root / "brain_details"
    logs_dir.mkdir(parents=True)
    brain_dir.mkdir(parents=True)

    d1 = logs_dir / "live_market_dump_20260316_083613.jsonl"
    d2 = logs_dir / "live_market_dump_20260317_105944.jsonl"
    d3 = logs_dir / "live_market_dump_20260318_085751.jsonl"
    for path in (d1, d2, d3):
        path.write_text("x")

    archive_manifest = root / "data" / "live_market_archive" / "date=2026-03-16" / "session=market" / "manifest.json"
    archive_manifest.parent.mkdir(parents=True)
    archive_manifest.write_text(json.dumps({"archive_status": "COMPLETE"}), encoding="utf-8")

    (brain_dir / "note.md").write_text(f"Keep this {d2.name}\n")

    monkeypatch.setattr(cleanup, "ROOT", root)
    monkeypatch.setattr(cleanup, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(cleanup, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(cleanup, "DATA_DIR", root / "data")

    class Args:
        dump_keep_last = 1
        dump_require_complete_archive = True

    got = cleanup.collect_unref_live_dumps(Args())
    assert got == [d1]


def test_collect_unref_live_dumps_skips_sessions_without_complete_archive(tmp_path, monkeypatch):
    root = tmp_path
    logs_dir = root / "logs"
    brain_dir = root / "brain_details"
    logs_dir.mkdir(parents=True)
    brain_dir.mkdir(parents=True)

    dump_path = logs_dir / "live_market_dump_20260316_083613.jsonl"
    dump_path.write_text("x")

    monkeypatch.setattr(cleanup, "ROOT", root)
    monkeypatch.setattr(cleanup, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(cleanup, "BRAIN_DIR", brain_dir)
    monkeypatch.setattr(cleanup, "DATA_DIR", root / "data")

    class Args:
        dump_keep_last = 0
        dump_require_complete_archive = True

    got = cleanup.collect_unref_live_dumps(Args())
    assert got == []


def test_enforce_apply_guards_requires_explicit_dump_delete_flag():
    dump_logs = cleanup.CATEGORIES["dump_logs"]

    class Args:
        apply = True
        allow_dump_log_delete = False

    try:
        cleanup._enforce_apply_guards(Args(), [dump_logs])
    except SystemExit as exc:
        assert "--allow-dump-log-delete" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("expected SystemExit")
