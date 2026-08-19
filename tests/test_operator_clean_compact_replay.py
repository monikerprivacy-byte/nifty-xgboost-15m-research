from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from operator_clean.compact_replay import (
    BASELINE_LANE_NAME,
    build_and_export_compact_replay,
    build_compact_replay_from_frame,
    data_invariant_report,
    export_compact_replay,
    load_compact_replay_events,
)
from operator_clean.feature_contract import FEATURE_COLUMNS
from operator_clean.feature_registry import validate_feature_columns


def _sample_frame() -> pd.DataFrame:
    base = datetime(2026, 4, 1, 9, 15)
    rows = []
    for idx in range(4):
        rows.append(
            {
                "session_date": date(2026, 4, 1) + timedelta(days=idx),
                "event_ts": base + timedelta(days=idx, minutes=15),
                "symbol": "NIFTY" if idx % 2 == 0 else "BANKNIFTY",
                "ce_first_touch_1p5_ts": base + timedelta(days=idx, minutes=30) if idx == 0 else pd.NaT,
                "pe_first_touch_1p5_ts": base + timedelta(days=idx, minutes=45) if idx == 1 else pd.NaT,
                "ce_trade_score_final": 70.0 if idx % 2 == 0 else 35.0,
                "pe_trade_score_final": 35.0 if idx % 2 == 0 else 72.0,
                "ce_trade_score_raw": 68.0 if idx % 2 == 0 else 40.0,
                "pe_trade_score_raw": 40.0 if idx % 2 == 0 else 69.0,
                "underlying_close": 22500.0 + idx,
                "source_truth_state": "CLEAN",
                "pair_truth_state": "PAIRED",
                "freshness_class": "FRESH",
                "data_completeness_pct": 100.0,
                "accept_zone_low": 22480.0 + idx,
                "accept_zone_high": 22510.0 + idx,
                "break_level": 22512.0 + idx,
                "pullback_ref": 22495.0 + idx,
                "nearest_liquidity_above": 22525.0 + idx,
                "nearest_liquidity_below": 22470.0 + idx,
                "next_liquidity_above": 22545.0 + idx,
                "next_liquidity_below": 22450.0 + idx,
                "anchor_15m_setup_label": "RECLAIM",
                "ce_option_close": 100.0,
                "pe_option_close": 90.0,
                "ce_minutes_to_1p5x": 15.0 if idx == 0 else None,
                "pe_minutes_to_1p5x": 30.0 if idx == 1 else None,
                "ce_minutes_to_2p0x": None,
                "pe_minutes_to_2p0x": 45.0 if idx == 1 else None,
                "ce_mae_before_1p5x_pct": -8.0,
                "pe_mae_before_1p5x_pct": -6.0,
                "ce_mfe_next_n_pct": 55.0 if idx == 0 else 10.0,
                "pe_mfe_next_n_pct": 60.0 if idx == 1 else 12.0,
                "y_ce_1p5x": 1 if idx == 0 else 0,
                "y_pe_1p5x": 1 if idx == 1 else 0,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 1 if idx == 1 else 0,
                "alignment_score": 60.0,
                "active_side_gap": 12.0,
            }
        )
    return pd.DataFrame(rows)


def test_compact_replay_builds_events_and_baseline_metrics() -> None:
    result = build_compact_replay_from_frame(_sample_frame(), horizon_bars=4)

    assert len(result.events) == 4
    assert result.feature_availability["forbidden_leak_scan_ok"] is True
    assert result.feature_availability["registered_features_total"] == len(FEATURE_COLUMNS)
    assert result.feature_availability["features_missing_count"] == 0
    assert result.feature_availability["data_invariants"]["ok"] is True
    assert result.feature_availability["feature_distribution"]["alignment_norm"]["min"] is not None
    assert set(FEATURE_COLUMNS).issubset(result.events.columns)
    assert result.events["baseline_lane"].eq(BASELINE_LANE_NAME).all()
    assert result.events["feature_vector_hash"].str.len().eq(20).all()
    assert result.events["sequence_num"].min() == 1
    assert result.events["prev_event_id"].isna().sum() == 2
    assert result.events["execution_ts"].gt(result.events["event_ts"]).all()
    assert result.events["event_ts_15m"].notna().all()
    assert set(result.events["baseline_selected_side"]) == {"CE", "PE"}
    assert "accept_zone_low" in result.events.columns
    assert "nearest_liquidity_above" in result.events.columns
    assert "ce_demand_bounce_score" in result.events.columns
    assert "pe_breakdown_pressure_score" in result.events.columns

    overall = result.baseline_metrics["overall"]
    assert overall["rows"] == 4
    assert overall["chosen_hit_rate_1p5x"] == pytest.approx(0.5)
    assert overall["chosen_hit_rate_2p0x"] == pytest.approx(0.25)
    assert overall["wrong_side_rate_1p5x"] == pytest.approx(0.0)
    assert overall["label_support"]["y_ce_1p5x"] == 1
    assert overall["label_support"]["y_pe_1p5x"] == 1


def test_compact_replay_export_writes_parquet_and_json(tmp_path) -> None:
    result = build_compact_replay_from_frame(_sample_frame(), horizon_bars=4)
    paths = export_compact_replay(result, output_dir=tmp_path, tag="unit")

    for path in paths.values():
        assert path
        assert __import__("pathlib").Path(path).exists()

    con = duckdb.connect()
    try:
        rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{paths['events_parquet']}')").fetchone()[0]
    finally:
        con.close()
    assert rows == 4
    assert __import__("pathlib").Path(paths["events_partitioned_dir"]).is_dir()


def test_load_compact_replay_events_restores_sample_weights(tmp_path) -> None:
    result = build_compact_replay_from_frame(_sample_frame(), horizon_bars=4)
    paths = export_compact_replay(result, output_dir=tmp_path, tag="unit")

    frame = pd.read_parquet(paths["events_parquet"])
    stripped = frame.drop(columns=[c for c in frame.columns if str(c).startswith("sample_weight_")])
    stripped_path = Path(tmp_path) / "stripped.parquet"
    stripped.to_parquet(stripped_path, index=False)

    loaded = load_compact_replay_events(
        stripped_path,
        start_date="2026-04-01",
        end_date="2026-04-04",
        symbols="NIFTY,BANKNIFTY",
        horizon_bars=4,
        ensure_sample_weights_present=True,
    )

    for col in ("sample_weight_ce_1p5x", "sample_weight_pe_1p5x", "sample_weight_ce_2p0x", "sample_weight_pe_2p0x"):
        assert col in loaded.columns
        assert loaded[col].notna().all()


def test_feature_column_validator_rejects_outcome_as_trainable() -> None:
    validation = validate_feature_columns([*FEATURE_COLUMNS, "future_high_15m"])
    assert not validation.ok
    assert any(issue.feature_name == "future_high_15m" for issue in validation.issues)


def test_data_invariant_report_flags_negative_prices_and_duplicate_ids() -> None:
    result = build_compact_replay_from_frame(_sample_frame(), horizon_bars=4)
    bad = result.events.copy()
    bad.loc[1, "event_id"] = bad.loc[0, "event_id"]
    bad.loc[2, "ce_option_close"] = -1.0
    report = data_invariant_report(bad)

    assert report["ok"] is False
    assert report["duplicate_event_id_count"] == 1
    assert report["negative_value_violations"]["ce_option_close"] == 1


def test_build_and_export_compact_replay_shards_by_session_date(tmp_path, monkeypatch) -> None:
    dates = [date(2026, 4, 1), date(2026, 4, 2)]

    def fake_dates(**_: object) -> list[date]:
        return dates

    def fake_frame(**kwargs: object) -> pd.DataFrame:
        session_date = kwargs["start_date"]
        frame = _sample_frame().iloc[[0]].copy()
        frame["session_date"] = session_date
        frame["event_ts"] = pd.Timestamp(session_date) + pd.Timedelta(hours=9, minutes=15)
        frame["symbol"] = "NIFTY"
        frame["ce_trade_score_final"] = 70.0
        frame["pe_trade_score_final"] = 30.0
        frame["y_ce_1p5x"] = 1 if session_date == dates[0] else 0
        frame["y_pe_1p5x"] = 0
        return frame

    monkeypatch.setattr("operator_clean.compact_replay.discover_available_session_dates", fake_dates)
    monkeypatch.setattr("operator_clean.compact_replay.build_operator_clean_training_frame", fake_frame)

    summary = build_and_export_compact_replay(
        db_path="unused.duckdb",
        start_date="2026-04-01",
        end_date="2026-04-02",
        symbols="NIFTY",
        horizon_bars=4,
        output_dir=tmp_path,
        tag="sharded_unit",
        shard_by="session_date",
    )

    manifest = summary["shard_manifest"]
    assert manifest["status"] == "success"
    assert manifest["sharding_enabled"] is True
    assert manifest["successful_shards"] == 2
    assert manifest["failed_shards"] == 0
    assert Path(summary["paths"]["shard_manifest_json_latest"]).exists()

    con = duckdb.connect()
    try:
        events = con.execute(f"SELECT * FROM read_parquet('{summary['paths']['events_parquet']}') ORDER BY event_ts").fetchdf()
    finally:
        con.close()
    assert len(events) == 2
    assert events["sequence_num"].tolist() == [1, 2]
    assert pd.isna(events.loc[0, "prev_event_id"])
    assert events.loc[1, "prev_event_id"] == events.loc[0, "event_id"]


def test_build_and_export_compact_replay_shards_continue_on_error(tmp_path, monkeypatch) -> None:
    dates = [date(2026, 4, 1), date(2026, 4, 2)]

    def fake_dates(**_: object) -> list[date]:
        return dates

    def fake_frame(**kwargs: object) -> pd.DataFrame:
        session_date = kwargs["start_date"]
        if session_date == dates[1]:
            raise RuntimeError("boom")
        frame = _sample_frame().iloc[[0]].copy()
        frame["session_date"] = session_date
        frame["event_ts"] = pd.Timestamp(session_date) + pd.Timedelta(hours=9, minutes=15)
        frame["symbol"] = "NIFTY"
        return frame

    monkeypatch.setattr("operator_clean.compact_replay.discover_available_session_dates", fake_dates)
    monkeypatch.setattr("operator_clean.compact_replay.build_operator_clean_training_frame", fake_frame)

    summary = build_and_export_compact_replay(
        db_path="unused.duckdb",
        start_date="2026-04-01",
        end_date="2026-04-02",
        symbols="NIFTY",
        horizon_bars=4,
        output_dir=tmp_path,
        tag="partial_unit",
        shard_by="session_date",
        continue_on_error=True,
    )

    manifest = summary["shard_manifest"]
    assert manifest["status"] == "partial_success"
    assert manifest["successful_shards"] == 1
    assert manifest["failed_shards"] == 1
    assert any(item["status"] == "error" for item in manifest["entries"])
    assert Path(summary["paths"]["events_parquet_latest"]).exists()
