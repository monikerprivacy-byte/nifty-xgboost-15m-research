from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sandbox_intraday_index_cepe_specialist_replay as replay
import sandbox_intraday_index_cepe_specialist_tuner as tuner


def _make_split_df(rows: int, ce_pos: int, pe_pos: int) -> pd.DataFrame:
    ce_vals = [1] * int(ce_pos) + [0] * max(0, rows - int(ce_pos))
    pe_vals = [1] * int(pe_pos) + [0] * max(0, rows - int(pe_pos))
    data = {
        "label": ["CE" if i < max(int(ce_pos), 1) else "PE" for i in range(rows)],
        "y_ce_1p5x": ce_vals[:rows],
        "y_pe_1p5x": pe_vals[:rows],
        "feat_a": [float(i) for i in range(rows)],
    }
    return pd.DataFrame(data)


def test_check_side_coverage_flags_side_starvation() -> None:
    train_df = _make_split_df(rows=26, ce_pos=0, pe_pos=26)
    val_df = _make_split_df(rows=6, ce_pos=0, pe_pos=6)
    test_df = _make_split_df(rows=18, ce_pos=10, pe_pos=8)

    out = tuner._check_side_coverage(train_df, val_df, test_df)

    assert out["ok"] is False
    assert "train_ce_positive_lt_4" in out["issues"]
    assert "val_ce_positive_lt_1" in out["issues"]
    assert out["stats"]["train"]["ce_positive_1p5x"] == 0
    assert out["stats"]["val"]["pe_positive_1p5x"] == 6


def test_check_side_coverage_passes_with_balanced_minimums() -> None:
    train_df = _make_split_df(rows=20, ce_pos=5, pe_pos=8)
    val_df = _make_split_df(rows=10, ce_pos=2, pe_pos=3)
    test_df = _make_split_df(rows=12, ce_pos=4, pe_pos=4)

    out = tuner._check_side_coverage(train_df, val_df, test_df)

    assert out["ok"] is True
    assert out["issues"] == []


def test_tuner_variant_returns_coverage_error_before_fit() -> None:
    split = {
        "train_pool_df": _make_split_df(rows=26, ce_pos=0, pe_pos=26),
        "test_df": _make_split_df(rows=18, ce_pos=10, pe_pos=8),
    }
    split["train_pool_df"]["date"] = [
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-04").date(),
        pd.Timestamp("2026-03-04").date(),
    ]
    split["test_df"]["date"] = [pd.Timestamp("2026-03-05").date()] * len(split["test_df"])
    variant = tuner.SpecialistVariant(name="toy", feature_cols=["feat_a"])

    out = tuner._train_variant(split, variant)

    assert out["error"] == "insufficient_head_split_coverage"
    assert out["coverage_guard"]["ce_head"]["ok"] is False


def test_replay_variant_returns_coverage_error_before_fit() -> None:
    split = {
        "train_pool_df": _make_split_df(rows=26, ce_pos=0, pe_pos=26),
        "test_df": _make_split_df(rows=18, ce_pos=10, pe_pos=8),
    }
    split["train_pool_df"]["date"] = [
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-01").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-02").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-03").date(),
        pd.Timestamp("2026-03-04").date(),
        pd.Timestamp("2026-03-04").date(),
    ]
    split["test_df"]["date"] = [pd.Timestamp("2026-03-05").date()] * len(split["test_df"])
    variant = tuner.SpecialistVariant(name="toy", feature_cols=["feat_a"])

    out = replay._run_variant_replay(split, variant)

    assert out["error"] == "insufficient_head_split_coverage"
    assert out["coverage_guard"]["ce_head"]["ok"] is False


def test_event_frame_tail_guard_detects_stale_pair_feature_tail() -> None:
    bundle = {
        "frame": pd.DataFrame(),
        "meta": {
            "raw_event_dates": ["2026-03-04", "2026-03-05", "2026-03-10", "2026-03-11"],
            "pair_feature_dates": ["2026-03-04", "2026-03-05"],
            "merged_dates": ["2026-03-04", "2026-03-05"],
            "raw_event_date_max": "2026-03-11",
            "pair_feature_date_max": "2026-03-05",
            "merged_date_max": "2026-03-05",
        },
    }

    out = tuner._check_event_frame_tail_coverage(bundle, holdout_days=2)

    assert out["ok"] is False
    assert out["expected_holdout_dates"] == ["2026-03-10", "2026-03-11"]
    assert out["missing_holdout_dates"] == ["2026-03-10", "2026-03-11"]


def test_pair_feature_view_uses_scope_and_event_date_window(monkeypatch) -> None:
    tuner._PAIR_VIEW_CACHE.clear()
    seen: dict[str, object] = {}

    raw_options = pd.DataFrame(
        [
            {"symbol": "NIFTY", "date": pd.Timestamp("2026-02-24").date(), "ts": pd.Timestamp("2026-02-24 09:16:00")},
            {"symbol": "NIFTY", "date": pd.Timestamp("2026-02-25").date(), "ts": pd.Timestamp("2026-02-25 09:16:00")},
            {"symbol": "NIFTY", "date": pd.Timestamp("2026-03-10").date(), "ts": pd.Timestamp("2026-03-10 09:16:00")},
            {"symbol": "NIFTY", "date": pd.Timestamp("2026-03-11").date(), "ts": pd.Timestamp("2026-03-11 09:16:00")},
            {"symbol": "BANKNIFTY", "date": pd.Timestamp("2026-03-10").date(), "ts": pd.Timestamp("2026-03-10 09:16:00")},
        ]
    )
    for col in ("option_type", "strike", "expiry_date", "open", "high", "low", "close", "vol", "oi", "underlying_price", "source", "src_rank", "rn"):
        if col not in raw_options.columns:
            raw_options[col] = 1.0 if col not in ("option_type", "source", "expiry_date") else ("CE" if col == "option_type" else ("stub" if col == "source" else pd.Timestamp("2026-03-26").date()))

    def fake_load_options_1m() -> pd.DataFrame:
        return raw_options.copy()

    def fake_augment_signal_capture_features(df_raw: pl.DataFrame, intraday_mode: bool) -> pl.DataFrame:
        return df_raw

    class FakeDataEngine:
        def get_feature_columns(self):
            return ["feat_base"]

        def engineer_all_features(self, df_raw: pl.DataFrame) -> pl.DataFrame:
            seen["symbols"] = sorted(set(df_raw.get_column("symbol").cast(pl.Utf8).to_list()))
            seen["date_min"] = min(df_raw.get_column("date").to_list())
            seen["date_max"] = max(df_raw.get_column("date").to_list())
            return df_raw.with_columns(pl.lit(1.0).alias("feat_base"))

    def fake_build_pair_frame(df_feat: pl.DataFrame, base_features, time_col: str, forward_bars: int, spike_min_return_pct: float) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "symbol": ["NIFTY", "NIFTY", "NIFTY"],
                "ts": [
                    pd.Timestamp("2026-03-09 09:16:00"),
                    pd.Timestamp("2026-03-10 09:16:00"),
                    pd.Timestamp("2026-03-12 09:16:00"),
                ],
                "ce_signal_directional_pressure": [1.0, 2.0, 3.0],
            }
        )

    def fake_augment_geometry(df_pair: pl.DataFrame, time_col: str) -> pl.DataFrame:
        return df_pair.with_columns(
            [
                pl.lit(0.1).alias("pe_signal_directional_pressure"),
                pl.lit(0.2).alias("ce_signal_force_efficiency"),
                pl.lit(0.3).alias("pe_signal_force_efficiency"),
                pl.lit(0.4).alias("ce_signal_range_to_body"),
                pl.lit(0.5).alias("pe_signal_range_to_body"),
                pl.lit(0.6).alias("ce_signal_wick_skew"),
                pl.lit(0.7).alias("pe_signal_wick_skew"),
                pl.lit(0.8).alias("ce_trend_geom_dist_close_ema21_pct"),
                pl.lit(0.9).alias("pe_trend_geom_dist_close_ema21_pct"),
                pl.lit(1.0).alias("ce_trend_geom_close_vs_mid_pct"),
                pl.lit(1.1).alias("pe_trend_geom_close_vs_mid_pct"),
                pl.lit(1.2).alias("ce_trend_geom_ema21_slope_1_pct"),
                pl.lit(1.3).alias("pe_trend_geom_ema21_slope_1_pct"),
                pl.lit(1.4).alias("ce_trend_geom_slope_accel_3_pct"),
                pl.lit(1.5).alias("pe_trend_geom_slope_accel_3_pct"),
                pl.lit(1.6).alias("cepe_geom_slope_gap_1_pct"),
            ]
        )

    def fake_ensure_feature_cols(df_pair: pl.DataFrame, feature_cols) -> pl.DataFrame:
        out = df_pair
        for col in feature_cols:
            if col not in out.columns:
                out = out.with_columns(pl.lit(0.0).alias(str(col)))
        return out

    monkeypatch.setattr(tuner.futreg, "load_options_1m", fake_load_options_1m)
    monkeypatch.setattr(tuner.signal_tuner, "_augment_signal_capture_features", fake_augment_signal_capture_features)
    monkeypatch.setattr(tuner, "DataEngine", FakeDataEngine)
    monkeypatch.setattr(tuner, "build_pair_frame", fake_build_pair_frame)
    monkeypatch.setattr(tuner.geom_research, "_augment_feature_family_geometry", fake_augment_geometry)
    monkeypatch.setattr(tuner, "ensure_feature_cols", fake_ensure_feature_cols)

    out = tuner._pair_feature_view(scope="nifty_only", raw_event_dates=["2026-03-10", "2026-03-11"])

    assert seen["symbols"] == ["NIFTY"]
    assert str(seen["date_min"]) == "2026-02-24"
    assert str(seen["date_max"]) == "2026-03-11"
    assert out["symbol"].tolist() == ["NIFTY"]
    assert out["ts"].dt.date.tolist() == [pd.Timestamp("2026-03-10").date()]


def test_build_event_frame_bundle_preserves_independent_contract_events(monkeypatch) -> None:
    row = {
        "symbol": "NIFTY",
        "date": pd.Timestamp("2026-02-25").date(),
        "event_ts": pd.Timestamp("2026-02-25 09:30:00"),
        "label": "PE",
        "ce_hit_1p5x": 0,
        "pe_hit_1p5x": 1,
        "ce_hit_2p0x": 0,
        "pe_hit_2p0x": 0,
        "ce_minutes_to_1p5x": None,
        "pe_minutes_to_1p5x": 20.0,
        "ce_mae_before_1p5x_pct": -8.0,
        "pe_mae_before_1p5x_pct": -3.0,
        "ce_strike": 23000.0,
        "pe_strike": 23100.0,
        "ce_expiry": pd.Timestamp("2026-03-24").date(),
        "pe_expiry": pd.Timestamp("2026-03-31").date(),
        "ce_signal_directional_pressure": 0.1,
        "pe_signal_directional_pressure": 0.7,
        "ce_signal_force_efficiency": 0.2,
        "pe_signal_force_efficiency": 0.9,
        "ce_signal_range_to_body": 2.0,
        "pe_signal_range_to_body": 1.1,
        "ce_signal_wick_skew": -0.1,
        "pe_signal_wick_skew": 0.2,
        "ce_trend_geom_dist_close_ema21_pct": -1.0,
        "pe_trend_geom_dist_close_ema21_pct": 2.2,
        "ce_trend_geom_close_vs_mid_pct": -0.4,
        "pe_trend_geom_close_vs_mid_pct": 1.3,
        "ce_trend_geom_ema21_slope_1_pct": -0.2,
        "pe_trend_geom_ema21_slope_1_pct": 0.5,
        "ce_trend_geom_slope_accel_3_pct": -0.1,
        "pe_trend_geom_slope_accel_3_pct": 0.4,
        "cepe_geom_slope_gap_1_pct": -0.7,
    }
    for col in tuner.cepe_fut.OPTION_FEATURES + tuner.cepe_fut.FUTURES_FEATURES:
        row.setdefault(col, 0.0)
    frame = pd.DataFrame([row])

    monkeypatch.setattr(tuner.cepe_fut, "build_cepe_only_events", lambda: frame.copy())

    out = tuner._build_event_frame_bundle(holdout_days=2, scope="nifty_only")

    assert len(out["frame"]) == 1
    assert out["frame"]["date"].tolist() == [pd.Timestamp("2026-02-25").date()]
    assert out["frame"]["y_ce_1p5x"].tolist() == [0]
    assert out["frame"]["y_pe_1p5x"].tolist() == [1]
    assert out["meta"]["raw_event_dates"] == ["2026-02-25"]
    assert out["meta"]["merged_dates"] == ["2026-02-25"]


def test_select_head_split_uses_head_specific_latest_valid_suffix() -> None:
    rows = []
    for d, pos_count, total in [
        ("2026-03-01", 0, 8),
        ("2026-03-02", 0, 8),
        ("2026-03-03", 1, 8),
        ("2026-03-04", 8, 8),
    ]:
        day = pd.Timestamp(d).date()
        for i in range(total):
            rows.append(
                {
                    "date": day,
                    "y_ce_1p5x": 1 if i < pos_count else 0,
                    "feat_a": float(i),
                    "label": "CE" if i < pos_count else "PE",
                }
            )
    frame = pd.DataFrame(rows)

    out = tuner._select_head_split(frame, target_col="y_ce_1p5x", head_name="CE")

    assert out["ok"] is True
    assert out["val_dates"] == ["2026-03-04"]
    assert out["train_stats"]["positives"] == 1
    assert out["val_stats"]["positives"] == 8


def test_select_head_split_can_use_longer_suffix_for_other_head() -> None:
    rows = []
    for d, pos_count, total in [
        ("2026-03-01", 8, 8),
        ("2026-03-02", 8, 8),
        ("2026-03-03", 4, 8),
        ("2026-03-04", 0, 8),
    ]:
        day = pd.Timestamp(d).date()
        for i in range(total):
            rows.append(
                {
                    "date": day,
                    "y_pe_1p5x": 1 if i < pos_count else 0,
                    "feat_a": float(i),
                    "label": "PE" if i < pos_count else "CE",
                }
            )
    frame = pd.DataFrame(rows)

    out = tuner._select_head_split(frame, target_col="y_pe_1p5x", head_name="PE")

    assert out["ok"] is True
    assert out["val_dates"] == ["2026-03-03", "2026-03-04"]
    assert out["train_stats"]["positives"] == 16
    assert out["val_stats"]["positives"] == 4
