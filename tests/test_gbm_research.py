from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from scripts.gbm_research import (
    DEFAULT_CHECKPOINTS_SECONDS,
    DEFAULT_LOOKBACK_WINDOWS_SECONDS,
    DEFAULT_MEAN_WINDOWS_SECONDS,
    DEFAULT_VOL_WINDOWS_SECONDS,
    assert_research_normalization_current,
    build_research_feature_panel,
    calibration_buckets,
    cached_research_feature_panel,
    chronological_contract_split,
    compute_probability_metrics,
    ensure_research_data_current,
    format_elapsed,
    kalshi_fee,
    latest_complete_research_end,
    latest_complete_utc_end,
    load_btc_bars,
    load_contracts,
    polymarket_fee,
    research_normalization_report,
    simulated_backtest_summary,
    simulated_backtest_trades,
    student_t_gbm_prob_down,
    walk_forward_contract_splits,
    walk_forward_probability_predictions,
)


def test_default_calibration_grids_are_reduced() -> None:
    assert DEFAULT_MEAN_WINDOWS_SECONDS == [3600, 43200, 86400]
    assert DEFAULT_VOL_WINDOWS_SECONDS == [300, 600, 1200, 1800, 10800, 21600]
    assert DEFAULT_LOOKBACK_WINDOWS_SECONDS == [300, 600, 1200, 1800, 3600, 10800, 21600, 43200, 86400]


def test_default_prediction_checkpoints_are_pre_expiry_seconds() -> None:
    assert len(DEFAULT_CHECKPOINTS_SECONDS) == 300
    assert DEFAULT_CHECKPOINTS_SECONDS[0] == 300
    assert DEFAULT_CHECKPOINTS_SECONDS[-1] == 1


def test_format_elapsed_is_human_readable() -> None:
    assert format_elapsed(0.42) == "0.4s"
    assert format_elapsed(65.4) == "1m 5s"
    assert format_elapsed(3661.0) == "1h 1m 1s"


def test_student_t_gbm_probability_is_bounded_and_atm_near_half() -> None:
    prob_down = student_t_gbm_prob_down(
        current_price=100.0,
        reference_price=100.0,
        seconds_to_expiry=60,
        mean_log_return=0.0,
        vol_log_return=0.001,
        df=5,
    )

    assert 0.0 <= prob_down <= 1.0
    assert prob_down == pytest_approx(0.5, abs=0.03)


def test_student_t_gbm_probability_increases_with_reference_price() -> None:
    lower_threshold = student_t_gbm_prob_down(100.0, 99.0, 60, 0.0, 0.001, 5)
    higher_threshold = student_t_gbm_prob_down(100.0, 101.0, 60, 0.0, 0.001, 5)

    assert higher_threshold > lower_threshold


def test_student_t_gbm_probability_returns_nan_for_invalid_volatility() -> None:
    prob_down = student_t_gbm_prob_down(100.0, 100.0, 60, 0.0, 0.0, 5)

    assert math.isnan(prob_down)


def test_chronological_contract_split_preserves_order() -> None:
    contracts = pd.DataFrame(
        [
            {"condition_id": "c3", "start_ts": "2026-01-01T00:10:00Z"},
            {"condition_id": "c1", "start_ts": "2026-01-01T00:00:00Z"},
            {"condition_id": "c2", "start_ts": "2026-01-01T00:05:00Z"},
            {"condition_id": "c4", "start_ts": "2026-01-01T00:15:00Z"},
            {"condition_id": "c5", "start_ts": "2026-01-01T00:20:00Z"},
        ]
    )

    calibration, test = chronological_contract_split(contracts, calibration_fraction=0.6)

    assert calibration["condition_id"].tolist() == ["c1", "c2", "c3"]
    assert test["condition_id"].tolist() == ["c4", "c5"]


def test_load_contracts_ignores_old_layout_parquet(tmp_path) -> None:
    contracts_dir = tmp_path / "contracts_5m_btc"
    contracts_dir.mkdir()
    pd.DataFrame(
        [
            {
                "market_slug": "btc-updown-5m-1",
                "condition_id": "0xabc",
                "yes_token_id": "yes",
                "no_token_id": "no",
                "start_ts": "2026-04-13T19:00:00Z",
                "end_ts": "2026-04-13T19:05:00Z",
                "question": "Bitcoin Up or Down",
                "reference_price": None,
                "resolution_source": "chainlink",
                "raw_gamma_path": "data/raw/gamma/example.json",
            }
        ]
    ).to_parquet(contracts_dir / "canonical.parquet", index=False)
    pd.DataFrame(
        [
            {
                "id": "old",
                "condition_id": "0xold",
                "slug": "btc-updown-5m-old",
                "start_date": "2026-03-01T00:00:00Z",
                "end_date": "2026-03-01T00:05:00Z",
            }
        ]
    ).to_parquet(contracts_dir / "old_layout.parquet", index=False)

    loaded = load_contracts(contracts_dir)

    assert loaded["condition_id"].tolist() == ["0xabc"]
    assert str(loaded["start_ts"].dtype) == "datetime64[ns, UTC]"


def test_load_contracts_infers_polymarket_resolution_from_raw_gamma(tmp_path) -> None:
    raw_file = tmp_path / "raw_gamma.json"
    raw_file.write_text(
        """
        {
          "response": {
            "json": {
              "slug": "btc-updown-5m-1",
              "conditionId": "0xabc",
              "outcomes": "[\\"Up\\",\\"Down\\"]",
              "outcomePrices": "[\\"0\\",\\"1\\"]"
            }
          }
        }
        """,
        encoding="utf-8",
    )
    contracts_dir = tmp_path / "contracts_5m_btc"
    contracts_dir.mkdir()
    pd.DataFrame(
        [
            {
                "market_slug": "btc-updown-5m-1",
                "condition_id": "0xabc",
                "yes_token_id": "yes",
                "no_token_id": "no",
                "start_ts": "2026-04-13T19:00:00Z",
                "end_ts": "2026-04-13T19:05:00Z",
                "raw_gamma_path": str(raw_file),
            }
        ]
    ).to_parquet(contracts_dir / "canonical.parquet", index=False)

    loaded = load_contracts(contracts_dir)

    assert loaded["polymarket_realized_up"].tolist() == [False]


def test_load_btc_bars_computes_returns_after_sorting(tmp_path) -> None:
    bars_dir = tmp_path / "btc_bars_1s"
    bars_dir.mkdir()
    pd.DataFrame(
        [
            {"timestamp": pd.Timestamp("2026-01-01T00:00:02Z"), "symbol": "BTCUSDT", "high": 121.0, "low": 121.0},
            {"timestamp": pd.Timestamp("2026-01-01T00:00:00Z"), "symbol": "BTCUSDT", "high": 100.0, "low": 100.0},
            {"timestamp": pd.Timestamp("2026-01-01T00:00:01Z"), "symbol": "BTCUSDT", "high": 110.0, "low": 110.0},
        ]
    ).to_parquet(bars_dir / "part.parquet", index=False)

    loaded = load_btc_bars(bars_dir)

    assert loaded["timestamp"].tolist() == list(pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="s"))
    assert math.isnan(loaded.iloc[0]["log_return"])
    assert loaded.iloc[1]["log_return"] == pytest_approx(math.log(110.0 / 100.0), abs=1e-12)
    assert loaded.iloc[2]["log_return"] == pytest_approx(math.log(121.0 / 110.0), abs=1e-12)


def test_compute_probability_metrics_returns_finite_values() -> None:
    predictions = pd.DataFrame(
        [
            {"prob_up": 0.8, "realized_up": True},
            {"prob_up": 0.6, "realized_up": True},
            {"prob_up": 0.4, "realized_up": False},
            {"prob_up": 0.2, "realized_up": False},
        ]
    )

    metrics = compute_probability_metrics(predictions)

    assert metrics["count"] == 4
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert math.isfinite(metrics["log_loss"])


def test_calibration_buckets_default_to_two_percent_width() -> None:
    predictions = pd.DataFrame(
        [
            {"prob_up": 0.01, "realized_up": False},
            {"prob_up": 0.03, "realized_up": True},
        ]
    )

    buckets = calibration_buckets(predictions)

    assert buckets["bucket_left"].tolist() == [0.0, 0.02]
    assert buckets["bucket_right"].tolist() == [0.02, 0.04]


def test_calibration_buckets_can_use_polymarket_resolution_labels() -> None:
    predictions = pd.DataFrame(
        [
            {"prob_up": 0.91, "realized_up_binance": False, "realized_up_polymarket": True},
            {"prob_up": 0.915, "realized_up_binance": False, "realized_up_polymarket": True},
        ]
    )

    buckets = calibration_buckets(predictions, label_col="realized_up_polymarket")

    assert buckets["realized_frequency"].tolist() == [1.0]


def test_polymarket_fee_uses_crypto_fee_formula() -> None:
    assert polymarket_fee(0.40) == pytest_approx(0.0168, abs=1e-12)
    assert polymarket_fee(0.40, share_count=2.0) == pytest_approx(0.0336, abs=1e-12)


def test_simulated_backtest_trades_every_qualifying_checkpoint_independently() -> None:
    predictions = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01T00:00:01Z"),
                "condition_id": "c1",
                "seconds_to_expiry": 60,
                "prob_up": 0.70,
                "prob_down": 0.30,
                "yes_mid": 0.60,
                "yes_ask": 0.62,
                "no_mid": 0.20,
                "no_ask": 0.22,
                "realized_up": True,
            },
            {
                "timestamp": pd.Timestamp("2026-01-01T00:00:02Z"),
                "condition_id": "c1",
                "seconds_to_expiry": 59,
                "prob_up": 0.65,
                "prob_down": 0.35,
                "yes_mid": 0.60,
                "yes_ask": 0.62,
                "no_mid": 0.20,
                "no_ask": 0.22,
                "realized_up": True,
            },
        ]
    )

    trades = simulated_backtest_trades(predictions, min_edge=0.05, fee_rate=0.07)

    assert trades["side"].tolist() == ["up", "down", "down"]
    assert trades["seconds_to_expiry"].tolist() == [60, 60, 59]
    assert trades["market_price"].tolist() == pytest_approx_list([0.62, 0.22, 0.22])
    assert trades["edge"].tolist() == pytest_approx_list([0.08, 0.08, 0.13])
    assert trades["fee"].tolist() == pytest_approx_list([0.016492, 0.012012, 0.012012])
    assert trades["net_pnl"].tolist() == pytest_approx_list([0.363508, -0.232012, -0.232012])


def test_simulated_backtest_trades_can_use_polymarket_resolution_labels() -> None:
    predictions = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01T00:00:01Z"),
                "condition_id": "c1",
                "seconds_to_expiry": 60,
                "prob_up": 0.70,
                "prob_down": 0.30,
                "yes_mid": 0.60,
                "yes_ask": 0.62,
                "no_mid": 0.40,
                "no_ask": 0.42,
                "realized_up_binance": False,
                "realized_up_polymarket": True,
            },
        ]
    )

    trades = simulated_backtest_trades(predictions, min_edge=0.05, fee_rate=0.07, label_col="realized_up_polymarket")

    assert trades["side"].tolist() == ["up"]
    assert trades["realized"].tolist() == [True]
    assert trades["net_pnl"].tolist() == pytest_approx_list([0.363508])


def test_simulated_backtest_trades_require_minimum_side_probability() -> None:
    predictions = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01T00:00:01Z"),
                "condition_id": "c1",
                "seconds_to_expiry": 60,
                "prob_up": 0.64,
                "prob_down": 0.36,
                "yes_mid": 0.50,
                "yes_ask": 0.52,
                "no_mid": 0.20,
                "no_ask": 0.22,
                "realized_up": True,
            },
            {
                "timestamp": pd.Timestamp("2026-01-01T00:00:02Z"),
                "condition_id": "c2",
                "seconds_to_expiry": 60,
                "prob_up": 0.66,
                "prob_down": 0.34,
                "yes_mid": 0.50,
                "yes_ask": 0.52,
                "no_mid": 0.20,
                "no_ask": 0.22,
                "realized_up": True,
            },
        ]
    )

    trades = simulated_backtest_trades(predictions, min_edge=0.05, fee_rate=0.07, min_probability=0.65)

    assert trades["condition_id"].tolist() == ["c2"]
    assert trades["side"].tolist() == ["up"]
    assert trades["probability"].tolist() == pytest_approx_list([0.66])


def test_simulated_backtest_rejects_min_edge_outside_unit_interval() -> None:
    try:
        simulated_backtest_trades(pd.DataFrame(), min_edge=1.01)
    except ValueError as exc:
        assert "min_edge" in str(exc)
    else:
        raise AssertionError("Expected invalid min_edge to raise")


def test_simulated_backtest_rejects_min_probability_outside_unit_interval() -> None:
    try:
        simulated_backtest_trades(pd.DataFrame(), min_edge=0.05, min_probability=1.01)
    except ValueError as exc:
        assert "min_probability" in str(exc)
    else:
        raise AssertionError("Expected invalid min_probability to raise")


def test_simulated_backtest_summary_reports_quant_statistics() -> None:
    trades = pd.DataFrame(
        [
            {"timestamp": pd.Timestamp("2026-01-01T00:00:01Z"), "net_pnl": 0.4, "gross_pnl": 0.42, "fee": 0.02, "realized": True, "side": "up"},
            {"timestamp": pd.Timestamp("2026-01-01T00:00:02Z"), "net_pnl": -0.2, "gross_pnl": -0.19, "fee": 0.01, "realized": False, "side": "down"},
            {"timestamp": pd.Timestamp("2026-01-01T00:00:03Z"), "net_pnl": 0.1, "gross_pnl": 0.11, "fee": 0.01, "realized": True, "side": "up"},
        ]
    )

    summary = simulated_backtest_summary(trades)

    assert summary["trades"] == 3
    assert summary["hit_rate"] == pytest_approx(2 / 3, abs=1e-12)
    assert summary["total_net_pnl"] == pytest_approx(0.3, abs=1e-12)
    assert summary["max_drawdown"] == pytest_approx(0.2, abs=1e-12)


def test_walk_forward_contract_splits_use_six_day_train_one_day_test_windows() -> None:
    contracts = pd.DataFrame(
        [
            {"condition_id": f"c{day}", "start_ts": f"2026-01-{day:02d}T00:00:00Z"}
            for day in range(1, 10)
        ]
    )

    folds = walk_forward_contract_splits(contracts)

    assert len(folds) == 3
    assert folds[0]["calibration_contracts"]["condition_id"].tolist() == ["c1", "c2", "c3", "c4", "c5", "c6"]
    assert folds[0]["test_contracts"]["condition_id"].tolist() == ["c7"]
    assert folds[1]["test_contracts"]["condition_id"].tolist() == ["c8"]
    assert folds[2]["test_contracts"]["condition_id"].tolist() == ["c9"]


def test_walk_forward_contract_splits_exclude_partial_final_test_day() -> None:
    starts = pd.date_range("2026-06-01T00:00:00Z", "2026-06-11T03:55:00Z", freq="5min")
    contracts = pd.DataFrame(
        [
            {
                "condition_id": f"c{index}",
                "start_ts": start,
                "end_ts": start + pd.Timedelta(minutes=5),
            }
            for index, start in enumerate(starts)
        ]
    )

    folds = walk_forward_contract_splits(contracts)

    assert folds[-1]["test_start"] == pd.Timestamp("2026-06-10T00:00:00Z")
    assert folds[-1]["test_end"] == pd.Timestamp("2026-06-11T00:00:00Z")
    assert folds[-1]["test_contracts"]["start_ts"].min() == pd.Timestamp("2026-06-10T00:00:00Z")
    assert folds[-1]["test_contracts"]["start_ts"].max() == pd.Timestamp("2026-06-10T23:55:00Z")


def test_walk_forward_probability_predictions_start_after_calibration_and_exclude_partial_final_day() -> None:
    starts = [pd.Timestamp("2026-04-13T19:00:00Z")]
    starts.extend(pd.date_range("2026-04-14T00:00:00Z", "2026-06-11T03:00:00Z", freq="1D").tolist())
    panel = pd.DataFrame(
        [
            {
                "timestamp": start + pd.Timedelta(minutes=4),
                "condition_id": f"c{index}",
                "market_slug": f"m{index}",
                "start_ts": start,
                "end_ts": start + pd.Timedelta(minutes=5),
                "seconds_to_expiry": 60,
                "current_price": 100.0,
                "reference_price": 100.0,
                "realized_up": index % 2 == 0,
                "realized_up_polymarket": index % 2 == 0,
                "mean_return_300s": 0.0,
                "vol_return_300s": 0.001,
                "yes_mid": 0.50,
                "no_mid": 0.50,
            }
            for index, start in enumerate(starts)
        ]
    )

    predictions = walk_forward_probability_predictions(
        panel,
        train_days=6,
        test_days=1,
        step_days=1,
        mean_windows=[300],
        vol_windows=[300],
        tail_dfs=[3],
    )

    assert predictions["start_ts"].min() == pd.Timestamp("2026-04-19T00:00:00Z")
    assert predictions["start_ts"].max() == pd.Timestamp("2026-06-10T00:00:00Z")
    assert "fold" in predictions.columns


def test_cached_research_feature_panel_reuses_valid_cache(tmp_path) -> None:
    contracts, btc_bars, quotes = sample_panel_inputs()
    cache_dir = tmp_path / "features"
    panel = cached_research_feature_panel(contracts, btc_bars, quotes, cache_dir=cache_dir, checkpoints_seconds=[60], windows=[300])
    panel.loc[:, "current_price"] = 12345.0
    panel.to_parquet(cache_dir / "research_feature_panel.parquet", index=False)

    cached = cached_research_feature_panel(contracts, btc_bars, quotes, cache_dir=cache_dir, checkpoints_seconds=[60], windows=[300])

    assert cached["current_price"].tolist() == [12345.0]


def test_cached_research_feature_panel_rebuilds_when_signature_changes(tmp_path) -> None:
    contracts, btc_bars, quotes = sample_panel_inputs()
    cache_dir = tmp_path / "features"
    cached_research_feature_panel(contracts, btc_bars, quotes, cache_dir=cache_dir, checkpoints_seconds=[60], windows=[300])
    changed_quotes = pd.concat(
        [
            quotes,
            pd.DataFrame(
                [
                    {
                        "timestamp": pd.Timestamp("2026-01-01T00:00:30Z"),
                        "condition_id": "c1",
                        "yes_mid": 0.55,
                        "yes_ask": 0.56,
                        "no_mid": 0.45,
                        "no_ask": 0.46,
                        "yes_spread": 0.02,
                        "no_spread": 0.02,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    rebuilt = cached_research_feature_panel(contracts, btc_bars, changed_quotes, cache_dir=cache_dir, checkpoints_seconds=[60], windows=[300])

    assert len(rebuilt) == 1
    assert rebuilt["current_price"].tolist() != [12345.0]


def test_build_research_feature_panel_contains_processed_modeling_rows() -> None:
    contracts, btc_bars, quotes = sample_panel_inputs()

    panel = build_research_feature_panel(contracts, btc_bars, quotes, checkpoints_seconds=[60], windows=[300])

    assert panel["condition_id"].tolist() == ["c1"]
    assert "mean_return_300s" in panel.columns
    assert "vol_return_300s" in panel.columns
    assert "yes_ask" in panel.columns
    assert "no_ask" in panel.columns


def test_build_research_feature_panel_uses_previous_second_for_prediction_inputs() -> None:
    contracts, btc_bars, quotes = sample_panel_inputs()

    panel = build_research_feature_panel(contracts, btc_bars, quotes, checkpoints_seconds=[60], windows=[300])
    prediction_ts = contracts.iloc[0]["end_ts"] - pd.Timedelta(seconds=60)
    feature_ts = prediction_ts - pd.Timedelta(seconds=1)
    expected_current_price = btc_bars.loc[btc_bars["timestamp"] == feature_ts, "btc_mid"].iloc[0]

    assert panel.iloc[0]["timestamp"] == prediction_ts
    assert panel.iloc[0]["feature_timestamp"] == feature_ts
    assert panel.iloc[0]["current_price"] == expected_current_price


def test_latest_complete_utc_end_uses_current_utc_midnight() -> None:
    now = datetime(2026, 6, 15, 3, 0, tzinfo=UTC)

    assert latest_complete_utc_end(now) == datetime(2026, 6, 15, 0, 0, tzinfo=UTC)


def test_ensure_research_data_current_runs_backfill_when_stale(tmp_path) -> None:
    calls: list[list[str]] = []

    def runner(command: list[str]) -> int:
        calls.append(command)
        return 0

    result = ensure_research_data_current(
        data_root=tmp_path,
        start=datetime(2026, 4, 13, 19, tzinfo=UTC),
        now=datetime(2026, 6, 15, 3, tzinfo=UTC),
        runner=runner,
    )

    assert result["was_current"] is False
    assert calls
    assert "--end" in calls[0]
    assert "2026-06-15T00:00:00Z" in calls[0]


def test_ensure_research_data_current_starts_from_first_missing_quote_hour(tmp_path) -> None:
    write_current_contracts_and_btc(tmp_path, datetime(2026, 6, 15, tzinfo=UTC))
    quotes_dir = tmp_path / "normalized" / "contract_quotes_1s" / "source_hour=2026-06-11T03"
    quotes_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-06-11T03:59:59Z"),
                "condition_id": "c1",
                "yes_mid": 0.5,
                "no_mid": 0.5,
            },
        ]
    ).to_parquet(quotes_dir / "part.parquet", index=False)
    calls: list[list[str]] = []

    result = ensure_research_data_current(
        data_root=tmp_path,
        start=datetime(2026, 4, 13, 19, tzinfo=UTC),
        now=datetime(2026, 6, 15, 3, tzinfo=UTC),
        runner=lambda command: calls.append(command) or 0,
    )

    assert result["was_current"] is False
    assert result["backfill_start"] == datetime(2026, 6, 11, 4, tzinfo=UTC)
    assert calls[0][calls[0].index("--start") + 1] == "2026-06-11T04:00:00Z"


def test_ensure_research_data_current_reruns_partial_missing_hour(tmp_path) -> None:
    write_current_contracts_and_btc(tmp_path, datetime(2026, 6, 15, tzinfo=UTC))
    quotes_dir = tmp_path / "normalized" / "contract_quotes_1s" / "source_hour=2026-06-11T03"
    quotes_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-06-11T03:05:17Z"),
                "condition_id": "c1",
                "yes_mid": 0.5,
                "no_mid": 0.5,
            },
        ]
    ).to_parquet(quotes_dir / "part.parquet", index=False)
    calls: list[list[str]] = []

    result = ensure_research_data_current(
        data_root=tmp_path,
        start=datetime(2026, 4, 13, 19, tzinfo=UTC),
        now=datetime(2026, 6, 15, 3, tzinfo=UTC),
        runner=lambda command: calls.append(command) or 0,
    )

    assert result["backfill_start"] == datetime(2026, 6, 11, 3, tzinfo=UTC)
    assert calls[0][calls[0].index("--start") + 1] == "2026-06-11T03:00:00Z"


def test_ensure_research_data_current_skips_backfill_when_current(tmp_path) -> None:
    bars_dir = tmp_path / "normalized" / "btc_bars_1s" / "date=2026-06-14"
    bars_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"timestamp": pd.Timestamp("2026-06-14T23:59:59Z"), "symbol": "BTCUSDT", "high": 1.0, "low": 1.0},
        ]
    ).to_parquet(bars_dir / "part.parquet", index=False)
    contracts_dir = tmp_path / "normalized" / "contracts_5m_btc"
    contracts_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "market_slug": "btc-updown-5m-1",
                "condition_id": "c1",
                "yes_token_id": "yes",
                "no_token_id": "no",
                "start_ts": pd.Timestamp("2026-06-14T23:55:00Z"),
                "end_ts": pd.Timestamp("2026-06-15T00:00:00Z"),
            }
        ]
    ).to_parquet(contracts_dir / "part.parquet", index=False)
    quotes_dir = tmp_path / "normalized" / "contract_quotes_1s" / "date=2026-06-14"
    quotes_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-06-14T23:59:59Z"),
                "condition_id": "c1",
                "yes_mid": 0.5,
                "no_mid": 0.5,
            }
        ]
    ).to_parquet(quotes_dir / "part.parquet", index=False)
    calls: list[list[str]] = []

    result = ensure_research_data_current(
        data_root=tmp_path,
        start=datetime(2026, 4, 13, 19, tzinfo=UTC),
        now=datetime(2026, 6, 15, 3, tzinfo=UTC),
        runner=lambda command: calls.append(command) or 0,
    )

    assert result["was_current"] is True
    assert calls == []


def test_research_normalization_report_checks_quote_midpoint_coverage() -> None:
    research_end = pd.Timestamp("2026-06-15T00:00:00Z")
    contracts = pd.DataFrame(
        [
            {
                "condition_id": "c1",
                "end_ts": pd.Timestamp("2026-06-15T00:00:00Z"),
            }
        ]
    )
    btc_bars = pd.DataFrame(
        [
            {"timestamp": pd.Timestamp("2026-06-14T23:59:59Z")},
        ]
    )
    quotes = pd.DataFrame(
        [
            {"timestamp": pd.Timestamp("2026-06-11T03:59:59Z"), "yes_mid": 0.5, "no_mid": 0.5},
        ]
    )

    report = research_normalization_report(contracts, btc_bars, quotes, research_end)

    quote_row = report[report["dataset"] == "contract_quotes_1s"].iloc[0]
    assert not quote_row["is_current"]
    assert quote_row["usable_midpoint_end"] == pd.Timestamp("2026-06-11T03:59:59Z")


def test_assert_research_normalization_current_raises_for_stale_quotes() -> None:
    research_end = pd.Timestamp("2026-06-15T00:00:00Z")
    contracts = pd.DataFrame([{"condition_id": "c1", "end_ts": pd.Timestamp("2026-06-15T00:00:00Z")}])
    btc_bars = pd.DataFrame([{"timestamp": pd.Timestamp("2026-06-14T23:59:59Z")}])
    quotes = pd.DataFrame([{"timestamp": pd.Timestamp("2026-06-11T03:59:59Z"), "yes_mid": 0.5, "no_mid": 0.5}])

    try:
        assert_research_normalization_current(contracts, btc_bars, quotes, research_end)
    except ValueError as exc:
        assert "contract_quotes_1s" in str(exc)
    else:
        raise AssertionError("Expected stale quote coverage to raise")


def test_latest_complete_research_end_uses_latest_common_complete_data() -> None:
    target_end = pd.Timestamp("2026-06-15T00:00:00Z")
    quote_end = pd.Timestamp("2026-06-11T03:59:59Z")
    contracts = pd.DataFrame(
        [
            {"condition_id": "c1", "end_ts": quote_end + pd.Timedelta(seconds=1)},
            {"condition_id": "c2", "end_ts": target_end},
        ]
    )
    btc_bars = pd.DataFrame(
        [
            {"timestamp": quote_end},
            {"timestamp": target_end - pd.Timedelta(seconds=1)},
        ]
    )
    quotes = pd.DataFrame([{"timestamp": quote_end, "yes_mid": 0.5, "no_mid": 0.5}])

    research_end = latest_complete_research_end(contracts, btc_bars, quotes, target_end)

    assert research_end == pd.Timestamp("2026-06-11T04:00:00Z")
    assert_research_normalization_current(
        contracts[contracts["end_ts"] <= research_end].copy(),
        btc_bars[btc_bars["timestamp"] < research_end].copy(),
        quotes[quotes["timestamp"] < research_end].copy(),
        research_end,
    )


def test_latest_complete_research_end_caps_at_target_when_data_is_current() -> None:
    target_end = pd.Timestamp("2026-06-15T00:00:00Z")
    contracts = pd.DataFrame([{"condition_id": "c1", "end_ts": target_end}])
    btc_bars = pd.DataFrame([{"timestamp": target_end - pd.Timedelta(seconds=1)}])
    quotes = pd.DataFrame([{"timestamp": target_end - pd.Timedelta(seconds=1), "yes_mid": 0.5, "no_mid": 0.5}])

    assert latest_complete_research_end(contracts, btc_bars, quotes, target_end) == target_end


def test_kalshi_fee_is_flat_per_contract() -> None:
    # fee is independent of price
    assert kalshi_fee(0.10) == kalshi_fee(0.90)
    assert kalshi_fee(0.50, share_count=2.0) == pytest_approx(0.14, abs=1e-12)


def test_kalshi_fee_series_has_same_length_as_input() -> None:
    prices = pd.Series([0.10, 0.50, 0.90])
    fees = kalshi_fee(prices)
    assert isinstance(fees, pd.Series)
    assert len(fees) == 3
    assert all(fees == fees.iloc[0])  # all identical


def test_simulated_backtest_trades_uses_fee_fn_when_provided() -> None:
    predictions = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01T00:00:01Z"),
                "condition_id": "c1",
                "seconds_to_expiry": 60,
                "prob_up": 0.70,
                "prob_down": 0.30,
                "yes_mid": 0.60,
                "yes_ask": 0.62,
                "no_mid": 0.20,
                "no_ask": 0.22,
                "realized_up": True,
            },
        ]
    )
    # With polymarket fee (price-dependent): fee on yes_ask=0.62 is 0.07*0.62*0.38 ≈ 0.016492
    pm_trades = simulated_backtest_trades(predictions, min_edge=0.05, fee_rate=0.07)
    # With kalshi flat fee: 0.07 per contract regardless of price
    k_trades = simulated_backtest_trades(predictions, min_edge=0.05, fee_fn=kalshi_fee)

    pm_fee = pm_trades[pm_trades["side"] == "up"]["fee"].iloc[0]
    k_fee = k_trades[k_trades["side"] == "up"]["fee"].iloc[0]
    assert pm_fee == pytest_approx(0.016492, abs=1e-5)
    assert k_fee == pytest_approx(0.07, abs=1e-12)
    assert pm_fee != k_fee


def sample_panel_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=301, freq="s")
    btc_bars = pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "timestamp": timestamps,
            "high": np.linspace(100.0, 101.0, len(timestamps)),
            "low": np.linspace(99.0, 100.0, len(timestamps)),
        }
    )
    btc_bars["btc_mid"] = (btc_bars["high"] + btc_bars["low"]) / 2
    btc_bars["log_return"] = np.log(btc_bars["btc_mid"] / btc_bars["btc_mid"].shift(1))
    contracts = pd.DataFrame(
        [
            {
                "market_slug": "btc-updown-5m-1",
                "condition_id": "c1",
                "start_ts": timestamps[0],
                "end_ts": timestamps[-1],
            }
        ]
    )
    quotes = pd.DataFrame(
        [
            {
                "timestamp": timestamps[0],
                "condition_id": "c1",
                "yes_mid": 0.51,
                "yes_ask": 0.52,
                "no_mid": 0.49,
                "no_ask": 0.50,
                "yes_spread": 0.02,
                "no_spread": 0.02,
            }
        ]
    )
    return contracts, btc_bars, quotes


def write_current_contracts_and_btc(root: PathLike, target_end: datetime) -> None:
    target_last_second = target_end - timedelta(seconds=1)
    bars_dir = root / "normalized" / "btc_bars_1s" / "date=2026-06-14"
    bars_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {"timestamp": pd.Timestamp(target_last_second), "symbol": "BTCUSDT", "high": 1.0, "low": 1.0},
        ]
    ).to_parquet(bars_dir / "part.parquet", index=False)
    contracts_dir = root / "normalized" / "contracts_5m_btc"
    contracts_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "market_slug": "btc-updown-5m-1",
                "condition_id": "c1",
                "yes_token_id": "yes",
                "no_token_id": "no",
                "start_ts": pd.Timestamp(target_end - timedelta(minutes=5)),
                "end_ts": pd.Timestamp(target_end),
            }
        ]
    ).to_parquet(contracts_dir / "part.parquet", index=False)


def pytest_approx(value: float, *, abs: float):
    import pytest

    return pytest.approx(value, abs=abs)


def pytest_approx_list(values: list[float]):
    import pytest

    return pytest.approx(values)