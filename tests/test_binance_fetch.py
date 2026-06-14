from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from scripts.fetch_binance_rest import binance_klines_params, merge_existing_partition, normalize_kline_rows


def test_binance_params_use_1s_and_limit_1000() -> None:
    params = binance_klines_params(
        "BTCUSDT",
        datetime(2026, 4, 13, 18, 55, tzinfo=UTC),
        datetime(2026, 4, 13, 19, 0, tzinfo=UTC),
    )
    assert params["interval"] == "1s"
    assert params["limit"] == 1000
    assert params["startTime"] == 1776106500000


def test_normalize_kline_rows() -> None:
    rows = [[1776106500000, "1", "2", "0.5", "1.5", "10", 1776106500999, "15", 3, "4", "6", "0"]]
    frame = normalize_kline_rows(rows, symbol="BTCUSDT")
    assert list(frame.columns)[0] == "timestamp"
    assert frame.iloc[0]["symbol"] == "BTCUSDT"
    assert frame.iloc[0]["close"] == 1.5
    assert frame.iloc[0]["source"] == "binance_rest_klines"


def test_merge_existing_partition_extends_partial_day() -> None:
    existing = pd.DataFrame(
        [{"timestamp": pd.Timestamp("2026-04-13T18:55:00Z"), "symbol": "BTCUSDT", "close": 1.0}]
    )
    incoming = pd.DataFrame(
        [
            {"timestamp": pd.Timestamp("2026-04-13T18:55:00Z"), "symbol": "BTCUSDT", "close": 1.1},
            {"timestamp": pd.Timestamp("2026-04-13T18:55:01Z"), "symbol": "BTCUSDT", "close": 1.2},
        ]
    )
    merged = merge_existing_partition(existing, incoming)
    assert len(merged) == 2
    assert merged.iloc[0]["close"] == 1.1
