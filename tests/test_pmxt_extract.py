from __future__ import annotations

import pandas as pd

from scripts.extract_pmxt_history import _annotate_events, reconstruct_quotes_1s, split_trade_events


def test_split_trade_events_keeps_last_trade_price_only() -> None:
    frame = pd.DataFrame(
        [
            {"event_type": "price_change", "asset_id": "yes", "price": 0.5},
            {"event_type": "last_trade_price", "asset_id": "yes", "price": 0.55, "size": 10},
        ]
    )
    trades = split_trade_events(frame)
    assert len(trades) == 1
    assert trades.iloc[0]["price"] == 0.55


def test_reconstruct_quotes_requires_two_sided_quote() -> None:
    events = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-04-13T19:00:00Z"),
                "market_slug": "btc-updown-5m-1776106800",
                "condition_id": "0xabc",
                "asset_id": "yes",
                "outcome": "yes",
                "event_type": "price_change",
                "best_bid": 0.49,
                "best_ask": 0.51,
            },
            {
                "timestamp": pd.Timestamp("2026-04-13T19:00:00Z"),
                "market_slug": "btc-updown-5m-1776106800",
                "condition_id": "0xabc",
                "asset_id": "no",
                "outcome": "no",
                "event_type": "price_change",
                "best_bid": 0.48,
                "best_ask": None,
            },
        ]
    )
    quotes = reconstruct_quotes_1s(
        events,
        contract_start=pd.Timestamp("2026-04-13T19:00:00Z"),
        contract_end=pd.Timestamp("2026-04-13T19:00:02Z"),
        source_hour="2026-04-13T19",
    )
    assert len(quotes) == 2
    assert quotes.iloc[0]["yes_mid"] == 0.5
    assert pd.isna(quotes.iloc[0]["no_mid"])
    assert pd.isna(quotes.iloc[1]["no_mid"])


def test_annotate_events_preserves_columns_when_empty() -> None:
    contracts = pd.DataFrame(
        [
            {
                "condition_id": "0xabc",
                "yes_token_id": "yes",
                "no_token_id": "no",
                "market_slug": "btc-updown-5m-1776106800",
            }
        ]
    )
    annotated = _annotate_events(pd.DataFrame(), contracts)
    assert "condition_id" in annotated.columns
    assert "asset_id" in annotated.columns


def test_reconstruct_quotes_accepts_ms_precision_timestamps() -> None:
    events = pd.DataFrame(
        [
            {
                "timestamp": pd.Series(["2026-04-13T19:00:00Z"], dtype="datetime64[ms, UTC]")[0],
                "market_slug": "btc-updown-5m-1776106800",
                "condition_id": "0xabc",
                "asset_id": "yes",
                "outcome": "yes",
                "event_type": "price_change",
                "best_bid": 0.49,
                "best_ask": 0.51,
            }
        ]
    )
    quotes = reconstruct_quotes_1s(
        events,
        contract_start=pd.Timestamp("2026-04-13T19:00:00Z"),
        contract_end=pd.Timestamp("2026-04-13T19:00:01Z"),
        source_hour="2026-04-13T19",
    )
    assert quotes.iloc[0]["yes_mid"] == 0.5
