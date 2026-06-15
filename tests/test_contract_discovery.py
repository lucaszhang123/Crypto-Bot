from __future__ import annotations

from datetime import UTC, datetime

from scripts.discover_contracts import generate_slugs, normalize_contract


def test_generate_slugs() -> None:
    rows = list(
        generate_slugs(
            datetime(2026, 4, 13, 19, 0, tzinfo=UTC),
            datetime(2026, 4, 13, 19, 10, tzinfo=UTC),
        )
    )
    assert rows == [
        ("btc-updown-5m-1776106800", datetime(2026, 4, 13, 19, 0, tzinfo=UTC)),
        ("btc-updown-5m-1776107100", datetime(2026, 4, 13, 19, 5, tzinfo=UTC)),
    ]


def test_normalize_contract_maps_up_down_tokens() -> None:
    market = {
        "slug": "btc-updown-5m-1776106800",
        "conditionId": "0xabc",
        "question": "Bitcoin Up or Down - April 13, 7:00PM UTC",
        "outcomes": '["Up","Down"]',
        "clobTokenIds": '["111","222"]',
        "outcomePrices": '["1","0"]',
        "startDate": "2026-04-13T19:00:00Z",
        "endDate": "2026-04-13T19:05:00Z",
    }
    row = normalize_contract(market, raw_gamma_path="data/raw/gamma/x.json")
    assert row["yes_token_id"] == "111"
    assert row["no_token_id"] == "222"
    assert row["polymarket_realized_up"] is True
    assert row["condition_id"] == "0xabc"
    assert row["market_slug"] == "btc-updown-5m-1776106800"
    assert row["start_ts"] == "2026-04-13T19:00:00Z"
    assert row["end_ts"] == "2026-04-13T19:05:00Z"


def test_normalize_contract_uses_slug_window_over_gamma_end_date() -> None:
    market = {
        "slug": "btc-updown-5m-1776106800",
        "conditionId": "0xabc",
        "question": "Bitcoin Up or Down",
        "outcomes": ["Up", "Down"],
        "clobTokenIds": ["111", "222"],
        "startDate": "2026-04-13T19:00:00Z",
        "endDate": "2026-04-15T00:00:00Z",
    }
    row = normalize_contract(market, raw_gamma_path="data/raw/gamma/x.json")
    assert row["end_ts"] == "2026-04-13T19:05:00Z"
