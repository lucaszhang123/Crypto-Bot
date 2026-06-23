from datetime import UTC, datetime, timedelta

from btc_odds_scout import (
    normalize_kalshi_market,
    normalize_polymarket_market,
)


NOW = datetime(2026, 6, 23, 16, 0, tzinfo=UTC)


def test_polymarket_up_down_prices_are_mapped_by_label():
    start = NOW
    slug = f"btc-updown-5m-{int(start.timestamp())}"
    event = {"slug": slug}
    market = {
        "slug": slug,
        "active": True,
        "closed": False,
        "conditionId": "0xabc",
        "question": "Bitcoin Up or Down",
        "outcomes": '["Down", "Up"]',
        "outcomePrices": '["0.41", "0.59"]',
    }

    row = normalize_polymarket_market(event, market, now=NOW)

    assert row is not None
    assert row["yes_price"] == 0.59
    assert row["no_price"] == 0.41
    assert row["interval_minutes"] == 5


def test_polymarket_non_btc_5m_is_ignored():
    row = normalize_polymarket_market(
        {"slug": "some-other-event"},
        {
            "slug": "some-other-event",
            "active": True,
            "closed": False,
            "outcomes": ["Up", "Down"],
            "outcomePrices": ["0.5", "0.5"],
        },
        now=NOW,
    )
    assert row is None


def test_kalshi_uses_successful_market_ask_fields():
    market = {
        "ticker": "KXBTC15M-26JUN231615",
        "event_ticker": "KXBTC15M-26JUN231615",
        "series_ticker": "KXBTC15M",
        "status": "open",
        "yes_ask_dollars": "0.57",
        "no_ask_dollars": "0.45",
        "close_time": (NOW + timedelta(minutes=15)).isoformat(),
        "floor_strike": 103500,
        "title": "Bitcoin price in 15 minutes",
    }

    row = normalize_kalshi_market(market, now=NOW)

    assert row is not None
    assert row["yes_price"] == 0.57
    assert row["no_price"] == 0.45
    assert row["target_price"] == 103500
    assert row["interval_minutes"] == 15


def test_kalshi_integer_cent_asks_are_normalized():
    market = {
        "ticker": "KXBTC15M-26JUN231615",
        "series_ticker": "KXBTC15M",
        "status": "open",
        "yes_ask": 57,
        "no_ask": 45,
        "close_time": (NOW + timedelta(minutes=15)).isoformat(),
    }

    row = normalize_kalshi_market(market, now=NOW)

    assert row is not None
    assert row["yes_price"] == 0.57
    assert row["no_price"] == 0.45
