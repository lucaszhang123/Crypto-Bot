from __future__ import annotations

from datetime import UTC, datetime

from scripts.pmxt_utils import pmxt_hour_url, source_hour_id


def test_pmxt_hour_url() -> None:
    hour = datetime(2026, 4, 13, 19, tzinfo=UTC)
    assert pmxt_hour_url(hour) == "https://r2v2.pmxt.dev/polymarket_orderbook_2026-04-13T19.parquet"


def test_source_hour_id() -> None:
    hour = datetime(2026, 4, 13, 19, tzinfo=UTC)
    assert source_hour_id(hour) == "2026-04-13T19"
