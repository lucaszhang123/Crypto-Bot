from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from scripts.run_backfill import binance_missing_start


def test_binance_missing_start_skips_when_existing_data_reaches_end() -> None:
    required_start = datetime(2026, 6, 10, 4, tzinfo=UTC)
    end = datetime(2026, 6, 15, tzinfo=UTC)
    existing_end = pd.Timestamp("2026-06-15T00:00:00Z")

    assert binance_missing_start(required_start, end, existing_end=existing_end, force=False) is None


def test_binance_missing_start_fetches_from_first_missing_second() -> None:
    required_start = datetime(2026, 6, 10, 4, tzinfo=UTC)
    end = datetime(2026, 6, 15, tzinfo=UTC)
    existing_end = pd.Timestamp("2026-06-12T03:59:59Z")

    assert binance_missing_start(required_start, end, existing_end=existing_end, force=False) == datetime(2026, 6, 12, 4, tzinfo=UTC)


def test_binance_missing_start_uses_required_start_when_empty_or_forced() -> None:
    required_start = datetime(2026, 6, 10, 4, tzinfo=UTC)
    end = datetime(2026, 6, 15, tzinfo=UTC)

    assert binance_missing_start(required_start, end, existing_end=None, force=False) == required_start
    assert binance_missing_start(required_start, end, existing_end=pd.Timestamp("2026-06-15T00:00:00Z"), force=True) == required_start
