from __future__ import annotations

from datetime import UTC, datetime

import pytest

from scripts.time_utils import iter_utc_hours, parse_utc, utc_slug_starts


def test_parse_utc_accepts_z_suffix() -> None:
    assert parse_utc("2026-04-13T19:00:00Z") == datetime(2026, 4, 13, 19, tzinfo=UTC)


def test_iter_utc_hours_is_start_inclusive_end_exclusive() -> None:
    assert list(
        iter_utc_hours(
            datetime(2026, 4, 13, 19, tzinfo=UTC),
            datetime(2026, 4, 13, 21, tzinfo=UTC),
        )
    ) == [
        datetime(2026, 4, 13, 19, tzinfo=UTC),
        datetime(2026, 4, 13, 20, tzinfo=UTC),
    ]


def test_utc_slug_starts_yields_5m_boundaries() -> None:
    starts = list(
        utc_slug_starts(
            datetime(2026, 4, 13, 19, tzinfo=UTC),
            datetime(2026, 4, 13, 19, 15, tzinfo=UTC),
        )
    )
    assert starts == [
        datetime(2026, 4, 13, 19, 0, tzinfo=UTC),
        datetime(2026, 4, 13, 19, 5, tzinfo=UTC),
        datetime(2026, 4, 13, 19, 10, tzinfo=UTC),
    ]


def test_parse_utc_rejects_naive_timestamp() -> None:
    with pytest.raises(ValueError):
        parse_utc("2026-04-13T19:00:00")
