from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Iterator


def parse_utc(value: str) -> datetime:
    if value == "latest":
        raise ValueError("latest must be resolved by the caller")
    if value.endswith("Z"):
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    else:
        parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include timezone: {value}")
    return parsed.astimezone(UTC).replace(microsecond=0)


def iso_z(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def compact_ts(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def unix_seconds(value: datetime) -> int:
    return int(value.astimezone(UTC).timestamp())


def floor_utc_hour(value: datetime) -> datetime:
    value = value.astimezone(UTC)
    return value.replace(minute=0, second=0, microsecond=0)


def iter_utc_hours(start: datetime, end: datetime) -> Iterator[datetime]:
    current = floor_utc_hour(start)
    stop = floor_utc_hour(end)
    while current < stop:
        yield current
        current += timedelta(hours=1)


def utc_slug_starts(start: datetime, end: datetime) -> Iterator[datetime]:
    current = start.astimezone(UTC).replace(second=0, microsecond=0)
    minute_remainder = current.minute % 5
    if minute_remainder:
        current += timedelta(minutes=5 - minute_remainder)
    while current < end:
        yield current
        current += timedelta(minutes=5)
