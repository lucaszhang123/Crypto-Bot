from __future__ import annotations

from datetime import datetime


PMXT_R2_BASE = "https://r2v2.pmxt.dev"


def source_hour_id(hour: datetime) -> str:
    return hour.strftime("%Y-%m-%dT%H")


def pmxt_hour_filename(hour: datetime) -> str:
    return f"polymarket_orderbook_{source_hour_id(hour)}.parquet"


def pmxt_hour_url(hour: datetime) -> str:
    return f"{PMXT_R2_BASE}/{pmxt_hour_filename(hour)}"
