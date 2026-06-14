#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.http_utils import request_json_with_retries
from scripts.storage import atomic_write_json, atomic_write_parquet, normalized_path, raw_path
from scripts.time_utils import compact_ts, iso_z, parse_utc


BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"


def _ms(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def binance_klines_params(symbol: str, start: datetime, end: datetime) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "interval": "1s",
        "startTime": _ms(start),
        "endTime": _ms(end),
        "limit": 1000,
    }


def normalize_kline_rows(rows: list[list[Any]], symbol: str) -> pd.DataFrame:
    columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
        "ignore",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "symbol",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_asset_volume",
                "number_of_trades",
                "taker_buy_base_asset_volume",
                "taker_buy_quote_asset_volume",
                "source",
            ]
        )
    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
    ]
    for col in numeric_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["number_of_trades"] = pd.to_numeric(frame["number_of_trades"], errors="coerce").astype("Int64")
    frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
    frame["symbol"] = symbol
    frame["source"] = "binance_rest_klines"
    return frame[
        [
            "timestamp",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
            "source",
        ]
    ]


def merge_existing_partition(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    merged = pd.concat([existing, incoming], ignore_index=True)
    return merged.sort_values("timestamp").drop_duplicates(["symbol", "timestamp"], keep="last").reset_index(drop=True)


def _partition_and_write(frame: pd.DataFrame, *, force: bool) -> int:
    written = 0
    if frame.empty:
        return 0
    frame = frame.sort_values("timestamp").drop_duplicates(["symbol", "timestamp"], keep="last")
    for date, part in frame.groupby(frame["timestamp"].dt.strftime("%Y-%m-%d")):
        path = normalized_path() / "btc_bars_1s" / f"date={date}" / "part.parquet"
        output = part.reset_index(drop=True)
        old_count = 0
        if path.exists() and not force:
            existing = pd.read_parquet(path)
            old_count = len(existing)
            output = merge_existing_partition(existing, output)
        atomic_write_parquet(path, output)
        written += max(len(output) - old_count, 0)
        print(f"[write] Binance {date}: {len(output)} rows ({max(len(output) - old_count, 0)} new) -> {path}")
    return written


def fetch_binance(start: datetime, end: datetime, *, symbol: str, force: bool, keep_raw: bool) -> pd.DataFrame:
    session = requests.Session()
    current = start
    frames: list[pd.DataFrame] = []
    chunk_index = 0
    total_seconds = max(int((end - start).total_seconds()), 1)
    started = time.monotonic()
    while current < end:
        chunk_end = min(current + timedelta(seconds=999), end)
        params = binance_klines_params(symbol, current, chunk_end)
        chunk_index += 1
        response = request_json_with_retries(session, "GET", BINANCE_KLINES_URL, params=params)
        rows = response["json"] if isinstance(response["json"], list) else []
        if keep_raw:
            raw_file = raw_path() / "binance" / "klines" / f"{symbol.lower()}_{compact_ts(current)}_{compact_ts(chunk_end)}.json"
            atomic_write_json(raw_file, {"request": {"url": BINANCE_KLINES_URL, "params": params}, "response": response})
        frame = normalize_kline_rows(rows, symbol=symbol)
        frames.append(frame)
        if frame.empty:
            break
        last_ts = frame["timestamp"].max().to_pydatetime()
        current = last_ts + timedelta(seconds=1)
        elapsed = max(time.monotonic() - started, 0.001)
        done_seconds = max(int((current - start).total_seconds()), 1)
        eta = max(total_seconds - done_seconds, 0) / (done_seconds / elapsed)
        print(f"[binance] chunk {chunk_index} rows={len(frame)} elapsed={elapsed:.0f}s ETA={eta:.0f}s next={iso_z(current)}")
    combined = pd.concat(frames, ignore_index=True) if frames else normalize_kline_rows([], symbol=symbol)
    if not combined.empty:
        combined = combined.sort_values("timestamp").drop_duplicates(["symbol", "timestamp"], keep="last")
        if not combined["timestamp"].is_monotonic_increasing:
            raise ValueError("Binance timestamps are not monotonic after sorting")
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Binance BTCUSDT 1-second klines.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-raw-binance", action="store_true")
    args = parser.parse_args()

    start = parse_utc(args.start)
    end = parse_utc(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start")
    frame = fetch_binance(start, end, symbol=args.symbol, force=args.force, keep_raw=args.keep_raw_binance)
    written = _partition_and_write(frame, force=args.force)
    print(f"[done] Binance rows={len(frame)} written={written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
