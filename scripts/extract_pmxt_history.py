#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as ds
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.http_utils import download_file_with_progress
from scripts.pmxt_utils import pmxt_hour_filename, pmxt_hour_url, source_hour_id
from scripts.storage import atomic_write_parquet, catalog_path, normalized_path, tmp_path
from scripts.time_utils import compact_ts, iter_utc_hours, parse_utc


PMXT_COLUMNS = [
    "timestamp_received",
    "timestamp",
    "market",
    "event_type",
    "asset_id",
    "bids",
    "asks",
    "price",
    "size",
    "side",
    "best_bid",
    "best_ask",
    "fee_rate_bps",
    "transaction_hash",
]


QUOTE_COLUMNS = [
    "timestamp",
    "market_slug",
    "condition_id",
    "yes_bid",
    "yes_ask",
    "yes_mid",
    "yes_spread",
    "yes_best_bid_size",
    "yes_best_ask_size",
    "yes_total_bid_depth",
    "yes_total_ask_depth",
    "no_bid",
    "no_ask",
    "no_mid",
    "no_spread",
    "no_best_bid_size",
    "no_best_ask_size",
    "no_total_bid_depth",
    "no_total_ask_depth",
    "last_trade_price",
    "last_trade_size",
    "last_trade_side",
    "reported_liquidity",
    "quote_event_count",
    "trade_event_count",
    "source_hour",
]


TRADE_COLUMNS = [
    "timestamp",
    "market_slug",
    "condition_id",
    "asset_id",
    "outcome",
    "price",
    "size",
    "side",
    "fee_rate_bps",
    "transaction_hash",
    "source_hour",
]


def _as_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _decode_market(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii")
    return str(value)


def _parse_book(value: Any) -> list[tuple[float, float]]:
    if not isinstance(value, str) or not value:
        return []
    try:
        levels = json.loads(value)
    except ValueError:
        return []
    parsed = []
    for level in levels:
        if isinstance(level, (list, tuple)) and len(level) >= 2:
            parsed.append((float(level[0]), float(level[1])))
    return parsed


def _book_depth(row: pd.Series, side: str) -> tuple[float | None, float | None]:
    levels = _parse_book(row.get(side))
    if not levels:
        return None, None
    total = sum(size for _price, size in levels)
    if side == "bids":
        best_size = max(levels, key=lambda item: item[0])[1]
    else:
        best_size = min(levels, key=lambda item: item[0])[1]
    return best_size, total


def _ns_utc(values: Any) -> pd.Series:
    return pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")


def split_trade_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty or "event_type" not in events.columns:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    trades = events[events["event_type"] == "last_trade_price"].copy()
    return trades.reset_index(drop=True)


def _merge_outcome_quotes(grid: pd.DataFrame, events: pd.DataFrame, outcome: str) -> pd.DataFrame:
    outcome_events = events[(events["outcome"] == outcome) & (events["event_type"] == "price_change")].copy()
    prefix = "yes" if outcome == "yes" else "no"
    if outcome_events.empty:
        for name in [f"{prefix}_bid", f"{prefix}_ask"]:
            grid[name] = pd.NA
        return grid
    outcome_events = outcome_events.sort_values("timestamp")
    outcome_events["timestamp"] = _ns_utc(outcome_events["timestamp"])
    grid["timestamp"] = _ns_utc(grid["timestamp"])
    outcome_events = outcome_events[["timestamp", "best_bid", "best_ask"]].rename(
        columns={"best_bid": f"{prefix}_bid", "best_ask": f"{prefix}_ask"}
    )
    return pd.merge_asof(grid.sort_values("timestamp"), outcome_events, on="timestamp", direction="backward")


def _merge_depth(grid: pd.DataFrame, events: pd.DataFrame, outcome: str) -> pd.DataFrame:
    book_events = events[(events["outcome"] == outcome) & (events["event_type"] == "book")].copy()
    prefix = "yes" if outcome == "yes" else "no"
    cols = [
        f"{prefix}_best_bid_size",
        f"{prefix}_best_ask_size",
        f"{prefix}_total_bid_depth",
        f"{prefix}_total_ask_depth",
    ]
    if book_events.empty:
        for col in cols:
            grid[col] = pd.NA
        return grid
    book_events["timestamp"] = _ns_utc(book_events["timestamp"])
    grid["timestamp"] = _ns_utc(grid["timestamp"])
    bid_values = book_events.apply(lambda row: _book_depth(row, "bids"), axis=1)
    ask_values = book_events.apply(lambda row: _book_depth(row, "asks"), axis=1)
    book_events[f"{prefix}_best_bid_size"] = [item[0] for item in bid_values]
    book_events[f"{prefix}_total_bid_depth"] = [item[1] for item in bid_values]
    book_events[f"{prefix}_best_ask_size"] = [item[0] for item in ask_values]
    book_events[f"{prefix}_total_ask_depth"] = [item[1] for item in ask_values]
    depth = book_events[["timestamp", *cols]].sort_values("timestamp")
    return pd.merge_asof(grid.sort_values("timestamp"), depth, on="timestamp", direction="backward")


def reconstruct_quotes_1s(
    events: pd.DataFrame,
    *,
    contract_start: pd.Timestamp,
    contract_end: pd.Timestamp,
    source_hour: str,
) -> pd.DataFrame:
    grid = pd.DataFrame({"timestamp": pd.date_range(contract_start, contract_end - pd.Timedelta(seconds=1), freq="1s", tz="UTC")})
    grid["timestamp"] = _ns_utc(grid["timestamp"])
    if events.empty:
        for col in QUOTE_COLUMNS:
            if col not in grid.columns:
                grid[col] = pd.NA
        grid["source_hour"] = source_hour
        return grid[QUOTE_COLUMNS]

    events = events.copy()
    events["timestamp"] = _ns_utc(events["timestamp"])
    first = events.iloc[0]
    grid["market_slug"] = first.get("market_slug")
    grid["condition_id"] = first.get("condition_id")

    grid = _merge_outcome_quotes(grid, events, "yes")
    grid = _merge_outcome_quotes(grid, events, "no")
    grid = _merge_depth(grid, events, "yes")
    grid = _merge_depth(grid, events, "no")
    for prefix in ["yes", "no"]:
        grid[f"{prefix}_bid"] = pd.to_numeric(grid[f"{prefix}_bid"], errors="coerce")
        grid[f"{prefix}_ask"] = pd.to_numeric(grid[f"{prefix}_ask"], errors="coerce")
        grid[f"{prefix}_mid"] = (grid[f"{prefix}_bid"] + grid[f"{prefix}_ask"]) / 2
        grid.loc[grid[f"{prefix}_bid"].isna() | grid[f"{prefix}_ask"].isna(), f"{prefix}_mid"] = pd.NA
        grid[f"{prefix}_spread"] = grid[f"{prefix}_ask"] - grid[f"{prefix}_bid"]

    counts = events.copy()
    counts["second"] = counts["timestamp"].dt.floor("s")
    quote_counts = counts[counts["event_type"].isin(["price_change", "book"])].groupby("second").size()
    trade_counts = counts[counts["event_type"] == "last_trade_price"].groupby("second").size()
    grid["quote_event_count"] = grid["timestamp"].map(quote_counts).fillna(0).astype("int64")
    grid["trade_event_count"] = grid["timestamp"].map(trade_counts).fillna(0).astype("int64")

    trades = counts[counts["event_type"] == "last_trade_price"].sort_values("timestamp")
    if trades.empty:
        grid["last_trade_price"] = pd.NA
        grid["last_trade_size"] = pd.NA
        grid["last_trade_side"] = pd.NA
    else:
        trades["timestamp"] = _ns_utc(trades["timestamp"])
        grid["timestamp"] = _ns_utc(grid["timestamp"])
        latest_trade = trades[["timestamp", "price", "size", "side"]].rename(
            columns={"price": "last_trade_price", "size": "last_trade_size", "side": "last_trade_side"}
        )
        grid = pd.merge_asof(grid.sort_values("timestamp"), latest_trade, on="timestamp", direction="backward")

    grid["reported_liquidity"] = pd.NA
    grid["source_hour"] = source_hour
    for col in QUOTE_COLUMNS:
        if col not in grid.columns:
            grid[col] = pd.NA
    return grid[QUOTE_COLUMNS]


def load_contracts() -> pd.DataFrame:
    files = sorted((normalized_path() / "contracts_5m_btc").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No contracts found under data/normalized/contracts_5m_btc")
    frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    frame = frame.drop_duplicates("condition_id", keep="last")
    frame["start_ts"] = pd.to_datetime(frame["start_ts"], utc=True)
    frame["end_ts"] = pd.to_datetime(frame["end_ts"], utc=True)
    return frame


def _active_contracts(contracts: pd.DataFrame, hour: datetime) -> pd.DataFrame:
    start = pd.Timestamp(hour)
    end = start + pd.Timedelta(hours=1)
    return contracts[(contracts["start_ts"] < end) & (contracts["end_ts"] > start)].copy()


def _read_filtered_pmxt(path: Path, contracts: pd.DataFrame) -> pd.DataFrame:
    condition_ids = contracts["condition_id"].astype(str).tolist()
    token_ids = pd.concat([contracts["yes_token_id"].astype(str), contracts["no_token_id"].astype(str)]).tolist()
    dataset = ds.dataset(path, format="parquet")
    market_values: list[Any] = condition_ids
    schema = dataset.schema
    if str(schema.field("market").type).startswith("fixed_size_binary"):
        market_values = [item.encode("ascii") for item in condition_ids]
    filt = ds.field("market").isin(market_values) & ds.field("asset_id").isin(token_ids)
    table = dataset.to_table(columns=[col for col in PMXT_COLUMNS if col in schema.names], filter=filt)
    frame = table.to_pandas()
    if frame.empty:
        return frame
    frame["condition_id"] = frame["market"].map(_decode_market)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def _annotate_events(events: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(
            columns=[
                *PMXT_COLUMNS,
                "condition_id",
                "market_slug",
                "outcome",
            ]
        )
    id_rows = []
    for row in contracts.to_dict("records"):
        id_rows.append({"condition_id": row["condition_id"], "asset_id": str(row["yes_token_id"]), "market_slug": row["market_slug"], "outcome": "yes"})
        id_rows.append({"condition_id": row["condition_id"], "asset_id": str(row["no_token_id"]), "market_slug": row["market_slug"], "outcome": "no"})
    mapping = pd.DataFrame(id_rows)
    events["asset_id"] = events["asset_id"].astype(str)
    return events.merge(mapping, on=["condition_id", "asset_id"], how="inner")


def _trade_output(events: pd.DataFrame, source_hour: str) -> pd.DataFrame:
    trades = split_trade_events(events)
    if trades.empty:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    trades["source_hour"] = source_hour
    for col in TRADE_COLUMNS:
        if col not in trades.columns:
            trades[col] = pd.NA
    return trades[TRADE_COLUMNS]


def _write_manifest(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    path = catalog_path() / "pmxt_source_manifest" / "manifest.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        frame = pd.concat([old, frame], ignore_index=True)
        frame = frame.drop_duplicates("source_hour", keep="last")
    atomic_write_parquet(path, frame)


def process_hour(hour: datetime, contracts: pd.DataFrame, temp_dir: Path, *, force_hour: bool) -> dict[str, Any]:
    source_hour = source_hour_id(hour)
    url = pmxt_hour_url(hour)
    started = datetime.now(UTC)
    manifest_path = catalog_path() / "pmxt_source_manifest" / "manifest.parquet"
    if manifest_path.exists() and not force_hour:
        manifest = pd.read_parquet(manifest_path)
        if source_hour in set(manifest.loc[manifest["status"] == "success", "source_hour"]):
            return {
                "source_hour": source_hour,
                "url": url,
                "status": "skipped_completed",
                "bytes_downloaded": 0,
                "contracts_in_hour": 0,
                "events_read": 0,
                "events_kept": 0,
                "quotes_written": 0,
                "trades_written": 0,
                "missing_seconds": 0,
                "started_at": started.isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "elapsed_seconds": 0,
                "retry_count": 0,
                "temp_path_deleted": True,
                "error": "",
            }

    active = _active_contracts(contracts, hour)
    temp_file = temp_dir / pmxt_hour_filename(hour)
    status = "success"
    error = ""
    bytes_downloaded = 0
    retry_count = 0
    events_read = 0
    events_kept = 0
    quotes_written = 0
    trades_written = 0
    missing_seconds = 0
    temp_deleted = False
    try:
        if active.empty:
            status = "success"
            return {
                "source_hour": source_hour,
                "url": url,
                "status": status,
                "bytes_downloaded": 0,
                "contracts_in_hour": 0,
                "events_read": 0,
                "events_kept": 0,
                "quotes_written": 0,
                "trades_written": 0,
                "missing_seconds": 0,
                "started_at": started.isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "elapsed_seconds": 0,
                "retry_count": 0,
                "temp_path_deleted": True,
                "error": "",
            }
        session = requests.Session()
        result = download_file_with_progress(session, url, temp_file, label=f"PMXT {source_hour}")
        bytes_downloaded = result["bytes_downloaded"]
        retry_count = result["retry_count"]
        if result["status"] != "success":
            status = result["status"]
            error = result["error"]
        else:
            raw_events = _read_filtered_pmxt(temp_file, active)
            events_read = len(raw_events)
            events = _annotate_events(raw_events, active)
            events_kept = len(events)
            trade_frame = _trade_output(events, source_hour)
            quote_frames = []
            for contract in active.to_dict("records"):
                contract_events = events[events["condition_id"] == contract["condition_id"]].copy()
                if contract_events.empty:
                    blank = pd.DataFrame(
                        {
                            "timestamp": pd.date_range(contract["start_ts"], contract["end_ts"] - pd.Timedelta(seconds=1), freq="1s", tz="UTC")
                        }
                    )
                    blank["market_slug"] = contract["market_slug"]
                    blank["condition_id"] = contract["condition_id"]
                    for col in QUOTE_COLUMNS:
                        if col not in blank.columns:
                            blank[col] = pd.NA
                    blank["source_hour"] = source_hour
                    quote_frames.append(blank[QUOTE_COLUMNS])
                else:
                    quote_frames.append(
                        reconstruct_quotes_1s(
                            contract_events,
                            contract_start=contract["start_ts"],
                            contract_end=contract["end_ts"],
                            source_hour=source_hour,
                        )
                    )
            quote_frame = pd.concat(quote_frames, ignore_index=True) if quote_frames else pd.DataFrame(columns=QUOTE_COLUMNS)
            missing_seconds = int(quote_frame["yes_mid"].isna().sum() + quote_frame["no_mid"].isna().sum()) if not quote_frame.empty else 0
            quotes_path = normalized_path() / "contract_quotes_1s" / f"source_hour={source_hour}" / "part.parquet"
            trades_path = normalized_path() / "contract_trades" / f"source_hour={source_hour}" / "part.parquet"
            atomic_write_parquet(quotes_path, quote_frame)
            atomic_write_parquet(trades_path, trade_frame)
            quotes_written = len(quote_frame)
            trades_written = len(trade_frame)
    except Exception as exc:
        status = "extract_failed"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if temp_file.exists():
            temp_file.unlink()
        temp_deleted = not temp_file.exists()

    finished = datetime.now(UTC)
    return {
        "source_hour": source_hour,
        "url": url,
        "status": status,
        "bytes_downloaded": bytes_downloaded,
        "contracts_in_hour": len(active),
        "events_read": events_read,
        "events_kept": events_kept,
        "quotes_written": quotes_written,
        "trades_written": trades_written,
        "missing_seconds": missing_seconds,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": round((finished - started).total_seconds(), 3),
        "retry_count": retry_count,
        "temp_path_deleted": temp_deleted,
        "error": error,
    }


def extract_range(start: datetime, end: datetime, *, workers: int, temp_dir: Path, force_hour: bool) -> list[dict[str, Any]]:
    if workers != 1:
        print("[warn] --workers is accepted, but this implementation processes sequentially until one-day validation passes")
    contracts = load_contracts()
    hours = list(iter_utc_hours(start, end))
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, hour in enumerate(hours, start=1):
        row = process_hour(hour, contracts, temp_dir, force_hour=force_hour)
        rows.append(row)
        if row["status"] != "skipped_completed":
            _write_manifest([row])
        elapsed = max(time.monotonic() - started, 0.001)
        eta = (len(hours) - index) / (index / elapsed)
        successes = sum(item["status"] == "success" for item in rows)
        failures = sum(item["status"].endswith("failed") for item in rows)
        print(
            f"[pmxt] {row['source_hour']} status={row['status']} "
            f"{index}/{len(hours)} success={successes} failures={failures} elapsed={elapsed:.0f}s ETA={eta:.0f}s"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract PMXT v2 history for discovered 5-minute BTC contracts.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--temp-dir", default=str(tmp_path() / "pmxt"))
    parser.add_argument("--force-hour", action="store_true")
    args = parser.parse_args()

    start = parse_utc(args.start)
    end = parse_utc(args.end)
    rows = extract_range(start, end, workers=args.workers, temp_dir=Path(args.temp_dir), force_hour=args.force_hour)
    return 1 if any(row["status"].endswith("failed") for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
