#!/usr/bin/env python3
"""Fetch Kalshi BTC 5-minute binary contract metadata, orderbook snapshots, and
resolution outcomes.

Mirrors the conventions of discover_contracts.py / extract_pmxt_history.py so
that the outputs slot directly into the existing GBM research pipeline.

Output layout
─────────────
data/normalized/kalshi_contracts_5m_btc/
    contracts_<start>_<end>.parquet        ← one file per CLI invocation

data/normalized/kalshi_quotes_1s/
    source_hour=<YYYY-MM-DDTHH>/
        part.parquet                       ← 1-second bid/ask/mid per contract

data/catalog/kalshi_manifest/
    manifest.parquet                       ← one row per processed hour

Storage format mirrors contract_quotes_1s so load_quotes() in gbm_research.py
can read either dataset with a path= override.

Column mapping vs Polymarket
────────────────────────────
Polymarket         Kalshi
─────────────────  ─────────────────────────────
condition_id       kalshi_market_id (ticker)
market_slug        kalshi_event_ticker + "_" + market_ticker
yes_token_id       (not applicable — kept as empty string)
no_token_id        (not applicable — kept as empty string)
yes_bid / yes_ask  yes_bid / yes_ask (in cents ÷ 100 → [0, 1])
no_bid  / no_ask   no_bid  / no_ask
yes_mid / no_mid   computed from bid+ask

Authentication
──────────────
Set the environment variable KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH
(path to the RSA private key .pem file) before running.  Alternatively pass
--api-key-id and --private-key-path on the CLI.

Kalshi uses RSA-PS256 request signing; see _sign_request() below.

Usage
─────
    # Discover contracts for a date range
    python scripts/fetch_kalshi.py discover --start 2026-06-01T00:00:00Z --end 2026-06-08T00:00:00Z

    # Fetch 1-second quotes for those contracts (hour by hour)
    python scripts/fetch_kalshi.py quotes --start 2026-06-01T00:00:00Z --end 2026-06-08T00:00:00Z

    # Both steps in sequence
    python scripts/fetch_kalshi.py backfill --start 2026-06-01T00:00:00Z --end 2026-06-08T00:00:00Z
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.http_utils import request_json_with_retries
from scripts.storage import (
    atomic_write_json,
    atomic_write_parquet,
    catalog_path,
    normalized_path,
    raw_path,
)
from scripts.time_utils import compact_ts, iso_z, iter_utc_hours, parse_utc


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

KALSHI_API_BASE = "https://api.elections.kalshi.com/trade-api/v2"

# Kalshi BTC 5-minute series ticker prefix.  Adjust if the series changes.
# As of mid-2026 the intraday BTC series is KXBTC with sub-tickers per window.
KALSHI_BTC_SERIES = "KXBTC"

# Fee per contract in dollars (flat taker fee; not price-dependent).
KALSHI_FEE_PER_CONTRACT = 0.07

# Canonical column sets -  mirrors extract_pmxt_history.py QUOTE_COLUMNS
KALSHI_CONTRACT_COLUMNS = [
    "market_slug",
    "condition_id",        # ← kalshi ticker used as condition_id throughout
    "yes_token_id",        # ← empty string (not applicable)
    "no_token_id",         # ← empty string (not applicable)
    "start_ts",
    "end_ts",
    "question",
    "reference_price",
    "resolution_source",
    "kalshi_realized_up",
    "raw_kalshi_path",
]

KALSHI_QUOTE_COLUMNS = [
    "timestamp",
    "market_slug",
    "condition_id",
    "yes_bid",
    "yes_ask",
    "yes_mid",
    "yes_spread",
    "yes_best_bid_size",
    "yes_best_ask_size",
    "no_bid",
    "no_ask",
    "no_mid",
    "no_spread",
    "no_best_bid_size",
    "no_best_ask_size",
    "last_trade_price",
    "last_trade_size",
    "last_trade_side",
    "source_hour",
]


# ──────────────────────────────────────────────────────────────────────────────
# Authentication helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_private_key(path: str) -> Any:
    """Load an RSA private key from a PEM file."""
    try:
        from cryptography.hazmat.primitives.serialization import load_pem_private_key
    except ImportError as exc:
        raise RuntimeError(
            "cryptography package is required for Kalshi auth: pip install cryptography"
        ) from exc
    pem_bytes = Path(path).read_bytes()
    return load_pem_private_key(pem_bytes, password=None)


def _sign_request(
    method: str,
    path: str,
    *,
    timestamp_ms: int,
    api_key_id: str,
    private_key: Any,
) -> str:
    """Return a base64-encoded PS256 signature for a Kalshi API request."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    message = f"{timestamp_ms}{method}{path}".encode()
    signature = private_key.sign(message, padding.PKCS1v15(), hashes.SHA256())
    return base64.b64encode(signature).decode()


def _auth_headers(
    method: str,
    path: str,
    *,
    api_key_id: str,
    private_key: Any,
) -> dict[str, str]:
    ts = int(time.time() * 1000)
    sig = _sign_request(method, path, timestamp_ms=ts, api_key_id=api_key_id, private_key=private_key)
    return {
        "KALSHI-ACCESS-KEY": api_key_id,
        "KALSHI-ACCESS-TIMESTAMP": str(ts),
        "KALSHI-ACCESS-SIGNATURE": sig,
        "Content-Type": "application/json",
    }


class KalshiSession:
    """Thin wrapper around requests.Session that injects Kalshi auth headers."""

    def __init__(self, api_key_id: str, private_key_path: str) -> None:
        self.api_key_id = api_key_id
        self._private_key = _load_private_key(private_key_path)
        self._session = requests.Session()

    def get(self, path: str, **kwargs: Any) -> dict[str, Any]:
        """GET {KALSHI_API_BASE}{path} and return the parsed JSON envelope."""
        url = f"{KALSHI_API_BASE}{path}"
        headers = _auth_headers("GET", path, api_key_id=self.api_key_id, private_key=self._private_key)
        return request_json_with_retries(self._session, "GET", url, headers=headers, **kwargs)


# ──────────────────────────────────────────────────────────────────────────────
# Contract discovery
# ──────────────────────────────────────────────────────────────────────────────

def _parse_kalshi_ts(value: str | None) -> str | None:
    """Normalise a Kalshi timestamp to ISO-Z format (or None)."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
        return iso_z(dt)
    except ValueError:
        return None


def _resolved_up_from_kalshi_market(market: dict[str, Any]) -> bool | None:
    """
    Infer resolution from Kalshi market fields.

    Kalshi sets `result` to "yes" or "no" and `status` to "finalized" when
    a market has settled.  A "yes" result means the BTC price ended UP.
    """
    status = (market.get("status") or "").lower()
    result = (market.get("result") or "").lower()
    if status != "finalized" or result not in ("yes", "no"):
        return None
    return result == "yes"


def normalize_kalshi_contract(market: dict[str, Any], raw_path_rel: str) -> dict[str, Any]:
    """Convert a raw Kalshi market dict to the canonical contract schema."""
    ticker = market.get("ticker") or ""
    event_ticker = market.get("event_ticker") or ""
    if not ticker:
        raise ValueError("Kalshi market missing ticker")

    # Use the ticker as condition_id so the rest of the pipeline is unaffected.
    condition_id = ticker
    market_slug = f"{event_ticker}_{ticker}" if event_ticker else ticker

    start_ts = _parse_kalshi_ts(market.get("open_time") or market.get("start_date"))
    end_ts = _parse_kalshi_ts(market.get("close_time") or market.get("expiration_time"))

    # Strike / floor price for the contract (the reference BTC price).
    floor_price = market.get("floor_strike") or market.get("cap_strike") or market.get("strike_type")

    return {
        "market_slug": market_slug,
        "condition_id": condition_id,
        "yes_token_id": "",   # not applicable for Kalshi
        "no_token_id": "",
        "start_ts": start_ts,
        "end_ts": end_ts,
        "question": market.get("title") or market.get("subtitle") or "",
        "reference_price": floor_price,
        "resolution_source": "Kalshi/CME",
        "kalshi_realized_up": _resolved_up_from_kalshi_market(market),
        "raw_kalshi_path": raw_path_rel,
    }


def _fetch_kalshi_markets_for_event(
    session: KalshiSession,
    event_ticker: str,
    *,
    raw_dir: Path,
    force: bool,
) -> list[dict[str, Any]]:
    """Return all markets under a Kalshi event ticker, writing raw JSON."""
    raw_file = raw_dir / f"{event_ticker}.json"
    if raw_file.exists() and not force:
        import json
        payload = json.loads(raw_file.read_text(encoding="utf-8"))
        return payload.get("markets", [])

    path = f"/events/{event_ticker}/markets"
    response = session.get(path)
    payload: dict[str, Any] = {
        "request": {"path": path},
        "response": response,
        "fetched_at": iso_z(datetime.now(UTC)),
    }
    atomic_write_json(raw_file, payload)
    return (response.get("json") or {}).get("markets") or []


def _kalshi_event_tickers_for_range(start: datetime, end: datetime) -> list[str]:
    """
    Generate Kalshi event tickers for 5-minute BTC windows in [start, end).

    Kalshi's BTC 5-minute event tickers follow the pattern:
        KXBTC-YYMMDDTHHMMSS
    where the timestamp is the UTC contract expiry in compact ISO format.
    """
    tickers: list[str] = []
    current = start.astimezone(UTC)
    # Round up to the next 5-minute boundary.
    remainder = current.minute % 5
    if remainder or current.second or current.microsecond:
        current += timedelta(minutes=(5 - remainder) if remainder else 0)
        current = current.replace(second=0, microsecond=0)
    while current <= end:
        slug = current.strftime("%y%m%dT%H%M%S")
        tickers.append(f"{KALSHI_BTC_SERIES}-{slug}")
        current += timedelta(minutes=5)
    return tickers


def discover_kalshi_contracts(
    start: datetime,
    end: datetime,
    session: KalshiSession,
    *,
    force: bool,
) -> pd.DataFrame:
    """
    Discover Kalshi BTC 5-minute contracts covering [start, end).

    Queries the Kalshi /events/{ticker}/markets endpoint for each expected
    event ticker and normalises the results into the canonical schema.
    """
    raw_dir = raw_path() / "kalshi" / "events"
    raw_dir.mkdir(parents=True, exist_ok=True)

    event_tickers = _kalshi_event_tickers_for_range(start, end)
    rows: list[dict[str, Any]] = []

    for event_ticker in event_tickers:
        print(f"[kalshi] {event_ticker}")
        try:
            markets = _fetch_kalshi_markets_for_event(session, event_ticker, raw_dir=raw_dir, force=force)
        except RuntimeError as exc:
            print(f"[kalshi] {event_ticker} failed: {exc}")
            continue

        if not markets:
            print(f"[kalshi] {event_ticker} not found or empty")
            continue

        for market in markets:
            ticker = market.get("ticker") or ""
            # Only keep binary UP/DOWN markets.
            if not _is_btc_updown_market(market):
                print(f"[kalshi] {ticker} skipped (not UP/DOWN binary)")
                continue
            raw_rel = str((raw_dir / f"{event_ticker}.json").relative_to(
                Path(__file__).resolve().parents[1]
            ))
            try:
                rows.append(normalize_kalshi_contract(market, raw_rel))
                print(f"[kalshi] {ticker} normalised")
            except ValueError as exc:
                print(f"[kalshi] {ticker} skipped: {exc}")

    return pd.DataFrame(rows, columns=KALSHI_CONTRACT_COLUMNS) if rows else pd.DataFrame(columns=KALSHI_CONTRACT_COLUMNS)


def _is_btc_updown_market(market: dict[str, Any]) -> bool:
    """
    Return True if the market is a binary UP/DOWN contract on BTC price.

    Kalshi BTC 5-minute markets have `market_type` == "binary" and their
    titles contain directional language ("above", "higher", etc.) or the
    series ticker matches the BTC series.
    """
    series = (market.get("event_ticker") or "").upper()
    mtype = (market.get("market_type") or "").lower()
    return KALSHI_BTC_SERIES in series and mtype == "binary"


# ──────────────────────────────────────────────────────────────────────────────
# Orderbook / quote fetching
# ──────────────────────────────────────────────────────────────────────────────

def _fetch_orderbook_snapshot(
    session: KalshiSession,
    ticker: str,
    *,
    depth: int = 10,
) -> dict[str, Any]:
    """Return the current orderbook for a Kalshi market ticker."""
    path = f"/markets/{ticker}/orderbook"
    response = session.get(path, params={"depth": depth})
    return (response.get("json") or {}).get("orderbook") or {}


def _best_bid_ask(levels: list[list[Any]], *, side: str) -> tuple[float | None, float | None]:
    """
    Extract (best_price, best_size) from a list of [price_cents, size] levels.

    Kalshi prices are in cents (1–99); we convert to [0, 1] probability space.
    """
    if not levels:
        return None, None
    # bids: highest price first; asks: lowest price first
    if side == "bid":
        best = max(levels, key=lambda lvl: lvl[0])
    else:
        best = min(levels, key=lambda lvl: lvl[0])
    price_cents, size = best[0], best[1]
    return price_cents / 100.0, float(size)


def _reconstruct_quotes_from_snapshots(
    snapshots: list[tuple[datetime, dict[str, Any]]],
    *,
    contract_start: pd.Timestamp,
    contract_end: pd.Timestamp,
    condition_id: str,
    market_slug: str,
    source_hour: str,
) -> pd.DataFrame:
    """
    Forward-fill orderbook snapshots onto a 1-second grid, matching the
    structure produced by reconstruct_quotes_1s() in extract_pmxt_history.py.
    """
    grid = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                contract_start,
                contract_end - pd.Timedelta(seconds=1),
                freq="1s",
                tz="UTC",
            )
        }
    )
    grid["condition_id"] = condition_id
    grid["market_slug"] = market_slug
    grid["source_hour"] = source_hour

    # Initialise all quote columns to NA.
    for col in KALSHI_QUOTE_COLUMNS:
        if col not in grid.columns:
            grid[col] = pd.NA

    if not snapshots:
        return grid[KALSHI_QUOTE_COLUMNS]

    # Build a snapshot frame and merge_asof onto the 1-second grid.
    snap_rows = []
    for ts, book in snapshots:
        yes_bid, yes_bid_sz = _best_bid_ask(book.get("yes", []), side="bid")
        yes_ask, yes_ask_sz = _best_bid_ask(book.get("no", []), side="ask")  # no-ask = yes-ask complement
        no_bid, no_bid_sz = _best_bid_ask(book.get("no", []), side="bid")
        no_ask, no_ask_sz = _best_bid_ask(book.get("yes", []), side="ask")
        snap_rows.append(
            {
                "timestamp": pd.Timestamp(ts, tz="UTC"),
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "yes_best_bid_size": yes_bid_sz,
                "yes_best_ask_size": yes_ask_sz,
                "no_bid": no_bid,
                "no_ask": no_ask,
                "no_best_bid_size": no_bid_sz,
                "no_best_ask_size": no_ask_sz,
            }
        )
    snap_frame = pd.DataFrame(snap_rows).sort_values("timestamp")

    grid["timestamp"] = pd.to_datetime(grid["timestamp"], utc=True)
    snap_frame["timestamp"] = pd.to_datetime(snap_frame["timestamp"], utc=True)

    quote_cols = ["timestamp", "yes_bid", "yes_ask", "yes_best_bid_size", "yes_best_ask_size",
                  "no_bid", "no_ask", "no_best_bid_size", "no_best_ask_size"]
    merged = pd.merge_asof(
        grid[["timestamp", "condition_id", "market_slug", "source_hour"]].sort_values("timestamp"),
        snap_frame[quote_cols],
        on="timestamp",
        direction="backward",
    )

    for prefix in ("yes", "no"):
        bid = pd.to_numeric(merged[f"{prefix}_bid"], errors="coerce")
        ask = pd.to_numeric(merged[f"{prefix}_ask"], errors="coerce")
        merged[f"{prefix}_mid"] = (bid + ask) / 2
        merged.loc[bid.isna() | ask.isna(), f"{prefix}_mid"] = pd.NA
        merged[f"{prefix}_spread"] = ask - bid

    # Kalshi REST snapshots don't carry trade ticks — set to NA.
    merged["last_trade_price"] = pd.NA
    merged["last_trade_size"] = pd.NA
    merged["last_trade_side"] = pd.NA

    for col in KALSHI_QUOTE_COLUMNS:
        if col not in merged.columns:
            merged[col] = pd.NA

    return merged[KALSHI_QUOTE_COLUMNS]


def _poll_orderbook_for_hour(
    session: KalshiSession,
    contracts: pd.DataFrame,
    hour: datetime,
    *,
    poll_interval_seconds: int = 5,
) -> list[tuple[datetime, str, dict[str, Any]]]:
    """
    Poll the Kalshi orderbook for all active contracts within `hour`.

    Returns a list of (timestamp, condition_id, orderbook_dict) tuples.
    This is only useful for live / near-live data.  For historical backfill
    you must use the Kalshi data export (see note below).

    NOTE: Kalshi does not expose a public historical orderbook snapshot API
    as of mid-2026.  For historical backfills you have two options:
      1. Subscribe to Kalshi's WebSocket feed going forward and store
         snapshots yourself (see fetch_kalshi_ws.py, not yet written).
      2. Purchase the Kalshi historical data export from their data team.

    This function is provided for live operation and to document the shape
    of data collection; it sleeps until the hour ends if called for a future
    hour.
    """
    hour_end = hour + timedelta(hours=1)
    hour_start = hour
    active = _active_contracts(contracts, hour)
    if active.empty:
        return []

    results: list[tuple[datetime, str, dict[str, Any]]] = []
    now = datetime.now(UTC)

    while now < hour_end:
        for _, row in active.iterrows():
            ticker = str(row["condition_id"])
            try:
                book = _fetch_orderbook_snapshot(session, ticker)
                results.append((datetime.now(UTC), ticker, book))
            except RuntimeError as exc:
                print(f"[kalshi-ws] {ticker} snapshot failed: {exc}", file=sys.stderr)
        time.sleep(poll_interval_seconds)
        now = datetime.now(UTC)

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Hour-level processing  (mirrors process_hour in extract_pmxt_history.py)
# ──────────────────────────────────────────────────────────────────────────────

def _active_contracts(contracts: pd.DataFrame, hour: datetime) -> pd.DataFrame:
    start = pd.Timestamp(hour, tz="UTC")
    end = start + pd.Timedelta(hours=1)
    return contracts[
        (pd.to_datetime(contracts["start_ts"], utc=True) < end)
        & (pd.to_datetime(contracts["end_ts"], utc=True) > start)
    ].copy()


def _source_hour_id(hour: datetime) -> str:
    return hour.astimezone(UTC).strftime("%Y-%m-%dT%H")


def _load_kalshi_contracts() -> pd.DataFrame:
    contracts_dir = normalized_path() / "kalshi_contracts_5m_btc"
    files = sorted(contracts_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Kalshi contracts found under {contracts_dir}")
    frames = [pd.read_parquet(f) for f in files]
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.drop_duplicates("condition_id", keep="last").copy()
    frame["start_ts"] = pd.to_datetime(frame["start_ts"], utc=True)
    frame["end_ts"] = pd.to_datetime(frame["end_ts"], utc=True)
    return frame.sort_values("start_ts").reset_index(drop=True)


def _load_snapshots_from_raw(hour: datetime, condition_id: str) -> list[tuple[datetime, dict[str, Any]]]:
    """
    Load previously-stored raw orderbook snapshots for a contract / hour.

    Raw snapshots written by the WebSocket collector (fetch_kalshi_ws.py) are
    stored under:
        data/raw/kalshi/snapshots/<YYYY-MM-DDTHH>/<condition_id>.parquet

    Each row has columns: timestamp (UTC), yes_bids (JSON), yes_asks (JSON),
    no_bids (JSON), no_asks (JSON).

    Returns [] if no raw file exists (historical gap).
    """
    source_hour = _source_hour_id(hour)
    snap_path = raw_path() / "kalshi" / "snapshots" / source_hour / f"{condition_id}.parquet"
    if not snap_path.exists():
        return []
    frame = pd.read_parquet(snap_path)
    results: list[tuple[datetime, dict[str, Any]]] = []
    for _, row in frame.iterrows():
        import json as _json
        book = {
            "yes": _json.loads(row.get("yes_bids") or "[]"),
            "no": _json.loads(row.get("no_bids") or "[]"),
        }
        ts = pd.Timestamp(row["timestamp"]).to_pydatetime().replace(tzinfo=UTC)
        results.append((ts, book))
    return results


def process_kalshi_hour(
    hour: datetime,
    contracts: pd.DataFrame,
    *,
    force_hour: bool,
) -> dict[str, Any]:
    """
    Build 1-second quote rows for all Kalshi contracts active during `hour`.

    Mirrors process_hour() in extract_pmxt_history.py.
    """
    source_hour = _source_hour_id(hour)
    started = datetime.now(UTC)

    manifest_path = catalog_path() / "kalshi_manifest" / "manifest.parquet"
    if manifest_path.exists() and not force_hour:
        manifest = pd.read_parquet(manifest_path)
        if source_hour in set(manifest.loc[manifest["status"] == "success", "source_hour"]):
            return _manifest_row(source_hour, status="skipped_completed", started=started, finished=datetime.now(UTC))

    active = _active_contracts(contracts, hour)
    if active.empty:
        return _manifest_row(source_hour, status="success", started=started, finished=datetime.now(UTC))

    quote_frames: list[pd.DataFrame] = []
    quotes_written = 0
    error = ""
    status = "success"

    try:
        for _, contract_row in active.iterrows():
            condition_id = str(contract_row["condition_id"])
            market_slug = str(contract_row["market_slug"])
            contract_start = pd.Timestamp(contract_row["start_ts"], tz="UTC")
            contract_end = pd.Timestamp(contract_row["end_ts"], tz="UTC")

            snapshots = _load_snapshots_from_raw(hour, condition_id)
            qframe = _reconstruct_quotes_from_snapshots(
                snapshots,
                contract_start=contract_start,
                contract_end=contract_end,
                condition_id=condition_id,
                market_slug=market_slug,
                source_hour=source_hour,
            )
            quote_frames.append(qframe)

        quote_frame = pd.concat(quote_frames, ignore_index=True) if quote_frames else pd.DataFrame(columns=KALSHI_QUOTE_COLUMNS)
        quotes_path = (
            normalized_path()
            / "kalshi_quotes_1s"
            / f"source_hour={source_hour}"
            / "part.parquet"
        )
        atomic_write_parquet(quotes_path, quote_frame)
        quotes_written = len(quote_frame)
        print(f"[kalshi] {source_hour} quotes_written={quotes_written}")

    except Exception as exc:
        status = "extract_failed"
        error = f"{type(exc).__name__}: {exc}"
        print(f"[kalshi] {source_hour} ERROR: {error}", file=sys.stderr)

    finished = datetime.now(UTC)
    return _manifest_row(
        source_hour,
        status=status,
        started=started,
        finished=finished,
        contracts_in_hour=len(active),
        quotes_written=quotes_written,
        error=error,
    )


def _manifest_row(
    source_hour: str,
    *,
    status: str,
    started: datetime,
    finished: datetime,
    contracts_in_hour: int = 0,
    quotes_written: int = 0,
    error: str = "",
) -> dict[str, Any]:
    return {
        "source_hour": source_hour,
        "status": status,
        "contracts_in_hour": contracts_in_hour,
        "quotes_written": quotes_written,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": round((finished - started).total_seconds(), 3),
        "error": error,
    }


def _write_kalshi_manifest(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    path = catalog_path() / "kalshi_manifest" / "manifest.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        frame = pd.concat([old, frame], ignore_index=True).drop_duplicates("source_hour", keep="last")
    atomic_write_parquet(path, frame)


# ──────────────────────────────────────────────────────────────────────────────
# Resolution refresh
# ──────────────────────────────────────────────────────────────────────────────

def refresh_kalshi_resolutions(
    contracts: pd.DataFrame,
    session: KalshiSession,
) -> pd.DataFrame:
    """
    Re-query Kalshi for finalized outcomes and update `kalshi_realized_up`.

    Useful to run after contracts have expired to fill in resolution labels
    without re-running the full discovery step.
    """
    updated = contracts.copy()
    unresolved_mask = updated["kalshi_realized_up"].isna()
    unresolved = updated[unresolved_mask]

    if unresolved.empty:
        print("[kalshi-resolve] all contracts already have resolution labels")
        return updated

    print(f"[kalshi-resolve] refreshing {len(unresolved)} unresolved contracts")
    for idx, row in unresolved.iterrows():
        ticker = str(row["condition_id"])
        try:
            path = f"/markets/{ticker}"
            response = session.get(path)
            market = (response.get("json") or {}).get("market") or {}
            result = _resolved_up_from_kalshi_market(market)
            if result is not None:
                updated.at[idx, "kalshi_realized_up"] = result
                print(f"[kalshi-resolve] {ticker} -> {result}")
        except RuntimeError as exc:
            print(f"[kalshi-resolve] {ticker} failed: {exc}", file=sys.stderr)

    return updated


# ──────────────────────────────────────────────────────────────────────────────
# gbm_research.py integration helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_kalshi_contracts(path: Path | None = None) -> pd.DataFrame:
    """
    Load normalised Kalshi contracts, equivalent to gbm_research.load_contracts().

    The returned frame uses the same column names as the Polymarket contracts
    frame so it can be passed to build_research_feature_panel() directly.
    Adds `realized_up_kalshi` as the label column (mirrors realized_up_polymarket).
    """
    contracts = _load_kalshi_contracts() if path is None else pd.read_parquet(path)
    contracts = contracts.drop_duplicates("condition_id", keep="last").copy()
    contracts["start_ts"] = pd.to_datetime(contracts["start_ts"], utc=True)
    contracts["end_ts"] = pd.to_datetime(contracts["end_ts"], utc=True)
    # Expose resolution label under the name the panel builder expects.
    if "kalshi_realized_up" in contracts.columns:
        contracts["polymarket_realized_up"] = contracts["kalshi_realized_up"]
    return contracts.sort_values("start_ts").reset_index(drop=True)


def load_kalshi_quotes(path: Path | None = None) -> pd.DataFrame:
    """
    Load normalised Kalshi 1-second quotes, equivalent to gbm_research.load_quotes().

    The returned frame has the same column names as contract_quotes_1s so it
    can be passed to build_research_feature_panel() / cached_research_feature_panel()
    with a quotes= override.
    """
    quotes_dir = path or normalized_path() / "kalshi_quotes_1s"
    files = sorted(quotes_dir.glob("**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Kalshi quotes found under {quotes_dir}")
    frame = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    for col in ("yes_mid", "no_mid", "yes_spread", "no_spread"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.sort_values(["condition_id", "timestamp"]).reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Fee helper  (mirrors polymarket_fee in gbm_research.py)
# ──────────────────────────────────────────────────────────────────────────────

def kalshi_fee(
    price: float | pd.Series,
    *,
    share_count: float = 1.0,
    fee_per_contract: float = KALSHI_FEE_PER_CONTRACT,
) -> float | pd.Series:
    """
    Kalshi charges a flat fee per contract, not a price-dependent fee.

    fee = share_count * fee_per_contract

    price is accepted as a parameter for API symmetry with polymarket_fee()
    but is not used in the calculation.
    """
    if isinstance(price, pd.Series):
        return pd.Series([share_count * fee_per_contract] * len(price), index=price.index)
    return share_count * fee_per_contract


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_auth(args: argparse.Namespace) -> tuple[str, str]:
    api_key_id = args.api_key_id or os.environ.get("KALSHI_API_KEY_ID", "")
    private_key_path = args.private_key_path or os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
    if not api_key_id or not private_key_path:
        raise SystemExit(
            "Kalshi credentials required.  Set KALSHI_API_KEY_ID and "
            "KALSHI_PRIVATE_KEY_PATH environment variables, or pass "
            "--api-key-id and --private-key-path."
        )
    return api_key_id, private_key_path


def _cmd_discover(args: argparse.Namespace) -> int:
    api_key_id, private_key_path = _resolve_auth(args)
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start")

    session = KalshiSession(api_key_id, private_key_path)
    frame = discover_kalshi_contracts(start, end, session, force=args.force)
    if frame.empty:
        print("[error] no Kalshi contracts discovered")
        return 1

    out_dir = normalized_path() / "kalshi_contracts_5m_btc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"contracts_{compact_ts(start)}_{compact_ts(end)}.parquet"
    atomic_write_parquet(out_path, frame)
    print(f"[write] {len(frame)} contracts -> {out_path}")
    return 0


def _cmd_quotes(args: argparse.Namespace) -> int:
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start")

    contracts = _load_kalshi_contracts()
    hours = list(iter_utc_hours(start, end))
    manifest_rows: list[dict[str, Any]] = []
    exit_code = 0

    for hour in hours:
        row = process_kalshi_hour(hour, contracts, force_hour=args.force_hour)
        manifest_rows.append(row)
        _write_kalshi_manifest([row])
        if row["status"].endswith("failed"):
            exit_code = 1

    print(f"[done] processed {len(hours)} hours, exit_code={exit_code}")
    return exit_code


def _cmd_resolve(args: argparse.Namespace) -> int:
    api_key_id, private_key_path = _resolve_auth(args)
    contracts = _load_kalshi_contracts()
    session = KalshiSession(api_key_id, private_key_path)
    updated = refresh_kalshi_resolutions(contracts, session)

    out_dir = normalized_path() / "kalshi_contracts_5m_btc"
    # Overwrite all existing contract files with a single merged file.
    all_path = out_dir / "contracts_resolved.parquet"
    atomic_write_parquet(all_path, updated)
    print(f"[write] {len(updated)} contracts with updated resolutions -> {all_path}")
    return 0


def _cmd_backfill(args: argparse.Namespace) -> int:
    """Run discover + quotes in sequence."""
    code = _cmd_discover(args)
    if code != 0:
        return code
    return _cmd_quotes(args)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start", required=True, help="UTC start timestamp, e.g. 2026-06-01T00:00:00Z")
    parser.add_argument("--end", required=True, help="UTC end timestamp")
    parser.add_argument("--api-key-id", default="", help="Kalshi API key ID (or set KALSHI_API_KEY_ID)")
    parser.add_argument("--private-key-path", default="", help="Path to RSA private key PEM (or set KALSHI_PRIVATE_KEY_PATH)")
    parser.add_argument("--force", action="store_true", help="Re-fetch even if raw files already exist")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch Kalshi BTC 5-minute contract data for the GBM research pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_discover = sub.add_parser("discover", help="Discover and normalise Kalshi contracts")
    _add_common_args(p_discover)

    p_quotes = sub.add_parser("quotes", help="Build 1-second quote files from stored snapshots")
    p_quotes.add_argument("--start", required=True)
    p_quotes.add_argument("--end", required=True)
    p_quotes.add_argument("--api-key-id", default="")
    p_quotes.add_argument("--private-key-path", default="")
    p_quotes.add_argument("--force-hour", action="store_true", help="Reprocess hours already in manifest")

    p_resolve = sub.add_parser("resolve", help="Refresh resolution outcomes for unresolved contracts")
    p_resolve.add_argument("--api-key-id", default="")
    p_resolve.add_argument("--private-key-path", default="")

    p_backfill = sub.add_parser("backfill", help="Run discover + quotes in sequence")
    _add_common_args(p_backfill)
    p_backfill.add_argument("--force-hour", action="store_true")

    args = parser.parse_args()
    dispatch = {
        "discover": _cmd_discover,
        "quotes": _cmd_quotes,
        "resolve": _cmd_resolve,
        "backfill": _cmd_backfill,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())