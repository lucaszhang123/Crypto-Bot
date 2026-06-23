#!/usr/bin/env python3
"""
BTC odds scout web app.

- Polymarket BTC 5-minute Up/Down markets
- Kalshi BTC 15-minute Up/Down markets
- Kalshi prices come from the live order book
- Serves btc_odds_scout_index.html at http://localhost:8766
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from decimal import Decimal, ROUND_CEILING
import webbrowser
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import aiohttp
import numpy as np
import pandas as pd

VERSION = "11.0-polymarket-target-clob-model"
PORT = 8766

GAMMA_BASE = "https://gamma-api.polymarket.com"
POLYMARKET_BASE = "https://polymarket.com"
POLYMARKET_CLOB_BASE = "https://clob.polymarket.com"
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_SERIES = "KXBTC15M"
KALSHI_SERIES_URL = "https://kalshi.com/markets/kxbtc15m/bitcoin-price-up-down/"

HTML_PATH = Path(__file__).resolve().parent / "btc_ev_dashboard.html"

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts.gbm_research import (
    DEFAULT_MEAN_WINDOWS_SECONDS,
    DEFAULT_VOL_WINDOWS_SECONDS,
    DEFAULT_TAIL_DF,
    kalshi_fee,
    polymarket_fee,
    student_t_gbm_prob_down,
)

BINANCE_US_URL = "https://api.binance.us/api/v3/klines"
BINANCE_COM_URL = "https://api.binance.com/api/v3/klines"

_FALLBACK_PARAMS = {
    "mean_window": DEFAULT_MEAN_WINDOWS_SECONDS[0],
    "vol_window": DEFAULT_VOL_WINDOWS_SECONDS[0],
    "tail_df": DEFAULT_TAIL_DF[2],
}

MIN_NET_EDGE = 0.03


def load_best_params() -> dict[str, int]:
    results_dir = PROJECT_DIR / "results" / "gbm_research"
    if results_dir.exists():
        for run_dir in sorted(results_dir.glob("gbm_research_*"), reverse=True):
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():
                continue
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                params = metrics.get("best_params")
                if params and all(
                    key in params
                    for key in ("mean_window", "vol_window", "tail_df")
                ):
                    return {
                        key: int(params[key])
                        for key in ("mean_window", "vol_window", "tail_df")
                    }
            except Exception:
                continue
    return _FALLBACK_PARAMS.copy()


BEST_PARAMS = load_best_params()
LOOKBACK_SECONDS = max(
    BEST_PARAMS["mean_window"],
    BEST_PARAMS["vol_window"],
) + 120

_latest: dict[str, Any] = {
    "status": "starting",
    "scanned_at": None,
    "polymarket": [],
    "kalshi": [],
    "errors": {},
}

_model_cache: dict[str, Any] | None = None
_model_cache_updated_at: datetime | None = None
_model_last_attempt_at: datetime | None = None

# Market odds can refresh every 2 seconds, but the historical volatility/drift
# state does not need a full API refetch that often.
MODEL_REFRESH_SECONDS = 15
MODEL_MAX_STALE_SECONDS = 120

LIVE_BTC_MAX_AGE_SECONDS = 3.0
MAX_QUOTE_BTC_SKEW_SECONDS = 3.0
KRAKEN_WS_URL = "wss://ws.kraken.com/v2"

_live_btc: dict[str, Any] | None = None
_fee_cache: dict[str, Any] | None = None
_fee_cache_updated_at: datetime | None = None
FEE_REFRESH_SECONDS = 300
ORDER_CONTRACTS = 1


def iso_z(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def jsonish(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


async def get_json(
    session: aiohttp.ClientSession,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float = 8,
) -> Any:
    async with session.get(
        url,
        params=params,
        timeout=aiohttp.ClientTimeout(total=timeout),
    ) as response:
        text = await response.text()

        # Do not sleep for a server-selected Retry-After period.
        if response.status == 429:
            raise RuntimeError(f"Rate limited by {response.url}")

        if response.status != 200:
            raise RuntimeError(
                f"HTTP {response.status} from {response.url}: {text[:160]}"
            )

        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid JSON from {response.url}: {text[:160]}"
            ) from exc


def extract_polymarket_target(payload: Any) -> float | None:
    """
    Extract Price to Beat from the documented Polymarket endpoint response.

    The endpoint wrapper has changed over time, so this accepts common direct
    and nested field names while rejecting timestamps and percentages.
    """
    preferred_keys = (
        "priceToBeat",
        "price_to_beat",
        "price-to-beat",
        "openPrice",
        "open_price",
        "openingPrice",
        "opening_price",
        "targetPrice",
        "target_price",
        "price",
        "value",
        "full_accuracy_value",
    )

    def valid(value: Any) -> float | None:
        parsed = number(value)
        if parsed is not None and 1_000 < parsed < 10_000_000:
            return parsed
        return None

    if isinstance(payload, dict):
        for key in preferred_keys:
            result = valid(payload.get(key))
            if result is not None:
                return result

        for key in ("data", "result", "payload", "market"):
            nested = payload.get(key)
            result = extract_polymarket_target(nested)
            if result is not None:
                return result

        for value in payload.values():
            if isinstance(value, (dict, list)):
                result = extract_polymarket_target(value)
                if result is not None:
                    return result

    elif isinstance(payload, list):
        for item in payload:
            result = extract_polymarket_target(item)
            if result is not None:
                return result

    return None


async def fetch_polymarket_target(
    session: aiohttp.ClientSession,
    slug: str,
) -> float | None:
    payload = await get_json(
        session,
        f"{POLYMARKET_BASE}/api/equity/price-to-beat/{slug}",
        timeout=6,
    )
    return extract_polymarket_target(payload)


def parse_polymarket_book_timestamp(
    value: Any,
    fallback: datetime,
) -> datetime:
    if value in (None, ""):
        return fallback

    numeric = number(value)
    if numeric is not None:
        # Polymarket order-book timestamps are commonly Unix milliseconds.
        if numeric > 10_000_000_000:
            numeric /= 1000.0
        try:
            parsed = datetime.fromtimestamp(numeric, tz=UTC)
            if abs((fallback - parsed).total_seconds()) < 86_400:
                return parsed
        except (ValueError, OSError, OverflowError):
            pass

    parsed_iso = parse_time(value)
    return parsed_iso or fallback


def best_polymarket_ask(
    payload: dict[str, Any],
) -> tuple[float | None, float | None]:
    asks = payload.get("asks") or []
    parsed: list[tuple[float, float | None]] = []

    for level in asks:
        if isinstance(level, dict):
            price = number(level.get("price"))
            size = number(level.get("size"))
        elif isinstance(level, (list, tuple)) and level:
            price = number(level[0])
            size = number(level[1]) if len(level) > 1 else None
        else:
            continue

        if price is not None and 0 < price < 1:
            parsed.append((price, size))

    if not parsed:
        return None, None
    return min(parsed, key=lambda item: item[0])


async def fetch_polymarket_book(
    session: aiohttp.ClientSession,
    token_id: str,
) -> dict[str, Any]:
    return await get_json(
        session,
        f"{POLYMARKET_CLOB_BASE}/book",
        params={"token_id": token_id},
        timeout=6,
    )


def normalize_polymarket(
    market: dict[str, Any],
    slug: str,
    *,
    now: datetime,
    target_price: float | None,
    yes_book: dict[str, Any],
    no_book: dict[str, Any],
    quote_timestamp: datetime,
) -> dict[str, Any] | None:
    outcomes = jsonish(market.get("outcomes")) or []
    token_ids = jsonish(market.get("clobTokenIds")) or []

    if not isinstance(outcomes, list) or not isinstance(token_ids, list):
        return None
    if len(outcomes) != len(token_ids):
        return None

    labels = [str(x).strip().lower() for x in outcomes]
    if "up" not in labels or "down" not in labels:
        return None

    yes_price, yes_size = best_polymarket_ask(yes_book)
    no_price, no_size = best_polymarket_ask(no_book)
    if yes_price is None or no_price is None:
        return None

    try:
        start = datetime.fromtimestamp(
            int(slug.rsplit("-", 1)[1]),
            tz=UTC,
        )
    except (ValueError, IndexError):
        return None

    end = start + timedelta(minutes=5)
    if end <= now:
        return None

    return {
        "venue": "polymarket",
        "interval_minutes": 5,
        "contract_id": str(market.get("conditionId") or slug),
        "ticker_or_slug": slug,
        "title": market.get("question") or market.get("title") or slug,
        "start_time": iso_z(start),
        "expiration_time": iso_z(end),
        "seconds_remaining": max(
            (end - quote_timestamp).total_seconds(),
            0,
        ),
        "quote_timestamp": iso_z(quote_timestamp),
        "target_price": target_price,
        "target_source": "Polymarket price-to-beat endpoint",
        "yes_price": yes_price,
        "no_price": no_price,
        "yes_ask_size": yes_size,
        "no_ask_size": no_size,
        "price_source": "Polymarket CLOB live asks",
        "url": f"https://polymarket.com/event/{slug}",
    }


async def scout_polymarket(
    session: aiohttp.ClientSession,
    *,
    count: int,
    now: datetime,
) -> list[dict[str, Any]]:
    floor_minute = now.minute - now.minute % 5
    current_start = now.replace(
        minute=floor_minute,
        second=0,
        microsecond=0,
    )

    rows: list[dict[str, Any]] = []

    for offset in range(0, count + 3):
        start = current_start + timedelta(minutes=5 * offset)
        slug = f"btc-updown-5m-{int(start.timestamp())}"

        try:
            payload = await get_json(
                session,
                f"{GAMMA_BASE}/markets/slug/{slug}",
            )
            market = (
                payload[0]
                if isinstance(payload, list) and payload
                else payload
            )
            if not isinstance(market, dict) or not market:
                continue
            if market.get("closed") is True:
                continue

            outcomes = jsonish(market.get("outcomes")) or []
            token_ids = jsonish(market.get("clobTokenIds")) or []
            labels = [str(x).strip().lower() for x in outcomes]

            if (
                not isinstance(token_ids, list)
                or "up" not in labels
                or "down" not in labels
                or len(token_ids) != len(labels)
            ):
                continue

            up_token = str(token_ids[labels.index("up")])
            down_token = str(token_ids[labels.index("down")])

            target_result, yes_book_result, no_book_result = (
                await asyncio.gather(
                    fetch_polymarket_target(session, slug),
                    fetch_polymarket_book(session, up_token),
                    fetch_polymarket_book(session, down_token),
                    return_exceptions=True,
                )
            )

            if isinstance(target_result, Exception):
                target_price = None
            else:
                target_price = target_result

            if (
                isinstance(yes_book_result, Exception)
                or isinstance(no_book_result, Exception)
            ):
                continue

            received_at = datetime.now(UTC)
            yes_ts = parse_polymarket_book_timestamp(
                yes_book_result.get("timestamp"),
                received_at,
            )
            no_ts = parse_polymarket_book_timestamp(
                no_book_result.get("timestamp"),
                received_at,
            )
            quote_timestamp = min(yes_ts, no_ts)

            row = normalize_polymarket(
                market,
                slug,
                now=now,
                target_price=target_price,
                yes_book=yes_book_result,
                no_book=no_book_result,
                quote_timestamp=quote_timestamp,
            )
            if row:
                rows.append(row)

        except Exception:
            continue

        if len(rows) >= count:
            break

    rows.sort(key=lambda item: item["expiration_time"])
    return rows[:count]



def best_bid(levels: Any) -> tuple[float | None, float | None]:
    if not isinstance(levels, list):
        return None, None

    parsed: list[tuple[float, float | None]] = []
    for level in levels:
        if not isinstance(level, (list, tuple)) or not level:
            continue

        price = number(level[0])
        size = number(level[1]) if len(level) > 1 else None
        if price is None:
            continue

        if price > 1:
            price /= 100

        if 0 <= price <= 1:
            parsed.append((price, size))

    if not parsed:
        return None, None

    return max(parsed, key=lambda x: x[0])


def live_kalshi_prices(payload: dict[str, Any]) -> dict[str, float | None]:
    book = payload.get("orderbook_fp") or payload.get("orderbook") or {}

    yes_levels = book.get("yes_dollars")
    no_levels = book.get("no_dollars")

    if yes_levels is None:
        yes_levels = book.get("yes")
    if no_levels is None:
        no_levels = book.get("no")

    yes_bid, yes_bid_size = best_bid(yes_levels)
    no_bid, no_bid_size = best_bid(no_levels)

    return {
        "yes_bid": yes_bid,
        "no_bid": no_bid,
        "yes_price": round(1 - no_bid, 4) if no_bid is not None else None,
        "no_price": round(1 - yes_bid, 4) if yes_bid is not None else None,
        "yes_ask_size": no_bid_size,
        "no_ask_size": yes_bid_size,
    }


def normalize_kalshi(
    market: dict[str, Any],
    prices: dict[str, float | None],
    *,
    now: datetime,
    quote_timestamp: datetime,
) -> dict[str, Any] | None:
    ticker = str(market.get("ticker") or "")
    if not ticker:
        return None

    yes_price = prices.get("yes_price")
    no_price = prices.get("no_price")
    if yes_price is None or no_price is None:
        return None

    end = parse_time(
        market.get("close_time")
        or market.get("expiration_time")
        or market.get("expected_expiration_time")
    )
    if end is None or end <= now:
        return None

    target = None
    for key in ("floor_strike", "cap_strike", "functional_strike"):
        candidate = number(market.get(key))
        if candidate is not None and candidate > 1000:
            target = candidate
            break

    ticker_lower = ticker.lower()

    return {
        "venue": "kalshi",
        "interval_minutes": 15,
        "contract_id": ticker,
        "ticker_or_slug": ticker,
        "title": market.get("title") or market.get("subtitle") or ticker,
        "start_time": market.get("open_time"),
        "expiration_time": iso_z(end),
        "seconds_remaining": max((end - quote_timestamp).total_seconds(), 0),
        "quote_timestamp": iso_z(quote_timestamp),
        "target_price": target,
        "yes_price": yes_price,
        "no_price": no_price,
        "yes_bid": prices.get("yes_bid"),
        "no_bid": prices.get("no_bid"),
        "yes_ask_size": prices.get("yes_ask_size"),
        "no_ask_size": prices.get("no_ask_size"),
        "price_source": "Kalshi live orderbook",
        "url": f"{KALSHI_SERIES_URL}{ticker_lower}",
    }


async def scout_kalshi(
    session: aiohttp.ClientSession,
    *,
    count: int,
    now: datetime,
) -> list[dict[str, Any]]:
    payload = await get_json(
        session,
        f"{KALSHI_BASE}/markets",
        params={
            "series_ticker": KALSHI_SERIES,
            "status": "open",
            "limit": 100,
        },
    )

    markets = payload.get("markets", []) if isinstance(payload, dict) else []

    eligible: list[dict[str, Any]] = []
    for market in markets:
        end = parse_time(
            market.get("close_time")
            or market.get("expiration_time")
            or market.get("expected_expiration_time")
        )
        if end is not None and end > now:
            eligible.append(market)

    eligible.sort(
        key=lambda m: parse_time(
            m.get("close_time")
            or m.get("expiration_time")
            or m.get("expected_expiration_time")
        ) or datetime.max.replace(tzinfo=UTC)
    )

    rows: list[dict[str, Any]] = []

    for market in eligible:
        ticker = str(market.get("ticker") or "")
        if not ticker:
            continue

        try:
            orderbook = await get_json(
                session,
                f"{KALSHI_BASE}/markets/{ticker}/orderbook",
                params={"depth": 10},
                timeout=6,
            )
        except Exception:
            continue

        quote_timestamp = datetime.now(UTC)
        row = normalize_kalshi(
            market,
            live_kalshi_prices(orderbook),
            now=now,
            quote_timestamp=quote_timestamp,
        )
        if row:
            rows.append(row)

        if len(rows) >= count:
            break

    return rows




async def kraken_live_ticker_listener() -> None:
    """
    Maintain a live Kraken BTC/USD best-bid/ask midpoint with source timestamp.

    Kraken documents `wss://ws.kraken.com/v2`, the ticker channel, BTC/USD,
    bid/ask fields, and an RFC3339 timestamp in each update.
    """
    global _live_btc

    subscription = {
        "method": "subscribe",
        "params": {
            "channel": "ticker",
            "symbol": ["BTC/USD"],
            "event_trigger": "bbo",
            "snapshot": True,
        },
    }

    while True:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(
                    KRAKEN_WS_URL,
                    heartbeat=20,
                    receive_timeout=45,
                ) as ws:
                    await ws.send_json(subscription)

                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            if message.type in (
                                aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.ERROR,
                            ):
                                break
                            continue

                        try:
                            payload = json.loads(message.data)
                        except json.JSONDecodeError:
                            continue

                        if payload.get("channel") != "ticker":
                            continue

                        for item in payload.get("data", []) or []:
                            if item.get("symbol") != "BTC/USD":
                                continue

                            bid = number(item.get("bid"))
                            ask = number(item.get("ask"))
                            source_ts = parse_time(item.get("timestamp"))
                            if bid is None or ask is None or source_ts is None:
                                continue

                            _live_btc = {
                                "price": (bid + ask) / 2.0,
                                "bid": bid,
                                "ask": ask,
                                "source_timestamp": source_ts,
                                "received_timestamp": datetime.now(UTC),
                                "source": "kraken websocket bbo",
                            }

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[kraken-ws] {exc}; reconnecting")
            await asyncio.sleep(2)


async def fetch_kalshi_fee_config(
    session: aiohttp.ClientSession,
) -> dict[str, Any]:
    """
    Resolve the current KXBTC15M fee multiplier.

    An empty series-specific response means the standard multiplier of 1.
    """
    global _fee_cache
    global _fee_cache_updated_at

    now = datetime.now(UTC)
    if (
        _fee_cache is not None
        and _fee_cache_updated_at is not None
        and (now - _fee_cache_updated_at).total_seconds()
        < FEE_REFRESH_SECONDS
    ):
        return _fee_cache

    multiplier = Decimal("1")
    source = "standard Kalshi fee schedule"

    try:
        payload = await get_json(
            session,
            f"{KALSHI_BASE}/series/fee_changes",
            params={
                "series_ticker": KALSHI_SERIES,
                "show_historical": "false",
            },
            timeout=8,
        )
        changes = (
            payload.get("series_fee_change_arr", [])
            if isinstance(payload, dict)
            else []
        )
        if changes:
            latest = max(
                changes,
                key=lambda row: str(row.get("scheduled_ts") or ""),
            )
            candidate = latest.get("fee_multiplier")
            if candidate is not None:
                multiplier = Decimal(str(candidate))
                source = "Kalshi series fee_changes API"
    except Exception:
        # Standard multiplier remains the documented fallback.
        pass

    _fee_cache = {
        "multiplier": multiplier,
        "source": source,
        "updated_at": now,
    }
    _fee_cache_updated_at = now
    return _fee_cache


def kalshi_taker_fee(
    price: float,
    *,
    contracts: int,
    multiplier: Decimal,
) -> tuple[float, float]:
    """
    Return (total order fee, fee per contract), rounded up to the next cent.

    Formula:
        ceil_to_cent(0.07 * C * P * (1-P) * multiplier)
    """
    p = Decimal(str(price))
    c = Decimal(contracts)
    raw = (
        Decimal("0.07")
        * c
        * p
        * (Decimal("1") - p)
        * multiplier
    )
    total = (
        raw * Decimal("100")
    ).to_integral_value(rounding=ROUND_CEILING) / Decimal("100")
    per_contract = total / c
    return float(total), float(per_contract)


def live_btc_snapshot(now: datetime) -> dict[str, Any] | None:
    if _live_btc is None:
        return None

    source_ts = _live_btc["source_timestamp"]
    received_ts = _live_btc["received_timestamp"]
    age = max((now - source_ts).total_seconds(), 0.0)

    return {
        **_live_btc,
        "age_seconds": age,
        "received_age_seconds": max(
            (now - received_ts).total_seconds(),
            0.0,
        ),
    }


async def fetch_binance_bars(
    session: aiohttp.ClientSession,
    base_url: str,
    lookback_seconds: int,
) -> list[dict[str, float]]:
    """
    Try Binance 1-second klines when the endpoint supports them.

    Binance.US currently rejects interval=1s and Binance.com may be unavailable
    by region, so callers must treat this as optional.
    """
    end_ms = int(datetime.now(UTC).timestamp() * 1000)
    start_ms = end_ms - lookback_seconds * 1000

    payload = await get_json(
        session,
        base_url,
        params={
            "symbol": "BTCUSDT",
            "interval": "1s",
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": 1000,
        },
        timeout=8,
    )

    if not isinstance(payload, list):
        return []

    return [
        {
            "ts": float(row[0]) / 1000.0,
            "mid": (float(row[2]) + float(row[3])) / 2.0,
        }
        for row in payload
    ]


async def fetch_kraken_bars(
    session: aiohttp.ClientSession,
    lookback_seconds: int,
) -> list[dict[str, float]]:
    """
    Fetch one-minute BTC/USD OHLC from Kraken.

    The existing model is still used. Rolling windows are converted from
    seconds into the correct number of one-minute bars.
    """
    since = int(datetime.now(UTC).timestamp()) - lookback_seconds - 120

    payload = await get_json(
        session,
        "https://api.kraken.com/0/public/OHLC",
        params={
            "pair": "XBTUSD",
            "interval": 1,
            "since": since,
        },
        timeout=10,
    )

    if not isinstance(payload, dict):
        return []

    result = payload.get("result") or {}
    rows = (
        result.get("XXBTZUSD")
        or result.get("XBTUSD")
        or result.get("BTCUSD")
        or []
    )

    return [
        {
            "ts": float(row[0]),
            "mid": (float(row[2]) + float(row[3])) / 2.0,
        }
        for row in rows
    ]


async def fetch_model_bars(
    session: aiohttp.ClientSession,
) -> tuple[list[dict[str, float]], str, float]:
    """
    Return (bars, source, bar_interval_seconds).

    Source preference follows the user's original scanner:
      Binance.US -> Binance.com -> Kraken.
    """
    errors: list[str] = []

    for url, name in (
        (BINANCE_US_URL, "binance.us"),
        (BINANCE_COM_URL, "binance.com"),
    ):
        try:
            bars = await fetch_binance_bars(
                session,
                url,
                LOOKBACK_SECONDS,
            )
            if len(bars) >= 30:
                return bars, name, 1.0
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    try:
        bars = await fetch_kraken_bars(session, LOOKBACK_SECONDS)
        if len(bars) >= 10:
            return bars, "kraken 1m", 60.0
    except Exception as exc:
        errors.append(f"kraken: {exc}")

    raise RuntimeError(
        "BTC price history unavailable: " + " | ".join(errors)
    )


def compute_model_state(
    bars: list[dict[str, float]],
    bar_interval_seconds: float,
) -> dict[str, float | int]:
    """
    Use the user's existing rolling-return model logic, scaling calibrated
    second windows into bar counts when the source is one-minute Kraken data.
    """
    frame = (
        pd.DataFrame(bars)
        .sort_values("ts")
        .drop_duplicates("ts")
        .reset_index(drop=True)
    )
    frame["log_return"] = np.log(
        frame["mid"] / frame["mid"].shift(1)
    )

    mean_window_bars = max(
        2,
        int(BEST_PARAMS["mean_window"] / bar_interval_seconds),
    )
    vol_window_bars = max(
        2,
        int(BEST_PARAMS["vol_window"] / bar_interval_seconds),
    )

    required = max(mean_window_bars, vol_window_bars)
    if len(frame) < required:
        raise RuntimeError(
            f"Insufficient BTC history: {len(frame)} bars; need {required}"
        )

    mean_lr = frame["log_return"].rolling(
        mean_window_bars,
        min_periods=mean_window_bars,
    ).mean().iloc[-1]

    vol_lr = frame["log_return"].rolling(
        vol_window_bars,
        min_periods=vol_window_bars,
    ).std().iloc[-1]

    if (
        not np.isfinite(mean_lr)
        or not np.isfinite(vol_lr)
        or vol_lr <= 0
    ):
        raise RuntimeError("Rolling model statistics are not valid")

    # student_t_gbm_prob_down expects per-second drift/volatility because
    # seconds_to_expiry is passed below. Convert one-minute return statistics
    # to per-second equivalents.
    mean_per_second = float(mean_lr) / bar_interval_seconds
    vol_per_second = float(vol_lr) / math.sqrt(bar_interval_seconds)

    return {
        "current_price": float(frame["mid"].iloc[-1]),
        "mean_lr": mean_per_second,
        "vol_lr": vol_per_second,
        "bars": int(len(frame)),
        "bar_interval_seconds": float(bar_interval_seconds),
    }



def add_model_decision(
    row: dict[str, Any],
    model_state: dict[str, float | int],
    *,
    live_btc: dict[str, Any] | None,
    fee_config: dict[str, Any],
    now: datetime,
) -> dict[str, Any]:
    output = dict(row)

    target = number(row.get("target_price"))
    yes_ask = number(row.get("yes_price"))
    no_ask = number(row.get("no_price"))
    seconds = number(row.get("seconds_remaining"))
    quote_ts = parse_time(row.get("quote_timestamp"))

    invalid_reason: str | None = None
    if target is None or yes_ask is None or no_ask is None:
        invalid_reason = "Target or executable price unavailable"
    elif seconds is None or seconds <= 0:
        invalid_reason = "Contract has expired"
    elif live_btc is None:
        invalid_reason = "Live BTC quote unavailable"
    elif quote_ts is None:
        invalid_reason = "Kalshi quote timestamp unavailable"

    btc_age = None
    quote_age = None
    skew = None

    if live_btc is not None:
        btc_age = float(live_btc["age_seconds"])
    if quote_ts is not None:
        quote_age = max((now - quote_ts).total_seconds(), 0.0)
    if live_btc is not None and quote_ts is not None:
        skew = abs(
            (
                live_btc["source_timestamp"] - quote_ts
            ).total_seconds()
        )

    if invalid_reason is None and btc_age is not None:
        if btc_age > LIVE_BTC_MAX_AGE_SECONDS:
            invalid_reason = f"BTC quote stale ({btc_age:.1f}s)"
    if invalid_reason is None and quote_age is not None:
        if quote_age > LIVE_BTC_MAX_AGE_SECONDS:
            invalid_reason = f"Kalshi quote stale ({quote_age:.1f}s)"
    if invalid_reason is None and skew is not None:
        if skew > MAX_QUOTE_BTC_SKEW_SECONDS:
            invalid_reason = f"BTC/Kalshi time skew too large ({skew:.1f}s)"

    timing = {
        "btc_timestamp": (
            iso_z(live_btc["source_timestamp"])
            if live_btc is not None
            else None
        ),
        "kalshi_quote_timestamp": (
            iso_z(quote_ts) if quote_ts is not None else None
        ),
        "btc_age_seconds": (
            round(btc_age, 3) if btc_age is not None else None
        ),
        "quote_age_seconds": (
            round(quote_age, 3) if quote_age is not None else None
        ),
        "timestamp_skew_seconds": (
            round(skew, 3) if skew is not None else None
        ),
    }

    if invalid_reason is not None:
        output.update(
            {
                "model_valid": False,
                "model_reason": invalid_reason,
                "prob_up": None,
                "prob_down": None,
                "net_edge_up": None,
                "net_edge_down": None,
                "decision": "PASS",
                **timing,
            }
        )
        return output

    synced_state = dict(model_state)
    synced_state["current_price"] = float(live_btc["price"])

    prob_down = student_t_gbm_prob_down(
        current_price=float(synced_state["current_price"]),
        reference_price=target,
        seconds_to_expiry=seconds,
        mean_log_return=float(synced_state["mean_lr"]),
        vol_log_return=float(synced_state["vol_lr"]),
        df=float(BEST_PARAMS["tail_df"]),
    )

    if not math.isfinite(prob_down):
        output.update(
            {
                "model_valid": False,
                "model_reason": "Probability calculation failed",
                "decision": "PASS",
                **timing,
            }
        )
        return output

    prob_up = 1.0 - prob_down
    multiplier = fee_config["multiplier"]

    up_fee_total, up_fee_per_contract = kalshi_taker_fee(
        yes_ask,
        contracts=ORDER_CONTRACTS,
        multiplier=multiplier,
    )
    down_fee_total, down_fee_per_contract = kalshi_taker_fee(
        no_ask,
        contracts=ORDER_CONTRACTS,
        multiplier=multiplier,
    )

    raw_up = prob_up - yes_ask
    raw_down = prob_down - no_ask
    net_up = raw_up - up_fee_per_contract
    net_down = raw_down - down_fee_per_contract

    best_side = "YES" if net_up >= net_down else "NO"
    best_edge = max(net_up, net_down)
    decision = best_side if best_edge >= MIN_NET_EDGE else "PASS"

    output.update(
        {
            "model_valid": True,
            "model_reason": None,
            "model_btc_price": round(float(live_btc["price"]), 2),
            "prob_up": round(prob_up, 6),
            "prob_down": round(prob_down, 6),
            "raw_edge_up": round(raw_up, 6),
            "raw_edge_down": round(raw_down, 6),
            "fee_up_total": up_fee_total,
            "fee_down_total": down_fee_total,
            "fee_up_per_contract": up_fee_per_contract,
            "fee_down_per_contract": down_fee_per_contract,
            "effective_yes_price": round(
                yes_ask + up_fee_per_contract,
                6,
            ),
            "effective_no_price": round(
                no_ask + down_fee_per_contract,
                6,
            ),
            "fee_contracts": ORDER_CONTRACTS,
            "fee_multiplier": float(multiplier),
            "fee_source": fee_config["source"],
            "net_edge_up": round(net_up, 6),
            "net_edge_down": round(net_down, 6),
            "decision": decision,
            "min_net_edge": MIN_NET_EDGE,
            **timing,
        }
    )
    return output




def add_polymarket_model_decision(
    row: dict[str, Any],
    model_state: dict[str, float | int],
    *,
    live_btc: dict[str, Any] | None,
    now: datetime,
) -> dict[str, Any]:
    output = dict(row)

    target = number(row.get("target_price"))
    yes_ask = number(row.get("yes_price"))
    no_ask = number(row.get("no_price"))
    seconds = number(row.get("seconds_remaining"))
    quote_ts = parse_time(row.get("quote_timestamp"))

    reason: str | None = None
    if target is None:
        reason = "Polymarket Price to Beat unavailable"
    elif yes_ask is None or no_ask is None:
        reason = "Polymarket executable ask unavailable"
    elif seconds is None or seconds <= 0:
        reason = "Contract has expired"
    elif live_btc is None:
        reason = "Live BTC quote unavailable"
    elif quote_ts is None:
        reason = "Polymarket quote timestamp unavailable"

    btc_age = (
        float(live_btc["age_seconds"])
        if live_btc is not None
        else None
    )
    quote_age = (
        max((now - quote_ts).total_seconds(), 0.0)
        if quote_ts is not None
        else None
    )
    skew = (
        abs(
            (
                live_btc["source_timestamp"] - quote_ts
            ).total_seconds()
        )
        if live_btc is not None and quote_ts is not None
        else None
    )

    if reason is None and btc_age is not None:
        if btc_age > LIVE_BTC_MAX_AGE_SECONDS:
            reason = f"BTC quote stale ({btc_age:.1f}s)"
    if reason is None and quote_age is not None:
        if quote_age > LIVE_BTC_MAX_AGE_SECONDS:
            reason = f"Polymarket quote stale ({quote_age:.1f}s)"
    if reason is None and skew is not None:
        if skew > MAX_QUOTE_BTC_SKEW_SECONDS:
            reason = f"BTC/Polymarket time skew too large ({skew:.1f}s)"

    timing = {
        "btc_timestamp": (
            iso_z(live_btc["source_timestamp"])
            if live_btc is not None else None
        ),
        "market_quote_timestamp": (
            iso_z(quote_ts) if quote_ts is not None else None
        ),
        "btc_age_seconds": (
            round(btc_age, 3) if btc_age is not None else None
        ),
        "quote_age_seconds": (
            round(quote_age, 3) if quote_age is not None else None
        ),
        "timestamp_skew_seconds": (
            round(skew, 3) if skew is not None else None
        ),
    }

    if reason is not None:
        output.update(
            {
                "model_valid": False,
                "model_reason": reason,
                "prob_up": None,
                "prob_down": None,
                "net_edge_up": None,
                "net_edge_down": None,
                "decision": "PASS",
                **timing,
            }
        )
        return output

    current_price = float(live_btc["price"])
    prob_down = student_t_gbm_prob_down(
        current_price=current_price,
        reference_price=target,
        seconds_to_expiry=seconds,
        mean_log_return=float(model_state["mean_lr"]),
        vol_log_return=float(model_state["vol_lr"]),
        df=float(BEST_PARAMS["tail_df"]),
    )
    if not math.isfinite(prob_down):
        output.update(
            {
                "model_valid": False,
                "model_reason": "Probability calculation failed",
                "decision": "PASS",
                **timing,
            }
        )
        return output

    prob_up = 1.0 - prob_down

    # Existing research-model implementation of Polymarket's crypto fee curve.
    up_fee = float(polymarket_fee(yes_ask))
    down_fee = float(polymarket_fee(no_ask))

    raw_up = prob_up - yes_ask
    raw_down = prob_down - no_ask
    net_up = raw_up - up_fee
    net_down = raw_down - down_fee

    best_side = "YES" if net_up >= net_down else "NO"
    best_edge = max(net_up, net_down)
    decision = best_side if best_edge >= MIN_NET_EDGE else "PASS"

    output.update(
        {
            "model_valid": True,
            "model_reason": None,
            "model_btc_price": round(current_price, 2),
            "prob_up": round(prob_up, 6),
            "prob_down": round(prob_down, 6),
            "raw_edge_up": round(raw_up, 6),
            "raw_edge_down": round(raw_down, 6),
            "fee_up_per_contract": round(up_fee, 6),
            "fee_down_per_contract": round(down_fee, 6),
            "effective_yes_price": round(yes_ask + up_fee, 6),
            "effective_no_price": round(no_ask + down_fee, 6),
            "fee_contracts": 1,
            "fee_multiplier": 1.0,
            "fee_source": "Polymarket crypto taker-fee curve",
            "net_edge_up": round(net_up, 6),
            "net_edge_down": round(net_down, 6),
            "decision": decision,
            "min_net_edge": MIN_NET_EDGE,
            **timing,
        }
    )
    return output


async def scan_once(count: int) -> dict[str, Any]:
    global _model_cache
    global _model_cache_updated_at
    global _model_last_attempt_at

    now = datetime.now(UTC)
    errors: dict[str, str | None] = {
        "polymarket": None,
        "kalshi": None,
        "model": None,
        "fee": None,
    }

    async with aiohttp.ClientSession(
        headers={"User-Agent": "btc-ev-dashboard/7.0"}
    ) as session:
        pm_task = scout_polymarket(session, count=count, now=now)
        kalshi_task = scout_kalshi(session, count=count, now=now)

        should_refresh_model = (
            _model_cache is None
            or _model_last_attempt_at is None
            or (now - _model_last_attempt_at).total_seconds()
            >= MODEL_REFRESH_SECONDS
        )

        if should_refresh_model:
            _model_last_attempt_at = now
            pm_result, kalshi_result, bars_result, fee_result = await asyncio.gather(
                pm_task,
                kalshi_task,
                fetch_model_bars(session),
                fetch_kalshi_fee_config(session),
                return_exceptions=True,
            )
        else:
            pm_result, kalshi_result, fee_result = await asyncio.gather(
                pm_task,
                kalshi_task,
                fetch_kalshi_fee_config(session),
                return_exceptions=True,
            )
            bars_result = None

    if isinstance(pm_result, Exception):
        polymarket = []
        errors["polymarket"] = str(pm_result)
    else:
        polymarket = pm_result

    if isinstance(kalshi_result, Exception):
        kalshi = []
        errors["kalshi"] = str(kalshi_result)
    else:
        kalshi = kalshi_result

    # Refresh the model state only on schedule. A failed refresh does not erase
    # the last successful state.
    if should_refresh_model and bars_result is not None:
        if isinstance(bars_result, Exception):
            errors["model"] = str(bars_result)
        else:
            bars, price_source, bar_interval_seconds = bars_result
            try:
                state = compute_model_state(
                    bars,
                    bar_interval_seconds,
                )
                _model_cache = {
                    "state": state,
                    "price_source": price_source,
                }
                _model_cache_updated_at = now
            except Exception as exc:
                errors["model"] = str(exc)

    if isinstance(fee_result, Exception):
        fee_config = {
            "multiplier": Decimal("1"),
            "source": "standard Kalshi fee schedule fallback",
        }
        errors["fee"] = str(fee_result)
    else:
        fee_config = fee_result

    live_btc = live_btc_snapshot(now)

    model_payload: dict[str, Any] | None = None
    cache_age_seconds: float | None = None

    if _model_cache is not None and _model_cache_updated_at is not None:
        cache_age_seconds = max(
            (now - _model_cache_updated_at).total_seconds(),
            0,
        )

        if cache_age_seconds <= MODEL_MAX_STALE_SECONDS:
            state = _model_cache["state"]
            price_source = _model_cache["price_source"]

            model_payload = {
                "current_price": (
                    round(float(live_btc["price"]), 2)
                    if live_btc is not None
                    else round(float(state["current_price"]), 2)
                ),
                "mean_lr": float(state["mean_lr"]),
                "vol_lr": float(state["vol_lr"]),
                "bars": int(state["bars"]),
                "price_source": price_source,
                "bar_interval_s": float(
                    state["bar_interval_seconds"]
                ),
                "mean_window_s": BEST_PARAMS["mean_window"],
                "vol_window_s": BEST_PARAMS["vol_window"],
                "tail_df": BEST_PARAMS["tail_df"],
                "min_net_edge": MIN_NET_EDGE,
                "cache_age_seconds": round(
                    cache_age_seconds,
                    1,
                ),
                "is_cached": cache_age_seconds > MODEL_REFRESH_SECONDS,
                "live_btc_age_seconds": (
                    round(float(live_btc["age_seconds"]), 3)
                    if live_btc is not None else None
                ),
                "live_btc_source": (
                    live_btc["source"] if live_btc is not None else None
                ),
                "fee_multiplier": float(fee_config["multiplier"]),
                "fee_source": fee_config["source"],
                "fee_contracts": ORDER_CONTRACTS,
            }

            kalshi = [
                add_model_decision(
                    row,
                    state,
                    live_btc=live_btc,
                    fee_config=fee_config,
                    now=now,
                )
                for row in kalshi
            ]
            polymarket = [
                add_polymarket_model_decision(
                    row,
                    state,
                    live_btc=live_btc,
                    now=now,
                )
                for row in polymarket
            ]
        else:
            errors["model"] = (
                errors["model"]
                or "Cached model state is too old"
            )

    # Do not show a full red failure banner for a temporary model-refresh error
    # when a valid cached model is still being used.
    model_warning = errors["model"]
    if model_payload is not None:
        errors["model"] = None

    return {
        "status": "ok" if polymarket or kalshi else "no_markets",
        "version": VERSION,
        "scanned_at": iso_z(now),
        "model": model_payload,
        "model_warning": model_warning,
        "polymarket": polymarket,
        "kalshi": kalshi,
        "errors": errors,
    }


async def scan_loop(count: int, interval: float) -> None:
    global _latest

    while True:
        try:
            _latest = await scan_once(count)
        except Exception as exc:
            _latest = {
                "status": "error",
                "version": VERSION,
                "scanned_at": iso_z(datetime.now(UTC)),
                "polymarket": [],
                "kalshi": [],
                "errors": {"scanner": repr(exc)},
            }

        await asyncio.sleep(interval)



async def run_background(count: int, interval: float) -> None:
    await asyncio.gather(
        kraken_live_ticker_listener(),
        scan_loop(count, interval),
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_: Any) -> None:
        pass

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]

        if path == "/data":
            body = json.dumps(_latest).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path in ("/", "/index.html"):
            if not HTML_PATH.exists():
                self.send_response(500)
                self.end_headers()
                self.wfile.write(
                    f"Missing {HTML_PATH.name}".encode("utf-8")
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(HTML_PATH.read_bytes())
            return

        self.send_response(404)
        self.end_headers()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.json:
        try:
            print(json.dumps(asyncio.run(scan_once(args.count)), indent=2))
        except KeyboardInterrupt:
            print("\n[btc odds scout] cancelled")
        return

    Thread(
        target=lambda: ThreadingHTTPServer(
            ("", args.port),
            Handler,
        ).serve_forever(),
        daemon=True,
    ).start()

    Thread(
        target=lambda: asyncio.run(
            run_background(args.count, args.interval)
        ),
        daemon=True,
    ).start()

    url = f"http://localhost:{args.port}"
    print(f"[btc odds scout] version {VERSION}")
    print(f"[btc odds scout] {url}")
    print(f"[btc odds scout] raw data: {url}/data")
    print("[btc odds scout] press Ctrl+C to stop")

    webbrowser.open(url)

    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[btc odds scout] stopped")


if __name__ == "__main__":
    main()
