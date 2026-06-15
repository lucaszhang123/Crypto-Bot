#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.http_utils import request_json_with_retries
from scripts.storage import atomic_write_json, atomic_write_parquet, normalized_path, project_path, raw_path, read_json
from scripts.time_utils import compact_ts, iso_z, parse_utc, unix_seconds, utc_slug_starts


GAMMA_BASE = "https://gamma-api.polymarket.com"


def generate_slugs(start: datetime, end: datetime) -> Iterator[tuple[str, datetime]]:
    for value in utc_slug_starts(start, end):
        yield f"btc-updown-5m-{unix_seconds(value)}", value


def _jsonish(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _first_present(payload: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    return None


def _resolved_up_from_outcome_prices(outcomes: list[Any], outcome_prices: Any) -> bool | None:
    prices = _jsonish(outcome_prices)
    if not isinstance(prices, list) or len(prices) != len(outcomes):
        return None
    labels = [str(item).strip().lower() for item in outcomes]
    numeric_prices = pd.to_numeric(pd.Series(prices), errors="coerce")
    if numeric_prices.isna().any() or not ((numeric_prices == 0) | (numeric_prices == 1)).all():
        return None
    winners = [labels[index] for index, price in enumerate(numeric_prices) if price == 1]
    if len(winners) != 1:
        return None
    if winners[0] == "up":
        return True
    if winners[0] == "down":
        return False
    return None


def _slug_window(slug: str) -> tuple[str | None, str | None]:
    match = re.fullmatch(r"btc-updown-5m-(\d+)", slug)
    if not match:
        return None, None
    start = datetime.fromtimestamp(int(match.group(1)), tz=UTC)
    end = start + timedelta(minutes=5)
    return iso_z(start), iso_z(end)


def normalize_contract(market: dict[str, Any], raw_gamma_path: str) -> dict[str, Any]:
    outcomes = _jsonish(_first_present(market, ["outcomes", "outcomePrices"]) or [])
    token_ids = _jsonish(_first_present(market, ["clobTokenIds", "clobTokenIDs", "tokenIds"]) or [])
    if not isinstance(outcomes, list) or not isinstance(token_ids, list):
        raise ValueError("Gamma market outcomes/token ids are not lists")
    labels = [str(item).strip().lower() for item in outcomes]
    if "up" not in labels or "down" not in labels:
        raise ValueError("Gamma market does not contain Up and Down outcomes")
    up_index = labels.index("up")
    down_index = labels.index("down")
    if up_index >= len(token_ids) or down_index >= len(token_ids):
        raise ValueError("Gamma token ids do not align with outcomes")

    condition_id = _first_present(market, ["conditionId", "condition_id", "conditionID"])
    slug = _first_present(market, ["slug", "marketSlug"])
    if not condition_id or not slug:
        raise ValueError("Gamma market missing condition id or slug")

    slug_start, slug_end = _slug_window(str(slug))
    return {
        "market_slug": str(slug),
        "condition_id": str(condition_id),
        "yes_token_id": str(token_ids[up_index]),
        "no_token_id": str(token_ids[down_index]),
        "start_ts": slug_start or _first_present(market, ["startDate", "startDateIso", "start_time"]),
        "end_ts": slug_end or _first_present(market, ["endDate", "endDateIso", "end_time"]),
        "question": _first_present(market, ["question", "title"]) or "",
        "reference_price": _first_present(market, ["referencePrice", "reference_price", "strikePrice"]),
        "resolution_source": _first_present(market, ["resolutionSource", "resolution_source"]) or "",
        "polymarket_realized_up": _resolved_up_from_outcome_prices(outcomes, _first_present(market, ["outcomePrices"])),
        "raw_gamma_path": raw_gamma_path,
    }


def _extract_market(payload: Any) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        if "markets" in payload and isinstance(payload["markets"], list) and payload["markets"]:
            return payload["markets"][0]
        if "slug" in payload or "conditionId" in payload:
            return payload
    if isinstance(payload, list) and payload:
        first = payload[0]
        if isinstance(first, dict):
            return first
    return None


def _write_raw(path: Path, payload: dict[str, Any], *, force: bool) -> bool:
    if path.exists() and not force:
        return False
    atomic_write_json(path, payload)
    return True


def _fetch_or_load(session: requests.Session, url: str, path: Path, *, force: bool) -> dict[str, Any]:
    if path.exists() and not force:
        raw = read_json(path)
        return raw
    response = request_json_with_retries(session, "GET", url)
    raw = {
        "request": {"method": "GET", "url": url},
        "response": response,
        "fetched_at": iso_z(datetime.now().astimezone()),
    }
    _write_raw(path, raw, force=True)
    return raw


def discover_contracts(start: datetime, end: datetime, *, force: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    session = requests.Session()
    for slug, _slug_start in generate_slugs(start, end):
        event_path = raw_path() / "gamma" / "events_slug" / f"{slug}.json"
        market_path = raw_path() / "gamma" / "markets_slug" / f"{slug}.json"
        event_url = f"{GAMMA_BASE}/events/slug/{slug}"
        market_url = f"{GAMMA_BASE}/markets/slug/{slug}"
        print(f"[gamma] {slug}")
        try:
            event_raw = _fetch_or_load(session, event_url, event_path, force=force)
            market_raw = _fetch_or_load(session, market_url, market_path, force=force)
        except RuntimeError as exc:
            print(f"[gamma] {slug} failed: {exc}")
            continue

        market = _extract_market(market_raw["response"]["json"]) or _extract_market(event_raw["response"]["json"])
        if not market:
            print(f"[gamma] {slug} not found")
            continue
        try:
            raw_rel = str(market_path.relative_to(project_path()))
            rows.append(normalize_contract(market, raw_gamma_path=raw_rel))
            print(f"[gamma] {slug} normalized")
        except ValueError as exc:
            print(f"[gamma] {slug} skipped: {exc}")

    return pd.DataFrame(rows)


def output_file(start: datetime, end: datetime) -> Path:
    return normalized_path() / "contracts_5m_btc" / f"contracts_{compact_ts(start)}_{compact_ts(end)}.parquet"


def main() -> int:
    parser = argparse.ArgumentParser(description="Discover Polymarket 5-minute BTC contracts via Gamma.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    start = parse_utc(args.start)
    end = parse_utc(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start")
    path = output_file(start, end)
    if path.exists() and not args.force:
        print(f"[skip] contracts already exist: {path}")
        return 0
    frame = discover_contracts(start, end, force=args.force)
    if frame.empty:
        print("[error] no contracts normalized")
        return 1
    atomic_write_parquet(path, frame)
    print(f"[write] {len(frame)} contracts -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
