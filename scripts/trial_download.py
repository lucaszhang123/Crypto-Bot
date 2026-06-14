#!/usr/bin/env python3
"""Narrow trial downloader for Polymarket 5-minute BTC research data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
NORMALIZED_DIR = PROJECT_DIR / "data" / "normalized"
CATALOG_DIR = PROJECT_DIR / "data" / "catalog"
REPORT_PATH = CATALOG_DIR / "trial_download_report.md"

TRIAL_START = datetime(2026, 3, 1, 0, 0, 0, tzinfo=UTC)
TRIAL_END = datetime(2026, 3, 1, 0, 10, 0, tzinfo=UTC)
BTC_LOOKBACK_SECONDS = 300
EXPECTED_SLUGS = [
    f"btc-updown-5m-{int(TRIAL_START.timestamp())}",
    f"btc-updown-5m-{int((TRIAL_START + timedelta(minutes=5)).timestamp())}",
]


def iso_z(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def ms(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_") or "empty"


def load_env() -> dict[str, str]:
    load_dotenv(PROJECT_DIR / ".env")
    return {
        "PMXT_API_KEY": os.environ.get("PMXT_API_KEY", ""),
        "PMXT_SQL_ENABLED": os.environ.get("PMXT_SQL_ENABLED", "false"),
    }


def ensure_dirs() -> None:
    for path in [RAW_DIR, NORMALIZED_DIR, CATALOG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def request_json(
    session: requests.Session,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    response = session.request(
        method,
        url,
        params=params,
        json=json_body,
        headers=headers,
        timeout=timeout,
    )
    payload_text = response.text
    try:
        payload = response.json()
    except ValueError:
        payload = {"raw_text": payload_text}
    return {
        "request": {
            "method": method,
            "url": url,
            "params": params or {},
            "json": json_body or {},
            "headers": sorted((headers or {}).keys()),
        },
        "response": {
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "json": payload,
        },
        "fetched_at": iso_z(datetime.now(UTC)),
    }


def write_json(path: Path, payload: Any, *, force: bool) -> bool:
    if path.exists() and not force:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return True


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def output_path(source: str, name: str, params: dict[str, Any], suffix: str = ".json") -> Path:
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return RAW_DIR / source / f"{name}_{digest}{suffix}"


def fetch_binance(session: requests.Session, *, force: bool) -> dict[str, Any]:
    start = TRIAL_START - timedelta(seconds=BTC_LOOKBACK_SECONDS)
    params = {
        "symbol": "BTCUSDT",
        "interval": "1s",
        "startTime": ms(start),
        "endTime": ms(TRIAL_END),
        "limit": 1000,
    }
    raw_path = output_path("binance/klines", "btcusdt_1s_trial", params)
    if raw_path.exists() and not force:
        raw = load_json(raw_path)
        print(f"[skip] Binance raw exists: {raw_path}")
    else:
        print(f"[fetch] Binance BTCUSDT 1s {iso_z(start)} -> {iso_z(TRIAL_END)}")
        raw = request_json(
            session,
            "GET",
            "https://api.binance.com/api/v3/klines",
            params=params,
        )
        write_json(raw_path, raw, force=True)
    data = raw["response"]["json"]
    rows = data if isinstance(data, list) else []
    df = pd.DataFrame(
        rows,
        columns=[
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
        ],
    )
    parquet_path = NORMALIZED_DIR / "btc_bars_1s" / "trial_2026-03-01_0000_0010.parquet"
    if len(df) and (not parquet_path.exists() or force):
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        numeric_cols = ["open", "high", "low", "close", "volume"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df.to_parquet(parquet_path, index=False)
    return {
        "raw_path": str(raw_path.relative_to(PROJECT_DIR)),
        "parquet_path": str(parquet_path.relative_to(PROJECT_DIR)) if parquet_path.exists() else None,
        "status_code": raw["response"]["status_code"],
        "rows": len(df),
        "start": iso_z(start),
        "end": iso_z(TRIAL_END),
    }


def fetch_gamma_candidates(session: requests.Session, *, force: bool) -> dict[str, Any]:
    requests_to_make = [
        *[
            (
                f"event_slug_{expected_slug}",
                f"https://gamma-api.polymarket.com/events/slug/{expected_slug}",
                {},
            )
            for expected_slug in EXPECTED_SLUGS
        ],
        *[
            (
                f"market_slug_{expected_slug}",
                f"https://gamma-api.polymarket.com/markets/slug/{expected_slug}",
                {},
            )
            for expected_slug in EXPECTED_SLUGS
        ],
        (
            "public_search_bitcoin",
            "https://gamma-api.polymarket.com/public-search",
            {"q": "bitcoin", "limit_per_type": 100, "page": 1, "events_status": "all"},
        ),
        (
            "public_search_btc",
            "https://gamma-api.polymarket.com/public-search",
            {"q": "btc", "limit_per_type": 100, "page": 1, "events_status": "all"},
        ),
        (
            "events_btc_closed",
            "https://gamma-api.polymarket.com/events",
            {"limit": 200, "offset": 0, "closed": "true", "q": "bitcoin"},
        ),
        (
            "events_btc_all",
            "https://gamma-api.polymarket.com/events",
            {"limit": 200, "offset": 0, "q": "bitcoin"},
        ),
        (
            "markets_btc_closed",
            "https://gamma-api.polymarket.com/markets",
            {"limit": 200, "offset": 0, "closed": "true", "q": "bitcoin"},
        ),
        (
            "markets_btc_all",
            "https://gamma-api.polymarket.com/markets",
            {"limit": 200, "offset": 0, "q": "bitcoin"},
        ),
    ]
    result: dict[str, Any] = {"raw_paths": [], "status_codes": {}, "candidate_count": 0, "candidates": []}
    for name, url, params in requests_to_make:
        raw_path = output_path("gamma/candidates", name, params)
        if raw_path.exists() and not force:
            raw = load_json(raw_path)
            print(f"[skip] Gamma raw exists: {raw_path}")
        else:
            print(f"[fetch] Gamma {name}")
            raw = request_json(session, "GET", url, params=params)
            write_json(raw_path, raw, force=True)
        payload = raw["response"]["json"]
        items = payload_items(payload)
        result["raw_paths"].append(str(raw_path.relative_to(PROJECT_DIR)))
        result["status_codes"][name] = raw["response"]["status_code"]
        for item in items:
            if mentions_trial_btc(item):
                result["candidates"].append(item)
    result["candidate_count"] = len(result["candidates"])
    return result


def fetch_pmxt_markets(session: requests.Session, env: dict[str, str], *, force: bool) -> dict[str, Any]:
    request_specs = [("bitcoin_all", {"query": "bitcoin", "limit": 100, "status": "all"})]
    request_specs.extend((f"slug_{expected_slug}", {"slug": expected_slug, "limit": 10, "status": "all"}) for expected_slug in EXPECTED_SLUGS)
    headers = {"Content-Type": "application/json"}
    if env["PMXT_API_KEY"]:
        headers["Authorization"] = f"Bearer {env['PMXT_API_KEY']}"
    markets: list[dict[str, Any]] = []
    status_codes: dict[str, int] = {}
    raw_paths: list[str] = []
    for name, params in request_specs:
        raw_path = output_path("pmxt/fetchMarkets", name, params)
        if raw_path.exists() and not force:
            raw = load_json(raw_path)
            print(f"[skip] PMXT fetchMarkets raw exists: {raw_path}")
        else:
            print(f"[fetch] PMXT fetchMarkets {name}")
            raw = request_json(
                session,
                "GET",
                "https://api.pmxt.dev/api/polymarket/fetchMarkets",
                params=params,
                headers=headers,
            )
            if raw["response"]["status_code"] >= 400:
                raw = request_json(
                    session,
                    "POST",
                    "https://api.pmxt.dev/api/polymarket/fetchMarkets",
                    json_body={"args": [params]},
                    headers=headers,
                )
            write_json(raw_path, raw, force=True)
        payload = raw["response"]["json"]
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        markets.extend([row for row in rows if isinstance(row, dict)])
        status_codes[name] = raw["response"]["status_code"]
        raw_paths.append(str(raw_path.relative_to(PROJECT_DIR)))
    candidates = [market for market in markets if mentions_trial_btc(market)]
    return {
        "raw_path": raw_paths[0] if raw_paths else None,
        "raw_paths": raw_paths,
        "status_codes": status_codes,
        "market_count": len(markets),
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def payload_items(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    if isinstance(payload.get("data"), list):
        return payload["data"]
    items: list[Any] = []
    for key in ["events", "markets", "series"]:
        values = payload.get(key)
        if isinstance(values, list):
            items.extend(values)
    return items


def text_blob(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str).lower()
    except TypeError:
        return str(value).lower()


def mentions_trial_btc(value: Any) -> bool:
    blob = text_blob(value)
    has_btc = any(term in blob for term in ["bitcoin", "btc"])
    has_5m = any(term in blob for term in ["5m", "5 minute", "5-minute", "5 min"])
    has_trial_date = any(term in blob for term in ["2026-03-01", "march 1", "mar 1"])
    has_expected_slug = any(expected_slug in blob for expected_slug in EXPECTED_SLUGS)
    return has_btc and (has_5m or has_trial_date or has_expected_slug)


def flatten_gamma_markets(items: list[Any]) -> list[dict[str, Any]]:
    markets: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            nested = item.get("markets")
            if isinstance(nested, list):
                markets.extend([m for m in nested if isinstance(m, dict)])
            else:
                markets.append(item)
    return markets


def parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, str):
        candidate = value.replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(candidate).astimezone(UTC)
        except ValueError:
            return None
    return None


def find_exact_trial_markets(gamma_items: list[Any], pmxt_items: list[Any]) -> dict[str, Any]:
    gamma_markets = flatten_gamma_markets(gamma_items)
    exact_gamma: list[dict[str, Any]] = []
    gamma_seen: set[str] = set()
    for market in gamma_markets:
        key = str(market.get("conditionId") or market.get("slug") or market.get("id") or "")
        if market.get("slug") in EXPECTED_SLUGS:
            if key not in gamma_seen:
                exact_gamma.append(market)
                gamma_seen.add(key)
            continue
        starts = [market.get(k) for k in ["startDate", "startDateIso", "eventStartTime", "gameStartTime"]]
        ends = [market.get(k) for k in ["endDate", "endDateIso", "umaEndDate", "umaEndDateIso"]]
        parsed_starts = [parse_dt(v) for v in starts]
        parsed_ends = [parse_dt(v) for v in ends]
        has_target_start = any(v in [TRIAL_START, TRIAL_START + timedelta(minutes=5)] for v in parsed_starts if v)
        has_target_end = any(v in [TRIAL_START + timedelta(minutes=5), TRIAL_END] for v in parsed_ends if v)
        if mentions_trial_btc(market) and (has_target_start or has_target_end):
            if key not in gamma_seen:
                exact_gamma.append(market)
                gamma_seen.add(key)

    gamma_by_slug: dict[str, dict[str, Any]] = {}
    for market in exact_gamma:
        market_slug = market.get("slug")
        if market_slug not in EXPECTED_SLUGS:
            continue
        existing = gamma_by_slug.get(market_slug)
        if existing is None or (not existing.get("clobTokenIds") and market.get("clobTokenIds")):
            gamma_by_slug[market_slug] = market
    exact_gamma = [gamma_by_slug[expected_slug] for expected_slug in EXPECTED_SLUGS if expected_slug in gamma_by_slug]

    exact_pmxt: list[dict[str, Any]] = []
    pmxt_seen: set[str] = set()
    for market in pmxt_items:
        key = str(market.get("contractAddress") or market.get("marketId") or market.get("slug") or market.get("id") or "")
        if market.get("slug") in EXPECTED_SLUGS:
            if key not in pmxt_seen:
                exact_pmxt.append(market)
                pmxt_seen.add(key)
            continue
        resolution = parse_dt(market.get("resolutionDate"))
        if mentions_trial_btc(market) and resolution in [TRIAL_START + timedelta(minutes=5), TRIAL_END]:
            if key not in pmxt_seen:
                exact_pmxt.append(market)
                pmxt_seen.add(key)

    return {
        "gamma_exact_count": len(exact_gamma),
        "pmxt_exact_count": len(exact_pmxt),
        "gamma_exact": exact_gamma,
        "pmxt_exact": exact_pmxt,
        "ambiguous": len(exact_gamma) != 2 and len(exact_pmxt) != 2,
    }


def extract_outcome_ids(markets: list[dict[str, Any]]) -> list[dict[str, str]]:
    outcome_refs: list[dict[str, str]] = []
    for market in markets:
        market_id = str(market.get("marketId") or market.get("id") or "")
        for key in ["yes", "no", "up", "down"]:
            outcome = market.get(key)
            if isinstance(outcome, dict) and outcome.get("outcomeId"):
                outcome_refs.append(
                    {
                        "market_id": market_id,
                        "label": str(outcome.get("label") or key),
                        "outcome_id": str(outcome["outcomeId"]),
                    }
                )
        clob_token_ids = market.get("clobTokenIds")
        if isinstance(clob_token_ids, str):
            try:
                parsed = json.loads(clob_token_ids)
            except json.JSONDecodeError:
                parsed = []
            labels = ["Up", "Down"]
            for idx, outcome_id in enumerate(parsed):
                outcome_refs.append(
                    {
                        "market_id": market_id,
                        "label": labels[idx] if idx < len(labels) else f"Outcome {idx + 1}",
                        "outcome_id": str(outcome_id),
                    }
                )
    return outcome_refs


def fetch_pmxt_ohlcv(
    session: requests.Session,
    env: dict[str, str],
    outcome_refs: list[dict[str, str]],
    *,
    force: bool,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if env["PMXT_API_KEY"]:
        headers["Authorization"] = f"Bearer {env['PMXT_API_KEY']}"
    results = []
    for ref in outcome_refs:
        params = {
            "outcomeId": ref["outcome_id"],
            "resolution": "1s",
            "start": iso_z(TRIAL_START),
            "end": iso_z(TRIAL_END),
            "limit": 1000,
        }
        raw_path = output_path("pmxt/fetchOHLCV", f"ohlcv_{slug(ref['label'])}_{ref['outcome_id']}", params)
        if raw_path.exists() and not force:
            raw = load_json(raw_path)
            print(f"[skip] PMXT OHLCV raw exists: {raw_path}")
        else:
            print(f"[fetch] PMXT OHLCV {ref['label']} {ref['outcome_id']}")
            raw = request_json(
                session,
                "GET",
                "https://api.pmxt.dev/api/polymarket/fetchOHLCV",
                params=params,
                headers=headers,
            )
            if raw["response"]["status_code"] >= 400:
                raw = request_json(
                    session,
                    "POST",
                    "https://api.pmxt.dev/api/polymarket/fetchOHLCV",
                    json_body={"args": [params]},
                    headers=headers,
                )
            write_json(raw_path, raw, force=True)
        payload = raw["response"]["json"]
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        results.append(
            {
                **ref,
                "raw_path": str(raw_path.relative_to(PROJECT_DIR)),
                "status_code": raw["response"]["status_code"],
                "rows": len(rows),
                "fields": sorted(rows[0].keys()) if rows and isinstance(rows[0], dict) else [],
            }
        )
    return {"outcomes_requested": len(outcome_refs), "results": results}


def normalize_contracts(markets: list[dict[str, Any]], *, force: bool) -> str | None:
    if not markets:
        return None
    rows = []
    for market in markets:
        rows.append(
            {
                "id": market.get("id"),
                "condition_id": market.get("conditionId"),
                "slug": market.get("slug"),
                "question": market.get("question") or market.get("title"),
                "resolution_source": market.get("resolutionSource"),
                "start_date": market.get("startDate") or market.get("startDateIso"),
                "end_date": market.get("endDate") or market.get("endDateIso"),
                "clob_token_ids": market.get("clobTokenIds"),
                "outcomes": market.get("outcomes"),
                "raw_provenance": "gamma_slug",
            }
        )
    df = pd.DataFrame(rows)
    path = NORMALIZED_DIR / "contracts_5m_btc" / "trial_2026-03-01_0000_0010.parquet"
    if path.exists() and not force:
        return str(path.relative_to(PROJECT_DIR))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return str(path.relative_to(PROJECT_DIR))


def estimate_backfill(binance_trial_rows: int, quote_rows_per_10m: int) -> dict[str, Any]:
    today = datetime.now(UTC)
    days = max((today - datetime(2026, 3, 1, tzinfo=UTC)).days + 1, 1)
    seconds = days * 86_400
    contracts = days * 24 * 12
    binance_rows = seconds
    quote_rows = contracts * 300 * 2
    assumed_binance_bytes_per_row = 180
    assumed_quote_bytes_per_row = 220
    parquet_factor = 0.35
    raw_factor = 1.8
    return {
        "days": days,
        "estimated_contracts": contracts,
        "estimated_binance_rows": binance_rows,
        "estimated_quote_rows_midpoint": quote_rows,
        "estimated_raw_gb": round(
            (binance_rows * assumed_binance_bytes_per_row + quote_rows * assumed_quote_bytes_per_row) * raw_factor / 1e9,
            3,
        ),
        "estimated_parquet_gb": round(
            (binance_rows * assumed_binance_bytes_per_row + quote_rows * assumed_quote_bytes_per_row) * parquet_factor / 1e9,
            3,
        ),
        "trial_binance_rows": binance_trial_rows,
        "trial_quote_rows": quote_rows_per_10m,
        "estimated_binance_requests": (binance_rows + 999) // 1000,
        "estimated_pmxt_outcome_requests": contracts * 2,
        "sequential_time_low_hours": round(((binance_rows + 999) // 1000 * 0.25 + contracts * 2 * 0.25) / 3600, 2),
        "sequential_time_high_hours": round(((binance_rows + 999) // 1000 * 1.0 + contracts * 2 * 1.0) / 3600, 2),
    }


def write_report(report: dict[str, Any]) -> None:
    lines = [
        "# Trial Download Report",
        "",
        f"Generated: `{iso_z(datetime.now(UTC))}`",
        "",
        "## Scope",
        "",
        f"- Trial window: `{iso_z(TRIAL_START)}` through `{iso_z(TRIAL_END)}`",
        f"- Binance lookback start: `{iso_z(TRIAL_START - timedelta(seconds=BTC_LOOKBACK_SECONDS))}`",
        f"- Exact market ambiguity stop triggered: `{report['market_match']['ambiguous']}`",
        "",
        "## Results",
        "",
        f"- Binance rows: `{report['binance']['rows']}`",
        f"- Gamma candidate count: `{report['gamma']['candidate_count']}`",
        f"- PMXT candidate count: `{report['pmxt_markets']['candidate_count']}`",
        f"- Gamma exact count: `{report['market_match']['gamma_exact_count']}`",
        f"- PMXT exact count: `{report['market_match']['pmxt_exact_count']}`",
        f"- Ambiguous market match: `{report['market_match']['ambiguous']}`",
        f"- Normalized contracts: `{report.get('contracts_parquet')}`",
        "",
        "## PMXT Historical Price Gap",
        "",
    ]
    pmxt_ohlcv = report.get("pmxt_ohlcv")
    if pmxt_ohlcv:
        rows = sum(item["rows"] for item in pmxt_ohlcv["results"])
        lines.append(f"- PMXT OHLCV outcome requests: `{pmxt_ohlcv['outcomes_requested']}`")
        lines.append(f"- PMXT OHLCV rows: `{rows}`")
        fields = sorted({field for item in pmxt_ohlcv["results"] for field in item["fields"]})
        lines.append(f"- PMXT OHLCV fields: `{fields}`")
        if "best_bid" not in fields or "best_ask" not in fields:
            lines.append("- Gap: PMXT OHLCV did not expose best bid and best ask fields for canonical midpoint construction.")
        if any("timestamp" in item["fields"] for item in pmxt_ohlcv["results"]):
            lines.append("- Gap: PMXT OHLCV returned `timestamp` as a field, but the trial responses contained `null` timestamps.")
    else:
        lines.append("- PMXT OHLCV was not attempted because exact market matching was ambiguous.")
    lines.extend(
        [
            "",
            "## Extrapolated Backfill Estimate",
            "",
            f"- Days from March 1 through today: `{report['estimate']['days']}`",
            f"- Estimated 5-minute contracts: `{report['estimate']['estimated_contracts']}`",
            f"- Estimated Binance rows: `{report['estimate']['estimated_binance_rows']}`",
            f"- Estimated contract quote rows: `{report['estimate']['estimated_quote_rows_midpoint']}`",
            f"- Estimated raw storage: `{report['estimate']['estimated_raw_gb']} GB`",
            f"- Estimated normalized Parquet storage: `{report['estimate']['estimated_parquet_gb']} GB`",
            f"- Estimated Binance requests: `{report['estimate']['estimated_binance_requests']}`",
            f"- Estimated PMXT outcome requests: `{report['estimate']['estimated_pmxt_outcome_requests']}`",
            f"- Sequential request-time estimate: `{report['estimate']['sequential_time_low_hours']} - {report['estimate']['sequential_time_high_hours']} hours` before retries and normalization overhead",
            "",
            "## Raw Outputs",
            "",
            f"- Binance: `{report['binance']['raw_path']}`",
            f"- PMXT markets: `{report['pmxt_markets']['raw_path']}`",
        ]
    )
    for path in report["gamma"]["raw_paths"]:
        lines.append(f"- Gamma: `{path}`")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="refetch and overwrite existing trial outputs")
    args = parser.parse_args()

    ensure_dirs()
    env = load_env()
    session = requests.Session()
    started = time.time()

    print("[start] Trial data download")
    binance = fetch_binance(session, force=args.force)
    gamma = fetch_gamma_candidates(session, force=args.force)
    pmxt_markets = fetch_pmxt_markets(session, env, force=args.force)
    market_match = find_exact_trial_markets(gamma["candidates"], pmxt_markets["candidates"])

    pmxt_ohlcv = None
    exact_markets = market_match["pmxt_exact"] or market_match["gamma_exact"]
    if not market_match["ambiguous"]:
        outcome_refs = extract_outcome_ids(exact_markets)
        pmxt_ohlcv = fetch_pmxt_ohlcv(session, env, outcome_refs, force=args.force)
    else:
        print("[stop] Exact market matching is ambiguous; PMXT OHLCV not attempted.")

    quote_rows = 0
    if pmxt_ohlcv:
        quote_rows = sum(item["rows"] for item in pmxt_ohlcv["results"])
    report = {
        "binance": binance,
        "gamma": {k: v for k, v in gamma.items() if k != "candidates"},
        "pmxt_markets": {k: v for k, v in pmxt_markets.items() if k != "candidates"},
        "market_match": {k: v for k, v in market_match.items() if k not in ["gamma_exact", "pmxt_exact"]},
        "pmxt_ohlcv": pmxt_ohlcv,
        "contracts_parquet": normalize_contracts(market_match["gamma_exact"], force=args.force),
        "estimate": estimate_backfill(binance["rows"], quote_rows),
        "elapsed_seconds": round(time.time() - started, 2),
    }
    report_path = CATALOG_DIR / "trial_download_report.json"
    write_json(report_path, report, force=True)
    write_report(report)
    print(f"[done] report: {REPORT_PATH}")
    print(json.dumps({k: report[k] for k in ["binance", "market_match", "estimate", "elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
