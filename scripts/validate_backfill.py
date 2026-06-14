#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.storage import catalog_path, normalized_path, tmp_path
from scripts.time_utils import parse_utc


def _read_dataset(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("**/*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)


def midpoint_violations(frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    violations = 0
    for prefix in ["yes", "no"]:
        bid = pd.to_numeric(frame[f"{prefix}_bid"], errors="coerce")
        ask = pd.to_numeric(frame[f"{prefix}_ask"], errors="coerce")
        mid = pd.to_numeric(frame[f"{prefix}_mid"], errors="coerce")
        violations += int((mid.notna() & (bid.isna() | ask.isna())).sum())
    return violations


def validate() -> tuple[int, list[str]]:
    errors: list[str] = []
    contracts = _read_dataset(normalized_path() / "contracts_5m_btc")
    if contracts.empty:
        errors.append("No contracts found")

    btc = _read_dataset(normalized_path() / "btc_bars_1s")
    if btc.empty:
        errors.append("No BTC bars found")
    elif btc.duplicated(["symbol", "timestamp"]).any():
        errors.append("Duplicate BTC bars found")

    quotes = _read_dataset(normalized_path() / "contract_quotes_1s")
    if not quotes.empty:
        violations = midpoint_violations(quotes)
        if violations:
            errors.append(f"Quote midpoint violations: {violations}")

    manifest = catalog_path() / "pmxt_source_manifest" / "manifest.parquet"
    if not manifest.exists():
        errors.append("PMXT manifest not found")

    temp_pmxt = tmp_path() / "pmxt"
    leftovers = list(temp_pmxt.glob("*.parquet")) if temp_pmxt.exists() else []
    if leftovers:
        errors.append(f"Temporary PMXT source files remain: {len(leftovers)}")

    return len(errors), errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate local backfill outputs.")
    parser.add_argument("--start", required=False)
    parser.add_argument("--end", required=False)
    args = parser.parse_args()
    if args.start:
        parse_utc(args.start)
    if args.end and args.end != "latest":
        parse_utc(args.end)
    count, errors = validate()
    if errors:
        for error in errors:
            print(f"[invalid] {error}")
        return 1
    print("[valid] backfill outputs passed validation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
