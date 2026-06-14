#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.pmxt_utils import pmxt_hour_url
from scripts.storage import atomic_write_json, catalog_path, normalized_path
from scripts.time_utils import iso_z, parse_utc
from scripts.validate_backfill import validate


def latest_completed_pmxt_hour() -> datetime:
    session = requests.Session()
    current = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    for _ in range(96):
        try:
            response = session.head(pmxt_hour_url(current), timeout=15)
            if response.status_code == 200:
                return current
        except requests.RequestException:
            pass
        current -= timedelta(hours=1)
    raise RuntimeError("Could not resolve latest completed PMXT hour")


def _run(command: list[str]) -> int:
    print("[run] " + " ".join(command))
    return subprocess.run(command, check=False).returncode


def _dataset_rows(path: Path) -> int:
    files = sorted(path.glob("**/*.parquet"))
    total = 0
    for file in files:
        total += len(pd.read_parquet(file))
    return total


def write_report(start: datetime, end: datetime, elapsed_seconds: float, exit_code: int) -> None:
    contracts = _dataset_rows(normalized_path() / "contracts_5m_btc")
    btc = _dataset_rows(normalized_path() / "btc_bars_1s")
    quotes = _dataset_rows(normalized_path() / "contract_quotes_1s")
    trades = _dataset_rows(normalized_path() / "contract_trades")
    manifest_path = catalog_path() / "pmxt_source_manifest" / "manifest.parquet"
    manifest_summary = "manifest missing"
    if manifest_path.exists():
        manifest = pd.read_parquet(manifest_path)
        manifest_summary = manifest["status"].value_counts().to_string()
    report = f"""# Backfill Report

Generated: `{iso_z(datetime.now(UTC))}`

## Scope

- Start: `{iso_z(start)}`
- End: `{iso_z(end)}`
- Exit code: `{exit_code}`
- Elapsed seconds: `{elapsed_seconds:.1f}`

## Rows

- Contracts: `{contracts}`
- BTC bars: `{btc}`
- Contract quotes: `{quotes}`
- Contract trades: `{trades}`

## PMXT Manifest Status

```text
{manifest_summary}
```
"""
    path = catalog_path() / "backfill_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    atomic_write_json(
        catalog_path() / "backfill_report.json",
        {
            "generated_at": iso_z(datetime.now(UTC)),
            "start": iso_z(start),
            "end": iso_z(end),
            "exit_code": exit_code,
            "elapsed_seconds": elapsed_seconds,
            "rows": {"contracts": contracts, "btc_bars": btc, "contract_quotes": quotes, "contract_trades": trades},
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 5-minute BTC backfill pipeline.")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    start = parse_utc(args.start)
    end = latest_completed_pmxt_hour() if args.end == "latest" else parse_utc(args.end)
    binance_start = start - timedelta(seconds=300)
    started = time.monotonic()
    force_args = ["--force"] if args.force else []
    force_hour_args = ["--force-hour"] if args.force else []
    commands = [
        [sys.executable, "scripts/discover_contracts.py", "--start", iso_z(start), "--end", iso_z(end), *force_args],
        [sys.executable, "scripts/fetch_binance_rest.py", "--start", iso_z(binance_start), "--end", iso_z(end), *force_args],
        [
            sys.executable,
            "scripts/extract_pmxt_history.py",
            "--start",
            iso_z(start),
            "--end",
            iso_z(end),
            "--workers",
            str(args.workers),
            *force_hour_args,
        ],
        [sys.executable, "scripts/validate_backfill.py", "--start", iso_z(start), "--end", iso_z(end)],
    ]
    exit_code = 0
    for command in commands:
        code = _run(command)
        if code != 0:
            exit_code = code
            break
    elapsed = time.monotonic() - started
    write_report(start, end, elapsed, exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
