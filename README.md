# Polymarket 5m BTC Data Pipeline

Research data pipeline for Polymarket 5-minute Bitcoin up/down markets.

## Scope

- Contract metadata: Polymarket Gamma API.
- Contract quotes/trades: PMXT v2 hourly Parquet archive.
- BTC reference bars: Binance BTCUSDT 1-second klines.
- Permanent storage: normalized Parquet, source manifests, small raw Gamma JSON.
- Temporary storage: full PMXT hourly Parquet files in `data/tmp/pmxt/`.

## First Smoke Run

```bash
python scripts/discover_contracts.py --start 2026-04-13T19:00:00Z --end 2026-04-13T20:00:00Z --force
python scripts/fetch_binance_rest.py --start 2026-04-13T18:55:00Z --end 2026-04-13T20:00:00Z --force
python scripts/extract_pmxt_history.py --start 2026-04-13T19:00:00Z --end 2026-04-13T20:00:00Z --workers 1 --force-hour
python scripts/validate_backfill.py --start 2026-04-13T19:00:00Z --end 2026-04-13T20:00:00Z
```
