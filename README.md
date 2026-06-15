# Polymarket 5m BTC Data Pipeline

Research-first data pipeline for studying mispricing in Polymarket 5-minute Bitcoin up/down markets.

This repository is the active project folder inside the larger prediction-market research workspace. It is meant to be understandable on its own for external review: the code discovers Polymarket BTC 5-minute contracts, archives and normalizes market data, joins BTC reference prices, validates the local archive, and supports a GBM baseline research notebook.

## Current Scope

- Market family: Polymarket 5-minute BTC up/down contracts.
- Contract metadata source: Polymarket Gamma API.
- Historical contract quote/trade source: PMXT public hourly Parquet archive.
- BTC reference source: Binance `BTCUSDT` 1-second klines.
- Storage format: local Parquet datasets plus small JSON/Markdown reports.
- Research model: GBM baseline with rolling-return calibration and walk-forward evaluation.
- Out of scope: live trading, authenticated trading APIs, dashboards, and non-BTC markets.

## Repository Layout

```text
.
|-- README.md
|-- requirements.txt
|-- data/
|   |-- raw/          # raw API responses and source probes
|   |-- normalized/   # canonical Parquet datasets used by research code
|   |-- catalog/      # validation, manifest, and backfill reports
|   |-- features/     # cached feature panels
|   `-- tmp/          # temporary PMXT downloads; should be empty after validation
|-- notebooks/
|   `-- gbm_research.ipynb
|-- scripts/
|   |-- discover_contracts.py
|   |-- fetch_binance_rest.py
|   |-- extract_pmxt_history.py
|   |-- run_backfill.py
|   |-- validate_backfill.py
|   |-- gbm_research.py
|   |-- storage.py
|   |-- http_utils.py
|   |-- pmxt_utils.py
|   `-- time_utils.py
|-- tests/
`-- results/
    `-- gbm_research/
```

## Data Products

The normalized archive is written under `data/normalized/`:

- `contracts_5m_btc/`: contract identifiers, slugs, token IDs, start/end timestamps, questions, reference fields, resolution labels when available, and raw Gamma provenance.
- `btc_bars_1s/`: Binance `BTCUSDT` one-second bars partitioned by date.
- `contract_quotes_1s/`: one-second contract quote panel reconstructed from PMXT events with bid, ask, midpoint, spread, depth, event counts, and source-hour provenance.
- `contract_trades/`: filtered PMXT trade events with condition ID, token ID, outcome, side, price, size, fee bps, and transaction hash.

Supporting reports live under `data/catalog/`:

- `backfill_report.md` and `backfill_report.json`: latest pipeline run summary and row counts.
- `pmxt_source_manifest/manifest.parquet`: status of PMXT source-hour downloads and filtered extraction.
- trial/probe reports used during source discovery.

## Setup

Use Python 3.12 or a compatible Python 3 environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

No API key is required for the current public data workflow. Local secrets, if added later, belong in `.env`; that file is intentionally ignored.

## Backfill Workflow

Run from the repository root:

```bash
python scripts/run_backfill.py \
  --start 2026-04-13T19:00:00Z \
  --end latest \
  --workers 1
```

`run_backfill.py` coordinates:

1. `discover_contracts.py` to fetch and normalize Gamma contract metadata.
2. `fetch_binance_rest.py` to fetch missing Binance 1-second BTC bars.
3. `extract_pmxt_history.py` to download hourly PMXT Parquet files temporarily, filter to active BTC contracts, reconstruct normalized quote/trade tables, and remove temporary source files.
4. `validate_backfill.py` to check required datasets and ensure temporary PMXT source files were cleaned up.

For a small smoke run:

```bash
python scripts/discover_contracts.py --start 2026-04-13T19:00:00Z --end 2026-04-13T20:00:00Z --force
python scripts/fetch_binance_rest.py --start 2026-04-13T18:55:00Z --end 2026-04-13T20:00:00Z --force
python scripts/extract_pmxt_history.py --start 2026-04-13T19:00:00Z --end 2026-04-13T20:00:00Z --workers 1 --force-hour
python scripts/validate_backfill.py --start 2026-04-13T19:00:00Z --end 2026-04-13T20:00:00Z
```

## Research Workflow

The GBM research path uses `scripts/gbm_research.py` as shared library code and `notebooks/gbm_research.ipynb` for the research narrative.

The current model flow:

1. Load normalized contracts, BTC bars, and contract quotes.
2. Build or reuse `data/features/research_feature_panel.parquet`.
3. Calculate rolling BTC log-return mean and volatility features.
4. Estimate up/down probabilities with a Student-t GBM variant.
5. Choose parameters with walk-forward calibration.
6. Evaluate probability calibration and simulated trade outcomes.
7. Save run artifacts to `results/gbm_research/<run_id>/`.

Typical result files:

- `metrics.json`
- `calibration_buckets.csv`
- `predictions.parquet`

## Validation

Run the focused test suite before publishing code changes:

```bash
python -m pytest
```

Run archive validation after data changes:

```bash
python scripts/validate_backfill.py --start 2026-04-13T19:00:00Z --end latest
```

Expected validation behavior:

- contracts and BTC bars must exist;
- BTC bars must not contain duplicate `(symbol, timestamp)` rows;
- quote midpoints must not exist without both bid and ask;
- PMXT source manifest must exist;
- `data/tmp/pmxt/` should not contain leftover hourly source Parquet files.

## Committing Data For External Review

`data/` is ignored by default because the archive can be large. If you intentionally want to publish the local data snapshot, force-add it from this repository root:

```bash
git add -A
git add -f data/
git commit -m "Add Polymarket 5m BTC research snapshot"
git push
```

That command includes files under `polymarket_5m_btc/data/` because this folder is the Git repository root. It does not include files outside this repository. If you want to avoid committing macOS metadata while still force-adding data, remove or exclude `data/.DS_Store` files before staging.

Before committing, inspect the staged set:

```bash
git status --short
git diff --cached --stat
```

## Notes For Reviewers

- All timestamps are UTC.
- Normalized PMXT quote rows are reconstructed from latest known best bid and best ask on one-second boundaries.
- Seconds without valid bid/ask information are left missing rather than filled across unknown gaps.
- Binance labels are a reference-price proxy; Polymarket resolution labels are used only where Gamma metadata gives an unambiguous resolved outcome.
- The project is still research-stage. Backtest outputs are for model evaluation, not production trading.
