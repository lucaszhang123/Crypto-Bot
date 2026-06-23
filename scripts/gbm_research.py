from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from scripts.storage import atomic_write_json, atomic_write_parquet, data_path, normalized_path, project_path, read_json
from scripts.time_utils import iso_z


DEFAULT_MEAN_WINDOWS_SECONDS = [3600, 43200, 86400]
DEFAULT_VOL_WINDOWS_SECONDS = [300, 600, 1200, 1800, 10800, 21600]
DEFAULT_LOOKBACK_WINDOWS_SECONDS = sorted(set(DEFAULT_MEAN_WINDOWS_SECONDS + DEFAULT_VOL_WINDOWS_SECONDS))
DEFAULT_TAIL_DF = [3, 5, 8, 12, 30]
DEFAULT_CHECKPOINTS_SECONDS = list(range(300, 0, -1))
DEFAULT_BACKFILL_START = datetime(2026, 4, 13, 19, tzinfo=UTC)
POLYMARKET_CRYPTO_FEE_RATE = 0.07
KALSHI_FEE_PER_CONTRACT = 0.07  # flat taker fee per contract (not price-dependent)
CANONICAL_CONTRACT_COLUMNS = {
    "market_slug",
    "condition_id",
    "yes_token_id",
    "no_token_id",
    "start_ts",
    "end_ts",
}


def format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds_part}s"
    return f"{minutes}m {seconds_part}s"


def _read_parquet_files(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("**/*.parquet"))
    frames = [pd.read_parquet(file) for file in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _read_canonical_contract_file(path: Path) -> pd.DataFrame | None:
    frame = pd.read_parquet(path)
    if not CANONICAL_CONTRACT_COLUMNS.issubset(frame.columns):
        return None
    return frame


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


def _extract_market_payload(payload: Any) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        if "markets" in payload and isinstance(payload["markets"], list) and payload["markets"]:
            return payload["markets"][0]
        if "slug" in payload or "conditionId" in payload:
            return payload
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        return payload[0]
    return None


def _resolved_up_from_gamma_market(market: dict[str, Any]) -> bool | None:
    outcomes = _jsonish(_first_present(market, ["outcomes"]) or [])
    prices = _jsonish(_first_present(market, ["outcomePrices"]) or [])
    if not isinstance(outcomes, list) or not isinstance(prices, list) or len(outcomes) != len(prices):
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


def _polymarket_label_from_raw_gamma(raw_gamma_path: Any) -> bool | None:
    if not isinstance(raw_gamma_path, str) or not raw_gamma_path:
        return None
    path = Path(raw_gamma_path)
    if not path.is_absolute():
        path = project_path() / path
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    market = _extract_market_payload(raw.get("response", {}).get("json"))
    if not market:
        return None
    return _resolved_up_from_gamma_market(market)


def _add_polymarket_resolution_labels(contracts: pd.DataFrame) -> pd.DataFrame:
    output = contracts.copy()
    if "polymarket_realized_up" not in output.columns:
        output["polymarket_realized_up"] = None
    if "raw_gamma_path" not in output.columns:
        return output
    missing = output["polymarket_realized_up"].isna()
    if missing.any():
        output.loc[missing, "polymarket_realized_up"] = output.loc[missing, "raw_gamma_path"].map(_polymarket_label_from_raw_gamma)
    return output


def load_contracts(path: Path | None = None) -> pd.DataFrame:
    contracts_dir = path or normalized_path() / "contracts_5m_btc"
    frames: list[pd.DataFrame] = []
    for file in sorted(contracts_dir.glob("*.parquet")):
        frame = _read_canonical_contract_file(file)
        if frame is not None:
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No canonical contracts found under {contracts_dir}")
    contracts = pd.concat(frames, ignore_index=True)
    contracts = contracts.drop_duplicates("condition_id", keep="last").copy()
    contracts = _add_polymarket_resolution_labels(contracts)
    contracts["start_ts"] = pd.to_datetime(contracts["start_ts"], utc=True)
    contracts["end_ts"] = pd.to_datetime(contracts["end_ts"], utc=True)
    return contracts.sort_values("start_ts").reset_index(drop=True)


def load_btc_bars(path: Path | None = None) -> pd.DataFrame:
    bars_dir = path or normalized_path() / "btc_bars_1s"
    bars = _read_parquet_files(bars_dir)
    if bars.empty:
        raise FileNotFoundError(f"No BTC bars found under {bars_dir}")
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    bars = bars.sort_values("timestamp").drop_duplicates(["symbol", "timestamp"], keep="last").reset_index(drop=True)
    bars["btc_mid"] = (pd.to_numeric(bars["high"], errors="coerce") + pd.to_numeric(bars["low"], errors="coerce")) / 2
    bars["log_return"] = np.log(bars["btc_mid"] / bars["btc_mid"].shift(1))
    return bars


def load_quotes(path: Path | None = None) -> pd.DataFrame:
    quotes_dir = path or normalized_path() / "contract_quotes_1s"
    quotes = _read_parquet_files(quotes_dir)
    if quotes.empty:
        raise FileNotFoundError(f"No contract quotes found under {quotes_dir}")
    quotes["timestamp"] = pd.to_datetime(quotes["timestamp"], utc=True)
    for column in ["yes_mid", "no_mid", "yes_spread", "no_spread"]:
        quotes[column] = pd.to_numeric(quotes[column], errors="coerce")
    return quotes.sort_values(["condition_id", "timestamp"]).reset_index(drop=True)


def chronological_contract_split(
    contracts: pd.DataFrame,
    *,
    calibration_fraction: float = 0.6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if contracts.empty:
        return contracts.copy(), contracts.copy()
    ordered = contracts.copy()
    ordered["start_ts"] = pd.to_datetime(ordered["start_ts"], utc=True)
    ordered = ordered.sort_values("start_ts").reset_index(drop=True)
    split_index = int(len(ordered) * calibration_fraction)
    split_index = min(max(split_index, 1), len(ordered) - 1) if len(ordered) > 1 else len(ordered)
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def walk_forward_contract_splits(
    contracts: pd.DataFrame,
    *,
    train_days: int = 6,
    test_days: int = 1,
    step_days: int = 1,
) -> list[dict[str, Any]]:
    if contracts.empty:
        return []
    ordered = contracts.copy()
    ordered["start_ts"] = pd.to_datetime(ordered["start_ts"], utc=True)
    if "end_ts" in ordered.columns:
        ordered["end_ts"] = pd.to_datetime(ordered["end_ts"], utc=True)
    ordered = ordered.sort_values("start_ts").reset_index(drop=True)
    first_start = ordered["start_ts"].min()
    last_start = ordered["start_ts"].max()
    latest_complete_end = ordered["end_ts"].max() if "end_ts" in ordered.columns else None
    train_start = first_start.floor("D")
    train_delta = pd.Timedelta(days=train_days)
    test_delta = pd.Timedelta(days=test_days)
    step_delta = pd.Timedelta(days=step_days)
    folds: list[dict[str, Any]] = []
    while train_start + train_delta <= last_start:
        train_end = train_start + train_delta
        test_end = train_end + test_delta
        if latest_complete_end is not None and test_end > latest_complete_end:
            break
        calibration_contracts = ordered[(ordered["start_ts"] >= train_start) & (ordered["start_ts"] < train_end)].copy()
        test_contracts = ordered[(ordered["start_ts"] >= train_end) & (ordered["start_ts"] < test_end)].copy()
        if not calibration_contracts.empty and not test_contracts.empty:
            folds.append(
                {
                    "fold": len(folds),
                    "calibration_start": train_start,
                    "calibration_end": train_end,
                    "test_start": train_end,
                    "test_end": test_end,
                    "calibration_contracts": calibration_contracts,
                    "test_contracts": test_contracts,
                }
            )
        train_start += step_delta
    return folds


def student_t_gbm_prob_down(
    current_price: float,
    reference_price: float,
    seconds_to_expiry: float,
    mean_log_return: float,
    vol_log_return: float,
    df: float,
) -> float:
    if (
        current_price <= 0
        or reference_price <= 0
        or seconds_to_expiry <= 0
        or vol_log_return <= 0
        or df <= 0
        or not np.isfinite([current_price, reference_price, seconds_to_expiry, mean_log_return, vol_log_return, df]).all()
    ):
        return float("nan")
    drift = (mean_log_return - 0.5 * vol_log_return**2) * seconds_to_expiry
    scale = vol_log_return * math.sqrt(seconds_to_expiry)
    z_score = (math.log(reference_price / current_price) - drift) / scale
    return float(student_t.cdf(z_score, df))


def add_rolling_features(btc_bars: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    windows = windows or DEFAULT_LOOKBACK_WINDOWS_SECONDS
    bars = btc_bars.copy().sort_values("timestamp").reset_index(drop=True)
    if "log_return" not in bars.columns:
        bars["log_return"] = np.log(bars["btc_mid"] / bars["btc_mid"].shift(1))
    for window in windows:
        min_periods = max(2, min(window, 30))
        bars[f"mean_return_{window}s"] = bars["log_return"].rolling(window, min_periods=min_periods).mean()
        bars[f"vol_return_{window}s"] = bars["log_return"].rolling(window, min_periods=min_periods).std()
    return bars


def latest_complete_utc_end(now: datetime | None = None) -> datetime:
    now = now or datetime.now(UTC)
    now = now.astimezone(UTC)
    return datetime(now.year, now.month, now.day, tzinfo=UTC)


def _max_parquet_timestamp(path: Path, column: str) -> pd.Timestamp | None:
    files = sorted(path.glob("**/*.parquet"))
    if not files:
        return None
    values = []
    for file in files:
        frame = pd.read_parquet(file, columns=[column])
        if frame.empty:
            continue
        timestamps = pd.to_datetime(frame[column], utc=True, errors="coerce").dropna()
        if not timestamps.empty:
            values.append(timestamps.max())
    return max(values) if values else None


def research_data_status(data_root: Path | None = None, *, target_end: datetime | None = None) -> dict[str, Any]:
    data_root = data_root or data_path()
    target_end = target_end or latest_complete_utc_end()
    normalized = data_root / "normalized"
    target_last_second = pd.Timestamp(target_end - timedelta(seconds=1))
    contracts_end = _max_parquet_timestamp(normalized / "contracts_5m_btc", "end_ts")
    btc_end = _max_parquet_timestamp(normalized / "btc_bars_1s", "timestamp")
    quotes_end = _max_parquet_timestamp(normalized / "contract_quotes_1s", "timestamp")
    current = (
        contracts_end is not None
        and btc_end is not None
        and quotes_end is not None
        and contracts_end >= pd.Timestamp(target_end)
        and btc_end >= target_last_second
        and quotes_end >= target_last_second
    )
    return {
        "target_end": target_end,
        "contracts_end": contracts_end,
        "btc_end": btc_end,
        "quotes_end": quotes_end,
        "is_current": bool(current),
    }


def _first_missing_backfill_hour(status: dict[str, Any], default_start: datetime) -> datetime:
    target_end = pd.Timestamp(status["target_end"])
    target_last_second = target_end - pd.Timedelta(seconds=1)
    missing_starts: list[pd.Timestamp] = []

    contracts_end = status.get("contracts_end")
    if contracts_end is None:
        return default_start
    contracts_end = pd.Timestamp(contracts_end)
    if contracts_end < target_end:
        missing_starts.append(contracts_end)

    btc_end = status.get("btc_end")
    if btc_end is None:
        return default_start
    btc_end = pd.Timestamp(btc_end)
    if btc_end < target_last_second:
        missing_starts.append(btc_end + pd.Timedelta(seconds=1))

    quotes_end = status.get("quotes_end")
    if quotes_end is None:
        return default_start
    quotes_end = pd.Timestamp(quotes_end)
    if quotes_end < target_last_second:
        missing_starts.append(quotes_end + pd.Timedelta(seconds=1))

    if not missing_starts:
        return default_start

    backfill_start = min(missing_starts).floor("h").to_pydatetime()
    return max(backfill_start, default_start)


def ensure_research_data_current(
    *,
    data_root: Path | None = None,
    start: datetime = DEFAULT_BACKFILL_START,
    now: datetime | None = None,
    workers: int = 1,
    force: bool = False,
    runner: Callable[[list[str]], int] | None = None,
) -> dict[str, Any]:
    target_end = latest_complete_utc_end(now)
    status = research_data_status(data_root, target_end=target_end)
    if status["is_current"]:
        return {**status, "was_current": True, "backfill_exit_code": None}
    backfill_start = _first_missing_backfill_hour(status, start)
    command = [
        sys.executable,
        "scripts/run_backfill.py",
        "--start",
        iso_z(backfill_start),
        "--end",
        iso_z(target_end),
        "--workers",
        str(workers),
    ]
    if force:
        command.append("--force")
    if runner is None:
        exit_code = subprocess.run(command, cwd=project_path(), check=False).returncode
    else:
        exit_code = runner(command)
    if exit_code != 0:
        raise RuntimeError(f"Backfill failed with exit code {exit_code}")
    return {**status, "was_current": False, "backfill_start": backfill_start, "backfill_exit_code": exit_code}


def _max_timestamp(frame: pd.DataFrame, column: str) -> pd.Timestamp | None:
    if column not in frame.columns or frame.empty:
        return None
    values = pd.to_datetime(frame[column], utc=True, errors="coerce").dropna()
    return values.max() if not values.empty else None


def research_normalization_report(
    contracts: pd.DataFrame,
    btc_bars: pd.DataFrame,
    quotes: pd.DataFrame,
    research_end: pd.Timestamp | datetime,
) -> pd.DataFrame:
    research_end = pd.Timestamp(research_end)
    required_second_end = research_end - pd.Timedelta(seconds=1)
    quote_usable = quotes.dropna(subset=["yes_mid", "no_mid"]) if {"yes_mid", "no_mid"}.issubset(quotes.columns) else pd.DataFrame()
    rows = [
        {
            "dataset": "contracts_5m_btc",
            "rows": len(contracts),
            "required_end": research_end,
            "observed_end": _max_timestamp(contracts, "end_ts"),
            "usable_midpoint_end": pd.NaT,
        },
        {
            "dataset": "btc_bars_1s",
            "rows": len(btc_bars),
            "required_end": required_second_end,
            "observed_end": _max_timestamp(btc_bars, "timestamp"),
            "usable_midpoint_end": pd.NaT,
        },
        {
            "dataset": "contract_quotes_1s",
            "rows": len(quotes),
            "required_end": required_second_end,
            "observed_end": _max_timestamp(quotes, "timestamp"),
            "usable_midpoint_end": _max_timestamp(quote_usable, "timestamp"),
        },
    ]
    report = pd.DataFrame(rows)
    report["is_current"] = report["observed_end"] >= report["required_end"]
    quote_mask = report["dataset"] == "contract_quotes_1s"
    report.loc[quote_mask, "is_current"] = report.loc[quote_mask, "is_current"] & (
        report.loc[quote_mask, "usable_midpoint_end"] >= report.loc[quote_mask, "required_end"]
    )
    return report


def assert_research_normalization_current(
    contracts: pd.DataFrame,
    btc_bars: pd.DataFrame,
    quotes: pd.DataFrame,
    research_end: pd.Timestamp | datetime,
) -> pd.DataFrame:
    report = research_normalization_report(contracts, btc_bars, quotes, research_end)
    stale = report[~report["is_current"]]
    if stale.empty:
        return report
    details = stale[["dataset", "required_end", "observed_end", "usable_midpoint_end"]].to_string(index=False)
    raise ValueError(f"Normalized research data is stale or unusable:\n{details}")


def latest_complete_research_end(
    contracts: pd.DataFrame,
    btc_bars: pd.DataFrame,
    quotes: pd.DataFrame,
    target_end: pd.Timestamp | datetime,
) -> pd.Timestamp:
    target_end = pd.Timestamp(target_end)
    quote_usable = quotes.dropna(subset=["yes_mid", "no_mid"]) if {"yes_mid", "no_mid"}.issubset(quotes.columns) else pd.DataFrame()
    endpoints = [
        _max_timestamp(contracts, "end_ts"),
        _max_timestamp(btc_bars, "timestamp") + pd.Timedelta(seconds=1) if _max_timestamp(btc_bars, "timestamp") is not None else None,
        _max_timestamp(quote_usable, "timestamp") + pd.Timedelta(seconds=1) if _max_timestamp(quote_usable, "timestamp") is not None else None,
        target_end,
    ]
    usable = [endpoint for endpoint in endpoints if endpoint is not None and not pd.isna(endpoint)]
    if len(usable) < len(endpoints):
        raise ValueError("Cannot determine latest complete research end because a required dataset is empty")
    return min(usable)


def build_research_feature_panel(
    contracts: pd.DataFrame,
    btc_bars: pd.DataFrame,
    quotes: pd.DataFrame,
    *,
    checkpoints_seconds: list[int] | None = None,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    checkpoints_seconds = checkpoints_seconds or DEFAULT_CHECKPOINTS_SECONDS
    windows = windows or DEFAULT_LOOKBACK_WINDOWS_SECONDS
    bars = add_rolling_features(btc_bars, windows)
    bars_at_time = bars.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    bars_by_timestamp = bars_at_time.set_index("timestamp", drop=False)
    quote_cols = [
        column
        for column in ["timestamp", "condition_id", "yes_bid", "yes_ask", "yes_mid", "no_bid", "no_ask", "no_mid", "yes_spread", "no_spread"]
        if column in quotes.columns
    ]
    quotes_at_time = quotes[quote_cols].drop_duplicates(["condition_id", "timestamp"], keep="last")

    rows: list[dict[str, Any]] = []
    for contract in contracts.to_dict("records"):
        start_ts = pd.Timestamp(contract["start_ts"])
        end_ts = pd.Timestamp(contract["end_ts"])
        if start_ts not in bars_by_timestamp.index or end_ts not in bars_by_timestamp.index:
            continue
        reference_row = bars_by_timestamp.loc[start_ts]
        expiry_row = bars_by_timestamp.loc[end_ts]
        reference_price = float(reference_row["btc_mid"])
        expiry_price = float(expiry_row["btc_mid"])
        realized_up = bool(expiry_price > reference_price)
        polymarket_realized_up = contract.get("polymarket_realized_up")
        for seconds_to_expiry in checkpoints_seconds:
            prediction_ts = end_ts - pd.Timedelta(seconds=seconds_to_expiry)
            feature_ts = prediction_ts - pd.Timedelta(seconds=1)
            if feature_ts not in bars_by_timestamp.index:
                continue
            bar_row = bars_by_timestamp.loc[feature_ts]
            row = {
                "timestamp": prediction_ts,
                "feature_timestamp": feature_ts,
                "condition_id": contract["condition_id"],
                "market_slug": contract["market_slug"],
                "start_ts": start_ts,
                "end_ts": end_ts,
                "seconds_to_expiry": seconds_to_expiry,
                "current_price": float(bar_row["btc_mid"]),
                "reference_price": reference_price,
                "expiry_price": expiry_price,
                "realized_up": realized_up,
                "realized_up_binance": realized_up,
                "realized_up_polymarket": polymarket_realized_up,
            }
            for window in windows:
                row[f"mean_return_{window}s"] = bar_row[f"mean_return_{window}s"]
                row[f"vol_return_{window}s"] = bar_row[f"vol_return_{window}s"]
            rows.append(row)
    panel = pd.DataFrame(rows)
    if panel.empty:
        return panel
    panel = panel.merge(quotes_at_time, on=["condition_id", "timestamp"], how="left")
    return panel.sort_values(["start_ts", "seconds_to_expiry"], ascending=[True, False]).reset_index(drop=True)


def _frame_signature(frame: pd.DataFrame) -> dict[str, Any]:
    signature: dict[str, Any] = {"rows": int(len(frame)), "columns": sorted(frame.columns.tolist())}
    for column in ["timestamp", "start_ts", "end_ts"]:
        if column in frame.columns and not frame.empty:
            values = pd.to_datetime(frame[column], utc=True, errors="coerce").dropna()
            signature[f"{column}_min"] = str(values.min()) if not values.empty else None
            signature[f"{column}_max"] = str(values.max()) if not values.empty else None
    for column in ["condition_id", "symbol"]:
        if column in frame.columns:
            signature[f"{column}_unique"] = int(frame[column].nunique(dropna=True))
    return signature


def _research_feature_panel_cache_signature(
    contracts: pd.DataFrame,
    btc_bars: pd.DataFrame,
    quotes: pd.DataFrame,
    checkpoints_seconds: list[int],
    windows: list[int],
) -> dict[str, Any]:
    return {
        "version": 2,
        "checkpoints_seconds": checkpoints_seconds,
        "lookback_windows_seconds": windows,
        "contracts": _frame_signature(contracts),
        "btc_bars": _frame_signature(btc_bars),
        "quotes": _frame_signature(quotes),
    }


def cached_research_feature_panel(
    contracts: pd.DataFrame,
    btc_bars: pd.DataFrame,
    quotes: pd.DataFrame,
    *,
    cache_dir: Path | None = None,
    force_rebuild: bool = False,
    checkpoints_seconds: list[int] | None = None,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    checkpoints_seconds = checkpoints_seconds or DEFAULT_CHECKPOINTS_SECONDS
    windows = windows or DEFAULT_LOOKBACK_WINDOWS_SECONDS
    cache_dir = cache_dir or data_path() / "features"
    panel_path = cache_dir / "research_feature_panel.parquet"
    metadata_path = cache_dir / "research_feature_panel.meta.json"
    signature = _research_feature_panel_cache_signature(contracts, btc_bars, quotes, checkpoints_seconds, windows)
    if not force_rebuild and panel_path.exists() and metadata_path.exists():
        metadata = read_json(metadata_path)
        if metadata.get("signature") == signature:
            return pd.read_parquet(panel_path)

    panel = build_research_feature_panel(contracts, btc_bars, quotes, checkpoints_seconds=checkpoints_seconds, windows=windows)
    atomic_write_parquet(panel_path, panel)
    atomic_write_json(metadata_path, {"signature": signature})
    return panel


def predict_with_params(panel: pd.DataFrame, *, mean_window: int, vol_window: int, tail_df: int) -> pd.DataFrame:
    predictions = panel.copy()
    mean_col = f"mean_return_{mean_window}s"
    vol_col = f"vol_return_{vol_window}s"
    current = pd.to_numeric(predictions["current_price"], errors="coerce")
    reference = pd.to_numeric(predictions["reference_price"], errors="coerce")
    seconds = pd.to_numeric(predictions["seconds_to_expiry"], errors="coerce")
    mean = pd.to_numeric(predictions[mean_col], errors="coerce")
    vol = pd.to_numeric(predictions[vol_col], errors="coerce")
    valid = (current > 0) & (reference > 0) & (seconds > 0) & (vol > 0) & np.isfinite(current) & np.isfinite(reference) & np.isfinite(seconds) & np.isfinite(mean) & np.isfinite(vol)
    probs = np.full(len(predictions), np.nan)
    drift = (mean[valid] - 0.5 * vol[valid] ** 2) * seconds[valid]
    scale = vol[valid] * np.sqrt(seconds[valid])
    z_score = (np.log(reference[valid] / current[valid]) - drift) / scale
    probs[valid.to_numpy()] = student_t.cdf(z_score, tail_df)
    predictions["prob_down"] = probs
    predictions["prob_up"] = 1.0 - predictions["prob_down"]
    predictions["mean_window_seconds"] = mean_window
    predictions["vol_window_seconds"] = vol_window
    predictions["tail_df"] = tail_df
    if "yes_ask" in predictions.columns:
        predictions["edge_up"] = predictions["prob_up"] - predictions["yes_ask"]
    if "no_ask" in predictions.columns:
        predictions["edge_down"] = predictions["prob_down"] - predictions["no_ask"]
    return predictions


def compute_probability_metrics(predictions: pd.DataFrame, *, label_col: str = "realized_up") -> dict[str, float | int]:
    frame = predictions[["prob_up", label_col]].copy()
    frame["prob_up"] = pd.to_numeric(frame["prob_up"], errors="coerce").clip(1e-6, 1 - 1e-6)
    frame = frame.dropna()
    if frame.empty:
        return {"count": 0, "brier_score": float("nan"), "log_loss": float("nan")}
    y = frame[label_col].astype(float)
    p = frame["prob_up"]
    brier = float(np.mean((p - y) ** 2))
    log_loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {"count": int(len(frame)), "brier_score": brier, "log_loss": log_loss}


def calibration_buckets(predictions: pd.DataFrame, *, bucket_width: float = 0.02, label_col: str = "realized_up") -> pd.DataFrame:
    frame = predictions[["prob_up", label_col]].copy()
    frame["prob_up"] = pd.to_numeric(frame["prob_up"], errors="coerce")
    frame = frame.dropna()
    if frame.empty:
        return pd.DataFrame(columns=["bucket_left", "bucket_right", "count", "mean_prob_up", "realized_frequency"])
    bins = np.arange(0, 1 + bucket_width, bucket_width)
    frame["bucket"] = pd.cut(frame["prob_up"].clip(0, 1), bins=bins, include_lowest=True, right=False)
    grouped = frame.groupby("bucket", observed=True)
    output = grouped.agg(count=(label_col, "size"), mean_prob_up=("prob_up", "mean"), realized_frequency=(label_col, "mean")).reset_index()
    output["bucket_left"] = output["bucket"].map(lambda value: float(value.left))
    output["bucket_right"] = output["bucket"].map(lambda value: float(value.right))
    return output[["bucket_left", "bucket_right", "count", "mean_prob_up", "realized_frequency"]]


def evaluate_parameter_grid(
    panel: pd.DataFrame,
    *,
    mean_windows: list[int] | None = None,
    vol_windows: list[int] | None = None,
    tail_dfs: list[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    mean_windows = mean_windows or DEFAULT_MEAN_WINDOWS_SECONDS
    vol_windows = vol_windows or DEFAULT_VOL_WINDOWS_SECONDS
    tail_dfs = tail_dfs or DEFAULT_TAIL_DF
    rows: list[dict[str, float | int]] = []
    for mean_window in mean_windows:
        for vol_window in vol_windows:
            for tail_df in tail_dfs:
                predictions = predict_with_params(panel, mean_window=mean_window, vol_window=vol_window, tail_df=tail_df)
                metrics = compute_probability_metrics(predictions)
                rows.append(
                    {
                        "mean_window_seconds": mean_window,
                        "vol_window_seconds": vol_window,
                        "tail_df": tail_df,
                        **metrics,
                    }
                )
    results = pd.DataFrame(rows).sort_values(["brier_score", "log_loss"], na_position="last").reset_index(drop=True)
    best = results.iloc[0]
    params = {
        "mean_window": int(best["mean_window_seconds"]),
        "vol_window": int(best["vol_window_seconds"]),
        "tail_df": int(best["tail_df"]),
    }
    return results, params


def walk_forward_probability_backtest(
    panel: pd.DataFrame,
    *,
    train_days: int = 6,
    test_days: int = 1,
    step_days: int = 1,
    mean_windows: list[int] | None = None,
    vol_windows: list[int] | None = None,
    tail_dfs: list[int] | None = None,
    label_col: str = "realized_up",
    progress: bool = False,
) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()
    contract_columns = ["condition_id", "start_ts"] + (["end_ts"] if "end_ts" in panel.columns else [])
    contracts = panel[contract_columns].drop_duplicates("condition_id")
    folds = walk_forward_contract_splits(contracts, train_days=train_days, test_days=test_days, step_days=step_days)
    rows: list[dict[str, Any]] = []
    for index, fold in enumerate(folds, start=1):
        calibration_ids = set(fold["calibration_contracts"]["condition_id"])
        test_ids = set(fold["test_contracts"]["condition_id"])
        calibration_panel = panel[panel["condition_id"].isin(calibration_ids)].copy()
        test_panel = panel[panel["condition_id"].isin(test_ids)].copy()
        if calibration_panel.empty or test_panel.empty:
            continue
        if progress:
            print(
                f"Fold {index}/{len(folds)}: calibrating on {len(calibration_ids):,} contracts, "
                f"testing {len(test_ids):,} contracts.",
                flush=True,
            )
        _, best_params = evaluate_parameter_grid(calibration_panel, mean_windows=mean_windows, vol_windows=vol_windows, tail_dfs=tail_dfs)
        test_predictions = predict_with_params(test_panel, **best_params)
        rows.append(
            {
                "fold": fold["fold"],
                "calibration_start": fold["calibration_start"],
                "calibration_end": fold["calibration_end"],
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "calibration_contracts": len(calibration_ids),
                "test_contracts": len(test_ids),
                **best_params,
                **compute_probability_metrics(test_predictions, label_col=label_col),
            }
        )
    return pd.DataFrame(rows)


def walk_forward_probability_predictions(
    panel: pd.DataFrame,
    *,
    train_days: int = 6,
    test_days: int = 1,
    step_days: int = 1,
    mean_windows: list[int] | None = None,
    vol_windows: list[int] | None = None,
    tail_dfs: list[int] | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()
    contract_columns = ["condition_id", "start_ts"] + (["end_ts"] if "end_ts" in panel.columns else [])
    contracts = panel[contract_columns].drop_duplicates("condition_id")
    folds = walk_forward_contract_splits(contracts, train_days=train_days, test_days=test_days, step_days=step_days)
    frames: list[pd.DataFrame] = []
    for index, fold in enumerate(folds, start=1):
        calibration_ids = set(fold["calibration_contracts"]["condition_id"])
        test_ids = set(fold["test_contracts"]["condition_id"])
        calibration_panel = panel[panel["condition_id"].isin(calibration_ids)].copy()
        test_panel = panel[panel["condition_id"].isin(test_ids)].copy()
        if calibration_panel.empty or test_panel.empty:
            continue
        if progress:
            print(
                f"Fold {index}/{len(folds)}: calibrating on {len(calibration_ids):,} contracts, "
                f"testing {len(test_ids):,} contracts.",
                flush=True,
            )
        _, best_params = evaluate_parameter_grid(calibration_panel, mean_windows=mean_windows, vol_windows=vol_windows, tail_dfs=tail_dfs)
        test_predictions = predict_with_params(test_panel, **best_params)
        test_predictions["fold"] = fold["fold"]
        test_predictions["calibration_start"] = fold["calibration_start"]
        test_predictions["calibration_end"] = fold["calibration_end"]
        test_predictions["test_start"] = fold["test_start"]
        test_predictions["test_end"] = fold["test_end"]
        frames.append(test_predictions)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def polymarket_fee(price: float | pd.Series, *, share_count: float = 1.0, fee_rate: float = POLYMARKET_CRYPTO_FEE_RATE) -> float | pd.Series:
    return share_count * fee_rate * price * (1 - price)


def kalshi_fee(price: float | pd.Series, *, share_count: float = 1.0, fee_per_contract: float = KALSHI_FEE_PER_CONTRACT) -> float | pd.Series:
    """Kalshi charges a flat fee per contract, independent of price.

    Accepts price for API symmetry with polymarket_fee() but does not use it.
    Pass this as fee_fn to simulated_backtest_trades() for Kalshi predictions.
    """
    if isinstance(price, pd.Series):
        return pd.Series([share_count * fee_per_contract] * len(price), index=price.index, dtype=float)
    return float(share_count * fee_per_contract)


def _validate_min_edge(min_edge: float) -> None:
    if min_edge < 0 or min_edge > 1:
        raise ValueError("min_edge must be between 0 and 1")


def _validate_min_probability(min_probability: float) -> None:
    if min_probability < 0 or min_probability > 1:
        raise ValueError("min_probability must be between 0 and 1")


def _side_trades(
    predictions: pd.DataFrame,
    *,
    side: str,
    min_edge: float,
    min_probability: float,
    fee_rate: float,
    share_count: float,
    label_col: str,
    fee_fn: Any = None,
) -> pd.DataFrame:
    if side == "up":
        probability_col = "prob_up"
        price_col = "yes_ask"
        edge_col = "edge_up"
        realized = predictions[label_col].astype(bool)
    else:
        probability_col = "prob_down"
        price_col = "no_ask"
        edge_col = "edge_down"
        realized = ~predictions[label_col].astype(bool)

    required = ["timestamp", "condition_id", "seconds_to_expiry", probability_col, price_col, label_col]
    frame = predictions.dropna(subset=required).copy()
    frame["probability"] = pd.to_numeric(frame[probability_col], errors="coerce")
    frame["market_price"] = pd.to_numeric(frame[price_col], errors="coerce")
    if edge_col in frame.columns:
        frame["edge"] = pd.to_numeric(frame[edge_col], errors="coerce")
    else:
        frame["edge"] = frame["probability"] - frame["market_price"]
    frame["fee"] = (fee_fn if fee_fn is not None else polymarket_fee)(frame["market_price"], share_count=share_count)
    frame["realized"] = realized.loc[frame.index].to_numpy()
    frame = frame.dropna(subset=["probability", "market_price", "edge", "fee"])
    frame = frame[(frame["market_price"] >= 0) & (frame["market_price"] <= 1)]
    frame = frame[frame["probability"] >= min_probability]
    frame = frame[frame["edge"] >= min_edge + frame["fee"]].copy()
    if frame.empty:
        return frame

    frame["side"] = side
    frame["shares"] = share_count
    frame["entry_cost"] = share_count * frame["market_price"]
    frame["gross_payout"] = np.where(frame["realized"], share_count, 0.0)
    frame["gross_pnl"] = frame["gross_payout"] - frame["entry_cost"]
    frame["net_pnl"] = frame["gross_pnl"] - frame["fee"]
    return frame


def simulated_backtest_trades(
    predictions: pd.DataFrame,
    *,
    min_edge: float,
    min_probability: float = 0.0,
    fee_rate: float = POLYMARKET_CRYPTO_FEE_RATE,
    share_count: float = 1.0,
    label_col: str = "realized_up",
    fee_fn: Any = None,
) -> pd.DataFrame:
    _validate_min_edge(min_edge)
    _validate_min_probability(min_probability)
    if predictions.empty:
        return pd.DataFrame()

    trades = pd.concat(
        [
            _side_trades(
                predictions,
                side="up",
                min_edge=min_edge,
                min_probability=min_probability,
                fee_rate=fee_rate,
                share_count=share_count,
                label_col=label_col,
                fee_fn=fee_fn,
            ),
            _side_trades(
                predictions,
                side="down",
                min_edge=min_edge,
                min_probability=min_probability,
                fee_rate=fee_rate,
                share_count=share_count,
                label_col=label_col,
                fee_fn=fee_fn,
            ),
        ],
        ignore_index=True,
    )
    if trades.empty:
        return trades

    trades["timestamp"] = pd.to_datetime(trades["timestamp"], utc=True)
    trades["side_order"] = np.where(trades["side"] == "up", 0, 1)
    trades = trades.sort_values(["timestamp", "condition_id", "side_order"]).reset_index(drop=True)
    trades["cumulative_net_pnl"] = trades["net_pnl"].cumsum()
    output_columns = [
        "timestamp",
        "condition_id",
        "side",
        "seconds_to_expiry",
        "probability",
        "market_price",
        "edge",
        "fee",
        "shares",
        "entry_cost",
        "gross_payout",
        "gross_pnl",
        "net_pnl",
        "cumulative_net_pnl",
        "realized",
    ]
    optional_columns = [column for column in ["market_slug", "start_ts", "end_ts"] if column in trades.columns]
    return trades[optional_columns + output_columns]


def simulated_backtest_summary(trades: pd.DataFrame) -> dict[str, float | int]:
    if trades.empty:
        return {
            "trades": 0,
            "hit_rate": float("nan"),
            "total_gross_pnl": 0.0,
            "total_fees": 0.0,
            "total_net_pnl": 0.0,
            "mean_net_pnl": float("nan"),
            "net_pnl_std": float("nan"),
            "max_drawdown": 0.0,
        }

    ordered = trades.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True)
    ordered = ordered.sort_values("timestamp").reset_index(drop=True)
    cumulative = ordered["net_pnl"].cumsum()
    drawdown = cumulative.cummax() - cumulative
    net_pnl_std = float(ordered["net_pnl"].std(ddof=0))
    return {
        "trades": int(len(ordered)),
        "up_trades": int((ordered["side"] == "up").sum()) if "side" in ordered.columns else 0,
        "down_trades": int((ordered["side"] == "down").sum()) if "side" in ordered.columns else 0,
        "hit_rate": float(ordered["realized"].mean()) if "realized" in ordered.columns else float("nan"),
        "mean_edge": float(ordered["edge"].mean()) if "edge" in ordered.columns else float("nan"),
        "total_gross_pnl": float(ordered["gross_pnl"].sum()),
        "total_fees": float(ordered["fee"].sum()),
        "total_net_pnl": float(ordered["net_pnl"].sum()),
        "mean_net_pnl": float(ordered["net_pnl"].mean()),
        "net_pnl_std": net_pnl_std,
        "pnl_per_trade_sharpe_like": float(ordered["net_pnl"].mean() / net_pnl_std) if net_pnl_std > 0 else float("nan"),
        "max_drawdown": float(drawdown.max()),
    }


def save_run_artifacts(
    predictions: pd.DataFrame,
    metrics: dict[str, Any],
    buckets: pd.DataFrame,
    *,
    run_name: str = "gbm_research",
) -> Path:
    run_id = f"{run_name}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = project_path() / "results" / run_name / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, default=str), encoding="utf-8")
    buckets.to_csv(output_dir / "calibration_buckets.csv", index=False)
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    return output_dir