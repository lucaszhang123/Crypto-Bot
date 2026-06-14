from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import requests


def format_bytes(value: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024
    return f"{value} B"


def progress_line(*, label: str, downloaded: int, total: int | None, elapsed_seconds: float) -> str:
    rate = downloaded / elapsed_seconds if elapsed_seconds > 0 else 0
    if total:
        pct = downloaded / total * 100
        remaining = max(total - downloaded, 0)
        eta = remaining / rate if rate > 0 else 0
        return (
            f"{label}: {format_bytes(downloaded)} / {format_bytes(total)} "
            f"({pct:.1f}%) elapsed {elapsed_seconds:.0f}s "
            f"rate {format_bytes(int(rate))}/s ETA {eta:.0f}s"
        )
    return f"{label}: {format_bytes(downloaded)} elapsed {elapsed_seconds:.0f}s rate {format_bytes(int(rate))}/s"


def request_json_with_retries(
    session: requests.Session,
    method: str,
    url: str,
    *,
    retries: int = 3,
    timeout: int = 30,
    **kwargs: Any,
) -> dict[str, Any]:
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            response = session.request(method, url, timeout=timeout, **kwargs)
            if response.status_code < 500:
                try:
                    payload = response.json()
                except ValueError:
                    payload = {"raw_text": response.text}
                return {
                    "status_code": response.status_code,
                    "headers": dict(response.headers),
                    "json": payload,
                    "url": response.url,
                }
            last_error = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        print(f"[retry] {method} {url} attempt {attempt}/{retries}: {last_error}", file=sys.stderr)
        time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError(f"{method} {url} failed after {retries} attempts: {last_error}")


def download_file_with_progress(
    session: requests.Session,
    url: str,
    destination: Path,
    *,
    label: str,
    retries: int = 3,
    timeout: int = 60,
    chunk_size: int = 1024 * 1024,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    downloaded = 0
    for attempt in range(1, retries + 1):
        started = time.monotonic()
        downloaded = 0
        temp = destination.with_suffix(destination.suffix + ".part")
        try:
            with session.get(url, stream=True, timeout=timeout) as response:
                if response.status_code == 404:
                    return {"status": "not_found", "bytes_downloaded": 0, "retry_count": attempt - 1, "error": "HTTP 404"}
                response.raise_for_status()
                total_header = response.headers.get("Content-Length")
                total = int(total_header) if total_header and total_header.isdigit() else None
                with temp.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        elapsed = max(time.monotonic() - started, 0.001)
                        print("\r" + progress_line(label=label, downloaded=downloaded, total=total, elapsed_seconds=elapsed), end="")
                print()
            temp.replace(destination)
            return {"status": "success", "bytes_downloaded": downloaded, "retry_count": attempt - 1, "error": ""}
        except (requests.RequestException, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if temp.exists():
            temp.unlink()
        print(f"[retry] download {url} attempt {attempt}/{retries}: {last_error}", file=sys.stderr)
        time.sleep(min(2 ** (attempt - 1), 8))
    return {"status": "download_failed", "bytes_downloaded": downloaded, "retry_count": retries, "error": last_error}
