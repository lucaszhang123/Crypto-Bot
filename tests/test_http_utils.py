from __future__ import annotations

from scripts.http_utils import format_bytes, progress_line


def test_format_bytes() -> None:
    assert format_bytes(1536) == "1.5 KB"


def test_progress_line_includes_eta_when_total_known() -> None:
    line = progress_line(label="pmxt", downloaded=50, total=100, elapsed_seconds=10)
    assert "50.0%" in line
    assert "ETA" in line
