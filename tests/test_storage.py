from __future__ import annotations

import pandas as pd

from scripts.storage import atomic_write_json, atomic_write_parquet, project_path


def test_project_path_points_to_pipeline_root() -> None:
    assert project_path().name == "polymarket_5m_btc"


def test_atomic_write_json_creates_parent(tmp_path) -> None:
    path = tmp_path / "nested" / "data.json"
    atomic_write_json(path, {"a": 1})
    assert path.read_text(encoding="utf-8").strip().startswith("{")


def test_atomic_write_parquet_round_trips(tmp_path) -> None:
    path = tmp_path / "nested" / "data.parquet"
    atomic_write_parquet(path, pd.DataFrame([{"x": 1}]))
    assert pd.read_parquet(path).to_dict("records") == [{"x": 1}]
