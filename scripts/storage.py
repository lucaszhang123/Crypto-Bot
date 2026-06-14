from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


def project_path() -> Path:
    return Path(__file__).resolve().parents[1]


def data_path() -> Path:
    return project_path() / "data"


def raw_path() -> Path:
    return data_path() / "raw"


def normalized_path() -> Path:
    return data_path() / "normalized"


def catalog_path() -> Path:
    return data_path() / "catalog"


def tmp_path() -> Path:
    return data_path() / "tmp"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(temp, path)


def atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    ensure_parent(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp, index=False)
    os.replace(temp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
