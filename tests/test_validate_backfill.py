from __future__ import annotations

import pandas as pd

from scripts.validate_backfill import midpoint_violations


def test_midpoint_violations_detects_one_sided_midpoint() -> None:
    frame = pd.DataFrame(
        [
            {"yes_bid": 0.49, "yes_ask": None, "yes_mid": 0.50, "no_bid": None, "no_ask": None, "no_mid": None},
            {"yes_bid": 0.49, "yes_ask": 0.51, "yes_mid": 0.50, "no_bid": 0.48, "no_ask": 0.52, "no_mid": 0.50},
        ]
    )
    assert midpoint_violations(frame) == 1


def test_midpoint_violations_allows_null_midpoint() -> None:
    frame = pd.DataFrame(
        [{"yes_bid": 0.49, "yes_ask": None, "yes_mid": None, "no_bid": None, "no_ask": 0.52, "no_mid": None}]
    )
    assert midpoint_violations(frame) == 0
