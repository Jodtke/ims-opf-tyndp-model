from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

PREPROCESSING_DIR = Path(__file__).resolve().parent
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))

from prepare_hydro_inflows import build_rows


def test_country_inflow_without_source_remains_missing() -> None:
    capacity = {
        "country": "FR",
        "plant_type": "ror",
        "technology": "open_loop",
        "turb_mw": 14.0,
        "pump_mw": 0.0,
        "storage_gwh": 0.0,
    }
    unrelated_inflow = {
        "country": "DE",
        "plant_type": "ror",
        "technology": "open_loop",
        "weather_year": 1982,
        "week": 1,
        "inflow_gwh_week": 10.0,
    }
    with (
        patch(
            "prepare_hydro_inflows.load_capacity_rows",
            return_value=[capacity],
        ),
        patch(
            "prepare_hydro_inflows.load_inflow_rows",
            return_value=[unrelated_inflow],
        ),
    ):
        rows, _summary = build_rows(
            Path("unused"),
            2030,
            "country",
            False,
            1982,
            1982,
            None,
        )

    assert rows == []


def test_closed_loop_phs_without_source_is_written_as_zero() -> None:
    capacity = {
        "country": "DE",
        "plant_type": "phs",
        "technology": "closed_loop",
        "turb_mw": 100.0,
        "pump_mw": 100.0,
        "storage_gwh": 1.0,
    }
    other_inflow = {
        "country": "DE",
        "plant_type": "ror",
        "technology": "open_loop",
        "weather_year": 1982,
        "week": 1,
        "inflow_gwh_week": 10.0,
    }
    with (
        patch("prepare_hydro_inflows.load_capacity_rows", return_value=[capacity]),
        patch("prepare_hydro_inflows.load_inflow_rows", return_value=[other_inflow]),
    ):
        rows, _summary = build_rows(Path("unused"), 2030, "country", False, 1982, 1982, None)

    assert len(rows) == 1
    assert rows[0]["inflow_mwh_week"] == 0.0
    assert rows[0]["inflow_source_status"] == "closed_loop_zero"
