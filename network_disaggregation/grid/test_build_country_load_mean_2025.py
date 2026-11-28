from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grid import build_country_load_mean_2025 as builder


def write_entsoe_year(load_dir: Path, values: dict[str, float]) -> None:
    load_dir.mkdir(parents=True)
    timestamps = pd.date_range("2025-01-01", "2026-01-01", freq="h", inclusive="left")
    rows = [
        (timestamp.strftime("%Y-%m-%d %H:%M:%S"), "PT60M", code, value)
        for code, value in values.items()
        for timestamp in timestamps
    ]
    pd.DataFrame(rows, columns=["DateTime(UTC)", "ResolutionCode", "AreaMapCode", "TotalLoad[MW]"]).to_csv(
        load_dir / "2025_01_ActualTotalLoad_6.1.A_r3.csv", sep="\t", index=False
    )


def write_gb_history(path: Path, means: dict[int, float]) -> None:
    """Half-hourly mainland GB load on a 15-minute grid, as DATA/raw/load/entsoe/GB_load.csv."""
    index = pd.date_range(f"{min(means)}-01-01", f"{max(means) + 1}-01-01", freq="15min", inclusive="left", tz="UTC")
    values = pd.Series([means[timestamp.year] for timestamp in index], index=index)
    values[index.minute.isin([15, 45])] = np.nan
    pd.DataFrame({"timestamp": index.strftime("%Y-%m-%dT%H:%M:%SZ"), "GB": values.to_numpy()}).to_csv(
        path, sep=";", index=False
    )


def test_mainland_gb_comes_from_historical_hourly_means_and_ni_stays_separate(tmp_path: Path) -> None:
    load_dir = tmp_path / "entsoe"
    # After the end of GB reporting, ENTSO-E lists Northern Ireland under GB as well.
    write_entsoe_year(load_dir, {"FR": 50000.0, "GB": 760.0, "NIE": 760.0, "DE_LU": 1.0})
    history = tmp_path / "GB_load.csv"
    write_gb_history(history, {2016: 30000.0, 2017: 34000.0})

    means, profile, audit = builder.build_country_load_means(
        entsoe_load_dir=load_dir, gb_history_csv=history, gb_years=[2016, 2017]
    )
    by_country = means.set_index("country")["country_load_mean_mw"]

    assert by_country.to_dict() == pytest.approx({"FR": 50000.0, "GB": 32000.0, "NI": 760.0})
    assert len(profile) == 8760 and np.allclose(profile["gb_mainland_load_mw"], 32000.0)
    assert audit["gb_mainland"]["annual_means_mw"] == pytest.approx({2016: 30000.0, 2017: 34000.0})

    paths = builder.write_outputs(means, profile, audit, tmp_path / "out" / "country_load_mean_2025.csv")
    written = pd.read_csv(paths["means"], sep=";")
    assert set(written["country"]) == {"FR", "GB", "NI"}
    assert paths["profile"].name == "gb_mainland_load_hour_of_year_mean_2016_2017.csv"


def test_builder_stops_when_entsoe_gb_is_no_longer_ni_only(tmp_path: Path) -> None:
    load_dir = tmp_path / "entsoe"
    write_entsoe_year(load_dir, {"GB": 30000.0, "NIE": 760.0})
    history = tmp_path / "GB_load.csv"
    write_gb_history(history, {2016: 30000.0})

    with pytest.raises(ValueError, match="may contain mainland GB"):
        builder.build_country_load_means(entsoe_load_dir=load_dir, gb_history_csv=history, gb_years=[2016])


def test_incomplete_history_year_is_rejected(tmp_path: Path) -> None:
    load_dir = tmp_path / "entsoe"
    write_entsoe_year(load_dir, {"NIE": 760.0})
    history = tmp_path / "GB_load.csv"
    write_gb_history(history, {2016: 30000.0})

    with pytest.raises(ValueError, match="covers only"):
        builder.build_country_load_means(entsoe_load_dir=load_dir, gb_history_csv=history, gb_years=[2016, 2017])
