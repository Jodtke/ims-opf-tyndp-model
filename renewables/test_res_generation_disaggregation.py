from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from renewables.res_generation_disaggregation import (
    allocate_capped_weighted_generation,
    capacity_fallback_generation,
    compute_bus_cf,
    generation_for_technology,
    generation_source_calendar,
    load_cf_block,
)
from tyndp_common.country_clusters import CountryClusterMap
from tyndp_common.sources import pecd_calendar_provenance


@pytest.mark.parametrize("defect", [None, "missing", "version", "policy", "years", "newer_csv"])
def test_generation_requires_verified_national_calendar(tmp_path, defect):
    source = tmp_path / "national.csv"
    manifest = source.with_suffix(".manifest.json")
    source.write_text("generation\n7\n")
    provenance = pecd_calendar_provenance([1983, 1984])
    if defect == "version":
        provenance["version"] = 0
    elif defect == "policy":
        provenance["policy"] = "different_tail"
    elif defect == "years":
        provenance["weather_years"] = [1983]
    if defect != "missing":
        manifest.write_text(json.dumps({"res_source_calendar": provenance}))
        os.utime(manifest, ns=(2000000000, 2000000000))
    source_time = 3000000000 if defect == "newer_csv" else 1000000000
    os.utime(source, ns=(source_time, source_time))
    if defect is None:
        assert generation_source_calendar(source, range(1983, 1985)) == provenance
    else:
        with pytest.raises(ValueError, match="Rebuild national RES sources"):
            generation_source_calendar(source, range(1983, 1985))


def test_timestamp_to_hour_index_uses_logical_weather_year() -> None:
    from renewables.res_generation_disaggregation import timestamp_to_hour_index

    assert timestamp_to_hour_index(pd.Timestamp("1983-12-29 17:00:00"), 1984) == 8729


@pytest.fixture
def generation_inputs(tmp_path):
    return {
        "technology": "onwind",
        "generation_rows": pd.DataFrame(
            {
                "weather_year": [1984],
                "country_model": ["DE"],
                "week": [1],
                "peak_timestamp": ["1984-01-01T12:00:00"],
                "wind_onshore_gen": [5.0],
            }
        ),
        "cf_root": tmp_path,
        "tech_data": {},
        "bus_capacity": pd.DataFrame({"technology": ["onwind"], "bus_index": [0], "scenario_capacity_mw": [10.0]}),
        "bus_lookup": pd.DataFrame({"bus_index": [0], "country": ["DE"], "bus_id": ["bus"]}),
        "cluster_map": CountryClusterMap({}, {}, {}),
    }


@pytest.mark.parametrize("empty_file", [False, True])
def test_required_weather_file_cannot_silently_drop_a_year(generation_inputs, empty_file):
    if empty_file:
        path = generation_inputs["cf_root"] / "onwind" / "onwind_cf_1984.nc"
        path.parent.mkdir()
        path.write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="onwind.*1984"):
        generation_for_technology(**generation_inputs)


@pytest.mark.parametrize("generation, capacity", [(0.0, 10.0), (5.0, 0.0)])
def test_weather_file_is_not_required_without_positive_generation_and_capacity(generation_inputs, generation, capacity):
    generation_inputs["generation_rows"]["wind_onshore_gen"] = generation
    generation_inputs["bus_capacity"]["scenario_capacity_mw"] = capacity

    records, diagnostics = generation_for_technology(**generation_inputs)

    assert len(records) == len(diagnostics) == 1
    assert records[0]["weather_year"] == 1984
    assert records[0]["scaled_bus_generation_mw"] == 0.0


def test_capacity_fallback_can_cap_dispatch_at_installed_capacity() -> None:
    generation, used = capacity_fallback_generation(
        90.0,
        np.array([0, 1]),
        np.array([10.0, 20.0]),
        cap_at_installed_capacity=True,
    )

    assert used
    np.testing.assert_allclose(generation, [10.0, 20.0])


def test_capped_weighted_generation_redistributes_saturated_share() -> None:
    generation, unallocated = allocate_capped_weighted_generation(
        25.0,
        np.array([9.0, 1.0]),
        np.array([10.0, 20.0]),
    )

    np.testing.assert_allclose(generation, [10.0, 15.0])
    assert unallocated == 0.0


def test_load_cf_block_preserves_requested_order_across_time_chunks() -> None:
    values = np.arange(12 * 2 * 3, dtype=np.float32).reshape(12, 2, 3)
    cf = xr.DataArray(values, dims=("time", "y", "x"))
    cf.encoding["preferred_chunks"] = {"time": 4, "y": 2, "x": 3}

    positions = [5, 1, 3, 10, 4]

    np.testing.assert_array_equal(load_cf_block(cf, positions), values[positions])


def test_load_cf_block_supports_unchunked_arrays() -> None:
    values = np.arange(6 * 2, dtype=np.float32).reshape(6, 1, 2)
    cf = xr.DataArray(values, dims=("time", "y", "x"))

    np.testing.assert_array_equal(load_cf_block(cf, [0, 5]), values[[0, 5]])


@pytest.mark.parametrize("positions", [[0, 5, 9], [4, 6]])
def test_cf_block_reads_native_y_time_x_without_changing_hours(tmp_path, positions):
    values = np.arange(12 * 2 * 3, dtype=np.float32).reshape(12, 2, 3)
    ds = xr.Dataset({"cf": (("time", "y", "x"), values)}).transpose("y", "time", "x")
    path = tmp_path / "pv.nc"
    ds.to_netcdf(path, encoding={"cf": {"chunksizes": (2, 4, 3)}})
    with xr.open_dataset(path) as restored:
        np.testing.assert_array_equal(load_cf_block(restored.cf, positions), values[positions])


def test_shared_cf_cache_preserves_generation(generation_inputs, monkeypatch):
    import renewables.res_generation_disaggregation as module
    path = generation_inputs["cf_root"] / "onwind/onwind_cf_1984.nc"
    path.parent.mkdir()
    xr.Dataset({"cf": (("y", "time", "x"), np.full((1, 24, 1), .5, dtype=np.float32))},
               coords={"time": pd.date_range("1984-01-01", periods=24, freq="h"), "y": [0], "x": [0]}).to_netcdf(path)
    generation_inputs["tech_data"] = dict(row_ix=np.array([0]), col_ix=np.array([0]),
        bus_index=np.array([0]), cell_capacity_weights=np.array([10.]), bus_capacity_sum=np.array([10.]))
    expected = generation_for_technology(**generation_inputs)
    cache = {}
    assert generation_for_technology(**generation_inputs, cf_cache=cache) == expected
    monkeypatch.setattr(module, "load_cf_block", lambda *args: pytest.fail("Weather was reread"))
    assert generation_for_technology(**generation_inputs, cf_cache=cache) == expected


def test_compute_bus_cf_weights_cells_and_skips_missing_values() -> None:
    cf_slice = np.array([[0.2, 0.4], [0.6, np.nan]], dtype=np.float32)
    tech_data = {
        "row_ix": np.array([0, 0, 1, 1]),
        "col_ix": np.array([0, 1, 0, 1]),
        "bus_index": np.array([0, 0, 1, 1]),
        "cell_capacity_weights": np.array([1.0, 3.0, 2.0, 2.0]),
        "bus_capacity_sum": np.array([4.0, 4.0]),
    }

    cf_bus, weights = compute_bus_cf(cf_slice, tech_data, 3)

    np.testing.assert_allclose(cf_bus[:2], [0.35, 0.6])
    assert np.isnan(cf_bus[2])
    np.testing.assert_allclose(weights, [4.0, 2.0, 0.0])
