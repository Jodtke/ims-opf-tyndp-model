from __future__ import annotations

import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

RENEWABLES_DIR = Path(__file__).resolve().parent
if str(RENEWABLES_DIR) not in sys.path:
    sys.path.insert(0, str(RENEWABLES_DIR))

import res_capacity_preprocessing as preprocessing
from res_capacity_preprocessing import (
    build_technology_frame,
    csp_delta_allocator,
    derived_pv_cells,
    load_target_capacity,
    output_paths,
    resolve_onshore_voronoi,
    rooftop_delta_allocator,
    write_dataset_atomic,
)
from res_common import (
    ac_buses,
    aggregate_current_capacity_by_bus,
    build_bus_lookup,
    resolve_cli_path,
    resolve_path,
    write_onshore_voronoi,
)

from tyndp_common.country_clusters import CountryClusterMap
from tyndp_common.fileio import write_json


@pytest.mark.parametrize("technology", ["pv", "onwind"])
def test_brownfield_bus_without_cells_keeps_capacity_but_gains_no_potential(tmp_path, technology):
    from res_common import res_cell_weight_arrays

    cells = pd.DataFrame({
        "row_ix": [0, 0], "col_ix": [0, 1], "lat": [50., 50.], "lon": [2., 3.],
        "area_km2": [100., 100.], "bus_id": ["land", "foreign"], "model_country": ["FR", "BE"],
        "p_nom_max_mw": [20., 50.], "availability": [1., 1.], "resource_class": [2, 2],
        "technology": [technology, technology],
    })
    lookup = pd.DataFrame({
        "bus_index": [0, 1, 2], "bus_id": ["land", "coast", "foreign"],
        "country": ["FR", "FR", "BE"], "country_label": ["FR", "FR", "BE"],
        "lat": [50., 50., 50.], "lon": [2., 2.99, 3.],
    })
    current = pd.DataFrame({"bus_id": ["land", "coast"], "technology": [technology, technology], "Capacity": [10., 7.]})
    prepared = preprocessing.preserve_brownfield_without_cells(cells, current, lookup, technology)
    assert len(prepared) == 3
    proxy = prepared.loc[prepared.is_brownfield_proxy].iloc[0]
    assert proxy.bus_id == "coast" and proxy.model_country == "FR"
    assert proxy.col_ix == 0  # Closer BE pixel must not be used.
    assert proxy.p_nom_max_mw == 0 and proxy.availability == 0
    assert proxy.brownfield_proxy_distance_km > 0
    frame, summary = build_technology_frame(
        prepared, technology=technology, current_by_bus=current,
        target_by_country=pd.DataFrame({"model_country": ["FR", "BE"], "target_capacity_mw": [30., 0.]}),
    )
    preserved = frame.loc[frame.is_brownfield_proxy].iloc[0]
    assert preserved.current_capacity_mw == preserved.scenario_capacity_mw == 7
    assert preserved.added_capacity_mw == 0
    france = summary.loc[summary.country_model.eq("FR")].iloc[0]
    assert france.current_capacity_mw == 17 and france.added_capacity_mw == 10
    assert france.unallocated_delta_mw == 3
    assert not derived_pv_cells(frame, "csp").is_brownfield_proxy.any()
    original = xr.Dataset({"area_km2": (("y", "x"), [[100., 100.]])},
                          coords={"y": [0], "x": [0, 1], "lat": ("y", [50.]), "lon": ("x", [2., 3.])})
    assignment = cells[["row_ix", "col_ix", "bus_id"]]
    dataset = preprocessing.build_output_dataset(original, lookup, assignment, assignment, {technology: frame})
    path = tmp_path / "capacity.nc"
    dataset.to_netcdf(path)
    with xr.open_dataset(path) as reopened:
        np.testing.assert_array_equal(reopened.onshore_bus_index, [[0, 2]])
        np.testing.assert_array_equal(reopened[f"{technology}_p_nom_max_mw"], [[20., 50.]])
        assert reopened[f"{technology}_scenario_capacity_mw"].sum() == 20  # Proxy never overwrites the donor pixel.
        rows, cols, buses, weights = res_cell_weight_arrays(reopened, technology, "onshore_bus_index", f"{technology}_scenario_capacity_mw")
        np.testing.assert_array_equal(buses, [0, 1])
        np.testing.assert_array_equal(weights, [20., 7.])
        assert rows.tolist() == [0, 0] and cols.tolist() == [0, 0]
        reopened[f"{technology}_brownfield_proxy_scenario_capacity_mw"][:] = 0
        _, _, remaining_buses, remaining_weights = res_cell_weight_arrays(
            reopened, technology, "onshore_bus_index", f"{technology}_scenario_capacity_mw",
        )
        np.testing.assert_array_equal(remaining_buses, [0])
        np.testing.assert_array_equal(remaining_weights, [20.])
    bus = preprocessing.bus_capacity_summary({technology: frame}, lookup).set_index("bus_id")
    assert bus.loc["coast", "current_capacity_mw"] == 7


def test_brownfield_proxy_refuses_country_without_weather_candidate():
    cells = pd.DataFrame({"bus_id": ["foreign"], "model_country": ["BE"]})
    current = pd.DataFrame({"bus_id": ["coast"], "technology": ["pv"], "Capacity": [7.]})
    lookup = pd.DataFrame({"bus_id": ["coast"], "country": ["FR"], "lat": [50.], "lon": [2.]})
    with pytest.raises(ValueError, match="no weather-proxy cell in model country FR"):
        preprocessing.preserve_brownfield_without_cells(cells, current, lookup, "pv")


def test_current_capacity_at_shared_bus_is_summed_before_cell_allocation():
    cells = pd.DataFrame({"bus_id": ["shared", "shared"], "p_nom_max_mw": [1., 3.]})
    current = pd.DataFrame({"bus_id": ["shared", "shared"], "Capacity": [10., 6.]})
    actual = preprocessing.allocate_current_capacity_to_cells(cells, current)
    assert len(actual) == 2
    np.testing.assert_allclose(actual.current_capacity_mw, [4., 12.])


@pytest.mark.parametrize("dtype", [int, np.int32])
def test_missing_integer_cell_assignments_keep_fill_sentinel(dtype):
    frame = pd.DataFrame({"row_ix": [0, 0, 1], "col_ix": [0, 1, 0],
                          "bus_index": [7, np.nan, 0]})
    with np.errstate(invalid="raise"):
        actual = preprocessing.fill_array((2, 2), frame, "bus_index", dtype=dtype, fill_value=-1)
    np.testing.assert_array_equal(actual, [[7, -1], [0, -1]])
    assert actual.dtype == np.dtype(dtype)


def test_float_cell_values_preserve_explicit_nan_and_unassigned_fill():
    frame = pd.DataFrame({"row_ix": [0, 0], "col_ix": [0, 1], "capacity": [42., np.nan]})
    actual = preprocessing.fill_array((1, 3), frame, "capacity", fill_value=0.)
    np.testing.assert_array_equal(actual, [[42., np.nan, 0.]])


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length paths")
@pytest.mark.parametrize("resolver", [resolve_path, resolve_cli_path])
def test_windows_paths_support_long_derived_res_outputs(tmp_path, resolver):
    root = resolver(tmp_path)
    output_dir = root / ("scenario_" + "x" * 80) / ("case_" + "y" * 80) / "res_bus_cap_preprocessed"
    paths = output_paths(output_dir)
    assert len(str(paths["country_summary_csv"])) > 260
    frame = pd.DataFrame({"capacity_mw": [42.0]})
    frame.to_csv(paths["country_summary_csv"], index=False)
    pd.testing.assert_frame_equal(pd.read_csv(paths["country_summary_csv"]), frame)
    write_json(paths["manifest_json"], {"complete": True})
    assert paths["manifest_json"].is_file()
    write_dataset_atomic(xr.Dataset({"capacity": ("bus", [42.0])}), paths["cells_nc"])
    with xr.open_dataset(paths["cells_nc"]) as dataset:
        assert dataset.capacity.item() == 42.0
    assert resolver(root) == root
    assert resolver("nested/../case", base_dir=tmp_path) == root / "case"


@pytest.mark.skipif(os.name != "nt", reason="Windows UNC paths")
@pytest.mark.parametrize("resolver", [resolve_path, resolve_cli_path])
def test_windows_unc_paths_are_extended_without_changing_the_target(resolver):
    path = resolver(r"\\server\share\project\..\scenario")
    assert str(path) == r"\\?\UNC\server\share\scenario"
    assert resolver(path) == path


def test_market_node_targets_are_summed_to_model_countries(tmp_path: Path) -> None:
    source = tmp_path / "solar_power_2030_tyndp2024.csv"
    pd.DataFrame(
        {
            "target_year": [2030] * 5,
            "scenario": ["NationalTrends"] * 5,
            "country": ["DE", "LU", "DK", "DK", "TR"],
            "market_node": ["DE00", "LUG1", "DKW1", "DKKF", "TR00"],
            "solar_type": ["pv"] * 5,
            "capacity": [100.0, 3.0, 20.0, 2.0, 50.0],
            "unit": ["MW"] * 5,
        }
    ).to_csv(source, index=False)
    cluster_map = CountryClusterMap(
        source_to_target={"DE": "A2", "LU": "A2", "DK": "DK"},
        target_to_sources={"A2": ("DE", "LU"), "DK": ("DK",)},
        target_to_label={"A2": "Delu", "DK": "DK"},
    )

    targets = load_target_capacity(
        source,
        {
            "target_year": 2030,
            "tyndp_scenario": "NationalTrends",
            "excluded_source_countries": ["TR"],
        },
        cluster_map,
        technology="pv",
    )

    assert list(targets.columns) == ["model_country", "target_capacity_mw"]
    assert targets.set_index("model_country")["target_capacity_mw"].to_dict() == {"A2": 103.0, "DK": 22.0}


@pytest.mark.parametrize(
    "ni_target, expected",
    [("IE_NOIE", {"GB": 2470.0, "IE_NOIE": 600.0}), ("NI", {"GB": 2470.0, "IE": 100.0, "NI": 500.0})],
)
def test_ukni_wind_targets_go_to_the_northern_ireland_model_country(tmp_path: Path, ni_target, expected) -> None:
    source = tmp_path / "wind_power_2030_tyndp2024.csv"
    pd.DataFrame(
        {
            "country": ["UK", "UK", "IE"],
            "market_node": ["UK00", "UKNI", "IE00"],
            "year": [2030] * 3,
            "scenario": ["NationalTrends"] * 3,
            "wind_type": ["onshore"] * 3,
            "installed_capacity_GW": [2.47, 0.5, 0.1],
        }
    ).to_csv(source, sep=";", index=False)
    ie_target = "IE_NOIE" if ni_target == "IE_NOIE" else "IE"
    cluster_map = CountryClusterMap(
        source_to_target={"IE": ie_target, "NI": ni_target, "GB": "GB"},
        target_to_sources={},
        target_to_label={},
    )
    settings = {"target_year": 2030, "tyndp_scenario": "NationalTrends", "excluded_source_countries": []}

    targets = load_target_capacity(source, settings, cluster_map, technology="onwind")

    assert targets.set_index("model_country")["target_capacity_mw"].to_dict() == pytest.approx(expected)


def solar_targets(tmp_path: Path) -> Path:
    source = tmp_path / "solar_power_2030_tyndp2024.csv"
    pd.DataFrame(
        {
            "year": [2030] * 5,
            "scenario": ["NationalTrends"] * 5,
            "country": ["ES"] * 5,
            "market_node": ["ES00"] * 5,
            "solar_type": [
                "solar_pv",
                "solar_rooftop",
                "solar_thermal",
                "solar_thermal_with_storage",
                "storage_solar_thermal",
            ],
            "capacity": [60.0, 14.0, 2.3, 1.5, 0.01],
            "unit": ["GW", "GW", "GW", "GW", "GWh"],
        }
    ).to_csv(source, sep=";", index=False)
    return source


def test_solar_targets_are_split_into_utility_rooftop_and_csp(tmp_path: Path) -> None:
    source = solar_targets(tmp_path)
    cluster_map = CountryClusterMap(source_to_target={}, target_to_sources={}, target_to_label={})
    settings = {"target_year": 2030, "tyndp_scenario": "NationalTrends", "excluded_source_countries": []}

    totals = {
        technology: float(
            load_target_capacity(source, settings, cluster_map, technology=technology)["target_capacity_mw"].sum()
        )
        for technology in ("pv", "pv_rooftop", "csp")
    }

    assert totals == pytest.approx({"pv": 60000.0, "pv_rooftop": 14000.0, "csp": 3800.0})


def test_current_csp_plants_are_not_counted_as_pv() -> None:
    plants = pd.DataFrame(
        {
            "bus_id": ["a", "a", "b"],
            "country": ["ES"] * 3,
            "Fueltype": ["Solar", "Solar", "Solar"],
            "Technology": ["PV", "Csp", "CSP"],
            "Capacity": [100.0, 50.0, 20.0],
        }
    )

    current = aggregate_current_capacity_by_bus(plants).set_index(["technology", "bus_id"])["Capacity"]

    assert current.to_dict() == {("pv", "a"): 100.0, ("csp", "a"): 50.0, ("csp", "b"): 20.0}


def pv_cells() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_ix": [0, 0, 1, 1],
            "col_ix": [0, 1, 0, 1],
            "bus_id": ["city", "city", "rural", "rural"],
            "model_country": ["ES"] * 4,
            "area_km2": [10.0, 30.0, 20.0, 20.0],
            "availability": [1.0] * 4,
            "p_nom_max_mw": [10.0, 10.0, 100.0, 100.0],
            "resource_class": [1.0, 1.0, 3.0, 2.0],
            "technology": ["pv"] * 4,
            "current_capacity_mw": [0.0] * 4,
            "added_capacity_mw": [0.0, 0.0, 100.0, 0.0],
            "scenario_capacity_mw": [0.0, 0.0, 100.0, 0.0],
        }
    )


def test_rooftop_pv_follows_load_shares_not_land_potential() -> None:
    cells = derived_pv_cells(pv_cells(), "pv_rooftop")
    allocator = rooftop_delta_allocator({"ES": {"city": 0.75, "rural": 0.25}})

    frame, summary = build_technology_frame(
        cells,
        technology="pv_rooftop",
        current_by_bus=pd.DataFrame(columns=["bus_id", "country", "Capacity", "technology"]),
        target_by_country=pd.DataFrame({"model_country": ["ES"], "target_capacity_mw": [400.0]}),
        delta_allocator=allocator,
    )

    by_bus = frame.groupby("bus_id")["scenario_capacity_mw"].sum().to_dict()
    assert by_bus == pytest.approx({"city": 300.0, "rural": 100.0})
    # Within a bus the split follows cell area, not the PV land potential.
    assert frame.loc[frame["bus_id"].eq("city"), "scenario_capacity_mw"].tolist() == pytest.approx([75.0, 225.0])
    assert frame["p_nom_max_mw"].isna().all()
    assert summary.loc[0, "unallocated_delta_mw"] == 0.0


def test_rooftop_pv_without_load_shares_stays_unallocated() -> None:
    allocator = rooftop_delta_allocator({})

    additions, unallocated, note = allocator(derived_pv_cells(pv_cells(), "pv_rooftop"), 50.0, "ES")

    assert additions.sum() == 0.0
    assert unallocated == 50.0
    assert note == "no_load_shares_for_scope"


def test_csp_expands_existing_sites_before_using_free_pv_land() -> None:
    cells = derived_pv_cells(pv_cells(), "csp")
    current = pd.DataFrame({"bus_id": ["city"], "country": ["ES"], "Capacity": [40.0], "technology": ["csp"]})

    frame, summary = build_technology_frame(
        cells,
        technology="csp",
        current_by_bus=current,
        target_by_country=pd.DataFrame({"model_country": ["ES"], "target_capacity_mw": [100.0]}),
        delta_allocator=csp_delta_allocator,
    )

    assert frame.groupby("bus_id")["scenario_capacity_mw"].sum().to_dict() == pytest.approx(
        {"city": 100.0, "rural": 0.0}
    )
    assert summary.loc[0, "allocation_note"] == "existing_csp_sites"


def test_csp_without_sites_uses_best_pv_cells_left_by_utility_pv() -> None:
    cells = derived_pv_cells(pv_cells(), "csp")

    additions, unallocated, note = csp_delta_allocator(cells.assign(current_capacity_mw=0.0), 30.0, "ES")

    # The class-3 cell is already filled by utility PV, so CSP takes the next class.
    assert additions.tolist() == pytest.approx([0.0, 0.0, 0.0, 30.0])
    assert unallocated == 0.0
    assert note == "best_pv_resource_cells"


def onshore_mask(tmp_path: Path) -> Path:
    path = tmp_path / "europe_shape.geojson"
    gpd.GeoDataFrame({"name": ["land"]}, geometry=[box(5.0, 45.0, 15.0, 55.0)], crs="EPSG:4326").to_file(
        path, driver="GeoJSON"
    )
    return path


def network_buses() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "bus_id": ["a", "b", "c"],
            "country": ["DE"] * 3,
            "country_label": ["DE"] * 3,
            "lat": [47.0, 52.0, 48.0],
            "lon": [7.0, 9.0, 13.0],
        }
    )


def test_generated_onshore_voronoi_follows_the_recomputed_network(tmp_path: Path, monkeypatch) -> None:
    build = preprocessing.build_onshore_voronoi
    builds: list[list[float]] = []

    def counting_build(buses: pd.DataFrame, masks: list[Path]) -> gpd.GeoDataFrame:
        builds.append(buses["lon"].tolist())
        return build(buses, masks)

    monkeypatch.setattr(preprocessing, "build_onshore_voronoi", counting_build)
    masks = [onshore_mask(tmp_path)]
    generated = tmp_path / "generated_regions" / "target_year_2030_case_onshore_voronoi.geojson"
    # A Voronoi left behind by an earlier grid under the same case name.
    write_onshore_voronoi(generated, build(network_buses().assign(lon=[6.0, 8.0, 14.0]), masks))
    # The workflow runner may pass the generated path as the regular input as well.
    settings = {
        "network_dir": tmp_path / "grid" / "target_year_2030" / "case",
        "onshore_voronoi_geojson": generated,
        "generated_onshore_voronoi_geojson": generated,
        "onshore_mask_geojsons": masks,
        "overwrite": False,
    }

    assert resolve_onshore_voronoi(settings, network_buses()) == generated
    assert resolve_onshore_voronoi(settings, network_buses()) == generated
    assert builds == [[7.0, 9.0, 13.0]]

    recomputed = network_buses().assign(lon=[7.0, 10.5, 13.0])
    assert resolve_onshore_voronoi(settings, recomputed) == generated
    assert builds[-1] == [7.0, 10.5, 13.0]
    assert gpd.read_file(generated).set_index("name").loc["b", "x"] == pytest.approx(10.5)


def test_explicit_onshore_voronoi_is_used_as_given(tmp_path: Path, monkeypatch) -> None:
    def fail(*_args: object) -> None:
        raise AssertionError("explicit Voronoi must not be rebuilt")

    monkeypatch.setattr(preprocessing, "build_onshore_voronoi", fail)
    explicit = tmp_path / "custom_onshore_voronoi.geojson"
    explicit.write_text("{}", encoding="utf-8")
    generated = tmp_path / "generated_onshore_voronoi.geojson"
    settings = {
        "network_dir": tmp_path,
        "onshore_voronoi_geojson": explicit,
        "generated_onshore_voronoi_geojson": generated,
        "onshore_mask_geojsons": [],
        "overwrite": True,
    }

    assert resolve_onshore_voronoi(settings, network_buses()) == explicit
    assert explicit.read_text(encoding="utf-8") == "{}"
    assert not generated.exists()


def island_buses() -> pd.DataFrame:
    """An island AC equivalent with its HVDC terminal at the same point (as Corsica and
    Lucciana), a mainland AC bus and a second DC terminal (as Codrongianos/Suvereto)."""
    return pd.DataFrame(
        {
            "bus_id": ["ISLAND", "cl_dc_keep_way/1", "a", "cl_dc_keep_way/2"],
            "country": ["FR"] * 4,
            "country_label": ["FR"] * 4,
            "lat": [50.0, 50.0, 47.0, 53.0],
            "lon": [10.0, 10.0, 7.0, 13.0],
            "dc": ["f", "t", "f", "t"],
        }
    )


def onshore_dataset() -> xr.Dataset:
    lat = [45.5 + i for i in range(10)]
    lon = [5.5 + i for i in range(10)]
    ones = [[1.0] * len(lon) for _ in lat]
    return xr.Dataset(
        {
            "p_nom_max_pv": (("y", "x"), ones),
            "p_nom_max_onwind": (("y", "x"), ones),
            "area_km2": (("y", "x"), ones),
        },
        coords={"lat": ("y", lat), "lon": ("x", lon)},
    )


def test_ac_buses_drop_dc_flags_and_converter_nodes() -> None:
    buses = island_buses().assign(dc=["f", "f", "false", "t"])

    assert ac_buses(buses)["bus_id"].tolist() == ["ISLAND", "a"]


def test_dc_terminal_buses_never_seed_onshore_regions(tmp_path: Path) -> None:
    masks = [onshore_mask(tmp_path)]
    buses = island_buses()

    # The co-located island/DC pair would share one region and receive every cell twice.
    with pytest.raises(ValueError, match="co-located buses"):
        preprocessing.build_onshore_voronoi(buses, masks)

    path = tmp_path / "voronoi.geojson"
    write_onshore_voronoi(path, preprocessing.build_onshore_voronoi(ac_buses(buses), masks))
    lookup = build_bus_lookup(ac_buses(buses))
    cells = preprocessing.build_onshore_assignment(onshore_dataset(), path, allowed_bus_ids=set(lookup["bus_id"]))

    assert len(cells) == 100
    assert not cells.duplicated(["row_ix", "col_ix"]).any()
    assert set(cells["bus_id"]) == {"ISLAND", "a"}


def test_onshore_regions_of_dc_buses_are_rejected(tmp_path: Path) -> None:
    masks = [onshore_mask(tmp_path)]
    stale = tmp_path / "stale_voronoi.geojson"
    # An older Voronoi built from all buses, including a DC terminal.
    write_onshore_voronoi(stale, preprocessing.build_onshore_voronoi(island_buses().drop(index=1), masks))

    with pytest.raises(ValueError, match="cl_dc_keep_way/2"):
        preprocessing.build_onshore_assignment(onshore_dataset(), stale, allowed_bus_ids={"ISLAND", "a"})


def test_offshore_cells_go_to_the_nearest_ac_bus() -> None:
    cells = pd.DataFrame({"lat": [53.2], "lon": [13.2], "model_country": ["FR"]})

    with_dc = preprocessing.assign_nearest_buses_by_country(cells, build_bus_lookup(island_buses()))
    ac_only = preprocessing.assign_nearest_buses_by_country(cells, build_bus_lookup(ac_buses(island_buses())))

    assert with_dc["bus_id"].tolist() == ["cl_dc_keep_way/2"]
    assert ac_only["bus_id"].tolist() == ["ISLAND"]
