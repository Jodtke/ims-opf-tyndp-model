from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planning import brownfield as bf  # noqa: E402
from planning import res_classes as rc  # noqa: E402
from planning.common import DEFAULTS, annuity, block_reduce, block_week, format_path, week_of_timestep  # noqa: E402
from planning.costs import load_technology_data, planning_costs  # noqa: E402
from planning.inputs import Carryover, ac_siting_cells, crosswalk, gas_templates, thermal_table  # noqa: E402
from planning.solve import discretise_lines  # noqa: E402
from planning.targets import apply_brownfield_to_bands, build_targets, gas_targets  # noqa: E402
from planning.tyndp_profiles import hour_position  # noqa: E402
from planning.weather_years import select_weather_years, weather_year_metrics  # noqa: E402
from tyndp_common.country_clusters import CountryClusterMap  # noqa: E402

CLUSTERS = CountryClusterMap(
    source_to_target={"DE": "A2", "LU": "A2", "NI": "IE_NOIE", "IE": "IE_NOIE"},
    target_to_sources={"A2": ("DE", "LU"), "IE_NOIE": ("IE", "NI")},
    target_to_label={"A2": "Delu", "IE_NOIE": "IE_NOIE"},
)


def write(path: Path, text: str) -> Path:
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("capacity_override", [False, True])
def test_targets_map_market_nodes_to_model_countries(tmp_path, capacity_override):
    solar = write(
        tmp_path / "solar.csv",
        """
solar_type;capacity;unit;country;market_node;year;scenario
solar_pv;97;GW;DE;DE00;2030;NationalTrends
solar_pv;1;GW;LU;LUG1;2030;NationalTrends
solar_rooftop;118;GW;DE;DE00;2030;NationalTrends
solar_pv;2;GW;UK;UKNI;2030;NationalTrends
""",
    )
    wind = write(
        tmp_path / "wind.csv",
        """
country;market_node;year;scenario;wind_type;installed_capacity_GW
DE;DE00;2030;NationalTrends;onshore;115
DE;DEKF;2030;NationalTrends;offshore;0.34
""",
    )
    thermal = write(
        tmp_path / "thermal.csv",
        """
country;year;fuel_type;plant_type;installed_capacity
DE;2030;Gas;CCGT;22246
DE;2030;Gas;OCGT;2399
DE;2030;Gas;Other;1055
""",
    )
    battery = write(
        tmp_path / "battery.csv",
        """
type;net_maximum_capacity_generation_perspective;storage_capacity;average_efficiency;country;market_node;year;scenario
Battery;3200;6400;0.92;DE;DE00;2030;NationalTrends
""",
    )
    capacity = write(tmp_path / "thermal_capacity.csv", """
country;market_node;year;scenario;fuel_type;plant_type;net_capacity_MW;number_of_units
DE;DE00;2030;NationalTrends;Gas;CCGT new;35000;70
""") if capacity_override else None
    targets = build_targets(
        solar_csv=solar,
        wind_csv=wind,
        thermal_parameters_csv=thermal,
        battery_csv=battery,
        year=2030,
        scenario="NationalTrends",
        cluster_map=CLUSTERS,
        model_countries=["A2", "IE_NOIE"],
        band=0.1,
        thermal_capacity_csv=capacity,
    )
    value = targets.set_index(["model_country", "carrier"])["nt_mw"]
    assert value[("A2", "pv")] == pytest.approx(98_000.0)
    assert value[("IE_NOIE", "pv")] == pytest.approx(2_000.0)
    assert value[("A2", "offwind")] == pytest.approx(340.0)
    # A raw capacity override supplies geographic shares, not replacement totals.
    assert value[("A2", "ccgt")] == pytest.approx(22_246.0)
    assert ("A2", "gas_other") not in value.index
    bess = targets[targets["carrier"].eq("bess")].iloc[0]
    assert bess["nt_energy_mwh"] / bess["nt_mw"] == pytest.approx(2.0)
    assert targets.set_index(["model_country", "carrier"]).loc[("A2", "pv"), "upper_mw"] == pytest.approx(107_800.0)


@pytest.mark.parametrize("collapsed", [False, True])
def test_gas_targets_keep_northern_ireland_at_its_market_node(tmp_path, collapsed):
    raw = write(tmp_path / "raw_thermal.csv", """
country;market_node;year;scenario;fuel_type;plant_type;net_capacity_MW;number_of_units
UK;UK00;2030;NationalTrends;Gas;CCGT present 1;21988.45;5
UK;UK00;2030;NationalTrends;Gas;CCGT CCS;3270;2
UK;UKNI;2030;NationalTrends;Gas;CCGT old 2;539;3
UK;UKNI;2030;NationalTrends;Gas;CCGT new;1030;3
UK;UKNI;2030;NationalTrends;Gas;CCGT present 2;408;1
UK;UK00;2030;NationalTrends;Gas;OCGT old;2444.89;5
UK;UKNI;2030;NationalTrends;Gas;OCGT old;12;1
IE;IE00;2030;NationalTrends;Gas;CCGT new;5702;21
IE;IE00;2030;NationalTrends;Gas;OCGT new;116;2
UK;UKNI;2030;NationalTrends;Gas;Conventional old 1;500;3
UK;UKNI;2030;NationalTrends;Oil;OCGT new;389;8
UK;UKNI;2030;NationalTrends;Gas;CCGT old 1;;
UK;UKNI;2040;NationalTrends;Gas;CCGT new;99999;50
""")
    clusters = CLUSTERS if collapsed else CountryClusterMap({}, {}, {})
    result = gas_targets(raw, 2030, "NationalTrends", clusters).set_index(["model_country", "carrier"]).nt_mw
    assert result[("GB", "ccgt")] == pytest.approx(25258.45)
    assert result[("GB", "ocgt")] == pytest.approx(2444.89)
    if collapsed:
        assert result[("IE_NOIE", "ccgt")] == pytest.approx(5702 + 1977)
        assert result[("IE_NOIE", "ocgt")] == pytest.approx(116 + 12)
    else:
        assert result[("NI", "ccgt")] == pytest.approx(1977)
        assert result[("NI", "ocgt")] == pytest.approx(12)
        assert result[("IE", "ccgt")] == pytest.approx(5702)
    assert result.sum() == pytest.approx(25258.45 + 2444.89 + 1977 + 12 + 5702 + 116)


def test_consolidated_gas_targets_also_respect_explicit_market_nodes(tmp_path):
    table = write(tmp_path / "parameters.csv", """
country;market_node;year;fuel_type;plant_type;installed_capacity
UK;UK00;2030;Gas;CCGT;100
UK;UKNI;2030;Gas;CCGT;20
""")
    result = gas_targets(table, 2030, "NationalTrends", CLUSTERS).set_index("model_country").nt_mw
    assert result.to_dict() == {"GB": 100., "IE_NOIE": 20.}


@pytest.mark.parametrize("collapsed", [False, True])
def test_gas_market_node_split_preserves_consolidated_totals(tmp_path, collapsed):
    consolidated = write(tmp_path / "consolidated.csv", """
country;year;fuel_type;plant_type;installed_capacity
UK;2030;Gas;CCGT;27235
UK;2030;Gas;OCGT;2457
IE;2030;Gas;CCGT;5702
AT;2030;Gas;CCGT;2698
GE;2030;Gas;CCGT;980
""")
    raw = write(tmp_path / "market_nodes.csv", """
country;market_node;year;scenario;fuel_type;plant_type;net_capacity_MW;number_of_units
UK;UK00;2030;NationalTrends;Gas;CCGT present 1;25258.45;7
UK;UKNI;2030;NationalTrends;Gas;CCGT present 2;1977;7
UK;UK00;2030;NationalTrends;Gas;OCGT old;2444.89;5
UK;UKNI;2030;NationalTrends;Gas;OCGT old;12;1
AT;AT00;2030;NationalTrends;Gas;CCGT present 1;2698.1;19
AT;AT00;2030;NationalTrends;Gas;CCGT new;113;0
""")
    clusters = CLUSTERS if collapsed else CountryClusterMap({}, {}, {})
    result = gas_targets(consolidated, 2030, "NationalTrends", clusters,
                         thermal_capacity_csv=raw).set_index(["model_country", "carrier"]).nt_mw
    ni_ccgt, ni_ocgt = 27235 * 1977 / 27235.45, 2457 * 12 / 2456.89
    assert result[("GB", "ccgt")] == pytest.approx(27235 - ni_ccgt)
    assert result[("GB", "ocgt")] == pytest.approx(2457 - ni_ocgt)
    destination = "IE_NOIE" if collapsed else "NI"
    assert result[(destination, "ccgt")] == pytest.approx(ni_ccgt + (5702 if collapsed else 0))
    assert result[(destination, "ocgt")] == pytest.approx(ni_ocgt)
    assert result[("AT", "ccgt")] == 2698  # The raw total must not replace the national target.
    assert result[("GE", "ccgt")] == 980  # Preserve existing source-year fallback countries.
    assert result.sum() == pytest.approx(27235 + 2457 + 5702 + 2698 + 980, abs=1e-8)


def test_gas_market_node_split_rejects_missing_positive_basis(tmp_path):
    consolidated = write(tmp_path / "consolidated.csv", """
country;year;fuel_type;plant_type;installed_capacity
UK;2030;Gas;CCGT;100
""")
    raw = write(tmp_path / "market_nodes.csv", """
country;market_node;year;scenario;fuel_type;plant_type;net_capacity_MW;number_of_units
UK;UK00;2030;NationalTrends;Gas;CCGT new;100;0
UK;UKNI;2030;NationalTrends;Gas;CCGT new;0;0
""")
    with pytest.raises(ValueError, match="No positive market-node basis"):
        gas_targets(consolidated, 2030, "NationalTrends", CLUSTERS, thermal_capacity_csv=raw)


def test_brownfield_widens_band_and_eu_total_stays_feasible():
    targets = pd.DataFrame(
        {
            "model_country": ["X", "Y"],
            "carrier": ["bess", "bess"],
            "nt_mw": [100.0, 0.0],
            "lower_mw": [90.0, 0.0],
            "upper_mw": [110.0, 0.0],
        }
    )
    existing = pd.DataFrame({"model_country": ["Y"], "carrier": ["bess"], "capacity_mw": [50.0]})
    out, eu = apply_brownfield_to_bands(targets, existing, fix_eu_total=True)
    y = out.set_index("model_country").loc["Y"]
    assert y["lower_mw"] == pytest.approx(50.0) and y["upper_mw"] == pytest.approx(50.0)
    assert bool(y["band_widened"])
    assert eu.iloc[0]["eu_total_mw"] == pytest.approx(140.0)
    assert bool(eu.iloc[0]["clipped"])


@pytest.mark.parametrize("fix_eu_total", [True, False])
def test_missing_nt_row_retains_fixed_brownfield_in_european_feasible_range(fix_eu_total):
    targets = pd.DataFrame({"target_year": [2040], "model_country": ["X"], "carrier": ["ccgt"],
                            "nt_mw": [100.], "lower_mw": [90.], "upper_mw": [110.]})
    targets.attrs["countries_outside_model"] = ["outside"]
    existing = pd.DataFrame({"model_country": ["X", "Y", "Z"], "carrier": ["ccgt"] * 3,
                            "capacity_mw": [150., 50., 0.]})
    out, totals = apply_brownfield_to_bands(targets, existing, fix_eu_total=fix_eu_total)
    kept = out.set_index("model_country").loc["Y"]
    assert kept["target_year"] == 2040 and kept["nt_mw"] == 0.
    assert kept["lower_mw"] == kept["upper_mw"] == kept["brownfield_mw"] == 50.
    assert kept["brownfield_without_nt"] and "Z" not in set(out.model_country)
    assert out.attrs == targets.attrs
    assert totals.iloc[0].nt_total_mw == 100.
    assert totals.iloc[0].feasible_low_mw == totals.iloc[0].feasible_high_mw == 200.
    assert totals.iloc[0].eu_total_mw == 200. if fix_eu_total else pd.isna(totals.iloc[0].eu_total_mw)


@pytest.mark.parametrize("scaling", ["native", "gw_gwh"])
def test_carried_gas_without_nt_does_not_conflict_with_european_equality(scaling):
    from copy import deepcopy

    from planning.model import CEPModel
    from planning.tests.test_planning_model import toy_inputs
    x = toy_inputs()
    second = x.thermal.assign(gen_id="gas_B", bus_id="B", model_country="YY", capacity_mw=50.)
    x.thermal = pd.concat([x.thermal.assign(capacity_mw=150.), second], ignore_index=True)
    x.buses.loc[x.buses.bus_id.eq("B"), "country"] = "YY"
    x.res.loc[x.res.bus_id.eq("B"), "model_country"] = "YY"
    targets = pd.DataFrame({"model_country": ["XX", "XX", "YY"], "carrier": ["ccgt", "pv", "pv"],
                            "nt_mw": [100., 0., 0.], "lower_mw": [90., 0., 0.], "upper_mw": [110., 1000., 1000.]})
    existing = x.thermal[["model_country", "carrier", "capacity_mw"]]
    x.targets, x.eu_totals = apply_brownfield_to_bands(targets, existing, fix_eu_total=True)
    for corrected in (False, True):
        scenario = deepcopy(x)
        if not corrected:
            scenario.targets = scenario.targets.loc[~scenario.targets.brownfield_without_nt].reset_index(drop=True)
            scenario.eu_totals.loc[scenario.eu_totals.carrier.eq("ccgt"), "eu_total_mw"] = 150.
        model = CEPModel(scenario, {"OutputFlag": 0, "Threads": 1, "Method": 2, "Crossover": 0}, scaling=scaling).build()
        try:
            model.model.optimize()
            assert model.model.Status == (2 if corrected else 3)
            if corrected:
                np.testing.assert_allclose(model.value("P_gas"), [150., 50.], atol=1e-5)
        finally:
            model.model.dispose()


def test_technology_data_units_and_annuity(tmp_path):
    rows = [
        ("solar-utility", "investment", 400.0, "EUR/kWel"),
        ("solar-utility", "FOM", 2.0, "%/year"),
        ("solar-utility", "lifetime", 40.0, "years"),
        ("battery storage", "investment", 150.0, "EUR/kWh"),
        ("battery storage", "lifetime", 25.0, "years"),
        ("HVAC overhead", "investment", 500.0, "EUR/MW/km"),
        ("HVAC overhead", "lifetime", 40.0, "years"),
    ]
    frame = pd.DataFrame(rows, columns=["technology", "parameter", "value", "unit"])
    path = tmp_path / "costs.csv"
    frame.to_csv(path, index=False)
    costs = load_technology_data(path, 0.07)
    expected_pv = (annuity(0.07, 40.0) + 0.02) * 400_000.0
    assert costs.at["solar-utility", "annualised_eur_per_unit"] == pytest.approx(expected_pv)
    assert costs.at["battery storage", "investment"] == pytest.approx(150_000.0)
    assert costs.at["HVAC overhead", "investment"] == pytest.approx(500.0)
    with pytest.raises(KeyError):
        planning_costs(costs, DEFAULTS["costs"]["technologies"], 1.25)


def test_authorised_absent_offshore_excludes_nt_not_lower_band_and_audits_same_total():
    from planning.targets import apply_site_limited_lower_bounds, effective_european_totals
    from planning.audit_cep_export import reviewed_capacity_targets
    bands = pd.DataFrame({"model_country": ["GB", "NI"], "carrier": "offwind",
                          "nt_mw": [2000., 500.], "lower_mw": [1900., 475.],
                          "upper_mw": [2100., 525.], "brownfield_mw": 0., "optimal_mw": [2000., 0.]})
    res = pd.DataFrame({"model_country": ["GB"], "technology": ["offwind"], "p_max_mw": [5000.]})
    eu = pd.DataFrame({"carrier": ["offwind"], "eu_total_mw": [2500.]})
    rule = {"target_year": 2030, "model_country": "NI", "carrier": "offwind"}
    with pytest.raises(ValueError, match="Unresolved resource limit"):
        apply_site_limited_lower_bounds(bands, res, [], year=2030)
    prepared = apply_site_limited_lower_bounds(bands, res, [rule], year=2030)
    assert prepared.loc[1, "lower_mw"] == 0.
    assert prepared.loc[1, "upper_mw"] == 525.
    effective = effective_european_totals(prepared, eu, {("GB", "offwind")})
    assert effective.iloc[0].eu_total_mw == 2000.
    assert effective.iloc[0].unlocated_nt_mw == 500.
    audited, audit_eu = reviewed_capacity_targets(
        {"targets": {"site_limited_lower_bounds": [rule]}}, 2030, bands, res,
        pd.DataFrame(columns=["model_country", "carrier"]), pd.DataFrame(columns=["model_country"]), eu)
    pd.testing.assert_frame_equal(audit_eu, effective)
    assert audited.lower_mw.tolist() == prepared.lower_mw.tolist()
    assert bands.lower_mw.tolist() == [1900., 475.]  # Historical evidence is immutable.
    with pytest.raises(ValueError, match="cannot retire surviving brownfield"):
        apply_site_limited_lower_bounds(bands.assign(brownfield_mw=[0., 10.]), res, [rule], year=2030)


def test_partial_site_exception_preserves_european_target():
    from planning.targets import apply_site_limited_lower_bounds, effective_european_totals
    targets = pd.DataFrame({"model_country": ["DK", "GB"], "carrier": "onwind",
                            "nt_mw": [100., 200.], "lower_mw": [95., 190.], "upper_mw": [105., 210.]})
    res = pd.DataFrame({"model_country": ["DK", "GB"], "technology": "onwind", "p_max_mw": [94., 500.]})
    prepared = apply_site_limited_lower_bounds(
        targets, res, [{"target_year": 2030, "model_country": "DK", "carrier": "onwind"}], year=2030)
    effective = effective_european_totals(prepared, pd.DataFrame({"carrier": ["onwind"], "eu_total_mw": [300.]}),
                                         {("DK", "onwind"), ("GB", "onwind")})
    assert effective.iloc[0].eu_total_mw == 300.
    assert effective.iloc[0].unlocated_nt_mw == 0.


def test_brownfield_survival_follows_lifetimes_and_base_year():
    plants = pd.DataFrame(
        {
            "Fueltype": ["Solar", "Solar", "Wind", "Natural Gas", "Natural Gas", "Battery"],
            "Technology": ["PV", "CSP", "Onshore", "CCGT", "CCGT", ""],
            "Capacity": [10.0, 5.0, 3.0, 400.0, 300.0, 20.0],
            "DateIn": [2020, 2020, 1995, 2000, 2027, np.nan],
            "DateOut": [np.nan, np.nan, np.nan, 2040, np.nan, np.nan],
        }
    )
    survivors = bf.surviving_plants(
        plants,
        carrier_rules=DEFAULTS["brownfield"]["carriers"],
        lifetimes={"pv": 35, "onwind": 30, "offwind": 30, "ccgt": 30, "ocgt": 30, "bess": 20},
        base_year=2025,
        target_year=2030,
    )
    carriers = survivors["carrier"].tolist()
    assert "pv" in carriers  # CSP excluded, PV kept
    assert survivors.loc[survivors["carrier"].eq("pv"), "Capacity"].sum() == pytest.approx(10.0)
    assert "onwind" not in carriers  # 1995 + 30 - 1 = 2024 < 2030
    assert survivors.loc[survivors["carrier"].eq("ccgt"), "Capacity"].sum() == pytest.approx(400.0)  # 2027 is new
    battery = survivors[survivors["carrier"].eq("bess")]
    assert len(battery) == 1 and bool(battery["date_in_imputed"].iloc[0])


def test_res_plants_go_to_cells_of_their_bus():
    cells = pd.DataFrame(
        {
            "cell_id": ["pv|0_0", "pv|0_1", "pv|1_0"],
            "technology": ["pv"] * 3,
            "lat": [50.0, 50.0, 52.0],
            "lon": [8.0, 9.0, 8.0],
            "bus_id": ["a", "a", "b"],
            "model_country": ["X", "X", "X"],
        }
    )
    plants = pd.DataFrame(
        {
            "carrier": ["pv", "pv"],
            "lat": [51.9, 50.1],
            "lon": [8.0, 8.9],
            "Capacity": [4.0, 6.0],
            "bus_id": ["a", "a"],
            "model_country": ["X", "X"],
        }
    )
    out = bf.place_res_plants_in_cells(plants, cells).set_index("cell_id")["existing_mw"]
    # The plant at 51.9 N is closer to cell 1_0, but that cell belongs to bus b.
    assert out.to_dict() == pytest.approx({"pv|0_0": 4.0, "pv|0_1": 6.0})


def test_resource_classes_split_equal_potential_and_calibrate():
    cells = pd.DataFrame(
        {
            "cell_id": [f"pv|0_{i}" for i in range(4)],
            "technology": "pv",
            "bus_id": "a",
            "model_country": "X",
            "p_nom_max_mw": [10.0, 10.0, 10.0, 10.0],
            "reference_cf": [0.10, 0.20, 0.15, 0.05],
            "row_ix": 0,
            "col_ix": [0, 1, 2, 3],
        }
    )
    classes = rc.assign_classes(cells, 2).set_index("cell_id")["res_class"]
    assert classes.to_dict() == {"pv|0_0": 1, "pv|0_1": 0, "pv|0_2": 0, "pv|0_3": 1}
    cells = rc.assign_classes(cells, 2)
    cf = np.tile(np.array([[0.1, 0.4, 0.3, 0.2]]), (24, 1))
    res_ids = sorted(cells["res_id"].unique())
    profiles = rc.class_profiles(cf, cells, res_ids, {"X": 2.0})
    assert profiles[0, 0] == pytest.approx(2.0 * 0.35)  # class 0: cells 1 and 2
    assert profiles[1, 0] == pytest.approx(2.0 * 0.15)
    existing = pd.DataFrame({"cell_id": ["pv|0_1"], "existing_mw": [10.0]})
    table = rc.class_table(cells, existing).set_index("res_id")
    assert table.loc["pv|a|0", "existing_mw"] == pytest.approx(10.0)
    spread = rc.distribute_to_cells(cells, existing, pd.Series({"pv|a|0": 5.0}))
    # All headroom of class 0 sits in cell 0_2.
    assert spread.set_index("cell_id").loc["pv|0_2", "added_mw"] == pytest.approx(5.0)


@pytest.mark.parametrize("surviving_b_mw", [6.0, 0.0])
def test_brownfield_weather_proxies_keep_bus_bounds_profiles_and_export(tmp_path, surviving_b_mw):
    """Two existing sites may share one donor pixel without sharing capacity."""
    import xarray as xr

    from planning.export_cep import export_renewables
    from renewables.res_common import res_cell_weight_arrays

    source = tmp_path / "renewables" / "target_year_2030" / "case"
    source.mkdir(parents=True)
    weather = tmp_path / "weather"
    weather.mkdir()
    buses = pd.DataFrame({"bus_id": ["A", "B", "C"], "country": "X"})
    buses.assign(bus_index=[0, 1, 2]).to_csv(source / "res_bus_lookup.csv", index=False)
    pd.DataFrame({
        "bus_id": ["A", "B", "C"], "country": "X", "technology": "pv",
        "current_capacity_mw": [3.0, 10.0, 20.0], "added_capacity_mw": [27.0, 0.0, 0.0],
        "scenario_capacity_mw": [30.0, 10.0, 20.0],
    }).to_csv(source / "res_capacity_bus.csv", index=False)
    data = xr.Dataset(coords={"y": [0], "x": [0], "lat": ("y", [50.0]), "lon": ("x", [8.0])})
    data["area_km2"] = (("y", "x"), [[1.0]])
    for name in ("onshore_bus_index", "offshore_bus_index"):
        data[name] = (("y", "x"), [[0]])
    for technology in ("pv", "onwind", "offwind"):
        data[f"{technology}_p_nom_max_mw"] = (("y", "x"), [[100.0 if technology == "pv" else np.nan]])
        data[f"{technology}_scenario_capacity_mw"] = (("y", "x"), [[30.0 if technology == "pv" else 0.0]])
    proxy = {
        "row_ix": [0, 0], "col_ix": [0, 0], "bus_index": [1, 2],
        "current_capacity_mw": [10.0, 20.0], "added_capacity_mw": [0.0, 0.0],
        "scenario_capacity_mw": [10.0, 20.0], "p_nom_max_mw": [0.0, 0.0],
    }
    for name, values in proxy.items():
        data[f"pv_brownfield_proxy_{name}"] = (("pv_brownfield_proxy",), values)
    data.to_netcdf(source / "res_capacity_cells.nc")
    reference = xr.Dataset({
        f"resource_class_reference_cf_{tech}": (("y", "x"), [[0.3]])
        for tech in ("pv", "onwind", "offwind")
    })
    for filename in ("availability_onshore.nc", "availability_offshore.nc"):
        reference.to_netcdf(weather / filename)

    cells = rc.assign_classes(rc.read_case_cells(source, weather, buses), 3)
    assert cells.cell_id.is_unique and len(cells) == 3
    assert cells.p_nom_max_mw.sum() == 100.0  # No new land potential from two proxies.
    assert cells.normal_capacity_mw.sum() == 60.0  # Calibration retains the complete NT stock.
    assert cells.set_index("bus_id").res_class.to_dict() == {"A": 0, "B": -1, "C": -1}
    plants = pd.DataFrame({
        "carrier": "pv", "lat": [50.0, 50.0, 50.0], "lon": [8.0, 8.0, 8.0],
        "bus_id": ["A", "B", "C"], "model_country": "X", "Capacity": [3.0, surviving_b_mw, 12.0],
    })
    existing = bf.place_res_plants_in_cells(plants, cells)
    classes = rc.class_table(cells, existing).set_index("bus_id")
    assert classes.existing_mw.to_dict() == {"A": 3.0, "B": surviving_b_mw, "C": 12.0}
    assert classes.p_max_mw.to_dict() == {"A": 100.0, "B": surviving_b_mw, "C": 12.0}
    cf = np.full((24, 3), 0.3)
    calibrated = rc.calibrate(cf, cells.normal_capacity_mw.to_numpy(), cells.model_country.to_numpy(),
                              {"X": 0.6}, technology="pv", weather_year=1985, alpha_max=10.0)
    profiles = rc.class_profiles(cf, cells, sorted(cells.res_id), {"X": float(calibrated.alpha.iloc[0])})
    np.testing.assert_allclose(profiles, 0.6)
    with pytest.raises(ValueError, match="cannot receive RES expansion"):
        rc.distribute_to_cells(cells, existing, pd.Series({"pv|B|-1": 1.0}))
    planned = rc.distribute_to_cells(cells, existing, pd.Series({"pv|A|0": 5.0}))
    assert planned.added_mw.sum() == 5.0
    assert planned.capacity_mw.sum() == pytest.approx(20.0 + surviving_b_mw)
    settings = dict(DEFAULTS, project_root=str(tmp_path), data_root=str(tmp_path / "DATA"), network_case="case")
    settings["res"] = dict(DEFAULTS["res"], cells_dir=str(source))
    target = export_renewables(settings, 2030, planned)
    with xr.open_dataset(target / "res_capacity_cells.nc") as exported:
        assert exported.pv_scenario_capacity_mw.values.item() == 8.0
        np.testing.assert_array_equal(exported.pv_brownfield_proxy_scenario_capacity_mw, [surviving_b_mw, 12.0])
        _, _, bus_indices, weights = res_cell_weight_arrays(exported, "pv", "onshore_bus_index", "pv_scenario_capacity_mw")
        assert dict(zip(bus_indices, weights)) == {key: value for key, value in {0: 8.0, 1: surviving_b_mw, 2: 12.0}.items() if value > 0}
    bus_capacity = pd.read_csv(target / "res_capacity_bus.csv").set_index("bus_id")
    assert bus_capacity.scenario_capacity_mw.to_dict() == {"A": 8.0, "B": surviving_b_mw, "C": 12.0}
    with xr.open_dataset(source / "res_capacity_cells.nc") as unchanged:
        assert unchanged.pv_scenario_capacity_mw.values.item() == 30.0
        np.testing.assert_array_equal(unchanged.pv_brownfield_proxy_scenario_capacity_mw, [10.0, 20.0])


def test_calibration_matches_pecd_energy_despite_clipping():
    hours = 100
    cf = np.column_stack(
        [
            np.full(hours, 0.2),  # X: no clipping needed
            np.r_[np.full(50, 0.6), np.full(50, 0.2)],  # Y: the target is only met with clipping
            np.full(hours, 0.01),  # Z: cannot reach the target below alpha_max
            np.full(hours, 0.3),  # W: no PECD value
        ]
    )
    weights = np.ones(4)
    countries = np.array(["X", "Y", "Z", "W"])
    table = rc.calibrate(
        cf, weights, countries, {"X": 0.15, "Y": 0.7, "Z": 0.5}, technology="onwind", weather_year=2009, alpha_max=10.0
    ).set_index("model_country")
    assert table.loc["X", "alpha"] == pytest.approx(0.75, rel=1e-6)
    # The plain ratio 0.7 / 0.4 = 1.75 yields only 0.675 after clipping; a = 2 meets 0.7.
    assert table.loc["Y", "alpha"] == pytest.approx(2.0, rel=1e-6)
    assert table.loc["Y", "calibrated_cf"] == pytest.approx(0.7, rel=1e-6)
    assert bool(table.loc["Z", "capped"]) and table.loc["Z", "alpha"] == pytest.approx(10.0)
    assert not bool(table.loc["W", "calibrated"]) and table.loc["W", "alpha"] == pytest.approx(1.0)


def test_hour_position_drops_leap_day():
    dates = pd.Series(["28.02.", "29.02.", "01.03."])
    hours = pd.Series([1, 1, 1])
    position, keep = hour_position(dates, hours)
    assert keep.tolist() == [True, False, True]
    assert position[2] - position[0] == 24


def test_planning_normalizes_raw_pecd_once_without_shifting_load(tmp_path):
    from planning.tyndp_profiles import national_load, national_res_generation

    dates = pd.date_range("2001-01-01", periods=8760, freq="h")
    raw_profile = .01 + np.arange(8760) / 100000
    raw = pd.concat([pd.DataFrame({
        "country": "DE", "zone": "DE00", "Date": dates.strftime("%d.%m."),
        "Hour": dates.hour + 1, "climate_year": year, "solar_utility": raw_profile,
        "wind_onshore": raw_profile * 2, "wind_offshore": raw_profile * 3,
    }) for year in (1996, 1997)], ignore_index=True)
    source = tmp_path / "tyndp2024_res_DE00_2030.csv"
    raw.to_csv(source, sep=";", index=False)
    original_bytes = source.read_bytes()
    load_source = raw.rename(columns={"climate_year": "Year"}).assign(Demand=np.tile(raw_profile * 1000, 2))
    load_source.to_csv(tmp_path / "tyndp2024_load_DE00_2030.csv", sep=";", index=False)
    capacities = pd.DataFrame({"country": "DE", "zone": "DE00", "technology": ["pv", "onwind", "offwind"],
                               "capacity_mw": [10., 20., 30.]})
    generation = national_res_generation(tmp_path, capacities, CLUSTERS, [1996, 1997])
    # March 1 uses raw March 2; physical Dec 31 is the explicitly repeated
    # corrected Dec 30. A second normalization would shift this ramp again.
    corrected = np.r_[raw_profile[:1416], raw_profile[1440:], raw_profile[-24:]]
    for technology, multiplier in (('pv', 10.), ('onwind', 40.), ('offwind', 90.)):
        np.testing.assert_allclose(generation[technology][1996].A2, corrected * multiplier)
        np.testing.assert_allclose(generation[technology][1997].A2, raw_profile * multiplier)
    load = national_load(tmp_path, 2030, CLUSTERS, [1996, 1997])
    for year in (1996, 1997):
        np.testing.assert_allclose(load[year].A2, raw_profile * 1000)
    assert source.read_bytes() == original_bytes
    raw.iloc[:-1].to_csv(source, sep=";", index=False)
    with pytest.raises(ValueError, match="incomplete RES weather year 1997"):
        national_res_generation(tmp_path, capacities, CLUSTERS, [1996, 1997])


def test_planning_and_hourly_export_share_italian_pv_chronology(tmp_path, monkeypatch):
    import hashlib
    import json

    from planning.tyndp_profiles import national_res_generation
    from timeseries import export_tyndp2024_timeseries as exporter
    from tyndp_common.sources import ITALIAN_PV_POLICY, italian_pv_path
    directory = tmp_path / "raw/res/tyndp2024/2030"
    directory.mkdir(parents=True)
    stamps = pd.date_range("2001-01-01", periods=8760, freq="h")
    frame = pd.concat([pd.DataFrame(dict(country="IT", zone="ITN1", Date=stamps.strftime("%d.%m."),
        Hour=stamps.hour + 1, climate_year=year, solar=.2, solar_utility=.2, solar_rooftop=.3,
        wind_onshore=.1, wind_offshore=0.)) for year in (1996, 1997)], ignore_index=True)
    frame.to_csv(directory / "tyndp2024_res_ITN1_2030.csv", sep=";", index=False)
    capacity = pd.DataFrame(dict(country="IT", zone="ITN1", technology=["pv", "pv_rooftop", "onwind"],
                                 capacity_mw=[10., 20., 30.]))
    archive = italian_pv_path(tmp_path, 2030)
    archive.parent.mkdir(parents=True)
    corrected = np.stack([np.arange(8760) / 10000, np.arange(8760) / 20000])
    np.savez_compressed(archive, weather_years=np.array([1996, 1997]), pv=corrected, pv_rooftop=corrected * 2)
    archive.with_suffix(".json").write_text(json.dumps(dict(status="complete", policy=ITALIAN_PV_POLICY,
        target_year=2030, weather_years=[1996, 1997], sources=[], sha256=hashlib.sha256(archive.read_bytes()).hexdigest())))
    source_capacity = capacity.copy()
    source_capacity.technology = ["solar_pv", "solar_rooftop", "wind_onshore"]
    monkeypatch.setattr(exporter, "load_res_capacity_rows", lambda *args: source_capacity)
    hourly = exporter.source_res_generation(tmp_path, 2030, [1996, 1997])
    planning = national_res_generation(directory, capacity, CLUSTERS, [1996, 1997])
    for index, year in enumerate((1996, 1997)):
        for tech, factor in (("pv", 1), ("pv_rooftop", 2)):
            np.testing.assert_array_equal(planning[tech][year].IT, corrected[index] * factor)
            np.testing.assert_array_equal(hourly["IT"][tech][index], planning[tech][year].IT)
        np.testing.assert_allclose(planning["onwind"][year].IT, 3.)


def _load_export(country: str, zone: str, value: float, copies: int = 1) -> pd.DataFrame:
    dates = pd.date_range("2001-01-01", periods=8760, freq="h")
    one = pd.DataFrame(
        {"country": country, "zone": zone, "Date": dates.strftime("%d.%m."), "Hour": dates.hour, "Year": 2001, "Demand": value}
    )
    return pd.concat([one] * copies, ignore_index=True)


def test_national_load_adds_market_nodes_but_rejects_repeated_hours(tmp_path):
    from planning.tyndp_profiles import national_load

    _load_export("DE", "DE00", 10.0).to_csv(tmp_path / "tyndp2024_load_DE00_2030.csv", sep=";", index=False)
    _load_export("LU", "LUG1", 2.0).to_csv(tmp_path / "tyndp2024_load_LUG1_2030.csv", sep=";", index=False)
    load = national_load(tmp_path, 2030, CLUSTERS, [2001])
    assert np.allclose(load[2001]["A2"].to_numpy(), 12.0)

    # A mislabelled export: two sheets share the IE00 label (Israel + Ireland in TYNDP 2024 NT 2030).
    _load_export("IE", "IE00", 5.0, copies=2).to_csv(tmp_path / "tyndp2024_load_IE00_2030.csv", sep=";", index=False)
    with pytest.raises(ValueError, match="tyndp2024_load_IE00_2030.csv repeats 8760 hours"):
        national_load(tmp_path, 2030, CLUSTERS, [2001])


def test_weather_year_selection_picks_distinct_extremes_and_a_typical_year():
    hours = 8760
    rng = np.random.default_rng(0)
    load, generation = {}, {"pv": {}, "onwind": {}}
    for i, wy in enumerate([2001, 2002, 2003, 2004, 2005]):
        base = 1000.0 + 50.0 * rng.standard_normal(hours)
        load[wy] = pd.DataFrame({"A": base, "B": base * 0.5})
        wind = np.full(hours, 300.0 + 30.0 * i)
        if wy == 2002:
            wind[:400] = 0.0  # long calm period
        generation["onwind"][wy] = pd.DataFrame({"A": wind, "B": wind * (2.0 if wy == 2004 else 0.5)})
        generation["pv"][wy] = pd.DataFrame({"A": np.full(hours, 100.0), "B": np.full(hours, 50.0)})
    capacity = pd.DataFrame({"technology": ["pv", "onwind"], "capacity_mw": [1000.0, 1000.0]})
    metrics = weather_year_metrics(load, generation, capacity, ["A", "B"], rolling_hours=168, low_quantile=0.05)
    selection = select_weather_years(
        metrics, {"typical": 0.7, "high_residual_load": 0.1, "low_residual_load": 0.1, "spatial_imbalance": 0.1}
    )
    chosen = dict(zip(selection["role"], selection["weather_year"]))
    assert chosen["high_residual_load"] == 2002
    assert len(set(chosen.values())) == 4
    assert selection["weight"].sum() == pytest.approx(1.0)


def test_block_helpers_and_weeks():
    hourly = np.arange(8760, dtype=float)[None, :]
    assert block_reduce(hourly, 3)[0, 0] == pytest.approx(1.0)
    assert block_reduce(hourly, 3, how="sum")[0, 0] == pytest.approx(3.0)
    # 2030 starts on a Tuesday: the first week closes on Sunday, 6 January, 23:00.
    weeks = block_week(3, 2030)
    assert weeks.min() == 1 and weeks.max() == 53 and len(weeks) == 2920
    assert week_of_timestep(np.array([1, 144, 145, 8760]), 2030).tolist() == [1, 1, 2, 53]
    # 2040 starts on a Sunday and drops 29 February from the 8760 model hours.
    assert week_of_timestep(np.array([24, 25, 8760]), 2040).tolist() == [1, 2, 54]


@pytest.mark.parametrize("year", [2030, 2040])
def test_weeks_close_at_the_fcruc_hydrogen_anchors(year):
    from tyndp_common.settings import FCUC_REPO
    src = FCUC_REPO / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    data = pytest.importorskip("fc_ruc_dcopf.data")
    storage = pytest.importorskip("fc_ruc_dcopf.storage")
    timesteps = np.arange(1, 8761)
    stamps = list(data.canonical_model_timestamps(year, timesteps))
    anchors = set(storage.hydrogen_weekly_anchor_timestamps(stamps))
    closes = [stamp in anchors for stamp in stamps[:-1]]
    weeks = week_of_timestep(timesteps, year)
    assert closes == (np.diff(weeks) == 1).tolist()


def test_line_discretisation_uses_threshold():
    lines = pd.DataFrame(
        {"s_nom_mw": [1000.0, 1000.0, 1000.0], "s_opt_mw": [1000.0, 1000.0 + 1700 * 1.2, 1000.0 + 1700 * 1.4]}
    )
    assert discretise_lines(lines, 1700.0, 0.3).tolist() == [0, 1, 2]


def test_crosswalk_shares_by_raw_buses():
    previous = pd.DataFrame({"bus_id": ["r1", "r2", "r3", "r4"], "bus_id_red": ["A", "A", "A", "B"]})
    current = pd.DataFrame({"bus_id": ["r1", "r2", "r3", "r4"], "bus_id_red": ["C", "C", "D", "D"]})
    table = crosswalk(previous, current).set_index(["previous", "current"])["share"]
    assert table[("A", "C")] == pytest.approx(2 / 3)
    assert table[("B", "D")] == pytest.approx(1.0)


def test_planned_gas_rows_use_normal_variant_parameters():
    generators = pd.DataFrame(
        {
            "generator_id": ["g1", "g2", "n1"],
            "bus_id": ["a", "b", "a"],
            "country": ["X", "X", "X"],
            "sync_area": ["CESA"] * 3,
            "category": ["thermal"] * 3,
            "fuel_type": ["Gas", "Gas", "Nuclear"],
            "technology": ["CCGT", "CCGT", "NUCLEAR"],
            "p_min_mw": [30.0, 40.0, 500.0],
            "p_max_mw": [100.0, 100.0, 1000.0],
            "p_max_total_mw": [100.0, 300.0, 1000.0],
            "forced_outage_rate": [0.05, 0.05, 0.1],
            "variable_cost_eur_per_mwh": [90.0, 100.0, 10.0],
            "startup_cost_eur": [10000.0, 10000.0, 1.0e5],
            "h_s": [5.0, 5.0, 6.0],
            "s_nom_mva": [100.0, 100.0, 1100.0],
            "is_synchronous": [True, True, True],
        }
    )
    planned_map = {"ccgt": {"fuel_type": "Gas", "technology": "CCGT"}}
    templates = gas_templates(generators, planned_map)
    x = templates[templates["model_country"].eq("X")].iloc[0]
    assert x["var_cost_eur_per_mwh"] == pytest.approx(97.5)  # capacity weighted
    assert x["p_min_pu"] == pytest.approx(0.375)
    static = SimpleNamespace(
        generators=generators,
        buses=pd.DataFrame(
            {"bus_id": ["a", "b"], "country": ["X", "X"], "sync_area": ["CESA", "CESA"], "is_dc": [False, False]}
        ),
    )
    targets = pd.DataFrame({"model_country": ["X"], "carrier": ["ccgt"], "upper_mw": [500.0]})
    costs = SimpleNamespace(carrier_eur_per_mw={"ccgt": 50_000.0})
    brownfield = pd.DataFrame({"bus_id": ["a"], "carrier": ["ccgt"], "capacity_mw": [120.0]})
    table = thermal_table(static, planned_map, templates, brownfield, targets, costs)
    planned = table[table["planned"]].set_index("bus_id")
    assert set(planned.index) == {"a", "b"}
    assert planned.loc["a", "capacity_mw"] == pytest.approx(120.0)
    nuclear = table[~table["planned"]].iloc[0]
    assert nuclear["inertia_mws_per_mw"] == pytest.approx(6.0 * 1100.0 / 1000.0)
    assert nuclear["availability"] == pytest.approx(0.9)


def test_paths_resolve_placeholders(tmp_path):
    settings = {
        "project_root": str(tmp_path / "network"),
        "data_root": str(tmp_path / "data"),
        "network_case": "case",
        "output_root": "{project_root}/planning_cep",
    }
    path = format_path("{output_root}/inputs/costs_{year}.csv", settings, year=2030)
    assert path == tmp_path / "network/planning_cep/inputs/costs_2030.csv"
    assert format_path("{input_root}/costs_{year}.csv", settings, year=2030) == path


def test_prepared_input_root_is_independent_of_local_output_root(tmp_path):
    from copy import deepcopy

    from planning.common import output_dir, variant_domain_dir, year_path

    settings = deepcopy(DEFAULTS)
    settings.update(project_root=str(tmp_path / "source"), data_root=str(tmp_path / "data"),
                    input_root="{project_root}/planning_cep/inputs/deterministic_otero",
                    output_root=str(tmp_path / "local"), export_root=str(tmp_path / "local"))
    inputs = tmp_path / "source/planning_cep/inputs/deterministic_otero"
    assert year_path(settings, "weather_years.selection_csv", 2030) == inputs / "2030/weather_selection.csv"
    assert year_path(settings, "costs.technology_data_csv", 2040) == inputs / "technology_data_v0.13.3/costs_2040.csv"
    assert year_path(settings, "thermal_outages.output_dir", 2040) == inputs / "2040/availability"
    assert output_dir(settings) == tmp_path / "local"
    assert variant_domain_dir(settings, "grid", 2030).is_relative_to(tmp_path / "local")
    settings["output_root"] = str(tmp_path / "another_run")
    assert year_path(settings, "weather_years.selection_csv", 2030).parent == inputs / "2030"


def test_electrolysers_follow_the_load_share_of_their_country():
    from planning.inputs import allocate_electrolysers

    buses = pd.DataFrame({"country": ["XX", "XX", "YY", "YY"], "bus_id": ["a", "b", "c", "d"], "efficiency": 0.68})
    power = pd.Series({"XX": 20.0, "YY": 10.0})
    energy = pd.Series({"a": 1.0, "b": 3.0, "c": 0.0, "d": 0.0})
    allocated = allocate_electrolysers(buses, power, energy, "load_share").set_index("bus_id")
    assert allocated["power_mw"].to_dict() == pytest.approx({"a": 5.0, "b": 15.0, "c": 5.0, "d": 5.0})
    assert "power_mw" not in allocate_electrolysers(buses, power, energy, "optimised")
    with pytest.raises(ValueError):
        allocate_electrolysers(buses, power, energy, "largest_bus")


def test_frequency_security_is_off_by_default():
    from planning.inputs import Carryover, _areas_frame

    buses = pd.DataFrame({"bus_id": ["a", "b"], "sync_area": ["CESA", "GB"], "is_dc": [False, False]})
    settings = {key: value for key, value in DEFAULTS.items()}
    areas = _areas_frame(settings, buses, Carryover()).set_index("area")
    assert (areas["inertia_required_mws"] == 0.0).all() and (areas["reserve_mw"] == 0.0).all()
    assert not areas["si_enabled"].any()

    stability = dict(DEFAULTS["stability"], enabled=True)
    with pytest.raises(ValueError):
        _areas_frame(dict(settings, stability=stability), buses, Carryover())
    stability["synthetic_inertia"] = {"enabled": True, "cost_eur_per_mws_a": 1.0}
    areas = _areas_frame(dict(settings, stability=stability), buses, Carryover()).set_index("area")
    assert areas.loc["CESA", "inertia_required_mws"] == pytest.approx(25.0 * 3000.0)
    assert areas.loc["CESA", "reserve_mw"] == pytest.approx(4000.0)


def test_normal_variant_allocation_is_read_and_checked(tmp_path):
    from planning.inputs import read_electrolyser_allocation

    buses = pd.DataFrame({"country": ["XX", "XX", "XX"], "bus_id": ["a", "b", "c"], "efficiency": 0.68})
    power = pd.Series({"XX": 20.0})
    path = tmp_path / "electrolyser_bus.csv"
    pd.DataFrame({"country": "XX", "connection_bus_id": ["a", "b"], "power_mw": [5.0, 15.0]}).to_csv(
        path, sep=";", index=False
    )
    allocated = read_electrolyser_allocation(path, buses, power).set_index("bus_id")
    assert allocated["power_mw"].to_dict() == pytest.approx({"a": 5.0, "b": 15.0, "c": 0.0})
    with pytest.raises(ValueError):
        read_electrolyser_allocation(path, buses, pd.Series({"XX": 30.0}))
    pd.DataFrame({"country": "XX", "connection_bus_id": ["z"], "power_mw": [20.0]}).to_csv(path, sep=";", index=False)
    with pytest.raises(ValueError):
        read_electrolyser_allocation(path, buses, power)


def test_optimised_electrolysers_are_capped_per_bus():
    from planning.inputs import allocate_electrolysers

    buses = pd.DataFrame(
        {
            "country": ["XX"] * 5 + ["YY"] * 2,
            "bus_id": ["a", "b", "c", "d", "e", "f", "g"],
            "efficiency": 0.68,
        }
    )
    power = pd.Series({"XX": 20.0, "YY": 10.0})
    capped = allocate_electrolysers(buses, power, pd.Series(dtype=float), "optimised", 0.25).set_index("bus_id")
    # A quarter of the country power, but 1/2 for the two-bus country YY.
    assert capped["max_mw"].to_dict() == pytest.approx(
        {"a": 5.0, "b": 5.0, "c": 5.0, "d": 5.0, "e": 5.0, "f": 5.0, "g": 5.0}
    )
    assert "power_mw" not in capped
    with pytest.raises(ValueError):
        allocate_electrolysers(buses, power, pd.Series(dtype=float), "optimised", 0.0)


def _write_case_cells(tmp_path: Path, bus_ids: list[str]) -> tuple[Path, Path]:
    """Two-cell RES preprocessing output whose cells sit on the given buses."""
    import xarray as xr

    cells_dir, atlite_dir = tmp_path / "cells", tmp_path / "atlite"
    cells_dir.mkdir(parents=True)
    atlite_dir.mkdir(parents=True)
    index = [[0, 1]]
    potential = [[10.0, 20.0]]
    data = {"onshore_bus_index": (("y", "x"), index), "offshore_bus_index": (("y", "x"), index)}
    for technology in ("pv", "onwind", "offwind"):
        data[f"{technology}_p_nom_max_mw"] = (("y", "x"), potential)
        data[f"{technology}_scenario_capacity_mw"] = (("y", "x"), [[1.0, 2.0]])
    xr.Dataset(data, coords={"lat": ("y", [40.0]), "lon": ("x", [9.0, 9.5])}).to_netcdf(cells_dir / "res_capacity_cells.nc")
    pd.DataFrame({"bus_index": [0, 1], "bus_id": bus_ids}).to_csv(cells_dir / "res_bus_lookup.csv", index=False)
    cf = (("y", "x"), [[0.2, 0.3]])
    xr.Dataset({"resource_class_reference_cf_pv": cf, "resource_class_reference_cf_onwind": cf}).to_netcdf(
        atlite_dir / "availability_onshore.nc"
    )
    xr.Dataset({"resource_class_reference_cf_offwind": cf}).to_netcdf(atlite_dir / "availability_offshore.nc")
    return cells_dir, atlite_dir


def test_stale_res_cells_on_dc_terminals_are_excluded_from_siting(tmp_path):
    """Older preprocessing put cells on DC buses; planning reports and drops them."""
    buses = pd.DataFrame(
        {"bus_id": ["ISLAND_SARDINIA", "cl_dc_keep_way/1"], "country": ["IT", "IT"], "is_dc": [False, True]}
    )
    cells_dir, atlite_dir = _write_case_cells(tmp_path / "ac", ["ISLAND_SARDINIA", "ISLAND_SARDINIA"])
    cells, report = ac_siting_cells(rc.read_case_cells(cells_dir, atlite_dir, buses), buses, Carryover())
    assert set(cells["bus_id"]) == {"ISLAND_SARDINIA"} and len(cells) == 6
    assert report["excluded_dc_cell_count"] == 0

    stale_dir, stale_atlite = _write_case_cells(tmp_path / "stale", ["ISLAND_SARDINIA", "cl_dc_keep_way/1"])
    stale = rc.read_case_cells(stale_dir, stale_atlite, buses)
    assert len(stale) == 6
    cells, report = ac_siting_cells(stale, buses, Carryover())
    assert set(cells["bus_id"]) == {"ISLAND_SARDINIA"} and len(cells) == 3
    assert report["excluded_dc_cell_count"] == 3
    assert report["excluded_dc_potential_mw"] == pytest.approx(60.0)
