import pandas as pd
import pytest

from planning.thermal_parameters import complete_gas_parameters


def donors():
    return pd.DataFrame({"country": ["DE", "FR", "IT"], "year": [2030] * 3,
                         "fuel_type": ["Gas"] * 3, "plant_type": ["CCGT", "CCGT", "OCGT"],
                         "installed_capacity": [100., 300., 900.], "n_units": [1., 6., 9.],
                         "min_power_rel": [40., 20., 50.], "for_rel": [4., 8., 30.],
                         "ramp_up_rate_mwh_per_h": [10., 20., 90.],
                         "ramp_down_rate_mwh_per_h": [20., 30., 90.]})


def groups():
    return pd.DataFrame({"group_id": ["swiss_retained"], "country": ["CH"],
                         "raw_fuel_type": ["Gas"], "raw_plant_type": ["CCGT"],
                         "cap_total_mw": [55.], "n_units": [1.]})


@pytest.mark.parametrize("country", ["CH", "NO", "SE"])
def test_missing_ccgt_uses_capacity_weighted_ccgt_and_relative_ramps(country):
    source = donors()
    fleet = groups().assign(country=country, group_id=f"{country}_retained")
    result, provenance = complete_gas_parameters(source, fleet, 2030, [country])
    pd.testing.assert_frame_equal(result.iloc[:3].reset_index(drop=True), source)
    row = result.iloc[-1]
    assert row.country == country and row.installed_capacity == 55. and row.n_units == 1.
    assert row.min_power_rel == pytest.approx(25.)
    assert row.for_rel == pytest.approx(7.)
    assert row.ramp_up_rate_mwh_per_h == pytest.approx((.25 * .1 + .75 * .4) * 55.)
    assert [d["weight"] for d in provenance[0]["donors"]] == [.25, .75]
    assert provenance[0]["recipient_group_ids"] == [f"{country}_retained"]
    again, evidence = complete_gas_parameters(result, fleet, 2030, [country])
    pd.testing.assert_frame_equal(again, result)
    assert evidence == []


def test_historical_swiss_ccgt_has_priority_but_other_gas_technologies_do_not():
    historical = donors().iloc[[2]].copy()
    historical["country"] = "CH"
    fallback, evidence = complete_gas_parameters(donors(), groups(), 2030, ["CH"], historical)
    assert evidence[0]["donor_kind"] == "target_year_same_technology"
    historical["plant_type"] = "CCGT"
    result, evidence = complete_gas_parameters(donors(), groups(), 2030, ["CH"], historical)
    assert result.iloc[-1].min_power_rel == 50.
    assert evidence[0]["donor_kind"] == "historical_same_country_and_technology"


def test_unselected_countries_and_existing_swiss_parameters_remain_untouched():
    source = donors()
    result, evidence = complete_gas_parameters(source, groups(), 2030, [])
    pd.testing.assert_frame_equal(result, source)
    assert evidence == []
    source.loc[0, "country"] = "CH"
    result, evidence = complete_gas_parameters(source, groups(), 2030, ["CH"])
    pd.testing.assert_frame_equal(result, source)
    assert evidence == []


def test_missing_or_invalid_same_technology_donors_fail():
    source = donors()
    with pytest.raises(ValueError, match="No same-technology"):
        complete_gas_parameters(source.iloc[[2]], groups(), 2030, ["CH"])
    source.loc[0, "installed_capacity"] = 0.
    with pytest.raises(ValueError, match="positive finite"):
        complete_gas_parameters(source, groups(), 2030, ["CH"])


def test_donors_are_limited_to_modeled_countries_and_uk_alias_is_resolved():
    source = donors()
    source.loc[1, "country"] = "UK"
    result, evidence = complete_gas_parameters(source, groups(), 2030, ["CH"], donor_countries=["GB"])
    assert result.iloc[-1].min_power_rel == 20.
    assert [d["country"] for d in evidence[0]["donors"]] == ["UK"]


def test_export_adds_authorised_missing_row_and_provenance(tmp_path):
    import json
    from types import SimpleNamespace
    from planning.artifacts import file_sha256
    from planning.export_cep import export_powerplants
    from planning.tests.test_planning_export import make_settings, CASE

    settings = make_settings(tmp_path)
    settings["thermal_parameter_imputation"] = {"countries": ["CH"], "historical_csv": None}
    source = tmp_path / "powerplants"
    thermal = source / f"target_year_2030/{CASE}/thermal"
    thermal.mkdir(parents=True)
    template = groups().assign(country="DE", bus_id="old", fuel_code="B04", tech_norm="CCGT",
                               chp=False, installed_capacity_mw=55.)
    template.to_csv(thermal / "thermal_groups.csv", sep=";", index=False)
    parameter_path = source / "thermal_parameters_2030_consolidated.csv"
    donors().to_csv(parameter_path, sep=";", index=False)
    before = file_sha256(parameter_path)
    result = SimpleNamespace(gas=pd.DataFrame({"bus_id": ["CH_bus"], "carrier": ["ccgt"],
                                              "model_country": ["CH"], "optimal_mw": [55.]}))
    export_powerplants(settings, 2030, result)
    exported = pd.read_csv(tmp_path / "powerplants_cep" / parameter_path.name, sep=";")
    assert exported.iloc[-1].country == "CH" and exported.iloc[-1].installed_capacity == 55.
    provenance = json.loads((tmp_path / "powerplants_cep/thermal_parameters_2030_imputation.json").read_text())
    assert provenance["source_sha256"] == before == file_sha256(parameter_path)
    assert len(provenance["estimates"]) == 1
    # A later source supplies the Swiss parameters: do not retain the old claim.
    exported.to_csv(parameter_path, sep=";", index=False)
    export_powerplants(settings, 2030, result)
    refreshed = json.loads((tmp_path / "powerplants_cep/thermal_parameters_2030_imputation.json").read_text())
    assert refreshed["estimates"] == []
    assert refreshed["source_sha256"] == refreshed["output_sha256"] == file_sha256(parameter_path)


@pytest.mark.parametrize("bad", [float("nan"), -1., 101.])
def test_invalid_donor_percentages_are_rejected(bad):
    source = donors()
    source.loc[0, "for_rel"] = bad
    with pytest.raises(ValueError, match="parameter"):
        complete_gas_parameters(source, groups(), 2030, ["CH"])
