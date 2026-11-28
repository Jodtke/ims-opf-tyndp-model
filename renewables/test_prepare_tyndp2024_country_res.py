from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from renewables import prepare_tyndp2024_country_res as preparation
from renewables.prepare_tyndp2024_country_res import non_leap_hour_index, prepare_country_res, rebuild_load_peak_tables


def test_annual_pv_preserves_energy_with_caps_and_night_zeros():
    raw = np.array([[0., 0.], [8., 1.], [1., 4.], [0., 0.]])
    capacity = np.array([10., 5.])
    corrected, alpha = preparation.calibrate_annual_pv(raw, capacity, 25.)
    assert alpha > 1
    assert corrected.sum() == pytest.approx(25., abs=1e-9)
    assert np.all(corrected <= capacity)
    assert np.all(corrected[raw == 0] == 0)
    assert corrected[1, 0] == 10.  # Saturation must be included in the energy fit.
    np.testing.assert_array_equal(raw, [[0., 0.], [8., 1.], [1., 4.], [0., 0.]])


def test_annual_pv_rejects_impossible_energy_and_invalid_weather():
    with pytest.raises(ValueError, match="daylight capacity ceiling"):
        preparation.calibrate_annual_pv(np.array([[0.], [1.]]), np.array([2.]), 3.)
    with pytest.raises(ValueError, match="Invalid"):
        preparation.calibrate_annual_pv(np.array([[np.nan]]), np.array([2.]), 1.)
    result, alpha = preparation.calibrate_annual_pv(np.zeros((4, 1)), np.array([2.]), 0.)
    assert not result.any() and alpha == 0.


def test_italian_pv_archive_identity_and_year_selection(tmp_path):
    import hashlib

    from tyndp_common.sources import ITALIAN_PV_POLICY, italian_pv_identity, read_italian_pv
    path = tmp_path / "italian_pv_hourly_2030.npz"
    values = np.stack([np.arange(8760), np.arange(8760) * 2.])
    np.savez_compressed(path, weather_years=np.array([1996, 1997]), pv=values, pv_rooftop=values * .5)
    source = tmp_path / "source.csv"
    source.write_text("source")
    metadata = dict(policy=ITALIAN_PV_POLICY, status="complete", target_year=2030,
                    weather_years=[1996, 1997], sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    sources=[dict(path=str(source), size=source.stat().st_size, mtime_ns=source.stat().st_mtime_ns)])
    path.with_suffix(".json").write_text(json.dumps(metadata))
    corrected = read_italian_pv(path, [1997, 1996])
    np.testing.assert_array_equal(corrected["pv"], values[::-1])
    with pytest.raises(ValueError, match="lacks weather years"):
        read_italian_pv(path, [2000])
    source.write_text("changed source")
    with pytest.raises(ValueError, match="source change"):
        italian_pv_identity(path)
    metadata["sources"] = []
    path.with_suffix(".json").write_text(json.dumps(metadata))
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="differs from its manifest"):
        italian_pv_identity(path)


def peak_fixture(year=1982):
    first = pd.Timestamp(f"{year}-01-01", tz="UTC")
    last = pd.Timestamp(f"{year}-12-31 23:00", tz="UTC")
    ends = pd.date_range(first.normalize(), last.normalize() + pd.Timedelta(days=7), freq="W-MON")
    ends = ends[ends - pd.Timedelta(days=7) < last]
    calendar = pd.DataFrame({
        "Year": ends.isocalendar().year.to_numpy(), "Week": ends.isocalendar().week.to_numpy(),
        "Week_End": ends.strftime("%Y-%m-%d"),
    })
    countries = pd.DataFrame({"Country": ["DE", "IE", "CY"], "Country_raw": ["DE", "IE", "CY"]})
    long_calendar = countries.merge(pd.DataFrame({"week_end": calendar.Week_End}), how="cross")
    return dict(
        weather_years=[year], load_columns=["DE", "IE"], country_calendar=long_calendar,
        system_calendar=calendar.loc[calendar.Year.eq(year)].copy(),
        load_profiles={"DE": np.full((1, 8760), 100.0), "IE": np.full((1, 8760), 10.0),
                       "IL": np.full((1, 8760), 1e6)},
        h2_profiles={"DE": np.full((1, 8760), 34.0)}, efficiencies={"DE": 0.68},
        electrolyser_power_mw={"DE": 1000.0}, res_profiles={},
    )


def test_rebuild_preserves_scope_h2_and_closed_monday_boundary():
    inputs = peak_fixture()
    inputs["load_profiles"]["DE"][0, 72] = 500  # Monday Jan 4 00:00: belongs to the preceding slot.
    inputs["load_profiles"]["DE"][0, 73] = 600  # Monday 01:00: belongs to the next slot.
    solar = np.zeros((1, 8760))
    solar[0, 35] = 80
    csp = np.zeros_like(solar)
    csp[0, 35] = 40
    inputs["res_profiles"] = {"DE": {"pv": solar, "csp": csp}}
    load, long, wide, metadata = rebuild_load_peak_tables(**inputs)
    assert list(load.columns) == ["Timestamp", "DE", "IE"]
    assert len(load) == 8760
    assert set(long.Country) == {"DE", "IE", "CY"}
    assert metadata["ignored_extra_raw_countries"] == ["IL"]
    assert metadata["absent_load_outside_load_wide"] == ["CY"]
    assert wide.iloc[0].timestamp == "1982-01-04T00:00:00Z"
    assert wide.iloc[1].timestamp == "1982-01-04T01:00:00Z"
    assert wide.iloc[0].system_peak_h2_load == 50
    assert wide.iloc[0].system_peak_gen == 120  # Separate maximum, not generation at the residual peak.
    assert wide.iloc[0].system_peak_solar_gen == 120  # CSP remains part of total solar.
    first = long[long.week_end.eq("1982-01-04")]
    assert first.peak_timestamp.nunique() == 1
    assert first.residual_load.sum() == wide.iloc[0].system_peak_resload == 560
    assert first.total_gen.sum() == 0
    assert long.loc[long.Country.eq("CY"), ["load", "load_h2", "total_gen"]].to_numpy().sum() == 0


def test_rebuild_uses_earliest_tie_and_keeps_final_2016_hours_without_2017_source():
    inputs = peak_fixture(2016)
    _, long, wide, metadata = rebuild_load_peak_tables(**inputs)
    assert metadata["source_weather_years"] == [2016]
    assert metadata["source_hours"] == 8760
    assert metadata["boundary_iso_years"] == [2017]
    assert metadata["res_source_calendar"]["imputed_hours_by_weather_year"] == {"2016": 24}
    assert wide.iloc[0].timestamp == "2016-01-01T00:00:00Z"
    assert wide.iloc[-1].Week_End == "2017-01-02"
    assert wide.iloc[-1].Year == 2017
    assert wide.iloc[-1].timestamp == "2016-12-26T01:00:00Z"
    assert set(long.weather_year) == {2016}
    assert len(long) == 3 * len(wide)


def test_rebuild_rejects_missing_real_load_and_invalid_h2_efficiency():
    inputs = peak_fixture()
    inputs["load_profiles"].pop("IE")
    with pytest.raises(ValueError, match="No corrected raw load.*IE"):
        rebuild_load_peak_tables(**inputs)
    inputs = peak_fixture()
    inputs["efficiencies"] = {}
    with pytest.raises(ValueError, match="H2 efficiency for DE"):
        rebuild_load_peak_tables(**inputs)
    inputs["h2_profiles"]["DE"].fill(0)
    with pytest.raises(ValueError, match="H2 efficiency for DE"):
        rebuild_load_peak_tables(**inputs)


def test_rebuild_keeps_excluded_cy_zero_even_with_raw_load_h2_and_res():
    inputs = peak_fixture()
    inputs["load_profiles"]["CY"] = np.full((1, 8760), 1000.0)
    inputs["h2_profiles"]["CY"] = np.full((1, 8760), 38.0)
    inputs["res_profiles"]["CY"] = {"pv": np.full((1, 8760), 500.0)}
    _, long, wide, metadata = rebuild_load_peak_tables(**inputs)
    fields = ["load", "load_h2", "total_gen", "residual_load", "wind_onshore_gen", "wind_offshore_gen", "solar_gen"]
    assert (long.loc[long.Country.eq("CY"), fields].to_numpy() == 0).all()
    assert wide.system_peak_load.eq(110).all()
    assert wide.system_peak_h2_load.eq(50).all()
    assert wide.system_peak_gen.eq(0).all()
    assert metadata["zero_placeholder_source_countries"] == ["CY"]
    # A future explicit scope expansion must supply valid H2 data too.
    inputs["load_columns"].append("CY")
    inputs["electrolyser_power_mw"]["CY"] = 1.0
    with pytest.raises(ValueError, match="H2 efficiency for CY"):
        rebuild_load_peak_tables(**inputs)


def test_rebuild_rejects_unrecognised_country_outside_load_scope():
    inputs = peak_fixture()
    inputs["country_calendar"] = inputs["country_calendar"].replace({"CY": "FR"})
    with pytest.raises(ValueError, match="outside the active load-wide scope.*FR"):
        rebuild_load_peak_tables(**inputs)


@pytest.mark.parametrize("declared_power", [None, 0.0])
def test_h2_demand_without_electrolyser_capacity_is_not_electric_load(declared_power):
    inputs = peak_fixture()
    inputs["h2_profiles"]["IE"] = np.full((1, 8760), 7386.0)
    if declared_power is not None:
        inputs["electrolyser_power_mw"]["IE"] = declared_power
        inputs["efficiencies"]["IE"] = 0.68
    _, long, wide, metadata = rebuild_load_peak_tables(**inputs)
    assert long.loc[long.Country.eq("IE"), "load_h2"].eq(0).all()
    assert wide.system_peak_h2_load.eq(50).all()
    assert metadata["h2_demand_without_domestic_electrolysis"] == ["IE"]


def test_rebuild_rejects_uncovered_last_source_hours():
    inputs = peak_fixture(2016)
    inputs["country_calendar"] = inputs["country_calendar"].loc[lambda frame: frame.week_end.le("2016-12-26")]
    with pytest.raises(ValueError, match="cover the full source calendar"):
        rebuild_load_peak_tables(**inputs)


def test_explicit_rebuild_publishes_matching_long_copies_and_current_manifest(monkeypatch, tmp_path):
    inputs = peak_fixture()
    inputs["load_profiles"]["CY"] = np.full((1, 8760), 1000.0)
    inputs["h2_profiles"]["CY"] = np.full((1, 8760), 38.0)
    inputs["res_profiles"]["CY"] = {"pv": np.full((1, 8760), 500.0)}
    data_root, project_root = tmp_path / "DATA", tmp_path / "opf"
    load_path = data_root / "load/tyndp2024/load_hourly_wide_2030_tyndp2024.csv"
    system_path = data_root / "residual_load/tyndp2024/res_load_system_peak_wide_2030_tyndp2024.csv"
    long_path = project_root / "renewables/res_load_country_long_2030_tyndp2024.csv"
    electrolyser_path = data_root / "raw/h2/tyndp2024/electrolyser_power_2030_tyndp2024.csv"
    for path in (load_path, system_path, long_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Timestamp": ["1982-01-01T00:00:00Z"], "DE": [999999], "IE": [999999]}).to_csv(load_path, sep=";", index=False)
    inputs["system_calendar"].assign(system_peak_load=999999).to_csv(system_path, sep=";", index=False)
    inputs["country_calendar"].assign(load=999999).to_csv(long_path, sep=";", index=False)
    electrolyser_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"country": ["DE"], "power_mw": [1000.0], "eff": [0.68]}).to_csv(electrolyser_path, sep=";", index=False)
    monkeypatch.setattr(preparation, "WEATHER_YEARS", (1982,))
    monkeypatch.setattr(preparation, "load_source_demand", lambda *_: (inputs["load_profiles"], [], []))
    monkeypatch.setattr(preparation, "load_h2_source_profiles", lambda *_: (inputs["h2_profiles"], inputs["efficiencies"], []))
    monkeypatch.setattr(preparation, "source_res_generation", lambda *_: inputs["res_profiles"])
    monkeypatch.setattr("sys.argv", [
        "prepare", "--target-year", "2030", "--data-root", str(data_root), "--project-root", str(project_root),
        "--weather-years", "1982", "--rebuild-load-peaks",
    ])
    preparation.main()
    load = pd.read_csv(load_path, sep=";")
    assert len(load) == 8760 and load.DE.eq(100).all() and load.IE.eq(10).all()
    assert long_path.read_bytes() == system_path.with_name(long_path.name).read_bytes()
    manifest_path = project_root / "renewables/country_source/res_generation_country_weekly_peak_2030_tyndp2024.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2 and manifest["peak_selection_rebuilt"] is True
    assert manifest["res_source_calendar"]["version"] == 1
    assert manifest["res_source_calendar"]["policy"] == "osmose_repeat_dec30"
    assert manifest["rebuild_load_peaks"]["source_hours"] == 8760
    assert manifest["rebuild_load_peaks"]["boundary_iso_years"] == [1983]
    assert manifest["rebuild_load_peaks"]["zero_placeholder_countries"] == ["CY"]
    res_path = data_root / "res/tyndp2024/res_hourly_wide_2030_tyndp2024.csv"
    res_hourly = pd.read_csv(res_path, sep=";")
    assert list(res_hourly.columns) == ["Timestamp", "DE", "IE", "CY"]
    assert len(res_hourly) == 8760 and res_hourly.CY.eq(0).all()
    assert str(res_path) in manifest["rebuild_load_peaks"]["outputs"]
    assert json.loads(res_path.with_suffix(".manifest.json").read_text())["res_source_calendar"]["version"] == 1
    country_res = pd.read_csv(
        project_root / "renewables/country_source/res_generation_country_weekly_peak_2030_tyndp2024.csv", sep=";"
    )
    assert (country_res.loc[country_res.Country.eq("CY"), list(preparation.GENERATION_COLUMNS.values())].to_numpy() == 0).all()
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("mode", ["--rebuild-load-peaks", "--rebuild-res-hourly-wide"])
def test_canonical_rebuild_refuses_partial_weather_selection(monkeypatch, tmp_path, mode):
    monkeypatch.setattr("sys.argv", [
        "prepare", "--target-year", "2030", "--data-root", str(tmp_path), "--project-root", str(tmp_path),
        "--weather-years", "1982", mode,
    ])
    with pytest.raises(ValueError, match="requires all weather years 1982-2016"):
        preparation.main()
    assert not list(tmp_path.iterdir())


def test_hourly_res_uses_five_corrected_profiles_and_zero_placeholder_scope():
    inputs = peak_fixture(2016)
    profiles = {tech: np.full((1, 8760), value + 0.125)
                for value, tech in enumerate(preparation.GENERATION_COLUMNS, 1)}
    # Corrected arrays already place physical March 1 at hour 1416 and carry
    # the approved Dec-30 repetition. The table must not shift either again.
    profiles["offwind"][0, 1416] = 37.5
    profiles["offwind"][0, -48:] = np.tile(np.arange(24), 2)
    frame = preparation.prepare_res_hourly_wide(
        weather_years=[2016], load_columns=inputs["load_columns"],
        country_calendar=inputs["country_calendar"],
        res_profiles={"DE": profiles, "CY": {"pv": np.full((1, 8760), 999.0)}},
    )
    assert len(frame) == 8760 and not frame.Timestamp.str.startswith("2016-02-29").any()
    assert frame.loc[1416, "Timestamp"] == "2016-03-01T00:00:00Z"
    np.testing.assert_array_equal(frame.DE, sum(profiles.values()).ravel())
    np.testing.assert_array_equal(frame.DE.iloc[-48:-24], frame.DE.iloc[-24:])
    assert frame.IE.eq(0).all() and frame.CY.eq(0).all()
    with pytest.raises(ValueError, match="Invalid hourly RES source DE/pv"):
        preparation.prepare_res_hourly_wide(
            weather_years=[2016], load_columns=inputs["load_columns"],
            country_calendar=inputs["country_calendar"], res_profiles={"DE": {"pv": np.full((1, 8760), np.nan)}},
        )


def test_hourly_only_mode_preserves_load_and_peak_files(monkeypatch, tmp_path):
    inputs = peak_fixture(2016)
    data_root, project_root = tmp_path / "DATA", tmp_path / "opf"
    load_path = data_root / "load/tyndp2024/load_hourly_wide_2030_tyndp2024.csv"
    long_path = project_root / "renewables/res_load_country_long_2030_tyndp2024.csv"
    load_path.parent.mkdir(parents=True)
    long_path.parent.mkdir(parents=True)
    pd.DataFrame({"Timestamp": ["2016-01-01T00:00:00Z"], "DE": [123], "IE": [456]}).to_csv(load_path, sep=";", index=False)
    inputs["country_calendar"].to_csv(long_path, sep=";", index=False)
    original = {path: path.read_bytes() for path in (load_path, long_path)}
    monkeypatch.setattr(preparation, "WEATHER_YEARS", (2016,))
    monkeypatch.setattr(preparation, "source_res_generation", lambda *_: {"DE": {"pv": np.full((1, 8760), 2.75)}})
    def reject_other_sources(*_):
        raise AssertionError("Hourly RES-only refresh must not read raw load or H2")
    monkeypatch.setattr(preparation, "load_source_demand", reject_other_sources)
    monkeypatch.setattr(preparation, "load_h2_source_profiles", reject_other_sources)
    monkeypatch.setattr("sys.argv", [
        "prepare", "--target-year", "2030", "--data-root", str(data_root), "--project-root", str(project_root),
        "--weather-years", "2016", "--rebuild-res-hourly-wide",
    ])
    preparation.main()
    assert all(path.read_bytes() == content for path, content in original.items())
    res_path = data_root / "res/tyndp2024/res_hourly_wide_2030_tyndp2024.csv"
    frame = pd.read_csv(res_path, sep=";")
    assert len(frame) == 8760 and frame.DE.eq(2.75).all() and frame.CY.eq(0).all()
    manifest = json.loads(res_path.with_suffix(".manifest.json").read_text())
    assert manifest["res_source_calendar"]["policy"] == "osmose_repeat_dec30"
    assert manifest["rows"] == 8760
    import hashlib
    assert manifest["output_sha256"] == hashlib.sha256(res_path.read_bytes()).hexdigest()
    assert not list((project_root / "renewables").glob("country_source/*"))
    assert not list(tmp_path.rglob("*.tmp"))


def test_non_leap_hour_index_uses_calendar_fields_for_cross_year_peak() -> None:
    assert non_leap_hour_index(pd.Timestamp("1981-12-31T23:00:00Z")) == 8759
    assert non_leap_hour_index(pd.Timestamp("1984-03-01T00:00:00Z")) == 59 * 24


def test_prepare_country_res_samples_corrected_hourly_generation(monkeypatch, tmp_path) -> None:
    peaks_path = tmp_path / "peaks.csv"
    pd.DataFrame(
        {
            "Country": ["FR", "FR"],
            "Country_raw": ["FR", "FR"],
            "weather_year": [1982, 1982],
            "week": [1, 53],
            "peak_timestamp": ["1982-01-01T01:00:00Z", "1981-12-31T23:00:00Z"],
        }
    ).to_csv(peaks_path, sep=";", index=False)
    pv = np.zeros((1, 8760), dtype=float)
    rooftop = np.zeros_like(pv)
    csp = np.zeros_like(pv)
    onwind = np.zeros_like(pv)
    offwind = np.zeros_like(pv)
    pv[0, [1, 8759]] = [12.0, 34.0]
    rooftop[0, [1, 8759]] = [3.0, 4.0]
    csp[0, [1, 8759]] = [1.0, 2.0]
    onwind[0, [1, 8759]] = [56.0, 78.0]
    offwind[0, [1, 8759]] = [9.0, 10.0]
    monkeypatch.setattr(
        preparation,
        "source_res_generation",
        lambda *_args, **_kwargs: {
            "FR": {"pv": pv, "pv_rooftop": rooftop, "csp": csp, "onwind": onwind, "offwind": offwind}
        },
    )

    result = prepare_country_res(
        data_root=tmp_path,
        load_peaks_csv=peaks_path,
        target_year=2030,
        weather_years=[1982],
    )

    assert "solar_gen" not in result.columns
    assert result["solar_utility_gen"].tolist() == [12.0, 34.0]
    assert result["solar_rooftop_gen"].tolist() == [3.0, 4.0]
    assert result["solar_thermal_gen"].tolist() == [1.0, 2.0]
    assert result["wind_onshore_gen"].tolist() == [56.0, 78.0]
    assert result["wind_offshore_gen"].tolist() == [9.0, 10.0]
