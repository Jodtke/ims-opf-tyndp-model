from __future__ import annotations

from weather_year_weights.weather_year_reduction import _discover_single_year_input_paths


def test_weather_reduction_discovers_country_load(tmp_path) -> None:
    model = "res_ward_128k"
    filename = "disaggregated_load_country_bus_load_pop40_gdp60.csv"
    expected = tmp_path / "load" / "target_year_2030" / model / filename
    for candidate in (expected, expected.parent.parent / "res_ward_256k" / filename):
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text("input\n", encoding="utf-8")

    discovered = _discover_single_year_input_paths(tmp_path, 2030, grid_token=model)

    assert discovered == {"DIRECT_LOAD": expected}
