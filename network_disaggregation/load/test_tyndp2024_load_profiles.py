from __future__ import annotations

import numpy as np

from load import tyndp2024_load_profiles as module


def test_hourly_load_profile_recovers_only_missing_export_metadata(tmp_path, monkeypatch):
    source = tmp_path / "tyndp2024_load_AT00_2030.csv"
    source.write_text(
        "country;zone;scenario;target_year;Date;Hour;Year;Demand\nAT;AT00;;;01.01.;0;1982;10\n", encoding="utf-8"
    )
    captured = []

    def cube(frame, **kwargs):
        captured.append(frame)
        return np.array([[10.0, 30.0]])

    monkeypatch.setattr(module, "frame_to_cube", cube)
    args = dict(target_year=2030, weather_years=[1982], scenario="National Trends")
    assert module.hourly_load_profile(source, **args) is None
    country, zone, profile, audit = module.hourly_load_profile(source, recover_export_metadata=True, **args)
    assert (country, zone) == ("AT", "AT00")
    assert profile.mean() == 20
    assert captured[0].target_year.iloc[0] == 2030
    assert audit["source_metadata_recovery"]["scenario"]["value"] == "National Trends"
    source.write_text(
        "country;zone;scenario;target_year;Date;Hour;Year;Demand\nAT;AT00;National Trends;2040;01.01.;0;1982;10\n",
        encoding="utf-8",
    )
    assert module.hourly_load_profile(source, recover_export_metadata=True, **args) is None
    assert len(captured) == 1
