from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from visualisation import build_historical_transmission_profiles as historic
from visualisation import build_historical_maintenance_comparison_figures as thermal


def test_later_withdrawal_outside_period_and_disjoint_current_windows(tmp_path):
    def row(doc, version, status, a, b):
        return dict(
            InstanceCode=doc,
            Version=version,
            OldVersion="false",
            Status=status,
            Type="Planned",
            AssetsCodes="A",
            AssetsTypes="AC Link",
            InAreaMapCode="FR",
            OutAreaMapCode="FR",
            Reason="Foreseen Maintenance",
            **{
                "VersionPublicationTimestamp(UTC)": f"2020-05-0{version}",
                "StartOutage(UTC)": "2020-04-01",
                "EndOutage(UTC)": "2020-06-01",
                "StartTimeSeries(UTC)": a,
                "EndTimeSeries(UTC)": b,
            },
        )

    april, may = [tmp_path / f"2020_{month}_{historic.ARCHIVE}.csv" for month in ("04", "05")]
    pd.DataFrame(
        [
            row("cancel", 1, "Active", "2020-04-21", "2020-04-23"),
            row("keep", 2, "Active", "2020-04-21", "2020-04-22"),
            row("keep", 2, "Active", "2020-04-23", "2020-04-24"),
        ]
    ).to_csv(april, sep="\t", index=False)
    pd.DataFrame([row("cancel", 2, "Withdrawn", "2020-05-01", "2020-05-03")]).to_csv(
        may, sep="\t", index=False
    )
    data, _ = historic.read_notices([april, may], pd.Timestamp("2020-04-20"), pd.Timestamp("2020-04-27"))
    assert data.doc.tolist() == ["keep", "keep"]
    assert (data.end - data.start).sum() == 2 * 24 * 3600


def test_dated_inventory_union_border_partial_ratings_and_unattributed_hours(tmp_path):
    start, end = historic.iso_start(2020), historic.iso_start(2021)
    origin = int(start.timestamp())

    def reg(code, kind, area, mw, a="", b=""):
        return dict(
            AssetCode=code,
            AssetType=kind,
            AreaCode=area,
            AreaMapCode=area,
            AssetStatus="COMMISSIONED",
            **{
                "InstalledCapacity[MW]": mw,
                "ValidityPeriodStart(UTC)": a or start,
                "ValidityPeriodEnd(UTC)": b,
            },
        )

    mid = start + pd.Timedelta(hours=12)
    register = tmp_path / "register.csv"
    pd.DataFrame(
        [
            reg("A", "AC Link", "FR", 100),
            reg("A", "AC Link", "ES", ""),
            reg("D", "DC Link", "ES", "", b=mid),
            reg("D", "DC Link", "ES", 200, a=mid),
        ]
    ).to_csv(register, sep="\t", index=False)

    def notice(doc, a, b, codes, types, maintenance):
        return (doc, origin + a * 3600, origin + b * 3600, codes, types, "ES", "FR", maintenance)

    rows = [
        notice("1", 0, 12, "A", "AC Link", True),
        notice("2", 8, 16, "A", "AC Link", False),
        notice("3", 0, 24, "D", "DC Link", True),
        notice("4", 0, 8, "A/D", "AC Link/DC Link", True),
        notice("5", 0, 4, "", "", False),
    ]
    annual, profile, gaps = historic.build_tables(
        pd.DataFrame(rows, columns=historic.DETAIL), register, {"ES", "FR", "PT"}, start, end
    )

    def week(scope, kind, label="planned"):
        return profile[
            (profile.country == scope)
            & (profile.line_class == kind)
            & (profile["filter"] == label)
            & (profile.week == 1)
        ].iloc[0]

    system = week("MODEL", "AC+DC")
    assert system.line_h == 40
    assert system.registered_line_h == 336
    assert system.mw_h == 100 * 16 + 200 * 12
    assert system.rating_coverage == pytest.approx((336 - 12) / 336)
    assert system.notice_coverage == pytest.approx(44 / 56)
    assert week("MODEL", "AC", "maintenance").line_h == 12
    assert week("ES", "AC").line_h == week("FR", "AC").line_h == week("MODEL", "AC").line_h
    assert week("FR", "AC").registered_mw_h == 16800
    assert np.isnan(week("PT", "AC").line_share) and np.isnan(week("PT", "DC").mw_share)
    assert set(gaps.reason) == {"missing_code", "multiple_codes"}
    extended = annual.query("country=='MODEL' and line_class=='AC' and iso_week==52").iloc[0]
    assert date(2020, 12, 31).isocalendar().week == 53
    assert extended.registered_line_h == extended.elapsed_h == 336


def paper_model():
    return pd.DataFrame([
        dict(target_year=year, model_label=label, profile="w17_w16", guard="eg", week=week,
             available_share=0.95 if label.startswith("n128") else 0.98)
        for year in historic.COMBINED_STUDY_YEARS for label in historic.PAPER_MODELS for week in historic.WEEKS
    ])


def test_comparison_requires_all_guarded_model_weeks(tmp_path):
    model = paper_model()
    path = tmp_path / "model.csv"
    pd.concat([model, model.assign(guard="ng")]).to_csv(path, index=False)
    assert len(historic.read_comparison_model(path)) == len(model)
    model.loc[0, "guard"] = "ng"
    model.to_csv(path, index=False)
    with pytest.raises(ValueError, match="52 weeks"):
        historic.read_comparison_model(path)


@pytest.mark.parametrize("label", ["planned", "maintenance"])
def test_thermal_style_comparison_uses_rated_mw_and_aligns_seasonal_weeks(tmp_path, monkeypatch, label):
    captured = []
    monkeypatch.setattr(thermal, "save_figure", lambda fig, stem, **kw: captured.append((fig, stem)))
    history = pd.DataFrame({
        "week": historic.WEEKS, "line_class": "AC+DC", "rating_coverage": 0.03,
        "mw_share_without_notice": np.linspace(0.85, 0.99, 52), "line_share_without_notice": 0.6,
    })
    history.loc[1, "mw_share_without_notice"] = np.nan
    historic.plot_model_comparison(paper_model(), history, label, tmp_path, ("svg",))
    (figure, stem), = captured
    try:
        assert stem.name == f"relative_available_transmission_capacity_historical_mw_{label}_eg_2025_2030_2040"
        assert [ax.get_title() for ax in figure.axes] == ["2025", "2030", "2040"]
        assert [t.get_text() for t in figure.legends[0].get_texts()] == [*historic.PAPER_MODELS, historic.FILTERS[label]]
        for axis in figure.axes:
            lines = {line.get_label(): line for line in axis.lines}
            series = lines[historic.FILTERS[label]]
            assert list(series.get_xdata()) == list(historic.WEEKS)
            assert series.get_ydata()[16] == pytest.approx(0.85)  # Study week 1 is ISO week 17.
            assert np.isnan(series.get_ydata()[17])
            for net in ("n128", "n256"):
                assert lines[f"{net}-Heur"].get_zorder() > lines[f"{net}-MIP"].get_zorder()
        assert any("registered line-hours" in t.get_text() and "coincide" in t.get_text() for t in figure.texts)
    finally:
        plt.close(figure)


def annual_planned():
    rows = pd.MultiIndex.from_product([[2019, 2020], historic.WEEKS, ["AC", "DC"]],
                                      names=["season", "iso_week", "line_class"]).to_frame(index=False)
    rows = rows.assign(country=historic.SYSTEM, filter="planned", elapsed_h=168,
                       rated_line_h=168, registered_line_h=336)
    rows.loc[rows.season.eq(2020) & rows.iso_week.eq(52), "elapsed_h"] = 336
    rows["mw_h"] = rows.elapsed_h * np.where(rows.line_class.eq("AC"), 1000, 250)
    return rows


def test_planned_stacks_average_seasons_and_keep_unrated_weeks_missing():
    annual = annual_planned()
    ac = annual.line_class.eq("AC")
    annual.loc[ac & annual.season.eq(2020) & annual.iso_week.eq(52), "mw_h"] = 3000 * 336
    annual.loc[ac & annual.iso_week.eq(1), "rated_line_h"] = 0
    annual.loc[ac & annual.iso_week.isin([1, 2]), "mw_h"] = 0
    # Country rows duplicate cross-border lines. Maintenance is a subset of planned notices.
    inputs = pd.concat([annual, annual.assign(country="FR"), annual.assign(filter="maintenance")])
    weekly, coverage = historic.historical_planned_capacity(inputs)
    assert weekly.loc[52, "AC"] == 2000
    assert np.isnan(weekly.loc[1, "AC"])
    assert weekly.loc[2, "AC"] == 0 and weekly.loc[52, "DC"] == 250
    assert coverage["DC"] == 0.5


def model_by_type():
    data = paper_model().merge(pd.DataFrame({"line_type": ["AC", "DC"]}), how="cross")
    data["unavailable_capacity_mw"] = np.where(data.line_type.eq("AC"), 1000 * data.week, 250)
    return data


def test_planned_stacks_align_iso_weeks_and_use_expansion_colours(tmp_path, monkeypatch):
    data = model_by_type()
    path = tmp_path / "by_type.csv"
    pd.concat([data, data.assign(guard="ng", unavailable_capacity_mw=1e6)]).to_csv(path, index=False)
    models = historic.read_model_outages_by_type([path])
    captured = []
    monkeypatch.setattr(historic, "save_figure", lambda fig, stem, **kw: captured.append((fig, stem)))
    historic.plot_planned_capacity_by_type(annual_planned(), models, tmp_path, ("svg",))
    assert len(captured) == 2
    for figure, stem in captured:
        try:
            assert stem.name.endswith("_eg_historical_mw_planned")
            assert [axis.get_title() for axis in figure.axes] == [
                "Historical planned", "2025", "2030", "2040",
            ]
            assert [t.get_text() for t in figure.legends[0].get_texts()] == ["AC", "DC"]
            assert [t.get_text() for t in figure.axes[-1].get_xticklabels()][::11] == ["Jan", "Dec"]
            for i, axis in enumerate(figure.axes):
                ac, dc = axis.containers
                assert len(ac) == len(dc) == 52
                assert axis.get_subplotspec().get_geometry()[:2] == (2, 2)
                assert historic.mpl.colors.to_hex(ac[0].get_facecolor()) == historic.mpl.colors.to_hex(historic.TRANSMISSION_COLOURS["AC"])
                assert historic.mpl.colors.to_hex(dc[0].get_facecolor()) == historic.mpl.colors.to_hex(historic.TRANSMISSION_COLOURS["DC"])
                assert ac[16].get_height() == 1 and ac[0].get_height() == (37 if i else 1)
                assert dc[0].get_y() == ac[0].get_height() and dc[0].get_height() == 0.25
        finally:
            plt.close(figure)
    selected = data.loc[data.model_label.str.endswith("-MIP")]
    selected.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="52 weeks"):
        historic.read_model_outages_by_type([path])


def test_default_exports_include_planned_ac_dc_comparisons(tmp_path):
    profile = pd.MultiIndex.from_product(
        [[historic.SYSTEM, "FR"], historic.CLASSES, historic.FILTERS, historic.WEEKS],
        names=["country", "line_class", "filter", "week"],
    ).to_frame(index=False)
    profile["iso_week"] = (profile["week"] + 15) % 52 + 1
    profile["line_share_without_notice"] = 0.98
    profile["mw_share_without_notice"] = 0.97
    profile["notice_coverage"] = 0.87
    profile["rating_coverage"] = 0.03

    tables = tmp_path / "tables"
    tables.mkdir()
    profile.to_csv(tables / "weekly_profile.csv", index=False)
    annual_planned().to_csv(tables / "season_week.csv", index=False)
    paper_model().to_csv(tmp_path / "model.csv", index=False)
    model_by_type().to_csv(tmp_path / "by_type.csv", index=False)
    historic.main(["--plots-only", "--output-dir", str(tmp_path), "--model-table", str(tmp_path / "model.csv"),
                   "--model-type-tables", str(tmp_path / "by_type.csv")])

    expected = set()
    for label in ("planned", "maintenance"):
        expected.add(f"country_profiles_{label}.pdf")
        for extension in ("svg", "pdf"):
            expected.add(f"model_area_{label}.{extension}")
            expected.add(f"relative_available_transmission_capacity_historical_mw_{label}_eg_2025_2030_2040.{extension}")
    for net in ("n128", "n256"):
        for extension in ("pdf", "svg"):
            expected.add(f"transmission_capacity_outage_by_type_{net}_mip_eg_historical_mw_planned.{extension}")
    assert {path.name for path in (tmp_path / "figures").iterdir()} == expected
