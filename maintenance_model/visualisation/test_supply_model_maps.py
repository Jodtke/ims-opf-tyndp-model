"""Model-source contracts for the supply-mix and system-load-density maps."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from visualisation import build_supply_load_density_maps as maps
from visualisation.topology_resources import load_other_resource_capacity


def grid_directory(root: Path, year: int, level: int) -> Path:
    directory = root / "grid" / f"target_year_{year}" / f"res_ward_without_A3_{level}k"
    directory.mkdir(parents=True)
    return directory


def write_model_grid(directory: Path, copied_plants: bool) -> None:
    tables = {
        "buses": pd.DataFrame({"bus_id": ["a", "b"], "lon": [7.0, 8.0], "lat": [50.0, 51.0], "dc": ["f", "t"]}),
        "lines": pd.DataFrame({"u": ["a"], "v": ["b"], "s_nom": [3000.0], "circuits": [3.0], "cep_circuits_added": [2]}),
        "links": pd.DataFrame({"bus0": ["a"], "bus1": ["b"], "p_nom": [1700.0], "cep_added_mw": [700.0]}),
        "converters": pd.DataFrame({"bus0": ["a"], "bus1": ["b"]}),
        "transformers": pd.DataFrame(columns=["bus0_red", "bus1_red"]),
    }
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", sep=";", index=False)
    if copied_plants:
        # A copied pre-expansion inventory must never override effective inputs.
        pd.DataFrame({"bus_id": ["a"], "Fueltype": ["Coal"], "Technology": ["Steam"], "Capacity": [99999.0]}).to_csv(
            directory / "plants.csv", sep=";", index=False,
        )


def test_six_supply_maps_use_matching_paper_and_cep_roots(tmp_path):
    expected = []
    for year in (2025, 2030, 2040):
        for level in (128, 256):
            root = tmp_path / "inputs" / ("paper" if year == 2025 else f"cep/paper{level}/{year}")
            directory = grid_directory(root, year, level)
            expected.append((year, level, directory, root))
    cases = maps.discover_paper_cases(tmp_path, (2025, 2030, 2040), (128, 256), maps.DEFAULT_VARIANT_TEMPLATE)
    assert [(case.year, case.network_level, case.directory, case.input_root) for case in cases] == expected
    assert len({case.output_stem for case in cases}) == 6
    assert all(case.output_stem.endswith("_paper" if case.year == 2025 else "_cep") for case in cases)


def test_missing_cep_snapshot_does_not_fall_back_to_forecast_grid(tmp_path):
    grid_directory(tmp_path / "inputs" / "paper", 2030, 128)
    with pytest.raises(FileNotFoundError):
        maps.discover_paper_cases(tmp_path, (2030,), (128,), maps.DEFAULT_VARIANT_TEMPLATE)


@pytest.mark.parametrize("copied_plants", [False, True])
def test_cep_supplies_come_from_model_resources_not_copied_plants(tmp_path, monkeypatch, copied_plants):
    root = tmp_path / "inputs" / "cep" / "paper128" / "2030"
    directory = grid_directory(root, 2030, 128)
    write_model_grid(directory, copied_plants)
    called = []

    def model_resources(input_root, year, variant, valid_buses):
        called.append((input_root, year, variant, valid_buses))
        return pd.DataFrame({"bus": ["a", "b"], "category": ["Gas", "BESS"], "capacity_mw": [450.0, 50.0]})

    monkeypatch.setattr(maps, "load_direct_resource_mix", model_resources)
    case = maps.ModelGridCase(2030, 128, directory, input_root=root)
    tables = maps.read_case_tables(case)
    assert called == [(root, 2030, directory.name, {"a", "b"})]
    assert tables["plants"].set_index(["bus_id", "SupplyCategory"])["Capacity"].to_dict() == {
        ("a", "Gas"): 450.0, ("b", "BESS"): 50.0,
    }
    assert tables["lines"]["s_nom"].tolist() == [3000.0]
    assert tables["links"]["p_nom"].tolist() == [1700.0]
    assert tables["buses"]["dc"].tolist() == ["f", "t"]
    assert len(tables["converters"]) == 1


def test_batlow_palette_is_default_and_sources_remain_distinguishable(tmp_path):
    directory = tmp_path / "res_ward_without_A3_128k"
    paper = maps.ModelGridCase(2025, 128, directory, input_root=tmp_path / "paper")
    cep = maps.ModelGridCase(2030, 128, directory, input_root=tmp_path / "cep")
    assert maps.DEFAULT_LOAD_SHARE_CMAP == "batlow"
    assert maps.parse_args([]).load_share_cmap == "batlow"
    assert maps.output_stem(paper, "batlow") == paper.output_stem
    assert maps.output_stem(cep, "batlow") == cep.output_stem
    assert maps.output_stem(cep, "lipari").endswith("_cep_lipari")
    assert paper.output_stem != cep.output_stem
    assert maps.parse_args([]).output_dir.parts[-3:] == ("figures", "topology", "model_inputs")
    with pytest.raises(ValueError, match="Unknown load-share colour map"):
        maps.output_stem(cep, "unknown")


def test_renderer_receives_effective_corridor_capacity_without_circuit_multiplier(tmp_path, monkeypatch):
    root = tmp_path / "inputs" / "cep" / "paper128" / "2030"
    directory = grid_directory(root, 2030, 128)
    write_model_grid(directory, copied_plants=False)
    monkeypatch.setattr(maps, "load_direct_resource_mix", lambda *_: pd.DataFrame({
        "bus": ["a"], "category": ["Gas"], "capacity_mw": [450.0],
    }))
    monkeypatch.setattr(maps, "read_load_weights", lambda _: pd.Series({"a": 400.0, "b": 100.0}))
    monkeypatch.setattr(maps, "layout_load_density_legends", lambda _: None)
    captured = {}

    class Figure:
        axes = [SimpleNamespace(
            child_axes=[], get_children=lambda: [], transAxes=None, add_patch=lambda _: None,
        )]

        def savefig(self, path, **_):
            path.write_text("test export", encoding="utf-8")

    renderer = SimpleNamespace(plt=SimpleNamespace(close=lambda *_: None), DEFAULT_BBOX=(-12, 35, 34, 72), DEFAULT_COUNTRIES_URL="unused")

    def plot(**kwargs):
        captured.update(kwargs)
        renderer.plt.close(Figure())

    renderer.plot_plants_map = plot
    case = maps.ModelGridCase(2030, 128, directory, input_root=root)
    maps.render_case(case, renderer, tmp_path / "figures", None, "batlow")
    assert captured["lines"]["s_nom"].tolist() == [3000.0]
    assert captured["lines"]["circuits"].tolist() == [3.0]
    assert captured["links"]["p_nom"].tolist() == [1700.0]
    assert captured["mean_load_mw"].to_dict() == {"a": 400.0, "b": 100.0}
    assert captured["equal_area"] is True
    assert renderer.LOAD_HEATMAP_CMAP.name == "batlow"
    assert captured["country_land_alpha"] == 1.0
    assert captured["country_border_color"] == maps.MAP_BORDER_COLOR


@pytest.mark.parametrize("kind, category", (("other_res", "Other RES"), ("other_nonres", "Gas")))
def test_aggregated_actual_other_resources_keep_capacity_without_inventing_fuel_mix(tmp_path, kind, category):
    directory = tmp_path / kind
    directory.mkdir()
    (directory / f"{kind}_capacity_country_bus.csv").write_text(
        "bus_id;capacity_mw;technology\nA;125;" + kind + "\n", encoding="utf-8"
    )
    result = load_other_resource_capacity(tmp_path, kind)
    assert result[["bus", "capacity_mw", "category"]].to_dict("records") == [
        {"bus": "A", "capacity_mw": 125, "category": category}
    ]


def test_detailed_future_other_resource_classification_takes_precedence(tmp_path):
    directory = tmp_path / "other_nonres"
    directory.mkdir()
    (directory / "other_nonres_capacity_country_bus_fuel.csv").write_text(
        "bus_id;capacity_mw;fuel_group\nA;125;Oil\n", encoding="utf-8"
    )
    result = load_other_resource_capacity(tmp_path, "other_nonres")
    assert result[["bus", "capacity_mw", "category"]].to_dict("records") == [
        {"bus": "A", "capacity_mw": 125, "category": "Oil"}
    ]

def test_figure_output_can_be_set_independently_of_inputs(tmp_path):
    root = tmp_path / "maintenance"
    assert maps.parse_args(["--maintenance-root", str(root)]).output_dir == maps.RESULTS_ROOT / "figures/topology/model_inputs"
    selected = tmp_path / "selected_figures"
    assert maps.parse_args(["--maintenance-root", str(root), "--output-dir", str(selected)]).output_dir == selected


def test_density_keys_fit_inside_eastern_map_and_footer():
    fig, ax = plt.subplots(figsize=(14, 11))
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    bar = ax.inset_axes([0, -.08, 1, .01])
    bar.set_xlabel("Mean load density")
    for title, labels in (
        ("Grid elements", ["AC line", "HVDC link", "Converter", "Transformer", "AC bus", "DC terminal"]),
        ("Generation capacity", ["5 GW", "10 GW", "20 GW"]),
        ("Generation / Storage", list(maps.CATEGORY_ORDER)),
        ("Transmission capacity", ["1 GW", "5 GW", "10 GW"]),
    ):
        legend = ax.legend(handles=[Line2D([], [], label=label) for label in labels], title=title, loc="upper left",
                           borderaxespad=0)
        if title != "Transmission capacity":
            ax.add_artist(legend)
    try:
        maps.layout_load_density_legends(fig)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panel = ax.get_window_extent(renderer)
        keys = {artist.get_title().get_text(): artist
                for artist in ax.get_children() if isinstance(artist, Legend)}
        stack = [keys[name].get_window_extent(renderer)
                 for name in ("Grid elements", "Resource capacity", "Transmission capacity")]
        background, = [patch for patch in ax.patches if patch.get_gid() == "eastern-legend-panel"]
        block = background.get_window_extent(renderer)
        assert all(not legend.get_frame_on() and legend.get_zorder() > background.get_zorder()
                   for legend in keys.values())
        assert all(box.x0 == pytest.approx(block.x0, abs=1) for box in stack)
        assert block.x1 == pytest.approx(max(box.x1 for box in stack), abs=1)
        assert block.y1 == pytest.approx(stack[0].y1, abs=1)
        assert block.y0 == pytest.approx(stack[-1].y0, abs=1)
        assert all(box.x0 > panel.x0 + .70 * panel.width and box.x1 <= panel.x1 for box in stack)
        assert panel.y1 > stack[0].y1 > stack[0].y0 > stack[1].y1 > stack[1].y0 > stack[2].y1 > stack[2].y0 > panel.y0
        gaps = [upper.y0 - lower.y1 for upper, lower in zip(stack, stack[1:])]
        assert min(gaps) > .025 * panel.height
        assert gaps[0] == pytest.approx(gaps[1], abs=1)
        assert stack[0].y1 == pytest.approx(panel.y0 + .88 * panel.height, abs=1)
        assert stack[-1].y0 == pytest.approx(panel.y0 + .37 * panel.height, abs=1)
        supply, = fig.legends
        supply_box = supply.get_window_extent(renderer)
        assert supply.get_title().get_text() == "Supply resources"
        for legend in (*keys.values(), supply):
            assert legend.get_title().get_fontweight() == "bold"
            assert all(label.get_fontweight() == "normal" for label in legend.get_texts())
        assert bar.xaxis.label.get_fontweight() == "bold"
        assert [text.get_text() for text in supply.get_texts()] == list(maps.CATEGORY_ORDER)
        assert 0 <= supply_box.y0 < supply_box.y1 < bar.get_tightbbox(renderer).y0
        assert bar.get_tightbbox(renderer).y1 < panel.y0
        assert bar.get_window_extent(renderer).width > .9 * panel.width
    finally:
        plt.close(fig)
