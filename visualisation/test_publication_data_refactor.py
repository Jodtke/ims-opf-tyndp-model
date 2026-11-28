"""Canonical paper run discovery and two-stage runtime accounting."""

from dataclasses import replace
from pathlib import Path

import pytest

from visualisation.publication_data import (
    DatasetSpec,
    discover_runs,
    dataset_specs,
    figure_base,
    sequential_prerequisite_run,
)
from visualisation.publication_metrics import load_runtime_data, mip_runtime_without_n1


def write_files(directory: Path, names: tuple[str, ...]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_text("", encoding="utf-8")
    return directory


def paper_spec(tmp_path: Path, dataset: str) -> DatasetSpec:
    actual = dataset == "actual2025"
    return DatasetSpec(
        dataset,
        dataset,
        tmp_path / dataset,
        (2025,) if actual else (2030, 2040),
        "" if actual else "k07",
        tmp_path / "results",
        mip_workflow="gms-tms",
    )


def complete_paper_runs(spec: DatasetSpec) -> list[Path]:
    """Write only paper k128/k256, export-guard, seasonal final-stage outputs."""
    final_runs = []
    for year in spec.target_years:
        for size in (128, 256):
            scenario = spec.results_root / f"paper{size}" / str(year) / "w17_w16"
            prefix = f"k{size}" + ("" if year == 2025 else "_k07")
            write_files(
                scenario / f"{prefix}_heur_sched_tag",
                (
                    "phase_times.csv",
                    "maint_units_heuristic.csv",
                    "system_optimal_heuristic_eval_export_guard.csv",
                    "resource_adequacy_heuristic_eval_export_guard.csv",
                ),
            )
            final = write_files(
                scenario / f"{prefix}_mip_ens_gmstms_seqtms_fixedgms_eg_tag",
                (
                    "phase_times.csv",
                    "system_optimal_linemaint.csv",
                    "resource_adequacy_linemaint.csv",
                ),
            )
            # A complete prerequisite must never be mistaken for the final TMS.
            write_files(
                final.with_name(final.name.replace("seqtms_fixedgms", "seqgms_fixedtms")),
                (
                    "phase_times.csv",
                    "system_optimal_linemaint.csv",
                    "resource_adequacy_linemaint.csv",
                ),
            )
            final_runs.append(final)
    return final_runs


@pytest.mark.parametrize("dataset", ("actual2025", "tyndp2024"))
def test_requested_paper_families_discover_all_years(
    tmp_path: Path, dataset: str
) -> None:
    spec = paper_spec(tmp_path, dataset)
    final_dirs = complete_paper_runs(spec)
    records = discover_runs(
        spec, "w17_w16", guards=("eg",), families=("n128", "n256"), strict=True
    )
    assert len(records) == 4 * len(spec.target_years)
    assert {record.target_year for record in records} == set(spec.target_years)
    assert {record.family for record in records} == {"n128", "n256"}
    assert {record.guard for record in records} == {"eg"}
    assert {record.profile for record in records} == {"w17_w16"}
    assert all(record.evaluation_available for record in records)
    assert [record.run_dir for record in records if record.method == "mip"] == final_dirs


def test_paper_default_omits_ed_unless_explicitly_requested(tmp_path: Path) -> None:
    spec = paper_spec(tmp_path, "actual2025")
    complete_paper_runs(spec)
    assert len(discover_runs(spec, "w17_w16", guards=("eg",), strict=True)) == 4
    with pytest.raises(FileNotFoundError, match="nat_la"):
        discover_runs(spec, "w17_w16", guards=("eg",), families=("ed",), strict=True)


def test_requested_incomplete_paper_case_fails_strict_and_warns_when_optional(
    tmp_path: Path,
) -> None:
    spec = paper_spec(tmp_path, "actual2025")
    final_dirs = complete_paper_runs(spec)
    (final_dirs[-1] / "resource_adequacy_linemaint.csv").unlink()
    options = {"guards": ("eg",), "families": ("n128", "n256")}
    with pytest.raises(FileNotFoundError, match="k256_mip_ens_gmstms_seqtms_fixedgms_eg"):
        discover_runs(spec, "w17_w16", strict=True, **options)
    with pytest.warns(UserWarning, match="k256_mip_ens_gmstms_seqtms_fixedgms_eg"):
        records = discover_runs(spec, "w17_w16", strict=False, **options)
    assert len(records) == 3
    assert not any(record.family == "n256" and record.method == "mip" for record in records)


def test_stats_only_heuristic_preserves_schedule_and_marks_evaluation_unavailable(
    tmp_path: Path,
) -> None:
    spec = paper_spec(tmp_path, "actual2025")
    final_dirs = complete_paper_runs(spec)
    heuristic_dir = final_dirs[0].parent / "k128_heur_sched_tag"
    (heuristic_dir / "resource_adequacy_heuristic_eval_export_guard.csv").unlink()
    stats = heuristic_dir / "heuristic_fixed_schedule_evaluation_stats_heuristic_eval_export_guard.json"
    stats.write_text("{}", encoding="utf-8")
    records = discover_runs(
        spec, "w17_w16", guards=("eg",), families=("n128", "n256"), strict=True
    )
    assert len(records) == 4
    unavailable = [record for record in records if not record.evaluation_available]
    assert len(unavailable) == 1
    assert unavailable[0].run_dir == heuristic_dir
    assert unavailable[0].output_suffix == "heuristic_eval_export_guard"


@pytest.mark.parametrize("solver_phases", (True, False))
def test_runtime_keeps_first_preparation_max_solver_and_all_n1_phases(
    tmp_path: Path, solver_phases: bool
) -> None:
    (tmp_path / "phase_times.csv").write_text(
        "phase;runtime_s\n"
        "prepare_year_inputs;2\nprepare_year_inputs;9\n"
        "optimization_total;90\noptimization_total;140\n"
        "n1_fixed_schedule_evaluation;30\nn1_fixed_schedule_evaluation;40\n"
        "n1_fixed_schedule_evaluation;invalid\n",
        encoding="utf-8",
    )
    if solver_phases:
        (tmp_path / "solver_phase_times.csv").write_text(
            "phase;runtime_s\nsolve_single_year_total;20\n"
            "solve_single_year_total;25\nsolve_single_year_total;invalid\n",
            encoding="utf-8",
        )
    assert mip_runtime_without_n1(tmp_path) == (2.0, 25.0 if solver_phases else 68.0, 70.0)


@pytest.mark.parametrize("workflow", ("sequential", "gms-tms", "fixedtms"))
def test_prerequisite_binding_preserves_all_workflows(tmp_path: Path, workflow: str) -> None:
    spec = paper_spec(tmp_path, "actual2025")
    final_dirs = complete_paper_runs(spec)
    record = next(
        record
        for record in discover_runs(
            spec, "w17_w16", guards=("eg",), families=("n128",), strict=True
        )
        if record.method == "mip"
    )
    name, prerequisite = {
        "sequential": ("seqgms_fixedtms", "seqtms_fixedgms"),
        "gms-tms": ("gmstms_seqtms_fixedgms", "gmstms_seqgms_fixedtms"),
        "fixedtms": ("fixedtms", None),
    }[workflow]
    directory = final_dirs[0].with_name(f"k128_mip_ens_{name}_eg_tag")
    record = replace(record, run_dir=directory, run_name=directory.name)
    expected = directory.with_name(f"k128_mip_ens_{prerequisite}_eg_tag") if prerequisite else None
    assert sequential_prerequisite_run(record) == expected


def test_runtime_accepts_no_optional_cases() -> None:
    assert load_runtime_data([]).empty


@pytest.mark.parametrize("results_directory,figures_directory", [
    ("results", "results/figures"),
    ("custom_results", "custom_results/figures"),
])
def test_figure_root_supports_canonical_and_custom_result_roots(
    tmp_path, monkeypatch, results_directory, figures_directory
):
    results_root = tmp_path / results_directory
    expected = tmp_path / figures_directory
    monkeypatch.setenv("PAPER_RESULTS_ROOT", str(results_root))
    monkeypatch.setenv("MAINTENANCE_MIP_WORKFLOW", "gms-tms")
    assert figure_base(results_root) == expected
    assert figure_base() == expected
    specs = dataset_specs()
    assert {spec.results_root for spec in specs.values()} == {results_root}
    assert {spec.root for spec in specs.values()} == {
        expected / "actual2025", expected / "tyndp2024",
    }
    assert not (tmp_path / "reports").exists()
