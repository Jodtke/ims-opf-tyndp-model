"""Publication run discovery, metadata records, and CSV input/output.

Run identity includes dataset, horizon, network, method, export guard, and stage.
Discovery must not confuse a sequential prerequisite with its final result."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import pandas as pd

from model.data_roots import MAINTENANCE_OUTPUT_ROOT, PAPER_FIGURES_DIRECTORY

from paper_paths import configured_path

from .publication_style import COUNTRY_DISPLAY_AGGREGATION, GUARD_LABELS

OUTPUT_ROOT_ENV = "PAPER_RESULTS_ROOT"


MIP_WORKFLOW_ENV = "MAINTENANCE_MIP_WORKFLOW"


MIP_WORKFLOWS = ("paper-cost", "sequential", "gms-tms", "fixedtms")


DEFAULT_MIP_WORKFLOW = "paper-cost"


@dataclass(frozen=True)
class DatasetSpec:
    """Source and output roots, horizons and workflow selection for one publication dataset."""
    key: str
    display_name: str
    root: Path
    target_years: tuple[int, ...]
    weather_token: str
    results_root: Path
    mip_workflow: str = DEFAULT_MIP_WORKFLOW


@dataclass(frozen=True)
class RunRecord:
    """One discovered schedule or optimization with its dataset, case and source directory."""
    dataset: str
    profile: str
    target_year: int
    family: str
    method: str
    guard: str
    model_label: str
    run_name: str
    run_dir: Path
    output_suffix: str
    evaluation_available: bool = True


def output_base() -> Path:
    return configured_path(OUTPUT_ROOT_ENV, MAINTENANCE_OUTPUT_ROOT)


def figure_base(root: Path | None = None) -> Path:
    """Place the figure bundle inside the configured results directory."""
    return (output_base() if root is None else root) / PAPER_FIGURES_DIRECTORY


def dataset_specs() -> dict[str, DatasetSpec]:
    common = output_base()
    workflow = os.environ.get(MIP_WORKFLOW_ENV, DEFAULT_MIP_WORKFLOW)
    if workflow not in MIP_WORKFLOWS:
        raise ValueError(f"Unknown publication MIP workflow: {workflow!r}")
    return {
        "tyndp2024": DatasetSpec(
            key="tyndp2024",
            display_name="TYNDP 2024",
            root=figure_base(common) / "tyndp2024",
            target_years=(2030, 2040),
            weather_token="k07",
            mip_workflow=workflow,
            results_root=common,
        ),
        "actual2025": DatasetSpec(
            key="actual2025",
            display_name="Actual 2025",
            root=figure_base(common) / "actual2025",
            target_years=(2025,),
            weather_token="",
            mip_workflow=workflow,
            results_root=common,
        ),
    }


def log(message: str) -> None:
    print(message, flush=True)


def model_label(family: str, method: str) -> str:
    prefix = {"n128": "n128", "n256": "n256", "ed": "n32"}[family]
    suffix = {"heur": "Heur", "mip": "MIP"}[method]
    return f"{prefix}-{suffix}"


def scenario_directory(spec: DatasetSpec, profile: str, target_year: int, family: str = "n128") -> Path:
    """Return the matrix-runner output folder of one profile and target year."""
    # National ED uses the matrix's default k256 resource input family.
    network = {"n128": "paper128", "n256": "paper256", "ed": "paper256"}[family]
    return spec.results_root / network / str(target_year) / profile


def modular_run_name(
    spec: DatasetSpec,
    *,
    family: str,
    method: str,
    guard: str | None = None,
) -> str:
    prefix = {"n128": "k128", "n256": "k256", "ed": "nat_la"}[family]
    weather = f"_{spec.weather_token}" if spec.weather_token else ""
    if spec.mip_workflow == "paper-cost":
        if family not in {"n128", "n256"} or guard not in {None, "eg"}:
            raise ValueError("The cost study uses the export guard on the two paper networks.")
        if method == "mip":
            return f"{prefix}{weather}_lsb_cost_gmstms_seqtms_fixedgms_export_guard"
    if method == "heur":
        return f"{prefix}{weather}_heur_sched"
    if guard not in GUARD_LABELS:
        raise ValueError("MIP run requires guard='eg' or guard='ng'.")
    if family in {"n128", "n256"}:
        configuration = {
            "sequential": "seqgms_fixedtms",
            "gms-tms": "gmstms_seqtms_fixedgms",
            "fixedtms": "fixedtms",
        }[spec.mip_workflow]
        return f"{prefix}{weather}_mip_ens_{configuration}_{guard}"
    return f"{prefix}{weather}_mip_ens_{guard}"


def output_file(record: RunRecord, stem: str) -> Path:
    suffix = f"_{record.output_suffix}" if record.output_suffix else ""
    return record.run_dir / f"{stem}{suffix}.csv"


def find_run_directory(
    scenario_dir: Path,
    run_prefix: str,
    *,
    required_files: Sequence[str] = (),
    required_tag: str | None = None,
) -> Path | None:
    """Resolve one optionally tagged run directory from its modular prefix."""
    if not scenario_dir.is_dir():
        return None
    candidates = sorted(
        (
            path
            for path in scenario_dir.iterdir()
            if path.is_dir()
            and (required_tag is None or f"_{required_tag}_" in f"_{path.name}_")
            and (path.name == run_prefix or path.name.startswith(f"{run_prefix}_"))
        ),
        key=lambda path: path.name.casefold(),
    )
    if not candidates:
        return None
    complete = [
        path
        for path in candidates
        if all((path / filename).exists() for filename in required_files)
    ]
    exact = [path for path in complete if path.name == run_prefix]
    if len(exact) == 1:
        return exact[0]
    if len(complete) == 1:
        return complete[0]
    if len(complete) > 1:
        raise ValueError(
            f"Ambiguous complete runs for prefix {run_prefix!r}: {complete}"
        )
    return None


def sequential_prerequisite_run(record: RunRecord) -> Path | None:
    """Resolve the sibling first-stage run used by a sequential maintenance result."""
    run_name = record.run_dir.name
    if record.method == "mip" and "_gmstms_seqtms_fixedgms_" in run_name:
        return record.run_dir.with_name(
            run_name.replace("_lsb_cost_", "_benders_cost_").replace("_gmstms_seqtms_fixedgms_", "_gmstms_seqgms_fixedtms_")
        )
    if record.method == "mip" and "_seqgms_fixedtms_" in run_name:
        return record.run_dir.with_name(
            run_name.replace("_seqgms_fixedtms_", "_seqtms_fixedgms_")
        )
    return None


def discover_runs(
    spec: DatasetSpec,
    profile: str,
    *,
    guards: Sequence[str],
    strict: bool,
    families: Sequence[str] = ("n128", "n256"),
) -> list[RunRecord]:
    """Discover final-stage outputs in the canonical network/year/profile layout."""
    unknown_families = set(families) - {"n128", "n256", "ed"}
    if unknown_families:
        raise ValueError(f"Unknown publication families: {sorted(unknown_families)}")
    records: list[RunRecord] = []
    missing: list[Path] = []
    for target_year in spec.target_years:
        for family in dict.fromkeys(families):
            scenario_dir = scenario_directory(spec, profile, target_year, family)
            heuristic_name = modular_run_name(spec, family=family, method="heur")
            heuristic_dir = find_run_directory(
                scenario_dir,
                heuristic_name,
                required_files=("phase_times.csv", "maint_units_heuristic.csv"),
                required_tag="eraa_lb3_sa1" if spec.mip_workflow == "paper-cost" else None,
            )
            if heuristic_dir is None:
                missing.append(scenario_dir / heuristic_name)
            else:
                for guard, suffix in (
                    ("eg", "heuristic_eval_export_guard"),
                    ("ng", "heuristic_eval_no_export_guard"),
                ):
                    if guard not in guards:
                        continue
                    record = RunRecord(
                        dataset=spec.key,
                        profile=profile,
                        target_year=target_year,
                        family=family,
                        method="heur",
                        guard=guard,
                        model_label=model_label(family, "heur"),
                        run_name=heuristic_dir.name,
                        run_dir=heuristic_dir,
                        output_suffix=suffix,
                    )
                    evaluation_files = (
                        output_file(record, "system_optimal"),
                        output_file(record, "resource_adequacy"),
                    )
                    evaluation_available = all(
                        path.exists() for path in evaluation_files
                    )
                    evaluation_stats = (
                        record.run_dir
                        / f"heuristic_fixed_schedule_evaluation_stats_{suffix}.json"
                    )
                    if not evaluation_available and (spec.mip_workflow == "paper-cost" or not evaluation_stats.exists()):
                        missing.extend(
                            path for path in evaluation_files if not path.exists()
                        )
                        missing.append(evaluation_stats)
                        continue
                    records.append(
                        replace(record, evaluation_available=evaluation_available)
                    )

            for guard in guards:
                mip_name = modular_run_name(
                    spec,
                    family=family,
                    method="mip",
                    guard=guard,
                )
                suffix = "linemaint" if family in {"n128", "n256"} else ""
                output_token = f"_{suffix}" if suffix else ""
                mip_dir = find_run_directory(
                    scenario_dir,
                    mip_name,
                    required_tag="eraa_lb3_sa1" if spec.mip_workflow == "paper-cost" else None,
                    required_files=(
                        f"system_optimal{output_token}.csv",
                        f"resource_adequacy{output_token}.csv",
                        "phase_times.csv",
                    ),
                )
                if mip_dir is None:
                    missing.append(scenario_dir / mip_name)
                    continue
                record = RunRecord(
                    dataset=spec.key,
                    profile=profile,
                    target_year=target_year,
                    family=family,
                    method="mip",
                    guard=guard,
                    model_label=model_label(family, "mip"),
                    run_name=mip_dir.name,
                    run_dir=mip_dir,
                    output_suffix=suffix,
                )
                records.append(record)

    if missing:
        message = "Missing modular run outputs:\n" + "\n".join(
            f"  - {path}" for path in sorted(set(missing))
        )
        if strict:
            raise FileNotFoundError(message)
        warnings.warn(message)
    return records


def read_semicolon(
    path: Path,
    *,
    required: Sequence[str] = (),
    optional: Sequence[str] = (),
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, sep=";", nrows=0, encoding="utf-8-sig")
    missing = [name for name in required if name not in header.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    usecols = list(dict.fromkeys([*required, *optional]))
    if usecols:
        usecols = [name for name in usecols if name in header.columns]
    else:
        usecols = None
    return pd.read_csv(
        path,
        sep=";",
        usecols=usecols,
        encoding="utf-8-sig",
        low_memory=False,
    )


def numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def aggregate_country_labels(data: pd.DataFrame) -> pd.DataFrame:
    """Map countries to the display aggregates used by the model analysis."""
    result = data.copy()
    if "country" not in result.columns:
        return result
    countries = result["country"].astype(str).str.strip().str.upper()
    result["country"] = countries.replace(COUNTRY_DISPLAY_AGGREGATION)
    return result


def metadata_columns(record: RunRecord) -> dict[str, object]:
    return {
        "dataset": record.dataset,
        "profile": record.profile,
        "target_year": record.target_year,
        "guard": record.guard,
        "guard_label": GUARD_LABELS[record.guard],
        "family": record.family,
        "method": record.method,
        "model_label": record.model_label,
        "run_name": record.run_name,
        "run_dir": str(record.run_dir),
        "output_suffix": record.output_suffix,
        "evaluation_available": record.evaluation_available,
    }


def add_metadata(frame: pd.DataFrame, record: RunRecord) -> pd.DataFrame:
    result = frame.copy()
    for name, value in metadata_columns(record).items():
        result[name] = value
    return result


def present_guards(*frames: pd.DataFrame) -> list[str]:
    available: set[str] = set()
    for frame in frames:
        if not frame.empty and "guard" in frame.columns:
            available.update(frame["guard"].dropna().astype(str))
    return [guard for guard in GUARD_LABELS if guard in available]


def parse_timestamp(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce")


def phase_value(frame: pd.DataFrame, phase: str, *, aggregate: str = "sum") -> float:
    values = pd.to_numeric(
        frame.loc[frame["phase"].astype(str) == phase, "runtime_s"],
        errors="coerce",
    ).dropna()
    if values.empty:
        return math.nan
    if aggregate == "first":
        return float(values.iloc[0])
    if aggregate == "max":
        return float(values.max())
    return float(values.sum())


def write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    if "model_label" in output.columns:
        output["model_label"] = output["model_label"].astype(str)
    output.to_csv(path, index=False, encoding="utf-8", float_format="%.10g")


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", low_memory=False)
