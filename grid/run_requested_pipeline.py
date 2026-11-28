"""Build nodal inputs for the 128- and 256-node RES-Ward grids.

For 2025 the historical-data builder supplies the observed inventory and time
series. Future years use the TYNDP allocations. Reduced grids and generated
allocation settings must exist first. Successful stages are recorded in the
run directory and can be resumed using the same arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid.pipeline_config import (  # noqa: E402
    DEFAULT_METHOD,
    MAINTENANCE_BUDGETS,
    MAINTENANCE_YEARS,
    METHODS,
    maintenance_domains,
    network_case_name,
    network_case_references,
)

from tyndp_common.settings import MAINTENANCE_INPUT_ROOT, MAINTENANCE_RESULTS_ROOT, PROJECT_ROOT

FUTURE_YEARS = tuple(year for year in MAINTENANCE_YEARS if year != 2025)
DOMAIN_SCRIPTS = {
    "load": "load/load_disaggregation_runner.py",
    "res": "renewables/run_res_workflow_cases.py",
    "hydro": "hydro/disaggregation/hydro_bus_disaggregation.py",
    "dsr": "dsr/dsr_disaggregation.py",
    "bess": "bess/bess_disaggregation.py",
    "powerplants": "powerplants/run_powerplants_workflow.py",
    "ntc": "transmission/tyndp2024_prepare_ntc.py",
}
REQUIRED_GRID_FILES = (
    "buses.csv",
    "lines.csv",
    "links.csv",
    "converters.csv",
    "transformers.csv",
    "plants.csv",
    "buses_with_clusters.csv",
    "cesa_country_clusters.csv",
    "excluded_countries.csv",
    "scenario_manifest.json",
)


def case_name(method: str, budget: int) -> str:
    return network_case_name(method, "maintenance", budget)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--maintenance-root",
        type=Path, default=MAINTENANCE_INPUT_ROOT,
        help="Maintenance-model input root that receives the reduced grids and all allocation outputs.",
    )
    parser.add_argument(
        "--base-maintenance-root",
        type=Path,
        help="Existing maintenance input root providing static CSV inputs (default: --maintenance-root).",
    )
    parser.add_argument("--config-root", type=Path, default=MAINTENANCE_RESULTS_ROOT / "preparation" / "configs")
    parser.add_argument("--run-dir", type=Path, default=MAINTENANCE_RESULTS_ROOT / "preparation" / "regionalisation")
    parser.add_argument("--maintenance-repo", type=Path, default=REPO_ROOT.parent / "maintenance_model")
    parser.add_argument("--maintenance-python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--actual-plants-csv",
        type=Path,
        help="Override the JRC/PPM plant inventory used by the actual-2025 builder.",
    )
    parser.add_argument("--actual-profile-source-root", type=Path,
                        help="Immutable hydro/other-resource profiles for an isolated actual-2025 rebuild.")
    parser.add_argument("--actual-observed-spatial-basis", action="store_true",
                        help="Use the shared observed-2025 potentials and week/UTC-hour RES climatology, without future capacity proxies.")
    parser.add_argument("--method", choices=METHODS, default=DEFAULT_METHOD)
    parser.add_argument("--target-years", nargs="+", type=int, choices=MAINTENANCE_YEARS,
                        help="Restrict all stages and archives to these target years.")
    parser.add_argument("--common-system-peak-hours", action="store_true",
                        help="Sample actual-2025 load and RES at the same system peak hour in each week.")
    parser.add_argument("--reduction-pid", type=int)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-hours", type=float, default=96.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _resolved(path: Path | None) -> Path | None:
    return None if path is None else path.resolve()


class Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.project = args.project_root.resolve()
        self.maintenance = _resolved(args.maintenance_root)
        self.base_maintenance = _resolved(args.base_maintenance_root or args.maintenance_root)
        self.config_root = args.config_root.resolve()
        self.run_dir = args.run_dir.resolve()
        self.maintenance_repo = _resolved(args.maintenance_repo)
        self.maintenance_python = _resolved(args.maintenance_python)
        self.actual_plants_csv = _resolved(args.actual_plants_csv)
        self.method = str(args.method)
        self.target_years = tuple(sorted(set(getattr(args, "target_years", None) or MAINTENANCE_YEARS)))
        self.maintenance_years = tuple(year for year in MAINTENANCE_YEARS if year in self.target_years)
        self.future_years = tuple(year for year in FUTURE_YEARS if year in self.target_years)
        if not self.config_sets():
            raise ValueError("No cases for the selected families and target years")
        if not args.dry_run:
            (self.run_dir / "logs").mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "downstream_state.json"
        self.state = self._load_state()

    def _load_state(self) -> dict:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            scope = {"method": self.method,
                     "families": list(dict.fromkeys(family for family, _, _ in self.config_sets())),
                     "target_years": list(self.target_years),
                     "actual_observed_spatial_basis": bool(getattr(self.args, "actual_observed_spatial_basis", False)),
                     "common_system_peak_hours": bool(getattr(self.args, "common_system_peak_hours", False))}
            # Older states covered every year and used independent country peaks.
            existing = {**state}
            existing.setdefault("target_years", list(MAINTENANCE_YEARS))
            existing.setdefault("common_system_peak_hours", False)
            existing.setdefault("actual_observed_spatial_basis", False)
            if any(existing.get(key) != value for key, value in scope.items()):
                raise ValueError("Run directory belongs to a different scope; use a new --run-dir")
            return state
        state = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "archive_stamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "method": self.method,
            "families": list(dict.fromkeys(family for family, _, _ in self.config_sets())),
            "target_years": list(self.target_years),
            "actual_observed_spatial_basis": bool(getattr(self.args, "actual_observed_spatial_basis", False)),
            "common_system_peak_hours": bool(getattr(self.args, "common_system_peak_hours", False)),
            "completed": {},
        }
        if not self.args.dry_run:
            self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return state

    def _save_state(self) -> None:
        # A dry run must not mark stages as complete for the real run.
        if self.args.dry_run:
            return
        self.state["updated_at_utc"] = datetime.now(UTC).isoformat()
        self.state_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def complete(self, name: str, details: dict | None = None) -> None:
        self.state["completed"][name] = {
            "completed_at_utc": datetime.now(UTC).isoformat(),
            **(details or {}),
        }
        self._save_state()

    def done(self, name: str) -> bool:
        return name in self.state["completed"]

    def run(self, name: str, command: list[str | Path], *, cwd: Path | None = None) -> None:
        if self.done(name):
            print(f"SKIP {name} (already complete)", flush=True)
            return
        rendered = [str(part) for part in command]
        print(f"RUN  {name}: {subprocess.list2cmdline(rendered)}", flush=True)
        if self.args.dry_run:
            self.complete(name, {"dry_run": True, "command": rendered})
            return
        log_path = self.run_dir / "logs" / f"{name}.log"
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"\n[{datetime.now(UTC).isoformat()}] {subprocess.list2cmdline(rendered)}\n")
            stream.flush()
            result = subprocess.run(
                rendered,
                cwd=cwd or REPO_ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"Stage {name} failed with exit code {result.returncode}; see {log_path}")
        self.complete(name, {"command": rendered, "log": str(log_path)})

    @staticmethod
    def _assert_within(path: Path, root: Path) -> None:
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"Refusing filesystem operation outside {root}: {path}") from exc

    def archive(self, path: Path, root: Path) -> Path | None:
        self._assert_within(path, root)
        if not path.exists():
            return None
        archive = path.with_name(f"{path.name}.pre_{self.method}_{self.state['archive_stamp']}")
        self._assert_within(archive, root)
        if archive.exists():
            raise FileExistsError(f"Archive already exists: {archive}")
        if not self.args.dry_run:
            path.rename(archive)
        print(f"ARCHIVE {path} -> {archive}", flush=True)
        return archive

    def config_sets(self) -> list[tuple[str, int, int]]:
        """Return the (family, year, budget) cases; each has one grid and one config directory."""
        return [("maintenance", year, budget) for year in self.maintenance_years for budget in MAINTENANCE_BUDGETS]

    def grid_directories(self) -> list[Path]:
        return [
            self.project / "grid" / f"target_year_{year}" / case_name(self.method, budget)
            for family, year, budget in self.config_sets()
        ]

    def validate_grid_suite(self) -> list[str]:
        errors = []
        for directory in self.grid_directories():
            for filename in REQUIRED_GRID_FILES:
                path = directory / filename
                if not path.is_file():
                    errors.append(str(path))
            manifest_path = directory / "scenario_manifest.json"
            if manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(f"{manifest_path}: {exc}")
                else:
                    manifest_case = str(manifest.get("network_case", ""))
                    if manifest_case != directory.name:
                        errors.append(f"{manifest_path}: network case {manifest_case!r} != {directory.name!r}")
        return errors

    def suite_hint(self) -> str:
        years = " ".join(str(y) for y in self.maintenance_years)
        return f"Generate grids with grid/grid_reduction.py suite --variants maintenance --target-years {years} --methods {self.method}."


    @staticmethod
    def process_alive(pid: int | None) -> bool:
        if pid is None:
            return True
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0 and f'"{pid}"' in result.stdout

    def wait_for_grid_suite(self) -> None:
        name = "grid_suite_validated"
        if self.done(name):
            return
        deadline = time.monotonic() + self.args.timeout_hours * 3600
        while True:
            errors = self.validate_grid_suite()
            if not errors:
                self.complete(name, {"grid_cases": len(self.grid_directories())})
                print(f"Validated all {len(self.grid_directories())} grid cases.", flush=True)
                return
            sample = "\n".join(errors[:10])
            if self.args.dry_run:
                print(f"DRY RUN: {len(errors)} grid files missing/invalid, e.g.\n{sample}\n{self.suite_hint()}")
                return
            if self.args.reduction_pid and not self.process_alive(self.args.reduction_pid):
                raise RuntimeError(
                    f"Grid suite process exited before all cases were valid. Missing/invalid:\n{sample}\n"
                    f"{self.suite_hint()}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for grid suite. Missing/invalid:\n{sample}\n{self.suite_hint()}")
            print(f"Waiting for grid suite: {len(errors)} missing/invalid files", flush=True)
            time.sleep(self.args.poll_seconds)

    def config(self, family: str, year: int, budget: int, filename: str) -> Path:
        return self.config_root / family / str(year) / f"{budget}k" / self.method / filename

    def validate_configs(self) -> None:
        name = "configs_validated"
        if self.done(name):
            return
        missing, stale, count = [], [], 0
        for family, year, budget in self.config_sets():
            expected = case_name(self.method, budget)
            for _, _, filename in self.workflow_steps(family, year):
                path = self.config(family, year, budget, filename)
                count += 1
                if not path.is_file():
                    missing.append(str(path))
                elif network_case_references(path.read_text(encoding="utf-8")) != {expected}:
                    stale.append(str(path))
        if missing or stale:
            raise ValueError(
                f"Invalid generated configs; missing={missing}, foreign_network_refs={stale}. "
                "Regenerate them with grid/pipeline_config.py."
            )
        self.complete(name, {"configs": count})

    def archive_requested_outputs(self) -> None:
        name = "requested_outputs_archived"
        if self.done(name):
            return
        domains = ("load", "renewables", "hydro", "dsr", "bess", "powerplants", "transmission")
        candidates: list[tuple[Path, Path]] = []
        candidates.extend((self.maintenance / "weather_year_reduction" / f"target_year_{year}", self.maintenance)
                          for year in self.maintenance_years)
        for family, year, budget in self.config_sets():
            case = case_name(self.method, budget)
            root = self.maintenance
            candidates += [(root / domain / f"target_year_{year}" / case, root) for domain in ("grid", *domains)]
            candidates.append((root / "audit" / "hydro" / str(year) / f"k{budget}", root))
        archived = []
        for path, root in candidates:
            moved = self.archive(path, root)
            if moved:
                archived.append(str(moved))
        self.complete(name, {"archives": archived})

    def copy_maintenance_grids(self) -> None:
        name = "maintenance_grids_copied"
        if self.done(name):
            return
        copied = []
        root = self.maintenance
        for year in self.maintenance_years:
            for budget in MAINTENANCE_BUDGETS:
                case = case_name(self.method, budget)
                source = self.project / "grid" / f"target_year_{year}" / case
                target = root / "grid" / f"target_year_{year}" / case
                self._assert_within(target, root)
                # A dry run did not move the archived target away.
                if target.exists() and not self.args.dry_run:
                    raise FileExistsError(f"Grid copy target already exists: {target}")
                print(f"COPY {source} -> {target}", flush=True)
                if not self.args.dry_run:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(source, target, copy_function=shutil.copy2)
                copied.append(str(target))
        self.complete(name, {"copies": copied})

    def copy_static_maintenance_inputs(self) -> None:
        name = "static_maintenance_inputs_copied"
        if self.done(name):
            return
        copied = []
        root = self.maintenance
        if not self.args.dry_run:
            root.mkdir(parents=True, exist_ok=True)
        if self.base_maintenance != root:
            for source in self.base_maintenance.glob("*.csv"):
                target = root / source.name
                if not target.exists():
                    if not self.args.dry_run:
                        shutil.copy2(source, target)
                    copied.append(str(target))
        self.complete(name, {"copies": copied})

    @staticmethod
    def workflow_steps(family: str, year: int) -> tuple[tuple[str, str, str], ...]:
        domains = maintenance_domains(year)
        return tuple((domain, DOMAIN_SCRIPTS[domain], f"{domain}_{year}.yaml") for domain in domains)

    def run_config_workflow(self, family: str, year: int, budget: int) -> None:
        for stage, script, filename in self.workflow_steps(family, year):
            self.run(
                f"{family}_{year}_{budget}k_{stage}",
                [sys.executable, "-B", REPO_ROOT / script, "--config", self.config(family, year, budget, filename)],
            )

    def run_allocations(self) -> None:
        # Maintenance 2025 runs only the load/RES basis consumed by run_actual_2025.
        for family, year, budget in self.config_sets():
            if family == "maintenance" and year == 2025 and getattr(self.args, "actual_observed_spatial_basis", False):
                continue  # The actual-2025 builder creates both spatial bases itself.
            self.run_config_workflow(family, year, budget)

    def run_actual_2025(self) -> None:
        if 2025 not in self.maintenance_years:
            return
        command: list[str | Path] = [
            self.maintenance_python,
            self.maintenance_repo / "model/prepare_actual_2025_opf_inputs.py",
            "--input-root",
            self.maintenance,
            "--source-grid-year",
            "2025",
            "--target-year",
            "2025",
        ]
        for budget in MAINTENANCE_BUDGETS:
            command.extend(("--model-name", case_name(self.method, budget)))
        command.append("--overwrite")
        if getattr(self.args, "actual_observed_spatial_basis", False):
            command.extend(("--prepare-spatial-basis", "--network-repo", REPO_ROOT))
        if getattr(self.args, "common_system_peak_hours", False):
            command.append("--common-system-peak-hours")
        if getattr(self.args, "actual_profile_source_root", None) is not None:
            command.extend(("--profile-source-root", self.args.actual_profile_source_root.resolve()))
        if self.actual_plants_csv is not None:
            if not self.actual_plants_csv.is_file():
                raise FileNotFoundError(f"Actual-2025 plant inventory not found: {self.actual_plants_csv}")
            command.extend(("--plants-csv", self.actual_plants_csv))
        self.run(
            "maintenance_actual_2025",
            command,
            cwd=self.maintenance_repo,
        )

    def weather_schedules(self) -> None:
        token = case_name(self.method, 128)
        profile = "w17_w16"
        for year in self.future_years:
            self.run(
                f"maintenance_{year}_{profile}_weather_probabilities",
                [
                    sys.executable,
                    "-B",
                    REPO_ROOT / "weather_year_weights/weather_year_probabilities_generation.py",
                    "--year",
                    str(year),
                    "--base-input-dir",
                    self.maintenance,
                    "--grid-token",
                    token,
                    "--maintenance-year-profile",
                    profile,
                ],
            )
            self.run(
                f"maintenance_{year}_{profile}_weather_reduction",
                [
                    sys.executable,
                    "-B",
                    REPO_ROOT / "weather_year_weights/weather_year_reduction.py",
                    "--target-year",
                    str(year),
                    "--base-input-dir",
                    self.maintenance,
                    "--grid-token",
                    token,
                    "--maintenance-year-profile",
                    profile,
                    "--n-representative-years",
                    "7",
                ],
            )

    def matrix_dry_runs(self) -> None:
        model128 = case_name(self.method, 128)
        model256 = case_name(self.method, 256)
        output_root = MAINTENANCE_RESULTS_ROOT
        if self.future_years:
            self._future_matrix_dry_run(model128, model256, output_root)
        if 2025 not in self.maintenance_years:
            return
        self.run(
            "maintenance_actual_matrix_dry_run",
            [
                self.maintenance_python,
                self.maintenance_repo / "model/run_actual_2025_matrix.py",
                "--stage", "heuristic-pure", "--input-root", self.maintenance,
                "--output-root", output_root,
                "--models", "k128", "k256",
                "--model-name-k128", model128, "--model-name-k256", model256,
                "--network-reduction-variant", self.method,
                "--maintenance-year-profiles", "w17_w16",
                "--network-modes", "opf", "--dry-run",
            ],
            cwd=self.maintenance_repo,
        )

    def _future_matrix_dry_run(self, model128: str, model256: str, output_root: Path) -> None:
        self.run(
            "maintenance_future_matrix_dry_run",
            [
                self.maintenance_python,
                self.maintenance_repo / "model/run_tyndp2024_matrix.py",
                "--stage",
                "pure-heuristics",
                "--years",
                *(str(year) for year in self.future_years),
                "--weather",
                "k07",
                "--models",
                "k128",
                "k256",
                "--model-name-k128",
                model128,
                "--model-name-k256",
                model256,
                "--network-reduction-variant",
                self.method,
                "--network-modes",
                "opf",
                "--maintenance-year-profiles",
                "w17_w16",
                "--dir-base",
                self.maintenance,
                "--dir-out",
                output_root,
                "--dry-run",
            ],
            cwd=self.maintenance_repo,
        )

    def execute(self) -> None:
        self.validate_configs()
        self.wait_for_grid_suite()
        self.archive_requested_outputs()
        self.copy_maintenance_grids()
        self.copy_static_maintenance_inputs()
        self.run_allocations()
        self.run_actual_2025()
        self.weather_schedules()
        self.matrix_dry_runs()
        self.complete("pipeline_complete")


def main() -> int:
    args = parse_args()
    Pipeline(args).execute()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
