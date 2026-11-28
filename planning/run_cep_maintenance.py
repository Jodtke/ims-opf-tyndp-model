"""Manually prepare and run maintenance on an audited, completed CEP export.

The default invocation prints a plan without writing files or launching commands.
--check only inspects source/readiness. --prepare explicitly creates isolated CEP
maintenance inputs, computes weather reductions, and runs the native dry run.
--execute explicitly starts maintenance from verified prepared inputs and then
runs the scientific audit. It never joins a running controller or schedules work.

Example (replace paths and choose a fresh tag):
  python -B planning/run_cep_maintenance.py --config planning/configs/cep_maintenance_paper_k128.yaml \
    --cep-audit /path/to/cep_audit.json --run-tag cep_maintenance_YYYYMMDD \
    --maintenance-python /path/to/maint-model/python --prepare
Repeat the same arguments with --execute after reviewing preparation.
--prepare --execute explicitly authorizes both phases in one manual invocation.
An interrupted/failed preparation is not resumed automatically. Inspect its logs
and preserve its inputs before a controlled fresh preparation. Existing lock
files require manual review; this runner never removes an unowned/stale lock.
Launch this runner in a CEP/normal data environment (NumPy, pandas, PyArrow,
PyYAML). --python selects the weather environment (NumPy/pandas); it defaults
to this interpreter. Plot libraries are unnecessary because --show-plots is
never passed. --maintenance-python selects the native Gurobi environment.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning.artifacts import file_sha256 as sha256

REPO = Path(__file__).resolve().parents[1]
CASE = "fcrucopf_res_ward_without_A3_128k"
CASE_MODELS = {
    CASE: "k128",
    "res_ward_without_A3_128k": "k128",
    "res_ward_without_A3_256k": "k256",
}
CASE_FAMILIES = {
    CASE: "fcuc",
    "res_ward_without_A3_128k": "paper128",
    "res_ward_without_A3_256k": "paper256",
}
YEARS = (2030, 2040)
PROFILES = ("jan_dec", "w17_w16")
GUARDS = ("export_guard", "no_export_guard")
PHASES = ("tyndp_opf", "tyndp_ed_national")
MANIFEST = "cep_maintenance_manifest.json"
# The audit requires this line loading limit. It is passed explicitly because
# the native supervisor default has changed between maintenance_model versions.
LINE_MAX_LOADING_FACTOR = 0.7


def maintenance_model_alias(case: str) -> str:
    """Select the native matrix size without substituting another grid case.

    The paper cases retain the other synchronous areas. Their native alias is
    only the k-budget selector; --model-name-k* carries the exact grid identity.
    """
    try:
        return CASE_MODELS[case]
    except KeyError as exc:
        raise ValueError(f"Unsupported CEP maintenance network case: {case}") from exc


def now():
    """Timestamp stage records in UTC for comparison across processes and hosts."""
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    """Load a BOM-tolerant state object and reject other valid JSON value types."""
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json(path, value):
    """Replace the runner's state atomically within its exclusively locked family."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def overlaps(left, right):
    """Detect identical or nested roots that would mix separate input/output trees."""
    left, right = Path(left).resolve(), Path(right).resolve()
    return left == right or left in right.parents or right in left.parents


def environment(python):
    """Build a child environment with the selected Windows runtime and bounded BLAS.

    Native maintenance controls its own solver parallelism; auxiliary array
    libraries use one thread to avoid multiplying the evaluation worker count.
    """
    env = os.environ.copy()
    prefix = Path(python).resolve().parent
    if os.name == "nt":
        env["PATH"] = os.pathsep.join(map(str, (prefix, prefix / "Library/bin", prefix / "Scripts"))) + os.pathsep + env.get("PATH", "")
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    return env


def probe_runtime(python, modules):
    """Inspect package availability without importing model code or solving."""
    program = (
        "import importlib.util,json,sys; "
        "names=sys.argv[1:]; "
        "found={name:importlib.util.find_spec(name) is not None for name in names}; "
        "print(json.dumps({'python':sys.executable,'missing':[name for name,ok in found.items() if not ok]}))"
    )
    result = subprocess.run([str(python), "-B", "-c", program, *modules],
                            env=environment(python), capture_output=True, text=True,
                            check=False, timeout=30)
    if result.returncode:
        raise RuntimeError(f"Cannot inspect Python dependencies in {python}: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError(f"Invalid dependency probe response from {python}: {result.stdout[:300]}") from exc


@dataclass(frozen=True)
class Plan:
    """Immutable paths and options for an isolated downstream maintenance family.

    The same identity is recorded during preparation and checked at execution;
    sharing a normal-variant input/output root would invalidate that isolation.
    """
    config: Path
    cep_audit: Path | None
    project: Path
    case: str
    input_root: Path
    static_root: Path
    output_root: Path
    run_dir: Path
    run_tag: str
    python: Path
    maintenance_python: Path
    maintenance_repo: Path
    evaluation_workers: int = 24
    repo: Path = REPO
    years: tuple[int, ...] = YEARS
    profiles: tuple[str, ...] = PROFILES
    guards: tuple[str, ...] = GUARDS
    phases: tuple[str, ...] = PHASES
    export_root: Path | None = None
    source_input_root: Path | None = None

    def identity(self):
        return {
            "config": str(self.config), "config_sha256": sha256(self.config),
            "cep_audit": str(self.cep_audit) if self.cep_audit else None,
            "cep_audit_sha256": sha256(self.cep_audit) if self.cep_audit and self.cep_audit.is_file() else None,
            "case_name": self.case, "source_variant": "cep", "input_root": str(self.input_root),
            "static_source_root": str(self.static_root), "output_root": str(self.output_root), "run_dir": str(self.run_dir),
            "run_tag": self.run_tag, "years": list(self.years), "profiles": list(self.profiles),
            "guards": list(self.guards), "phases": list(self.phases),
            "sequential_order": "gms_tms",
            "export_root": str(self.export_root or self.project), "evaluation_workers": self.evaluation_workers,
            "source_input_root": str(self.source_input_root) if self.source_input_root else None,
            "python": str(self.python), "maintenance_python": str(self.maintenance_python),
            "maintenance_repo": str(self.maintenance_repo),
        }

    def validate_isolation(self):
        from planning.common import overlaps_project_inputs
        for label, selected, allowed in (("years", self.years, YEARS), ("profiles", self.profiles, PROFILES),
                                         ("guards", self.guards, GUARDS), ("phases", self.phases, PHASES)):
            if not selected or len(set(selected)) != len(selected) or set(selected) - set(allowed):
                raise ValueError(f"Invalid maintenance {label}: {selected}")
        maintenance_model_alias(self.case)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", self.run_tag):
            raise ValueError("Choose a distinct --run-tag of 1..80 letters, digits, underscores or hyphens")
        if not self.run_tag.lower().startswith("cep_"):
            raise ValueError("--run-tag must start with cep_ to separate this experiment")
        if not 1 <= self.evaluation_workers <= 48:
            raise ValueError("--evaluation-workers must be 1..48")
        # Isolation follows the actual roots and pinned case identity, not the
        # historical FCUC directory name also used by maintenance-paper runs.
        roots = (self.input_root, self.output_root, self.run_dir)
        sources = [self.static_root, self.export_root or self.project]
        if self.source_input_root is not None:
            sources.append(self.source_input_root)
        for root in roots:
            if overlaps_project_inputs(root, self.project) or any(
                    overlaps(root, source) for source in sources):
                raise ValueError(f"Writable CEP maintenance path overlaps source/static inputs: {root}")
        for index, left in enumerate(roots):
            for right in roots[index + 1:]:
                if overlaps(left, right):
                    raise ValueError(f"CEP input, output and log roots must be separate: {left}, {right}")
        # This standalone workflow must not adopt or edit another controller's directory.
        if (self.run_dir / "chain_state.json").exists() or (self.run_dir / "controller.py").exists():
            raise ValueError("Choose a fresh run directory, separate from existing controllers")

    def adapter_kwargs(self):
        return {"static_source_root": self.static_root, "years": self.years, "profiles": self.profiles,
                "cep_audit_path": self.cep_audit}

    def weather_commands(self):
        commands = []
        for year in self.years:
            for profile in self.profiles:
                common = ["--base-input-dir", str(self.input_root), "--grid-token", self.case,
                          "--maintenance-year-profile", profile]
                commands.append((f"weather_weights_{year}_{profile}", [
                    str(self.python), "-B", str(self.repo / "weather_year_weights/weather_year_probabilities_generation.py"),
                    "--year", str(year), "--data-root", str(self.input_root / "weather_source"), "--system-inputs", *common]))
                commands.append((f"weather_reduction_{year}_{profile}", [
                    str(self.python), "-B", str(self.repo / "weather_year_weights/weather_year_reduction.py"),
                    "--target-year", str(year), *common, "--n-representative-years", "7"]))
        return commands

    def maintenance_command(self, dry=False):
        model = maintenance_model_alias(self.case)
        return [str(self.maintenance_python), "-B", str(self.repo / "planning/maintenance_native.py"),
                "--maintenance-repo", str(self.maintenance_repo), "--evaluation-workers", str(self.evaluation_workers),
                "--repo-root", str(self.maintenance_repo), "--python-exe", str(self.maintenance_python),
                "--input-root", str(self.input_root), "--output-root", str(self.output_root),
                "--network-reduction-variant", "res_ward",
                "--line-max-loading-factor", str(LINE_MAX_LOADING_FACTOR), "--models", model,
                f"--model-name-{model}", self.case, "--national-resource-model", model,
                "--years", *map(str, self.years), "--profiles", *self.profiles, "--guards", *self.guards,
                "--phases", *self.phases, "--run-tag", self.run_tag + ("_dry" if dry else ""),
                "--log-root", str(self.run_dir / ("native_dry_run" if dry else "native")),
                *(["--dry-run"] if dry else [])]

    def audit_command(self):
        return [str(self.maintenance_python), "-B", str(self.repo / "planning/maintenance_audit.py"),
                "--input-root", str(self.input_root), "--output-root", str(self.output_root),
                "--log-root", str(self.run_dir / "native"), "--run-tag", self.run_tag,
                "--case-name", self.case, "--maintenance-repo", str(self.maintenance_repo),
                "--sequential-order", "gms_tms",
                "--evaluation-workers", str(self.evaluation_workers), "--years", *map(str, self.years), "--profiles", *self.profiles,
                "--guards", *self.guards, "--phases", *self.phases, "--report-dir", str(self.run_dir / "audit")]

    def description(self):
        return {"mode": "plan", "writes_files": False, "starts_jobs": False,
                "input_root": str(self.input_root), "output_root": str(self.output_root),
                "run_dir": str(self.run_dir), "run_tag": self.run_tag, "source_variant": "cep",
                "years": list(self.years), "profiles": list(self.profiles), "guards": list(self.guards), "phases": list(self.phases),
                "prepare": ["adapter.prepare_inputs", *[command for _, command in self.weather_commands()],
                            self.maintenance_command(True)],
                "execute": [self.maintenance_command(False), self.audit_command()],
                "note": "Preparation requires --prepare and a passed --cep-audit; maintenance requires --execute. No controller or automation is modified."}


class Runner:
    """Execute the explicit check, prepare and run phases with recorded evidence.

    Locks cover both the requested run and the shared warm-start family. Stage
    records and source hashes distinguish a finished preparation from files
    left behind by interruption; existing results are never adopted implicitly.
    """
    def __init__(self, plan, adapter=None, run_command=None, runtime_probe=None):
        self.plan = plan
        self.adapter = adapter
        self.run_command = run_command or subprocess.run
        self.runtime_probe = runtime_probe or probe_runtime
        self.runtime_checks = {}
        self.state_path = plan.run_dir / "cep_maintenance_runner.json"
        self.state = None

    def _adapter(self):
        if self.adapter is None:
            from planning import maintenance_inputs
            self.adapter = maintenance_inputs
        return self.adapter

    def _source_report(self, prepared=False):
        if self.plan.cep_audit is None:
            raise ValueError("--cep-audit is required and must identify the passed CEP export audit")
        method = self._adapter().validate_prepared_inputs if prepared else self._adapter().inspect_inputs
        report = method(self.plan.config, self.plan.input_root, **self.plan.adapter_kwargs())
        if report.get("ready") is not True:
            raise RuntimeError("CEP maintenance inputs are not ready: " + "; ".join(map(str, report.get("errors", ["readiness rejected"]))))
        return report

    def check(self):
        self.plan.validate_isolation()
        has_manifest = (self.plan.input_root / MANIFEST).is_file()
        report = self._source_report(prepared=has_manifest)
        prepared_state = read_json(self.state_path) if self.state_path.is_file() else None
        ready_to_execute = False
        if prepared_state and prepared_state.get("status") == "prepared":
            if prepared_state.get("identity") != self.plan.identity():
                raise RuntimeError("Preparation identity changed; prepared inputs are not ready to execute")
            if prepared_state.get("input_manifest_sha256") != sha256(self.plan.input_root / MANIFEST):
                raise RuntimeError("Prepared CEP input manifest changed")
            if prepared_state.get("weather_sha256") != self._weather_evidence():
                raise RuntimeError("Prepared CEP weather artifacts changed")
            self._native_status(True)
            ready_to_execute = True
        return {"mode": "check", "status": "ready", "writes_files": False, "starts_jobs": False,
                "source_report": report, "prepared_inputs_checked": has_manifest,
                "prepared_state_exists": prepared_state is not None,
                "preparation_status": prepared_state.get("status") if prepared_state else "not_prepared",
                "ready_to_execute": ready_to_execute,
                "run_dir": str(self.plan.run_dir), "execution_authorized": False}

    def _preflight(self):
        self.plan.validate_isolation()
        for path in (self.plan.config, self.plan.python, self.plan.maintenance_python,
                     self.plan.maintenance_repo / "run_maintenance_pipeline.py",
                     self.plan.repo / "planning/maintenance_native.py", self.plan.repo / "planning/maintenance_audit.py",
                     self.plan.repo / "weather_year_weights/weather_year_probabilities_generation.py",
                     self.plan.repo / "weather_year_weights/weather_year_reduction.py"):
            if not path.is_file():
                raise FileNotFoundError(f"Required runtime/source file does not exist: {path}")

        self.runtime_checks = {}
        for role, python, modules in (
                ("weather", self.plan.python, ("numpy", "pandas")),
                ("maintenance", self.plan.maintenance_python, ("numpy", "pandas", "gurobipy"))):
            report = self.runtime_probe(python, modules)
            self.runtime_checks[role] = report
            if report.get("missing"):
                option = "--python" if role == "weather" else "--maintenance-python"
                raise RuntimeError(f"{role} Python {python} is missing {', '.join(report['missing'])}; "
                                   f"select an existing compatible environment with {option}. No preparation/solve has started.")

    def _unused_output_tag(self):
        token = f"_{self.plan.run_tag.casefold()}_tyndp_"
        for profile in self.plan.profiles:
            for year in self.plan.years:
                directories = [self.plan.output_root / profile / str(year),
                               self.plan.output_root / CASE_FAMILIES[self.plan.case] / str(year) / profile]
                for path in (path for directory in directories for path in directory.glob("*")):
                    if path.is_dir() and token in path.name.casefold():
                        raise FileExistsError(f"Maintenance outputs already use this run tag; choose a distinct fresh experiment: {path}")

    def _save(self):
        self.state["updated_at_utc"] = now()
        write_json(self.state_path, self.state)

    def _stage(self, name, command, cwd):
        item = {"state": "running", "command": command, "cwd": str(cwd), "started_at_utc": now()}
        self.state["stages"][name] = item
        self._save()
        log = self.plan.run_dir / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("x", encoding="utf-8") as handle:
            handle.write(subprocess.list2cmdline(command) + "\n")
            handle.flush()
            result = self.run_command(command, cwd=cwd, env=environment(command[0]),
                                      stdout=handle, stderr=subprocess.STDOUT, check=False)
        item.update(state="completed" if result.returncode == 0 else "failed",
                    returncode=result.returncode, ended_at_utc=now(), log=str(log))
        self._save()
        if result.returncode != 0:
            raise RuntimeError(f"{name} failed with exit code {result.returncode}; see {log}")

    def _native_status(self, dry):
        path = self.plan.run_dir / ("native_dry_run" if dry else "native") / "status.json"
        value = read_json(path)
        expected_tag = self.plan.run_tag + ("_dry" if dry else "")
        if value.get("state") != "completed" or value.get("dry_run") is not dry or value.get("run_tag") != expected_tag:
            raise RuntimeError(f"Native supervisor did not complete the expected {'dry run' if dry else 'maintenance run'}: {path}")

    def _weather_evidence(self):
        """Check native provenance and freeze every generated reduction artifact."""
        root = self.plan.input_root / "weather_year_reduction"
        for year in self.plan.years:
            for profile in self.plan.profiles:
                directory = root / f"target_year_{year}" if profile == "jan_dec" else root / "scenarios" / profile / f"target_year_{year}"
                weights = read_json(directory / "weather_year_weights_manifest.json")
                reduction = read_json(directory / "k07" / f"weather_year_reduction_manifest_target_year_{year}_k07.json")
                for manifest in (weights, reduction):
                    if manifest.get("target_year") != year or manifest.get("maintenance_year_profile") != profile:
                        raise RuntimeError(f"Weather provenance year/profile mismatch: {directory}")
                    for role, raw_path in manifest.get("input_files", {}).items():
                        if raw_path is not None:
                            candidate = Path(raw_path).resolve()
                            if self.plan.input_root not in candidate.parents or not candidate.is_file():
                                raise RuntimeError(f"Weather source escaped the isolated CEP family: {role}={candidate}")
                if weights.get("system_inputs") is not True:
                    raise RuntimeError(f"Weather weights were not computed in CEP system-input mode: {directory}")
                if set(weights.get("input_files", {})) != {"load", "res", "source_peak_schedule"}:
                    raise RuntimeError(f"Incomplete CEP weather-source provenance: {directory}")
                for raw_path in weights["input_files"].values():
                    candidate = Path(raw_path).resolve()
                    if self.plan.input_root / "weather_source" not in candidate.parents:
                        raise RuntimeError(f"Weather weights did not use CEP hourly sources: {candidate}")
                if (reduction.get("grid_token") != self.plan.case or reduction.get("num_weeks") != 52
                    or reduction.get("n_representative_years_requested") != 7 or reduction.get("n_representative_years_used") != 7):
                    raise RuntimeError(f"Weather reduction scientific scope mismatch: {directory}")
                # The native reducer consumes the generated weekly system peaks.
                # It records load/res as null in this mode; those hourly sources
                # are already identified by the weights manifest above.
                for role, expected in (
                    ("weather_weights", directory / "weather_year_weights.csv"),
                    ("week_schedule", directory / "maintenance_year_week_schedule.csv"),
                ):
                    raw_path = reduction.get("input_files", {}).get(role)
                    if not raw_path:
                        raise RuntimeError(f"Missing CEP reduction source {role}: {directory}")
                    if Path(raw_path).resolve() != expected.resolve():
                        raise RuntimeError(f"CEP reduction source {role} belongs to another year/profile: {raw_path}")
                for raw_path in reduction.get("output_files", {}).values():
                    candidate = Path(raw_path).resolve()
                    if root not in candidate.parents or not candidate.is_file():
                        raise RuntimeError(f"Missing/foreign native weather reduction output: {raw_path}")
        files = {str(path.relative_to(root)): sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}
        if not files:
            raise RuntimeError("CEP weather preparation produced no files")
        return files

    @contextmanager
    def _file_lock(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "run_tag": self.plan.run_tag, "started_at_utc": now()}, handle)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)

    @contextmanager
    def _exclusive(self):
        # Different run tags still share this family's native warm_start namespace.
        # Keep the family lock outside the tree so an empty adapter destination stays empty.
        family = self.plan.input_root.parent / f".{self.plan.input_root.name}.lock"
        run = self.plan.run_dir / "cep_maintenance_runner.lock"
        with self._file_lock(family), self._file_lock(run):
            yield

    def prepare(self):
        """Acquire exclusive ownership and stage verified inputs without solving."""
        self._preflight()
        self._source_report()
        with self._exclusive():
            return self._prepare()

    def _prepare(self):
        if self.state_path.exists():
            raise FileExistsError(f"Run state already exists; use its --execute after reviewing preparation, or choose fresh roots/tag: {self.state_path}")
        self.state = {"schema_version": 1, "status": "preparing", "created_at_utc": now(),
                      "identity": self.plan.identity(), "runtime_checks": self.runtime_checks, "stages": {}, "scientific_audit": "not_run"}
        self._save()
        try:
            self._adapter().prepare_inputs(self.plan.config, self.plan.input_root, **self.plan.adapter_kwargs())
            self._source_report(prepared=True)
            manifest = read_json(self.plan.input_root / MANIFEST)
            if manifest.get("source_variant") != "cep" or manifest.get("status") != "prepared":
                raise RuntimeError("The prepared input manifest does not identify the CEP variant")
            self.state["input_manifest_sha256"] = sha256(self.plan.input_root / MANIFEST)
            self._save()
            for name, command in self.plan.weather_commands():
                self._stage(name, command, self.plan.repo)
            self.state["weather_sha256"] = self._weather_evidence()
            self._save()
            self._stage("maintenance_dry_run", self.plan.maintenance_command(True), self.plan.maintenance_repo)
            self._native_status(True)
            self.state.update(status="prepared", prepared_at_utc=now())
            self._save()
            return self.state
        except BaseException as exc:
            self.state.update(status="preparation_failed", error=str(exc))
            self._save()
            raise

    def execute(self):
        """Run the native maintenance matrix only after preparation revalidation."""
        self._preflight()
        if not self.state_path.is_file():
            raise RuntimeError("No prepared run state; invoke --prepare first with these roots and run tag")
        with self._exclusive():
            return self._execute()

    def _execute(self):
        if not self.state_path.is_file():
            raise RuntimeError("No prepared run state; invoke --prepare first with these roots and run tag")
        self.state = read_json(self.state_path)
        if self.state.get("status") != "prepared":
            raise RuntimeError(f"Refusing to repeat/start an unprepared maintenance run: state={self.state.get('status')}")
        if self.state.get("identity") != self.plan.identity():
            raise RuntimeError("Preparation identity changed (configuration/audit/hash/roots/tag/resources); prepare a separate fresh run")
        self._source_report(prepared=True)
        manifest_path = self.plan.input_root / MANIFEST
        if self.state.get("input_manifest_sha256") != sha256(manifest_path):
            raise RuntimeError("Prepared CEP input manifest changed")
        if self.state.get("weather_sha256") != self._weather_evidence():
            raise RuntimeError("Prepared CEP weather artifacts changed")
        self._native_status(True)
        self._unused_output_tag()
        self.state.update(status="executing", execution_authorized_at_utc=now(), runtime_checks=self.runtime_checks)
        self._save()
        try:
            self._stage("maintenance", self.plan.maintenance_command(False), self.plan.maintenance_repo)
            self._native_status(False)
            self._stage("maintenance_audit", self.plan.audit_command(), self.plan.repo)
            report = read_json(self.plan.run_dir / "audit/maintenance_audit.json")
            if report.get("status") != "passed":
                raise RuntimeError("Maintenance audit did not pass; no usable-result claim or FRS handoff approval")
            for name in ("maintenance_audit_results.csv", "maintenance_frs_handoff.json"):
                if not (self.plan.run_dir / "audit" / name).is_file():
                    raise RuntimeError(f"Maintenance audit omitted required report: {name}")
            self.state.update(status="completed", scientific_audit="passed", finished_at_utc=now(),
                              audit_report=str(self.plan.run_dir / "audit/maintenance_audit.json"),
                              frs_handoff=str(self.plan.run_dir / "audit/maintenance_frs_handoff.json"))
            self._save()
            return self.state
        except BaseException as exc:
            self.state.update(status="execution_failed", scientific_audit="not_passed", error=str(exc))
            self._save()
            raise


def parse_args(argv=None):
    """Parse explicit phase flags and require an identifiable run before mutation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cep-audit", type=Path)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--static-source-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--run-tag", default="cep_maintenance_PLAN")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Weather Python (NumPy/pandas; plots are not requested); default: this interpreter")
    parser.add_argument("--maintenance-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--maintenance-repo", type=Path, default=REPO.parent / "maintenance_model")
    parser.add_argument("--evaluation-workers", type=int, default=24)
    parser.add_argument("--years", type=int, nargs="+", choices=YEARS, default=list(YEARS))
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--guards", nargs="+", choices=GUARDS, default=list(GUARDS))
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    parser.add_argument("--check", action="store_true", help="Read-only source/readiness check")
    parser.add_argument("--dry-run", action="store_true", help="Read-only plan (same as default)")
    parser.add_argument("--prepare", action="store_true", help="Explicitly stage isolated inputs, weather reductions and native dry run")
    parser.add_argument("--execute", action="store_true", help="Explicitly run maintenance and its scientific audit")
    args = parser.parse_args(argv)
    if (args.check or args.dry_run) and (args.prepare or args.execute):
        parser.error("--check/--dry-run cannot be combined with --prepare/--execute")
    if args.prepare or args.execute:
        if args.run_tag == "cep_maintenance_PLAN":
            parser.error("--prepare/--execute require an explicit distinct --run-tag")
    if (args.check or args.prepare or args.execute) and args.cep_audit is None:
        parser.error("--cep-audit is required for --check/--prepare/--execute")
    return args


def make_plan(args, settings):
    """Resolve CEP-specific defaults into an immutable plan without creating files."""
    from planning.common import export_project_root, format_path
    if settings.get("variant_suffix") != "_cep" or not set(args.years) <= set(map(int, settings.get("horizons", []))):
        raise ValueError("This workflow requires the _cep variant with all selected horizons configured")
    project = Path(str(settings["project_root"])).resolve()
    from tyndp_common.settings import DATA_ROOT, MAINTENANCE_RESULTS_ROOT
    coupling = settings.get("coupling") or {}
    family = CASE_FAMILIES[str(settings["network_case"])]
    input_base = (format_path(coupling["maintenance_input_root"], settings)
                  if coupling.get("maintenance_input_root") else DATA_ROOT / "inputs/cep" / family)
    input_family = input_base / "standalone" / args.run_tag
    static_source = (format_path(coupling["static_source_root"], settings)
                     if coupling.get("static_source_root") else DATA_ROOT / "inputs" / ("fcuc" if family == "fcuc" else "paper"))
    resolved = lambda value, default: Path(value or default).resolve()
    return Plan(config=args.config.resolve(), cep_audit=args.cep_audit.resolve() if args.cep_audit else None,
                project=project, case=str(settings["network_case"]),
                input_root=resolved(args.input_root, input_family),
                static_root=resolved(args.static_source_root, static_source),
                output_root=resolved(args.output_root, MAINTENANCE_RESULTS_ROOT / "coupling"),
                run_dir=resolved(args.run_dir, MAINTENANCE_RESULTS_ROOT / "reports/runs" / args.run_tag), run_tag=args.run_tag,
                python=args.python.resolve(), maintenance_python=args.maintenance_python.resolve(),
                maintenance_repo=args.maintenance_repo.resolve(), evaluation_workers=args.evaluation_workers,
                years=tuple(args.years), profiles=tuple(args.profiles), guards=tuple(args.guards), phases=tuple(args.phases),
                export_root=export_project_root(settings).resolve() if settings.get("export_root") else project,
                source_input_root=format_path(settings["input_root"], settings) if settings.get("input_root") else None)


def main(argv=None):
    """Dispatch the requested phase, printing only a plan when no phase is selected."""
    args = parse_args(argv)
    try:
        from planning.common import load_settings
        plan = make_plan(args, load_settings(args.config))
        plan.validate_isolation()
        runner = Runner(plan)
        if args.check:
            result = runner.check()
        elif args.prepare or args.execute:
            result = runner.prepare() if args.prepare else None
            if args.execute:
                result = runner.execute()
        else:
            result = plan.description()
        print(json.dumps(result, indent=2, default=str))
        return 0
    except ModuleNotFoundError as exc:
        print(f"CEP maintenance data environment is missing {exc.name}; launch this runner in the CEP/normal "
              "data environment with NumPy, pandas, PyArrow and PyYAML, and select the native environment "
              "separately with --maintenance-python.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"CEP maintenance: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
