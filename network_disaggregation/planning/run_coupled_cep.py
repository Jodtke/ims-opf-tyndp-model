"""Stage the chain CEP2030 -> maintenance2030 -> CEP2040 -> maintenance2040.

The existing 2030 solution is audited and reused. --prepare builds only the
2030 maintenance inputs and a native dry run. --execute advances the chain;
the default prints a plan. Each stage has its own immutable configuration,
input family and logs. No running production controller is adopted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from planning.common import export_project_root, format_path, load_settings, output_dir, overlaps_project_inputs, year_path
from planning.run_cep_maintenance import environment, now, overlaps, read_json, sha256, write_json

REPO = Path(__file__).resolve().parents[1]


@contextmanager
def exclusive_chain(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def selected_handoff(report: dict, guard: str, network_case: str | None = None) -> dict:
    if report.get("maintenance_audit_passed") is not True or report.get("source_variant") != "cep":
        raise ValueError("A passed CEP maintenance audit is required before planning 2040")
    matches = [item for item in report.get("candidates", [])
               if item.get("year") == 2030 and item.get("guard") == guard
               and item.get("network_mode") == "opf"]
    if len(matches) != 1:
        raise ValueError("Expected exactly one audited 2030 OPF maintenance handoff")
    if network_case is not None and matches[0].get("network_case") != network_case:
        raise ValueError("Maintenance handoff belongs to a different network case")
    return matches[0]


def handoff_files(path: Path, guard: str) -> list[Path]:
    selected = selected_handoff(read_json(path), guard)
    run = Path(selected["run_dir"])
    return [run / name for name in ("maint_units_linemaint.csv", "opf_thermal_units.csv",
                                   "opf_maintenance_year_week_mapping.csv", "run_metrics_linemaint.csv",
                                   "run_config.json")]


def expansion_settings(base: dict, config: dict, handoff: dict) -> dict:
    """Retain planning assumptions, change only the stage and its maintenance source."""
    result = deepcopy(base)
    result.pop("config_path", None)
    # Resolve the old input root before changing output_root (the default is relative).
    result["input_root"] = str(year_path(base, "input_root"))
    result["horizons"] = [2040]
    result["output_root"] = str(config.get("expansion_output_root") or Path(config["run_root"]) / "expansion2040")
    result["export_root"] = (str(Path(result["output_root"]) / "model")
                             if result.get("storage_layout") == "compact" else result["output_root"])
    if result.get("storage_layout") == "compact":
        result["export_timeseries_root"] = "{output_root}/timeseries"
    result.setdefault("production", {})["predecessor"] = deepcopy(config["predecessor"])
    result["production"].pop("horizon_checkpoint_dir", None)
    outages = result["thermal_outages"]
    if outages.get("enabled") is not True:
        raise ValueError("Coupled planning requires explicit thermal outage modelling")
    if outages["maintenance"].get("calendar") != "w17_w16":
        raise ValueError("This chain requires the w17_w16 planning/maintenance calendar")
    if config.get("thermal_availability_root"):
        # Honour explicit archived chain configs; current studies retain the
        # shared input-root/year/availability template of their source config.
        outages["output_dir"] = str(Path(config["thermal_availability_root"]) / "target_year_{year}")
    else:
        outages.setdefault("output_dir", "{input_root}/{year}/availability")
    outages["maintenance_sources"] = {2040: {
        # The solver may filter tiny/non-maintainable units from the full inventory.
        # Only the audited, actually scheduled fleet can donate outage calendars.
        "reference_units_csv": str(Path(handoff["run_dir"]) / "opf_thermal_units.csv"),
        "run_dir": handoff["run_dir"], "calendar_year": 2030,
    }}
    result["coupling_provenance"] = {"maintenance_source_year": 2030,
                                    "full_2030_inventory": handoff["thermal_units"],
                                    "maintenance_run": handoff["run_dir"]}
    return result


class Chain:
    def __init__(self, config_path: Path):
        self.path = config_path.resolve()
        self.config = yaml.safe_load(self.path.read_text(encoding="utf-8-sig"))
        self.integrated_config = "source_config" not in self.config
        if self.integrated_config:
            # One study file now drives both the 2030 solve and its follow-up.
            # Bind the immutable production snapshot, never a guessed/latest run.
            # Archived standalone chain configs retain their explicit paths/hashes.
            settings = load_settings(self.path)
            self.config = deepcopy(settings.get("coupling") or {})
            run_name = settings["production"].get("run_name")
            if settings["horizons"] != [2030] or not run_name:
                raise ValueError("Coupled study requires horizons [2030] and production.run_name")
            if Path(run_name).name != run_name or run_name in {".", ".."}:
                raise ValueError("production.run_name must be one plain directory name")
            for key in ("run_root", "maintenance_input_root", "static_source_root",
                        "thermal_availability_root", "expansion_output_root"):
                value = self.config.get(key)
                if value is not None:
                    self.config[key] = str(format_path(value, settings))
            source_run = (output_dir(settings) / "run" if settings.get("storage_layout") == "compact"
                          else output_dir(settings) / "runs" / run_name)
            source_config = str(source_run / "config.yaml")
            self.config.update(network_case=settings["network_case"], storage_layout=settings.get("storage_layout"),
                               source_config=source_config, planning_config=str(self.path),
                               predecessor={"year": 2030, "config": source_config,
                                            "checkpoint": str(source_run / "completed_horizons/target_year_2030.json")})
        self.root = Path(self.config["run_root"]).resolve()
        self.inputs = Path(self.config["maintenance_input_root"]).resolve()
        from tyndp_common.settings import MAINTENANCE_RESULTS_ROOT
        self.maintenance_output = Path(self.config.get("maintenance_output_root", MAINTENANCE_RESULTS_ROOT / "coupling"))
        self.tag = self.config["run_tag"]
        self.guard = self.config.get("guard", "export_guard")
        if self.guard not in {"export_guard", "no_export_guard"}:
            raise ValueError("Unknown export guard")
        if not self.tag.startswith("cep_") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in self.tag):
            raise ValueError("Use a plain cep_ run tag")
        self.python = str(self.config.get("python") or sys.executable)
        self.maintenance_python = str(self.config.get("maintenance_python") or self.python)
        self.state_path = self.root / "coupled_state.json"
        self.source = Path(self.config["source_config"]).resolve()
        self.planning_source = Path(self.config.get("planning_config", self.source))
        if not self.planning_source.is_absolute():
            self.planning_source = self.path.parent / self.planning_source
        self.planning_source = self.planning_source.resolve()
        self.state = None

    def maintenance_command(self, year, *, execute=False):
        stage = self.root / f"maintenance{year}"
        source = self.source if year == 2030 else self.production_dir / "config.yaml"
        audit = self.root / "source2030_audit.json" if year == 2030 else self.production_dir / "export_audit.json"
        return [self.python, "-B", "-m", "planning.run_cep_maintenance",
                "--config", str(source), "--cep-audit", str(audit),
                "--input-root", str(self.inputs / str(year)),
                "--static-source-root", self.config["static_source_root"],
                "--output-root", str(self.maintenance_output),
                "--run-dir", str(stage / "run"), "--run-tag", f"{self.tag}_{year}",
                "--maintenance-repo", self.config["maintenance_repo"],
                "--python", self.python, "--maintenance-python", self.maintenance_python,
                "--years", str(year), "--profiles", "w17_w16", "--guards", self.guard,
                "--phases", "tyndp_opf", "--execute" if execute else "--prepare"]

    @property
    def production_dir(self):
        output = Path(self.config.get("expansion_output_root") or self.root / "expansion2040")
        return output / "run" if self.config.get("storage_layout") == "compact" else output / "runs" / f"{self.tag}_2040"

    def description(self):
        return {"run_root": str(self.root), "maintenance_input_root": str(self.inputs),
                "profile": "w17_w16", "guard": self.guard,
                "stages": ["audit_existing_2030", "prepare_maintenance2030", "maintenance2030",
                           "freeze_maintenance2030_for_2040", "expansion2040",
                           "prepare_maintenance2040", "maintenance2040"],
                "prepare_command": self.maintenance_command(2030),
                "predecessor": self.config["predecessor"],
                "starts_jobs": False}

    def _initialize(self):
        source_settings = load_settings(self.source)
        planning_settings = load_settings(self.planning_source)
        # A k128 result cannot seed a k256 chain, even if its files are valid.
        expected_case = self.config.get("network_case", source_settings["network_case"])
        if source_settings["network_case"] != expected_case or planning_settings["network_case"] != expected_case:
            raise ValueError("Source, planning configuration and chain must use the same network case")
        destinations = [self.root, self.inputs]
        if self.config.get("expansion_output_root"):
            destinations.append(Path(self.config["expansion_output_root"]).resolve())
        for destination in destinations:
            if overlaps_project_inputs(destination, source_settings["project_root"]):
                raise ValueError(f"Chain destination overlaps project inputs: {destination}")
            for source in (output_dir(source_settings), export_project_root(source_settings),
                           year_path(source_settings, "input_root"),
                           self.config["static_source_root"], self.config["maintenance_repo"]):
                if overlaps(destination, source):
                    raise ValueError(f"Chain destination overlaps a source: {destination}, {source}")
        expansion_output = self.config.get("expansion_output_root")
        if overlaps(self.root, self.inputs) or (expansion_output and overlaps(expansion_output, self.inputs)):
            raise ValueError("Chain logs/results and maintenance inputs must be separate")
        identity = {"config_sha256": sha256(self.path), "source_config_sha256": sha256(self.source),
                    "planning_config_sha256": sha256(self.planning_source)}
        if self.integrated_config:
            # Pin inherited settings too: hashing only the small study YAML
            # would miss edits to its shared coupling/planning base files.
            resolved = yaml.safe_dump({"chain": self.config, "planning": planning_settings}, sort_keys=True)
            identity["resolved_config_sha256"] = hashlib.sha256(resolved.encode("utf-8")).hexdigest()
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            if self.state["identity"] != identity:
                raise ValueError("Chain/source configuration changed; use a fresh chain")
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise FileExistsError(f"Choose an empty chain root: {self.root}")
            self.state = {"schema_version": 1, "identity": identity,
                          "created_at": now(), "status": "prepared", "stages": {}}
            self.save()

    def save(self):
        self.state["updated_at"] = now()
        write_json(self.state_path, self.state)

    def _stage(self, name, command, evidence, extra_evidence=None):
        old = self.state["stages"].get(name)
        if old:
            if old["command"] != command:
                raise RuntimeError(f"Stage command changed: {name}")
            if old["status"] != "complete":
                raise RuntimeError(f"Inspect the interrupted/failed {name} stage before starting a fresh chain")
            for path, digest in old["evidence"].items():
                if not Path(path).is_file() or sha256(path) != digest:
                    raise RuntimeError(f"Completed stage evidence changed: {path}")
            return
        log = self.root / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        record = {"status": "running", "started_at": now(), "command": command, "log": str(log)}
        self.state["stages"][name] = record
        self.state["status"] = name
        self.save()
        try:
            with log.open("x", encoding="utf-8") as stream:
                print(f"{now()} {name}: {log}", flush=True)
                process = subprocess.run(command, cwd=REPO, env=environment(command[0]),
                                         stdout=stream, stderr=subprocess.STDOUT, check=False)
            if process.returncode:
                raise RuntimeError(f"{name} exited {process.returncode}; see {log}")
            evidence = list(evidence) + (extra_evidence() if extra_evidence else [])
            record.update(status="complete", finished_at=now(),
                          evidence={str(path): sha256(path) for path in evidence})
            self.save()
        except BaseException as error:
            record.update(status="failed", error=str(error))
            self.state["status"] = "failed"
            self.save()
            raise

    def prepare(self):
        self._initialize()
        # Check carry-over before spending time on maintenance input preparation.
        from planning.production_horizons import import_predecessor
        check = load_settings(self.source)
        check["horizons"] = [2040]
        check.setdefault("production", {})["predecessor"] = self.config["predecessor"]
        _, predecessor = import_predecessor(check, 2040)
        if predecessor["config_sha256"] != sha256(self.source):
            raise ValueError("Maintenance source and predecessor belong to different 2030 configurations")
        # The local export used by the maintenance adapter must contain the same
        # solution as the transferred copy whose carry-over will enter 2040.
        original_check = deepcopy(check)
        original_check["production"]["predecessor"]["path_mappings"] = []
        import_predecessor(original_check, 2040)
        self.state["predecessor"] = predecessor
        self.save()
        audit = self.root / "source2030_audit.json"
        self._stage("audit2030", [self.python, "-B", "-m", "planning.audit_cep_export",
                                  "--config", str(self.source), "--horizons", "2030", "--report", str(audit)], [audit])
        prepared = self.root / "maintenance2030/run/cep_maintenance_runner.json"
        # The runner state legitimately changes during execute; pin the immutable input manifest instead.
        manifest = self.inputs / "2030/cep_maintenance_manifest.json"
        self._stage("prepare2030", self.maintenance_command(2030), [manifest])
        if not prepared.is_file():
            raise RuntimeError("Maintenance 2030 preparation omitted runner state")
        if "maintenance2030" not in self.state["stages"]:
            self.state["status"] = "ready_for_maintenance2030"
        self.save()

    def execute(self):
        self.prepare()
        handoff_path = self.root / "maintenance2030/run/audit/maintenance_frs_handoff.json"
        self._stage("maintenance2030", self.maintenance_command(2030, execute=True), [handoff_path],
                    extra_evidence=lambda: handoff_files(handoff_path, self.guard))
        handoff = selected_handoff(read_json(handoff_path), self.guard, self.config.get("network_case"))
        target = self.root / "expansion2040.yaml"
        payload = expansion_settings(load_settings(self.planning_source), self.config, handoff)
        encoded = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        if target.exists() and target.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("The frozen 2040 configuration changed")
        if not target.exists():
            target.write_text(encoded, encoding="utf-8")
        marker = year_path(payload, "thermal_outages.output_dir", 2040) / "maintenance_ready.json"
        # A fresh paper chain has its own weather-selection store. Produce the
        # 2040 ranking before availability preparation reads that selection.
        if self.config.get("prepare_weather_selection", False):
            selection = year_path(payload, "weather_years.selection_csv", 2040)
            self._stage("weather2040", [self.python, "-B", "-m", "planning.weather_years",
                                        "--config", str(target), "--years", "2040"],
                        [selection, selection.with_suffix(".json")])
        self._stage("freeze2030", [self.python, "-B", "-m", "planning.prepare_thermal_availability",
                                   "--config", str(target), "--horizons", "2040", "--finalize-maintenance"], [target, marker])
        audit = self.production_dir / "export_audit.json"
        self._stage("expansion2040", [self.python, "-B", "-m", "planning.production",
                                      "--config", str(target), "--run-name", f"{self.tag}_2040", "--execute"], [audit])
        manifest = self.inputs / "2040/cep_maintenance_manifest.json"
        self._stage("prepare2040", self.maintenance_command(2040), [manifest])
        final = self.root / "maintenance2040/run/audit/maintenance_frs_handoff.json"
        self._stage("maintenance2040", self.maintenance_command(2040, execute=True), [final])
        self.state.update(status="complete", final_maintenance_handoff=str(final))
        self.save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    chain = Chain(args.config)
    if not (args.prepare or args.execute):
        print(json.dumps(chain.description(), indent=2))
        return 0
    # Exclusive ownership; do not race a second invocation of this chain.
    lock = chain.root.parent / f"{chain.root.name}.coupled.lock"
    with exclusive_chain(lock):
        chain.execute() if args.execute else chain.prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
