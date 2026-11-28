"""Supervise CEP, export audit and FCUC load checks with one wall deadline.

Run ``python -m planning.production --config planning/configs/cep_maintenance_paper_k128.yaml`` for
read-only preflight. Only an explicit ``--execute`` starts the production chain.
All children use the current interpreter; run-specific files live below the
configured output_root/runs, independently of the repository location.

The controller owns processes and the total wall budget; ``run_cep`` owns the
myopic 2025 -> 2030 -> 2040 calculation. ``production_checks`` verifies solver
certificates and exported data, while ``production_horizons`` records horizons
that can safely be skipped on restart. None of these checks renews a deadline.

The manifest pins configuration and source bytes. Develop changes in another
Git worktree while a run is active: even a comment edit in this checkout would
invalidate the next source check in the running worker.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# Keep these names importable for archived recovery scripts and callers. The
# implementation stays standard-library-only for lightweight supervision.
from planning.artifacts import atomic_write_json as write_json, file_sha256 as digest

REPO = Path(__file__).resolve().parents[1]
MAX_WALL_SECONDS = 7 * 24 * 3600


class ProductionTimeLimit(RuntimeError):
    """The shared production budget expired, including preparation and export."""


def now():
    """Return a timezone-qualified UTC timestamp for persistent run records."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Deadline:
    """One budget measured by wall time and a process-local monotonic clock.

    The minimum of both clocks prevents a backward clock adjustment from adding
    solver time. Restart reconstructs the monotonic end from the persisted wall
    end and consumed budget; it never starts another 168-hour allowance.
    """
    epoch: float
    monotonic: float
    wall_limit_s: float | None = None
    elapsed_before: float = 0.
    started_monotonic: float | None = None

    @classmethod
    def after(cls, seconds, *, hard_epoch=None):
        """Create a new, explicitly selected budget, capped at seven days."""
        if isinstance(seconds, bool):
            raise ValueError("Production wall limit must be numeric")
        seconds = float(seconds)
        if not math.isfinite(seconds) or not 0. < seconds <= MAX_WALL_SECONDS:
            raise ValueError("Production wall limit must be positive and at most 168 hours")
        monotonic, current = time.monotonic(), time.time()
        epoch = current + seconds
        if hard_epoch is not None:
            if isinstance(hard_epoch, bool) or not math.isfinite(float(hard_epoch)):
                raise ValueError("Invalid absolute production deadline")
            epoch = min(epoch, float(hard_epoch))
            if epoch <= current:
                raise ProductionTimeLimit("Original production deadline exhausted")
        return cls(epoch, monotonic + epoch - current, seconds, 0., monotonic)

    @classmethod
    def restore(cls, epoch, wall_limit_s, elapsed_s, last_observed_epoch):
        """Keep the original wall end and consumed time across process restarts."""
        if any(isinstance(value, bool) for value in (epoch, wall_limit_s, elapsed_s, last_observed_epoch)):
            raise ValueError("Invalid persisted production deadline")
        values = [float(value) for value in (epoch, wall_limit_s, elapsed_s, last_observed_epoch)]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Nonfinite persisted production deadline")
        epoch, wall_limit_s, elapsed_s, observed = values
        if not 0. < wall_limit_s <= MAX_WALL_SECONDS or elapsed_s < 0.:
            raise ValueError("Invalid persisted production budget")
        current = time.time()
        if current < observed:
            raise ProductionTimeLimit("Wall clock moved backwards since the last production checkpoint")
        left = min(epoch - current, wall_limit_s - elapsed_s)
        if left <= 0.:
            raise ProductionTimeLimit("Original production deadline or consumed budget exhausted")
        monotonic = time.monotonic()
        return cls(epoch, monotonic + left, wall_limit_s, elapsed_s, monotonic)

    def elapsed(self):
        """Return consumed seconds across previous and current controller lives."""
        if self.started_monotonic is None:
            return self.elapsed_before
        return self.elapsed_before + max(0., time.monotonic() - self.started_monotonic)

    def remaining(self):
        """Return usable seconds, or fail before any more child work can start."""
        left = min(self.epoch - time.time(), self.monotonic - time.monotonic())
        if left <= 0.:
            raise ProductionTimeLimit("Global production wall deadline reached")
        return left


def stage_environment(deadline):
    """Give every child the same interpreter libraries, checkout and wall end."""
    env = dict(os.environ)
    prefix = Path(sys.prefix)
    directories = [prefix, prefix / "Library/bin", prefix / "Scripts"]
    env["PATH"] = os.pathsep.join(map(str, directories)) + os.pathsep + env.get("PATH", "")
    for key, relative in (("GDAL_DATA", "Library/share/gdal"), ("PROJ_DATA", "Library/share/proj")):
        data = prefix / relative
        if data.is_dir():
            env[key] = str(data)
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    env["CONDA_PREFIX"] = str(prefix)
    env["CONDA_DEFAULT_ENV"] = prefix.name
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CEP_PRODUCTION_DEADLINE_EPOCH"] = str(deadline.epoch)
    env.pop("CEP_LP_METHOD", None)
    return env


class Supervisor:
    """Execute sequential stages while persisting attempts and owning their jobs.

    Successful stages are idempotent on resume. Minimal runs append stage and
    attempt markers to one log; closing a job stops its descendants. The physical
    memory reserve is checked outside Gurobi so input loading and exports are
    covered as well as the LP itself.
    """
    def __init__(self, directory, deadline, reserve_bytes, state, *, job_factory=None, memory_reader=None):
        from planning.windows_job import ProcessJob, available_memory_bytes
        self.directory = Path(directory)
        self.deadline, self.reserve_bytes, self.state = deadline, reserve_bytes, state
        self.job_factory = ProcessJob if job_factory is None else job_factory
        self.memory_reader = available_memory_bytes if memory_reader is None else memory_reader
        self._status_write_failed_since = None
        self._next_heartbeat_write = 0.

    def save(self, *, heartbeat=False):
        """Persist state and clock evidence together for a conservative restart."""
        self.state["elapsed_s"] = self.deadline.elapsed()
        self.state["last_observed_epoch"] = max(float(self.state.get("last_observed_epoch", 0.)), time.time())
        current = time.monotonic()
        if heartbeat and current < self._next_heartbeat_write:
            return
        try:
            write_json(self.directory / "state.json", self.state)
        except OSError:
            # A polling heartbeat is not a new result or stage transition.
            # Its loss must not kill a healthy LP during a share outage. The
            # immutable deadline and RAM guard remain enforced by resources();
            # startup, completion and checkpoints still require durable writes.
            if not heartbeat:
                raise
            if self._status_write_failed_since is None:
                self._status_write_failed_since = current
                logging.getLogger(__name__).warning(
                    "Cannot persist heartbeat; continuing deadline and RAM supervision, retrying in 60s")
            self._next_heartbeat_write = time.monotonic() + 60.
        else:
            if self._status_write_failed_since is not None:
                logging.getLogger(__name__).info("Status writes recovered; current run state saved")
            self._status_write_failed_since = None
            # Poll child/resources every five seconds, but avoid replacing a
            # network status file at the same rate throughout a week-long run.
            self._next_heartbeat_write = time.monotonic() + 30.

    def resources(self):
        """Reject exhausted time or memory before starting or polling a child."""
        remaining = self.deadline.remaining()
        available = self.memory_reader()
        if available < self.reserve_bytes:
            raise RuntimeError(f"Physical RAM reserve breached: available={available}, reserve={self.reserve_bytes}")
        return remaining, available

    def stage(self, name, command, *, cwd=REPO):
        """Run one unchanged command, or skip its already completed attempt."""
        command = list(map(str, command))
        previous = self.state["stages"].get(name)
        if previous is not None and (previous.get("command") != command or previous.get("cwd") != str(cwd)):
            raise RuntimeError(f"Completed or resumed stage command changed: {name}")
        if previous is not None and previous.get("status") == "complete":
            return
        self.resources()  # No process may start after the shared deadline.
        attempt = int(previous.get("attempt", 1)) + 1 if previous else 1
        history = list(previous.get("attempt_history", [])) if previous else []
        if previous:
            history.append({key: value for key, value in previous.items() if key != "attempt_history"})
        minimal = self.state.get("artifact_layout") == "minimal"
        logfile = ("run.log" if minimal else
                   f"{name}.log" if attempt == 1 else f"{name}.attempt_{attempt:03d}.log")
        item = {"status": "starting", "started_utc": now(), "command": command,
                "cwd": str(cwd), "log": str(self.directory / logfile),
                "attempt": attempt, "attempt_history": history}
        self.state["stages"][name] = item
        self.state["current_stage"] = name
        self.save()
        process = None
        try:
            with Path(item["log"]).open("a" if minimal else "x", encoding="utf-8") as log:
                log.write(f"[{now()}] stage={name} attempt={attempt} {subprocess.list2cmdline(command)}\n")
                log.flush()
                with self.job_factory() as job:
                    try:
                        self.resources()
                        process = job.start(command, cwd=str(cwd), env=stage_environment(self.deadline),
                                            stdout=log, stderr=subprocess.STDOUT)
                        item.update(status="running", pid=process.pid)
                        self.save()
                        while True:
                            left, available = self.resources()
                            try:
                                code = process.wait(timeout=min(5., left))
                                break
                            except subprocess.TimeoutExpired:
                                item.update(available_physical_bytes=available, observed_utc=now())
                                self.save(heartbeat=True)
                        if code:
                            raise RuntimeError(f"Stage {name} failed with exit={code}; see {item['log']}")
                    finally:
                        # Closing the job kills any remaining owned descendants,
                        # even if the immediate child already exited.
                        job.close()
                        if process is not None:
                            process.wait(timeout=30)
            item.update(status="complete", exit_code=0, finished_utc=now())
            self.save()
        except BaseException as error:
            item.update(status="time_limit" if isinstance(error, ProductionTimeLimit) else "failed",
                        error=str(error), finished_utc=now())
            self.save()
            raise


def source_pins():
    """Record the flat planning package and its shared configuration loader.

    The same inventory is used on creation and explicit policy revision. Tests
    live under ``planning/tests`` and do not form part of the production code.
    Existing manifests retain their original individual file pins.
    """
    paths = sorted((REPO / "planning").glob("*.py"))
    paths += [REPO / "grid/pipeline_config.py"]
    return {str(path.relative_to(REPO)): digest(path) for path in paths}


def verify_manifest(manifest):
    """Reject configuration, interpreter, source or FCUC-reader drift."""
    review = manifest.get("site_policy_review")
    if review:
        if "payload" in review:
            # The review is part of this run's immutable manifest. Keep a
            # canonical checksum so accidental edits remain detectable without
            # creating another JSON file for each admitted exception.
            from planning.production_horizons import payload_digest
            if ("path" in review or not isinstance(review["payload"], dict)
                    or payload_digest(review["payload"]) != review.get("sha256")):
                raise RuntimeError("Production site-policy review changed")
        elif digest(review["path"]) != review["sha256"]:
            # Existing runs may still point to a separately pinned review.
            raise RuntimeError("Production site-policy review changed")
    if digest(manifest["config"]) != manifest["config_sha256"]:
        raise RuntimeError("Production configuration changed after preflight")
    if Path(sys.executable).resolve() != Path(manifest["python"]).resolve():
        raise RuntimeError("Production interpreter differs from the reviewed interpreter")
    for relative, expected in manifest["source_sha256"].items():
        if digest(REPO / relative) != expected:
            raise RuntimeError(f"Production source changed: {relative}")
    for path, expected in manifest.get("fcuc_config_sha256", {}).items():
        if digest(path) != expected:
            raise RuntimeError(f"Production FCUC configuration changed: {path}")
    predecessor = manifest.get("predecessor")
    if predecessor:
        for name in ("checkpoint", "config"):
            if digest(predecessor[name]) != predecessor[name + "_sha256"]:
                raise RuntimeError(f"Production predecessor {name} changed after preflight")


def fcuc_export_roots(settings, year):
    """Return FCUC reader paths for this run's generated CEP export domains.

    Scientific inputs remain those of the reader template. Export destinations
    are selected identically for a normal production launch and a new run seeded
    from archived checkpoints; setting output_root alone must not redirect input
    data or leave any CEP export domain pointing at the original network drive.
    """
    from planning.common import export_domain_root, variant_timeseries_root
    data = {"timeseries_root": str(variant_timeseries_root(settings, int(year))),
            "static_layout": "flat" if settings.get("model_layout") == "flat" else "standard"}
    for domain in ("powerplants", "grid", "bess", "electrolyser"):
        data[domain + "_root"] = str(export_domain_root(settings, domain))
    return data


def local_fcuc_configs(settings, configs, directory):
    """Prepare reader payloads without writing during read-only preflight."""
    payloads, paths = {}, {}
    for year, source in configs.items():
        data = json.loads(Path(source).read_text(encoding="utf-8-sig"))
        # The reader must validate the same exogenous inputs as the planner,
        # including paper hydro and its separate national metadata sources.
        from planning.common import year_path
        data["project_root"] = str(settings["project_root"])
        # The CEP export contains its own parameter table, including authorised
        # imputations. A template's normal-variant override must not bypass it.
        data.pop("thermal_parameters_path", None)
        for key in ("frequency_reserve_root", "inertia_factors_path", "country_reductions", "derived_data_root",
                    "hydro_equivalent_units_path"):
            if settings.get("normal", {}).get(key):
                data[key] = str(year_path(settings, "normal." + key, int(year)))
        data.update(target_year=int(year), network_case=settings["network_case"],
                    **fcuc_export_roots(settings, year))
        payloads[str(year)] = data
        paths[str(year)] = str(Path(directory) / f"fcuc_{year}.json")
    return payloads, paths


def fixed_horizon_deadline(path, year, global_end, remaining_horizons, reserve_s=3600.):
    """An impedance iteration or worker restart cannot renew its horizon share."""
    from planning.benders_budget import horizon_solve_deadline
    path = Path(path)
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("global_deadline_epoch") != global_end:
            raise RuntimeError("Horizon deadline belongs to another production run")
    else:
        record = {"global_deadline_epoch": global_end, "horizons": {}}
    key = str(year)
    if key not in record["horizons"]:
        record["horizons"][key] = horizon_solve_deadline(
            global_end, remaining_horizons, reserve_s=reserve_s)
        write_json(path, record)
    end = float(record["horizons"][key])
    if not math.isfinite(end) or end > global_end:
        raise RuntimeError("Invalid stored horizon deadline")
    return end


def worker(manifest_path):
    """Solve/export horizons inside the supervisor's already established budget.

    The wrapper fixes each horizon's deadline on first entry and checks source
    pins and its certificate before ``run_cep`` may export or carry capacity to
    the next horizon. It delegates all scientific calculations to that runner.
    """
    import gurobipy as gp
    from planning import run_cep
    from planning.common import load_settings
    from planning.production_checks import require_production_certificate

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    verify_manifest(manifest)
    if list(gp.gurobi.version()) != manifest["gurobi_version"]:
        raise RuntimeError("Gurobi version changed after preflight")
    settings = load_settings(manifest["config"])
    global_end = float(os.environ["CEP_PRODUCTION_DEADLINE_EPOCH"])
    if global_end != manifest["global_deadline_epoch"]:
        raise RuntimeError("Global deadline differs from supervisor manifest")
    horizons = list(map(int, settings["horizons"]))
    if settings.get("deterministic", {}).get("enabled", False):
        settings.setdefault("production", {})["horizon_checkpoint_dir"] = str(Path(manifest_path).parent / "completed_horizons")
        from planning.common import network_checkpoint_dir
        settings["network"]["impedance_iterations"]["checkpoint_dir"] = str(
            network_checkpoint_dir(settings, Path(manifest_path).parent, "{year}"))
    original = run_cep.solve_horizon

    def guarded(inputs, config, **kwargs):
        verify_manifest(manifest)
        remaining_horizons = len(horizons) - horizons.index(inputs.target_year)
        horizon_end = fixed_horizon_deadline(
            Path(manifest_path).parent / "horizon_deadlines.json", inputs.target_year,
            global_end, remaining_horizons,
            reserve_s=float(settings.get("production", {}).get("export_reserve_s", 3600.)))
        config = dict(config, benders=dict(config["benders"], deadline_epoch=horizon_end,
                                          _global_deadline_epoch=global_end),
                      production=dict(config.get("production", {}), deadline_epoch=horizon_end,
                                      _global_deadline_epoch=global_end))
        logging.info("Fixed horizon deadline: year=%s epoch=%s", inputs.target_year, horizon_end)
        result = original(inputs, config, **kwargs)
        verify_manifest(manifest)
        require_production_certificate(result.objective, config)
        if time.time() >= global_end:
            raise ProductionTimeLimit("Global deadline reached before export/carry-over")
        result.objective.update(production_wall_limit_s=manifest["wall_limit_s"],
                                production_deadline_epoch=global_end,
                                horizon_solve_deadline_epoch=horizon_end)
        return result

    args = argparse.Namespace(horizons=None, weather_years=None, prepare_only=False, export=True,
                              export_weather_years=manifest["export_weather_years"])
    run_cep.solve_horizon = guarded
    try:
        run_cep.run(settings, args)
    finally:
        run_cep.solve_horizon = original
    return 0


def resume_preflight(args):
    """Read and verify a restart plan without touching its persisted budget."""
    import gurobipy as gp
    from planning.common import load_settings
    directory = Path(args.resume_run).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    if Path(manifest["run_directory"]).resolve() != directory or Path(manifest["config"]).resolve().parent != directory:
        raise RuntimeError("Resume manifest does not belong to the selected run directory")
    verify_manifest(manifest)
    if list(gp.gurobi.version()) != manifest["gurobi_version"]:
        raise RuntimeError("Gurobi version changed since the original run")
    if state.get("global_deadline_epoch") != manifest["global_deadline_epoch"]:
        raise RuntimeError("Resume state and manifest deadlines differ")
    if state.get("wall_limit_s") != manifest["wall_limit_s"]:
        raise RuntimeError("Resume state and manifest wall limits differ")
    if getattr(args, "wall_limit_s", None) is not None and args.wall_limit_s != manifest["wall_limit_s"]:
        raise ValueError("A resumed production run cannot change its wall limit")
    if (getattr(args, "run_name", None) or getattr(args, "fcuc_repo", None)
            or getattr(args, "fcuc_config", [])):
        raise ValueError("Resume uses the original run name and FCUC configuration")
    if getattr(args, "memory_reserve_gib", None) is not None and args.memory_reserve_gib != manifest["memory_reserve_gib"]:
        raise ValueError("Resume cannot change the reviewed memory reserve")
    if list(getattr(args, "export_weather_years", manifest["export_weather_years"])) != manifest["export_weather_years"]:
        raise ValueError("Resume cannot change the reviewed export weather years")
    if "elapsed_s" not in state or "last_observed_epoch" not in state:
        raise RuntimeError("Run has no restart-safe elapsed-time record")
    deadline = Deadline.restore(manifest["global_deadline_epoch"], manifest["wall_limit_s"],
                                state["elapsed_s"], state["last_observed_epoch"])
    settings = load_settings(manifest["config"])
    if settings.get("weather_years", {}).get("method") == "otero22":
        from planning.weather_years import read_selection
        # Resume may skip all completed stages, including the export audit.
        # Their former success cannot override a later input invalidation.
        for year in settings["horizons"]:
            read_selection(settings, year)
    plan = {**manifest, "status": "resume_preflight_passed", "resume_run": str(directory),
            "resume": True, "remaining_s": deadline.remaining(),
            "completed_stages": [name for name, item in state["stages"].items()
                                 if item.get("status") == "complete"]}
    return settings, plan


def preflight(args):
    """Validate the complete production plan without creating run artifacts."""
    import gurobipy as gp
    from planning.common import load_settings, output_dir
    from planning.solve import require_solver_runtime

    if getattr(args, "resume_run", None):
        return resume_preflight(args)
    settings = load_settings(args.config)
    require_solver_runtime(settings["solver"])
    from planning.production_horizons import initial_carryover
    _, predecessor = initial_carryover(settings, settings["horizons"],
                                      getattr(args, "export_weather_years", list(range(1982, 2017))))
    deterministic = settings.get("deterministic", {}).get("enabled", False)
    if deterministic == bool(settings["benders"]["enabled"]):
        raise ValueError("Production requires either deterministic direct LP or weather Benders")
    if (int(settings["solver"]["Method"]) != 2
            or int(settings["solver"].get("Crossover", -1)) != 0
            or int(settings["solver"].get("LPWarmStart", 0)) != 0):
        raise ValueError("Production requires barrier, Crossover=0 and LPWarmStart=0")
    periods = {}
    if deterministic:
        from planning.direct_lp import policy
        from planning.weather_years import read_selection
        from planning.chronology import calendar, period_metadata
        certificate_policy = policy(settings)
        for year in settings["horizons"]:
            selection = read_selection(settings, year)
            if len(selection) != 1 or float(selection.weight.iloc[0]) != 1.:
                raise ValueError("Deterministic production requires one selected period with weight one")
            periods[str(year)] = period_metadata(int(selection.weather_year.iloc[0]), calendar(settings))
            if settings.get("thermal_outages", {}).get("enabled", False):
                from planning.thermal_availability import require_maintenance_ready
                require_maintenance_ready(settings, year)
    else:
        certificate_policy = settings["benders"]
    if (settings["time"]["block_hours"] not in ((3, 24) if deterministic else (3,))
            or settings["stability"]["enabled"]):
        raise ValueError("Production requires supported planning blocks (3h or deterministic 24h) and disabled stability")
    if list(args.export_weather_years) != list(range(1982, 2017)):
        raise ValueError("Production export audit requires weather years 1982 through 2016")
    memory_reserve = (args.memory_reserve_gib if args.memory_reserve_gib is not None
                      else settings.get("production", {}).get("memory_reserve_gib", 16.))
    if not math.isfinite(memory_reserve) or memory_reserve <= 0.:
        raise ValueError("Positive finite physical memory reserve required")
    wall_limit = (args.wall_limit_s if args.wall_limit_s is not None
                  else settings.get("production", {}).get("wall_limit_s", MAX_WALL_SECONDS))
    hard_epoch = settings.get("production", {}).get("hard_deadline_epoch")
    Deadline.after(wall_limit, hard_epoch=hard_epoch)
    root = output_dir(settings).resolve()
    run_name = (args.run_name or settings.get("production", {}).get("run_name")
                or datetime.now(timezone.utc).strftime("cep_%Y%m%dT%H%M%S_%fZ"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
        raise ValueError("Run name must be a single plain directory name")
    # A compact case/year has one protected run directory. Existing completed
    # runs still require explicit resume; a new run cannot silently overwrite it.
    run_directory = root / "run" if settings.get("storage_layout") == "compact" else root / "runs" / run_name
    fcuc = (args.fcuc_repo or Path(settings["fc_ruc_src"]).parent).resolve()
    validator = fcuc / "scripts/validate_fcuc_inputs.py"
    configs = {year: fcuc / f"examples/fcuc_data_{year}_cep_128k.json" for year in settings["horizons"]}
    for raw in args.fcuc_config:
        year, separator, path = raw.partition("=")
        if not separator or int(year) not in configs:
            raise ValueError("FCUC config overrides must be 2030=PATH or 2040=PATH")
        configs[int(year)] = Path(path).resolve()
    for path in [validator, *configs.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    fcuc_payloads = {}
    fcuc_paths = {str(year): str(path) for year, path in configs.items()}
    if deterministic:
        fcuc_payloads, fcuc_paths = local_fcuc_configs(settings, configs, run_directory)
    return settings, {"status": "preflight_passed", "python": sys.executable,
                      "gurobi_version": list(gp.gurobi.version()), "run_directory": str(run_directory),
                      "output_root": str(root), "fcuc_repo": str(fcuc), "fcuc_validator": str(validator),
                      "fcuc_configs": fcuc_paths, "fcuc_config_payloads": fcuc_payloads,
                      "wall_limit_s": wall_limit, "hard_deadline_epoch": hard_epoch,
                      "memory_reserve_gib": memory_reserve,
                      "run_mode": "myopic_production", "artifact_layout": "minimal",
                      "algorithm": "deterministic_lp" if deterministic else "weather_benders",
                      "planning_periods": periods,
                      "myopic_path": [int(settings.get("base_year", 2025)),
                                      *([2030] if predecessor else []), *settings["horizons"]],
                      "predecessor": predecessor,
                      "solver_threads": int(settings["solver"].get("Threads", 0)),
                      "crossover": int(settings["solver"].get("Crossover", -1)),
                      "annual_schedule": "sequential",
                      "pilot_before_production": False, "thread_comparison_before_production": False,
                      "export_weather_years": list(args.export_weather_years),
                      "relative_gap": certificate_policy["relative_gap"],
                      "absolute_gap_eur": certificate_policy["absolute_gap_eur"]}


def execute(settings, plan):
    """Own the output root, snapshot a new run or resume it, then run all stages."""
    import yaml
    from planning.common import output_dir
    from planning.windows_job import ExclusiveRun, output_root_mutex_name
    from planning.production_horizons import initial_carryover

    if not plan.get("resume_run"):
        _, predecessor = initial_carryover(settings, settings["horizons"], plan["export_weather_years"])
        if predecessor != plan.get("predecessor"):
            raise RuntimeError("Production predecessor changed after preflight")

    root = Path(plan["output_root"])
    with ExclusiveRun(output_root_mutex_name(root)):
        directory = Path(plan["run_directory"])
        resuming = bool(plan.get("resume_run"))
        if resuming:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            verify_manifest(manifest)
            state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
            if state.get("global_deadline_epoch") != manifest["global_deadline_epoch"]:
                raise RuntimeError("Resume state deadline changed after preflight")
            if state.get("wall_limit_s") != manifest["wall_limit_s"]:
                raise RuntimeError("Resume state wall limit changed after preflight")
            deadline = Deadline.restore(manifest["global_deadline_epoch"], manifest["wall_limit_s"],
                                        state["elapsed_s"], state["last_observed_epoch"])
            state.update(status="running", controller_pid=os.getpid(), resumed_utc=now(),
                         resume_count=int(state.get("resume_count", 0)) + 1)
        else:
            for year in settings["horizons"]:
                target = output_dir(settings, year)
                if any((target / name).exists() for name in ("manifest.json", "objective.json")):
                    raise RuntimeError(f"Existing CEP result must be archived before a new production run: {target}")
            directory.mkdir(parents=True, exist_ok=False)
            deadline = Deadline.after(plan["wall_limit_s"], hard_epoch=plan.get("hard_deadline_epoch"))
            state = {**plan, "status": "running", "started_utc": now(),
                     "started_epoch": time.time(), "global_deadline_epoch": deadline.epoch,
                     "controller_pid": os.getpid(), "stages": {}}
        supervisor = Supervisor(directory, deadline, int(plan["memory_reserve_gib"] * 1024 ** 3), state)
        supervisor.save()
        try:
            config = directory / "config.yaml"
            if not resuming:
                snapshot = deepcopy(settings)
                snapshot.pop("config_path", None)
                if snapshot["benders"]["enabled"]:
                    snapshot["benders"]["log_dir"] = str(directory / "solver_logs/target_year_{year}")
                    snapshot["benders"]["checkpoint"] = {
                        **snapshot["benders"].get("checkpoint", {}), "enabled": True, "resume": True,
                        "directory": str(directory / "checkpoints/target_year_{year}")}
                else:
                    snapshot.setdefault("direct_lp", {})["log_dir"] = str(
                        directory if snapshot.get("storage_layout") == "compact"
                        else directory / "solver_logs/target_year_{year}")
                config.write_text(yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True), encoding="utf-8")
                manifest = {**plan, "config": str(config), "config_sha256": digest(config),
                            "source_sha256": source_pins(), "global_deadline_epoch": deadline.epoch,
                            "started_epoch": state["started_epoch"]}
                for year, payload in plan.get("fcuc_config_payloads", {}).items():
                    write_json(plan["fcuc_configs"][year], payload)
                manifest["fcuc_config_sha256"] = {path: digest(path) for path in plan["fcuc_configs"].values()}
                write_json(directory / "manifest.json", manifest)
            supervisor.stage("solve_export", [sys.executable, "-B", "-m", "planning.production",
                                               "--worker", directory / "manifest.json"])
            supervisor.stage("export_audit", [sys.executable, "-B", "-m", "planning.production_checks",
                                               "--config", config, "--report", directory / "export_audit.json"])
            for year, fcuc_config in plan["fcuc_configs"].items():
                # Old stage commands are immutable on resume. New runs need
                # only the validator result/stdout, not four extra report files.
                report_args = ([] if plan.get("artifact_layout") == "minimal" else
                               ["--output-dir", directory / f"fcuc_{year}"])
                supervisor.stage(f"fcuc_read_{year}", [sys.executable, "-B", plan["fcuc_validator"],
                                                       "--config", fcuc_config, *report_args],
                                 cwd=Path(plan["fcuc_repo"]))
            supervisor.resources()
            state.update(status="complete", finished_utc=now())
            supervisor.save()
        except BaseException as error:
            state.update(status="time_limit" if isinstance(error, ProductionTimeLimit) else "failed",
                         error=str(error), finished_utc=now())
            supervisor.save()
            raise
        if settings.get("storage_layout") == "compact":
            # Certificates, stage results and restart data are already durable.
            # Keep troubleshooting logs while work is incomplete; after every
            # validation passed, these two direct log files add no run input.
            # Cleanup is best effort and must never invalidate a solved run.
            for name in ("run.log", "solver.log"):
                path = directory / name
                try:
                    if (path.is_file() and not path.is_symlink()
                            and path.resolve().parent == directory.resolve()):
                        path.unlink()
                except OSError as error:
                    logging.getLogger(__name__).warning("Completed-run log retained at %s: %s", path, error)
            from planning.benders_checkpoint import CheckpointError, prune_finalized_network, archive_finalized_network
            from planning.common import network_checkpoint_dir
            for year in settings.get("horizons", []):
                completed = directory / "completed_horizons" / f"target_year_{int(year)}.json"
                try:
                    if not completed.is_file():
                        continue
                    record = json.loads(completed.read_text(encoding="utf-8"))
                    # The worker created this certificate after its independent
                    # audit; the subsequent export/reader checks also passed.
                    # No backup is disposable without that completed horizon.
                    if (record.get("version") == 1 and record.get("target_year") == int(year)
                            and record.get("audit_status") == "passed"
                            and record.get("config_sha256") == digest(config)):
                        checkpoint = network_checkpoint_dir(settings, directory, int(year))
                        if settings.get("storage_layout") == "compact":
                            archive_finalized_network(checkpoint)
                        else:
                            prune_finalized_network(checkpoint)
                except (OSError, ValueError, KeyError, TypeError, CheckpointError) as error:
                    logging.getLogger(__name__).warning("Completed-run checkpoint backups retained: %s", error)
    return 0


def main(argv=None):
    """CLI: preflight by default; ``--execute`` is required to start children."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--resume-run", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--run-name")
    parser.add_argument("--wall-limit-s", type=float)
    parser.add_argument("--memory-reserve-gib", type=float)
    parser.add_argument("--fcuc-repo", type=Path)
    parser.add_argument("--fcuc-config", action="append", default=[])
    parser.add_argument("--export-weather-years", type=int, nargs="+", default=list(range(1982, 2017)))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.worker:
        if args.execute or args.config or args.resume_run:
            parser.error("Internal worker accepts only its supervisor manifest")
        return worker(args.worker)
    if args.config is None and args.resume_run is None:
        parser.error("--config or --resume-run is required")
    settings, plan = preflight(args)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(settings, plan)


if __name__ == "__main__":
    raise SystemExit(main())
