"""Read-only quality audit for an isolated FCUC or maintenance-paper grid family.

Contracts inspected: run_maintenance_pipeline, run_tyndp2024_matrix,
matrix_common, solve_tyndp_opf, solve_tyndp_opf_heuristic, sequential_tms_gms.
No model imports, optimization/job launches, or source-input writes occur.
A time-limited finite incumbent is usable; an unmet 0.005 gap is a warning.
"""

from __future__ import annotations
import argparse, ast, csv, json, math, re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
import os
import tempfile
import sys

# Support both the module CLI and the original direct script invocation while
# keeping this audit independent of NumPy, pandas and the optimisation model.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planning.artifacts import file_sha256 as digest
from planning.maintenance_handoff import SEMANTICS
from planning.run_cep_maintenance import CASE_FAMILIES, maintenance_model_alias

MAINT_REPO = Path(__file__).resolve().parents[2] / "maintenance_model"


def now():
    """Timestamp audit evidence in UTC, independent of local daylight-saving time."""
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    """Publish a complete report by replacing a unique temporary sibling file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(value, handle, indent=2, default=str)
        handle.write("\n")
        temporary = Path(handle.name)
    try:
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


PROFILES = ("jan_dec", "w17_w16")
YEARS = (2030, 2040)
MODES = ("opf", "ed_national")
PHASES = ("tyndp_opf", "tyndp_ed_national")
GUARDS = ("export_guard", "no_export_guard")
SEQUENTIAL_ORDERS = ("gms_tms", "tms_gms")
DEFAULT_SEQUENTIAL_ORDER = "gms_tms"
STEPS = (
    "pure_heuristics",
    "evaluate_export_guard",
    "prepare_export_guard",
    "optimize_export_guard",
    "evaluate_no_export_guard",
    "prepare_no_export_guard",
    "optimize_no_export_guard",
)
THERMAL = "maint_groups_heuristic.csv"
LINES = ("maint_ac_corridors_heuristic.csv", "maint_dc_links_heuristic.csv")
SOLUTION_OUTPUTS = (
    "run_metrics",
    "year_metrics",
    "maint_groups",
    "maint_units",
    "system_optimal",
    "resource_adequacy",
    "sync_area_inertia",
    "bus_inertia_density",
    "sync_dispatch",
    "thermal_dispatch_groups",
    "node_flows",
    "interzonal_flows",
    "interzonal_import_export",
    "country_pair_flows",
    "country_import_export",
    "line_capacity_margin",
)
FEASIBLE_STATUS = {
    "OPTIMAL": 2,
    "ITERATION_LIMIT": 7,
    "NODE_LIMIT": 8,
    "TIME_LIMIT": 9,
    "SOLUTION_LIMIT": 10,
    "INTERRUPTED": 11,
    "SUBOPTIMAL": 13,
    "USER_OBJ_LIMIT": 15,
    "WORK_LIMIT": 16,
    "MEM_LIMIT": 17,
}
FAIL_LOG = re.compile(r"Traceback \(most recent call last\)|\[matrix\] ERROR|pipeline failed:")


def same_path(left, right):
    """Compare resolved paths using Windows-insensitive separators and case."""
    return (
        str(Path(left).resolve()).replace("\\", "/").casefold()
        == str(Path(right).resolve()).replace("\\", "/").casefold()
    )


def finite(value):
    """Parse a finite metric or return None so missing/invalid values fail checks."""
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


@dataclass(frozen=True)
class Spec:
    """Identity of one expected matrix result and its native batch naming rule."""
    mode: str
    profile: str
    year: int
    kind: str
    guard: str = ""

    def batch(self, tag):
        prefix = f"{tag}_tyndp_{'opf' if self.mode == 'opf' else 'nat'}_{'jd' if self.profile == 'jan_dec' else 'w17'}"
        return prefix + (
            "_heur"
            if self.kind == "heuristic_pure"
            else "_eg"
            if self.guard == "export_guard"
            else "_ng"
        )

    @property
    def key(self):
        return f"{self.mode}/{self.profile}/{self.year}/{self.kind}/{self.guard}"


def expected_specs(*, years=YEARS, profiles=PROFILES, guards=GUARDS, phases=PHASES,
                   sequential_order=DEFAULT_SEQUENTIAL_ORDER):
    """Enumerate the selected matrix, including heuristic and warm-start stages."""
    if sequential_order not in SEQUENTIAL_ORDERS:
        raise ValueError(f"Invalid sequential order: {sequential_order!r}")
    opf_kinds = (("opt_gms_warm", "opt_tms_warm") if sequential_order == "gms_tms"
                 else ("opt_tms_warm", "opt_gms_warm"))
    for phase in phases:
        mode = phase.removeprefix("tyndp_")
        for profile in profiles:
            for year in years:
                yield Spec(mode, profile, year, "heuristic_pure")
                for guard in guards:
                    for kind in (
                        opf_kinds if mode == "opf" else ("opt_warm",)
                    ):
                        yield Spec(mode, profile, year, kind, guard)


class Audit:
    """Collect all contract failures before deciding downstream readiness.

    Completed execution, feasible incumbents, matching source semantics and
    complete schedules are separate requirements. A time limit alone is not a
    failure when a valid incumbent exists; the requested MIP gap is reported
    independently. Native source files are parsed, never imported or executed.
    """

    def __init__(
        self,
        status_path,
        input_root,
        output_root,
        tag,
        case,
        repo=MAINT_REPO,
        evaluation_workers=24,
        *,
        years=YEARS,
        profiles=PROFILES,
        guards=GUARDS,
        phases=PHASES,
        sequential_order=DEFAULT_SEQUENTIAL_ORDER,
    ):
        self.status_path, self.input, self.output = map(
            Path, (status_path, input_root, output_root)
        )
        self.tag, self.case, self.repo = tag, case, Path(repo)
        self.model = maintenance_model_alias(case)
        self.evaluation_workers = int(evaluation_workers)
        if self.evaluation_workers < 1:
            raise ValueError("evaluation_workers must be positive")
        for label, selected, allowed in (
            ("years", years, YEARS),
            ("profiles", profiles, PROFILES),
            ("guards", guards, GUARDS),
            ("phases", phases, PHASES),
        ):
            if not selected or len(set(selected)) != len(selected) or set(selected) - set(allowed):
                raise ValueError(f"Invalid audit {label}: {selected}")
            setattr(self, label, tuple(selected))
        self.specs = tuple(expected_specs(
            years=self.years, profiles=self.profiles, guards=self.guards, phases=self.phases,
            sequential_order=sequential_order,
        ))
        self.sequential_order = sequential_order
        self.final_opf_kind = "opt_tms_warm" if sequential_order == "gms_tms" else "opt_gms_warm"
        self.errors, self.warnings, self.records, self.handoff = [], [], [], []
        self.runs = {}
        self.warm_checked = set()

    def check(self, condition, message):
        if not condition:
            self.errors.append(message)
        return bool(condition)

    def json(self, path):
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            if not isinstance(value, dict):
                raise ValueError("JSON object required")
            self.failure_values(value, str(path))
            return value
        except (OSError, ValueError) as exc:
            self.errors.append(f"Unreadable JSON {path}: {exc}")
            return {}

    def exists(self, path):
        path = Path(path)
        return self.check(
            path.is_file() and path.stat().st_size > 0, f"Missing/empty native output: {path}"
        )

    def csv(self, path, required=(), nonempty=False):
        if not self.exists(path):
            return []
        try:
            with Path(path).open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=";")
                fields = set(reader.fieldnames or [])
                self.check(
                    set(required).issubset(fields),
                    f"Missing CSV columns {set(required) - fields}: {path}",
                )
                rows = list(reader)
            self.check(not nonempty or bool(rows), f"No CSV result rows: {path}")
            return rows
        except (OSError, csv.Error) as exc:
            self.errors.append(f"Unreadable CSV {path}: {exc}")
            return []

    def semantics(self, document, path):
        self.check(
            document.get("model_semantics", {}).get("ac_network_parameterization") == SEMANTICS,
            f"Missing/incompatible AC semantics: {path}",
        )

    def failure_values(self, value, label):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"error", "errors", "error_message"} and item:
                    self.errors.append(f"Failure marker {label}.{key}: {item}")
                if key == "state" and str(item).lower() in {"failed", "error", "cancelled"}:
                    self.errors.append(f"Failure state {label}: {item}")
                if isinstance(item, (dict, list)):
                    self.failure_values(item, f"{label}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                self.failure_values(item, f"{label}[{index}]")

    def source_contract(self):
        """Check the native AC parameterisation marker without importing its model."""
        path = self.repo / "model/network_build.py"
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            marker = next(
                ast.literal_eval(node.value)
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "AC_NETWORK_PARAMETERIZATION_ID"
                    for t in node.targets
                )
            )
            self.check(
                marker == SEMANTICS, f"Native AC model changed; review audit contract: {marker}"
            )
        except (OSError, ValueError, StopIteration, SyntaxError) as exc:
            self.errors.append(f"Cannot verify native AC contract {path}: {exc}")

    def supervisor(self):
        """Bind the completed supervisor record to the expected paths and matrix."""
        value = self.json(self.status_path)
        self.check(value.get("state") == "completed", "Supervisor did not complete")
        self.check(
            value.get("dry_run") is False,
            "Dry-run supervisor is not an executed maintenance result",
        )
        self.check(value.get("run_tag") == self.tag, "Supervisor run tag mismatch")
        for key, expected in (("input_root", self.input), ("output_root", self.output)):
            self.check(
                bool(value.get(key)) and same_path(value[key], expected),
                f"Supervisor {key} mismatch",
            )
        cfg = value.get("configuration", {})
        required = {
            "profiles": list(self.profiles),
            "phases": list(self.phases),
            "models": [self.model],
            "tyndp_years": list(self.years),
            f"model_name_{self.model}": self.case,
            "national_resource_model": self.model,
            "guards": list(self.guards),
            "objective": "ens",
            "benders": False,
            "n1_evaluation": False,
            "network_reduction_variant": "res_ward",
            "line_max_loading_factor": 0.7,
            "threads_per_solve": 12,
            "time_limit_s_per_solve": 14400,
            "exact_evaluation_workers_per_profile": self.evaluation_workers,
        }
        for key, expected in required.items():
            actual = cfg.get(key)
            match = (
                isinstance(actual, list) and sorted(actual) == sorted(expected)
                if isinstance(expected, list)
                else actual == expected
            )
            self.check(
                match, f"Supervisor scientific scope {key}: {actual!r}, expected {expected!r}"
            )
        order = cfg.get("opf_sequential_order")
        if order is None and cfg.get("opf_sequential_tms_gms") is True:
            order = "tms_gms"
        self.check(order == self.sequential_order,
                   f"Supervisor sequential order {order!r}, expected {self.sequential_order!r}")
        if self.sequential_order == "gms_tms":
            self.check(cfg.get("opf_sequential_tms_gms") is not True,
                       "Supervisor has contradictory sequential orders")
            for key, expected in {"MIP_FOCUS": 3, "HEURISTICS": 0.01}.items():
                self.check(cfg.get("opf_tms_gurobi_overrides", {}).get(key) == expected,
                           f"Supervisor TMS solver parameter {key} changed")
            overrides = cfg.get("tms_strengthening_overrides")
            self.check(overrides == {},
                       f"Supervisor TMS strengthening overrides {overrides!r}, expected native defaults")
        for key in ("opf_gurobi", "national_gurobi"):
            self.check(
                cfg.get(key, {}).get("MIP_GAP") == 0.005, f"Supervisor {key} MIP_GAP changed"
            )
        selected = set(self.phases)
        for phase_key, phase in value.get("phases", {}).items():
            active = phase_key in selected
            self.check(
                phase.get("state") == ("completed" if active else "skipped"),
                f"Unexpected phase state: {phase_key}={phase.get('state')}",
            )
            if not active:
                for profile in phase.get("profiles", {}).values():
                    self.check(
                        profile.get("state") == "skipped",
                        f"Unselected profile executed: {phase_key}",
                    )
                    for step in profile.get("steps", []):
                        self.check(
                            step.get("state") == "skipped",
                            f"Unselected phase step executed: {phase_key}/{step.get('key')}",
                        )
                continue
            self.check(
                set(phase.get("profiles", {})) == set(self.profiles),
                f"Profile matrix mismatch: {phase_key}",
            )
            for profile_key, profile in phase.get("profiles", {}).items():
                self.check(
                    profile.get("state") == "completed",
                    f"Profile incomplete: {phase_key}/{profile_key}",
                )
                steps = profile.get("steps", [])
                expected_steps = [
                    "pure_heuristics",
                    *[f"{stage}_{guard}" for guard in self.guards
                      for stage in ("evaluate", "prepare", "optimize")],
                ]
                self.check(
                    [step.get("key") for step in steps] == expected_steps,
                    f"Selected step chain differs: {phase_key}/{profile_key}",
                )
                for step in steps:
                    label = f"{phase_key}/{profile_key}/{step.get('key')}"
                    self.check(
                        step.get("state") == "completed" and step.get("returncode") == 0,
                        f"Unsuccessful supervisor step: {label}",
                    )
                    command = step.get("command", [])

                    def option(name):
                        try:
                            return command[command.index(name) + 1]
                        except (ValueError, IndexError):
                            return None

                    self.check("--dry-run" not in command, f"Dry-run step: {label}")
                    if phase_key == "tyndp_opf" and str(step.get("key", "")).startswith("optimize_"):
                        sequence_flag = "--sequential-" + self.sequential_order.replace("_", "-")
                        other_flag = "--sequential-" + (
                            "tms-gms" if self.sequential_order == "gms_tms" else "gms-tms")
                        self.check(sequence_flag in command and other_flag not in command,
                                   f"Step sequential order differs: {label}")
                    for name, expected in (
                        ("--gurobi-threads", "12"),
                        ("--gurobi-time-limit-s", "14400"),
                        ("--line-max-loading-factor", "0.7"),
                        ("--exact-evaluation-workers", str(self.evaluation_workers)),
                        (f"--model-name-{self.model}", self.case),
                        ("--national-resource-model", self.model),
                    ):
                        self.check(option(name) == expected, f"Step {name} differs: {label}")
                    self.check("MIP_GAP=0.005" in command, f"Step MIP gap differs: {label}")
                    log = Path(step.get("log_file", ""))
                    if self.exists(log):
                        try:
                            with log.open(encoding="utf-8-sig", errors="replace") as handle:
                                for line in handle:
                                    if FAIL_LOG.search(line):
                                        self.errors.append(
                                            f"Failure marker in {log}: {line.strip()[:300]}"
                                        )
                        except OSError as exc:
                            self.errors.append(f"Cannot read step log {log}: {exc}")
        self.check(
            selected.issubset(value.get("phases", {})),
            "Selected TYNDP phases missing from supervisor",
        )

    def discover(self):
        by_batch = defaultdict(list)
        for profile in self.profiles:
            for year in self.years:
                roots = (self.output / profile / str(year),
                         self.output / CASE_FAMILIES[self.case] / str(year) / profile)
                for path in (path for root in roots for path in root.glob("*/run_config.json")):
                    if self.tag.casefold() not in path.parent.name.casefold():
                        continue
                    cfg = self.json(path)
                    p = cfg.get("params", {})
                    batch = str(p.get("MATRIX_BATCH_ID", ""))
                    if not batch.startswith(self.tag + "_"):
                        self.check(False, f"Tag-matching directory has wrong batch: {path}")
                        continue
                    by_batch[
                        (p.get("NETWORK_MODE"), profile, year, p.get("RUN_KIND"), batch)
                    ].append((path.parent, cfg))
        for spec in self.specs:
            matches = by_batch.pop(
                (spec.mode, spec.profile, spec.year, spec.kind, spec.batch(self.tag)), []
            )
            if self.check(
                len(matches) == 1, f"Expected exactly one {spec.key}; found {len(matches)}"
            ):
                self.runs[spec] = matches[0]
        for key, matches in by_batch.items():
            self.check(
                False, f"Unexpected run in this tag: {key}, paths={[str(v[0]) for v in matches]}"
            )

    def params(self, spec, path, cfg):
        self.semantics(cfg, path / "run_config.json")
        p = cfg.get("params", {})
        checks = {
            "INPUT_MODEL_NAME": self.case,
            "YEAR": spec.year,
            "NUM_WEEKS": 52,
            "MAINTENANCE_YEAR_PROFILE": spec.profile,
            "MAINTENANCE_YEAR_START_WEEK": 1 if spec.profile == "jan_dec" else 17,
            "MATRIX_MODEL_ALIAS": self.model if spec.mode == "opf" else "national",
            "MATRIX_NETWORK_MODE": spec.mode,
            "MATRIX_WEATHER_ALIAS": "k07",
            "NETWORK_REDUCTION_VARIANT": "res_ward",
            "BENDERS": False,
            "N1_EVALUATION": False,
            "LINE_MAINT": spec.mode == "opf",
            "LONG_REVISION_ENABLED": False,
            "REVISION_DURATION_SOURCE": "tyndp2024",
            "LINE_MAX_LOADING_FACTOR": 0.7,
            "EXACT_EVALUATION_N_WORKERS": self.evaluation_workers,
            "PRIMARY_OBJECTIVE": "ens",
            "WARM_START_HEURISTIC": spec.kind != "heuristic_pure",
            "FIX_THERMAL_MAINTENANCE_FROM_HEURISTIC": spec.kind == "opt_tms_warm",
            "FIX_LINE_MAINTENANCE_FROM_HEURISTIC": spec.kind == "opt_gms_warm",
        }
        if spec.guard:
            checks["COUNTRY_EXPORT_SHORTAGE_GUARD"] = spec.guard == "export_guard"
        for key, expected in checks.items():
            self.check(
                p.get(key) == expected,
                f"Run parameter {key}={p.get(key)!r}, expected {expected!r}: {path}",
            )
        for key, expected in {"THREADS": 12, "TIME_LIMIT_S": 14400, "MIP_GAP": 0.005}.items():
            self.check(
                p.get("GUROBI_PARAMETERS", {}).get(key) == expected,
                f"Run solver parameter {key} changed: {path}",
            )
        if self.sequential_order == "gms_tms" and spec.mode == "opf" and spec.kind != "heuristic_pure":
            expected_solver = ({"MIP_FOCUS": 3, "HEURISTICS": 0.01} if spec.kind == "opt_tms_warm"
                               else {"MIP_FOCUS": 1, "HEURISTICS": 0.1})
            for key, expected in expected_solver.items():
                self.check(p.get("GUROBI_PARAMETERS", {}).get(key) == expected,
                           f"Run solver parameter {key} changed for {spec.kind}: {path}")
            order = p.get("SEQUENTIAL_ORDER")
            self.check(order == self.sequential_order,
                       f"Run parameter SEQUENTIAL_ORDER={order!r}, expected {self.sequential_order!r}: {path}")
            # Native enables symmetry breaking and Kocuk cycle cuts only in the
            # TMS stage; the GMS stage keeps the heuristic line schedule fixed.
            options = p.get("TMS_STRENGTHENING")
            options = options if isinstance(options, dict) else {}
            enabled = spec.kind == "opt_tms_warm"
            for key in ("symmetry_breaking", "cycle_cuts"):
                self.check(options.get(key) is enabled,
                           f"Run TMS strengthening {key}={options.get(key)!r}, expected {enabled!r}: {path}")
        self.check(
            same_path(cfg.get("dirs", {}).get("DIR_BASE", "."), self.input),
            f"Run input root differs: {path}",
        )
        self.check(
            same_path(cfg.get("dirs", {}).get("RUN_DIR", "."), path),
            f"Run config output path differs: {path}",
        )
        return p

    def complete(self, path):
        rows = self.csv(path / "phase_times.csv", ("phase",))
        self.check(
            any(row.get("phase") == "optimization_total" for row in rows),
            f"Native completion marker absent: {path}",
        )
        for marker in path.glob("*"):
            name = marker.name.lower()
            if marker.is_file() and (
                name.startswith("iis")
                or "infeasible" in name
                or re.search(r"(^|_)(failed|failure|error)(_|\.)", name)
            ):
                self.errors.append(f"Native failure artifact: {marker}")

    def schedule(self, path, line=False):
        required = (
            ("week_start", "starts_n", "event_dur_weeks", "active_n")
            if line
            else (
                "group_id",
                "week_start",
                "revision_type",
                "revision_dur",
                "starts_n",
                "n_units_total",
            )
        )
        rows = self.csv(path, required)
        groups = defaultdict(list)
        for row in rows:
            week, starts = finite(row.get("week_start")), finite(row.get("starts_n"))
            duration = finite(row.get("event_dur_weeks" if line else "revision_dur"))
            self.check(
                week is not None and week.is_integer() and 1 <= week <= 52,
                f"Invalid schedule week: {path}: {row}",
            )
            self.check(
                starts is not None and starts.is_integer() and starts >= 0,
                f"Invalid schedule starts: {path}: {row}",
            )
            self.check(
                duration is not None and duration.is_integer() and 1 <= duration <= 52,
                f"Invalid schedule duration: {path}: {row}",
            )
            if line:
                self.check(
                    duration == 1, f"Native one-week line maintenance duration changed: {path}"
                )
                active = finite(row.get("active_n"))
                self.check(
                    active is not None and active.is_integer() and active >= 0,
                    f"Invalid active line units: {path}",
                )
            else:
                self.check(
                    row.get("revision_type") == "standard",
                    f"Long/unknown revision despite no-long-revisions: {path}",
                )
                groups[row.get("group_id")].append(row)
        for group, items in groups.items():
            totals = {finite(row.get("n_units_total")) for row in items}
            starts = [finite(row.get("starts_n")) for row in items]
            if all(value is not None for value in starts):
                self.check(
                    len(totals) == 1 and None not in totals and sum(starts) == next(iter(totals)),
                    f"Annual thermal schedule count mismatch: group={group}, {path}",
                )
        return len(rows)

    def metrics(self, path, spec, category, suffix):
        rows = self.csv(
            path / f"run_metrics{suffix}.csv",
            ("ref_year", "status", "status_name", "sol_count", "obj_val", "mip_gap"),
            True,
        )
        self.check(len(rows) == 1, f"Expected one target-year metrics row: {path}, suffix={suffix}")
        for row in rows:
            status = str(row.get("status_name", "")).upper()
            sol_count, objective, gap = (
                finite(row.get("sol_count")),
                finite(row.get("obj_val")),
                finite(row.get("mip_gap")),
            )
            self.check(
                finite(row.get("ref_year")) == spec.year, f"Metrics year mismatch: {path}, {suffix}"
            )
            self.check(
                status in FEASIBLE_STATUS
                and finite(row.get("status")) == FEASIBLE_STATUS.get(status),
                f"Unusable solver status {status}: {path}, {suffix}",
            )
            self.check(
                sol_count is not None and sol_count >= 1 and objective is not None,
                f"No finite feasible incumbent: {path}, {suffix}",
            )
            if gap is None:
                self.warnings.append(
                    f"Gurobi MIP gap unavailable in native metrics: {path}, {suffix}"
                )
            elif gap > 0.005 + 1e-10:
                self.warnings.append(
                    f"MIP gap {gap:.8g} exceeds 0.005; feasible incumbent retained: {path}, {suffix}"
                )
            if status != "OPTIMAL":
                self.warnings.append(
                    f"Solver ended {status} with sol_count={sol_count}: {path}, {suffix}"
                )
            self.records.append(
                {
                    "category": category,
                    "mode": spec.mode,
                    "profile": spec.profile,
                    "year": spec.year,
                    "run_kind": spec.kind,
                    "guard": spec.guard or suffix.removeprefix("_heuristic_eval_"),
                    "run_dir": str(path),
                    "metrics": str(path / f"run_metrics{suffix}.csv"),
                    "status": row.get("status"),
                    "status_name": status,
                    "sol_count": sol_count,
                    "obj_val": objective,
                    "best_bound": finite(row.get("best_bound")),
                    "mip_gap": gap,
                    "gap_target_met": gap is not None and gap <= 0.005 + 1e-10,
                    "feasible_incumbent": sol_count is not None
                    and sol_count >= 1
                    and objective is not None,
                    "runtime_s": finite(row.get("runtime_s")),
                }
            )
        for name in SOLUTION_OUTPUTS:
            self.exists(path / f"{name}{suffix}.csv")
        self.schedule(path / f"maint_groups{suffix}.csv")
        if spec.mode == "opf":
            for name in ("maint_ac_corridors", "maint_dc_links"):
                self.schedule(path / f"{name}{suffix}.csv", True)

    def evaluations(self, spec, path):
        # Native diagnostics exist even when the baseline has no incumbent.
        # Solution CSVs and exact OPF evaluation are conditional on sol_count>0.
        for guard in self.guards:
            suffix = f"_heuristic_eval_{guard}"
            diagnostic_path = path / f"heuristic_fixed_schedule_evaluation_stats{suffix}.json"
            stats = self.json(diagnostic_path)
            self.check(
                stats.get("method") == "existing_heuristic_schedule_evaluation",
                f"Wrong heuristic evaluation diagnostics method: {path}, {guard}",
            )
            self.check(
                finite(stats.get("ref_year")) == spec.year,
                f"Heuristic diagnostics year mismatch: {path}, {guard}",
            )
            self.check(
                stats.get("evaluation_output_suffix") == suffix,
                f"Heuristic diagnostics suffix mismatch: {path}, {guard}",
            )
            self.check(
                same_path(stats.get("schedule_source_dir", "."), path),
                f"Heuristic evaluation source mismatch: {path}, {guard}",
            )
            sol_count = finite(stats.get("sol_count"))
            status = str(stats.get("status_name", "")).upper()
            self.check(
                sol_count is not None and sol_count.is_integer() and sol_count >= 0,
                f"Invalid heuristic diagnostics solution count: {path}, {guard}",
            )
            if sol_count is None:
                continue
            if sol_count <= 0:
                allowed = {
                    "INFEASIBLE",
                    "INF_OR_UNBD",
                    "ITERATION_LIMIT",
                    "NODE_LIMIT",
                    "TIME_LIMIT",
                    "SOLUTION_LIMIT",
                    "INTERRUPTED",
                    "WORK_LIMIT",
                    "MEM_LIMIT",
                }
                self.check(
                    status in allowed,
                    f"Failed/unknown baseline evaluation status {status}: {path}, {guard}",
                )
                self.check(
                    stats.get("exact_fixed_schedule_evaluation") is False,
                    f"Inconsistent exact evaluation despite no baseline incumbent: {path}, {guard}",
                )
                self.warnings.append(
                    f"Heuristic baseline {status}, sol_count=0; no feasible baseline outputs; "
                    f"exact topology evaluation skipped by native condition: {path}, {guard}"
                )
                self.records.append(
                    {
                        "category": "heuristic_evaluation",
                        "mode": spec.mode,
                        "profile": spec.profile,
                        "year": spec.year,
                        "run_kind": spec.kind,
                        "guard": guard,
                        "run_dir": str(path),
                        "diagnostics": str(diagnostic_path),
                        "status_name": status,
                        "sol_count": sol_count,
                        "feasible_incumbent": False,
                        "exact_evaluation": "skipped_no_incumbent"
                        if spec.mode == "opf"
                        else "not_applicable_national",
                        "runtime_s": finite(stats.get("runtime_s")),
                    }
                )
                # Stale metrics must not conceal this native no-incumbent outcome.
                self.check(
                    not (path / f"run_metrics{suffix}.csv").exists(),
                    f"Stale solution metrics contradict no-incumbent diagnostics: {path}, {guard}",
                )
                continue
            self.metrics(path, spec, "heuristic_evaluation", suffix)
            rows = self.csv(path / f"run_metrics{suffix}.csv")
            if rows:
                self.check(
                    str(rows[0].get("status_name", "")).upper() == status,
                    f"Evaluation diagnostics/metrics status mismatch: {path}, {guard}",
                )
                self.check(
                    finite(rows[0].get("sol_count")) == sol_count,
                    f"Evaluation diagnostics/metrics solution count mismatch: {path}, {guard}",
                )
                self.check(
                    finite(rows[0].get("country_export_shortage_guard"))
                    == int(guard == "export_guard"),
                    f"Evaluation guard mismatch: {path}, {guard}",
                )
            if self.records and self.records[-1].get("category") == "heuristic_evaluation":
                self.records[-1].update(
                    diagnostics=str(diagnostic_path),
                    feasible_incumbent=True,
                    exact_evaluation="required_opf"
                    if spec.mode == "opf"
                    else "not_applicable_national",
                )
            if spec.mode == "opf":
                summary = self.csv(
                    path / f"exact_fixed_schedule_summary{suffix}.csv",
                    ("status", "subproblems", "subproblems_nonoptimal", "max_feasibility_slack"),
                    True,
                )
                weekly = self.csv(
                    path / f"exact_fixed_schedule_weekly{suffix}.csv",
                    ("status_phase_i", "status_ens"),
                    True,
                )
                self.check(len(summary) == 1, f"Expected one exact summary row: {path}, {guard}")
                for row in summary:
                    exact_status = str(row.get("status", ""))
                    self.check(
                        exact_status in {"OK", "EMERGENCY_SLACK_USED"},
                        f"Exact topology evaluation failed {exact_status}: {path}, {guard}",
                    )
                    self.check(
                        finite(row.get("subproblems")) == len(weekly),
                        f"Incomplete exact topology subproblems: {path}, {guard}",
                    )
                    if (
                        exact_status == "EMERGENCY_SLACK_USED"
                        or finite(row.get("subproblems_nonoptimal")) != 0
                    ):
                        self.warnings.append(
                            f"Exact topology heuristic evaluation has emergency slack or nonoptimal subproblems: {path}, {guard}"
                        )
                for row in weekly:
                    self.check(
                        not row.get("error_message")
                        and str(row.get("status_phase_i")) != "ERROR"
                        and str(row.get("status_ens")) != "ERROR",
                        f"Exact evaluation failure row: {path}, {guard}: {row}",
                    )
                self.check(
                    stats.get("exact_fixed_schedule_evaluation") is True,
                    f"OPF exact evaluation was skipped despite incumbent: {path}, {guard}",
                )

    def gms_tms_handoff(self, spec, path, warm, pure):
        """Bind final TMS to optimized GMS and the original heuristic line seed."""
        gms_pair = self.runs.get(Spec(spec.mode, spec.profile, spec.year, "opt_gms_warm", spec.guard))
        if not gms_pair:
            return
        gms, gms_config = gms_pair
        manifest = self.json(warm / "sequential_warm_start_source.json")
        self.semantics(manifest, warm)
        for label, actual, expected in (
            ("TMS warm input", warm, gms / "tms_warm_start"),
            ("GMS provenance", manifest.get("gms_run_dir", "."), gms),
            ("destination", manifest.get("destination", "."), warm),
        ):
            self.check(same_path(actual, expected), f"Sequential {label} mismatch: {path}")
        initial_warm = Path(gms_config.get("params", {}).get("WARM_START_HEURISTIC_DIR", "."))
        if not initial_warm.is_absolute():
            initial_warm = self.input / initial_warm
        self.check(same_path(manifest.get("heuristic_warm_start_dir", "."), initial_warm),
                   f"Sequential heuristic TMS provenance mismatch: {warm}")
        self.check(manifest.get("batch_id") == spec.batch(self.tag),
                   f"Sequential handoff batch mismatch: {warm}")
        self.check(manifest.get("pipeline") == "heuristic_tms__optimized_gms__tms_optimization",
                   f"Sequential handoff pipeline mismatch: {warm}")
        transfers = {
            THERMAL: (gms / "maint_groups_linemaint.csv", "optimized_gms"),
            **{name: (initial_warm / name, "heuristic_tms") for name in LINES},
        }
        copied = manifest.get("copied_files", [])
        for name, (source, role) in transfers.items():
            target = warm / name
            if self.exists(target) and self.exists(source):
                self.check(digest(target) == digest(source), f"Sequential copied schedule differs: {target}")
            matches = [item for item in copied if same_path(item.get("target", "."), target)]
            self.check(len(matches) == 1 and matches[0].get("role") == role
                       and same_path(matches[0].get("source", "."), source),
                       f"Sequential copied-file provenance mismatch: {target}")
            if name in LINES and self.exists(source) and self.exists(pure / name):
                self.check(digest(source) == digest(pure / name),
                           f"Sequential TMS seed differs from heuristic: {source}")
        # Fixed GMS must also survive the final solve. Compare decisions, not
        # serialization order, extra output columns or floating-point formatting.
        def starts(schedule):
            decisions = defaultdict(float)
            for row in self.csv(schedule, ("group_id", "week_start", "revision_type", "starts_n")):
                week, count = finite(row["week_start"]), finite(row["starts_n"])
                if week is None or count is None:
                    self.check(False, f"Invalid fixed GMS decision: {schedule}")
                    continue
                if count:
                    decisions[(row["group_id"], row["revision_type"], week)] += count
            return dict(decisions)
        self.check(starts(path / "maint_groups_linemaint.csv") == starts(gms / "maint_groups_linemaint.csv"),
                   f"Final TMS changed the fixed optimized GMS: {path}")

    def warm_start(self, spec, path, p):
        pure_spec = Spec(spec.mode, spec.profile, spec.year, "heuristic_pure")
        pure_pair = self.runs.get(pure_spec)
        if not pure_pair:
            return
        pure = pure_pair[0]
        raw = p.get("WARM_START_HEURISTIC_DIR")
        if not self.check(bool(raw), f"Warm input path missing: {path}"):
            return
        warm = Path(raw)
        if not warm.is_absolute():
            warm = self.input / warm
        required = (THERMAL,) + (LINES if spec.mode == "opf" else ())
        if self.sequential_order == "gms_tms" and spec.kind == "opt_tms_warm":
            self.gms_tms_handoff(spec, path, warm, pure)
        elif self.sequential_order == "tms_gms" and spec.kind == "opt_gms_warm":
            tms_pair = self.runs.get(
                Spec(spec.mode, spec.profile, spec.year, "opt_tms_warm", spec.guard)
            )
            if not tms_pair:
                return
            tms = tms_pair[0]
            self.check(
                same_path(warm, tms / "gms_warm_start"),
                f"GMS warm input is not corresponding TMS handoff: {path}",
            )
            manifest = self.json(warm / "sequential_warm_start_source.json")
            self.semantics(manifest, warm)
            self.check(
                manifest.get("batch_id") == spec.batch(self.tag),
                f"Sequential handoff batch mismatch: {warm}",
            )
            self.check(
                manifest.get("pipeline") == "heuristic_gms__optimized_tms__gms_optimization",
                f"Sequential handoff pipeline mismatch: {warm}",
            )
            self.check(
                same_path(manifest.get("tms_run_dir", "."), tms),
                f"Sequential TMS provenance mismatch: {warm}",
            )
            self.check(
                same_path(manifest.get("destination", "."), warm),
                f"Sequential destination mismatch: {warm}",
            )
            for name in required:
                self.exists(warm / name)
            for name, source in (
                (THERMAL, pure / THERMAL),
                (LINES[1], tms / "maint_dc_links_linemaint.csv"),
            ):
                if (warm / name).is_file() and source.is_file():
                    self.check(
                        digest(warm / name) == digest(source),
                        f"Sequential copied schedule differs: {warm / name}",
                    )
            self.exists(tms / "opf_ac_maintenance_requirements.csv")
            self.schedule(warm / LINES[0], True)
            copied = manifest.get("copied_files", [])
            for item in copied:
                self.exists(Path(item.get("source", "")))
                self.exists(Path(item.get("target", "")))
            self.check(len(copied) >= 3, f"Sequential copied-files manifest incomplete: {warm}")
        elif str(warm).casefold() not in self.warm_checked:
            self.warm_checked.add(str(warm).casefold())
            manifest = self.json(warm / "warm_start_source.json")
            self.semantics(manifest, warm)
            self.check(
                manifest.get("batch_id") == pure_spec.batch(self.tag),
                f"Heuristic warm provenance batch mismatch: {warm}",
            )
            self.check(
                same_path(manifest.get("source_run_dir", "."), pure),
                f"Heuristic warm provenance source mismatch: {warm}",
            )
            self.check(
                same_path(manifest.get("destination", "."), warm),
                f"Heuristic warm provenance destination mismatch: {warm}",
            )
            for name in required:
                if self.exists(warm / name) and (pure / name).is_file():
                    self.check(
                        name in manifest.get("copied_files", []),
                        f"Required warm file absent from provenance: {warm / name}",
                    )
                    self.check(
                        digest(warm / name) == digest(pure / name),
                        f"Copied warm schedule differs from pure source: {warm / name}",
                    )

    def run(self):
        """Audit every required result and expose seasonal handoff candidates."""
        self.source_contract()
        self.supervisor()
        self.discover()
        for spec, (path, cfg) in self.runs.items():
            p = self.params(spec, path, cfg)
            self.complete(path)
            if spec.kind == "heuristic_pure":
                self.schedule(path / THERMAL)
                if spec.mode == "opf":
                    for name in LINES:
                        self.schedule(path / name, True)
                stats = self.json(path / "heuristic_stats_heuristic.json")
                self.check(
                    stats.get("schedule_only") == 1
                    and stats.get("method") == "node_residual_schedule_only",
                    f"Pure heuristic contract mismatch: {path}",
                )
                self.records.append(
                    {
                        "category": "pure_heuristic",
                        "mode": spec.mode,
                        "profile": spec.profile,
                        "year": spec.year,
                        "run_kind": spec.kind,
                        "guard": "",
                        "run_dir": str(path),
                        "status_name": "SCHEDULE_ONLY",
                    }
                )
                self.evaluations(spec, path)
            else:
                suffix = "_linemaint" if spec.mode == "opf" else ""
                self.metrics(path, spec, "mip", suffix)
                self.warm_start(spec, path, p)
                if spec.profile == "w17_w16" and spec.kind in {self.final_opf_kind, "opt_warm"}:
                    self.handoff.append(
                        {
                            "year": spec.year,
                            "guard": spec.guard,
                            "network_mode": spec.mode,
                            "run_kind": spec.kind,
                            "sequential_order": self.sequential_order if spec.mode == "opf" else None,
                            "run_dir": str(path),
                            "run_config": str(path / "run_config.json"),
                            "metrics": str(path / f"run_metrics{suffix}.csv"),
                            "thermal_schedule": str(path / f"maint_groups{suffix}.csv"),
                            "unit_schedule": str(path / f"maint_units{suffix}.csv"),
                            "ac_schedule": str(path / f"maint_ac_corridors{suffix}.csv")
                            if spec.mode == "opf"
                            else None,
                            "dc_schedule": str(path / f"maint_dc_links{suffix}.csv")
                            if spec.mode == "opf"
                            else None,
                        }
                    )
        counts = {
            kind: sum(row.get("category") == kind for row in self.records)
            for kind in ("mip", "heuristic_evaluation", "pure_heuristic")
        }
        pure = sum(spec.kind == "heuristic_pure" for spec in self.specs)
        expected_counts = {
            "mip": len(self.specs) - pure,
            "heuristic_evaluation": pure * len(self.guards),
            "pure_heuristic": pure,
        }
        self.check(counts == expected_counts, f"Result counts differ: {counts}; expected {expected_counts}")
        expected_handoff = sum(
            spec.profile == "w17_w16" and spec.kind in {self.final_opf_kind, "opt_warm"}
            for spec in self.specs
        )
        self.check(
            len(self.handoff) == expected_handoff,
            f"FRS w17 handoff needs {expected_handoff} final run paths, found {len(self.handoff)}",
        )
        return {
            "audited_utc": now(),
            "status": "passed" if not self.errors else "failed",
            "passed": not self.errors,
            "ready_for_downstream": not self.errors,
            "run_tag": self.tag,
            "case": self.case,
            "supervisor_status": str(self.status_path),
            "years": list(self.years),
            "profiles": list(self.profiles),
            "guards": list(self.guards),
            "phases": list(self.phases),
            "sequential_order": self.sequential_order,
            "counts": counts,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": self.errors,
            "warnings": self.warnings,
            "results": self.records,
            "frs_w17_w16_candidates": self.handoff,
            "policy": "A finite feasible incumbent is accepted at time limit; missing/failed required outputs block downstream use; infeasible heuristic baselines warn and skip exact evaluation as native; every selected MIP must have an incumbent; unmet 0.005 gap warns. FRS configuration files are not edited.",
        }


def save_reports(report, directory):
    """Write audit evidence and publish handoff candidates only for a passed audit."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "maintenance_audit.json", report)
    write_json(
        directory / "maintenance_frs_handoff.json",
        {
            "audited_utc": report["audited_utc"],
            "run_tag": report["run_tag"],
            "maintenance_audit_passed": report["passed"],
            "source_variant": report.get("source_variant"),
            "sequential_order": report.get("sequential_order"),
            "handoff_type": "manual_configuration_overrides",
            "configurations_modified": False,
            "candidates": report["frs_w17_w16_candidates"] if report["passed"] else [],
        },
    )
    fields = (
        "category",
        "mode",
        "profile",
        "year",
        "run_kind",
        "guard",
        "status",
        "status_name",
        "sol_count",
        "obj_val",
        "best_bound",
        "mip_gap",
        "gap_target_met",
        "runtime_s",
        "run_dir",
        "metrics",
        "diagnostics",
        "feasible_incumbent",
        "exact_evaluation",
    )
    with (directory / "maintenance_audit_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["results"])


def audit_maintenance(
    *,
    input_root,
    output_root,
    log_root,
    run_tag,
    case_name,
    maintenance_repo=MAINT_REPO,
    report_dir=None,
    years=YEARS,
    profiles=PROFILES,
    guards=GUARDS,
    phases=PHASES,
    evaluation_workers=24,
    sequential_order=DEFAULT_SEQUENTIAL_ORDER,
):
    """Audit the selected complete maintenance chain; never launches jobs."""
    audit = Audit(
        Path(log_root) / "status.json",
        input_root,
        output_root,
        run_tag,
        case_name,
        maintenance_repo,
        evaluation_workers,
        years=years,
        profiles=profiles,
        guards=guards,
        phases=phases,
        sequential_order=sequential_order,
    )
    try:
        report = audit.run()
    except Exception as exc:
        audit.errors.append(f"Audit exception {type(exc).__name__}: {exc}")
        report = {
            "audited_utc": now(),
            "status": "failed",
            "passed": False,
            "ready_for_downstream": False,
            "run_tag": run_tag,
            "case": case_name,
            "counts": {},
            "errors": audit.errors,
            "warnings": audit.warnings,
            "error_count": len(audit.errors),
            "warning_count": len(audit.warnings),
            "results": audit.records,
            "frs_w17_w16_candidates": audit.handoff,
        }
    report["source_variant"] = "cep"
    if report["passed"]:
        # Defer the CEP identity validation until all native results have passed.
        from planning.maintenance_handoff import validate_cep_handoff

        handoff = validate_cep_handoff(report, input_root, case_name)
        report["errors"].extend(handoff["errors"])
        report["warnings"].extend(handoff["warnings"])
        report["error_count"] = len(report["errors"])
        report["warning_count"] = len(report["warnings"])
        report["passed"] = not report["errors"]
        report["status"] = "passed" if report["passed"] else "failed"
        report["ready_for_downstream"] = report["passed"]
        report["input_manifest"] = handoff["input_manifest"]
        report["frs_w17_w16_candidates"] = handoff["candidates"] if report["passed"] else []
    if report_dir is not None:
        save_reports(report, report_dir)
    return report


def main(argv=None):
    """Audit a completed maintenance family and return nonzero if admission fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--case-name", required=True)
    parser.add_argument("--maintenance-repo", type=Path, default=MAINT_REPO)
    parser.add_argument("--years", nargs="+", type=int, default=list(YEARS))
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--guards", nargs="+", choices=GUARDS, default=list(GUARDS))
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    parser.add_argument("--evaluation-workers", type=int, default=24)
    parser.add_argument("--sequential-order", choices=SEQUENTIAL_ORDERS, default=DEFAULT_SEQUENTIAL_ORDER)
    args = parser.parse_args(argv)
    try:
        report = audit_maintenance(
            input_root=args.input_root,
            output_root=args.output_root,
            log_root=args.log_root,
            run_tag=args.run_tag,
            case_name=args.case_name,
            maintenance_repo=args.maintenance_repo,
            report_dir=args.report_dir,
            years=args.years,
            profiles=args.profiles,
            guards=args.guards,
            phases=args.phases,
            evaluation_workers=args.evaluation_workers,
            sequential_order=args.sequential_order,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {key: report[key] for key in ("status", "counts", "error_count", "warning_count")}
        )
    )
    for error in report["errors"][:20]:
        print("ERROR:", error)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
