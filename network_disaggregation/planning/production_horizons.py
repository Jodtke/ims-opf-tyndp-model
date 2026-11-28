"""Audited horizon reuse and deterministic network-iteration restart state.

A horizon is reusable only after its certificate and exports passed their
independent checks. Its record binds the configuration, previous myopic state,
new carry-over and artifact bytes. This differs from an unfinished Benders
checkpoint: restoring a completed horizon skips input construction, optimization
and export together, without granting a new solver or production time budget.
Unfinished network checkpoints contain the next impedance guess, selected
AC/HVDC capacities and the iteration trace. A final_pending state resumes the
fixed-network LP; it does not certify a completed expansion horizon.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from planning.common import load_settings, output_dir, model_inputs_dir, year_path
from planning.inputs import Carryover
from planning.production import digest, now, write_json
from planning.production_checks import require_production_certificate


TABLE_FIELDS = ("res_cells", "gas_raw", "bess_raw", "line_raw")


def network_iteration_store(inputs, settings):
    """Reuse the atomic small-state store for deterministic network iterations.

    The fingerprint streams the original model inputs, including hourly-derived
    profiles and outage arrays. It excludes the iteration ceiling and runtime
    resources, so a reviewed continuation can add rounds without changing the
    mathematical problem. Solver accuracy and the physical model source remain
    bound. No native model or full operating vector is saved.
    """
    from planning.benders_checkpoint import CheckpointStore, _hash_value
    from planning.artifacts import relocated_cep_metadata
    from planning.common import format_path
    from planning.direct_lp import policy
    cfg = settings["network"]["impedance_iterations"]
    path = format_path(cfg.get("checkpoint_dir"), settings, year=inputs.target_year)
    if path is None:
        return None
    accuracy = {k: v for k, v in policy(settings).items() if k != "log_dir"}
    solver = {k: v for k, v in settings["solver"].items()
              if k not in {"Threads", "SoftMemLimit", "TimeLimit", "LogFile", "OutputFlag", "LogToConsole"}}
    package = Path(__file__).parent
    sources = {name: digest(package / name) for name in
               ("solve.py", "model.py", "horizon.py", "direct_lp.py", "primal_quality.py", "scaling.py")}
    # A verified folder move changes only provenance addresses. Hash those in
    # their original spelling so existing immutable generations remain usable.
    # Every numerical array/table, solver tolerance and physical source hash is
    # still included below; a changed model must not pass as a mere relocation.
    original = relocated_cep_metadata(
        {"config_path": settings.get("config_path"), "diagnostics": inputs.diagnostics,
         "checkpoint_sources": sources}, reverse=True)
    sources = original["checkpoint_sources"]
    fingerprint_inputs = replace(inputs, diagnostics=original["diagnostics"])
    fingerprint = hashlib.sha256()
    _hash_value(fingerprint, ("cep-network-iterations-v2", fingerprint_inputs,
                             settings.get("numerics", {}), settings.get("formulation", {}),
                             accuracy, solver, sources, cfg["min"], cfg["tolerance"],
                             cfg.get("metric", "max_relative_susceptance"),
                             cfg.get("final_fixed_network", False), cfg.get("require_convergence", False)))
    return CheckpointStore(path, fingerprint.hexdigest())


def import_network_iteration_seed(inputs, settings):
    """Admit a reviewed legacy expansion as the next network-parameter guess.

    Legacy runs saved the updated b/r values after each LP; their final tables
    therefore already contain the parameters for the next round. Rebuild the
    current model and solve it afresh: no legacy dispatch or optimality claim
    is reused. Exact file pins, weather/case and nominal line physics must agree.
    """
    import numpy as np
    from planning.common import read_table
    cfg = settings["network"]["impedance_iterations"]
    spec = cfg.get("resume_from")
    if not spec:
        return None
    path = Path(spec["path"])
    if digest(path) != spec["sha256"]:
        raise RuntimeError("Network iteration seed review changed")
    seed = json.loads(path.read_text(encoding="utf-8"))
    if seed.get("kind") != "legacy_network_iteration_seed" or seed.get("version") != 1:
        raise ValueError("Unsupported network iteration seed")
    for name, record in seed["files"].items():
        if digest(record["path"]) != record["sha256"]:
            raise RuntimeError(f"Network iteration seed artifact changed: {name}")
    original = load_settings(seed["files"]["config"]["path"])
    objective = json.loads(Path(seed["files"]["objective"]["path"]).read_text(encoding="utf-8"))
    require_production_certificate(objective, original)
    if (seed["target_year"] != inputs.target_year or original["network_case"] != settings["network_case"]
            or objective["weather_years"] != inputs.weather_years
            or original["time"] != settings["time"]):
        raise ValueError("Network seed case, chronology or resolution differs")
    lines = read_table(seed["files"]["lines"]["path"])
    lines["line_id"] = lines.line_id.astype(str)
    lines = lines.set_index("line_id")
    if set(lines.index.astype(str)) != set(inputs.lines.line_id.astype(str)) or not lines.index.is_unique:
        raise ValueError("Network seed line identities differ")
    lines = lines.loc[inputs.lines.line_id].reset_index()
    for col in ("bus0", "bus1"):
        if not np.array_equal(lines[col].astype(str), inputs.lines[col].astype(str)):
            raise ValueError("Network seed endpoints differ")
    for col in ("s_nom_mw", "s_nom_max_mw"):
        if not np.allclose(lines[col], inputs.lines[col], rtol=1e-9, atol=1e-6):
            raise ValueError("Network seed nominal capacity/bounds differ")
    if seed.get("parameters") != "updated_after_solve":
        raise ValueError("Legacy seed must declare post-solve parameter updates")
    ratio = np.maximum(lines.s_opt_mw, lines.s_nom_mw) / np.maximum(lines.s_nom_mw, 1e-6)
    for col, expected in (("b_mw_per_rad", inputs.lines.b_mw_per_rad * ratio),
                          ("r_ohm", inputs.lines.r_ohm / ratio)):
        if not np.allclose(lines[col], expected, rtol=1e-8, atol=1e-9):
            raise ValueError("Network seed impedance does not match the current baseline")
    history = read_table(seed["files"]["iterations"]["path"]).to_dict("records")
    if not history or [row["iteration"] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("Network seed has an incomplete iteration trace")
    return {"kind": "network_iterations", "history": history,
            "next_lines": lines[["line_id", "b_mw_per_rad", "r_ohm"]],
            "line_history": pd.DataFrame(), "result": None,
            "seed": {"path": str(path), "sha256": spec["sha256"]}}


def _carryover_from_payload(payload):
    return Carryover(**{name: pd.DataFrame(payload[name]["records"], columns=payload[name]["columns"])
                        for name in TABLE_FIELDS},
                     synthetic_inertia_mws=payload["synthetic_inertia_mws"],
                     gas_profile_sources=payload["gas_profile_sources"])


def _relocated_path(value, mappings):
    """Resolve only explicit root replacements; never guess moved artifacts."""
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"Predecessor artifact paths must be absolute: {path}")
    path = path.resolve()
    matches = []
    for item in mappings:
        source, destination = Path(item["source"]), Path(item["destination"])
        if not source.is_absolute() or not destination.is_absolute():
            raise ValueError("Predecessor path mappings must contain absolute roots")
        source, destination = source.resolve(), destination.resolve()
        if path == source or source in path.parents:
            matches.append((source, destination))
    if len(matches) > 1:
        raise ValueError(f"Ambiguous predecessor path mappings: {path}")
    if not matches:
        return path
    source, destination = matches[0]
    relocated = (destination / path.relative_to(source)).resolve()
    if relocated != destination and destination not in relocated.parents:
        raise ValueError(f"Predecessor relocation escapes its destination: {path}")
    return relocated


def import_predecessor(settings, first_year, export_years=None):
    """Import certified 2030 capacity into a fresh 2040 maintenance branch.

    The predecessor keeps its original configuration and certificate. Explicit
    relocations change only where bytes are read, never their required hashes.
    This is deliberately separate from resuming an unchanged production run.
    """
    spec = settings.get("production", {}).get("predecessor")
    if not spec:
        raise ValueError("A 2040-only run requires production.predecessor for the certified 2030 carry-over")
    if first_year != 2040 or spec.get("year") != 2030:
        raise ValueError("The immediate predecessor of a 2040-only run must be 2030")
    checkpoint, config = Path(spec["checkpoint"]).resolve(), Path(spec["config"]).resolve()
    checkpoint_hash, config_hash = digest(checkpoint), digest(config)
    if spec.get("checkpoint_sha256") and spec["checkpoint_sha256"] != checkpoint_hash:
        raise RuntimeError("Predecessor checkpoint checksum changed")
    record = json.loads(checkpoint.read_text(encoding="utf-8"))
    if (record.get("version") != 1 or record.get("target_year") != 2030
            or record.get("network_case") != settings["network_case"]
            or record.get("config_sha256") != config_hash or record.get("audit_status") != "passed"):
        raise RuntimeError("Predecessor configuration, case or certificate mismatch")
    previous_hash = payload_digest(carryover_payload(Carryover()))
    if record.get("previous_carryover_sha256") != previous_hash:
        raise RuntimeError("Predecessor belongs to a different myopic path")
    if export_years is not None and record.get("export_weather_years") != list(export_years):
        raise RuntimeError("Predecessor export weather years differ from the new branch")
    if not record.get("export_weather_years") or not record.get("checked_files"):
        raise RuntimeError("Predecessor has no audited exports")
    payload = record["carryover"]
    if record.get("carryover_sha256") != payload_digest(payload):
        raise RuntimeError("Predecessor carry-over checksum changed")
    mappings = spec.get("path_mappings", [])
    verified = {}
    for original, expected in record["checked_files"].items():
        path = _relocated_path(original, mappings)
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"Predecessor artifact changed or missing: {path}")
        verified[str(path)] = expected
    original_settings = load_settings(config)
    if (original_settings["network_case"] != settings["network_case"]
            or 2030 not in original_settings["horizons"]
            or int(original_settings.get("base_year", 2025)) != 2025):
        raise RuntimeError("Predecessor configuration is not the 2025-to-2030 source")
    if original_settings.get("weather_years", {}).get("method") == "otero22":
        from planning.weather_years import read_selection
        # Old completion records may pin only the CSV. Always admit its live
        # provenance too, using the same explicit artifact relocation.
        selection_settings = {**original_settings, "weather_years": {
            **original_settings["weather_years"],
            "selection_csv": str(_relocated_path(year_path(original_settings, "weather_years.selection_csv", 2030), mappings)),
        }}
        read_selection(selection_settings, 2030)
    objective_path = _relocated_path(output_dir(original_settings, 2030) / "objective.json", mappings)
    if str(objective_path) not in verified:
        raise RuntimeError("Predecessor objective is not covered by the audited checksums")
    objective = json.loads(objective_path.read_text(encoding="utf-8"))
    require_production_certificate(objective, original_settings)
    from planning.audit_cep_export import require_ac_capacity_siting
    require_ac_capacity_siting(original_settings, 2030,
                               relocate=lambda path: _relocated_path(path, mappings),
                               verified_paths=verified)
    report = {"year": 2030, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
              "config": str(config), "config_sha256": config_hash,
              "carryover_sha256": record["carryover_sha256"],
              "verified_artifact_count": len(verified), "path_mappings": mappings,
              "export_weather_years": record["export_weather_years"], "status": "verified"}
    return _carryover_from_payload(payload), report


def initial_carryover(settings, horizons, export_years=None):
    """Admit the full path or one explicit stage, without losing built assets."""
    years = list(horizons)
    if years not in ([2030], [2040], [2030, 2040]):
        raise ValueError("Select ordered CEP horizons [2030], [2040] or [2030, 2040]")
    if years == [2040]:
        return import_predecessor(settings, 2040, export_years)
    if settings.get("production", {}).get("predecessor"):
        raise ValueError("production.predecessor is only valid for a 2040-only run")
    return Carryover(), None


def carryover_payload(carryover):
    """Serialize tables with explicit columns, including empty retained fleets.

    Gas profile origins are part of the scientific state: newly built gas can
    require the earlier horizon's admitted maintenance/forced-outage pool.
    """
    payload = {name: {"columns": list(getattr(carryover, name).columns),
                      "records": getattr(carryover, name).to_dict(orient="records")}
               for name in TABLE_FIELDS}
    payload.update(synthetic_inertia_mws=carryover.synthetic_inertia_mws,
                   gas_profile_sources=carryover.gas_profile_sources)
    return payload


def payload_digest(payload):
    """Hash deterministic JSON and reject nonfinite carry-over values."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checkpoint_path(settings, year):
    """Return a run-local record path, or disable this feature outside production."""
    directory = settings.get("production", {}).get("horizon_checkpoint_dir")
    return None if not directory else Path(directory) / f"target_year_{year}.json"


def save_completed_horizon(settings, year, previous, carryover, export_years):
    """Publish a completion record only after certificate and export audits pass."""
    path = checkpoint_path(settings, year)
    if path is None:
        return
    from planning.audit_cep_export import audit

    target = output_dir(settings, year)
    objective = json.loads((target / "objective.json").read_text(encoding="utf-8"))
    require_production_certificate(objective, settings)
    report = audit(settings["config_path"], horizons=[year])
    checked = {item["path"]: item["sha256"] for item in report["checked_files"]}
    # The dispatch exports alone do not identify the inputs used for siting.
    # Pin bus allocation and preparation diagnostics before publishing carry-over.
    for file in [year_path(settings, "grid_dir", year) / "bus_map.csv", *model_inputs_dir(settings, year).glob("*")]:
        if file.is_file():
            checked[str(file.resolve())] = digest(file)
    payload = carryover_payload(carryover)
    record = {"version": 1, "target_year": int(year), "network_case": settings["network_case"],
              "config_sha256": digest(settings["config_path"]), "created_utc": now(),
              "export_weather_years": list(export_years), "audit_status": report["status"],
              "checked_files": checked, "previous_carryover_sha256": payload_digest(carryover_payload(previous)),
              "carryover": payload, "carryover_sha256": payload_digest(payload)}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)


def restore_completed_horizon(settings, year, previous, export_years, *, export):
    """Rebuild carry-over from verified evidence, failing closed on any mismatch.

    Absence means normal calculation should proceed. A present but inconsistent
    record raises instead: silently recomputing could overwrite the evidence or
    mix an old horizon into a different 2025 -> 2030 -> 2040 expansion path.
    """
    path = checkpoint_path(settings, year)
    if path is None or not path.exists():
        return None
    if settings.get("weather_years", {}).get("method") == "otero22":
        from planning.weather_years import read_selection
        # A completed solve must not bypass a later scientific invalidation.
        read_selection(settings, year)
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("version") != 1 or record.get("target_year") != year
            or record.get("network_case") != settings["network_case"]
            or record.get("config_sha256") != digest(settings["config_path"])
            or not export or record.get("export_weather_years") != list(export_years or [])
            or record.get("audit_status") != "passed"):
        raise RuntimeError(f"Completed horizon configuration/export mismatch: {year}")
    if record.get("previous_carryover_sha256") != payload_digest(carryover_payload(previous)):
        raise RuntimeError(f"Completed horizon belongs to another myopic path: {year}")
    if not record.get("checked_files"):
        raise RuntimeError("Completed horizon has no verified artifacts")
    for name, expected in record["checked_files"].items():
        if not Path(name).is_file() or digest(name) != expected:
            raise RuntimeError(f"Completed horizon artifact changed: {name}")
    payload = record["carryover"]
    if record.get("carryover_sha256") != payload_digest(payload):
        raise RuntimeError("Completed horizon carry-over changed")
    objective = json.loads((output_dir(settings, year) / "objective.json").read_text(encoding="utf-8"))
    require_production_certificate(objective, settings)
    from planning.audit_cep_export import require_ac_capacity_siting
    require_ac_capacity_siting(settings, year, verified_paths=record["checked_files"])
    return _carryover_from_payload(payload)


def complete_export_after_site_review(directory, exceptions, revision_dir, *, reviewed_source_files):
    """Admit an already solved, fully exported first horizon after explicit review.

    Only newly authorised *absent* RES candidates are eligible. Partial site
    changes require a fresh optimization. The pre-edit archive must contain
    the verified original manifest/configuration/source and solution hashes.
    Preserve that evidence, record the policy change, re-audit every export,
    and create the normal reusable horizon checkpoint without a solver call.
    The original deadline remains binding; normal production resume performs
    its remaining checks afterwards.
    """
    from copy import deepcopy
    from types import SimpleNamespace

    import numpy as np
    import yaml

    from planning.audit_cep_export import exported_capacity_totals, reviewed_capacity_targets
    from planning.common import read_table
    from planning.production import source_pins
    from planning.run_cep import next_carryover

    directory, revision_dir = Path(directory), Path(revision_dir)
    original = json.loads((revision_dir / "manifest.json").read_text(encoding="utf-8"))
    proof = json.loads((revision_dir / "review.json").read_text(encoding="utf-8"))
    state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    if state["status"] != "failed" or state["stages"].get("solve_export", {}).get("status") != "failed":
        raise ValueError("Site review requires a failed post-solve/export run")
    if proof["original_manifest_sha256"] != digest(revision_dir / "manifest.json"):
        raise ValueError("Original production manifest changed")
    if digest(directory / "manifest.json") != proof["original_manifest_sha256"] or digest(directory / "config.yaml") != original["config_sha256"]:
        raise ValueError("Live run changed since its pre-review archive")
    if proof["original_config_sha256"] != original["config_sha256"] or digest(revision_dir / "config.yaml") != original["config_sha256"]:
        raise ValueError("Original production configuration changed")
    for relative, expected in original["source_sha256"].items():
        if digest(revision_dir / "source_before" / relative) != expected:
            raise ValueError(f"Original production source archive changed: {relative}")
    for path, expected in {**proof["result_sha256"], **original.get("fcuc_config_sha256", {})}.items():
        if digest(path) != expected:
            raise ValueError(f"Reviewed solution/export configuration changed: {path}")
    current_pins = source_pins()
    changed = {name for name in set(current_pins) | set(original["source_sha256"])
               if current_pins.get(name) != original["source_sha256"].get(name)}
    reviewed_paths = {Path(name).as_posix() for name in reviewed_source_files}
    unreviewed = {name for name in changed if Path(name).as_posix() not in reviewed_paths}
    if unreviewed:
        raise ValueError(f"Unreviewed production source changes: {sorted(unreviewed)}")
    settings = yaml.safe_load((revision_dir / "config.yaml").read_text(encoding="utf-8"))
    if settings["horizons"] != [2030] or settings.get("production", {}).get("predecessor"):
        raise ValueError("This recovery is restricted to the first completed 2030 horizon")
    old_rules = {tuple(sorted(rule.items())) for rule in settings["targets"]["site_limited_lower_bounds"]}
    new_rules = {tuple(sorted(rule.items())) for rule in exceptions}
    if not old_rules < new_rules:
        raise ValueError("Review must add explicit site exceptions without removing existing ones")
    settings["targets"]["site_limited_lower_bounds"] = deepcopy(exceptions)
    settings["config_path"] = str(directory / "config.yaml")
    target = output_dir(settings, 2030)
    res, gas, bess, bands = [read_table(target / f"{name}.csv") for name in ("res_classes", "gas", "bess", "bands")]
    for rule_tuple in new_rules - old_rules:
        rule = dict(rule_tuple)
        if rule["target_year"] != 2030:
            raise ValueError("Review may only change the solved year")
        rows = bands.loc[bands.model_country.eq(rule["model_country"]) & bands.carrier.eq(rule["carrier"])]
        present = res.model_country.eq(rule["model_country"]) & res.technology.eq(rule["carrier"])
        if len(rows) != 1 or present.any() or float(rows.iloc[0].nt_mw) <= 0:
            raise ValueError("Existing results may only admit positive NT targets with no resource candidate")
    reviewed, effective = reviewed_capacity_targets(
        settings, 2030, bands, res, gas, bess, read_table(model_inputs_dir(settings, 2030) / "eu_totals.csv"))
    objective = json.loads((target / "objective.json").read_text(encoding="utf-8"))
    require_production_certificate(objective, settings)
    tolerance = objective["direct_lp"]["physical_primal_tolerance"]["power_mw"]
    actual = exported_capacity_totals(res, gas, bess, reviewed)
    for row in effective.dropna(subset=["eu_total_mw"]).itertuples():
        if not np.isclose(float(actual.get(row.carrier, 0.)), row.eu_total_mw, rtol=1e-6, atol=tolerance):
            raise ValueError(f"Existing solution does not meet the reviewed {row.carrier} total")
    # No solved table is changed. The recorded review connects the as-solved
    # configuration to the admitted policy and to the rechecked result bytes.
    config = deepcopy(settings)
    config.pop("config_path", None)
    payload = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    review = {"status": "policy_admitted_pending_export_audit", "created_utc": now(),
              "original_manifest_sha256": proof["original_manifest_sha256"],
              "original_config_sha256": original["config_sha256"],
              "configuration_change": {"site_limited_lower_bounds": exceptions},
              "changed_source_files": sorted(changed), "source_sha256": current_pins,
              "effective_european_totals": effective.to_dict(orient="records"),
              "result_sha256": proof["result_sha256"], "optimization_repeated": False}
    (directory / "config.yaml").write_text(payload, encoding="utf-8")
    manifest = {**original, "config_sha256": digest(directory / "config.yaml"), "source_sha256": current_pins,
                "site_policy_review": {"payload": review, "sha256": payload_digest(review)}}
    write_json(directory / "manifest.json", manifest)
    summary = json.loads((model_inputs_dir(settings, 2030) / "inputs_summary.json").read_text(encoding="utf-8"))
    context = SimpleNamespace(year=2030, bus_map=read_table(year_path(settings, "grid_dir", 2030) / "bus_map.csv"),
                              diagnostics=summary.get("diagnostics", {}))
    result = SimpleNamespace(gas=gas, bess=bess, lines=read_table(target / "lines.csv"),
                             synthetic_inertia=read_table(target / "synthetic_inertia.csv"))
    previous = Carryover()
    carryover = next_carryover(previous, context, result, read_table(target / "res_cells.csv"))
    settings.setdefault("production", {})["horizon_checkpoint_dir"] = str(directory / "completed_horizons")
    save_completed_horizon(settings, 2030, previous, carryover, list(range(1982, 2017)))
    # Completion belongs to the same review. A failed audit leaves the pending
    # status intact; it must never publish a successful completion record.
    review["status"] = "export_audit_passed"
    review["completion"] = {"status": "export_audit_passed", "created_utc": now(),
                            "checkpoint": str(checkpoint_path(settings, 2030)), "optimization_repeated": False}
    manifest["site_policy_review"]["sha256"] = payload_digest(review)
    write_json(directory / "manifest.json", manifest)
    return checkpoint_path(settings, 2030)
