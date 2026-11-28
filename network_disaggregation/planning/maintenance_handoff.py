"""Bind maintenance unit schedules to native CEP generator IDs without changing consumers.

The result contains manual FRS ED configuration overrides and the unit/group
crosswalk for FCUC consumers. It never edits or launches FRS/FCUC configurations.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from planning.artifacts import file_sha256 as _digest, relocated_cep_metadata

SEMANTICS = "ac_snom_total_series_beta_vsq_over_xeq_parallel_share_v1"


def _rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        handle.seek(0)
        return list(
            csv.DictReader(handle, delimiter=";" if header.count(";") >= header.count(",") else ",")
        )


def _require_columns(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        handle.seek(0)
        fields = set(
            csv.DictReader(
                handle, delimiter=";" if header.count(";") >= header.count(",") else ","
            ).fieldnames
            or []
        )
    if not set(columns).issubset(fields):
        raise ValueError(f"Missing FRS columns {set(columns) - fields}: {path}")


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes staged CEP input: " + str(relative))
    return path


def validate_cep_handoff(report, input_root, case_name):
    """Verify identity across CEP exports, staged units and maintenance schedules.

    Hashes bind the whole chain to one audited CEP result. Unit-to-group counts
    and capacities are checked before preparing manual FRS overrides; matching
    file names alone is insufficient. The returned overrides are not complete
    FRS configurations, and this function never writes files or launches FRS.
    """
    root = Path(input_root).resolve()
    errors = []
    warnings = []
    candidates = []
    manifest_path = root / "cep_maintenance_manifest.json"
    try:
        manifest = relocated_cep_metadata(json.loads(manifest_path.read_text(encoding="utf-8-sig")))
        if (
            manifest.get("source_variant") != "cep"
            or manifest.get("status") != "prepared"
            or manifest.get("ready") is not True
        ):
            raise ValueError("Staged input is not a verified prepared CEP family")
        if manifest.get("case_name") != case_name:
            raise ValueError("CEP staging case differs from maintenance case")
        project = Path(manifest["source_project_root"])
        exported = Path(manifest.get("source_export_root", project))
        years = tuple(manifest.get("years", (2030, 2040)))
        selected = tuple(report.get("years", years))
        if not selected or set(selected) - set(years):
            raise ValueError("Maintenance years differ from staged CEP horizons")
        for key, hash_key in [
            ("config_path", "config_sha256"),
            ("cep_audit_path", "cep_audit_sha256"),
        ]:
            if _digest(manifest[key]) != manifest[hash_key]:
                raise ValueError("CEP provenance changed: " + key)
        cep_audit = json.loads(Path(manifest["cep_audit_path"]).read_text(encoding="utf-8-sig"))
        if cep_audit.get("status") != "passed":
            raise ValueError("CEP export audit has not passed")
        if Path(cep_audit.get("config", "")).resolve() != Path(manifest["config_path"]).resolve():
            raise ValueError("CEP audit configuration identity differs")
        if (
            cep_audit.get("config_sha256")
            and cep_audit["config_sha256"] != manifest["config_sha256"]
        ):
            raise ValueError("CEP audit configuration bytes differ")
        sources = manifest.get("source_files", [])
        if not sources:
            raise ValueError("CEP staging has no pinned source files")
        for item in [*sources, *cep_audit.get("checked_files", [])]:
            if _digest(item["path"]) != item["sha256"]:
                raise ValueError("Native CEP source changed: " + item["path"])
        files = {item["relative_path"]: item for item in manifest["files"]}
        if not files:
            raise ValueError("No staged CEP file hashes")
        for relative, item in files.items():
            if _digest(_inside(root, relative)) != item["sha256"]:
                raise ValueError("Staged CEP input changed: " + relative)
        unit_maps = {}
        for year in selected:
            relative = f"powerplants/target_year_{year}/{case_name}/thermal/thermal_units.csv"
            if relative not in files:
                raise ValueError("Thermal units not pinned in CEP manifest: " + relative)
            units = _rows(root / relative)
            mapping = {}
            grouped = defaultdict(list)
            required = {
                "plant_id",
                "group_id",
                "source_group_id",
                "source_group_n_units",
                "source_group_cap_total_mw",
                "installed_capacity_mw",
            }
            if units and not required.issubset(units[0]):
                raise ValueError("CEP thermal units lack identity/count/capacity provenance")
            for row in units:
                uid = row["plant_id"]
                gid = row["source_group_id"]
                if not uid or not gid or uid in mapping:
                    raise ValueError("Missing/duplicate CEP unit identity: " + uid)
                if row["group_id"] != gid:
                    raise ValueError("Native CEP group ID was changed: " + uid)
                capacity = float(row["installed_capacity_mw"])
                number = float(row["source_group_n_units"])
                total = float(row["source_group_cap_total_mw"])
                if (
                    not all(math.isfinite(x) and x > 0 for x in (capacity, number, total))
                    or not number.is_integer()
                ):
                    raise ValueError("Invalid CEP count/capacity: " + uid)
                if not math.isclose(capacity, total / number, rel_tol=1e-9, abs_tol=1e-8):
                    raise ValueError("CEP per-unit capacity differs from native group: " + uid)
                mapping[uid] = gid
                grouped[gid].append(row)
            for gid, group in grouped.items():
                count = {int(float(r["source_group_n_units"])) for r in group}
                total = {float(r["source_group_cap_total_mw"]) for r in group}
                if len(count) != 1 or len(total) != 1 or len(group) != next(iter(count)):
                    raise ValueError("CEP group unit count mismatch: " + gid)
                if not math.isclose(
                    sum(float(r["installed_capacity_mw"]) for r in group),
                    next(iter(total)),
                    rel_tol=1e-9,
                    abs_tol=1e-7,
                ):
                    raise ValueError("CEP group total capacity mismatch: " + gid)
            crosswalk = manifest["thermal_unit_crosswalks"][str(year)]
            if crosswalk not in files:
                raise ValueError("CEP unit crosswalk is not pinned: " + crosswalk)
            crosswalk_rows = _rows(_inside(root, crosswalk))
            external = {r["plant_id"]: r["source_group_id"] for r in crosswalk_rows}
            if len(external) != len(crosswalk_rows) or external != mapping:
                raise ValueError("CEP crosswalk differs from staged unit identities")
            unit_maps[year] = (mapping, root / relative, root / crosswalk)
        for row in report.get("results", []):
            if row.get("category") != "mip":
                continue
            year = int(row["year"])
            run = Path(row["run_dir"])
            suffix = "_linemaint" if row["mode"] == "opf" else ""
            schedule = run / f"maint_units{suffix}.csv"
            schedule_rows = _rows(schedule)
            scheduled = [r.get("unit_id", "") for r in schedule_rows]
            mapping, _, _ = unit_maps[year]
            unknown = set(scheduled) - set(mapping)
            if unknown:
                errors.append(
                    f"Maintenance unit IDs absent from CEP units: {schedule}: {sorted(unknown)[:10]}"
                )
            if len(scheduled) != len(set(scheduled)):
                errors.append(f"Duplicate annual standard unit revision: {schedule}")
            for entry in schedule_rows:
                start = float(entry.get("week_start", "nan"))
                duration = float(entry.get("revision_dur", "nan"))
                if not (
                    math.isfinite(start)
                    and start.is_integer()
                    and 1 <= start <= 52
                    and math.isfinite(duration)
                    and duration.is_integer()
                    and 1 <= duration <= 52
                ):
                    errors.append(f"Invalid unit revision week/duration: {schedule}")
            preprocessed = run / "opf_thermal_units.csv"
            if not preprocessed.is_file():
                errors.append(f"Missing native preprocessed thermal unit inventory: {preprocessed}")
            else:
                native_rows = _rows(preprocessed)
                if native_rows and "plant_id" not in native_rows[0]:
                    errors.append(f"Preprocessed unit inventory lacks plant_id: {preprocessed}")
                native = {r.get("plant_id", "") for r in native_rows}
                if not native.issubset(mapping):
                    errors.append(
                        f"Native preprocessing introduced unknown CEP unit IDs: {preprocessed}"
                    )
                if native != set(scheduled):
                    errors.append(
                        f"Schedule does not cover native optimizable thermal units: {schedule}"
                    )
                excluded = set(mapping) - native
                if excluded:
                    warnings.append(
                        f"Native maintenance filters exclude {len(excluded)} CEP thermal units: {run}; inventory remains explicit"
                    )
            if row["mode"] == "opf":
                mapping = run / "opf_ac_maintenance_requirements.csv"
                _require_columns(mapping, ("corridor_id", "parent_corridor_id", "source_ac_id"))
                # Native exports aggregate parallel model elements by parent
                # corridor. FRS resolves both element IDs and these parent IDs
                # through the same explicit source_ac_id crosswalk.
                ac_ids = {
                    entry[column]
                    for entry in _rows(mapping)
                    for column in ("corridor_id", "parent_corridor_id")
                    if entry[column] and entry["source_ac_id"]
                }
                for filename, id_column in [
                    ("maint_ac_corridors_linemaint.csv", "corridor_id"),
                    ("maint_dc_links_linemaint.csv", "dc_id"),
                ]:
                    branch = run / filename
                    _require_columns(branch, (id_column, "available_capacity_share", "week_start"))
                    for entry in _rows(branch):
                        share = float(entry["available_capacity_share"])
                        if not math.isfinite(share) or not 0 <= share <= 1:
                            errors.append("Invalid FRS branch capacity share: " + str(branch))
                        if id_column == "corridor_id" and entry[id_column] not in ac_ids:
                            errors.append("Missing FRS AC mapping for " + entry[id_column])
        repo_parent = Path(__file__).resolve().parents[2]
        for row in report.get("frs_w17_w16_candidates", []):
            year = int(row["year"])
            mapping, units, crosswalk = unit_maps[year]
            item = dict(row)
            item.update(
                source_variant="cep",
                network_case=case_name,
                thermal_units=str(units),
                thermal_unit_crosswalk=str(crosswalk),
                native_cep_group_id_column="source_group_id",
                maintenance_unit_id_column="plant_id",
            )
            if row["network_mode"] == "opf":
                metadata = manifest.get("source_normal_metadata", {}).get(str(year), {})
                # These are explicit overrides, not a standalone scientific FRS config.
                item["frs_ed_overrides"] = {
                    "project_root": str(root),
                    "target_year": year,
                    "network_case": case_name,
                    "grid_dir": str(exported / "grid_cep" / f"target_year_{year}" / case_name),
                    "timeseries_root": manifest.get("export_timeseries_roots", {}).get(
                        str(year), str(exported / "timeseries/fcrucopf_cep")
                    ),
                    "electrolyser": str(
                        exported
                        / "electrolyser_cep"
                        / f"target_year_{year}"
                        / "electrolyser_power.csv"
                    ),
                    "country_reductions": metadata.get("country_reductions", str(project / "country_reductions.csv")),
                    "reserve_requirements": metadata.get("reserve_requirements", str(
                        project
                        / "frequency_reserve"
                        / f"target_year_{year}"
                        / f"frequency_reserves_{year}_tyndp2024.csv"
                    )),
                    "dsr_units": None,
                    "dsr_availability": None,
                    "voll_country_values": str(
                        repo_parent
                        / "frequency_response_simulation/studies/dcopf_ed/voll_country_values.csv"
                    ),
                    "weather_years": list(range(1982, 2016)),
                    "weather_year_definition": {"mode": "seasonal", "start_week": 17},
                    "maintenance": {
                        "enabled": True,
                        "generator_schedule_dir": row["run_dir"],
                        "transmission_schedule_dir": row["run_dir"],
                        "output_namespace": "_maintenance",
                        "strict": True,
                        "model_weeks": 52,
                        "expected_ac_network_parameterization": SEMANTICS,
                    },
                    "output_dir": str(
                        project.parent
                        / "frequency_response_simulation_cep"
                        / row["guard"]
                        / "dcopf_ed"
                        / "seasonal_week17"
                        / "_maintenance"
                        / f"target_year_{year}"
                        / case_name
                    ),
                    "output": {"overwrite": False},
                }
                item["frs_manual_requirements"] = [
                    "Merge overrides into the intended FRS config; do not run this override object as a complete config.",
                    "Keep the separate CEP/guard parent output tree and canonical _maintenance namespace; output.overwrite=false.",
                    "Rebuild subsequent CEP frequency-region, operating-point and contingency inputs; do not reuse normal FRS results.",
                    "Use explicit raw-grid, hydro-equivalent and inertia-factor paths for later FRS stages.",
                ]
            candidates.append(item)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"CEP identity/provenance handoff failed: {exc}")
    return {
        "errors": errors,
        "warnings": warnings,
        "candidates": candidates,
        "source_variant": "cep",
        "input_manifest": str(manifest_path),
    }
