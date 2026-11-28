"""Documented gas-plant parameter estimates for explicitly selected countries.

This supplements operational exports, never the solved CEP fleet or its
certified objective. Historical donors must have the same fuel and technology;
otherwise use a capacity-weighted mean of the target-year technology fleet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def modeled_source_countries(groups, grid_dir):
    """Resolve reduced country groups and UK/GB aliases to actual donor countries."""
    from pathlib import Path
    from planning.common import network_country_map
    from tyndp_common.countries import normalize_source_country
    grid_dir = Path(grid_dir)
    if not (grid_dir / "buses.csv").is_file():
        return None  # small standalone export fixtures have no network inputs
    members = network_country_map(grid_dir).target_to_sources
    return sorted({normalize_source_country(source)
                   for country in groups["country"].astype(str).unique()
                   for source in members.get(country, (country,))})


def complete_gas_parameters(parameters, groups, year, countries, historical=None, donor_countries=None):
    """Return unchanged source rows plus missing, explicitly allowed gas rows.

    Ramp inputs are MW/h per equivalent unit. Average their *relative* rates
    first, then scale to the recipient unit size; averaging absolute MW/h would
    silently change flexibility when the new unit differs in size. Capacity
    and unit count come from the exported recipient fleet, not from donors.
    The returned provenance identifies every donor and normalized weight.
    """
    original = parameters.copy()
    additions, evidence = [], []
    for country in sorted(set(countries)):
        recipients = groups[groups["country"].astype(str).eq(country)
                            & groups["raw_fuel_type"].astype(str).eq("Gas")]
        for technology, recipient in recipients.groupby("raw_plant_type"):
            if technology not in ("CCGT", "OCGT"):
                raise ValueError(f"No authorised parameter imputation for {country}/Gas/{technology}")
            same_type = (parameters["fuel_type"].eq("Gas") & parameters["plant_type"].eq(technology))
            if (same_type & parameters["country"].eq(country)).any():
                continue
            donors = pd.DataFrame()
            donor_kind = "target_year_same_technology"
            if historical is not None:
                donors = historical[historical["country"].eq(country) & historical["fuel_type"].eq("Gas")
                                    & historical["plant_type"].eq(technology)].copy()
                if not donors.empty:
                    donor_kind = "historical_same_country_and_technology"
            if donors.empty:
                donors = parameters[same_type].copy()
                if donor_countries is not None:
                    from tyndp_common.countries import normalize_source_country
                    donors = donors[donors["country"].map(normalize_source_country).isin(donor_countries)]
            if donors.empty:
                raise ValueError(f"No same-technology gas donors for {country}/{technology}")
            numeric_required = ("min_power_rel", "for_rel", "ramp_up_rate_mwh_per_h",
                                "ramp_down_rate_mwh_per_h")
            for column in numeric_required:
                values = pd.to_numeric(donors[column], errors="raise").to_numpy(float)
                if not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError(f"Missing or invalid gas parameter donor: {column}")
                if column in ("min_power_rel", "for_rel") and (values > 100).any():
                    raise ValueError(f"Gas parameter percentage exceeds 100: {column}")
            capacity = pd.to_numeric(donors["installed_capacity"], errors="raise").to_numpy(float)
            counts = pd.to_numeric(donors["n_units"], errors="raise").to_numpy(float)
            if not np.isfinite(capacity).all() or not np.isfinite(counts).all() or (capacity <= 0).any() or (counts <= 0).any():
                raise ValueError("Gas parameter donors need positive finite capacities and unit counts")
            weight = capacity / capacity.sum()
            total = float(pd.to_numeric(recipient["cap_total_mw"], errors="raise").sum())
            count = float(pd.to_numeric(recipient["n_units"], errors="raise").sum())
            if not np.isfinite(total) or not np.isfinite(count) or total <= 0. or count <= 0.:
                raise ValueError("Recipient gas fleet needs positive capacity and unit count")
            row = {}
            for column in parameters.columns:
                values = donors[column]
                numbers = pd.to_numeric(values, errors="coerce")
                if numbers.notna().all():
                    if not np.isfinite(numbers.to_numpy(float)).all():
                        raise ValueError(f"Non-finite gas parameter donor: {column}")
                    row[column] = float(np.average(numbers, weights=weight))
                else:
                    unique = values.dropna().unique()
                    row[column] = unique[0] if len(unique) == 1 else ""
            for column in ("ramp_up_rate_mwh_per_h", "ramp_down_rate_mwh_per_h"):
                rates = pd.to_numeric(donors[column], errors="raise").to_numpy(float)
                if not np.isfinite(rates).all() or (rates < 0).any():
                    raise ValueError(f"Invalid gas parameter donor ramp: {column}")
                row[column] = float(np.average(rates / (capacity / counts), weights=weight) * (total / count))
            row.update(country=country, year=int(year), fuel_type="Gas", plant_type=technology,
                       installed_capacity=total, n_units=count)
            additions.append(row)
            evidence.append({"country": country, "fuel_type": "Gas", "plant_type": technology,
                             "method": "capacity_weighted_same_technology", "donor_kind": donor_kind,
                             "modeled_donor_countries": donor_countries,
                             "recipient_group_ids": recipient["group_id"].astype(str).tolist(),
                             "recipient_capacity_mw": total, "recipient_unit_count": count,
                             "ramps": "mean of per-unit rates, rescaled to recipient unit capacity",
                             "donors": [dict(country=str(d.country), installed_capacity_mw=float(capacity[i]),
                                             n_units=float(counts[i]), weight=float(weight[i]))
                                        for i, d in enumerate(donors.itertuples(index=False))],
                             "estimated_parameters": row})
    if additions:
        original = pd.concat([original, pd.DataFrame(additions).reindex(columns=original.columns)], ignore_index=True)
    return original, evidence


def prepare_operational_inputs(config_path, output_dir, countries, historical_csv=None):
    """Build a minimal FCUC parameter supplement without rewriting a checkpoint.

    Only the three plant tables read by FCUC and its consolidated parameters
    are copied. Grid, weather, batteries and hydrogen remain references to the
    certified export. In particular, do not duplicate the large weekly source
    tables or alter their original manifest hashes. This is a consumer view,
    not another optimisation result.
    """
    import json
    from pathlib import Path
    import shutil
    from planning.artifacts import file_sha256
    from planning.common import read_table, write_json

    config_path, output_dir = Path(config_path).resolve(), Path(output_dir).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    source = Path(config["powerplants_root"]).resolve()
    if output_dir == source or source in output_dir.parents or output_dir in source.parents:
        raise ValueError("Operational supplement must not overlap the original plant tree")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty supplement directory: {output_dir}")
    year = int(config["target_year"])
    flat = config.get("static_layout") == "flat"
    case = Path(".") if flat else Path(f"target_year_{year}") / config["network_case"]
    parameter_name = f"thermal_parameters_{year}_consolidated.csv"
    group_file = case / "thermal/thermal_groups.csv"
    groups = read_table(source / group_file)
    grid = Path(config.get("grid_root") or Path(config["project_root"]) / "grid") / case
    parameters, evidence = complete_gas_parameters(
        read_table(source / parameter_name), groups, year, countries,
        historical=read_table(historical_csv) if historical_csv else None,
        donor_countries=modeled_source_countries(groups, grid))
    destination = output_dir / ("powerplants" if flat else "powerplants_cep")
    copied = []
    for relative in (group_file, case / "other_res/other_res_capacity_country_bus_tech.csv",
                     case / "other_nonres/other_nonres_capacity_country_bus_fuel.csv"):
        origin, target = source / relative, destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, target)
        digest = file_sha256(origin)
        if file_sha256(target) != digest:
            raise IOError(f"Consumer input copy differs: {target}")
        copied.append({"source": str(origin), "output": str(target), "sha256": digest})
    parameters.to_csv(destination / parameter_name, sep=";", index=False)
    config["powerplants_root"] = str(destination)
    write_json(output_dir / "fcuc_config.json", config)
    report = {"kind": "operational_parameter_supplement", "target_year": year,
              "optimisation_results_changed": False, "source_config": str(config_path),
              "source_config_sha256": file_sha256(config_path),
              "source_parameters": str(source / parameter_name),
              "source_parameters_sha256": file_sha256(source / parameter_name),
              "output_parameters_sha256": file_sha256(destination / parameter_name),
              "historical_source": str(historical_csv) if historical_csv else None,
              "historical_source_sha256": file_sha256(historical_csv) if historical_csv else None,
              "copied_inputs": copied, "estimates": evidence}
    write_json(output_dir / "parameter_imputation.json", report)
    return report


def main():
    """Explicit repair entry point; never run optimisation or replace sources."""
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fcuc-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--countries", nargs="+", required=True)
    parser.add_argument("--historical-csv")
    args = parser.parse_args()
    report = prepare_operational_inputs(args.fcuc_config, args.output_dir, args.countries, args.historical_csv)
    print(json.dumps({"target_year": report["target_year"], "estimated_rows": len(report["estimates"]),
                      "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()
