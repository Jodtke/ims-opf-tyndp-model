"""Production certificate checks layered on the reusable CEP export audit.

Export structure and accounting are checked by ``audit_cep_export``. This layer
additionally requires the architecture-specific numerical evidence: a direct-LP
certificate for one deterministic weather period, or global/annual Benders
certificates for stochastic production. A solver's OPTIMAL label alone is not
an independent proof of physical feasibility or the configured cost gap.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from planning.audit_cep_export import audit as audit_exports, load_json, require
from planning.common import load_settings, output_dir
from planning.primal_quality import physical_tolerances, quality_accepted


def require_benders_certificate(objective, settings):
    """Use the reviewed configuration's limits, not a historical attempt's constants."""
    require(objective.get("status") == 2, "CEP result is not OPTIMAL")
    require(objective.get("algorithm") == "weather_benders", "Wrong solver architecture")
    certificate = objective.get("benders", {})
    require(certificate.get("converged") is True, "Benders did not converge")
    require(certificate.get("requested_annual_method") == 2
            and certificate.get("barrier_without_crossover") is True,
            "Annual solver must be barrier without crossover")
    require(certificate.get("resident_native_annual_models_max") == 1, "Annual scheduling changed")
    statuses = certificate.get("final_annual_statuses")
    validated = certificate.get("final_annual_primal_validated")
    if settings["benders"].get("adaptive_annual", {}).get("enabled", False) or statuses is not None:
        require(isinstance(statuses, list) and isinstance(validated, list)
                and len(statuses) == len(validated) and len(statuses) > 0,
                "Missing final annual primal certificates")
        require(all(flag is True for flag in validated), "Unvalidated final annual dispatch")
        require(all(isinstance(status, int) and status in (2, 7, 9, 11, 12, 13, 17)
                    for status in statuses), "Unsupported final annual solver status")
    physical = physical_tolerances(settings["benders"])
    if physical is not None:
        require(certificate.get("physical_primal_tolerance") == physical, "Physical primal tolerances changed")
        qualities = certificate.get("final_annual_primal_quality")
        require(isinstance(qualities, list) and len(qualities) == len(statuses), "Missing physical annual quality certificates")
        require(all(quality_accepted(quality, float(settings["benders"].get("primal_tolerance", 1e-6)), physical)
                    for quality in qualities), "Final annual dispatch exceeds physical tolerances")
    relative = float(settings["benders"]["relative_gap"])
    absolute = float(settings["benders"]["absolute_gap_eur"])
    require(certificate.get("relative_gap_limit") == relative
            and certificate.get("absolute_gap_limit_eur") == absolute, "Benders certificate limits changed")
    values = [float(certificate.get(key, math.nan)) for key in
              ("lower_bound_eur", "upper_bound_eur", "relative_gap", "absolute_gap_eur")]
    lower, upper, relative_gap, absolute_gap = values
    require(all(math.isfinite(value) for value in values), "Nonfinite Benders certificate")
    require(relative_gap >= 0. and absolute_gap >= 0., "Negative reported Benders gap")
    numeric_allowance = max(absolute, 64. * math.ulp(max(abs(lower), abs(upper), 1.)))
    require(lower <= upper + numeric_allowance, "Inconsistent Benders bounds")
    actual_absolute = max(0., upper - lower)
    actual_relative = actual_absolute / max(abs(upper), 1.)
    require(actual_relative <= relative or actual_absolute <= absolute, "Benders bounds exceed configured gap")
    require(relative_gap <= relative or absolute_gap <= absolute, "Reported Benders gap exceeds configured gap")
    objective_value = float(objective.get("objective_eur", upper))
    require(math.isfinite(objective_value) and math.isclose(objective_value, upper, rel_tol=1e-12, abs_tol=.01),
            "Reported objective does not match the certified upper bound")
    return certificate


def require_production_certificate(objective, settings):
    """Dispatch to the certificate for the selected, mutually exclusive solver."""
    network = settings["network"]["impedance_iterations"]
    if network.get("final_fixed_network", False):
        proof = objective.get("network_iteration", {})
        metric = network.get("metric", "max_relative_susceptance")
        require(proof.get("metric") == metric, "Network convergence metric changed")
        require(proof.get("tolerance") == network["tolerance"], "Network convergence tolerance changed")
        count = proof.get("iterations", 0)
        require(isinstance(count, int) and not isinstance(count, bool), "Invalid network iteration count type")
        require(isinstance(proof.get("extendable"), bool), "Missing network expansion evidence")
        require((network["min"] <= count <= network["max"]) if proof["extendable"] else count == 1,
                "Invalid network convergence iteration count")
        key = "relative_capacity_rms" if metric == "relative_capacity_rms" else "max_susceptance_change"
        change = float(proof.get(key, math.inf))
        require(math.isfinite(change) and change >= 0., "Invalid network convergence measure")
        converged = change <= network["tolerance"]
        require(proof.get("converged") is converged, "Incorrect network convergence flag")
        if proof["extendable"]:
            require(converged or count == network["max"], "Network iteration ended before its stop criterion")
            require(proof.get("stop_reason") == ("converged" if converged else "iteration_limit"),
                    "Incorrect network stopping reason")
            final = proof.get("final_fixed_network", {})
            require(final.get("completed") is True and final.get("solve_iteration") == count + 1,
                    "Missing certified final fixed-network optimization")
            require(final.get("capacity_basis") == "continuous"
                    and final.get("cost_certificate_scope") == "fixed_network_lp",
                    "Wrong final fixed-network certificate scope")
            from planning.direct_lp import policy
            deviation = float(final.get("max_capacity_deviation_mw", math.inf))
            require(math.isfinite(deviation) and 0 <= deviation <= policy(settings)["physical_primal_tolerance"]["power_mw"],
                    "Final fixed-network capacities moved")
        if network.get("require_convergence", False):
            require(converged, "Network impedance iteration did not converge")
    elif network.get("require_convergence", False):
        proof = objective.get("network_iteration", {})
        change = float(proof.get("max_susceptance_change", math.inf))
        require(proof.get("converged") is True and math.isfinite(change) and 0 <= change <= network["tolerance"],
                "Network impedance iteration did not converge")
        require(proof.get("tolerance") == network["tolerance"], "Network convergence tolerance changed")
        count = proof.get("iterations", 0)
        require((network["min"] <= count <= network["max"]) if proof.get("extendable") else count == 1,
                "Invalid network convergence iteration count")
    if settings.get("deterministic", {}).get("enabled", False):
        from planning.direct_lp import require_certificate
        require(not settings.get("benders", {}).get("enabled", False), "Deterministic CEP cannot enable Benders")
        require(objective.get("weather_weights") == [1.] and len(objective.get("weather_years", [])) == 1,
                "Deterministic CEP requires one weather period with weight one")
        return require_certificate(objective, settings)
    require(settings.get("benders", {}).get("enabled", False), "Production requires a certified solver architecture")
    return require_benders_certificate(objective, settings)


def audit(config):
    """Validate exports and then certify both myopic horizons against the config."""
    report = audit_exports(config)
    settings = load_settings(config)
    for year in settings["horizons"]:
        target = output_dir(settings, year)
        certificate = require_production_certificate(load_json(target / "objective.json"), settings)
        if settings.get("deterministic", {}).get("enabled", False):
            report["horizons"][str(year)]["direct_lp"] = certificate
        else:
            require((target / "benders_iterations.csv").is_file(), f"Missing Benders trace: {year}")
            report["horizons"][str(year)]["benders"] = certificate
    return report


def main(argv=None):
    """Write a passed/failed audit report and return an appropriate process code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(args.config)
    except Exception as error:
        report = {"status": "failed", "error": str(error), "config": str(args.config.resolve())}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "error") if key in report}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
