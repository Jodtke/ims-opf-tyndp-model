"""Unit-aware admission of annual operating points and readable diagnostics."""
from __future__ import annotations

import math

import numpy as np

from planning.scaling import ROW_UNITS, VARIABLE_UNITS, SolverScaling


def physical_tolerances(config):
    """Read MW/MWh limits and an optional physical network-volume limit.

    Omitting ``transmission_volume_mw_km`` retains the numerical fallback for
    older configurations. Explicit limits are recorded in the certificate so
    it cannot later be admitted under a different validation policy.
    """
    raw = config.get("physical_primal_tolerance")
    if raw is None:
        return None
    required = {"power_mw", "energy_mwh"}
    allowed = required | {"transmission_volume_mw_km"}
    if not isinstance(raw, dict) or not required <= set(raw) <= allowed:
        raise ValueError("physical_primal_tolerance requires power_mw and energy_mwh; "
                         "transmission_volume_mw_km is optional")
    result = {}
    for key, value in raw.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid physical primal tolerance: {key}") from None
        if isinstance(value, bool) or not math.isfinite(number) or number <= 0.:
            raise ValueError(f"Invalid physical primal tolerance: {key}")
        result[key] = number
    return result


def _limit(template, family, physical, fallback, *, row):
    """Translate a family's physical limit into the residual's solver units."""
    unit = (ROW_UNITS if row else VARIABLE_UNITS).get(family)
    if row and family.startswith("loss_tangent_"):
        unit = "MW"
    key = {"MW": "power_mw", "MWh": "energy_mwh",
           "MW km": "transmission_volume_mw_km"}.get(unit)
    if key not in physical:
        return fallback
    factor = template.scaling.row_factor(family) if row else 1. / template.scaling.column_factor(family)
    return physical[key] * factor


def physical_quality(template, point, original, values, residual, fallback, physical):
    """Return raw residuals and maxima normalized by each family's own limit.

    Power/energy limits use MW/MWh. The optional MW km limit applies to the
    single summed transmission-volume condition, not separately to each line
    or its operational flow. Angles and inertia retain numerical tolerances.
    """
    bound = np.maximum(np.maximum(template.lower - values, values - template.upper), 0.)
    bound[template.capacities] = np.maximum(bound[template.capacities], np.abs(original[template.capacities] - point))
    constraint = np.maximum(np.where(template.senses == "=", np.abs(residual),
                                    np.where(template.senses == "<", residual, -residual)), 0.)
    quality = {"BoundVio": float(bound.max(initial=0.)), "ConstrVio": float(constraint.max(initial=0.)),
               "PowerToleranceMW": physical["power_mw"], "EnergyToleranceMWh": physical["energy_mwh"]}
    if "transmission_volume_mw_km" in physical:
        quality["TransmissionVolumeToleranceMWKm"] = physical["transmission_volume_mw_km"]
    for label, errors, families, row in (("Bound", bound, template.slices, False),
                                         ("Constr", constraint, template.row_slices, True)):
        maximum, worst, worst_value = 0., -1, 0.
        for family, section in families.items():
            part = errors[section]
            if not len(part):
                continue
            local = int(np.argmax(part))
            value = float(part[local])
            ratio = value / _limit(template, family, physical, fallback, row=row)
            if ratio > maximum:
                maximum, worst, worst_value = ratio, section.start + local, value
        quality.update({label + "VioRatio": maximum, "Worst" + label + "Index": worst,
                        "Worst" + label + "Vio": worst_value})
    return quality


def quality_accepted(quality, tolerance, physical=None):
    """Admit only finite residuals under the exact recorded tolerance policy."""
    for key in ("BoundVio", "ConstrVio"):
        value = quality.get(key, math.nan)
        if not math.isfinite(float(value)) or float(value) < 0.:
            return False
    policy_fields = ("PowerToleranceMW", "EnergyToleranceMWh", "TransmissionVolumeToleranceMWKm")
    if not any(field in quality for field in policy_fields):
        # Raw legacy certificates do not identify units or the worst family.
        # Admit them only if their maximum passes every requested physical
        # limit in both supported scalings, including a possible tightening.
        raw_limit = tolerance
        for key, family in (("power_mw", "balance"), ("energy_mwh", "bess_energy"),
                            ("transmission_volume_mw_km", "transmission_volume")):
            if physical is not None and key in physical:
                factor = min(SolverScaling(mode).row_factor(family) for mode in ("native", "gw_gwh"))
                raw_limit = min(raw_limit, physical[key] * factor)
        return max(quality["BoundVio"], quality["ConstrVio"]) <= raw_limit
    if physical is None or quality.get("PowerToleranceMW") != physical["power_mw"] or quality.get("EnergyToleranceMWh") != physical["energy_mwh"]:
        return False
    volume_limit = physical.get("transmission_volume_mw_km")
    if "TransmissionVolumeToleranceMWKm" in quality or volume_limit is not None:
        if volume_limit is None or quality.get("TransmissionVolumeToleranceMWKm") != volume_limit:
            return False
    return all(math.isfinite(float(quality.get(key, math.nan))) and 0. <= quality[key] <= 1. + 64. * np.finfo(float).eps
               for key in ("BoundVioRatio", "ConstrVioRatio"))


def validation_diagnostics(template, quality):
    """Describe the worst normalized violations in named families and units.

    The largest ratio need not be the largest raw residual: a power row and an
    energy row have different units, and angles keep their numerical limit.
    """
    result = {}
    for label, families, row in (("Bound", template.slices, False), ("Constr", template.row_slices, True)):
        index = int(quality.get("Worst" + label + "Index", -1))
        if index < 0:
            continue
        family = next((name for name, section in families.items() if section.start <= index < section.stop), None)
        if family is None:
            continue
        unit = (ROW_UNITS if row else VARIABLE_UNITS).get(family, "solver_units")
        if row and family.startswith("loss_tangent_"):
            unit = "MW"
        factor = 1. / template.scaling.row_factor(family) if row else template.scaling.column_factor(family)
        result[label.lower()] = {"index": index, "family": family, "unit": unit,
                                 "violation": float(quality["Worst" + label + "Vio"]) * factor,
                                 "tolerance_ratio": float(quality[label + "VioRatio"])}
    return result
