"""Finite equivalent operational domains for Benders Lagrange certificates.

These are auxiliary certificate bounds; the original native LP keeps its
physical bounds. Every feasible point can be represented inside this box with
no larger operating cost: excessive nonnegative-cost starts can be reduced,
and free angle gauges can be translated without changing any flow.
"""

# Method and data references
# - rahmaniani2017: Rahmaniani et al. (2017), Benders decomposition review; Lagrange and
#   Farkas cuts.

from __future__ import annotations

import numpy as np

from planning.res_dispatch import RESDispatchGroups
from planning.scaling import SolverScaling


def _country_upper(x, frame, existing, carrier=None):
    """Bound each planned asset by its country's technology cap, in MW.

    An asset without a target row contributes only its retained stock. These
    conservative per-asset bounds certify recourse; they do not allocate the
    national total independently to every bus in the optimization model.
    """
    bands = {(str(r.model_country), str(r.carrier)): float(r.upper_mw) for r in x.targets.itertuples(index=False)}
    values = []
    for index, (_, row) in enumerate(frame.iterrows()):
        technology = carrier if carrier is not None else str(row["carrier"])
        value = bands.get((str(row["model_country"]), technology), float(existing[index]))
        if not np.isfinite(value) or value < 0.:
            raise ValueError("A finite nonnegative country band is needed to bound planned power")
        values.append(value)
    return np.asarray(values, float)


def operational_box(x, family_sizes: dict[str, int], scaling: SolverScaling):
    """Return finite certificate bounds in compiled column order/solver units.

    Physical arrays are assembled in MW, MWh, radians or MWs as appropriate;
    ``column_factor`` then converts each family to the model's solver units.
    Power-to-energy conversions use ``block_hours``. Angle bounds describe a
    representative of each free gauge, not an extra physical angle constraint.
    """
    if not np.isfinite(x.block_hours) or x.block_hours <= 0.:
        raise ValueError("Benders requires a positive finite step duration")
    S = x.steps
    res, th, bs, hy = x.res, x.thermal, x.bess, x.hydro
    planned = th.planned.to_numpy(bool)
    gas = th[planned]
    p_gas = _country_upper(x, gas, gas.capacity_mw.to_numpy(float))
    p_bess = _country_upper(x, bs, bs.brownfield_mw.to_numpy(float), "bess")
    th_upper = th.capacity_mw.to_numpy(float).copy()
    th_upper[planned] = p_gas
    th_upper = th_upper[:, None] * x.thermal_available_fraction()
    if np.any(th.startup_eur_per_mw.to_numpy(float) < 0.):
        raise ValueError("Negative startup costs make unbounded startup variables unsafe for Benders")
    p_res = res.p_max_mw.to_numpy(float)
    s_line = np.maximum(x.lines.s_nom_mw, x.lines.s_nom_max_mw).to_numpy(float)
    p_link = np.maximum(x.links.p_nom_mw, x.links.p_nom_max_mw).to_numpy(float)
    eb = x.electrolyser_buses
    p_el = x.electrolyser_power.reindex(eb.country.astype(str)).fillna(0.).to_numpy(float)
    if "power_mw" in eb:
        p_el = eb.power_mw.to_numpy(float)
    elif "max_mw" in eb:
        p_el = np.minimum(p_el, eb.max_mw.to_numpy(float))
    turbine = hy.turbine_max_mw.to_numpy(float)
    pump = hy.pump_max_mw.to_numpy(float)
    storage_l = hy.storage_min_mwh.to_numpy(float)
    storage_u = hy.storage_max_mwh.to_numpy(float)
    if np.any(x.res_cf < 0.):
        raise ValueError("Benders RES capacity factors must be nonnegative")
    if not all(np.isfinite(a).all() for a in (p_gas, p_bess, th_upper, p_res, s_line, p_link, p_el, turbine, pump, storage_l, storage_u)):
        raise ValueError("Finite physical inputs are needed for Benders operational certificates")
    if any(np.any(a < 0.) for a in (th_upper, p_res, p_bess, p_el, turbine, pump, s_line, p_link)):
        raise ValueError("Nonnegative power bounds are needed for Benders")
    repeat = lambda a: np.repeat(np.asarray(a, float), S)
    angle = x.angle_gauges_and_bounds(bounds=True)[1].ravel()
    capacity, _, resistance, dc_capacity = x.network_factors()
    coefficient = (x.lines.r_ohm.to_numpy(float) / np.maximum(x.lines.v_kv.to_numpy(float), 1e-6) ** 2)[:, None] * resistance
    max_flow = (float(x.s_max_pu) * s_line)[:, None] * capacity
    negative_h2_power = float((np.maximum(-eb.efficiency.to_numpy(float), 0.) * p_el).sum())
    week_counts = np.bincount(np.asarray(x.block_week, int) - 1, minlength=x.h2_demand_week.shape[1])
    h2_import_max = np.maximum(x.h2_demand_week + float(x.block_hours) * negative_h2_power * week_counts[None, :], 0.)
    maxima = {
        "P_res": p_res, "P_gas": p_gas, "P_bess": p_bess,
        "S_line": s_line, "P_link": p_link, "P_el": p_el,
        "SI": np.maximum(x.areas.si_existing_mws.fillna(0.), x.areas.inertia_required_mws.fillna(0.)).to_numpy(float),
        "p_res": (x.res_cf * p_res[:, None]).ravel(),
        "p_exo": x.exo_avail.ravel(),
        "p_th": th_upper.ravel(), "b_th": th_upper.ravel(), "su_th": th_upper.ravel(),
        "p_hy": repeat(turbine), "pump_hy": repeat(pump), "b_hy": repeat(np.maximum(turbine, pump)),
        "soc_hy": repeat(storage_u),
        "spill_hy": np.maximum(0., x.hydro_inflow + (storage_u - storage_l)[:, None]
                                + float(x.block_hours) * (pump * np.maximum(hy.eta_pump.to_numpy(float), 0.))[:, None]).ravel(),
        "charge_bess": repeat(p_bess), "discharge_bess": repeat(p_bess),
        "soc_bess": repeat(p_bess * np.maximum(bs.max_hours.to_numpy(float), 0.)),
        "p_dsr": x.dsr_avail.ravel(), "shed": np.maximum(x.load, 0.).ravel(),
        "theta": angle, "flow": max_flow.ravel(),
        "loss": (coefficient * max_flow**2).ravel(),
        "hvdc_fwd": (p_link[:, None] * dc_capacity).ravel(), "hvdc_rev": (p_link[:, None] * dc_capacity).ravel(),
        "p_el": repeat(p_el), "h2_import": h2_import_max.ravel(),
    }
    if "p_res_group" in family_sizes:
        grouping = RESDispatchGroups.from_frame(res)
        maxima["p_res_group"] = np.array([
            (x.res_cf[np.asarray(members)] * p_res[np.asarray(members), None]).sum(axis=0)
            for members in grouping.members
        ]).reshape(grouping.n_groups, S).ravel()
    # Reserve membership varies, so common conservative maxima avoid a second
    # independent copy of the model's area-selection logic.
    for family, limit in (("r_th", np.max(th_upper, initial=0.)),
                          ("r_hy", np.max(np.maximum(turbine, pump), initial=0.)),
                          ("r_bess", 2. * np.max(p_bess, initial=0.))):
        if family in family_sizes:
            maxima[family] = np.full(family_sizes[family], limit)
    lows = {"theta": -angle, "flow": -maxima["flow"], "soc_hy": repeat(storage_l)}
    lower, upper = [], []
    for family, size in family_sizes.items():
        if family not in maxima:
            raise ValueError(f"No operational certificate bound declared for {family!r}")
        hi = np.broadcast_to(np.asarray(maxima[family], float), (size,)).copy()
        lo = np.broadcast_to(np.asarray(lows.get(family, 0.), float), (size,)).copy()
        # Outward padding covers arithmetic in capacities, sums and graph paths;
        # the caller intersects this box with exact original native bounds.
        padding = 1e-12 * np.maximum(np.maximum(np.abs(lo), np.abs(hi)), 1.)
        factor = scaling.column_factor(family)
        lower.append((lo - padding) / factor)
        upper.append((hi + padding) / factor)
    return np.concatenate(lower), np.concatenate(upper)
