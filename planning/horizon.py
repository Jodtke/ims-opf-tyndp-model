"""Model-ready inputs of one planning horizon.

All time series are aggregated to blocks of ``block_hours`` and concatenated
over the selected weather years: ``S = len(weather_years) * blocks_per_year``
columns. Every weather year is cyclic on its own (storage, hydro, commitment).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class HorizonInputs:
    """Physical-unit boundary between preprocessing and the LP formulation.

    Dataframe row order fixes the first axis of each associated array. Power
    stays in MW, stored/inflow energy in MWh, and costs in EUR here; numerical
    GW/GWh scaling belongs to the model and must not leak into these inputs.
    Weather-year weights affect expected operating costs, not feasibility.
    """
    target_year: int
    weather_years: list[int]
    year_weights: np.ndarray
    block_hours: int
    blocks_per_year: int
    block_week: np.ndarray

    buses: pd.DataFrame
    """bus_id, country, sync_area, is_dc"""
    lines: pd.DataFrame
    """line_id, bus0, bus1, b_mw_per_rad, s_nom_mw, s_nom_max_mw, r_ohm, v_kv, length_km, capex_eur_per_mw"""
    links: pd.DataFrame
    """link_id, bus0, bus1, p_nom_mw, p_nom_max_mw, loss, length_km, capex_eur_per_mw"""
    load: np.ndarray
    """(buses, S) MW"""

    res: pd.DataFrame
    """res_id, bus_id, technology, model_country, existing_mw, p_max_mw, capex_eur_per_mw"""
    res_cf: np.ndarray
    """(res, S) per unit"""

    exo: pd.DataFrame
    """exo_id, bus_id, kind, sync_area, inertia_mws_per_mw (dispatch based)"""
    exo_avail: np.ndarray
    """(exo, S) MW"""
    exo_cost: np.ndarray
    """(exo, S) EUR/MWh"""

    thermal: pd.DataFrame
    """gen_id, bus_id, model_country, carrier, planned, capacity_mw, p_min_pu, availability,
    var_cost_eur_per_mwh, startup_eur_per_mw, inertia_mws_per_mw, sync_area, capex_eur_per_mw"""

    hydro: pd.DataFrame
    """hydro_id, bus_id, turbine_max_mw, pump_max_mw, storage_min_mwh, storage_max_mwh,
    eta_turbine, eta_pump, inertia_mws_per_mw, sync_area"""
    hydro_inflow: np.ndarray
    """(hydro, S) MWh per block"""

    bess: pd.DataFrame
    """bess_id, bus_id, model_country, brownfield_mw, max_hours, eta_charge, eta_discharge,
    capex_eur_per_mw, sync_area"""

    dsr: pd.DataFrame
    """dsr_id, bus_id, cost_eur_per_mwh"""
    dsr_avail: np.ndarray
    """(dsr, S) MW"""

    electrolyser_buses: pd.DataFrame
    """country, bus_id, efficiency[, power_mw | max_mw]: fixed power or upper bound per bus"""
    electrolyser_power: pd.Series
    """MW per country"""
    h2_demand_week: np.ndarray
    """(weather years, weeks) MWh H2, weeks as in ``block_week``"""
    h2_price_eur_per_mwh: float

    targets: pd.DataFrame
    """model_country, carrier, lower_mw, upper_mw"""
    eu_totals: pd.DataFrame
    """carrier, eu_total_mw (NaN = free)"""

    areas: pd.DataFrame
    """area, inertia_required_mws, reserve_mw, si_existing_mws, si_cost_eur_per_mws, si_enabled"""

    volume_factor: float | None
    voll_eur_per_mwh: float
    loss_tangents: int
    s_max_pu: float
    diagnostics: dict = field(default_factory=dict)
    h2_demand_block: np.ndarray | None = None
    """(weather years, blocks) MWh H2 per block; sizes the H2 store of the export"""
    thermal_availability: np.ndarray | None = None
    """(thermal, S) available fraction; replaces static availability when supplied."""
    line_availability: np.ndarray | None = None
    """(lines, S) available share of nominal AC capacity, before the N-1 margin."""
    line_susceptance_factor: np.ndarray | None = None
    """(lines, S) available AC series coupling / all-in-service coupling."""
    line_resistance_factor: np.ndarray | None = None
    """(lines, S) equivalent resistance / all-in-service resistance; zero when open."""
    link_availability: np.ndarray | None = None
    """(links, S) available HVDC/converter share, including partial pole outages."""

    def network_factors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Legacy inputs keep every branch available; TMS supplies all four arrays.

        Reinforcement shares its corridor's explicitly chosen maintenance
        fraction. This keeps investment coefficients linear. Separate new
        projects have their own rows and never acquire another asset's plan.
        """
        return tuple(np.broadcast_to(1., (rows, self.steps)) if value is None else value
                     for value, rows in ((self.line_availability, len(self.lines)),
                                         (self.line_susceptance_factor, len(self.lines)),
                                         (self.line_resistance_factor, len(self.lines)),
                                         (self.link_availability, len(self.links))))

    def angle_gauges_and_bounds(self, *, bounds: bool = False):
        """Fix one angle per *available* AC island in each maintenance interval.

        Optionally bound angles along shortest paths from those same gauges.
        This is a certificate domain, not an additional physical constraint.
        Grouping equal weekly states avoids traversing the graph for every hour.
        DC terminals and isolated AC nodes have no physical angle freedom.
        """
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components, dijkstra

        capacity, coupling, _, _ = self.network_factors()
        n = len(self.buses)
        ids = {str(bus): i for i, bus in enumerate(self.buses.bus_id)}
        i = self.lines.bus0.astype(str).map(ids).to_numpy(int)
        j = self.lines.bus1.astype(str).map(ids).to_numpy(int)
        beta = np.abs(self.lines.b_mw_per_rad.to_numpy(float))[:, None] * coupling
        upper_flow = (float(self.s_max_pu) * np.maximum(self.lines.s_nom_mw,
                      self.lines.s_nom_max_mw).to_numpy(float))[:, None] * capacity
        states = np.vstack((beta, upper_flow)) if bounds else beta > 0.
        unique, inverse = np.unique(states.T, axis=0, return_inverse=True)
        fixed = np.zeros((n, len(unique)), dtype=bool)
        upper = np.zeros((n, len(unique))) if bounds else None
        dc = self.buses.is_dc.to_numpy(bool)
        for k, state in enumerate(unique):
            b = state[:len(i)]
            active = b > 0.
            graph = sparse.coo_matrix((np.ones(active.sum()), (i[active], j[active])), shape=(n, n)).tocsr()
            _, labels = connected_components(graph, directed=False)
            roots = [int(np.flatnonzero(labels == label)[0]) for label in np.unique(labels)]
            fixed[roots, k] = True
            fixed[dc, k] = True
            if bounds:
                distances = state[len(i):][active] / b[active]
                graph = sparse.coo_matrix((distances, (i[active], j[active])), shape=(n, n)).tocsr()
                upper[:, k] = dijkstra(graph, directed=False, indices=roots, min_only=True)
                if not np.isfinite(upper[:, k]).all():
                    raise ValueError("Cannot certify finite angles for the available AC topology")
        return fixed[:, inverse], None if upper is None else upper[:, inverse]

    def thermal_available_fraction(self) -> np.ndarray:
        """Prefer chronological maintenance/FO fractions over legacy static FOR.

        A supplied profile already combines both outage types. Multiplying it
        by the old scalar availability again would count outages twice.
        """
        if self.thermal_availability is not None:
            return self.thermal_availability
        return np.broadcast_to(self.thermal.availability.to_numpy(float)[:, None], (len(self.thermal), self.steps))

    @property
    def steps(self) -> int:
        """Number of time blocks after concatenating complete weather periods."""
        return len(self.weather_years) * self.blocks_per_year

    def validate(self) -> None:
        """Reject misaligned arrays, invalid fractions and unknown bus references."""
        steps = self.steps
        checks = {
            "load": (self.load, len(self.buses)),
            "res_cf": (self.res_cf, len(self.res)),
            "exo_avail": (self.exo_avail, len(self.exo)),
            "exo_cost": (self.exo_cost, len(self.exo)),
            "hydro_inflow": (self.hydro_inflow, len(self.hydro)),
            "dsr_avail": (self.dsr_avail, len(self.dsr)),
        }
        for name, (array, rows) in checks.items():
            if array.shape != (rows, steps):
                raise ValueError(f"{name} has shape {array.shape}, expected {(rows, steps)}")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} contains non-finite values")
        availability = self.thermal_available_fraction()
        if availability.shape != (len(self.thermal), steps) or not np.isfinite(availability).all():
            raise ValueError("thermal_availability must be finite with shape (thermal, steps)")
        if ((availability < 0.) | (availability > 1.)).any():
            raise ValueError("thermal_availability must be in [0,1]")
        ac_profiles = (self.line_availability, self.line_susceptance_factor, self.line_resistance_factor)
        if any(value is None for value in ac_profiles) and not all(value is None for value in ac_profiles):
            raise ValueError("AC maintenance needs capacity, coupling and resistance profiles together")
        factors = self.network_factors()
        for name, array, rows in zip(
                ("line_availability", "line_susceptance_factor", "line_resistance_factor", "link_availability"),
                factors, (len(self.lines), len(self.lines), len(self.lines), len(self.links))):
            if array.shape != (rows, steps) or not np.isfinite(array).all() or (array < 0.).any():
                raise ValueError(f"{name} must be finite, nonnegative and have shape {(rows, steps)}")
        if (factors[0] > 1.).any() or (factors[3] > 1.).any():
            raise ValueError("Network availability fractions must be in [0,1]")
        if np.any((factors[0] == 0.) != (factors[1] == 0.)) or np.any((factors[0] == 0.) != (factors[2] == 0.)):
            raise ValueError("A fully unavailable AC corridor must have zero coupling and loss factor")
        weeks = int(np.max(self.block_week))
        if self.h2_demand_week.shape != (len(self.weather_years), weeks):
            raise ValueError(f"h2_demand_week must have shape (weather years, {weeks})")
        if self.h2_demand_block is not None and self.h2_demand_block.shape != (
            len(self.weather_years),
            self.blocks_per_year,
        ):
            raise ValueError("h2_demand_block must have shape (weather years, blocks)")
        if len(self.year_weights) != len(self.weather_years) or abs(float(np.sum(self.year_weights)) - 1.0) > 1e-9:
            raise ValueError("year_weights must sum to 1, one per weather year")
        bus_ids = set(self.buses["bus_id"])
        for name, frame, columns in (
            ("lines", self.lines, ("bus0", "bus1")),
            ("links", self.links, ("bus0", "bus1")),
            ("res", self.res, ("bus_id",)),
            ("exo", self.exo, ("bus_id",)),
            ("thermal", self.thermal, ("bus_id",)),
            ("hydro", self.hydro, ("bus_id",)),
            ("bess", self.bess, ("bus_id",)),
            ("dsr", self.dsr, ("bus_id",)),
            ("electrolyser_buses", self.electrolyser_buses, ("bus_id",)),
        ):
            for column in columns:
                unknown = set(frame[column].astype(str)) - bus_ids
                if unknown:
                    raise ValueError(f"{name}.{column} references unknown buses: {sorted(unknown)[:5]}")
        # DC buses are terminals of the HVDC/converter network, not sites for
        # generation, storage or demand. The real AC island buses stay eligible.
        dc_mask = self.buses["is_dc"].astype(str).str.lower().isin(["true", "1", "t"])
        dc_ids = set(self.buses.loc[dc_mask, "bus_id"].astype(str))
        for name in ("res", "exo", "thermal", "hydro", "bess", "dsr", "electrolyser_buses"):
            frame = getattr(self, name)
            invalid = set(frame["bus_id"].astype(str)) & dc_ids
            if invalid:
                raise ValueError(f"{name} must use AC buses; DC terminals: {sorted(invalid)[:5]}")
        if np.any(self.load[dc_mask.to_numpy()] != 0.0):
            raise ValueError("DC terminals must not carry load")
        ac_areas = set(self.buses.loc[~dc_mask, "sync_area"].astype(str))
        if not set(self.areas["area"].astype(str)) <= ac_areas:
            raise ValueError("Synthetic inertia/reserve areas must contain an AC bus")
