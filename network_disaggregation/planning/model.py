"""gurobipy LP of one planning horizon (matrix API).

Variables are 1-D MVars. Time-dependent families are item-major: entry
``i * S + s`` belongs to item ``i`` and step ``s``. Constraints are assembled
as sparse matrices per variable family and added in one call per family,
which keeps model building feasible for tens of millions of variables.

Formulation (see planning/README.md):

- bus balance with DC power flow in angle form, AC losses by tangents and
  lossy HVDC links (forward/reverse) as in fc-ruc-dcopf,
- RES classes ``p <= CF * P``, exogenous infeed ``p <= available``,
- relaxed unit commitment for synchronous units: online capacity ``beta``,
  ``p_min * beta <= p <= beta``, startups ``su >= beta - beta_prev``,
- hydro storage with inflows, BESS with fixed energy-to-power ratio,
- RoCoF per synchronous area via the centre of inertia plus generic synthetic
  inertia, upward FFR/FCR reserve per area,
- country bands and EU totals of the planned carriers,
- transmission expansion with a global volume limit,
- European H2 copper plate with weekly balance and alternative supply.
"""

# Method and data references
# - recht2026: Recht et al. (2026a), operational feasibility in large-scale planning; DC
#   power flow with loss tangents.
# - horsch2018a: Hoersch et al. (2018), PyPSA-Eur; costs, brownfield and loss tangents.
# - titz2026: Titz et al. (2026), cascading failures in renewable European systems;
#   context of the optional stability sensitivity, splits are not modelled here.
# Related work (not implemented here):
# - cui2025a: Cui et al. (2025), techno-economic need for grid-forming converters.

from __future__ import annotations

import logging
import time

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB
from scipy import sparse

from planning.horizon import HorizonInputs
from planning.scaling import SolverScaling
from planning.res_dispatch import RESDispatchGroups, validate_res_dispatch_mode

LOG = logging.getLogger(__name__)
INF = GRB.INFINITY


class _Rows:
    """Sparse terms of one constraint family, collected per variable family."""

    def __init__(self, n_rows: int):
        self.n_rows = int(n_rows)
        self.parts: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def add(self, var: str, rows, cols, vals) -> None:
        """Append coefficients in physical units; scaling happens in ``_add``."""
        rows = np.asarray(rows, dtype=np.int64).ravel()
        cols = np.asarray(cols, dtype=np.int64).ravel()
        vals = np.broadcast_to(np.asarray(vals, dtype=float), rows.shape).ravel()
        if rows.size:
            self.parts.setdefault(var, []).append((rows, cols, vals))

    def select(self, active: np.ndarray) -> _Rows:
        """Keep active rows and renumber their sparse terms without reordering.

        Reserve and inertia constraints omit areas with a zero requirement.
        Sharing this remapping keeps both families aligned with their RHS.
        """
        selected = _Rows(int(active.sum()))
        remap = np.full(self.n_rows, -1)
        remap[active] = np.arange(selected.n_rows)
        for var, parts in self.parts.items():
            for rows, cols, values in parts:
                keep = remap[rows] >= 0
                selected.add(var, remap[rows][keep], cols[keep], values[keep])
        return selected


class CEPModel:
    """One horizon's continuous investment and chronological dispatch problem.

    Inputs and result accessors use MW, MWh and EUR. Only the Gurobi boundary
    applies ``SolverScaling``; every constraint builder below therefore uses
    physical units. Storage/startup predecessors wrap within each weather
    year, never between independent stochastic scenarios.
    """
    def __init__(
        self,
        inputs: HorizonInputs,
        solver_options: dict | None = None,
        *,
        names: bool = False,
        scaling: str = "native",
        res_dispatch: str = "classes",
    ):
        inputs.validate()
        self.x = inputs
        self.names = names
        self.scaling = SolverScaling(scaling)
        self.res_dispatch_mode = validate_res_dispatch_mode(res_dispatch)
        self.res_dispatch_groups = RESDispatchGroups.from_frame(inputs.res) if res_dispatch == "bus_technology" else None
        self.res_dispatch_reconstruction: dict[str, float] = {}
        self.column_scales: dict[str, float] = {}
        self.row_scales: dict[str, float] = {}
        self.model = gp.Model("cep")
        if "OutputFlag" in (solver_options or {}):
            self.model.setParam("OutputFlag", solver_options["OutputFlag"])
        for key, value in (solver_options or {}).items():
            if key != "OutputFlag":
                self.model.setParam(key, value)
        self.vars: dict[str, gp.MVar] = {}
        self.sizes: dict[str, int] = {}
        self.lower: dict[str, np.ndarray] = {}
        self.unlocated_targets = pd.DataFrame(columns=["model_country", "carrier", "nt_mw"])
        self.eu_totals_used = pd.DataFrame(columns=["carrier", "eu_total_mw"])
        self.cons: dict[str, gp.MConstr] = {}
        self.objective: list[tuple[str, np.ndarray]] = []
        T = inputs.blocks_per_year
        W = len(inputs.weather_years)
        self.T, self.W, self.S = T, W, W * T
        steps = np.arange(self.S)
        self.prev = np.where(steps % T == 0, steps + T - 1, steps - 1)
        self.step_weight = np.repeat(np.asarray(inputs.year_weights, dtype=float), T)
        self.dt = float(inputs.block_hours)
        self.bus_pos = {bus: i for i, bus in enumerate(inputs.buses["bus_id"].astype(str))}
        self.n_bus = len(self.bus_pos)

    # ------------------------------------------------------------------ helpers

    def _var(self, name: str, n: int, lb=0.0, ub=INF) -> gp.MVar:
        """Register one family and convert physical bounds to solver units."""
        n = int(n)
        lb = np.broadcast_to(np.asarray(lb, dtype=float), (n,)).copy()
        ub = np.broadcast_to(np.asarray(ub, dtype=float), (n,)).copy()
        column_scale = self.scaling.column_factor(name)
        self.column_scales[name] = column_scale
        solver_lb = self.scaling.bounds_to_solver(name, lb, INF) if column_scale != 1.0 else lb
        solver_ub = self.scaling.bounds_to_solver(name, ub, INF, copy=False) if column_scale != 1.0 else ub
        var = self.model.addMVar(n, lb=solver_lb, ub=solver_ub, name=name if self.names else "")
        self.vars[name] = var
        self.sizes[name] = n
        self.lower[name] = lb
        return var

    def _grid(self, n_items: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return item, time and flattened indices for item-major families."""
        items = np.repeat(np.arange(n_items), self.S)
        steps = np.tile(np.arange(self.S), n_items)
        return items, steps, items * self.S + steps

    def _add(self, name: str, rows: _Rows, sense: str, rhs) -> None:
        """Scale and add a sparse constraint family, retaining its row identity."""
        if rows.n_rows == 0 or not rows.parts:
            return
        row_scale = self.scaling.row_factor(name)
        self.row_scales[name] = row_scale
        expression = None
        for var, parts in rows.parts.items():
            r = np.concatenate([p[0] for p in parts])
            c = np.concatenate([p[1] for p in parts])
            v = np.concatenate([p[2] for p in parts])
            factor = row_scale * self.column_scales[var]
            if factor != 1.0:
                v *= factor
            matrix = sparse.csr_matrix((v, (r, c)), shape=(rows.n_rows, self.sizes[var]))
            term = matrix @ self.vars[var]
            expression = term if expression is None else expression + term
        rhs = np.broadcast_to(np.asarray(rhs, dtype=float), (rows.n_rows,)).copy()
        if row_scale != 1.0:
            rhs *= row_scale
        label = name if self.names else ""
        if sense == "<=":
            self.cons[name] = self.model.addConstr(expression <= rhs, name=label)
        elif sense == ">=":
            self.cons[name] = self.model.addConstr(expression >= rhs, name=label)
        else:
            self.cons[name] = self.model.addConstr(expression == rhs, name=label)

    def _cost(self, var: str, coefficients) -> None:
        """Convert EUR per physical unit to the selected objective/column units."""
        coefficients = np.broadcast_to(np.asarray(coefficients, dtype=float), (self.sizes[var],))
        solver_coefficients = coefficients.copy()
        factor = self.column_scales[var] / self.scaling.objective_scale
        if factor != 1.0:
            solver_coefficients *= factor
        self.objective.append((var, solver_coefficients))

    def _bus_index(self, buses: pd.Series) -> np.ndarray:
        return buses.astype(str).map(self.bus_pos).to_numpy(np.int64)

    def _op_weight(self, n_items: int) -> np.ndarray:
        """Objective weight of every entry of an energy family: year weight x dt."""
        return np.tile(self.step_weight * self.dt, n_items)

    # ------------------------------------------------------------------ build

    def build(self) -> CEPModel:
        """Assemble investment, operation and balance rows in a stable order.

        Certificate extraction relies on this family order matching Gurobi's
        row/column order; adding a family must also update the unit registry.
        """
        start = time.time()
        LOG.info("CEP explicit solver units: %s", self.scaling.metadata())
        balance = _Rows(self.n_bus * self.S)
        self._build_res(balance)
        self._build_exogenous(balance)
        self._build_thermal(balance)
        self._build_hydro(balance)
        self._build_bess(balance)
        self._build_dsr_and_shedding(balance)
        self._build_network(balance)
        self._build_hydrogen(balance)
        self._add("balance", balance, "==", self.x.load.ravel())
        self._build_reserve()
        self._build_inertia()
        self._build_bands()
        self._build_volume_limit()
        objective = None
        for var, coefficients in self.objective:
            term = coefficients @ self.vars[var]
            objective = term if objective is None else objective + term
        self.model.setObjective(objective, GRB.MINIMIZE)
        self.model.update()
        LOG.info(
            "built CEP model: %d variables, %d constraints, %.0f s",
            self.model.NumVars,
            self.model.NumConstrs,
            time.time() - start,
        )
        return self

    def _build_res(self, balance: _Rows) -> None:
        """Choose class capacities and limit dispatch by chronological CFs.

        Grouped dispatch retains every investment class and sums its CF-weighted
        capacity at each bus/technology; it does not aggregate time steps.
        """
        res = self.x.res
        n = len(res)
        self._var("P_res", n, lb=res["existing_mw"].to_numpy(float), ub=res["p_max_mw"].to_numpy(float))
        if self.res_dispatch_groups is None:
            self._var("p_res", n * self.S)
            items, steps, flat = self._grid(n)
            limit = _Rows(n * self.S)
            limit.add("p_res", flat, flat, 1.0)
            limit.add("P_res", flat, items, -self.x.res_cf.ravel())
            bus = self._bus_index(res["bus_id"])
            balance.add("p_res", bus[items] * self.S + steps, flat, 1.0)
        else:
            groups = self.res_dispatch_groups
            self._var("p_res_group", groups.n_groups * self.S)
            group_items, group_steps, group_flat = self._grid(groups.n_groups)
            limit = _Rows(groups.n_groups * self.S)
            limit.add("p_res_group", group_flat, group_flat, 1.0)
            class_group = np.asarray(groups.class_to_group, dtype=np.int64)
            class_rows = (class_group[:, None] * self.S + np.arange(self.S)).ravel()
            class_items = np.repeat(np.arange(n), self.S)
            limit.add("P_res", class_rows, class_items, -self.x.res_cf.ravel())
            bus = np.asarray([self.bus_pos[key[0]] for key in groups.keys], dtype=np.int64)
            balance.add("p_res_group", bus[group_items] * self.S + group_steps, group_flat, 1.0)
            LOG.info("RES dispatch aggregation: %d investment classes, %d bus/technology dispatch groups", n, groups.n_groups)
        self._add("res_limit", limit, "<=", 0.0)
        self._cost("P_res", res["capex_eur_per_mw"].to_numpy(float))

    def _build_exogenous(self, balance: _Rows) -> None:
        """Add curtailable fixed-capacity infeed with its supplied MW limits."""
        exo = self.x.exo
        n = len(exo)
        self._var("p_exo", n * self.S, ub=self.x.exo_avail.ravel())
        items, steps, flat = self._grid(n)
        balance.add("p_exo", self._bus_index(exo["bus_id"])[items] * self.S + steps, flat, 1.0)
        self._cost("p_exo", self._op_weight(n) * self.x.exo_cost.ravel())

    def _build_thermal(self, balance: _Rows) -> None:
        """Relax commitment to online MW and apply the prepared availability.

        ``b_th`` is online capacity, not a binary status. Chronological profiles
        already reflect maintenance and forced outages, while legacy inputs
        use a scalar availability. Applying FOR again here would double count
        outages. Startup cost charges increases in online MW and
        therefore uses scenario weights without multiplying by block hours.
        """
        th = self.x.thermal
        n = len(th)
        planned = th["planned"].to_numpy(bool)
        availability = self.x.thermal_available_fraction()
        capacity = th["capacity_mw"].to_numpy(float)
        planned_idx = np.flatnonzero(planned)
        self._var("P_gas", len(planned_idx), lb=capacity[planned_idx], ub=np.full(len(planned_idx), INF))
        beta_ub = np.where(planned[:, None], INF, availability * capacity[:, None])
        self._var("p_th", n * self.S)
        self._var("b_th", n * self.S, ub=beta_ub.ravel())
        self._var("su_th", n * self.S)
        items, steps, flat = self._grid(n)

        dispatch_max = _Rows(n * self.S)
        dispatch_max.add("p_th", flat, flat, 1.0)
        dispatch_max.add("b_th", flat, flat, -1.0)
        self._add("thermal_pmax", dispatch_max, "<=", 0.0)

        p_min = th["p_min_pu"].to_numpy(float)
        has_min = np.repeat(p_min > 0.0, self.S)
        dispatch_min = _Rows(int(has_min.sum()))
        rows = np.arange(int(has_min.sum()))
        dispatch_min.add("b_th", rows, flat[has_min], p_min[items[has_min]])
        dispatch_min.add("p_th", rows, flat[has_min], -1.0)
        self._add("thermal_pmin", dispatch_min, "<=", 0.0)

        startup = _Rows(n * self.S)
        startup.add("b_th", flat, flat, 1.0)
        startup.add("b_th", flat, items * self.S + self.prev[steps], -1.0)
        startup.add("su_th", flat, flat, -1.0)
        self._add("thermal_startup", startup, "<=", 0.0)

        if len(planned_idx):
            p_items = np.repeat(np.arange(len(planned_idx)), self.S)
            p_steps = np.tile(np.arange(self.S), len(planned_idx))
            rows = np.arange(len(planned_idx) * self.S)
            online = _Rows(len(rows))
            online.add("b_th", rows, planned_idx[p_items] * self.S + p_steps, 1.0)
            online.add("P_gas", rows, p_items, -availability[planned_idx[p_items], p_steps])
            self._add("thermal_online_capacity", online, "<=", 0.0)

        balance.add("p_th", self._bus_index(th["bus_id"])[items] * self.S + steps, flat, 1.0)
        self._cost("p_th", self._op_weight(n) * np.repeat(th["var_cost_eur_per_mwh"].to_numpy(float), self.S))
        self._cost("su_th", np.tile(self.step_weight, n) * np.repeat(th["startup_eur_per_mw"].to_numpy(float), self.S))
        self._cost("P_gas", th["capex_eur_per_mw"].to_numpy(float)[planned_idx])

    def _build_hydro(self, balance: _Rows) -> None:
        """Balance cyclic reservoir energy in MWh, with MW pumping/generation.

        Inflow and spillage are block energies; turbine/pump power is multiplied
        by ``dt`` exactly once. Each weather scenario closes its own reservoir.
        """
        hy = self.x.hydro
        n = len(hy)
        turbine = hy["turbine_max_mw"].to_numpy(float)
        pump = hy["pump_max_mw"].to_numpy(float)
        self._var("p_hy", n * self.S, ub=np.repeat(turbine, self.S))
        self._var("pump_hy", n * self.S, ub=np.repeat(pump, self.S))
        self._var(
            "soc_hy",
            n * self.S,
            lb=np.repeat(hy["storage_min_mwh"].to_numpy(float), self.S),
            ub=np.repeat(hy["storage_max_mwh"].to_numpy(float), self.S),
        )
        self._var("spill_hy", n * self.S)
        self._var("b_hy", n * self.S, ub=np.repeat(np.maximum(turbine, pump), self.S))
        items, steps, flat = self._grid(n)
        eta_t = np.maximum(hy["eta_turbine"].to_numpy(float), 1e-6)
        eta_p = hy["eta_pump"].to_numpy(float)

        storage = _Rows(n * self.S)
        storage.add("soc_hy", flat, flat, 1.0)
        storage.add("soc_hy", flat, items * self.S + self.prev[steps], -1.0)
        storage.add("pump_hy", flat, flat, -self.dt * eta_p[items])
        storage.add("p_hy", flat, flat, self.dt / eta_t[items])
        storage.add("spill_hy", flat, flat, 1.0)
        self._add("hydro_storage", storage, "==", self.x.hydro_inflow.ravel())

        online = _Rows(n * self.S)
        online.add("p_hy", flat, flat, 1.0)
        online.add("pump_hy", flat, flat, 1.0)
        online.add("b_hy", flat, flat, -1.0)
        self._add("hydro_online", online, "<=", 0.0)

        rows = self._bus_index(hy["bus_id"])[items] * self.S + steps
        balance.add("p_hy", rows, flat, 1.0)
        balance.add("pump_hy", rows, flat, -1.0)

    def _build_bess(self, balance: _Rows) -> None:
        """Size battery power in MW; energy is fixed duration times power.

        Charge/discharge efficiencies enter the cyclic MWh balance. This is
        an LP relaxation without binary mutual exclusion of charge/discharge.
        """
        bs = self.x.bess
        n = len(bs)
        self._var("P_bess", n, lb=bs["brownfield_mw"].to_numpy(float))
        for name in ("charge_bess", "discharge_bess", "soc_bess"):
            self._var(name, n * self.S)
        items, steps, flat = self._grid(n)
        hours = bs["max_hours"].to_numpy(float)
        for var, factor in (("charge_bess", 1.0), ("discharge_bess", 1.0), ("soc_bess", None)):
            limit = _Rows(n * self.S)
            limit.add(var, flat, flat, 1.0)
            limit.add("P_bess", flat, items, -(hours[items] if factor is None else factor))
            self._add(f"bess_{var}_limit", limit, "<=", 0.0)
        eta_c = bs["eta_charge"].to_numpy(float)
        eta_d = np.maximum(bs["eta_discharge"].to_numpy(float), 1e-6)
        energy = _Rows(n * self.S)
        energy.add("soc_bess", flat, flat, 1.0)
        energy.add("soc_bess", flat, items * self.S + self.prev[steps], -1.0)
        energy.add("charge_bess", flat, flat, -self.dt * eta_c[items])
        energy.add("discharge_bess", flat, flat, self.dt / eta_d[items])
        self._add("bess_energy", energy, "==", 0.0)
        rows = self._bus_index(bs["bus_id"])[items] * self.S + steps
        balance.add("discharge_bess", rows, flat, 1.0)
        balance.add("charge_bess", rows, flat, -1.0)
        self._cost("P_bess", bs["capex_eur_per_mw"].to_numpy(float))

    def _build_dsr_and_shedding(self, balance: _Rows) -> None:
        """Add bounded demand response and VOLL-priced unserved demand in MW."""
        dsr = self.x.dsr
        n = len(dsr)
        self._var("p_dsr", n * self.S, ub=self.x.dsr_avail.ravel())
        items, steps, flat = self._grid(n)
        balance.add("p_dsr", self._bus_index(dsr["bus_id"])[items] * self.S + steps, flat, 1.0)
        self._cost("p_dsr", self._op_weight(n) * np.repeat(dsr["cost_eur_per_mwh"].to_numpy(float), self.S))

        self._var("shed", self.n_bus * self.S, ub=np.maximum(self.x.load, 0.0).ravel())
        flat = np.arange(self.n_bus * self.S)
        balance.add("shed", flat, flat, 1.0)
        self._cost("shed", self._op_weight(self.n_bus) * self.x.voll_eur_per_mwh)

    def _build_network(self, balance: _Rows) -> None:
        """Build angle-based AC flows, loss tangents and bidirectional HVDC.

        ``s_max_pu`` derates AC thermal limits as the approximate N-1 margin;
        no explicit contingency LPs are solved. AC losses are allocated equally
        to both end buses; HVDC losses reduce only receiving-end injections.
        """
        lines = self.x.lines
        n_l = len(lines)
        capacity, coupling, resistance, dc_capacity = self.x.network_factors()
        theta_lb = np.full(self.n_bus * self.S, -INF)
        theta_ub = np.full(self.n_bus * self.S, INF)
        fixed = self.x.angle_gauges_and_bounds()[0].ravel()
        theta_lb[fixed] = 0.0
        theta_ub[fixed] = 0.0
        self._var("theta", self.n_bus * self.S, lb=theta_lb, ub=theta_ub)
        self._var(
            "S_line",
            n_l,
            lb=lines["s_nom_mw"].to_numpy(float),
            ub=np.maximum(lines["s_nom_max_mw"].to_numpy(float), lines["s_nom_mw"].to_numpy(float)),
        )
        self._var("flow", n_l * self.S, lb=-INF, ub=INF)
        items, steps, flat = self._grid(n_l)
        bus0 = self._bus_index(lines["bus0"])
        bus1 = self._bus_index(lines["bus1"])
        susceptance = (lines["b_mw_per_rad"].to_numpy(float)[:, None] * coupling).ravel()

        kirchhoff = _Rows(n_l * self.S)
        kirchhoff.add("flow", flat, flat, 1.0)
        kirchhoff.add("theta", flat, bus0[items] * self.S + steps, -susceptance)
        kirchhoff.add("theta", flat, bus1[items] * self.S + steps, susceptance)
        self._add("dc_flow", kirchhoff, "==", 0.0)

        for sign, name in ((1.0, "line_max"), (-1.0, "line_min")):
            limit = _Rows(n_l * self.S)
            limit.add("flow", flat, flat, sign)
            limit.add("S_line", flat, items, -self.x.s_max_pu * capacity.ravel())
            self._add(name, limit, "<=", 0.0)

        balance.add("flow", bus0[items] * self.S + steps, flat, -1.0)
        balance.add("flow", bus1[items] * self.S + steps, flat, 1.0)
        self._cost("S_line", lines["capex_eur_per_mw"].to_numpy(float))

        tangents = int(self.x.loss_tangents)
        if tangents > 0 and n_l:
            coefficient = ((lines["r_ohm"].to_numpy(float) / np.maximum(lines["v_kv"].to_numpy(float), 1e-6) ** 2)[:, None]
                           * resistance).ravel()
            f_max = (self.x.s_max_pu * np.maximum(lines["s_nom_max_mw"], lines["s_nom_mw"]).to_numpy(float)[:, None]
                     * capacity).ravel()
            self._var("loss", n_l * self.S, ub=coefficient * f_max**2)
            for k in range(1, tangents + 1):
                point = f_max * k / tangents
                slope = 2.0 * coefficient * point
                offset = coefficient * point**2
                for sign in (1.0, -1.0):
                    tangent = _Rows(n_l * self.S)
                    tangent.add("flow", flat, flat, sign * slope)
                    tangent.add("loss", flat, flat, -1.0)
                    self._add(f"loss_tangent_{k}_{'pos' if sign > 0 else 'neg'}", tangent, "<=", offset)
            balance.add("loss", bus0[items] * self.S + steps, flat, -0.5)
            balance.add("loss", bus1[items] * self.S + steps, flat, -0.5)

        links = self.x.links
        n_d = len(links)
        self._var(
            "P_link",
            n_d,
            lb=links["p_nom_mw"].to_numpy(float),
            ub=np.maximum(links["p_nom_max_mw"].to_numpy(float), links["p_nom_mw"].to_numpy(float)),
        )
        self._var("hvdc_fwd", n_d * self.S)
        self._var("hvdc_rev", n_d * self.S)
        items, steps, flat = self._grid(n_d)
        for var in ("hvdc_fwd", "hvdc_rev"):
            limit = _Rows(n_d * self.S)
            limit.add(var, flat, flat, 1.0)
            limit.add("P_link", flat, items, -dc_capacity.ravel())
            self._add(f"{var}_limit", limit, "<=", 0.0)
        keep = 1.0 - links["loss"].to_numpy(float)
        d0 = self._bus_index(links["bus0"])[items] * self.S + steps
        d1 = self._bus_index(links["bus1"])[items] * self.S + steps
        balance.add("hvdc_fwd", d0, flat, -1.0)
        balance.add("hvdc_fwd", d1, flat, keep[items])
        balance.add("hvdc_rev", d1, flat, -1.0)
        balance.add("hvdc_rev", d0, flat, keep[items])
        self._cost("P_link", links["capex_eur_per_mw"].to_numpy(float))

    def _build_hydrogen(self, balance: _Rows) -> None:
        """Locate national electrolyser MW and meet EU weekly H2 energy demand.

        H2 uses one European balance per scenario/week, without pipe limits.
        Alternative H2 supply is an energy variable in MWh, so its cost gets
        a scenario weight but no second multiplication by block duration.
        """
        eb = self.x.electrolyser_buses
        n = len(eb)
        if "power_mw" in eb:
            fixed = eb["power_mw"].to_numpy(float)
            self._var("P_el", n, lb=fixed, ub=fixed)
        elif "max_mw" in eb:
            self._var("P_el", n, ub=eb["max_mw"].to_numpy(float))
        else:
            self._var("P_el", n)
        self._var("p_el", n * self.S)
        countries = eb["country"].astype(str).to_numpy()
        unique = sorted(set(countries))
        share = _Rows(len(unique))
        share.add("P_el", [unique.index(c) for c in countries], np.arange(n), 1.0)
        self._add("electrolyser_country", share, "==", self.x.electrolyser_power.reindex(unique).fillna(0.0).to_numpy())

        items, steps, flat = self._grid(n)
        limit = _Rows(n * self.S)
        limit.add("p_el", flat, flat, 1.0)
        limit.add("P_el", flat, items, -1.0)
        self._add("electrolyser_limit", limit, "<=", 0.0)
        balance.add("p_el", self._bus_index(eb["bus_id"])[items] * self.S + steps, flat, -1.0)

        weeks = self.x.h2_demand_week.shape[1]
        self._var("h2_import", self.W * weeks)
        week = np.tile(np.asarray(self.x.block_week, dtype=np.int64) - 1, self.W)
        year = np.repeat(np.arange(self.W), self.T)
        week_row = year * weeks + week
        h2 = _Rows(self.W * weeks)
        efficiency = eb["efficiency"].to_numpy(float)
        h2.add("p_el", week_row[steps], flat, self.dt * efficiency[items])
        h2.add("h2_import", np.arange(self.W * weeks), np.arange(self.W * weeks), 1.0)
        self._add("h2_weekly_balance", h2, "==", self.x.h2_demand_week.ravel())
        self._cost("h2_import", np.repeat(np.asarray(self.x.year_weights, float), weeks) * self.x.h2_price_eur_per_mwh)

    def _area_index(self, frame: pd.DataFrame) -> np.ndarray:
        areas = {area: i for i, area in enumerate(self.x.areas["area"].astype(str))}
        return frame["sync_area"].astype(str).map(areas).fillna(-1).to_numpy(np.int64)

    def _build_reserve(self) -> None:
        """Require upward MW headroom only in areas with an active reserve rule."""
        areas = self.x.areas
        requirement = areas["reserve_mw"].fillna(0.0).to_numpy(float)
        if not (requirement > 0.0).any():
            return
        rows_total = _Rows(len(areas) * self.S)
        for family, frame, power, online in (
            ("th", self.x.thermal, "p_th", "b_th"),
            ("hy", self.x.hydro, "p_hy", "b_hy"),
        ):
            area = self._area_index(frame)
            members = np.flatnonzero((area >= 0) & (requirement[np.maximum(area, 0)] > 0.0))
            if len(members) == 0:
                continue
            name = f"r_{family}"
            self._var(name, len(members) * self.S)
            m_items = np.repeat(np.arange(len(members)), self.S)
            m_steps = np.tile(np.arange(self.S), len(members))
            m_flat = np.arange(len(members) * self.S)
            source = members[m_items] * self.S + m_steps
            headroom = _Rows(len(m_flat))
            headroom.add(name, m_flat, m_flat, 1.0)
            headroom.add(power, m_flat, source, 1.0)
            headroom.add(online, m_flat, source, -1.0)
            self._add(f"reserve_headroom_{family}", headroom, "<=", 0.0)
            rows_total.add(name, area[members][m_items] * self.S + m_steps, m_flat, 1.0)
        bs = self.x.bess
        area = self._area_index(bs)
        members = np.flatnonzero((area >= 0) & (requirement[np.maximum(area, 0)] > 0.0))
        if len(members):
            self._var("r_bess", len(members) * self.S)
            m_items = np.repeat(np.arange(len(members)), self.S)
            m_steps = np.tile(np.arange(self.S), len(members))
            m_flat = np.arange(len(members) * self.S)
            source = members[m_items] * self.S + m_steps
            headroom = _Rows(len(m_flat))
            headroom.add("r_bess", m_flat, m_flat, 1.0)
            headroom.add("discharge_bess", m_flat, source, 1.0)
            headroom.add("charge_bess", m_flat, source, -1.0)
            headroom.add("P_bess", m_flat, members[m_items], -1.0)
            self._add("reserve_headroom_bess", headroom, "<=", 0.0)
            rows_total.add("r_bess", area[members][m_items] * self.S + m_steps, m_flat, 1.0)
        rhs = np.repeat(requirement, self.S)
        active = rhs > 0.0
        if active.any():
            self._add("reserve_requirement", rows_total.select(active), ">=", rhs[active])

    def _build_inertia(self) -> None:
        """Enforce optional area inertia requirements in MWs at each time step."""
        areas = self.x.areas
        n_a = len(areas)
        enabled = areas["si_enabled"].fillna(False).to_numpy(bool)
        existing = areas["si_existing_mws"].fillna(0.0).to_numpy(float)
        self._var("SI", n_a, lb=existing, ub=np.where(enabled, INF, existing))
        self._cost("SI", areas["si_cost_eur_per_mws"].fillna(0.0).to_numpy(float))
        required = areas["inertia_required_mws"].fillna(0.0).to_numpy(float)
        rows = _Rows(n_a * self.S)
        for frame, var in ((self.x.thermal, "b_th"), (self.x.hydro, "b_hy"), (self.x.exo, "p_exo")):
            area = self._area_index(frame)
            k = frame["inertia_mws_per_mw"].fillna(0.0).to_numpy(float)
            members = np.flatnonzero((area >= 0) & (k > 0.0))
            if len(members) == 0:
                continue
            m_items = np.repeat(members, self.S)
            m_steps = np.tile(np.arange(self.S), len(members))
            rows.add(var, area[m_items] * self.S + m_steps, m_items * self.S + m_steps, k[m_items])
        all_rows = np.arange(n_a * self.S)
        rows.add("SI", all_rows, all_rows // self.S, 1.0)
        rhs = np.repeat(required, self.S)
        active = rhs > 0.0
        if not active.any():
            return
        self._add("rocof_inertia", rows.select(active), ">=", rhs[active])

    def _planned_capacity_terms(self) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """(variable, positions, model countries, carriers) of all planned capacities."""
        res = self.x.res
        th = self.x.thermal
        planned = th[th["planned"].astype(bool)]
        bs = self.x.bess
        return [
            ("P_res", np.arange(len(res)), res["model_country"].astype(str).to_numpy(), res["technology"].to_numpy()),
            (
                "P_gas",
                np.arange(len(planned)),
                planned["model_country"].astype(str).to_numpy(),
                planned["carrier"].to_numpy(),
            ),
            ("P_bess", np.arange(len(bs)), bs["model_country"].astype(str).to_numpy(), np.full(len(bs), "bess")),
        ]

    def _build_bands(self) -> None:
        """Constrain national MW and the feasible European sum by technology.

        Input preparation includes retained assets without an NT row as fixed
        bands. Keeping them in both national bounds and EU totals avoids a
        contradiction between the myopic capacity floor and the total target.
        """
        terms = self._planned_capacity_terms()
        located = {(c, k) for _, _, countries, carriers in terms for c, k in zip(countries, carriers)}
        targets = self.x.targets
        keys = list(zip(targets["model_country"].astype(str), targets["carrier"].astype(str)))
        covered = np.array([key in located for key in keys], dtype=bool)
        # The input policy must explicitly authorise every positive unlocated
        # target. Share its effective EU total with the independent audit.
        from planning.targets import effective_european_totals
        eu = effective_european_totals(targets, self.x.eu_totals, located).dropna(subset=["eu_total_mw"])
        self.unlocated_targets = targets[~covered].reset_index(drop=True)
        targets = targets[covered].reset_index(drop=True)
        key_row = {
            key: i for i, key in enumerate(zip(targets["model_country"].astype(str), targets["carrier"].astype(str)))
        }
        rows = _Rows(len(targets))
        for var, positions, countries, carriers in terms:
            row = np.array([key_row.get((c, k), -1) for c, k in zip(countries, carriers)], dtype=np.int64)
            keep = row >= 0
            rows.add(var, row[keep], positions[keep], 1.0)
            # Without an NT value there is no expansion beyond the existing capacity.
            frozen = positions[~keep]
            if len(frozen):
                self.vars[var][frozen].UB = self.lower[var][frozen] / self.column_scales[var]
        self._add("band_lower", rows, ">=", targets["lower_mw"].to_numpy(float))
        self._add("band_upper", rows, "<=", targets["upper_mw"].to_numpy(float))

        if eu.empty:
            return
        self.eu_totals_used = eu.reset_index(drop=True)
        carrier_row = {carrier: i for i, carrier in enumerate(eu["carrier"].astype(str))}
        countries_in_targets = set(targets["model_country"].astype(str))
        totals = _Rows(len(eu))
        for var, positions, countries, carriers in terms:
            row = np.array(
                [carrier_row.get(k, -1) if c in countries_in_targets else -1 for c, k in zip(countries, carriers)],
                dtype=np.int64,
            )
            keep = row >= 0
            totals.add(var, row[keep], positions[keep], 1.0)
        self._add("eu_total", totals, "==", eu["eu_total_mw"].to_numpy(float))

    def _build_volume_limit(self) -> None:
        """Limit total AC/HVDC MW-km relative to the existing network volume."""
        factor = self.x.volume_factor
        lines, links = self.x.lines, self.x.links
        extendable = (lines["s_nom_max_mw"] > lines["s_nom_mw"] + 1e-6).any() or (
            links["p_nom_max_mw"] > links["p_nom_mw"] + 1e-6
        ).any()
        if factor is None or not extendable:
            return
        reference = float(
            (lines["length_km"] * lines["s_nom_mw"]).sum() + (links["length_km"] * links["p_nom_mw"]).sum()
        )
        rows = _Rows(1)
        rows.add("S_line", np.zeros(len(lines)), np.arange(len(lines)), lines["length_km"].to_numpy(float))
        rows.add("P_link", np.zeros(len(links)), np.arange(len(links)), links["length_km"].to_numpy(float))
        self._add("transmission_volume", rows, "<=", factor * reference)

    # ------------------------------------------------------------------ solve

    def optimize(self) -> int:
        """Run Gurobi and return status; callers perform independent admission."""
        start = time.time()
        self.model.optimize()
        status = self.model.Status
        LOG.info("solved CEP model: status %s, %.0f s", status, time.time() - start)
        if self.model.SolCount == 0:
            raise RuntimeError(f"CEP model has no solution (Gurobi status {status})")
        return status

    @property
    def objective_value(self) -> float:
        """Objective in original EUR (the raw Gurobi objective uses solver units)."""
        return float(self.model.ObjVal) * self.scaling.objective_scale

    def dual(self, name: str) -> np.ndarray:
        """Constraint duals in EUR per original RHS unit, before time weighting.

        From ``b_solver = R b`` and ``z = objective_scale * z_solver`` the
        chain rule gives ``Pi_original = Pi_solver * objective_scale * R``.
        Balance prices still need the usual weather-weight and block-duration
        division to become EUR/MWh.
        """
        values = np.asarray(self.cons[name].Pi, dtype=float)
        factor = self.scaling.objective_scale * self.row_scales[name]
        if factor != 1.0:
            values *= factor
        return values

    def fix_network_capacities(self, line_mw, link_mw) -> None:
        """Fix final continuous AC/HVDC investment without changing input baselines.

        Keep the original MW-km RHS, loss-tangent domain and CAPEX constants.
        Updating nominal input tables instead would silently redefine those
        quantities. Other investment and operating variables remain free.
        """
        for name, values in (("S_line", line_mw), ("P_link", link_mw)):
            values = np.asarray(values, dtype=float)
            if values.shape != (self.sizes[name],) or not np.isfinite(values).all():
                raise ValueError(f"Invalid fixed network capacity: {name}")
            solver_values = values / self.column_scales[name]
            var = self.vars[name]
            if np.any(solver_values < var.LB - 1e-9) or np.any(solver_values > var.UB + 1e-9):
                raise ValueError(f"Fixed network capacity exceeds original bounds: {name}")
            var.LB = solver_values
            var.UB = solver_values
        self.model.update()

    def value(self, name: str) -> np.ndarray:
        """Solution in original MW/MWh/MWs/rad, independently of solver units."""
        if name == "p_res" and self.res_dispatch_groups is not None:
            dispatch = self.value("p_res_group").reshape(self.res_dispatch_groups.n_groups, self.S)
            tolerance = getattr(self, "primal_power_tolerance_mw",
                                float(self.model.Params.FeasibilityTol) * self.column_scales["p_res_group"])
            restored, diagnostics = self.res_dispatch_groups.reconstruct(
                self.value("P_res"), self.x.res_cf, dispatch, tolerance_mw=tolerance
            )
            self.res_dispatch_reconstruction = diagnostics
            return restored.ravel()
        if name not in self.vars:
            return np.zeros(0)
        values = np.asarray(self.vars[name].X, dtype=float)
        factor = self.column_scales[name]
        if factor != 1.0:
            values *= factor
        return values

    def series(self, name: str) -> np.ndarray:
        """(items, S) view of a time family."""
        values = self.value(name)
        return values.reshape(-1, self.S) if values.size else np.zeros((0, self.S))
