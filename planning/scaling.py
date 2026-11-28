"""Explicit solver units without changing the CEP's physical input/output units.

For the original LP ``min c @ x`` subject to ``A @ x <= b`` use
``x = D @ y`` and a positive diagonal row multiplier ``R``. The solver sees
``A_solver = R @ A @ D``, ``b_solver = R @ b`` and
``c_solver = c @ D / objective_scale``. These transformations preserve the
feasible set after conversion back to the original units.

The GW/GWh variant uses milliradians for angles and million EUR for the
objective. In particular, MW/rad coefficients become GW/mrad (a factor of
1e-6); dimensionless capacity factors and efficiencies are unchanged.
Scaling is applied while each sparse constraint block is assembled, without
copying or rescaling an already-built full Gurobi model.
"""

# Method and data references
# - gurobioptimizationllc2026: Gurobi Optimization (2026), reference manual; numerical
#   scaling guidance.

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np


# Explicit membership prevents future variable/constraint families from silently
# inheriting inappropriate units. Bounds and data tables themselves stay physical.
VARIABLE_UNITS = {
    "P_res": "MW", "p_res": "MW", "p_res_group": "MW", "p_exo": "MW", "P_gas": "MW",
    "p_th": "MW", "b_th": "MW", "su_th": "MW", "p_hy": "MW",
    "pump_hy": "MW", "soc_hy": "MWh", "spill_hy": "MWh", "b_hy": "MW",
    "P_bess": "MW", "charge_bess": "MW", "discharge_bess": "MW",
    "soc_bess": "MWh", "p_dsr": "MW", "shed": "MW", "theta": "rad",
    "S_line": "MW", "flow": "MW", "loss": "MW", "P_link": "MW",
    "hvdc_fwd": "MW", "hvdc_rev": "MW", "P_el": "MW", "p_el": "MW",
    "h2_import": "MWh", "r_th": "MW", "r_hy": "MW", "r_bess": "MW",
    "SI": "MWs",
}

ROW_UNITS = {
    "balance": "MW", "res_limit": "MW", "thermal_pmax": "MW",
    "thermal_pmin": "MW", "thermal_startup": "MW",
    "thermal_online_capacity": "MW", "hydro_storage": "MWh",
    "hydro_online": "MW", "bess_charge_bess_limit": "MW",
    "bess_discharge_bess_limit": "MW", "bess_soc_bess_limit": "MWh",
    "bess_energy": "MWh", "dc_flow": "MW", "line_max": "MW",
    "line_min": "MW", "hvdc_fwd_limit": "MW", "hvdc_rev_limit": "MW",
    "electrolyser_country": "MW", "electrolyser_limit": "MW",
    "h2_weekly_balance": "MWh", "reserve_headroom_th": "MW",
    "reserve_headroom_hy": "MW", "reserve_headroom_bess": "MW",
    "reserve_requirement": "MW", "rocof_inertia": "MWs",
    "band_lower": "MW", "band_upper": "MW", "eu_total": "MW",
    "transmission_volume": "MW km",
}

SOLVER_UNITS = {
    "MW": "GW", "MWh": "GWh", "MWs": "GWs", "rad": "mrad",
    "MW km": "GW km", "EUR": "million EUR",
}


@dataclass(frozen=True)
class SolverScaling:
    """Conversion factors for one immutable, explicit unit convention.

    ``native`` is the backwards-compatible MW/MWh/rad/EUR convention.
    ``gw_gwh`` transforms solver variables only; public values, duals and
    exported results must be converted back. Gurobi's absolute feasibility
    and optimality tolerances still act in the selected *solver* units.
    """

    mode: str = "native"

    def __post_init__(self) -> None:
        if self.mode not in ("native", "gw_gwh"):
            raise ValueError(f"Unknown CEP solver scaling {self.mode!r}; expected 'native' or 'gw_gwh'")

    @property
    def name(self) -> str:
        """Configuration name used in diagnostics and exported metadata."""
        return self.mode

    @property
    def objective_scale(self) -> float:
        """Original EUR per solver objective unit."""
        return 1.0e6 if self.mode == "gw_gwh" else 1.0

    def column_factor(self, variable: str) -> float:
        """Original variable units per solver variable unit (diagonal of D)."""
        if self.mode == "native":
            return 1.0
        if variable not in VARIABLE_UNITS:
            raise ValueError(f"No solver unit declared for CEP variable family {variable!r}")
        return 1.0e-3 if variable == "theta" else 1.0e3

    def row_factor(self, constraint: str) -> float:
        """Multiplier converting the complete original row to solver units."""
        if self.mode == "native":
            return 1.0
        if constraint not in ROW_UNITS and not re.fullmatch(r"loss_tangent_[1-9][0-9]*_(pos|neg)", constraint):
            raise ValueError(f"No solver unit declared for CEP constraint family {constraint!r}")
        return 1.0e-3

    def bounds_to_solver(
        self, variable: str, values: np.ndarray, infinity: float, *, copy: bool = True
    ) -> np.ndarray:
        """Return converted bounds, preserving the solver's +/- infinity sentinels.

        Gurobi interprets absolute bounds >= 1e20 as infinity (GRB.INFINITY
        itself is 1e100). These must not become finite through conversion;
        mathematical numpy infinities are likewise preserved.
        The original array is preserved unless ``copy=False`` is explicit.
        """
        result = np.array(values, dtype=float, copy=copy)
        factor = self.column_factor(variable)
        if factor != 1.0:
            threshold = min(float(infinity), 1.0e20)
            finite = (result > -threshold) & (result < threshold)
            np.divide(result, factor, out=result, where=finite)
            if np.any(finite & (np.abs(result) >= threshold)):
                raise ValueError(f"Finite {variable!r} bound becomes Gurobi infinity in solver units")
        return result

    def metadata(self) -> dict:
        return {
            "mode": self.mode,
            "objective_eur_per_solver_unit": self.objective_scale,
            "solver_units": dict(SOLVER_UNITS) if self.mode == "gw_gwh" else {},
            "input_and_output_units": "MW, MWh, MWs, rad, EUR",
        }
