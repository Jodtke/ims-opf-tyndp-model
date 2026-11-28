# IMS method notes

## Calendar and units

All weather scenarios share the generator and transmission maintenance decisions. The model uses 52 weeks starting at calendar week 17. Internal week indices start at zero. The exported schedules use weeks 1–52 and a separate mapping to source calendar weeks. Dispatch uses the weather and operating block assigned to each scenario.

The preprocessing layer records the internal power scale. Schedules count units, circuits and poles. Power outputs are converted back to MW when written to disk. Each reduced AC corridor's `s_nom` is its total rating. The series coefficient is computed from voltage squared divided by equivalent reactance. Circuit-level maintenance divides both the total rating and the series coefficient among the physical circuits.

## Cost-based objective

For each weather year and block, the operating cost is the sum of thermal and other dispatch costs, demand-side response and shortage priced at the value of lost load. Multiply by the probability of the weather year and the number of hours represented by the block, then sum over the 52 operating weeks. The solver reports this objective in million euros. The default cost parameters include EUR 7,300/MWh for unserved energy and EUR 500/MWh for demand-side response. Thermal costs in the paper cases distinguish ERAA age classes.

Peak-shortage diagnostics have a different unit convention. A weekly peak observation in MW represents one hour in the legacy ENS summaries. Consult the export's scenario map and the [figure guide](paper_figures.md) before comparing shortage and cost metrics.

## Load blocks

The peak, intermediate and low-load blocks represent 16.8, 100.8 and 50.4 hours per model week. Together they cover 8,736 hours in the 52-week year. The first block uses the case’s prepared weekly peak snapshot. The remaining blocks use coincident nodal inputs from the hour closest to the block mean residual load. The calendar mapping keeps weather year and block distinct. See `model/load_blocks.py` and `model/cep_paper_inputs.py`.

Batteries contribute power at the peak. For the other blocks, observed hydro output bounds the 2025 dispatch. Future cases scale the observed utilisation by country, type, week and block to the target-year turbine capacity, subject to the TYNDP power and energy bounds. These are snapshot limits. The IMS has no intertemporal storage balance.

## Sequential optimisation

1. Simulated annealing constructs a common initial maintenance schedule. Its placement criteria use residual stress and capacity margins.
2. With the transmission plan fixed, the GMS master selects generator maintenance and export states. Weekly dispatch subproblems provide cost estimates and dual information for Benders cuts.
3. With generator maintenance fixed, the TMS local search shifts a circuit or pole outage to another feasible week. The implementation dispatches the two affected weeks over all weather years and all three blocks. It accepts a reduction in weighted system cost and uses the outage loss cost to break ties within tolerance.

The country export guard permits transit and restricts net exports during a domestic shortage. The paper launcher sets the branch loading factor to 0.70. The separate border maintenance limit in the supplied matrix settings is 1.00. Stage solutions are conditional on the preceding schedule.

## Data and method attribution

The 2025 inputs draw on ENTSO-E Transparency Platform load, generation and outages, the merged JRC/powerplantmatching fleet and reported available capacity. Future inputs use TYNDP 2024 National Trends, certified GTEP exports and ERAA thermal cost classes. Case manifests preserve the file inventory and the checksums used by the solver. [TYNDP 2024](https://2024.entsos-tyndp-scenarios.eu/download/) · [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) · [JRC Open Power Plants Database](https://data.jrc.ec.europa.eu/dataset/9810feeb-f062-49cd-8e76-8d8cfd488a05)

The [bibliography](../references.bib) covers Benders decomposition, grid equations, maintenance scheduling and data sources. Gurobi solves the mathematical programs. Scientific colour maps supply the publication palettes. [Third-party notices](../THIRD_PARTY_NOTICES.md)
