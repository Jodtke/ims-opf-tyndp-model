# Synthetic multi-region GTEP and IMS example

Run the commands from the repository root after installing the environment. The default runs one 2030 scenario with 128 buses, transmission expansion enabled and four representative maintenance weeks.

The [network dataset](data/README.md) contains ready-to-use 128- and 256-bus inputs for 2025, 2030 and 2040, with instructions for running an archived case.

```sh
python run_paper.py example
python run_paper.py example --nodes 32 --variant both
python run_paper.py example --nodes 256 --year 2040 --weeks 4
```

For a quick run with the size-limited licence included in `gurobipy`, use `python run_paper.py example --nodes 16 --weeks 2`. The fixed and expandable variants of this 2030 case were tested with that licence.

The generator also exports editable pre-expansion tables without a Gurobi installation or study data. For example, the following commands export the 2025 grid and then solve that exact input. Relative paths in these commands are relative to the repository root. The launcher prints the output directory for each run.

```sh
python run_paper.py example --nodes 128 --year 2025 --grid-only --output results/example-2025
python run_paper.py example --inputs results/example-2025/inputs --variant both
```

### Network and profiles

All buses, connections, capacities and profiles follow the rules in [grid.py](grid.py). Coordinates are dimensionless positions on a fictional map. Each AC area is meshed. Controllable DC corridors connect the synchronous areas and provide additional internal transfers. The operating regions differ in demand, thermal generation and renewable resources. The 128- and 256-bus cases use separately constructed meshes. Holding resolution and seed fixed preserves asset identifiers across the three pre-expansion snapshots.

| AC buses | Operating regions | AC corridors | DC links (2025 / 2030 / 2040) |
| ---: | ---: | ---: | ---: |
| 128 | 12 | 263 | 7 / 12 / 16 |
| 256 | 20 | 549 | 15 / 25 / 35 |

These counts apply to seed 17. The two large cases describe a system of the same overall size. For example, both use a 4,480 MW base load, 6,016 MW of initial thermal capacity and approximately 3,200 MW of wind and PV in 2030. At each hour they share the same total demand. Their nodal demand shares, wind and solar conditions, and network flows can differ. Their power scale is deliberately smaller than the European study.

In the synthetic scenarios, demand grows from 92% of the 2030 level in 2025 to 112% in 2040. The existing wind and PV portfolios increase and additional DC links enter service. A planning run takes one of these snapshots as its starting point. Investments from a previous independent example run do not roll over. The six paper cases use observed or scenario-based European data and a separately documented investment history.

| File under `inputs/` | Fields and units |
| --- | --- |
| `case.json` | Scenario year, pseudo-random seed and system base load in MW |
| `buses.csv` | Bus, operating region, resource zone, synchronous area, schematic coordinates, base load in MW and daily peak-time offset in hours |
| `lines.csv` | AC corridor endpoints, installed and maximum MW, parallel circuits, length in km, nominal kV and total corridor resistance and reactance in ohms |
| `links.csv` | Controllable DC link endpoints, installed and maximum MW, length in km and commissioning year |
| `thermal.csv` | Thermal unit, bus, installed MW and marginal cost in EUR/MWh |
| `renewables.csv` | Renewable site, bus, technology, installed MW and maximum MW |

An hourly generator produces nodal demand and site-level wind and solar capacity factors over 52 weeks. The same seed reproduces weather patterns in both investment variants. `--inputs` reads the five CSVs and their metadata so that changes to network limits or generation costs feed both solvers. For example, edit `max_mw` on an AC corridor to change its expansion potential.

For either large case, adjust `system_base_load_mw` in `case.json` to scale the system load. The values of `base_load_mw` in `buses.csv` determine its distribution across buses.

### Expansion and maintenance

1. **GTEP** uses the existing deterministic planning solver with four representative days, one per season. Each day represents 91 days in a 364-day synthetic year. The block duration is three hours for the 32- and 128-bus cases and 24 hours for the 16- and 256-bus cases. Renewable targets, investment costs and site potentials are generated study assumptions. The planning model can invest in generation in both variants. In `fixed`, transmission capacity stays at its initial value. In `expand`, the model may reinforce AC and DC corridors up to their input limits.
2. **Handoff** writes the installed generation and transmission capacities and final AC susceptances and resistances to `gtep/expansion.json`. IMS reads that file, checks the asset IDs and uses the resulting ratings. The 70% operating limit in IMS applies to the installed transmission capacity.
3. **IMS** schedules maintenance against the shared hourly demand and renewable profiles. The default samples calendar weeks 1, 14, 27 and 40. Each included week has three representative dispatch blocks, weighted at 16.8, 100.8 and 50.4 hours. Every thermal unit has a one-week revision. A seeded sample of AC circuits and DC links is due for maintenance in the selected weeks. Simulated annealing builds an initial schedule. Benders optimises generator maintenance with line outages fixed. The final local search reschedules line maintenance with the generator schedule fixed. The scheduler reports its termination conditions. With a time limit, the final feasible plan can vary by machine.
4. **Comparison** writes `comparison.csv` with installed-capacity changes, the annualised GTEP objective, and IMS operating cost and unserved MWh over the sampled weeks. The IMS cost includes thermal dispatch and unserved energy priced at the value of lost load. The implementation checks these components against the solved objective. Compare like horizons across variants. The four-week IMS cost covers 672 hours.

For each variant, `gtep/*_capacity.csv` gives initial, added and installed MW for each asset. `ims/dispatch_by_block.csv` contains the weighted cost and energy balance for each representative block. `ims/summary.json` links the final generator, AC and DC maintenance schedules and records the number of accepted transmission moves.

The example prioritises a feasible schedule within a short run. Check `gms_converged` and `gms_relative_gap` in the IMS summary before interpreting solution quality. To allow more work, increase `--benders-iterations` and `--solve-seconds`. The latter controls the time limit per native optimisation and the local-search budget. Total runtime also includes multiple such optimisations and the final dispatch evaluation.

### Scope

The example exercises the planning and maintenance solvers with thermal plants, PV, onshore wind, AC circuits and controllable DC links. It uses one synthetic weather realisation. Hydro, storage and demand response are omitted. It illustrates the model workflow and cannot reproduce the paper's European investment or maintenance results. Solving requires a Gurobi licence that supports the selected model size. The two larger grids are intended for a full-size licence. The data-generation command only needs Python and NumPy.
