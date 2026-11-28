# Integrated maintenance scheduling

The paper entry point `run_paper_cost.py` minimises expected system operating cost, including dispatch and the cost of energy not served. For each resolution, 2025 uses the observed fleet. The 2030 and 2040 runs use the fleets, grids and storage capacities exported by the corresponding GTEP horizon. The transmission local search evaluates each candidate outage shift over all three weekly load blocks.

## Required inputs

- **2025.** The regionalised case under `data/inputs/paper/`, observed 2016–2025 load and generation profiles, ENTSO-E availability data, the thermal inventory and ERAA cost parameters. The spatial RES preparation reads `res_capacity_basis.csv` or the combination of `res_capacity_cells.nc` and `res_bus_lookup.csv`. The latter route uses `ncdump` from the environment's `libnetcdf` package.
- **2030 and 2040.** The case under `data/inputs/cep/<family>/<year>/`, including `cep_maintenance_manifest.json` and every file listed in it. The associated GTEP output must contain `timeseries/manifest.json`, its hourly partitions and the gas investment table. The 2040 fleet uses the 2030 gas additions as well.
- **Operating costs and hydro.** ERAA thermal class data in `data/raw/thermal/eraa2024/`, TYNDP technology parameters in `data/raw/thermal/tyndp2024/`, fuel and carbon prices in `data/prices/`, and observed hydro utilisation from 2025 preparation.

For a rebuild, first supply the static maintenance limits or generate them from the outage records and matched plant inventory. The scripts [derive historical durations](preprocessing/derive_historical_plant_revisions_duration.py), [derive weekly national limits](preprocessing/derive_historical_plant_weekly_revisions_country.py) and [derive target-year durations](preprocessing/derive_tyndp_plant_revisions_duration.py) describe their source columns and outputs. Regionalisation copies the prepared static tables into the case.

## One case

Run from the repository root. The preparation and validation commands check the fleet by site, the block weights and the file hashes before the solver starts.

```sh
python run_paper.py ims --models k128 --years 2030 --prepare-inputs
python run_paper.py ims --models k128 --years 2030 --dry-run
python run_paper.py ims --models k128 --years 2030 --execute
```

The results are written below `results/paper128/2030/w17_w16/`. Each stage has a separate run directory with the effective settings in `run_config.json`. Schedule CSVs record maintenance by week. Dispatch CSVs use a scenario identifier that maps to the weather year and load block in `opf_load_block_scenarios.csv`. The cost launcher prints each matrix command as it runs.

## Preparing a 2025 schedule for the expansion chain

The original GTEP configurations take a completed single-snapshot ENS run as their 2025 predecessor. With the observed inputs prepared, the native pipeline can produce the two reference schedules.

```sh
python maintenance_model/run_maintenance_pipeline.py --network-reduction-variant res_ward --phases actual_opf --profiles w17_w16 --guards export_guard --models k128 k256 --run-tag reference2025
```

Use each resolution’s final GMS-then-TMS run directory as the 2025 maintenance source for GTEP. The directory must contain a feasible completed solution, the thermal fleet, thermal and transmission schedules, and the maintenance calendar. The coupled GTEP runner validates the 2030 handoff before advancing to 2040. See the [GTEP workflow](../network_disaggregation/planning/README.md).

Implementation details are given in the [solver module guide](docs/architecture.md), [method notes](docs/methods.md) and [figure guide](docs/paper_figures.md).
