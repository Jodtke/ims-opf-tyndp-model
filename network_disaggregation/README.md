# European network preparation

The paper uses RES-Ward reductions of the 2025, 2030 and 2040 grids with variable budgets of 128 and 256 AC nodes. Each grid retains the independent synchronous areas, island nodes and DC terminals. National TYNDP 2024 National Trends quantities are allocated to the reduced buses. The 2025 reference case uses observed inventories and ENTSO-E time series.

## Source data

The paths below are relative to `PAPER_DATA_ROOT`, which defaults to the repository's `data` directory. Files that supply observations, geographical inputs and national scenario totals must be obtained separately.

| Location | Required material |
| --- | --- |
| `network/grid/sources/xiong2025_v07/` | Source buses, lines, links, transformers, converters and `plants_with_bus.csv` with plant locations |
| `network/grid/tyndp2020_nt_transmission_projects/` | TYNDP National Trends line and link additions, upgrades and project status |
| `network/datashapes/`, `network/country_reductions.csv` | National and offshore boundaries, NUTS3 population and GDP proxies, country aggregation |
| `network/renewables/atlite_copy/corine_luisa_wdpa_onoff_acdc/` | Hourly PV and onshore/offshore wind grid-cell profiles, potential and masks for 1982–2016 |
| `cutouts/`, `external/` | ERA5 cutouts, geospatial masks, JRC/PPM, PECD workbooks and ENTSO-E sources used to rebuild derived inputs |
| `raw/`, `hydro/`, `thermal/`, `residual_load/` | National source tables, processed scenario inputs and weekly peak timestamps |
| `inputs/paper/` | Static IMS inputs including revision-duration tables and historical profiles for the observed system |

The raster configuration records exclusion masks, offshore depth limits, eligible technologies and weather years. The hydro preprocessing, NUTS3 proxy, thermal parameter and renewable-source utilities in the corresponding domain folders prepare derived inputs from those sources.

## Rebuild the reduced networks and nodal inputs

Run these commands from `network_disaggregation/`. The grid suite writes six concrete configurations to `PAPER_RESULTS_ROOT/preparation/grid`. Its preflight reports missing inputs for each case. The allocation generator writes 32 concrete configurations from seven domain templates to `PAPER_RESULTS_ROOT/preparation/configs`.

```sh
python -m grid.build_country_load_mean_2025
python -m grid.grid_reduction suite --check
python -m grid.grid_reduction suite --execute
python -m grid.diagnose_tyndp2020_integration --target-year 2030
python -m grid.diagnose_tyndp2020_integration --target-year 2040
python renewables/prepare_tyndp2024_country_res.py --target-year 2030 --rebuild-load-peaks
python renewables/prepare_tyndp2024_country_res.py --target-year 2040 --rebuild-load-peaks
python -m grid.pipeline_config
python -m grid.run_requested_pipeline --actual-observed-spatial-basis --common-system-peak-hours --dry-run
python -m grid.run_requested_pipeline --actual-observed-spatial-basis --common-system-peak-hours
```

The source network is written once per year to `network/grid/raw/<year>`. Nodal load, renewables, hydro, DSR, batteries, plant inventories and transmission tables are grouped by year and exact network case in `inputs/paper/`. The runner archives existing case outputs before rebuilding and records completed stages in its run directory. When rebuilding from a separate historical hydro/other-resource profile archive, pass its location through `--actual-profile-source-root`. Reduced weather-year weights use the April–April calendar and seven representative scenarios.

For the deterministic GTEP, the nodal allocations must also be converted to hourly series and equivalent hydro units for each grid. The following stage uses the same network identity for both products. See the [GTEP workflow](planning/README.md).
