# Paper figures

From the repository root, list or run the figure builders with the shared environment active.

```text
python run_paper.py figures --list
python run_paper.py figures
```

The figure builders read from the configured paper data and results roots and write PDFs and supporting tables under `results/figures/`. The paths below use the default roots `data/` and `results/`. A full build requires the completed study and the historical comparison data.

| Group | Inputs | Outputs below `results/figures/` |
| --- | --- | --- |
| `results` | Heuristic, Benders GMS and final local-search TMS exports in `results/paper{128,256}/<year>/w17_w16/` | Weekly and annual ENS, capacity availability, country thermal schedules (Greece, 2030) and corridor outages (Ireland, 2040) under `base_figures/`. The per-dataset source tables are under `actual2025/` and `tyndp2024/`. |
| `maintenance` | Model-effective `opf_thermal_groups.csv` and the AC/DC heuristic maintenance schedules for 2025 and 2030 | Duration by country, fuel and technology, and annual thermal and transmission maintenance effort for each network, under `base_figures/n128/` and `base_figures/n256/`. |
| `historical` | The result tables, hourly generation outage aggregates, installed generation capacity, transmission notices and asset register | Weekly historical comparisons under `base_figures/historical_maintenance_comparison/` and `base_figures/historical_transmission_maintenance/`. |
| `maps` | The 2040 k256 CEP maintenance snapshot in `data/inputs/cep/paper256/2040/`, including the grid, resource capacities, reference-load weights and metadata | Supply resources and reference load density under `topology/model_inputs/`. |
| `expansion` | Audited 2040 investment results in `results/planning/paper256/<year>/results/`, their certificates and matching maintenance snapshots | The k256 generation and transmission investments from 2030 to 2040 under `topology/expansion/`. |
| `schematics` | The model input grid and Voronoi regions in `data/inputs/paper/`, 2030 and 2040 k128 weather selections in `data/planning/inputs/paper128/`, k128 CEP snapshots, planning results and the per-dataset result tables | Grid reduction and allocation, the annealing warm start, weather-year selection, scenario weighting and the coupled workflow under `schematics/`. |

To rebuild selected groups, use e.g. `python run_paper.py figures --groups results historical`. The full build orders the result tables before their consumers. The two schematics below also work without study data.

```text
python maintenance_model/visualisation/build_sa_heuristic_figure.py
python maintenance_model/visualisation/build_grid_reduction_figures.py
```

## Study conventions

Both networks use the April-to-April calendar and the electricity export guard. The benchmark is the simulated-annealing schedule. In the figures, the manuscript label **MIP** identifies the final schedule after Benders generator maintenance and local-search transmission maintenance. Run discovery selects the paper's three-load-block, ERAA age-class, seed-1 results. Schedules, run metadata and the exported scenario-to-weather-year table determine each comparison.

The IMS objective combines dispatch cost and the cost of energy not served (ENS), priced at the value of lost load. The Benders GMS stage and the TMS local search both weight dispatch by weather-year probability and represented hours. To rank a proposed transmission outage move, the implementation re-evaluates the two affected weeks for every weather year across the peak, intermediate and low-load blocks.

The adequacy figures report shortage in the weekly peak snapshot used by each case. The builder selects block 1 using `opf_load_block_scenarios.csv` and groups the selected rows by weather year. For each week, expected ENS in GWh equals the weather-probability-weighted shortfall in MW multiplied by one hour and divided by 1,000. Each reported annual ENS value sums 52 sampled peak hours for one weather year. Weekly thermal availability uses installed capacity as its denominator. The transmission series uses full AC and DC ratings across the same network.

Colour scales use Crameri's Scientific colour maps via `cmcrameri`. Quantitative heatmaps use batlow or its reverse. Legends and colour bars give the units, direction and limits. Unordered series use the supplied batlowS sequence, with markers and line styles identifying the compared schedules. Regenerated figures can therefore differ visually from earlier manuscript exports.

## Additional data for comparisons and maps

- The historical thermal comparison reads country folders below `data/historical/generation/`. CSV filenames end in `_<fuel code>_<first year>_<last year>.csv`. The semicolon-separated tables contain `timestamp`, `sum_installed_capacity_mw` and `sum_outage_mw_planned`. Supply the ENTSO-E installed-capacity table `InstalledGenerationCapacityAggregated_14.1.A_r3/InstalledGenerationCapacityAggregated_14.1.A_r3.csv` under `data/external/ENTSOE/ftp_server/Raw/`. The standalone builder accepts `--historical-root` and `--installed-capacity`.
- Transmission comparison uses the monthly `UnavailabilityInTheTransmissionGrid_10.1.A_B_r3.1` files and the dated `TransmissionAssets_r3.1` register below the same ENTSO-E raw directory. For another archive location pass `--inputs` to `build_historical_transmission_profiles.py`. The seasonal comparison spans nine complete years, week 17 of 2016 through week 16 of 2025.
- Place the Natural Earth 1:50m land boundaries at `data/external/Natural Earth/50m_cultural/ne_50m_admin_0_countries.shp` with their sidecar files, or pass `--countries-shapefile` directly to the map builder. For a transferred study, retain the CEP audit JSON alongside the files under `results/planning/`. The expansion maps verify the audit checksum from the maintenance snapshot and the checksums of the investment files used for plotting.

