# Deterministic generation and transmission expansion

The LP optimises the location and capacity of utility-scale PV, onshore and offshore wind, open- and combined-cycle gas plants and batteries under national capacity bands and European totals. Transmission reinforcements are available in 2040. The 2030 solution supplies the brownfield assets for 2040. Previous generator and transmission maintenance schedules constrain availability, alongside stochastic forced outages for thermal plants. Each target year uses a selected April–April residual-load stress year.

## Study settings and external inputs

Run the commands below from the repository root. The two study configurations are [k128](configs/cep_maintenance_paper_k128.yaml) and [k256](configs/cep_maintenance_paper_k256.yaml). Their shared assumptions are in [cep_maintenance_paper.yaml](configs/cep_maintenance_paper.yaml). GTEP uses 3-hour blocks on the 128-node grid (eight per day) and 24-hour blocks on the 256-node grid (one per day). Both configurations build hourly input and export time series.

| Variable or directory | Contents |
| --- | --- |
| `PAPER_FCUC_REPO` | Compatible external `fc-ruc-dcopf` checkout, including `src/fc_ruc_dcopf`, `scripts/validate_fcuc_inputs.py` and both `examples/fcuc_data_<year>_cep_128k.json` files. The default is `PAPER_DATA_ROOT/external/fc-ruc-dcopf`. The reader interface was checked with revision `7d69582841d9f17b1fdd06a868f82d629c9a6974`. |
| `PAPER_IMS_2025_K128`, `PAPER_IMS_2025_K256` | Exact completed 2025 maintenance run directories for the matching resolutions. Each must contain the native unit, maintenance schedule, calendar, metrics and AC/DC schedule exports. Default example locations are `PAPER_RESULTS_ROOT/paper<k>/2025/w17_w16/ims_2025`. |
| `PAPER_DATA_ROOT/inputs/paper` | Prepared spatial grid, asset and load tables. |
| `PAPER_DATA_ROOT/network` | Original plants, project status, raster profiles, line parameter templates, consolidated thermal parameters, inertia factors and national electrolyser and frequency-reserve inputs. |
| `PAPER_DATA_ROOT/planning/inputs` | PyPSA technology-data v0.13.3 cost tables and separate `paper128` and `paper256` input directories for time series, hydro units, selected weather and availability. |
| `PAPER_DATA_ROOT/raw/forced_outages` | Empirical forced-outage statistics for the thermal-availability stage. |
| `PAPER_RESULTS_ROOT/planning/paper<k>` | Exports, audit records and checkpoints under `2030/`, `2040/` and `chain/`. |

The production supervisor uses Windows process-job and memory APIs and a licensed Gurobi installation. Substitute the k256 config in every command for the second grid.

## Expansion and handoff

```sh
python run_paper.py gtep-inputs --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml
python run_paper.py gtep-weather --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml --years 2030
python run_paper.py gtep-outages --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml --copy-statistics --finalize-maintenance
python run_paper.py gtep --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml --check-only
python run_paper.py gtep --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml --execute
python run_paper.py couple --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml
python run_paper.py couple --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml --prepare
python run_paper.py couple --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml --execute
```

The coupled runner audits the completed 2030 expansion and stages the maintenance inputs. Its intermediate 2030 IMS minimises energy not served (ENS) using one peak block per week. The 2040 expansion uses the resulting maintenance schedules as fixed inputs. The runner exports the expanded 2040 system and runs its maintenance handoff. It writes audited inputs to `PAPER_DATA_ROOT/inputs/cep/paper<k>/<year>` and intermediate ENS schedules to `PAPER_RESULTS_ROOT/coupling`.

The six system-cost IMS cases use three load blocks per week. They take observed inputs for 2025 and fixed expansion results for 2030 and 2040. See the [repository workflow](../../README.md).
