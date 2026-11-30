# Generation and transmission expansion planning with integrated maintenance scheduling

Research code for *Integrated Generation and Transmission Maintenance Scheduling for Nodal Capacity Expansion Planning*. The study uses two reduced European grids (128 and 256 buses), an observed 2025 base case and TYNDP 2024 National Trends scenarios for 2030 and 2040.

The network workflow allocates demand, generation and storage to buses. The generation and transmission expansion planning model (GTEP) selects capacity additions for 2030 and 2040. It uses three-hour blocks on the 128-bus grid and 24-hour blocks on the 256-bus grid.

The integrated maintenance scheduling model (IMS) minimises expected system operating cost on each grid. The objective includes dispatch costs and a penalty for energy not served (ENS) at the value of lost load. Simulated annealing provides an initial maintenance schedule. Benders decomposition then optimises generator maintenance with transmission outages fixed. Finally, a local search reschedules transmission outages with generator maintenance fixed. It evaluates each candidate move across all three weekly load blocks, weighted by weather-year probabilities and the hours each block represents.

## Set up the environment

Run the following commands from the repository root.

```sh
conda env create -f environment.yaml
conda activate gtep-ims
python run_paper.py --help
```

The manuscript reports Python 3.11.15 and gurobipy 13.0.3. The optimisation requires a Gurobi licence supporting the model size. The supervised GTEP production run uses Windows Job Objects. For GTEP, supply a separate `fc-ruc-dcopf` checkout with the shared input reader, validation script and example schemas. The reader interface was checked with revision `7d69582841d9f17b1fdd06a868f82d629c9a6974`.

## Run the synthetic example

The example builds a fictional multi-region grid, solves generation and transmission expansion planning, and passes the resulting capacities to integrated maintenance scheduling. The default case has 128 AC buses. The optimisation uses Gurobi. You can generate the inputs locally or download the [six pre-expansion networks for 2025, 2030 and 2040](examples/synthetic_grid/data/README.md).

```sh
python run_paper.py example
python run_paper.py example --nodes 256 --year 2040 --grid-only
```

Use `--variant both` to compare fixed and expandable transmission on identical inputs. The [example guide](examples/synthetic_grid/README.md) describes the time samples, outputs and differences from the six European paper cases.

## Locate the study data

The two roots default to `data/` and `results/` beside this README. Set them once before starting a workflow if the files live elsewhere. Relative values are resolved against the repository root. For example, in PowerShell:

```powershell
$env:PAPER_DATA_ROOT = 'path/to/study-data'
$env:PAPER_RESULTS_ROOT = 'path/to/study-results'
$env:PAPER_FCUC_REPO = 'path/to/fc-ruc-dcopf'
```

| Location | Contents |
| --- | --- |
| `data/raw/`, `data/prices/`, `data/external/`, `data/cutouts/` | Source tables, ENTSO-E observations, TYNDP and ERAA inputs, and weather cutouts |
| `data/network/` | Common network, spatial and operating data used in regionalisation and expansion planning |
| `data/inputs/paper/` | Prepared 2025 inputs and the regionalised source cases |
| `data/planning/inputs/paper128/`, `paper256/` | Grid-specific GTEP input stores and availability profiles |
| `results/planning/<family>/<year>/` | GTEP results, investment tables, hourly exports and run records |
| `data/inputs/cep/<family>/<year>/` | Certified expansion snapshots and derived IMS operating blocks |
| `results/<family>/<year>/w17_w16/` | IMS schedules, dispatch tables and run configurations |
| `results/figures/` | Figures and underlying summary tables |

`<family>` is `paper128` or `paper256`. The original input datasets, solved cases and run manifests are separate research artifacts. The submission identifies the corresponding author as the contact for study data.

## Run the study

**Inspect the configuration without study data.** These commands generate allocation YAMLs, describe the coupled stages and list the figure builders. They can be used to check a fresh checkout.

```sh
python run_paper.py configs
python run_paper.py couple --config network_disaggregation/planning/configs/cep_maintenance_paper_k128.yaml
python run_paper.py figures --list
```

**Rebuild the network and expansion cases.** Use `grid` to prepare the reduced grids, then `regionalise` to construct their nodal inputs. Each GTEP configuration needs the preceding 2025 maintenance run. Set `PAPER_IMS_2025_K128` and `PAPER_IMS_2025_K256` to the respective completed run directories. Run the 2030 GTEP for each resolution, then use `couple` with the same configuration for the audited 2030 maintenance handoff, 2040 expansion and maintenance export. Data preparation, commands and restart prerequisites are described in the [network workflow](network_disaggregation/README.md) and [GTEP workflow](network_disaggregation/planning/README.md).

**Run the cost study on fixed expansion results.** Start here when the observed inputs, certified expansion snapshots and associated hourly stores are already available. Preparation writes the load blocks and priced thermal fleet. The dry run validates file hashes and exercises the case commands. Execution writes schedules and dispatch results.

```sh
python run_paper.py ims --prepare-inputs
python run_paper.py ims --dry-run
python run_paper.py ims --execute
python run_paper.py figures
```

Append `--models k128 --years 2030` to an IMS command to select one case. Future cases also use observed hydro data. See the [IMS inputs and outputs](maintenance_model/README.md) and [figure guide](maintenance_model/docs/paper_figures.md).

## Provenance of the fixed expansion cases

The archived expansion chain uses maintenance schedules from an earlier single-snapshot run that minimised ENS. The `couple` stage reproduces that handoff. The `ims` stage takes the resulting investments as fixed inputs and runs the system-cost study for all six cases.

## Tests

```sh
python -m pytest -q
```

The tests cover network allocation, investment carry-over, schedule transfers, dispatch equations, load-block weighting and figures. Small optimisation tests use Gurobi. Method references appear in the [IMS method notes](maintenance_model/docs/methods.md) and [bibliography](maintenance_model/references.bib).
