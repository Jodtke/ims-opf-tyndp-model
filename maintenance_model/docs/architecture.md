# IMS modules

The paper launcher binds each network and target year to its inputs and checks the derived files before passing the case to the matrix runners. The historical case and the future cases share the solver.

| Location | Role in the study |
| --- | --- |
| `run_paper_cost.py` and `model/cep_paper_inputs.py` | Verify the frozen fleet, derive representative operating blocks and prepare thermal dispatch costs |
| `model/prepare_actual_2025_opf_inputs.py` and `preprocessing/` | Prepare the observed fleet, resource profiles and outage statistics |
| `model/run_actual_2025_matrix.py` and `model/run_tyndp2024_matrix.py` | Select data and scenario calendars for each horizon |
| `model/matrix_common.py`, `matrix_parameters.py` and `matrix_execution.py` | Assemble solver settings, record run identities and pass schedules between stages |
| `model/network_build.py` and `model/preprocess_tyndp_opf.py` | Translate the reduced network, resource tables and time series into solver inputs |
| `model/simulated_annealing.py` and `solve_tyndp_opf_heuristic.py` | Generate and evaluate an initial maintenance schedule |
| `model/solver_model.py`, `solver_objectives.py` and `solver_dispatch.py` | Define the shared maintenance constraints, objective and weekly dispatch |
| `model/solver_benders.py` | Optimise generator maintenance with the transmission schedule fixed |
| `model/tms_local_search.py` | Improve transmission maintenance with the generator schedule fixed |
| `model/solver_outputs.py` and `solver_evaluation.py` | Export schedules and evaluate fixed plans |
| `visualisation/` | Read result tables and render the figures |

The national transport model, compact MIP and cycle-flow formulation are also used in comparison runs and small model tests. The paper cost launcher selects the angle-based nodal OPF. See the [methods](methods.md) for units and scenario weights.
