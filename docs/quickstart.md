# Quickstart

The ToOp repository contains a lot of functionality, which can be overwhelming if you look at it for the first time.
But you do not need to understand all of it to use the parts that matter to you.
If you would like to grasp the key concepts and data structures first, have a look at [Usage](./usage.md).
If ToOp is not installed yet, start with the [installation guide](./installation.md).

## A batched DC load flow in a few lines

Write the IEEE 57-bus test grid to a folder, preprocess it for the GPU solver and compute the flow on every branch:

```python
from pathlib import Path

import jax
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_dc_solver.example_grids import case57_data_powsybl
from toop_engine_dc_solver.preprocess.convert_to_jax import load_grid, run_initial_loadflow

jax.config.update("jax_enable_x64", True)

folder = Path("data/case57")
case57_data_powsybl(folder)  # write the example grid
stats, static_information, network_data = load_grid(DirFileSystem(str(folder)))

static_information, metrics = run_initial_loadflow(static_information)
print(static_information.dynamic_information.unsplit_flow.shape)  # (timesteps, branches) -> (1, 82)
```

## The whole pipeline: import, optimize, validate

The functions in `toop_engine_topology_optimizer.pipeline` take a grid file all the way to AC-validated topologies. On a
laptop CPU this takes about a minute:

```python
from pathlib import Path

from toop_engine_grid_helpers.powsybl.example_grids import create_complex_grid_battery_hvdc_svc_3w_trafo
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    PreprocessParameters,
)
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACGAParameters, ACOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.commons import DescriptorDef
from toop_engine_topology_optimizer.interfaces.messages.dc_params import (
    BatchedMEParameters,
    DCOptimizerParameters,
    LoadflowSolverParameters,
)
from toop_engine_topology_optimizer.pipeline import import_grid, search_dc, validate_ac

# 1. Write a small demo grid
source_dir = Path("data/demo")
work_dir = source_dir / "work"
source_dir.mkdir(parents=True, exist_ok=True)
create_complex_grid_battery_hvdc_svc_3w_trafo().save(source_dir / "grid.xiidm")

# 2. Import it and prepare everything the GPU needs
imported = import_grid(
    source_dir=source_dir,
    work_dir=work_dir,
    importer_parameters=CgmesImporterParameters(
        grid_model_file="grid.xiidm",
        data_folder="grid",
        area_settings=AreaSettings(cutoff_voltage=10, control_area=[""], view_area=[""], nminus1_area=[""]),
    ),
    preprocess_parameters=PreprocessParameters(),
)

# 3. Search for good topologies for ten seconds
dc_result = search_dc(
    work_dir,
    DCOptimizerParameters(
        ga_config=BatchedMEParameters(
            runtime_seconds=10,
            me_descriptors=(
                DescriptorDef(metric="split_subs", num_cells=3),
                DescriptorDef(metric="disconnected_branches", num_cells=3),
            ),
        ),
        loadflow_solver_config=LoadflowSolverParameters(max_num_splits=2, max_num_disconnections=2),
    ),
)

# 4. Check the three best topologies with a full AC contingency analysis
best_first = sorted((found.topology for found in dc_result.found), key=lambda topo: topo.metrics.fitness, reverse=True)
ac_params = ACOptimizerParameters(ga_config=ACGAParameters(runner_processes=1))
unsplit, scores = validate_ac(work_dir, ac_params, best_first[:3], imported.initial_loadflow)
print(f"N-1 overload current: {unsplit.fitness:.0f} A without changes")
print([f"{score.metrics.fitness:.0f} A" for score in scores])
```

Most workflows start like this, by turning a raw grid file into a processed grid folder. The importer creates the backend grid snapshot, masks, loadflow parameters and topology metadata; [`load_grid`][toop_engine_dc_solver.preprocess.load_grid] then adds `static_information.hdf5`, `action_set.json`, `action_set_diffs.hdf5` and the final `nminus1_definition.json` used by the solver and optimizer.

## Learn by example

The example notebooks explain every setting step by step and are the best place to continue:

| Notebook | What it shows |
| --- | --- |
| [`example1_dc_loadflow_example`](https://github.com/eliagroup/ToOp/blob/main/notebooks/example1_dc_loadflow_example.ipynb) | the DC load flow above, with more detail – a good first step |
| [`example2_small_grid_toop`](https://github.com/eliagroup/ToOp/blob/main/notebooks/example2_small_grid_toop.ipynb) | optimizing a small node-breaker grid and looking at the changed substation |
| [`example3_e2e_pipeline`](https://github.com/eliagroup/ToOp/blob/main/notebooks/example3_e2e_pipeline.ipynb) | the whole pipeline on any PyPowSyBl-compatible grid file of your choice |
| [`example4_data_contracts`](https://github.com/eliagroup/ToOp/blob/main/notebooks/example4_data_contracts.ipynb) | the same journey with the packages called directly, so every hand-over is visible |
| [`example5_e2e_ac_validation`](https://github.com/eliagroup/ToOp/blob/main/notebooks/example5_e2e_ac_validation.ipynb) | the whole pipeline called by hand, AC-validated end to end |

To see how the stages fit together, take the interactive tour:

[▶ Take the interactive tour](tour/index.html){ .md-button .md-button--primary }
