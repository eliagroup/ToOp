# Quality benchmark

The quality benchmark answers two questions about a set of grids:

1. **Do strategies that improve in DC also improve in AC?** (the [DC/AC mismatch](glossary.md#dcac-mismatch))
2. **Does the AC stage pick the best strategies first?**

It runs import, DC optimization and AC validation on every grid, without Kafka. Unlike in production, *all* strategies that
the DC stage found get a full AC N-1 analysis, including those that are worse than the unsplit grid in DC.

The run times of the stages are recorded as well, but this is not a performance benchmark: the stages run one after another in
one process.

## Run it

```bash
uv sync --all-groups --all-extras
uv run python toop-engine-benchmark/quality_benchmark.py \
    --grid-dir grids \
    --importer-config toop-engine-benchmark/configs/complex_grid_importer.json \
    --optimizer-config toop-engine-benchmark/configs/complex_grid_optimizer.json \
    --output-dir results/first-run
```

The grid folder has one subfolder per grid, with the grid file (`.zip` for CGMES, `.xiidm` or `.uct`) and the N-1 definition:

```
grids/
├── 20260101T0030/
│   ├── grid.zip
│   └── input_nminus1_definition.json
└── 20260101T0130/
    └── ...
```

The DC optimization stops after `--max-epochs` epochs (20 by default), or after `runtime_seconds` of the configuration if
that comes first. Every run needs a new output folder. If a grid fails, the error is recorded, the other grids still run, and the exit code is 1.

The `complex_grid_*.json` configs belong to the example grid of the repository, which you can write with:

```python
from pathlib import Path

from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    create_complex_grid_nminus1_definition,
)
from toop_engine_interfaces.nminus1_definition import save_nminus1_definition

folder = Path("grids/complex_grid")
folder.mkdir(parents=True, exist_ok=True)
create_complex_grid_battery_hvdc_svc_3w_trafo(connect_line_out_of_service=True).save(folder / "grid.xiidm")
save_nminus1_definition(folder / "input_nminus1_definition.json", create_complex_grid_nminus1_definition())
```

## Configuration

The JSON files have the same fields as the commands that start the workers. Fields that are left out have their defaults.

| File | Fields | Model |
| --- | --- | --- |
| `--importer-config` | `importer_parameters`, `preprocess_parameters` | `StartPreprocessingCommand` |
| `--optimizer-config` | `dc_params`, `ac_params` | `StartOptimizationCommand` |

The benchmark sets the grid file, the N-1 definition and the data folder. Other files in `importer_parameters`, such as
`ignore_list_file`, are relative to the folder of the grid.

`ac_params` has a few fields without effect here, as nothing is stopped early:
`runtime_seconds`, `max_initial_wait_seconds` and `worst_k_contingency_processes`.

## Results

| File | Content |
| --- | --- |
| `summary.json` | The configuration, and per grid the metrics of each stage, the mismatch and the selection |
| `strategies.csv` | One row per strategy: the epoch it was found in, all DC and AC metrics, and the names and number of the elements it changes |
| `selection.csv` | One row per pick of the replayed selection |
| `mismatch.html` | Scatter plot of the DC against the AC improvement, with filters |
| `selection.html` | Share of the best AC improvement that is reached after each pick |

### Write the plots again

To get the current version of the plots for an earlier run, without running any stage:

```bash
uv run python toop-engine-benchmark/quality_benchmark.py --output-dir results/first-run --replot
```

Results of older versions do not contain what the strategies change. The command adds it to `strategies.csv` and keeps the
original as `strategies_before_replot.csv`. This needs the processed grids in `grids/`, so do it before `--clean-up`.

### Disk space

The processed grid and the loadflow results of a grid are removed as soon as its metrics are computed, also if the grid
failed. Only one grid at a time takes up space. The log shows how much was freed and how much is left. To inspect these
files, keep them in `grids/` with `--keep-grid-files`. Remove them later, or after an interrupted run, with:

```bash
uv run python toop-engine-benchmark/quality_benchmark.py --output-dir results/first-run --clean-up
```

This only removes the files in `grids/` that the benchmark created. The five result files stay.

Loading a grid also needs space in the temporary folder, usually `/tmp`. If that is a different, smaller disk, set `TMPDIR`
to a folder with more space.

### DC/AC mismatch

Both axes show the improvement over the unsplit grid in the fitness that the stage uses in production, positive is better:

- **DC:** the weighted sum of `target_metrics`, for example overload energy, critical branches and switching effort.
- **AC:** the N-1 overload current in A.

The units differ, so only the sign and the order can be compared, not the distance to a diagonal.

| | AC worse | AC better |
| --- | --- | --- |
| **DC better** | `dc_better_ac_worse`: DC was too optimistic | `dc_better_ac_better`: confirmed |
| **DC worse** | `dc_worse_ac_worse` | `dc_worse_ac_better`: missed, the DC stage never sends it |

`confirmed_ratio` is the share of the strategies that improve in DC which also improve in AC. `spearman` is the rank
correlation of the two improvements: 1 if DC and AC put the strategies in the same order. A strategy whose AC validation
failed counts as worse in AC. A strategy can improve in AC and still be rejected, `rejection_reason` tells why.

#### Filter the strategies

The sliders in `mismatch.html` set a maximum for what a strategy changes. They apply together and to all grids. The line
above each panel counts the strategies that are left, and how many of them are confirmed.

| Filter | Column in `strategies.csv` | Meaning |
| --- | --- | --- |
| Split substations | `n_split_substations` | Substations that are reconfigured |
| Disconnections | `n_disconnections` | Branches that are disconnected |
| Changed PSTs | `n_changed_psts` | PSTs with another tap than in the unsplit grid |
| PST tap steps | `pst_tap_steps` | Sum of the tap changes over all PSTs |
| Switching distance | `dc_switching_distance` | Electrical [switching distance](glossary.md#switching-distance) that the DC stage optimizes. Only if it is in `observed_metrics` |
| Switches operated | `n_switches_operated` | Breakers and disconnectors that change in a node-breaker grid to split the substations, without the disconnections |

Hover over a strategy to see the names of the substations, branches and PSTs it changes, and the AC N-1 overload current
before and after. A strategy whose AC validation failed is not plotted, but counted above the panel. It has no number of
switches operated, so it is left out as soon as that filter is used.

### Order of selection

The benchmark replays [`select_strategy`][toop_engine_topology_optimizer.ac.select_strategy.select_strategy] until every
strategy that improves in DC was picked. The selection is random, so it is replayed for `--selection-seeds` seeds, and with
both values of `lower_scores_are_better`. The AC stage sets it to `True`, which prefers strategies with a *low* DC fitness,
although a high one is better.

- `median_position_of_best_ac_strategy`: at which pick the best strategy in AC comes, the median over the seeds.
- `mean_best_share_after_picks`: how much of the best AC improvement is reached after 1, 5, 10, 20 and 50 picks.

In the replay all strategies are available from the start. In production they arrive while the DC stage is running, so the
order there also depends on the timing.
