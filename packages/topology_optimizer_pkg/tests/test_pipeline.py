# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import pytest
from toop_engine_dc_solver.jax.inputs import load_static_information
from toop_engine_grid_helpers.powsybl.example_grids import basic_node_breaker_network_powsybl
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    PreprocessParameters,
)
from toop_engine_interfaces.messages.preprocess.preprocess_results import PreprocessingSuccessResult
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACGAParameters, ACOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.commons import DescriptorDef
from toop_engine_topology_optimizer.interfaces.messages.dc_params import (
    BatchedMEParameters,
    DCOptimizerParameters,
    LoadflowSolverParameters,
)
from toop_engine_topology_optimizer.interfaces.messages.results import Metrics, Topology
from toop_engine_topology_optimizer.pipeline import GRID_FILE, import_grid, search_dc, validate_ac

IMPORTER_PARAMETERS = CgmesImporterParameters(
    grid_model_file="grid.xiidm",
    data_folder="overwritten",
    area_settings=AreaSettings(cutoff_voltage=10, control_area=[""], view_area=[""], nminus1_area=[""]),
)


def save_grid_with_busbar_outage_overload(folder: Path) -> None:
    """Save a grid where L2 is overloaded when the second busbar in VL2 is outaged."""
    net = basic_node_breaker_network_powsybl()
    for switch in ("load1_DISCONNECTOR_18_1", "L71_DISCONNECTOR_10_0"):
        net.close_switch(switch)
    for switch in ("load1_DISCONNECTOR_18_0", "L71_DISCONNECTOR_10_1"):
        net.open_switch(switch)
    net.save(folder / "grid.xiidm")


@pytest.fixture(scope="module")
def imported_grid(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, PreprocessingSuccessResult]:
    """The work directory and the import result of a small grid with preprocessed busbar outages."""
    work_dir = tmp_path_factory.mktemp("pipeline")
    save_grid_with_busbar_outage_overload(work_dir)
    result = import_grid(
        source_dir=work_dir,
        work_dir=work_dir,
        importer_parameters=IMPORTER_PARAMETERS,
        preprocess_parameters=PreprocessParameters(action_set_clip=2**10, preprocess_bb_outages=True),
    )
    return work_dir, result


def test_search_dc_finds_improvement_when_busbar_outages_are_imported(
    imported_grid: tuple[Path, PreprocessingSuccessResult],
) -> None:
    work_dir, _ = imported_grid
    dynamic_information = load_static_information(
        work_dir / "processed" / GRID_FILE.static_information_file
    ).dynamic_information
    assert (
        dynamic_information.action_set.rel_bb_outage_data is not None
        or dynamic_information.non_rel_bb_outage_data is not None
        or dynamic_information.bb_outage_baseline_analysis is not None
    )

    result = search_dc(
        work_dir,
        DCOptimizerParameters(
            loadflow_solver_config=LoadflowSolverParameters(distributed=False),
            ga_config=BatchedMEParameters(
                runtime_seconds=3,
                enable_bb_outage=True,
                bb_outage_as_nminus1=True,
                n_worst_contingencies=min(20, int(dynamic_information.n_nminus1_cases)),
                target_metrics=(("overload_energy_artificial_limit_n_1", 1.0),),
                me_descriptors=(DescriptorDef(metric="split_subs", num_cells=5),),
                observed_metrics=("overload_energy_artificial_limit_n_1", "split_subs"),
            ),
        ),
    )

    overload = "overload_energy_artificial_limit_n_1"
    assert result.n_epochs >= 1
    assert result.unsplit.extra_scores[overload] > 0
    best = max((found.topology.metrics for found in result.found), key=lambda metrics: metrics.fitness)
    assert best.fitness > result.unsplit.fitness
    assert best.extra_scores[overload] < result.unsplit.extra_scores[overload]


def test_search_dc_stops_after_max_epochs_when_runtime_is_left(
    imported_grid: tuple[Path, PreprocessingSuccessResult],
) -> None:
    params = DCOptimizerParameters(
        loadflow_solver_config=LoadflowSolverParameters(distributed=False),
        ga_config=BatchedMEParameters(
            runtime_seconds=300,
            iterations_per_epoch=1,
            n_worst_contingencies=2,
            me_descriptors=(DescriptorDef(metric="split_subs", num_cells=5),),
        ),
    )

    assert search_dc(imported_grid[0], params, max_epochs=2).n_epochs == 2


def test_validate_ac_scores_every_topology_in_order_when_there_are_more_than_one_chunk(
    imported_grid: tuple[Path, PreprocessingSuccessResult],
) -> None:
    work_dir, imported = imported_grid
    unchanged, worse, better = (
        Topology(actions=actions, disconnections=[], pst_setpoints=None, metrics=Metrics(fitness=0.0, extra_scores={}))
        for actions in ([], [1], [2])
    )

    unsplit, scores = validate_ac(
        work_dir,
        ACOptimizerParameters(ga_config=ACGAParameters(runner_processes=1)),
        [unchanged, worse, better, worse, better],
        imported.initial_loadflow,
    )

    assert unsplit.fitness == pytest.approx(189.68, abs=0.01)
    assert [score.metrics.fitness for score in scores] == pytest.approx([189.68, 336.99, 168.49, 336.99, 168.49], abs=0.01)
    rejections = [score.rejection_reason and score.rejection_reason.criterion for score in scores]
    assert rejections == ["overload-current", "overload-current", None, "overload-current", None]


def test_import_grid_raises_when_overload_is_below_threshold(tmp_path: Path) -> None:
    save_grid_with_busbar_outage_overload(tmp_path)

    with pytest.raises(ValueError, match="nothing to optimize"):
        import_grid(
            source_dir=tmp_path,
            work_dir=tmp_path,
            importer_parameters=IMPORTER_PARAMETERS,
            preprocess_parameters=PreprocessParameters(minimum_initial_ac_overload_current=1e9),
        )
