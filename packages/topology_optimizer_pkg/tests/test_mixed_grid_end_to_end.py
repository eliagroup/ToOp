# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""End-to-end optimization of a grid that mixes node-breaker and bus-breaker voltage levels, CGMES-like and UCTE parts.

    complex node-breaker grid + LU bus-breaker UCTE grid (merged)
      -> import_grid_with_security_analysis with ImporterParameters (no data_type)
      -> load_grid -> DC worker loop (splits only) -> AC optimizer seeded with the DC topologies

The LU grid is designed so that the N-1 overloads of Nord-Mitte and Mitte-Stadt 1/2 are relieved by opening the coupler of
1MITTE1. The import must offer this split without adding switches to the grid.
"""

from dataclasses import dataclass
from pathlib import Path

import jax
import pypowsybl
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from pypowsybl.network import Network
from sqlmodel import Session, select
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    ImporterParameters,
    PreprocessParameters,
)
from toop_engine_interfaces.stored_action_set import ActionSet, load_action_set
from toop_engine_topology_optimizer.ac.optimizer import (
    initialize_optimization as initialize_ac_optimization,
)
from toop_engine_topology_optimizer.ac.optimizer import (
    process_fast_failing_results,
    process_remaining_results,
    run_fast_failing_epoch,
    run_remaining_epoch,
)
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology, convert_message_topo_to_db_topo, create_session
from toop_engine_topology_optimizer.benchmark.benchmark_utils import run_preprocessing
from toop_engine_topology_optimizer.dc.worker.optimizer import extract_topologies, run_epoch
from toop_engine_topology_optimizer.dc.worker.optimizer import initialize_optimization as initialize_dc_optimization
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACGAParameters, ACOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.commons import DescriptorDef, Framework, GridFile, OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.dc_params import (
    BatchedMEParameters,
    DCOptimizerParameters,
    LoadflowSolverParameters,
)
from toop_engine_topology_optimizer.interfaces.messages.results import Strategy, Topology

GRID_NAME = "mixed_grid"
MITTE_VOLTAGE_LEVEL_ID = "1MITTE1"
MITTE_COUPLER_ID = "1MITTE11 1MITTE12 1"
N_DC_EPOCHS = 50


@dataclass(frozen=True)
class MixedGridRun:
    """The artifacts of one import and optimization run of the mixed grid."""

    data_folder: Path
    source_switch_ids: frozenset[str]
    lu_voltage_level_ids: frozenset[str]
    action_set: ActionSet
    dc_initial_fitness: float
    dc_topologies: list[Topology]
    ac_topologies: list[ACOptimTopology]
    ac_unsplit_metrics: dict


def _action_voltage_level_ids(action_set: ActionSet, actions: list[int]) -> set[str]:
    """Return the voltage levels of the stations that the given action indices split."""
    return {action_set.local_actions[action].voltage_level_id for action in actions}


def _run_dc(data_folder: Path) -> tuple[float, list[Topology]]:
    """Run the DC worker loop with splits only; return the unsplit fitness and the published topologies."""
    jax.config.update("jax_enable_x64", True)
    dc_params = DCOptimizerParameters(
        loadflow_solver_config=LoadflowSolverParameters(max_num_splits=2, max_num_disconnections=0, batch_size=16),
        ga_config=BatchedMEParameters(
            iterations_per_epoch=10,
            enable_nodal_inj_optim=False,
            target_metrics=(("overload_energy_artificial_limit_n_1", 1.0),),
            observed_metrics=("overload_energy_artificial_limit_n_1", "split_subs", "switching_distance"),
            me_descriptors=(DescriptorDef(metric="split_subs", num_cells=3),),
        ),
    )
    optimizer_data, _, _ = initialize_dc_optimization(
        dc_params,
        "mixed_grid_dc",
        (PREPROCESSING_PATHS["static_information_file_path"],),
        DirFileSystem(str(data_folder)),
    )
    published: list[Topology] = []
    for _ in range(N_DC_EPOCHS):
        optimizer_data = run_epoch(optimizer_data)
        published.extend(extract_topologies(optimizer_data))
    return optimizer_data.initial_fitness, published


def _run_ac(data_folder: Path, dc_topologies: list[Topology], loadflow_folder: Path) -> tuple[list[ACOptimTopology], dict]:
    """Seed the AC optimizer with the DC topologies and run it until no candidate is left.

    Returns the AC topologies and the metrics of the unsplit grid.
    """
    optimization_id = "mixed_grid"
    session: Session = create_session()
    for dc_topology in dc_topologies:
        for db_topology in convert_message_topo_to_db_topo(
            message_strategy=Strategy(timesteps=[dc_topology]),
            optimization_id=optimization_id,
            optimizer_type=OptimizerType.DC,
        ):
            session.add(db_topology)
    session.commit()

    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            runtime_seconds=60,
            runner_processes=1,
            worst_k_runner_processes=1,
            contingency_processes=1,
            worst_k_contingency_processes=1,
            pull_prob=1.0,
            reconnect_prob=0.0,
            close_coupler_prob=0.0,
            seed=42,
            enable_ac_rejection=True,
            early_stop_validation=True,
            reject_overload_threshold=1.0,
            n_worst_contingencies=10,
        )
    )
    optimizer_data, _ = initialize_ac_optimization(
        params=params,
        session=session,
        optimization_id=optimization_id,
        grid_file=GridFile(framework=Framework.PYPOWSYBL, grid_folder=data_folder.name),
        loadflow_result_fs=DirFileSystem(str(loadflow_folder)),
        processed_gridfile_fs=DirFileSystem(str(data_folder.parent)),
    )

    sent_results: list[object] = []
    while True:
        fast_topologies, fast_results = run_fast_failing_epoch(optimizer_data=optimizer_data)
        if not fast_topologies:
            break
        survivors, early_results = process_fast_failing_results(
            optimizer_data=optimizer_data,
            topologies=fast_topologies,
            fast_failing_results=fast_results,
            epoch=1,
            send_result_fn=sent_results.append,
        )
        full_topologies, full_results = run_remaining_epoch(
            optimizer_data=optimizer_data, topologies=survivors, early_stage_results=early_results
        )
        process_remaining_results(
            optimizer_data=optimizer_data,
            topologies=full_topologies,
            full_results=full_results,
            epoch=1,
            send_result_fn=sent_results.append,
        )

    ac_rows = select(ACOptimTopology).where(ACOptimTopology.optimization_id == optimization_id)
    ac_rows = ac_rows.where(ACOptimTopology.optimizer_type == OptimizerType.AC)
    ac_topologies = list(session.exec(ac_rows.where(ACOptimTopology.unsplit == False)).all())  # noqa: E712
    unsplit = session.exec(ac_rows.where(ACOptimTopology.unsplit == True)).one()  # noqa: E712
    return ac_topologies, unsplit.metrics


@pytest.fixture(scope="module")
def mixed_grid_run(tmp_path_factory: pytest.TempPathFactory, _complex_grid_merged_with_lu_ucte: Network) -> MixedGridRun:
    """Import the mixed grid with LU as control (UCTE code "1"), view and N-1 area (ISO code), then run DC and AC."""
    base_path = tmp_path_factory.mktemp("mixed_grid_end_to_end")
    net = _complex_grid_merged_with_lu_ucte
    input_grid = base_path / "mixed_grid.xiidm"
    net.save(input_grid)
    substations = net.get_substations(attributes=["country"])
    voltage_levels = net.get_voltage_levels(attributes=["substation_id"])
    lu_voltage_level_ids = frozenset(
        voltage_levels.index[voltage_levels["substation_id"].map(substations["country"]) == "LU"]
    )

    data_folder = base_path / GRID_NAME
    importer_parameters = ImporterParameters(
        grid_model_file=input_grid,
        data_folder=data_folder,
        area_settings=AreaSettings(control_area=["1"], view_area=["LU"], nminus1_area=["LU"]),
    )
    run_preprocessing(
        importer_parameters=importer_parameters,
        data_folder=data_folder,
        preprocessing_parameters=PreprocessParameters(preprocess_bb_outages=False),
    )
    action_set = load_action_set(
        data_folder / PREPROCESSING_PATHS["action_set_file_path"],
        data_folder / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    dc_initial_fitness, dc_topologies = _run_dc(data_folder)
    split_dc_topologies = [topology for topology in dc_topologies if topology.actions]
    ac_topologies, ac_unsplit_metrics = _run_ac(data_folder, split_dc_topologies, base_path / "loadflows")
    return MixedGridRun(
        data_folder=data_folder,
        source_switch_ids=frozenset(net.get_switches().index),
        lu_voltage_level_ids=lu_voltage_level_ids,
        action_set=action_set,
        dc_initial_fitness=dc_initial_fitness,
        dc_topologies=dc_topologies,
        ac_topologies=ac_topologies,
        ac_unsplit_metrics=ac_unsplit_metrics,
    )


def test_mixed_grid_import_relevant_stations_are_lu_stations_when_lu_is_control_area(mixed_grid_run: MixedGridRun) -> None:
    """The node-breaker complex grid and the bus-breaker LU grid import together; only 1MITTE1 has a breaker in LU."""
    starting_voltage_level_ids = {bus_group.voltage_level_id for bus_group in mixed_grid_run.action_set.starting_bus_groups}

    assert starting_voltage_level_ids == {MITTE_VOLTAGE_LEVEL_ID}


def test_mixed_grid_import_adds_no_switch_when_importing(mixed_grid_run: MixedGridRun) -> None:
    """The processed grid only has switches that the source grid has."""
    processed_grid = pypowsybl.network.load(str(mixed_grid_run.data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]))

    assert set(processed_grid.get_switches().index) <= mixed_grid_run.source_switch_ids


def test_mixed_grid_action_set_has_coupler_and_reassignment_splits_at_1mitte1(mixed_grid_run: MixedGridRun) -> None:
    """1MITTE1 has the unsplit action and 10 splits that open the coupler, one of them with the assets where they are."""
    starting = next(
        bus_group
        for bus_group in mixed_grid_run.action_set.starting_bus_groups
        if bus_group.voltage_level_id == MITTE_VOLTAGE_LEVEL_ID
    )
    unsplit_action, *split_actions = [
        action for action in mixed_grid_run.action_set.local_actions if action.voltage_level_id == MITTE_VOLTAGE_LEVEL_ID
    ]
    # A split is the same with busbar A and busbar B swapped
    keeps_assets = [
        (action.branch_switching_table == starting.branch_switching_table).all()
        or (action.branch_switching_table[::-1] == starting.branch_switching_table).all()
        for action in split_actions
    ]

    assert {coupler.grid_model_id: coupler.open for coupler in unsplit_action.couplers} == {MITTE_COUPLER_ID: False}
    assert len(split_actions) == 10
    assert all(
        {coupler.grid_model_id: coupler.open for coupler in action.couplers} == {MITTE_COUPLER_ID: True}
        for action in split_actions
    )
    assert sum(keeps_assets) == 1


def test_dc_optimizer_finds_the_1mitte1_split_when_run_on_the_mixed_grid(mixed_grid_run: MixedGridRun) -> None:
    """DC publishes a topology with a 1MITTE1 split that is better than the unsplit grid."""
    action_set = mixed_grid_run.action_set
    mitte_actions = {
        index for index, action in enumerate(action_set.local_actions) if action.voltage_level_id == MITTE_VOLTAGE_LEVEL_ID
    }
    improving = [
        topology for topology in mixed_grid_run.dc_topologies if topology.metrics.fitness > mixed_grid_run.dc_initial_fitness
    ]

    assert any(mitte_actions & set(topology.actions) for topology in improving)
    assert all(
        _action_voltage_level_ids(action_set, topology.actions) <= mixed_grid_run.lu_voltage_level_ids
        for topology in mixed_grid_run.dc_topologies
    )


def test_ac_accepts_a_lu_split_that_reduces_the_n1_overload_when_seeded_from_dc(mixed_grid_run: MixedGridRun) -> None:
    """AC accepts a split in the LU (UCTE) area whose N-1 overload is below the unsplit one."""
    unsplit_overload = mixed_grid_run.ac_unsplit_metrics["overload_current_artificial_limit_n_1"]
    accepted_lu_splits = [
        topology
        for topology in mixed_grid_run.ac_topologies
        if topology.acceptance
        and topology.actions
        and _action_voltage_level_ids(mixed_grid_run.action_set, topology.actions) <= mixed_grid_run.lu_voltage_level_ids
    ]

    assert unsplit_overload > 0.0
    assert any(
        topology.metrics["overload_current_artificial_limit_n_1"] < unsplit_overload for topology in accepted_lu_splits
    ), f"No accepted LU split below the unsplit N-1 overload current {unsplit_overload}"
