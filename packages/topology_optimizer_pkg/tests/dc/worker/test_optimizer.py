# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_interfaces.messages.preprocess.preprocess_results import DynamicInformationStats
from toop_engine_topology_optimizer.dc.worker.optimizer import (
    OptimizerData,
    convert_topologies_to_messages,
    extract_topologies,
    initialize_optimization,
    run_epoch,
)
from toop_engine_topology_optimizer.interfaces.messages.commands import StartOptimizationCommand
from toop_engine_topology_optimizer.interfaces.messages.commons import Framework, GridFile
from toop_engine_topology_optimizer.interfaces.messages.dc_params import BatchedMEParameters, DCOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.results import Strategy, Topology, TopologyPushResult


def test_extract_topologies(
    grid_folder: str,
) -> None:
    start_opt_command = StartOptimizationCommand(
        dc_params=DCOptimizerParameters(
            summary_frequency=1,
            check_command_frequency=1,
            ga_config=BatchedMEParameters(
                runtime_seconds=5,
            ),
        ),
        grid_files=[GridFile(framework=Framework.PYPOWSYBL, grid_folder="complex_grid")],
        optimization_id="test",
    )

    processed_gridfile_fs = DirFileSystem(str(grid_folder))
    optimizer_data, stats, initial_strategy = initialize_optimization(
        params=start_opt_command.dc_params,
        optimization_id="test123",
        static_information_files=tuple([gf.static_information_file for gf in start_opt_command.grid_files]),
        processed_gridfile_fs=processed_gridfile_fs,
    )

    assert isinstance(optimizer_data, OptimizerData)
    assert isinstance(stats[0], DynamicInformationStats)
    assert len(stats) == 1
    assert isinstance(initial_strategy, Strategy)

    optimizer_data = run_epoch(optimizer_data)
    topologies = extract_topologies(optimizer_data)
    assert topologies
    assert isinstance(topologies[0], Topology)

    messages = convert_topologies_to_messages(topologies, epoch=1)
    assert messages
    assert isinstance(messages[0], TopologyPushResult)
    assert isinstance(messages[0].strategy, Strategy)
    assert len(messages[0].strategy.timesteps) == 1

    assert extract_topologies(optimizer_data) == []
