# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import tempfile
from pathlib import Path

import pypowsybl
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_dc_solver.example_grids import (
    case30_with_psts_powsybl,
    case300_powsybl,
    node_breaker_folder_powsybl,
    parallel_switch_edge_cases_node_breaker_folder,
    save_nminus1_definition_from_masks,
)
from toop_engine_dc_solver.preprocess.convert_to_jax import convert_to_jax
from toop_engine_dc_solver.preprocess.powsybl.powsybl_backend import PowsyblBackend
from toop_engine_dc_solver.preprocess.preprocess import preprocess
from toop_engine_grid_helpers.powsybl.example_grids import (
    basic_node_breaker_network_powsybl,
    case14_matching_asset_topo_powsybl,
)
from toop_engine_grid_helpers.powsybl.powsybl_asset_topo import assert_station_in_network


def test_case300_powsybl() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        case300_powsybl(tmp)

        filesystem_dir_powsybl = DirFileSystem(str(tmp))
        powsybl_backend = PowsyblBackend(filesystem_dir_powsybl)

        assert len(powsybl_backend.net.get_buses()) == 300

        network_data = preprocess(powsybl_backend)
        static_information = convert_to_jax(network_data)

        assert static_information.n_sub_relevant > 0


def test_case30_with_psts_powsybl() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)
        case30_with_psts_powsybl(tmp_dir)

        filesystem_dir = DirFileSystem(str(tmp_dir))
        powsybl_backend = PowsyblBackend(filesystem_dir)
        assert powsybl_backend.get_phase_shift_mask().sum() == 2
        assert powsybl_backend.get_controllable_phase_shift_mask().sum() == 2


def test_case14_with_matching_asset_topo() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)
        case14_matching_asset_topo_powsybl(tmp_dir)
        save_nminus1_definition_from_masks(tmp_dir)

        filesystem_dir = DirFileSystem(str(tmp_dir))
        backend = PowsyblBackend(filesystem_dir)
        runtime_topology = backend.get_runtime_asset_topology()
        assert runtime_topology is not None

        # Check the asset topology
        for station in runtime_topology.bus_groups:
            assert_station_in_network(backend.net, station)


def test_basic_node_breaker_network_powsybl() -> None:
    net = basic_node_breaker_network_powsybl()
    pypowsybl.loadflow.run_dc(net)


def test_node_breaker_folder_powsybl() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)
        node_breaker_folder_powsybl(tmp_dir)
        filesystem_dir = DirFileSystem(str(tmp_dir))
        backend = PowsyblBackend(filesystem_dir)
        assert sum(backend.get_relevant_node_mask())
        network_data = preprocess(backend)
        assert sum(network_data.relevant_node_mask) > 0
        assert len(network_data.branch_action_set)


def test_parallel_switch_edge_cases_node_breaker_folder() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        network_data = parallel_switch_edge_cases_node_breaker_folder(Path(tmp_dir))

        assert network_data.relevant_node_mask.sum() == 4
        assert all(network_data.realised_stations)


def test_create_complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_path(
    _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_path: Path,
) -> None:
    tmp_dir = _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_path
    filesystem_dir = DirFileSystem(str(tmp_dir))
    backend = PowsyblBackend(filesystem_dir)
    assert sum(backend.get_relevant_node_mask())
    network_data = preprocess(backend)
    assert sum(network_data.relevant_node_mask) > 0
    assert len(network_data.branch_action_set)


def test_create_complex_grid_battery_hvdc_svc_3w_trafo_linear_1_1_data_path(
    _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_1_1_data_path: Path,
) -> None:
    tmp_dir = _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_1_1_data_path
    filesystem_dir = DirFileSystem(str(tmp_dir))
    backend = PowsyblBackend(filesystem_dir)
    assert sum(backend.get_relevant_node_mask())
    network_data = preprocess(backend)
    assert sum(network_data.relevant_node_mask) > 0
    assert len(network_data.branch_action_set)


def test_create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_1_data_path(
    _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_1_data_path: Path,
) -> None:
    tmp_dir = _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_1_data_path
    filesystem_dir = DirFileSystem(str(tmp_dir))
    backend = PowsyblBackend(filesystem_dir)
    assert sum(backend.get_relevant_node_mask())
    network_data = preprocess(backend)
    assert sum(network_data.relevant_node_mask) > 0
    assert len(network_data.branch_action_set)


def test_create_complex_grid_battery_hvdc_svc_3w_trafo(
    _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path: Path,
) -> None:
    tmp_dir = _create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path
    filesystem_dir = DirFileSystem(str(tmp_dir))
    backend = PowsyblBackend(filesystem_dir)
    assert sum(backend.get_relevant_node_mask())
    network_data = preprocess(backend)
    assert sum(network_data.relevant_node_mask) > 0
    assert len(network_data.branch_action_set)


def test_create_busbar_outage_always_articulation_data_path(
    _create_busbar_outage_always_articulation_data_path: Path,
) -> None:
    tmp_dir = _create_busbar_outage_always_articulation_data_path
    filesystem_dir = DirFileSystem(str(tmp_dir))
    backend = PowsyblBackend(filesystem_dir)
    assert sum(backend.get_relevant_node_mask())
    network_data = preprocess(backend)
    assert sum(network_data.relevant_node_mask) > 0
    assert len(network_data.branch_action_set)


def test_create_ucte_data_folder(create_ucte_data_path) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = create_ucte_data_path
        filesystem_dir = DirFileSystem(str(tmp_dir))
        backend = PowsyblBackend(filesystem_dir)
        assert sum(backend.get_relevant_node_mask())
        network_data = preprocess(backend)
        assert sum(network_data.relevant_node_mask) > 0
        assert len(network_data.branch_action_set)
