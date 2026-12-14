# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0


import numpy as np
import pandas as pd
import pypowsybl
import pytest
from toop_engine_dc_solver.postprocess.apply_asset_topo_powsybl import (
    _get_bus_group_bus_and_voltage_level_id,
    apply_bus_group,
    apply_bus_group_bus_branch,
    apply_node_breaker_bus_groups,
    apply_single_branch_bus_group,
    apply_single_injection_bus_group,
    apply_topology_bus_branch_bus_groups,
    find_branch,
    find_injection,
    get_changing_switches_from_bus_groups,
)
from toop_engine_grid_helpers.asset_topology_helpers import accumulate_diffs
from toop_engine_grid_helpers.powsybl.example_grids import basic_node_breaker_network_powsybl
from toop_engine_interfaces.asset_topology.runtime_topology import RuntimeAssetTopology, RuntimeBusGroup
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS


def build_test_topology(stations: list[RuntimeBusGroup]) -> RuntimeAssetTopology:
    """Return the runtime topology used by the postprocessing tests."""
    return RuntimeAssetTopology(bus_groups=stations)


def test_find_asset(case14_data_with_asset_topo) -> None:
    """Verify branch and injection lookup against the current powsybl station view."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups
    net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    station = topology_stations[0]
    bus_id, vl_id = _get_bus_group_bus_and_voltage_level_id(net, station)

    for asset_connection in station.branch_connections:
        elem = asset_connection.asset
        connected, direction, bus_breaker_id = find_branch(
            net=net, elem_id=elem.grid_model_id, voltage_level_id=vl_id, bus_id=bus_id
        )
        assert connected
        brh = net.get_branches(all_attributes=True).loc[elem.grid_model_id]
        if direction:
            assert brh["bus1_id"] == bus_id
            assert brh["bus_breaker_bus1_id"] == bus_breaker_id
        else:
            assert brh["bus2_id"] == bus_id
            assert brh["bus_breaker_bus2_id"] == bus_breaker_id

    for asset_connection in station.injection_connections:
        elem = asset_connection.asset
        connected, bus_breaker_id = find_injection(net=net, elem_id=elem.grid_model_id, voltage_level_id=vl_id)
        assert connected
        inj = net.get_injections(all_attributes=True).loc[elem.grid_model_id]
        assert inj["bus_id"] == bus_id
        assert inj["bus_breaker_bus_id"] == bus_breaker_id

    for elem in [asset_connection.asset for asset_connection in topology_stations[10].branch_connections]:
        with pytest.raises(ValueError, match=f"Branch {elem.grid_model_id} not found in the station"):
            find_branch(
                net=net,
                elem_id=elem.grid_model_id,
                voltage_level_id=vl_id,
                bus_id=bus_id,
            )

    for elem in [asset_connection.asset for asset_connection in topology_stations[10].injection_connections]:
        with pytest.raises(ValueError, match=f"Element {elem.grid_model_id} not found in the station."):
            find_injection(
                net=net,
                elem_id=elem.grid_model_id,
                voltage_level_id=vl_id,
            )


def test_apply_single_asset_bus_branch_reassign(case14_data_with_asset_topo) -> None:
    """Verify single-asset reassignment updates for branch and injection assets."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups

    base_station = topology_stations[0]
    for asset_index in range(len(base_station.branch_connections)):
        net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
        station = base_station.model_copy(deep=True)
        assert len(station.busbars) == 2
        current_state = station.branch_switching_table[:, asset_index]
        station.branch_switching_table[:, asset_index] = ~current_state
        disconnections, reassignments = apply_single_branch_bus_group(
            net=net,
            station=station,
        )
        assert disconnections == []
        assert len(reassignments) == 2
        for re_asset_index, bus_id, connected in reassignments:
            assert re_asset_index == asset_index
            assert connected == station.branch_switching_table[bus_id, asset_index]

        new_bus = [
            bus
            for (bus, switching) in zip(
                station.busbars, station.branch_switching_table[:, asset_index].tolist(), strict=True
            )
            if switching
        ]
        assert len(new_bus) == 1
        new_bus = new_bus[0]
        asset = station.branch_connections[asset_index].asset
        brh = net.get_branches(all_attributes=True).loc[asset.grid_model_id]
        assert brh["bus_breaker_bus1_id"] == new_bus.grid_model_id or brh["bus_breaker_bus2_id"] == new_bus.grid_model_id

    for asset_index in range(len(base_station.injection_connections)):
        net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
        station = base_station.model_copy(deep=True)
        assert len(station.busbars) == 2
        current_state = station.injection_switching_table[:, asset_index]
        station.injection_switching_table[:, asset_index] = ~current_state
        disconnections, reassignments = apply_single_injection_bus_group(
            net=net,
            station=station,
        )
        assert disconnections == []
        assert len(reassignments) == 2
        for re_asset_index, bus_id, connected in reassignments:
            assert re_asset_index == asset_index
            assert connected == station.injection_switching_table[bus_id, asset_index]

        new_bus = [
            bus
            for (bus, switching) in zip(
                station.busbars, station.injection_switching_table[:, asset_index].tolist(), strict=True
            )
            if switching
        ]
        assert len(new_bus) == 1
        new_bus = new_bus[0]
        asset = station.injection_connections[asset_index].asset
        inj = net.get_injections(all_attributes=True).loc[asset.grid_model_id]
        assert inj["bus_breaker_bus_id"] == new_bus.grid_model_id


def test_apply_single_asset_bus_branch_disconnect(case14_data_with_asset_topo) -> None:
    """Verify that disconnecting one branch asset updates the network state."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups

    base_station = topology_stations[0]
    for asset_index in range(len(base_station.branch_connections)):
        net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
        station = base_station.model_copy(deep=True)
        # Disconnect the first asset
        assert len(station.busbars) == 2
        station.branch_switching_table[:, asset_index] = False
        disconnections, reassignments = apply_single_branch_bus_group(
            net=net,
            station=station,
        )
        assert disconnections == [asset_index]
        assert len(reassignments) == 0

        asset = station.branch_connections[asset_index].asset
        brh = net.get_branches(all_attributes=True).loc[asset.grid_model_id]
        assert not brh["connected1"] and not brh["connected2"]


def test_apply_single_asset_bus_injection_disconnect(case14_data_with_asset_topo) -> None:
    """Verify that disconnecting one injection asset updates the network state."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups

    base_station = topology_stations[0]
    for asset_index in range(len(base_station.injection_connections)):
        net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
        station = base_station.model_copy(deep=True)
        assert len(station.busbars) == 2
        station.injection_switching_table[:, asset_index] = False
        disconnections, reassignments = apply_single_injection_bus_group(
            net=net,
            station=station,
        )
        assert disconnections == [asset_index]
        assert len(reassignments) == 0

        asset = station.injection_connections[asset_index].asset
        inj = net.get_injections(all_attributes=True).loc[asset.grid_model_id]
        assert not inj["connected"]


def test_apply_single_asset_bus_branch_nothing(case14_data_with_asset_topo) -> None:
    """Verify that unchanged switching tables produce no diffs."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups
    net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    base_station = topology_stations[0]
    branch_disconnections, branch_reassignments = apply_single_branch_bus_group(
        net=net,
        station=base_station,
    )
    assert branch_disconnections == []
    assert branch_reassignments == []

    injection_disconnections, injection_reassignments = apply_single_injection_bus_group(
        net=net,
        station=base_station,
    )
    assert injection_disconnections == []
    assert injection_reassignments == []


def test_apply_bus_group_bus_branch_reassign(case14_data_with_asset_topo) -> None:
    """Verify station-level bus-branch application for no-op and reassignment cases."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups
    net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    # Try do nothing
    station = topology_stations[0].model_copy(deep=True)
    realized_station = apply_bus_group_bus_branch(
        net=net,
        station=station,
    )
    assert len(realized_station.coupler_diff) == 0
    assert len(realized_station.branch_reassignment_diff) == 0
    assert len(realized_station.injection_reassignment_diff) == 0
    assert len(realized_station.branch_disconnection_diff) == 0
    assert len(realized_station.injection_disconnection_diff) == 0

    realized_station_2 = apply_bus_group(net=net, station=topology_stations[0])
    assert realized_station_2 == realized_station

    # Try with disconnections and reassignments
    assert np.array_equal(
        np.concatenate([station.branch_switching_table, station.injection_switching_table], axis=1),
        np.array([[True, True, True], [False, False, False]]),
    )

    target_switching_table = np.array([[True, False, False], [False, True, False]])
    station = station.model_copy(
        update={
            "branch_switching_table": target_switching_table[:, : len(station.branch_connections)],
            "injection_switching_table": target_switching_table[:, len(station.branch_connections) :],
            "branch_connectivity": target_switching_table[:, : len(station.branch_connections)],
            "injection_connectivity": target_switching_table[:, len(station.branch_connections) :],
        }
    )
    realized_station = apply_bus_group_bus_branch(
        net=net,
        station=station,
    )
    assert len(realized_station.coupler_diff) == 0
    assert len(realized_station.branch_reassignment_diff) + len(realized_station.injection_reassignment_diff) == 2
    assert len(realized_station.branch_disconnection_diff) + len(realized_station.injection_disconnection_diff) == 1


def test_apply_bus_group_bus_branch_coupler(case14_data_with_asset_topo) -> None:
    """Verify station-level application when a coupler state changes."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups
    net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    target_branch_switching = np.array([[True, False], [False, True]])
    target_injection_switching = np.array([[True], [False]])
    station = topology_stations[0].model_copy(
        deep=True,
        update={
            "branch_switching_table": target_branch_switching,
            "injection_switching_table": target_injection_switching,
            "branch_connectivity": target_branch_switching,
            "injection_connectivity": target_injection_switching,
            "couplers": [topology_stations[0].couplers[0].model_copy(update={"open": True})],
        },
    )

    realized_station = apply_bus_group_bus_branch(
        net=net,
        station=station,
    )
    assert len(realized_station.coupler_diff) == 1
    assert realized_station.coupler_diff[0] == station.couplers[0]
    assert len(realized_station.branch_reassignment_diff) + len(realized_station.injection_reassignment_diff) == 2
    assert len(realized_station.branch_disconnection_diff) + len(realized_station.injection_disconnection_diff) == 0


def test_apply_node_breaker_topology(basic_node_breaker_topology) -> None:
    """Verify direct node-breaker switch application from runtime stations."""
    net = basic_node_breaker_network_powsybl()
    stations = basic_node_breaker_topology

    switch_update_df = apply_node_breaker_bus_groups(net, stations)
    assert isinstance(switch_update_df, pd.DataFrame)

    sw = net.get_switches()
    # busbar coupler open
    assert sw.loc["VL4_BREAKER", "open"]
    # switched line L4
    assert sw.loc["L42_DISCONNECTOR_3_0", "open"]
    assert not sw.loc["L42_DISCONNECTOR_3_1", "open"]
    assert not sw.loc["L42_BREAKER", "open"]
    # line not switched L5, diff was as same as the current state
    assert sw.loc["L52_DISCONNECTOR_5_0", "open"]
    assert not sw.loc["L52_DISCONNECTOR_5_1", "open"]
    assert not sw.loc["L52_BREAKER", "open"]
    # line disconnected L8 -> disconnector stay, breaker open
    assert not sw.loc["L82_DISCONNECTOR_7_0", "open"]
    assert sw.loc["L82_DISCONNECTOR_7_1", "open"]
    assert sw.loc["L82_BREAKER", "open"]

    net = basic_node_breaker_network_powsybl()
    switch_update_df_2 = apply_bus_group(net, stations[0])
    assert isinstance(switch_update_df_2, pd.DataFrame)
    assert switch_update_df_2.isin(switch_update_df).all().all()

    net = basic_node_breaker_network_powsybl()
    direct_switch_update_df = get_changing_switches_from_bus_groups(network=net, bus_groups=stations)
    assert direct_switch_update_df.reset_index(drop=True).equals(switch_update_df.reset_index(drop=True))


def test_apply_topology_bus_branch_do_nothing(case14_data_with_asset_topo) -> None:
    """Verify that applying unchanged bus-branch stations yields an empty diff."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups
    net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    # Try do nothing
    applied_stations = apply_topology_bus_branch_bus_groups(net=net, stations=topology_stations)
    (
        coupler_diff,
        branch_reassignment_diff,
        injection_reassignment_diff,
        branch_disconnection_diff,
        injection_disconnection_diff,
    ) = accumulate_diffs(applied_stations)
    assert [applied.bus_group for applied in applied_stations] == topology_stations
    assert len(coupler_diff) == 0
    assert len(branch_reassignment_diff) == 0
    assert len(injection_reassignment_diff) == 0
    assert len(branch_disconnection_diff) == 0
    assert len(injection_disconnection_diff) == 0


def test_apply_topology_bus_branch_reassign(case14_data_with_asset_topo) -> None:
    """Verify that randomized bus-branch actions produce reassignments and disconnections."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    topology_stations = runtime_topology.bus_groups
    net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    np.random.seed(0)

    # Try with disconnections and reassignments
    # Just randomize the switching tables, we'll have both disconnections and reassignments then
    stations = []
    for station in topology_stations:
        branch_switching_table = np.random.randint(0, 2, size=station.branch_switching_table.shape, dtype=bool)
        injection_switching_table = np.random.randint(0, 2, size=station.injection_switching_table.shape, dtype=bool)
        stations.append(
            station.model_copy(
                update={
                    "branch_switching_table": branch_switching_table,
                    "injection_switching_table": injection_switching_table,
                    "branch_connectivity": branch_switching_table,
                    "injection_connectivity": injection_switching_table,
                }
            )
        )

    topology = build_test_topology(stations)

    applied_stations = apply_topology_bus_branch_bus_groups(net=net, stations=topology.bus_groups)
    (
        coupler_diff,
        branch_reassignment_diff,
        injection_reassignment_diff,
        branch_disconnection_diff,
        injection_disconnection_diff,
    ) = accumulate_diffs(applied_stations)
    assert len(coupler_diff) == 0
    assert len(branch_reassignment_diff) + len(injection_reassignment_diff) > 0
    assert len(branch_disconnection_diff) + len(injection_disconnection_diff) > 0
