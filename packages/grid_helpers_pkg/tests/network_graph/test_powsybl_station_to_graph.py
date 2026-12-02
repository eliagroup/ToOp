# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pypowsybl
import pytest
from pypowsybl.network import Network
from toop_engine_grid_helpers.network_graph.data_classes import (
    HelperBranchSchema,
    NetworkGraphData,
    NodeAssetSchema,
    NodeSchema,
    SubstationInformation,
    SwitchSchema,
)
from toop_engine_grid_helpers.network_graph.graph_to_asset_topo import (
    get_station_connection_tables,
    remove_double_connections,
)
from toop_engine_grid_helpers.network_graph.network_graph_helper_functions import add_suffix_to_duplicated_grid_model_id
from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    create_lu_ucte_grid,
)
from toop_engine_grid_helpers.powsybl.powsybl_asset_topo import (
    _build_runtime_switching_state,
    _get_busbar_sections_with_in_service,
    assert_station_in_network,
    materialize_runtime_bus_groups_from_network_state,
)
from toop_engine_grid_helpers.powsybl.powsybl_station_to_graph import (
    _build_master_bus_group_from_busbar_group,
    _build_station_connectivity_by_asset_type,
    _get_station_asset_connections,
    _get_station_busbar_view,
    _get_station_topology_frames,
    _get_structural_busbar_groups,
    get_helper_branches,
    get_master_asset_topology,
    get_node_assets,
    get_node_breaker_master_asset_topology,
    get_node_breaker_topology_graph,
    get_nodes,
    get_relevant_voltage_levels,
    get_switches,
    node_breaker_topology_to_graph_data,
)
from toop_engine_importer.pypowsybl_import import powsybl_masks
from toop_engine_importer.pypowsybl_import.cgmes.cgmes_toolset import get_busbar_sections_with_in_service
from toop_engine_interfaces.asset_topology.assets_runtime import RuntimeBranchAsset, RuntimeInjectionAsset
from toop_engine_interfaces.asset_topology.runtime_topology import RuntimeAssetConnection, RuntimeBusGroup
from toop_engine_interfaces.asset_topology.topology_conversion import (
    RuntimeSwitchingState,
    materialize_runtime_bus_group_from_runtime_state,
)
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    ImporterParameters,
    RelevantStationRules,
)


def all_station_connections(station: RuntimeBusGroup) -> list[RuntimeAssetConnection]:
    return [*station.branch_connections, *station.injection_connections]


def all_station_switching_table(station: RuntimeBusGroup) -> np.ndarray:
    return np.concatenate([station.branch_switching_table, station.injection_switching_table], axis=1)


def all_station_connectivity(station: RuntimeBusGroup) -> np.ndarray:
    return np.concatenate([station.branch_connectivity, station.injection_connectivity], axis=1)


def build_station_from_bus_id(network: Network, bus_id: str, station_info: SubstationInformation) -> RuntimeBusGroup:
    """Build one materialized station view from a selected bus id for graph-conversion tests."""
    graph_data = node_breaker_topology_to_graph_data(network, substation_info=station_info)
    graph = get_node_breaker_topology_graph(graph_data)
    _busbar_df, selected_busbar_ids, _busbar_connection_info = _get_station_busbar_view(
        graph=graph,
        graph_data=graph_data,
        bus_id=bus_id,
        substation_id=station_info.name,
    )
    station, branch_assets, injection_assets, asset_bays = _build_master_bus_group_from_busbar_group(
        network=network,
        station_info=station_info,
        selected_busbar_ids=selected_busbar_ids,
        station_grid_model_id=bus_id,
    )
    busbar_df, _coupler_df, busbar_connection_info, switchable_assets_df, asset_bays_by_asset_id, station_logs = (
        _get_station_topology_frames(
            network=network,
            station_info=station_info,
            selected_busbar_ids=selected_busbar_ids,
            station_grid_model_id=bus_id,
        )
    )
    _branch_assets, _injection_assets, branch_connections, injection_connections, branch_mask, _asset_bays = (
        _get_station_asset_connections(
            network=network,
            station_info=station_info,
            busbar_df=busbar_df,
            switchable_assets_df=switchable_assets_df,
            asset_bays_by_asset_id=asset_bays_by_asset_id,
        )
    )
    branch_connectivity, injection_connectivity = _build_station_connectivity_by_asset_type(
        busbar_connection_info=busbar_connection_info,
        busbar_df=busbar_df,
        switchable_assets_df=switchable_assets_df,
        branch_mask=branch_mask,
    )
    _asset_connectivity, asset_switching_table, _busbar_connectivity, _busbar_switching_table = (
        get_station_connection_tables(
            busbar_connection_info,
            busbar_df=busbar_df,
            switchable_assets_df=switchable_assets_df,
        )
    )
    asset_switching_table = remove_double_connections(asset_switching_table, substation_id=station_info.name)
    station = station.model_copy(
        update={
            "branch_connectivity": branch_connectivity,
            "injection_connectivity": injection_connectivity,
        },
        deep=True,
    )
    switches = network.get_switches(all_attributes=True)
    branches = network.get_branches(
        attributes=["bus1_id", "bus2_id", "bus_breaker_bus1_id", "bus_breaker_bus2_id", "connected1", "connected2"]
    )
    injections = network.get_injections(attributes=["bus_id", "bus_breaker_bus_id", "connected"])
    busbar_sections = _get_busbar_sections_with_in_service(network=network, attributes=["in_service", "bus_id"])
    runtime_switching_state = _build_runtime_switching_state(
        station=station,
        switch_open_by_id=switches["open"].to_dict(),
        busbar_bus_id_by_id=busbar_sections["bus_id"].to_dict(),
        busbar_in_service_by_id=busbar_sections["in_service"].to_dict(),
        branches=branches,
        injections=injections,
        asset_bay_map={asset_bay.asset_bay_id: asset_bay for asset_bay in asset_bays},
    )
    runtime_switching_state = RuntimeSwitchingState(
        busbar_bus_branch_bus_ids=runtime_switching_state.busbar_bus_branch_bus_ids,
        branch_current_bus_ids=runtime_switching_state.branch_current_bus_ids,
        injection_current_bus_ids=runtime_switching_state.injection_current_bus_ids,
        busbar_out_of_service_ids=set(),
        open_coupler_ids=runtime_switching_state.open_coupler_ids,
        out_of_service_coupler_ids=runtime_switching_state.out_of_service_coupler_ids,
        open_switch_ids=runtime_switching_state.open_switch_ids,
    )
    return materialize_runtime_bus_group_from_runtime_state(
        canonical_bus_group=station,
        branch_asset_map={
            asset.grid_model_id: RuntimeBranchAsset.model_validate(asset.model_dump()) for asset in branch_assets
        },
        injection_asset_map={
            asset.grid_model_id: RuntimeInjectionAsset.model_validate(asset.model_dump()) for asset in injection_assets
        },
        asset_bay_map={asset_bay.asset_bay_id: asset_bay for asset_bay in asset_bays if asset_bay.asset_bay_id is not None},
        runtime_switching_state=runtime_switching_state,
        model_log=station_logs,
    )


def test_node_breaker_topology_to_graph(basic_node_breaker_network_powsybl_grid):
    net = basic_node_breaker_network_powsybl_grid
    substation_dict = {"name": "Station1", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL1"}
    substation_information = SubstationInformation(**substation_dict)
    graph_data = node_breaker_topology_to_graph_data(net, substation_information)
    assert isinstance(graph_data, NetworkGraphData)
    graph = get_node_breaker_topology_graph(graph_data)
    assert isinstance(graph, nx.Graph)
    nbt = net.get_node_breaker_topology("VL1")
    assert len(graph.nodes) == len(nbt.nodes)
    assert len(graph.edges) == len(nbt.switches)


def test_get_switches(basic_node_breaker_network_powsybl_grid):
    net = basic_node_breaker_network_powsybl_grid
    nbt = net.get_node_breaker_topology("VL1")
    switches_df = get_switches(switches_df=nbt.switches)
    switches_df["in_service"] = True
    SwitchSchema.validate(switches_df)


def test_get_nodes(basic_node_breaker_network_powsybl_grid):
    net = basic_node_breaker_network_powsybl_grid
    nbt = net.get_node_breaker_topology("VL1")
    bbt = net.get_bus_breaker_topology("VL1")
    bus_breaker_view_buses_df = net.get_bus_breaker_view_buses(attributes=["bus_id"])
    switches_df = get_switches(switches_df=nbt.switches)
    substation_dict = {"name": "Station1", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL1"}
    substation_information = SubstationInformation(**substation_dict)
    busbar_sections_names_df = get_busbar_sections_with_in_service(network=net, attributes=["name", "in_service"])
    nodes_df = get_nodes(
        busbar_sections_names_df=busbar_sections_names_df,
        nodes_df=nbt.nodes,
        bus_breaker_elements_df=bbt.elements,
        switches_df=switches_df,
        bus_breaker_view_buses_df=bus_breaker_view_buses_df,
        substation_info=substation_information,
    )
    NodeSchema.validate(nodes_df)


def test_get_nodes_preserves_fractional_nominal_voltage(basic_node_breaker_network_powsybl_grid):
    net = basic_node_breaker_network_powsybl_grid
    nbt = net.get_node_breaker_topology("VL1")
    bbt = net.get_bus_breaker_topology("VL1")
    bus_breaker_view_buses_df = net.get_bus_breaker_view_buses(attributes=["bus_id"])
    switches_df = get_switches(switches_df=nbt.switches)
    substation_info = SubstationInformation(name="Station1", region="BE", nominal_v=63.5, voltage_level_id="VL1")
    busbar_sections_names_df = get_busbar_sections_with_in_service(network=net, attributes=["name", "in_service"])

    nodes_df = get_nodes(
        busbar_sections_names_df=busbar_sections_names_df,
        nodes_df=nbt.nodes,
        bus_breaker_elements_df=bbt.elements,
        switches_df=switches_df,
        bus_breaker_view_buses_df=bus_breaker_view_buses_df,
        substation_info=substation_info,
    )

    NodeSchema.validate(nodes_df)
    assert nodes_df["voltage_level"].eq(63.5).all()


def test_node_schema_validate_rejects_wrong_dtype(basic_node_breaker_network_powsybl_grid):
    net = basic_node_breaker_network_powsybl_grid
    nbt = net.get_node_breaker_topology("VL1")
    bbt = net.get_bus_breaker_topology("VL1")
    bus_breaker_view_buses_df = net.get_bus_breaker_view_buses(attributes=["bus_id"])
    switches_df = get_switches(switches_df=nbt.switches)
    substation_dict = {"name": "Station1", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL1"}
    substation_information = SubstationInformation(**substation_dict)
    busbar_sections_names_df = get_busbar_sections_with_in_service(network=net, attributes=["name", "in_service"])

    nodes_df = get_nodes(
        busbar_sections_names_df=busbar_sections_names_df,
        nodes_df=nbt.nodes,
        bus_breaker_elements_df=bbt.elements,
        bus_breaker_view_buses_df=bus_breaker_view_buses_df,
        switches_df=switches_df,
        substation_info=substation_information,
    )
    nodes_df["in_service"] = nodes_df["in_service"].astype(object)

    with pa.config.config_context(validation_enabled=True):
        with pytest.raises(pa.errors.SchemaError):
            NodeSchema.validate(nodes_df)


def test_get_helper_branches(basic_node_breaker_network_powsybl_grid):
    net = basic_node_breaker_network_powsybl_grid
    nbt = net.get_node_breaker_topology("VL1")
    helper_branches = get_helper_branches(internal_connections_df=nbt.internal_connections)
    HelperBranchSchema.validate(helper_branches)


def test_get_structural_busbar_groups_is_independent_of_runtime_switch_state():
    """Verify that structural busbar grouping ignores runtime switch states."""
    graph = nx.Graph()
    graph.add_node(1, node_type="busbar", grid_model_id="BBS1")
    graph.add_node(2, node_type="node", grid_model_id="")
    graph.add_node(3, node_type="busbar", grid_model_id="BBS2")
    graph.add_node(4, node_type="busbar", grid_model_id="BBS3")
    graph.add_node(5, node_type="busbar", grid_model_id="BBS4")
    graph.add_node(6, node_type="node", grid_model_id="")
    graph.add_node(7, node_type="busbar", grid_model_id="BBS5")
    graph.add_edge(1, 2, asset_type="DISCONNECTOR", open=False)
    graph.add_edge(2, 3, asset_type="BREAKER", open=True)
    graph.add_edge(5, 6, asset_type="BREAKER", open=False)
    graph.add_edge(6, 7, asset_type="DISCONNECTOR", open=False)

    result = _get_structural_busbar_groups(
        graph=graph,
        allowed_busbar_ids={"BBS5", "BBS3", "BBS2", "BBS4", "BBS1"},
    )

    assert result == [
        {"BBS1", "BBS2"},
        {"BBS3"},
        {"BBS4", "BBS5"},
    ]


def test_get_node_assets(basic_node_breaker_network_powsybl_grid):
    net = basic_node_breaker_network_powsybl_grid
    nbt = net.get_node_breaker_topology("VL1")
    bbt = net.get_bus_breaker_topology("VL1")
    branches_df = net.get_branches(attributes=["connected1", "connected2"])
    boundary_line_tie_ids = net.get_boundary_lines(attributes=["tie_line_id"])["tie_line_id"]
    injections_df = net.get_injections(attributes=["connected"])

    asset_in_service = pd.concat(
        [
            (branches_df["connected1"].fillna(False) & branches_df["connected2"].fillna(False)).rename("in_service"),
            injections_df["connected"].fillna(False).rename("in_service"),
        ]
    )
    asset_in_service.loc["L1"] = False
    asset_in_service.loc["generator1"] = False
    names_dict = {
        "L1": "",
        "L2": "",
        "L3": "",
        "L4": "",
        "L5": "",
        "L6": "",
        "L7": "",
        "L8": "",
        "L9": "",
        "L10": "",
        "generator1": "",
        "generator2": "",
        "generator3": "",
        "load6": "",
        "load1": "",
        "load2": "",
    }
    all_names_df = pd.DataFrame.from_dict(names_dict, orient="index", columns=["name"])["name"]
    switches_df = get_switches(switches_df=nbt.switches)
    bus_breaker_view_buses_df = net.get_bus_breaker_view_buses(attributes=["bus_id"])
    substation_dict = {"name": "Station1", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL1"}
    substation_information = SubstationInformation(**substation_dict)
    busbar_sections_names_df = get_busbar_sections_with_in_service(network=net, attributes=["name", "in_service"])
    nodes_df = get_nodes(
        busbar_sections_names_df=busbar_sections_names_df,
        nodes_df=nbt.nodes,
        bus_breaker_elements_df=bbt.elements,
        bus_breaker_view_buses_df=bus_breaker_view_buses_df,
        switches_df=switches_df,
        substation_info=substation_information,
    )
    node_assets_df = get_node_assets(
        nodes_df=nodes_df,
        all_names_df=all_names_df,
        asset_in_service=asset_in_service,
        boundary_line_tie_ids=boundary_line_tie_ids,
    )

    assert not node_assets_df.loc[node_assets_df["grid_model_id"] == "L1", "in_service"].item()
    assert not node_assets_df.loc[node_assets_df["grid_model_id"] == "generator1", "in_service"].item()
    assert node_assets_df.loc[node_assets_df["grid_model_id"] == "L2", "in_service"].item()
    NodeAssetSchema.validate(node_assets_df)


def test_get_station(basic_node_breaker_network_powsybl_grid: Network):
    station_info = {"name": "Station_ID", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL3"}
    station_info = SubstationInformation(**station_info)
    res = build_station_from_bus_id(basic_node_breaker_network_powsybl_grid, "VL3_0", station_info)
    assert isinstance(res, RuntimeBusGroup)
    assert res.name == "Station_ID"
    assert res.bus_group_id == "VL3_0"
    assert res.region == "BE"
    assert res.voltage_level == 380

    busbars = res.busbars
    assert len(busbars) == 2
    assert busbars[0].grid_model_id == "BBS3_1"
    assert busbars[0].busbar_type == "busbar"
    assert busbars[0].name == "bus1"
    assert busbars[0].int_id == 0
    assert busbars[0].in_service is True
    assert busbars[1].grid_model_id == "BBS3_2"
    assert busbars[1].busbar_type == "busbar"
    assert busbars[1].name == "bus2"
    assert busbars[1].int_id == 1
    assert busbars[1].in_service is True

    couplers = res.couplers
    assert len(couplers) == 1
    assert couplers[0].grid_model_id == "VL3_BREAKER"
    assert couplers[0].coupler_type == "BREAKER"
    assert couplers[0].name == "VL3_BREAKER"
    assert couplers[0].busbar_from_id == 0
    assert couplers[0].busbar_to_id == 1
    assert not couplers[0].open
    assert couplers[0].in_service

    assets = [asset_connection.asset for asset_connection in all_station_connections(res)]
    asset_bays = [asset_connection.asset_bay for asset_connection in all_station_connections(res)]
    asset_terminals = [asset_connection.branch_end for asset_connection in all_station_connections(res)]
    assert len(assets) == 5
    assert asset_terminals == ["to", "to", "to", "from", None]
    assert assets[0].grid_model_id == "L3"
    assert assets[0].asset_type == "LINE"
    assert assets[0].name == ""
    assert assets[0].in_service
    assert asset_bays[0].asset_disconnector_grid_model_id is None
    assert asset_bays[0].breaker_grid_model_id == "L32_BREAKER"
    assert asset_bays[0].busbar_disconnector_grid_model_id == {
        "BBS3_1": "L32_DISCONNECTOR_3_0",
        "BBS3_2": "L32_DISCONNECTOR_3_1",
    }

    assert assets[1].grid_model_id == "L6"
    assert assets[1].asset_type == "LINE"
    assert assets[1].name == ""
    assert assets[1].in_service
    assert asset_bays[1].asset_disconnector_grid_model_id is None
    assert asset_bays[1].breaker_grid_model_id == "L62_BREAKER"
    assert asset_bays[1].busbar_disconnector_grid_model_id == {
        "BBS3_1": "L62_DISCONNECTOR_5_0",
        "BBS3_2": "L62_DISCONNECTOR_5_1",
    }

    assert assets[2].grid_model_id == "L7"
    assert assets[2].asset_type == "LINE"
    assert assets[2].name == ""
    assert assets[2].in_service
    assert asset_bays[2].asset_disconnector_grid_model_id is None
    assert asset_bays[2].breaker_grid_model_id == "L72_BREAKER"
    assert asset_bays[2].busbar_disconnector_grid_model_id == {
        "BBS3_1": "L72_DISCONNECTOR_7_0",
        "BBS3_2": "L72_DISCONNECTOR_7_1",
    }

    assert assets[3].grid_model_id == "L9"
    assert assets[3].asset_type == "LINE"
    assert assets[3].name == ""
    assert assets[3].in_service
    assert asset_bays[3].asset_disconnector_grid_model_id is None
    assert asset_bays[3].breaker_grid_model_id == "L91_BREAKER"
    assert asset_bays[3].busbar_disconnector_grid_model_id == {
        "BBS3_1": "L91_DISCONNECTOR_9_0",
        "BBS3_2": "L91_DISCONNECTOR_9_1",
    }

    assert assets[4].grid_model_id == "load2"
    assert assets[4].asset_type == "LOAD"
    assert assets[4].name == ""
    assert assets[4].in_service
    assert asset_bays[4].asset_disconnector_grid_model_id is None
    assert asset_bays[4].breaker_grid_model_id == "load2_BREAKER"
    assert asset_bays[4].busbar_disconnector_grid_model_id == {
        "BBS3_1": "load2_DISCONNECTOR_13_0",
        "BBS3_2": "load2_DISCONNECTOR_13_1",
    }

    switching_table = all_station_switching_table(res)
    assert len(switching_table) == 2
    assert list(switching_table[0]) == [True, True, False, True, False]
    assert list(switching_table[1]) == [False, False, True, False, True]

    connectivity = all_station_connectivity(res)
    assert len(connectivity) == 2
    assert list(connectivity[0]) == [True, True, True, True, True]
    assert list(connectivity[1]) == [True, True, True, True, True]


@pytest.mark.skip(reason="Known limitation in the current implementation")
def test_get_station_edge_cases_one_bay_two_assets(asset_topo_edge_cases_node_breaker_grid):
    net = asset_topo_edge_cases_node_breaker_grid
    station_info = {"name": "Station_ID", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL1"}
    station_info = SubstationInformation(**station_info)
    res = build_station_from_bus_id(net, "VL1_1", station_info)
    load_assets = [
        asset_connection.asset
        for asset_connection in all_station_connections(res)
        if "load" in asset_connection.asset.grid_model_id
    ]
    load_asset_bays = [
        asset_connection.asset_bay
        for asset_connection in all_station_connections(res)
        if "load" in asset_connection.asset.grid_model_id
    ]
    assert len(load_assets) == 2, "Expected two loads"
    assert load_asset_bays[0] == load_asset_bays[1], "Both loads should be in the same asset bay"


def test_get_station_edge_cases(asset_topo_edge_cases_node_breaker_grid):
    net = asset_topo_edge_cases_node_breaker_grid
    station_info = {"name": "Station_ID", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL1"}
    station_info = SubstationInformation(**station_info)
    res = build_station_from_bus_id(net, "VL1_1", station_info)
    # make sure the int ids match for the following tests
    expected_busbars = [
        ("VL1_1_1", "busbar", 0, True, "", "VL1_0"),
        ("VL1_1_2", "busbar", 1, True, "", "VL1_0"),
        ("VL1_1_3", "busbar", 2, True, "", "VL1_6"),
        ("VL1_2_1", "busbar", 3, True, "VL1_1", "VL1_1"),
        ("VL1_2_2", "busbar", 4, True, "VL1_1", "VL1_1"),
        ("VL1_2_3", "busbar", 5, True, "VL1_1", "VL1_7"),
        ("VL1_3_1", "busbar", 6, True, "VL1_1", "VL1_2"),
        ("VL1_3_2", "busbar", 7, True, "VL1_1", "VL1_2"),
        ("VL1_3_3", "busbar", 8, True, "VL1_1", "VL1_8"),
    ]
    assert [
        (
            busbar.grid_model_id,
            busbar.busbar_type,
            busbar.int_id,
            busbar.in_service,
            busbar.bus_branch_bus_id,
            busbar.bus_breaker_bus_id,
        )
        for busbar in res.busbars
    ] == expected_busbars
    assert isinstance(res, RuntimeBusGroup)
    assert len(res.couplers) == 9
    assert len([coupler for coupler in res.couplers if coupler.coupler_type == "BREAKER"]) == 6
    # note: int_id of busbars need to be as in expected_busbars
    expected_coupler = [
        ("VL1_BREAKER", "BREAKER", 4, 0, True, True),
        ("VL1_BREAKER#0", "BREAKER", 3, 8, False, True),
        ("VL1_BREAKER#1", "BREAKER", 4, 5, True, True),
        ("VL1_BREAKER_1_2", "BREAKER", 1, 2, False, True),
        ("VL1_BREAKER_2_2", "BREAKER", 4, 5, False, True),
        ("VL1_BREAKER_3_2", "BREAKER", 7, 8, False, True),
        ("VL1_DISCONNECTOR_0_3", "DISCONNECTOR", 0, 1, False, True),
        ("VL1_DISCONNECTOR_1_4", "DISCONNECTOR", 3, 4, False, True),
        ("VL1_DISCONNECTOR_2_5", "DISCONNECTOR", 6, 7, False, True),
    ]
    assert [
        (
            coupler.grid_model_id,
            coupler.coupler_type,
            coupler.busbar_from_id,
            coupler.busbar_to_id,
            coupler.open,
            coupler.in_service,
        )
        for coupler in res.couplers
    ] == expected_coupler

    vl1_coupler_bays = {coupler.grid_model_id: coupler.coupler_bay for coupler in res.couplers}
    assert vl1_coupler_bays["VL1_BREAKER"] is not None
    assert vl1_coupler_bays["VL1_BREAKER"].coupler_breaker_ids == ["VL1_BREAKER"]
    assert vl1_coupler_bays["VL1_BREAKER"].coupler_disconnector_ids == ["DS"]
    assert vl1_coupler_bays["VL1_BREAKER"].from_busbar_ids == ["VL1_1_2", "VL1_2_2", "VL1_3_2"]
    assert vl1_coupler_bays["VL1_BREAKER"].to_busbar_ids == ["VL1_1_1", "VL1_2_1", "VL1_3_1"]
    assert vl1_coupler_bays["VL1_DISCONNECTOR_0_3"] is not None
    assert vl1_coupler_bays["VL1_DISCONNECTOR_0_3"].coupler_breaker_ids == []
    assert vl1_coupler_bays["VL1_DISCONNECTOR_0_3"].coupler_disconnector_ids == ["VL1_DISCONNECTOR_0_3"]

    station_info = {"name": "Station_ID", "region": "BE", "nominal_v": 380, "voltage_level_id": "VL2"}
    station_info = SubstationInformation(**station_info)
    res = build_station_from_bus_id(net, "VL2_0", station_info)

    expected_busbars = [
        ("VL2_1_1", "busbar", 0, True, "VL2_0", "VL2_0"),
        ("VL2_1_4", "busbar", 1, True, "VL2_0", "VL2_1"),
        ("VL2_1_5", "busbar", 2, True, "VL2_0", "VL2_1"),
        ("VL2_1_6", "busbar", 3, True, "VL2_0", "VL2_1"),
        ("VL2_1_7", "busbar", 4, True, "VL2_0", "VL2_1"),
        ("VL2_2_1", "busbar", 5, True, "VL2_0", "VL2_1"),
        ("VL2_2_2", "busbar", 6, True, "VL2_0", "VL2_1"),
        ("VL2_2_3", "busbar", 7, True, "VL2_0", "VL2_0"),
        ("VL2_2_4", "busbar", 8, True, "VL2_0", "VL2_0"),
        ("VL2_2_5", "busbar", 9, True, "VL2_0", "VL2_0"),
        ("VL2_2_6", "busbar", 10, True, "VL2_0", "VL2_0"),
        ("VL2_2_7", "busbar", 11, True, "VL2_0", "VL2_0"),
        ("VL2_2_8", "busbar", 12, True, "", "VL2_15"),
    ]
    assert [
        (
            busbar.grid_model_id,
            busbar.busbar_type,
            busbar.int_id,
            busbar.in_service,
            busbar.bus_branch_bus_id,
            busbar.bus_breaker_bus_id,
        )
        for busbar in res.busbars
    ] == expected_busbars

    expected_coupler = [
        ("BBS1_1-BBS1_4", "DISCONNECTOR", 0, 7, False, True),
        ("BBS1_3-BBS1_5", "DISCONNECTOR", 6, 1, False, True),
        ("VL2_BREAKER", "BREAKER", 9, 3, False, True),
        ("VL2_BREAKER#0", "BREAKER", 4, 12, True, True),
        ("VL2_BREAKER_2_2", "BREAKER", 6, 7, False, True),
        ("VL2_DISCONNECTOR_10_12", "DISCONNECTOR", 3, 4, False, True),
        ("VL2_DISCONNECTOR_11_13", "DISCONNECTOR", 10, 11, False, True),
        ("VL2_DISCONNECTOR_1_3", "DISCONNECTOR", 5, 6, False, True),
        ("VL2_DISCONNECTOR_5_7", "DISCONNECTOR", 7, 8, False, True),
        ("VL2_DISCONNECTOR_6_8", "DISCONNECTOR", 1, 2, False, True),
        ("VL2_DISCONNECTOR_7_9", "DISCONNECTOR", 8, 9, False, True),
        ("VL2_DISCONNECTOR_8_10", "DISCONNECTOR", 2, 3, False, True),
        ("VL2_DISCONNECTOR_9_11", "DISCONNECTOR", 9, 10, False, True),
    ]
    assert all(coupler.grid_model_id != "L112_DISCONNECTOR_49_8" for coupler in res.couplers)
    assert [
        (
            coupler.grid_model_id,
            coupler.coupler_type,
            coupler.busbar_from_id,
            coupler.busbar_to_id,
            coupler.open,
            coupler.in_service,
        )
        for coupler in res.couplers
    ] == expected_coupler

    vl2_coupler_bays = {coupler.grid_model_id: coupler.coupler_bay for coupler in res.couplers}
    assert "L112_DISCONNECTOR_49_8" not in vl2_coupler_bays
    assert vl2_coupler_bays["VL2_BREAKER"] is not None
    assert vl2_coupler_bays["VL2_BREAKER"].coupler_breaker_ids == ["VL2_BREAKER"]
    assert vl2_coupler_bays["VL2_BREAKER"].coupler_disconnector_ids == []
    assert vl2_coupler_bays["VL2_BREAKER"].from_busbar_ids == ["VL2_1_5", "VL2_2_5"]
    assert vl2_coupler_bays["VL2_BREAKER"].to_busbar_ids == ["VL2_1_6", "VL2_2_6"]
    assert vl2_coupler_bays["VL2_BREAKER#0"] is not None
    assert vl2_coupler_bays["VL2_BREAKER#0"].from_busbar_ids == ["VL2_1_7", "VL2_2_7"]
    assert vl2_coupler_bays["VL2_BREAKER#0"].to_busbar_ids == ["VL2_2_8"]
    assert vl2_coupler_bays["VL2_DISCONNECTOR_10_12"] is not None
    assert vl2_coupler_bays["VL2_DISCONNECTOR_10_12"].coupler_breaker_ids == []
    assert vl2_coupler_bays["VL2_DISCONNECTOR_10_12"].coupler_disconnector_ids == ["VL2_DISCONNECTOR_10_12"]

    assert len(res.assets) == 12
    l9_connections = [connection for connection in res.branch_connections if connection.asset.grid_model_id == "L9"]
    assert len(l9_connections) == 2, "Expected L9 twice, as it is connected to two busbars"
    assert l9_connections[0].asset_bay != l9_connections[1].asset_bay, "Expected different asset bays for L9 assets"

    expected_switching_table = [
        [True, False, False, False, False, False, False, False, False, False, False, True],
        [False, False, False, True, True, False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False, True, True, False, False, False],
        [False, False, True, False, False, False, True, False, False, False, False, False],
        [False, False, False, False, False, False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False, False, False, False, False, False],
        [False, False, False, False, False, True, False, False, False, False, False, False],
        [False, False, False, False, False, False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False, False, False, False, False, False],
        [False, False, False, False, False, False, False, False, False, True, False, False],
        [False, False, False, False, False, False, False, False, False, False, False, False],
    ]

    assert (res.asset_switching_table == expected_switching_table).all(), (
        "Asset switching table does not match expected values"
    )


def test_get_topo_integration(basic_node_breaker_network_powsybl_grid: Network):
    net = basic_node_breaker_network_powsybl_grid
    importer_parameters = CgmesImporterParameters(
        grid_model_file=Path("cgmes_file.zip"),
        data_folder="data_folder",
        area_settings=AreaSettings(cutoff_voltage=220, control_area=["BE"], view_area=["BE"], nminus1_area=["BE"]),
    )
    lf_result, *_ = pypowsybl.loadflow.run_dc(net)
    network_masks = powsybl_masks.make_masks(
        network=net,
        slack_id=lf_result.reference_bus_id,
        importer_parameters=importer_parameters,
        blacklisted_ids=[],
    )
    relevant_voltage_level_with_region = get_relevant_voltage_levels(network=net, network_masks=network_masks)
    # net.get_buses().index
    # [
    #    VL1_0, slack -> not relevant
    #    VL2_0, relevant
    #    VL3_0, relevant
    #    VL4_0, RelevantStationRules() require per default 4 braches -> only 3 branches, but on busbaroutage list > relevant
    #    VL5_0, 1 branch, 1 injection, 1 busbar -> but on busbar outage list -> relevant
    # ]
    expected_relevant_voltage_level_with_region = ["VL2", "VL3", "VL4", "VL5"]
    assert all(net.get_voltage_levels().index == ["VL1", "VL2", "VL3", "VL4", "VL5"])
    assert all(relevant_voltage_level_with_region["voltage_level_id"] == expected_relevant_voltage_level_with_region)
    assert all(relevant_voltage_level_with_region.index == ["VL2_0", "VL3_0", "VL4_0", "VL5_0"])

    master_data = get_node_breaker_master_asset_topology(
        network=net, network_masks=network_masks, importer_parameters=importer_parameters
    )
    materialized_stations = materialize_runtime_bus_groups_from_network_state(network=net, master_data=master_data)
    assert [station.bus_group_id for station in materialized_stations] == ["VL2_a", "VL3_a", "VL4_a", "VL5_a"]
    assert [station.voltage_level_id for station in materialized_stations] == expected_relevant_voltage_level_with_region
    assert master_data.topology_id == "cgmes_file.zip"
    assert master_data.grid_model_file == "cgmes_file.zip"


def test_runtime_bus_groups_from_master_asset_topology_are_stable(
    basic_node_breaker_network_powsybl_grid: Network,
):
    """Verify that re-materializing node-breaker stations from master data is stable."""
    net = basic_node_breaker_network_powsybl_grid
    importer_parameters = CgmesImporterParameters(
        grid_model_file=Path("cgmes_file.zip"),
        data_folder="data_folder",
        area_settings=AreaSettings(cutoff_voltage=220, control_area=["BE"], view_area=["BE"], nminus1_area=["BE"]),
    )
    lf_result, *_ = pypowsybl.loadflow.run_dc(net)
    network_masks = powsybl_masks.make_masks(
        network=net,
        slack_id=lf_result.reference_bus_id,
        importer_parameters=importer_parameters,
        blacklisted_ids=[],
    )

    master_data = get_node_breaker_master_asset_topology(
        network=net, network_masks=network_masks, importer_parameters=importer_parameters
    )
    new_stations = materialize_runtime_bus_groups_from_network_state(network=net, master_data=master_data)
    repeated_stations = materialize_runtime_bus_groups_from_network_state(network=net, master_data=master_data)

    assert len(new_stations) == len(repeated_stations)
    for new_station, repeated_station in zip(new_stations, repeated_stations, strict=True):
        assert new_station == repeated_station
        assert new_station.name == repeated_station.name
        assert new_station.station_type == repeated_station.station_type
        assert new_station.voltage_level == repeated_station.voltage_level
        assert new_station.model_log == repeated_station.model_log


def make_node_assets_df(rows):
    df = pd.DataFrame(rows)
    df = NodeAssetSchema.validate(df)
    return df


def test_add_suffix_to_duplicated_grid_model_id():
    rows = [
        {"grid_model_id": "A", "foreign_id": "A", "node": 1, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "B", "foreign_id": "B", "node": 2, "asset_type": "LINE", "in_service": True},
    ]
    df = make_node_assets_df(rows)
    add_suffix_to_duplicated_grid_model_id(df)
    assert set(df["grid_model_id"]) == {"A", "B"}

    rows = [
        {"grid_model_id": "L1", "foreign_id": "L1", "node": 1, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "L1", "foreign_id": "L1", "node": 2, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "L2", "foreign_id": "L2", "node": 3, "asset_type": "LINE", "in_service": True},
    ]
    df = make_node_assets_df(rows)
    add_suffix_to_duplicated_grid_model_id(df)
    l1_ids = sorted(df[df["foreign_id"] == "L1"]["grid_model_id"])
    assert l1_ids == ["L1_FROM", "L1_TO"]
    assert "L2" in df["grid_model_id"].values
    NodeAssetSchema.validate(df)

    rows = [
        {"grid_model_id": "L1", "foreign_id": "L1", "node": 1, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "L1", "foreign_id": "L1", "node": 2, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "L2", "foreign_id": "L2", "node": 3, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "L2", "foreign_id": "L2", "node": 4, "asset_type": "LINE", "in_service": True},
    ]
    df = make_node_assets_df(rows)
    add_suffix_to_duplicated_grid_model_id(df)
    l1_ids = sorted(df[df["foreign_id"] == "L1"]["grid_model_id"])
    l2_ids = sorted(df[df["foreign_id"] == "L2"]["grid_model_id"])
    assert l1_ids == ["L1_FROM", "L1_TO"]
    assert l2_ids == ["L2_FROM", "L2_TO"]

    rows = [
        {"grid_model_id": "L1", "foreign_id": "L1", "node": 1, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "L1", "foreign_id": "L1", "node": 2, "asset_type": "LINE", "in_service": True},
        {"grid_model_id": "L1", "foreign_id": "L1", "node": 3, "asset_type": "LINE", "in_service": True},
    ]
    df = make_node_assets_df(rows)
    with pytest.raises(AssertionError):
        add_suffix_to_duplicated_grid_model_id(df)


def test_create_complex_grid_battery_hvdc_svc_3w_trafo_asset_topo():
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    pypowsybl.network.replace_3_windings_transformers_with_3_2_windings_transformers(net)

    importer_parameters = CgmesImporterParameters(
        grid_model_file=Path("cgmes_file.zip"),
        data_folder="data_folder",
        area_settings=AreaSettings(cutoff_voltage=1, control_area=[""], view_area=[""], nminus1_area=[""]),
        relevant_station_rules=RelevantStationRules(
            min_busbars=2,
            min_connected_branches=4,
            min_connected_elements=4,
        ),
    )

    lf_result, *_ = pypowsybl.loadflow.run_ac(net)
    network_masks = powsybl_masks.make_masks(
        network=net,
        slack_id=lf_result.reference_bus_id,
        importer_parameters=importer_parameters,
        blacklisted_ids=[],
    )
    relevant_voltage_level_with_region = get_relevant_voltage_levels(network=net, network_masks=network_masks)
    # net.get_buses().index =
    # [
    #     'VL_3W_HV_0', large station
    #     'VL_3W_MV_0', large station
    #     'VL_3W_LV_0', 2 branches, 1 injections, but busbar relevant
    #     'VL_2W_MV_LV_MV_0', 4 branches -> relevant
    #     'VL_2W_MV_LV_LV_0', 2 branches, 1 injections, but busbar relevant
    #     'VL_LV_load_0', 2 branches, 2 injections, 1 busbar, but busbar relevant
    #     'VL_MV_load_0', 3 branches + pst -> 4 branches, 1 injection -> relevant
    #     'VL_MV_load_3', other side of pst -> not relevant
    #     'VL_MV_svc_0', large station
    #     'VL_MV_0', large station
    #     'VL_2W_MV_HV_MV_0', large station + pst
    #     'VL_2W_MV_HV_MV_2', other side of pst -> not relevant
    #     'VL_2W_MV_HV_HV_0', large station
    #     'VL_2W_MV_HV_MV_INT_0', VL where two trafos are connected to two lines -> not relevant
    #     'VL_HV_gen_0',  large station, slack bus -> not relevant
    #     'VL_HV_vsc_0', 4 branches, 1 injection, 1 HVDC
    #     'VL_CH_1_0', connected to the BE border via a tie line -> relevant
    #     'VL_DE_1_0', 2 busbar sections and an internal PST -> relevant
    #     'VL_DE_2_0', connected to BE and DE_1 -> relevant
    #     'VL_FR_1_0', 2 busbar sections and an internal PST in the isolated FR island -> relevant
    #     'VL_FR_2_0', connected to FR_1 in the isolated FR island -> relevant
    #     '3W-Star-VL_0' not relevant
    #    ]
    expected = [
        "VL_3W_HV",
        "VL_3W_MV",
        "VL_3W_LV",
        "VL_2W_MV_LV_MV",
        "VL_2W_MV_LV_LV",
        "VL_LV_load",
        "VL_MV_load",
        "VL_MV_svc",
        "VL_MV",
        "VL_2W_MV_HV_MV",
        "VL_2W_MV_HV_HV",
        "VL_2W_MV_HV_MV_INT",
        "VL_HV_vsc",
        "VL_CH_1",
        "VL_DE_1",
        "VL_DE_1",
        "VL_DE_2",
        "VL_FR_1",
        "VL_FR_1",
        "VL_FR_2",
        "VL_NL_380",
        "VL_NL_3W_1_MV",
        "VL_NL_3W_1_LV",
        "VL_NL_3W_2_MV",
        "VL_NL_3W_2_LV",
        "VL_NL_2_380",
        "VL_NL_2_MV",
        "VL_NL_3_380",
        "VL_NL_3_MV",
        "VL_NL_4_380",
        "VL_NL_4_220",
        "VL_NL_4_70",
        "VL_NL_5_380",
        "VL_GB_NL_4_REMOTE_380",
        "VL_GB_1_380",
        "VL_GB_2_380",
        "VL_GB_3_380",
        "VL_GB_4_380",
        "VL_GB_5_380",
        "VL_GB_6_380",
        "VL_GB_7_380",
        "VL_NL_6_380",
    ]
    # 'VL_HV_gen_0' not included as it is the slack

    for vl in expected:
        assert vl in relevant_voltage_level_with_region["voltage_level_id"].values, f"Expected voltage level {vl} not found"

    master_data = get_node_breaker_master_asset_topology(
        network=net, network_masks=network_masks, importer_parameters=importer_parameters
    )
    three_winding_hv_station = next(station for station in master_data.bus_groups if station.bus_group_id == "VL_3W_HV_a")
    three_winding_hv_breaker = next(
        coupler for coupler in three_winding_hv_station.couplers if coupler.grid_model_id == "VL_3W_HV_BREAKER_1_1"
    )
    assert three_winding_hv_breaker.coupler_bay is not None
    assert three_winding_hv_breaker.coupler_bay.to_busbar_disconnector_ids == {"VL_3W_HV_1_2": "VL_3W_HV_DISCONNECTOR_5_2"}
    nl_380_station = next(station for station in master_data.bus_groups if station.bus_group_id == "VL_NL_380_a")
    nl_380_breaker = next(coupler for coupler in nl_380_station.couplers if coupler.grid_model_id == "VL_NL_380_BREAKER")
    assert nl_380_breaker.coupler_bay is not None
    assert nl_380_breaker.coupler_bay.from_busbar_disconnector_ids == {"VL_NL_380_1_2": "VL_NL_380_BREAKER_DISCONNECTOR_4_1"}
    nl_2_380_station = next(station for station in master_data.bus_groups if station.bus_group_id == "VL_NL_2_380_a")
    double_breaker = next(
        coupler for coupler in nl_2_380_station.couplers if coupler.grid_model_id == "VL_NL_2_380_BREAKER_2"
    )
    assert double_breaker.model_dump(mode="json") == {
        "grid_model_id": "VL_NL_2_380_BREAKER_2",
        "coupler_type": "BREAKER",
        "name": "VL_NL_2_380_BREAKER_2",
        "asset_bay": None,
        "coupler_bay": {
            "connection_kind": "coupler",
            "coupler_breaker_ids": ["VL_NL_2_380_BREAKER_1", "VL_NL_2_380_BREAKER_2"],
            "coupler_disconnector_ids": [
                "VL_NL_2_380_BREAKER_1_DISCONNECTOR",
                "VL_NL_2_380_BREAKER_2_DISCONNECTOR",
            ],
            "from_busbar_ids": ["VL_NL_2_380_1_1", "VL_NL_2_380_2_1"],
            "to_busbar_ids": ["VL_NL_2_380_2_1", "VL_NL_2_380_3_1"],
            "from_busbar_disconnector_ids": {
                "VL_NL_2_380_1_1": "VL_NL_2_380_DISCONNECTOR_3_0",
                "VL_NL_2_380_2_1": "VL_NL_2_380_DISCONNECTOR_3_1",
            },
            "to_busbar_disconnector_ids": {
                "VL_NL_2_380_2_1": "VL_NL_2_380_DISCONNECTOR_4_1",
                "VL_NL_2_380_3_1": "VL_NL_2_380_DISCONNECTOR_4_2",
            },
        },
    }
    materialized_stations = materialize_runtime_bus_groups_from_network_state(network=net, master_data=master_data)
    assert [station.voltage_level_id for station in materialized_stations] == [
        "VL_3W_HV",
        "VL_3W_MV",
        "VL_3W_LV",
        "VL_2W_MV_LV_MV",
        "VL_2W_MV_LV_LV",
        "VL_LV_load",
        "VL_MV_load",
        "VL_MV_svc",
        "VL_MV",
        "VL_2W_MV_HV_MV",
        "VL_2W_MV_HV_MV_INT",
        "VL_2W_MV_HV_MV_INT",
        "VL_2W_MV_HV_HV",
        "VL_HV_vsc",
        "VL_DE_1",
        "VL_DE_1",
        "VL_DE_2",
        "VL_FR_1",
        "VL_FR_1",
        "VL_FR_2",
        "VL_CH_1",
        "VL_NL_380",
        "VL_NL_3W_1_MV",
        "VL_NL_3W_1_LV",
        "VL_NL_3W_2_MV",
        "VL_NL_3W_2_LV",
        "VL_NL_2_380",
        "VL_NL_2_MV",
        "VL_NL_3_380",
        "VL_NL_3_MV",
        "VL_NL_4_380",
        "VL_NL_4_220",
        "VL_NL_4_70",
        "VL_NL_5_380",
        "VL_GB_NL_4_REMOTE_380",
        "VL_GB_1_380",
        "VL_GB_2_380",
        "VL_GB_3_380",
        "VL_GB_4_380",
        "VL_GB_5_380",
        "VL_GB_6_380",
        "VL_GB_7_380",
        "VL_NL_6_380",
    ]
    assert [station.bus_group_id for station in materialized_stations] == [
        "VL_3W_HV_a",
        "VL_3W_MV_a",
        "VL_3W_LV_a",
        "VL_2W_MV_LV_MV_a",
        "VL_2W_MV_LV_LV_a",
        "VL_LV_load_a",
        "VL_MV_load_a",
        "VL_MV_svc_a",
        "VL_MV_a",
        "VL_2W_MV_HV_MV_a",
        "VL_2W_MV_HV_MV_INT_a",
        "VL_2W_MV_HV_MV_INT_b",
        "VL_2W_MV_HV_HV_a",
        "VL_HV_vsc_a",
        "VL_DE_1_a",
        "VL_DE_1_b",
        "VL_DE_2_a",
        "VL_FR_1_a",
        "VL_FR_1_b",
        "VL_FR_2_a",
        "VL_CH_1_a",
        "VL_NL_380_a",
        "VL_NL_3W_1_MV_a",
        "VL_NL_3W_1_LV_a",
        "VL_NL_3W_2_MV_a",
        "VL_NL_3W_2_LV_a",
        "VL_NL_2_380_a",
        "VL_NL_2_MV_a",
        "VL_NL_3_380_a",
        "VL_NL_3_MV_a",
        "VL_NL_4_380_a",
        "VL_NL_4_220_a",
        "VL_NL_4_70_a",
        "VL_NL_5_380_a",
        "VL_GB_NL_4_REMOTE_380_a",
        "VL_GB_1_380_a",
        "VL_GB_2_380_a",
        "VL_GB_3_380_a",
        "VL_GB_4_380_a",
        "VL_GB_5_380_a",
        "VL_GB_6_380_a",
        "VL_GB_7_380_a",
        "VL_NL_6_380_a",
    ]

    station_ids_by_voltage_level: dict[str, list[str]] = {}
    for station in master_data.bus_groups:
        station_ids_by_voltage_level.setdefault(station.voltage_level_id, []).append(station.bus_group_id)

    assert station_ids_by_voltage_level["VL_MV_load"] == ["VL_MV_load_a"]
    assert station_ids_by_voltage_level["VL_2W_MV_HV_MV"] == ["VL_2W_MV_HV_MV_a"]
    assert station_ids_by_voltage_level["VL_2W_MV_HV_MV_INT"] == ["VL_2W_MV_HV_MV_INT_a", "VL_2W_MV_HV_MV_INT_b"]

    master_bus_groups_by_id = {bus_group.bus_group_id: bus_group for bus_group in master_data.bus_groups}

    nbt = net.get_node_breaker_topology("VL_MV_load")
    VL_MV_load_busbars = nbt.nodes[nbt.nodes["connectable_type"] == "BUSBAR_SECTION"]
    assert len(master_bus_groups_by_id["VL_MV_load_a"].busbars) == len(VL_MV_load_busbars)

    nbt = net.get_node_breaker_topology("VL_2W_MV_HV_MV")
    VL_2W_MV_HV_MV_busbars = nbt.nodes[nbt.nodes["connectable_type"] == "BUSBAR_SECTION"]
    assert len(master_bus_groups_by_id["VL_2W_MV_HV_MV_a"].busbars) == len(VL_2W_MV_HV_MV_busbars)

    nbt = net.get_node_breaker_topology("VL_2W_MV_HV_MV_INT")
    VL_2W_MV_HV_MV_INT_busbars = nbt.nodes[nbt.nodes["connectable_type"] == "BUSBAR_SECTION"]
    assert len(master_bus_groups_by_id["VL_2W_MV_HV_MV_INT_a"].busbars) + len(
        master_bus_groups_by_id["VL_2W_MV_HV_MV_INT_b"].busbars
    ) == len(VL_2W_MV_HV_MV_INT_busbars)

    materialized_bus_groups_by_id = {bus_group.bus_group_id: bus_group for bus_group in materialized_stations}
    assert {
        "VL_MV_load_a",
        "VL_2W_MV_HV_MV_a",
        "VL_2W_MV_HV_MV_INT_a",
        "VL_2W_MV_HV_MV_INT_b",
    }.issubset(materialized_bus_groups_by_id)

    for station_id in [
        "VL_MV_load_a",
        "VL_2W_MV_HV_MV_a",
        "VL_2W_MV_HV_MV_INT_a",
        "VL_2W_MV_HV_MV_INT_b",
    ]:
        assert_station_in_network(
            net,
            materialized_bus_groups_by_id[station_id],
            couplers_strict=False,
            assets_strict=False,
            busbars_strict=False,
        )


def test_get_master_asset_topology_reads_node_and_bus_breaker_stations_when_grid_mixed(tmp_path: Path) -> None:
    """Node-breaker voltage levels are read from their switch graph, bus-breaker ones from their bus-breaker buses."""
    network = create_complex_grid_battery_hvdc_svc_3w_trafo()
    network.merge(create_lu_ucte_grid())
    buses = network.get_buses(attributes=["voltage_level_id"])
    masks = powsybl_masks.create_default_network_masks(network)
    masks = replace(masks, relevant_subs=buses["voltage_level_id"].isin(["VL_HV_gen", "1MITTE1"]).to_numpy())
    importer_parameters = ImporterParameters(
        area_settings=AreaSettings(control_area=[""], view_area=[""], nminus1_area=[""]),
        data_folder=tmp_path,
        grid_model_file=tmp_path / "mixed_grid.xiidm",
    )

    master_data = get_master_asset_topology(network=network, network_masks=masks, importer_parameters=importer_parameters)

    assert {bus_group.voltage_level_id for bus_group in master_data.bus_groups} == {"VL_HV_gen", "1MITTE1"}
    asset_ids = [asset.grid_model_id for asset in master_data.branch_assets]
    assert len(asset_ids) == len(set(asset_ids))
    assert {"1NORD_11 1MITTE11 1", "1MITTE12 1STADT11 1"} <= set(asset_ids)
    assert master_data.topology_id == "mixed_grid.xiidm"
