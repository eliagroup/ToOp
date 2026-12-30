# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import pypowsybl
from toop_engine_grid_helpers.powsybl.example_grids import basic_node_breaker_network_powsybl
from toop_engine_importer.pypowsybl_import.cgmes import asset_topology_cgmes
from toop_engine_importer.pypowsybl_import.ucte import asset_topology_ucte


def test_get_bus_info_from_topology_cgmes_lists_the_busbar_sections() -> None:
    network = basic_node_breaker_network_powsybl()
    voltage_level_id = network.get_busbar_sections()["voltage_level_id"].iloc[0]
    elements = network.get_bus_breaker_topology(voltage_level_id).elements

    bus_info = asset_topology_cgmes.get_bus_info_from_topology(network, elements)

    busbar_ids = sorted(elements.index[elements["type"] == "BUSBAR_SECTION"])
    assert bus_info.columns.to_list() == ["grid_model_id", "name", "int_id", "in_service", "bus_id"]
    assert bus_info["grid_model_id"].to_list() == busbar_ids
    assert bus_info["int_id"].to_list() == list(range(len(busbar_ids)))


def test_get_bus_info_from_topology_ucte_keeps_only_the_requested_bus() -> None:
    network = pypowsybl.network.create_ieee14()
    buses = network.get_bus_breaker_topology("VL1").buses
    bus_id = buses["bus_id"].iloc[0]

    bus_info = asset_topology_ucte.get_bus_info_from_topology(buses, bus_id)

    assert bus_info["grid_model_id"].to_list() == buses.index[buses["bus_id"] == bus_id].to_list()
    assert bus_info["in_service"].all()
