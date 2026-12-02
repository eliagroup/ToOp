# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Find the relevant stations of a grid, for node-breaker and bus-breaker voltage levels alike.

The physical busbars of a node-breaker voltage level are its busbar sections; the physical busbars of a bus-breaker
voltage level are its bus-breaker buses. Apart from that, both kinds follow the same rules.
"""

import pandas as pd
from beartype.typing import Optional, Sequence
from pypowsybl.network.impl.network import Network
from toop_engine_grid_helpers.powsybl.powsybl_helpers import get_voltage_level_ids_in_area
from toop_engine_interfaces.asset_topology.asset_types import AssetBranchTypePowsybl, AssetInjectionTypePowsybl
from toop_engine_interfaces.messages.preprocess.preprocess_commands import RelevantStationRules


def get_potentially_relevant_voltage_levels(
    net: Network,
    area_codes: Sequence[str],
    cutoff_voltage: int,
    select_by_voltage_level_id_list: Optional[list[str]] = None,
) -> list[str]:
    """Get the voltage levels in the area at or above the cutoff voltage.

    Parameters
    ----------
    net: Network
        The network to analyze.
    area_codes: Sequence[str]
        The area codes, see ``AreaSettings``.
    cutoff_voltage: int
        The minimal nominal voltage of a relevant voltage level.
    select_by_voltage_level_id_list: Optional[list[str]]
        If given, the existing voltage levels of this list, instead of the area and the cutoff voltage.

    Returns
    -------
    list[str]
        The voltage level ids, in the order of ``net.get_voltage_levels()``, or of the given list.
    """
    voltage_levels = net.get_voltage_levels(attributes=["nominal_v"])
    if select_by_voltage_level_id_list is not None:
        return [
            voltage_level_id
            for voltage_level_id in select_by_voltage_level_id_list
            if voltage_level_id in voltage_levels.index
        ]
    in_area = voltage_levels.index.isin(get_voltage_level_ids_in_area(net, area_codes))
    return voltage_levels.index[in_area & (voltage_levels["nominal_v"] >= cutoff_voltage)].tolist()


def get_most_connected_bus_at_voltage_level(
    voltage_level_id: str,
    net: Network,
    relevant_station_rules: RelevantStationRules,
    busbar_section_bus_ids: Optional[pd.Series] = None,
) -> Optional[str]:
    """Get the bus with the most physical busbars at the voltage level, if the voltage level passes the station rules.

    A voltage level is a relevant station if it has at least one breaker, at least ``min_busbars`` physical busbars,
    more physical busbars than buses, and enough connected branches and elements.

    Parameters
    ----------
    voltage_level_id: str
        The voltage level to analyze.
    net: Network
        The network to analyze.
    relevant_station_rules: RelevantStationRules
        The rules a relevant station has to pass.
    busbar_section_bus_ids: Optional[pd.Series]
        The bus id of every busbar section of the network, indexed by busbar section id. Loaded if not given.

    Returns
    -------
    Optional[str]
        The bus with the most physical busbars, or None if the voltage level is not a relevant station.
    """
    bus_breaker_topology = net.get_bus_breaker_topology(voltage_level_id)
    if not (bus_breaker_topology.switches["kind"] == "BREAKER").any():
        return None

    topology_kind = net.get_voltage_levels(attributes=["topology_kind"]).loc[voltage_level_id, "topology_kind"]
    if topology_kind == "NODE_BREAKER":
        if busbar_section_bus_ids is None:
            busbar_section_bus_ids = net.get_busbar_sections(attributes=["bus_id"])["bus_id"]
        nodes = net.get_node_breaker_topology(voltage_level_id).nodes
        busbar_section_ids = nodes.loc[nodes["connectable_type"] == "BUSBAR_SECTION", "connectable_id"]
        busbar_bus_ids = busbar_section_bus_ids.reindex(busbar_section_ids).fillna("")
    else:
        busbar_bus_ids = bus_breaker_topology.buses["bus_id"]

    n_busbars = len(busbar_bus_ids)
    n_buses = busbar_bus_ids.nunique()
    if n_busbars < relevant_station_rules.min_busbars or n_busbars - 1 < n_buses:
        return None
    element_types = bus_breaker_topology.elements["type"]
    branch_types = list(AssetBranchTypePowsybl.__args__)
    element_types_allowed = branch_types + list(AssetInjectionTypePowsybl.__args__)
    if element_types.isin(element_types_allowed).sum() < relevant_station_rules.min_connected_elements:
        return None
    if element_types.isin(branch_types).sum() < relevant_station_rules.min_connected_branches:
        return None

    busbars_per_bus = busbar_bus_ids[busbar_bus_ids != ""].value_counts()
    busbars_per_bus = busbars_per_bus[busbars_per_bus > 1]
    if busbars_per_bus.empty:
        return None
    return str(busbars_per_bus.index[0])


def get_switchable_buses(
    net: Network,
    area_codes: Sequence[str],
    cutoff_voltage: int = 220,
    select_by_voltage_level_id_list: Optional[list[str]] = None,
    relevant_station_rules: Optional[RelevantStationRules] = None,
) -> list[str]:
    """Return the most connected bus of every relevant station in the area.

    Parameters
    ----------
    net: Network
        The network to analyze.
    area_codes: Sequence[str]
        The area codes of the control area, see ``AreaSettings``.
    cutoff_voltage: int
        The minimal nominal voltage of a relevant station. Defaults to 220.
    select_by_voltage_level_id_list: Optional[list[str]]
        If given, only these voltage levels are considered, instead of the area and the cutoff voltage.
    relevant_station_rules: Optional[RelevantStationRules]
        The rules a relevant station has to pass. The default rules if None.

    Returns
    -------
    list[str]
        The bus ids, one per relevant station.
    """
    if relevant_station_rules is None:
        relevant_station_rules = RelevantStationRules()
    busbar_section_bus_ids = net.get_busbar_sections(attributes=["bus_id"])["bus_id"]
    switchable_buses = []
    for voltage_level_id in get_potentially_relevant_voltage_levels(
        net, area_codes, cutoff_voltage, select_by_voltage_level_id_list
    ):
        bus = get_most_connected_bus_at_voltage_level(
            voltage_level_id=voltage_level_id,
            net=net,
            relevant_station_rules=relevant_station_rules,
            busbar_section_bus_ids=busbar_section_bus_ids,
        )
        if bus is not None:
            switchable_buses.append(bus)
    return switchable_buses
