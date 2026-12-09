# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Provides routines to apply an asset topology to a powsybl model.

Fundamentally there are two ways to do it: A node/breaker way which just changes switch states and is equivalent to the .dgs
export and a bus/branch way which reassigns the elements to their new locations.

Furthermore, there are two ways to get the switch updates that are needed - either by comparing to the switch state of the
network (this file) or by comparing to the asset topology starting state (export.py). Comparing directly to the grid is safer
in case multiple changes have been made to the grid for some reason.

For the bus/branch way, see the function apply_topology_bus_branch_stations.
the node/breaker way is still TODO.
"""

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pandera.typing as pat
import structlog
from beartype.typing import Literal, Optional
from pypowsybl.network import Network
from toop_engine_grid_helpers.asset_topology_helpers import accumulate_diffs
from toop_engine_grid_helpers.powsybl.powsybl_asset_topo import assert_station_in_network
from toop_engine_interfaces.asset_topology.applied_topology import AppliedStation, RealizedTopology
from toop_engine_interfaces.asset_topology.assets import BusbarCoupler
from toop_engine_interfaces.asset_topology.runtime_topology import RuntimeAssetConnection, RuntimeBusGroup
from toop_engine_interfaces.interface_helpers import get_empty_dataframe_from_model
from toop_engine_interfaces.node_breaker_update import NodeBreakerUpdate, PSTUpdateSchema, SwitchUpdateSchema

logger = structlog.get_logger(__name__)


def _get_bus_group_voltage_level_id(bus_group: RuntimeBusGroup) -> str:
    """Return the voltage-level identifier for one runtime bus group.

    Parameters
    ----------
    bus_group : RuntimeBusGroup
        Runtime bus group whose voltage-level identifier should be resolved.

    Returns
    -------
    str
        Voltage-level identifier stored on the bus group or derived from its synthetic id.

    Raises
    ------
    ValueError
        If the bus group carries neither an explicit voltage-level id nor a derivable synthetic id.
    """
    if bus_group.voltage_level_id is not None:
        return bus_group.voltage_level_id
    if "_" in bus_group.bus_group_id:
        return bus_group.bus_group_id.rsplit("_", 1)[0]
    raise ValueError(f"Bus group {bus_group.bus_group_id} is missing voltage_level_id")


@pa.check_types
def get_coupler_states_from_busbar_couplers(station_couplers: list[BusbarCoupler]) -> pat.DataFrame[SwitchUpdateSchema]:
    """Translate coupler states to the switch-update schema format.

    Parameters
    ----------
    station_couplers : list[BusbarCoupler]
        Couplers whose target open state should be expressed as switch updates.

    Returns
    -------
    pat.DataFrame[SwitchUpdateSchema]
        Switch-update rows containing the desired state for each coupler.

    Raises
    ------
    ValueError
        If a coupler is marked out of service.
    """
    switch_df = get_empty_dataframe_from_model(SwitchUpdateSchema)
    for coupler in station_couplers:
        if not coupler.in_service:
            raise ValueError(f"Coupler {coupler.grid_model_id} is not in service, undefined behavior")
        switch_df.loc[switch_df.shape[0]] = {
            "grid_model_id": coupler.grid_model_id,
            "open": coupler.open,
        }
    switch_df = switch_df.astype({"grid_model_id": str, "open": bool})
    return switch_df


def get_busbar_lookup(bus_group: RuntimeBusGroup) -> dict[int, str]:
    """Map switching-table row indices to bus-group busbar ids.

    Parameters
    ----------
    bus_group : RuntimeBusGroup
        Bus group whose busbar ordering defines the switching-table row order.

    Returns
    -------
    dict[int, str]
        Mapping from switching-table row index to busbar ``grid_model_id``.
    """
    return {index: busbar.grid_model_id for index, busbar in enumerate(bus_group.busbars)}


def _get_asset_busbar_lookup(
    bus_group: RuntimeBusGroup,
    asset_connection: RuntimeAssetConnection,
) -> dict[int, str]:
    """Resolve row-to-busbar ids for one asset connection.

    Simplified split-station actions can compress station rows while keeping per-asset selector
    switch ids that refer to the original physical busbars. In that case the row semantics are
    asset-local and must be recovered from the asset bay ordering instead of the station busbar ids.
    """
    bus_group_busbar_lookup = get_busbar_lookup(bus_group)
    asset_switch_ids = asset_connection.get_busbar_disconnector()
    if asset_switch_ids is None:
        return bus_group_busbar_lookup

    bus_group_busbar_ids = list(bus_group_busbar_lookup.values())
    asset_busbar_ids = list(asset_switch_ids.keys())
    if len(asset_busbar_ids) == len(bus_group_busbar_ids) and not set(bus_group_busbar_ids).issubset(asset_switch_ids):
        return {index: busbar_id for index, busbar_id in enumerate(asset_busbar_ids)}

    return bus_group_busbar_lookup


def _get_branch_switch_states_from_bus_group(
    bus_group: RuntimeBusGroup,
) -> tuple[list[dict[str, str | bool]], list[dict[str, str | bool]]]:
    """Translate branch selector and breaker states of one bus group to switch updates.

    Parameters
    ----------
    bus_group : RuntimeBusGroup
        Bus group whose branch-side switching state should be exported.

    Returns
    -------
    tuple[list[dict[str, str | bool]], list[dict[str, str | bool]]]
        Two lists containing branch reassignment switch states and branch
        disconnection switch states.

    Raises
    ------
    ValueError
        If a branch switching-table column connects the same branch to multiple
        busbars.
    """
    switch_reassignment_list: list[dict[str, str | bool]] = []
    switch_disconnection_list: list[dict[str, str | bool]] = []

    assert bus_group.branch_switching_table.shape[1] == len(bus_group.branch_connections), (
        "The branch switching table has a different number of columns than the branch reassignment list. "
        f"Columns: {bus_group.branch_switching_table.shape[1]}, Assets: {len(bus_group.branch_connections)}"
    )

    for column, asset_connection in enumerate(bus_group.branch_connections):
        busbar_id_dict = _get_asset_busbar_lookup(bus_group, asset_connection)
        asset_switch_ids = asset_connection.get_busbar_disconnector()
        if asset_switch_ids is None:
            continue
        asset_switch_states = bus_group.branch_switching_table[:, column]
        active_busbars = int(asset_switch_states.sum())
        if active_busbars == 1:
            assigned_busbar = int(np.nonzero(asset_switch_states)[0][0])
            for busbar, switch_id in asset_switch_ids.items():
                switch_reassignment_list.append(
                    {
                        "grid_model_id": switch_id,
                        "open": busbar_id_dict[assigned_busbar] != busbar,
                    }
                )
        elif active_busbars == 0:
            asset_bay = asset_connection.asset_bay
            assert asset_bay is not None
            switch_disconnection_list.append(
                {
                    "grid_model_id": asset_bay.breaker_grid_model_id,
                    "open": True,
                }
            )
        else:
            raise ValueError(
                "Switching table column "
                f"{column} has more than one True value: {bus_group.branch_switching_table[:, column]}"
            )

    return switch_reassignment_list, switch_disconnection_list


def _get_injection_switch_states_from_bus_group(
    bus_group: RuntimeBusGroup,
) -> tuple[list[dict[str, str | bool]], list[dict[str, str | bool]]]:
    """Translate injection selector and breaker states of one bus group to switch updates.

    Parameters
    ----------
    bus_group : RuntimeBusGroup
        Bus group whose injection-side switching state should be exported.

    Returns
    -------
    tuple[list[dict[str, str | bool]], list[dict[str, str | bool]]]
        Two lists containing injection reassignment switch states and injection
        disconnection switch states.

    Raises
    ------
    ValueError
        If an injection switching-table column connects the same injection to
        multiple busbars.
    """
    switch_reassignment_list: list[dict[str, str | bool]] = []
    switch_disconnection_list: list[dict[str, str | bool]] = []

    assert bus_group.injection_switching_table.shape[1] == len(bus_group.injection_connections), (
        "The injection switching table has a different number of columns than the injection reassignment list. "
        f"Columns: {bus_group.injection_switching_table.shape[1]}, Assets: {len(bus_group.injection_connections)}"
    )

    for column, asset_connection in enumerate(bus_group.injection_connections):
        busbar_id_dict = _get_asset_busbar_lookup(bus_group, asset_connection)
        asset_switch_ids = asset_connection.get_busbar_disconnector()
        if asset_switch_ids is None:
            continue
        asset_switch_states = bus_group.injection_switching_table[:, column]
        active_busbars = int(asset_switch_states.sum())
        if active_busbars == 1:
            assigned_busbar = int(np.nonzero(asset_switch_states)[0][0])
            for busbar, switch_id in asset_switch_ids.items():
                switch_reassignment_list.append(
                    {
                        "grid_model_id": switch_id,
                        "open": busbar_id_dict[assigned_busbar] != busbar,
                    }
                )
        elif active_busbars == 0:
            asset_bay = asset_connection.asset_bay
            assert asset_bay is not None
            switch_disconnection_list.append(
                {
                    "grid_model_id": asset_bay.breaker_grid_model_id,
                    "open": True,
                }
            )
        else:
            raise ValueError(
                f"Switching table column {column} has more than one True value: "
                f"{bus_group.injection_switching_table[:, column]}"
            )

    return switch_reassignment_list, switch_disconnection_list


@pa.check_types
def get_asset_switch_states_from_bus_group(
    bus_group: RuntimeBusGroup,
) -> tuple[pat.DataFrame[SwitchUpdateSchema], pat.DataFrame[SwitchUpdateSchema]]:
    """Translate bus-group asset switch states to switch-update dataframes.

    Parameters
    ----------
    bus_group : RuntimeBusGroup
        Bus group whose branch and injection switching tables should be exported.

    Returns
    -------
    tuple[pat.DataFrame[SwitchUpdateSchema], pat.DataFrame[SwitchUpdateSchema]]
        Two dataframes containing reassignment-related switch updates and
        disconnection-related switch updates.
    """
    branch_reassignment_list, branch_disconnection_list = _get_branch_switch_states_from_bus_group(
        bus_group=bus_group,
    )
    injection_reassignment_list, injection_disconnection_list = _get_injection_switch_states_from_bus_group(
        bus_group=bus_group,
    )
    switch_reassignment_list = [*branch_reassignment_list, *injection_reassignment_list]
    switch_disconnection_list = [*branch_disconnection_list, *injection_disconnection_list]

    switch_reassignment_df = pd.DataFrame.from_records(switch_reassignment_list, columns=["grid_model_id", "open"])
    switch_disconnection_df = pd.DataFrame.from_records(switch_disconnection_list, columns=["grid_model_id", "open"])
    if switch_reassignment_df.empty:
        switch_reassignment_df = get_empty_dataframe_from_model(SwitchUpdateSchema)
    if switch_disconnection_df.empty:
        switch_disconnection_df = get_empty_dataframe_from_model(SwitchUpdateSchema)
    switch_reassignment_df = switch_reassignment_df.astype({"grid_model_id": str, "open": bool})
    switch_disconnection_df = switch_disconnection_df.astype({"grid_model_id": str, "open": bool})
    return switch_reassignment_df, switch_disconnection_df


@pa.check_types
def get_diff_switch_states(
    network: Network,
    switch_df: pat.DataFrame[SwitchUpdateSchema],
) -> pat.DataFrame[SwitchUpdateSchema]:
    """Filter switch updates down to the ones differing from the network state.

    Parameters
    ----------
    network : Network
        Powsybl network providing the current switch states.
    switch_df : pat.DataFrame[SwitchUpdateSchema]
        Candidate switch updates.

    Returns
    -------
    pat.DataFrame[SwitchUpdateSchema]
        Only the switch updates whose target ``open`` value differs from the
        current network state.

    Raises
    ------
    ValueError
        If a switch id from ``switch_df`` is missing in the network.
    """
    diff_switch_df = switch_df.merge(
        network.get_switches(attributes=["open"]),
        left_on="grid_model_id",
        right_index=True,
        how="left",
        suffixes=("", "_network"),
    )
    if diff_switch_df["open_network"].isna().any():
        raise ValueError(
            "Switch id not found in the network - Switch id: "
            f"{diff_switch_df.loc[diff_switch_df['open_network'].isna(), 'grid_model_id']}"
        )
    diff_switch_df = diff_switch_df[diff_switch_df["open"] != diff_switch_df["open_network"]]
    diff_switch_df = diff_switch_df[["grid_model_id", "open"]]
    diff_switch_df = diff_switch_df.astype({"grid_model_id": str, "open": bool})
    return diff_switch_df


@pa.check_types
def get_changing_switches_from_bus_groups(
    network: Network,
    bus_groups: list[RuntimeBusGroup],
) -> pat.DataFrame[SwitchUpdateSchema]:
    """Get switch updates needed to realize materialized bus groups on a node-breaker network.

    Parameters
    ----------
    network : Network
        Powsybl network whose current switch states act as the reference.
    bus_groups : list[RuntimeBusGroup]
        Materialized bus groups whose couplers and switching tables define the
        target switch states.

    Returns
    -------
    pat.DataFrame[SwitchUpdateSchema]
        Switch updates required to transform the current network state into the
        target node-breaker bus-group states.
    """
    switch_update_df = get_empty_dataframe_from_model(SwitchUpdateSchema)
    for bus_group in bus_groups:
        coupler_df = get_coupler_states_from_busbar_couplers(bus_group.couplers)
        switch_reassignment_df, switch_disconnection_df = get_asset_switch_states_from_bus_group(bus_group)
        bus_group_switch_updates = pd.concat(
            [coupler_df, switch_reassignment_df, switch_disconnection_df],
            ignore_index=True,
        )
        switch_update_df = pd.concat([switch_update_df, bus_group_switch_updates], ignore_index=True)

    if switch_update_df.duplicated(subset=["grid_model_id"]).any():
        logger.warning(
            "Duplicate switch ids found in the switch update schema",
            duplicate_switch_ids=switch_update_df.loc[
                switch_update_df.duplicated(subset=["grid_model_id"]), "grid_model_id"
            ].to_list(),
        )
        switch_update_df = switch_update_df.drop_duplicates(subset=["grid_model_id"])
    switch_update_df = switch_update_df.astype({"grid_model_id": str, "open": bool})
    return get_diff_switch_states(
        network=network,
        switch_df=switch_update_df,
    )


def find_branch(net: Network, elem_id: str, voltage_level_id: str, bus_id: str) -> tuple[bool, bool, Optional[str]]:
    """Find a branch connection in one station and resolve its local orientation.

    It will try to match the branch with two methods. First, the voltage level id is compared.
    However, there are branches which have the same voltage level id on both sides, in which case
    the bus_id is used as a fallback check. This is the case for example on PSTs.

    Parameters
    ----------
    net: Network
        The powsybl network to check the element in
    elem_id: str
        The id of the element to check
    voltage_level_id: str
        The voltage level id of the branch to find out the direction
    bus_id: str
        The id of the busbar to find out the direction, will only be used if the voltage
        level is ambiguous

    Returns
    -------
    bool
        Whether the element is connected.
    bool
        Whether side 1 is on the busbar that was passed in. This is always false if the element
        is not connected.
    Optional[str]
        The bus_breaker_id on the matched branch side. Might be None if the element is not connected.

    Raises
    ------
    ValueError
        If the branch is not found in the station.
    """
    branches_df = net.get_branches(
        attributes=[
            "voltage_level1_id",
            "voltage_level2_id",
            "connected1",
            "connected2",
            "bus1_id",
            "bus2_id",
            "bus_breaker_bus1_id",
            "bus_breaker_bus2_id",
        ]
    )
    if elem_id not in branches_df.index:
        raise ValueError(f"Branch {elem_id} not found in the station, assumed to be in {voltage_level_id}")

    branch_entry = branches_df.loc[elem_id]

    same_vl = branch_entry["voltage_level1_id"] == branch_entry["voltage_level2_id"]

    if (not same_vl and branch_entry["voltage_level1_id"] == voltage_level_id) or branch_entry["bus1_id"] == bus_id:
        return (
            bool(branch_entry["connected1"] and branch_entry["connected2"]),
            True,
            branch_entry["bus_breaker_bus1_id"],
        )

    if (not same_vl and branch_entry["voltage_level2_id"] == voltage_level_id) or branch_entry["bus2_id"] == bus_id:
        return (
            bool(branch_entry["connected1"] and branch_entry["connected2"]),
            False,
            branch_entry["bus_breaker_bus2_id"],
        )

    raise ValueError(f"Branch {elem_id} not found in the station, assumed to be in {voltage_level_id}")


def find_injection(net: Network, elem_id: str, voltage_level_id: str) -> tuple[bool, Optional[str]]:
    """Find an injection connection in one station.

    Parameters
    ----------
    net : Network
        Powsybl network to query.
    elem_id : str
        Injection id to locate.
    voltage_level_id : str
        Voltage level id expected for the injection.

    Returns
    -------
    tuple[bool, Optional[str]]
        Whether the injection is connected and the bus-breaker bus id on which
        it is currently placed.

    Raises
    ------
    ValueError
        If the injection is not present in the expected station.
    """
    injections_df = net.get_injections(attributes=["connected", "voltage_level_id", "bus_id", "bus_breaker_bus_id"])

    if elem_id not in injections_df.index or injections_df.loc[elem_id]["voltage_level_id"] != voltage_level_id:
        raise ValueError(f"Element {elem_id} not found in the station.")

    return bool(injections_df.loc[elem_id]["connected"]), injections_df.loc[elem_id]["bus_breaker_bus_id"]


def move_branch(net: Network, elem_id: str, bus_breaker_id: str, from_end: bool) -> None:
    """Move a branch to a new busbar in the network.

    Parameters
    ----------
    net : Network
        The powsybl network to update in place.
    elem_id : str
        The id of the branch to move.
    bus_breaker_id : str
        The id of the target bus-breaker bus.
    from_end : bool
        Whether the matched station side corresponds to branch end 1.
    """
    if from_end:
        net.update_branches(id=elem_id, bus_breaker_bus1_id=bus_breaker_id, connected1=True)
    else:
        net.update_branches(id=elem_id, bus_breaker_bus2_id=bus_breaker_id, connected2=True)


def disconnect_branch(
    net: Network,
    elem_id: str,
) -> None:
    """Disconnect a branch in the network.

    Parameters
    ----------
    net : Network
        The powsybl network to update in place.
    elem_id : str
        The id of the branch to disconnect.
    """
    net.update_branches(id=elem_id, connected1=False, connected2=False)


def move_injection(
    net: Network,
    elem_id: str,
    bus_breaker_id: str,
) -> None:
    """Move an injection to a new busbar in the network.

    Parameters
    ----------
    net : Network
        The powsybl network to update in place.
    elem_id : str
        The id of the injection to move.
    bus_breaker_id : str
        The id of the target bus-breaker bus.
    """
    net.update_injections(id=elem_id, bus_breaker_bus_id=bus_breaker_id, connected=True)


def disconnect_injection(
    net: Network,
    elem_id: str,
) -> None:
    """Disconnect an injection in the network.

    Parameters
    ----------
    net : Network
        The powsybl network to update in place.
    elem_id : str
        The id of the injection to disconnect.
    """
    net.update_injections(id=elem_id, connected=False)


def _get_target_bus_index(
    station: RuntimeBusGroup,
    switching_column: np.ndarray,
    bus_breaker_id: Optional[str],
) -> int:
    """Resolve the target busbar index for one switching-table column.

    Parameters
    ----------
    station : RuntimeBusGroup
        The bus group whose busbar ordering defines the switching-table row order.
    switching_column : np.ndarray
        One branch or injection switching-table column.
    bus_breaker_id : Optional[str]
        Current bus-breaker id of the asset, if known.

    Returns
    -------
    int
        Index of the target busbar. If the current bus-breaker id matches one of
        the active busbars, that index is preferred; otherwise the first active
        entry is used.
    """
    target_bus_indices = [
        index
        for index, (connected, busbar) in enumerate(zip(switching_column.tolist(), station.busbars, strict=True))
        if connected
        and (busbar.bus_breaker_bus_id if busbar.bus_breaker_bus_id not in {None, ""} else busbar.grid_model_id)
        == bus_breaker_id
    ]
    if len(target_bus_indices) == 1:
        return target_bus_indices[0]
    return int(np.argmax(switching_column))


def _get_bus_group_bus_and_voltage_level_id(net: Network, station: RuntimeBusGroup) -> tuple[str, str]:
    """Resolve the electrical bus id and voltage level id for a runtime bus group."""
    buses_df = net.get_buses(attributes=["voltage_level_id"])

    candidate_bus_ids = [station.bus_group_id, *station.bus_branch_bus_ids]
    candidate_bus_ids.extend(busbar.bus_branch_bus_id for busbar in station.busbars)

    station_bus_id = next((bus_id for bus_id in candidate_bus_ids if bus_id in buses_df.index), None)
    if station_bus_id is None:
        raise KeyError(f"Could not resolve bus id for station {station.bus_group_id}")

    voltage_level_id = station.voltage_level_id or str(buses_df.loc[station_bus_id]["voltage_level_id"])
    return str(station_bus_id), str(voltage_level_id)


def _apply_single_branch_bus_branch(
    net: Network,
    station: RuntimeBusGroup,
    asset_index: int,
) -> tuple[Literal["disconnected", "reassigned", "nothing"], list[tuple[int, int, bool]]]:
    """Reassign or disconnect a single branch connection in a bus/branch topology.

    Parameters
    ----------
    net : Network
        The powsybl network to apply the topology to. It is assumed that the bus group is fully present in the
        network.
    station : RuntimeBusGroup
        The asset-topology bus group in which the branch at position asset_index is applied to the Powsybl network.
    asset_index : int
        The index of the branch connection inside station.branch_connections.

    Returns
    -------
    Literal["disconnected", "reassigned", "nothing"]
        A string indicating whether the branch was disconnected, reassigned or left as is.
    list[tuple[int, int, bool]]
        A list of reassignment diffs for this branch.
    """
    station_bus_id, vl_id = _get_bus_group_bus_and_voltage_level_id(net, station)

    asset = station.branch_connections[asset_index].asset
    switching_column = station.branch_switching_table[:, asset_index]

    is_connected, from_side, bus_breaker_id = find_branch(
        net=net, elem_id=asset.grid_model_id, voltage_level_id=vl_id, bus_id=station_bus_id
    )

    if not np.any(switching_column):
        if is_connected:
            disconnect_branch(net=net, elem_id=asset.grid_model_id)
            return "disconnected", []
        return "nothing", []

    target_bus_index = _get_target_bus_index(station, switching_column, bus_breaker_id)
    target_busbar = station.busbars[target_bus_index]
    target_bus_breaker_id = (
        target_busbar.bus_breaker_bus_id
        if target_busbar.bus_breaker_bus_id not in {None, ""}
        else target_busbar.grid_model_id
    )
    if target_bus_breaker_id == bus_breaker_id:
        return "nothing", []

    move_branch(
        net=net,
        elem_id=asset.grid_model_id,
        bus_breaker_id=target_bus_breaker_id,
        from_end=from_side,
    )
    reassignments = [(asset_index, target_bus_index, True)]

    old_indices = [
        index
        for index, busbar in enumerate(station.busbars)
        if (busbar.bus_breaker_bus_id if busbar.bus_breaker_bus_id not in {None, ""} else busbar.grid_model_id)
        == bus_breaker_id
    ]
    if len(old_indices) == 1:
        reassignments.append((asset_index, old_indices[0], False))

    return "reassigned", reassignments


def apply_single_branch_bus_group(
    net: Network,
    station: RuntimeBusGroup,
) -> tuple[list[int], list[tuple[int, int, bool]]]:
    """Apply all branch connection updates for one bus group in bus/branch topology.

    Parameters
    ----------
    net : Network
        Powsybl network to modify in place.
    station : RuntimeBusGroup
        Bus group whose branch-side topology should be realized.

    Returns
    -------
    tuple[list[int], list[tuple[int, int, bool]]]
        Disconnected branch indices and branch reassignment diffs.
    """
    branch_disconnection_diff: list[int] = []
    branch_reassignment_diff: list[tuple[int, int, bool]] = []

    for asset_index in range(len(station.branch_connections)):
        result, new_reassignments = _apply_single_branch_bus_branch(net, station, asset_index)
        if result == "disconnected":
            branch_disconnection_diff.append(asset_index)
        elif result == "reassigned":
            branch_reassignment_diff.extend(
                [(int(asset_index), int(busbar_index), bool(connected)) for _, busbar_index, connected in new_reassignments]
            )

    return branch_disconnection_diff, branch_reassignment_diff


def _apply_single_injection_bus_branch(
    net: Network,
    station: RuntimeBusGroup,
    asset_index: int,
) -> tuple[Literal["disconnected", "reassigned", "nothing"], list[tuple[int, int, bool]]]:
    """Reassign or disconnect a single injection connection in a bus/branch topology.

    Parameters
    ----------
    net : Network
        The powsybl network to apply the topology to. It is assumed that the bus group is fully present in the
        network.
    station : RuntimeBusGroup
        The asset-topology bus group in which the injection at position asset_index is applied to the Powsybl network.
    asset_index : int
        The index of the injection connection inside station.injection_connections.

    Returns
    -------
    Literal["disconnected", "reassigned", "nothing"]
        A string indicating whether the injection was disconnected, reassigned or left as is.
    list[tuple[int, int, bool]]
        A list of reassignment diffs for this injection.
    """
    _, vl_id = _get_bus_group_bus_and_voltage_level_id(net, station)

    asset = station.injection_connections[asset_index].asset
    switching_column = station.injection_switching_table[:, asset_index]

    is_connected, bus_breaker_id = find_injection(net=net, elem_id=asset.grid_model_id, voltage_level_id=vl_id)

    if not np.any(switching_column):
        if is_connected:
            disconnect_injection(net=net, elem_id=asset.grid_model_id)
            return "disconnected", []
        return "nothing", []

    target_bus_index = _get_target_bus_index(station, switching_column, bus_breaker_id)
    target_busbar = station.busbars[target_bus_index]
    target_bus_breaker_id = (
        target_busbar.bus_breaker_bus_id
        if target_busbar.bus_breaker_bus_id not in {None, ""}
        else target_busbar.grid_model_id
    )
    if target_bus_breaker_id == bus_breaker_id:
        return "nothing", []

    move_injection(
        net=net,
        elem_id=asset.grid_model_id,
        bus_breaker_id=target_bus_breaker_id,
    )
    reassignments = [(asset_index, target_bus_index, True)]

    old_indices = [
        index
        for index, busbar in enumerate(station.busbars)
        if (busbar.bus_breaker_bus_id if busbar.bus_breaker_bus_id not in {None, ""} else busbar.grid_model_id)
        == bus_breaker_id
    ]
    if len(old_indices) == 1:
        reassignments.append((asset_index, old_indices[0], False))

    return "reassigned", reassignments


def apply_single_injection_bus_group(
    net: Network,
    station: RuntimeBusGroup,
) -> tuple[list[int], list[tuple[int, int, bool]]]:
    """Apply all injection connection updates for one bus group in bus/branch topology.

    Parameters
    ----------
    net : Network
        Powsybl network to modify in place.
    station : RuntimeBusGroup
        Bus group whose injection-side topology should be realized.

    Returns
    -------
    tuple[list[int], list[tuple[int, int, bool]]]
        Disconnected injection indices and injection reassignment diffs.
    """
    injection_disconnection_diff: list[int] = []
    injection_reassignment_diff: list[tuple[int, int, bool]] = []

    for asset_index in range(len(station.injection_connections)):
        result, new_reassignments = _apply_single_injection_bus_branch(net, station, asset_index)
        if result == "disconnected":
            injection_disconnection_diff.append(asset_index)
        elif result == "reassigned":
            injection_reassignment_diff.extend(
                [(int(asset_index), int(busbar_index), bool(connected)) for _, busbar_index, connected in new_reassignments]
            )

    return injection_disconnection_diff, injection_reassignment_diff


def set_coupler(
    net: Network,
    coupler_id: str,
    target_state: bool,
) -> bool:
    """Set the state of a coupler in the network.

    Parameters
    ----------
    net : Network
        The powsybl network to switch the coupler in, modified in place.
    coupler_id : str
        The id of the coupler to switch, expected in ``net.get_switches()``.
    target_state : bool
        Target switch state, ``True`` for open and ``False`` for closed.

    Returns
    -------
    bool
        ``True`` if the coupler was switched, ``False`` if it already had the target state.

    Raises
    ------
    ValueError
        If the coupler is missing in the network.
    """
    switches_df = net.get_switches(attributes=["open"])
    if coupler_id not in switches_df.index:
        raise ValueError(f"Coupler {coupler_id} not found in the network")
    if switches_df.loc[coupler_id]["open"] == target_state:
        return False
    net.update_switches(id=coupler_id, open=target_state)
    return True


def apply_bus_group_bus_branch(net: Network, station: RuntimeBusGroup) -> AppliedStation:
    """Apply a bus-group topology to a Powsybl model in bus/branch format.

    This assumes the physical grid is in bus/branch format and the busbars in the bus group are the same as in
    the asset topology, just that the assets are not yet on their spot and the busbar couplers are not yet correctly switched

    Parameters
    ----------
    net : Network
        The Powsybl network to apply the topology to. It is assumed that the bus-group name corresponds to a busbar id in the
        network (busbar in terms of net.get_buses()) and that the bus-breaker buses are in the same voltage level as that
        busbar. Furthermore, we assume to find the bus-breaker buses in the voltage level to represent the busbars in the
        asset topology. If there are more buses, these additional buses will be ignored, if there are fewer buses, an
        exception is raised. Will be modified in-place.
    station : RuntimeBusGroup
        The asset-topology bus group. The split branch and injection switching
        tables, plus the coupler states, are applied to the matched bus group in
        the powsybl grid.

    Returns
    -------
    AppliedStation
        The realized bus-group object containing the input bus group plus a diff of switched couplers, reassignments and
        disconnections.

    Raises
    ------
    ValueError
        If the bus group is not in the network or if some of its assets or busbars are missing
    """
    assert_station_in_network(net, station, couplers_strict=False, assets_strict=False, busbars_strict=False)

    coupler_diff = []
    branch_disconnection_diff, branch_reassignment_diff = apply_single_branch_bus_group(net, station)
    injection_disconnection_diff, injection_reassignment_diff = apply_single_injection_bus_group(net, station)

    for coupler in station.couplers:
        if set_coupler(net, coupler.grid_model_id, coupler.open):
            coupler_diff.append(coupler)

    return AppliedStation(
        bus_group=station,
        coupler_diff=coupler_diff,
        branch_reassignment_diff=branch_reassignment_diff,
        injection_reassignment_diff=injection_reassignment_diff,
        branch_disconnection_diff=branch_disconnection_diff,
        injection_disconnection_diff=injection_disconnection_diff,
    )


def apply_topology_bus_branch_bus_groups(
    net: Network,
    stations: list[RuntimeBusGroup],
) -> RealizedTopology:
    """Apply materialized bus groups to a bus/branch Powsybl network and return the diff.

    Parameters
    ----------
    net : Network
        The Powsybl network to apply the bus-group states to. Will be modified in-place.
    stations : list[RuntimeBusGroup]
        Materialized bus groups whose switching state should be realized on the network.

    Returns
    -------
    RealizedTopology
        The realized topology object containing the applied bus groups plus the
        coupler, reassignment, and disconnection diffs.
    """
    realized_stations = [apply_bus_group_bus_branch(net, station) for station in stations]

    (
        coupler_diff,
        branch_reassignment_diff,
        injection_reassignment_diff,
        branch_disconnection_diff,
        injection_disconnection_diff,
    ) = accumulate_diffs(realized_stations)

    return RealizedTopology(
        topology=None,
        bus_groups=[realized_station.bus_group for realized_station in realized_stations],
        coupler_diff=coupler_diff,
        branch_reassignment_diff=branch_reassignment_diff,
        injection_reassignment_diff=injection_reassignment_diff,
        branch_disconnection_diff=branch_disconnection_diff,
        injection_disconnection_diff=injection_disconnection_diff,
    )


@pa.check_types
def apply_node_breaker_bus_groups(net: Network, stations: list[RuntimeBusGroup]) -> pa.typing.DataFrame[SwitchUpdateSchema]:
    """Apply materialized bus-group states to a node-breaker Powsybl network.

    Parameters
    ----------
    net : Network
        The powsybl network to modify, will be modified in place.
    stations : list[RuntimeBusGroup]
        Materialized bus groups whose switch states should be applied.

    Returns
    -------
    pa.typing.DataFrame[SwitchUpdateSchema]
        The dataframe of switches that were updated.
    """
    switch_update_df = get_changing_switches_from_bus_groups(network=net, bus_groups=stations)
    switch_update_df.rename(columns={"grid_model_id": "id"}, inplace=True)
    switch_update_df.set_index("id", inplace=True)
    net.update_switches(switch_update_df)
    switch_update_df.reset_index(inplace=True)
    switch_update_df.rename(columns={"id": "grid_model_id"}, inplace=True)
    return switch_update_df


def apply_pst_updates(net: Network, pst_updates: pat.DataFrame[PSTUpdateSchema]) -> None:
    """Set the taps of the phase tap changers of PSTs.

    Parameters
    ----------
    net : Network
        The powsybl network to modify. Will be modified in-place.
    pst_updates : pat.DataFrame[PSTUpdateSchema]
        The PSTs to set and their absolute taps.

    Raises
    ------
    ValueError
        If a transformer has no phase tap changer. powsybl would only fail with a NullPointerException.
    """
    if pst_updates.empty:
        return
    phase_tap_changers = net.get_phase_tap_changers(attributes=[]).index
    missing = sorted(set(pst_updates["grid_model_id"]) - set(phase_tap_changers))
    if missing:
        raise ValueError(f"Transformer {', '.join(missing)} has no phase tap changer")
    net.update_phase_tap_changers(id=pst_updates["grid_model_id"].tolist(), tap=pst_updates["tap"].tolist())


def apply_node_breaker_updates(net: Network, node_breaker_updates: NodeBreakerUpdate) -> None:
    """Apply the switch changes and PST taps of a node-breaker update to a powsybl network.

    The update does not need the action set, so it can realize any topology of a node-breaker grid. Its metadata does
    not change what is applied.

    Parameters
    ----------
    net : Network
        The powsybl network to modify. Will be modified in-place.
    node_breaker_updates : NodeBreakerUpdate
        The switches to open or close and the PSTs to set.

    Raises
    ------
    ValueError
        If a transformer has no phase tap changer.
    """
    switch_updates = node_breaker_updates.switch_updates
    if not switch_updates.empty:
        net.update_switches(id=switch_updates["grid_model_id"].tolist(), open=switch_updates["open"].tolist())
    apply_pst_updates(net, node_breaker_updates.pst_updates)


def is_node_breaker_grid(net: Network, relevant_voltage_level_id: Optional[str] = None) -> bool:
    """Check if the network is in node-breaker format.

    Parameters
    ----------
    net : Network
        The powsybl network to check.
    relevant_voltage_level_id : Optional[str]
        Any relevant voltage level id to check. It is possible that a grid has a mix of node-breaker and bus/branch but
        the relevant bus groups should be uniform in one of the two formats.

    Returns
    -------
    bool
        True if the network is in node-breaker format, False otherwise.
    """
    voltage_levels = net.get_voltage_levels(attributes=["topology_kind"])

    if relevant_voltage_level_id is None:
        voltage_level_id = voltage_levels.index[0]
    elif relevant_voltage_level_id in voltage_levels.index:
        voltage_level_id = relevant_voltage_level_id
    else:
        raise KeyError(relevant_voltage_level_id)

    return voltage_levels.loc[voltage_level_id]["topology_kind"] == "NODE_BREAKER"


def apply_bus_group(
    net: Network,
    station: RuntimeBusGroup,
) -> pa.typing.DataFrame[SwitchUpdateSchema] | AppliedStation:
    """Apply a bus-group topology to a Powsybl model.

    This applies the bus-group topology to the network. If the network is in bus/branch format, it returns the
    realized bus group. If the network is in node/breaker format, it returns the switch update dataframe.

    Parameters
    ----------
    net : Network
        The Powsybl network to apply the topology to. It is assumed that the bus-group name corresponds to a busbar id in the
        network (busbar in terms of net.get_buses()) and that the bus-breaker buses are in the same voltage level as that
        busbar. Furthermore, we assume to find the bus-breaker buses in the voltage level to represent the busbars in the
        asset topology. If there are more buses, these additional buses will be ignored, if there are fewer buses, an
        exception is raised. Will be modified in-place.
    station : RuntimeBusGroup
        Runtime materialized bus group to apply directly.

    Returns
    -------
    Union[pa.typing.DataFrame[SwitchUpdateSchema], AppliedStation]
        The realized station object which contains the input station plus a diff of switched couplers, reassignments and
        disconnections or a dataframe of switches that were updated.

    Raises
    ------
    ValueError
        If the station cannot be matched into the expected powsybl representation.
    """
    materialized_station = station.model_copy(deep=True)

    relevant_voltage_level_id = materialized_station.voltage_level_id

    if is_node_breaker_grid(net=net, relevant_voltage_level_id=relevant_voltage_level_id):
        return apply_node_breaker_bus_groups(
            net=net,
            stations=[materialized_station],
        )
    return apply_bus_group_bus_branch(net=net, station=materialized_station)
