# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0


import numpy as np
import pytest
from toop_engine_dc_solver.export.disconnection_switch_updates import (
    get_changing_switches_from_disconnections,
    get_disconnected_asset_ids,
)
from toop_engine_dc_solver.postprocess.apply_asset_topo_powsybl import get_changing_switches_from_bus_groups
from toop_engine_interfaces.asset_topology.simplified_runtime_topology import to_simplified_bus_group
from toop_engine_interfaces.nminus1_definition import GridElement
from toop_engine_interfaces.node_breaker_update import SwitchUpdateSchema


def simplify_station(station):
    return to_simplified_bus_group(station)


def simplify_stations(stations):
    return [simplify_station(station) for station in stations]


def test_get_disconnected_asset_ids_returns_asset_bays_by_disconnection_id(basic_node_breaker_topology) -> None:
    starting_stations = simplify_stations(basic_node_breaker_topology)
    disconnections = [
        GridElement(id="L8", name="", type="LINE", kind="branch"),
        GridElement(id="missing", name="", type="LINE", kind="branch"),
    ]

    result = get_disconnected_asset_ids(
        bus_groups=starting_stations,
        disconnections=disconnections,
    )

    assert set(result) == {"L8", "missing"}
    assert [asset_bay.breaker_grid_model_id for asset_bay in result["L8"]] == ["L82_BREAKER"]
    assert result["missing"] == []


def test_get_changing_switches_from_disconnections_raises_when_a_disconnected_branch_has_no_breaker() -> None:
    disconnections = [GridElement(id="L8", name="Line 8", type="LINE", kind="branch")]

    with pytest.raises(ValueError, match="Disconnection of L8 cannot be exported"):
        get_changing_switches_from_disconnections(starting_bus_groups=[], disconnections=disconnections)


def test_get_changing_switches_from_disconnections_matches_network_diff(
    basic_node_breaker_grid_v1,
    basic_node_breaker_topology,
) -> None:
    net = basic_node_breaker_grid_v1
    topology_stations = simplify_stations(basic_node_breaker_topology)
    target_station = topology_stations[0]
    starting_station = target_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in target_station.couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    target_station = topology_stations[0]
    starting_station = target_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in target_station.couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    disconnections = [GridElement(id="L8", name="", type="LINE", kind="branch")]

    expected = get_changing_switches_from_bus_groups(network=net, bus_groups=[target_station])
    result = get_changing_switches_from_disconnections(
        starting_bus_groups=[starting_station],
        disconnections=disconnections,
    )

    SwitchUpdateSchema.validate(result)
    expected_disconnection_switches = expected.loc[expected["grid_model_id"] == "L82_BREAKER"]
    assert result.drop(columns="role").reset_index(drop=True).equals(expected_disconnection_switches.reset_index(drop=True))
    assert result["role"].tolist() == ["asset_breaker"]
