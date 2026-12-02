# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from copy import deepcopy

import pypowsybl
import pytest
from pypowsybl.network import Network
from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    create_lu_ucte_grid,
)
from toop_engine_importer.pypowsybl_import.relevant_stations import (
    get_potentially_relevant_voltage_levels,
    get_switchable_buses,
)
from toop_engine_interfaces.messages.preprocess.preprocess_commands import RelevantStationRules


@pytest.fixture
def lu_grid() -> Network:
    return create_lu_ucte_grid()


@pytest.mark.parametrize("area_codes", [["1"], ["LU"], [""]])
def test_get_switchable_buses_returns_the_coupled_bus_breaker_station_when_lu_ucte_grid(
    lu_grid: Network, area_codes: list[str]
) -> None:
    """Only 1MITTE1 has a breaker; its two bus-breaker buses are its busbars."""
    assert get_switchable_buses(lu_grid, area_codes) == ["1MITTE1_0"]


def test_get_switchable_buses_returns_nothing_when_area_has_no_matching_substation(lu_grid: Network) -> None:
    assert get_switchable_buses(lu_grid, ["D8", "BE"]) == []


def test_get_switchable_buses_applies_relevant_station_rules_when_bus_breaker(lu_grid: Network) -> None:
    """1MITTE1 has 5 lines, so it fails a rule asking for 6 branches."""
    rules = RelevantStationRules(min_connected_branches=6, min_connected_elements=6)

    assert get_switchable_buses(lu_grid, ["1"], relevant_station_rules=rules) == []


def test_get_switchable_buses_returns_nothing_when_bus_breaker_station_has_no_switch(lu_grid: Network) -> None:
    lu_grid.remove_elements(["1MITTE11 1MITTE12 1"])

    assert get_switchable_buses(lu_grid, ["1"]) == []


def test_get_switchable_buses_returns_only_lu_station_when_grids_are_merged(lu_grid: Network) -> None:
    """In a merged grid, node-breaker and bus-breaker voltage levels are read side by side."""
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    net.merge(lu_grid)
    node_breaker_only = get_switchable_buses(create_complex_grid_battery_hvdc_svc_3w_trafo(), [""])

    assert get_switchable_buses(net, ["LU"]) == ["1MITTE1_0"]
    assert set(get_switchable_buses(net, [""])) == {*node_breaker_only, "1MITTE1_0"}


def test_get_switchable_buses_takes_listed_voltage_levels_when_selected(lu_grid: Network) -> None:
    """The voltage-level list replaces area and cutoff, but the station rules still apply."""
    selected = ["1MITTE1", "1NORD_1", "missing"]

    assert get_switchable_buses(lu_grid, ["D8"], cutoff_voltage=1000, select_by_voltage_level_id_list=selected) == [
        "1MITTE1_0"
    ]


def test_get_switchable_buses_returns_the_two_busbar_station_when_node_breaker_rules_relaxed() -> None:
    """S1VL2 is the only voltage level with two busbar sections; it has a single branch."""
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    relaxed_rules = RelevantStationRules(min_connected_branches=1, min_connected_elements=1)

    assert get_switchable_buses(net, [""], cutoff_voltage=0) == []
    assert get_switchable_buses(net, [""], cutoff_voltage=0, relevant_station_rules=relaxed_rules) == ["S1VL2_0"]


def test_get_potentially_relevant_voltage_levels_matches_area_and_cutoff_when_mixed_codes(lu_grid: Network) -> None:
    lu_grid.update_voltage_levels(id="1SUED_1", nominal_v=220.0)

    assert get_potentially_relevant_voltage_levels(lu_grid, ["1"], cutoff_voltage=380) == [
        "1NORD_1",
        "1MITTE1",
        "1STADT1",
        "1WEST_1",
        "1OST__1",
    ]


def test_get_switchable_buses_keeps_node_breaker_results_when_ported_from_cgmes_rule(
    basic_node_breaker_network_powsybl_grid: Network,
) -> None:
    """The node-breaker results of the former CGMES rule, unchanged."""
    net = deepcopy(basic_node_breaker_network_powsybl_grid)
    expected = ["VL1_0", "VL2_0", "VL3_0"]

    assert get_switchable_buses(net, area_codes=["BE"]) == expected
    assert (
        get_switchable_buses(
            net, area_codes=["DE"], cutoff_voltage=1000, select_by_voltage_level_id_list=["VL1", "VL2", "VL3"]
        )
        == expected
    )
    assert (
        get_switchable_buses(net, area_codes=["DE"], cutoff_voltage=1000, select_by_voltage_level_id_list=["VL1", "VL2"])
        == expected[:-1]
    )
    net.update_switches(id="VL2_BREAKER", open=True)
    net.update_switches(id="VL2_BREAKER#0", open=True)
    assert get_switchable_buses(net, area_codes=["BE"]) == ["VL1_0", "VL3_0"]
