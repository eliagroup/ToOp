# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import pypowsybl
import pytest
from toop_engine_grid_helpers.powsybl.outage_groups import get_node_breaker_graph, get_outage_groups


@pytest.fixture
def network() -> pypowsybl.network.Network:
    return pypowsybl.network.create_four_substations_node_breaker_network()


@pytest.fixture
def mixed_network(network: pypowsybl.network.Network) -> pypowsybl.network.Network:
    """The four substations grid with a bus-breaker voltage level, fed by a line from a new bay in S1VL2."""
    network.create_voltage_levels(id="BBVL", substation_id="S1", topology_kind="BUS_BREAKER", nominal_v=400)
    network.create_buses(id="BB1", voltage_level_id="BBVL")
    network.create_buses(id="BB2", voltage_level_id="BBVL")
    network.create_switches(id="BBSW", voltage_level_id="BBVL", bus1_id="BB1", bus2_id="BB2", kind="BREAKER")
    network.create_loads(id="BBLOAD", voltage_level_id="BBVL", bus_id="BB2", p0=1, q0=1)
    network.create_switches(
        id=["S1VL2_BBLINE_DISCONNECTOR", "S1VL2_BBLINE_BREAKER"],
        voltage_level_id=["S1VL2", "S1VL2"],
        node1=[0, 40],
        node2=[40, 41],
        kind=["DISCONNECTOR", "BREAKER"],
        open=[False, False],
    )
    network.create_lines(
        id="BBLINE", voltage_level1_id="S1VL2", node1=41, voltage_level2_id="BBVL", bus2_id="BB1", r=1, x=10
    )
    return network


@pytest.fixture
def tie_line_network(network: pypowsybl.network.Network) -> pypowsybl.network.Network:
    """The four substations grid with a tie line between new bays in S1VL1 and S4VL1."""
    network.create_switches(
        id=["S1VL1_TIE_DISCONNECTOR", "S1VL1_TIE_BREAKER", "S4VL1_TIE_DISCONNECTOR", "S4VL1_TIE_BREAKER"],
        voltage_level_id=["S1VL1", "S1VL1", "S4VL1", "S4VL1"],
        node1=[0, 40, 0, 40],
        node2=[40, 41, 40, 41],
        kind=["DISCONNECTOR", "BREAKER", "DISCONNECTOR", "BREAKER"],
        open=[False] * 4,
    )
    network.create_boundary_lines(
        id=["TIE_HALF1", "TIE_HALF2"],
        voltage_level_id=["S1VL1", "S4VL1"],
        node=[41, 41],
        p0=[0, 0],
        q0=[0, 0],
        r=[1, 1],
        x=[10, 10],
        g=[0, 0],
        b=[0, 0],
        pairing_key=["XNODE", "XNODE"],
    )
    network.create_tie_lines(id="TIE", boundary_line1_id="TIE_HALF1", boundary_line2_id="TIE_HALF2")
    return network


def _terminal_buses(network: pypowsybl.network.Network) -> dict[str, set[str]]:
    buses: dict[str, set[str]] = {}
    for element_id, bus_id in network.get_terminals(attributes=["bus_id"])["bus_id"].items():
        buses.setdefault(element_id, set()).add(bus_id)
    return buses


def test_get_node_breaker_graph_numbers_nodes_network_wide(network: pypowsybl.network.Network) -> None:
    graph = get_node_breaker_graph(network)

    assert graph.n_nodes == 54
    assert graph.node_voltage_level.value_counts().to_dict() == {
        "S1VL2": 24,
        "S3VL1": 11,
        "S2VL1": 7,
        "S4VL1": 7,
        "S1VL1": 5,
    }
    line_nodes = graph.terminals.loc[graph.terminals["connectable_id"] == "LINE_S2S3", "node"].tolist()
    assert graph.node_voltage_level.iloc[line_nodes].tolist() == ["S2VL1", "S3VL1"]
    assert graph.switches[["node1", "node2"]].to_numpy().max() == 53


def test_get_node_breaker_graph_skips_a_voltage_level_without_nodes(network: pypowsybl.network.Network) -> None:
    network.create_voltage_levels(id="EMPTY", substation_id="S1", topology_kind="NODE_BREAKER", nominal_v=110)

    assert get_node_breaker_graph(network).n_nodes == 54
    assert get_outage_groups(network, ["LINE_S2S3"]).outage(["LINE_S2S3"])[1] == [
        "S2VL1_LINES2S3_BREAKER",
        "S3VL1_LINES2S3_BREAKER",
        "LINE_S2S3",
    ]


def test_get_node_breaker_graph_gives_bus_breaker_terminals_their_own_node() -> None:
    network = pypowsybl.network.create_ieee14()

    graph = get_node_breaker_graph(network)

    assert graph.n_nodes == len(network.get_terminals())
    assert graph.terminals["node"].tolist() == list(range(graph.n_nodes))
    assert len(graph.switches) == 0


@pytest.mark.parametrize(
    ("element_id", "breakers"),
    [
        ("LINE_S2S3", ["S2VL1_LINES2S3_BREAKER", "S3VL1_LINES2S3_BREAKER"]),
        ("LINE_S3S4", ["S3VL1_LINES3S4_BREAKER", "S4VL1_LINES3S4_BREAKER"]),
        ("TWT", ["S1VL1_TWT_BREAKER", "S1VL2_TWT_BREAKER"]),
        ("GH1", ["S1VL2_GH1_BREAKER"]),
        ("LD1", ["S1VL1_LD1_BREAKER"]),
        (
            "S1VL2_BBS1",
            [
                "S1VL2_COUPLER",
                "S1VL2_GH1_BREAKER",
                "S1VL2_GH2_BREAKER",
                "S1VL2_GH3_BREAKER",
                "S1VL2_SHUNT_BREAKER",
                "S1VL2_TWT_BREAKER",
            ],
        ),
    ],
)
def test_get_outage_groups_breakers_isolate_the_group(
    network: pypowsybl.network.Network, element_id: str, breakers: list[str]
) -> None:
    groups = get_outage_groups(network, [element_id])
    (group,) = groups.groups_of_element[element_id]
    assert groups.breakers[group] == breakers
    assert element_id in groups.elements[group]

    network.update_switches(id=breakers, open=[True] * len(breakers))

    # No bus of the group carries an element from outside the group
    buses = _terminal_buses(network)
    group_buses = {bus for member in groups.elements[group] for bus in buses[member]} - {""}
    outside = set(buses) - set(groups.elements[group])
    assert not any(buses[element] & group_buses for element in outside)


def test_get_outage_groups_joins_the_ends_of_a_line(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["LINE_S2S3"])

    (group,) = groups.groups_of_element["LINE_S2S3"]
    graph = get_node_breaker_graph(network)
    assert set(graph.node_voltage_level.iloc[groups.nodes[group]]) == {"S2VL1", "S3VL1"}
    assert groups.elements[group] == ["LINE_S2S3"]


def test_get_outage_groups_keeps_a_group_at_each_end_of_a_non_propagating_line(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["LINE_S2S3"], non_propagating_ids=["LINE_S2S3"])

    group_ids = groups.groups_of_element["LINE_S2S3"]
    graph = get_node_breaker_graph(network)
    assert [set(graph.node_voltage_level.iloc[groups.nodes[group]]) for group in group_ids] == [{"S2VL1"}, {"S3VL1"}]
    assert groups.outage(["LINE_S2S3"]) == (
        list(group_ids),
        ["S2VL1_LINES2S3_BREAKER", "S3VL1_LINES2S3_BREAKER", "LINE_S2S3"],
    )


def test_get_outage_groups_gives_a_switch_its_own_group(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["S1VL1_LD1_BREAKER", "LINE_S3S4"])

    (group,) = groups.groups_of_element["S1VL1_LD1_BREAKER"]
    assert groups.elements[group] == ["S1VL1_LD1_BREAKER"]
    assert groups.breakers[group] == []
    assert group not in groups.groups_of_element["LINE_S3S4"]


def test_get_outage_groups_leaves_out_ids_that_are_not_in_the_network(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["NOT_THERE", "LINE_S3S4"])

    assert list(groups.groups_of_element) == ["LINE_S3S4"]


def test_get_outage_groups_returns_no_groups_without_element_ids(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, [])

    assert groups.groups_of_element == {}
    assert groups.elements == {}


def test_get_outage_groups_clears_both_converter_stations_of_an_hvdc_line(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["HVDC1", "VSC1"])

    assert groups.groups_of_element["HVDC1"] == groups.groups_of_element["VSC1"]
    assert groups.outage(["HVDC1"])[1] == ["S1VL2_VSC1_BREAKER", "S2VL1_VSC2_BREAKER", "VSC1", "VSC2"]


def test_get_outage_groups_clears_both_halves_of_a_tie_line(tie_line_network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(tie_line_network, ["TIE", "TIE_HALF1", "TIE_HALF2"])

    assert groups.groups_of_element["TIE"] == groups.groups_of_element["TIE_HALF1"] == groups.groups_of_element["TIE_HALF2"]
    assert groups.outage(["TIE"])[1] == ["S1VL1_TIE_BREAKER", "S4VL1_TIE_BREAKER", "TIE_HALF1", "TIE_HALF2"]


def test_get_outage_groups_groups_an_element_by_itself_in_a_bus_breaker_network() -> None:
    network = pypowsybl.network.create_ieee14()

    groups = get_outage_groups(network, ["L1-2-1", "B1-G"])

    line_groups, generator_groups = groups.groups_of_element["L1-2-1"], groups.groups_of_element["B1-G"]
    assert len(line_groups) == 1
    assert line_groups != generator_groups
    assert groups.outage(["L1-2-1"]) == (list(line_groups), ["L1-2-1"])
    assert groups.outage(["B1-G"]) == (list(generator_groups), ["B1-G"])


def test_get_outage_groups_stops_a_line_group_at_a_bus_breaker_voltage_level(
    mixed_network: pypowsybl.network.Network,
) -> None:
    groups = get_outage_groups(mixed_network, ["BBLINE", "BBLOAD", "BBSW"])

    assert groups.outage(["BBLINE"])[1] == ["S1VL2_BBLINE_BREAKER", "BBLINE"]
    assert groups.outage(["BBLOAD"])[1] == ["BBLOAD"]
    assert groups.outage(["BBSW"])[1] == ["BBSW"]


def test_outage_lists_breakers_then_elements(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["LINE_S3S4", "LD1"])

    group_ids, ids = groups.outage(["LINE_S3S4", "LD1"])

    assert group_ids == sorted(groups.groups_of_element["LD1"] + groups.groups_of_element["LINE_S3S4"])
    assert ids == ["S1VL1_LD1_BREAKER", "S3VL1_LINES3S4_BREAKER", "S4VL1_LINES3S4_BREAKER", "LD1", "LINE_S3S4"]


def test_outage_raises_for_an_id_without_outage_group(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["LINE_S3S4", "NOT_THERE"])

    with pytest.raises(ValueError, match="No outage group for \\['NOT_THERE'\\]"):
        groups.outage(["LINE_S3S4", "NOT_THERE"])


def test_get_outage_groups_lists_the_nodes_of_a_group_in_ascending_order(network: pypowsybl.network.Network) -> None:
    groups = get_outage_groups(network, ["S1VL2_BBS1"])

    (group,) = groups.groups_of_element["S1VL2_BBS1"]
    assert groups.nodes[group].tolist() == [5, 7, 11, 13, 15, 23, 27]
