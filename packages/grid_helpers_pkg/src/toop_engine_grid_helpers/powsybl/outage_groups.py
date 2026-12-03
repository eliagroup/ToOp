# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Outage groups on the switch topology of a powsybl network.

An outage group is what a protection scheme has to switch off to isolate a faulted element: everything connected to
it without passing a circuit breaker. Nodes are joined by internal connections and by closed switches that are not
breakers, and the propagating elements (lines, transformers, tie lines and HVDC lines by default) join the nodes of
their terminals. The group is cleared by opening the closed breakers that touch it, which disconnects every element on
its nodes.

A bus-breaker voltage level has no nodes. Powsybl disconnects its elements at their terminal, so every terminal there
is a node of its own: the element is switched off by itself, without a breaker to open.

The groups only depend on the topology, so they are computed once for all contingencies.
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
from pypowsybl.network import Network

# Element types whose terminals belong to one outage group
PROPAGATING_ELEMENT_TYPES = ("LINE", "TWO_WINDINGS_TRANSFORMER", "THREE_WINDINGS_TRANSFORMER", "TIE_LINE", "HVDC_LINE")


@dataclass
class NodeBreakerGraph:
    """The switch topology of all voltage levels, with nodes numbered network wide."""

    terminals: pd.DataFrame
    """One row per terminal: ``connectable_id``, ``connectable_type``, ``node`` (network wide)."""
    pairs: pd.DataFrame
    """Two rows per tie line and HVDC line: ``element_id``, ``element_type`` and the ``connectable_id`` of one of its
    two boundary lines or converter stations."""
    switches: pd.DataFrame
    """The switches of the node-breaker voltage levels, indexed by switch id: ``kind``, ``open``,
    ``voltage_level_id``, ``node1``, ``node2`` (network wide)."""
    switch_ids: pd.Index
    """The ids of all switches, including those of bus-breaker voltage levels."""
    internal_connections: np.ndarray
    """Pairs of network wide nodes, shape (n, 2)."""
    node_voltage_level: pd.Series
    """Voltage level id per network wide node."""

    @property
    def n_nodes(self) -> int:
        """The number of network wide nodes."""
        return len(self.node_voltage_level)


def _node_breaker_level(network: Network, voltage_level_id: str) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Collect terminals, internal connections and the node count of a node-breaker voltage level, numbered from 0."""
    topology = network.get_node_breaker_topology(voltage_level_id)
    nodes = topology.nodes
    connections = topology.internal_connections[["node1", "node2"]].to_numpy(dtype=np.int64)
    # A voltage level without anything in it has no nodes
    n_nodes = (
        int(
            max(
                nodes.index.max() if len(nodes) else -1,
                topology.switches[["node1", "node2"]].to_numpy().max(initial=-1),
                connections.max(initial=-1),
            )
        )
        + 1
    )
    connected = nodes[nodes["connectable_id"] != ""]
    terminals = pd.DataFrame(
        {
            "connectable_id": connected["connectable_id"].to_numpy(dtype=object),
            "connectable_type": connected["connectable_type"].to_numpy(dtype=object),
            "node": connected.index.to_numpy(dtype=np.int64),
        }
    )
    return terminals, connections, n_nodes


def _bus_breaker_level(network: Network, voltage_level_id: str) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Collect the terminals of a bus-breaker voltage level, every one on a node of its own."""
    elements = network.get_bus_breaker_topology(voltage_level_id).elements
    terminals = pd.DataFrame(
        {
            "connectable_id": elements.index.to_numpy(dtype=object),
            "connectable_type": elements["type"].to_numpy(dtype=object),
            "node": np.arange(len(elements), dtype=np.int64),
        }
    )
    return terminals, np.empty((0, 2), dtype=np.int64), len(elements)


def _get_pairs(network: Network) -> pd.DataFrame:
    """Collect the two connectables of every tie line and HVDC line."""
    tie_lines = network.get_tie_lines(attributes=["boundary_line1_id", "boundary_line2_id"])
    hvdc_lines = network.get_hvdc_lines(attributes=["converter_station1_id", "converter_station2_id"])
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "element_id": frame.index.to_numpy(dtype=object),
                    "element_type": element_type,
                    "connectable_id": frame[column].to_numpy(dtype=object),
                }
            )
            for frame, element_type, columns in (
                (tie_lines, "TIE_LINE", ("boundary_line1_id", "boundary_line2_id")),
                (hvdc_lines, "HVDC_LINE", ("converter_station1_id", "converter_station2_id")),
            )
            for column in columns
        ],
        ignore_index=True,
    )


def get_node_breaker_graph(network: Network) -> NodeBreakerGraph:
    """Collect the switch topology of every voltage level.

    Parameters
    ----------
    network : Network
        The network. Every terminal of a bus-breaker voltage level becomes a node of its own.

    Returns
    -------
    NodeBreakerGraph
        Terminals, switches and internal connections with nodes numbered network wide.
    """
    topology_kinds = network.get_voltage_levels(attributes=["topology_kind"])["topology_kind"]
    terminal_frames, connection_frames, offsets, level_of_node = [], [], {}, []
    offset = 0
    for voltage_level_id, topology_kind in topology_kinds.items():
        if topology_kind == "NODE_BREAKER":
            terminals, connections, n_nodes = _node_breaker_level(network, voltage_level_id)
            offsets[voltage_level_id] = offset
        else:
            terminals, connections, n_nodes = _bus_breaker_level(network, voltage_level_id)
        terminals["node"] += offset
        terminal_frames.append(terminals)
        connection_frames.append(connections + offset)
        level_of_node.append(np.full(n_nodes, voltage_level_id, dtype=object))
        offset += n_nodes

    all_switches = network.get_switches(attributes=["kind", "open", "voltage_level_id", "node1", "node2"])
    switches = all_switches[all_switches["voltage_level_id"].isin(offsets)].copy()
    # Explicit integers: without any node-breaker voltage level the columns are empty and have no integer type
    shift = switches["voltage_level_id"].map(offsets).to_numpy(dtype=np.int64)
    switches["node1"] = switches["node1"].to_numpy(dtype=np.int64) + shift
    switches["node2"] = switches["node2"].to_numpy(dtype=np.int64) + shift
    terminals = (
        pd.concat(terminal_frames, ignore_index=True)
        if terminal_frames
        else pd.DataFrame(
            {
                "connectable_id": pd.Series(dtype=object),
                "connectable_type": pd.Series(dtype=object),
                "node": pd.Series(dtype=np.int64),
            }
        )
    )
    return NodeBreakerGraph(
        terminals=terminals,
        pairs=_get_pairs(network),
        switches=switches,
        switch_ids=all_switches.index,
        internal_connections=np.concatenate(connection_frames) if connection_frames else np.empty((0, 2), dtype=np.int64),
        node_voltage_level=pd.Series(np.concatenate(level_of_node) if level_of_node else np.array([], dtype=object)),
    )


@dataclass
class OutageGroups:
    """The outage groups of each element and what clearing each group switches off."""

    groups_of_element: dict[str, tuple[int, ...]]
    """Element id -> its group ids. An element has one group, unless its terminals are not joined: a line in
    ``non_propagating_ids`` has a group at each end. Switches form their own group (their outage only opens them)."""
    elements: dict[int, list[str]] = field(default_factory=dict)
    """Group id -> the connectables with a terminal on the group, or the switch of a switch group."""
    breakers: dict[int, list[str]] = field(default_factory=dict)
    """Group id -> the closed breakers that touch the group and are opened to clear it."""
    nodes: dict[int, np.ndarray] = field(default_factory=dict)
    """Group id -> the network wide nodes of the group (empty for switch groups)."""
    node_labels: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    """The group id every network wide node would belong to (see ``NodeBreakerGraph``)."""

    def outage(self, element_ids: Iterable[str]) -> tuple[list[int], list[str]]:
        """Return the groups of *element_ids* and the ids to switch off for them: closed breakers, then elements.

        Raises
        ------
        ValueError
            If an id has no outage group, because it was not requested from ``get_outage_groups`` or is not in the
            network.
        """
        element_ids = list(element_ids)
        missing = [element_id for element_id in element_ids if element_id not in self.groups_of_element]
        if missing:
            raise ValueError(f"No outage group for {missing}")
        groups = sorted({group for element_id in element_ids for group in self.groups_of_element[element_id]})
        breakers = sorted({breaker for group in groups for breaker in self.breakers[group]})
        elements = sorted({element for group in groups for element in self.elements[group]} - set(breakers))
        return groups, breakers + elements


def _node_components(graph: NodeBreakerGraph, propagating: pd.DataFrame) -> np.ndarray:
    """Component label of every network wide node."""
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(graph.n_nodes))
    nx_graph.add_edges_from(map(tuple, graph.internal_connections))
    switches = graph.switches
    joining = switches[(switches["kind"] != "BREAKER") & ~switches["open"]]
    nx_graph.add_edges_from(zip(joining["node1"], joining["node2"], strict=True))
    first_node = propagating.groupby("element_id")["node"].transform("first")
    nx_graph.add_edges_from(zip(first_node, propagating["node"], strict=True))
    labels = np.empty(graph.n_nodes, dtype=np.int64)
    for label, component in enumerate(nx.connected_components(nx_graph)):
        labels[list(component)] = label
    return labels


def _element_nodes(graph: NodeBreakerGraph) -> pd.DataFrame:
    """Collect the nodes of every element that can be outaged: ``element_id``, ``element_type``, ``node``.

    A connectable is on the nodes of its terminals, a tie line or HVDC line on those of its two connectables.
    """
    terminals = graph.terminals
    pair_nodes = graph.pairs.merge(terminals[["connectable_id", "node"]], on="connectable_id")
    return pd.concat(
        [
            terminals.rename(columns={"connectable_id": "element_id", "connectable_type": "element_type"}),
            pair_nodes[["element_id", "element_type", "node"]],
        ],
        ignore_index=True,
    )


def get_outage_groups(
    network: Network,
    element_ids: Collection[str],
    graph: NodeBreakerGraph | None = None,
    non_propagating_ids: Collection[str] = (),
    propagating_types: Collection[str] = PROPAGATING_ELEMENT_TYPES,
) -> OutageGroups:
    """Compute the outage groups of *element_ids* on the switch topology.

    Parameters
    ----------
    network : Network
        The network in its base topology.
    element_ids : Collection[str]
        Connectables, busbar sections, tie lines, HVDC lines or switches to outage. Ids that are not in the network
        are left out of the result.
    graph : NodeBreakerGraph | None
        The topology of *network*, if already collected.
    non_propagating_ids : Collection[str]
        Elements of a propagating type that still do not join their terminals, e.g. lines that stand for network
        equivalents. Their own outage clears the group at each of their ends.
    propagating_types : Collection[str]
        Element types whose terminals belong to one group.

    Returns
    -------
    OutageGroups
        The groups of every known element, and per group its elements and the closed breakers to open.
    """
    graph = graph if graph is not None else get_node_breaker_graph(network)
    terminals = graph.terminals
    element_nodes = _element_nodes(graph)
    propagating = element_nodes[
        element_nodes["element_type"].isin(list(propagating_types))
        & ~element_nodes["element_id"].isin(list(non_propagating_ids))
    ]
    labels = _node_components(graph, propagating)

    requested = list(dict.fromkeys(element_ids))
    requested_nodes = element_nodes[element_nodes["element_id"].isin(requested)]
    found = (
        pd.DataFrame(
            {
                "element_id": requested_nodes["element_id"].to_numpy(),
                "group": labels[requested_nodes["node"].to_numpy(dtype=np.int64)],
            }
        )
        .drop_duplicates()
        .sort_values("group")
        .groupby("element_id")["group"]
        .agg(tuple)
        .to_dict()
    )
    groups_of_element = {
        element_id: tuple(int(group) for group in found[element_id]) for element_id in requested if element_id in found
    }

    groups = np.unique([group for element_groups in groups_of_element.values() for group in element_groups]).astype(np.int64)
    terminal_groups = labels[terminals["node"].to_numpy(dtype=np.int64)]
    in_groups = np.isin(terminal_groups, groups)
    elements = (
        pd.DataFrame(
            {"group": terminal_groups[in_groups], "connectable_id": terminals["connectable_id"].to_numpy()[in_groups]}
        )
        .drop_duplicates()
        .groupby("group")["connectable_id"]
        .agg(sorted)
        .to_dict()
    )
    switches = graph.switches
    closed_breakers = switches[(switches["kind"] == "BREAKER") & ~switches["open"]]
    breaker_rows = pd.concat(
        [
            pd.DataFrame({"group": labels[closed_breakers[column].to_numpy()], "switch_id": closed_breakers.index})
            for column in ("node1", "node2")
        ]
    )
    breaker_rows = breaker_rows[breaker_rows["group"].isin(groups)].drop_duplicates()
    breakers = breaker_rows.groupby("group")["switch_id"].agg(sorted).to_dict()
    # One stable sort instead of a scan of the labels per group
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    starts = np.searchsorted(sorted_labels, groups, side="left")
    ends = np.searchsorted(sorted_labels, groups, side="right")
    result = OutageGroups(
        groups_of_element=groups_of_element,
        elements={group: elements.get(group, []) for group in groups.tolist()},
        breakers={group: breakers.get(group, []) for group in groups.tolist()},
        nodes={group: order[start:end] for group, start, end in zip(groups.tolist(), starts, ends, strict=True)},
        node_labels=labels,
    )

    next_group = int(labels.max(initial=-1)) + 1
    for switch_id in requested:
        if switch_id in groups_of_element or switch_id not in graph.switch_ids:
            continue
        result.groups_of_element[switch_id] = (next_group,)
        result.elements[next_group] = [switch_id]
        result.breakers[next_group] = []
        result.nodes[next_group] = np.empty(0, dtype=np.int64)
        next_group += 1
    return result
