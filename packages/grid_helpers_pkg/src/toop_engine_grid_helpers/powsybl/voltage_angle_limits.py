# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Voltage angle limits across open breakers, based on the nominal voltage.

Closing an open breaker connects two energised parts of the grid. The voltage angle difference between them, the
reclosing angle, has to stay below a limit that depends on the voltage level. This module finds the busbar pairs
whose reclosing angle matters and adds them to the network as powsybl voltage angle limits, so that the security
analysis reports them in its limit violation table for the base case and every contingency.

The pairs are found on the bus-breaker view of the whole network, with every breaker cut:

- A breaker with a busbar on both sides, e.g. a coupler, gives one pair between its two busbars.
- Every other breaker with a busbar on one side bounds the outage group on its other side, e.g. a line, a line with a
  tee point, or the middle of a coupler with two breakers. The busbars facing the breakers of an outage group form
  one pair each.

Only breakers and outage groups with at least one open breaker give pairs. An outage group extends over lines, tie
lines and two-winding transformers without a phase tap changer; phase shifters and three-winding transformers end
it. The busbar of a breaker side is the busbar section it reaches through closed disconnectors, retained or not. A
breaker whose side towards the busbar reaches no busbar, e.g. a bay with all busbar disconnectors open, is left out.
"""

import itertools
from collections.abc import Iterator
from contextlib import contextmanager

import networkx as nx
import numpy as np
import pandas as pd
import structlog
from pypowsybl.network import Network

logger = structlog.get_logger(__name__)

#: The id prefix of the voltage angle limits added by `add_voltage_angle_limits`.
VOLTAGE_ANGLE_LIMIT_ID_PREFIX = "va_"

PAIR_COLUMNS = [
    "from_breaker_id",
    "to_breaker_id",
    "from_element_id",
    "from_side",
    "to_element_id",
    "to_side",
    "from_nominal_v",
    "to_nominal_v",
]


@contextmanager
def _all_breakers_retained(net: Network) -> Iterator[None]:
    """Mark every node-breaker breaker as retained while the context is open, so it shows in the bus-breaker view.

    Parameters
    ----------
    net : Network
        The network. The retained flags are restored when the context closes.

    Yields
    ------
    None
    """
    switches = net.get_switches(attributes=["kind", "retained", "voltage_level_id"])
    topology_kinds = net.get_voltage_levels(attributes=["topology_kind"])["topology_kind"]
    in_node_breaker = switches["voltage_level_id"].map(topology_kinds) == "NODE_BREAKER"
    toggled = switches.index[(switches["kind"] == "BREAKER") & ~switches["retained"] & in_node_breaker].tolist()
    if toggled:
        net.update_switches(id=toggled, retained=[True] * len(toggled))
    try:
        yield
    finally:
        if toggled:
            net.update_switches(id=toggled, retained=[False] * len(toggled))


def _get_branch_edges(net: Network, topology_kinds: pd.Series) -> pd.DataFrame:
    """Get the branches an outage group extends over, as pairs of bus-breaker buses.

    Parameters
    ----------
    net : Network
        The network, with all breakers retained.
    topology_kinds : pd.Series
        The topology kind of each voltage level.

    Returns
    -------
    pd.DataFrame
        The columns bus1 and bus2, indexed by the branch id, one row per branch that is attached at both ends.
    """
    branch_attributes = [
        "bus_breaker_bus1_id",
        "bus_breaker_bus2_id",
        "connected1",
        "connected2",
        "voltage_level1_id",
        "voltage_level2_id",
    ]
    lines = net.get_lines(attributes=branch_attributes)
    trafos = net.get_2_windings_transformers(attributes=branch_attributes)
    trafos = trafos.drop(index=net.get_phase_tap_changers().index, errors="ignore")
    dangling = net.get_dangling_lines(attributes=["bus_breaker_bus_id", "connected", "voltage_level_id"])
    ties = net.get_tie_lines(attributes=["dangling_line1_id", "dangling_line2_id"])
    tie_branches = pd.DataFrame(
        {
            f"{column}{side}{suffix}": dangling[f"{column}{suffix}"].reindex(ties[f"dangling_line{side}_id"]).to_numpy()
            for side in (1, 2)
            for column, suffix in (("bus_breaker_bus", "_id"), ("connected", ""), ("voltage_level", "_id"))
        },
        index=ties.index,
    )
    branches = pd.concat([lines, trafos, tie_branches[branch_attributes]])

    # A node-breaker terminal stays attached to its node when its breaker is open, a bus-breaker one is detached
    attached = [
        branches[f"connected{side}"].astype(bool)
        | (branches[f"voltage_level{side}_id"].map(topology_kinds) == "NODE_BREAKER")
        for side in (1, 2)
    ]
    branches = branches[attached[0] & attached[1]]
    return pd.DataFrame({"bus1": branches["bus_breaker_bus1_id"], "bus2": branches["bus_breaker_bus2_id"]})


def _get_bus_elements(net: Network, buses: pd.DataFrame, busbar_buses: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Get one element and side per busbar bus that a voltage angle limit can refer to.

    Parameters
    ----------
    net : Network
        The network, with all breakers retained.
    buses : pd.DataFrame
        The bus-breaker buses with their voltage_level_id, restricted to the buses that need an element.
    busbar_buses : dict[str, str]
        The busbar section of each bus-breaker bus that holds one.

    Returns
    -------
    dict[str, tuple[str, str]]
        The element id and side per bus. Buses without any element are left out.
    """
    bus_elements = {bus_id: (busbar_buses[bus_id], "") for bus_id in buses.index if bus_id in busbar_buses}
    for voltage_level_id, level_buses in buses.drop(index=list(bus_elements)).groupby("voltage_level_id"):
        elements = net.get_bus_breaker_topology(str(voltage_level_id)).elements
        elements = elements[elements["bus_id"].isin(level_buses.index)].sort_index()
        for element_id, element in elements.groupby("bus_id").head(1).iterrows():
            bus_elements[element["bus_id"]] = (str(element_id), str(element["side"]))
    return bus_elements


def _get_busbar_of_bus(
    buses: pd.DataFrame,
    closed_switch_edges: list[tuple[str, str]],
    busbar_buses: dict[str, str],
    topology_kinds: pd.Series,
) -> dict[str, str]:
    """Get the busbar each bus-breaker bus is connected to without a breaker.

    On node-breaker voltage levels this is the bus holding the first busbar section the bus reaches through closed
    switches other than breakers, e.g. through a retained disconnector. On bus-breaker voltage levels every bus is a
    busbar of its own.

    Parameters
    ----------
    buses : pd.DataFrame
        The bus-breaker buses with their voltage_level_id.
    closed_switch_edges : list[tuple[str, str]]
        The bus-breaker buses of the closed switches other than breakers.
    busbar_buses : dict[str, str]
        The busbar section of each bus-breaker bus that holds one.
    topology_kinds : pd.Series
        The topology kind of each voltage level.

    Returns
    -------
    dict[str, str]
        The bus of the busbar per bus. Buses that reach no busbar are left out.
    """
    switch_graph = nx.Graph()
    switch_graph.add_nodes_from(buses.index)
    switch_graph.add_edges_from(closed_switch_edges)
    busbar_of_bus = {
        bus: min(section_buses, key=busbar_buses.__getitem__)
        for members in nx.connected_components(switch_graph)
        if (section_buses := [bus for bus in members if bus in busbar_buses])
        for bus in members
    }
    bus_breaker_buses = buses.index[buses["voltage_level_id"].map(topology_kinds) == "BUS_BREAKER"]
    busbar_of_bus.update(zip(bus_breaker_buses, bus_breaker_buses, strict=True))
    return busbar_of_bus


def get_voltage_angle_limit_pairs(net: Network) -> pd.DataFrame:
    """Get the busbar pairs across open breakers whose reclosing angle needs a voltage angle limit.

    See the module docstring for how the pairs are found. The pair id names what the breakers reclose:

    - ``va_<breaker>`` for a breaker with a busbar on both sides, e.g. a coupler,
    - ``va_<branch>`` for the two breakers of one branch, e.g. a line open at both ends,
    - ``va_<branch>__<branch>`` for breakers of different branches of one outage group, sorted, e.g. the legs of a
      tee point.

    The branch of a breaker is the single branch on its side towards the outage group. A breaker without one, e.g. in
    the middle of a coupler with two breakers, is named by itself, and pairs whose names would collide, e.g. the
    breakers of a breaker-and-a-half scheme on one line, are named ``va_<from_breaker>__<to_breaker>``.

    Parameters
    ----------
    net : Network
        The network in the switching state to check. It is not changed.

    Returns
    -------
    pd.DataFrame
        One row per pair, indexed by the pair id, with the columns

        - from_breaker_id, to_breaker_id: the breakers of the pair, both the same for a breaker with busbars on both
          sides,
        - from_element_id, from_side, to_element_id, to_side: an element on each busbar, a busbar section if there
          is one, and its side ("" for elements with one terminal),
        - from_nominal_v, to_nominal_v: the nominal voltage of each busbar in kV.
    """
    topology_kinds = net.get_voltage_levels(attributes=["topology_kind"])["topology_kind"]
    nominal_v = net.get_voltage_levels(attributes=["nominal_v"])["nominal_v"]
    with _all_breakers_retained(net):
        buses = net.get_bus_breaker_view_buses(attributes=["voltage_level_id"])
        switches = net.get_switches(attributes=["kind", "open", "bus_breaker_bus1_id", "bus_breaker_bus2_id"])
        branch_edges = _get_branch_edges(net, topology_kinds)
        busbar_sections = net.get_busbar_sections(attributes=["bus_breaker_bus_id"]).sort_index()
        busbar_buses = busbar_sections.reset_index().groupby("bus_breaker_bus_id")["id"].first().to_dict()

        breakers = switches[switches["kind"] == "BREAKER"]
        closed_switches = switches[(switches["kind"] != "BREAKER") & ~switches["open"]]
        closed_switch_edges = list(
            zip(closed_switches["bus_breaker_bus1_id"], closed_switches["bus_breaker_bus2_id"], strict=True)
        )

        busbar_of_bus = _get_busbar_of_bus(buses, closed_switch_edges, busbar_buses, topology_kinds)
        busbar1 = breakers["bus_breaker_bus1_id"].map(busbar_of_bus)
        busbar2 = breakers["bus_breaker_bus2_id"].map(busbar_of_bus)

        # Outage groups: the buses connected through branches and closed switches other than breakers
        graph = nx.Graph()
        graph.add_nodes_from(buses.index)
        graph.add_edges_from(zip(branch_edges["bus1"], branch_edges["bus2"], strict=True))
        graph.add_edges_from(closed_switch_edges)
        outage_group = {bus: group for group, members in enumerate(nx.connected_components(graph)) for bus in members}

        side1_busbar = busbar1.notna()
        side2_busbar = busbar2.notna()

        rows: list[tuple[str, str, str, str, str]] = []
        couplers = breakers.index[side1_busbar & side2_busbar & breakers["open"] & (busbar1 != busbar2)]
        rows.extend(
            (
                f"{VOLTAGE_ANGLE_LIMIT_ID_PREFIX}{breaker_id}",
                breaker_id,
                breaker_id,
                busbar1[breaker_id],
                busbar2[breaker_id],
            )
            for breaker_id in couplers
        )

        branch_ends = pd.concat([branch_edges["bus1"], branch_edges["bus2"]])
        branches_at_bus = branch_ends.index.to_series().groupby(branch_ends.to_numpy()).unique()
        single_branch_at_bus = branches_at_bus[branches_at_bus.map(len) == 1].map(lambda ids: ids[0])

        bays = breakers[side1_busbar ^ side2_busbar]
        bays = pd.DataFrame(
            {
                "busbar_bus": np.where(side1_busbar[bays.index], busbar1[bays.index], busbar2[bays.index]),
                "group": np.where(side1_busbar[bays.index], bays["bus_breaker_bus2_id"], bays["bus_breaker_bus1_id"]),
                "open": bays["open"],
            },
            index=bays.index,
        ).sort_index()
        bays["name"] = bays["group"].map(single_branch_at_bus).fillna(pd.Series(bays.index, index=bays.index))
        bays["group"] = bays["group"].map(outage_group)
        for _, group_bays in bays.groupby("group"):
            if not group_bays["open"].any():
                continue
            for (from_id, from_bay), (to_id, to_bay) in itertools.combinations(group_bays.iterrows(), 2):
                if from_bay["busbar_bus"] != to_bay["busbar_bus"]:
                    pair_id = VOLTAGE_ANGLE_LIMIT_ID_PREFIX + "__".join(sorted({from_bay["name"], to_bay["name"]}))
                    rows.append((pair_id, from_id, to_id, from_bay["busbar_bus"], to_bay["busbar_bus"]))

        pairs = pd.DataFrame(rows, columns=["id", "from_breaker_id", "to_breaker_id", "from_bus", "to_bus"])
        collides = pairs["id"].duplicated(keep=False)
        pairs.loc[collides, "id"] = (
            VOLTAGE_ANGLE_LIMIT_ID_PREFIX + pairs["from_breaker_id"] + "__" + pairs["to_breaker_id"]
        )[collides]
        pair_buses = pd.unique(pairs[["from_bus", "to_bus"]].to_numpy().ravel())
        bus_elements = _get_bus_elements(net, buses.loc[pair_buses], busbar_buses)

    pairs = pairs[pairs["from_bus"].isin(list(bus_elements)) & pairs["to_bus"].isin(list(bus_elements))].copy()
    for end in ("from", "to"):
        pairs[f"{end}_element_id"] = pairs[f"{end}_bus"].map(lambda bus: bus_elements[bus][0])
        pairs[f"{end}_side"] = pairs[f"{end}_bus"].map(lambda bus: bus_elements[bus][1])
        pairs[f"{end}_nominal_v"] = pairs[f"{end}_bus"].map(buses["voltage_level_id"]).map(nominal_v).astype(float)
    return pairs.set_index("id").sort_index()[PAIR_COLUMNS]


def add_voltage_angle_limits(net: Network, limit_by_nominal_v: dict[float, float]) -> pd.DataFrame:
    """Add a voltage angle limit for every busbar pair across an open breaker to the network.

    The limit of a busbar is taken from the voltage band of its nominal voltage, and a pair gets the stricter limit of
    its two busbars, as a symmetric window from -limit to +limit. A pair with a busbar below the lowest band gets no
    limit. The limits are created with the ids of `get_voltage_angle_limit_pairs` and replace limits with the same
    id. Powsybl cannot remove voltage angle limits, so a limit added for an earlier switching state stays on the
    network; add the limits to a copy if the switching state changes afterwards.

    Parameters
    ----------
    net : Network
        The network in the switching state to check. The voltage angle limits are added to it.
    limit_by_nominal_v : dict[float, float]
        The limit in degrees per voltage band. A key is the lower bound of its band in kV, the band reaches up to the
        next key, e.g. ``{0.0: 60.0, 300.0: 30.0}`` gives 60 degrees below 300 kV and 30 degrees from 300 kV up.

    Returns
    -------
    pd.DataFrame
        The pairs of `get_voltage_angle_limit_pairs` that got a limit, with the limit in degrees in the column limit.
    """
    pairs = get_voltage_angle_limit_pairs(net)
    band_bounds = np.array(sorted(limit_by_nominal_v))
    band_limits = np.array([limit_by_nominal_v[bound] for bound in band_bounds] + [np.nan])
    end_limits = [
        band_limits[np.searchsorted(band_bounds, pairs[f"{end}_nominal_v"].to_numpy(), side="right") - 1]
        for end in ("from", "to")
    ]
    # A nominal voltage below the lowest band indexes the trailing nan through -1, and np.minimum keeps the nan
    pairs["limit"] = np.minimum(*end_limits)
    pairs = pairs[pairs["limit"].notna()]
    if not pairs.empty:
        net.create_voltage_angle_limits(
            id=pairs.index.to_list(),
            from_element_id=pairs["from_element_id"].to_list(),
            from_side=pairs["from_side"].to_list(),
            to_element_id=pairs["to_element_id"].to_list(),
            to_side=pairs["to_side"].to_list(),
            low_limit=(-pairs["limit"]).to_list(),
            high_limit=pairs["limit"].to_list(),
        )
    logger.info("Added voltage angle limits", n_limits=len(pairs))
    return pairs
