# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandapower
import pandas as pd
import pypowsybl
from beartype.typing import Optional
from pypowsybl.network import Network
from toop_engine_grid_helpers.asset_topology_helpers import (
    save_asset_topology_bus_groups,
    save_master_asset_topology,
)
from toop_engine_grid_helpers.powsybl.powsybl_asset_topo import (
    materialize_runtime_bus_groups_from_network_state,
)
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_pandapower_net_for_powsybl
from toop_engine_grid_helpers.powsybl.powsybl_station_to_graph import get_master_asset_topology
from toop_engine_interfaces.asset_topology.runtime_topology import RuntimeAssetTopology
from toop_engine_interfaces.folder_structure import NETWORK_MASK_NAMES, PREPROCESSING_PATHS
from toop_engine_interfaces.messages.preprocess.preprocess_commands import AreaSettings, ImporterParameters
from toop_engine_interfaces.network_masks import create_default_network_masks
from toop_engine_interfaces.nminus1_definition import (
    Action,
    Condition,
    Contingency,
    GridElement,
    MonitoredElement,
    Nminus1Definition,
    SppsRule,
)
from toop_engine_interfaces.spps_parameters import (
    SppsConditionCheckType,
    SppsConditionType,
    SppsMeasureType,
    SppsSwitchActionTarget,
)
from toop_engine_interfaces.types import OperationalLimit


def add_phaseshift_transformer_to_line_powsybl(
    net: pypowsybl.network.Network,
    line_idx: str,
    tap_min: int = -30,
    tap_max: int = 30,
    alpha_min_degree: float = -30,
    alpha_max_degree: float = 30,
    x_min: float = 5,
    x_max: float = 6,
) -> None:
    """Add a phaseshift transformer to the from side of a line

    Inserts a helper bus and a transformer with a tap changer to the given line.

    Parameters
    ----------
    net : Network
        The powsybl network, will be modified in place.
    line_idx : str
        The index of the line in net.line on which to insert the phase-shifting transformer.
    tap_min : int, optional
        The minimum tap position, by default -30
    tap_max : int, optional
        The maximum tap position, by default 30
    alpha_min_degree : float, optional
        The minimum phase shift angle in degree, by default -30
    alpha_max_degree : float, optional
        The maximum phase shift angle in degree, by default 30
    x_min : float, optional
        The minimum reactance of the transformer, by default 5
    x_max : float, optional
        The maximum reactance of the transformer, by default 6
    """
    if x_min < 0 or x_max < 0:
        raise ValueError("x_min and x_max should be non-negative")
    line = net.get_lines(all_attributes=True).loc[line_idx]
    vl = line["voltage_level1_id"]
    nominal_v = net.get_voltage_levels().loc[vl, "nominal_v"]
    helper_bus = f"pst_bus_{line_idx}"
    net.create_buses(
        id=helper_bus,
        voltage_level_id=vl,
    )
    original_bus = line["bus_breaker_bus1_id"]
    net.update_branches(
        id=line_idx,
        bus_breaker_bus1_id=helper_bus,
    )

    pst = f"pst_{line_idx}"
    net.create_2_windings_transformers(
        id=pst,
        bus1_id=original_bus,
        voltage_level1_id=vl,
        bus2_id=helper_bus,
        voltage_level2_id=vl,
        rated_u1=nominal_v,
        rated_u2=nominal_v,
        rated_s=100,
        b=0.0,
        g=0.0,
        r=0.1,
        x=1.0,
    )

    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=[
            "id",
            "target_deadband",
            "regulation_mode",
            "regulating",
            "low_tap",
            "tap",
        ],
        data=[(pst, 2, "CURRENT_LIMITER", False, -30, 0)],
    )

    taps = range(tap_min, tap_max + 1)
    x_sets = np.linspace(x_min, x_max, len(taps))
    alpha_steps = np.linspace(alpha_min_degree, alpha_max_degree, len(taps))
    steps_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "b", "g", "r", "x", "rho", "alpha"],
        data=[(pst, 0, 0, 0, x, 1, alpha) for x, alpha in zip(x_sets, alpha_steps, strict=True)],
    )
    net.create_phase_tap_changers(ptc_df, steps_df)


def powsybl_case30_with_psts() -> pypowsybl.network.Network:
    """Create a Powsybl IEEE 30 bus grid with phase-shifting transformers.

    Returns
    -------
    pypowsybl.network.Network
        The Powsybl IEEE 30 bus network with phase-shifting transformers.
    """
    net = pypowsybl.network.create_ieee30()
    add_phaseshift_transformer_to_line_powsybl(
        net, "L8-28-1", tap_min=-20, tap_max=10, alpha_min_degree=-30.0, alpha_max_degree=30.0, x_min=0.0, x_max=0.0
    )
    add_phaseshift_transformer_to_line_powsybl(
        net, "L6-28-1", tap_min=-30, tap_max=35, alpha_min_degree=-30.0, alpha_max_degree=25.0, x_min=0.0, x_max=0.0
    )
    return net


def powsybl_extended_case57() -> pypowsybl.network.Network:
    """Create an extended version of the Powsybl IEEE 57 bus grid with additional elements.


    Returns
    -------
    pypowsybl.network.Network
        The extended Powsybl IEEE 57 bus network.
    """
    net = pypowsybl.network.create_ieee57()

    # Update max power of the generators to be able to have a distributed slack (it does not work if the max power is
    # deemed inplausible). This could also be achieved by setting the provider parameter "plausibleActivePowerLimit":"20000",
    # but since we do not want to add this limit to the function updating the values is cleaner.
    gens = net.get_generators()
    gens["max_p"] = 4999
    # Set some gens to voltage regulator False, so that changes in target_q actually do something
    gens.loc[gens.index[2:4], "voltage_regulator_on"] = False
    net.update_generators(gens[["max_p", "voltage_regulator_on"]])

    # Add fake PST
    net.create_buses(id="PSTBus", voltage_level_id="VL6")
    net.create_lines(
        id="PSTLine",
        voltage_level1_id="VL6",
        bus1_id="PSTBus",
        voltage_level2_id="VL17",
        bus2_id="B17",
        r=0.1 / 100,
        x=0.1 / 100,
        g1=0,
        b1=0,
        g2=0,
        b2=0,
    )
    net.create_2_windings_transformers(
        id="PST",
        voltage_level1_id="VL6",
        bus1_id="PSTBus",
        voltage_level2_id="VL6",
        bus2_id="B6",
        rated_u1=1,
        rated_u2=1,
        rated_s=np.nan,
        r=0,
        x=0.1 / 100,
        g=0,
        b=0,
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "regulation_mode", "regulating", "low_tap", "tap"],
        data=[("PST", "CURRENT_LIMITER", False, 0, 1)],
    )
    steps_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "b", "g", "r", "x", "rho", "alpha"],
        data=[
            ("PST", 0, 0, 0, 0, 1, 0),
            ("PST", 0, 0, 0, 0, 1, 8),
            ("PST", 0, 0, 0, 0, 1, 16),
        ],
    )
    net.create_phase_tap_changers(ptc_df=ptc_df, steps_df=steps_df)
    pypowsybl.loadflow.run_ac(net)

    # Add artificial operational limits
    lines = net.get_lines()
    limits = pd.DataFrame(
        data={
            "element_id": lines.index,
            "side": ["ONE"] * len(lines),
            "name": [OperationalLimit.PERMANENT.value] * len(lines),
            "type": ["CURRENT"] * len(lines),
            "value": lines["i1"].values,
            "acceptable_duration": [-1] * len(lines),
        }
    )
    limits.index = limits["element_id"]

    limits2 = pd.DataFrame(
        data={
            "element_id": lines.index,
            "side": ["ONE"] * len(lines),
            "name": [OperationalLimit.DACF_PERMANENT_N_1.value] * len(lines),
            "type": ["CURRENT"] * len(lines),
            "value": lines["i1"].values * 2,
            "acceptable_duration": [2] * len(lines),
        }
    )
    limits2.index = limits2["element_id"]
    limits3 = limits.assign(name=OperationalLimit.ARTIFICIAL_N_1.value, acceptable_duration=1)
    limits4 = limits.assign(name=OperationalLimit.ARTIFICIAL_N_0.value, acceptable_duration=3)
    limits = pd.concat([limits, limits2, limits3, limits4])
    net.create_operational_limits(limits)

    limits = pd.DataFrame(
        data={
            "element_id": net.get_2_windings_transformers().index,
            "side": ["ONE"] * len(net.get_2_windings_transformers()),
            "name": [OperationalLimit.PERMANENT.value] * len(net.get_2_windings_transformers()),
            "type": ["CURRENT"] * len(net.get_2_windings_transformers()),
            "value": net.get_2_windings_transformers()["i1"].values,
            "acceptable_duration": [-1] * len(net.get_2_windings_transformers()),
        }
    )
    limits.index = limits["element_id"]
    trafo2w = net.get_2_windings_transformers()
    limits2 = pd.DataFrame(
        data={
            "element_id": trafo2w.index,
            "side": ["ONE"] * len(trafo2w),
            "name": [OperationalLimit.DACF_PERMANENT_N_1.value] * len(trafo2w),
            "type": ["CURRENT"] * len(trafo2w),
            "value": trafo2w["i1"].values * 2,
            "acceptable_duration": [2] * len(trafo2w),
        }
    )
    limits2.index = limits2["element_id"]
    limits3 = limits.assign(name=OperationalLimit.ARTIFICIAL_N_1.value, acceptable_duration=1)
    limits4 = limits.assign(name=OperationalLimit.ARTIFICIAL_N_0.value, acceptable_duration=3)
    limits = pd.concat([limits, limits2, limits3, limits4])
    net.create_operational_limits(limits)
    return net


def _prepare_basic_node_breaker_network_powsybl(
    n_subs: int,
    n_vls: int,
    n_buses: dict[int, int],
    busbar_section_position_updates: dict[str, dict[str, int]] | None = None,
) -> Network:
    """Create the shared node-breaker base topology used by the example grids.

    Parameters
    ----------
    n_subs : int
        Number of substations to create.
    n_vls : int
        Number of voltage levels to create.
    n_buses : dict[int, int]
        Mapping from substation index to number of busbar sections.
    busbar_section_position_updates : dict[str, dict[str, int]] | None, optional
        Optional per-busbar overrides for the busbar section position extension.

    Returns
    -------
    Network
        The prepared Powsybl network.
    """
    net = pypowsybl.network.create_empty()

    stations = pd.DataFrame.from_records(
        index="id", data=[{"id": f"S{i + 1}", "country": "BE", "name": f"Station{i + 1}"} for i in range(n_subs)]
    )
    voltage_levels = pd.DataFrame.from_records(
        index="id",
        data=[
            {
                "substation_id": f"S{i + 1}",
                "id": f"VL{i + 1}",
                "topology_kind": "NODE_BREAKER",
                "nominal_v": 225,
                "name": f"VLevel{i + 1}",
            }
            for i in range(n_vls)
        ],
    )
    busbars = pd.DataFrame.from_records(
        index="id",
        data=[
            {"voltage_level_id": f"VL{sub_id}", "id": f"BBS{sub_id}_{bus_id}", "node": bus_id - 1, "name": f"bus{bus_id}"}
            for sub_id, num_buses in n_buses.items()
            for bus_id in range(1, num_buses + 1)
        ],
    )
    busbar_section_position = pd.DataFrame.from_records(
        index="id",
        data=[
            {"id": f"BBS{sub_id}_{bus_id}", "section_index": 1, "busbar_index": bus_id}
            for sub_id, num_buses in n_buses.items()
            for bus_id in range(1, num_buses + 1)
        ],
    )

    if busbar_section_position_updates is not None:
        for busbar_id, updated_fields in busbar_section_position_updates.items():
            for field, value in updated_fields.items():
                busbar_section_position.loc[busbar_id, field] = value

    net.create_substations(stations)
    net.create_voltage_levels(voltage_levels)
    net.create_busbar_sections(busbars)
    net.create_extensions("busbarSectionPosition", busbar_section_position)
    return net


# Parallel breaker/disconnector cases as (breaker_open, disconnector_open)
PARALLEL_SWITCH_EDGE_CASES = {
    "VL_PARALLEL_CC": (False, False),
    "VL_PARALLEL_CO": (False, True),
    "VL_PARALLEL_OC": (True, False),
    "VL_PARALLEL_OO": (True, True),
}


def parallel_switch_edge_cases_node_breaker_network() -> Network:
    """Create a small meshed node-breaker grid covering all parallel switch states.

    Each voltage level belongs to its own substation and contains two busbars
    connected by one breaker and one disconnector in parallel. Keeping the four
    state combinations in separate substations makes preprocessing regressions
    attributable to one layout. A third busbar keeps every case connected when
    both parallel switches are open, while the external line rings keep splits
    non-islanding and the action space small.

    Returns
    -------
    Network
        Powsybl node-breaker network with four parallel-switch substations.
    """
    net = pypowsybl.network.create_empty()
    voltage_level_ids = list(PARALLEL_SWITCH_EDGE_CASES)

    substations = pd.DataFrame.from_records(
        [
            {
                "id": voltage_level_id.replace("VL_", "S_"),
                "country": "BE",
                "name": f"Parallel switch case {voltage_level_id.rsplit('_', 1)[1]}",
            }
            for voltage_level_id in voltage_level_ids
        ]
        + [{"id": "S_PARALLEL_SLACK", "country": "BE", "name": "Parallel switch slack support"}],
        index="id",
    )
    voltage_levels = pd.DataFrame.from_records(
        [
            {
                "id": voltage_level_id,
                "substation_id": voltage_level_id.replace("VL_", "S_"),
                "topology_kind": "NODE_BREAKER",
                "nominal_v": 225.0,
                "name": voltage_level_id,
            }
            for voltage_level_id in voltage_level_ids
        ]
        + [
            {
                "id": "VL_PARALLEL_SLACK",
                "substation_id": "S_PARALLEL_SLACK",
                "topology_kind": "NODE_BREAKER",
                "nominal_v": 225.0,
                "name": "Parallel switch slack support",
            }
        ],
        index="id",
    )
    net.create_substations(substations)
    net.create_voltage_levels(voltage_levels)
    third_busbars = pd.DataFrame.from_records(
        [
            {
                "id": f"{voltage_level_id}_2_1",
                "voltage_level_id": voltage_level_id,
                "node": 2,
                "name": "Busbar 3",
            }
            for voltage_level_id in voltage_level_ids
        ]
        + [
            {
                "id": "VL_PARALLEL_SLACK_BBS",
                "voltage_level_id": "VL_PARALLEL_SLACK",
                "node": 0,
                "name": "Slack busbar",
            }
        ],
        index="id",
    )
    third_busbar_positions = pd.DataFrame.from_records(
        [
            {
                "id": f"{voltage_level_id}_2_1",
                "section_index": 1,
                "busbar_index": 2,
            }
            for voltage_level_id in voltage_level_ids
        ]
        + [{"id": "VL_PARALLEL_SLACK_BBS", "section_index": 1, "busbar_index": 1}],
        index="id",
    )
    for voltage_level_id in PARALLEL_SWITCH_EDGE_CASES:
        pypowsybl.network.create_voltage_level_topology(
            net,
            id=voltage_level_id,
            aligned_buses_or_busbar_count=1,
            switch_kinds="DISCONNECTOR",
        )
    net.create_busbar_sections(third_busbars)
    net.create_extensions("busbarSectionPosition", third_busbar_positions)

    for voltage_level_id, (breaker_open, disconnector_open) in PARALLEL_SWITCH_EDGE_CASES.items():
        pypowsybl.network.create_coupling_device(
            net,
            bus_or_busbar_section_id_1=[f"{voltage_level_id}_1_1"],
            bus_or_busbar_section_id_2=[f"{voltage_level_id}_1_2"],
        )
        pypowsybl.network.create_coupling_device(
            net,
            bus_or_busbar_section_id_1=[f"{voltage_level_id}_1_2"],
            bus_or_busbar_section_id_2=[f"{voltage_level_id}_2_1"],
        )
        if breaker_open and disconnector_open:
            # The open/open case needs one extra path to keep all three busbars in one starting bus group.
            pypowsybl.network.create_coupling_device(
                net,
                bus_or_busbar_section_id_1=[f"{voltage_level_id}_1_1"],
                bus_or_busbar_section_id_2=[f"{voltage_level_id}_2_1"],
            )
        net.update_switches(
            id=[f"{voltage_level_id}_BREAKER", f"{voltage_level_id}_DISCONNECTOR_0_1"],
            open=[breaker_open, disconnector_open],
        )

    busbar_suffixes = ("1_1", "1_2", "2_1")
    lines = []
    for busbar_number, busbar_suffix in enumerate(busbar_suffixes, start=1):
        for index, voltage_level_id in enumerate(voltage_level_ids):
            next_voltage_level_id = voltage_level_ids[(index + 1) % len(voltage_level_ids)]
            lines.append(
                {
                    "id": f"L{busbar_number}_{index + 1}",
                    "bus_or_busbar_section_id_1": f"{voltage_level_id}_{busbar_suffix}",
                    "bus_or_busbar_section_id_2": f"{next_voltage_level_id}_{busbar_suffix}",
                    "r": 0.1,
                    "x": 10.0,
                    "g1": 0.0,
                    "b1": 0.0,
                    "g2": 0.0,
                    "b2": 0.0,
                    "position_order_1": 1,
                    "position_order_2": 2,
                }
            )
    lines.extend(
        [
            {
                "id": "L_SLACK_1",
                "bus_or_busbar_section_id_1": "VL_PARALLEL_SLACK_BBS",
                "bus_or_busbar_section_id_2": "VL_PARALLEL_CC_1_1",
                "r": 0.1,
                "x": 10.0,
                "g1": 0.0,
                "b1": 0.0,
                "g2": 0.0,
                "b2": 0.0,
                "position_order_1": 1,
                "position_order_2": 4,
            },
            {
                "id": "L_SLACK_2",
                "bus_or_busbar_section_id_1": "VL_PARALLEL_SLACK_BBS",
                "bus_or_busbar_section_id_2": "VL_PARALLEL_OC_1_1",
                "r": 0.1,
                "x": 10.0,
                "g1": 0.0,
                "b1": 0.0,
                "g2": 0.0,
                "b2": 0.0,
                "position_order_1": 2,
                "position_order_2": 4,
            },
        ]
    )
    lines_df = pd.DataFrame.from_records(lines, index="id")
    pypowsybl.network.create_line_bays(net, lines_df)

    for voltage_level_id in voltage_level_ids:
        pypowsybl.network.create_load_bay(
            net,
            id=f"{voltage_level_id}_LOAD",
            bus_or_busbar_section_id=f"{voltage_level_id}_2_1",
            p0=25.0,
            q0=0.0,
            position_order=3,
        )
    pypowsybl.network.create_generator_bay(
        net,
        id="PARALLEL_SWITCH_GENERATOR",
        max_p=200.0,
        min_p=0.0,
        voltage_regulator_on=True,
        target_p=100.0,
        target_q=0.0,
        target_v=225.0,
        bus_or_busbar_section_id="VL_PARALLEL_SLACK_BBS",
        position_order=3,
    )
    net.create_extensions(
        "slackTerminal",
        voltage_level_id="VL_PARALLEL_SLACK",
        element_id="PARALLEL_SWITCH_GENERATOR",
    )

    limits = pd.DataFrame.from_records(
        [
            {
                "element_id": line_id,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "value": 1000.0,
                "acceptable_duration": -1,
            }
            for line_id in lines_df.index
        ],
        index="element_id",
    )
    net.create_operational_limits(limits)
    return net


def basic_node_breaker_network_powsybl() -> Network:
    """Create a basic node breaker network with 5 substations and a basic n-1 robust loadflow.

    Returns
    -------
    pypowsybl.network.Network
        The created Powsybl network.
    """
    # substation_id : number of buses
    n_buses = {1: 3, 2: 3, 3: 2, 4: 2, 5: 1}
    net = _prepare_basic_node_breaker_network_powsybl(n_subs=5, n_vls=5, n_buses=n_buses)

    lines = pd.DataFrame.from_records(
        data=[
            {"bus_or_busbar_section_id_1": "BBS1_1", "bus_or_busbar_section_id_2": "BBS2_1"},
            {"bus_or_busbar_section_id_1": "BBS1_2", "bus_or_busbar_section_id_2": "BBS2_2"},
            {"bus_or_busbar_section_id_1": "BBS1_3", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "BBS1_3", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "BBS1_2", "bus_or_busbar_section_id_2": "BBS4_2"},
            {"bus_or_busbar_section_id_1": "BBS2_1", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "BBS2_2", "bus_or_busbar_section_id_2": "BBS3_2"},
            {"bus_or_busbar_section_id_1": "BBS2_1", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "BBS3_1", "bus_or_busbar_section_id_2": "BBS5_1"},
        ]
    )
    lines["r"] = 0.1
    lines["x"] = 10
    lines["g1"] = 0
    lines["b1"] = 0
    lines["g2"] = 0
    lines["b2"] = 0
    lines["position_order_1"] = 1
    lines["position_order_2"] = 1
    for i, _ in lines.iterrows():
        lines.loc[i, "id"] = f"L{i + 1}"
    lines = lines.set_index("id")
    pypowsybl.network.create_line_bays(net, lines)

    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS1_1", "BBS1_2"], bus_or_busbar_section_id_2=["BBS1_2", "BBS1_3"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS2_1"], bus_or_busbar_section_id_2=["BBS2_2"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS2_2"], bus_or_busbar_section_id_2=["BBS2_3"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS3_1"], bus_or_busbar_section_id_2=["BBS3_2"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS4_1"], bus_or_busbar_section_id_2=["BBS4_2"]
    )
    pypowsybl.network.create_load_bay(net, id="load1", bus_or_busbar_section_id="BBS2_1", p0=100, q0=10, position_order=1)
    pypowsybl.network.create_load_bay(net, id="load2", bus_or_busbar_section_id="BBS3_2", p0=100, q0=10, position_order=2)
    pypowsybl.network.create_generator_bay(
        net,
        id="generator1",
        max_p=1000,
        min_p=0,
        voltage_regulator_on=True,
        target_p=50,
        target_q=10,
        target_v=225,
        bus_or_busbar_section_id="BBS1_1",
        position_order=1,
    )
    pypowsybl.network.create_generator_bay(
        net,
        id="generator2",
        max_p=1000,
        min_p=0,
        voltage_regulator_on=True,
        target_p=50,
        target_q=10,
        target_v=225,
        bus_or_busbar_section_id="BBS1_2",
        position_order=1,
    )
    pypowsybl.network.create_generator_bay(
        net,
        id="generator3",
        max_p=1000,
        min_p=0,
        voltage_regulator_on=True,
        target_p=100,
        target_q=10,
        target_v=225,
        bus_or_busbar_section_id="BBS5_1",
        position_order=2,
    )
    limits = pd.DataFrame.from_records(
        data=[
            {
                "element_id": "L1",
                "value": 90,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L2",
                "value": 90,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L3",
                "value": 90,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
        ],
        index="element_id",
    )
    net.create_operational_limits(limits)
    return net


def basic_node_breaker_network_powsybl_v2() -> Network:
    """Create an extended node breaker network with a sixth voltage level and richer coupling layout.

    Returns
    -------
    pypowsybl.network.Network
        The created Powsybl network.
    """
    # substation_id : number of buses
    n_buses = {1: 2, 2: 3, 3: 4, 4: 4, 5: 3}
    net = _prepare_basic_node_breaker_network_powsybl(
        n_subs=6,
        n_vls=6,
        n_buses=n_buses,
        busbar_section_position_updates={
            "BBS3_3": {"section_index": 2, "busbar_index": 1},
            "BBS3_4": {"section_index": 2, "busbar_index": 2},
        },
    )

    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS5_1", "BBS5_1"], bus_or_busbar_section_id_2=["BBS5_2", "BBS5_3"]
    )

    lines = pd.DataFrame.from_records(
        data=[
            {"bus_or_busbar_section_id_1": "BBS1_1", "bus_or_busbar_section_id_2": "BBS2_1"},
            {"bus_or_busbar_section_id_1": "BBS1_2", "bus_or_busbar_section_id_2": "BBS2_2"},
            {"bus_or_busbar_section_id_1": "BBS1_2", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "BBS1_2", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "BBS1_2", "bus_or_busbar_section_id_2": "BBS4_2"},
            {"bus_or_busbar_section_id_1": "BBS2_1", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "BBS2_2", "bus_or_busbar_section_id_2": "BBS3_2"},
            {"bus_or_busbar_section_id_1": "BBS2_1", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "BBS3_1", "bus_or_busbar_section_id_2": "BBS5_1"},
            {"bus_or_busbar_section_id_1": "BBS5_1", "bus_or_busbar_section_id_2": "VL6_1_1"},
        ]
    )
    lines["r"] = 0.2
    lines["x"] = 10
    lines["g1"] = 0
    lines["b1"] = 0
    lines["g2"] = 0
    lines["b2"] = 0
    lines["position_order_1"] = 1
    lines["position_order_2"] = 1
    for i, _ in lines.iterrows():
        lines.loc[i, "id"] = f"L{i + 1}"
    lines = lines.set_index("id")

    # display(lines)
    lines.loc["L3", "r"] = 1
    lines.loc["L3", "x"] = 20

    pypowsybl.network.create_voltage_level_topology(
        net, id="VL6", aligned_buses_or_busbar_count=2, switch_kinds="BREAKER, DISCONNECTOR"
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL6_1_2"], bus_or_busbar_section_id_2=["VL6_2_2"]
    )
    pypowsybl.network.create_load_bay(net, id="load6", bus_or_busbar_section_id="VL6_1_1", p0=100, q0=10, position_order=2)

    pypowsybl.network.create_line_bays(net, lines)
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS1_1"], bus_or_busbar_section_id_2=["BBS1_2"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS2_1"], bus_or_busbar_section_id_2=["BBS2_2"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS2_2"], bus_or_busbar_section_id_2=["BBS2_3"]
    )
    pypowsybl.network.create_coupling_device(
        net,
        bus_or_busbar_section_id_1=["BBS3_1", "BBS3_1", "BBS3_2"],
        bus_or_busbar_section_id_2=["BBS3_2", "BBS3_3", "BBS3_4"],
    )
    pypowsybl.network.create_coupling_device(
        net,
        bus_or_busbar_section_id_1=["BBS4_1", "BBS4_1", "BBS4_1"],
        bus_or_busbar_section_id_2=["BBS4_2", "BBS4_3", "BBS4_4"],
    )

    pypowsybl.network.create_load_bay(net, id="load1", bus_or_busbar_section_id="BBS2_1", p0=100, q0=10, position_order=1)
    pypowsybl.network.create_load_bay(net, id="load2", bus_or_busbar_section_id="BBS3_2", p0=100, q0=10, position_order=2)
    pypowsybl.network.create_generator_bay(
        net,
        id="generator1",
        max_p=1000,
        min_p=0,
        voltage_regulator_on=True,
        target_p=50,
        target_q=10,
        target_v=225,
        bus_or_busbar_section_id="BBS1_1",
        position_order=1,
    )
    pypowsybl.network.create_generator_bay(
        net,
        id="generator2",
        max_p=1000,
        min_p=0,
        voltage_regulator_on=True,
        target_p=50,
        target_q=10,
        target_v=225,
        bus_or_busbar_section_id="BBS1_2",
        position_order=1,
    )
    pypowsybl.network.create_generator_bay(
        net,
        id="generator3",
        max_p=1000,
        min_p=0,
        voltage_regulator_on=True,
        target_p=100,
        target_q=10,
        target_v=225,
        bus_or_busbar_section_id="BBS5_3",
        position_order=2,
    )
    limits = pd.DataFrame.from_records(
        data=[
            {
                "element_id": "L1",
                "value": 90,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L2",
                "value": 90,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L3",
                "value": 90,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
        ],
        index="element_id",
    )
    net.create_operational_limits(limits)
    net.update_switches(id="VL5_BREAKER", open=True)

    return net


def powsybl_case9241() -> pypowsybl.network.Network:
    """Load the Powsybl case9241 grid.

    Returns
    -------
    pypowsybl.network.Network
        The loaded Powsybl pegase case9241 network.
    """
    pandapower_net = pandapower.networks.case9241pegase()
    net = load_pandapower_net_for_powsybl(pandapower_net, check_trafo_resistance=False)

    return net


def powsybl_case1354() -> pypowsybl.network.Network:
    """Load the Powsybl case1354 grid.

    Returns
    -------
    pypowsybl.network.Network
        The loaded Powsybl pegase case1354 network.
    """
    pandapower_net = pandapower.networks.case1354pegase()
    net = load_pandapower_net_for_powsybl(pandapower_net, check_trafo_resistance=False)

    return net


def create_busbar_b_in_ieee(net: pypowsybl.network.Network) -> None:
    """Split every bus of a bus-breaker IEEE grid into busbar A and busbar B, joined by a closed coupler.

    Busbar A keeps the id of the bus, busbar B gets the id with '_b' suffixed and the coupler the id 'SWITCH-<bus id>'.
    Every second asset end of a bus, in the order of the asset ids, moves to busbar B. A bus-breaker station cannot move
    an asset to another busbar, so opening the coupler is the split of the station. While the coupler is closed, the
    loadflow is the same as before.

    Parameters
    ----------
    net : pypowsybl.network.Network
        The network to create the busbar Bs in, will be modified in place
    """
    buses = net.get_bus_breaker_view_buses()
    net.create_buses(
        id=(buses.index + "_b").tolist(),
        voltage_level_id=buses.voltage_level_id.tolist(),
        name=(buses.name + "_b").tolist(),
    )
    net.create_switches(
        id=("SWITCH-" + buses.index).tolist(),
        bus1_id=buses.index.tolist(),
        bus2_id=(buses.index + "_b").tolist(),
        voltage_level_id=buses.voltage_level_id.tolist(),
        kind=["BREAKER"] * len(buses),
        open=[False] * len(buses),
        retained=[True] * len(buses),
    )

    asset_ends = []
    for get_elements, update_elements, bus_columns in [
        (net.get_lines, net.update_lines, ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]),
        (
            net.get_2_windings_transformers,
            net.update_2_windings_transformers,
            ["bus_breaker_bus1_id", "bus_breaker_bus2_id"],
        ),
        (net.get_generators, net.update_generators, ["bus_breaker_bus_id"]),
        (net.get_loads, net.update_loads, ["bus_breaker_bus_id"]),
        (net.get_shunt_compensators, net.update_shunt_compensators, ["bus_breaker_bus_id"]),
    ]:
        elements = get_elements(attributes=bus_columns)
        for bus_column in bus_columns:
            asset_ends.append(
                pd.DataFrame(
                    {
                        "update": update_elements,
                        "bus_column": bus_column,
                        "id": elements.index,
                        "bus_id": elements[bus_column].to_numpy(),
                    }
                )
            )
    asset_ends = pd.concat(asset_ends, ignore_index=True)
    asset_ends = asset_ends[asset_ends.bus_id.isin(buses.index)].sort_values(["bus_id", "id", "bus_column"])
    moved_ends = asset_ends[asset_ends.groupby("bus_id").cumcount() % 2 == 1]
    for (update_elements, bus_column), ends in moved_ends.groupby(["update", "bus_column"], sort=False):
        update_elements(id=ends.id.tolist(), **{bus_column: (ends.bus_id + "_b").tolist()})


def extract_bus_group_info_powsybl(net: Network, base_folder: Path) -> None:
    masks = create_default_network_masks(net)
    masks = replace(
        masks,
        relevant_subs=np.ones(len(net.get_buses()), dtype=bool),
        busbar_for_nminus1=np.ones(len(net.get_busbar_sections()), dtype=bool),
    )
    master_data = get_master_asset_topology(
        network=net,
        network_masks=masks,
        importer_parameters=ImporterParameters(
            area_settings=AreaSettings(control_area=[""], view_area=[""], nminus1_area=[""], cutoff_voltage=1),
            data_folder=base_folder,
            grid_model_file=base_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"],
        ),
    )
    stations = materialize_runtime_bus_groups_from_network_state(network=net, master_data=master_data)
    target = base_folder / PREPROCESSING_PATHS["asset_topology_runtime_file_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    save_asset_topology_bus_groups(
        filename=target,
        bus_groups=RuntimeAssetTopology(bus_groups=stations),
    )
    save_master_asset_topology(
        filename=base_folder / PREPROCESSING_PATHS["asset_topology_master_data_file_path"],
        master_data=master_data,
    )


def case14_matching_asset_topo_powsybl(folder: Path) -> None:
    net = pypowsybl.network.create_ieee14()
    create_busbar_b_in_ieee(net)
    os.makedirs(folder, exist_ok=True)

    grid_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_path)

    # create asset topology
    extract_bus_group_info_powsybl(net, folder)

    # create masks
    output_path_masks = folder / PREPROCESSING_PATHS["masks_path"]
    output_path_masks.mkdir(parents=True, exist_ok=True)
    rel_sub_mask = np.ones(len(net.get_buses()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["relevant_subs"], rel_sub_mask)
    line_mask = np.ones(len(net.get_lines()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_relieve"], line_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_nminus1"], line_mask)
    trafo_mask = np.ones(len(net.get_2_windings_transformers()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_relieve"], trafo_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_nminus1"], trafo_mask)
    gen_mask = np.ones(len(net.get_generators()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["generator_for_nminus1"], gen_mask)


# ruff: noqa: PLR0915
# sonar: noqa: S3776
def create_complex_grid_battery_hvdc_svc_3w_trafo(
    linear_pst: np.ndarray | None = None, connect_line_out_of_service: bool = False
) -> Network:
    """Create a complex grid with batteries, HVDC, SVC, and three-winding transformers using PowSyBl.

    Goal of this grid is to collect a set of edge cases for the asset topology extraction and bus group materialization.
    It contains wired setups and realistic data fragments that an importer needs to handle correctly.
    This grid will be constantly expanded with new edge cases, so it is not a static test fixture.

    Important:
    Do not change the existing grid setup, only expand it with new edge cases. Every existing element has been
    carefully designed to test a specific edge case.

    This is a comprehensive test fixture, not a realistic representation of an actual grid. Its base case should
    converge in about 10 iterations with a tolerance of $1e-6$. Do not try to make sense of the load flow itself.

    The NL area models four connected substations. The main 380 kV node-breaker station has multiple busbars,
    an additional busbar section, a double-breaker coupler, and disconnector paths used to exercise switching
    and busbar-outage handling. The switch setup between the busbars are disigned to catch potential issues
    in the asset topology extraction and bus group materialization.
    Main features are:
    - coupler with multiple BREAKER
    - coupler with multiple DISCONNECTOR between two BREAKER
    - coupler with multiple DISCONNECTOR on on side (in the bay path, not directly connected to the busbar)
    - empty bay in VL: VL_NL_2_380 and VL_NL_3_MV


    Special voltage levels are:
    - wired 3 winding transformer setups
    - FR is by design connected but has no injections and an active pst (with no injection)

    VL_MV:
    - parallel coupler to an open disconnector
    - closed disconnector -> busbar propagation

    VL_MV_load:
    - separate busbar section with an in service PST leading to an out of service LINE

    VL_3W_MV:
    - three-winding transformer connected to both busbars with its disconnectors

    VL_3W_LV:
    - empty VL_3W_LV_1_2 busbar

    VL_2W_MV_HV_MV_INT:
    - two busbar with no coupler
    -> is used in propagation tests -> test removes the breaker for the lines

    Dangling_NL_BE_1_NL, Dangling_NL_BE_1_BE and others:
    - the boundary nodes have different p0 and q0 settings than the actual flow over the tie line
    -> if reduced via the powsybl net.reduce_by_ids_and_depths() function, the loadflow will not match
    -> solution: set first the p0 and q0 of the boundary nodes to match the actual flow over the tie line,
       then reduce the network

    GEN_NL_deep_island (VL_NL_6_380):
    - an NL generator on a radial line (L_NL_6_GB_7, without limits) at the end of the GB deep island chain
    - far from every monitored branch, so the DC solver's node reduction merges its node into REDUCED_NODE
      unless the node of an outaged injection is kept
    -> the data folder builder of the DC solver puts L_NL_6_GB_7 and VL_NL_6_380 on the ignore list, so neither the
       line nor the busbar is an N-1 case and the generator outage is the only reason to keep the node

    Dangling_LU_BE (VL_HV_gen) and Dangling_LU_DE (VL_DE_1):
    - unpaired boundary lines with pairing keys XBE_LU11 and XDE_LU11 and p0 = q0 = 0, so the standalone load flow
      is unchanged
    - ``net.merge(create_lu_ucte_grid())`` pairs them with the X-nodes of the LU UCTE grid into two tie lines,
      see :func:`create_lu_ucte_grid`

    Parameters
    ----------
    linear_pst : np.ndarray | None
        Whether to use linear phase-shifting transformers
    connect_line_out_of_service : bool
        Whether to connect the line that is out of service.

    Returns
    -------
    Network
        The created complex grid network.
    """
    if linear_pst is None:
        linear_pst = np.array([False, False, False])
    n = pypowsybl.network.create_empty("TESTGRID_NODE_BREAKER_HVDC_BAT_SVC_3W_TRAFO")

    def build_pst_steps(pst_id: str, taps: np.ndarray, is_linear: bool) -> pd.DataFrame:
        """Build phase tap changer step data for one PST."""
        b_val, g_val = 0.0, 0.0
        alpha_min, alpha_max = -21.0, 28.0
        x_min, x_max = -20.0, 30.0
        r_min, r_max = -15.0, 25.0
        rho_min, rho_max = 0.9975, 1.0025

        alphas = np.linspace(alpha_min, alpha_max, len(taps))
        x_vals = np.abs(np.linspace(x_min, x_max, len(taps)))
        r_vals = np.abs(np.linspace(r_min, r_max, len(taps)))
        rho_vals = np.ones(len(taps)) if is_linear else np.linspace(rho_min, rho_max, len(taps))

        if is_linear:
            x_vals = np.zeros_like(x_vals)
            r_vals = np.zeros_like(r_vals)

        rows = [
            (pst_id, b_val, g_val, r_val, x_val, rho_val, alpha)
            for r_val, x_val, rho_val, alpha in zip(r_vals, x_vals, rho_vals, alphas, strict=True)
        ]

        return pd.DataFrame.from_records(data=rows, index="id", columns=["id", "b", "g", "r", "x", "rho", "alpha"])

    # ---------------------------------------------------------------------
    # 1) Substations
    # ---------------------------------------------------------------------
    substations_df = pd.DataFrame(
        [
            {"id": "S_3W", "name": "S_3W", "tso": "TSO", "country": "BE"},
            {"id": "S_2W_MV_LV", "name": "S_2W_MV_LV", "tso": "TSO", "country": "BE"},
            {"id": "S_LV_load", "name": "S_LV_load", "tso": "TSO", "country": "BE"},
            {"id": "S_MV_load", "name": "S_MV_load", "tso": "TSO", "country": "BE"},
            {"id": "S_MV_svc", "name": "S_MV_svc", "tso": "TSO", "country": "BE"},
            {"id": "S_MV", "name": "S_MV", "tso": "TSO", "country": "BE"},
            {"id": "S_2W_MV_HV", "name": "S_2W_MV_HV", "tso": "TSO", "country": "BE"},
            {"id": "S_HV_gen", "name": "S_2W_HV_gen", "tso": "TSO", "country": "BE"},
            {"id": "S_HV_vsc", "name": "S_HV_vsc", "tso": "TSO", "country": "BE"},
            {"id": "S_DE_1", "name": "S_DE_1", "tso": "TSO", "country": "DE"},
            {"id": "S_DE_2", "name": "S_DE_2", "tso": "TSO", "country": "DE"},
            {"id": "S_FR_1", "name": "S_FR_1", "tso": "TSO", "country": "FR"},
            {"id": "S_FR_2", "name": "S_FR_2", "tso": "TSO", "country": "FR"},
            {"id": "S_CH_1", "name": "S_CH_1", "tso": "TSO", "country": "CH"},
            {"id": "S_NL_1", "name": "S_NL_1", "tso": "TSO", "country": "NL"},
            {"id": "S_NL_2", "name": "S_NL_2", "tso": "TSO", "country": "NL"},
            {"id": "S_NL_3", "name": "S_NL_3", "tso": "TSO", "country": "NL"},
            {"id": "S_NL_4", "name": "S_NL_4", "tso": "TSO", "country": "NL"},
            {"id": "S_NL_5", "name": "S_NL_5", "tso": "TSO", "country": "NL"},
            {"id": "S_GB_NL_4_REMOTE", "name": "S_GB_NL_4_REMOTE", "tso": "TSO", "country": "GB"},
            {"id": "S_GB_1", "name": "S_GB_1", "tso": "TSO", "country": "GB"},
            {"id": "S_GB_2", "name": "S_GB_2", "tso": "TSO", "country": "GB"},
            {"id": "S_GB_3", "name": "S_GB_3", "tso": "TSO", "country": "GB"},
            {"id": "S_GB_4", "name": "S_GB_4", "tso": "TSO", "country": "GB"},
            {"id": "S_GB_5", "name": "S_GB_5", "tso": "TSO", "country": "GB"},
            {"id": "S_GB_6", "name": "S_GB_6", "tso": "TSO", "country": "GB"},
            {"id": "S_GB_7", "name": "S_GB_7", "tso": "TSO", "country": "GB"},
            {"id": "S_NL_6", "name": "S_NL_6", "tso": "TSO", "country": "NL"},
        ]
    ).set_index("id")
    n.create_substations(df=substations_df)

    # ---------------------------------------------------------------------
    # 2) Voltage levels
    # ---------------------------------------------------------------------
    vls_df = pd.DataFrame(
        [
            {
                "id": "VL_3W_HV",
                "name": "VL_3W_HV",
                "substation_id": "S_3W",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_3W_MV",
                "name": "VL_3W_MV",
                "substation_id": "S_3W",
                "nominal_v": 110.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_3W_LV",
                "name": "VL_3W_LV",
                "substation_id": "S_3W",
                "nominal_v": 63.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_2W_MV_LV_MV",
                "name": "VL_2W_MV_LV_MV",
                "substation_id": "S_2W_MV_LV",
                "nominal_v": 110.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_2W_MV_LV_LV",
                "name": "VL_2W_MV_LV_LV",
                "substation_id": "S_2W_MV_LV",
                "nominal_v": 63.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_LV_load",
                "name": "VL_LV_load",
                "substation_id": "S_LV_load",
                "nominal_v": 63.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_MV_load",
                "name": "VL_MV_load",
                "substation_id": "S_MV_load",
                "nominal_v": 110.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_MV_svc",
                "name": "VL_MV_svc",
                "substation_id": "S_MV_svc",
                "nominal_v": 110.0,
                "topology_kind": "NODE_BREAKER",
            },
            {"id": "VL_MV", "name": "VL_MV", "substation_id": "S_MV", "nominal_v": 110.0, "topology_kind": "NODE_BREAKER"},
            {
                "id": "VL_2W_MV_HV_MV",
                "name": "VL_2W_MV_HV_MV",
                "substation_id": "S_2W_MV_HV",
                "nominal_v": 110.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_2W_MV_HV_MV_INT",
                "name": "VL_2W_MV_HV_MV_INT",
                "substation_id": "S_2W_MV_HV",
                "nominal_v": 110.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_2W_MV_HV_HV",
                "name": "VL_2W_MV_HV_HV",
                "substation_id": "S_2W_MV_HV",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_HV_gen",
                "name": "VL_HV_gen",
                "substation_id": "S_HV_gen",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_HV_vsc",
                "name": "VL_HV_vsc",
                "substation_id": "S_HV_vsc",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_DE_1",
                "name": "VL_DE_1",
                "substation_id": "S_DE_1",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_DE_2",
                "name": "VL_DE_2",
                "substation_id": "S_DE_2",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_FR_1",
                "name": "VL_FR_1",
                "substation_id": "S_FR_1",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_FR_2",
                "name": "VL_FR_2",
                "substation_id": "S_FR_2",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_CH_1",
                "name": "VL_CH_1",
                "substation_id": "S_CH_1",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_380",
                "name": "VL_NL_380",
                "substation_id": "S_NL_1",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_3W_1_MV",
                "name": "VL_NL_3W_1_MV",
                "substation_id": "S_NL_1",
                "nominal_v": 220.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_3W_1_LV",
                "name": "VL_NL_3W_1_LV",
                "substation_id": "S_NL_1",
                "nominal_v": 70.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_3W_2_MV",
                "name": "VL_NL_3W_2_MV",
                "substation_id": "S_NL_1",
                "nominal_v": 220.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_3W_2_LV",
                "name": "VL_NL_3W_2_LV",
                "substation_id": "S_NL_1",
                "nominal_v": 70.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_2_380",
                "name": "VL_NL_2_380",
                "substation_id": "S_NL_2",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_2_MV",
                "name": "VL_NL_2_MV",
                "substation_id": "S_NL_2",
                "nominal_v": 220.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_3_380",
                "name": "VL_NL_3_380",
                "substation_id": "S_NL_3",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_3_MV",
                "name": "VL_NL_3_MV",
                "substation_id": "S_NL_3",
                "nominal_v": 220.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_4_380",
                "name": "VL_NL_4_380",
                "substation_id": "S_NL_4",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_4_220",
                "name": "VL_NL_4_220",
                "substation_id": "S_NL_4",
                "nominal_v": 220.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_4_70",
                "name": "VL_NL_4_70",
                "substation_id": "S_NL_4",
                "nominal_v": 70.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_5_380",
                "name": "VL_NL_5_380",
                "substation_id": "S_NL_5",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_NL_4_REMOTE_380",
                "name": "VL_GB_NL_4_REMOTE_380",
                "substation_id": "S_GB_NL_4_REMOTE",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_1_380",
                "name": "VL_GB_1_380",
                "substation_id": "S_GB_1",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_2_380",
                "name": "VL_GB_2_380",
                "substation_id": "S_GB_2",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_3_380",
                "name": "VL_GB_3_380",
                "substation_id": "S_GB_3",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_4_380",
                "name": "VL_GB_4_380",
                "substation_id": "S_GB_4",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_5_380",
                "name": "VL_GB_5_380",
                "substation_id": "S_GB_5",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_6_380",
                "name": "VL_GB_6_380",
                "substation_id": "S_GB_6",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_GB_7_380",
                "name": "VL_GB_7_380",
                "substation_id": "S_GB_7",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_NL_6_380",
                "name": "VL_NL_6_380",
                "substation_id": "S_NL_6",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
        ]
    ).set_index("id")
    n.create_voltage_levels(df=vls_df)

    # ---------------------------------------------------------------------
    #  Busbar layouts
    # ---------------------------------------------------------------------
    kwargs_no_layout = {"aligned_buses_or_busbar_count": 1, "section_count": 1, "switch_kinds": ""}
    kwargs_basic_layout = {"aligned_buses_or_busbar_count": 1, "section_count": 2, "switch_kinds": "BREAKER"}
    kwargs_two_busbar_layout = {"aligned_buses_or_busbar_count": 2, "section_count": 1, "switch_kinds": ""}
    kwargs_three_busbar_layout = {"aligned_buses_or_busbar_count": 3, "section_count": 1, "switch_kinds": ""}
    kwargs_four_busbar_layout = {"aligned_buses_or_busbar_count": 2, "section_count": 2, "switch_kinds": "BREAKER"}
    kwargs_four_busbar_disconnector_layout = {
        "aligned_buses_or_busbar_count": 2,
        "section_count": 2,
        "switch_kinds": "DISCONNECTOR",
    }

    no_layout_list = [
        "VL_LV_load",
        "VL_DE_2",
        "VL_FR_2",
        "VL_CH_1",
        "VL_NL_3W_1_LV",
        "VL_NL_3W_2_LV",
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
    basic_layout_list = ["VL_2W_MV_LV_LV", "VL_3W_LV", "VL_DE_1", "VL_FR_1", "VL_NL_3_MV", "VL_NL_2_MV"]
    two_busbar_layout_list = [
        "VL_3W_MV",
        "VL_2W_MV_LV_MV",
        "VL_MV_svc",
        "VL_HV_gen",
        "VL_NL_3W_1_MV",
        "VL_NL_3W_2_MV",
        "VL_NL_3_380",
        "VL_NL_4_380",
    ]
    three_busbar_layout_list = ["VL_2W_MV_HV_MV", "VL_NL_380", "VL_NL_2_380"]
    four_busbar_layout_list = ["VL_3W_HV", "VL_2W_MV_HV_HV", "VL_HV_vsc"]
    four_busbar_disconnector_layout_list = [
        "VL_MV",
        "VL_MV_load",
    ]

    def _create_busbars(voltage_list: list, kwargs: dict) -> None:
        for vl in voltage_list:
            pypowsybl.network.create_voltage_level_topology(network=n, id=vl, **kwargs)
            if kwargs["aligned_buses_or_busbar_count"] == 2 or kwargs["aligned_buses_or_busbar_count"] == 3:
                pypowsybl.network.create_coupling_device(
                    n,
                    bus_or_busbar_section_id_1=[f"{vl}_1_1"],
                    bus_or_busbar_section_id_2=[f"{vl}_2_1"],
                )

    _create_busbars(no_layout_list, kwargs_no_layout)
    _create_busbars(basic_layout_list, kwargs_basic_layout)
    _create_busbars(two_busbar_layout_list, kwargs_two_busbar_layout)
    _create_busbars(three_busbar_layout_list, kwargs_three_busbar_layout)
    _create_busbars(four_busbar_layout_list, kwargs_four_busbar_layout)
    _create_busbars(four_busbar_disconnector_layout_list, kwargs_four_busbar_disconnector_layout)

    # special case for VL_NL_380
    busbars = pd.DataFrame.from_records(
        index="id",
        data=[{"voltage_level_id": "VL_NL_380", "id": "VL_NL_380_1_2", "node": 40}],
    )
    busbar_positions = pd.DataFrame.from_records(
        index="id",
        data=[{"id": "VL_NL_380_1_2", "section_index": 2, "busbar_index": 1}],
    )
    n.create_busbar_sections(busbars)
    n.create_extensions("busbarSectionPosition", busbar_positions)

    n.open_switch("VL_NL_380_DISCONNECTOR_3_0")
    pypowsybl.network.create_voltage_level_topology(
        network=n,
        id="VL_2W_MV_HV_MV_INT",
        aligned_buses_or_busbar_count=2,
        section_count=1,
        switch_kinds="",
    )

    # refine busbar layouts for specific voltage levels
    pypowsybl.network.create_coupling_device(
        n,
        bus_or_busbar_section_id_1=["VL_2W_MV_HV_HV_1_2"],
        bus_or_busbar_section_id_2=["VL_2W_MV_HV_HV_2_2"],
    )

    pypowsybl.network.create_coupling_device(
        n,
        bus_or_busbar_section_id_1=["VL_HV_gen_1_1"],
        bus_or_busbar_section_id_2=["VL_HV_gen_2_1"],
    )

    pypowsybl.network.create_coupling_device(
        n,
        bus_or_busbar_section_id_1=["VL_MV_load_1_2"],
        bus_or_busbar_section_id_2=["VL_MV_load_1_1"],
    )
    # remove switches -> connection replaced by PST
    n.remove_elements("VL_DE_1_BREAKER_1_1")
    n.remove_elements("VL_FR_1_BREAKER_1_1")
    n.remove_elements("VL_MV_load_DISCONNECTOR_0_2")
    n.remove_elements("VL_MV_load_DISCONNECTOR_1_3")

    # create a coupler that spans over a opened on closed disconnector to test the coupler functionality
    pypowsybl.network.create_coupling_device(
        n,
        bus_or_busbar_section_id_1=["VL_MV_1_2"],
        bus_or_busbar_section_id_2=["VL_MV_2_2"],
    )
    pypowsybl.network.create_coupling_device(
        n,
        bus_or_busbar_section_id_1=["VL_MV_1_1"],
        bus_or_busbar_section_id_2=["VL_MV_1_2"],
    )
    n.open_switch("VL_MV_DISCONNECTOR_0_2")

    # Double-breaker coupler: busbar 1 -> disconnector -> breaker -> breaker -> disconnector -> busbar 2.
    n.create_switches(
        id=[
            "NL_1_COUPLER_1_DISCONNECTOR_2_1",
            "NL_1_COUPLER_1_DISCONNECTOR_3_1",
            "NL_1_COUPLER_BREAKER_1",
            "NL_1_COUPLER_BREAKER_2",
            "NL_1_COUPLER_2_DISCONNECTOR_1_1",
            "NL_1_COUPLER_2_DISCONNECTOR_3_1",
        ],
        voltage_level_id=["VL_NL_380"] * 6,
        node1=[1, 2, 10, 11, 12, 12],
        node2=[10, 10, 11, 12, 0, 2],
        kind=["DISCONNECTOR", "DISCONNECTOR", "BREAKER", "BREAKER", "DISCONNECTOR", "DISCONNECTOR"],
        open=[False, True, False, False, True, False],
    )
    # 3 busbar disconnector -> breaker -> two disconnectors -> breaker -> 1 busbar disconnector.
    n.remove_elements("VL_NL_380_DISCONNECTOR_3_0")
    n.remove_elements("VL_NL_380_DISCONNECTOR_3_1")
    n.create_switches(
        id=[
            "VL_NL_380_BREAKER_DISCONNECTOR_4_0",
            "VL_NL_380_BREAKER_DISCONNECTOR_4_1",
        ],
        voltage_level_id=["VL_NL_380"] * 2,
        node1=[3, 41],
        node2=[41, 40],
        kind=["DISCONNECTOR", "DISCONNECTOR"],
        open=[False, False],
    )

    # busbars disconnectors -> breaker -> two disconnectors -> breaker -> busbars disconnectors.
    n.remove_elements("VL_NL_2_380_BREAKER")
    n.create_switches(
        id=[
            "VL_NL_2_380_BREAKER_1",
            "VL_NL_2_380_BREAKER_1_DISCONNECTOR",
            "VL_NL_2_380_BREAKER_2_DISCONNECTOR",
            "VL_NL_2_380_BREAKER_2",
        ],
        voltage_level_id=["VL_NL_2_380"] * 4,
        node1=[4, 21, 22, 23],
        node2=[21, 22, 23, 3],
        kind=["BREAKER", "DISCONNECTOR", "DISCONNECTOR", "BREAKER"],
        open=[False, False, False, False],
    )

    # ---------------------------------------------------------------------
    # 3) AC lines
    # ---------------------------------------------------------------------
    # LV (63 kV)
    lv_short = {"r": 3.5, "x": 9.0, "g1": 0.0, "b1": 7.5586e-06, "g2": 0.0, "b2": 7.5586e-06}
    lv_long = {"r": 5.0, "x": 15.0, "g1": 0.0, "b1": 2.5195e-05, "g2": 0.0, "b2": 2.5195e-05}

    # MV (110 kV)
    mv_short = {"r": 1.8, "x": 5.1, "g1": 0.0, "b1": 3.3058e-06, "g2": 0.0, "b2": 3.3058e-06}
    mv_long = {"r": 4.8, "x": 20.5, "g1": 0.0, "b1": 9.9174e-06, "g2": 0.0, "b2": 9.9174e-06}

    # HV (380 kV)
    hv_short = {"r": 0.8, "x": 8.8, "g1": 0.0, "b1": 3.4626e-07, "g2": 0.0, "b2": 3.4626e-07}
    hv_long = {"r": 1.0, "x": 15.0, "g1": 0.0, "b1": 1.1080e-06, "g2": 0.0, "b2": 1.1080e-06}

    # LV lines
    lv_lines = pd.DataFrame(
        [
            {"bus_or_busbar_section_id_1": "VL_3W_LV_1_1", "bus_or_busbar_section_id_2": "VL_LV_load_1_1", **lv_short},
            {"bus_or_busbar_section_id_1": "VL_2W_MV_LV_LV_1_1", "bus_or_busbar_section_id_2": "VL_LV_load_1_1", **lv_long},
        ]
    )
    lv_lines["position_order_1"] = 1
    lv_lines["position_order_2"] = 1

    # MV lines (first 5 short, rest long based on your list)
    mv_lines = pd.DataFrame(
        [
            {"bus_or_busbar_section_id_1": "VL_MV_svc_1_1", "bus_or_busbar_section_id_2": "VL_3W_MV_1_1", **mv_short},
            {"bus_or_busbar_section_id_1": "VL_MV_svc_1_1", "bus_or_busbar_section_id_2": "VL_2W_MV_HV_MV_1_1", **mv_short},
            {"bus_or_busbar_section_id_1": "VL_2W_MV_LV_MV_1_1", "bus_or_busbar_section_id_2": "VL_3W_MV_1_1", **mv_short},
            {"bus_or_busbar_section_id_1": "VL_MV_load_1_1", "bus_or_busbar_section_id_2": "VL_MV_2_2", **mv_short},
            {"bus_or_busbar_section_id_1": "VL_2W_MV_HV_MV_3_1", "bus_or_busbar_section_id_2": "VL_MV_2_1", **mv_short},
            {
                "bus_or_busbar_section_id_1": "VL_2W_MV_HV_MV_INT_1_1",
                "bus_or_busbar_section_id_2": "VL_2W_MV_HV_MV_1_1",
                **mv_short,
            },
            {
                "bus_or_busbar_section_id_1": "VL_2W_MV_HV_MV_INT_2_1",
                "bus_or_busbar_section_id_2": "VL_2W_MV_HV_MV_2_1",
                **mv_short,
            },
            {"bus_or_busbar_section_id_1": "VL_MV_load_1_1", "bus_or_busbar_section_id_2": "VL_2W_MV_LV_MV_1_1", **mv_long},
            {"bus_or_busbar_section_id_1": "VL_MV_1_1", "bus_or_busbar_section_id_2": "VL_3W_MV_1_1", **mv_long},
            {"bus_or_busbar_section_id_1": "VL_MV_1_2", "bus_or_busbar_section_id_2": "VL_3W_MV_1_1", **mv_long},
            {"bus_or_busbar_section_id_1": "VL_MV_svc_1_1", "bus_or_busbar_section_id_2": "VL_2W_MV_LV_MV_1_1", **mv_long},
            {"bus_or_busbar_section_id_1": "VL_MV_svc_1_1", "bus_or_busbar_section_id_2": "VL_MV_2_1", **mv_long},
            {"bus_or_busbar_section_id_1": "VL_MV_load_1_1", "bus_or_busbar_section_id_2": "VL_2W_MV_HV_MV_1_1", **mv_long},
        ]
    )
    mv_lines["position_order_1"] = 1
    mv_lines["position_order_2"] = 1

    # HV lines (first 4 short, last 4 long)
    hv_lines = pd.DataFrame(
        [
            {"bus_or_busbar_section_id_1": "VL_3W_HV_1_1", "bus_or_busbar_section_id_2": "VL_HV_vsc_1_1", **hv_short},
            {"bus_or_busbar_section_id_1": "VL_3W_HV_2_1", "bus_or_busbar_section_id_2": "VL_HV_vsc_2_1", **hv_short},
            {"bus_or_busbar_section_id_1": "VL_2W_MV_HV_HV_1_2", "bus_or_busbar_section_id_2": "VL_HV_gen_1_1", **hv_short},
            {"bus_or_busbar_section_id_1": "VL_2W_MV_HV_HV_2_2", "bus_or_busbar_section_id_2": "VL_HV_gen_2_1", **hv_short},
            {"bus_or_busbar_section_id_1": "VL_3W_HV_1_1", "bus_or_busbar_section_id_2": "VL_HV_gen_1_1", **hv_long},
            {"bus_or_busbar_section_id_1": "VL_3W_HV_2_1", "bus_or_busbar_section_id_2": "VL_HV_gen_2_1", **hv_long},
            {"bus_or_busbar_section_id_1": "VL_2W_MV_HV_HV_1_1", "bus_or_busbar_section_id_2": "VL_HV_vsc_1_1", **hv_long},
            {"bus_or_busbar_section_id_1": "VL_2W_MV_HV_HV_2_1", "bus_or_busbar_section_id_2": "VL_HV_vsc_2_1", **hv_long},
        ]
    )
    hv_lines["position_order_1"] = 1
    hv_lines["position_order_2"] = 1

    lines = pd.concat([lv_lines, mv_lines, hv_lines], ignore_index=True)
    lines["id"] = [f"L{i + 1}" for i in range(len(lines))]
    lines = lines.set_index("id")
    pypowsybl.network.create_line_bays(n, df=lines)

    de_be_lines = pd.DataFrame(
        [
            {
                "id": "L_DE_BE_1",
                "bus_or_busbar_section_id_1": "VL_HV_vsc_2_1",
                "bus_or_busbar_section_id_2": "VL_DE_2_1_1",
                **hv_long,
                "position_order_1": 2,
                "position_order_2": 1,
            },
            {
                "id": "L_DE_BE_2",
                "bus_or_busbar_section_id_1": "VL_HV_gen_2_1",
                "bus_or_busbar_section_id_2": "VL_DE_1_1_1",
                **hv_long,
                "position_order_1": 2,
                "position_order_2": 2,
            },
            {
                "id": "L_DE_DE_1",
                "bus_or_busbar_section_id_1": "VL_DE_1_1_2",
                "bus_or_busbar_section_id_2": "VL_DE_2_1_1",
                **hv_short,
                "position_order_1": 1,
                "position_order_2": 2,
            },
            {
                "id": "L_FR_FR_1",
                "bus_or_busbar_section_id_1": "VL_FR_1_1_2",
                "bus_or_busbar_section_id_2": "VL_FR_2_1_1",
                **hv_short,
                "position_order_1": 1,
                "position_order_2": 1,
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_line_bays(n, df=de_be_lines)

    nl_lines = pd.DataFrame(
        [
            {
                "id": "L_NL_1_2",
                "bus_or_busbar_section_id_1": "VL_NL_380_2_1",
                "bus_or_busbar_section_id_2": "VL_NL_2_380_1_1",
                **hv_short,
                "position_order_1": 32,
                "position_order_2": 30,
            },
            {
                "id": "L_NL_1_3",
                "bus_or_busbar_section_id_1": "VL_NL_380_3_1",
                "bus_or_busbar_section_id_2": "VL_NL_3_380_1_1",
                **hv_short,
                "position_order_1": 33,
                "position_order_2": 30,
            },
            {
                "id": "L_NL_1_4",
                "bus_or_busbar_section_id_1": "VL_NL_2_380_2_1",
                "bus_or_busbar_section_id_2": "VL_NL_3_380_1_1",
                **hv_long,
                "position_order_1": 33,
                "position_order_2": 30,
            },
            {
                "id": "L_NL_1_5",
                "bus_or_busbar_section_id_1": "VL_NL_380_1_2",
                "bus_or_busbar_section_id_2": "VL_NL_2_380_1_1",
                **hv_long,
                "position_order_1": 33,
                "position_order_2": 30,
            },
            {
                "id": "L_NL_1_6",
                "bus_or_busbar_section_id_1": "VL_NL_380_1_2",
                "bus_or_busbar_section_id_2": "VL_NL_3_380_2_1",
                **hv_long,
                "position_order_1": 33,
                "position_order_2": 30,
            },
            {
                "id": "L_NL_1_7",
                "bus_or_busbar_section_id_1": "VL_NL_2_MV_1_2",
                "bus_or_busbar_section_id_2": "VL_NL_3_MV_1_2",
                **mv_long,
                "position_order_1": 33,
                "position_order_2": 30,
            },
            {
                "id": "L_NL_1_8",
                "bus_or_busbar_section_id_1": "VL_NL_2_380_2_1",
                "bus_or_busbar_section_id_2": "VL_NL_3_MV_1_2",
                **mv_long,
                "position_order_1": 33,
                "position_order_2": 30,
            },
            {
                "id": "L_NL_4_2",
                "bus_or_busbar_section_id_1": "VL_NL_4_380_1_1",
                "bus_or_busbar_section_id_2": "VL_NL_2_380_3_1",
                **hv_long,
                "position_order_1": 10,
                "position_order_2": 34,
            },
            {
                "id": "L_NL_4_3",
                "bus_or_busbar_section_id_1": "VL_NL_4_380_1_1",
                "bus_or_busbar_section_id_2": "VL_NL_3_380_2_1",
                **hv_long,
                "position_order_1": 20,
                "position_order_2": 34,
            },
            {
                "id": "L_NL_5_1",
                "bus_or_busbar_section_id_1": "VL_NL_5_380_1_1",
                "bus_or_busbar_section_id_2": "VL_GB_1_380_1_1",
                **hv_long,
                "position_order_1": 10,
                "position_order_2": 10,
            },
            {
                "id": "L_NL_5_ROOT",
                "bus_or_busbar_section_id_1": "VL_NL_380_1_2",
                "bus_or_busbar_section_id_2": "VL_NL_5_380_1_1",
                **hv_long,
                "position_order_1": 36,
                "position_order_2": 20,
            },
            {
                "id": "L_NL_5_2",
                "bus_or_busbar_section_id_1": "VL_GB_1_380_1_1",
                "bus_or_busbar_section_id_2": "VL_GB_2_380_1_1",
                **hv_long,
                "position_order_1": 20,
                "position_order_2": 10,
            },
            {
                "id": "L_NL_5_3",
                "bus_or_busbar_section_id_1": "VL_GB_2_380_1_1",
                "bus_or_busbar_section_id_2": "VL_GB_3_380_1_1",
                **hv_long,
                "position_order_1": 20,
                "position_order_2": 10,
            },
            {
                "id": "L_NL_5_4",
                "bus_or_busbar_section_id_1": "VL_GB_3_380_1_1",
                "bus_or_busbar_section_id_2": "VL_GB_4_380_1_1",
                **hv_long,
                "position_order_1": 20,
                "position_order_2": 10,
            },
            {
                "id": "L_NL_5_5",
                "bus_or_busbar_section_id_1": "VL_GB_4_380_1_1",
                "bus_or_busbar_section_id_2": "VL_GB_5_380_1_1",
                **hv_long,
                "position_order_1": 20,
                "position_order_2": 10,
            },
            {
                "id": "L_NL_5_6",
                "bus_or_busbar_section_id_1": "VL_GB_5_380_1_1",
                "bus_or_busbar_section_id_2": "VL_GB_6_380_1_1",
                **hv_long,
                "position_order_1": 20,
                "position_order_2": 10,
            },
            {
                "id": "L_NL_5_7",
                "bus_or_busbar_section_id_1": "VL_GB_6_380_1_1",
                "bus_or_busbar_section_id_2": "VL_GB_7_380_1_1",
                **hv_long,
                "position_order_1": 20,
                "position_order_2": 10,
            },
            {
                "id": "L_NL_6_GB_7",
                "bus_or_busbar_section_id_1": "VL_GB_7_380_1_1",
                "bus_or_busbar_section_id_2": "VL_NL_6_380_1_1",
                **hv_long,
                "position_order_1": 30,
                "position_order_2": 10,
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_line_bays(n, df=nl_lines)

    # remove "L_NL_1_8" to create empty line bay for testing
    n.remove_elements("L_NL_1_8")

    nl_boundary_lines = pd.DataFrame(
        [
            {
                "id": "Dangling_NL_BE_1_NL",
                "name": "NL-BE border 1 NL side",
                "p0": 0.0,
                "q0": 0.0,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_NL_380_2_1",
                "position_order": 30,
                "direction": "TOP",
            },
            {
                "id": "Dangling_NL_BE_1_BE",
                "name": "NL-BE border 1 BE side",
                "p0": 0.0,
                "q0": 0.0,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_HV_gen_1_1",
                "position_order": 30,
                "direction": "TOP",
            },
            {
                "id": "Dangling_NL_BE_2_NL",
                "name": "NL-BE border 2 NL side",
                "p0": 0.0,
                "q0": 0.0,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_NL_380_3_1",
                "position_order": 31,
                "direction": "TOP",
            },
            {
                "id": "Dangling_NL_BE_2_BE",
                "name": "NL-BE border 2 BE side",
                "p0": 0.0,
                "q0": 0.0,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_HV_vsc_1_1",
                "position_order": 30,
                "direction": "TOP",
            },
            {
                "id": "Dangling_NL_4_1",
                "name": "NL 4 tie line station side",
                "p0": 0.0,
                "q0": 0.0,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_NL_4_380_1_1",
                "position_order": 30,
                "direction": "TOP",
            },
            {
                "id": "Dangling_NL_4_1_remote",
                "name": "NL 4 tie line remote side",
                "p0": 0.0,
                "q0": 0.0,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_GB_NL_4_REMOTE_380_1_1",
                "position_order": 10,
                "direction": "TOP",
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_boundary_line_bay(n, df=nl_boundary_lines)
    n.create_tie_lines(
        id=["Tie_NL_BE_1", "Tie_NL_BE_2", "Tie_NL_4_1"],
        boundary_line1_id=["Dangling_NL_BE_1_NL", "Dangling_NL_BE_2_NL", "Dangling_NL_4_1"],
        boundary_line2_id=["Dangling_NL_BE_1_BE", "Dangling_NL_BE_2_BE", "Dangling_NL_4_1_remote"],
    )

    n.create_lines(
        id="LINE_out_of_service",
        voltage_level1_id="VL_MV_load",
        node1=50,
        voltage_level2_id="VL_2W_MV_HV_MV",
        node2=50,
        **mv_long,
    )
    n.create_switches(
        id="LINE_out_of_service_BREAKER1",
        name="LINE_out_of_service_BREAKER",
        voltage_level_id="VL_MV_load",
        node1=3,
        node2=50,
        kind="BREAKER",
        open=True,
    )
    n.create_switches(
        id="LINE_out_of_service_BREAKER2",
        name="LINE_out_of_service_BREAKER",
        voltage_level_id="VL_2W_MV_HV_MV",
        node1=1,
        node2=50,
        kind="BREAKER",
        open=True,
    )
    # ---------------------------------------------------------------------
    # 4) Transformers
    # ---------------------------------------------------------------------
    # 2W: 110/63 kV
    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="2W_MV_LV",
        b=0.0,
        g=0.0,
        r=0.005,
        x=0.15,
        rated_u1=110.0,
        rated_u2=63.0,
        bus_or_busbar_section_id_1="VL_2W_MV_LV_MV_1_1",
        position_order_1=35,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_2W_MV_LV_LV_1_1",
        position_order_2=5,
        direction_2="TOP",
    )

    # 2W: 380/110 kV (two parallel transformers in S_2W_MV_HV)
    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="2W_MV_HV_1",
        b=0.0,
        g=0.0,
        r=0.004,
        x=0.12,
        rated_u1=380.0,
        rated_u2=110.0,
        bus_or_busbar_section_id_1="VL_2W_MV_HV_HV_1_2",
        position_order_1=35,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_2W_MV_HV_MV_INT_1_1",
        position_order_2=5,
        direction_2="TOP",
    )
    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="2W_MV_HV_2",
        b=0.0,
        g=0.0,
        r=0.004,
        x=0.12,
        rated_u1=380.0,
        rated_u2=110.0,
        bus_or_busbar_section_id_1="VL_2W_MV_HV_HV_2_1",
        position_order_1=35,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_2W_MV_HV_MV_INT_2_1",
        position_order_2=5,
        direction_2="TOP",
    )

    # 2W inside S_3W to help split flows: 380/110
    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="2W_3W_MV_HV",
        b=0.0,
        g=0.0,
        r=0.004,
        x=0.12,
        rated_u1=380.0,
        rated_u2=110.0,
        bus_or_busbar_section_id_1="VL_3W_HV_1_1",
        position_order_1=35,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_3W_MV_1_1",
        position_order_2=5,
        direction_2="TOP",
    )

    # create 2W for NL
    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="2W_NL_380_3_380_1",
        b=0.0,
        g=0.0,
        r=0.004,
        x=0.12,
        rated_u1=380.0,
        rated_u2=220.0,
        bus_or_busbar_section_id_1="VL_NL_3_380_1_1",
        position_order_1=35,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_NL_3_MV_1_1",
        position_order_2=5,
        direction_2="TOP",
    )
    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="2W_NL_380_2_380_1",
        b=0.0,
        g=0.0,
        r=0.004,
        x=0.12,
        rated_u1=380.0,
        rated_u2=220.0,
        bus_or_busbar_section_id_1="VL_NL_2_380_1_1",
        position_order_1=35,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_NL_2_MV_1_1",
        position_order_2=5,
        direction_2="TOP",
    )

    # 3W: 380/110/63 kV - direct node connections + bay switches around it
    three_w_df = pd.DataFrame(
        [
            {
                "id": "3W",
                "name": "3W 380/110/63",
                "voltage_level1_id": "VL_3W_HV",
                "voltage_level2_id": "VL_3W_MV",
                "voltage_level3_id": "VL_3W_LV",
                "node1": 30,
                "node2": 30,
                "node3": 30,
                "rated_u1": 380.0,
                "rated_u2": 110.0,
                "rated_u3": 63.0,
                "r1": 0.005,
                "x1": 0.15,
                "g1": 0.0,
                "b1": 0.0,
                "r2": 0.005,
                "x2": 0.15,
                "g2": 0.0,
                "b2": 0.0,
                "r3": 0.006,
                "x3": 0.18,
                "g3": 0.0,
                "b3": 0.0,
            }
        ]
    ).set_index("id")
    n.create_3_windings_transformers(three_w_df)

    nl_three_w_parameters = {
        "rated_u1": 380.0,
        "rated_u2": 220.0,
        "rated_u3": 70.0,
        "r1": 0.005,
        "x1": 0.15,
        "g1": 0.0,
        "b1": 0.0,
        "r2": 0.005,
        "x2": 0.15,
        "g2": 0.0,
        "b2": 0.0,
        "r3": 0.006,
        "x3": 0.18,
        "g3": 0.0,
        "b3": 0.0,
    }
    nl_three_w_df = pd.DataFrame(
        [
            {
                **nl_three_w_parameters,
                "id": "NL_3W_1",
                "name": "NL 3W transformer 1",
                "voltage_level1_id": "VL_NL_380",
                "voltage_level2_id": "VL_NL_3W_1_MV",
                "voltage_level3_id": "VL_NL_3W_1_LV",
                "node1": 60,
                "node2": 80,
                "node3": 81,
            },
            {
                **nl_three_w_parameters,
                "id": "NL_3W_2",
                "name": "NL 3W transformer 2",
                "voltage_level1_id": "VL_NL_380",
                "voltage_level2_id": "VL_NL_3W_2_MV",
                "voltage_level3_id": "VL_NL_3W_2_LV",
                "node1": 61,
                "node2": 82,
                "node3": 83,
            },
        ]
    ).set_index("id")
    n.create_3_windings_transformers(nl_three_w_df)
    nl_4_three_w_df = pd.DataFrame(
        [
            {
                **nl_three_w_parameters,
                "id": "NL_4_3W",
                "name": "NL 4 three-winding transformer",
                "voltage_level1_id": "VL_NL_4_380",
                "voltage_level2_id": "VL_NL_4_220",
                "voltage_level3_id": "VL_NL_4_70",
                "node1": 10,
                "node2": 10,
                "node3": 10,
            }
        ]
    ).set_index("id")
    n.create_3_windings_transformers(nl_4_three_w_df)
    n.create_switches(
        id=["NL_3W_1_BREAKER", "NL_3W_2_BREAKER"],
        voltage_level_id=["VL_NL_380"] * 2,
        node1=[62, 63],
        node2=[60, 61],
        kind=["BREAKER"] * 2,
        open=[False] * 2,
    )
    n.create_switches(
        id=[
            "NL_3W_1_HV_DISCONNECTOR_1",
            "NL_3W_1_HV_DISCONNECTOR_2",
            "NL_3W_1_HV_DISCONNECTOR_3",
            "NL_3W_2_HV_DISCONNECTOR_1",
            "NL_3W_2_HV_DISCONNECTOR_2",
            "NL_3W_2_HV_DISCONNECTOR_3",
        ],
        voltage_level_id=["VL_NL_380"] * 6,
        node1=[0, 1, 2, 0, 1, 2],
        node2=[62, 62, 62, 63, 63, 63],
        kind=["DISCONNECTOR"] * 6,
        open=[True, False, True, True, True, False],
    )
    n.create_switches(
        id=["NL_3W_1_MV_BREAKER", "NL_3W_1_LV_BREAKER", "NL_3W_2_MV_BREAKER", "NL_3W_2_LV_BREAKER"],
        voltage_level_id=["VL_NL_3W_1_MV", "VL_NL_3W_1_LV", "VL_NL_3W_2_MV", "VL_NL_3W_2_LV"],
        node1=[84, 85, 86, 87],
        node2=[80, 81, 82, 83],
        kind=["BREAKER"] * 4,
        open=[False] * 4,
    )
    n.create_switches(
        id=["NL_4_3W_HV_BREAKER", "NL_4_3W_MV_BREAKER", "NL_4_3W_LV_BREAKER"],
        voltage_level_id=["VL_NL_4_380", "VL_NL_4_220", "VL_NL_4_70"],
        node1=[11, 11, 11],
        node2=[10, 10, 10],
        kind=["BREAKER"] * 3,
        open=[False] * 3,
    )
    n.create_switches(
        id=[
            "NL_4_3W_HV_DISCONNECTOR_1",
            "NL_4_3W_HV_DISCONNECTOR_2",
            "NL_4_3W_MV_DISCONNECTOR",
            "NL_4_3W_LV_DISCONNECTOR",
        ],
        voltage_level_id=["VL_NL_4_380", "VL_NL_4_380", "VL_NL_4_220", "VL_NL_4_70"],
        node1=[0, 1, 0, 0],
        node2=[11, 11, 11, 11],
        kind=["DISCONNECTOR"] * 4,
        open=[False, True, False, False],
    )
    n.create_switches(
        id=[
            "NL_3W_1_MV_DISCONNECTOR_1",
            "NL_3W_1_MV_DISCONNECTOR_2",
            "NL_3W_1_LV_DISCONNECTOR_1",
            "NL_3W_2_MV_DISCONNECTOR_1",
            "NL_3W_2_MV_DISCONNECTOR_2",
            "NL_3W_2_LV_DISCONNECTOR_1",
        ],
        voltage_level_id=[
            "VL_NL_3W_1_MV",
            "VL_NL_3W_1_MV",
            "VL_NL_3W_1_LV",
            "VL_NL_3W_2_MV",
            "VL_NL_3W_2_MV",
            "VL_NL_3W_2_LV",
        ],
        node1=[0, 1, 0, 0, 1, 0],
        node2=[84, 84, 85, 86, 86, 87],
        kind=["DISCONNECTOR"] * 6,
        open=[False, False, False, False, False, False],
    )

    # Bay switches
    n.create_switches(id="BREAKER_3W_HV", voltage_level_id="VL_3W_HV", node1=30, node2=31, kind="BREAKER", open=False)
    n.create_switches(
        id="DISCONNECTOR_3W_HV_1", voltage_level_id="VL_3W_HV", node1=0, node2=31, kind="DISCONNECTOR", open=False
    )
    n.create_switches(
        id="DISCONNECTOR_3W_HV_2", voltage_level_id="VL_3W_HV", node1=1, node2=31, kind="DISCONNECTOR", open=True
    )
    n.create_switches(id="BREAKER_3W_MV", voltage_level_id="VL_3W_MV", node1=30, node2=31, kind="BREAKER", open=False)
    n.create_switches(
        id="DISCONNECTOR_3W_MV_1", voltage_level_id="VL_3W_MV", node1=0, node2=31, kind="DISCONNECTOR", open=False
    )
    n.create_switches(
        id="DISCONNECTOR_3W_MV_2", voltage_level_id="VL_3W_MV", node1=1, node2=31, kind="DISCONNECTOR", open=False
    )
    n.create_switches(id="BREAKER_3W_LV", voltage_level_id="VL_3W_LV", node1=30, node2=31, kind="BREAKER", open=False)
    n.create_switches(
        id="DISCONNECTOR_3W_LV_1", voltage_level_id="VL_3W_LV", node1=0, node2=31, kind="DISCONNECTOR", open=False
    )

    # ---------------------------------------------------------------------
    # 4) Transformers - PST
    # ---------------------------------------------------------------------
    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="2W_MV_HV_PST",
        b=1e-6,
        g=5e-7,
        r=0.1,
        x=12.0,
        rated_u1=110.0,
        rated_u2=110.0,
        bus_or_busbar_section_id_1="VL_2W_MV_HV_MV_1_1",
        position_order_1=50,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_2W_MV_HV_MV_3_1",
        position_order_2=50,
        direction_2="BOTTOM",
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "target_deadband", "regulation_mode", "low_tap", "tap"],
        data=[("2W_MV_HV_PST", 2, "CURRENT_LIMITER", -30, -20)],
    )

    taps = np.arange(-30, 24)
    steps_df = build_pst_steps("2W_MV_HV_PST", taps=taps, is_linear=bool(linear_pst[0]))
    n.create_phase_tap_changers(ptc_df, steps_df)

    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="DE_1_PST",
        b=1e-6,
        g=5e-7,
        r=0.1,
        x=12.0,
        rated_u1=380.0,
        rated_u2=380.0,
        bus_or_busbar_section_id_1="VL_DE_1_1_1",
        position_order_1=40,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_DE_1_1_2",
        position_order_2=40,
        direction_2="TOP",
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "target_deadband", "regulation_mode", "low_tap", "tap"],
        data=[("DE_1_PST", 2, "CURRENT_LIMITER", -30, -10)],
    )

    taps = np.arange(-30, 19)
    b_val, g_val, rho_val = 0, 0, 1
    alpha_min, alpha_max = -18.0, 24.0
    x_min, x_max = -18.0, 24.0
    r_min, r_max = -12.0, 18.0

    alphas = np.linspace(alpha_min, alpha_max, len(taps))
    x_vals = abs(np.linspace(x_min, x_max, len(taps)))
    r_vals = abs(np.linspace(r_min, r_max, len(taps)))

    if linear_pst[2]:
        x_vals = np.zeros_like(x_vals)
        r_vals = np.zeros_like(r_vals)
    rows = [
        ("DE_1_PST", b_val, g_val, r_val, x_val, rho_val, alpha)
        for r_val, x_val, alpha in zip(r_vals, x_vals, alphas, strict=True)
    ]

    steps_df = pd.DataFrame.from_records(data=rows, index="id", columns=["id", "b", "g", "r", "x", "rho", "alpha"])
    n.create_phase_tap_changers(ptc_df, steps_df)

    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="FR_1_PST",
        b=1e-6,
        g=5e-7,
        r=0.1,
        x=12.0,
        rated_u1=380.0,
        rated_u2=380.0,
        bus_or_busbar_section_id_1="VL_FR_1_1_1",
        position_order_1=40,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_FR_1_1_2",
        position_order_2=40,
        direction_2="TOP",
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "target_deadband", "regulation_mode", "low_tap", "tap"],
        data=[("FR_1_PST", 2, "CURRENT_LIMITER", -30, -8)],
    )

    taps = np.arange(-30, 19)
    b_val, g_val, rho_val = 0, 0, 1
    alpha_min, alpha_max = -15.0, 20.0
    x_min, x_max = -15.0, 20.0
    r_min, r_max = -10.0, 16.0

    alphas = np.linspace(alpha_min, alpha_max, len(taps))
    x_vals = abs(np.linspace(x_min, x_max, len(taps)))
    r_vals = abs(np.linspace(r_min, r_max, len(taps)))
    rows = [
        ("FR_1_PST", b_val, g_val, r_val, x_val, rho_val, alpha)
        for r_val, x_val, alpha in zip(r_vals, x_vals, alphas, strict=True)
    ]

    steps_df = pd.DataFrame.from_records(data=rows, index="id", columns=["id", "b", "g", "r", "x", "rho", "alpha"])
    n.create_phase_tap_changers(ptc_df, steps_df)

    pypowsybl.network.create_2_windings_transformer_bays(
        n,
        id="MV_load_PST_no_limit",
        b=1e-6,
        g=5e-7,
        r=0.1,
        x=12.0,
        rated_u1=110.0,
        rated_u2=110.0,
        bus_or_busbar_section_id_1="VL_MV_load_1_2",
        position_order_1=50,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_MV_load_2_2",
        position_order_2=50,
        direction_2="BOTTOM",
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "target_deadband", "regulation_mode", "low_tap", "tap"],
        data=[("MV_load_PST_no_limit", 2, "CURRENT_LIMITER", -30, -20)],
    )

    taps = np.arange(-30, 19)
    steps_df = build_pst_steps("MV_load_PST_no_limit", taps=taps, is_linear=bool(linear_pst[1]))
    n.create_phase_tap_changers(ptc_df, steps_df)

    # Keep the intermediate HV/MV busbars fixed to their assigned feeders.
    n.remove_elements(
        [
            "L81_DISCONNECTOR_3_1",
            "L91_DISCONNECTOR_5_0",
            "2W_MV_HV_12_DISCONNECTOR_7_1",
            "2W_MV_HV_22_DISCONNECTOR_9_0",
        ]
    )
    # ---------------------------------------------------------------------
    # 5) HVDC
    # ---------------------------------------------------------------------
    # LCC converter stations
    lcc_df = pd.DataFrame(
        [
            {
                "id": "LCC1",
                "name": "LCC station A",
                "power_factor": 0.98,
                "loss_factor": 1.0,
                "bus_or_busbar_section_id": "VL_3W_HV_1_1",
                "position_order": 45,
            },
            {
                "id": "LCC2",
                "name": "LCC station B",
                "power_factor": 0.98,
                "loss_factor": 1.0,
                "bus_or_busbar_section_id": "VL_2W_MV_HV_HV_1_2",
                "position_order": 45,
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_lcc_converter_station_bay(n, df=lcc_df)

    n.create_hvdc_lines(
        id="HVDC_LCC",
        converter_station1_id="LCC1",
        converter_station2_id="LCC2",
        r=1.0,
        nominal_v=380.0,
        converters_mode="SIDE_1_RECTIFIER_SIDE_2_INVERTER",
        max_p=300.0,
        target_p=75.0,
    )

    # VSC converter stations (one on S_3W HV, one on HV_gen)
    vsc_df = pd.DataFrame(
        [
            {
                "id": "VSC_A",
                "name": "VSC A (3W-HV)",
                "loss_factor": 1.0,
                "voltage_regulator_on": True,
                "target_v": 380.0,
                "target_q": 0.0,
                "bus_or_busbar_section_id": "VL_HV_vsc_1_1",
                "position_order": 60,
                "direction": "TOP",
            },
            {
                "id": "VSC_B",
                "name": "VSC B (HV-gen)",
                "loss_factor": 1.0,
                "voltage_regulator_on": True,
                "target_v": 380.0,
                "target_q": 0.0,
                "bus_or_busbar_section_id": "VL_HV_gen_2_1",
                "position_order": 60,
                "direction": "TOP",
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_vsc_converter_station_bay(n, df=vsc_df)

    n.create_hvdc_lines(
        id="HVDC_VSC",
        converter_station1_id="VSC_A",
        converter_station2_id="VSC_B",
        r=1.0,
        nominal_v=380.0,
        converters_mode="SIDE_1_RECTIFIER_SIDE_2_INVERTER",
        max_p=300.0,
        target_p=50.0,  # small transfer to avoid stressing balance
    )

    # ---------------------------------------------------------------------
    # 6) assets: battery, SVC, shunts/reactor, gens, loads, dangling line
    # ---------------------------------------------------------------------
    # Generators (set one big HV gen as main source)
    gens_df = pd.DataFrame(
        [
            {
                "id": "GEN_HV",
                "name": "HV main generator",
                "energy_source": "THERMAL",
                "min_p": 0.0,
                "max_p": 1200.0,
                "target_p": 1060.0,
                "voltage_regulator_on": True,
                "target_v": 380.0,
                "bus_or_busbar_section_id": "VL_HV_gen_1_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "GEN_MV",
                "name": "MV local generator",
                "energy_source": "THERMAL",
                "min_p": 0.0,
                "max_p": 80.0,
                "target_p": 30.0,
                "voltage_regulator_on": True,
                "target_v": 110.0,
                "bus_or_busbar_section_id": "VL_MV_svc_1_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "GEN_NL",
                "name": "NL local generator",
                "energy_source": "THERMAL",
                "min_p": 0.0,
                "max_p": 250.0,
                "target_p": 110.0,
                "voltage_regulator_on": True,
                "target_v": 380.0,
                "bus_or_busbar_section_id": "VL_NL_380_2_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "GEN_NL_2",
                "name": "NL 2 local generator",
                "energy_source": "THERMAL",
                "min_p": 0.0,
                "max_p": 100.0,
                "target_p": 80.0,
                "voltage_regulator_on": True,
                "target_v": 380.0,
                "bus_or_busbar_section_id": "VL_NL_2_380_1_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "GEN_GB_deep_island",
                "name": "GB deep island generator",
                "energy_source": "THERMAL",
                "min_p": 10.0,
                "max_p": 10.0,
                "target_p": 10.0,
                "voltage_regulator_on": False,
                "target_q": 0.0,
                "bus_or_busbar_section_id": "VL_GB_7_380_1_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "GEN_NL_deep_island",
                "name": "NL generator behind the GB deep island",
                "energy_source": "THERMAL",
                "min_p": 5.0,
                "max_p": 5.0,
                "target_p": 5.0,
                "voltage_regulator_on": False,
                "target_q": 0.0,
                "bus_or_busbar_section_id": "VL_NL_6_380_1_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_generator_bay(n, df=gens_df)

    # Loads (balanced across VLs; your style)
    loads_df = pd.DataFrame(
        [
            {
                "id": "load_HV_gen",
                "name": "HV interconnection load",
                "p0": 120.0,
                "q0": 40.0,
                "bus_or_busbar_section_id": "VL_HV_gen_2_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL_3W_1_LV",
                "name": "NL 3W 1 LV load",
                "p0": 20.0,
                "q0": 8.0,
                "bus_or_busbar_section_id": "VL_NL_3W_1_LV_1_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL_3W_2_MV",
                "name": "NL 3W 2 MV load",
                "p0": 15.0,
                "q0": 6.0,
                "bus_or_busbar_section_id": "VL_NL_3W_2_MV_1_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL_3W_2_LV",
                "name": "NL 3W 2 LV load",
                "p0": 10.0,
                "q0": 4.0,
                "bus_or_busbar_section_id": "VL_NL_3W_2_LV_1_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL_4_3W_LV",
                "name": "NL 4 three-winding transformer LV load",
                "p0": 10.0,
                "q0": 2.0,
                "bus_or_busbar_section_id": "VL_NL_4_70_1_1",
                "position_order": 10,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL_4_2",
                "name": "NL 4 line 2 remote load",
                "p0": 10.0,
                "q0": 2.0,
                "bus_or_busbar_section_id": "VL_NL_2_380_3_1",
                "position_order": 35,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL_4_3",
                "name": "NL 4 line 3 remote load",
                "p0": 10.0,
                "q0": 2.0,
                "bus_or_busbar_section_id": "VL_NL_3_380_2_1",
                "position_order": 35,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL_2",
                "name": "NL 2 local load",
                "p0": 65.0,
                "q0": 15.0,
                "bus_or_busbar_section_id": "VL_NL_2_MV_1_2",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_NL",
                "name": "NL local load",
                "p0": 80.0,
                "q0": 10.0,
                "bus_or_busbar_section_id": "VL_NL_380_2_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_HV_vsc",
                "name": "HV local load",
                "p0": 300.0,
                "q0": 120.0,
                "bus_or_busbar_section_id": "VL_HV_vsc_1_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_DE_1",
                "name": "DE local load",
                "p0": 90.0,
                "q0": 30.0,
                "bus_or_busbar_section_id": "VL_DE_1_1_2",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_MV",
                "name": "MV interconnection load",
                "p0": 80.0,
                "q0": 20.0,
                "bus_or_busbar_section_id": "VL_MV_1_2",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_MV_load",
                "name": "MV local load",
                "p0": 150.0,
                "q0": 60.0,
                "bus_or_busbar_section_id": "VL_MV_load_1_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_VL_MV_svc",
                "name": "LV local load 2",
                "p0": 200.0,
                "q0": 200.0,
                "bus_or_busbar_section_id": "VL_MV_svc_1_1",
                "position_order": 30,
                "direction": "BOTTOM",
            },
            {
                "id": "load_2W_MV_LV_LV",
                "name": "LV interconnection load",
                "p0": 30.0,
                "q0": 10.0,
                "bus_or_busbar_section_id": "VL_2W_MV_LV_LV_1_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_LV_load",
                "name": "LV local load 1",
                "p0": 90.0,
                "q0": 30.0,
                "bus_or_busbar_section_id": "VL_LV_load_1_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
            {
                "id": "load_3W_LV",
                "name": "LV local load 2",
                "p0": 25.0,
                "q0": 8.0,
                "bus_or_busbar_section_id": "VL_3W_LV_1_1",
                "position_order": 30,
                "direction": "BOTTOM",
            },
            {
                "id": "load_GB_deep_island",
                "name": "GB deep island load",
                "p0": 10.0,
                "q0": 0.0,
                "bus_or_busbar_section_id": "VL_GB_1_380_1_1",
                "position_order": 20,
                "direction": "BOTTOM",
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_load_bay(n, df=loads_df)

    # Batteries (MV + LV)
    bat_df = pd.DataFrame(
        [
            {
                "id": "BAT_MV",
                "name": "MV battery",
                "min_p": -60.0,
                "max_p": 60.0,
                "bus_or_busbar_section_id": "VL_MV_2_1",
                "position_order": 30,
                "direction": "TOP",
                "target_p": -20.0,
                "target_q": 0.0,
            },
            {
                "id": "BAT_LV",
                "name": "LV battery",
                "min_p": -60.0,
                "max_p": 60.0,
                "bus_or_busbar_section_id": "VL_LV_load_1_1",
                "position_order": 30,
                "direction": "TOP",
                "target_p": 30.0,
                "target_q": 0.0,
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_battery_bay(n, df=bat_df)

    # Shunt capacitor and reactor (inductor) - keep one of each on HV side
    # --- SHUNT BAY DEFINITIONS ---
    shunt_df = pd.DataFrame(
        [
            {
                "id": "SHUNT_HV_CAP",
                "model_type": "LINEAR",
                "section_count": 1,
                "target_v": 380.0,
                "target_deadband": 2.0,
                "bus_or_busbar_section_id": "VL_HV_gen_1_1",
                "position_order": 40,
            },
            {
                "id": "SHUNT_MV_svc",
                "model_type": "LINEAR",
                "section_count": 1,
                "target_v": 110.0,
                "target_deadband": 2.0,
                "bus_or_busbar_section_id": "VL_MV_svc_1_1",
                "position_order": 50,
            },
            {
                "id": "SHUNT_MV",
                "model_type": "LINEAR",
                "section_count": 1,
                "target_v": 110.0,
                "target_deadband": 2.0,
                "bus_or_busbar_section_id": "VL_MV_1_1",
                "position_order": 40,
            },
        ]
    ).set_index("id")

    # --- LINEAR MODEL DEFINITIONS ---
    linear_model_df = pd.DataFrame(
        [
            {"id": "SHUNT_HV_CAP", "g_per_section": 0.0, "b_per_section": 0.0020, "max_section_count": 1},
            {"id": "SHUNT_MV_svc", "g_per_section": 0.0, "b_per_section": 0.0020, "max_section_count": 1},
            {"id": "SHUNT_MV", "g_per_section": 0.0, "b_per_section": 0.0012, "max_section_count": 1},
        ]
    ).set_index("id")

    # --- CREATE SHUNTS ---
    pypowsybl.network.create_shunt_compensator_bay(
        n,
        shunt_df=shunt_df,
        linear_model_df=linear_model_df,
    )

    # STATCOM (SVC) - IMPORTANT: regulating=True
    svc_df = pd.DataFrame(
        [
            {
                "id": "STATCOM_HV",
                "name": "HV STATCOM",
                "b_min": -0.01,
                "b_max": 0.01,
                "regulation_mode": "VOLTAGE",
                "target_v": 110.0,
                "regulating": True,
                "bus_or_busbar_section_id": "VL_MV_svc_1_1",
                "position_order": 55,
                "direction": "TOP",
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_static_var_compensator_bay(n, df=svc_df)

    dangling_df = pd.DataFrame(
        [
            {
                "id": "Dangling_inbound",
                "name": "Dangling inbound",
                "p0": -300,
                "q0": -100,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_2W_MV_HV_HV_1_1",
                "position_order": 60,
                "direction": "BOTTOM",
            },
            {
                "id": "Dangling_outbound",
                "name": "Dangling outbound",
                "p0": 300,
                "q0": 100,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_3W_HV_1_1",
                "position_order": 60,
                "direction": "TOP",
            },
            {
                "id": "Dangling_ch_inbound",
                "name": "Dangling CH inbound",
                "p0": -300,
                "q0": -100,
                "r": hv_long["r"],
                "x": hv_long["x"],
                "g": hv_long["g1"],
                "b": hv_long["b1"],
                "bus_or_busbar_section_id": "VL_CH_1_1_1",
                "position_order": 1,
                "direction": "TOP",
            },
        ]
    ).set_index("id")

    pypowsybl.network.create_boundary_line_bay(network=n, df=dangling_df)
    n.create_tie_lines(
        id="Dangling_outbound + Dangling_ch_inbound",
        boundary_line1_id="Dangling_outbound",
        boundary_line2_id="Dangling_ch_inbound",
    )
    # since they are now coupled we need an injection for p0 an q0
    pypowsybl.network.create_load_bay(
        network=n, id="LOAD_CH", bus_or_busbar_section_id="VL_CH_1_1_1", p0=300.0, q0=100.0, position_order=1
    )

    # Unpaired LU border: the pairing keys match the X-nodes of create_lu_ucte_grid, p0 = 0 keeps the standalone load flow
    lu_boundary_lines = pd.DataFrame(
        [
            {
                "id": "Dangling_LU_BE",
                "name": "BE-LU border BE side",
                "bus_or_busbar_section_id": "VL_HV_gen_1_1",
                "position_order": 40,
            },
            {
                "id": "Dangling_LU_DE",
                "name": "DE-LU border DE side",
                "bus_or_busbar_section_id": "VL_DE_1_1_1",
                "position_order": 10,
            },
        ]
    ).set_index("id")
    lu_boundary_lines = lu_boundary_lines.assign(
        p0=0.0, q0=0.0, r=hv_long["r"], x=hv_long["x"], g=hv_long["g1"], b=hv_long["b1"], direction="TOP"
    )
    pypowsybl.network.create_boundary_line_bay(network=n, df=lu_boundary_lines)
    n.update_boundary_lines(id=["Dangling_LU_BE", "Dangling_LU_DE"], pairing_key=["XBE_LU11", "XDE_LU11"])

    # line limits
    limits = pd.DataFrame.from_records(
        data=[
            {
                "element_id": "L14",
                "value": 200,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L15",
                "value": 200,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L16",
                "value": 400,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L7",
                "value": 400,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LINE_out_of_service",
                "value": 400,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
        ],
        index="element_id",
    )

    # Set Slack bus
    slack_voltage_id = "VL_HV_gen"
    slack_bus_id = "VL_HV_gen_0"
    dict_slack = {"voltage_level_id": slack_voltage_id, "bus_id": slack_bus_id}
    pypowsybl.network.Network.create_extensions(n, extension_name="slackTerminal", **dict_slack)

    pypowsybl.loadflow.run_ac(n)
    i1 = abs(n.get_lines()["i1"])
    i1_arr = np.asarray(i1, dtype=float)
    rounded_i1 = np.where(np.isfinite(i1_arr), np.ceil(i1_arr / 100) * 100, 0).astype(int)
    limits = pd.Series(rounded_i1, index=i1.index, name="value").reset_index()
    limits.rename(columns={"id": "element_id"}, inplace=True)
    limits.set_index("element_id", inplace=True)
    limits["side"] = "ONE"
    limits["name"] = OperationalLimit.PERMANENT.value
    limits["type"] = "CURRENT"
    limits["acceptable_duration"] = -1
    limits.loc[limits["value"] <= 0, "value"] = 1000
    # Without limits the radial line is not monitored, so only its injection outage keeps the node out of the reduction
    limits = limits.drop("L_NL_6_GB_7")
    n.create_operational_limits(limits)

    boundary_limits = pd.DataFrame.from_records(
        data=[
            {
                "element_id": "Dangling_outbound",
                "value": 400,
                "side": "NONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "Dangling_ch_inbound",
                "value": 400,
                "side": "NONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
        ],
        index="element_id",
    )
    n.create_operational_limits(boundary_limits)

    # transformer limits
    i1 = abs(n.get_2_windings_transformers()["i1"])
    i1_arr = np.asarray(i1, dtype=float)
    rounded_i1 = (np.ceil(i1_arr / 100) * 100).astype(int)
    limits_tr = pd.Series(rounded_i1, index=n.get_2_windings_transformers().index, name="value").reset_index()
    limits_tr.rename(columns={"id": "element_id"}, inplace=True)
    limits_tr.set_index("element_id", inplace=True)
    limits_tr["side"] = "ONE"
    limits_tr["name"] = OperationalLimit.PERMANENT.value
    limits_tr["type"] = "CURRENT"
    limits_tr["acceptable_duration"] = -1
    limits_tr.loc[limits_tr["value"] < 0, "value"] = 1000
    # delete no limit trfs
    t_ids = ["MV_load_PST_no_limit", "DE_1_PST", "FR_1_PST"]
    limits_tr = limits_tr.drop(t_ids)
    n.create_operational_limits(limits_tr)
    if connect_line_out_of_service:
        n.connect("LINE_out_of_service")

    # Bound the residual slack-bus imbalance well below the ~0.1 MW threshold above which the
    # CGMES SV export emits an SvInjection. Such an SvInjection cannot be re-imported into a
    # node/breaker voltage level (powsybl attaches the fictitious load by bus, not by node).
    pypowsybl.loadflow.run_ac(n, pypowsybl.loadflow.Parameters(provider_parameters={"slackBusPMaxMismatch": "1e-6"}))

    return n


def create_lu_ucte_grid() -> Network:
    """Create a standalone LU (Luxembourg) 380 kV UCTE grid that borders the complex grid.

    The grid is loaded from UCTE text, so it has the ids and bus-breaker topology of a UCTE import.

    Border: the X-nodes XBE_LU11 (at 1WEST_1) and XDE_LU11 (at 1OST__1) carry the pairing keys of the unpaired boundary
    lines Dangling_LU_BE and Dangling_LU_DE of :func:`create_complex_grid_battery_hvdc_svc_3w_trafo`. ``Network.merge``
    turns them into two tie lines. The X-node loads of 16 MW and 10 MW match the merged flows, which are LU's share of the
    distributed slack. The merged grid therefore keeps the complex grid within its limits and LU loads about as standalone.

    Split: station 1MITTE1 has the busbars 1MITTE11 {Nord-Mitte, Mitte-Ost} and 1MITTE12 {Sued-Mitte, Mitte-Stadt 1/2},
    joined by the busbar coupler ``1MITTE11 1MITTE12 1`` (UCTE status 2, imported as a breaker). Coupled, the station
    concentrates the generation of 1NORD_1 and 1SUED_1 on the Mitte-Stadt double circuit. N-0 is secure, but the AC and DC
    N-1 analysis overloads Nord-Mitte (up to 121 %) and Mitte-Stadt 1/2 (up to 140 %). Opening the coupler routes 1NORD_1
    via 1WEST_1 to 1STADT1 and leaves N-0 and N-1 without overloads. The tests apply this split manually by opening the
    coupler, independent of whether the importer derives the split action.

    Returns
    -------
    Network
        The LU grid as imported from its UCTE file content.
    """
    ucte_content = """\
##C 2007.05.01
LU test grid, mergeable with the complex node-breaker test grid via the X-nodes XBE_LU11 and XDE_LU11.
Station 1MITTE1 has two busbars joined by a coupler. Coupled, N-1 overloads Nord-Mitte and Mitte-Stadt;
opening the coupler (busbar split) relieves them.
##N
##Z1
1NORD_11 Nord         0 3 380.00   20.00    5.00 -700.00    0.00    0.00 -900.00  400.00 -400.00
1SUED_11 Sued         0 2 380.00   10.00    3.00 -250.00    0.00    0.00 -400.00  200.00 -200.00
1MITTE11 Mitte A      0 0           0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00
1MITTE12 Mitte B      0 0           0.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00
1STADT11 Stadt        0 0         550.00  120.00    0.00    0.00    0.00    0.00    0.00    0.00
1WEST_11 West         0 0         150.00   30.00    0.00    0.00    0.00    0.00    0.00    0.00
1OST__11 Ost          0 0         200.00   40.00    0.00    0.00    0.00    0.00    0.00    0.00
##ZXX
XBE_LU11 BE-LU        0 0          16.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00
XDE_LU11 DE-LU        0 0          10.00    0.00    0.00    0.00    0.00    0.00    0.00    0.00
##L
1MITTE11 1MITTE12 1 2  0.000  0.000   0.0000   5000 Coupler
1NORD_11 1MITTE11 1 0  1.000 12.000 140.0000    500 Nord-Mitte
1SUED_11 1MITTE12 1 0  1.000 12.000 140.0000    400 Sued-Mitte
1MITTE12 1STADT11 1 0  0.600  8.000 100.0000    300 Mitte-Stadt1
1MITTE12 1STADT11 2 0  0.600  8.000 100.0000    300 Mitte-Stadt2
1MITTE11 1OST__11 1 0  1.000 12.000 140.0000    500 Mitte-Ost
1NORD_11 1WEST_11 1 0  1.500 18.000 200.0000    700 Nord-West1
1NORD_11 1WEST_11 2 0  1.500 18.000 200.0000    700 Nord-West2
1WEST_11 1STADT11 1 0  1.500 18.000 200.0000    500 West-Stadt1
1WEST_11 1STADT11 2 0  1.500 18.000 200.0000    500 West-Stadt2
1SUED_11 1OST__11 1 0  1.500 18.000 200.0000    400 Sued-Ost
1OST__11 1STADT11 1 0  1.500 18.000 200.0000    400 Ost-Stadt
1WEST_11 XBE_LU11 1 0  1.000 12.000 140.0000   1000 BE-LU
1OST__11 XDE_LU11 1 0  1.000 12.000 140.0000   1000 DE-LU
##E
"""
    return pypowsybl.network.load_from_string("lu_ucte_grid.uct", ucte_content)


def create_complex_grid_nminus1_definition() -> Nminus1Definition:
    """Create an input N-1 definition for :func:`create_complex_grid_battery_hvdc_svc_3w_trafo`.

    The contingencies outage lines, the LCC HVDC link, three-winding transformers and a busbar coupler, each together
    with the switches that isolate it. Three contingencies have an SPPS rule that closes switches once the outaged
    element is de-energized and its switches are open. The monitored elements are the lines, tie lines and transformers.
    Three-winding transformers are referenced by their original id, i.e. before the 3W to 2W conversion. Their
    contingencies are named by their id, so that the import names them after the transformer once it is converted.

    Returns
    -------
    Nminus1Definition
        The input N-1 definition with Powsybl ids, all of which exist in the complex grid.
    """
    three_winding_names = {
        "3W": "3W 380/110/63",
        "NL_3W_1": "NL 3W transformer 1",
        "NL_3W_2": "NL 3W transformer 2",
        "NL_4_3W": "NL 4 three-winding transformer",
    }

    def outage(contingency_id: str, name: str, element_type: str, element_id: str, switch_ids: list[str]) -> Contingency:
        outaged = GridElement(
            id=element_id, name=three_winding_names.get(element_id, element_id), type=element_type, kind="branch"
        )
        switches = [GridElement(id=switch_id, name=switch_id, type="SWITCH", kind="switch") for switch_id in switch_ids]
        return Contingency(id=contingency_id, name=name, elements=[outaged, *switches])

    def line_outage(contingency_id: str, name: str, line_id: str) -> Contingency:
        return outage(contingency_id, name, "LINE", line_id, [f"{line_id}{side}_BREAKER" for side in (1, 2)])

    contingencies = [
        Contingency(id="BASECASE", name="BASECASE", elements=[]),
        line_outage("C_L_DE_BE_1", "Outage of DE-BE interconnector 1", "L_DE_BE_1"),
        line_outage("C_L_NL_1_2", "Outage of NL corridor line 1-2", "L_NL_1_2"),
        line_outage("C_L8_WITH_LINE_OUT_OF_SERVICE", "Outage of L8 with automatic transfer to LINE_out_of_service", "L8"),
        outage(
            "C_3W",
            "C_3W",
            "THREE_WINDINGS_TRANSFORMER",
            "3W",
            [switch for side in ("HV", "MV", "LV") for switch in (f"BREAKER_3W_{side}", f"DISCONNECTOR_3W_{side}_1")],
        ),
        outage(
            "C_NL_3W_1",
            "C_NL_3W_1",
            "THREE_WINDINGS_TRANSFORMER",
            "NL_3W_1",
            ["NL_3W_1_BREAKER", "NL_3W_1_HV_DISCONNECTOR_2", "NL_3W_1_MV_BREAKER", "NL_3W_1_LV_BREAKER"],
        ),
        outage("C_HVDC_LCC", "Outage of the LCC HVDC link", "HVDC_LINE", "HVDC_LCC", ["LCC1_BREAKER", "LCC2_BREAKER"]),
        Contingency(
            id="C_MV_COUPLER",
            name="Outage of the MV busbar coupler",
            elements=[GridElement(id="NL_1_COUPLER_BREAKER_1", name="NL 1 coupler breaker 1", type="SWITCH", kind="switch")],
        ),
    ]

    # Each rule fires when the outaged element is de-energized and all its switches are open
    closed_switches_by_scheme = {
        "C_L_DE_BE_1": ["NL_1_COUPLER_BREAKER_1"],
        "C_L8_WITH_LINE_OUT_OF_SERVICE": ["LINE_out_of_service_BREAKER1", "LINE_out_of_service_BREAKER2"],
        "C_3W": ["DISCONNECTOR_3W_HV_2"],
    }
    elements_by_contingency = {contingency.id: contingency.elements for contingency in contingencies}
    spps_rules = [
        SppsRule(
            scheme_name=scheme_name,
            conditions=[
                Condition(
                    condition_type=SppsConditionType.STATE,
                    condition_check_type=SppsConditionCheckType.DE_ENERGIZED,
                    condition_element_unique_id=elements_by_contingency[scheme_name][0].id,
                ),
                *(
                    Condition(
                        condition_type=SppsConditionType.SWITCHING_STATE,
                        condition_check_type=SppsConditionCheckType.EQ,
                        condition_limit_value=SppsSwitchActionTarget.OPEN,
                        condition_element_unique_id=switch.id,
                    )
                    for switch in elements_by_contingency[scheme_name][1:]
                ),
            ],
            actions=[
                Action(
                    measure_element_unique_id=switch_id,
                    measure_type=SppsMeasureType.SWITCHING_STATE,
                    measure_value=SppsSwitchActionTarget.CLOSED,
                )
                for switch_id in switch_ids
            ],
        )
        for scheme_name, switch_ids in closed_switches_by_scheme.items()
    ]

    monitored_ids = {
        "LINE": [
            *(f"L{number}" for number in range(1, 24)),
            *("L_DE_BE_1", "L_DE_BE_2", "L_DE_DE_1", "L_FR_FR_1"),
            *(f"L_NL_1_{number}" for number in range(2, 8)),
            *("L_NL_4_2", "L_NL_4_3", "L_NL_5_1", "L_NL_5_ROOT"),
            *(f"L_NL_5_{number}" for number in range(2, 8)),
            "LINE_out_of_service",
        ],
        "TIE_LINE": ["Tie_NL_BE_1", "Tie_NL_BE_2", "Tie_NL_4_1", "Dangling_outbound + Dangling_ch_inbound"],
        "TWO_WINDINGS_TRANSFORMER": [
            *("2W_3W_MV_HV", "2W_MV_LV", "MV_load_PST_no_limit", "2W_MV_HV_PST", "2W_MV_HV_1", "2W_MV_HV_2"),
            *("DE_1_PST", "FR_1_PST", "2W_NL_380_2_380_1", "2W_NL_380_3_380_1"),
        ],
        "THREE_WINDINGS_TRANSFORMER": list(three_winding_names),
    }
    monitored_elements = [
        MonitoredElement(id=element_id, name=three_winding_names.get(element_id, ""), type=element_type, kind="branch")
        for element_type, element_ids in monitored_ids.items()
        for element_id in element_ids
    ]
    return Nminus1Definition(
        contingencies=contingencies, monitored_elements=monitored_elements, spps_rules=spps_rules, id_type="powsybl"
    )


def create_complex_substation_layout_grid() -> Network:
    """Create a simplified complex substation-layout network using bay helpers.

    This version uses `create_voltage_level_topology`, `create_line_bays`,
    `create_2_windings_transformer_bays` and `create_coupling_device` to build
    the same conceptual layout (two aligned busbars with three sections and
    three couplers) in a lot fewer lines of code.
    """
    net = pypowsybl.network.create_empty("TEST_COMPLEX_SUBSTATION_LAYOUT_V2")

    # Substations
    net.create_substations(
        id=["S1", "S2", "S3"], name=["Substation 1", "Substation 2", "Substation 3"], country=["DE", "DE", "DE"]
    )

    # Voltage levels
    # VL1: complex node-breaker with 2 aligned busbars and 3 sections each (replicates B1..B6)
    net.create_voltage_levels(
        id=["VL1", "VL2", "VL3", "VL4", "VL5"],
        substation_id=["S1", "S2", "S1", "S3", "S2"],
        nominal_v=[380.0, 380.0, 220.0, 380.0, 220.0],
        topology_kind=["NODE_BREAKER"] * 5,
        name=["VL1", "VL2", "VL3", "VL4", "VL5"],
    )

    # Create topology layouts for the voltage levels. For VL1 we want two aligned
    # busbars with three sections each (3 sections x 2 aligned -> 6 busbar sections)
    pypowsybl.network.create_voltage_level_topology(
        network=net, id="VL1", aligned_buses_or_busbar_count=3, section_count=2, switch_kinds="DISCONNECTOR"
    )
    pypowsybl.network.create_voltage_level_topology(
        network=net, id="VL2", aligned_buses_or_busbar_count=2, section_count=1, switch_kinds=""
    )

    # For the other voltage levels use simple single-busbar layouts
    for vl in ["VL3", "VL4", "VL5"]:
        pypowsybl.network.create_voltage_level_topology(
            network=net, id=vl, aligned_buses_or_busbar_count=1, section_count=1, switch_kinds=""
        )

    # Create three coupling devices (couplers) between corresponding sections of the
    # two aligned busbars in VL1. This models the three couplers in the original function.
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL1_1_1"], bus_or_busbar_section_id_2=["VL1_2_1"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL1_1_2"], bus_or_busbar_section_id_2=["VL1_3_2"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL1_1_2"], bus_or_busbar_section_id_2=["VL1_2_1"]
    )
    # VL2
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL2_1_1"], bus_or_busbar_section_id_2=["VL2_2_1"]
    )

    # Lines: create a small set of line bays connecting VL1 sections to other VLs.
    lines = pd.DataFrame(
        [
            {"bus_or_busbar_section_id_1": "VL1_2_1", "bus_or_busbar_section_id_2": "VL2_1_1", "r": 0.1, "x": 0.2},
            {"bus_or_busbar_section_id_1": "VL1_1_2", "bus_or_busbar_section_id_2": "VL2_1_1", "r": 0.15, "x": 0.25},
            {"bus_or_busbar_section_id_1": "VL1_3_1", "bus_or_busbar_section_id_2": "VL4_1_1", "r": 0.2, "x": 0.3},
            {"bus_or_busbar_section_id_1": "VL1_3_2", "bus_or_busbar_section_id_2": "VL4_1_1", "r": 0.25, "x": 0.35},
        ]
    )
    lines["g1"] = 0.0
    lines["b1"] = 0.0
    lines["g2"] = 0.0
    lines["b2"] = 0.0
    lines["position_order_1"] = 1
    lines["position_order_2"] = 1
    lines["direction_1"] = "TOP"
    lines["direction_2"] = "TOP"
    lines["id"] = [f"L{i + 1}" for i in range(len(lines))]
    lines = lines.set_index("id")
    pypowsybl.network.create_line_bays(net, df=lines)

    # Transformers (use bay helper to create simpler transformer representation)
    pypowsybl.network.create_2_windings_transformer_bays(
        net,
        id="T1",
        b=1e-6,
        g=1e-6,
        r=0.5,
        x=10.0,
        rated_u1=380.0,
        rated_u2=220.0,
        bus_or_busbar_section_id_1="VL1_2_2",
        position_order_1=10,
        direction_1="TOP",
        bus_or_busbar_section_id_2="VL3_1_1",
        position_order_2=5,
        direction_2="TOP",
    )
    pypowsybl.network.create_2_windings_transformer_bays(
        net,
        id="T2",
        b=1e-6,
        g=1e-6,
        r=0.6,
        x=12.0,
        rated_u1=380.0,
        rated_u2=220.0,
        bus_or_busbar_section_id_1="VL1_1_1",
        position_order_1=10,
        direction_1="TOP",
        bus_or_busbar_section_id_2="VL3_1_1",
        position_order_2=5,
        direction_2="TOP",
    )
    pypowsybl.network.create_2_windings_transformer_bays(
        net,
        id="T3",
        b=1e-6,
        g=1e-6,
        r=0.5,
        x=10.0,
        rated_u1=380.0,
        rated_u2=220.0,
        bus_or_busbar_section_id_1="VL2_1_1",
        position_order_1=10,
        direction_1="TOP",
        bus_or_busbar_section_id_2="VL5_1_1",
        position_order_2=5,
        direction_2="TOP",
    )
    pypowsybl.network.create_2_windings_transformer_bays(
        net,
        id="T4",
        b=1e-6,
        g=1e-6,
        r=0.6,
        x=12.0,
        rated_u1=380.0,
        rated_u2=220.0,
        bus_or_busbar_section_id_1="VL2_1_1",
        position_order_1=10,
        direction_1="TOP",
        bus_or_busbar_section_id_2="VL5_1_1",
        position_order_2=5,
        direction_2="TOP",
    )

    # # A couple of generators/loads to make the network usable in tests
    pypowsybl.network.create_generator_bay(
        net,
        id="Gen1",
        max_p=1000.0,
        min_p=0.0,
        target_p=500.0,
        voltage_regulator_on=True,
        target_v=230.0,
        bus_or_busbar_section_id="VL3_1_1",
        position_order=1,
        direction="TOP",
    )
    pypowsybl.network.create_load_bay(
        net, id="Load1", bus_or_busbar_section_id="VL5_1_1", p0=200.0, q0=30.0, position_order=1, direction="TOP"
    )
    pypowsybl.network.create_load_bay(
        net, id="Load2", bus_or_busbar_section_id="VL4_1_1", p0=250.0, q0=20.0, position_order=1, direction="TOP"
    )

    return net


def create_empty_switch_station_repro_grid() -> Network:
    """Create a node-breaker grid that reproduces the empty-switch schema bug.

    The voltage level keeps a connected load node after its bay switches are
    removed, leaving ``nbt.switches`` empty while node assets still exist.

    Returns
    -------
    Network
        A small node-breaker network whose graph conversion fails in
        ``SwitchSchema`` validation.
    """
    net = pypowsybl.network.create_empty("EMPTY_SWITCH_STATION_REPRO")
    net.create_substations(id="S1", name="Station 1", country="BE")
    net.create_voltage_levels(
        id="VL1",
        substation_id="S1",
        nominal_v=220.0,
        topology_kind="NODE_BREAKER",
        name="VL1",
    )
    pypowsybl.network.create_voltage_level_topology(
        network=net,
        id="VL1",
        aligned_buses_or_busbar_count=1,
        section_count=1,
        switch_kinds="",
    )
    pypowsybl.network.create_load_bay(
        net,
        id="LOAD1",
        bus_or_busbar_section_id="VL1_1_1",
        p0=10.0,
        q0=1.0,
        position_order=1,
        direction="TOP",
    )
    net.remove_elements(list(net.get_switches().index))
    return net


def create_busbar_outage_always_articulation_grid() -> Network:
    """Create a node-breaker grid with one always-articulation relevant busbar.

    The first station has four physical busbars with a star-shaped coupler layout centered on
    `BBS1_2`. Outaging that busbar would split the station in every branch-action realization,
    so preprocessing exports only three relevant busbar outages although the raw outage payload
    still has four physical slots.

    This grid is intended to regress busbar-outage case counting and ordering bugs where padded
    or always-articulation relevant busbar slots accidentally become runtime N-1 cases.

    Returns
    -------
    Network
        The created Powsybl network.
    """
    n_buses = {1: 1, 2: 4, 3: 1, 4: 1, 5: 1}
    net = _prepare_basic_node_breaker_network_powsybl(n_subs=5, n_vls=5, n_buses=n_buses)

    lines = pd.DataFrame.from_records(
        data=[
            {"bus_or_busbar_section_id_1": "BBS2_1", "bus_or_busbar_section_id_2": "BBS1_1"},
            {"bus_or_busbar_section_id_1": "BBS2_2", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "BBS2_3", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "BBS2_4", "bus_or_busbar_section_id_2": "BBS5_1"},
            {"bus_or_busbar_section_id_1": "BBS1_1", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "BBS3_1", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "BBS4_1", "bus_or_busbar_section_id_2": "BBS5_1"},
            {"bus_or_busbar_section_id_1": "BBS5_1", "bus_or_busbar_section_id_2": "BBS1_1"},
        ]
    )
    lines["r"] = 0.1
    lines["x"] = 10.0
    lines["g1"] = 0.0
    lines["b1"] = 0.0
    lines["g2"] = 0.0
    lines["b2"] = 0.0
    lines["position_order_1"] = 1
    lines["position_order_2"] = 1
    lines["id"] = [f"L{i + 1}" for i in range(len(lines))]
    lines = lines.set_index("id")
    pypowsybl.network.create_line_bays(net, lines)

    pypowsybl.network.create_coupling_device(
        net,
        bus_or_busbar_section_id_1=["BBS2_1", "BBS2_2", "BBS2_2"],
        bus_or_busbar_section_id_2=["BBS2_2", "BBS2_3", "BBS2_4"],
    )

    pypowsybl.network.create_generator_bay(
        net,
        id="generator_outer",
        max_p=1000.0,
        min_p=0.0,
        voltage_regulator_on=True,
        target_p=220.0,
        target_q=20.0,
        target_v=225.0,
        bus_or_busbar_section_id="BBS1_1",
        position_order=1,
    )
    pypowsybl.network.create_generator_bay(
        net,
        id="generator_ring",
        max_p=1000.0,
        min_p=0.0,
        voltage_regulator_on=True,
        target_p=160.0,
        target_q=15.0,
        target_v=225.0,
        bus_or_busbar_section_id="BBS4_1",
        position_order=1,
    )
    pypowsybl.network.create_load_bay(
        net,
        id="load_ring_1",
        bus_or_busbar_section_id="BBS3_1",
        p0=180.0,
        q0=25.0,
        position_order=1,
        direction="TOP",
    )
    pypowsybl.network.create_load_bay(
        net,
        id="load_ring_2",
        bus_or_busbar_section_id="BBS5_1",
        p0=170.0,
        q0=20.0,
        position_order=1,
        direction="TOP",
    )

    pypowsybl.network.Network.create_extensions(
        net,
        extension_name="slackTerminal",
        voltage_level_id="VL1",
        bus_id="VL1_0",
    )

    return net


def three_node_pst_example() -> Network:
    """Creates a 3 node example grid with 2 PSTs in it

    If all N-1 branch cases are computed, there is a limit violation on the BC lines in the default setting (tap 0).
    However, by changing the tap to -12 (AC) or -10 (DC), the violations can be healed.

    This grid can be used to test tap optimization algorithms, which ideally should find a tap that can resolve the problem.
    """
    # Create an empty network
    net = pypowsybl.network.create_empty(network_id="three_node_pst_example")

    # Create substations
    net.create_substations(id=["SUB_A", "SUB_B", "SUB_C"], country=["BE", "BE", "BE"])

    # Create voltage levels for each substation
    net.create_voltage_levels(
        id=["VL_A", "VL_B", "VL_C"],
        substation_id=["SUB_A", "SUB_B", "SUB_C"],
        topology_kind=["BUS_BREAKER", "BUS_BREAKER", "BUS_BREAKER"],
        nominal_v=[380.0, 380.0, 380.0],
    )

    # Create buses
    net.create_buses(id=["BUS_A", "BUS_B", "BUS_C"], voltage_level_id=["VL_A", "VL_B", "VL_C"])

    # Add generators at stations A and B
    net.create_generators(
        id=["GEN_A", "GEN_B"],
        voltage_level_id=["VL_A", "VL_B"],
        bus_id=["BUS_A", "BUS_B"],
        target_p=[100.0, 100.0],
        target_v=[400.0, 400.0],
        min_p=[0.0, 0.0],
        max_p=[200.0, 200.0],
        voltage_regulator_on=[True, True],
    )

    # Add load at station C
    net.create_loads(id=["LOAD_C"], voltage_level_id=["VL_C"], bus_id=["BUS_C"], p0=[150.0], q0=[50.0])

    # Connect stations with 2 pairs of lines each
    # A to B: 2 lines
    net.create_lines(
        id=["LINE_AB_1", "LINE_AB_2"],
        voltage_level1_id=["VL_A", "VL_A"],
        bus1_id=["BUS_A", "BUS_A"],
        voltage_level2_id=["VL_B", "VL_B"],
        bus2_id=["BUS_B", "BUS_B"],
        r=[0.5, 0.5],
        x=[5.0, 5.0],
        b1=[0.0, 0.0],
        b2=[0.0, 0.0],
    )

    # B to C: 2 lines
    net.create_lines(
        id=["LINE_BC_1", "LINE_BC_2"],
        voltage_level1_id=["VL_B", "VL_B"],
        bus1_id=["BUS_B", "BUS_B"],
        voltage_level2_id=["VL_C", "VL_C"],
        bus2_id=["BUS_C", "BUS_C"],
        r=[0.5, 0.5],
        x=[5.0, 5.0],
        b1=[0.0, 0.0],
        b2=[0.0, 0.0],
    )

    # A to C: 2 lines
    net.create_lines(
        id=["LINE_AC_1", "LINE_AC_2"],
        voltage_level1_id=["VL_A", "VL_A"],
        bus1_id=["BUS_A", "BUS_A"],
        voltage_level2_id=["VL_C", "VL_C"],
        bus2_id=["BUS_C", "BUS_C"],
        r=[0.5, 0.5],
        x=[5.0, 5.0],
        b1=[0.0, 0.0],
        b2=[0.0, 0.0],
    )

    # Create current limits - AB and AC lines have high capacity (1000 A), BC lines are constrained (150 A)
    # The artificial limits are the ones the DC solver and the AC metrics read. They need distinct durations.
    line_ids = ["LINE_AB_1", "LINE_AB_2", "LINE_AC_1", "LINE_AC_2", "LINE_BC_1", "LINE_BC_2"]
    line_limits = [1000.0, 1000.0, 1000.0, 1000.0, 50.0, 50.0]
    limit_names_and_durations = [
        (OperationalLimit.PERMANENT.value, -1),
        (OperationalLimit.ARTIFICIAL_N_1.value, 1),
        (OperationalLimit.ARTIFICIAL_N_0.value, 3),
    ]
    net.create_operational_limits(
        element_id=line_ids * len(limit_names_and_durations),
        element_type=["LINE"] * len(line_ids) * len(limit_names_and_durations),
        side=["ONE"] * len(line_ids) * len(limit_names_and_durations),
        name=[name for name, _ in limit_names_and_durations for _ in line_ids],
        type=["CURRENT"] * len(line_ids) * len(limit_names_and_durations),
        value=line_limits * len(limit_names_and_durations),
        acceptable_duration=[duration for _, duration in limit_names_and_durations for _ in line_ids],
    )

    add_phaseshift_transformer_to_line_powsybl(
        net,
        line_idx="LINE_BC_1",
        tap_min=-30,
        tap_max=24,
        alpha_min_degree=-10.0,
        alpha_max_degree=8.0,
        x_min=0.0,
        x_max=0.0,
    )

    add_phaseshift_transformer_to_line_powsybl(
        net,
        line_idx="LINE_BC_2",
        tap_min=-30,
        tap_max=30,
        alpha_min_degree=-10.0,
        alpha_max_degree=10.0,
        x_min=0.0,
        x_max=0.0,
    )

    return net


def parallel_pst_example() -> Network:
    """Creates a 3 node example grid with 3 PSTs in it.

    The grid contains four substations (A, B, C, D) and three PSTs (PST1, PST2, PST3). It is intended to exercise
    import/preprocessing and tap-optimization logic in the presence of parallel PST branches.

    This grid can be used to test tap optimization algorithms and
    if parallel PSTs are correctly handled during import and optimization.
    """
    # Create an empty network
    net = pypowsybl.network.create_empty("parallel_pst")
    substations_df = pd.DataFrame(
        [
            {"id": "A", "name": "A", "tso": "TSO", "country": "BE"},
            {"id": "B", "name": "B", "tso": "TSO", "country": "BE"},
            {"id": "C", "name": "C", "tso": "TSO", "country": "BE"},
            {"id": "D", "name": "D", "tso": "TSO", "country": "DE"},
        ]
    ).set_index("id")
    net.create_substations(df=substations_df)

    # Voltage levels
    vls_df = pd.DataFrame(
        [
            {
                "id": "VL_D",
                "name": "VL_D",
                "substation_id": "D",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_A",
                "name": "VL_A",
                "substation_id": "A",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_B",
                "name": "VL_B",
                "substation_id": "B",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
            {
                "id": "VL_C",
                "name": "VL_C",
                "substation_id": "C",
                "nominal_v": 380.0,
                "topology_kind": "NODE_BREAKER",
            },
        ]
    ).set_index("id")
    net.create_voltage_levels(vls_df)
    # Topologies: A: 8 sections, B and C 6 sections
    pypowsybl.network.create_voltage_level_topology(
        network=net, raise_exception=True, id="VL_D", aligned_buses_or_busbar_count=1
    )
    pypowsybl.network.create_voltage_level_topology(
        network=net, raise_exception=True, id="VL_A", aligned_buses_or_busbar_count=4, switch_kinds="BREAKER, BREAKER"
    )
    pypowsybl.network.create_voltage_level_topology(
        network=net, raise_exception=True, id="VL_B", aligned_buses_or_busbar_count=2, switch_kinds="BREAKER, BREAKER"
    )
    pypowsybl.network.create_voltage_level_topology(
        network=net, raise_exception=True, id="VL_C", aligned_buses_or_busbar_count=2, switch_kinds="BREAKER, BREAKER"
    )
    # Slack bus terminal
    # net.create_extensions()
    # Couplers
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL_A_2_1"], bus_or_busbar_section_id_2=["VL_A_3_1"], switch_prefix_id="sw"
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL_A_2_2"], bus_or_busbar_section_id_2=["VL_A_3_2"], switch_prefix_id="sw"
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL_A_2_3"], bus_or_busbar_section_id_2=["VL_A_3_3"], switch_prefix_id="sw"
    )
    # pypowsybl.network.create_coupling_device(
    #     net, bus_or_busbar_section_id_1=["VL_B_1_1"], bus_or_busbar_section_id_2=["VL_B_2_1"], switch_prefix_id="sw"
    # )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL_C_1_1"], bus_or_busbar_section_id_2=["VL_C_2_1"], switch_prefix_id="sw"
    )
    # Lines
    hv_short = {"r": 0.8, "x": 8.8, "g1": 0.0, "b1": 3.4626e-07, "g2": 0.0, "b2": 3.4626e-07}
    hv_long: dict[str, int | float] = {"r": 1.0, "x": 15.0, "g1": 0.0, "b1": 1.1080e-06, "g2": 0.0, "b2": 1.1080e-06}
    hv_lines = pd.DataFrame(
        [
            {"id": "LAB1", "bus_or_busbar_section_id_1": "VL_A_1_1", "bus_or_busbar_section_id_2": "VL_B_1_1", **hv_short},
            {"id": "LAB2", "bus_or_busbar_section_id_1": "VL_A_1_2", "bus_or_busbar_section_id_2": "VL_B_1_2", **hv_short},
            {
                "id": "LAB1-PST1",
                "bus_or_busbar_section_id_1": "VL_A_2_3",
                "bus_or_busbar_section_id_2": "VL_B_2_1",
                **hv_long,
            },  # PST line
            {
                "id": "LAB2-PST1",
                "bus_or_busbar_section_id_1": "VL_A_2_3",
                "bus_or_busbar_section_id_2": "VL_B_2_1",
                **hv_long,
            },  # PST line
            {
                "id": "LAB3-PST2",
                "bus_or_busbar_section_id_1": "VL_A_3_3",
                "bus_or_busbar_section_id_2": "VL_B_2_2",
                **hv_long,
            },  # PST line
            {
                "id": "LAB4-PST2",
                "bus_or_busbar_section_id_1": "VL_A_3_3",
                "bus_or_busbar_section_id_2": "VL_B_2_2",
                **hv_long,
            },  # PST line
            {
                "id": "LAC1-PST",
                "bus_or_busbar_section_id_1": "VL_A_4_2",
                "bus_or_busbar_section_id_2": "VL_C_2_2",
                **hv_long,
            },  # PST line
            {
                "id": "LAC2-PST",
                "bus_or_busbar_section_id_1": "VL_A_4_2",
                "bus_or_busbar_section_id_2": "VL_C_2_2",
                **hv_long,
            },  # PST line
            {"id": "LBC1", "bus_or_busbar_section_id_1": "VL_B_1_3", "bus_or_busbar_section_id_2": "VL_C_1_3", **hv_short},
            {"id": "LBC2", "bus_or_busbar_section_id_1": "VL_B_1_3", "bus_or_busbar_section_id_2": "VL_C_1_3", **hv_short},
            {"id": "LBC3", "bus_or_busbar_section_id_1": "VL_B_2_3", "bus_or_busbar_section_id_2": "VL_C_2_3", **hv_short},
            {"id": "LBC4", "bus_or_busbar_section_id_1": "VL_B_2_3", "bus_or_busbar_section_id_2": "VL_C_2_3", **hv_short},
            {"id": "LAD1", "bus_or_busbar_section_id_1": "VL_D_1_1", "bus_or_busbar_section_id_2": "VL_A_1_1", **hv_short},
            {"id": "LAD2", "bus_or_busbar_section_id_1": "VL_D_1_1", "bus_or_busbar_section_id_2": "VL_A_1_1", **hv_short},
        ]
    ).set_index("id")
    hv_lines["position_order_1"] = 1
    hv_lines["position_order_2"] = 1
    pypowsybl.network.create_line_bays(net, df=hv_lines)

    # PSTs
    pypowsybl.network.create_2_windings_transformer_bays(
        net,
        id="PST1",
        b=1e-6,
        g=5e-7,
        r=0.1,
        x=1.0,
        rated_u1=380.0,
        rated_u2=380.0,
        bus_or_busbar_section_id_1="VL_A_1_3",
        position_order_1=1,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_A_2_3",
        position_order_2=1,
        direction_2="BOTTOM",
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "target_deadband", "regulation_mode", "regulating", "low_tap", "tap"],
        data=[("PST1", 2, "CURRENT_LIMITER", False, -30, 0)],
    )
    steps_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "b", "g", "r", "x", "rho", "alpha"],
        data=[("PST1", 0, 0, 0.1, 1, 1, 0.1 * tap) for tap in range(-30, 30 + 1)],
    )
    net.create_phase_tap_changers(ptc_df, steps_df)

    pypowsybl.network.create_2_windings_transformer_bays(
        net,
        id="PST2",
        b=1e-6,
        g=5e-7,
        r=0.1,
        x=1.0,
        rated_u1=380.0,
        rated_u2=380.0,
        bus_or_busbar_section_id_1="VL_A_1_3",
        position_order_1=1,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_A_3_3",
        position_order_2=1,
        direction_2="BOTTOM",
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "target_deadband", "regulation_mode", "regulating", "low_tap", "tap"],
        data=[("PST2", 2, "CURRENT_LIMITER", False, -30, 0)],
    )
    steps_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "b", "g", "r", "x", "rho", "alpha"],
        data=[("PST2", 0, 0, 0.1, 1, 1, 0.1 * tap) for tap in range(-30, 30 + 1)],
    )
    net.create_phase_tap_changers(ptc_df, steps_df)
    # Single PST
    pypowsybl.network.create_2_windings_transformer_bays(
        net,
        id="PST3",
        b=1e-6,
        g=5e-7,
        r=0.1,
        x=1.0,
        rated_u1=380.0,
        rated_u2=380.0,
        bus_or_busbar_section_id_1="VL_A_1_2",
        position_order_1=1,
        direction_1="BOTTOM",
        bus_or_busbar_section_id_2="VL_A_4_2",
        position_order_2=1,
        direction_2="BOTTOM",
    )
    ptc_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "target_deadband", "regulation_mode", "regulating", "low_tap", "tap"],
        data=[("PST3", 2, "CURRENT_LIMITER", False, -20, 0)],
    )
    steps_df = pd.DataFrame.from_records(
        index="id",
        columns=["id", "b", "g", "r", "x", "rho", "alpha"],
        data=[("PST3", 0, 0, 0.1, 1, 1, 0.1 * tap) for tap in range(-20, 20 + 1)],
    )
    net.create_phase_tap_changers(ptc_df, steps_df)

    # Generators and loads
    gens = pd.DataFrame(
        [
            {
                "id": "GEN1",
                "bus_or_busbar_section_id": "VL_D_1_1",
                "target_p": 100.0,
                "min_p": 0.0,
                "max_p": 200,
                "target_q": 0.0,
                "voltage_regulator_on": True,
                "position_order": 1,
                "target_v": 380.0,
                "direction": "BOTTOM",
            },
            # {'id': 'GEN2', 'bus_or_busbar_section_id':'VL_B_1_1', 'target_p': 50., 'min_p':0., 'max_p': 50,
            # 'target_q': 0., 'voltage_regulator_on': True, 'position_order': 2, 'target_v': 380., 'direction': 'BOTTOM'},
            {
                "id": "GEN3",
                "bus_or_busbar_section_id": "VL_C_1_1",
                "target_p": 50.0,
                "min_p": 0.0,
                "max_p": 50,
                "target_q": 0.0,
                "voltage_regulator_on": True,
                "position_order": 1,
                "target_v": 380.0,
                "direction": "BOTTOM",
            },
        ]
    ).set_index("id")
    loads = pd.DataFrame(
        [
            {
                "id": "LOAD1",
                "bus_or_busbar_section_id": "VL_B_1_1",
                "p0": 100.0,
                "q0": 0.0,
                "position_order": 1,
                "direction": "BOTTOM",
            },
            {
                "id": "LOAD2",
                "bus_or_busbar_section_id": "VL_C_2_1",
                "p0": 100.0,
                "q0": 0.0,
                "position_order": 1,
                "direction": "BOTTOM",
            },
        ]
    ).set_index("id")
    pypowsybl.network.create_generator_bay(net, pd.DataFrame(gens))
    pypowsybl.network.create_load_bay(net, pd.DataFrame(loads))

    # Create operational limits
    limit_ab_pst = 60
    limit_ab = 50
    limit_bc = 20
    limit_value3 = 200
    limits = pd.DataFrame.from_records(
        data=[
            {
                "element_id": "LAB1",
                "value": limit_ab,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAB2",
                "value": limit_ab,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LBC1",
                "value": limit_bc,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LBC2",
                "value": limit_bc,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LBC3",
                "value": limit_bc,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LBC4",
                "value": limit_bc,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAB1-PST1",
                "value": limit_ab_pst,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAB2-PST1",
                "value": limit_ab_pst,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAB3-PST2",
                "value": limit_ab_pst,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAB4-PST2",
                "value": limit_ab_pst,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAC1-PST",
                "value": limit_value3,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAC2-PST",
                "value": limit_value3,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAD1",
                "value": limit_value3,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "LAD2",
                "value": limit_value3,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
        ],
        index="element_id",
    )
    net.create_operational_limits(df=limits)

    return net


def grouped_pst_grid_example(linear_pst: Optional[list[bool]]) -> pypowsybl.network.Network:
    """Create an extended node breaker network with parallel PSTs in a two-sided station.

    Base setup: two lines are overloaded.

    Solution 1: PST only, one line overloaded, other reduced
        net.update_phase_tap_changers(id="PST_1_group_1", tap=-7)
        net.update_phase_tap_changers(id="PST_2_group_1", tap=-7)
        net.update_phase_tap_changers(id="PST_3_group_2", tap=-7)
        net.update_phase_tap_changers(id="PST_4_group_2", tap=-7)

    Solution 2: PST + bus split, no overloads
        net.open_switch("VL2_BREAKER#0")
        net.update_phase_tap_changers(id="PST_1_group_1", tap=-7)
        net.update_phase_tap_changers(id="PST_2_group_1", tap=-7)
        net.update_phase_tap_changers(id="PST_3_group_2", tap=-6)
        net.update_phase_tap_changers(id="PST_4_group_2", tap=-6)

    Parameters
    ----------
    linear_pst : list[bool] | None
        A boolean list of length 4 indicating whether each of the four PSTs should be linear (True)
        or non-linear (False). If None, all PSTs are linear.

    Returns
    -------
    pypowsybl.network.Network
        The created Powsybl network.
    """
    if linear_pst is None:
        linear_pst = [True, True, True, True]
    if len(linear_pst) != 4:
        msg = "linear_pst must contain exactly 4 boolean values."
        raise ValueError(msg)
    # substation_id : number of buses
    n_buses = {1: 3, 2: 0, 3: 2, 4: 2, 5: 1}
    net = _prepare_basic_node_breaker_network_powsybl(n_subs=5, n_vls=5, n_buses=n_buses)

    pypowsybl.network.create_voltage_level_topology(
        net,
        id="VL2",
        aligned_buses_or_busbar_count=2,
        switch_kinds="BREAKER, DISCONNECTOR, BREAKER",
        bus_or_busbar_section_prefix_id="BBS2_",
    )
    # remove switches to create a two sided station for the PST
    net.remove_elements(["VL2_DISCONNECTOR_2_4", "VL2_DISCONNECTOR_3_5"])
    lines = pd.DataFrame.from_records(
        data=[
            {"bus_or_busbar_section_id_1": "BBS1_1", "bus_or_busbar_section_id_2": "VL2_1_1"},
            {"bus_or_busbar_section_id_1": "BBS1_2", "bus_or_busbar_section_id_2": "VL2_1_2"},
            {"bus_or_busbar_section_id_1": "BBS1_3", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "BBS3_1", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "VL2_1_3", "bus_or_busbar_section_id_2": "BBS3_1"},
            {"bus_or_busbar_section_id_1": "VL2_2_3", "bus_or_busbar_section_id_2": "BBS3_2"},
            {"bus_or_busbar_section_id_1": "VL2_1_4", "bus_or_busbar_section_id_2": "BBS4_1"},
            {"bus_or_busbar_section_id_1": "VL2_2_4", "bus_or_busbar_section_id_2": "BBS4_2"},
            {"bus_or_busbar_section_id_1": "BBS3_1", "bus_or_busbar_section_id_2": "BBS5_1"},
        ]
    )
    lines["r"] = 0.1
    lines["x"] = 10
    lines["g1"] = 0
    lines["b1"] = 0
    lines["g2"] = 0
    lines["b2"] = 0
    lines["position_order_1"] = 1
    lines["position_order_2"] = 1
    for i, _ in lines.iterrows():
        lines.loc[i, "id"] = f"L{i + 1}"
    lines = lines.set_index("id")
    pypowsybl.network.create_line_bays(net, lines)

    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS1_1", "BBS1_2"], bus_or_busbar_section_id_2=["BBS1_2", "BBS1_3"]
    )
    # pst station
    # vertical busbars
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL2_1_1"], bus_or_busbar_section_id_2=["VL2_2_1"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["VL2_1_3"], bus_or_busbar_section_id_2=["VL2_2_3"]
    )

    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS3_1"], bus_or_busbar_section_id_2=["BBS3_2"]
    )
    pypowsybl.network.create_coupling_device(
        net, bus_or_busbar_section_id_1=["BBS4_1"], bus_or_busbar_section_id_2=["BBS4_2"]
    )
    pypowsybl.network.create_load_bay(net, id="load1", bus_or_busbar_section_id="BBS4_1", p0=100, q0=10, position_order=2)
    pypowsybl.network.create_load_bay(net, id="load2", bus_or_busbar_section_id="BBS5_1", p0=100, q0=10, position_order=2)
    pypowsybl.network.create_generator_bay(
        net,
        id="generator1",
        max_p=1000,
        min_p=0,
        voltage_regulator_on=True,
        target_p=200,
        target_q=30,
        target_v=225,
        bus_or_busbar_section_id="BBS1_1",
        position_order=1,
    )

    def _create_pst_df(
        id: str, bus_or_busbar_section_id_1: str, bus_or_busbar_section_id_2: str, linear: bool = False
    ) -> None:
        """Helper function to create a phase tap changer with a given id and associated steps."""

        pypowsybl.network.create_2_windings_transformer_bays(
            net,
            id=id,
            b=1e-6,
            g=5e-7,
            r=0.1,
            x=12.0,
            rated_u1=225.0,
            rated_u2=225.0,
            bus_or_busbar_section_id_1=bus_or_busbar_section_id_1,
            position_order_1=50,
            direction_1="BOTTOM",
            bus_or_busbar_section_id_2=bus_or_busbar_section_id_2,
            position_order_2=50,
            direction_2="BOTTOM",
        )
        ptc_df = pd.DataFrame.from_records(
            index="id",
            columns=["id", "target_deadband", "regulation_mode", "low_tap", "tap"],
            data=[(id, 2, "CURRENT_LIMITER", -30, -20)],
        )
        # base/min/max values (keep b,g,r,x constant as before, interpolate rho and alpha)
        taps = np.arange(-30, 20)
        b_val, g_val, rho_val = 0, 0, 1
        alpha_min, alpha_max = -21.0, 28.0
        x_min, x_max = -20.0, 30.0
        r_min, r_max = -15.0, 25.0

        alphas = np.linspace(alpha_min, alpha_max, len(taps))
        x_vals = abs(np.linspace(x_min, x_max, len(taps)))
        r_vals = abs(np.linspace(r_min, r_max, len(taps)))

        if linear:
            x_vals = np.zeros_like(x_vals)
            r_vals = np.zeros_like(r_vals)

        rows = [
            (id, b_val, g_val, r_val, x_val, rho_val, alpha)
            for r_val, x_val, alpha in zip(r_vals, x_vals, alphas, strict=True)
        ]

        steps_df = pd.DataFrame.from_records(data=rows, index="id", columns=["id", "b", "g", "r", "x", "rho", "alpha"])

        net.create_phase_tap_changers(ptc_df, steps_df)

    _create_pst_df(
        id="PST_1_group_1", bus_or_busbar_section_id_1="VL2_1_1", bus_or_busbar_section_id_2="VL2_1_3", linear=linear_pst[0]
    )
    _create_pst_df(
        id="PST_2_group_1", bus_or_busbar_section_id_1="VL2_2_1", bus_or_busbar_section_id_2="VL2_2_3", linear=linear_pst[1]
    )
    _create_pst_df(
        id="PST_3_group_2", bus_or_busbar_section_id_1="VL2_1_2", bus_or_busbar_section_id_2="VL2_1_4", linear=linear_pst[2]
    )
    _create_pst_df(
        id="PST_4_group_2", bus_or_busbar_section_id_1="VL2_2_2", bus_or_busbar_section_id_2="VL2_2_4", linear=linear_pst[3]
    )

    limits = pd.DataFrame.from_records(
        data=[
            {
                "element_id": "L3",
                "value": 50,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
            {
                "element_id": "L4",
                "value": 20,
                "side": "ONE",
                "name": OperationalLimit.PERMANENT.value,
                "type": "CURRENT",
                "acceptable_duration": -1,
            },
        ],
        index="element_id",
    )
    net.create_operational_limits(limits)
    slack_voltage_id = "VL1"
    slack_bus_id = "VL1_0"
    dict_slack = {"voltage_level_id": slack_voltage_id, "bus_id": slack_bus_id}
    pypowsybl.network.Network.create_extensions(net, extension_name="slackTerminal", **dict_slack)
    # set taps to neutral position
    net.update_phase_tap_changers(id="PST_1_group_1", tap=-9)
    net.update_phase_tap_changers(id="PST_2_group_1", tap=-9)
    net.update_phase_tap_changers(id="PST_3_group_2", tap=-9)
    net.update_phase_tap_changers(id="PST_4_group_2", tap=-9)
    pypowsybl.loadflow.run_ac(net)

    return net
