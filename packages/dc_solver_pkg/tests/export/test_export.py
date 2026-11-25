# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from copy import deepcopy

import numpy as np
import pypowsybl
import pytest
from toop_engine_contingency_analysis.pypowsybl import (
    get_full_nminus1_definition_powsybl,
    run_contingency_analysis_powsybl,
)
from toop_engine_dc_solver.export.export import (
    get_changing_switches_from_action_set,
    get_changing_switches_from_actions,
    get_node_breaker_updates_from_action_set,
    get_pst_updates_from_setpoints,
)
from toop_engine_dc_solver.postprocess.apply_asset_topo_powsybl import get_changing_switches_from_bus_groups
from toop_engine_dc_solver.postprocess.postprocess_powsybl import PowsyblRunner
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_interfaces.asset_topology.simplified_runtime_topology import to_simplified_bus_group
from toop_engine_interfaces.nminus1_definition import GridElement
from toop_engine_interfaces.node_breaker_update import SwitchUpdateSchema
from toop_engine_interfaces.stored_action_set import ActionSet, PSTRange


def simplify_station(station):
    return to_simplified_bus_group(station)


def simplify_stations(stations):
    return [simplify_station(station) for station in stations]


def _pst_ranges() -> list[PSTRange]:
    return [
        PSTRange(
            id="pst-1", type="TWO_WINDINGS_TRANSFORMER", name="", kind="branch", starting_tap=0, low_tap=-5, high_tap=5
        ),
        PSTRange(
            id="pst-2", type="TWO_WINDINGS_TRANSFORMER", name="", kind="branch", starting_tap=3, low_tap=0, high_tap=10
        ),
    ]


def _pst_action_set() -> ActionSet:
    return ActionSet.model_construct(
        starting_bus_groups=[],
        simplified_starting_bus_groups=[],
        connectable_branches=[],
        disconnectable_branches=[],
        pst_ranges=_pst_ranges(),
        hvdc_ranges=[],
        local_actions=[],
    )


def test_get_changing_switches_from_actions_matches_network_diff(
    basic_node_breaker_grid_v1,
    basic_node_breaker_topology,
):
    net = basic_node_breaker_grid_v1
    topology_stations = simplify_stations(basic_node_breaker_topology)
    target_station = topology_stations[0]
    changed_station = target_station.model_copy(
        update={
            "branch_switching_table": np.array([[False, False, True], [True, True, False]], dtype=bool),
        }
    )
    target_station = topology_stations[0]
    starting_station = target_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in target_station.couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    starting_station = target_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in target_station.couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    disconnections = [GridElement(id="L8", name="", type="LINE", kind="branch")]

    expected = get_changing_switches_from_bus_groups(network=net, bus_groups=[target_station])
    result = get_changing_switches_from_actions(
        changed_bus_groups=[changed_station],
        simplified_starting_bus_groups=[starting_station],
        disconnections=disconnections,
        full_starting_bus_groups=[starting_station],
    )

    SwitchUpdateSchema.validate(result)
    assert result.reset_index(drop=True).equals(expected.reset_index(drop=True))


def test_get_changing_switches_from_action_set_matches_expanded_inputs(
    basic_node_breaker_topology,
) -> None:
    topology_stations = simplify_stations(basic_node_breaker_topology)
    target_station = topology_stations[0]
    changed_station = target_station.model_copy(
        update={
            "branch_switching_table": np.array([[False, False, True], [True, True, False]], dtype=bool),
        }
    )

    base_station = topology_stations[0]
    starting_station = base_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in base_station.couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    starting_stations = [starting_station]
    disconnection_elements = [GridElement(id="L8", name="", type="LINE", kind="branch")]
    action_set = ActionSet.model_construct(
        starting_bus_groups=starting_stations,
        simplified_starting_bus_groups=starting_stations,
        connectable_branches=[],
        disconnectable_branches=disconnection_elements,
        pst_ranges=[],
        hvdc_ranges=[],
        local_actions=[changed_station],
    )

    result = get_changing_switches_from_action_set(
        action_set=action_set,
        actions=[0],
        disconnections=[0],
    )
    expected = get_changing_switches_from_actions(
        changed_bus_groups=[changed_station],
        simplified_starting_bus_groups=starting_stations,
        disconnections=disconnection_elements,
        full_starting_bus_groups=starting_stations,
    )

    SwitchUpdateSchema.validate(result)
    assert result.reset_index(drop=True).equals(expected.reset_index(drop=True))


@pytest.mark.parametrize(
    ("actions", "disconnections", "expected_message"),
    [
        ([1], [], "Action index 1 is out of bounds for the action set"),
        ([-1], [], "Action index -1 is out of bounds for the action set"),
        ([], [1], "Disconnection index 1 is out of bounds for the action set"),
        ([], [-1], "Disconnection index -1 is out of bounds for the action set"),
    ],
)
def test_get_changing_switches_from_action_set_validates_indices(
    basic_node_breaker_topology,
    actions: list[int],
    disconnections: list[int],
    expected_message: str,
) -> None:
    starting_bus_groups = simplify_stations(basic_node_breaker_topology)
    action_set = ActionSet.model_construct(
        starting_bus_groups=starting_bus_groups,
        simplified_starting_bus_groups=starting_bus_groups,
        connectable_branches=[],
        disconnectable_branches=[GridElement(id="L8", name="", type="LINE", kind="branch")],
        pst_ranges=[],
        hvdc_ranges=[],
        local_actions=[starting_bus_groups[0]],
    )

    with pytest.raises(ValueError, match=expected_message):
        get_changing_switches_from_action_set(
            action_set=action_set,
            actions=actions,
            disconnections=disconnections,
        )


def test_switch_updates_match_runner_on_node_breaker_grid(
    basic_node_breaker_grid_v1,
    basic_node_breaker_topology,
) -> None:
    base_net = deepcopy(basic_node_breaker_grid_v1)
    topology_stations = simplify_stations(basic_node_breaker_topology)
    target_station = topology_stations[0]
    changed_station = target_station.model_copy(
        update={
            "branch_switching_table": np.array([[False, False, True], [True, True, False]], dtype=bool),
        }
    )
    starting_station = target_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in target_station.couplers],
            "branch_switching_table": np.array([[True, False, False], [False, True, False]], dtype=bool),
        }
    )
    action_set = ActionSet.model_construct(
        starting_bus_groups=basic_node_breaker_topology,
        simplified_starting_bus_groups=[starting_station],
        connectable_branches=[],
        disconnectable_branches=[],
        pst_ranges=[],
        hvdc_ranges=[],
        local_actions=[changed_station],
    )
    nminus1_definition = get_full_nminus1_definition_powsybl(base_net)
    lf_params = get_cgmes_distributed_slack_parameters()

    runner = PowsyblRunner(lf_params=lf_params)
    runner.replace_grid(deepcopy(base_net))
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(nminus1_definition)

    actions = [0]
    changed_bus_groups = [action_set.local_actions[action] for action in actions]

    switch_updates = get_changing_switches_from_actions(
        changed_bus_groups=changed_bus_groups,
        simplified_starting_bus_groups=action_set.simplified_starting_bus_groups,
        disconnections=[],
    )

    switch_update_df = switch_updates.rename(columns={"grid_model_id": "id"}).set_index("id")
    net_with_switch_updates = deepcopy(base_net)
    net_with_switch_updates.update_switches(switch_update_df)

    direct_result = run_contingency_analysis_powsybl(
        net=net_with_switch_updates,
        n_minus_1_definition=nminus1_definition,
        job_id="",
        timestep=0,
        method="dc",
        polars=True,
        security_analysis_params=pypowsybl.security.Parameters(load_flow_parameters=lf_params),
    )
    runner_result = runner.run_dc_loadflow(actions, [])

    assert runner.get_last_action_info() is not None
    assert direct_result == runner_result


def test_get_pst_updates_from_setpoints_returns_taps_in_action_set_order() -> None:
    result = get_pst_updates_from_setpoints(action_set=_pst_action_set(), pst_setpoints=[-2, 7])

    assert result.to_dict(orient="records") == [
        {"grid_model_id": "pst-1", "tap": -2},
        {"grid_model_id": "pst-2", "tap": 7},
    ]


@pytest.mark.parametrize("pst_setpoints", [None, []])
def test_get_pst_updates_from_setpoints_returns_no_rows_when_no_setpoints_are_given(
    pst_setpoints: list[int] | None,
) -> None:
    result = get_pst_updates_from_setpoints(action_set=_pst_action_set(), pst_setpoints=pst_setpoints)

    assert result.empty
    assert list(result.columns) == ["grid_model_id", "tap"]


def test_get_pst_updates_from_setpoints_raises_when_count_differs_from_controllable_psts() -> None:
    with pytest.raises(ValueError, match="Number of PST setpoints must match number of controllable PSTs"):
        get_pst_updates_from_setpoints(action_set=_pst_action_set(), pst_setpoints=[1])


@pytest.mark.parametrize("pst_setpoints", [[6, 3], [-6, 3], [0, 11]])
def test_get_pst_updates_from_setpoints_raises_when_tap_is_out_of_range(pst_setpoints: list[int]) -> None:
    with pytest.raises(ValueError, match="PST setpoint out of tap range"):
        get_pst_updates_from_setpoints(action_set=_pst_action_set(), pst_setpoints=pst_setpoints)


def test_get_node_breaker_updates_from_action_set_combines_switch_and_pst_updates(
    basic_node_breaker_topology,
) -> None:
    starting_bus_groups = simplify_stations(basic_node_breaker_topology)
    starting_bus_group = starting_bus_groups[0].model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in starting_bus_groups[0].couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    changed_bus_group = starting_bus_groups[0].model_copy(
        update={
            "branch_switching_table": np.array([[False, False, True], [True, True, False]], dtype=bool),
        }
    )
    action_set = ActionSet.model_construct(
        starting_bus_groups=[starting_bus_group],
        simplified_starting_bus_groups=[starting_bus_group],
        connectable_branches=[],
        disconnectable_branches=[GridElement(id="L8", name="", type="LINE", kind="branch")],
        pst_ranges=_pst_ranges(),
        hvdc_ranges=[],
        local_actions=[changed_bus_group],
    )

    result = get_node_breaker_updates_from_action_set(
        action_set=action_set,
        actions=[0],
        disconnections=[0],
        pst_setpoints=[-2, 7],
    )

    expected_switch_updates = get_changing_switches_from_action_set(action_set=action_set, actions=[0], disconnections=[0])
    assert not expected_switch_updates.empty
    assert result.switch_updates.reset_index(drop=True).equals(expected_switch_updates.reset_index(drop=True))
    assert result.pst_updates.to_dict(orient="records") == [
        {"grid_model_id": "pst-1", "tap": -2},
        {"grid_model_id": "pst-2", "tap": 7},
    ]
