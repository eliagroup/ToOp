# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pypowsybl
import pytest
from toop_engine_contingency_analysis.pypowsybl import (
    get_full_nminus1_definition_powsybl,
    run_contingency_analysis_powsybl,
)
from toop_engine_dc_solver.export.export import (
    get_node_breaker_updates_from_action_set,
    get_node_breaker_updates_from_disconnections,
    get_node_breaker_updates_from_local_actions,
    get_node_breaker_updates_from_pst_setpoints,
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


def test_get_node_breaker_updates_from_action_set_matches_network_diff(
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
    action_set = ActionSet.model_construct(
        starting_bus_groups=[starting_station],
        simplified_starting_bus_groups=[starting_station],
        connectable_branches=[],
        disconnectable_branches=[GridElement(id="L8", name="", type="LINE", kind="branch")],
        pst_ranges=[],
        hvdc_ranges=[],
        local_actions=[changed_station],
    )

    expected = get_changing_switches_from_bus_groups(network=net, bus_groups=[target_station])
    result = get_node_breaker_updates_from_action_set(action_set=action_set, actions=[0], disconnections=[0])

    switch_updates = result.switch_updates[["grid_model_id", "open"]]
    SwitchUpdateSchema.validate(switch_updates)
    assert switch_updates.reset_index(drop=True).equals(expected.reset_index(drop=True))


@pytest.mark.parametrize(
    ("actions", "disconnections", "expected_message"),
    [
        ([1], [], "Action index 1 is out of bounds for the action set"),
        ([-1], [], "Action index -1 is out of bounds for the action set"),
        ([], [1], "Disconnection index 1 is out of bounds for the action set"),
        ([], [-1], "Disconnection index -1 is out of bounds for the action set"),
    ],
)
def test_get_node_breaker_updates_from_action_set_raises_when_an_index_is_out_of_bounds(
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
        get_node_breaker_updates_from_action_set(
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
    switch_updates = get_node_breaker_updates_from_action_set(action_set=action_set, actions=actions).switch_updates[
        ["grid_model_id", "open"]
    ]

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


def test_get_node_breaker_updates_from_pst_setpoints_points_each_tap_to_its_pst_in_action_set_order() -> None:
    result = get_node_breaker_updates_from_pst_setpoints(action_set=_pst_action_set(), pst_setpoints=[-2, 7])

    assert result.switch_updates.empty
    assert result.pst_updates.to_dict(orient="records") == [
        {"grid_model_id": "pst-1", "tap": -2, "metadata_index": 0},
        {"grid_model_id": "pst-2", "tap": 7, "metadata_index": 1},
    ]
    assert result.metadata[["metadata_index", "origin", "action_set_index"]].to_dict(orient="records") == [
        {"metadata_index": 0, "origin": "pst_setpoint", "action_set_index": 0},
        {"metadata_index": 1, "origin": "pst_setpoint", "action_set_index": 1},
    ]


def test_get_node_breaker_updates_from_pst_setpoints_leaves_out_a_pst_that_keeps_its_starting_tap() -> None:
    # pst-1 starts at tap 0 and stays there, pst-2 moves from tap 3 to tap 7
    result = get_node_breaker_updates_from_pst_setpoints(action_set=_pst_action_set(), pst_setpoints=[0, 7])

    assert result.pst_updates.to_dict(orient="records") == [{"grid_model_id": "pst-2", "tap": 7, "metadata_index": 0}]
    assert result.metadata[["metadata_index", "origin", "action_set_index"]].to_dict(orient="records") == [
        {"metadata_index": 0, "origin": "pst_setpoint", "action_set_index": 1},
    ]


def test_get_node_breaker_updates_from_pst_setpoints_returns_an_empty_update_when_every_pst_keeps_its_starting_tap() -> None:
    result = get_node_breaker_updates_from_pst_setpoints(action_set=_pst_action_set(), pst_setpoints=[0, 3])

    assert result.pst_updates.empty
    assert result.metadata.empty


@pytest.mark.parametrize("pst_setpoints", [None, []])
def test_get_node_breaker_updates_from_pst_setpoints_returns_an_empty_update_when_no_setpoints_are_given(
    pst_setpoints: list[int] | None,
) -> None:
    result = get_node_breaker_updates_from_pst_setpoints(action_set=_pst_action_set(), pst_setpoints=pst_setpoints)

    assert result.pst_updates.empty
    assert result.metadata.empty


def test_get_node_breaker_updates_from_pst_setpoints_accepts_the_lowest_and_highest_tap_of_each_pst() -> None:
    result = get_node_breaker_updates_from_pst_setpoints(action_set=_pst_action_set(), pst_setpoints=[-5, 10])

    assert result.pst_updates["tap"].tolist() == [-5, 10]


def test_get_node_breaker_updates_from_pst_setpoints_raises_when_count_differs_from_controllable_psts() -> None:
    with pytest.raises(ValueError, match="Number of PST setpoints must match number of controllable PSTs"):
        get_node_breaker_updates_from_pst_setpoints(action_set=_pst_action_set(), pst_setpoints=[1])


@pytest.mark.parametrize("pst_setpoints", [[6, 3], [-6, 3], [0, 11]])
def test_get_node_breaker_updates_from_pst_setpoints_raises_when_tap_is_out_of_range(pst_setpoints: list[int]) -> None:
    with pytest.raises(ValueError, match="PST setpoint out of tap range"):
        get_node_breaker_updates_from_pst_setpoints(action_set=_pst_action_set(), pst_setpoints=pst_setpoints)


def test_get_node_breaker_updates_from_action_set_combines_switch_and_pst_tap_updates(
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

    expected_switch_updates = pd.concat(
        [
            get_node_breaker_updates_from_local_actions(action_set=action_set, actions=[0]).switch_updates,
            get_node_breaker_updates_from_disconnections(action_set=action_set, disconnections=[0]).switch_updates,
        ]
    )[["grid_model_id", "open"]]
    assert not expected_switch_updates.empty
    assert (
        result.switch_updates[["grid_model_id", "open"]]
        .reset_index(drop=True)
        .equals(expected_switch_updates.reset_index(drop=True))
    )
    assert result.pst_updates.drop(columns="metadata_index").to_dict(orient="records") == [
        {"grid_model_id": "pst-1", "tap": -2},
        {"grid_model_id": "pst-2", "tap": 7},
    ]


def _split_and_disconnection_action_set(basic_node_breaker_topology: list) -> ActionSet:
    """An action set whose local action 1 splits a station and whose disconnection 1 opens the breaker of L8."""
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
            "name": "Station A",
            "voltage_level": 380.0,
        }
    )
    # Index 1 in both lists, so a row that records a list position or the wrong column fails
    action_set = ActionSet.model_construct(
        starting_bus_groups=[starting_bus_group],
        simplified_starting_bus_groups=[starting_bus_group],
        connectable_branches=[],
        disconnectable_branches=[
            GridElement(id="not-disconnected", name="", type="LINE", kind="branch"),
            GridElement(id="L8", name="", type="LINE", kind="branch"),
        ],
        pst_ranges=_pst_ranges(),
        hvdc_ranges=[],
        local_actions=[starting_bus_group, changed_bus_group],
    )
    return action_set


def test_get_node_breaker_updates_from_action_set_points_each_change_to_where_it_comes_from(
    basic_node_breaker_topology,
) -> None:
    action_set = _split_and_disconnection_action_set(basic_node_breaker_topology)
    action_switch_ids = get_node_breaker_updates_from_local_actions(action_set=action_set, actions=[1]).switch_updates[
        "grid_model_id"
    ]
    disconnection_switch_ids = get_node_breaker_updates_from_disconnections(
        action_set=action_set, disconnections=[1]
    ).switch_updates["grid_model_id"]

    result = get_node_breaker_updates_from_action_set(
        action_set=action_set, actions=[1], disconnections=[1], pst_setpoints=[-2, 7]
    )

    changes = pd.concat([result.switch_updates, result.pst_updates])[["grid_model_id", "metadata_index"]]
    origins = changes.merge(result.metadata, on="metadata_index")
    origins = origins.astype(object).where(origins.notna(), None)
    origin_by_change = {
        row.grid_model_id: (row.origin, row.action_set_index, row.station_name, row.voltage_level)
        for row in origins.itertuples(index=False)
    }
    assert not action_switch_ids.empty
    assert not disconnection_switch_ids.empty
    assert origin_by_change == {
        **{switch_id: ("local_action", 1, "Station A", 380.0) for switch_id in action_switch_ids},
        **{switch_id: ("disconnection", 1, None, None) for switch_id in disconnection_switch_ids},
        "pst-1": ("pst_setpoint", 0, None, None),
        "pst-2": ("pst_setpoint", 1, None, None),
    }


def test_get_node_breaker_updates_from_action_set_names_the_role_of_each_switch(basic_node_breaker_topology) -> None:
    action_set = _split_and_disconnection_action_set(basic_node_breaker_topology)
    (starting_bus_group,) = action_set.simplified_starting_bus_groups
    coupler_ids = {coupler.grid_model_id for coupler in starting_bus_group.couplers}
    busbar_disconnector_ids = {
        switch_id
        for connection in starting_bus_group.branch_connections
        if connection.asset_bay is not None
        for switch_id in connection.asset_bay.busbar_disconnector_grid_model_id.values()
    }

    result = get_node_breaker_updates_from_action_set(action_set=action_set, actions=[1], disconnections=[1])

    role_by_switch = dict(zip(result.switch_updates["grid_model_id"], result.switch_updates["role"], strict=True))
    assert role_by_switch.pop("L82_BREAKER") == "asset_breaker"
    assert {role_by_switch.pop(coupler_id) for coupler_id in coupler_ids & set(role_by_switch)} == {"coupler_breaker"}
    assert role_by_switch
    assert set(role_by_switch) <= busbar_disconnector_ids
    assert set(role_by_switch.values()) == {"asset_busbar_disconnector"}


@pytest.mark.parametrize("second_action", [1, 2], ids=["same-action-twice", "other-action-of-the-same-bus-group"])
def test_get_node_breaker_updates_from_local_actions_raises_when_two_actions_change_the_same_bus_group(
    basic_node_breaker_topology, second_action: int
) -> None:
    action_set = _split_and_disconnection_action_set(basic_node_breaker_topology)
    split_action = action_set.local_actions[1]
    other_split_action = split_action.model_copy(
        update={"branch_switching_table": np.array([[True, True, False], [False, False, True]], dtype=bool)}
    )
    action_set = action_set.model_copy(update={"local_actions": [*action_set.local_actions, other_split_action]})

    with pytest.raises(ValueError, match=f"bus group {split_action.bus_group_id}"):
        get_node_breaker_updates_from_local_actions(action_set=action_set, actions=[1, second_action])


def test_get_node_breaker_updates_from_action_set_points_a_shared_switch_to_the_disconnection(
    basic_node_breaker_topology,
) -> None:
    base_station = simplify_stations(basic_node_breaker_topology)[0]
    starting_station = base_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in base_station.couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    # Moves L8 off both busbars, so the local action also opens L82_BREAKER, which disconnecting L8 opens
    changed_station = base_station.model_copy(
        update={"branch_switching_table": np.array([[False, False, False], [True, True, False]], dtype=bool)}
    )
    action_set = ActionSet.model_construct(
        starting_bus_groups=[starting_station],
        simplified_starting_bus_groups=[starting_station],
        connectable_branches=[],
        disconnectable_branches=[GridElement(id="L8", name="", type="LINE", kind="branch")],
        pst_ranges=[],
        hvdc_ranges=[],
        local_actions=[changed_station],
    )

    result = get_node_breaker_updates_from_action_set(action_set=action_set, actions=[0], disconnections=[0])

    shared = result.switch_updates[result.switch_updates["grid_model_id"] == "L82_BREAKER"]
    assert shared.merge(result.metadata, on="metadata_index")[["open", "origin", "action_set_index"]].to_dict(
        orient="records"
    ) == [{"open": True, "origin": "disconnection", "action_set_index": 0}]


def test_get_node_breaker_updates_from_action_set_warns_when_a_local_action_and_a_disconnection_change_a_switch(
    basic_node_breaker_topology,
) -> None:
    base_station = simplify_stations(basic_node_breaker_topology)[0]
    starting_station = base_station.model_copy(
        update={
            "couplers": [coupler.model_copy(update={"open": False}) for coupler in base_station.couplers],
            "branch_switching_table": np.array([[True, False, True], [False, True, False]], dtype=bool),
        }
    )
    changed_station = base_station.model_copy(
        update={"branch_switching_table": np.array([[False, False, False], [True, True, False]], dtype=bool)}
    )
    action_set = ActionSet.model_construct(
        starting_bus_groups=[starting_station],
        simplified_starting_bus_groups=[starting_station],
        connectable_branches=[],
        disconnectable_branches=[GridElement(id="L8", name="", type="LINE", kind="branch")],
        pst_ranges=[],
        hvdc_ranges=[],
        local_actions=[changed_station],
    )

    with patch("toop_engine_dc_solver.export.export.logger.warning") as warning_mock:
        result = get_node_breaker_updates_from_action_set(action_set=action_set, actions=[0], disconnections=[0])

    warning_mock.assert_called_once()
    assert warning_mock.call_args.args[0].startswith("Action and disconnection switch updates overlap")
    assert warning_mock.call_args.kwargs == {"overlapping_switch_ids": ["L82_BREAKER"]}
    assert result.switch_updates["grid_model_id"].tolist().count("L82_BREAKER") == 1
