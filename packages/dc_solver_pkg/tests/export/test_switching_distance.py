# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""The switching distance of an exported node-breaker update equals the DC switching distance of its topology."""

from pathlib import Path

from toop_engine_dc_solver.export.export import get_node_breaker_updates_from_action_set
from toop_engine_dc_solver.jax.inputs import load_static_information
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS
from toop_engine_interfaces.node_breaker_update import get_topology_size_metrics
from toop_engine_interfaces.stored_action_set import ActionSet, load_action_set


def _load(data_folder: Path) -> tuple[ActionSet, list[int]]:
    """The stored action set and the DC switching distance of each of its local actions."""
    action_set = load_action_set(
        data_folder / PREPROCESSING_PATHS["action_set_file_path"],
        data_folder / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    static_information = load_static_information(data_folder / PREPROCESSING_PATHS["static_information_file_path"])
    dc_distances = [int(distance) for distance in static_information.dynamic_information.action_set.reassignment_distance]
    assert len(dc_distances) == len(action_set.local_actions)
    return action_set, dc_distances


def _split_actions(dc_distances: list[int]) -> list[int]:
    """The local actions that move at least one asset to another busbar."""
    return [index for index, distance in enumerate(dc_distances) if distance > 0]


def test_get_topology_size_metrics_of_an_exported_update_has_the_dc_switching_distance_of_its_local_action(
    node_breaker_grid_preprocessed_data_folder: Path,
) -> None:
    action_set, dc_distances = _load(node_breaker_grid_preprocessed_data_folder)
    split_actions = _split_actions(dc_distances)
    assert split_actions

    for action in split_actions:
        update = get_node_breaker_updates_from_action_set(action_set, actions=[action])
        # The update also opens the coupler of the split, which the DC does not count
        assert len(update.switch_updates) > dc_distances[action]

        assert get_topology_size_metrics(update)["switching_distance"] == dc_distances[action]


def test_get_topology_size_metrics_of_an_exported_update_does_not_count_disconnection_breakers_as_switching(
    node_breaker_grid_preprocessed_data_folder: Path,
) -> None:
    action_set, dc_distances = _load(node_breaker_grid_preprocessed_data_folder)
    action = _split_actions(dc_distances)[0]
    update = get_node_breaker_updates_from_action_set(action_set, actions=[action], disconnections=[0])
    assert (update.metadata["origin"] == "disconnection").any()

    assert get_topology_size_metrics(update)["switching_distance"] == dc_distances[action]
