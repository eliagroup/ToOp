# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import numpy as np
import pytest
from jax import numpy as jnp
from jax_dataclasses import replace
from tests.network_data_pickle import load_network_data
from toop_engine_dc_solver.jax.injections import get_injection_vector
from toop_engine_dc_solver.jax.inputs import load_static_information
from toop_engine_dc_solver.jax.topology_looper import run_solver_symmetric
from toop_engine_dc_solver.jax.types import (
    ActionIndexComputations,
    StaticInformation,
)
from toop_engine_dc_solver.preprocess.action_set import (
    enumerate_branch_actions,
    enumerate_branch_actions_for_sub,
    filter_splits_by_bridge_lookup,
    filter_splits_by_bsdf,
    make_action_repo,
)
from toop_engine_dc_solver.preprocess.network_data import NetworkData
from toop_engine_dc_solver.preprocess.preprocess import (
    add_missing_asset_topo_info,
    add_nodal_injections_to_network_data,
    assert_network_data,
    combine_phaseshift_and_injection,
    compute_branch_topology_info,
    compute_bridging_branches,
    compute_injection_actions,
    compute_injection_topology_info,
    compute_psdf_if_not_given,
    compute_ptdf_if_not_given,
    compute_separation_set_for_stations,
    convert_multi_outages,
    exclude_bridges_from_outage_masks,
    filter_disconnectable_branches_nminus2,
    filter_inactive_injections,
    filter_relevant_nodes_branch_count,
    process_injection_outages,
    reduce_branch_dimension,
    remove_relevant_subs_without_actions,
    simplify_asset_topology,
)
from toop_engine_dc_solver.preprocess.preprocess_station_realisations import (
    enumerate_spreaded_nodal_injections_for_rel_subs,
)
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS


def test_make_action_repo() -> None:
    n_branches = 4
    separation_set = np.array(
        [
            [[True] * n_branches, [False] * n_branches],  # Configuration 1: All connected
        ]
    )
    repo = make_action_repo(n_branches, separation_set=separation_set)

    assert repo.shape[1] == n_branches

    # All unique
    assert len(set([tuple(x) for x in repo])) == repo.shape[0]

    # Unique against inversion
    assert set([tuple(x) for x in repo]).intersection(set([tuple(~x) for x in repo])) == set()

    # Exclude isolations
    assert jnp.all((jnp.sum(repo, axis=1) >= 2) | (jnp.sum(repo, axis=1) == 0))

    # First one unsplit
    assert not np.any(repo[0])

    # Including isolations increases repo size
    repo2 = make_action_repo(n_branches, separation_set=separation_set, exclude_isolations=False)
    assert repo2.shape[0] > repo.shape[0]
    assert jnp.any(jnp.sum(repo2, axis=1) == 1)

    n_branches = 7
    separation_set = np.array(
        [
            [[True] * n_branches, [False] * n_branches],  # Configuration 1: All connected
        ]
    )

    # When passing a randomly_select threshold, at most this many actions are selected
    repo = make_action_repo(n_branches, separation_set=separation_set, randomly_select=20)

    # All unique
    assert len(set([tuple(x) for x in repo])) == repo.shape[0]

    # Unique against inversion
    assert set([tuple(x) for x in repo]).intersection(set([tuple(~x) for x in repo])) == set()


def test_make_action_repo_limit_reassignments() -> None:
    n_branches = 8
    separation_set = np.array(
        [
            [[True] * n_branches, [False] * n_branches],  # Configuration 1: All connected
        ]
    )
    repo = make_action_repo(n_branches, separation_set=separation_set, limit_reassignments=None)
    starting_configuration = separation_set[0, 1]

    max_reassignments = 0
    # We start from 1 as the first action is always the unsplit action
    for row in repo[1:]:
        n_reassignments = jnp.sum(row != starting_configuration)
        assert n_reassignments <= n_branches, "Number of reassignments should be less than or equal to number of branches"
        max_reassignments = max(max_reassignments, n_reassignments)

    assert max_reassignments > 2, "There should be actions with more than 2 reassignments"
    repo_limited = make_action_repo(n_branches, separation_set=separation_set, limit_reassignments=2)
    for row in repo_limited[1:]:
        n_reassignments = jnp.sum(row != starting_configuration)
        assert n_reassignments <= 2, "Number of reassignments should be limited to 2"


def test_make_action_repo_no_reassignment() -> None:
    n_branches = 8
    starting_config = np.array([True, False, False, True, False, True, True, False])
    separation_set = np.array(
        [
            [~starting_config, starting_config],  # Bus A ; Bus B
        ]
    )
    max_reassignments = 0

    repo = make_action_repo(n_branches, separation_set=separation_set, limit_reassignments=max_reassignments)

    assert len(repo) == 2, (
        "There should be only two action possible with zero reassignments: the starting configuration + the unsplit action"
    )
    assert all(repo[0] == False), "The first row should be the unsplit action"
    assert repo[1].tolist() == starting_config.tolist(), "The second row should be the starting configuration"


@pytest.mark.xdist_group("performance")
@pytest.mark.timeout(5)
def test_make_action_repo_large() -> None:
    # Work sensible even for rather large amount of branches
    n_branches = 20
    separation_set = np.array(
        [
            [[True] * n_branches, [False] * n_branches],  # Configuration 1: All connected
        ]
    )
    make_action_repo(n_branches, separation_set=separation_set)


def test_filter_splits(network_data: NetworkData) -> None:
    # Manually preprocess but without computing branch actions
    network_data = compute_bridging_branches(network_data)
    # network_data = filter_relevant_nodes(network_data)
    assert_network_data(network_data)
    network_data = compute_ptdf_if_not_given(network_data)
    network_data = compute_psdf_if_not_given(network_data)
    network_data = add_nodal_injections_to_network_data(network_data)
    network_data = combine_phaseshift_and_injection(network_data)

    network_data = exclude_bridges_from_outage_masks(network_data)
    network_data = reduce_branch_dimension(network_data)
    network_data = filter_disconnectable_branches_nminus2(network_data)

    network_data = compute_branch_topology_info(network_data)

    network_data = convert_multi_outages(network_data)
    network_data = filter_inactive_injections(network_data)
    network_data = compute_injection_topology_info(network_data)
    network_data = process_injection_outages(network_data)
    # network_data = add_bus_b_columns_to_ptdf(network_data)
    # network_data = compute_branch_actions(network_data)
    network_data = simplify_asset_topology(network_data)
    network_data = compute_separation_set_for_stations(network_data)

    # Bus 22 has a lot of stubs, check if the actions on it are filtered properly
    node_idx = network_data.node_names.index("Bus 22")
    # Count how many relevant subs are before this one, to get the right index
    relevant_sub_idx = int(sum(network_data.relevant_node_mask[:node_idx]))
    node_degree = len(network_data.branches_at_nodes[relevant_sub_idx])

    repo = make_action_repo(node_degree, separation_set=network_data.separation_sets_info[relevant_sub_idx].separation_set)

    filtered_repo = filter_splits_by_bridge_lookup(
        relevant_sub_idx,
        repo,
        network_data,
    )

    assert filtered_repo.shape[0] <= repo.shape[0]
    assert filtered_repo.shape[1] == repo.shape[1]

    # In this case we know there are no actions possible except for the unsplit action as all
    # the lines ending in the station are stub lines
    assert filtered_repo.shape == (1, node_degree)
    assert not np.any(filtered_repo)

    filtered_repo_2 = filter_splits_by_bsdf(
        relevant_sub_idx,
        repo,
        network_data,
    )
    assert filtered_repo_2.shape == (1, node_degree)


def test_make_action_repo_leaves_out_isolating_coupler_splits_when_no_reassignment_is_allowed() -> None:
    # Two starting configurations of four branches: one leaves a single branch on busbar B, one leaves two
    separation_set = np.array(
        [
            [[True, True, True, False], [False, False, False, True]],
            [[True, True, False, False], [False, False, True, True]],
        ]
    )

    repo = make_action_repo(4, separation_set, exclude_isolations=True, limit_reassignments=0)

    assert repo.tolist() == [[False, False, False, False], [False, False, True, True]]


def _prepare_for_branch_actions(network_data: NetworkData) -> NetworkData:
    """Run the preprocessing steps up to the separation sets, so the branch actions can be enumerated."""
    network_data = compute_bridging_branches(network_data)
    network_data = filter_relevant_nodes_branch_count(network_data)
    assert_network_data(network_data)
    network_data = compute_ptdf_if_not_given(network_data)
    network_data = compute_psdf_if_not_given(network_data)
    network_data = add_nodal_injections_to_network_data(network_data)
    network_data = combine_phaseshift_and_injection(network_data)

    network_data = exclude_bridges_from_outage_masks(network_data)
    network_data = reduce_branch_dimension(network_data)
    network_data = filter_disconnectable_branches_nminus2(network_data)

    network_data = compute_branch_topology_info(network_data)

    network_data = convert_multi_outages(network_data)
    network_data = filter_inactive_injections(network_data)
    network_data = compute_injection_topology_info(network_data)
    network_data = process_injection_outages(network_data)
    # network_data = compute_branch_actions(network_data)
    network_data = simplify_asset_topology(network_data)
    return compute_separation_set_for_stations(network_data)


def test_enumerate_branch_actions(network_data: NetworkData) -> None:
    # Manually preprocess but without computing branch actions
    network_data = _prepare_for_branch_actions(network_data)

    sub_id = 0

    valid_actions = enumerate_branch_actions_for_sub(sub_id, network_data)

    degree = len(network_data.branches_at_nodes[sub_id])

    assert valid_actions.shape[1] == (degree)
    assert valid_actions.shape[0] <= 2**degree
    assert valid_actions.shape[0] > 0
    assert not np.any(valid_actions[0])

    all_valid_actions = enumerate_branch_actions(network_data)
    assert np.array_equal(valid_actions, all_valid_actions[sub_id])
    total_actions_ref = sum([len(x) for x in all_valid_actions])

    # Should return more when not excluding actions
    all_valid_actions = enumerate_branch_actions(
        network_data,
        exclude_isolations=False,
        exclude_bridge_lookup_splits=False,
    )

    assert sum([len(x) for x in all_valid_actions]) >= total_actions_ref


def test_enumerate_branch_actions_only_opens_couplers_when_no_branch_can_change_busbar(network_data: NetworkData) -> None:
    network_data = _prepare_for_branch_actions(network_data)
    unpinned_actions = enumerate_branch_actions(network_data)
    bus_groups = network_data.simplified_asset_topology.bus_groups
    # The first station's branches can only stay on their busbars, as in a bus-breaker grid
    pinned_bus_group = bus_groups[0].model_copy(
        update={"branch_connectivity": np.asarray(bus_groups[0].branch_switching_table, dtype=bool).copy()}
    )
    network_data = replace(
        network_data,
        simplified_asset_topology=network_data.simplified_asset_topology.model_copy(
            update={"bus_groups": [pinned_bus_group, *bus_groups[1:]]}
        ),
    )

    actions = enumerate_branch_actions(network_data)

    coupler_splits = enumerate_branch_actions_for_sub(0, network_data, limit_reassignments=0)
    assert len(coupler_splits) < len(unpinned_actions[0])
    assert np.array_equal(actions[0], coupler_splits)
    for station_actions, unpinned_station_actions in zip(actions[1:], unpinned_actions[1:], strict=True):
        assert np.array_equal(station_actions, unpinned_station_actions)


def test_enumerate_action_set_converges(preprocessed_data_folder: Path) -> None:
    static_information = load_static_information(
        preprocessed_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    # Try every action in the action set
    actions = ActionIndexComputations(
        action=jnp.arange(static_information.n_actions)[:, None],
        pad_mask=jnp.ones((static_information.n_actions,), dtype=bool),
    )

    _, success = run_solver_symmetric(
        topologies=actions,
        disconnections=None,
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda _x: None,
    )
    assert jnp.all(success)


def test_enumerate_action_set_converges_powsybl(preprocessed_powsybl_data_folder: Path) -> None:
    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    # Try every action in the action set
    actions = ActionIndexComputations(
        action=jnp.arange(static_information.n_actions)[:, None],
        pad_mask=jnp.ones((static_information.n_actions,), dtype=bool),
    )

    _, success = run_solver_symmetric(
        topologies=actions,
        disconnections=None,
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda _x: None,
    )
    assert jnp.all(success)

    # This is just the same check again, might be useful for debugging purposes
    # topo_vect = convert_action_set_index_to_topo(actions, static_information.dynamic_information.action_set)
    # for i in range(len(topo_vect)):
    #     topo = topo_vect[i]

    #     bsdf_success, _, lodf_success = inspect_topology(
    #         topology=topo.topologies,
    #         sub_ids=topo.sub_ids,
    #         disconnections=None,
    #         static_information=static_information,
    #     )
    #     assert jnp.all(bsdf_success)
    #     assert jnp.all(lodf_success)


def test_remove_relevant_subs_without_actions(
    network_data: NetworkData,
) -> None:
    # Manually preprocess but without computing branch actions
    network_data = compute_bridging_branches(network_data)
    network_data = replace(network_data, bridging_branch_mask=np.zeros_like(network_data.bridging_branch_mask))

    network_data = filter_relevant_nodes_branch_count(network_data)
    network_data = compute_bridging_branches(network_data)

    assert_network_data(network_data)

    network_data = compute_ptdf_if_not_given(network_data)
    network_data = add_nodal_injections_to_network_data(network_data)
    network_data = compute_psdf_if_not_given(network_data)
    network_data = combine_phaseshift_and_injection(network_data)
    network_data = exclude_bridges_from_outage_masks(network_data)
    network_data = reduce_branch_dimension(network_data)
    network_data = filter_disconnectable_branches_nminus2(network_data)
    network_data = compute_branch_topology_info(network_data)
    network_data = filter_inactive_injections(network_data)
    network_data = compute_injection_topology_info(network_data)
    network_data = convert_multi_outages(network_data)
    network_data = add_missing_asset_topo_info(network_data)
    assert network_data.asset_topology is not None
    network_data = simplify_asset_topology(network_data)
    network_data = compute_separation_set_for_stations(network_data)

    actions = enumerate_branch_actions(network_data)
    # We know that bus 22 has only stubs and no sensible actions
    # Hence, this relevant sub isn't actually a sensible relevant sub
    assert len(actions[0]) == 1
    has_actions = [len(x) > 1 and np.any(x) for x in actions]
    n_rel_subs = sum(has_actions)

    network_data = replace(network_data, branch_action_set=actions)

    network_data = remove_relevant_subs_without_actions(network_data)

    assert np.sum(network_data.relevant_node_mask) == n_rel_subs
    assert len(network_data.branches_at_nodes) == n_rel_subs
    assert len(network_data.branch_direction) == n_rel_subs
    assert len(network_data.num_branches_per_node) == n_rel_subs
    assert len(network_data.injection_idx_at_nodes) == n_rel_subs
    assert len(network_data.num_injections_per_node) == n_rel_subs
    assert len(network_data.active_injections) == n_rel_subs


def test_remove_relevant_subs_without_actions_removes_pst_only_station(
    three_node_pst_example_data_folder: Path,
) -> None:
    """Verify that action-based filtering is idempotent once PST-only stations were removed."""
    network_data = load_network_data(three_node_pst_example_data_folder / "network_data.pkl")
    network_data = replace(network_data, rel_io_sub=None)

    assert network_data.relevant_nodes.size == 0
    assert network_data.branch_action_set == []

    filtered_network_data = remove_relevant_subs_without_actions(network_data)

    assert filtered_network_data.relevant_nodes.size == 0
    assert filtered_network_data.branch_action_set == []


def test_enumerate_nodal_injections(
    network_data_preprocessed: NetworkData,
    jax_inputs_oberrhein: tuple[ActionIndexComputations, StaticInformation],
):
    network_data = compute_injection_actions(network_data_preprocessed)
    topo_indices, static_information = jax_inputs_oberrhein
    topo_indices = topo_indices[0]

    di = static_information.dynamic_information
    solver_config = static_information.solver_config
    action_set = di.action_set
    injection_action_all_relevant_subs = action_set[topo_indices.action].inj_actions
    sub_ids = action_set[topo_indices.action].substation_correspondence

    updated_nodal_injections = get_injection_vector(
        injection_assignment=injection_action_all_relevant_subs,
        sub_ids=sub_ids,
        relevant_injections=di.relevant_injections,
        nodal_injections=di.nodal_injections,
        n_stat=jnp.array(solver_config.n_stat),
        rel_stat_map=jnp.array(network_data.relevant_nodes),
    )

    rel_nodes = network_data.relevant_nodes
    rel_nodal_injections = enumerate_spreaded_nodal_injections_for_rel_subs(network_data)

    for action_index, rel_sub_index in zip(topo_indices.action, sub_ids):
        if action_index > len(action_set):
            local_action_index = 0
            # This means that the sub is unsplit -> this correposnds to the action vector of all False
        else:
            local_action_index = np.argmax(
                np.all(
                    network_data.branch_action_set[rel_sub_index] == (action_set.branch_actions[action_index]),
                    axis=1,
                )
            )
        rel_injections = rel_nodal_injections[rel_sub_index][local_action_index]
        assert_bool_vec = updated_nodal_injections[
            :, [rel_nodes[rel_sub_index], -1 * (len(rel_nodes) - rel_sub_index)]
        ] == rel_injections.reshape(di.n_timesteps, 2)
        assert np.all(assert_bool_vec), "Nodal injections mismatch"
