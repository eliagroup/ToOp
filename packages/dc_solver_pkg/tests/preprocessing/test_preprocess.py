# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import importlib
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandapower as pp
import pypowsybl
import pytest
import structlog
from beartype.typing import Optional, get_args
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_dc_solver.example_grids import complex_grid_battery_hvdc_svc_3w_trafo_data_folder
from toop_engine_dc_solver.jax.inputs import (
    load_static_information,
    save_static_information,
    validate_static_information,
)
from toop_engine_dc_solver.preprocess.convert_to_jax import convert_to_jax, extract_dynamic_information_stats
from toop_engine_dc_solver.preprocess.helpers.find_bridges import (
    find_islanding_branch_groups,
    find_n_minus_2_safe_branches,
)
from toop_engine_dc_solver.preprocess.helpers.injection_topology import (
    get_mw_injections_at_nodes,
    identify_inactive_injections,
)
from toop_engine_dc_solver.preprocess.helpers.node_grouping import (
    get_num_elements_per_node,
    group_by_node,
)
from toop_engine_dc_solver.preprocess.helpers.reduce_node_dimension import get_significant_nodes
from toop_engine_dc_solver.preprocess.helpers.relevant_branches import (
    get_relevant_branches,
)
from toop_engine_dc_solver.preprocess.network_data import extract_network_data_from_interface, validate_network_data
from toop_engine_dc_solver.preprocess.pandapower.pandapower_backend import PandaPowerBackend
from toop_engine_dc_solver.preprocess.powsybl.powsybl_backend import PowsyblBackend
from toop_engine_dc_solver.preprocess.preprocess import (
    NetworkData,
    _assert_multi_outage_batches_are_uniform,
    add_bus_b_columns_to_ptdf,
    add_nodal_injections_to_network_data,
    combine_phaseshift_and_injection,
    compute_branch_topology_info,
    compute_bridging_branches,
    compute_electrical_actions,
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
    filter_relevant_nodes_no_asset_station,
    filter_relevant_nodes_no_double_connections,
    filter_relevant_split_asset_stations,
    preprocess,
    process_injection_outages,
    reduce_branch_dimension,
    reduce_node_dimension,
    simplify_asset_topology,
)
from toop_engine_dc_solver.preprocess.preprocess_bb_outage import get_busbar_map_adjacent_branches
from toop_engine_dc_solver.preprocess.preprocess_station_realisations import enumerate_station_realisations
from toop_engine_dc_solver.preprocess.simplify_topology import (
    _project_station_to_local_assets,
    simplify_asset_topology_for_bb_outages,
)
from toop_engine_grid_helpers.pandapower.pandapower_helpers import (
    get_pandapower_branch_loadflow_results_sequence,
)
from toop_engine_grid_helpers.pandapower.pandapower_id_helpers import table_ids
from toop_engine_interfaces.asset_topology.assets_runtime import (
    RuntimeBranchAsset,
    RuntimeBusbar,
    RuntimeBusbarCoupler,
    RuntimeInjectionAsset,
)
from toop_engine_interfaces.asset_topology.runtime_topology import (
    RuntimeAssetConnection,
    RuntimeAssetTopology,
    RuntimeBusGroup,
)
from toop_engine_interfaces.messages.preprocess.preprocess_commands import PreprocessParameters
from toop_engine_interfaces.messages.preprocess.preprocess_heartbeat import PreprocessStage
from toop_engine_interfaces.messages.preprocess.preprocess_results import DynamicInformationStats
from toop_engine_interfaces.nminus1_definition import LoadingConstraint
from toop_engine_interfaces.status_update import NetworkDataStats


def build_runtime_bus_group(
    grid_model_id: str,
    busbars: list[RuntimeBusbar],
    couplers: list[RuntimeBusbarCoupler],
    branch_assets: list[RuntimeBranchAsset],
    injection_assets: list[RuntimeInjectionAsset],
    branch_switching_table: np.ndarray,
    injection_switching_table: np.ndarray,
    branch_connectivity: np.ndarray | None = None,
    injection_connectivity: np.ndarray | None = None,
) -> RuntimeBusGroup:
    return RuntimeBusGroup(
        bus_group_id=grid_model_id,
        busbars=busbars,
        couplers=couplers,
        branch_connections=[RuntimeAssetConnection(asset=asset) for asset in branch_assets],
        injection_connections=[RuntimeAssetConnection(asset=asset) for asset in injection_assets],
        branch_switching_table=branch_switching_table,
        injection_switching_table=injection_switching_table,
        branch_connectivity=branch_connectivity,
        injection_connectivity=injection_connectivity,
    )


def test_compute_ptdf_if_not_given_matches_powsybl_sensitivities(data_folder: Path, network_data: NetworkData) -> None:
    backend = PowsyblBackend(DirFileSystem(str(data_folder)))
    # pypowsybl computes sensitivities to generator and load injections, so the reference covers the PTDF columns of
    # every node with a generator or a load, with the same single slack as the solver
    variable_ids = [
        injection_id
        for injection_id, injection_type in zip(network_data.injection_ids, network_data.injection_types, strict=True)
        if injection_type in ("GENERATOR", "LOAD")
    ]
    analysis = pypowsybl.sensitivity.create_dc_analysis()
    analysis.add_branch_flow_factor_matrix(branches_ids=list(network_data.branch_ids), variables_ids=variable_ids)
    single_slack_parameters = pypowsybl.loadflow.Parameters(
        distributed_slack=False,
        provider_parameters={"slackBusSelectionMode": "NAME", "slackBusesIds": backend.slack_id},
    )
    sensitivities = analysis.run(
        backend.net, parameters=pypowsybl.sensitivity.Parameters(load_flow_parameters=single_slack_parameters)
    ).get_branch_flows_sensitivity_matrix()
    expected_ptdf_columns = sensitivities.loc[variable_ids, list(network_data.branch_ids)].values.T
    variable_nodes = network_data.injection_nodes[[network_data.injection_ids.index(i) for i in variable_ids]]

    assert network_data.ptdf is None
    network_data = compute_ptdf_if_not_given(network_data)
    assert network_data.ptdf is not None

    assert np.isnan(network_data.ptdf).sum() == 0
    assert network_data.ptdf.shape == (len(network_data.branch_ids), len(network_data.node_ids))
    assert np.allclose(network_data.ptdf[:, variable_nodes], expected_ptdf_columns, atol=1e-8)


def test_compute_ptdf_if_not_given_does_not_override(network_data: NetworkData) -> None:
    assert network_data.ptdf is None
    existing_ptdf = np.array([[1, 2, 3], [2, 3, 4]], dtype=float)
    network_data = replace(network_data, ptdf=existing_ptdf)
    network_data = compute_ptdf_if_not_given(network_data)
    assert np.allclose(network_data.ptdf, existing_ptdf)


def test_compute_psdf_if_not_given_returns_correct_shape_and_types(
    network_data_with_ptdf: NetworkData,
) -> None:
    assert network_data_with_ptdf.psdf is None
    network_data_with_ptdf = compute_psdf_if_not_given(network_data_with_ptdf)
    assert np.isnan(network_data_with_ptdf.psdf).sum() == 0
    assert network_data_with_ptdf.psdf.shape == (
        network_data_with_ptdf.ptdf.shape[0],
        network_data_with_ptdf.phase_shift_mask.sum(),
    )


def test_compute_psdf_if_not_given_does_not_override(
    network_data_with_ptdf: NetworkData,
) -> None:
    assert network_data_with_ptdf.psdf is None
    existing_psdf = np.array([[1, 2, 3], [2, 3, 4]], dtype=float)
    network_data_with_ptdf = replace(network_data_with_ptdf, psdf=existing_psdf)
    network_data_with_ptdf = compute_psdf_if_not_given(network_data_with_ptdf)
    assert np.allclose(network_data_with_ptdf.psdf, existing_psdf)


def test_add_nodal_injections_to_network_data_matches_powsybl_bus_injections(
    data_folder: Path, network_data: NetworkData
) -> None:
    backend = PowsyblBackend(DirFileSystem(str(data_folder)))
    injections = backend.net.get_injections()
    # Boundary lines that are part of a tie line are internal to the grid
    injections["tie_line_id"] = backend.net.get_boundary_lines()["tie_line_id"]
    injections = injections[(injections.tie_line_id == "") | (injections.tie_line_id.isna())]
    powsybl_nodal_injections = injections.groupby("bus_id")["p"].sum().reindex(network_data.node_ids).fillna(0.0).values
    # The value of the slack does not matter as the slack column in the PTDF is zero
    not_slack = np.array(network_data.node_ids) != backend.slack_id

    network_data = add_nodal_injections_to_network_data(network_data)
    # We are only interested in the first timestep
    nodal_injections = network_data.nodal_injection[0]

    assert np.allclose(nodal_injections[not_slack], powsybl_nodal_injections[not_slack])
    assert len(network_data.node_ids) == len(nodal_injections)
    assert len(network_data.node_names) == len(nodal_injections)
    assert len(network_data.node_types) == len(nodal_injections)
    assert len(network_data.relevant_node_mask) == len(nodal_injections)


def test_compute_bridging_branches_matches_powsybl_islanding(data_folder: Path, network_data: NetworkData) -> None:
    net = PowsyblBackend(DirFileSystem(str(data_folder))).net
    main_component = set(net.get_buses().query("connected_component == 0").index)
    update_functions = {
        "LINE": net.update_lines,
        "TWO_WINDINGS_TRANSFORMER": net.update_2_windings_transformers,
    }
    network_data = compute_bridging_branches(network_data)

    n_checked = 0
    # A branch is a bridge if disconnecting it cuts buses off the main connected component in pypowsybl
    for branch_id, branch_type, is_bridge in zip(
        network_data.branch_ids, network_data.branch_types, network_data.bridging_branch_mask, strict=True
    ):
        if branch_type not in update_functions:
            continue
        update_functions[branch_type](id=branch_id, connected1=False, connected2=False)
        islands_buses = not main_component <= set(net.get_buses().query("connected_component == 0").index)
        update_functions[branch_type](id=branch_id, connected1=True, connected2=True)
        assert islands_buses == is_bridge, branch_id
        n_checked += 1

    assert n_checked > 0
    assert network_data.bridging_branch_mask.any()


def test_combine_phaseshift_and_injection_shapes(
    network_data_filled: NetworkData,
) -> None:
    assert network_data_filled.ptdf is not None
    assert network_data_filled.psdf is not None
    assert network_data_filled.nodal_injection is not None
    network_data = deepcopy(network_data_filled)
    network_data = combine_phaseshift_and_injection(network_data)
    n_timestep = 1
    # Make sure everything has the correct dimensions
    new_node_length = network_data_filled.phase_shift_mask.sum() + len(network_data_filled.node_ids)
    assert network_data.ptdf.shape == (
        len(network_data_filled.branch_ids),
        new_node_length,
    )

    # Nodal stuff should be lenght of ptdf-columns and equal to phaseshifters + actual nodes
    assert network_data.nodal_injection.shape == (n_timestep, new_node_length)
    assert len(network_data.node_ids) == (new_node_length)
    assert len(network_data.node_names) == (new_node_length)
    assert len(network_data.node_types) == (new_node_length)
    assert network_data.relevant_node_mask.shape == (new_node_length,)

    # injections should be of length phaseshift + actual injections
    new_inj_length = network_data_filled.phase_shift_mask.sum() + len(network_data_filled.injection_ids)
    assert network_data.injection_nodes.shape == (new_inj_length,)
    assert network_data.mw_injections.shape == (n_timestep, new_inj_length)
    assert len(network_data.injection_ids) == (new_inj_length)
    assert len(network_data.injection_names) == (new_inj_length)

    # Branches should stay the same
    branch_length = len(network_data_filled.branch_ids)
    assert len(network_data.branch_ids) == (branch_length)
    assert len(network_data.branch_names) == (branch_length)
    assert len(network_data.branch_types) == (branch_length)
    assert len(network_data.branch_loading_constraints) == branch_length
    assert network_data.outaged_branch_mask.shape == (branch_length,)
    assert network_data.max_mw_flows.shape == (n_timestep, branch_length)
    assert network_data.from_nodes.shape == (branch_length,)
    assert network_data.to_nodes.shape == (branch_length,)
    assert network_data.susceptances.shape == (branch_length,)
    assert network_data.bridging_branch_mask.shape == (branch_length,)
    assert network_data.controllable_phase_shift_mask.shape == (branch_length,)
    assert network_data.controllable_pst_node_mask.shape == (new_node_length,)


def test_combine_phaseshift_and_injection_logic(
    network_data_filled: NetworkData,
) -> None:
    assert network_data_filled.ptdf is not None
    assert network_data_filled.psdf is not None
    assert network_data_filled.nodal_injection is not None
    number_of_phase_shifters = network_data_filled.phase_shift_mask.sum()
    network_data = deepcopy(network_data_filled)
    network_data = combine_phaseshift_and_injection(network_data)
    # test if loadflow is the same
    loadflow_before = (
        network_data_filled.psdf @ (network_data_filled.shift_angles[0, network_data_filled.phase_shift_mask])
        + network_data_filled.ptdf @ network_data_filled.nodal_injection[0]
    )
    loadflow_after = network_data.ptdf @ network_data.nodal_injection[0]
    assert np.allclose(loadflow_before, loadflow_after)

    # Relevant nodes, injection_nodes and from_nodes and to_nodes in ptdf the same
    assert np.allclose(
        network_data_filled.ptdf[:, network_data_filled.relevant_node_mask],
        network_data.ptdf[:, network_data.relevant_node_mask],
    )
    assert np.allclose(
        network_data_filled.ptdf[:, network_data_filled.from_nodes],
        network_data.ptdf[:, network_data.from_nodes],
    )
    assert np.allclose(
        network_data_filled.ptdf[:, network_data_filled.to_nodes],
        network_data.ptdf[:, network_data.to_nodes],
    )
    # For injection nodes we compare PST and Injection separately
    assert np.allclose(
        network_data_filled.ptdf[:, network_data_filled.injection_nodes],
        network_data.ptdf[:, network_data.injection_nodes[:-number_of_phase_shifters]],
    )
    assert np.allclose(
        network_data_filled.psdf,
        network_data.ptdf[:, network_data.injection_nodes[-number_of_phase_shifters:]],
    )

    # Slack column still zero
    assert network_data.ptdf[:, network_data.slack].sum() == 0

    # From and to Nodes in PTDF the same
    assert np.allclose(
        network_data_filled.ptdf[:, network_data_filled.relevant_node_mask],
        network_data.ptdf[:, network_data.relevant_node_mask],
    )

    # Nodal reporting stuff is the same  if you remove phaseshifters in front
    assert network_data.node_ids[number_of_phase_shifters:] == network_data_filled.node_ids
    assert network_data.node_names[number_of_phase_shifters:] == network_data_filled.node_names
    assert network_data.node_types[number_of_phase_shifters:] == network_data_filled.node_types

    # For the phaseshifters we want the branch info of the phaseshifter in the nodal report
    assert np.array_equal(
        np.array(network_data.node_names[:number_of_phase_shifters]),
        np.array(network_data_filled.branch_names)[network_data_filled.phase_shift_mask],
    )
    assert np.array_equal(
        np.array(network_data.node_ids[:number_of_phase_shifters]),
        np.array(network_data_filled.branch_ids)[network_data_filled.phase_shift_mask],
    )
    assert network_data.node_types[:number_of_phase_shifters] == (["PSTNode"] * number_of_phase_shifters)

    # The phaseshifters are assumed to be in the end of the injection array
    assert network_data.injection_ids[:-number_of_phase_shifters] == network_data_filled.injection_ids
    assert network_data.injection_names[:-number_of_phase_shifters] == network_data_filled.injection_names
    assert np.array_equal(
        network_data.mw_injections[:, :-number_of_phase_shifters],
        network_data_filled.mw_injections,
    )

    assert np.array_equal(
        np.array(network_data.injection_names[-number_of_phase_shifters:]),
        np.array(network_data_filled.branch_names)[network_data_filled.phase_shift_mask],
    )
    assert np.array_equal(
        np.array(network_data.injection_ids[-number_of_phase_shifters:]),
        np.array(network_data_filled.branch_ids)[network_data_filled.phase_shift_mask],
    )
    # TODO why the -1*
    assert (
        np.all(
            network_data.mw_injections[:, -number_of_phase_shifters:]
            == network_data_filled.shift_angles[:, network_data_filled.phase_shift_mask]
        )
        * -1
    )

    assert network_data.controllable_pst_node_mask is not None
    assert network_data.controllable_pst_node_mask.sum() == network_data_filled.controllable_phase_shift_mask.sum()
    assert not np.any(network_data.controllable_pst_node_mask[number_of_phase_shifters:])
    controllable_pst_idx = np.flatnonzero(network_data.controllable_pst_node_mask)
    controllable_pst_idx_2 = np.flatnonzero(
        network_data_filled.controllable_phase_shift_mask[network_data_filled.phase_shift_mask]
    )
    assert np.array_equal(controllable_pst_idx, controllable_pst_idx_2)

    assert all(network_data.node_types[i] == "PSTNode" for i in controllable_pst_idx)


def test_add_bus_b_columns_to_ptdf_adds_correct_columns(
    network_data_with_ptdf: NetworkData,
) -> None:
    assert network_data_with_ptdf.ptdf is not None
    assert network_data_with_ptdf.ptdf_is_extended is False
    network_data = deepcopy(network_data_with_ptdf)
    network_data = add_bus_b_columns_to_ptdf(network_data)

    num_relevant_buses = network_data_with_ptdf.relevant_node_mask.sum()
    assert num_relevant_buses != 0

    # Make sure the right amount of columns was appended
    assert network_data.ptdf.shape[1] == network_data_with_ptdf.ptdf.shape[1] + num_relevant_buses
    # Make sure no branches were added
    assert network_data.ptdf.shape[0] == network_data_with_ptdf.ptdf.shape[0]

    # Make sure the added columns are identical to the original columns
    added_columns = network_data.ptdf[:, -num_relevant_buses:]
    original_columns = network_data_with_ptdf.ptdf[:, network_data_with_ptdf.relevant_node_mask]
    assert np.allclose(added_columns, original_columns)

    assert network_data.ptdf_is_extended is True
    assert network_data.relevant_node_mask.shape == (network_data.ptdf.shape[1],)
    assert np.sum(network_data.relevant_node_mask) == num_relevant_buses
    assert len(network_data.relevant_node_mask) == network_data.ptdf.shape[1]
    assert len(network_data.node_ids) == network_data.ptdf.shape[1]
    assert len(network_data.node_names) == network_data.ptdf.shape[1]
    assert len(network_data.node_types) == network_data.ptdf.shape[1]


def test_add_bus_b_columns_to_ptdf_raises_error_when_extended_again(
    network_data_with_ptdf: NetworkData,
) -> None:
    assert network_data_with_ptdf.ptdf is not None
    assert network_data_with_ptdf.ptdf_is_extended is False
    network_data = deepcopy(network_data_with_ptdf)
    network_data = add_bus_b_columns_to_ptdf(network_data)
    with pytest.raises(AssertionError):
        add_bus_b_columns_to_ptdf(network_data)


def test_compute_branch_topology_info(network_data: NetworkData) -> None:
    network_data = compute_branch_topology_info(network_data)
    relevant_node_ids = np.flatnonzero(network_data.relevant_node_mask)
    for node_entry, node_id in enumerate(relevant_node_ids):
        branches_at_node = network_data.branches_at_nodes[node_entry]
        num_branches_per_node = network_data.num_branches_per_node[node_entry]
        branch_direction = network_data.branch_direction[node_entry]

        expected_from_branches = np.flatnonzero(network_data.from_nodes == node_id)
        assert np.allclose(expected_from_branches, branches_at_node[branch_direction])

        expected_to_branches = np.flatnonzero(network_data.to_nodes == node_id)
        assert np.allclose(expected_to_branches, branches_at_node[~branch_direction])

        amount_of_branches = expected_from_branches.size + expected_to_branches.size
        assert amount_of_branches == num_branches_per_node


def test_compute_injection_topology_info(network_data: NetworkData) -> None:
    network_data_with_injection = compute_injection_topology_info(network_data)
    assert network_data_with_injection.active_injections is not None
    assert network_data_with_injection.num_injections_per_node is not None
    assert network_data_with_injection.active_injections is not None
    relevant_node_ids = np.flatnonzero(network_data.relevant_node_mask)
    injection_idx_at_node = group_by_node(network_data.injection_nodes, relevant_node_ids)
    for result, expectation in zip(network_data_with_injection.injection_idx_at_nodes, injection_idx_at_node):
        assert np.array_equal(result, expectation)

    num_injections_per_nodes = get_num_elements_per_node(injection_idx_at_node)

    assert np.array_equal(network_data_with_injection.num_injections_per_node, num_injections_per_nodes)

    mw_injections_at_nodes = get_mw_injections_at_nodes(injection_idx_at_node, network_data.mw_injections)
    active_injections = identify_inactive_injections(mw_injections_at_nodes)
    for result, expectation in zip(network_data_with_injection.active_injections, active_injections):
        assert np.array_equal(result, expectation)


def test_reduce_branch_dimension(
    network_data: NetworkData,
) -> None:
    network_data = add_nodal_injections_to_network_data(network_data)
    network_data = compute_ptdf_if_not_given(network_data)
    network_data = compute_psdf_if_not_given(network_data)
    network_data = compute_bridging_branches(network_data)
    network_data = reduce_node_dimension(network_data)
    network_data = combine_phaseshift_and_injection(network_data)
    reduced_branches = get_relevant_branches(
        from_node=network_data.from_nodes,
        to_node=network_data.to_nodes,
        relevant_node_mask=network_data.relevant_node_mask,
        monitored_branch_mask=network_data.monitored_branch_mask,
        outaged_branch_mask=network_data.outaged_branch_mask,
        multi_outage_mask=network_data.multi_outage_branch_mask,
        busbar_outage_branch_mask=get_busbar_map_adjacent_branches(network_data),
        controllable_phase_shift_mask=network_data.controllable_phase_shift_mask,
    )

    network_data_reduced = reduce_branch_dimension(network_data)
    assert np.array_equal(network_data_reduced.ptdf, network_data.ptdf[reduced_branches])
    assert np.array_equal(network_data_reduced.psdf, network_data.psdf[reduced_branches])
    assert np.array_equal(
        np.array(network_data_reduced.branch_ids),
        np.array(network_data.branch_ids)[reduced_branches],
    )
    assert np.array_equal(
        np.array(network_data_reduced.branch_names),
        np.array(network_data.branch_names)[reduced_branches],
    )
    assert np.array_equal(
        np.array(network_data_reduced.branch_types),
        np.array(network_data.branch_types)[reduced_branches],
    )
    assert network_data_reduced.branch_loading_constraints == [
        network_data.branch_loading_constraints[i] for i in reduced_branches
    ]
    assert np.array_equal(
        network_data_reduced.outaged_branch_mask,
        network_data.outaged_branch_mask[reduced_branches],
    )
    assert np.array_equal(
        network_data_reduced.disconnectable_branch_mask,
        network_data.disconnectable_branch_mask[reduced_branches],
    )
    assert np.array_equal(
        network_data_reduced.ac_dc_mismatch,
        network_data.ac_dc_mismatch[:, reduced_branches],
    )
    assert np.array_equal(
        network_data_reduced.max_mw_flows,
        network_data.max_mw_flows[:, reduced_branches],
    )
    assert np.array_equal(
        network_data_reduced.from_nodes,
        network_data.from_nodes[reduced_branches],
    )
    assert np.array_equal(network_data_reduced.to_nodes, network_data.to_nodes[reduced_branches])
    assert np.array_equal(
        network_data_reduced.susceptances,
        network_data.susceptances[reduced_branches],
    )
    assert np.array_equal(
        network_data_reduced.bridging_branch_mask,
        network_data.bridging_branch_mask[reduced_branches],
    )
    assert np.array_equal(
        network_data_reduced.multi_outage_branch_mask,
        network_data.multi_outage_branch_mask[:, reduced_branches],
    )
    assert np.array_equal(
        network_data_reduced.controllable_phase_shift_mask,
        network_data.controllable_phase_shift_mask[reduced_branches],
    )


def test_reduce_branch_dimension_after_topology_info(
    network_data_filled: NetworkData,
) -> None:
    network_data = compute_branch_topology_info(network_data_filled)
    with pytest.raises(AssertionError):
        reduce_branch_dimension(network_data)


def test_filter_disconnectable_branches_nminus2(
    network_data_filled: NetworkData,
) -> None:
    network_data_new = filter_disconnectable_branches_nminus2(network_data_filled)
    assert network_data_new.disconnectable_branch_mask.shape == network_data_filled.disconnectable_branch_mask.shape
    assert np.sum(network_data_new.disconnectable_branch_mask) <= np.sum(network_data_filled.disconnectable_branch_mask)
    assert np.all(network_data_new.disconnectable_branch_mask <= network_data_filled.disconnectable_branch_mask)

    disc_branch = np.flatnonzero(network_data_new.disconnectable_branch_mask)
    outage_branch = np.flatnonzero(network_data_new.outaged_branch_mask)
    assert len(disc_branch) > 0
    mask = find_n_minus_2_safe_branches(
        from_node=network_data_new.from_nodes,
        to_node=network_data_new.to_nodes,
        number_of_branches=len(network_data_new.branch_ids),
        number_of_nodes=len(network_data_new.node_ids),
        cases_to_check=disc_branch,
        outage_cases=outage_branch,
    )

    assert np.all(mask)
    network_data_with_deprecated_parameter = filter_disconnectable_branches_nminus2(network_data_filled, n_processes=2)
    assert np.array_equal(
        network_data_new.disconnectable_branch_mask,
        network_data_with_deprecated_parameter.disconnectable_branch_mask,
    )


def test_compute_electrical_actions(network_data_filled: NetworkData) -> None:
    network_data = filter_relevant_nodes_branch_count(network_data_filled)
    network_data = compute_branch_topology_info(network_data)
    network_data = filter_inactive_injections(network_data)
    network_data = compute_injection_topology_info(network_data)
    network_data = simplify_asset_topology(network_data)
    network_data = compute_separation_set_for_stations(network_data)
    network_data = compute_electrical_actions(network_data)
    network_data = enumerate_station_realisations(network_data)
    network_data = compute_injection_actions(network_data)

    assert network_data.branch_action_set is not None
    assert len(network_data.branch_action_set) == sum(network_data.relevant_node_mask)
    assert network_data.injection_action_set is not None
    assert len(network_data.injection_action_set) == sum(network_data.relevant_node_mask)
    assert network_data.branch_action_set_switching_distance is not None
    assert len(network_data.branch_action_set_switching_distance) == sum(network_data.relevant_node_mask)
    assert network_data.realised_stations is not None
    assert len(network_data.realised_stations) == sum(network_data.relevant_node_mask)
    for sub, (inj_set, branch_set, sw_dist) in enumerate(
        zip(
            network_data.injection_action_set,
            network_data.branch_action_set,
            network_data.branch_action_set_switching_distance,
        )
    ):
        assert inj_set.shape[0] == branch_set.shape[0]
        assert sw_dist.shape[0] == branch_set.shape[0]
        assert inj_set.shape[1] == network_data.num_injections_per_node[sub]
        assert len(network_data.realised_stations[sub]) == branch_set.shape[0]
        assert branch_set.shape[1] == network_data.num_branches_per_node[sub]
        assert inj_set.ndim == 2
        assert sw_dist.ndim == 1
        assert branch_set.ndim == 2


def test_enumerate_station_realisations(
    oberrhein_network_data_filled: NetworkData,
) -> None:
    network_data = filter_relevant_nodes_branch_count(oberrhein_network_data_filled)
    network_data = compute_branch_topology_info(network_data)
    network_data = filter_inactive_injections(network_data)
    network_data = compute_injection_topology_info(network_data)
    network_data = simplify_asset_topology(network_data)
    network_data = compute_separation_set_for_stations(network_data)
    network_data = compute_electrical_actions(network_data)
    network_data = enumerate_station_realisations(network_data)
    assert network_data.realised_stations is not None
    assert len(network_data.realised_stations) == network_data.relevant_node_mask.sum()

    for stations, br_act in zip(network_data.realised_stations, network_data.branch_action_set, strict=True):
        assert br_act.shape[0] == len(stations)
        for station in stations:
            RuntimeBusGroup.model_validate(station)


def test_enumerate_station_realisations_no_coupler(
    network_data_filled: NetworkData,
) -> None:
    assert network_data_filled.asset_topology is not None
    runtime_stations = [
        station.model_copy(update={"couplers": []}) for station in network_data_filled.asset_topology.bus_groups
    ]
    network_data = replace(
        network_data_filled,
        asset_topology=RuntimeAssetTopology(
            bus_groups=runtime_stations,
            circuit_groups=network_data_filled.asset_topology.circuit_groups,
        ),
    )
    network_data = filter_relevant_nodes_branch_count(network_data)
    network_data = compute_branch_topology_info(network_data)
    network_data = filter_inactive_injections(network_data)
    network_data = compute_injection_topology_info(network_data)
    network_data = simplify_asset_topology(network_data)

    assert network_data.simplified_asset_topology is not None
    assert len(network_data.simplified_asset_topology.bus_groups) == int(network_data.relevant_node_mask.sum())
    for station in network_data.simplified_asset_topology.bus_groups:
        assert len(station.couplers) == 0
        RuntimeBusGroup.model_validate(station)


def test_simplify_asset_topology(
    network_data_filled: NetworkData,
) -> None:
    network_data = compute_branch_topology_info(network_data_filled)
    network_data = compute_injection_topology_info(network_data)
    network_data = simplify_asset_topology(network_data)
    assert network_data.simplified_asset_topology is not None
    simplified_stations = network_data.simplified_asset_topology.bus_groups
    assert len(simplified_stations) == network_data.relevant_node_mask.sum()
    for rel_node_index, (rel_node_id, station) in enumerate(
        zip(network_data.relevant_nodes, simplified_stations, strict=True)
    ):
        # A powsybl station is a voltage level; the relevant node is one of its electrical buses
        assert network_data.node_ids[rel_node_id] in {busbar.bus_branch_bus_id for busbar in station.busbars}
        RuntimeBusGroup.model_validate(station)
        branch_ids = [network_data.branch_ids[i] for i in network_data.branches_at_nodes[rel_node_index]]
        inj_ids = [network_data.injection_ids[i] for i in network_data.injection_idx_at_nodes[rel_node_index]]
        asset_ids = [
            *(asset_connection.asset.grid_model_id for asset_connection in station.branch_connections),
            *(asset_connection.asset.grid_model_id for asset_connection in station.injection_connections),
        ]
        assert branch_ids == asset_ids[: len(branch_ids)]
        assert inj_ids == asset_ids[len(branch_ids) :]


def test_simplify_asset_topology_projects_runtime_station_to_local_assets(network_data_filled: NetworkData) -> None:
    """Verify that simplification drops station-local assets outside the relevant node slice."""
    network_data = compute_branch_topology_info(network_data_filled)
    network_data = compute_injection_topology_info(network_data)
    assert network_data.asset_topology is not None

    branch_ids_local = [network_data.branch_ids[i] for i in network_data.branches_at_nodes[0]]
    injection_ids_local = [network_data.injection_ids[i] for i in network_data.injection_idx_at_nodes[0]]
    extra_branch_id = next(branch_id for branch_id in network_data.branch_ids if branch_id not in branch_ids_local)
    base_station = network_data.asset_topology.bus_groups[0]
    projected_station = base_station.model_copy(
        update={
            "branch_connections": [
                *base_station.branch_connections,
                RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id=extra_branch_id, in_service=True)),
            ],
            "branch_switching_table": np.c_[
                base_station.branch_switching_table, np.zeros((len(base_station.busbars), 1), dtype=bool)
            ],
            "branch_connectivity": np.c_[
                base_station.branch_connectivity, np.ones((len(base_station.busbars), 1), dtype=bool)
            ],
        }
    )
    network_data = replace(
        network_data,
        asset_topology=RuntimeAssetTopology(
            bus_groups=[projected_station, *network_data.asset_topology.bus_groups[1:]],
            circuit_groups=network_data.asset_topology.circuit_groups,
        ),
    )

    network_data = simplify_asset_topology(network_data)

    assert network_data.simplified_asset_topology is not None
    simplified_station = network_data.simplified_asset_topology.bus_groups[0]
    simplified_branch_ids = [connection.asset.grid_model_id for connection in simplified_station.branch_connections]
    simplified_injection_ids = [connection.asset.grid_model_id for connection in simplified_station.injection_connections]
    assert simplified_branch_ids == branch_ids_local
    assert simplified_injection_ids == injection_ids_local


def test_simplify_asset_topology_drops_pst_side_bus_group_outside_local_node_slice(
    network_data_filled: NetworkData,
) -> None:
    station = RuntimeBusGroup(
        bus_group_id="node_0",
        busbars=[
            RuntimeBusbar(grid_model_id="busbar1", int_id=1, bus_branch_bus_id="node_0"),
            RuntimeBusbar(grid_model_id="busbar2", int_id=2, bus_branch_bus_id="node_0"),
            RuntimeBusbar(grid_model_id="busbar3", int_id=3, bus_branch_bus_id="node_1"),
        ],
        couplers=[
            RuntimeBusbarCoupler(
                grid_model_id="coupler_1_2",
                coupler_type="BREAKER",
                busbar_from_id=1,
                busbar_to_id=2,
                open=False,
            ),
            RuntimeBusbarCoupler(
                grid_model_id="coupler_2_3",
                coupler_type="BREAKER",
                busbar_from_id=2,
                busbar_to_id=3,
                open=True,
            ),
        ],
        branch_connections=[
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="line_local", in_service=True)),
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="pst", in_service=True)),
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="pst", in_service=True)),
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="L7", in_service=True)),
        ],
        injection_connections=[],
        branch_switching_table=np.array(
            [
                [True, False, False, False],
                [False, True, False, False],
                [False, False, True, True],
            ],
            dtype=bool,
        ),
        injection_switching_table=np.zeros((3, 0), dtype=bool),
        branch_connectivity=np.array(
            [
                [True, False, False, False],
                [False, True, False, False],
                [False, False, True, True],
            ],
            dtype=bool,
        ),
        injection_connectivity=np.zeros((3, 0), dtype=bool),
    )
    network_data = replace(
        network_data_filled,
        node_ids=["node_0", "node_1"],
        relevant_node_mask=np.array([True, False]),
        branch_ids=["line_local", "pst", "L7"],
        injection_ids=[],
        branches_at_nodes=[np.array([0, 1], dtype=int)],
        injection_idx_at_nodes=[np.array([], dtype=int)],
        controllable_phase_shift_mask=np.array([False, True, False]),
        asset_topology=RuntimeAssetTopology(bus_groups=[station]),
    )

    network_data = simplify_asset_topology(network_data)

    assert network_data.simplified_asset_topology is not None
    simplified_station = network_data.simplified_asset_topology.bus_groups[0]
    assert [busbar.grid_model_id for busbar in simplified_station.busbars] == ["busbar1", "busbar2"]
    assert [connection.asset.grid_model_id for connection in simplified_station.branch_connections] == ["line_local", "pst"]


def test_project_station_to_local_assets_deduplicates_connectivity_only_duplicate_branch_ends() -> None:
    station = RuntimeBusGroup(
        bus_group_id="node_0",
        busbars=[
            RuntimeBusbar(grid_model_id="busbar1", int_id=1, bus_branch_bus_id="node_0"),
            RuntimeBusbar(grid_model_id="busbar2", int_id=2, bus_branch_bus_id="node_0"),
            RuntimeBusbar(grid_model_id="busbar3", int_id=3, bus_branch_bus_id="node_1"),
        ],
        couplers=[
            RuntimeBusbarCoupler(
                grid_model_id="coupler_1_2",
                coupler_type="BREAKER",
                busbar_from_id=1,
                busbar_to_id=2,
                open=False,
            ),
            RuntimeBusbarCoupler(
                grid_model_id="coupler_2_3",
                coupler_type="BREAKER",
                busbar_from_id=2,
                busbar_to_id=3,
                open=True,
            ),
        ],
        branch_connections=[
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="line_local", in_service=True)),
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="pst", in_service=True)),
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="pst", in_service=True)),
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="L7", in_service=True)),
        ],
        injection_connections=[],
        branch_switching_table=np.array(
            [
                [True, False, False, False],
                [False, True, False, False],
                [False, False, True, True],
            ],
            dtype=bool,
        ),
        injection_switching_table=np.zeros((3, 0), dtype=bool),
        branch_connectivity=np.array(
            [
                [True, False, False, False],
                [False, True, False, False],
                [False, False, True, True],
            ],
            dtype=bool,
        ),
        injection_connectivity=np.zeros((3, 0), dtype=bool),
    )

    projected_station = _project_station_to_local_assets(
        station=station,
        branch_ids=["line_local", "pst"],
        injection_ids=[],
        node_id="node_0",
    )

    assert [busbar.grid_model_id for busbar in projected_station.busbars] == ["busbar1", "busbar2"]
    assert [connection.asset.grid_model_id for connection in projected_station.branch_connections] == ["line_local", "pst"]
    assert projected_station.branch_switching_table.astype(int).tolist() == [[1, 0], [0, 1]]


def test_simplify_bb_outage_asset_topology_prunes_fused_busbar_outage_ids(
    network_data_filled: NetworkData,
) -> None:
    station = build_runtime_bus_group(
        grid_model_id="station_1",
        busbars=[
            RuntimeBusbar(grid_model_id="busbar1", int_id=1, bus_branch_bus_id="station_1"),
            RuntimeBusbar(grid_model_id="busbar2", int_id=2, bus_branch_bus_id="station_1"),
            RuntimeBusbar(grid_model_id="busbar3", int_id=3, bus_branch_bus_id="station_1"),
        ],
        couplers=[
            RuntimeBusbarCoupler(
                grid_model_id="disc_1_2",
                coupler_type="DISCONNECTOR",
                busbar_from_id=1,
                busbar_to_id=2,
                open=False,
            ),
            RuntimeBusbarCoupler(
                grid_model_id="breaker_2_3",
                coupler_type="BREAKER",
                busbar_from_id=2,
                busbar_to_id=3,
                open=False,
            ),
        ],
        branch_assets=[
            RuntimeBranchAsset(grid_model_id="line1", asset_type="LINE"),
            RuntimeBranchAsset(grid_model_id="line2", asset_type="LINE"),
            RuntimeBranchAsset(grid_model_id="line3", asset_type="LINE"),
        ],
        injection_assets=[],
        branch_switching_table=np.array(
            [
                [True, False, False],
                [False, True, False],
                [False, False, True],
            ]
        ),
        injection_switching_table=np.zeros((3, 0), dtype=bool),
        branch_connectivity=np.array(
            [
                [True, True, False],
                [True, True, True],
                [False, True, True],
            ]
        ),
        injection_connectivity=np.zeros((3, 0), dtype=bool),
    )
    network_data = replace(
        network_data_filled,
        node_ids=["station_1"],
        relevant_node_mask=np.array([True]),
        branch_ids=["line1", "line2", "line3"],
        injection_ids=[],
        branches_at_nodes=[np.array([0, 1, 2], dtype=int)],
        injection_idx_at_nodes=[np.array([], dtype=int)],
        asset_topology=RuntimeAssetTopology(bus_groups=[station]),
        busbar_outage_map={"station_1": ["busbar1", "busbar2", "busbar3"]},
    )

    network_data = simplify_asset_topology_for_bb_outages(network_data)

    assert network_data.busbar_outage_map == {"station_1": ["busbar1", "busbar3"]}
    assert network_data.simplified_bb_outage_topology is not None
    assert [busbar.grid_model_id for busbar in network_data.simplified_bb_outage_topology.bus_groups[0].busbars] == [
        "busbar1",
        "busbar3",
    ]


def test_compute_separation_set_for_stations_handles_no_rel_stations(
    network_data_filled: NetworkData,
) -> None:
    station = RuntimeBusGroup(
        bus_group_id="node_0",
        busbars=[
            RuntimeBusbar(grid_model_id="busbar1", int_id=1, bus_branch_bus_id="node_0", in_service=True),
            RuntimeBusbar(grid_model_id="busbar2", int_id=2, bus_branch_bus_id="node_0", in_service=False),
        ],
        couplers=[],
        branch_connections=[
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id="pst", in_service=True)),
        ],
        injection_connections=[],
        branch_switching_table=np.array(
            [
                [True],
                [False],
            ],
            dtype=bool,
        ),
        injection_switching_table=np.zeros((2, 0), dtype=bool),
        branch_connectivity=np.array(
            [
                [True],
                [False],
            ],
            dtype=bool,
        ),
        injection_connectivity=np.zeros((2, 0), dtype=bool),
    )
    network_data = replace(
        network_data_filled,
        node_ids=["node_0"],
        relevant_node_mask=np.array([True]),
        branch_ids=["pst"],
        injection_ids=[],
        branches_at_nodes=[np.array([0], dtype=int)],
        injection_idx_at_nodes=[np.array([], dtype=int)],
        controllable_phase_shift_mask=np.array([True]),
        cross_coupler_limits=np.array([1.0], dtype=float),
        asset_topology=RuntimeAssetTopology(bus_groups=[station]),
    )

    network_data = simplify_asset_topology(network_data)

    assert network_data.simplified_asset_topology is not None
    assert len(network_data.simplified_asset_topology.bus_groups) == 0
    network_data = compute_separation_set_for_stations(network_data)

    assert network_data.separation_sets_info is not None
    assert len(network_data.separation_sets_info) == 0


def test_complex_grid_be_ch_tie_line_stays_in_simplified_station_topology(tmp_path: Path) -> None:
    tie_line_id = "Dangling_outbound + Dangling_ch_inbound"

    with structlog.testing.capture_logs() as cap_logs:
        network_data = complex_grid_battery_hvdc_svc_3w_trafo_data_folder(
            tmp_path,
            linear_pst=np.array([False, False, False]),
        )

    assert tie_line_id in network_data.branch_ids

    monitored_branch_ids = [
        branch_id
        for branch_id, is_monitored in zip(network_data.branch_ids, network_data.monitored_branch_mask, strict=True)
        if is_monitored
    ]
    assert tie_line_id in monitored_branch_ids

    relevant_node_ids = [network_data.node_ids[i] for i in network_data.relevant_nodes]
    assert "VL_3W_HV_0" in relevant_node_ids

    assert network_data.simplified_asset_topology is not None
    hv_station = network_data.simplified_asset_topology.bus_groups[relevant_node_ids.index("VL_3W_HV_0")]
    hv_station_asset_ids = [asset.grid_model_id for asset in hv_station.assets]
    assert tie_line_id in hv_station_asset_ids

    assert not any(
        entry.get("event", "").startswith("Station VL_3W_HV_a/VL_3W_HV could not be simplified")
        and tie_line_id in entry.get("event", "")
        for entry in cap_logs
    )


def test_exclude_bridges_from_outage_masks(
    network_data_filled: NetworkData,
) -> None:
    network_data = exclude_bridges_from_outage_masks(network_data_filled)
    assert np.array_equal(
        network_data.outaged_branch_mask,
        network_data_filled.outaged_branch_mask & ~network_data_filled.bridging_branch_mask,
    )
    # Only the 3W transformer meshes into the grid. The NL three-winding transformers feed radial
    # stations, so every one of their legs is a bridge and their groups are emptied and dropped.
    assert list(network_data.multi_outage_ids) == ["3W"]
    assert np.array_equal(
        network_data.multi_outage_branch_mask,
        (network_data_filled.multi_outage_branch_mask & ~network_data_filled.bridging_branch_mask)[[0]],
    )


def test_exclude_bridges_drops_an_imported_group_containing_a_bridge(
    network_data_filled: NetworkData,
) -> None:
    """An imported group is computed as declared or not at all - never silently weakened."""
    bridge = int(np.flatnonzero(network_data_filled.bridging_branch_mask)[0])
    non_bridge = int(np.flatnonzero(~network_data_filled.bridging_branch_mask)[0])
    group = np.zeros((1, network_data_filled.multi_outage_branch_mask.shape[1]), dtype=bool)
    group[0, [bridge, non_bridge]] = True
    network_data_filled = replace(
        network_data_filled,
        multi_outage_branch_mask=np.concatenate([network_data_filled.multi_outage_branch_mask, group], axis=0),
        multi_outage_ids=[*network_data_filled.multi_outage_ids, "IMPORTED_WITH_BRIDGE"],
        multi_outage_names=[*network_data_filled.multi_outage_names, "imported group"],
        multi_outage_types=[*network_data_filled.multi_outage_types, "CONTINGENCY"],
    )

    network_data = exclude_bridges_from_outage_masks(network_data_filled)

    assert "IMPORTED_WITH_BRIDGE" not in list(network_data.multi_outage_ids)
    # The meshed trafo3w group is kept and repaired instead of dropped; the radial NL ones lose every leg.
    assert list(network_data.multi_outage_ids) == ["3W"]


def test_exclude_bridges_keeps_a_synthesised_group_by_sparing_a_branch(
    network_data_filled: NetworkData,
) -> None:
    """A trafo3w group isolates its own star node, so it is repaired rather than dropped."""
    network_data = exclude_bridges_from_outage_masks(network_data_filled)

    # 3W is the complex grid's only trafo3w whose legs are not bridges themselves
    assert list(network_data.multi_outage_ids) == ["3W"]
    spared = network_data.multi_outage_spared_branch_mask
    assert spared is not None
    # Exactly one leg is spared, and it is one of the group's own branches.
    assert np.all(np.sum(spared, axis=1) == 1)
    assert not np.any(spared & ~network_data.multi_outage_branch_mask)


def test_trafo3w_multi_outage_keeps_one_leg_connected_to_the_star_node(
    network_data_filled: NetworkData,
) -> None:
    """A three-winding transformer is computed as a two-leg outage, not dropped and not weakened.

    Its three legs are the only branches touching the star node, so outaging the group as declared
    always islands that node and the MODF denominator is singular for every topology. Sparing one
    leg is what makes the other two computable, and which leg follows from the graph.
    """
    network_data = exclude_bridges_from_outage_masks(network_data_filled)

    trafo3w_groups = [index for index, type_ in enumerate(network_data.multi_outage_types) if type_ == "trafo3w"]
    assert trafo3w_groups, "fixture no longer contains a trafo3w multi-outage"

    for group_index in trafo3w_groups:
        declared = network_data.multi_outage_branch_mask[group_index]
        spared = network_data.multi_outage_spared_branch_mask[group_index]
        legs = np.flatnonzero(declared)
        assert legs.size == 3

        # The star node is the one node all three legs have in common.
        star_nodes = set.intersection(
            *({int(network_data.from_nodes[leg]), int(network_data.to_nodes[leg])} for leg in legs)
        )
        assert len(star_nodes) == 1
        star_node = star_nodes.pop()
        touching_star_node = np.flatnonzero((network_data.from_nodes == star_node) | (network_data.to_nodes == star_node))
        assert np.array_equal(touching_star_node, legs)

        # Exactly one leg is spared, so the star node keeps exactly one path to the rest of the grid.
        assert np.sum(spared) == 1
        assert np.all(spared <= declared)

        computed = declared & ~spared
        assert not find_islanding_branch_groups(
            network_data.from_nodes,
            network_data.to_nodes,
            len(network_data.node_ids),
            computed[np.newaxis, :],
        )[0]

    # The spared legs are the only difference between what was declared and what will be computed.
    # (The radial NL trafo3w groups consist of bridges only and are dropped, leaving the meshed 3W.)
    assert list(network_data.multi_outage_ids) == ["3W"]
    assert np.array_equal(
        network_data.multi_outage_branch_mask,
        network_data_filled.multi_outage_branch_mask[[0]],
    )


def test_convert_multi_outages(network_data_filled: NetworkData) -> None:
    # Which branches have to stay in service is decided in exclude_bridges_from_outage_masks, on the
    # unreduced network; convert_multi_outages only applies that decision.
    network_data_excluded = exclude_bridges_from_outage_masks(network_data_filled)
    network_data = convert_multi_outages(network_data_excluded)
    assert network_data.multi_outage_branch_mask.shape == network_data_excluded.multi_outage_branch_mask.shape
    assert np.sum(network_data.multi_outage_branch_mask) == np.sum(network_data_excluded.multi_outage_branch_mask)

    # The complex grid only has trafo3w groups, which island their star node and therefore each
    # need exactly one leg spared.
    assert np.all(np.sum(network_data.multi_outage_spared_branch_mask, axis=1) == 1)

    index = 0
    for branch_indices in network_data.split_multi_outage_branches:
        assert not np.any(branch_indices == -1)
        for outage in branch_indices:
            assert np.all(network_data.multi_outage_branch_mask[index, outage])
            # The group is still declared in full; only the spared branches are left uncomputed.
            assert np.sum(network_data.multi_outage_branch_mask[index]) == outage.shape[0] + np.sum(
                network_data.multi_outage_spared_branch_mask[index]
            )
            index += 1


def test_filter_inactive_injections(network_data_filled: NetworkData) -> None:
    network_data = filter_inactive_injections(network_data_filled)
    assert np.all(np.any(np.abs(network_data.mw_injections) > 0, axis=0))

    n_inj = network_data.mw_injections.shape[1]
    assert n_inj == len(network_data.injection_ids)
    assert n_inj == len(network_data.injection_names)
    assert n_inj == len(network_data.injection_types)
    assert n_inj == len(network_data.outaged_injection_mask)
    assert n_inj <= len(network_data_filled.injection_ids)


def test_multi_outage_batches_are_uniform_rejects_padded_batches() -> None:
    """The batch contract is what `Int[Array, " _ _"]` cannot express, so it is asserted instead."""
    # One batch per group size, ascending, no padding: the shape convert_multi_outages must produce.
    _assert_multi_outage_batches_are_uniform((np.array([[0, 1], [2, 3]]), np.array([[0, 1, 2]])), n_branch=4)

    # A batch whose groups outage different numbers of branches gets padded with -1 by
    # convert_boolean_mask_to_index_array, which would silently enlarge the MODF solve.
    with pytest.raises(AssertionError, match="padding or out-of-range"):
        _assert_multi_outage_batches_are_uniform((np.array([[0, 1], [2, -1]]),), n_branch=4)

    # Batches out of order, or two batches of the same width, mean the split lost its meaning.
    with pytest.raises(AssertionError, match="strictly increasing widths"):
        _assert_multi_outage_batches_are_uniform((np.array([[0, 1, 2]]), np.array([[0, 1]])), n_branch=4)
    with pytest.raises(AssertionError, match="strictly increasing widths"):
        _assert_multi_outage_batches_are_uniform((np.array([[0, 1]]), np.array([[2, 3]])), n_branch=4)

    # An index that is not a branch is a bug, not padding.
    with pytest.raises(AssertionError, match="padding or out-of-range"):
        _assert_multi_outage_batches_are_uniform((np.array([[0, 9]]),), n_branch=4)


def test_multi_outage_batches_of_different_widths_reach_the_solver(_data_folder: Path) -> None:
    """Two group sizes must survive the whole pipeline, including the BSDF/LODF action filter.

    Every fixture otherwise yields a single batch, so the ragged path - the reason both axes are
    bound per batch rather than across them - would go untested.
    """
    backend = PowsyblBackend(DirFileSystem(str(_data_folder)))
    network_data = extract_network_data_from_interface(backend)
    # The trafo3w groups end up two branches wide; add a three-branch group of non-bridging
    # branches so the split produces two batches of different widths.
    bridging = compute_bridging_branches(network_data).bridging_branch_mask
    candidates = np.flatnonzero(network_data.outaged_branch_mask & ~bridging)
    group = np.zeros((1, network_data.multi_outage_branch_mask.shape[1]), dtype=bool)
    group[0, candidates[[0, 5, 10]]] = True
    network_data = replace(
        network_data,
        multi_outage_branch_mask=np.concatenate([network_data.multi_outage_branch_mask, group], axis=0),
        multi_outage_ids=[*network_data.multi_outage_ids, "SYNTH_TRIPLE"],
        multi_outage_names=[*network_data.multi_outage_names, "three lines"],
        multi_outage_types=[*network_data.multi_outage_types, "CONTINGENCY"],
    )

    # Patch function preprocess with a version of extract_network_data_from_interface that returns our modified network_data.
    preprocess_module = importlib.import_module("toop_engine_dc_solver.preprocess.preprocess")
    with patch.object(preprocess_module, "extract_network_data_from_interface", lambda _: network_data):
        result = preprocess_module.preprocess(backend, parameters=PreprocessParameters(preprocess_bb_outages=False))

    assert [batch.shape[1] for batch in result.split_multi_outage_branches] == [2, 3]
    assert "SYNTH_TRIPLE" in list(result.multi_outage_ids)
    # The action set must survive a second group size, which is what the BSDF/LODF filter sees.
    assert any(actions.shape[0] > 1 for actions in result.branch_action_set)


def test_convert_multi_outages_no_outages(network_data_filled: NetworkData) -> None:
    # An all-false mask and a mask with no rows at all both mean "nothing to compute".
    network_data = replace(
        network_data_filled,
        multi_outage_branch_mask=np.zeros_like(network_data_filled.multi_outage_branch_mask),
    )
    assert network_data.split_multi_outage_branches is None

    network_data = convert_multi_outages(network_data)
    assert network_data.split_multi_outage_branches == ()

    network_data = replace(
        network_data_filled,
        multi_outage_branch_mask=np.zeros((0, network_data_filled.multi_outage_branch_mask.shape[1]), dtype=bool),
        multi_outage_ids=[],
        multi_outage_names=[],
        multi_outage_types=[],
    )
    assert network_data.split_multi_outage_branches is None

    network_data = convert_multi_outages(network_data)
    assert network_data.split_multi_outage_branches == ()

    # A populated mask yields one batch per distinct number of outaged branches.
    network_data = convert_multi_outages(network_data_filled)
    assert len(network_data.split_multi_outage_branches) == 1
    assert network_data.split_multi_outage_branches[0].size > 0


def test_process_injection_outages(network_data: NetworkData) -> None:
    np.random.seed(1)
    network_data = replace(
        network_data,
        outaged_injection_mask=np.random.randint(0, 2, network_data.mw_injections.shape[1]).astype(bool),
    )
    network_data = compute_injection_topology_info(network_data)

    n_inj_out_rel = np.sum(
        network_data.relevant_node_mask[network_data.injection_nodes[network_data.outaged_injection_mask]]
    )
    n_inj_out_nonrel = np.sum(
        ~network_data.relevant_node_mask[network_data.injection_nodes[network_data.outaged_injection_mask]]
    )

    assert n_inj_out_rel + n_inj_out_nonrel == np.sum(network_data.outaged_injection_mask)

    network_data_new = process_injection_outages(network_data)
    assert network_data_new.nonrel_io_deltap.shape == (
        network_data.mw_injections.shape[0],  # n_timestep
        n_inj_out_nonrel,
    )
    assert network_data_new.nonrel_io_node.shape == (n_inj_out_nonrel,)
    assert network_data_new.nonrel_io_global_inj_index.shape == (n_inj_out_nonrel,)
    assert network_data_new.rel_io_local_inj_index.shape == (n_inj_out_rel,)
    assert network_data_new.rel_io_sub.shape == (n_inj_out_rel,)
    assert network_data_new.rel_io_global_inj_index.shape == (n_inj_out_rel,)

    for sub, idx in zip(network_data_new.rel_io_sub, network_data_new.rel_io_local_inj_index):
        local_inj = network_data_new.injection_idx_at_nodes[sub]
        assert idx < len(local_inj)
        assert network_data.outaged_injection_mask[local_inj[idx]]


def test_filter_relevant_nodes_branch_count(network_data: NetworkData) -> None:
    old_relevant_nodes = network_data.relevant_node_mask
    old_indices = np.flatnonzero(old_relevant_nodes)
    old_cross_coupler_limits = {
        network_data.node_ids[old_indices[i]]: limit for (i, limit) in enumerate(network_data.cross_coupler_limits)
    }

    network_data = compute_bridging_branches(network_data)
    network_data = filter_relevant_nodes_branch_count(network_data)
    assert np.all(old_relevant_nodes[network_data.relevant_node_mask])
    for node_id in np.flatnonzero(network_data.relevant_node_mask):
        assert np.sum(network_data.from_nodes == node_id) + np.sum(network_data.to_nodes == node_id) >= 4

    new_indices = np.flatnonzero(network_data.relevant_node_mask)
    new_cross_coupler_limits = {
        network_data.node_ids[new_indices[i]]: limit for (i, limit) in enumerate(network_data.cross_coupler_limits)
    }

    for key in new_cross_coupler_limits.keys():
        assert old_cross_coupler_limits[key] == new_cross_coupler_limits[key]


def test_filter_relevant_nodes_no_asset_station(network_data: NetworkData) -> None:
    # Remove a few stations from the asset topology
    trimmed_stations = network_data.asset_topology.bus_groups[:2] if network_data.asset_topology is not None else []
    network_data = replace(
        network_data,
        asset_topology=RuntimeAssetTopology(
            bus_groups=trimmed_stations,
            circuit_groups=network_data.asset_topology.circuit_groups if network_data.asset_topology is not None else None,
        ),
    )
    # Compute the relevant nodes based on the new asset topology
    network_data = filter_relevant_nodes_no_asset_station(network_data)
    assert network_data.relevant_node_mask.sum() == 2  # Only the first two nodes should remain relevant


def test_filter_relevant_split_asset_stations(network_data: NetworkData) -> None:
    """Verify that trivial runtime splits remain relevant after filtering."""
    # Some complex grid stations are split already, so the reference is the grid without the test station
    baseline = _filter_split_with_first_station(network_data, None)
    split_station = _two_busbar_station(
        network_data,
        branch_switching_table=np.array([[True, False], [False, True]], dtype=bool),
        injection_switching_table=np.array([[False, False], [True, False]], dtype=bool),
    )

    filtered_network_data = _filter_split_with_first_station(network_data, split_station)

    assert np.array_equal(filtered_network_data.relevant_node_mask, baseline.relevant_node_mask)


def test_filter_relevant_materially_split_asset_stations(network_data: NetworkData) -> None:
    """Verify that non-trivial runtime splits are still removed from the relevant mask."""
    baseline = _filter_split_with_first_station(network_data, None)
    assert baseline.relevant_node_mask[0]
    assert baseline.relevant_node_mask[1]
    split_station = _two_busbar_station(
        network_data,
        branch_switching_table=np.array([[True, False], [False, True]], dtype=bool),
        injection_switching_table=np.array([[True, False], [False, True]], dtype=bool),
    )

    filtered_network_data = _filter_split_with_first_station(network_data, split_station)

    assert filtered_network_data.relevant_node_mask.sum() == baseline.relevant_node_mask.sum() - 2
    assert not filtered_network_data.relevant_node_mask[0]
    assert not filtered_network_data.relevant_node_mask[1]


def test_filter_relevant_split_asset_stations_keeps_pst_connected_bus_groups(network_data: NetworkData) -> None:
    """Verify that PST-linked runtime bus groups do not count as a station split."""
    assert network_data.asset_topology is not None
    controllable_phase_shift_mask = np.zeros_like(network_data.controllable_phase_shift_mask, dtype=bool)
    controllable_phase_shift_mask[0] = True
    network_data = replace(network_data, controllable_phase_shift_mask=controllable_phase_shift_mask)

    phase_shift_branch_index = 0
    pst_branch_id = network_data.branch_ids[phase_shift_branch_index]
    non_pst_branch_id = next(branch_id for branch_id in network_data.branch_ids if branch_id != pst_branch_id)
    pst_station = RuntimeBusGroup(
        bus_group_id="pst_station",
        voltage_level_id="pst_station",
        busbars=[
            RuntimeBusbar(grid_model_id="bb_0", int_id=0, bus_branch_bus_id=network_data.node_ids[0]),
            RuntimeBusbar(grid_model_id="bb_1", int_id=1, bus_branch_bus_id=network_data.node_ids[1]),
        ],
        couplers=[],
        branch_connections=[
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id=pst_branch_id, in_service=True)),
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id=non_pst_branch_id, in_service=True)),
        ],
        injection_connections=[],
        branch_switching_table=np.array([[True, False], [True, True]], dtype=bool),
        injection_switching_table=np.zeros((2, 0), dtype=bool),
        branch_connectivity=np.ones((2, 2), dtype=bool),
        injection_connectivity=np.zeros((2, 0), dtype=bool),
    )
    baseline = _filter_split_with_first_station(network_data, None)

    filtered_network_data = _filter_split_with_first_station(network_data, pst_station)

    assert np.array_equal(filtered_network_data.relevant_node_mask, baseline.relevant_node_mask)


def test_filter_relevant_nodes_no_double_connections(network_data: NetworkData) -> None:
    # Start from a grid without double connections, so the modified station is the only one removed
    network_data = filter_relevant_nodes_no_double_connections(network_data)
    relevant_node_ids = np.array(network_data.node_ids)[np.flatnonzero(network_data.relevant_node_mask)]

    station_index = None
    modified_station = None
    expected_removed_node_ids = None
    for index, station in enumerate(network_data.asset_topology.bus_groups):
        station_bus_ids = {busbar.bus_branch_bus_id for busbar in station.busbars}
        if not station_bus_ids & set(relevant_node_ids):
            continue

        if station.branch_switching_table.shape[0] < 2:
            continue
        connectivity = (
            np.ones_like(station.branch_switching_table, dtype=bool)
            if station.branch_connectivity is None
            else station.branch_connectivity
        )
        # A branch that may physically be connected to the first two busbars
        double_connectable = np.flatnonzero(connectivity[0] & connectivity[1])
        if double_connectable.size == 0:
            continue

        switching_table = station.branch_switching_table.copy()
        switching_table[0, double_connectable[0]] = True
        switching_table[1, double_connectable[0]] = True
        modified_station = station.model_copy(update={"branch_switching_table": switching_table})
        station_index = index
        # Every relevant electrical bus of the station loses its relevance
        expected_removed_node_ids = sorted(station_bus_ids & set(relevant_node_ids))
        break

    assert station_index is not None
    assert modified_station is not None

    stations = list(network_data.asset_topology.bus_groups)
    stations[station_index] = modified_station
    network_data = replace(
        network_data,
        asset_topology=network_data.asset_topology.model_copy(update={"bus_groups": stations}),
    )

    network_data = filter_relevant_nodes_no_double_connections(network_data)

    for expected_removed_node_id in expected_removed_node_ids:
        assert not network_data.relevant_node_mask[network_data.node_ids.index(expected_removed_node_id)]
    assert network_data.relevant_node_mask.sum() == len(relevant_node_ids) - len(expected_removed_node_ids)


def test_reduce_node_dimension(network_data_filled):
    network_data_reduced = reduce_node_dimension(network_data_filled)
    # Check for consistent shapes
    assert network_data_reduced.ptdf.shape[1] == network_data_reduced.relevant_node_mask.shape[0]
    assert network_data_reduced.ptdf.shape[1] == network_data_reduced.nodal_injection.shape[1]
    assert network_data_reduced.ptdf.shape[1] == len(network_data_reduced.node_ids)
    assert network_data_reduced.ptdf.shape[1] == len(network_data_reduced.node_names)
    assert network_data_reduced.ptdf.shape[1] == len(network_data_reduced.node_types)

    # Check loadflows match
    lf_old = network_data_filled.ptdf @ network_data_filled.nodal_injection[0]
    lf_new = network_data_reduced.ptdf @ network_data_reduced.nodal_injection[0]
    assert np.allclose(lf_old, lf_new)

    # Check relevant nodes
    new_rel_nodes = network_data_reduced.relevant_node_mask
    old_rel_nodes = network_data_filled.relevant_node_mask
    assert np.all(network_data_reduced.ptdf[:, new_rel_nodes] == network_data_filled.ptdf[:, old_rel_nodes])
    assert np.all(
        network_data_reduced.nodal_injection[:, new_rel_nodes] == network_data_filled.nodal_injection[:, old_rel_nodes]
    )
    assert np.all(
        np.array(network_data_reduced.node_ids)[new_rel_nodes] == np.array(network_data_filled.node_ids)[old_rel_nodes]
    )
    assert np.all(
        np.array(network_data_reduced.node_names)[new_rel_nodes] == np.array(network_data_filled.node_names)[old_rel_nodes]
    )
    assert np.all(
        np.array(network_data_reduced.node_types)[new_rel_nodes] == np.array(network_data_filled.node_types)[old_rel_nodes]
    )

    # Check that all links to nodes are updated
    assert network_data_reduced.ptdf.shape[1] >= network_data_reduced.injection_nodes.max()
    assert network_data_reduced.ptdf.shape[1] >= network_data_reduced.from_nodes.max()
    assert network_data_reduced.ptdf.shape[1] >= network_data_reduced.to_nodes.max()
    assert network_data_reduced.ptdf.shape[1] >= network_data_reduced.slack
    assert network_data_reduced.ptdf.shape[1] >= new_rel_nodes.shape[0]

    # Check last node
    assert network_data_reduced.node_ids[-1] == "REDUCED_NODE"
    assert network_data_reduced.node_names[-1] == "REDUCED_NODE"
    assert network_data_reduced.node_types[-1] == "REDUCED_NODE"
    assert new_rel_nodes[-1] == False
    assert network_data_reduced.nodal_injection[0, -1] == 1.0
    reduced_node_ids = np.array(network_data_reduced.node_ids)
    old_node_ids = np.array(network_data_filled.node_ids)
    matching_ids = reduced_node_ids[network_data_reduced.from_nodes] == old_node_ids[network_data_filled.from_nodes]
    assert np.all(reduced_node_ids[network_data_reduced.from_nodes][~matching_ids] == "REDUCED_NODE")
    assert matching_ids.sum() != 0

    reduced_node_names = np.array(network_data_reduced.node_names)
    old_node_names = np.array(network_data_filled.node_names)
    matching_names = reduced_node_names[network_data_reduced.from_nodes] == old_node_names[network_data_filled.from_nodes]
    assert np.all(reduced_node_names[network_data_reduced.from_nodes][~matching_names] == "REDUCED_NODE")
    assert matching_names.sum() != 0

    reduced_node_types = np.array(network_data_reduced.node_types)
    old_node_types = np.array(network_data_filled.node_types)
    matching_types = reduced_node_types[network_data_reduced.from_nodes] == old_node_types[network_data_filled.from_nodes]
    assert np.all(reduced_node_types[network_data_reduced.from_nodes][~matching_types] == "REDUCED_NODE")
    assert matching_types.sum() != 0


def test_reduce_node_dimension_keeps_outaged_injection_nodes(network_data_filled: NetworkData) -> None:
    ptdf = np.array([[1.0, 0.0, 0.0, 0.3], [0.5, 0.5, 0.0, 0.2]])
    network_data = replace(
        network_data_filled,
        ptdf=ptdf,
        psdf=np.zeros((2, 0)),
        nodal_injection=np.array([[1.0, -1.0, 0.0, 5.0]]),
        slack=0,
        relevant_node_mask=np.array([True, False, False, False]),
        from_nodes=np.array([0, 1], dtype=int),
        to_nodes=np.array([1, 2], dtype=int),
        injection_nodes=np.array([0, 3], dtype=int),
        outaged_injection_mask=np.array([False, True]),
        node_ids=["keep", "mid", "far", "drop"],
        node_names=["keep", "mid", "far", "drop"],
        node_types=["BUS", "BUS", "BUS", "BUS"],
        branch_ids=["b0", "b1"],
        branch_loading_constraints=[LoadingConstraint.RELIEVE, LoadingConstraint.UNCONSTRAINED],
        outaged_branch_mask=np.array([False, False]),
        multi_outage_branch_mask=np.zeros((0, 2), dtype=bool),
        controllable_phase_shift_mask=np.array([False, False]),
        busbar_outage_map=None,
    )

    reduced = reduce_node_dimension(network_data)

    # The merged column of the reduced node is the N-0 flow of all insignificant nodes, not a unit sensitivity
    assert reduced.node_ids[reduced.injection_nodes[1]] == "drop"
    assert np.allclose(reduced.ptdf[:, reduced.injection_nodes[1]], ptdf[:, 3])


def test_reduce_node_dimension_preserves_busbar_outage_station_nodes(network_data_filled: NetworkData) -> None:
    drop_station = build_runtime_bus_group(
        grid_model_id="drop",
        busbars=[RuntimeBusbar(grid_model_id="drop_bb", int_id=0, bus_branch_bus_id="drop")],
        couplers=[],
        branch_assets=[],
        injection_assets=[RuntimeInjectionAsset(grid_model_id="drop_inj", asset_type="LOAD")],
        branch_switching_table=np.zeros((1, 0), dtype=bool),
        injection_switching_table=np.array([[True]], dtype=bool),
        branch_connectivity=np.zeros((1, 0), dtype=bool),
        injection_connectivity=np.array([[True]], dtype=bool),
    )
    network_data = replace(
        network_data_filled,
        ptdf=np.array([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]]),
        psdf=np.zeros((2, 0)),
        nodal_injection=np.array([[1.0, -1.0, 0.0, 0.0]]),
        slack=0,
        relevant_node_mask=np.array([True, False, False, False]),
        from_nodes=np.array([0, 1], dtype=int),
        to_nodes=np.array([1, 2], dtype=int),
        injection_nodes=np.array([0, 3], dtype=int),
        outaged_injection_mask=np.array([False, False]),
        node_ids=["keep", "mid", "far", "drop"],
        node_names=["keep", "mid", "far", "drop"],
        node_types=["BUS", "BUS", "BUS", "BUS"],
        branch_ids=["b0", "b1"],
        branch_loading_constraints=[LoadingConstraint.RELIEVE, LoadingConstraint.UNCONSTRAINED],
        outaged_branch_mask=np.array([False, False]),
        multi_outage_branch_mask=np.zeros((0, 2), dtype=bool),
        controllable_phase_shift_mask=np.array([False, False]),
        asset_topology=RuntimeAssetTopology(bus_groups=[drop_station]),
        busbar_outage_map={"drop": ["drop_bb"]},
    )

    relevant_branches = get_relevant_branches(
        from_node=network_data.from_nodes,
        to_node=network_data.to_nodes,
        relevant_node_mask=network_data.relevant_node_mask,
        monitored_branch_mask=network_data.monitored_branch_mask,
        outaged_branch_mask=network_data.outaged_branch_mask,
        multi_outage_mask=network_data.multi_outage_branch_mask,
        busbar_outage_branch_mask=get_busbar_map_adjacent_branches(network_data),
        controllable_phase_shift_mask=network_data.controllable_phase_shift_mask,
    )
    significant_nodes = get_significant_nodes(
        network_data.relevant_node_mask,
        relevant_branches,
        network_data.from_nodes,
        network_data.to_nodes,
        network_data.slack,
    )

    assert not significant_nodes[3]

    network_data_reduced = reduce_node_dimension(network_data)

    assert "drop" in network_data_reduced.node_ids


def test_preprocess(oberrhein_data_folder: str, tmp_path: str) -> None:
    filesystem_dir = DirFileSystem(str(oberrhein_data_folder))
    backend = PandaPowerBackend(filesystem_dir)
    network_data = preprocess(backend)
    validate_network_data(network_data)

    static_information = convert_to_jax(network_data)
    save_static_information(Path(tmp_path) / "test_static_information.hdf5", static_information)
    assert os.path.exists(Path(tmp_path) / "test_static_information.hdf5")

    static_information = load_static_information(Path(tmp_path) / "test_static_information.hdf5")
    validate_static_information(static_information)

    assert network_data.simplified_asset_topology is not None
    simplified_stations = network_data.simplified_asset_topology.bus_groups
    for rel_node_index, (rel_node_id, station) in enumerate(
        zip(network_data.relevant_nodes, simplified_stations, strict=True)
    ):
        assert station.bus_group_id == network_data.node_ids[rel_node_id]
        RuntimeBusGroup.model_validate(station)
        branch_ids = [network_data.branch_ids[i] for i in network_data.branches_at_nodes[rel_node_index]]
        inj_ids = [network_data.injection_ids[i] for i in network_data.injection_idx_at_nodes[rel_node_index]]
        asset_ids = [
            *(asset_connection.asset.grid_model_id for asset_connection in station.branch_connections),
            *(asset_connection.asset.grid_model_id for asset_connection in station.injection_connections),
        ]
        assert branch_ids == asset_ids[: len(branch_ids)]
        assert inj_ids == asset_ids[len(branch_ids) :]


def test_loadflows_match(oberrhein_data_folder: str) -> None:
    filesystem_dir = DirFileSystem(str(oberrhein_data_folder))
    backend = PandaPowerBackend(filesystem_dir)
    network_data = preprocess(backend)

    lf = network_data.ptdf @ network_data.nodal_injection[0]

    pp.rundcpp(backend.net)
    lf_ref = get_pandapower_branch_loadflow_results_sequence(
        backend.net, network_data.branch_types, table_ids(network_data.branch_ids), measurement="active"
    )

    assert np.allclose(lf, lf_ref, rtol=1e-3, atol=1e-3)
    assert lf.shape == lf_ref.shape

    pp.runpp(backend.net)
    lf_ref_ac = get_pandapower_branch_loadflow_results_sequence(
        backend.net, network_data.branch_types, table_ids(network_data.branch_ids), measurement="active"
    )
    lf_ac = lf + network_data.ac_dc_mismatch[0]

    assert np.allclose(lf_ac, lf_ref_ac, rtol=1e-3, atol=1e-3)


def test_preprocess_marks_controllable_psts(data_folder: Path) -> None:
    filesystem_dir = DirFileSystem(str(data_folder))
    backend = PowsyblBackend(filesystem_dir)
    network_data = preprocess(backend)
    n_nodes = len(network_data.node_ids)
    n_branch = len(network_data.branch_ids)

    assert network_data.controllable_phase_shift_mask.shape == (n_branch,)
    assert not np.any(network_data.controllable_phase_shift_mask & ~network_data.phase_shift_mask)
    assert network_data.controllable_pst_node_mask.shape == (n_nodes,)
    assert np.sum(network_data.controllable_phase_shift_mask) == np.sum(network_data.controllable_pst_node_mask)
    assert len(network_data.phase_shift_taps) == network_data.controllable_phase_shift_mask.sum()

    # The complex grid has three PSTs, two of them controllable
    assert network_data.controllable_phase_shift_mask.sum() == 2


def test_preprocess_logging(data_folder: Path) -> None:
    filesystem_dir = DirFileSystem(str(data_folder))
    backend = PowsyblBackend(filesystem_dir)

    logs = []

    def log_function(stage: PreprocessStage, message: Optional[str], *, stats: Optional[NetworkDataStats] = None) -> None:
        logs.append((stage, message, stats))
        assert stage in get_args(PreprocessStage)

    network_data = preprocess(backend, logging_fn=log_function)
    assert logs
    assert logs[0][0] == "preprocess_started"
    assert logs[-1][0] == "preprocess_done"

    # The stages before the network data exists cannot report stats, all others do
    assert [stats for _, _, stats in logs[:2]] == [None, None]
    expected_stats_keys = {
        "n_nodes",
        "n_branches",
        "n_relevant_subs",
        "n_actions",
        "n_disc_branches",
        "n_controllable_psts",
    }
    for stage, _, stats in logs[2:]:
        assert stats is not None, f"No stats reported for stage {stage}"
        assert set(stats) == expected_stats_keys
    assert logs[-1][2]["n_actions"] > 0

    # The keys are meant to line up with the stats reported once preprocessing finished
    assert expected_stats_keys <= set(DynamicInformationStats.model_fields)

    # ... and so are the values, once the network data has been converted to jax
    dynamic_information = convert_to_jax(network_data).dynamic_information
    stats = extract_dynamic_information_stats(dynamic_information)
    assert {key: getattr(stats, key) for key in expected_stats_keys} == logs[-1][2]

    # The monitored branches are counted from their mask
    assert stats.n_branches_monitored == network_data.monitored_branch_mask.sum()

    # The reported storage space is split into buckets that do not overlap
    assert stats.ptdf_size_bytes == stats.n_branches * stats.n_nodes * dynamic_information.ptdf.itemsize
    assert stats.bb_outage_size_bytes == 0, "This grid is preprocessed without busbar outages"
    assert stats.ptdf_size_bytes + stats.action_set_size_bytes < stats.total_size_bytes


def _two_busbar_station(
    network_data: NetworkData,
    branch_switching_table: np.ndarray,
    injection_switching_table: np.ndarray,
) -> RuntimeBusGroup:
    """A station with two busbars on the first two nodes, carrying the first two branches and injections."""
    return RuntimeBusGroup(
        bus_group_id="split_station",
        voltage_level_id="split_station",
        busbars=[
            RuntimeBusbar(grid_model_id="bb_0", int_id=0, bus_branch_bus_id=network_data.node_ids[0]),
            RuntimeBusbar(grid_model_id="bb_1", int_id=1, bus_branch_bus_id=network_data.node_ids[1]),
        ],
        couplers=[],
        branch_connections=[
            RuntimeAssetConnection(asset=RuntimeBranchAsset(grid_model_id=branch_id, in_service=True))
            for branch_id in network_data.branch_ids[:2]
        ],
        injection_connections=[
            RuntimeAssetConnection(
                asset=RuntimeInjectionAsset(grid_model_id=injection_id, in_service=True, asset_type="LOAD")
            )
            for injection_id in network_data.injection_ids[:2]
        ],
        branch_switching_table=branch_switching_table,
        injection_switching_table=injection_switching_table,
        branch_connectivity=np.ones((2, 2), dtype=bool),
        injection_connectivity=np.ones((2, 2), dtype=bool),
    )


def _filter_split_with_first_station(network_data: NetworkData, first_station: RuntimeBusGroup | None) -> NetworkData:
    """Run the split filter with the first runtime station replaced, or removed if None."""
    assert network_data.asset_topology is not None
    replacement = [] if first_station is None else [first_station]
    return filter_relevant_split_asset_stations(
        replace(
            network_data,
            asset_topology=RuntimeAssetTopology(
                bus_groups=[*replacement, *network_data.asset_topology.bus_groups[1:]],
                circuit_groups=network_data.asset_topology.circuit_groups,
            ),
        )
    )
