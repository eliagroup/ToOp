# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import jax
import numpy as np
from jax import numpy as jnp
from jax_dataclasses import replace
from tests.jax.test_busbar_outage import compute_splits_and_injections
from toop_engine_dc_solver.jax.batching import batch_topologies
from toop_engine_dc_solver.jax.busbar_outage import perform_rel_bb_outage_single_topo
from toop_engine_dc_solver.jax.compute_batch import (
    compute_bsdf_lodf_static_flows,
    compute_symmetric_batch,
)
from toop_engine_dc_solver.jax.disconnections import random_disconnection_indices
from toop_engine_dc_solver.jax.injections import (
    random_injection,
)
from toop_engine_dc_solver.jax.topology_computations import (
    convert_topo_to_action_set_index_jittable,
    pad_action_with_unsplit_action_indices,
)
from toop_engine_dc_solver.jax.types import (
    ActionIndexComputations,
    InjectionComputations,
    StaticInformation,
    TopoVectBranchComputations,
    int_max,
)
from toop_engine_dc_solver.preprocess.convert_to_jax import get_bb_outage_baseline_analysis
from toop_engine_dc_solver.preprocess.helpers.find_bridges import (
    find_n_minus_2_safe_branches,
)


def test_compute_bsdf_lodf_static_flows(
    jax_inputs: tuple[TopoVectBranchComputations, InjectionComputations, StaticInformation],
) -> None:
    topologies, _, static_information = jax_inputs

    n_failures = len(static_information.dynamic_information.branches_to_fail)
    batch_size_bsdf = static_information.solver_config.batch_size_bsdf
    n_branches = static_information.dynamic_information.ptdf.shape[0]
    n_bus = static_information.dynamic_information.ptdf.shape[1]
    n_timesteps = static_information.dynamic_information.nodal_injections.shape[0]

    static_information = replace(
        static_information,
        dynamic_information=replace(
            static_information.dynamic_information,
            branch_limits=replace(
                static_information.dynamic_information.branch_limits,
                max_mw_flow=static_information.dynamic_information.branch_limits.max_mw_flow * 0.01,  # The data is in 10kW
            ),
        ),
        solver_config=replace(
            static_information.solver_config,
            aggregation_metric="overload_energy_artificial_limit_n_1",
            number_most_affected=n_branches * n_failures,
            number_most_affected_n_0=n_branches,
            number_max_out_in_most_affected=n_branches,
        ),
    )

    batched_topologies = batch_topologies(topologies, batch_size_bsdf)

    batch_index = jnp.array(0, dtype=int)

    topology_batch = batched_topologies[batch_index]

    topo_res = compute_bsdf_lodf_static_flows(
        topology_batch,
        None,
        static_information.dynamic_information,
        static_information.solver_config,
    )

    assert topo_res.lodf.shape == (batch_size_bsdf, n_failures, n_branches)
    assert topo_res.ptdf.shape == (batch_size_bsdf, n_branches, n_bus)
    assert topo_res.success.shape == (batch_size_bsdf,)
    assert jnp.all(topo_res.success)


def test_compute_bsdf_lodf_static_flows_with_outages(
    jax_inputs: tuple[TopoVectBranchComputations, InjectionComputations, StaticInformation],
) -> None:
    topologies, _, static_information = jax_inputs

    static_information = replace(
        static_information,
        solver_config=replace(static_information.solver_config, batch_size_bsdf=1),
    )
    batch_size_bsdf = static_information.solver_config.batch_size_bsdf

    batched_topologies = batch_topologies(topologies, batch_size_bsdf)

    batch_index = jnp.array(0, dtype=int)

    n_minus_2_safe_mask = find_n_minus_2_safe_branches(
        from_node=np.array(static_information.dynamic_information.from_node),
        to_node=np.array(static_information.dynamic_information.to_node),
        number_of_branches=static_information.dynamic_information.ptdf.shape[0],
        number_of_nodes=static_information.dynamic_information.ptdf.shape[1],
    )

    disconnections = jnp.argwhere(n_minus_2_safe_mask == 1).flatten()[0:1][None, :]

    topo_res = compute_bsdf_lodf_static_flows(
        topology_batch=batched_topologies[batch_index],
        disconnection_batch=disconnections,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
    )

    assert jnp.all(topo_res.success)

    disconnections = jnp.argwhere(n_minus_2_safe_mask == 0).flatten()[0:1][None, :]

    topo_res = compute_bsdf_lodf_static_flows(
        topology_batch=batched_topologies[batch_index],
        disconnection_batch=disconnections,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
    )

    assert not jnp.all(topo_res.success)


def test_compute_batch_symmetric_with_bb_outage(
    jax_inputs_complex_grid_bb_outage: tuple[ActionIndexComputations, StaticInformation],
) -> None:
    topo_indices, static_information = jax_inputs_complex_grid_bb_outage
    static_information = replace(
        static_information,
        solver_config=replace(
            static_information.solver_config,
            enable_bb_outages=True,
            bb_outage_as_nminus1=True,
        ),
        dynamic_information=replace(
            static_information.dynamic_information,
            bb_outage_baseline_analysis=None,
        ),
    )
    di = static_information.dynamic_information

    assert static_information.solver_config.enable_bb_outages, "This test is only for the case with busbar outages"

    lf_res, success = compute_symmetric_batch(
        topology_batch=topo_indices,
        disconnection_batch=None,
        injections=None,
        nodal_inj_start_options=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
    )
    assert lf_res.bb_outage_penalty is None
    full_n_1 = lf_res.n_1_matrix

    n_timesteps = static_information.dynamic_information.n_timesteps
    n_n_1_cases = di.n_nminus1_cases
    assert full_n_1.shape == (
        topo_indices.action.shape[0],
        n_timesteps,
        n_n_1_cases,
        static_information.dynamic_information.n_branches_monitored,
    )

    # The complex grid has 21 relevant busbars. We compare the load flows corresponding to these busbars in the
    # n-1 matrix with the load flows calculated using the busbar outage function.
    n_rel_busbars = 21
    assert di.action_set.rel_bb_outage_data.valid_busbar_flat_indices.shape == (n_rel_busbars,)
    bb_outage_index = n_n_1_cases - di.n_bb_outages

    # Calculate loadflows due to busbar outage for reference.
    for batch_id in range(topo_indices.action.shape[0]):
        topo_index = topo_indices[batch_id]
        updated_topo_indices = jax.jit(pad_action_with_unsplit_action_indices)(di.action_set, topo_index.action)
        branch_actions = np.array(di.action_set.branch_actions[updated_topo_indices])
        affected_sub_ids = di.action_set.substation_correspondence[updated_topo_indices]
        splitted_ptdf, from_node, to_node, input_nodal_injections, _ = compute_splits_and_injections(
            static_information, branch_actions, updated_topo_indices, affected_sub_ids
        )
        n_0_flows = jnp.einsum("ij,tj -> ti", splitted_ptdf, input_nodal_injections)
        # Perform busbar outage for the current topology
        lfs_bb_outage_ref, success = perform_rel_bb_outage_single_topo(
            n_0_flows=n_0_flows,
            action_set=di.action_set,
            action_indices=updated_topo_indices,
            ptdf=splitted_ptdf,
            nodal_injections=input_nodal_injections,
            from_nodes=from_node,
            to_nodes=to_node,
            branches_monitored=di.branches_monitored,
        )
        n_minus_1_bb_outage = jnp.transpose(
            full_n_1[batch_id, :, bb_outage_index : bb_outage_index + n_rel_busbars, :], (1, 0, 2)
        )

        assert jnp.allclose(n_minus_1_bb_outage, lfs_bb_outage_ref, equal_nan=True)

    # Case 2: bb_outage computed as penalty.
    solver_config = static_information.solver_config
    solver_config = replace(
        solver_config,
        bb_outage_as_nminus1=False,
    )
    static_information = replace(
        static_information,
        dynamic_information=replace(
            static_information.dynamic_information,
            bb_outage_baseline_analysis=get_bb_outage_baseline_analysis(
                di=static_information.dynamic_information,
                more_splits_penalty=1000.0,
            ),
        ),
    )

    lf_res, success = compute_symmetric_batch(
        topology_batch=topo_indices,
        disconnection_batch=None,
        injections=None,
        nodal_inj_start_options=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=solver_config,
    )
    assert lf_res.bb_outage_penalty is not None
    assert lf_res.bb_outage_penalty.shape == (solver_config.batch_size_bsdf,)


def test_compute_batch_symmetric_with_bb_outage_nminus1_with_baseline(
    jax_inputs_complex_grid_bb_outage: tuple[ActionIndexComputations, StaticInformation],
) -> None:
    """Regression test: keep baseline present with bb_outage_as_nminus1 enabled.

    In this setup, N-1 contains busbar outages and contingency_success must have
    matching failure-axis length.
    """
    topo_indices, static_information = jax_inputs_complex_grid_bb_outage
    di = static_information.dynamic_information
    baseline_analysis = di.bb_outage_baseline_analysis
    if baseline_analysis is None:
        baseline_analysis = get_bb_outage_baseline_analysis(
            di=di,
            more_splits_penalty=1000.0,
        )

    static_information = replace(
        static_information,
        solver_config=replace(
            static_information.solver_config,
            enable_bb_outages=True,
            bb_outage_as_nminus1=True,
        ),
        dynamic_information=replace(
            di,
            bb_outage_baseline_analysis=baseline_analysis,
        ),
    )

    lf_res, success = compute_symmetric_batch(
        topology_batch=topo_indices,
        disconnection_batch=None,
        injections=None,
        nodal_inj_start_options=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
    )

    assert jnp.any(success)
    assert lf_res.contingency_success is not None
    assert lf_res.contingency_success.shape[1] == lf_res.n_1_matrix.shape[2]


def test_compute_symmetric_batch_with_disconnection(
    jax_inputs: tuple[TopoVectBranchComputations, InjectionComputations, StaticInformation],
) -> None:
    topologies, _, static_information = jax_inputs

    static_information = replace(
        static_information,
        solver_config=replace(static_information.solver_config, batch_size_bsdf=64),
        dynamic_information=replace(
            static_information.dynamic_information, branches_monitored=jnp.arange(static_information.n_branches)
        ),
    )

    topologies = batch_topologies(topologies, static_information.solver_config.batch_size_bsdf)[0]
    action_index_topo = convert_topo_to_action_set_index_jittable(
        topologies=topologies,
        branch_actions=static_information.dynamic_information.action_set,
    )

    for n_disconnections in range(1, 4):
        disconnection_indices_batch = random_disconnection_indices(
            rng_key=jax.random.PRNGKey(876376834678),
            n_disconnections=n_disconnections,
            batch_size=static_information.solver_config.batch_size_bsdf,
            disconnectable_branches=static_information.dynamic_information.disconnectable_branches,
            chance_for_empty_disconnection=0.1,
        )

        injections = random_injection(
            jax.random.PRNGKey(0),
            for_topology=topologies,
            n_generators_per_sub=static_information.dynamic_information.generators_per_sub,
            n_inj_per_topology=1,
        ).injection_topology

        lf_res, success = compute_symmetric_batch(
            topology_batch=action_index_topo,
            disconnection_batch=disconnection_indices_batch,
            injections=injections,
            nodal_inj_start_options=None,
            dynamic_information=static_information.dynamic_information,
            solver_config=static_information.solver_config,
        )
        # 1 Disconnection should have some successful cases
        if n_disconnections == 1:
            assert jnp.any(success)
        if jnp.any(success):
            n_0 = lf_res.n_0_matrix[success]
            n_1 = lf_res.n_1_matrix[success]
            disc = disconnection_indices_batch[success]
            for n_0_i, n_1_1, disc_i in zip(n_0, n_1, disc):
                # Filter out disconnections that are padded
                disc_i = disc_i[disc_i != int_max()]
                disc_i = static_information.dynamic_information.disconnectable_branches[disc_i]
                assert jnp.allclose(n_0_i[:, disc_i], 0)
                assert jnp.allclose(n_1_1[:, :, disc_i], 0)


def test_compute_symmetric_batch_multiple_timesteps(
    jax_inputs: tuple[TopoVectBranchComputations, InjectionComputations, StaticInformation],
) -> None:
    n_timesteps = 3
    topologies, _, static_information = jax_inputs
    dynamic_information = static_information.dynamic_information
    solver_config = static_information.solver_config

    action_index_topo = convert_topo_to_action_set_index_jittable(
        topologies=topologies,
        branch_actions=dynamic_information.action_set,
    )[0 : solver_config.batch_size_bsdf]

    single_timestep_ref, success = compute_symmetric_batch(
        topology_batch=action_index_topo,
        disconnection_batch=None,
        injections=None,
        nodal_inj_start_options=None,
        dynamic_information=dynamic_information,
        solver_config=solver_config,
    )
    assert jnp.all(success)

    dynamic_information = replace(
        dynamic_information,
        unsplit_flow=jnp.repeat(
            dynamic_information.unsplit_flow,
            n_timesteps,
            axis=0,
        ),
        nodal_injections=jnp.repeat(
            dynamic_information.nodal_injections,
            n_timesteps,
            axis=0,
        ),
        relevant_injections=jnp.repeat(
            dynamic_information.relevant_injections,
            n_timesteps,
            axis=0,
        ),
        nonrel_injection_outage_deltap=jnp.repeat(dynamic_information.nonrel_injection_outage_deltap, n_timesteps, axis=0),
    )

    multi_timestep, success = compute_symmetric_batch(
        topology_batch=action_index_topo,
        disconnection_batch=None,
        injections=None,
        nodal_inj_start_options=None,
        dynamic_information=dynamic_information,
        solver_config=solver_config,
    )
    assert jnp.all(success)

    assert multi_timestep.n_1_matrix.shape == (
        solver_config.batch_size_bsdf,
        n_timesteps,
        dynamic_information.n_nminus1_cases,
        dynamic_information.n_branches_monitored,
    )
    assert jnp.allclose(multi_timestep.n_1_matrix[:, 0], single_timestep_ref.n_1_matrix[:, 0])
