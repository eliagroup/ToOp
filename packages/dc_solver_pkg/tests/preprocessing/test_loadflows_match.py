# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pypowsybl
import pypowsybl.loadflow.impl
import pypowsybl.loadflow.impl.loadflow
from fsspec.implementations.dirfs import DirFileSystem
from jax_dataclasses import replace
from tests.network_data_pickle import load_network_data
from toop_engine_contingency_analysis.compute_metrics import compute_metrics
from toop_engine_contingency_analysis.pypowsybl import run_contingency_analysis_powsybl
from toop_engine_dc_solver.jax.aggregate_results import choose_max_mw_flow, get_overload_energy_n_1_matrix
from toop_engine_dc_solver.jax.compute_batch import compute_symmetric_batch
from toop_engine_dc_solver.jax.injections import get_all_injection_outage_deltap
from toop_engine_dc_solver.jax.inputs import load_static_information
from toop_engine_dc_solver.jax.lodf import calc_lodf
from toop_engine_dc_solver.jax.topology_computations import (
    convert_topo_sel_sorted,
    convert_topo_to_action_set_index,
    default_topology,
)
from toop_engine_dc_solver.jax.topology_looper import run_solver_symmetric
from toop_engine_dc_solver.postprocess.postprocess_powsybl import PowsyblRunner
from toop_engine_dc_solver.postprocess.validate_loadflow_results import validate_loadflow_results
from toop_engine_dc_solver.preprocess.convert_to_jax import convert_to_jax, load_grid
from toop_engine_dc_solver.preprocess.helpers.find_bridges import find_n_minus_2_safe_branches
from toop_engine_dc_solver.preprocess.helpers.psdf import compute_psdf
from toop_engine_dc_solver.preprocess.helpers.ptdf import compute_ptdf
from toop_engine_dc_solver.preprocess.network_data import (
    extract_action_set,
    extract_nminus1_definition,
    load_lf_params,
)
from toop_engine_dc_solver.preprocess.powsybl.powsybl_backend import PowsyblBackend
from toop_engine_dc_solver.preprocess.preprocess import preprocess
from toop_engine_grid_helpers.powsybl.example_grids import (
    basic_node_breaker_network_powsybl,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_importer.pypowsybl_import import preprocessing
from toop_engine_interfaces.folder_structure import (
    PREPROCESSING_PATHS,
)
from toop_engine_interfaces.loadflow_result_helpers_polars import extract_solver_matrices_polars
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    DoubleLimits,
    LimitAdjustmentParameters,
    PreprocessParameters,
)
from toop_engine_interfaces.nminus1_definition import (
    LoadingConstraint,
    load_nminus1_definition,
)
from toop_engine_interfaces.stored_action_set import ActionSet


def _select_asset_covering_action_indices(action_set: ActionSet) -> list[int]:
    """Select a small action subset covering all changed branch and injection entries.

    The action set is grouped by station. For each station we greedily choose local
    actions until every branch or injection column that changes relative to the
    simplified starting topology is covered at least once.
    """
    starting_bus_group_by_id = {
        bus_group.bus_group_id: bus_group for bus_group in action_set.get_simplified_starting_bus_groups()
    }
    selected_action_indices: list[int] = []
    action_idx = 0

    while action_idx < len(action_set.local_actions):
        station_id = action_set.local_actions[action_idx].bus_group_id
        station_start = action_idx
        while action_idx < len(action_set.local_actions) and action_set.local_actions[action_idx].bus_group_id == station_id:
            action_idx += 1
        station_end = action_idx

        starting_bus_group = starting_bus_group_by_id[station_id]
        station_actions = action_set.local_actions[station_start:station_end]
        changed_assets_by_action = []
        for station in station_actions:
            changed_branch_mask = np.any(
                station.branch_switching_table != starting_bus_group.branch_switching_table,
                axis=0,
            )
            changed_injection_mask = np.any(
                station.injection_switching_table != starting_bus_group.injection_switching_table,
                axis=0,
            )
            changed_assets_by_action.append(
                {
                    *(set(("branch", asset_idx) for asset_idx in np.flatnonzero(changed_branch_mask).tolist())),
                    *(set(("injection", asset_idx) for asset_idx in np.flatnonzero(changed_injection_mask).tolist())),
                }
            )

        uncovered_assets = set().union(*changed_assets_by_action)
        chosen_station_actions: set[int] = set()

        while uncovered_assets:
            best_action_offset = None
            best_covered_assets: set[tuple[str, int]] = set()
            for offset, changed_assets in enumerate(changed_assets_by_action):
                if offset in chosen_station_actions:
                    continue
                covered_assets = changed_assets & uncovered_assets
                if len(covered_assets) > len(best_covered_assets):
                    best_action_offset = offset
                    best_covered_assets = covered_assets

            if best_action_offset is None or not best_covered_assets:
                break

            chosen_station_actions.add(best_action_offset)
            selected_action_indices.append(station_start + best_action_offset)
            uncovered_assets -= best_covered_assets

    return selected_action_indices


def test_powsybl_complex_grid_actions_match_runner(
    complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder: Path,
) -> None:
    _, static_information, network_data = load_grid(
        data_folder_dirfs=DirFileSystem(str(complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder)),
        parameters=PreprocessParameters(),
        lf_params=get_cgmes_distributed_slack_parameters(),
    )

    action_set = extract_action_set(network_data)
    nminus1_definition = extract_nminus1_definition(network_data)

    runner = PowsyblRunner(lf_params=get_cgmes_distributed_slack_parameters())
    runner.load_base_grid(
        complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    )
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(nminus1_definition)

    selected_action_indices = _select_asset_covering_action_indices(action_set)
    # VL_MV_a contains an edge case with a closed busbar coupler (BREAKER) parallel to a open DISCONNECTOR
    # test all actions from this station to ensure the runner handles this correctly
    vl_mv_action_indices = [
        action_idx for action_idx, station in enumerate(action_set.local_actions) if station.bus_group_id == "VL_MV_a"
    ]
    assert vl_mv_action_indices, "Expected topology actions for VL_MV_a"

    selected_action_indices = list(dict.fromkeys([*selected_action_indices, *vl_mv_action_indices]))
    assert set(vl_mv_action_indices).issubset(selected_action_indices)

    for action_idx in selected_action_indices:
        runner_result = runner.run_dc_loadflow([action_idx], [])
        validate_loadflow_results(
            static_information=static_information,
            nminus1_definition=nminus1_definition,
            loadflows=runner_result,
            active_topology_network=runner.build_topology_network([action_idx], []),
            actions=[action_idx],
            disconnections=[],
        )


def test_ptdf_matrix(powsybl_case57_folder_xiidm: Path) -> None:
    filesystem_dir_powsybl = DirFileSystem(str(powsybl_case57_folder_xiidm))
    backend = PowsyblBackend(filesystem_dir_powsybl)
    net = backend.net
    loadflow_ref = net.get_branches()["p1"].loc[backend.get_branch_ids()].values

    ptdf = compute_ptdf(
        backend.get_from_nodes(),
        backend.get_to_nodes(),
        backend.get_susceptances(),
        backend.get_slack(),
    )
    psdf = compute_psdf(
        ptdf,
        backend.get_from_nodes(),
        backend.get_to_nodes(),
        backend.get_susceptances(),
        backend.get_phase_shift_mask(),
        backend.get_base_mva(),
    )

    busses = backend.net.get_buses()
    injections = backend.net.get_injections()
    injections["tie_line_id"] = backend.net.get_boundary_lines()["tie_line_id"]
    injections = injections[(injections.tie_line_id == "") | (injections.tie_line_id.isna())]
    busses["p"] = injections.groupby("bus_id")["p"].sum()
    busses["p"] = busses["p"].fillna(0)
    nodal_injections = busses["p"].loc[backend.get_node_ids()].values
    shift_angles = backend.get_shift_angles()[0, backend.get_phase_shift_mask()]
    loadflow = ptdf @ nodal_injections
    loadflow += psdf @ shift_angles

    # different sign convention in pypowsybl loadflow results
    assert np.allclose(loadflow, -loadflow_ref)

    pypowsybl.loadflow.run_ac(net, get_cgmes_distributed_slack_parameters())
    ac_loadflow_ref = net.get_branches()["p1"].loc[backend.get_branch_ids()].values

    # different sign convention in pypowsybl loadflow results
    ac_loadflow = loadflow + backend.get_ac_dc_mismatch()[0, :]
    assert np.allclose(ac_loadflow, -ac_loadflow_ref)


def test_double_limits_match_ac_validation_metrics(tmp_path: Path) -> None:
    grid_file = tmp_path / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    basic_node_breaker_network_powsybl().save(grid_file)
    importer_parameters = CgmesImporterParameters(
        grid_model_file=grid_file,
        data_folder=tmp_path,
        area_settings=AreaSettings(
            cutoff_voltage=1,
            control_area=[""],
            view_area=[""],
            nminus1_area=[""],
            dso_trafo_factors=LimitAdjustmentParameters(),
            dso_trafo_weight=1.0,
            border_line_factors=LimitAdjustmentParameters(),
            border_line_weight=1.0,
        ),
        double_limits=DoubleLimits(lower=0.6, upper=0.8),
    )
    preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)

    filesystem = DirFileSystem(str(tmp_path))
    _, static_information, network_data = load_grid(filesystem, lf_params=get_cgmes_distributed_slack_parameters())
    net = pypowsybl.network.load(grid_file)
    nminus1_definition = extract_nminus1_definition(network_data)

    (n_0, n_1), success = run_solver_symmetric(
        default_topology(static_information.solver_config),
        None,
        None,
        static_information.dynamic_information,
        static_information.solver_config,
        lambda loadflow_results: (loadflow_results.n_0_matrix, loadflow_results.n_1_matrix),
    )
    assert np.all(success)

    validation_results = run_contingency_analysis_powsybl(
        net=net,
        n_minus_1_definition=nminus1_definition,
        job_id="test_double_limits",
        timestep=0,
        method="dc",
        polars=True,
        security_analysis_params=pypowsybl.security.Parameters(
            load_flow_parameters=get_cgmes_distributed_slack_parameters()
        ),
    )
    n_0_validation, n_1_validation, validation_success = extract_solver_matrices_polars(
        validation_results, nminus1_definition=nminus1_definition, timestep=0
    )
    assert np.all(validation_success)
    assert np.allclose(-n_0[0, 0], n_0_validation)
    assert np.allclose(-n_1[0, 0], n_1_validation)

    base_case = next(contingency for contingency in nminus1_definition.contingencies if contingency.is_basecase())
    # A DC analysis: its overloads are compared as overload energy in MW, like the DC solver measures them
    metrics = compute_metrics(validation_results, base_case_id=base_case.id, include_overload_energy=True)
    branch_limits = static_information.dynamic_information.branch_limits
    solver_overload = get_overload_energy_n_1_matrix(
        n_1[0], choose_max_mw_flow(branch_limits, "overload_energy_artificial_limit_n_1")
    )
    assert np.isclose(solver_overload, metrics["overload_energy_artificial_limit_n_1"])
    assert not np.isclose(metrics["overload_energy_artificial_limit_n_1"], metrics["overload_energy_permanent_n_1"])


def test_lodf(preprocessed_powsybl_data_folder: Path) -> None:
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    # This folder is built straight from the backend without an importer run, so it holds only the
    # DC-owned definition that write_aux_data derives; the canonical one is an importer artifact.
    nminus1_definition = load_nminus1_definition(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["dc_nminus1_definition_file_path"]
    )
    runner = PowsyblRunner()
    runner.replace_grid(net)
    runner.store_nminus1_definition(nminus1_definition)
    lf_res = runner.run_dc_loadflow([], [])
    n_0, n_1, success = extract_solver_matrices_polars(
        loadflow_results=lf_res,
        nminus1_definition=nminus1_definition,
        timestep=0,
    )
    assert np.all(success)
    n_0 = n_0
    n_1 = n_1

    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    outage_idx = 63
    branch_to_outage = static_information.dynamic_information.branches_to_fail[outage_idx]

    lodf, success = calc_lodf(
        branch_to_outage=branch_to_outage,
        ptdf=static_information.dynamic_information.ptdf,
        from_node=static_information.dynamic_information.from_node,
        to_node=static_information.dynamic_information.to_node,
        branches_monitored=static_information.dynamic_information.branches_monitored,
    )
    assert np.all(success)

    base_loadflow = static_information.dynamic_information.ptdf @ static_information.dynamic_information.nodal_injections[0]
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(base_loadflow, -n_0)

    diff_flow = lodf * base_loadflow[branch_to_outage]
    n_1_loadflow = base_loadflow + diff_flow

    # different sign convention in pypowsybl loadflow results
    assert np.allclose(n_1_loadflow, -n_1[outage_idx])


def test_injection_outages_match(preprocessed_powsybl_data_folder: Path) -> None:
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    lf_params = load_lf_params(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])

    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    dynamic_information = static_information.dynamic_information

    nminus1_def = extract_nminus1_definition(network_data)
    outaged_injections = [
        cont for cont in nminus1_def.contingencies if not cont.is_basecase() and cont.elements[0].kind == "injection"
    ]
    pypowsybl.loadflow.run_dc(net, lf_params)

    assert len(outaged_injections) == dynamic_information.n_inj_failures
    assert (
        len(outaged_injections)
        == dynamic_information.nonrel_injection_outage_deltap.shape[1]
        + dynamic_information.relevant_injection_outage_idx.shape[0]
    )
    assert (
        len(outaged_injections)
        == dynamic_information.nonrel_injection_outage_node.shape[0]
        + dynamic_information.relevant_injection_outage_idx.shape[0]
    )

    injections = net.get_injections()
    all_delta_p = get_all_injection_outage_deltap(
        injection_outage_deltap=dynamic_information.nonrel_injection_outage_deltap,
        relevant_injections=dynamic_information.relevant_injections,
        relevant_injection_outage_idx=dynamic_information.relevant_injection_outage_idx,
        relevant_injection_outage_sub=dynamic_information.relevant_injection_outage_sub,
    )
    for i, inj in enumerate(outaged_injections):
        assert inj.elements[0].id in injections.index
        assert np.isclose(
            injections.loc[inj.elements[0].id, "p"],
            -all_delta_p[0, i],
        )


def test_loadflows_match(preprocessed_powsybl_data_folder: Path) -> None:
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    lf_params = load_lf_params(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    (n_0, n_1), success = run_solver_symmetric(
        default_topology(static_information.solver_config),
        None,
        None,
        static_information.dynamic_information,
        static_information.solver_config,
        lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )
    n_0 = n_0[0, 0]
    n_1 = n_1[0, 0]
    assert np.all(success)

    runner = PowsyblRunner(lf_params=lf_params)
    runner.replace_grid(net)
    runner.store_action_set(extract_action_set(network_data))
    nminus1_def = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_def)

    res_ref = runner.run_dc_loadflow([], [])
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(
        loadflow_results=res_ref,
        nminus1_definition=runner.nminus1_definition,
        timestep=0,
    )

    assert np.all(success)
    n_0_ref = n_0_ref
    n_1_ref = n_1_ref

    assert n_0.shape == n_0_ref.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(-n_0, n_0_ref)
    assert n_1.shape == n_1_ref.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(-n_1, n_1_ref)


def test_loadflows_match_bat_hvdc_shunt_svc(complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder: Path) -> None:
    preprocessed_powsybl_data_folder = complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    lf_params = load_lf_params(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    (n_0, n_1), success = run_solver_symmetric(
        topologies=default_topology(static_information.solver_config),
        disconnections=None,
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )

    n_0 = n_0[0, 0]
    n_1 = n_1[0, 0]
    assert np.all(success)

    runner = PowsyblRunner(lf_params=lf_params)
    runner.replace_grid(net)
    runner.store_action_set(extract_action_set(network_data))
    nminus1_def = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_def)

    res_ref = runner.run_dc_loadflow([], [])
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(
        loadflow_results=res_ref,
        nminus1_definition=runner.nminus1_definition,
        timestep=0,
    )

    assert np.all(success)
    n_0_ref = n_0_ref
    n_1_ref = n_1_ref

    assert n_0.shape == n_0_ref.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(-n_0, n_0_ref)
    assert n_1.shape == n_1_ref.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(-n_1, n_1_ref)


def test_loadflows_match_ucte(basic_ucte_data_folder: Path) -> None:
    preprocessed_powsybl_data_folder = basic_ucte_data_folder
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    lf_params = load_lf_params(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])

    (n_0, n_1), success = run_solver_symmetric(
        topologies=default_topology(static_information.solver_config),
        disconnections=None,
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )

    n_0 = n_0[0, 0]
    n_1 = n_1[0, 0]
    assert np.all(success)

    runner = PowsyblRunner(lf_params=lf_params)
    runner.replace_grid(net)
    runner.store_action_set(extract_action_set(network_data))
    nminus1_def = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_def)

    res_ref = runner.run_dc_loadflow([], [])
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(
        loadflow_results=res_ref,
        nminus1_definition=runner.nminus1_definition,
        timestep=0,
    )

    assert np.all(success)
    n_0_ref = n_0_ref
    n_1_ref = n_1_ref

    assert n_0.shape == n_0_ref.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(-n_0, n_0_ref)
    assert n_1.shape == n_1_ref.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(-n_1, n_1_ref)


def test_n_0_results_with_disconnection_match_powsybl(data_folder: Path) -> None:
    # Backend that monitors every branch. This makes sure N-2 safe branches are not made only N-1 safe by removing
    # the fallback branches from the monitored branches
    class MonitorAllBranchesBackend(PowsyblBackend):
        def get_branch_loading_constraints(self) -> list[LoadingConstraint]:
            return [LoadingConstraint.RELIEVE] * len(super().get_branch_loading_constraints())

    backend = MonitorAllBranchesBackend(DirFileSystem(str(data_folder)))
    network_data = preprocess(backend)
    static_information = convert_to_jax(network_data)
    static_information = replace(
        static_information,
        solver_config=replace(static_information.solver_config, batch_size_bsdf=1, batch_size_injection=1),
    )
    dynamic_information = static_information.dynamic_information
    solver_config = static_information.solver_config

    n_branch = np.sum(solver_config.branches_per_sub.val).item()
    branch_topologies = jnp.zeros((solver_config.batch_size_bsdf, n_branch), dtype=bool)
    branch_topology_batch = convert_topo_sel_sorted(branch_topologies, solver_config.branches_per_sub)
    action_index_topo, _ = convert_topo_to_action_set_index(
        topologies=branch_topology_batch,
        branch_actions=dynamic_information.action_set,
        extend_action_set=False,
    )

    n_2_safe_mask = find_n_minus_2_safe_branches(
        from_node=np.array(dynamic_information.from_node),
        to_node=np.array(dynamic_information.to_node),
        number_of_branches=dynamic_information.ptdf.shape[0],
        number_of_nodes=dynamic_information.ptdf.shape[1],
    )
    assert np.any(n_2_safe_mask)

    # Disconnect the first disconnectable line
    disconnectable_branches = np.asarray(dynamic_information.disconnectable_branches)
    disconnection_index = next(
        index for index, branch in enumerate(disconnectable_branches) if network_data.branch_types[branch] == "LINE"
    )
    disconnected_branch_id = network_data.branch_ids[disconnectable_branches[disconnection_index]]
    disconnection_batch = jnp.full((solver_config.batch_size_bsdf, 1), disconnection_index, dtype=int)
    inj_topology_batch = jnp.zeros(
        (
            solver_config.batch_size_bsdf,
            action_index_topo.action.shape[1],
            dynamic_information.generators_per_sub.max().item(),
        ),
        dtype=bool,
    )

    lf_res, success = compute_symmetric_batch(
        action_index_topo,
        disconnection_batch,
        inj_topology_batch,
        nodal_inj_start_options=None,
        dynamic_information=dynamic_information,
        solver_config=solver_config,
    )
    assert jnp.all(success)
    solver_loadflow = np.asarray(lf_res.n_0_matrix)[0, 0]

    # The disconnection must change the flows for the comparison to test it
    assert abs(backend.net.get_branches()["p1"].loc[disconnected_branch_id]) > 1.0
    backend.net.update_lines(id=disconnected_branch_id, connected1=False, connected2=False)
    dc_results = pypowsybl.loadflow.run_dc(backend.net, backend.lf_params)
    assert dc_results[0].status == pypowsybl.loadflow.ComponentStatus.CONVERGED
    monitored_branch_ids = [network_data.branch_ids[branch] for branch in np.asarray(dynamic_information.branches_monitored)]
    assert disconnected_branch_id in monitored_branch_ids
    # A disconnected branch has no flow in pypowsybl, and zero flow in the solver
    powsybl_loadflow = backend.net.get_branches()["p1"].loc[monitored_branch_ids].fillna(0.0).values

    assert solver_loadflow.shape == powsybl_loadflow.shape
    # different sign convention in pypowsybl loadflow results
    assert np.allclose(solver_loadflow, -powsybl_loadflow)
