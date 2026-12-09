# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from copy import deepcopy
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandapower as pp
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from pandapower.pypower.idx_brch import PF
from tests.network_data_pickle import load_network_data
from toop_engine_dc_solver.jax.compute_batch import compute_symmetric_batch
from toop_engine_dc_solver.jax.injections import default_injection
from toop_engine_dc_solver.jax.inputs import load_static_information
from toop_engine_dc_solver.jax.topology_computations import (
    default_topology,
)
from toop_engine_dc_solver.postprocess.postprocess_pandapower import (
    compute_n_1_dc,
)
from toop_engine_dc_solver.postprocess.postprocess_powsybl import PowsyblRunner
from toop_engine_dc_solver.postprocess.validate_loadflow_results import validate_loadflow_results
from toop_engine_dc_solver.preprocess.convert_to_jax import convert_to_jax, load_grid
from toop_engine_dc_solver.preprocess.network_data import extract_action_set, extract_nminus1_definition
from toop_engine_dc_solver.preprocess.pandapower.pandapower_backend import PandaPowerBackend
from toop_engine_dc_solver.preprocess.preprocess import preprocess
from toop_engine_grid_helpers.pandapower.pandapower_helpers import (
    check_for_splits,
    get_pandapower_branch_loadflow_results_sequence,
    get_pandapower_loadflow_results_in_ppc,
    get_pandapower_loadflow_results_injection,
)
from toop_engine_grid_helpers.pandapower.pandapower_id_helpers import table_id
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_interfaces.folder_structure import (
    CHRONICS_FILE_NAMES,
    PREPROCESSING_PATHS,
)
from toop_engine_interfaces.messages.preprocess.preprocess_commands import PreprocessParameters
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


def test_grid_loadflow_uptodate(oberrhein_data_folder: Path) -> None:
    grid_file_path = oberrhein_data_folder / PREPROCESSING_PATHS["grid_file_path_pandapower"]
    net = pp.from_json(grid_file_path)
    net_copy = deepcopy(net)
    pp.rundcpp(net_copy)
    assert np.allclose(net.res_bus.p_mw.values, net_copy.res_bus.p_mw.values)
    assert np.allclose(net.res_line.p_from_mw, net_copy.res_line.p_from_mw)


def test_n_0_results(oberrhein_data_folder: Path, oberrhein_preprocessed_data_folder: Path) -> None:
    filesystem_dir = DirFileSystem(str(oberrhein_data_folder))
    backend = PandaPowerBackend(filesystem_dir)
    pp.rundcpp(backend.net)

    abs_backend_loadflow = np.abs(backend.net._ppc["internal"]["branch"][backend.get_monitored_branch_mask(), PF].real)

    static_information = load_static_information(
        oberrhein_preprocessed_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    lf_res, success = compute_symmetric_batch(
        default_topology(static_information.solver_config),
        None,
        None,
        nodal_inj_start_options=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
    )
    assert np.all(success)
    n_0 = lf_res.n_0_matrix

    assert np.allclose(abs_backend_loadflow, np.abs(n_0), rtol=1e-3, atol=1e-3)
    # Two batch dimensions, time and batch
    assert abs_backend_loadflow.shape == n_0[0, 0, :].shape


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


@pytest.mark.skip(
    reason="known issue: trafo3w sides (hv/mv/lv) in monitored elements unique_id (e.g. 12%%trafo3w_lv), causing incorrect/duplicated results"
)
def test_nminus1_results_one_timestep(oberrhein_data_folder: Path, oberrhein_preprocessed_data_folder: Path) -> None:
    filesystem_dir = DirFileSystem(str(oberrhein_data_folder))
    backend = PandaPowerBackend(filesystem_dir)
    pp.rundcpp(backend.net)
    network_data = load_network_data(oberrhein_preprocessed_data_folder / "network_data.pkl")
    static_information = load_static_information(
        oberrhein_preprocessed_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    lf_res, success = compute_symmetric_batch(
        default_topology(static_information.solver_config),
        None,
        None,
        nodal_inj_start_options=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
    )
    assert np.all(success)
    n_1 = lf_res.n_1_matrix

    n_1_loadflows = jnp.abs(n_1)

    n_1_ref, _ = compute_n_1_dc(backend.net, network_data)

    n_1_ref = np.abs(n_1_ref)
    assert n_1_loadflows[0, 0].shape == n_1_ref.shape
    assert np.allclose(n_1_loadflows[0, 0], n_1_ref, rtol=1e-3, atol=1e-3)


def test_multi_timestep(oberrhein_data_folder: Path) -> None:
    chronics_path = Path(oberrhein_data_folder) / PREPROCESSING_PATHS["chronics_path"]
    load_p = np.load(chronics_path / "0000" / CHRONICS_FILE_NAMES["load_p"])
    gen_p = np.load(chronics_path / "0000" / CHRONICS_FILE_NAMES["gen_p"])
    sgen_p = np.load(chronics_path / "0000" / CHRONICS_FILE_NAMES["sgen_p"])
    dcline_p = np.load(chronics_path / "0000" / CHRONICS_FILE_NAMES["dcline_p"])

    filesystem_dir = DirFileSystem(str(oberrhein_data_folder))
    backend = PandaPowerBackend(filesystem_dir, chronics_id=0, chronics_slice=slice(0, 3))
    network_data = preprocess(backend)
    static_information = convert_to_jax(network_data)

    loadflows = []
    net = deepcopy(backend.net)
    for timestep in range(3):
        net.load.loc[:, "p_mw"] = load_p[timestep]
        net.gen.loc[:, "p_mw"] = gen_p[timestep]
        net.sgen.loc[:, "p_mw"] = sgen_p[timestep]
        net.dcline.loc[:, "p_mw"] = dcline_p[timestep]
        pp.rundcpp(net)

        abs_backend_loadflow = np.abs(net._ppc["internal"]["branch"][backend.get_monitored_branch_mask(), PF].real)

        loadflows.append(abs_backend_loadflow)

    abs_backend_loadflow = np.stack(loadflows, axis=0)

    unsplit_topo = default_topology(static_information.solver_config)
    unsplit_inj = default_injection(
        n_splits=unsplit_topo.action.shape[1],
        max_inj_per_sub=static_information.dynamic_information.max_inj_per_sub,
        batch_size=unsplit_topo.action.shape[0],
    )

    lf_res, success = compute_symmetric_batch(
        unsplit_topo,
        None,
        unsplit_inj.injection_topology,
        nodal_inj_start_options=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
    )
    assert np.all(success)
    abs_solver_loadflow = np.abs(lf_res.n_0_matrix)
    assert abs_backend_loadflow.shape == abs_solver_loadflow[0, :, :].shape
    assert np.allclose(abs_backend_loadflow, abs_solver_loadflow, rtol=1e-3, atol=1e-3)


def test_extract_loadflow_results(oberrhein_data_folder: Path) -> None:
    filesystem_dir = DirFileSystem(str(oberrhein_data_folder))
    backend = PandaPowerBackend(filesystem_dir)
    network_data = preprocess(backend)
    net = backend.net
    pp.rundcpp(net)

    direct_loadflows = net._ppc["internal"]["branch"][backend.get_monitored_branch_mask(), PF].real
    direct_loadflows = np.abs(direct_loadflows)

    ppc_loadflows = get_pandapower_loadflow_results_in_ppc(net)
    ppc_loadflows = ppc_loadflows[net._ppc["internal"]["branch_is"]]
    ppc_loadflows = ppc_loadflows[backend.get_monitored_branch_mask()]
    ppc_loadflows = np.abs(ppc_loadflows)

    monitored_branch_types = [network_data.branch_types[i] for i in np.flatnonzero(network_data.monitored_branch_mask)]
    monitored_branch_ids = [table_id(network_data.branch_ids[i]) for i in np.flatnonzero(network_data.monitored_branch_mask)]
    sequence_loadflows = get_pandapower_branch_loadflow_results_sequence(
        net, monitored_branch_types, monitored_branch_ids, "active"
    )
    sequence_loadflows = np.abs(sequence_loadflows)

    assert direct_loadflows.shape == ppc_loadflows.shape
    assert direct_loadflows.shape == sequence_loadflows.shape
    assert np.allclose(direct_loadflows, ppc_loadflows)
    assert np.allclose(direct_loadflows, sequence_loadflows)

    isnan = check_for_splits(net, monitored_branch_types, monitored_branch_ids)
    assert isnan is False

    # Check injections
    inj_types = [t for t in network_data.injection_types if t != "PST"]
    inj_ids = [table_id(i) for t, i in zip(network_data.injection_types, network_data.injection_ids) if t != "PST"]

    inj_p = get_pandapower_loadflow_results_injection(net, inj_types, inj_ids)

    assert inj_p.shape == (len(inj_ids),)
    assert np.isclose(np.sum(inj_p), net.res_ext_grid.p_mw.sum())
