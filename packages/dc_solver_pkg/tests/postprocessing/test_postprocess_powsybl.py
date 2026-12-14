# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import gc
import json
from copy import deepcopy
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import polars as pl
import pypowsybl
import pypowsybl.loadflow.impl
import pypowsybl.loadflow.impl.loadflow
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem
from jax_dataclasses import replace
from pypowsybl.network import Network
from tests.network_data_pickle import load_network_data
from toop_engine_contingency_analysis.compute_metrics import compute_metrics
from toop_engine_contingency_analysis.pypowsybl import get_full_nminus1_definition_powsybl
from toop_engine_contingency_analysis.pypowsybl.contingency_analysis_powsybl import PowsyblBranchLimitCache
from toop_engine_dc_solver.example_grids import complex_grid_with_nminus1_definition_data_folder
from toop_engine_dc_solver.export.export import get_node_breaker_updates_from_action_set
from toop_engine_dc_solver.jax.compute_batch import compute_symmetric_batch
from toop_engine_dc_solver.jax.injections import default_injection
from toop_engine_dc_solver.jax.inputs import load_static_information
from toop_engine_dc_solver.jax.static_information_utils import update_static_information
from toop_engine_dc_solver.jax.topology_computations import (
    default_topology,
)
from toop_engine_dc_solver.jax.topology_looper import run_solver_symmetric
from toop_engine_dc_solver.jax.types import ActionIndexComputations, NodalInjOptimResults, NodalInjStartOptions
from toop_engine_dc_solver.postprocess.apply_asset_topo_powsybl import apply_node_breaker_updates
from toop_engine_dc_solver.postprocess.postprocess_powsybl import (
    PowsyblRunner,
    apply_disconnections,
    apply_topology,
    compute_cross_coupler_flows,
)
from toop_engine_dc_solver.postprocess.validate_loadflow_results import (
    LoadflowValidationParameters,
    validate_loadflow_results,
)
from toop_engine_dc_solver.preprocess.convert_to_jax import convert_to_jax, load_grid
from toop_engine_dc_solver.preprocess.network_data import (
    extract_action_set,
    extract_busbar_outage_ids,
    extract_nminus1_definition,
    load_lf_params,
)
from toop_engine_dc_solver.preprocess.powsybl.powsybl_backend import PowsyblBackend
from toop_engine_dc_solver.preprocess.preprocess import PreprocessParameters
from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_nminus1_definition,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_grid_helpers.powsybl.powsybl_helpers import balance_grid
from toop_engine_interfaces.asset_topology.applied_topology import RealizedTopology
from toop_engine_interfaces.asset_topology.simplified_runtime_topology import to_simplified_bus_group
from toop_engine_interfaces.folder_structure import (
    OUTPUT_FILE_NAMES,
    POSTPROCESSING_PATHS,
    PREPROCESSING_PATHS,
)
from toop_engine_interfaces.loadflow_result_helpers_polars import (
    extract_node_matrices_polars,
    extract_solver_matrices_polars,
)
from toop_engine_interfaces.loadflow_results_polars import LoadflowResultsPolars
from toop_engine_interfaces.nminus1_definition import (
    Contingency,
    GridElement,
    MonitoredElement,
    Nminus1Definition,
    load_nminus1_definition,
)
from toop_engine_interfaces.node_breaker_update import NodeBreakerUpdate, SwitchRole
from toop_engine_interfaces.stored_action_set import ActionSet, PSTRange, load_action_set


def test_apply_topology(preprocessed_powsybl_data_folder: Path) -> None:
    # Load grid, network data and topology
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    action_set = extract_action_set(network_data)
    post_process_file_path = (
        preprocessed_powsybl_data_folder
        / POSTPROCESSING_PATHS["dc_optimizer_snapshots_path"]
        / OUTPUT_FILE_NAMES["multiple_topologies"]
    )
    with open(post_process_file_path, "r", encoding="utf-8") as f:
        res_json = json.load(f)

    for i in range(10):
        action = res_json["best_topos"][i]["actions"]

        # Apply the topology
        net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
        n_buses_before = len(net.get_buses())
        _ = apply_topology(net, action, action_set)
        assert len(net.get_buses()) == n_buses_before + len(action)

        assert sum(net.get_switches()["open"]) == len(action)

        # Check that the loadflow still converges
        dc_res = pypowsybl.loadflow.run_dc(net)
        assert dc_res[0].status == pypowsybl.loadflow.ComponentStatus.CONVERGED


def _load_node_breaker_runner(data_folder: Path) -> tuple[PowsyblRunner, Network, ActionSet]:
    """Set up a runner on the preprocessed node-breaker example grid."""
    net = pypowsybl.network.load(data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = load_network_data(data_folder / "network_data.pkl")
    action_set = extract_action_set(network_data)
    runner = PowsyblRunner(lf_params=load_lf_params(data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"]))
    runner.replace_grid(deepcopy(net))
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(extract_nminus1_definition(network_data))
    return runner, net, action_set


def _switch_states(net: Network) -> pd.Series:
    return net.get_switches(attributes=["open"])["open"].sort_index()


def test_apply_topology_applies_exported_switch_updates_on_node_breaker_grid(
    node_breaker_grid_preprocessed_data_folder: Path,
) -> None:
    _, net, action_set = _load_node_breaker_runner(node_breaker_grid_preprocessed_data_folder)
    # Action 0 of the example grid is the starting configuration, action 1 switches
    expected = get_node_breaker_updates_from_action_set(action_set=action_set, actions=[1])
    assert not expected.switch_updates.empty

    result = apply_topology(net=net, actions=[1], action_set=action_set)

    assert isinstance(result, NodeBreakerUpdate)
    assert result.switch_updates.equals(expected.switch_updates)
    applied_states = _switch_states(net).loc[expected.switch_updates["grid_model_id"]]
    assert applied_states.tolist() == expected.switch_updates["open"].tolist()


def _human_node_breaker_update(open_by_switch: dict[str, bool], pst_updates: pd.DataFrame) -> NodeBreakerUpdate:
    """Build an update that does not come from the action set, as an operator would edit it.

    Every switch gets the role breaker, the role does not change what is applied.
    """
    return NodeBreakerUpdate(
        switch_updates=pd.DataFrame(
            {
                "grid_model_id": pd.Series(list(open_by_switch), dtype=object),
                "open": pd.Series(list(open_by_switch.values()), dtype=bool),
                "role": pd.Series([SwitchRole.ASSET_BREAKER] * len(open_by_switch), dtype=object),
                "metadata_index": pd.Series([0] * len(open_by_switch), dtype=int),
            }
        ),
        pst_updates=pst_updates.assign(metadata_index=0),
        metadata=pd.DataFrame(
            {
                "metadata_index": [0],
                "origin": ["human"],
                "action_set_index": pd.array([None], dtype="Int64"),
                "station_name": [None],
                "voltage_level": [None],
            }
        ),
    )


def test_apply_node_breaker_updates_sets_switches_and_pst_taps() -> None:
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    switches = net.get_switches(attributes=["open"])
    switch_id = str(switches.index[~switches["open"]][0])
    # TWT is a PST at tap 15
    node_breaker_updates = _human_node_breaker_update(
        {switch_id: True}, pd.DataFrame({"grid_model_id": ["TWT"], "tap": [3]})
    )

    apply_node_breaker_updates(net, node_breaker_updates)

    assert net.get_switches(attributes=["open"]).loc[switch_id, "open"]
    assert net.get_phase_tap_changers(attributes=["tap"]).loc["TWT", "tap"] == 3


# A two-winding transformer of micro_grid_be without a phase tap changer
MICRO_GRID_BE_TRANSFORMER_WITHOUT_PHASE_TAP_CHANGER = "b94318f6-6d24-4f56-96b9-df2531ad6543"


def test_apply_node_breaker_updates_raises_when_the_transformer_has_no_phase_tap_changer() -> None:
    net = pypowsybl.network.create_micro_grid_be_network()
    node_breaker_updates = _human_node_breaker_update(
        {}, pd.DataFrame({"grid_model_id": [MICRO_GRID_BE_TRANSFORMER_WITHOUT_PHASE_TAP_CHANGER], "tap": [3]})
    )

    with pytest.raises(ValueError, match=f"{MICRO_GRID_BE_TRANSFORMER_WITHOUT_PHASE_TAP_CHANGER} has no phase tap changer"):
        apply_node_breaker_updates(net, node_breaker_updates)


def test_powsybl_runner_builds_base_grid_plus_exported_update_when_topology_has_disconnections(
    node_breaker_grid_preprocessed_data_folder: Path,
) -> None:
    runner, net, action_set = _load_node_breaker_runner(node_breaker_grid_preprocessed_data_folder)
    actions = [1]
    # Only one end of L1 is in a bus group, so the export opens one breaker where net.disconnect opens both line ends
    disconnections = [0]
    exported = get_node_breaker_updates_from_action_set(
        action_set=action_set, actions=actions, disconnections=disconnections
    )
    expected_net = deepcopy(net)
    expected_net.update_switches(
        id=exported.switch_updates["grid_model_id"].tolist(), open=exported.switch_updates["open"].tolist()
    )

    topology_net = runner.build_topology_network(actions, disconnections)

    assert _switch_states(topology_net).equals(_switch_states(expected_net))


def test_powsybl_runner_last_action_info_is_exported_update_when_topology_has_disconnections(
    node_breaker_grid_preprocessed_data_folder: Path,
) -> None:
    runner, _, action_set = _load_node_breaker_runner(node_breaker_grid_preprocessed_data_folder)
    actions = [1]
    # Only one end of L1 is in a bus group, so the export opens one breaker where net.disconnect opens both line ends
    disconnections = [0]
    exported = get_node_breaker_updates_from_action_set(
        action_set=action_set, actions=actions, disconnections=disconnections
    )

    _ = runner.run_dc_loadflow(actions, disconnections)
    last_action_info = runner.get_last_action_info()

    assert isinstance(last_action_info, NodeBreakerUpdate)
    assert last_action_info.switch_updates.equals(exported.switch_updates)
    assert last_action_info.pst_updates.empty


def _four_substations_pst_runner() -> tuple[PowsyblRunner, str, int]:
    """Set up a runner on a node-breaker grid with one controllable PST and no bus groups.

    Returns the runner, the PST id and its low tap, which differs from its current tap.
    """
    net = pypowsybl.network.create_four_substations_node_breaker_network()
    phase_tap_changers = net.get_phase_tap_changers(attributes=["tap", "low_tap", "high_tap"])
    pst_id = str(phase_tap_changers.index[0])
    low_tap = int(phase_tap_changers.loc[pst_id, "low_tap"])
    action_set = ActionSet.model_construct(
        starting_bus_groups=[],
        simplified_starting_bus_groups=[],
        connectable_branches=[],
        disconnectable_branches=[],
        pst_ranges=[
            PSTRange(
                id=pst_id,
                type="TWO_WINDINGS_TRANSFORMER",
                name="",
                kind="branch",
                starting_tap=int(phase_tap_changers.loc[pst_id, "tap"]),
                low_tap=low_tap,
                high_tap=int(phase_tap_changers.loc[pst_id, "high_tap"]),
            )
        ],
        hvdc_ranges=[],
        local_actions=[],
    )
    runner = PowsyblRunner(lf_params=get_cgmes_distributed_slack_parameters())
    runner.replace_grid(net)
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(get_full_nminus1_definition_powsybl(net))

    assert low_tap != int(phase_tap_changers.loc[pst_id, "tap"])
    return runner, pst_id, low_tap


def test_powsybl_runner_last_action_info_holds_pst_taps_when_only_psts_change_on_node_breaker_grid() -> None:
    runner, pst_id, low_tap = _four_substations_pst_runner()

    _ = runner.run_dc_loadflow([], [], [low_tap])
    last_action_info = runner.get_last_action_info()

    assert isinstance(last_action_info, NodeBreakerUpdate)
    assert last_action_info.switch_updates.empty
    assert last_action_info.pst_updates.to_dict(orient="records") == [
        {"grid_model_id": pst_id, "tap": low_tap, "metadata_index": 0}
    ]
    assert last_action_info.metadata[["metadata_index", "origin", "action_set_index"]].to_dict(orient="records") == [
        {"metadata_index": 0, "origin": "pst_setpoint", "action_set_index": 0}
    ]


def test_powsybl_runner_builds_network_with_pst_tap_when_only_psts_change_on_node_breaker_grid() -> None:
    runner, pst_id, low_tap = _four_substations_pst_runner()

    topology_net = runner.build_topology_network([], [], [low_tap])

    assert topology_net.get_phase_tap_changers(attributes=["tap"]).loc[pst_id, "tap"] == low_tap


def test_apply_topology_bus_branch_uses_simplified_bus_groups_directly(
    case14_data_with_asset_topo: tuple[Path, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that bus-branch apply_topology forwards simplified action busgroups directly."""
    grid_path, (_, runtime_topology) = case14_data_with_asset_topo
    starting_bus_groups = runtime_topology.bus_groups
    simplified_bus_groups = [to_simplified_bus_group(bus_group) for bus_group in starting_bus_groups]
    action_set = ActionSet.model_construct(
        starting_bus_groups=starting_bus_groups,
        simplified_starting_bus_groups=simplified_bus_groups,
        connectable_branches=[],
        disconnectable_branches=[],
        pst_ranges=[],
        hvdc_ranges=[],
        local_actions=simplified_bus_groups,
    )
    observed_bus_groups = []

    monkeypatch.setattr(
        "toop_engine_dc_solver.postprocess.postprocess_powsybl.is_node_breaker_grid",
        lambda *_args, **_kwargs: False,
    )

    def fake_apply_topology_bus_branch_bus_groups(_net, input_bus_groups):
        """Capture bus-branch bus_groups passed through apply_topology."""
        observed_bus_groups.extend(input_bus_groups)
        return RealizedTopology(
            bus_groups=list(input_bus_groups),
            coupler_diff=[],
            branch_reassignment_diff=[],
            injection_reassignment_diff=[],
            branch_disconnection_diff=[],
            injection_disconnection_diff=[],
        )

    monkeypatch.setattr(
        "toop_engine_dc_solver.postprocess.postprocess_powsybl.apply_topology_bus_branch_bus_groups",
        fake_apply_topology_bus_branch_bus_groups,
    )

    net = pypowsybl.network.load(grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    result = apply_topology(net=net, actions=[0], action_set=action_set)

    assert isinstance(result, RealizedTopology)
    assert observed_bus_groups == [simplified_bus_groups[0]]


def test_apply_disconnections(preprocessed_powsybl_data_folder: Path) -> None:
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    assert net.get_branches().connected1.iloc[0]
    assert net.get_branches().connected2.iloc[0]

    action_set = ActionSet.model_construct(
        disconnectable_branches=[GridElement(id=net.get_branches().index[0], type="LINE", name="test", kind="branch")]
    )

    disconnections = [0]

    apply_disconnections(net, disconnections, action_set)

    assert not net.get_branches().connected1.iloc[0]
    assert not net.get_branches().connected2.iloc[0]


@pytest.mark.parametrize("fixture_name", ["preprocessed_powsybl_data_folder", "node_breaker_grid_preprocessed_data_folder"])
def test_apply_topology_matches_loadflows(
    request,
    fixture_name: str,
) -> None:
    data_folder = request.getfixturevalue(fixture_name)
    assert isinstance(data_folder, Path)

    net = pypowsybl.network.load(data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = load_network_data(data_folder / "network_data.pkl")
    lf_params = load_lf_params(data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    action_set = extract_action_set(network_data)
    runner = PowsyblRunner(lf_params=lf_params)
    runner.replace_grid(net)
    runner.store_action_set(action_set)
    nminus1_def = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_def)
    static_information = load_static_information(data_folder / PREPROCESSING_PATHS["static_information_file_path"])
    static_information = replace(
        static_information,
        solver_config=replace(static_information.solver_config, batch_size_bsdf=1),
    )
    post_process_file_path = (
        data_folder / POSTPROCESSING_PATHS["dc_optimizer_snapshots_path"] / OUTPUT_FILE_NAMES["multiple_topologies"]
    )
    with open(post_process_file_path, "r", encoding="utf-8") as f:
        optim_res = json.load(f)
    for i in range(len(optim_res["best_topos"])):
        actions = optim_res["best_topos"][i]["actions"]

        (n_0, n_1), success = run_solver_symmetric(
            ActionIndexComputations(action=jnp.array([actions], dtype=int), pad_mask=jnp.array([True])),
            None,
            None,
            static_information.dynamic_information,
            static_information.solver_config,
            lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
        )
        n_0 = np.abs(n_0[0, 0])
        n_1 = np.abs(n_1[0, 0])
        assert np.all(success)

        res = runner.run_dc_loadflow(actions, [])
        assert runner.get_last_action_info() is not None
        n_0_runner, n_1_runner, success = extract_solver_matrices_polars(res, nminus1_def, 0)
        assert np.all(success)
        n_0_runner = np.abs(n_0_runner)
        n_1_runner = np.abs(n_1_runner)
        assert n_0.shape == n_0_runner.shape
        assert np.allclose(n_0, n_0_runner)
        assert n_1.shape == n_1_runner.shape
        assert np.allclose(n_1, n_1_runner)


def test_apply_disconnections_matches_loadflows(
    preprocessed_powsybl_data_folder: Path,
) -> None:
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    lf_params = load_lf_params(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    runner = PowsyblRunner(lf_params=lf_params)
    runner.replace_grid(net)
    runner.store_action_set(extract_action_set(network_data))
    nminus1_definition = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_definition)
    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    static_information = replace(
        static_information,
        solver_config=replace(static_information.solver_config, batch_size_bsdf=1),
    )
    post_process_file_path = (
        preprocessed_powsybl_data_folder
        / POSTPROCESSING_PATHS["dc_optimizer_snapshots_path"]
        / OUTPUT_FILE_NAMES["multiple_topologies"]
    )
    with open(post_process_file_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    for i in range(len(res["best_topos"])):
        disconnections = np.array(res["best_topos"][i]["disconnection"])

        disconnections_repeated = jnp.repeat(
            disconnections[None, :],
            static_information.solver_config.batch_size_bsdf,
            axis=0,
        )
        topo = default_topology(static_information.solver_config)
        inj = default_injection(
            n_splits=topo.action.shape[1],
            max_inj_per_sub=static_information.dynamic_information.max_inj_per_sub,
            batch_size=topo.action.shape[0],
        )

        (n_0, n_1), success = run_solver_symmetric(
            topo,
            disconnections_repeated,
            inj.injection_topology,
            static_information.dynamic_information,
            static_information.solver_config,
            lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
        )
        n_0 = np.abs(n_0[0, 0])
        n_1 = np.abs(n_1[0, 0])
        assert np.all(success)

        ref_result = runner.run_dc_loadflow([], disconnections.tolist())
        n_0_ref, n_1_ref, success = extract_solver_matrices_polars(ref_result, nminus1_definition, 0)
        # assert np.all(success)
        n_0_ref = np.abs(n_0_ref)
        n_1_ref = np.abs(n_1_ref)

        assert n_0.shape == n_0_ref.shape
        assert jnp.allclose(n_0, n_0_ref)
        assert n_1.shape == n_1_ref.shape
        assert jnp.allclose(n_1, n_1_ref)

        single_result = runner.run_dc_n_0([], disconnections.tolist())
        n_0_single, _, _ = extract_solver_matrices_polars(single_result, nminus1_definition, 0)
        n_0_single = np.abs(n_0_single)

        assert n_0_single.shape == n_0_ref.shape
        assert np.allclose(n_0_single, n_0_ref)


@pytest.mark.parametrize(
    ("busbar_id", "atol"),
    [
        pytest.param("BBS2_1", 1e-9, id="BBS2_1"),
        pytest.param(
            "BBS2_2",
            1e-9,
            marks=pytest.mark.xfail(reason="Articulation Busbar that would split the electrical bus"),
            id="BBS2_2",
        ),
        pytest.param("BBS2_3", 1e-9, id="BBS2_3"),
        pytest.param("BBS3_1", 1e-9, id="BBS3_1"),
        pytest.param("BBS3_2", 1e-9, id="BBS3_2"),
        pytest.param("BBS4_1", 1e-9, id="BBS4_1"),
        pytest.param("BBS4_2", 1e-9, id="BBS4_2"),
        pytest.param("BBS5_1", 1e-9, id="BBS5_1"),
    ],
)
def test_busbar_outages_matches_loadflows_node_breaker(
    test_grid_folder_path: Path,
    network_data_test_grid,
    busbar_id: str,
    atol: float,
) -> None:
    net = pypowsybl.network.load(test_grid_folder_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = network_data_test_grid
    lf_params = load_lf_params(test_grid_folder_path / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    action_set = load_action_set(
        test_grid_folder_path / PREPROCESSING_PATHS["action_set_file_path"],
        test_grid_folder_path / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    full_nminus1_definition = load_nminus1_definition(
        test_grid_folder_path / PREPROCESSING_PATHS["dc_nminus1_definition_file_path"]
    )
    # The DC solver models busbar outages its own way, so the busbars are propagated like it does instead of by powsybl
    runner = PowsyblRunner(lf_params=lf_params, dc_solver_propagation=True)
    runner.replace_grid(net)
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(full_nminus1_definition)

    static_information = load_static_information(test_grid_folder_path / PREPROCESSING_PATHS["static_information_file_path"])
    static_information = update_static_information(
        static_informations=(static_information,),
        batch_size=1,
        enable_nodal_inj_optim=False,
        enable_parallel_pst_group_optim=False,
        enable_bb_outage=True,
        bb_outage_as_nminus1=True,
        clip_bb_outage_penalty=False,
        bb_outage_more_islands_penalty=0.0,
    )[0]
    busbar_outage_ids = extract_busbar_outage_ids(network_data)
    assert busbar_outage_ids, "Expected exported busbar outages for the node-breaker grid"
    assert busbar_id in busbar_outage_ids

    (n_0, n_1), success = run_solver_symmetric(
        default_topology(static_information.solver_config),
        None,
        None,
        static_information.dynamic_information,
        static_information.solver_config,
        lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )
    n_0 = np.abs(n_0[0, 0])
    n_1 = np.abs(n_1[0, 0])
    assert np.all(success)

    contingency_order = [
        contingency.id for contingency in full_nminus1_definition.contingencies if not contingency.is_basecase()
    ]
    busbar_row_index = contingency_order.index(busbar_id)
    busbar_contingency = next(
        contingency for contingency in full_nminus1_definition.contingencies if contingency.id == busbar_id
    )
    nminus1_definition = Nminus1Definition(
        monitored_elements=full_nminus1_definition.monitored_elements,
        contingencies=[full_nminus1_definition.contingencies[0], busbar_contingency],
    )
    runner.store_nminus1_definition(full_nminus1_definition)
    lf_results = runner.run_dc_loadflow([], [])
    validate_loadflow_results(
        static_information=static_information,
        nminus1_definition=full_nminus1_definition,
        loadflows=lf_results,
        active_topology_network=net,
        actions=[],
        disconnections=None,
        pst_setpoints=None,
    )
    runner.store_nminus1_definition(nminus1_definition)

    ref_result = runner.run_dc_loadflow([], [])
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(ref_result, nminus1_definition, 0)
    n_0_ref = np.abs(n_0_ref)
    n_1_ref = np.abs(n_1_ref)

    assert n_0.shape == n_0_ref.shape
    assert np.allclose(n_0, n_0_ref)
    assert success_ref.shape == (1,)
    assert success_ref[0]

    n_1_busbar = n_1[busbar_row_index]
    n_1_ref_busbar = n_1_ref[0]

    assert n_1_busbar.shape == n_1_ref_busbar.shape
    assert np.allclose(n_1_busbar, n_1_ref_busbar, atol=atol, rtol=0.0)


@pytest.mark.parametrize(
    ("busbar_id", "atol"),
    [
        pytest.param("BBS2_1", 1e-9, id="BBS2_1"),
        pytest.param("BBS2_3", 1e-9, id="BBS2_3"),
        pytest.param(
            "BBS3_1",
            1e-9,
            id="BBS3_1",
            marks=pytest.mark.xfail(reason="Does not contain 4 non-bridging branches -> no actions"),
        ),
        pytest.param(
            "BBS3_2",
            1e-9,
            id="BBS3_2",
            marks=pytest.mark.xfail(reason="Does not contain 4 non-bridging branches -> no actions"),
        ),
        pytest.param(
            "BBS4_1", 1e-9, id="BBS4_1", marks=pytest.mark.xfail(reason="Does not contain 4 branches -> no actions")
        ),
        pytest.param(
            "BBS4_2", 1e-9, id="BBS4_2", marks=pytest.mark.xfail(reason="Does not contain 4 branches -> no actions")
        ),
        pytest.param(
            "BBS5_1",
            1e-9,
            id="BBS5_1",
            marks=pytest.mark.xfail(reason="islanded bus."),
        ),
    ],
)
def test_busbar_outages_matches_loadflows_node_breaker_with_splits(
    test_grid_folder_path: Path,
    network_data_test_grid,
    busbar_id: str,
    atol: float,
) -> None:
    net = pypowsybl.network.load(test_grid_folder_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = network_data_test_grid
    lf_params = load_lf_params(test_grid_folder_path / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    action_set = load_action_set(
        test_grid_folder_path / PREPROCESSING_PATHS["action_set_file_path"],
        test_grid_folder_path / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    full_nminus1_definition = load_nminus1_definition(
        test_grid_folder_path / PREPROCESSING_PATHS["dc_nminus1_definition_file_path"]
    )
    # The DC solver models busbar outages its own way, so the busbars are propagated like it does instead of by powsybl
    runner = PowsyblRunner(lf_params=lf_params, dc_solver_propagation=True)
    runner.replace_grid(net)
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(full_nminus1_definition)

    static_information = load_static_information(test_grid_folder_path / PREPROCESSING_PATHS["static_information_file_path"])
    static_information = update_static_information(
        static_informations=(static_information,),
        batch_size=1,
        enable_nodal_inj_optim=False,
        enable_parallel_pst_group_optim=False,
        enable_bb_outage=True,
        bb_outage_as_nminus1=True,
        clip_bb_outage_penalty=False,
        bb_outage_more_islands_penalty=0.0,
    )[0]

    busbar_outage_ids = extract_busbar_outage_ids(network_data)
    assert busbar_outage_ids, "Expected exported busbar outages for the node-breaker grid"
    assert busbar_id in busbar_outage_ids

    bus_group_id = next(
        bus_group.bus_group_id
        for bus_group in action_set.starting_bus_groups
        if any(busbar.grid_model_id == busbar_id for busbar in bus_group.busbars)
    )
    action_index = (
        next(
            action_idx
            for action_idx, bus_group in enumerate(action_set.local_actions)
            if bus_group.bus_group_id == bus_group_id
        )
        + 1
    )
    topology = ActionIndexComputations(action=jnp.array([[action_index]], dtype=int), pad_mask=jnp.array([True]))

    (n_0, n_1), success = run_solver_symmetric(
        topology,
        None,
        None,
        static_information.dynamic_information,
        static_information.solver_config,
        lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )
    n_0 = np.abs(n_0[0, 0])
    n_1 = np.abs(n_1[0, 0])
    assert np.all(success)

    contingency_order = [
        contingency.id for contingency in full_nminus1_definition.contingencies if not contingency.is_basecase()
    ]
    busbar_row_index = contingency_order.index(busbar_id)
    busbar_contingency = next(
        contingency for contingency in full_nminus1_definition.contingencies if contingency.id == busbar_id
    )
    nminus1_definition = Nminus1Definition(
        monitored_elements=full_nminus1_definition.monitored_elements,
        contingencies=[full_nminus1_definition.contingencies[0], busbar_contingency],
    )
    runner.store_nminus1_definition(nminus1_definition)

    ref_result = runner.run_dc_loadflow([action_index], [])
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(ref_result, nminus1_definition, 0)
    n_0_ref = np.abs(n_0_ref)
    n_1_ref = np.abs(n_1_ref)

    assert n_0.shape == n_0_ref.shape
    assert np.allclose(n_0, n_0_ref)
    assert success_ref.shape == (1,)
    assert success_ref[0]

    n_1_busbar = n_1[busbar_row_index]
    n_1_ref_busbar = n_1_ref[0]

    assert n_1_busbar.shape == n_1_ref_busbar.shape
    assert np.allclose(n_1_busbar, n_1_ref_busbar, atol=atol, rtol=0.0)


# Busbar contingencies of the input N-1 definition: one of a relevant station, one of a non-relevant station.
INPUT_BUSBAR_OUTAGES = {"C_BB_VL_MV_1_1": "VL_MV_1_1", "C_BB_VL_NL_2_380_1_1": "VL_NL_2_380_1_1"}


@pytest.fixture(scope="module")
def complex_grid_with_input_busbar_outages_data_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The complex grid imported with an input N-1 definition that declares busbar contingencies (journey A)."""
    folder = tmp_path_factory.mktemp("complex_grid_input_busbar_outages")
    nminus1_definition = create_complex_grid_nminus1_definition()
    busbar_contingencies = [
        Contingency(id=contingency_id, elements=[GridElement(id=busbar_id, type="BUSBAR_SECTION", kind="bus")])
        for contingency_id, busbar_id in INPUT_BUSBAR_OUTAGES.items()
    ]
    complex_grid_with_nminus1_definition_data_folder(
        folder,
        nminus1_definition.model_copy(update={"contingencies": [*nminus1_definition.contingencies, *busbar_contingencies]}),
    )
    return folder


@pytest.mark.parametrize(
    "data_path_fixture",
    [
        pytest.param("create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path", id="mask"),
        pytest.param("complex_grid_with_input_busbar_outages_data_path", id="input_definition"),
    ],
)
def test_busbar_outages_matches_loadflows_complex_grid(request: pytest.FixtureRequest, data_path_fixture: str) -> None:
    data_folder = request.getfixturevalue(data_path_fixture)
    lf_params = load_lf_params(data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    backend = PowsyblBackend(DirFileSystem(str(data_folder)), lf_params=lf_params)
    _info, static_information, network_data = load_grid(
        data_folder_dirfs=DirFileSystem(str(data_folder)),
        pandapower=False,
        parameters=PreprocessParameters(preprocess_bb_outages=True),
    )
    action_set = load_action_set(
        data_folder / PREPROCESSING_PATHS["action_set_file_path"],
        data_folder / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    nminus1_definition = load_nminus1_definition(data_folder / PREPROCESSING_PATHS["dc_nminus1_definition_file_path"])
    busbar_outage_ids = extract_busbar_outage_ids(network_data)
    assert busbar_outage_ids

    selected_busbar_ids = [
        busbar.grid_model_id
        for bus_group in network_data.simplified_bb_outage_topology.bus_groups
        for busbar in bus_group.busbars
        if busbar.grid_model_id in busbar_outage_ids
    ]
    assert selected_busbar_ids

    static_information = update_static_information(
        static_informations=(static_information,),
        batch_size=1,
        enable_nodal_inj_optim=False,
        enable_parallel_pst_group_optim=False,
        enable_bb_outage=True,
        bb_outage_as_nminus1=True,
        clip_bb_outage_penalty=False,
        bb_outage_more_islands_penalty=0.0,
    )[0]

    busbar_contingencies = {
        contingency.id: [element.id for element in contingency.elements]
        for contingency in nminus1_definition.contingencies
        if any(element.kind == "bus" for element in contingency.elements)
    }
    if data_path_fixture == "complex_grid_with_input_busbar_outages_data_path":
        assert busbar_contingencies == {
            contingency_id: [busbar_id] for contingency_id, busbar_id in INPUT_BUSBAR_OUTAGES.items()
        }
    else:
        assert set(selected_busbar_ids).issubset(busbar_contingencies)

    # The DC solver models busbar outages its own way, so the busbars are propagated like it does instead of by powsybl
    runner = PowsyblRunner(lf_params=lf_params, dc_solver_propagation=True)
    runner.replace_grid(pypowsybl.network.load(data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]))
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(nminus1_definition)

    loadflow_results = runner.run_dc_loadflow([], [])
    validate_loadflow_results(
        static_information=static_information,
        nminus1_definition=nminus1_definition,
        loadflows=loadflow_results,
        active_topology_network=runner.build_topology_network([], []),
        actions=[],
        disconnections=[],
        validation_parameters=LoadflowValidationParameters(atol=1e-9, rtol=1e-9),
    )


@pytest.mark.parametrize(
    "fixture_name",
    [
        "three_node_pst_example_data_folder",
        "create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path",
        "complex_grid_battery_hvdc_svc_3w_trafo_linear_1_0_data_folder",
        "complex_grid_battery_hvdc_svc_3w_trafo_linear_1_1_data_folder",
        "complex_grid_battery_hvdc_svc_3w_trafo_linear_0_1_data_folder",
    ],
)
def test_change_pst_matches_loadflows(
    request,
    fixture_name: str,
) -> None:
    preprocessed_powsybl_data_folder = request.getfixturevalue(fixture_name)
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    # The saved parameters of the grid, which the DC preprocessing ran with as well
    lf_params = load_lf_params(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    runner = PowsyblRunner(lf_params=lf_params)
    runner.replace_grid(net)
    runner.store_action_set(extract_action_set(network_data))
    nminus1_definition = extract_nminus1_definition(network_data)

    pypowsybl.loadflow.run_dc(net)
    balance_grid(net, "dc", lf_params)
    n_0_no_pst_direct = net.get_branches().loc[network_data.branch_ids][network_data.monitored_branch_mask].p1.values

    runner.store_nminus1_definition(nminus1_definition)
    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    di = static_information.dynamic_information
    solver_config = replace(
        static_information.solver_config,
        batch_size_bsdf=1,
    )
    assert di.nodal_injection_information is not None, "Grid should have nodal injection information for this test"

    n_pst = len(di.nodal_injection_information.pst_n_taps)
    pst_n_taps = di.nodal_injection_information.pst_n_taps
    low_taps = di.nodal_injection_information.grid_model_low_tap

    solver_res_no_pst, success_dc_no_pst = compute_symmetric_batch(
        topology_batch=default_topology(solver_config),
        disconnection_batch=None,
        injections=None,
        nodal_inj_start_options=None,
        dynamic_information=di,
        solver_config=solver_config,
    )
    assert np.all(success_dc_no_pst), "DC solver without PST changes should succeed"

    n_0_no_pst = -solver_res_no_pst.n_0_matrix[0, 0]
    n_1_no_pst = -solver_res_no_pst.n_1_matrix[0, 0]

    runner_res_no_pst = runner.run_dc_loadflow([], [], None)
    n_0_runner_no_pst, n_1_runner_no_pst, success_ref = extract_solver_matrices_polars(
        runner_res_no_pst, nminus1_definition, 0
    )

    assert np.all(success_ref), "Pypowsybl runner without PST changes should succeed"

    assert np.allclose(n_0_no_pst_direct, n_0_runner_no_pst), "Runner should match direct pypowsybl computation"
    assert np.allclose(n_0_runner_no_pst, n_0_no_pst), "Runner should match direct pypowsybl computation"
    assert np.allclose(n_1_runner_no_pst, n_1_no_pst), "Runner should match direct pypowsybl computation"

    assert di.nodal_injection_information is not None, "Grid should have nodal injection information for this test"

    valid_mask = jnp.arange(di.nodal_injection_information.pst_tap_values.shape[1])[None, :] < pst_n_taps[:, None]
    first_susceptance = di.nodal_injection_information.pst_tap_susceptance_values[:, :1]
    nonlinear_mask = jnp.any(
        valid_mask & (di.nodal_injection_information.pst_tap_susceptance_values != first_susceptance),
        axis=1,
    )

    # Get PST branch IDs from the action set (which knows about controllable PSTs)
    action_set = extract_action_set(network_data)
    pst_indices = [pst.id for pst in action_set.pst_ranges]

    if bool(np.any(np.array(nonlinear_mask))):
        tap_scenarios = [jnp.minimum(di.nodal_injection_information.starting_tap_idx + 1, pst_n_taps - 1)]
    else:
        tap_scenarios = [
            jnp.minimum(di.nodal_injection_information.starting_tap_idx + 1, pst_n_taps - 1),
            jnp.where(jnp.arange(n_pst) % 2 == 0, 0, pst_n_taps - 1),
            jnp.where(jnp.arange(n_pst) % 2 == 0, pst_n_taps - 1, 0),
        ]

    for rel_taps in tap_scenarios:
        abs_taps = rel_taps + low_taps
        solver_res, success_dc = compute_symmetric_batch(
            topology_batch=default_topology(solver_config),
            disconnection_batch=None,
            injections=None,
            nodal_inj_start_options=NodalInjStartOptions(
                previous_results=NodalInjOptimResults(pst_tap_idx=rel_taps[None, None, :]),
                precision_percent=jnp.array(0.0),
            ),
            dynamic_information=di,
            solver_config=solver_config,
        )
        assert np.all(success_dc), "DC solver with PST changes should succeed"

        net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
        balance_grid(net, "dc", lf_params)
        net.update_phase_tap_changers(id=pst_indices, tap=np.array(abs_taps).tolist())
        pypowsybl.loadflow.run_dc(net)
        n_0_direct = net.get_branches().loc[network_data.branch_ids][network_data.monitored_branch_mask].p1.values

        assert not np.allclose(n_0_no_pst, n_0_direct), "PST must change the loadflow results"

        runner_res = runner.run_dc_loadflow([], [], np.array(abs_taps).tolist())
        n_0_runner_pst, n_1_runner_pst, success_ref = extract_solver_matrices_polars(runner_res, nminus1_definition, 0)
        assert np.all(success_ref), "Pypowsybl runner with PST changes should succeed"

        n_0_with_pst = -solver_res.n_0_matrix[0, 0]
        n_1_with_pst = -solver_res.n_1_matrix[0, 0]

        assert np.allclose(n_0_direct, n_0_runner_pst, atol=1e-9, rtol=0.0)
        assert np.allclose(n_0_runner_pst, n_0_with_pst, atol=1e-9, rtol=0.0), (
            "Runner should match direct pypowsybl computation"
        )
        assert np.allclose(np.abs(n_1_runner_pst), np.abs(n_1_with_pst), atol=1e-9, rtol=0.0), (
            "N-1 with PST changes should match"
        )


def test_nonlinear_pst_extreme_taps_change_loadflow_and_succeed(
    create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path: Path,
) -> None:
    preprocessed_powsybl_data_folder = create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    di = static_information.dynamic_information
    solver_config = replace(static_information.solver_config, batch_size_bsdf=1)
    assert di.nodal_injection_information is not None
    valid_mask = (
        jnp.arange(di.nodal_injection_information.pst_tap_values.shape[1])[None, :]
        < di.nodal_injection_information.pst_n_taps[:, None]
    )
    first_susceptance = di.nodal_injection_information.pst_tap_susceptance_values[:, :1]
    nonlinear_mask = jnp.any(
        valid_mask & (di.nodal_injection_information.pst_tap_susceptance_values != first_susceptance),
        axis=1,
    )
    assert bool(np.any(np.array(nonlinear_mask)))

    base_res, base_success = compute_symmetric_batch(
        topology_batch=default_topology(solver_config),
        disconnection_batch=None,
        injections=None,
        nodal_inj_start_options=None,
        dynamic_information=di,
        solver_config=solver_config,
    )
    assert np.all(base_success)
    n_0_base = -base_res.n_0_matrix[0, 0]

    pst_n_taps = di.nodal_injection_information.pst_n_taps
    low_taps = di.nodal_injection_information.grid_model_low_tap
    n_pst = len(pst_n_taps)
    extreme_scenarios = [
        jnp.where(jnp.arange(n_pst) % 2 == 0, 0, pst_n_taps - 1),
        jnp.where(jnp.arange(n_pst) % 2 == 0, pst_n_taps - 1, 0),
    ]

    runner = PowsyblRunner(
        lf_params=load_lf_params(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    )
    runner.load_base_grid(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    runner.store_action_set(extract_action_set(network_data))
    runner.store_nminus1_definition(extract_nminus1_definition(network_data))

    for rel_taps in extreme_scenarios:
        abs_taps = (rel_taps + low_taps).astype(int)
        solver_res, success_dc = compute_symmetric_batch(
            topology_batch=default_topology(solver_config),
            disconnection_batch=None,
            injections=None,
            nodal_inj_start_options=NodalInjStartOptions(
                previous_results=NodalInjOptimResults(pst_tap_idx=rel_taps[None, None, :]),
                precision_percent=jnp.array(0.0),
            ),
            dynamic_information=di,
            solver_config=solver_config,
        )
        assert np.all(success_dc)

        runner_res = runner.run_dc_loadflow([], [], np.array(abs_taps).tolist())
        n_0_runner_pst, n_1_runner_pst, success_ref = extract_solver_matrices_polars(
            runner_res,
            extract_nminus1_definition(network_data),
            0,
        )
        assert np.all(success_ref)

        n_0_with_pst = -solver_res.n_0_matrix[0, 0]
        n_1_with_pst = -solver_res.n_1_matrix[0, 0]
        assert np.isfinite(n_0_with_pst).all()
        assert np.isfinite(n_0_runner_pst).all()
        assert not np.allclose(n_0_base, n_0_runner_pst), "Extreme PST taps should change the reference loadflow"
        assert not np.allclose(n_0_base, n_0_with_pst), "Extreme PST taps should change the solver loadflow"
        assert np.allclose(n_0_runner_pst, n_0_with_pst, atol=1e-9, rtol=0.0)
        assert np.allclose(np.abs(n_1_runner_pst), np.abs(n_1_with_pst), atol=1e-9, rtol=0.0)


def test_runner_load_from_fs(preprocessed_powsybl_data_folder: Path) -> None:
    runner = PowsyblRunner()
    runner.load_base_grid(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    runner2 = PowsyblRunner()
    runner2.load_base_grid_fs(
        LocalFileSystem(), preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    )
    assert runner.net.get_buses().equals(runner2.net.get_buses())


def test_powsybl_runner(preprocessed_powsybl_data_folder: Path) -> None:
    runner = PowsyblRunner()
    runner.load_base_grid(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    nminus1_def = load_nminus1_definition(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["dc_nminus1_definition_file_path"]
    )
    action_set = load_action_set(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["action_set_file_path"],
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    runner.store_nminus1_definition(nminus1_def)
    runner.store_action_set(action_set)

    res = runner.run_dc_loadflow([], [])
    n_0, n_1, success = extract_solver_matrices_polars(res, nminus1_def, 0)
    assert np.all(success)

    res_single = runner.run_dc_n_0([], [])
    n_0_single, _, _ = extract_solver_matrices_polars(res_single, nminus1_def, 0)
    assert np.allclose(n_0, n_0_single)
    assert n_0.shape == n_0_single.shape

    res_ac = runner.run_ac_loadflow([], [])
    n_0_ac, n_1_ac, success_ac = extract_solver_matrices_polars(res_ac, nminus1_def, 0)
    # TODO find out why last generator outage does not converge on AC
    # assert np.all(success_ac)
    assert np.sum(success_ac) > 0, "At least one AC loadflow should have converged"
    assert success_ac.shape == success.shape
    assert n_0.shape == n_0_ac.shape
    assert n_1.shape == n_1_ac.shape

    # Try the distributed version
    runner = PowsyblRunner(n_processes=2)
    runner.load_base_grid(preprocessed_powsybl_data_folder / "grid.xiidm")
    runner.store_nminus1_definition(nminus1_def)
    runner.store_action_set(action_set)

    # Work against out-of-memory errors on CI
    gc.collect()
    res_mp = runner.run_dc_loadflow([], [])
    n_0_mp, n_1_mp, success_mp = extract_solver_matrices_polars(res_mp, nminus1_def, 0)
    assert np.all(success_mp)

    assert n_0.shape == n_0_mp.shape
    assert np.allclose(n_0, n_0_mp)
    assert n_1.shape == n_1_mp.shape
    assert np.allclose(n_1, n_1_mp)


@pytest.mark.parametrize("disconnections", [[], [0]], ids=["unsplit", "one_disconnection"])
@pytest.mark.parametrize("method", ["ac", "dc"])
def test_powsybl_runner_with_limit_violations_matches_monitored_runner(
    create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path: Path, method: str, disconnections: list[int]
) -> None:
    """With use_limit_violations, the runner gives the overloads of the monitored runner, for AC and DC.

    Runs on the complex node breaker grid with the limits of the importer.

    The contingencies are then only in the violation table, the base case is still monitored. For DC this guards the
    slack handling: the runner bakes the N-0 slack into the grid like the monitored runner, otherwise powsybl would
    redistribute the injection a generator outage loses and the overloads would differ.
    """
    data_folder = create_complex_grid_battery_hvdc_svc_3w_trafo_linear_0_0_data_path
    nminus1_definition = load_nminus1_definition(data_folder / PREPROCESSING_PATHS["dc_nminus1_definition_file_path"])
    action_set = load_action_set(
        data_folder / PREPROCESSING_PATHS["action_set_file_path"],
        data_folder / PREPROCESSING_PATHS["action_set_diff_path"],
    )

    def run(use_limit_violations: bool) -> LoadflowResultsPolars:
        runner = PowsyblRunner(use_limit_violations=use_limit_violations)
        runner.load_base_grid(data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
        runner.store_nminus1_definition(nminus1_definition)
        runner.store_action_set(action_set)
        return runner.run_loadflow_single_timestep([], disconnections, method=method)

    monitored = run(use_limit_violations=False)
    from_table = run(use_limit_violations=True)

    base_case_id = nminus1_definition.base_case.id
    is_base_case = pl.col("contingency") == base_case_id
    assert not monitored.uses_limit_violations
    assert from_table.uses_limit_violations
    assert from_table.branch_results.filter(~is_base_case).collect().is_empty(), "contingencies are only in the table"

    branch_key = ["element", "side"]
    pl.testing.assert_frame_equal(
        from_table.branch_results.filter(is_base_case).select(*branch_key, "i").collect().sort(branch_key),
        monitored.branch_results.filter(is_base_case).select(*branch_key, "i").collect().sort(branch_key),
        check_exact=False,
        rel_tol=1e-6,
        abs_tol=1e-6,
    )
    pl.testing.assert_frame_equal(
        from_table.converged.select("contingency", "status").collect().sort("contingency"),
        monitored.converged.select("contingency", "status").collect().sort("contingency"),
    )

    compared = [
        "overload_current_permanent_n_0",
        "overload_current_permanent_n_1",
        "critical_branch_count_permanent_n_1",
    ]
    expected = compute_metrics(monitored, base_case_id=base_case_id)
    actual = compute_metrics(from_table, base_case_id=base_case_id)
    assert expected["overload_current_permanent_n_1"] > 0, "the grid has N-1 overloads to compare"
    assert {name: actual[name] for name in compared} == pytest.approx(
        {name: expected[name] for name in compared}, rel=1e-6, abs=1e-6
    )


def test_powsybl_runner_reuses_branch_limit_cache_for_contingency_only_updates(
    preprocessed_powsybl_data_folder: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built_monitored_branches: list[list[str]] = []
    built_caches: list[PowsyblBranchLimitCache] = []
    seen_caches: list[PowsyblBranchLimitCache | None] = []

    runner = PowsyblRunner()
    net = pypowsybl.network.load(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])

    monkeypatch.setattr(
        "toop_engine_dc_solver.postprocess.postprocess_powsybl.is_node_breaker_grid",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        "toop_engine_dc_solver.postprocess.postprocess_powsybl.get_current_branch_limits_for_powsybl",
        lambda *_args, **_kwargs: "current-limits",
    )
    monkeypatch.setattr(
        "toop_engine_dc_solver.postprocess.postprocess_powsybl.fingerprint_current_limits_for_powsybl",
        lambda *_args, **_kwargs: "current-fingerprint",
    )

    def fake_build_branch_limit_cache(net, monitored_branches, chosen_limit="permanent_limit") -> PowsyblBranchLimitCache:
        del net, chosen_limit
        built_monitored_branches.append(list(monitored_branches))
        cache = PowsyblBranchLimitCache(
            chosen_limit="permanent_limit",
            monitored_branches=tuple(monitored_branches),
            current_limit_fingerprint="current-fingerprint",
            branch_limits=pd.DataFrame(),
        )
        built_caches.append(cache)
        return cache

    def fake_run_contingency_analysis_powsybl(**kwargs) -> LoadflowResultsPolars:
        seen_caches.append(kwargs.get("branch_limit_cache"))
        return LoadflowResultsPolars(
            job_id="test_job",
            branch_results=pl.LazyFrame(),
            node_results=pl.LazyFrame(),
            va_diff_results=pl.LazyFrame(),
            regulating_element_results=pl.LazyFrame(),
            converged=pl.LazyFrame(),
        )

    monkeypatch.setattr(
        "toop_engine_dc_solver.postprocess.postprocess_powsybl.build_branch_limit_cache",
        fake_build_branch_limit_cache,
    )
    monkeypatch.setattr(
        "toop_engine_dc_solver.postprocess.postprocess_powsybl.run_contingency_analysis_powsybl",
        fake_run_contingency_analysis_powsybl,
    )

    runner.replace_grid(net)
    assert built_monitored_branches == []

    runner.store_nminus1_definition(
        Nminus1Definition(
            monitored_elements=[MonitoredElement(id="line_a", kind="branch", type="LINE")],
            contingencies=[Contingency(id="BASECASE", elements=[])],
            id_type="powsybl",
        )
    )

    assert built_monitored_branches == [["line_a"]]
    assert runner.branch_limit_cache is built_caches[0]

    runner.store_nminus1_definition(
        Nminus1Definition(
            monitored_elements=[MonitoredElement(id="line_a", kind="branch", type="LINE")],
            contingencies=[Contingency(id="BASECASE", elements=[]), Contingency(id="other", elements=[])],
            id_type="powsybl",
        )
    )

    assert built_monitored_branches == [["line_a"]]
    assert runner.branch_limit_cache is built_caches[0]

    _ = runner.run_ac_loadflow([], [])
    assert seen_caches == [built_caches[0]]

    runner.store_nminus1_definition(
        Nminus1Definition(
            monitored_elements=[MonitoredElement(id="line_b", kind="branch", type="LINE")],
            contingencies=[Contingency(id="BASECASE", elements=[])],
            id_type="powsybl",
        )
    )

    assert built_monitored_branches == [["line_a"], ["line_b"]]
    assert runner.branch_limit_cache is built_caches[1]

    runner.replace_grid(net)

    assert built_monitored_branches == [["line_a"], ["line_b"], ["line_b"]]
    assert runner.branch_limit_cache is built_caches[2]


def test_compute_cross_coupler_flows(preprocessed_powsybl_data_folder: Path) -> None:
    fs_dir = DirFileSystem(str(preprocessed_powsybl_data_folder))
    backend = PowsyblBackend(fs_dir)
    net = backend.net
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")
    action_set = extract_action_set(network_data)
    post_process_file_path = (
        preprocessed_powsybl_data_folder
        / POSTPROCESSING_PATHS["dc_optimizer_snapshots_path"]
        / OUTPUT_FILE_NAMES["multiple_topologies"]
    )
    with open(post_process_file_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    actions = res["best_topos"][0]["actions"]

    cross_coupler_p_ref, _, success = compute_cross_coupler_flows(
        net, actions, action_set, get_cgmes_distributed_slack_parameters(), "dc"
    )
    assert np.all(success)
    assert cross_coupler_p_ref.shape == (len(actions),)

    static_information = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )

    static_information = replace(
        static_information,
        solver_config=replace(
            static_information.solver_config,
            batch_size_bsdf=1,
        ),
    )

    cc_flows, success = run_solver_symmetric(
        topologies=ActionIndexComputations(
            action=jnp.array([actions], dtype=int),
            pad_mask=jnp.array([True]),
        ),
        disconnections=None,
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda lf_res: lf_res.cross_coupler_flows,
    )
    cc_flows = cc_flows[0, :, 0]

    assert cc_flows.shape == cross_coupler_p_ref.shape
    assert np.allclose(np.abs(cc_flows), np.abs(cross_coupler_p_ref))


@pytest.mark.parametrize(
    "data_folder_fixture", ["preprocessed_powsybl_data_folder", "node_breaker_grid_preprocessed_data_folder"]
)
def test_compute_n_1_ac(data_folder_fixture: str, request) -> None:
    data_folder = request.getfixturevalue(data_folder_fixture)

    network_data = load_network_data(data_folder / "network_data.pkl")
    grid_file_path = Path(data_folder) / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    runner = PowsyblRunner()
    runner.load_base_grid(grid_file_path)
    runner.store_action_set(extract_action_set(network_data))
    nminus1_definition = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_definition)
    switches = [elem for elem in nminus1_definition.monitored_elements if elem.kind == "switch"]
    # Open a switch for va_diff results
    runner.net.open_switch(switches[0].id)
    net = runner.net
    res = runner.run_ac_loadflow([], [])
    n_0, n_1, success = extract_solver_matrices_polars(
        loadflow_results=res,
        nminus1_definition=nminus1_definition,
        timestep=0,
    )
    vm_n0, va_n0, vm_n1, va_n1 = extract_node_matrices_polars(
        node_results=res.node_results,
        timestep=0,
        basecase="BASECASE",
        contingencies=[cont.id for cont in nminus1_definition.contingencies if cont.is_basecase() is False],
        monitored_nodes=[element for element in nminus1_definition.monitored_elements if element.kind == "bus"],
    )
    assert n_1.shape[0] == sum(network_data.outaged_branch_mask) + len(network_data.multi_outage_types) + sum(
        network_data.outaged_injection_mask
    )

    assert n_1.shape[1] == sum(network_data.monitored_branch_mask)

    outaged_branch_types = np.array(network_data.branch_types)[network_data.outaged_branch_mask]
    outaged_branch_ids = [
        elem.id for contingency in nminus1_definition.contingencies for elem in contingency.elements if elem.kind == "branch"
    ]
    monitored_node_ids = [elem.id for elem in nminus1_definition.monitored_elements if elem.kind == "bus"]
    assert vm_n1.shape == (n_1.shape[0], len(monitored_node_ids))
    assert va_n1.shape == (n_1.shape[0], len(monitored_node_ids))

    va_diff_res = res.va_diff_results

    open_switches = net.get_switches(attributes=["open", "bus_breaker_bus1_id", "bus_breaker_bus2_id"]).query("open")
    monitored_switches = [
        elem.id for elem in nminus1_definition.monitored_elements if elem.kind == "switch" and elem.id in open_switches.index
    ]

    cases = va_diff_res.select("contingency").unique().collect()["contingency"].to_numpy()

    if len(monitored_switches) > 0:
        assert "BASECASE" in cases, "Basecase should be present in the va_diff_results if there are monitored switches"

    elements = va_diff_res.select("element").unique().collect()["element"].to_numpy()
    assert all([switch_id in elements for switch_id in monitored_switches]), (
        "All existing monitored switches should show up in the va_diff_results"
    )
    if monitored_switches:
        assert all([cont.id in cases for cont in nminus1_definition.contingencies if not cont.is_basecase()]), (
            "All contingencies should show up in the va_diff_results"
        )

    assert all([outage_id in elements for outage_id in outaged_branch_ids]), (
        "All outaged branches should show up in the va_diff_results"
    )

    monitored_branches = [elem.id for elem in nminus1_definition.monitored_elements if elem.kind == "branch"]
    original_branches = net.get_branches(attributes=["bus_breaker_bus1_id", "bus_breaker_bus2_id", "bus1_id", "bus2_id"])

    n0_res, *_ = pypowsybl.loadflow.run_ac(net, get_cgmes_distributed_slack_parameters())
    lf_params = deepcopy(get_cgmes_distributed_slack_parameters())
    # Fix the slack to always use the same bus as in the base case
    lf_params.read_slack_bus = False
    lf_params.provider_parameters["slackBusSelectionMode"] = "NAME"
    lf_params.provider_parameters["slackBusesIds"] = n0_res.reference_bus_id
    lf_params.provider_parameters["alwaysUpdateNetwork"] = "true"
    for i, unique_id in enumerate(outaged_branch_ids):
        outage_net = deepcopy(net)
        was_connected = outage_net.disconnect(unique_id)
        result, *_ = pypowsybl.loadflow.run_ac(outage_net, lf_params)
        if result.status != pypowsybl.loadflow.ComponentStatus.CONVERGED:
            assert not success[i], f"Loadflow for outage {unique_id} should not have converged"
            continue
        branches = outage_net.get_branches(attributes=["p1", "bus_breaker_bus1_id", "bus_breaker_bus2_id"])
        monitored_loadflows = branches.loc[monitored_branches, "p1"].fillna(0.0).values
        # Compare the first time step only
        assert n_1[i].shape == monitored_loadflows.shape
        if was_connected:
            assert np.allclose(
                np.abs(n_1[i]),
                np.abs(monitored_loadflows),
                atol=1,  # Allow some tolerance for numerical differences # TODO find out why this is needed
            )
        else:
            np.allclose(
                np.abs(n_0),
                np.abs(monitored_loadflows),
            )
        buses = outage_net.get_bus_breaker_view_buses(attributes=["v_mag", "v_angle", "bus_id"])
        buses.loc[buses.bus_id == "", ["v_mag", "v_angle"]] = np.nan, np.nan
        busbars = outage_net.get_busbar_sections(attributes=["v", "angle", "bus_id"]).rename(
            columns={"v": "v_mag", "angle": "v_angle"}
        )
        all_buses = pd.concat([buses, busbars], axis=0)
        monitored_buses = all_buses.reindex(monitored_node_ids, fill_value=np.nan)
        # Compare the voltage results
        monitored_buses.loc[monitored_buses.bus_id == "", ["v_mag", "v_angle"]] = np.nan, np.nan
        assert np.allclose(vm_n1[i], monitored_buses.v_mag.values, equal_nan=True, atol=1e-3)
        assert np.allclose(va_n1[i], monitored_buses.v_angle.values, equal_nan=True, atol=1e-1)

        # Compare the va_diff_results
        for switch_id, row in open_switches.loc[monitored_switches].iterrows():
            va_diff = (
                va_diff_res.filter(
                    (pl.col("timestep") == 0) & (pl.col("contingency") == unique_id) & (pl.col("element") == switch_id)
                )
                .collect()["va_diff"]
                .item()
                or np.nan
            )
            va_diff_expected = buses.loc[row["bus_breaker_bus1_id"]].v_angle - buses.loc[row["bus_breaker_bus2_id"]].v_angle

            assert np.isclose(va_diff, va_diff_expected, atol=1e-3, equal_nan=True), (
                f"Va Diff does not match for switch {switch_id} in outage {unique_id}"
            )
        bus_1 = original_branches.loc[unique_id, "bus1_id"]
        bus_2 = original_branches.loc[unique_id, "bus2_id"]
        electrical_buses = outage_net.get_buses(attributes=["v_mag", "v_angle"])
        va_diff = electrical_buses.loc[bus_1].v_angle - electrical_buses.loc[bus_2].v_angle

        lf_res_va_diff = (
            va_diff_res.filter(
                (pl.col("timestep") == 0) & (pl.col("contingency") == unique_id) & (pl.col("element") == unique_id)
            )
            .collect()["va_diff"]
            .item()
        )
        assert np.isclose(va_diff, lf_res_va_diff, atol=1e-1), "Va Diff does not match for branch outage"

    offset = len(outaged_branch_types)

    # Test multi outages
    multi_outages = [elem for elem in nminus1_definition.contingencies if len(elem.elements) > 1]
    for i, contingency in enumerate(multi_outages):
        unique_id = contingency.id
        outage_net = deepcopy(net)
        for outage in contingency.elements:
            outage_net.disconnect(outage.id)
        result, *_ = pypowsybl.loadflow.run_ac(outage_net, lf_params)
        if result.status != pypowsybl.loadflow.ComponentStatus.CONVERGED.value:
            assert not success[0, i + offset], f"Loadflow for outage {unique_id} should not have converged"
        branches = outage_net.get_branches(attributes=["p1", "bus_breaker_bus1_id", "bus_breaker_bus2_id"])
        monitored_loadflows = branches.loc[monitored_branches, "p1"].fillna(0.0)
        # Compare the first time step only
        assert n_1[i + offset].shape == monitored_loadflows.shape
        assert np.allclose(
            np.abs(n_1[i + offset]),
            np.abs(monitored_loadflows),
            atol=1e-2,  # Allow some tolerance for numerical differences # TODO find out why this is needed
        )
        buses = outage_net.get_bus_breaker_view_buses(attributes=["v_mag", "v_angle"])
        busbars = outage_net.get_busbar_sections(attributes=["v", "angle"]).rename(
            columns={"v": "v_mag", "angle": "v_angle"}
        )
        all_buses = pd.concat([buses, busbars], axis=0)
        monitored_buses = all_buses.reindex(monitored_node_ids, fill_value=np.nan)
        # Compare the voltage results
        assert np.allclose(vm_n1[i + offset], monitored_buses.v_mag.values, equal_nan=True)
        assert np.allclose(va_n1[i + offset], monitored_buses.v_angle.values, equal_nan=True, atol=1e-4)

        # Compare the va_diff_results
        for switch_id, row in open_switches.loc[monitored_switches].iterrows():
            va_diff = (
                va_diff_res.filter(
                    (pl.col("timestep") == 0) & (pl.col("contingency") == unique_id) & (pl.col("element") == unique_id)
                )
                .collect()["va_diff"]
                .item()
            )
            va_diff_expected = buses.loc[row["bus_breaker_bus1_id"]].v_angle - buses.loc[row["bus_breaker_bus2_id"]].v_angle
            assert np.isclose(va_diff, va_diff_expected, atol=1e-4), (
                f"Va Diff does not match for switch {switch_id} in outage {unique_id}"
            )


def test_n0_in_ac_unsplit(preprocessed_powsybl_data_folder: Path) -> None:
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")

    static_information_dc = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    (n_0_dc, n_1_dc), success_dc = run_solver_symmetric(
        topologies=default_topology(static_information_dc.solver_config),
        disconnections=None,
        injections=None,
        dynamic_information=static_information_dc.dynamic_information,
        solver_config=static_information_dc.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )
    assert np.all(success_dc)

    # Run the unsplit topology with N-0 in AC
    static_information = convert_to_jax(
        network_data=network_data,
        ac_dc_interpolation=1.0,
    )

    (n_0, n_1), success = run_solver_symmetric(
        topologies=default_topology(static_information.solver_config),
        disconnections=None,
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )
    assert np.all(success)

    assert n_0.shape == n_0_dc.shape
    assert n_1.shape == n_1_dc.shape
    assert not np.allclose(n_0, n_0_dc)
    assert not np.allclose(n_1, n_1_dc)

    # First batch, first timestep
    n_0 = n_0[0, 0]
    n_1 = n_1[0, 0]
    n_0_dc = n_0_dc[0, 0]
    n_1_dc = n_1_dc[0, 0]

    runner = PowsyblRunner()
    runner.load_base_grid(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    nminus1_def = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_def)
    runner.store_action_set(extract_action_set(network_data))
    ref = runner.run_ac_loadflow([], [])
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(ref, nminus1_def, 0)
    assert np.sum(success_ref) > len(success_ref) / 2, "At least half of the AC loadflows should have converged"

    assert len(success_ref) == len(n_1_ref)
    assert n_0.shape == n_0_ref.shape
    assert np.allclose(np.abs(n_0), np.abs(n_0_ref))
    assert n_1.shape == n_1_ref.shape

    # Look only at successful loadflows
    n_1_ref = n_1_ref[success_ref]
    n_1 = n_1[success_ref]
    n_1_dc = n_1_dc[success_ref]

    # We assume that the N-1 loadflows on AC are closer
    ac_dist = np.abs(n_1) - np.abs(n_1_ref)
    dc_dist = np.abs(n_1_dc) - np.abs(n_1_ref)

    ac_better = np.abs(ac_dist) < np.abs(dc_dist)
    dc_better = np.abs(dc_dist) < np.abs(ac_dist)

    assert np.sum(ac_better) > np.sum(dc_better)


# @pytest.mark.skip(reason="It's not guaranteed that the N-0 in AC must be better after splits than the pure DC approach")
@pytest.mark.parametrize("topo_idx", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
def test_n0_in_ac_split_ignoring_disconnections(preprocessed_powsybl_data_folder: Path, topo_idx: int) -> None:
    # TODO Validate if this is a meaningful way to test this
    # Due to the random nature of the topologies, this may or may not fail. We need a better way to test this.
    # For most random seeds, this should have at least more than 50% success rate. If this suddenly drops to 0% you
    # probably broke something
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")

    post_process_file_path = (
        preprocessed_powsybl_data_folder
        / POSTPROCESSING_PATHS["dc_optimizer_snapshots_path"]
        / OUTPUT_FILE_NAMES["multiple_topologies"]
    )
    with open(post_process_file_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    topo_data = res["best_topos"][topo_idx]
    actions = topo_data["actions"]

    static_information_dc = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    (n_0_dc, n_1_dc), success_dc = run_solver_symmetric(
        topologies=ActionIndexComputations(action=jnp.array([actions], dtype=int), pad_mask=jnp.array([True])),
        disconnections=None,
        injections=None,
        dynamic_information=static_information_dc.dynamic_information,
        solver_config=static_information_dc.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )
    assert np.all(success_dc)

    # Run the unsplit topology with N-0 in AC
    static_information = convert_to_jax(
        network_data=network_data,
        ac_dc_interpolation=1.0,
    )

    (n_0, n_1), success = run_solver_symmetric(
        topologies=ActionIndexComputations(action=jnp.array([actions], dtype=int), pad_mask=jnp.array([True])),
        disconnections=None,
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )
    assert np.all(success)

    assert n_0.shape == n_0_dc.shape
    assert n_1.shape == n_1_dc.shape
    assert not np.allclose(n_0, n_0_dc)
    assert not np.allclose(n_1, n_1_dc)

    # First batch, first timestep
    n_0 = n_0[0, 0]
    n_1 = n_1[0, 0]
    n_0_dc = n_0_dc[0, 0]
    n_1_dc = n_1_dc[0, 0]

    runner = PowsyblRunner()
    runner.load_base_grid(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    nminus1_def = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_def)
    runner.store_action_set(extract_action_set(network_data))
    ref = runner.run_ac_loadflow(actions, [])
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(ref, nminus1_def, 0)
    assert np.sum(success_ref) > len(success_ref) / 2, "At least half of the AC loadflows should have converged"

    assert len(success_ref) == len(n_1_ref)
    assert n_0.shape == n_0_ref.shape
    assert n_1.shape == n_1_ref.shape

    # Look only at successful loadflows
    n_1_ref = n_1_ref[success_ref]
    n_1 = n_1[success_ref]
    n_1_dc = n_1_dc[success_ref]

    # We assume that the N-1 loadflows on AC are closer
    ac_dist = np.abs(n_1) - np.abs(n_1_ref)
    dc_dist = np.abs(n_1_dc) - np.abs(n_1_ref)

    ac_better = np.abs(ac_dist) < np.abs(dc_dist)
    dc_better = np.abs(dc_dist) < np.abs(ac_dist)

    assert np.sum(ac_better) > np.sum(dc_better), "DC Better"
    # Comment this in if you want the test to always fail
    # assert np.sum(dc_better) > np.sum(ac_better), "AC Better"


@pytest.mark.parametrize("topo_idx", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
def test_n0_in_ac_split_with_disconnections(preprocessed_powsybl_data_folder: Path, topo_idx: int) -> None:
    network_data = load_network_data(preprocessed_powsybl_data_folder / "network_data.pkl")

    post_process_file_path = (
        preprocessed_powsybl_data_folder
        / POSTPROCESSING_PATHS["dc_optimizer_snapshots_path"]
        / OUTPUT_FILE_NAMES["multiple_topologies"]
    )
    with open(post_process_file_path, "r", encoding="utf-8") as f:
        res = json.load(f)

    topo_data = res["best_topos"][topo_idx]
    actions = topo_data["actions"]
    disconnections = topo_data["disconnection"]

    static_information_dc = load_static_information(
        preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["static_information_file_path"]
    )
    (n_0_dc, n_1_dc), success_dc = run_solver_symmetric(
        topologies=ActionIndexComputations(action=jnp.array([actions], dtype=int), pad_mask=jnp.array([True])),
        disconnections=jnp.array(disconnections)[None],
        injections=None,
        dynamic_information=static_information_dc.dynamic_information,
        solver_config=static_information_dc.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )

    # Run the unsplit topology with N-0 in AC
    static_information = convert_to_jax(
        network_data=network_data,
        ac_dc_interpolation=1.0,
    )

    (n_0, n_1), success_solver = run_solver_symmetric(
        topologies=ActionIndexComputations(action=jnp.array([actions], dtype=int), pad_mask=jnp.array([True])),
        disconnections=jnp.array(disconnections)[None],
        injections=None,
        dynamic_information=static_information.dynamic_information,
        solver_config=static_information.solver_config,
        aggregate_output_fn=lambda lf_res: (lf_res.n_0_matrix, lf_res.n_1_matrix),
    )

    assert n_0.shape == n_0_dc.shape
    assert n_1.shape == n_1_dc.shape
    assert not np.allclose(n_0, n_0_dc)
    assert not np.allclose(n_1, n_1_dc)

    # First batch, first timestep
    n_0 = n_0[0, 0]
    n_1 = n_1[0, 0]
    n_0_dc = n_0_dc[0, 0]
    n_1_dc = n_1_dc[0, 0]

    runner = PowsyblRunner()
    runner.load_base_grid(preprocessed_powsybl_data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    nminus1_def = extract_nminus1_definition(network_data)
    runner.store_nminus1_definition(nminus1_def)
    runner.store_action_set(extract_action_set(network_data))
    ref = runner.run_ac_loadflow(actions, disconnections)
    n_0_ref, n_1_ref, success_ref = extract_solver_matrices_polars(ref, nminus1_def, 0)
    assert np.sum(success_ref) > len(success_ref) / 2, "At least half of the AC loadflows should have converged"

    assert len(success_ref) == len(n_1_ref)
    assert n_0.shape == n_0_ref.shape
    assert n_1.shape == n_1_ref.shape

    # Look only at successful loadflows
    n_1_ref = n_1_ref[success_ref & success_solver[0]]
    n_1 = n_1[success_ref & success_solver[0]]
    n_1_dc = n_1_dc[success_ref & success_solver[0]]

    # We assume that the N-1 loadflows on AC are closer
    ac_dist = np.abs(n_1) - np.abs(n_1_ref)
    dc_dist = np.abs(n_1_dc) - np.abs(n_1_ref)

    ac_better = np.abs(ac_dist) < np.abs(dc_dist)
    dc_better = np.abs(dc_dist) < np.abs(ac_dist)

    assert np.sum(ac_better) > np.sum(dc_better), "DC Better"
    # Comment this in if you want the test to always fail
    # assert np.sum(dc_better) > np.sum(ac_better), "AC Better"
