# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import time
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandapower as pp
import pandas as pd
import polars as pl
import pypowsybl
import pytest
import structlog
import structlog.testing
from beartype.typing import Optional
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem
from pypowsybl.network import Network
from toop_engine_dc_solver.preprocess.convert_to_jax import load_grid
from toop_engine_grid_helpers.powsybl.example_grids import create_complex_grid_nminus1_definition
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_powsybl_loadflow_parameters, get_single_slack_parameters
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_lf_params_from_fs, save_lf_params_to_fs
from toop_engine_grid_helpers.powsybl.trafo3w_legs import TRAFO3W_LEG_PATTERN, get_trafo3w_id, get_trafo3w_leg_ids
from toop_engine_importer.pandapower_import.preprocessing import modify_constan_z_load
from toop_engine_importer.pypowsybl_import import powsybl_masks, preprocessing
from toop_engine_importer.pypowsybl_import.contingency_from_file import (
    get_all_element_names,
    get_nminus1_definition_element_ids,
)
from toop_engine_importer.pypowsybl_import.data_classes import PreProcessingStatistics
from toop_engine_importer.pypowsybl_import.network_analysis import set_tie_line_boundary_equivalents
from toop_engine_importer.pypowsybl_import.network_reduction import reduce_network_based_on_area_settings
from toop_engine_importer.pypowsybl_import.preprocessing import (
    create_nminus1_definition_from_masks,
    get_master_asset_topology_artifact,
)
from toop_engine_interfaces.asset_topology.asset_topology import MasterAssetTopology
from toop_engine_interfaces.folder_structure import (
    NETWORK_MASK_NAMES,
    PREPROCESSING_PATHS,
)
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    PreprocessParameters,
    Trafo3wLegMonitoring,
    UcteImporterParameters,
)
from toop_engine_interfaces.messages.preprocess.preprocess_heartbeat import (
    PreprocessStage,
)
from toop_engine_interfaces.messages.preprocess.preprocess_results import (
    DynamicInformationStats,
    ImportResult,
)
from toop_engine_interfaces.nminus1_definition import (
    Contingency,
    GridElement,
    LoadingConstraint,
    MonitoredElement,
    Nminus1Definition,
    load_nminus1_definition,
    save_nminus1_definition,
)
from toop_engine_interfaces.status_update import NetworkDataStats

logger = structlog.get_logger(__name__)

ASSET_TOPOLOGY_RUNTIME_STATE_PATH = Path("initial_topology/asset_topology_runtime_state.json")
ASSET_TOPOLOGY_COMPACT_RUNTIME_STATE_PATH = Path("initial_topology/asset_topology_compact_runtime_state.json")
ASSET_TOPOLOGY_RUNTIME_PATH = Path("initial_topology/asset_topology_runtime.json")


def test_save_load_preprocessing_statistics():
    importer_parameters = UcteImporterParameters(
        grid_model_file="uct_file",
        data_folder="files_path",
        white_list_file="files_path/CB_White-Liste.csv",
        black_list_file="files_path/CB_Black-Liste.csv",
        area_settings=AreaSettings(
            cutoff_voltage=220,
            control_area=["D8"],
            view_area=["D2", "D4", "D7", "D8"],
            nminus1_area=["D2", "D4", "D7", "D8"],
        ),
    )

    # test 1 - apply white and black list
    import_result = ImportResult(
        data_folder=Path(""),
    )
    statistics = PreProcessingStatistics(
        id_lists={"relevant_subs": 1},
        import_result=import_result,
        border_current={"3": 3},
        network_changes={"4": 4},
        import_parameter=importer_parameters,
    )
    with TemporaryDirectory() as temp_dir:
        json_test_file = Path(temp_dir) / "test_save_statistics.json"
        preprocessing.save_preprocessing_statistics_filesystem(
            statistics, file_path=json_test_file, filesystem=LocalFileSystem()
        )
        loaded_statistics = preprocessing.load_preprocessing_statistics_filesystem(
            json_test_file, filesystem=LocalFileSystem()
        )
        assert isinstance(loaded_statistics, PreProcessingStatistics)
        assert statistics == loaded_statistics
        assert loaded_statistics.id_lists == statistics.id_lists
        assert loaded_statistics.import_result == statistics.import_result
        assert loaded_statistics.border_current == statistics.border_current
        assert loaded_statistics.network_changes == statistics.network_changes
        assert loaded_statistics.import_parameter == statistics.import_parameter
        assert isinstance(loaded_statistics.import_result, ImportResult)
        assert isinstance(loaded_statistics.import_parameter, UcteImporterParameters)


def test_fill_statistics_for_network_masks(ucte_file, ucte_importer_parameters):
    network = pypowsybl.network.load(ucte_file)

    import_result = ImportResult(
        data_folder=Path(""),
    )
    statistics = PreProcessingStatistics(
        id_lists={},
        import_result=import_result,
        border_current={},
        network_changes={},
    )
    masks = powsybl_masks.create_default_network_masks(network=network)
    preprocessing.fill_statistics_for_network_masks(network=network, statistics=statistics, network_masks=masks)

    assert statistics.import_result == ImportResult(
        data_folder=Path(""),
    )
    assert statistics.border_current == {}
    assert statistics.network_changes == {}
    assert statistics.import_parameter is None
    for key, value in statistics.id_lists.items():
        assert value == []
    lf_result, *_ = pypowsybl.loadflow.run_dc(network)

    masks = powsybl_masks.make_masks(
        network=network, slack_id=lf_result.reference_bus_id, importer_parameters=ucte_importer_parameters
    )
    preprocessing.fill_statistics_for_network_masks(network=network, statistics=statistics, network_masks=masks)
    # Switches are never outaged on their own
    assert statistics.id_lists.pop("switch_for_nminus1") == []
    assert statistics.import_result.n_switch_for_nminus1 == 0
    for key, value in statistics.id_lists.items():
        assert len(value) > 0
        assert isinstance(value, list)
        assert isinstance(value[0], str)
        assert statistics.import_result.model_dump()[f"n_{key}"] == len(value)


def test_fill_statistics_for_nminus1_definition() -> None:
    statistics = PreProcessingStatistics(
        id_lists={}, import_result=ImportResult(data_folder=Path("")), border_current={}, network_changes={}
    )
    nminus1_definition = Nminus1Definition(
        monitored_elements=[
            MonitoredElement(id="relieve", type="LINE", kind="branch", loading_constraint=LoadingConstraint.RELIEVE),
            MonitoredElement(id="hold", type="LINE", kind="branch", loading_constraint=LoadingConstraint.HOLD),
            MonitoredElement(id="both", type="LINE", kind="branch", loading_constraint=LoadingConstraint.RELIEVE_HOLD),
            MonitoredElement(id="cap", type="LINE", kind="branch", loading_constraint=LoadingConstraint.CAP),
            MonitoredElement(
                id="unconstrained", type="LINE", kind="branch", loading_constraint=LoadingConstraint.UNCONSTRAINED
            ),
            MonitoredElement(id="switch", type="SWITCH", kind="switch", loading_constraint=LoadingConstraint.RELIEVE_HOLD),
        ],
        contingencies=[Contingency(id="BASECASE", elements=[])],
    )

    preprocessing.fill_statistics_for_nminus1_definition(statistics=statistics, nminus1_definition=nminus1_definition)

    assert statistics.import_result.n_branches_monitored == 4
    assert statistics.import_result.n_branches_relieve == 2
    assert statistics.import_result.n_branches_hold == 2
    assert statistics.import_result.n_branches_cap == 1


def test_import_grid_with_security_analysis(ucte_file):
    with TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)

        # def parameters for function

        def heartbeat_working(
            stage: PreprocessStage,
            message: Optional[str],
            preprocess_id: str,
            start_time: float,
            stats: Optional[NetworkDataStats] = None,
        ):
            logger.info(
                f"Preprocessing stage {stage} for job {preprocess_id} after {(time.time() - start_time):f}s: "
                f"{message}, {stats}"
            )

        start_time = time.time()
        heartbeat_fn = partial(
            heartbeat_working,
            preprocess_id="test_id",
            start_time=start_time,
        )
        importer_parameters = UcteImporterParameters(
            grid_model_file=ucte_file,
            fail_on_non_convergence=False,
            data_folder=temp_dir,
            white_list_file=None,
            black_list_file=None,
            area_settings=AreaSettings(
                cutoff_voltage=220,
                control_area=["D8"],
                view_area=["D2", "D4", "D7", "D8"],
                nminus1_area=["D2", "D4", "D7", "D8"],
            ),
        )

        import_result = preprocessing.import_grid_with_security_analysis(
            importer_parameters=importer_parameters,
            status_update_fn=heartbeat_fn,
        ).import_result
        importer_auxiliary_file = temp_dir / PREPROCESSING_PATHS["importer_auxiliary_file_path"]
        grid_file_path = temp_dir / PREPROCESSING_PATHS["grid_file_path_powsybl"]
        mask_dir = temp_dir / PREPROCESSING_PATHS["masks_path"]
        asset_topology_master_data_file = temp_dir / PREPROCESSING_PATHS["asset_topology_master_data_file_path"]
        asset_topology_runtime_state_file = temp_dir / ASSET_TOPOLOGY_RUNTIME_STATE_PATH
        asset_topology_compact_runtime_state_file = temp_dir / ASSET_TOPOLOGY_COMPACT_RUNTIME_STATE_PATH
        assert importer_auxiliary_file.exists()
        assert grid_file_path.exists()
        assert not (temp_dir / PREPROCESSING_PATHS["asset_topology_file_path"]).exists()
        assert not (temp_dir / ASSET_TOPOLOGY_RUNTIME_PATH).exists()
        assert asset_topology_master_data_file.exists()
        assert not asset_topology_runtime_state_file.exists()
        assert not asset_topology_compact_runtime_state_file.exists()
        for file_name in powsybl_masks.NetworkMasks.__annotations__.keys():
            assert (mask_dir / NETWORK_MASK_NAMES[file_name]).exists(), f"{NETWORK_MASK_NAMES[file_name]} does not exist"
        assert isinstance(import_result, ImportResult)
        assert isinstance(import_result.overload_current_permanent_n_0, float)
        assert isinstance(import_result.overload_current_permanent_n_1, float)
        assert isinstance(import_result.overload_current_artificial_limit_n_0, float)
        assert isinstance(import_result.overload_current_artificial_limit_n_1, float)
        assert isinstance(import_result.overload_energy_artificial_dc_limit_n_0, float)
        assert isinstance(import_result.overload_energy_artificial_dc_limit_n_1, float)

        # test without status_update_fn
        temp_dir_test2 = temp_dir / "test2"
        temp_dir_test2.mkdir(exist_ok=True)
        importer_parameters.data_folder = temp_dir_test2
        import_result = preprocessing.import_grid_with_security_analysis(
            importer_parameters=importer_parameters,
        ).import_result
        importer_auxiliary_file = temp_dir_test2 / PREPROCESSING_PATHS["importer_auxiliary_file_path"]
        grid_file_path = temp_dir_test2 / PREPROCESSING_PATHS["grid_file_path_powsybl"]
        mask_dir = temp_dir_test2 / PREPROCESSING_PATHS["masks_path"]
        asset_topology_master_data_file = temp_dir_test2 / PREPROCESSING_PATHS["asset_topology_master_data_file_path"]
        asset_topology_runtime_state_file = temp_dir_test2 / ASSET_TOPOLOGY_RUNTIME_STATE_PATH
        asset_topology_compact_runtime_state_file = temp_dir_test2 / ASSET_TOPOLOGY_COMPACT_RUNTIME_STATE_PATH
        assert importer_auxiliary_file.exists()
        assert grid_file_path.exists()
        assert not (temp_dir_test2 / PREPROCESSING_PATHS["asset_topology_file_path"]).exists()
        assert not (temp_dir_test2 / ASSET_TOPOLOGY_RUNTIME_PATH).exists()
        assert asset_topology_master_data_file.exists()
        assert not asset_topology_runtime_state_file.exists()
        assert not asset_topology_compact_runtime_state_file.exists()
        for file_name in powsybl_masks.NetworkMasks.__annotations__.keys():
            assert (mask_dir / NETWORK_MASK_NAMES[file_name]).exists(), f"{NETWORK_MASK_NAMES[file_name]} does not exist"
        assert isinstance(import_result, ImportResult)


@pytest.mark.parametrize("reduction_range", [1, 2, 5, 100])
def test_reduce_network_to_view_area_preserves_dc_branch_flows(
    reduction_range: int, complex_grid_network: Network, cgmes_importer_parameters: CgmesImporterParameters
) -> None:
    net = complex_grid_network
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={"network_reduction_voltage_level_range": reduction_range}
    )
    pypowsybl.loadflow.run_dc(net)
    original_branches = net.get_lines()
    reduce_network_based_on_area_settings(net=net, importer_parameters=importer_parameters)

    pypowsybl.loadflow.run_dc(net)
    reduced_branches = net.get_lines()

    common_branch_ids = original_branches.index.intersection(reduced_branches.index)
    assert len(common_branch_ids) > 0
    # TODO: the network reduction currently assumes you have a view area and do not outage anything beyond it.
    # This needs to change, so the far elements are still included in the newtork reduction and connected to
    # the main grid.

    # A shallow reduction can cut the far end of the GB deep island (NL generator behind it) off the main grid, where
    # it has no slack and therefore no flow
    lost_flow = reduced_branches.loc[common_branch_ids, "p1"].isna() & original_branches.loc[common_branch_ids, "p1"].notna()
    cut_off_branch_ids = common_branch_ids[lost_flow]
    assert set(cut_off_branch_ids) <= {"L_NL_5_7", "L_NL_6_GB_7"}
    common_branch_ids = common_branch_ids.difference(cut_off_branch_ids)
    for column in ["p1", "p2"]:
        pd.testing.assert_series_equal(
            original_branches.loc[common_branch_ids, column],
            reduced_branches.loc[common_branch_ids, column],
            check_names=False,
            check_exact=False,
            rtol=0.0,
            atol=1e-9,
        )


@pytest.mark.parametrize("run_ac", [True, False])
def test_reduce_network_to_view_area_preserves_dc_branch_flows_tie_lines_edge_case(
    complex_grid_network: Network, cgmes_importer_parameters: CgmesImporterParameters, run_ac: bool
) -> None:
    """Tests Tieline reduction.

    It can happen, that a Tieline is exactly on the border of the view area.
    If the boundary node has a different setting for p0 and q0, the resulting load flow will be different after the reduction.
    This test checks that the reduction does not change the load flow of the remaining branches, even in this edge case.
    """
    loadflow_parameters = deepcopy(get_single_slack_parameters())
    loadflow_parameters.provider_parameters["newtonRaphsonConvEpsPerEq"] = "1e-9"
    loadflow_parameters.provider_parameters["maxNewtonRaphsonIterations"] = "20"
    if run_ac:
        columns = ["p1", "p2", "q1", "q2"]
        atol = 1e-7
    else:
        columns = ["p1", "p2"]
        atol = 1e-9

    reduction_range = 0
    net = complex_grid_network
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={"network_reduction_voltage_level_range": reduction_range}
    )

    # VL_NL_TIE_REDUCTION_REMOTE_380 is a tie line that is exactly on the border of the view area.
    # it is set to p0=0.0 and q0=0.0, but the tie line has a flow due to load_NL_tie_reduction_remote
    importer_parameters.area_settings = AreaSettings(
        cutoff_voltage=220,
        control_area=["BE"],
        view_area=[
            "BE",
        ],
        nminus1_area=[
            "BE",
        ],
        dso_trafo_factors=None,
        border_line_factors=None,
    )
    if run_ac:
        pypowsybl.loadflow.run_ac(net, loadflow_parameters)
    else:
        pypowsybl.loadflow.run_dc(net, loadflow_parameters)
    net_success = deepcopy(net)
    original_branches = net.get_lines()
    reduce_network_based_on_area_settings(net=net, importer_parameters=importer_parameters)

    if run_ac:
        pypowsybl.loadflow.run_ac(net, loadflow_parameters)
    else:
        pypowsybl.loadflow.run_dc(net, loadflow_parameters)
    reduced_branches = net.get_lines()

    common_branch_ids = original_branches.index.intersection(reduced_branches.index)
    assert len(common_branch_ids) > 0
    for column in columns:
        with pytest.raises(AssertionError):
            pd.testing.assert_series_equal(
                original_branches.loc[common_branch_ids, column],
                reduced_branches.loc[common_branch_ids, column],
                check_names=False,
                check_exact=False,
                rtol=0.0,
                atol=atol,
            )

    # Set boundary lines to their solved tie-line flow before reducing the successful variant.
    set_tie_line_boundary_equivalents(net=net_success)
    reduce_network_based_on_area_settings(net=net_success, importer_parameters=importer_parameters)

    if run_ac:
        pypowsybl.loadflow.run_ac(net_success, loadflow_parameters)
    else:
        pypowsybl.loadflow.run_dc(net_success, loadflow_parameters)
    reduced_branches = net_success.get_lines()

    common_branch_ids = original_branches.index.intersection(reduced_branches.index)
    assert len(common_branch_ids) > 0
    for column in columns:
        pd.testing.assert_series_equal(
            original_branches.loc[common_branch_ids, column],
            reduced_branches.loc[common_branch_ids, column],
            check_names=False,
            check_exact=False,
            rtol=0.0,
            atol=atol,
        )


@pytest.mark.parametrize("contingency_propagation", [True, False])
def test_import_grid_with_security_analysis_complex_grid_with_network_reduction(
    complex_grid_network: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    tmp_path: Path,
    contingency_propagation: bool,
) -> None:
    input_grid_path = tmp_path / "complex_grid.xiidm"
    complex_grid_network.save(input_grid_path)
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={
            "grid_model_file": input_grid_path,
            "data_folder": tmp_path / "processed",
            "fail_on_non_convergence": False,
            "network_reduction_voltage_level_range": 1,
            "contingency_propagation": contingency_propagation,
        }
    )

    import_result = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters).import_result

    assert isinstance(import_result, ImportResult)
    assert (import_result.data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]).exists()
    assert (import_result.data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"]).exists()


@pytest.mark.parametrize("create_when_missing", [False, True])
def test_import_grid_with_security_analysis_loading_of_branches_without_permanent_limit(
    complex_grid_network_unconverted: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    input_nminus1_definition_file: Path,
    tmp_path: Path,
    create_when_missing: bool,
) -> None:
    """The initial loading is measured against the default permanent limit the import adds to limitless branches.

    The masks exclude branches without limits, so the tie lines are monitored through the input N-1 definition.
    """
    default_permanent = 9999.0
    tie_line_ids = ["Tie_NL_BE_1", "Tie_NL_BE_2", "Tie_NL_4_1"]
    input_grid_path = tmp_path / "complex_grid.xiidm"
    complex_grid_network_unconverted.save(input_grid_path)
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={
            "grid_model_file": input_grid_path,
            "data_folder": tmp_path / "processed",
            "fail_on_non_convergence": False,
            "input_nminus1_definition_file": input_nminus1_definition_file,
            "create_artificial_limit_when_missing_permanent": create_when_missing,
            "default_permanent": default_permanent,
        }
    )

    initial_loadflow = preprocessing.import_grid_with_security_analysis(
        importer_parameters=importer_parameters
    ).initial_loadflow

    tie_line_results = (
        initial_loadflow.branch_results.filter(pl.col("element").is_in(tie_line_ids))
        .collect()
        .filter(pl.col("i").is_finite())
    )
    tie_line_limits = initial_loadflow.branch_limits.filter(
        pl.col("element").is_in(tie_line_ids) & pl.col("limit_name").is_in(["permanent_limit", "default_permanent_limit"])
    ).collect()
    assert tie_line_results.height > 0
    if create_when_missing:
        assert tie_line_limits.height > 0
        assert tie_line_results["loading"].is_finite().all()
        expected_loading = (tie_line_results["i"] / default_permanent).to_numpy()
        np.testing.assert_allclose(tie_line_results["loading"].to_numpy(), expected_loading)
    else:
        # Nothing is added, so there is no limit to measure against
        assert tie_line_limits.height == 0


def test_import_grid_with_security_analysis_replaces_the_saved_loadflow_parameters(ucte_file: Path, tmp_path: Path) -> None:
    """The importer owns the loadflow parameters of the processed grid: a re-import replaces the saved ones."""
    lf_params_path = tmp_path / PREPROCESSING_PATHS["loadflow_parameters_file_path"]
    save_lf_params_to_fs(get_single_slack_parameters(), LocalFileSystem(), lf_params_path)
    importer_parameters = UcteImporterParameters(
        grid_model_file=ucte_file,
        fail_on_non_convergence=False,
        data_folder=tmp_path,
        area_settings=AreaSettings(cutoff_voltage=220, control_area=["D8"], view_area=["D8"], nminus1_area=["D8"]),
    )

    preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)

    saved_lf_params = load_lf_params_from_fs(LocalFileSystem(), lf_params_path)
    assert saved_lf_params.to_json() != get_single_slack_parameters().to_json(), "the stale parameters are replaced"
    processed_grid = pypowsybl.network.load(tmp_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    main_result, *_ = pypowsybl.loadflow.run_ac(processed_grid, saved_lf_params)
    assert main_result.status == pypowsybl.loadflow.ComponentStatus.CONVERGED, "the saved parameters converge"


def test_import_grid_with_security_analysis_stops_if_base_case_does_not_converge(
    complex_grid_network: Network, cgmes_importer_parameters: CgmesImporterParameters, tmp_path: Path
) -> None:
    generators = complex_grid_network.get_generators(attributes=["target_p"])
    generator_id = generators.index[0]
    complex_grid_network.update_generators(id=generator_id, target_p=generators.loc[generator_id, "target_p"] + 5000.0)
    input_grid_path = tmp_path / "complex_grid.xiidm"
    complex_grid_network.save(input_grid_path)
    # Distributed slack would still converge, so only the user supplied parameters are used
    lf_params_path = tmp_path / "lf_params.json"
    save_lf_params_to_fs(get_powsybl_loadflow_parameters(), LocalFileSystem(), lf_params_path)
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={
            "grid_model_file": input_grid_path,
            "data_folder": tmp_path / "processed",
            "loadflow_parameters_file": lf_params_path,
            "fail_on_non_convergence": False,
        }
    )

    with pytest.raises(preprocessing.BaseCaseNotConvergedError, match="did not converge, preprocessing stopped"):
        preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)

    data_folder = importer_parameters.data_folder
    assert not (data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]).exists()
    assert not (data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"]).exists()
    assert not (data_folder / PREPROCESSING_PATHS["importer_auxiliary_file_path"]).exists()


def test_import_grid_with_security_analysis_stops_if_second_loadflow_does_not_converge(
    complex_grid_network: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_grid_path = tmp_path / "complex_grid.xiidm"
    complex_grid_network.save(input_grid_path)
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={
            "grid_model_file": input_grid_path,
            "data_folder": tmp_path / "processed",
            "fail_on_non_convergence": False,
        }
    )
    original_run = preprocessing._run_initial_loadflow
    calls = []

    def fail_second_call(*args: object, **kwargs: object) -> tuple[object, object]:
        lf_params, result = original_run(*args, **kwargs)
        calls.append(result)
        if len(calls) == 2:
            result = SimpleNamespace(status=pypowsybl.loadflow.ComponentStatus.MAX_ITERATION_REACHED)
        return lf_params, result

    monkeypatch.setattr(preprocessing, "_run_initial_loadflow", fail_second_call)

    with pytest.raises(preprocessing.BaseCaseNotConvergedError, match="after the preprocessing changes"):
        preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)

    assert len(calls) == 2
    data_folder = importer_parameters.data_folder
    assert not (data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"]).exists()
    assert not (data_folder / PREPROCESSING_PATHS["importer_auxiliary_file_path"]).exists()


def _convert_complex_grid(
    network: Network, importer_parameters: CgmesImporterParameters, tmp_path: Path, **update: object
) -> tuple[Nminus1Definition, Network]:
    """Import the given complex grid and return the saved N-1 definition and grid."""
    input_grid_path = tmp_path / "complex_grid.xiidm"
    network.save(input_grid_path)
    importer_parameters = importer_parameters.model_copy(
        update={
            "grid_model_file": input_grid_path,
            "data_folder": tmp_path / "processed",
            "fail_on_non_convergence": False,
            **update,
        }
    )
    import_result = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters).import_result
    definition = load_nminus1_definition(import_result.data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"])
    saved_network = pypowsybl.network.load(import_result.data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    return definition, saved_network


def _assert_all_ids_in_grid(definition: Nminus1Definition, network: Network) -> None:
    grid_ids = set(get_all_element_names(network).grid_model_id) | set(network.get_bus_breaker_view_buses().index)
    assert get_nminus1_definition_element_ids(definition) - grid_ids == set()


def test_import_grid_with_security_analysis_input_nminus1_definition_is_authoritative_and_converted(
    complex_grid_network_unconverted: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    input_nminus1_definition_file: Path,
    tmp_path: Path,
) -> None:
    """Journey A: the input definition is kept outside the N-1 area and its 3W transformers become legs."""
    definition, saved_network = _convert_complex_grid(
        complex_grid_network_unconverted,
        cgmes_importer_parameters,
        tmp_path,
        input_nminus1_definition_file=input_nminus1_definition_file,
        area_settings=cgmes_importer_parameters.area_settings.model_copy(
            update={"view_area": ["BE"], "nminus1_area": ["BE"]}
        ),
    )

    input_definition = load_nminus1_definition(input_nminus1_definition_file)
    assert [contingency.id for contingency in definition.contingencies] == [
        contingency.id for contingency in input_definition.contingencies
    ]
    assert "C_L_NL_1_2" in {contingency.id for contingency in definition.contingencies}
    three_winding_contingency = next(contingency for contingency in definition.contingencies if contingency.id == "C_3W")
    assert [element.id for element in three_winding_contingency.elements[:3]] == ["3W-Leg1", "3W-Leg2", "3W-Leg3"]
    assert definition.spps_rules is not None
    three_winding_rule = next(rule for rule in definition.spps_rules if rule.scheme_name == "C_3W")
    condition_ids = [condition.condition_element_unique_id for condition in three_winding_rule.conditions]
    assert condition_ids[:3] == ["3W-Leg1", "3W-Leg2", "3W-Leg3"]
    assert "3W" not in condition_ids
    _assert_all_ids_in_grid(definition, saved_network)


HIDDEN = {"loading_constraint": LoadingConstraint.UNCONSTRAINED, "displayed": False}
HIDDEN_HOLD = {"loading_constraint": LoadingConstraint.HOLD, "displayed": False}
RELIEVE = {"loading_constraint": LoadingConstraint.RELIEVE, "displayed": True}
HOLD = {"loading_constraint": LoadingConstraint.HOLD, "displayed": True}


@pytest.mark.parametrize(
    ("trafo3w_leg_monitoring", "expected_leg_flags"),
    [
        pytest.param(
            Trafo3wLegMonitoring.ALL_LEGS,
            {
                **dict.fromkeys(["3W-Leg1", "3W-Leg2", "3W-Leg3"], RELIEVE),
                **dict.fromkeys(["NL_3W_1-Leg1", "NL_3W_1-Leg2", "NL_3W_1-Leg3"], HOLD),
            },
            id="all_legs",
        ),
        pytest.param(
            Trafo3wLegMonitoring.SINGLE_LEG,
            {
                "3W-Leg1": HIDDEN_HOLD,
                "3W-Leg2": RELIEVE,
                "3W-Leg3": HIDDEN_HOLD,
                "NL_3W_1-Leg1": HIDDEN,
                "NL_3W_1-Leg2": HIDDEN,
                "NL_3W_1-Leg3": HOLD,
            },
            id="single_leg",
        ),
        pytest.param(
            Trafo3wLegMonitoring.REMOVE_NON_LEAD_LEGS,
            {"3W-Leg2": RELIEVE, "NL_3W_1-Leg3": HOLD},
            id="remove_non_lead_legs",
        ),
    ],
)
def test_import_grid_with_security_analysis_trafo3w_leg_monitoring(
    complex_grid_network_unconverted: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    tmp_path: Path,
    trafo3w_leg_monitoring: Trafo3wLegMonitoring,
    expected_leg_flags: dict[str, dict[str, LoadingConstraint | bool]],
) -> None:
    """Journey A: the leg monitoring mode decides how the legs of a monitored 3W inherit its flags.

    3W has its limit on leg 2 and is a relieve branch, NL_3W_1 has its limit on leg 3 and is only a hold branch, so these
    are the lead legs. The leg limits are carried over, and contingencies still outage all three legs. Contingencies
    whose name is their id are renamed after the outaged 3W or line.
    """
    complex_grid_network_unconverted.create_operational_limits(
        element_id=["3W", "NL_3W_1"],
        element_type=["THREE_WINDINGS_TRANSFORMER"] * 2,
        side=["TWO", "THREE"],
        name=["permanent_limit"] * 2,
        type=["CURRENT"] * 2,
        value=[1234.0, 4321.0],
        acceptable_duration=[-1] * 2,
    )
    input_definition = Nminus1Definition(
        contingencies=[
            Contingency(id="BASECASE", name="BASECASE", elements=[]),
            Contingency(
                id="C_3W", name="C_3W", elements=[GridElement(id="3W", type="THREE_WINDINGS_TRANSFORMER", kind="branch")]
            ),
            Contingency(id="C_L8", name="C_L8", elements=[GridElement(id="L8", name="Line 8", type="LINE", kind="branch")]),
        ],
        monitored_elements=[
            MonitoredElement(id="3W", type="THREE_WINDINGS_TRANSFORMER", kind="branch"),
            MonitoredElement(
                id="NL_3W_1",
                type="THREE_WINDINGS_TRANSFORMER",
                kind="branch",
                loading_constraint=LoadingConstraint.HOLD,
            ),
        ],
        id_type="powsybl",
    )
    input_definition_file = tmp_path / "input_nminus1_definition.json"
    save_nminus1_definition(input_definition_file, input_definition)

    definition, saved_network = _convert_complex_grid(
        complex_grid_network_unconverted,
        cgmes_importer_parameters,
        tmp_path,
        input_nminus1_definition_file=input_definition_file,
        trafo3w_leg_monitoring=trafo3w_leg_monitoring,
        # Otherwise every monitored leg gets a default permanent limit, hiding which legs kept the grid's limits
        create_artificial_limit_when_missing_permanent=False,
    )

    limits = saved_network.get_operational_limits().reset_index()
    leg_limits = limits[limits["element_id"].str.contains(TRAFO3W_LEG_PATTERN)]
    # The conversion moves a limit to the star side of its leg, rescaling it by the rated voltages
    assert set(leg_limits["element_id"]) == {"3W-Leg2", "NL_3W_1-Leg3"}
    three_winding_contingency = next(contingency for contingency in definition.contingencies if contingency.id == "C_3W")
    assert [element.id for element in three_winding_contingency.elements] == ["3W-Leg1", "3W-Leg2", "3W-Leg3"]
    # Contingencies named by their id take the name of what they outage: the 3W behind the legs, or the line
    assert {contingency.id: contingency.name for contingency in definition.contingencies[1:]} == {
        "C_3W": "3W 380/110/63",
        "C_L8": "Line 8",
    }
    leg_flags = {
        element.id: element.model_dump(include={"loading_constraint", "displayed"})
        for element in definition.monitored_elements
    }
    assert leg_flags == expected_leg_flags


@pytest.mark.parametrize(
    ("trafo3w_leg_monitoring", "expected_displayed_by_leg"),
    [
        (Trafo3wLegMonitoring.SINGLE_LEG, {"3W-Leg1": False, "3W-Leg2": True, "3W-Leg3": False}),
        (Trafo3wLegMonitoring.REMOVE_NON_LEAD_LEGS, {"3W-Leg2": True}),
    ],
)
def test_import_grid_with_security_analysis_trafo3w_leg_monitoring_mask_journey(
    complex_grid_network_unconverted: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    tmp_path: Path,
    trafo3w_leg_monitoring: Trafo3wLegMonitoring,
    expected_displayed_by_leg: dict[str, bool],
) -> None:
    """Journey B: the mode also applies to the mask-derived definition. The masks only monitor 3W with a limit."""
    complex_grid_network_unconverted.create_operational_limits(
        element_id=["3W"],
        element_type=["THREE_WINDINGS_TRANSFORMER"],
        side=["TWO"],
        name=["permanent_limit"],
        type=["CURRENT"],
        value=[1234.0],
        acceptable_duration=[-1],
    )

    definition, _ = _convert_complex_grid(
        complex_grid_network_unconverted, cgmes_importer_parameters, tmp_path, trafo3w_leg_monitoring=trafo3w_leg_monitoring
    )

    legs = [element for element in definition.monitored_elements if get_trafo3w_id(element.id) == "3W"]
    assert {leg.id: leg.displayed for leg in legs} == expected_displayed_by_leg
    # The masks give 3W the loading constraint hold, which only its lead leg keeps
    assert [leg.id for leg in legs if leg.loading_constraint == LoadingConstraint.HOLD] == ["3W-Leg2"]


def test_import_grid_with_security_analysis_mask_nminus1_definition_is_converted(
    complex_grid_network_unconverted: Network, cgmes_importer_parameters: CgmesImporterParameters, tmp_path: Path
) -> None:
    """Journey B: the mask-derived definition references 3W transformers by their legs, not their original id."""
    definition, saved_network = _convert_complex_grid(complex_grid_network_unconverted, cgmes_importer_parameters, tmp_path)

    all_elements = [element for contingency in definition.contingencies for element in contingency.elements]
    all_elements += definition.monitored_elements
    assert not [element.id for element in all_elements if element.type == "THREE_WINDINGS_TRANSFORMER"]
    three_winding_contingency = next(contingency for contingency in definition.contingencies if contingency.id == "3W")
    assert [element.id for element in three_winding_contingency.elements] == ["3W-Leg1", "3W-Leg2", "3W-Leg3"]
    _assert_all_ids_in_grid(definition, saved_network)


def test_import_grid_with_security_analysis_network_reduction_keeps_input_nminus1_elements(
    complex_grid_network_unconverted: Network, cgmes_importer_parameters: CgmesImporterParameters, tmp_path: Path
) -> None:
    """Journey A: network reduction keeps the voltage levels of input elements outside the areas."""
    input_definition = Nminus1Definition(
        contingencies=[
            Contingency(id="BASECASE", name="BASECASE", elements=[]),
            Contingency(id="C_L_NL_1_2", elements=[GridElement(id="L_NL_1_2", type="LINE", kind="branch")]),
        ],
        monitored_elements=[MonitoredElement(id="L_NL_1_2", type="LINE", kind="branch")],
        id_type="powsybl",
    )
    input_definition_file = tmp_path / "input_nminus1_definition.json"
    save_nminus1_definition(input_definition_file, input_definition)
    area_settings = cgmes_importer_parameters.area_settings.model_copy(
        update={"control_area": ["BE"], "view_area": ["BE"], "nminus1_area": ["BE"]}
    )

    definition, saved_network = _convert_complex_grid(
        complex_grid_network_unconverted,
        cgmes_importer_parameters,
        tmp_path,
        input_nminus1_definition_file=input_definition_file,
        network_reduction_voltage_level_range=0,
        area_settings=area_settings,
    )

    assert len(saved_network.get_voltage_levels()) < len(complex_grid_network_unconverted.get_voltage_levels())
    assert "L_NL_1_2" in saved_network.get_lines().index
    assert definition.contingencies == input_definition.contingencies
    assert definition.monitored_elements == input_definition.monitored_elements


def test_import_grid_with_security_analysis_reduced_network_preserves_ac_branch_flows(
    complex_grid_network: Network, cgmes_importer_parameters: CgmesImporterParameters, tmp_path: Path
) -> None:
    """Tests that a reduced network is has the same loadflow with tie line reductions"""
    complex_grid_network_org = deepcopy(complex_grid_network)
    input_grid_path = tmp_path / "complex_grid.xiidm"
    complex_grid_network_org.save(input_grid_path)
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={
            "grid_model_file": input_grid_path,
            "data_folder": tmp_path / "processed",
            "fail_on_non_convergence": False,
            "network_reduction_voltage_level_range": 0,
            "area_settings": AreaSettings(
                cutoff_voltage=220,
                control_area=["BE"],
                view_area=["BE"],
                nminus1_area=["BE"],
                dso_trafo_factors=None,
                border_line_factors=None,
            ),
        }
    )

    import_result = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters).import_result
    loadflow_parameters = load_lf_params_from_fs(
        filesystem=LocalFileSystem(),
        file_path=import_result.data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"],
    )
    pypowsybl.loadflow.run_ac(complex_grid_network_org, loadflow_parameters)
    original_branches = complex_grid_network_org.get_lines()

    converted_network = pypowsybl.network.load(import_result.data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    pypowsybl.loadflow.run_ac(converted_network, loadflow_parameters)
    converted_branches = converted_network.get_lines()

    # check that the reduction happened
    voltage_levels_org = complex_grid_network_org.get_voltage_levels()
    voltage_levels_converted = converted_network.get_voltage_levels()
    assert len(voltage_levels_converted) < len(voltage_levels_org)

    common_branch_ids = original_branches.index.intersection(converted_branches.index)
    assert len(common_branch_ids) > 0
    for column in ["p1", "p2", "q1", "q2"]:
        # Note: the other tests use 1e-7
        # because of loadflow_parameters.provider_parameters["newtonRaphsonConvEpsPerEq"] = "1e-9"
        # this loadflow runs with the standard settings of newtonRaphsonConvEpsPerEq = "1e-6"
        # hence the reduced accuracy of the loadflow results here
        pd.testing.assert_series_equal(
            original_branches.loc[common_branch_ids, column],
            converted_branches.loc[common_branch_ids, column],
            check_names=False,
            check_exact=False,
            rtol=0.0,
            atol=1e-5,
        )


def test_import_grid_with_security_analysis_node_breaker_with_svc(
    basic_node_breaker_network_powsybl_grid: Network, tmp_path: Path
) -> None:
    """A node-breaker grid with a static var compensator is imported and loadable by the DC solver."""
    grid_file = tmp_path / "node_breaker_network.xiidm"
    data_folder = tmp_path / "processed"
    svc = pd.DataFrame.from_records(
        data=[
            {
                "id": "SVC",
                "name": "SVC",
                "b_max": 0.01,
                "b_min": -0.01,
                "regulation_mode": "VOLTAGE",
                "regulating": True,
                "target_v": 220.0,
                "target_q": 0.0,
                "bus_or_busbar_section_id": "BBS5_1",
                "position_order": 10,
            }
        ]
    ).set_index("id")
    pypowsybl.network.create_static_var_compensator_bay(basic_node_breaker_network_powsybl_grid, df=svc)
    basic_node_breaker_network_powsybl_grid.save(grid_file)

    importer_parameters = CgmesImporterParameters(
        grid_model_file=grid_file,
        data_folder=data_folder,
        white_list_file=None,
        black_list_file=None,
        area_settings=AreaSettings(
            cutoff_voltage=110,
            control_area=[""],
            view_area=[""],
            nminus1_area=[""],
        ),
    )

    import_result = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters).import_result

    grid_file_path = data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    mask_dir = data_folder / PREPROCESSING_PATHS["masks_path"]
    assert isinstance(import_result, ImportResult)
    assert (data_folder / PREPROCESSING_PATHS["importer_auxiliary_file_path"]).exists()
    assert grid_file_path.exists()
    assert not (data_folder / PREPROCESSING_PATHS["asset_topology_file_path"]).exists()
    assert not (data_folder / ASSET_TOPOLOGY_RUNTIME_PATH).exists()
    assert (data_folder / PREPROCESSING_PATHS["asset_topology_master_data_file_path"]).exists()
    assert not (data_folder / ASSET_TOPOLOGY_RUNTIME_STATE_PATH).exists()
    assert not (data_folder / ASSET_TOPOLOGY_COMPACT_RUNTIME_STATE_PATH).exists()
    for file_name in powsybl_masks.NetworkMasks.__annotations__.keys():
        assert (mask_dir / NETWORK_MASK_NAMES[file_name]).exists(), f"{NETWORK_MASK_NAMES[file_name]} does not exist"

    net_loaded = pypowsybl.network.load(grid_file_path)
    assert len(net_loaded.get_static_var_compensators()) == 1

    # make sure the dc solver does not crash with the svc
    info, _, _ = load_grid(
        data_folder_dirfs=DirFileSystem(str(import_result.data_folder)),
        pandapower=False,
        parameters=PreprocessParameters(),
    )
    assert isinstance(info, DynamicInformationStats)


def test_modify_constan_z_load():
    # Create a simple pandapower network
    net = pp.create_empty_network()

    # Add some buses
    b1 = pp.create_bus(net, vn_kv=20)
    b2 = pp.create_bus(net, vn_kv=0.4)

    # Add loads with voltage-dependent active and reactive shares.
    pp.create_load(net, bus=b1, p_mw=0.1, q_mvar=0.05, const_z_p_percent=100.0, const_z_q_percent=100.0)
    pp.create_load(net, bus=b2, p_mw=0.2, q_mvar=0.1, const_z_p_percent=50.0, const_z_q_percent=50.0)

    # Modify constant z load
    modify_constan_z_load(net, value=0.0)

    # Check if the load with const_z_percent = 100.0 is modified
    assert (
        net.load.loc[np.isclose(net.load["const_z_p_percent"], 0.0) & np.isclose(net.load["const_z_q_percent"], 0.0)].shape[
            0
        ]
        == 1
    )
    assert (
        net.load.loc[
            np.isclose(net.load["const_z_p_percent"], 100.0) & np.isclose(net.load["const_z_q_percent"], 100.0)
        ].shape[0]
        == 0
    )

    # Check if the load with const_z_percent != 100.0 is not modified
    assert (
        net.load.loc[
            np.isclose(net.load["const_z_p_percent"], 50.0) & np.isclose(net.load["const_z_q_percent"], 50.0)
        ].shape[0]
        == 1
    )


def test_modify_constan_z_load_with_different_value():
    # Create a simple pandapower network
    net = pp.create_empty_network()

    # Add some buses
    b1 = pp.create_bus(net, vn_kv=20)
    b2 = pp.create_bus(net, vn_kv=0.4)

    # Add loads with voltage-dependent active and reactive shares.
    pp.create_load(net, bus=b1, p_mw=0.1, q_mvar=0.05, const_z_p_percent=100.0, const_z_q_percent=100.0)
    pp.create_load(net, bus=b2, p_mw=0.2, q_mvar=0.1, const_z_p_percent=50.0, const_z_q_percent=50.0)

    # Modify constant z load
    modify_constan_z_load(net, value=75.0)

    # Check if the load with const_z_percent = 100.0 is modified
    assert (
        net.load.loc[
            np.isclose(net.load["const_z_p_percent"], 75.0) & np.isclose(net.load["const_z_q_percent"], 75.0)
        ].shape[0]
        == 1
    )
    assert (
        net.load.loc[
            np.isclose(net.load["const_z_p_percent"], 100.0) & np.isclose(net.load["const_z_q_percent"], 100.0)
        ].shape[0]
        == 0
    )

    # Check if the load with const_z_percent != 100.0 is not modified
    assert (
        net.load.loc[
            np.isclose(net.load["const_z_p_percent"], 50.0) & np.isclose(net.load["const_z_q_percent"], 50.0)
        ].shape[0]
        == 1
    )


def test_create_nminus1_definition_from_masks_basic(ucte_file):
    network = pypowsybl.network.load(ucte_file)
    masks = powsybl_masks.create_default_network_masks(network=network)
    # Set some masks to True to create monitored elements and contingencies
    masks.line_for_relieve[0] = True
    masks.line_for_hold[2] = True
    masks.line_for_relieve[3] = True
    masks.line_for_hold[3] = True
    masks.line_overload_weight[0] = 2.5
    masks.line_for_nminus1[1] = True
    masks.trafo_for_relieve[2] = True
    masks.trafo_for_nminus1[3] = True
    masks.tie_line_for_relieve[0] = True
    masks.tie_line_for_nminus1[0] = True
    masks.generator_for_nminus1[0] = True
    masks.load_for_nminus1[0] = True
    masks.switch_for_relieve[0] = True
    masks.switch_for_nminus1[0] = True
    nminus1_def = create_nminus1_definition_from_masks(
        network, masks, MasterAssetTopology(topology_id="test", bus_groups=[])
    )
    monitored_ids = [e.id for e in nminus1_def.monitored_elements]
    contingency_ids = [c.id for c in nminus1_def.contingencies]
    lines = network.get_lines()
    assert lines.index[0] in monitored_ids  # line_for_relieve
    assert lines.index[2] in monitored_ids  # line_for_hold
    constraint_by_id = {e.id: e.loading_constraint for e in nminus1_def.monitored_elements}
    assert constraint_by_id[lines.index[0]] == LoadingConstraint.RELIEVE
    assert constraint_by_id[lines.index[2]] == LoadingConstraint.HOLD
    assert constraint_by_id[lines.index[3]] == LoadingConstraint.RELIEVE_HOLD
    weight_by_id = {e.id: e.weight for e in nminus1_def.monitored_elements}
    assert weight_by_id[lines.index[0]] == 2.5
    assert weight_by_id[lines.index[2]] == 1.0
    assert lines.index[1] in contingency_ids  # line_for_nminus1
    trafos = network.get_2_windings_transformers()
    assert trafos.index[2] in monitored_ids  # trafo_for_relieve
    assert trafos.index[3] in contingency_ids  # trafo_for_nminus1
    tie_lines = network.get_tie_lines()
    assert tie_lines.index[0] in monitored_ids  # tie_line_for_relieve
    assert tie_lines.index[0] in contingency_ids  # tie_line_for_n

    generators = network.get_generators()
    assert generators.index[0] in contingency_ids  # generator_for_nminus1
    loads = network.get_loads()
    assert loads.index[0] in contingency_ids  # load_for_nminus1
    switches = network.get_switches()
    assert switches.index[0] in monitored_ids  # switch_for_relieve
    assert next(e for e in nminus1_def.monitored_elements if e.id == switches.index[0]).kind == "switch"
    assert switches.index[0] in contingency_ids  # switch_for_nminus1
    # BASECASE contingency should exist
    assert "BASECASE" in contingency_ids


def test_create_nminus1_definition_from_masks_busbars(
    basic_node_breaker_network_powsybl_grid: Network, cgmes_importer_parameters: CgmesImporterParameters
) -> None:
    network = basic_node_breaker_network_powsybl_grid
    masks = powsybl_masks.create_default_network_masks(network=network)
    busbar_sections = network.get_busbar_sections(attributes=["voltage_level_id"])
    is_vl2 = busbar_sections["voltage_level_id"] == "VL2"
    outaged_busbar = busbar_sections.index[~is_vl2][0]
    masks.busbar_for_nminus1[busbar_sections.index.get_loc(outaged_busbar)] = True
    masks.relevant_subs[network.get_buses(attributes=[]).index.get_loc("VL2_0")] = True
    master_topology = get_master_asset_topology_artifact(network, masks, cgmes_importer_parameters)

    nminus1_def = create_nminus1_definition_from_masks(network, masks, master_topology)
    monitored = nminus1_def.monitored_elements

    assert outaged_busbar in [contingency.id for contingency in nminus1_def.contingencies]
    # Only the busbars and couplers of the relevant station VL2 are monitored, not those of the outaged busbar's station
    assert {element.id for element in monitored if element.kind == "bus"} == set(busbar_sections.index[is_vl2])
    assert {"VL2_BREAKER", "VL2_BREAKER#0"} <= {element.id for element in monitored if element.kind == "switch"}


def test_import_grid_with_security_analysis_monitored_trafo3w_legs_in_input_are_replaced_by_its_legs(
    complex_grid_network_unconverted: Network,
    cgmes_importer_parameters: CgmesImporterParameters,
    tmp_path: Path,
) -> None:
    """A monitored 3W transformer named together with its legs is monitored through its legs only.

    The legs only exist after the 3W to 2W conversion, so the input legs are removed with a warning before the
    conversion. The converted 3W transformer then provides its three legs once in the grid-validated N-1 definition.
    """
    trafo3w_id = "3W"
    input_definition = create_complex_grid_nminus1_definition()
    leg_ids = get_trafo3w_leg_ids(trafo3w_id)
    input_definition = input_definition.model_copy(
        update={
            "monitored_elements": [
                *input_definition.monitored_elements,
                *[MonitoredElement(id=leg_id, type="TWO_WINDINGS_TRANSFORMER", kind="branch") for leg_id in leg_ids],
            ]
        }
    )
    input_nminus1_definition_file = tmp_path / "input_nminus1_definition.json"
    save_nminus1_definition(input_nminus1_definition_file, input_definition)
    input_grid_path = tmp_path / "complex_grid.xiidm"
    complex_grid_network_unconverted.save(input_grid_path)
    importer_parameters = cgmes_importer_parameters.model_copy(
        update={
            "grid_model_file": input_grid_path,
            "data_folder": tmp_path / "processed",
            "fail_on_non_convergence": False,
            "input_nminus1_definition_file": input_nminus1_definition_file,
        }
    )

    with structlog.testing.capture_logs() as cap_logs:
        import_result = preprocessing.import_grid_with_security_analysis(
            importer_parameters=importer_parameters
        ).import_result

    dropped_legs = [entry for entry in cap_logs if entry["event"] == "trafo3w_legs_dropped_from_monitored_elements"]
    assert len(dropped_legs) == 1
    assert dropped_legs[0]["trafo3w_id"] == trafo3w_id
    assert dropped_legs[0]["dropped_leg_ids"] == leg_ids

    definition = load_nminus1_definition(import_result.data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"])
    monitored_ids = [element.id for element in definition.monitored_elements]
    assert trafo3w_id not in monitored_ids
    assert [monitored_ids.count(leg_id) for leg_id in leg_ids] == [1, 1, 1]
