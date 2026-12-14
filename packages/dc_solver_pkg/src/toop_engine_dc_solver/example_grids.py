# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Provides example grids for testing the dc_solver package."""

# ruff/sonar: noqa: PLR0915, S3776

import datetime
import os
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pypowsybl
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_dc_solver.jax.types import StaticInformation
from toop_engine_dc_solver.preprocess import NetworkData
from toop_engine_dc_solver.preprocess.convert_to_jax import load_grid
from toop_engine_grid_helpers.powsybl.example_grids import (
    basic_node_breaker_network_powsybl,
    create_busbar_b_in_ieee,
    create_busbar_outage_always_articulation_grid,
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    extract_bus_group_info_powsybl,
    parallel_pst_example,
    parallel_switch_edge_cases_node_breaker_network,
    powsybl_case30_with_psts,
    powsybl_extended_case57,
    three_node_pst_example,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_grid_helpers.powsybl.powsybl_helpers import (
    load_lf_params_from_fs,
    save_lf_params_to_fs,
    sort_powsybl_element_frame_by_id,
)
from toop_engine_importer.pypowsybl_import import preprocessing
from toop_engine_importer.pypowsybl_import.artificial_limits import create_artificial_limits
from toop_engine_importer.pypowsybl_import.powsybl_masks import make_masks, save_masks_to_filesystem
from toop_engine_interfaces.asset_topology.asset_topology import MasterAssetTopology
from toop_engine_interfaces.folder_structure import (
    NETWORK_MASK_NAMES,
    PREPROCESSING_PATHS,
)
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    AreaSettings,
    CgmesImporterParameters,
    DoubleLimits,
    LimitAdjustmentParameters,
    PreprocessParameters,
    ReassignmentLimits,
)
from toop_engine_interfaces.network_masks import create_default_network_masks
from toop_engine_interfaces.nminus1_definition import Nminus1Definition, load_nminus1_definition, save_nminus1_definition
from toop_engine_interfaces.types import OperationalLimit


def save_nminus1_definition_from_masks(folder: Path) -> None:
    """Write the N-1 definition matching the grid and masks saved in ``folder``, as the importer would.

    The Powsybl DC backend reads its outages from this definition. Absent masks, or masks whose shape
    does not match the grid, keep their default.
    """
    net = pypowsybl.network.load(folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    default_masks = create_default_network_masks(net)
    overrides = {}
    for mask_field in fields(default_masks):
        mask_file = folder / PREPROCESSING_PATHS["masks_path"] / NETWORK_MASK_NAMES[mask_field.name]
        default_mask = getattr(default_masks, mask_field.name)
        if mask_file.exists() and (saved_mask := np.load(mask_file)).shape == default_mask.shape:
            # Several fixtures save boolean masks as float, so realign with the default dtype.
            overrides[mask_field.name] = saved_mask.astype(default_mask.dtype)

    # The example folders carry no importer-built master topology, so no station busbars or couplers are monitored
    nminus1_definition = preprocessing.create_nminus1_definition_from_masks(
        net, replace(default_masks, **overrides), MasterAssetTopology(topology_id=folder.name, bus_groups=[])
    )
    save_nminus1_definition(folder / PREPROCESSING_PATHS["nminus1_definition_file_path"], nminus1_definition)


def save_artificial_limits(folder: Path) -> None:
    """Add the optimization limits to the grid in ``folder`` as the importer would, with double limits (1.0, 1.0).

    The limits are derived from the currents of an AC loadflow. The saved grid keeps the DC loadflow state.

    Parameters
    ----------
    folder : Path
        The data folder with the grid file and the N-1 definition.
    """
    grid_file = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    net = pypowsybl.network.load(grid_file)
    nminus1_definition = load_nminus1_definition(folder / PREPROCESSING_PATHS["nminus1_definition_file_path"])
    pypowsybl.loadflow.run_ac(net, get_cgmes_distributed_slack_parameters())
    no_worst_case = pl.DataFrame(
        schema={"element": pl.String, "side": pl.Int64, "n0": pl.Float64, "n1": pl.Float64},
    )
    create_artificial_limits(net, nminus1_definition, no_worst_case, DoubleLimits())
    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())
    net.save(grid_file)


def case57_data_powsybl(folder: Path) -> None:
    """Create a powsybl test grid with a PST and some operational limits"""
    net = powsybl_extended_case57()
    create_busbar_b_in_ieee(net)
    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())
    save_lf_params_to_fs(
        get_cgmes_distributed_slack_parameters(),
        DirFileSystem(folder),
        Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"]),
    )

    output_path_grid = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    output_path_grid.parent.mkdir(parents=True, exist_ok=True)
    net.save(output_path_grid)
    output_path_masks = folder / PREPROCESSING_PATHS["masks_path"]
    output_path_masks.mkdir(parents=True, exist_ok=True)
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["line_for_nminus1"],
        np.ones(len(net.get_lines()), dtype=bool),
    )
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["line_for_relieve"],
        np.ones(len(net.get_lines()), dtype=bool),
    )
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["line_disconnectable"],
        np.ones(len(net.get_lines()), dtype=bool),
    )
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["trafo_for_relieve"],
        np.ones(len(net.get_2_windings_transformers()), dtype=bool),
    )
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["trafo_for_nminus1"],
        np.ones(len(net.get_2_windings_transformers()), dtype=bool),
    )
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["line_overload_weight"],
        np.full(len(net.get_lines()), 2.0),
    )
    relevant_nodes = np.ones(len(net.get_buses()), dtype=bool)
    # Disable the slack
    relevant_nodes[0] = False
    np.save(output_path_masks / NETWORK_MASK_NAMES["relevant_subs"], relevant_nodes)
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["generator_for_nminus1"],
        np.ones(len(net.get_generators())),
    )

    np.random.seed(0)
    cross_coupler_limits = np.abs(np.random.randn(len(net.get_buses()))) * 100
    np.save(
        output_path_masks / NETWORK_MASK_NAMES["cross_coupler_limits"],
        cross_coupler_limits,
    )

    start_datetime_info_file_path = folder / PREPROCESSING_PATHS["start_datetime_info_file_path"]
    start_datetime_info_file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(start_datetime_info_file_path, "w", encoding="utf-8") as f:
        f.write(str(datetime.datetime.now()))

    extract_bus_group_info_powsybl(net, folder)
    save_nminus1_definition_from_masks(folder)


def case57_data_powsybl_xiidm(folder: Path) -> None:
    """Load a powsybl xiidm grid and save importing masks to the given folder path."""
    net = pypowsybl.network.load(folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    lf_result, *_ = pypowsybl.loadflow.run_ac(net, get_cgmes_distributed_slack_parameters())
    dir_system = DirFileSystem(folder)
    save_lf_params_to_fs(
        get_cgmes_distributed_slack_parameters(), dir_system, Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    )

    network_masks = make_masks(
        network=net,
        slack_id=lf_result.reference_bus_id,
        importer_parameters=CgmesImporterParameters(
            area_settings=AreaSettings(control_area=[""], view_area=[""], nminus1_area=[""], cutoff_voltage=1),
            data_folder=folder,
            grid_model_file=Path(folder) / PREPROCESSING_PATHS["grid_file_path_powsybl"],
        ),
    )
    save_masks_to_filesystem(network_masks, Path("."), dir_system)
    extract_bus_group_info_powsybl(net, folder)
    save_nminus1_definition_from_masks(folder)


def case14_powsybl(folder: Path) -> None:
    """The IEEE 14 bus case as a powsybl bus-branch grid, with a busbar B in every station, for basic tests

    Every line and transformer gets a permanent current limit equal to its N-0 AC current, so the grid is loaded to
    100 % in N-0 and overloaded in N-1. The artificial limits are added as the importer would. All lines are
    disconnectable. The AC loadflow of the L1-2-1 outage does not converge.
    """
    net = pypowsybl.network.create_ieee14()
    create_busbar_b_in_ieee(net)
    pypowsybl.loadflow.run_ac(net, get_cgmes_distributed_slack_parameters())
    branch_currents = pd.concat([net.get_lines()["i1"], net.get_2_windings_transformers()["i1"]])
    limits = pd.DataFrame(
        {
            "element_id": branch_currents.index,
            "side": "ONE",
            "name": OperationalLimit.PERMANENT.value,
            "type": "CURRENT",
            "value": branch_currents.to_numpy(),
            "acceptable_duration": -1,
        },
        index=pd.Index(branch_currents.index, name="element_id"),
    )
    net.create_operational_limits(limits)
    grid_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_path)

    masks_path = folder / PREPROCESSING_PATHS["masks_path"]
    masks_path.mkdir(parents=True, exist_ok=True)
    # The backend orders the buses as the saved grid loads them, so the mask is built against the reloaded grid.
    bus_ids = pypowsybl.network.load(grid_path).get_buses().index
    relevant_node_mask = np.asarray(bus_ids.isin(["VL2_0", "VL4_0", "VL5_0", "VL6_0", "VL9_0"]), dtype=bool)
    np.save(masks_path / NETWORK_MASK_NAMES["relevant_subs"], relevant_node_mask)

    line_mask = np.ones(len(net.get_lines()), dtype=bool)
    np.save(masks_path / NETWORK_MASK_NAMES["line_for_nminus1"], line_mask)
    np.save(masks_path / NETWORK_MASK_NAMES["line_for_relieve"], line_mask)
    np.save(masks_path / NETWORK_MASK_NAMES["line_disconnectable"], line_mask)
    trafo_mask = np.ones(len(net.get_2_windings_transformers()), dtype=bool)
    np.save(masks_path / NETWORK_MASK_NAMES["trafo_for_nminus1"], trafo_mask)
    np.save(masks_path / NETWORK_MASK_NAMES["trafo_for_relieve"], trafo_mask)
    np.save(masks_path / NETWORK_MASK_NAMES["generator_for_nminus1"], np.ones(len(net.get_generators()), dtype=bool))

    extract_bus_group_info_powsybl(net, folder)
    save_lf_params_to_fs(
        get_cgmes_distributed_slack_parameters(),
        DirFileSystem(folder),
        Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"]),
    )
    save_nminus1_definition_from_masks(folder)
    save_artificial_limits(folder)


def case300_powsybl(folder: Path, first_fifty_bus_groups: bool = True) -> None:
    """The case300 network with a powsybl grid"""
    net = pypowsybl.network.create_ieee300()
    create_busbar_b_in_ieee(net)
    os.makedirs(folder, exist_ok=True)
    grid_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_path)

    output_path_masks = folder / PREPROCESSING_PATHS["masks_path"]
    output_path_masks.mkdir(parents=True, exist_ok=True)

    rel_sub_mask = np.ones(len(net.get_buses()), dtype=bool)
    if first_fifty_bus_groups:
        rel_sub_mask[50:] = False
    np.save(output_path_masks / NETWORK_MASK_NAMES["relevant_subs"], rel_sub_mask)

    line_mask = np.ones(len(net.get_lines()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_relieve"], line_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_nminus1"], line_mask)

    trafo_mask = np.ones(len(net.get_2_windings_transformers()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_relieve"], trafo_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_nminus1"], trafo_mask)

    gen_mask = np.ones(len(net.get_generators()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["generator_for_nminus1"], gen_mask)

    extract_bus_group_info_powsybl(net, folder)
    save_lf_params_to_fs(
        get_cgmes_distributed_slack_parameters(),
        DirFileSystem(folder),
        Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"]),
    )
    save_nminus1_definition_from_masks(folder)


def case30_with_psts_powsybl(folder: Path) -> None:
    """Create the powsybl case30 PST example scenario.

    Parameters
    ----------
    folder : Path
        Target folder that receives the generated grid, masks, and topology data.
    """
    net = powsybl_case30_with_psts()
    create_busbar_b_in_ieee(net)

    grid_file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)

    output_path_masks = folder / PREPROCESSING_PATHS["masks_path"]
    output_path_masks.mkdir(parents=True, exist_ok=True)

    rel_sub_mask = np.ones(len(net.get_buses()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["relevant_subs"], rel_sub_mask)

    line_mask = np.ones(len(net.get_lines()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_relieve"], line_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_nminus1"], line_mask)

    trafos = sort_powsybl_element_frame_by_id(net.get_2_windings_transformers())
    pst_ids = net.get_phase_tap_changers().index
    trafo_mask = np.ones(len(trafos), dtype=bool)
    trafo_has_pst_tap = trafos.index.isin(pst_ids)
    trafo_mask_groups = np.full(len(trafos), -1, dtype=int)
    trafo_mask_groups[trafo_has_pst_tap] = np.arange(np.sum(trafo_has_pst_tap))
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_relieve"], trafo_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_nminus1"], trafo_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_controllable"], trafo_has_pst_tap)

    gen_mask = np.ones(len(net.get_generators()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["generator_for_nminus1"], gen_mask)

    extract_bus_group_info_powsybl(net, folder)
    save_lf_params_to_fs(
        get_cgmes_distributed_slack_parameters(),
        DirFileSystem(folder),
        Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"]),
    )
    save_nminus1_definition_from_masks(folder)


def node_breaker_folder_powsybl(folder: Path) -> None:
    """Copy over all data from the data folder"""
    net = basic_node_breaker_network_powsybl()
    file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    net.save(file_path)
    importer_parameters = CgmesImporterParameters(
        grid_model_file=file_path,
        data_folder=folder,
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
    )
    _ = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)
    dir_fs = DirFileSystem(folder)
    lf_params = load_lf_params_from_fs(dir_fs, Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"]))
    load_grid(
        data_folder_dirfs=dir_fs,
        parameters=PreprocessParameters(
            action_set_filter_bsdf_lodf=True,
            preprocess_bb_outages=True,
        ),
        status_update_fn=None,
        lf_params=lf_params,
    )


def parallel_switch_edge_cases_node_breaker_folder(folder: Path) -> NetworkData:
    """Create and preprocess the compact parallel-switch node-breaker grid.

    Returns
    -------
    NetworkData
        Preprocessed network data for assertions and action replay tests.
    """
    net = parallel_switch_edge_cases_node_breaker_network()
    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())

    grid_file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)

    importer_parameters = CgmesImporterParameters(
        grid_model_file=grid_file_path,
        data_folder=folder,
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
    )
    _ = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)

    # Keep all four edge-case substations relevant, independently of the generic mask heuristic.
    relevant_substation_mask = np.asarray(net.get_buses().index != "VL_PARALLEL_SLACK_0", dtype=bool)
    np.save(
        folder / PREPROCESSING_PATHS["masks_path"] / NETWORK_MASK_NAMES["relevant_subs"],
        relevant_substation_mask,
    )
    extract_bus_group_info_powsybl(net, folder)

    filesystem = DirFileSystem(str(folder))
    _, _, network_data = load_grid(
        data_folder_dirfs=filesystem,
        parameters=PreprocessParameters(
            preprocess_bb_outages=False,
            electrical_reassignment_limits=ReassignmentLimits(max_reassignments_per_sub=0),
        ),
        status_update_fn=None,
        lf_params=get_cgmes_distributed_slack_parameters(),
    )
    return network_data


def three_node_pst_example_folder_powsybl(folder: Path) -> None:
    """Create a simple 3 node example to test PST optimization"""
    net = three_node_pst_example()

    grid_file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)

    output_path_masks = folder / PREPROCESSING_PATHS["masks_path"]
    output_path_masks.mkdir(parents=True, exist_ok=True)
    rel_sub_mask = np.zeros(len(net.get_buses()), dtype=bool)
    rel_sub_mask[1:3] = True
    np.save(output_path_masks / NETWORK_MASK_NAMES["relevant_subs"], rel_sub_mask)
    line_mask = np.ones(len(net.get_lines()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_relieve"], line_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_nminus1"], line_mask)
    trafo_mask = np.ones(len(net.get_2_windings_transformers()), dtype=bool)
    trafo_has_pst_tap = np.array([True, True], dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_relieve"], trafo_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_for_nminus1"], trafo_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["trafo_controllable"], trafo_has_pst_tap)

    extract_bus_group_info_powsybl(net, folder)
    save_lf_params_to_fs(
        get_cgmes_distributed_slack_parameters(),
        DirFileSystem(folder),
        Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"]),
    )
    save_nminus1_definition_from_masks(folder)


def complex_grid_battery_hvdc_svc_3w_trafo_data_folder(folder: Path, linear_pst: np.ndarray | None = None) -> NetworkData:
    """Create a preprocessed folder for create_complex_grid_battery_hvdc_svc_3w_trafo().

    Runs the importer and preprocessing.

    Parameter:
    folder: Path
        The root folder where the data is saved to.
    linear_pst: np.ndarray | None
        The linear PST coefficients to use during the creation of the grid.
    Returns:
    NetworkData
        The network data after preprocessing, which can be used for testing the consistency of the preprocessing step
    """
    # Connect the out of service line to bring the second PST operational
    net = create_complex_grid_battery_hvdc_svc_3w_trafo(linear_pst=linear_pst, connect_line_out_of_service=True)
    # islanding trafo3w
    # net.open_switch("NL_3W_1_HV_DISCONNECTOR_2")
    # net.close_switch("NL_3W_1_HV_DISCONNECTOR_3")
    # # line
    # net.open_switch("L_NL_1_21_DISCONNECTOR_43_1")
    # net.close_switch("L_NL_1_21_DISCONNECTOR_43_2")
    # # gen
    # net.open_switch("GEN_NL_DISCONNECTOR_65_1")
    # net.close_switch("GEN_NL_DISCONNECTOR_65_2")
    # # load
    # net.open_switch("load_NL_DISCONNECTOR_67_1")
    # net.close_switch("load_NL_DISCONNECTOR_67_2")

    # #dangling
    # net.open_switch("Dangling_NL_BE_2_NL_DISCONNECTOR_53_1")
    # net.close_switch("Dangling_NL_BE_2_NL_DISCONNECTOR_53_2")

    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())

    grid_file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)

    # Neither the radial line nor the busbar of the NL deep island generator is an N-1 case, so the generator outage is
    # the only reason to keep its node out of the node reduction
    ignore_list_file = folder / "ignore_list.csv"
    ignore_list_file.write_text("grid_model_id;reason\nL_NL_6_GB_7;radial_line\nVL_NL_6_380;radial_voltage_level\n")

    importer_parameters = CgmesImporterParameters(
        grid_model_file=folder / PREPROCESSING_PATHS["grid_file_path_powsybl"],
        data_folder=folder,
        ignore_list_file=ignore_list_file,
        area_settings=AreaSettings(
            cutoff_voltage=1.0,
            control_area=["BE", "NL"],  # NOTE: Do not add "FR", as the exclusion is part of a test
            view_area=["BE", "NL"],  # NOTE: Do not add "FR", as the exclusion is part of a test
            nminus1_area=["BE", "NL"],  # NOTE: Do not add "FR", as the exclusion is part of a test
            dso_trafo_factors=None,  # We deactivate this so the limits are the same in runner and solver
            dso_trafo_weight=1.0,
            border_line_factors=None,
            border_line_weight=1.0,
        ),
    )

    _ = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)

    _info, _static_information, network_data = load_grid(
        data_folder_dirfs=DirFileSystem(str(folder)),
    )

    return network_data


def complex_grid_with_nminus1_definition_data_folder(
    folder: Path, nminus1_definition: Nminus1Definition
) -> tuple[StaticInformation, NetworkData]:
    """Import create_complex_grid_battery_hvdc_svc_3w_trafo() with an input N-1 definition and run DC preprocessing.

    Parameters
    ----------
    folder : Path
        The root folder where the data is saved to.
    nminus1_definition : Nminus1Definition
        The input N-1 definition handed to the importer, which makes it authoritative.

    Returns
    -------
    tuple[StaticInformation, NetworkData]
        The static information and network data after preprocessing.
    """
    net = create_complex_grid_battery_hvdc_svc_3w_trafo(connect_line_out_of_service=True)
    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())
    grid_file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)
    input_nminus1_definition_file = folder / "input_nminus1_definition.json"
    save_nminus1_definition(input_nminus1_definition_file, nminus1_definition)

    preprocessing.import_grid_with_security_analysis(
        importer_parameters=CgmesImporterParameters(
            grid_model_file=grid_file_path,
            data_folder=folder,
            input_nminus1_definition_file=input_nminus1_definition_file,
            fail_on_non_convergence=False,
            area_settings=AreaSettings(
                cutoff_voltage=1.0,
                control_area=["BE", "NL"],
                view_area=["BE", "NL"],
                nminus1_area=["BE", "NL"],
                dso_trafo_factors=None,
                dso_trafo_weight=1.0,
                border_line_factors=None,
                border_line_weight=1.0,
            ),
        )
    )
    _stats, static_information, network_data = load_grid(data_folder_dirfs=DirFileSystem(str(folder)))
    return static_information, network_data


def busbar_outage_always_articulation_data_folder(folder: Path) -> NetworkData:
    """Create a preprocessed folder for the always-articulation busbar outage regression grid."""
    net = create_busbar_outage_always_articulation_grid()
    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())

    grid_file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)

    output_path_masks = folder / PREPROCESSING_PATHS["masks_path"]
    output_path_masks.mkdir(parents=True, exist_ok=True)

    rel_sub_mask = np.zeros(len(net.get_buses()), dtype=bool)
    rel_sub_mask[net.get_buses().index.get_loc("VL2_0")] = True
    np.save(output_path_masks / NETWORK_MASK_NAMES["relevant_subs"], rel_sub_mask)

    line_mask = np.ones(len(net.get_lines()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_relieve"], line_mask)
    np.save(output_path_masks / NETWORK_MASK_NAMES["line_for_nminus1"], line_mask)

    gen_mask = np.ones(len(net.get_generators()), dtype=bool)
    np.save(output_path_masks / NETWORK_MASK_NAMES["generator_for_nminus1"], gen_mask)

    # Outage every busbar of the relevant station, as the importer's busbar mask does.
    busbar_mask = (net.get_busbar_sections(attributes=["bus_id"])["bus_id"] == "VL2_0").to_numpy()
    np.save(output_path_masks / NETWORK_MASK_NAMES["busbar_for_nminus1"], busbar_mask)

    extract_bus_group_info_powsybl(net, folder)
    save_nminus1_definition_from_masks(folder)

    _info, _static_information, network_data = load_grid(
        data_folder_dirfs=DirFileSystem(str(folder)),
    )
    save_lf_params_to_fs(
        get_cgmes_distributed_slack_parameters(),
        DirFileSystem(str(folder)),
        Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"]),
    )

    return network_data


def parallel_pst_data_folder(folder: Path) -> NetworkData:
    """Create a preprocessed folder for parallel_pst_example().

    Runs the importer and preprocessing.

    Parameter:
    folder: Path
        The root folder where the data is saved to.
    Returns:
    NetworkData
        The network data after preprocessing, which can be used for testing the consistency of the preprocessing step
    """
    net = parallel_pst_example()
    pypowsybl.loadflow.run_dc(net, get_cgmes_distributed_slack_parameters())

    grid_file_path = folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    grid_file_path.parent.mkdir(parents=True, exist_ok=True)
    net.save(grid_file_path)

    importer_parameters = CgmesImporterParameters(
        grid_model_file=folder / PREPROCESSING_PATHS["grid_file_path_powsybl"],
        data_folder=folder,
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
    )

    _ = preprocessing.import_grid_with_security_analysis(importer_parameters=importer_parameters)

    preprocessing_parameters = PreprocessParameters(action_set_clip=2**4, preprocess_bb_outages=False)
    _info, _static_information, network_data = load_grid(
        data_folder_dirfs=DirFileSystem(folder),
        status_update_fn=None,
        parameters=preprocessing_parameters,
    )

    return network_data
