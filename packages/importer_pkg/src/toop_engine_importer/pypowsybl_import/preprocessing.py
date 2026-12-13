# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Module contains functions for the pypowsybl preprocessing for the grid export into the loadflow solver.

File: preprocessing.py
Author:  Benjamin Petrick
Created: 2024-09-04
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pypowsybl
import structlog
from beartype.typing import (
    Any,  # noqa: F401
    Literal,
    Mapping,
    Optional,
    Union,
)
from fsspec import AbstractFileSystem
from fsspec.implementations.local import LocalFileSystem
from pypowsybl.loadflow import VoltageInitMode
from pypowsybl.network.impl.network import Network
from toop_engine_contingency_analysis.pypowsybl import propagate_busbar_contingencies, run_contingency_analysis_powsybl
from toop_engine_grid_helpers.powsybl import powsybl_station_to_graph
from toop_engine_grid_helpers.powsybl.loadflow_parameters import (
    get_cgmes_distributed_slack_parameters,
    get_default_security_analysis_parameters,
    get_powsybl_loadflow_parameters,
)
from toop_engine_grid_helpers.powsybl.powsybl_asset_topo import get_bus_breaker_master_asset_topology
from toop_engine_grid_helpers.powsybl.powsybl_helpers import (
    balance_grid,
    load_lf_params_from_fs,
    load_powsybl_from_fs,
    save_lf_params_to_fs,
    save_powsybl_to_fs,
    sort_powsybl_element_frame_by_id,
)
from toop_engine_grid_helpers.powsybl.trafo3w_legs import TRAFO3W_LEG_PATTERN
from toop_engine_importer.pypowsybl_import import network_analysis
from toop_engine_importer.pypowsybl_import.artificial_limits import (
    add_default_permanent_limits,
    attach_artificial_limits_to_results,
    compute_dc_artificial_limit_metrics,
    compute_initial_metrics,
)
from toop_engine_importer.pypowsybl_import.contingency_from_file.nminus1_definition_conversion import (
    convert_three_winding_transformers_in_nminus1_definition,
    get_nminus1_definition_element_ids,
)
from toop_engine_importer.pypowsybl_import.contingency_from_file.nminus1_definition_input import (
    filter_nminus1_definition_to_network,
    load_nminus1_definition_for_network,
)
from toop_engine_importer.pypowsybl_import.data_classes import PreProcessingStatistics
from toop_engine_importer.pypowsybl_import.loadflow_based_current_limits import create_new_border_limits
from toop_engine_importer.pypowsybl_import.network_reduction import (
    get_voltage_level_ids_of_elements,
    reduce_network_based_on_area_settings,
)
from toop_engine_importer.pypowsybl_import.powsybl_masks import make_masks, save_masks_to_filesystem
from toop_engine_interfaces.asset_topology.asset_topology import MasterAssetTopology
from toop_engine_interfaces.filesystem_helper import copy_file_fs, save_pydantic_model_fs
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS
from toop_engine_interfaces.loadflow_results_polars import LoadflowResultsPolars
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    BaseImporterParameters,
    CgmesImporterParameters,
    Trafo3wLegMonitoring,
    UcteImporterParameters,
)
from toop_engine_interfaces.messages.preprocess.preprocess_results import (
    ImportResult,
)
from toop_engine_interfaces.network_masks import NetworkMasks
from toop_engine_interfaces.nminus1_definition import (
    CONSTRAINT_BY_MASKS,
    HOLD_CONSTRAINTS,
    MONITORED_CONSTRAINTS,
    RELIEVE_CONSTRAINTS,
    Contingency,
    GridElement,
    LoadingConstraint,
    MonitoredElement,
    Nminus1Definition,
    get_monitored_station_elements,
)
from toop_engine_interfaces.status_update import StatusUpdateFn, empty_status_update_fn
from toop_engine_interfaces.types import MetricType

logger = structlog.get_logger(__name__)


class BaseCaseNotConvergedError(RuntimeError):
    """The base case loadflow of the import did not converge, so the import cannot continue."""


def save_preprocessing_statistics_filesystem(
    statistics: PreProcessingStatistics, filesystem: AbstractFileSystem, file_path: Union[str, Path]
) -> None:
    """Save the preprocessing statistics to the filesystem.

    Parameters
    ----------
    statistics: PreProcessingStatistics
        The statistics to save.
    file_path: Path
        The file to save the preprocessing statistics to.
    filesystem: AbstractFileSystem
        The filesystem to save the file to.
    """
    with filesystem.open(str(file_path), "w") as f:
        f.write(statistics.model_dump_json(indent=4))


def load_preprocessing_statistics_filesystem(file_path: Path, filesystem: AbstractFileSystem) -> PreProcessingStatistics:
    """Load the preprocessing statistics from the file.

    Parameters
    ----------
    file_path: Path
        The file to load the preprocessing statistics from.
    filesystem: AbstractFileSystem
        The filesystem to load the file from.

    Returns
    -------
    statistics: PreProcessingStatistics
        The loaded statistics.

    """
    with filesystem.open(str(file_path), "r") as f:
        statistics = json.load(f)
    import_result = PreProcessingStatistics(**statistics)
    return import_result


def _create_monitored_elements(
    elements: pd.DataFrame,
    relieve_mask: np.ndarray,
    hold_mask: np.ndarray,
    element_type: str,
    kind: Literal["branch", "bus", "injection", "switch"],
    weights: Optional[np.ndarray] = None,
    drop_duplicates: bool = False,
) -> list[MonitoredElement]:
    """Create the monitored elements of one element type, with the loading constraint given by the two masks.

    Parameters
    ----------
    elements : pd.DataFrame
        The element table with a name column, aligned with the masks.
    relieve_mask : np.ndarray
        Elements that are healed if overloaded. These get the loading constraint RELIEVE.
    hold_mask : np.ndarray
        Elements that are not to be made worse. These get the loading constraint HOLD. An element in both masks
        gets the loading constraint RELIEVE_HOLD.
    element_type : str
        The type string of the created elements.
    kind : Literal["branch", "bus", "injection", "switch"]
        The kind of the created elements.
    weights : Optional[np.ndarray]
        The overload weight per element, aligned with the masks. Stored as weight, 1.0 if not given.
    drop_duplicates : bool
        Whether to drop duplicated rows after selecting, needed for the legs of converted 3w transformers.

    Returns
    -------
    list[MonitoredElement]
        The monitored elements in table order.
    """
    selected = relieve_mask | hold_mask
    weights = np.ones(len(elements)) if weights is None else weights
    frame = elements[selected].assign(relieve=relieve_mask[selected], hold=hold_mask[selected], weight=weights[selected])
    if drop_duplicates:
        frame = frame.drop_duplicates()
    return [
        MonitoredElement(
            id=idx,
            name=row["name"],
            type=element_type,
            kind=kind,
            loading_constraint=CONSTRAINT_BY_MASKS[(bool(row["relieve"]), bool(row["hold"]))],
            weight=float(row["weight"]),
        )
        for idx, row in frame.iterrows()
    ]


def create_nminus1_definition_from_masks(
    network: Network, network_masks: NetworkMasks, master_topology: MasterAssetTopology
) -> Nminus1Definition:
    """Create the N-1 definition from the network masks.

    Parameters
    ----------
    network: Network
        The network to create the N-1 definition for.
    network_masks: NetworkMasks
        The network masks to create the N-1 definition from.
    master_topology: MasterAssetTopology
        The asset-topology master data providing the busbars and couplers of the relevant stations.

    Returns
    -------
    Nminus1Definition
        The created N-1 definition.
    """
    contingencies = [Contingency(id="BASECASE", name="BASECASE", elements=[])]

    lines = network.get_lines(attributes=["name"])
    monitored_lines = _create_monitored_elements(
        lines,
        network_masks.line_for_relieve,
        network_masks.line_for_hold,
        "LINE",
        "branch",
        weights=network_masks.line_overload_weight,
    )
    outaged_lines = [
        Contingency(id=idx, name=row["name"], elements=[GridElement(id=idx, name=row["name"], type="LINE", kind="branch")])
        for idx, row in lines[network_masks.line_for_nminus1].iterrows()
    ]

    trafos = sort_powsybl_element_frame_by_id(network.get_2_windings_transformers(attributes=["name"]))
    is_trafo2w = ~trafos.index.str.contains(TRAFO3W_LEG_PATTERN)
    monitored_trafos = _create_monitored_elements(
        trafos,
        is_trafo2w & network_masks.trafo_for_relieve,
        is_trafo2w & network_masks.trafo_for_hold,
        "TWO_WINDINGS_TRANSFORMER",
        "branch",
        weights=network_masks.trafo_overload_weight,
    )
    outaged_trafos = [
        Contingency(
            id=idx,
            name=row["name"],
            elements=[GridElement(id=idx, name=row["name"], type="TWO_WINDINGS_TRANSFORMER", kind="branch")],
        )
        for idx, row in trafos[is_trafo2w & network_masks.trafo_for_nminus1].iterrows()
    ]

    is_trafo3w = trafos.index.str.contains(TRAFO3W_LEG_PATTERN)
    trafos.index = trafos.index.str.replace(TRAFO3W_LEG_PATTERN, "", regex=True)
    if not trafos.empty:
        trafos.name = trafos.name.str.replace(TRAFO3W_LEG_PATTERN, "", regex=True)

    monitored_trafo3w = _create_monitored_elements(
        trafos,
        is_trafo3w & network_masks.trafo_for_relieve,
        is_trafo3w & network_masks.trafo_for_hold,
        "THREE_WINDINGS_TRANSFORMER",
        "branch",
        weights=network_masks.trafo_overload_weight,
        drop_duplicates=True,
    )
    outaged_trafo3w = [
        Contingency(
            id=idx,
            name=row["name"],
            elements=[GridElement(id=idx, name=row["name"], type="THREE_WINDINGS_TRANSFORMER", kind="branch")],
        )
        for idx, row in trafos[is_trafo3w & network_masks.trafo_for_nminus1].drop_duplicates().iterrows()
    ]

    tie_lines = network.get_tie_lines(attributes=["name"])
    monitored_tie_lines = _create_monitored_elements(
        tie_lines,
        network_masks.tie_line_for_relieve,
        network_masks.tie_line_for_hold,
        "TIE_LINE",
        "branch",
        weights=network_masks.tie_line_overload_weight,
    )
    outaged_tie_lines = [
        Contingency(
            id=idx, name=row["name"], elements=[GridElement(id=idx, name=row["name"], type="TIE_LINE", kind="branch")]
        )
        for idx, row in tie_lines[network_masks.tie_line_for_nminus1].iterrows()
    ]

    boundary_lines = network.get_boundary_lines(attributes=["name", "paired"])
    outaged_boundary = [
        Contingency(
            id=idx,
            name=row["name"],
            elements=[
                GridElement(id=idx, name=row["name"], type="BOUNDARY_LINE", kind="injection"),
            ],
        )
        for idx, row in boundary_lines[network_masks.boundary_line_for_nminus1 & ~boundary_lines["paired"]].iterrows()
    ]

    generators = network.get_generators(attributes=["name"])
    outaged_generators = [
        Contingency(
            id=idx, name=row["name"], elements=[GridElement(id=idx, name=row["name"], type="GENERATOR", kind="injection")]
        )
        for idx, row in generators[network_masks.generator_for_nminus1].iterrows()
    ]

    loads = network.get_loads(attributes=["name"])
    outaged_loads = [
        Contingency(
            id=idx, name=row["name"], elements=[GridElement(id=idx, name=row["name"], type="LOAD", kind="injection")]
        )
        for idx, row in loads[network_masks.load_for_nminus1].iterrows()
    ]

    relevant_voltage_level_ids = set(
        network.get_buses(attributes=["voltage_level_id"])["voltage_level_id"][network_masks.relevant_subs]
    )
    monitored_stations = get_monitored_station_elements(
        [bus_group for bus_group in master_topology.bus_groups if bus_group.voltage_level_id in relevant_voltage_level_ids]
    )
    monitored_station_ids = {element.id for element in monitored_stations}

    switches = network.get_switches(attributes=["name"])
    monitored_switches = [
        element
        for element in _create_monitored_elements(
            switches, network_masks.switch_for_relieve, network_masks.switch_for_hold, "SWITCH", "switch"
        )
        if element.id not in monitored_station_ids
    ]
    outaged_switches = [
        Contingency(id=idx, name=row["name"], elements=[GridElement(id=idx, name=row["name"], type="SWITCH", kind="branch")])
        for idx, row in switches[network_masks.switch_for_nminus1].iterrows()
    ]

    busbar_sections = network.get_busbar_sections(attributes=["name"])
    outaged_busbars = [
        Contingency(
            id=idx,
            name=row["name"],
            elements=[GridElement(id=idx, name=row["name"], type="BUSBAR_SECTION", kind="bus")],
        )
        for idx, row in busbar_sections[network_masks.busbar_for_nminus1].iterrows()
    ]

    nminus1_definition = Nminus1Definition(
        monitored_elements=(
            monitored_lines
            + monitored_trafos
            + monitored_trafo3w
            + monitored_tie_lines
            + monitored_switches
            + monitored_stations
        ),
        contingencies=(
            contingencies
            + outaged_lines
            + outaged_trafos
            + outaged_trafo3w
            + outaged_tie_lines
            + outaged_boundary
            + outaged_generators
            + outaged_loads
            + outaged_switches
            + outaged_busbars
        ),
        id_type="powsybl",
    )
    return nminus1_definition


def create_nminus1_definition(
    network: Network,
    network_masks: NetworkMasks,
    master_topology: MasterAssetTopology,
    input_nminus1_definition: Optional[Nminus1Definition] = None,
    *,
    trafo3w_leg_monitoring: Trafo3wLegMonitoring = Trafo3wLegMonitoring.ALL_LEGS,
) -> Nminus1Definition:
    """Create the N-1 definition that is saved next to the processed grid.

    The input N-1 definition is authoritative and not filtered by the area settings; without one, the definition is
    derived from the network masks. Three-winding transformers are then replaced by their two-winding legs, and an
    input definition is checked against ``network`` again, dropping elements that preprocessing removed.

    Parameters
    ----------
    network : Network
        The processed grid, after the three-winding transformer conversion.
    network_masks : NetworkMasks
        The network masks, used when no input N-1 definition is given.
    master_topology : MasterAssetTopology
        The asset-topology master data, used when no input N-1 definition is given.
    input_nminus1_definition : Optional[Nminus1Definition]
        The grid-validated input N-1 definition, if any.
    trafo3w_leg_monitoring : Trafo3wLegMonitoring
        How the legs of a monitored three-winding transformer are monitored, in both journeys.

    Returns
    -------
    Nminus1Definition
        The N-1 definition referencing only elements of the processed grid. Its id type is that of the input definition,
        or "powsybl" if it has none, since its ids are those of the processed grid.
    """
    if input_nminus1_definition is None:
        nminus1_definition = create_nminus1_definition_from_masks(network, network_masks, master_topology)
        logger.warning("No input N-1 definition provided, creating one from network masks.")
        return convert_three_winding_transformers_in_nminus1_definition(
            nminus1_definition, network, leg_monitoring=trafo3w_leg_monitoring
        )
    nminus1_definition = convert_three_winding_transformers_in_nminus1_definition(
        input_nminus1_definition, network, leg_monitoring=trafo3w_leg_monitoring
    )
    nminus1_definition = filter_nminus1_definition_to_network(nminus1_definition, network)
    if nminus1_definition.id_type is None:
        nminus1_definition = nminus1_definition.model_copy(update={"id_type": "powsybl"})
    return nminus1_definition


def get_input_nminus1_definition_voltage_level_ids(
    network: Network, input_nminus1_definition: Optional[Nminus1Definition]
) -> list[str]:
    """Get the voltage levels of all input N-1 elements, including the star voltage levels of converted 3W trafos.

    Network reduction keeps them, because the input N-1 definition takes precedence over the area settings.

    Parameters
    ----------
    network : Network
        The grid after the three-winding transformer conversion and before the reduction.
    input_nminus1_definition : Optional[Nminus1Definition]
        The grid-validated input N-1 definition, if any.

    Returns
    -------
    list[str]
        The voltage level ids to keep, empty if no input N-1 definition is given.
    """
    if input_nminus1_definition is None:
        return []
    converted_definition = convert_three_winding_transformers_in_nminus1_definition(input_nminus1_definition, network)
    return get_voltage_level_ids_of_elements(network, get_nminus1_definition_element_ids(converted_definition))


def load_and_prepare_network(
    importer_parameters: BaseImporterParameters,
    processed_gridfile_fs: AbstractFileSystem,
    unprocessed_gridfile_fs: AbstractFileSystem,
    status_update_fn: StatusUpdateFn,
) -> tuple[Network, Optional[Nminus1Definition]]:
    """Copy, load, and normalize the input network before preprocessing.

    An input N-1 definition is validated before the three-winding transformer conversion, as it uses their original ids.

    Parameters
    ----------
    importer_parameters : BaseImporterParameters
        Parameters describing the input grid file and output folder.
    processed_gridfile_fs : AbstractFileSystem
        Filesystem where the original input grid is archived.
    unprocessed_gridfile_fs : AbstractFileSystem
        Filesystem from which the input grid is loaded.
    status_update_fn : StatusUpdateFn
        Callback used to report preprocessing progress.

    Returns
    -------
    Network
        The loaded and normalized network.
    Optional[Nminus1Definition]
        The grid-validated input N-1 definition, or None if `importer_parameters.input_nminus1_definition_file` is None.
    """
    copy_file_fs(
        src_fs=unprocessed_gridfile_fs,
        src_path=importer_parameters.grid_model_file.as_posix(),
        dest_fs=processed_gridfile_fs,
        dest_path=(
            importer_parameters.data_folder
            / PREPROCESSING_PATHS["original_gridfile_path"]
            / importer_parameters.grid_model_file.name
        ).as_posix(),
    )

    status_update_fn("load_from_fs", "start loading grid file")
    network = load_powsybl_from_fs(
        filesystem=unprocessed_gridfile_fs,
        file_path=importer_parameters.grid_model_file,
        parameters={"iidm.import.cgmes.post-processors": "cgmesGLImport", "iidm.import.cgmes.cgm-with-subnetworks": "false"},
    )
    network_analysis.remove_branches_with_same_bus(network)
    status_update_fn("load_from_fs", "done loading grid file")

    input_nminus1_definition = None
    if importer_parameters.input_nminus1_definition_file is not None:
        status_update_fn("load_from_fs", "Validating the input N-1 definition against the grid")
        input_nminus1_definition = load_nminus1_definition_for_network(
            network=network,
            file_path=importer_parameters.input_nminus1_definition_file,
            filesystem=unprocessed_gridfile_fs,
        )

    pypowsybl.network.replace_3_windings_transformers_with_3_2_windings_transformers(network)
    if pypowsybl.__version__ <= "1.12.0":
        # Fix the bug, where the operational limits of the 2winding transformers are not set correctly
        op_lim = network.get_operational_limits(all_attributes=True, show_inactive_sets=True)
        trafo3w_lims = op_lim[op_lim.index.str.contains(TRAFO3W_LEG_PATTERN)][["group_name"]].rename(
            columns={"group_name": "selected_limits_group_1"}
        )
        trafo3w_lims.index.name = "id"
        network.update_2_windings_transformers(trafo3w_lims)

    return network, input_nminus1_definition


@dataclass(frozen=True)
class ImportedGridModel:
    """The outcome of an import, including its AC security analysis."""

    import_result: ImportResult
    """The statistics of the import."""

    initial_loadflow: LoadflowResultsPolars
    """The AC N-1 results of the imported grid, with the permanent and the artificial branch limits."""

    initial_metrics: dict[MetricType, float]
    """The metrics of the initial loadflow. Metrics of limits that no branch has are left out."""


def import_grid_with_security_analysis(  # noqa: PLR0915
    importer_parameters: Union[UcteImporterParameters, CgmesImporterParameters],
    status_update_fn: StatusUpdateFn = empty_status_update_fn,
    processed_gridfile_fs: Optional[AbstractFileSystem] = None,
    unprocessed_gridfile_fs: Optional[AbstractFileSystem] = None,
    *,
    job_id: str = "",
) -> ImportedGridModel:
    """Import the grid file and run its AC security analysis, which sets the artificial limits.

    Saves data and network to the output folder. The security analysis runs once. Its results, with the artificial
    limits attached, are returned as the initial loadflow, so no second analysis is needed.

    Parameters
    ----------
    importer_parameters: Union[UcteImporterParameters, CgmesImporterParameters]
        Parameters that are required to import the data from a UCTE or CGMES file. This will utilize
        powsybl and the powsybl backend to the loadflow solver
    status_update_fn: StatusUpdateFn
        A function to call to signal progress in the preprocessing pipeline. Takes a stage, an
        optional message and network stats as parameters
    processed_gridfile_fs: Optional[AbstractFileSystem]
        A filesystem where the processed gridfiles are stored. If None, the local filesystem is used
    unprocessed_gridfile_fs: Optional[AbstractFileSystem]
        A filesystem where the unprocessed gridfiles are stored. If None, the local filesystem is used.
    job_id: str
        The job id stored with the initial loadflow.

    Returns
    -------
    ImportedGridModel
        The statistics of the import, the initial loadflow and its metrics.

    Raises
    ------
    BaseCaseNotConvergedError
        If the base case loadflow does not converge, before or after the preprocessing changes to the network.
    """
    if unprocessed_gridfile_fs is None:
        unprocessed_gridfile_fs = LocalFileSystem()
    if processed_gridfile_fs is None:
        processed_gridfile_fs = LocalFileSystem()
    network, input_nminus1_definition = load_and_prepare_network(
        importer_parameters=importer_parameters,
        processed_gridfile_fs=processed_gridfile_fs,
        unprocessed_gridfile_fs=unprocessed_gridfile_fs,
        status_update_fn=status_update_fn,
    )

    # Iterate over Loadflow parameters and voltage initialization methods to find a converging loadflow.
    # This is necessary because some grid files do not converge with the
    # default loadflow parameters and voltage initialization method.

    statistics = PreProcessingStatistics(
        import_result=ImportResult(data_folder=importer_parameters.data_folder, grid_type=importer_parameters.data_type),
        import_parameter=importer_parameters,
    )

    # a loadflow is needed for the network set_tie_line_boundary_equivalents and later for the reduction
    lf_params, main_result = _run_initial_loadflow(importer_parameters, network, unprocessed_gridfile_fs)
    if main_result.status != pypowsybl.loadflow.ComponentStatus.CONVERGED:
        raise BaseCaseNotConvergedError("The base case loadflow did not converge, preprocessing stopped.")

    # set_tie_line_boundary_equivalents
    # sets the p0 and q0 of the boundary lines to match the actual flow over the tie line
    # This is needed if the grid is reduced and a tie line is removed -> wrong loadflow if the p0 and q0 is not set
    network_analysis.set_tie_line_boundary_equivalents(net=network)

    if importer_parameters.network_reduction_voltage_level_range >= 0:
        status_update_fn("reduce_network_to_view_area", "Reducing network to view area")
        reduce_network_based_on_area_settings(
            net=network,
            importer_parameters=importer_parameters,
            extra_voltage_level_ids=get_input_nminus1_definition_voltage_level_ids(network, input_nminus1_definition),
        )

    status_update_fn("apply_cb_list", "Applying Whitelists")
    if importer_parameters.data_type == "ucte":
        # TODO: move to UCTE Toolset after all PRs are merged
        apply_preprocessing_changes_to_network(
            network=network,
            statistics=statistics,
            status_update_fn=status_update_fn,
        )

        # apply black and white list
        statistics = network_analysis.apply_cb_lists(
            network=network,
            statistics=statistics,
            white_list_file=importer_parameters.white_list_file,
            black_list_file=importer_parameters.black_list_file,
            fs=unprocessed_gridfile_fs,
        )
    elif importer_parameters.data_type == "cgmes":
        statistics = network_analysis.apply_cb_lists_cgmes(
            statistics=statistics,
            white_list_file=importer_parameters.white_list_file,
            ignore_list_file=importer_parameters.ignore_list_file,
            filesystem=unprocessed_gridfile_fs,
        )

    # Save and reload Network due to powsybl changing order during save
    grid_file_path = importer_parameters.data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    save_powsybl_to_fs(
        network,
        filesystem=processed_gridfile_fs,
        file_path=grid_file_path,
    )

    # Reload Network because powsybl likes to change order during save
    network = load_powsybl_from_fs(
        filesystem=processed_gridfile_fs,
        file_path=grid_file_path,
    )
    lf_params, main_result = _run_initial_loadflow(importer_parameters, network, unprocessed_gridfile_fs)
    if main_result.status != pypowsybl.loadflow.ComponentStatus.CONVERGED:
        raise BaseCaseNotConvergedError(
            "The base case loadflow did not converge after the preprocessing changes, preprocessing stopped."
        )
    # The importer owns the loadflow parameters of the processed grid, a re-import replaces them
    save_lf_params_to_fs(
        lf_params=lf_params,
        filesystem=processed_gridfile_fs,
        file_path=importer_parameters.data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"],
        overwrite=True,
    )

    # get N-1 masks
    status_update_fn("get_masks", "Creating Network Masks")
    network_masks = compute_network_masks(
        importer_parameters,
        processed_gridfile_fs,
        unprocessed_gridfile_fs,
        network,
        statistics,
    )

    if (
        importer_parameters.area_settings.dso_trafo_factors is not None
        or importer_parameters.area_settings.border_line_factors is not None
    ):
        status_update_fn("cross_border_current", "Setting cross border current limit")
        create_new_border_limits(network, network_masks, importer_parameters)
        # save new border limits

    status_update_fn("get_topology_model", "Creating canonical asset-topology master data")
    topology_master_data = get_master_asset_topology_artifact(
        network,
        network_masks,
        importer_parameters,
    )
    fill_statistics_for_network_masks(network=network, statistics=statistics, network_masks=network_masks)

    save_masks_to_filesystem(
        data_folder=importer_parameters.data_folder, network_masks=network_masks, filesystem=processed_gridfile_fs
    )

    # get nminus1 definition
    nminus1_definition = create_nminus1_definition(
        network,
        network_masks,
        topology_master_data,
        input_nminus1_definition,
        trafo3w_leg_monitoring=importer_parameters.trafo3w_leg_monitoring,
    )
    fill_statistics_for_nminus1_definition(statistics=statistics, nminus1_definition=nminus1_definition)
    save_pydantic_model_fs(
        filesystem=processed_gridfile_fs,
        file_path=importer_parameters.data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"],
        pydantic_model=nminus1_definition,
    )

    if importer_parameters.create_artificial_limit_when_missing_permanent:
        # Before the analysis, as the loading of a branch is measured against its permanent limit
        add_default_permanent_limits(
            network,
            [element.id for element in nminus1_definition.monitored_elements if element.kind == "branch"],
            importer_parameters.default_permanent,
        )

    status_update_fn("security_analysis", "Running the AC security analysis, stored as the initial loadflow")
    security_analysis_params = get_default_security_analysis_parameters(
        lf_params, contingency_propagation=importer_parameters.contingency_propagation
    )
    security_analysis_params.provider_parameters = {
        **security_analysis_params.provider_parameters,
        "threadCount": str(importer_parameters.n_contingency_worker),
    }
    balance_grid(network, "ac", lf_params)
    analysed_nminus1_definition = (
        nminus1_definition
        if importer_parameters.contingency_propagation
        else propagate_busbar_contingencies(nminus1_definition, network)
    )
    security_analysis_results = run_contingency_analysis_powsybl(
        net=network,
        n_minus_1_definition=analysed_nminus1_definition,
        job_id=job_id,
        timestep=0,
        method="ac",
        polars=True,
        security_analysis_params=security_analysis_params,
        batch_size=importer_parameters.contingency_batch_size,
    )
    assert isinstance(security_analysis_results, LoadflowResultsPolars), (
        "Security analysis did not return LoadflowResultsPolars"
    )
    status_update_fn("set_artificial_limits", "Setting the optimization limits of the monitored branches")
    initial_loadflow = attach_artificial_limits_to_results(
        network=network,
        nminus1_definition=nminus1_definition,
        security_analysis_results=security_analysis_results,
        double_limits=importer_parameters.double_limits,
    )
    initial_metrics = compute_initial_metrics(initial_loadflow, nminus1_definition)

    status_update_fn("set_artificial_dc_limits", "Setting the DC optimization limits of the monitored branches")
    dc_metrics = compute_dc_artificial_limit_metrics(
        network=network,
        nminus1_definition=nminus1_definition,
        double_limits=importer_parameters.double_limits,
        lf_params=lf_params,
        job_id=job_id,
        n_processes=importer_parameters.n_contingency_worker,
        batch_size=importer_parameters.contingency_batch_size,
        contingency_propagation=importer_parameters.contingency_propagation,
    )
    fill_statistics_for_overloads(statistics=statistics, metrics=initial_metrics, dc_metrics=dc_metrics)

    save_powsybl_to_fs(
        network,
        filesystem=processed_gridfile_fs,
        file_path=grid_file_path,
    )

    save_preprocessing_statistics_filesystem(
        statistics=statistics,
        file_path=importer_parameters.data_folder / PREPROCESSING_PATHS["importer_auxiliary_file_path"],
        filesystem=processed_gridfile_fs,
    )

    save_pydantic_model_fs(
        filesystem=processed_gridfile_fs,
        file_path=importer_parameters.data_folder / PREPROCESSING_PATHS["asset_topology_master_data_file_path"],
        pydantic_model=topology_master_data,
        indent=4,
    )
    return ImportedGridModel(
        import_result=statistics.import_result,
        initial_loadflow=initial_loadflow,
        initial_metrics=initial_metrics,
    )


def compute_network_masks(
    importer_parameters: Union[UcteImporterParameters, CgmesImporterParameters],
    processed_gridfile_fs: AbstractFileSystem,
    unprocessed_gridfile_fs: AbstractFileSystem,
    network: Network,
    statistics: PreProcessingStatistics,
) -> NetworkMasks:
    """Create, persist, and return network masks.

    Parameters
    ----------
    importer_parameters : Union[UcteImporterParameters, CgmesImporterParameters]
        Import configuration providing the data folder and mask generation settings.
    processed_gridfile_fs : AbstractFileSystem
        Filesystem used to persist the generated masks.
    unprocessed_gridfile_fs : AbstractFileSystem
        Filesystem used to resolve auxiliary inputs required during mask creation.
    network : Network
        Powsybl network for which masks are computed.
    statistics : PreProcessingStatistics
        Statistics object updated while generating masks.

    Returns
    -------
    NetworkMasks
        Generated network masks after saving them.
    """
    slack_id = network.get_extension("slackTerminal").iloc[0].bus_id
    network_masks = get_network_masks(
        network,
        slack_id,
        importer_parameters,
        statistics,
        filesystem=unprocessed_gridfile_fs,
    )
    save_masks_to_filesystem(
        data_folder=importer_parameters.data_folder, network_masks=network_masks, filesystem=processed_gridfile_fs
    )
    return network_masks


def get_slack_ids(network: Network) -> list[str] | None:
    """Get the slack bus ids from the network.

    Parameters
    ----------
    network: Network
        The network to get the slack bus ids from.

    Returns
    -------
    list[str] | None
        The list of slack bus ids.
    """
    gen_ids_by_prio = network.get_extensions("referencePriorities").sort_values(by="priority").index
    if gen_ids_by_prio.empty:
        # in this case it will pick the most connected
        return None
    gens = network.get_generators(attributes=["bus_id"])
    slack_ids: list[str] = gens[gens != ""].bus_id.to_list()
    return slack_ids


def _run_initial_loadflow(
    importer_parameters: BaseImporterParameters, network: Network, filesystem: AbstractFileSystem
) -> tuple[pypowsybl.loadflow.Parameters, pypowsybl.loadflow.ComponentResult]:
    """Run the initial AC loadflow, using only the user supplied loadflow parameters if there are any.

    Parameters
    ----------
    importer_parameters : BaseImporterParameters
        The importer parameters, possibly pointing to a loadflow parameters file.
    network : Network
        The network to run the loadflow on.
    filesystem : AbstractFileSystem
        The filesystem to load the loadflow parameters file from.

    Returns
    -------
    Tuple[pypowsybl.loadflow.Parameters, pypowsybl.loadflow.ComponentResult]
        The loadflow parameters used and the result of the loadflow.
    """
    if importer_parameters.loadflow_parameters_file:
        lf_params = load_lf_params_from_fs(filesystem=filesystem, file_path=importer_parameters.loadflow_parameters_file)
        main_result, *_ = pypowsybl.loadflow.run_ac(network, parameters=lf_params)
        return lf_params, main_result
    return find_converging_loadflow_params(importer_parameters, network)


def find_converging_loadflow_params(
    importer_parameters: BaseImporterParameters, network: Network
) -> tuple[pypowsybl.loadflow.Parameters, pypowsybl.loadflow.ComponentResult]:
    """Iterate over Loadflow parameters and voltage initialization methods to find a converging loadflow.

    This is necessary because some grid files do not converge with
    the default loadflow parameters and voltage initialization method.

    Parameters
    ----------
    importer_parameters: BaseImporterParameters
        The importer parameters to use for the loadflow parameters.
    network: Network
        The network to run the loadflow on.

    Returns
    -------
    Tuple[pypowsybl.loadflow.Parameters, pypowsybl.loadflow.ComponentResult]
        The loadflow parameters that converged and the result of the loadflow with those parameters.

    Raises
    ------
    RuntimeError
        If every loadflow attempt raised an error, or if no attempt converged and
        importer_parameters.fail_on_non_convergence is set.
    """
    lf_params_list = [get_powsybl_loadflow_parameters(), get_cgmes_distributed_slack_parameters()]
    voltage_methods = [VoltageInitMode.PREVIOUS_VALUES, VoltageInitMode.DC_VALUES, VoltageInitMode.UNIFORM_VALUES]

    main_result: pypowsybl.loadflow.ComponentResult | None = None
    for lf_params_base, voltage_method in product(lf_params_list, voltage_methods):
        lf_params = deepcopy(lf_params_base)
        lf_params.provider_parameters = deepcopy(lf_params_base.provider_parameters)
        lf_params.voltage_init_mode = voltage_method
        try:
            main_result, *_ = pypowsybl.loadflow.run_ac(network, parameters=lf_params)
        except pypowsybl.PyPowsyblError:
            continue

        if main_result.status == pypowsybl.loadflow.ComponentStatus.CONVERGED:
            break
    else:
        if main_result is None:
            raise RuntimeError(
                "Loadflow failed with an error for all loadflow parameters and voltage initialization methods. "
                "Please check the grid file and the loadflow parameters."
            )
        if importer_parameters.fail_on_non_convergence:
            raise RuntimeError(
                "Loadflow did not converge with any voltage initialization method. "
                "Please check the grid file and the loadflow parameters."
            )
        lf_params = get_cgmes_distributed_slack_parameters()
        logger.warning(
            "Loadflow did not converge with any voltage initialization method. "
            "Continuing with the DISTRIBUTED SLACK params but the loadflow results should be treated with caution."
        )

    return lf_params, main_result


def get_network_masks(
    network: Network,
    slack_id: str,
    importer_parameters: Union[UcteImporterParameters, CgmesImporterParameters],
    statistics: PreProcessingStatistics,
    filesystem: AbstractFileSystem,
) -> NetworkMasks:
    """Create network masks and save them.

    Parameters
    ----------
    network: Network
        The network to create the asset topology for
    slack_id: str
        The id of the slack bus
    importer_parameters: Union[UcteImporterParameters, CgmesImporterParameters]
        import parameters that include the datafolder
    statistics: PreProcessingStatistics
        preprocessing statistics to fill with information
    filesystem: AbstractFileSystem
        The filesystem to load the mask files from.

    Returns
    -------
    NetworkMasks
        The created network masks
    """
    network_masks = make_masks(
        network=network,
        slack_id=slack_id,
        importer_parameters=importer_parameters,
        blacklisted_ids=statistics.id_lists["black_list"],
        filesystem=filesystem,
    )
    fill_statistics_for_network_masks(network=network, statistics=statistics, network_masks=network_masks)
    return network_masks


def get_master_asset_topology_artifact(
    network: Network,
    network_masks: NetworkMasks,
    importer_parameters: Union[UcteImporterParameters, CgmesImporterParameters],
) -> MasterAssetTopology:
    """Return canonical asset-topology master data for preprocessing persistence."""
    if importer_parameters.data_type == "ucte":
        return get_bus_breaker_master_asset_topology(
            network=network,
            relevant_stations=network_masks.relevant_subs,
            topology_id=importer_parameters.grid_model_file.name,
            grid_model_file=str(importer_parameters.grid_model_file),
        )

    if importer_parameters.data_type == "cgmes":
        return powsybl_station_to_graph.get_node_breaker_master_asset_topology(
            network=network,
            network_masks=network_masks,
            importer_parameters=importer_parameters,
        )

    raise ValueError(f"Unsupported importer data_type {importer_parameters.data_type}")


def apply_preprocessing_changes_to_network(
    network: Network,
    statistics: PreProcessingStatistics,
    status_update_fn: Optional[StatusUpdateFn] = None,
) -> None:
    """Apply the default changes to the network.

    These changes include:
    - removing low impedance lines
    - removing branches across switches

    Parameters
    ----------
    network: Network
        The network to apply the changes to.
        Note: This function modifies the network in place.
    statistics: PreprocessingStatistics
        The statistics of the preprocessing.
        Note: This function modifies the statistics in place.
    status_update_fn: Optional[StatusUpdateFn]
        A function to call to signal progress in the preprocessing pipeline. Takes a stage and an
        optional message as parameters

    """
    if status_update_fn is None:
        status_update_fn = empty_status_update_fn
    status_update_fn("modify_low_impedance_lines", "Converting low impedance lines to breakers")
    low_impedance_lines = network_analysis.convert_low_impedance_lines(network, "D8")
    statistics.import_result.n_low_impedance_lines = len(low_impedance_lines)
    statistics.network_changes["low_impedance_lines"] = low_impedance_lines.index.to_list()

    status_update_fn("modify_branches_over_switches", "Removing branches across switches")
    branches_across_switch = network_analysis.remove_branches_across_switch(network)
    statistics.import_result.n_branch_across_switch = len(branches_across_switch)
    statistics.network_changes["branches_across_switch"] = branches_across_switch.index.to_list()


def fill_statistics_for_overloads(
    statistics: PreProcessingStatistics, metrics: Mapping[MetricType, float], dc_metrics: Mapping[MetricType, float]
) -> None:
    """Fill the statistics with the overloads against the permanent, the artificial and the artificial DC limits.

    The AC overloads are overload currents in A, like the AC optimizer measures them. The DC overloads are overload
    energies in MW, like the DC optimizer measures them.

    Parameters
    ----------
    statistics: PreprocessingStatistics
        The statistics to fill.
        Note: This function modifies the statistics in place.
    metrics: Mapping[MetricType, float]
        The AC metrics of the unsplit grid, see compute_initial_metrics. A missing metric is stored as None.
    dc_metrics: Mapping[MetricType, float]
        The DC metrics of the unsplit grid against the artificial DC limits, named like the artificial limit metrics.
        A missing metric is stored as None.
    """
    statistics.import_result.overload_current_permanent_n_0 = metrics.get("overload_current_permanent_n_0")
    statistics.import_result.overload_current_permanent_n_1 = metrics.get("overload_current_permanent_n_1")
    statistics.import_result.overload_current_artificial_limit_n_0 = metrics.get("overload_current_artificial_limit_n_0")
    statistics.import_result.overload_current_artificial_limit_n_1 = metrics.get("overload_current_artificial_limit_n_1")
    statistics.import_result.overload_energy_artificial_dc_limit_n_0 = dc_metrics.get("overload_energy_artificial_limit_n_0")
    statistics.import_result.overload_energy_artificial_dc_limit_n_1 = dc_metrics.get("overload_energy_artificial_limit_n_1")


def fill_statistics_for_nminus1_definition(
    statistics: PreProcessingStatistics, nminus1_definition: Nminus1Definition
) -> None:
    """Fill the statistics with the monitored branches of the N-1 definition.

    Parameters
    ----------
    statistics: PreprocessingStatistics
        The statistics to fill.
        Note: This function modifies the statistics in place.
    nminus1_definition: Nminus1Definition
        The N-1 definition, generated from the masks or given as input.
    """
    branches = [element for element in nminus1_definition.monitored_elements if element.kind == "branch"]
    statistics.import_result.n_branches_monitored = sum(
        element.loading_constraint in MONITORED_CONSTRAINTS for element in branches
    )
    statistics.import_result.n_branches_relieve = sum(
        element.loading_constraint in RELIEVE_CONSTRAINTS for element in branches
    )
    statistics.import_result.n_branches_hold = sum(element.loading_constraint in HOLD_CONSTRAINTS for element in branches)
    statistics.import_result.n_branches_cap = sum(
        element.loading_constraint == LoadingConstraint.CAP for element in branches
    )


def fill_statistics_for_network_masks(
    network: Network, statistics: PreProcessingStatistics, network_masks: NetworkMasks
) -> None:
    """Fill the statistics with the network masks.

    Parameters
    ----------
    network: Network
        The network to get the id lists from.
    statistics: PreprocessingStatistics
        The statistics to fill.
        Note: This function modifies the statistics in place.
    network_masks: NetworkMasks
        The masks for the network.

    """
    statistics.id_lists["relevant_subs"] = network.get_buses(attributes=[])[network_masks.relevant_subs].index.to_list()
    statistics.id_lists["line_for_nminus1"] = network.get_lines(attributes=[])[
        network_masks.line_for_nminus1
    ].index.to_list()
    statistics.id_lists["trafo_for_nminus1"] = sort_powsybl_element_frame_by_id(
        network.get_2_windings_transformers(attributes=[])
    )[network_masks.trafo_for_nminus1].index.to_list()
    statistics.id_lists["tie_line_for_nminus1"] = network.get_tie_lines(attributes=[])[
        network_masks.tie_line_for_nminus1
    ].index.to_list()
    statistics.id_lists["boundary_line_for_nminus1"] = network.get_boundary_lines(attributes=[])[
        network_masks.boundary_line_for_nminus1
    ].index.to_list()
    statistics.id_lists["generator_for_nminus1"] = network.get_generators(attributes=[])[
        network_masks.generator_for_nminus1
    ].index.to_list()
    statistics.id_lists["load_for_nminus1"] = network.get_loads(attributes=[])[
        network_masks.load_for_nminus1
    ].index.to_list()
    statistics.id_lists["switch_for_nminus1"] = network.get_switches(attributes=[])[
        network_masks.switch_for_nminus1
    ].index.to_list()
    statistics.id_lists["line_disconnectable"] = network.get_lines(attributes=[])[
        network_masks.line_disconnectable
    ].index.to_list()
    statistics.id_lists["trafo_disconnectable"] = sort_powsybl_element_frame_by_id(
        network.get_2_windings_transformers(attributes=[])
    )[network_masks.trafo_disconnectable].index.to_list()

    statistics.import_result.n_relevant_subs = int(network_masks.relevant_subs.sum())
    statistics.import_result.n_line_for_nminus1 = int(network_masks.line_for_nminus1.sum())
    statistics.import_result.n_line_for_relieve = int(network_masks.line_for_relieve.sum())
    statistics.import_result.n_line_for_hold = int(network_masks.line_for_hold.sum())
    statistics.import_result.n_line_disconnectable = int(network_masks.line_disconnectable.sum())

    statistics.import_result.n_trafo_for_nminus1 = int(network_masks.trafo_for_nminus1.sum())
    statistics.import_result.n_trafo_for_relieve = int(network_masks.trafo_for_relieve.sum())
    statistics.import_result.n_trafo_for_hold = int(network_masks.trafo_for_hold.sum())
    statistics.import_result.n_trafo_disconnectable = int(network_masks.trafo_disconnectable.sum())
    statistics.import_result.n_tie_line_for_nminus1 = int(network_masks.tie_line_for_nminus1.sum())
    statistics.import_result.n_tie_line_for_relieve = int(network_masks.tie_line_for_relieve.sum())
    statistics.import_result.n_tie_line_for_hold = int(network_masks.tie_line_for_hold.sum())
    statistics.import_result.n_tie_line_disconnectable = int(network_masks.tie_line_disconnectable.sum())
    statistics.import_result.n_boundary_line_for_nminus1 = int(network_masks.boundary_line_for_nminus1.sum())
    statistics.import_result.n_generator_for_nminus1 = int(network_masks.generator_for_nminus1.sum())
    statistics.import_result.n_load_for_nminus1 = int(network_masks.load_for_nminus1.sum())
    statistics.import_result.n_switch_for_nminus1 = int(network_masks.switch_for_nminus1.sum())
    statistics.import_result.n_switch_for_relieve = int(network_masks.switch_for_relieve.sum())
    statistics.import_result.n_switch_for_hold = int(network_masks.switch_for_hold.sum())
