# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Provides a powsybl backend for loading powsybl based grids into the DC solver"""

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.typing as pat
import pypowsybl as pp
import structlog
from beartype.typing import Any, Optional, Sequence, Union
from fsspec import AbstractFileSystem
from jaxtyping import Bool, Float, Int
from toop_engine_dc_solver.preprocess.parallel_pst_groups import build_2d_pst_group_mask_and_labels
from toop_engine_dc_solver.preprocess.powsybl.powsybl_helpers import (
    BranchModel,
    get_lines,
    get_network_as_pu,
    get_p_max,
    get_tie_lines,
    get_trafos,
    replace_small_reactances,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_grid_helpers.powsybl.powsybl_asset_topo import (
    materialize_runtime_bus_groups_from_network_state,
)
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_powsybl_from_fs
from toop_engine_grid_helpers.powsybl.trafo3w_legs import get_trafo3w_id, get_trafo3w_leg_ids
from toop_engine_interfaces.asset_topology.asset_topology import MasterAssetTopology
from toop_engine_interfaces.asset_topology.runtime_topology import RuntimeAssetTopology, RuntimeBusGroup
from toop_engine_interfaces.filesystem_helper import load_numpy_filesystem, load_pydantic_model_fs
from toop_engine_interfaces.folder_structure import (
    NETWORK_MASK_NAMES,
    PREPROCESSING_PATHS,
)
from toop_engine_interfaces.nminus1_definition import (
    MONITORED_CONSTRAINTS,
    Contingency,
    LoadingConstraint,
    load_nminus1_definition_fs,
)

logger = structlog.get_logger(__name__)

INJECTION_COLUMNS = ["name", "p", "bus_id_int", "for_nminus1", "type"]


def _station_ids(stations: Sequence[RuntimeBusGroup]) -> list[str]:
    """Return bus-group ids in order for coverage checks and logging."""
    return [station.bus_group_id for station in stations]


def _runtime_stations_preserve_master_asset_topology_connectivity(
    master_data: MasterAssetTopology,
    runtime_stations: Sequence[RuntimeBusGroup],
) -> tuple[bool, list[str]]:
    """Check whether runtime bus groups preserve canonical connectivity tables from master data."""
    runtime_bus_groups_by_id = {bus_group.bus_group_id: bus_group for bus_group in runtime_stations}
    narrowed_station_ids: list[str] = []
    for station in master_data.bus_groups:
        runtime_bus_group = runtime_bus_groups_by_id.get(station.bus_group_id)
        if runtime_bus_group is None:
            continue
        if station.branch_connectivity is not None and not np.array_equal(
            np.asarray(runtime_bus_group.branch_connectivity, dtype=bool),
            np.asarray(station.branch_connectivity, dtype=bool),
        ):
            narrowed_station_ids.append(station.bus_group_id)
            continue
        if station.injection_connectivity is not None and not np.array_equal(
            np.asarray(runtime_bus_group.injection_connectivity, dtype=bool),
            np.asarray(station.injection_connectivity, dtype=bool),
        ):
            narrowed_station_ids.append(station.bus_group_id)
    return not narrowed_station_ids, narrowed_station_ids


class PowsyblBackend:
    """Read the bus-branch data of a powsybl grid as raw numeric inputs for the DC solver.

    Busbars are nodes; lines, transformers and similar elements are branches. Injections (generators, loads, ...)
    inject onto a node. The backend only reads data; validating or processing it is the task of the preprocessing.

    This assumes
    - single slack bus
    - no trafo3ws
    - no HVDC lines
    - no batteries
    - no shunt compensators with active power

    These constraints should be met when loading from ucte.
    Furthermore, it expects a preprocessing folder with:
    - grid.xiidm (the gridfile)
    - relevant_subs.npy (a boolean mask of relevant nodes)
    - line_disconnectable.npy (a boolean mask of lines that can be disconnected)
    - trafo_n0_n1_max_diff_factor.npy (if a trafo shall be limited in its N-0 to N-1 difference and
      by how much)
    - trafo_disconnectable.npy (a boolean mask of transformers that can be disconnected)
    - trafo_controllable.npy (a boolean mask of transformers whose phase shift can be controlled)
    - cross_coupler_limits.npy (a float mask of the cross coupler limits per node)

    The outaged elements (contingencies), the loading constraints of the branches and the overload weights are
    read from the N-1 definition, not from masks. Tie lines have no mask files.

    Positive values flow from ``get_from_nodes()`` to ``get_to_nodes()``. The returned
    values must be ordered consistently with ``get_branch_ids()`` and contain one row per
    timestep.

    Currently, the backend doesn't accept chronics, i.e. only a single timestep.
    """

    def __init__(
        self,
        data_folder_dirfs: AbstractFileSystem,
        lf_params: Optional[pp.loadflow.Parameters] = None,
        fail_on_non_convergence: bool = True,
        zero_reactances_threshold: float = 1e-6,
    ) -> None:
        """Initiate the powsybl model by a given AbstractFileSystem.

        Parameters
        ----------
        data_folder_dirfs : AbstractFileSystem
            A filesystem which is assumed to be a dirfs pointing to the root for this import job. I.e. the folder structure
            as defined in toop_engine_interfaces.folder_structure is expected to start at root in this filesystem.
        lf_params: Optional[pp.loadflow.Parameters]
            The loadflow parameters to use for the initial loadflow calculation. If None, the default parameters are used.
        fail_on_non_convergence: bool
            Whether to raise an error if the initial loadflow does not converge.
            If False, a warning is logged instead and the backend is initialized with the dc loadflow results
        zero_reactances_threshold: float
            Branch reactances whose magnitude is below this value (in per unit) are set to it after the initial AC
            loadflow, to keep the PTDF finite. If set to 0, no replacement is done.

        Raises
        ------
        FileNotFoundError
            If the data folder holds neither the input N-1 definition nor the DC N-1 definition.
        RuntimeError
            If the initial AC loadflow does not converge and ``fail_on_non_convergence`` is True.
        """
        super().__init__()
        self.data_folder_dirfs = data_folder_dirfs
        net = load_powsybl_from_fs(
            filesystem=data_folder_dirfs,
            file_path=Path(PREPROCESSING_PATHS["grid_file_path_powsybl"]),
        )

        if lf_params is None:
            lf_params = get_cgmes_distributed_slack_parameters()
        self.lf_params = lf_params
        ac_results, *_ = pp.loadflow.run_ac(net, lf_params)
        if ac_results.status != pp.loadflow.ComponentStatus.CONVERGED:
            message = "Initial AC loadflow did not converge"
            if fail_on_non_convergence:
                raise RuntimeError(message)
            logger.warning(message)
            self.ac_p_values = None
        else:
            self.ac_p_values = net.get_branches(attributes=["p1"])["p1"]

        # After the AC loadflow, so the AC reference stays untouched, and before the DC loadflow, so that its flows
        # stem from the same reactances as the PTDF
        replace_small_reactances(net, zero_reactances_threshold)
        dc_results = pp.loadflow.run_dc(net, lf_params)
        slack_terminal = net.get_extensions("slackTerminal")
        self.slack_id = slack_terminal.iloc[0].bus_id if not slack_terminal.empty else dc_results[0].reference_bus_id
        self.net = net
        self.net_pu = get_network_as_pu(net)
        # Prefer the input definition over the DC projection written back after preprocessing:
        # re-projecting an already-projected definition would shrink it further on every run.
        definition_paths = [
            PREPROCESSING_PATHS[path_key] for path_key in ("nminus1_definition_file_path", "dc_nminus1_definition_file_path")
        ]
        existing_definition_path = next((path for path in definition_paths if data_folder_dirfs.exists(path)), None)
        if existing_definition_path is None:
            raise FileNotFoundError(f"No N-1 definition found in the data folder, expected one of {definition_paths}")
        self.nminus1_definition = load_nminus1_definition_fs(data_folder_dirfs, existing_definition_path)

        assert dc_results[0].status == pp.loadflow.ComponentStatus.CONVERGED, "DC loadflow did not converge"
        assert not self.net.get_shunt_compensators()["p"].any(), "Shunt compensators are not supported yet"
        assert self.net.get_3_windings_transformers().empty, "3 winding transformers are not supported yet"

        self._warn_unsupported_contingency_or_empty_dc_projection()

    @functools.lru_cache
    def _get_nodes(self) -> pd.DataFrame:
        """Add an integer index and a slack column to the result of get_buses().

        This makes sure all nodes are connected to the slack bus and have an integer id.

        TODO add x-nodes for trafo3ws
        """
        nodes: pd.DataFrame = self.net.get_buses(attributes=["name", "connected_component", "synchronous_component"])
        n_nodes = len(nodes)
        nodes["relevant"] = self._get_mask(NETWORK_MASK_NAMES["relevant_subs"], False, n_nodes)
        nodes["coupler_limit"] = self._get_mask(NETWORK_MASK_NAMES["cross_coupler_limits"], 0.0, n_nodes)

        # Filter to only the first connected component
        main_component_nodes: pd.DataFrame = nodes[
            (nodes["connected_component"] == 0) & (nodes["synchronous_component"] == 0)
        ]

        main_component_nodes["int_id"] = np.arange(len(main_component_nodes))
        return main_component_nodes

    @functools.lru_cache
    def _get_branches(self) -> pd.DataFrame:
        """Merge information into the branches list

        This gathers information from lines, trafos and tie lines into a unified dataframe.
        It also only displays branches which are connected to the nodes from _get_nodes().

        Doesn't know about 3 winding transformers yet
        """
        nodes = self._get_nodes()

        branches = self.net.get_branches(attributes=["connected1", "connected2", "bus1_id", "bus2_id", "p1", "type"])
        # Ignore disconnected branches
        branches = branches[branches["connected1"] & branches["connected2"]]
        # Ignore branches where the nodes have been masked out (usually due to being a separate connected component)
        branches = branches[branches["bus1_id"].isin(nodes.index) & branches["bus2_id"].isin(nodes.index)]
        branches["from_index"] = nodes.loc[branches["bus1_id"].values, "int_id"].values
        branches["to_index"] = nodes.loc[branches["bus2_id"].values, "int_id"].values

        branches = pd.merge(
            left=branches,
            right=pd.concat([self._get_lines(), self._get_trafos(), self._get_tie_lines()]),
            left_index=True,
            right_index=True,
            how="left",
        )
        branches[["p_max_mw", "p_max_mw_n_1"]] = get_p_max(self.net)
        return branches

    @functools.lru_cache
    def _get_injections(self) -> pd.DataFrame:
        """Merge information from generators, loads and dangling lines into the injections dataframe."""
        injections = pd.concat(
            [
                self._get_generators(),
                self._get_loads(),
                self._get_boundary_lines(),
                self._get_battery(),
                self._get_hvdc_lcc(),
                self._get_hvdc_vsc(),
            ]
        )

        return injections

    def _get_mask(
        self, mask_filename: str, default_value: Union[bool, float, int], default_shape: int
    ) -> (
        Bool[np.ndarray, " n_masked_element"] | Float[np.ndarray, " n_masked_element"] | Int[np.ndarray, " n_masked_element"]
    ):
        """Load a given mask or return a default mask.

        Parameters
        ----------
        mask_filename: str
            The filename of the mask to load
        default_value: Union[bool, float]
            The default value to set, if the mask file can't be loaded
        default_shape: np._ShapeType
            The shape of the returned default mask

        Returns
        -------
        Bool[np.ndarray, " n_masked_element"]
            A mask for the chosen element either with the values in the file or the default value
        """
        try:
            return load_numpy_filesystem(
                filesystem=self.data_folder_dirfs, file_path=str(self._get_masks_path() / mask_filename)
            )
        except FileNotFoundError:
            return np.full(default_shape, default_value)

    @functools.lru_cache
    def _get_dc_supported_branch_ids(self) -> frozenset[str]:
        """Branch ids kept by :meth:`_get_branches`, computed without its ``for_nminus1`` column to avoid recursion."""
        nodes = self._get_nodes()
        branches = self.net.get_branches(attributes=["connected1", "connected2", "bus1_id", "bus2_id"])
        branches = branches[branches["connected1"] & branches["connected2"]]
        branches = branches[branches["bus1_id"].isin(nodes.index) & branches["bus2_id"].isin(nodes.index)]
        dc_supported_branch_ids: frozenset[str] = frozenset(branches.index)
        return dc_supported_branch_ids

    def _warn_unsupported_contingency_or_empty_dc_projection(self) -> None:
        """Warn about contingency elements DC cannot outage, and about contingencies left with none.

        Branches, injections and busbar sections of the grid count as supported; any other element is
        logged as ``dc_contingency_element_unsupported``. A contingency whose elements are all unsupported
        is additionally logged as ``dc_contingency_projection_empty``.
        """
        busbar_section_ids = set(self.net.get_busbar_sections(attributes=["bus_id"]).index)
        supported_ids = set(self.get_branch_ids()) | set(self.get_injection_ids()) | busbar_section_ids
        for contingency in self.nminus1_definition.contingencies:
            unsupported = [element for element in contingency.elements if element.id not in supported_ids]
            for element in unsupported:
                logger.warning(
                    "dc_contingency_element_unsupported",
                    contingency_id=contingency.id,
                    element_id=element.id,
                    element_type=element.type,
                )
            if contingency.elements and len(unsupported) == len(contingency.elements):
                logger.warning("dc_contingency_projection_empty", contingency_id=contingency.id)

    @functools.lru_cache
    def _project_contingencies_to_dc(self) -> tuple[dict[str, str], tuple[Contingency, ...]]:
        """Split the N-1 definition into the single outages and multi-outages DC can compute.

        A contingency is classified by its number of DC-supported branches, not its source arity: an
        imported component plus its isolating switches is the single outage of that component.
        Without a supported branch, a contingency is a single injection outage if it outages exactly
        one injection, and dropped otherwise.

        Returns
        -------
        dict[str, str]
            Singly-outaged element id to contingency id; the first contingency wins for an element.
        tuple[Contingency, ...]
            The contingencies outaging more than one supported branch.
        """
        supported_branch_ids = self._get_dc_supported_branch_ids()
        contingency_id_by_element_id: dict[str, str] = {}
        multi_outages = []
        for contingency in self.nminus1_definition.contingencies:
            branch_ids = [e.id for e in contingency.elements if e.kind == "branch" and e.id in supported_branch_ids]
            single_ids = branch_ids or [e.id for e in contingency.elements if e.kind == "injection"]
            if len(branch_ids) > 1:
                multi_outages.append(contingency)
            elif len(single_ids) == 1:
                contingency_id_by_element_id.setdefault(single_ids[0], contingency.id)
        return contingency_id_by_element_id, tuple(multi_outages)

    @functools.lru_cache
    def _get_busbar_contingency_id_by_busbar_id(self) -> dict[str, str]:
        """Map the busbar of each single-busbar contingency to its contingency id; the first contingency wins.

        Contingencies with a busbar among several elements are not busbar outages, because DC has no joint busbar outage.

        Returns
        -------
        dict[str, str]
            Busbar section id to contingency id, in definition order.
        """
        contingency_id_by_busbar_id: dict[str, str] = {}
        for contingency in self.nminus1_definition.contingencies:
            if len(contingency.elements) == 1 and contingency.elements[0].kind == "bus":
                contingency_id_by_busbar_id.setdefault(contingency.elements[0].id, contingency.id)
        return contingency_id_by_busbar_id

    def _get_single_outage_mask(self, element_ids: pd.Index) -> Bool[np.ndarray, " n_element"]:
        """Mask elements outaged alone; multi-outages are carried by :meth:`get_multi_outage_branches` only."""
        return element_ids.isin(self._project_contingencies_to_dc()[0])

    def _get_loading_constraint_values(self, element_ids: pd.Index) -> list[str]:
        """Get the loading constraint value of the branches from the N-1 definition, unconstrained if not monitored."""
        constraint_by_id = {
            element.id: element.loading_constraint
            for element in self.nminus1_definition.monitored_elements
            if element.kind == "branch"
        }
        return [constraint_by_id.get(element_id, LoadingConstraint.UNCONSTRAINED).value for element_id in element_ids]

    def _get_monitored_weight(self, element_ids: pd.Index) -> Float[np.ndarray, " n_element"]:
        """Get the overload weight of the branches from the N-1 definition, 1.0 for unmonitored branches."""
        weight_by_id = {
            element.id: element.weight for element in self.nminus1_definition.monitored_elements if element.kind == "branch"
        }
        return np.array([weight_by_id.get(element_id, 1.0) for element_id in element_ids], dtype=float)

    @functools.lru_cache
    def _get_lines(self) -> pat.DataFrame[BranchModel]:
        """Add N-1 and observation masks to the lines"""
        lines = get_lines(self.net, self.net_pu)
        if lines.empty:
            return lines

        n_lines = len(lines)
        # Add N-1 and observation masks
        lines["loading_constraint"] = self._get_loading_constraint_values(lines.index)
        lines["for_nminus1"] = self._get_single_outage_mask(lines.index)
        lines["overload_weight"] = self._get_monitored_weight(lines.index)
        lines["disconnectable"] = self._get_mask(NETWORK_MASK_NAMES["line_disconnectable"], False, n_lines)
        lines["controllable"] = np.zeros(n_lines, dtype=bool)
        lines.sort_index(inplace=True)

        return lines

    @functools.lru_cache
    def _get_trafos(self) -> pat.DataFrame[BranchModel]:
        """Add N-1 and observation masks to the transformers

        also corrects the x and r values for phase and ratio tap changers according to the math in
        https://www.powsybl.org/pages/documentation/grid/model/#transformers
        """
        trafos = get_trafos(self.net, self.net_pu)
        if trafos.empty:
            return trafos
        trafos.sort_index(inplace=True)

        n_trafos = len(trafos)

        # Add N-1 and observation masks
        trafos["loading_constraint"] = self._get_loading_constraint_values(trafos.index)
        trafos["for_nminus1"] = self._get_single_outage_mask(trafos.index)
        trafos["overload_weight"] = self._get_monitored_weight(trafos.index)
        trafos["disconnectable"] = self._get_mask(NETWORK_MASK_NAMES["trafo_disconnectable"], False, n_trafos)
        trafos["controllable"] = self._get_mask(NETWORK_MASK_NAMES["trafo_controllable"], False, n_trafos)
        trafos["n0_n1_max_diff_factor"] = self._get_mask(NETWORK_MASK_NAMES["trafo_n0_n1_max_diff_factor"], -1.0, n_trafos)
        trafos["has_pst_tap"] = trafos["has_pst_tap"].to_numpy(dtype=bool)
        trafos["pst_linear"] = trafos["pst_linear"].to_numpy(dtype=bool)

        return trafos

    @functools.lru_cache
    def _get_tie_lines(self) -> pat.DataFrame[BranchModel]:
        """Merge the information from dangling lines into the tie lines dataframe."""
        tie_lines = get_tie_lines(self.net, self.net_pu)
        if tie_lines.empty:
            return tie_lines

        n_tie_lines = len(tie_lines)
        tie_lines["loading_constraint"] = self._get_loading_constraint_values(tie_lines.index)
        tie_lines["for_nminus1"] = self._get_single_outage_mask(tie_lines.index)
        tie_lines["overload_weight"] = self._get_monitored_weight(tie_lines.index)
        tie_lines["disconnectable"] = np.zeros(n_tie_lines, dtype=bool)
        tie_lines["controllable"] = np.zeros(n_tie_lines, dtype=bool)
        tie_lines.sort_index(inplace=True)

        return tie_lines

    @functools.lru_cache
    def _get_generators(self) -> pd.DataFrame:
        """Get all generators that are connected to a node in _get_nodes()"""
        nodes = self._get_nodes()

        gens = self.net.get_generators()

        gens["for_nminus1"] = self._get_single_outage_mask(gens.index)

        gens = gens[gens["bus_id"].isin(nodes.index) & (gens["bus_id"] != self.slack_id)]
        gens["bus_id_int"] = nodes.loc[gens["bus_id"], "int_id"].values
        gens["type"] = "GENERATOR"

        generators: pd.DataFrame = gens[INJECTION_COLUMNS]
        return generators

    @functools.lru_cache
    def _get_battery(self) -> pd.DataFrame:
        """Get all batteries that are connected to a node in _get_nodes()"""
        nodes = self._get_nodes()

        batteries = self.net.get_batteries()

        # TODO: create battery mask
        # batteries["for_nminus1"] = self._get_mask(NETWORK_MASK_NAMES["battery_for_nminus1"], False, len(batteries))
        batteries["for_nminus1"] = False

        batteries = batteries[batteries["bus_id"].isin(nodes.index) & (batteries["bus_id"] != self.slack_id)]
        batteries["bus_id_int"] = nodes.loc[batteries["bus_id"], "int_id"].values
        batteries["type"] = "GENERATOR"
        batteries.loc[batteries["p"] > 0, "type"] = "LOAD"

        battery: pd.DataFrame = batteries[INJECTION_COLUMNS]
        return battery

    @functools.lru_cache
    def _get_hvdc_lcc(self) -> pd.DataFrame:
        """Get all lcc converter stations that are connected to a node in _get_nodes()"""
        nodes = self._get_nodes()

        lcc = self.net.get_lcc_converter_stations()

        # TODO: create lcc and vsc mask
        # lcc["for_nminus1"] = self._get_mask(NETWORK_MASK_NAMES["lcc_for_nminus1"], False, len(lcc))
        lcc["for_nminus1"] = False

        lcc = lcc[lcc["bus_id"].isin(nodes.index) & (lcc["bus_id"] != self.slack_id)]
        lcc["bus_id_int"] = nodes.loc[lcc["bus_id"], "int_id"].values
        lcc["type"] = "GENERATOR"
        lcc.loc[lcc["p"] > 0, "type"] = "LOAD"

        hvdc_lcc: pd.DataFrame = lcc[INJECTION_COLUMNS]
        return hvdc_lcc

    @functools.lru_cache
    def _get_hvdc_vsc(self) -> pd.DataFrame:
        """Get all vsc converter stations that are connected to a node in _get_nodes()"""
        nodes = self._get_nodes()

        vsc = self.net.get_vsc_converter_stations()

        # TODO: create vsc mask
        # vsc["for_nminus1"] = self._get_mask(NETWORK_MASK_NAMES["vsc_for_nminus1"], False, len(vsc))
        vsc["for_nminus1"] = False

        vsc = vsc[vsc["bus_id"].isin(nodes.index) & (vsc["bus_id"] != self.slack_id)]
        vsc["bus_id_int"] = nodes.loc[vsc["bus_id"], "int_id"].values
        vsc["type"] = "GENERATOR"
        vsc.loc[vsc["p"] > 0, "type"] = "LOAD"

        hvdc_vsc: pd.DataFrame = vsc[INJECTION_COLUMNS]
        return hvdc_vsc

    @functools.lru_cache
    def _get_loads(self) -> pd.DataFrame:
        """Get all loads that are connected to a node in _get_nodes()"""
        nodes = self._get_nodes()

        loads = self.net.get_loads()

        loads["for_nminus1"] = self._get_single_outage_mask(loads.index)

        loads = loads[loads["bus_id"].isin(nodes.index) & (loads["bus_id"] != self.slack_id)]
        loads["bus_id_int"] = nodes.loc[loads["bus_id"], "int_id"].values
        loads["type"] = "LOAD"

        result: pd.DataFrame = loads[INJECTION_COLUMNS]
        return result

    @functools.lru_cache
    def _get_boundary_lines(self) -> pd.DataFrame:
        """Get boundary lines from the grid.

        Get all boundary lines that are connected to a node in _get_nodes() and are not
        part of a tie line. These are injections in powsybl
        """
        nodes = self._get_nodes()
        boundary_lines = self.net.get_boundary_lines()

        boundary_lines["for_nminus1"] = self._get_single_outage_mask(boundary_lines.index)

        boundary_lines.drop(self.net.get_tie_lines()["boundary_line1_id"].values, inplace=True)
        boundary_lines.drop(self.net.get_tie_lines()["boundary_line2_id"].values, inplace=True)
        boundary_lines = boundary_lines[
            boundary_lines["bus_id"].isin(nodes.index) & (boundary_lines["bus_id"] != self.slack_id)
        ]
        boundary_lines["bus_id_int"] = nodes.loc[boundary_lines["bus_id"], "int_id"].values
        boundary_lines["type"] = "BOUNDARY_LINE"

        result: pd.DataFrame = boundary_lines[INJECTION_COLUMNS]
        return result

    def _get_masks_path(self) -> Path:
        return Path(PREPROCESSING_PATHS["masks_path"])

    def _get_logs_path(self) -> Path:
        return Path(PREPROCESSING_PATHS["logs_path"])

    def get_slack(self) -> int:
        """Get the index of the slack node

        Note that the solver does not support distributed slack nodes, if you have a
        distributed slack, replace all but one slack node by their injections or create
        a virtual slack node that is connected with same-impedance lines to the other
        slack nodes.

        Returns
        -------
        int
            The index of the slack node
        """
        return int(self._get_nodes().loc[self.slack_id, "int_id"])

    def get_susceptances(self) -> Float[np.ndarray, " n_branch"]:
        """Get the susceptances of the branches

        Returns
        -------
        Float[np.ndarray, " n_branch"]
            The susceptances of the branches
        """
        return 1 / self._get_branches()["x"].values

    def get_from_nodes(self) -> Int[np.ndarray, " n_branch"]:
        """Get the from nodes of the branches

        Returns
        -------
        Int[np.ndarray, " n_branch"]
            The from nodes of the branches
        """
        return self._get_branches()["from_index"].values

    def get_to_nodes(self) -> Int[np.ndarray, " n_branch"]:
        """Get the to nodes of the branches

        Returns
        -------
        Int[np.ndarray, " n_branch"]
            The to nodes of the branches
        """
        return self._get_branches()["to_index"].values

    def get_ac_dc_mismatch(self) -> Float[np.ndarray, " n_timestep n_branch"]:
        """Get the AC-DC mismatch for each branch

        This is the difference between the AC and DC flow on each branch, i.e. the
        difference between the AC and DC loadflow results.

        This is used in the solver to adjust the DC flow to match the AC flow in the N-0 case.
        If all zeros are returned, the solver will return pure DC flows.

        Positive values mean the AC flow is higher than the DC flow, negative values mean the
        AC flow is lower than the DC flow.

        Returns
        -------
        Float[np.ndarray, " n_timestep n_branch"]
            The AC-DC mismatch for each branch and per timestep
        """
        if self.ac_p_values is None:
            return np.zeros((1, len(self._get_branches())), dtype=float)
        merged = pd.merge(
            left=self._get_branches(),
            right=self.ac_p_values.rename("ac_p1"),
            left_index=True,
            right_index=True,
            how="left",
        )
        # Since powsybl has a different sign convention for the power flow, we need to invert the sign
        diff = -(merged["ac_p1"] - merged["p1"])
        diff.fillna(0.0, inplace=True)
        return np.expand_dims(diff.values, axis=0)

    def get_basecase_dc_branch_flows(self) -> Float[np.ndarray, " n_timestep n_branch"]:
        """Return base-case DC branch flows in the solver's branch orientation.

        Returns
        -------
        Float[np.ndarray, " n_timestep n_branch"]
            Base-case DC active branch flows in MW.
        """
        # Powsybl's p1 convention is opposite to the solver's from-node to to-node orientation.
        return -np.expand_dims(self._get_branches()["p1"].values, axis=0)

    def get_max_mw_flows(self) -> Float[np.ndarray, " n_timestep n_branch"]:
        """Get the maximum flow per branch

        The limit is the branch's artificial DC N-0 limit, or its artificial N-0 limit if it has no DC one, converted
        to MW (see :func:`get_p_max`). Branches without either limit get 99999 MW. The backend reads a single
        timestep, so the timestep dimension has length 1.

        Returns
        -------
        Float[np.ndarray, " n_timestep n_branch"]
            The maximum flow per branch and per timestep
        """
        return np.expand_dims(self._get_branches()["p_max_mw"].values, axis=0)

    def get_max_mw_flows_n_1(self) -> Float[np.ndarray, " n_timestep n_branch"]:
        """Get a varying max flow for N-1 if there is a difference or NaN.

        In some circumstances, a higher N-1 load is allowed than N-0 as N-1 leaves some time to
        address an overload in practice - a line won't melt right away if it's overloaded for a
        few seconds until the operators can react.

        The limit is the branch's artificial DC N-1 limit, or its artificial N-1 limit if it has no DC one, converted
        to MW (see :func:`get_p_max`). The importer sets these limits on the monitored branches. Branches without
        either limit get 99999 MW, so they are effectively unlimited in N-1.

        Returns
        -------
        Float[np.ndarray, " n_timestep n_branch"]
            The maximum N-1 flow per branch and per timestep
        """
        return np.expand_dims(self._get_branches()["p_max_mw_n_1"].values, axis=0)

    def get_overload_weights(self) -> Float[np.ndarray, " n_branch"]:
        """Get a factor that the overloads are multiplied with for each branch

        This can be used to penalize overloads on certain branches more than on others.

        The weights come from the monitored elements of the N-1 definition. Branches that are not monitored get 1.0.

        Returns
        -------
        Float[np.ndarray, " n_branch"]
            The overload weights for each branch
        """
        return self._get_branches()["overload_weight"].values

    def get_n0_n1_max_diff_factors(self) -> Float[np.ndarray, " n_branch"]:
        """Get limits for the relative difference between N-0 and N-1 flows.

        This is an array of factors to the base case flows. Negative factors or NaN values mean the
        branch will be ignored and always have a penalty of 0.
        For example if a branch has a 20 MW diff between N-0 and N-1 in the base case (in the
        unsplit configuration) and the factor is 2, then the maximum allowed diff for the
        n0_n1_delta penalty would be 40 MW. If a negative factor is used, this branch has no
        N-0 to N-1 maximum delta and will always incur a penalty of 0. See
        dc_solver.jax.aggregate_results.compute_n0_n1_max_diff for how these factors are used

        Only two-winding transformers can have a factor, read from the ``trafo_n0_n1_max_diff_factor`` mask. All
        other branches, and transformers without the mask, get -1.0, i.e. no limit.

        Returns
        -------
        Float[np.ndarray, " n_branch"]
            The N-0 to N-1 maximum difference factor per branch
        """
        return self._get_branches()["n0_n1_max_diff_factor"].values

    def get_shift_angles(self) -> Float[np.ndarray, " n_timestep n_branch"]:
        """Get the shift angles of the branches in degree

        Branches without a phase tap changer get 0. The backend reads a single timestep, so the timestep dimension has
        length 1.

        Returns
        -------
        Float[np.ndarray, " n_timestep n_branch"]
            The shift angles of the branches
        """
        # TODO find out where this minus comes from...
        return -np.expand_dims(self._get_branches()["alpha"].fillna(0.0).values, axis=0)

    def get_phase_shift_mask(self) -> Bool[np.ndarray, " n_branch"]:
        """Get the mask of phase shifters

        True means a branch is a phase shifter, i.e. can have shift_degree != 0
        False means it is not a phase shifter. Note that the controllable phase shifters are a subset of this, i.e. not every
        phase shifter is controllable.

        Returns
        -------
        Bool[np.ndarray, " n_branch"]
            The mask of phase shifters
        """
        return self._get_branches()["has_pst_tap"].values

    def get_controllable_phase_shift_mask(self) -> Bool[np.ndarray, " n_branch"]:
        """Which of the phase shifters are controllable

        This must be a subset of get_phase_shift_mask()

        Returns
        -------
        Bool[np.ndarray, " n_branch"]
            The mask of controllable phase shifters
        """
        return self._get_branches()["controllable"].astype(bool).values & self.get_phase_shift_mask()

    def get_phase_shift_linearity(self) -> Bool[np.ndarray, " n_controllable_psts"]:
        """Get the linearity of the phase shift for each controllable PST.

        i.e. whether the shift angle is linear to the tap position
        """
        return self._get_branches()[self.get_controllable_phase_shift_mask()]["pst_linear"].values

    def get_phase_shift_taps(self) -> list[Float[np.ndarray, " n_controllable_psts"]]:
        """Return the possible tap positions of each controllable PST.

        The outer list has as many entries as there are controllable PSTs (see
        controllable_phase_shift_mask). The inner np array has as many entries as there are taps for the given PST with each
        value representing the angle shift for the given tap position. The taps are ordered smallest to largest angle shift.
        Each controllable PST must have at least one tap position.
        """
        shift_taps = []
        steps = self.net.get_phase_tap_changer_steps(attributes=["alpha"])

        for pst_id in self._get_branches()[self.get_controllable_phase_shift_mask()].index:
            taps_df = steps.loc[pst_id].sort_index()
            taps = -taps_df["alpha"].to_numpy()
            shift_taps.append(taps)
        return shift_taps

    def get_phase_shift_susceptance_taps(self) -> list[Float[np.ndarray, " n_controllable_psts"]]:
        """Return the effective branch susceptance at every controllable PST tap.

        The returned lists must align with get_phase_shift_taps() and get_controllable_phase_shift_mask().
        The susceptance at each tap scales the PST's current effective reactance with that tap's reactance and ratio
        from the phase tap changer steps. If the current step cancels out the reactance, the current susceptance is
        used for every tap.
        """
        controllable_branches = self._get_branches()[self.get_controllable_phase_shift_mask()]
        if controllable_branches.empty:
            return []

        tap_steps = self.net.get_phase_tap_changer_steps(attributes=["x", "rho"])
        tap_changers = self.net.get_phase_tap_changers().loc[controllable_branches.index]
        susceptance_taps: list[np.ndarray] = []
        for pst_id in controllable_branches.index:
            steps_df = tap_steps.loc[pst_id].sort_index()
            current_tap = int(tap_changers.at[pst_id, "tap"])
            current_step = steps_df.loc[current_tap]
            current_step_x = float(current_step["x"])
            current_step_rho = float(current_step["rho"])
            current_effective_x = float(controllable_branches.at[pst_id, "x"])

            # x / rho: transformer tap ratios are used in DC susceptance calculations
            # equal pypowsybls to dc_use_transformer_ratio = True
            current_step_factor = (1.0 + current_step_x / 100.0) / current_step_rho
            # This can happen for intentionally constructed or malformed tap tables where the
            # step definition cancels out the normalized reactance at the active tap.
            if np.isclose(current_step_factor, 0.0):
                effective_x_taps = np.full(steps_df.shape[0], current_effective_x, dtype=float)
            else:
                reactance_reference = current_effective_x / current_step_factor
                effective_x_taps = (
                    reactance_reference
                    * (1.0 + steps_df["x"].to_numpy(dtype=float) / 100.0)
                    / steps_df["rho"].to_numpy(dtype=float)
                )

            susceptance_taps.append(1.0 / effective_x_taps)

        return susceptance_taps

    def get_phase_shift_starting_taps(self) -> Int[np.ndarray, " n_controllable_psts"]:
        """Get the starting tap position for each controllable PST, given as an integer index into pst_tap_values.

        Note that taps in the original grid model might not start at zero, while in our optimization we assume taps to always
        be zero terminated. To translate back into original grid model, add get_phase_shift_low_taps.

        The outer list has as many entries as there are controllable PSTs (see
        controllable_phase_shift_mask). The inner np array has as many entries as there are taps for the given PST with each
        value representing the angle shift for the given tap position. The taps are ordered smallest to largest angle shift.

        The starting tap is the PST's current tap position in the grid model, minus its lowest tap.

        Returns
        -------
        Int[np.ndarray, " n_controllable_psts"]
            The starting tap index per controllable PST
        """
        psts = self._get_branches()[self.get_controllable_phase_shift_mask()].index
        tap_changers = self.net.get_phase_tap_changers().loc[psts]
        return tap_changers["tap"].values.astype(int) - tap_changers["low_tap"].values.astype(int)

    def get_phase_shift_low_taps(self) -> Int[np.ndarray, " n_controllable_psts"]:
        """Get the lowest tap position in the original grid model

        This is needed so taps as integer indices into tap values
        can be converted back to the original tap positions by tap + low_tap
        """
        psts = self._get_branches()[self.get_controllable_phase_shift_mask()].index
        tap_changers = self.net.get_phase_tap_changers().loc[psts]
        return tap_changers["low_tap"].values.astype(int)

    @functools.lru_cache
    def _get_parallel_pst_groups(
        self,
    ) -> tuple[Optional[Bool[np.ndarray, " n_parallel_pst_groups n_controllable_pst"]], Optional[list[str]]]:
        """Get parallel PST grouping metadata aligned with controllable PST arrays.

        The parallel PSTs and their group labels are identified during importing and stored per PST (branch):
          1. BranchModel.``pst_linear``
          2. BranchModel.``pst_group``
        Use the masks to create a 2-d boolean array with rows as parallel PST groups and columns as controllable PSTs, where
        True indicates that a PST belongs to a group. The order of the columns is aligned with the order of controllable PSTs
        in get_controllable_phase_shift_mask(), so that the resulting 2-d array can be used as a mask consumed downstream.
        """
        controllable_branches = self._get_branches()[self.get_controllable_phase_shift_mask()]
        group_labels = controllable_branches["pst_group"].to_numpy(dtype=int)
        return build_2d_pst_group_mask_and_labels(
            group_labels=group_labels,
            pst_id_list=self.get_controllable_phase_shift_ids(),
        )

    def get_parallel_pst_group_mask(self) -> Optional[Bool[np.ndarray, " n_parallel_pst_groups n_controllable_pst"]]:
        """Get a PST group mask aligned with the controllable PST arrays.

        Returns
        -------
        Optional[Bool[np.ndarray, " n_parallel_pst_groups n_controllable_pst"]
            The mask for parallel PST groups, or None if no explicit grouping metadata is available.
        """
        return self._get_parallel_pst_groups()[0]

    def get_parallel_pst_group_ids(self) -> Optional[list[str]]:
        """Get the parallel PST group ids aligned with the group mask rows.

        The group ids are derived from the branch names of the first PST (first-seen order) in the group.
        """
        return self._get_parallel_pst_groups()[1]

    def get_relevant_node_mask(self) -> Bool[np.ndarray, " n_node"]:
        """Get true if a node is part of the relevant nodes

        This refers to the node A (the node that is present in the un-extended PTDF) of the
        relevant substations. The relevant nodes are those that can be split later on
        in the solver.

        Returns
        -------
        Bool[np.ndarray, " n_node"]
            The mask over nodes, indicating if they are relevant (splittable)
        """
        return self._get_nodes()["relevant"].values

    def get_cross_coupler_limits(self) -> Float[np.ndarray, " n_node"]:
        """Get the cross-coupler limits for each relevant substation.

        Returns over all buses to match conventions and if relevant substations are modified
        independently of the cross-coupler limits.

        The limits are a P[MW] Value for each coupler.
        """
        return self._get_nodes()["coupler_limit"].values

    def get_branch_loading_constraints(self) -> Sequence[LoadingConstraint]:
        """Get the loading constraint of every branch

        A branch is monitored, i.e. appears in the loadflow results, if its loading constraint is not unconstrained.
        The loading constraint itself is only informative for the solver: the importer has already turned it into
        the artificial limit of the branch.

        Returns
        -------
        Sequence[LoadingConstraint]
            The loading constraint of every branch, in branch order
        """
        return [LoadingConstraint(value) for value in self._get_branches()["loading_constraint"]]

    def get_branches_in_maintenance(
        self,
    ) -> Bool[np.ndarray, " n_timestep n_branch"]:
        """Get the mask of branches in maintenance

        True means a branch is in maintenance, False means it is not in maintenance

        The backend has no maintenance schedules, so no branch is in maintenance. The timestep dimension has length 1.

        Returns
        -------
        Bool[np.ndarray, " n_timestep n_branch"]
            The mask of branches in maintenance
        """
        return np.zeros((1, len(self._get_branches())), dtype=bool)

    def get_disconnectable_branch_mask(self) -> Bool[np.ndarray, " n_branch"]:
        """Get the mask of disconnectable branches

        True means a branch is disconnectable as a remedial action, False means it must stay online

        Returns
        -------
        Bool[np.ndarray, " n_branch"]
            The mask of disconnectable branches
        """
        return self._get_branches()["disconnectable"].values.astype(bool)

    def get_outaged_branch_mask(self) -> Bool[np.ndarray, " n_branch"]:
        """Get the mask of outaged branches for the N-1 computation

        True means a branch is outaged, False means it is not outaged

        Returns
        -------
        Bool[np.ndarray, " n_branch"]
            The mask of outaged branches
        """
        return self._get_branches()["for_nminus1"].values.astype(bool)

    def get_multi_outage_branches(
        self,
    ) -> Bool[np.ndarray, " n_multi_outages n_branch"]:
        """Get the mask of outaged branches for potential multi-outages

        True means a branch is outaged, False means it is not outaged.

        get_multi_outage_branches and get_multi_outage_names have to return the same first
        dimension, i.e. the same number of multi-outages.

        Returns
        -------
        Bool[np.ndarray, " n_multi_outages n_branch"]
            The mask of outaged branches for every multi-outage
        """
        branch_ids = pd.Index(self.get_branch_ids())
        masks = [
            branch_ids.isin([element.id for element in contingency.elements if element.kind == "branch"])
            for contingency in self._project_contingencies_to_dc()[1]
        ]
        return np.asarray(masks, dtype=bool).reshape((-1, len(branch_ids)))

    def get_injection_nodes(self) -> Int[np.ndarray, " n_injection"]:
        """Get the node index of the injections

        Returns
        -------
        Int[np.ndarray, " n_injection"]
            The node index that the injection injects onto
        """
        return self._get_injections()["bus_id_int"].values

    def get_mw_injections(self) -> Float[np.ndarray, " n_timestep n_injection"]:
        """Get the MW injections of the injections

        The values are the active powers of the injections after the DC loadflow that the backend runs on
        initialisation. The backend reads a single timestep, so the timestep dimension has length 1.

        Returns
        -------
        Float[np.ndarray, " n_timestep n_injection"]
            The MW injections of the injections
        """
        return np.expand_dims(self._get_injections()["p"].values, axis=0)

    def get_outaged_injection_mask(self) -> Bool[np.ndarray, " n_injection"]:
        """Get the mask of outaged injections for the N-1 computation

        True means an injection is outaged, False means it is not outaged

        Returns
        -------
        Bool[np.ndarray, " n_injection"]
            The mask of outaged injections
        """
        return self._get_injections()["for_nminus1"].values.astype(bool)

    def get_base_mva(self) -> float:
        """Get the baseMVA of the grid

        Returns
        -------
        float
            The base MVA of the grid
        """
        return float(self.net.nominal_apparent_power)

    def get_node_ids(self) -> Sequence[str]:
        """Get the ids of the nodes as a Sequence of length N_node

        Returns
        -------
        Sequence[str]
            The powsybl bus ids of the nodes, from the bus view
        """
        node_ids: Sequence[str] = self._get_nodes().index.to_list()
        return node_ids

    def get_branch_ids(self) -> Sequence[str]:
        """Get the ids of the branches as a Sequence of length N_branch

        Returns
        -------
        Sequence[str]
            The powsybl ids of the lines, transformers and tie lines
        """
        branch_ids: Sequence[str] = self._get_branches().index.to_list()
        return branch_ids

    def get_injection_ids(self) -> Sequence[str]:
        """Get the ids of the injections as a Sequence of length N_injection

        Returns
        -------
        Sequence[str]
            The powsybl ids of the generators, loads, boundary lines, batteries and HVDC converter stations
        """
        injection_ids: Sequence[str] = self._get_injections().index.to_list()
        return injection_ids

    def get_multi_outage_ids(self) -> Sequence[str]:
        """Get the ids of the multi-outages as a Sequence of length N_multi_outages

        Returns
        -------
        Sequence[str]
            The ids of the N-1 contingencies that outage several branches at once
        """
        return [contingency.id for contingency in self._project_contingencies_to_dc()[1]]

    def get_node_names(self) -> Sequence[str]:
        """Get the names of the nodes as a Sequence of length N_node

        Returns
        -------
        Sequence[str]
            The names of the nodes
        """
        node_names: Sequence[str] = self._get_nodes()["name"].to_list()
        return node_names

    def get_branch_names(self) -> Sequence[str]:
        """Get the names of the branches as a Sequence of length N_branch

        Returns
        -------
        Sequence[str]
            The names of the branches
        """
        branch_names: Sequence[str] = self._get_branches()["name"].to_list()
        return branch_names

    def get_injection_names(self) -> Sequence[str]:
        """Get the names of the injections

        Returns
        -------
        Sequence[str]
            The names of the injections
        """
        injection_names: Sequence[str] = self._get_injections()["name"].to_list()
        return injection_names

    def get_multi_outage_names(self) -> Sequence[str]:
        """Get the names of the multi-outages as a Sequence of length N_multi_outages

        If more than one element are involved in a multi-outage you can return a concatenated name

        Returns
        -------
        Sequence[str]
            The names of the multi-outages
        """
        return [contingency.name for contingency in self._project_contingencies_to_dc()[1]]

    def get_node_types(self) -> Sequence[str]:
        """Get the type of the nodes

        Returns
        -------
        Sequence[str]
            The type of the nodes
        """
        return ["BUS"] * len(self._get_nodes())

    def get_branch_types(self) -> Sequence[str]:
        """Get the type of the branches

        Returns
        -------
        Sequence[str]
            The type of the branches
        """
        branch_types: Sequence[str] = self._get_branches()["type"].to_list()
        return branch_types

    def get_injection_types(self) -> Sequence[str]:
        """Get the type of the injections

        Returns
        -------
        Sequence[str]
            The type of the injections
        """
        injection_types: Sequence[str] = self._get_injections()["type"].to_list()
        return injection_types

    def get_multi_outage_types(self) -> Sequence[str]:
        """Get multi-outage types: ``trafo3w`` for the three legs of one converted 3W transformer, else ``CONTINGENCY``.

        The importer converts a 3W transformer into three legs (see :mod:`toop_engine_grid_helpers.powsybl.trafo3w_legs`)
        whose star node islands the grid by construction. Without the type, ``exclude_bridges_from_outage_masks`` would
        drop the group instead of sparing one leg.
        """
        supported_branch_ids = self._get_dc_supported_branch_ids()
        types = []
        for contingency in self._project_contingencies_to_dc()[1]:
            leg_ids = [e.id for e in contingency.elements if e.kind == "branch" and e.id in supported_branch_ids]
            trafo3w_id = get_trafo3w_id(leg_ids[0])
            is_trafo3w = trafo3w_id is not None and sorted(leg_ids) == get_trafo3w_leg_ids(trafo3w_id)
            types.append("trafo3w" if is_trafo3w else "CONTINGENCY")
        return types

    def get_contingency_id_by_element_id(self) -> dict[str, str]:
        """Map each singly-outaged element id to its source contingency id, e.g. ``L_DE_BE_1`` to ``C_L_DE_BE_1``.

        Busbars of single-busbar contingencies are included, e.g. ``VL_MV_1_1`` to ``C_BB_VL_MV_1_1``.
        """
        return {**self._get_busbar_contingency_id_by_busbar_id(), **self._project_contingencies_to_dc()[0]}

    @functools.lru_cache
    def get_master_asset_topology(self) -> Optional[MasterAssetTopology]:
        """Get canonical asset-topology master data for the grid, if available."""
        if self.data_folder_dirfs.exists(PREPROCESSING_PATHS["asset_topology_master_data_file_path"]):
            return load_pydantic_model_fs(
                filesystem=self.data_folder_dirfs,
                file_path=PREPROCESSING_PATHS["asset_topology_master_data_file_path"],
                model_class=MasterAssetTopology,
            )
        return None

    @functools.lru_cache
    def get_runtime_asset_topology(self) -> Optional[RuntimeAssetTopology]:
        """Get live runtime-enriched topology payloads from canonical master data and the current powsybl net."""
        master_data = self.get_master_asset_topology()
        if master_data is None:
            return None

        runtime_stations = materialize_runtime_bus_groups_from_network_state(network=self.net, master_data=master_data)
        expected_station_ids = [station.bus_group_id for station in master_data.bus_groups]
        runtime_station_ids = _station_ids(runtime_stations)
        missing_station_ids = [station_id for station_id in expected_station_ids if station_id not in runtime_station_ids]
        if missing_station_ids:
            logger.warning(
                "Direct powsybl station materialization did not cover all canonical stations",
                station_ids=missing_station_ids,
            )

        preserves_connectivity, narrowed_station_ids = _runtime_stations_preserve_master_asset_topology_connectivity(
            master_data=master_data,
            runtime_stations=runtime_stations,
        )
        if not preserves_connectivity:
            raise ValueError(
                "Direct powsybl station materialization narrowed canonical connectivity for stations: "
                + ", ".join(narrowed_station_ids)
            )
        return RuntimeAssetTopology(bus_groups=runtime_stations, circuit_groups=master_data.circuit_groups)

    def get_busbar_outage_map(self) -> Optional[dict[str, Sequence[str]]]:
        """Get busbar outages grouped by station id.

        This maps the bus_group_id of each station to the busbars outaged by single-busbar contingencies of the
        N-1 definition. Busbars that no station of the runtime asset topology contains are dropped with a warning.

        Returns
        -------
        Optional[dict[str, Sequence[str]]]
            A dictionary mapping station bus_group_ids to the busbar grid_model_ids to outage. Empty if the
            N-1 definition declares no busbar outages, so no busbar is outaged.
        """
        outaged_busbar_ids = set(self._get_busbar_contingency_id_by_busbar_id())
        if not outaged_busbar_ids:
            return {}

        outage_map: dict[str, Sequence[str]] = {}
        runtime_topology = self.get_runtime_asset_topology()
        assert runtime_topology is not None, "Runtime asset topology is required to build the busbar outage map"
        for station in runtime_topology.bus_groups:
            if busbars := [
                str(busbar.grid_model_id) for busbar in station.busbars if busbar.grid_model_id in outaged_busbar_ids
            ]:
                outage_map[station.bus_group_id] = busbars

        if busbar_ids_without_station := outaged_busbar_ids - {
            busbar for busbars in outage_map.values() for busbar in busbars
        }:
            logger.warning("dc_busbar_outage_without_station", busbar_ids=sorted(busbar_ids_without_station))
        return outage_map

    def get_metadata(self) -> dict[str, Any]:
        """Can be used to return metadata or additional information about the grid.

        This is not used by the solver but rather to easy postprocessing and validation. You can
        return an empty dict if you don't want to use this field.

        Returns
        -------
        dict[str, Any]
            The metadata of the grid
        """
        return {
            "masks_folder": self._get_masks_path(),
            "start_datetime": str(self.net.case_date),
        }

    def get_ptdf(self) -> Optional[Float[np.ndarray, " n_branch n_node"]]:
        """Get the PTDF matrix, if it was computed already

        For the relevant substations it is important that only node A is given
        as a column in the reference topology. This is to ensure node A and B
        are treated properly by the algorithm.

        If None is returned, the PTDF matrix will be computed by the solver based on
        from_node, to_node and susceptance.

        Returns
        -------
        Float[np.ndarray, " n_branch n_node"]
            The unextended PTDF matrix, not including second nodes for the relevant
            substations, and not including the PSDF.
        """
        return None

    def get_psdf(self) -> Optional[Float[np.ndarray, " n_branch n_phaseshifters"]]:
        """Get the PSDF matrix, if it was computed already

        If None is returned, the PSDF matrix will be computed by the solver based on
        shift_angle and susceptance.

        This refers to the already reduced PSDF matrix, i.e. without elements that will
        never have a shift angle. See get_phase_shifters for more information.

        Returns
        -------
        Float[np.ndarray, " n_branch n_phaseshifters"]
            The PSDF matrix, not including the PTDF.
        """
        return None

    def get_controllable_phase_shift_ids(self) -> list[str]:
        """Get branch ids of controllable PSTs aligned with controllable PST arrays."""
        branch_ids = self.get_branch_ids()
        controllable_pst_mask = self.get_controllable_phase_shift_mask()
        return [
            str(branch_id)
            for branch_id, is_controllable in zip(branch_ids, controllable_pst_mask, strict=True)
            if is_controllable
        ]

    def get_monitored_branch_mask(self) -> Bool[np.ndarray, " n_branch"]:
        """Get the mask of monitored branches, i.e. all branches whose loading constraint is in MONITORED_CONSTRAINTS

        A convenience for callers that work on the backend's branches directly, without building NetworkData.
        The preprocessing uses NetworkData.monitored_branch_mask instead, which applies the same MONITORED_CONSTRAINTS
        rule but follows the branch reduction.

        Returns
        -------
        Bool[np.ndarray, " n_branch"]
            The mask of monitored branches
        """
        return np.array(
            [constraint in MONITORED_CONSTRAINTS for constraint in self.get_branch_loading_constraints()],
            dtype=bool,
        )
