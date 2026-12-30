# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""The network data class that holds the necessary information about the grid."""

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pypowsybl
from beartype.typing import Any, NamedTuple, Optional, Sequence, Union
from fsspec.implementations.local import LocalFileSystem
from jaxtyping import Bool, Float, Int
from toop_engine_dc_solver.preprocess.powsybl.powsybl_backend import PowsyblBackend
from toop_engine_dc_solver.preprocess.preprocess_switching import OptimalSeparationSetInfo
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_lf_params_from_fs
from toop_engine_interfaces.asset_topology.runtime_topology import (
    RuntimeAssetTopology,
    RuntimeBusGroup,
)
from toop_engine_interfaces.asset_topology.simplified_runtime_topology import (
    SimplifiedAssetTopology,
    SimplifiedBusGroup,
)
from toop_engine_interfaces.nminus1_definition import (
    MONITORED_CONSTRAINTS,
    Contingency,
    GridElement,
    LoadingConstraint,
    MonitoredElement,
    Nminus1Definition,
    get_monitored_station_elements,
)
from toop_engine_interfaces.status_update import NetworkDataStats
from toop_engine_interfaces.stored_action_set import ActionSet, PSTRange


class OutageData(NamedTuple):
    """The outage data class that holds the necessary information about the grid."""

    branch_indices: list[int]
    """The indices of the branches that are outaged"""

    nodal_injection: Float[np.ndarray, " n_timesteps"]
    """The injected netto power at each node in the grid for all timesteps"""

    node_index: int
    """The index of the node that is outaged"""

    zero_flow_branch_indices: list[int]
    """Branches whose monitored flows should be zeroed after the outage.

    These branches are physically disconnected by the busbar outage but cannot be passed to the
    MODF outage solver directly, e.g. bridge-fed stub-subtree branches that would split the reduced
    network.
    """


@dataclass(frozen=True)
class NetworkData:
    """The NetworkData class holds all the information about the grid.

    This is a central class in the DC solver. It holds all the information about the grid
    that is needed run a loadflow calculation. The network data is initially populated from the
    backend interface with "raw" node-branch data.
    Further information is then going to be extracted through the individual pre-processing steps.
    """

    ptdf: Optional[Float[np.ndarray, " n_branch n_node"]]
    """The PTDF matrix of the grid"""

    psdf: Optional[Float[np.ndarray, " n_branch n_phase_shifters"]]
    """The PSDF matrix of the grid"""

    slack: int
    """The index of the slack node"""

    relevant_node_mask: Bool[np.ndarray, " n_node"]
    """The relevant nodes of the grid, as boolean mask"""

    ac_dc_mismatch: Float[np.ndarray, " n_timestep n_branch"]
    """The AC-DC mismatch for each branch and timestep."""

    basecase_dc_branch_flows: Float[np.ndarray, " n_timestep n_branch"]
    """Base-case DC active branch flows in the solver branch orientation."""

    max_mw_flows: Float[np.ndarray, " n_timestep n_branch"]
    """The maximum flow per branch"""

    max_mw_flows_n_1: Float[np.ndarray, " n_timestep n_branch"]
    """The maximum flow per branch in the N-1 case"""

    overload_weights: Float[np.ndarray, " n_branch"]
    """The weights of the branches for the overload calculation"""

    n0_n1_max_diff_factors: Float[np.ndarray, " n_branch"]
    """The factors for the N-0 to N-1 max flow difference"""

    cross_coupler_limits: Float[np.ndarray, " n_relevant_nodes"]
    """The cross-coupler limits for the relevant nodes"""

    susceptances: Float[np.ndarray, " n_branch"]
    """The susceptances of the branches"""

    from_nodes: Int[np.ndarray, " n_branch"]
    """The from nodes of the branches"""

    to_nodes: Int[np.ndarray, " n_branch"]
    """The to nodes of the branches"""

    shift_angles: Float[np.ndarray, " n_timestep n_branch"]
    """The shift angles of the branches (only relevant for trafos)"""

    phase_shift_mask: Bool[np.ndarray, " n_branch"]
    """Which branch can have a phase shift"""

    controllable_phase_shift_mask: Bool[np.ndarray, " n_branch"]
    """Which branch is a phase shifter that is controllable. This must be a subset of phase_shift_mask"""

    phase_shift_taps: list[Float[np.ndarray, " n_tap_positions"]]
    """The shift angles of the controllable PSTs.
    The outer list has as many entries as there are controllable PSTs (see controllable_phase_shift_mask).
    The inner np array has as many entries as there are taps for the given PST with each
    value representing the angle shift for the given tap position.
    The taps are ordered smallest to largest angle shift."""

    phase_shift_susceptance_taps: list[Float[np.ndarray, " n_tap_positions"]]
    """The effective branch susceptance of the controllable PSTs for each tap position.

    The list order matches phase_shift_taps and controllable_phase_shift_mask.
    """

    phase_shift_linearity: Bool[np.ndarray, " n_controllable_pst"]
    """Whether the shift angle of each controllable PST is linear to the tap position."""

    phase_shift_starting_tap_idx: Int[np.ndarray, " n_controllable_pst"]
    """The starting tap position for each controllable PST, given as an integer index into pst_tap_values."""

    phase_shift_low_tap: Int[np.ndarray, " n_controllable_pst"]
    """The lowest tap position for each controllable PST but in the original grid model."""

    branch_loading_constraints: Sequence[LoadingConstraint]
    """The loading constraint of every branch.
    The solver does not read it (the importer has already turned it into the artificial limit);
    it decides which branches are monitored and is carried into the DC N-1 definition."""

    disconnectable_branch_mask: Bool[np.ndarray, " n_branch"]
    """Which branch can be disconnected"""

    outaged_branch_mask: Bool[np.ndarray, " n_branch"]
    """Which branch should be outaged as part of the N-1 computation"""

    outaged_injection_mask: Bool[np.ndarray, " n_injection"]
    """Which injection should be outaged as part of the N-1 computation"""

    multi_outage_branch_mask: Bool[np.ndarray, " n_multi_outages n_branch"]
    """Which sets of branches should be outaged as part of the multi-outage computation"""

    injection_nodes: Int[np.ndarray, " n_injection"]
    """The node index that the injection injects onto"""

    mw_injections: Float[np.ndarray, " n_timestep n_injection"]
    """The MW injections of the injections"""

    base_mva: float
    """The base MVA of the grid"""

    node_ids: Sequence[str | int]
    """The ids of the nodes in the original modelling system, length N_node"""

    branch_ids: Sequence[str | int]
    """The ids of the branches in the original modelling system, length N_branch"""

    injection_ids: Sequence[str | int]
    """The ids of the injections in the original modelling system, length N_injection"""

    multi_outage_ids: Union[Sequence[str], Sequence[int]]
    """The ids of the multi-outages in the original modelling system, length N_multi_outages"""

    node_names: Sequence[str]
    """The names of the nodes in the original modelling system, length N_node"""

    branch_names: Sequence[str]
    """The names of the branches in the original modelling system, length N_branch"""

    injection_names: Sequence[str]
    """The names of the injections in the original modelling system, length N_injection"""

    multi_outage_names: Sequence[str]
    """The names of the multi-outages in the original modelling system, length N_multi_outages"""

    branch_types: Sequence[str]
    """The types of the branches in the original modelling system, length N_branch"""

    node_types: Sequence[str]
    """The types of the nodes in the original modelling system, length N_node"""

    injection_types: Sequence[str]
    """The types of the injections in the original modelling system, length N_injection"""

    multi_outage_types: Sequence[str]
    """The types of the multi-outages in the original modelling system, length N_multi_outages."""

    metadata: dict[str, Any]
    """The metadata of the network, if any"""

    bridging_branch_mask: Optional[Bool[np.ndarray, " n_branch"]] = None
    """Mask of branches that would lead to islanding if outaged"""

    multi_outage_spared_branch_mask: Optional[Bool[np.ndarray, " n_multi_outages n_branch"]] = None
    """Per multi-outage, the branches that stay in service although the group outages them.

    A trafo3w or busbar group isolates its own star node or busbar by construction, so it can never
    be computed in full. ``exclude_bridges_from_outage_masks`` determines on the unreduced network
    which branches have to be spared for the remainder to be solvable, and
    ``convert_multi_outages`` leaves them out of ``split_multi_outage_branches``.

    ``multi_outage_branch_mask`` keeps the group as defined, so the DC projection still reports the
    full contingency; this mask records the gap between what is declared and what DC computes.
    ``None`` means nothing is spared.
    """

    bridge_mainland_node_indices: Optional[Int[np.ndarray, " n_branch"]] = None
    """For each bridging branch, the endpoint node index that stays on the mainland side.

    Non-bridge branches use ``-1`` as a sentinel. This metadata is computed on the unreduced
    network and lets busbar-outage preprocessing traverse only the detachable stub side even when
    the outaged busbar itself sits on that stub side.
    """

    nodal_injection: Optional[Float[np.ndarray, " n_timestep n_node"]] = None
    """The injected net power at each node in the grid for all timesteps"""

    ptdf_is_extended: bool = False
    """Flag to show if PTDF was already extended"""

    branches_at_nodes: Optional[list[Int[np.ndarray, " n_branches_at_node"]]] = None
    """list of arrays containing all branch indices entering or leaving the relevant nodes.
    The branch index points into the list of all branches, length N_relevant_nodes"""

    branch_direction: Optional[list[Bool[np.ndarray, " n_branches_at_node"]]] = None
    """A boolean Array indicating whether the according branch in the branches_at_node
    list is leaving (True) or entering (False) the given node, length N_relevant_nodes"""

    num_branches_per_node: Optional[Int[np.ndarray, " n_relevant_nodes"]] = None
    """An int array indicating how many branches are at each relevant node"""

    injection_idx_at_nodes: Optional[list[Int[np.ndarray, " n_injections_at_node"]]] = None
    """list of length relevant nodes with arrays containing all injections connected at the given
    relevant node, length N_relevant_nodes"""

    num_injections_per_node: Optional[Int[np.ndarray, " n_relevant_nodes"]] = None
    """An int array indicating how many injections are at each relevant node"""

    active_injections: Optional[list[Bool[np.ndarray, " n_injections_at_node"]]] = None
    """A list of the length of relevant nodes.
    Contains Boolean Arrays depicting if injection is non-zero / active in any timesteps"""

    split_multi_outage_branches: Optional[tuple[Int[np.ndarray, " _ _"], ...]] = None
    """The indices of the branches that are outaged in the multi-outage cases, sorted by
    the amount of branches involved in the outage and represented as integers. Each entry is one
    batch of shape (n_outages_in_batch, n_outaged_branches); both axes differ between entries, so
    neither may be bound to a jaxtyping name."""

    nonrel_io_deltap: Optional[Float[np.ndarray, " n_timesteps n_injection_outages"]] = None
    """The delta p for every injection outage at non-relevant substations.
    Data for relevant and non-relevant substation is stored separately as it's handled separately in the solver.
    Will be computed during process_injection_outages"""

    nonrel_io_node: Optional[Int[np.ndarray, " n_injection_outages"]] = None
    """The node index of the injection outage at non-relevant substations, indexing into all nodes in the PTDF.
    Data for relevant and non-relevant substation is stored separately as it's handled separately in the solver.
    Will be computed during process_injection_outages"""

    nonrel_io_global_inj_index: Optional[Int[np.ndarray, " n_injection_outages"]] = None
    """The injection that this injection outage refers to, pointing into all injections."""

    rel_io_sub: Optional[Int[np.ndarray, " n_relevant_injection_outages"]] = None
    """The relevant substation of the injection outage at relevant substations, pointing only into relevant substation.
    Relevant injection outages might move around due to injection actions, so they are stored in a different format.
    Will be computed during process_injection_outages"""

    rel_io_local_inj_index: Optional[Int[np.ndarray, " n_relevant_injection_outages"]] = None
    """The index of the injection that is outaged at relevant substations, indexing into local injections at the station.
    Will be computed during process_injection_outages"""

    rel_io_global_inj_index: Optional[Int[np.ndarray, " n_relevant_injection_outages"]] = None
    """The injection that this injection outage refers to, pointing into all injections."""

    asset_topology: Optional[RuntimeAssetTopology] = None
    """Runtime asset-topology wrapper aligned to the current backend grid state."""

    simplified_asset_topology: Optional[SimplifiedAssetTopology] = None
    """Simplified runtime asset-topology wrapper aligned to the optimization-relevant station order."""

    simplified_bb_outage_topology: Optional[SimplifiedAssetTopology] = None
    """Simplified runtime asset-topology wrapper aligned to busbar-outage preprocessing needs."""

    separation_sets_info: Optional[list[OptimalSeparationSetInfo]] = None
    """The optimal separation set information for each relevant substation."""

    branch_action_set: Optional[list[Bool[np.ndarray, " n_local_actions n_branches_at_node"]]] = None
    """If computed, the branch action set for the grid. This is a list of length relevant nodes with
    an array of branch configurations for each action in the action set of that station. The configurations don't need to be
    unique in case multiple injection combinations are to be evaluated with each branch action"""

    injection_action_set: Optional[list[Bool[np.ndarray, " n_local_actions n_injections_at_node"]]] = None
    """If computed, the injection action set for the grid. This is a list of length relevant nodes with
    an array of injection combinations that are to be chosen alongside the corresponding branch action. The entries are
    usually not unique, as potentially the same injection configuration could be evaluated with different branch
    configurations"""

    branch_action_set_switching_distance: Optional[list[Int[np.ndarray, " n_local_actions"]]] = None
    """If computed, for every element in the branch action set this stores the amount of switching steps
    required to reach that configuration. The outer list is of length equal to the number of relevant nodes."""

    non_rel_bb_outage_br_indices: Optional[list[list[int]]] = None
    """The indices of the branches that are outaged in the busbar-outage cases, represented as integers.
    The length of the outer list equals the number of busbar outages, the inner list contains the indices
    of the branches that are outaged. This will be computed during busbar-outage cases."""
    non_rel_bb_outage_deltap: Optional[Float[np.ndarray, " n_busbar_outages n_timesteps"]] = None
    """The delta p for every injection outage at the time of busbar outage. The length of the outer list equals
    the number of busbar outages, the inner list contains the delta p for each timestep. Will be computed during
    busbar-outage cases"""

    non_rel_bb_outage_nodal_indices: Optional[Int[np.ndarray, " n_busbar_outages"]] = None
    """The node index of the the busbar that will be outaged . Will be computed during busbar-outage cases"""

    non_rel_bb_outage_zero_flow_br_indices: Optional[list[list[int]]] = None
    """Branches that should be forced to zero flow for each non-relevant busbar outage.

    The outer list matches ``non_rel_bb_outage_br_indices`` and stores branch indices that are
    physically disconnected by the busbar outage but modeled via compensation instead of MODF branch
    outages.
    """

    rel_bb_outage_br_indices: Optional[list[list[list[list[int]]]]] = None
    """
    This correpsonds to the branch indices that have to be outaged for the relevant
    busbars due to branch_actions.

    The outer list is of length of n_relevant sub station. The next inner list is of length of maximum number of
    branch_action combinations for the substation. Each element of the list has a list of length equal
    to the number of busbars. The next inner list contains the list of branch indices that have to be outaged.
    """
    rel_bb_outage_deltap: Optional[list[list[list[np.ndarray]]]] = None
    """
    This correpsonds to the change in nodal injection (delata_p) that have to be outaged for the relevant busbars.

    The outer list is of length of n_relevant sub station. The next inner list is of length of maximum number of
    branch_actions combinations for the substation if injection_actions are ignored. Each element of the list
    has a list of length equal to the number of physical busbars. The next inner numpy array if of length equal
    to the number of timesteps and contains the delta_p for each timestep.
    """
    rel_bb_outage_nodal_indices: Optional[list[list[list[int]]]] = None
    """
    This correpsonds to the nodal indices where the deltap have to be applied for the relevant busbars due to
    injection_actions.

    The outer list is of length of n_relevant sub station. The next inner list is of length of maximum number of
    branch_action combinations for the substation. Each element of the list has a list of length equal
    to the number of busbars to be outaged. Corresponding to each busbar is an integer representing the
    nodal index of the busbar.
    """

    rel_bb_outage_zero_flow_br_indices: Optional[list[list[list[list[int]]]]] = None
    """
    Branch indices whose monitored flows should be forced to zero for relevant busbar outages.

    The nesting mirrors ``rel_bb_outage_br_indices``: relevant station -> branch-action combination ->
    physical busbar -> branch indices.
    """

    controllable_pst_node_mask: Optional[Bool[np.ndarray, " n_node"]] = None
    """The mask over nodes that are a controllable phase shifter. When adding the PSDF matrix, bogus
    nodes will be included. The ones that refer to a controllable PST will be mentioned in this mask."""

    parallel_pst_group_mask: Optional[Bool[np.ndarray, " n_parallel_pst_groups n_controllable_pst"]] = None
    """Boolean masks describing groups of parallel controllable PSTs aligned with PST arrays. If there are no controllable
    PSTs, this will be None."""

    parallel_pst_group_ids: Optional[Sequence[str]] = None
    """Optional identifiers aligned one-to-one with rows of parallel_pst_group_mask. If there are no controllable
    PSTs, this will be None.

    This is per parallel PST group, not per controllable PST member. If present, its length must match
    `parallel_pst_group_mask.shape[0]`.
    """

    parallel_pst_group_mask: Optional[Bool[np.ndarray, " n_parallel_pst_groups n_controllable_pst"]] = None
    """Boolean masks describing groups of parallel controllable PSTs aligned with PST arrays. If there are no controllable
    PSTs, this will be None."""

    parallel_pst_group_ids: Optional[Sequence[str]] = None
    """Optional identifiers aligned one-to-one with rows of parallel_pst_group_mask. If there are no controllable
    PSTs, this will be None.

    This is per parallel PST group, not per controllable PST member. If present, its length must match
    `parallel_pst_group_mask.shape[0]`.
    """

    realised_stations: Optional[list[list[SimplifiedBusGroup]]] = None
    """The realised stations for each relevant node depending on the branch_actions. The outer list
    is of length equal to the number of relevant nodes. The inner list if of length equal to the number
    of branch actions feasible for the given node. Each station is a simplified station."""

    busbar_a_mappings: Optional[list[list[list[int]]]] = None
    """ The indices of the physical busbars that are mapped to busbar A in each relevant station. This mapping
    is chosen such that minimum switching of assets is required to implement the branch_actions. The outer list
    is of length equal to the number of relevant nodes. The next inner list is of length equal to the number
    of branch actions feasible for the given node. The next inner list stores the indices
    of the physical busbars that are mapped to busbar A."""

    rel_bb_articulation_nodes: Optional[list[list[list[int]]]] = None
    """The nodal_indices of the busbars that create an articulation node inside a station.
    The outer list is of length equal to the number of relevant
    substation. The next inner list is of length equal to the number of branch actions for the sub. The next
    inner list stores the indices of the busbars that are marked as articulation nodes for the given branch action. Such
    busbars when outaged split the station into two.
    For ex, if bus_a: 1 - 2 - 3 ; bus_b: 4 | P.S.: In the ex. '-' means the two busbars are connected via a coupler.
    Here 2 is a bridge busbar as if it is outaged, bus_a will be split into 1 and 3.
    """

    busbar_outage_map: Optional[dict[str, Sequence[str]]] = None
    """
    The information about busbars that have to be outaged.

    The key of the dict is the station's bus_group_id and the value is a list of grid_model_ids
    of the busbars that have to be outaged. If is None then, all the physical
    busbars of the relevant stations will be outaged."""

    contingency_id_by_element_id: Optional[dict[str, str]] = None
    """Maps a singly-outaged element id to its source contingency id, keyed by id to survive the
    dimension reductions. ``None`` or a missing key means the element id is the contingency id."""

    def __repr__(self) -> str:
        """Return a compact representation suitable for debugger variable views."""
        node_ids = getattr(self, "node_ids", ())
        branch_ids = getattr(self, "branch_ids", ())
        injection_ids = getattr(self, "injection_ids", ())
        mw_injections = getattr(self, "mw_injections", None)
        ptdf = getattr(self, "ptdf", None)
        return (
            "NetworkData("
            f"n_nodes={len(node_ids)}, "
            f"n_branches={len(branch_ids)}, "
            f"n_injections={len(injection_ids)}, "
            f"n_timesteps={None if mw_injections is None else mw_injections.shape[0]}, "
            f"ptdf_shape={None if ptdf is None else ptdf.shape}, "
            f"asset_topology={getattr(self, 'asset_topology', None) is not None}, "
            f"simplified_asset_topology={getattr(self, 'simplified_asset_topology', None) is not None}, "
            f"busbar_outages={getattr(self, 'busbar_outage_map', None) is not None}"
            ")"
        )

    @property
    def monitored_branch_mask(self) -> Bool[np.ndarray, " n_branch"]:
        """Get the branches with a loading constraint in MONITORED_CONSTRAINTS. Only these appear in the loadflow results"""
        return np.array([constraint in MONITORED_CONSTRAINTS for constraint in self.branch_loading_constraints], dtype=bool)

    @property
    def relevant_nodes(self) -> Int[np.ndarray, " n_relevant_nodes"]:
        """Get relevant nodes of the grid, as indices into all nodes"""
        return np.flatnonzero(self.relevant_node_mask)

    @property
    def n_original_nodes(self) -> int:
        """Get the number of nodes before extending the ptdf"""
        if self.ptdf_is_extended:
            assert self.ptdf is not None
            result: int = self.ptdf.shape[1] - len(self.relevant_nodes)
            return result
        assert self.ptdf is not None
        result: int = self.ptdf.shape[1]
        return result

    @property
    def contingency_ids(self) -> list[str]:
        """Get contingency ids in the same order used by JAX N-1 processing."""
        id_map = self.contingency_id_by_element_id or {}
        injection_ids = np.array(self.injection_ids)
        return [
            *[id_map.get(i, i) for i in np.array(self.branch_ids)[self.outaged_branch_mask].tolist()],
            *[str(multi_outage_id) for multi_outage_id in self.multi_outage_ids],
            *[id_map.get(i, i) for i in injection_ids[self.nonrel_io_global_inj_index].tolist()],
            *[id_map.get(i, i) for i in injection_ids[self.rel_io_global_inj_index].tolist()],
        ]

    @property
    def electrical_bus_to_station(self) -> dict[str | None, RuntimeBusGroup]:
        """Get a mapping from electrical bus ids to station ids."""
        bus_to_station = {}
        if self.asset_topology is None:
            return bus_to_station
        for bus_group in self.asset_topology.bus_groups or []:
            for busbar in bus_group.busbars:
                bus_to_station[busbar.bus_branch_bus_id] = bus_group
        return bus_to_station

    @property
    def electrical_bus_to_simplified_station(self) -> dict[str | None, SimplifiedBusGroup]:
        """Get a mapping from electrical bus ids to simplified station ids."""
        bus_to_station = {}
        if self.simplified_asset_topology is None:
            return bus_to_station
        for bus_group in self.simplified_asset_topology.bus_groups or []:
            for busbar in bus_group.busbars:
                bus_to_station[busbar.bus_branch_bus_id] = bus_group
        return bus_to_station

    @property
    def electrical_bus_to_simplified_bb_outage_station(self) -> dict[str | None, SimplifiedBusGroup]:
        """Get a mapping from electrical bus ids to BB-outage simplified station ids."""
        bus_to_station = {}
        if self.simplified_bb_outage_topology is None:
            return bus_to_station
        for bus_group in self.simplified_bb_outage_topology.bus_groups or []:
            for busbar in bus_group.busbars:
                bus_to_station[busbar.bus_branch_bus_id] = bus_group
        return bus_to_station


def get_network_data_stats(network_data: NetworkData) -> NetworkDataStats:
    """Collect the size statistics of the network data, for progress logging.

    Every statistic is always reported. Those that are derived from fields which are only filled
    later in the preprocessing pipeline are reported as 0 until that field has been computed.

    The keys follow the naming of DynamicInformationStats, so that the numbers reported while
    preprocessing runs can be compared against the ones reported once it finished.

    Parameters
    ----------
    network_data : NetworkData
        The network data to summarize

    Returns
    -------
    NetworkDataStats
        The statistics, keyed by statistic name
    """
    branch_action_set = network_data.branch_action_set
    return {
        "n_nodes": len(network_data.node_ids),
        "n_branches": len(network_data.branch_ids),
        "n_relevant_subs": int(np.sum(network_data.relevant_node_mask)),
        "n_actions": (sum(int(actions.shape[0]) for actions in branch_action_set) if branch_action_set is not None else 0),
        "n_disc_branches": int(np.sum(network_data.disconnectable_branch_mask)),
        "n_controllable_psts": int(np.sum(network_data.controllable_phase_shift_mask)),
    }


def extract_network_data_from_interface(interface: PowsyblBackend) -> NetworkData:
    """Extract the network data from the interface.

    Parameters
    ----------
    interface : PowsyblBackend
        The interface to extract the network data from

    Returns
    -------
    NetworkData
        The extracted network data
    """

    def fillna(a: np.ndarray, b: Union[np.ndarray, float]) -> np.ndarray:
        return np.where(np.isnan(a), b, a)

    asset_topology = interface.get_runtime_asset_topology()

    return NetworkData(
        ptdf=interface.get_ptdf(),
        psdf=interface.get_psdf(),
        slack=interface.get_slack(),
        relevant_node_mask=interface.get_relevant_node_mask(),
        ac_dc_mismatch=interface.get_ac_dc_mismatch(),
        basecase_dc_branch_flows=interface.get_basecase_dc_branch_flows(),
        max_mw_flows=interface.get_max_mw_flows(),
        max_mw_flows_n_1=fillna(interface.get_max_mw_flows_n_1(), interface.get_max_mw_flows()),
        overload_weights=interface.get_overload_weights(),
        n0_n1_max_diff_factors=fillna(interface.get_n0_n1_max_diff_factors(), -1.0),
        cross_coupler_limits=interface.get_cross_coupler_limits()[interface.get_relevant_node_mask()],
        susceptances=interface.get_susceptances(),
        from_nodes=interface.get_from_nodes(),
        to_nodes=interface.get_to_nodes(),
        shift_angles=interface.get_shift_angles(),
        phase_shift_mask=interface.get_phase_shift_mask(),
        branch_loading_constraints=interface.get_branch_loading_constraints(),
        disconnectable_branch_mask=interface.get_disconnectable_branch_mask(),
        outaged_branch_mask=interface.get_outaged_branch_mask(),
        outaged_injection_mask=interface.get_outaged_injection_mask(),
        multi_outage_branch_mask=interface.get_multi_outage_branches(),
        injection_nodes=interface.get_injection_nodes(),
        mw_injections=interface.get_mw_injections(),
        base_mva=interface.get_base_mva(),
        node_ids=interface.get_node_ids(),
        branch_ids=interface.get_branch_ids(),
        injection_ids=interface.get_injection_ids(),
        multi_outage_ids=interface.get_multi_outage_ids(),
        node_names=interface.get_node_names(),
        branch_names=interface.get_branch_names(),
        injection_names=interface.get_injection_names(),
        multi_outage_names=interface.get_multi_outage_names(),
        branch_types=interface.get_branch_types(),
        node_types=interface.get_node_types(),
        injection_types=interface.get_injection_types(),
        multi_outage_types=interface.get_multi_outage_types(),
        metadata=interface.get_metadata(),
        asset_topology=asset_topology,
        controllable_phase_shift_mask=interface.get_controllable_phase_shift_mask(),
        phase_shift_taps=interface.get_phase_shift_taps(),
        phase_shift_susceptance_taps=interface.get_phase_shift_susceptance_taps(),
        phase_shift_starting_tap_idx=interface.get_phase_shift_starting_taps(),
        phase_shift_low_tap=interface.get_phase_shift_low_taps(),
        phase_shift_linearity=interface.get_phase_shift_linearity(),
        parallel_pst_group_mask=interface.get_parallel_pst_group_mask(),
        parallel_pst_group_ids=interface.get_parallel_pst_group_ids(),
        busbar_outage_map=interface.get_busbar_outage_map(),
        contingency_id_by_element_id=interface.get_contingency_id_by_element_id(),
    )


def load_lf_params(filename: Union[str, Path]) -> pypowsybl.loadflow.Parameters:
    """Load the loadflow parameters from a file.

    Parameters
    ----------
    filename : Union[str, Path]
        The filename to load the loadflow parameters from

    Returns
    -------
    pypowsybl.loadflow.Parameters
        The loaded loadflow parameters
    """
    return load_lf_params_from_fs(LocalFileSystem(), Path(filename))


def assert_network_data(network_data: NetworkData) -> None:
    """Check network data for inconsistencies.

    Find some obvious flaws in the network data and raises
    an exception if any are found.

    Parameters
    ----------
    network_data : NetworkData
        The network data to check, can be any state (before or after preprocessing)
    """
    assert np.all(network_data.from_nodes != network_data.to_nodes), "There are branches with the same from and to node"
    assert np.all(np.abs(network_data.susceptances) > 1e-10), "There are branches with susceptances close to zero"
    assert np.all(network_data.max_mw_flows > 0), "There are branches with zero/negative max flow"
    assert np.all(network_data.max_mw_flows_n_1 > 0), "There are branches with zero/negative max flow in the N-1 case"
    assert np.all(np.abs(network_data.shift_angles[:, network_data.phase_shift_mask]) <= 360), (
        "There are branches with shift angles above 360 degrees"
    )
    # We currently can't split the slack node - something in the BSDF doesn't work properly...
    assert network_data.relevant_node_mask[network_data.slack].item() is False
    if network_data.parallel_pst_group_mask is not None:
        assert network_data.parallel_pst_group_mask.shape[1] == int(np.sum(network_data.controllable_phase_shift_mask)), (
            "Parallel PST group mask must align with controllable PST arrays"
        )
        assert np.all(network_data.parallel_pst_group_mask.sum(axis=0) == 1), (
            "Each controllable PST must belong to exactly one parallel PST group"
        )
        if network_data.parallel_pst_group_ids is not None:
            assert len(network_data.parallel_pst_group_ids) == network_data.parallel_pst_group_mask.shape[0], (
                "parallel_pst_group_ids must contain one identifier per parallel PST group row"
            )


# ruff: noqa: PLR0915
# sonar: noqa: S3776
def validate_network_data(network_data: NetworkData) -> None:
    """Run some validation on the preprocessed network data.

    Parameters
    ----------
    network_data : NetworkData
        The network data to validate

    Raises
    ------
    AssertionError
        If the network data is invalid

    Returns
    -------
    None
    """
    assert network_data.ptdf is not None
    assert network_data.psdf is not None
    assert network_data.ptdf_is_extended
    assert network_data.branches_at_nodes is not None

    # Check node B values
    node_b_mask = np.array(network_data.node_types) == "BUS_B"
    assert node_b_mask.sum() == network_data.relevant_node_mask.sum()
    node_a_columns = network_data.ptdf[:, network_data.relevant_node_mask]
    node_b_columns = network_data.ptdf[:, node_b_mask]
    assert node_a_columns.shape == node_b_columns.shape
    assert np.allclose(node_a_columns, node_b_columns)

    # Check correct shapes of everything
    n_nodes = len(network_data.node_ids)
    n_branch = len(network_data.branch_ids)
    n_injections = len(network_data.injection_ids)
    n_timestep = network_data.max_mw_flows.shape[0]
    n_multi_outage = len(network_data.multi_outage_ids)
    n_rel_subs = sum(network_data.relevant_node_mask)
    assert network_data.rel_io_global_inj_index is not None
    n_rel_inj_out = len(network_data.rel_io_global_inj_index)
    assert network_data.nonrel_io_global_inj_index is not None
    n_nonrel_inj_out = len(network_data.nonrel_io_global_inj_index)

    assert network_data.ptdf.shape == (n_branch, n_nodes)
    assert network_data.psdf.shape[0] == n_branch
    assert network_data.slack >= 0 and network_data.slack < n_nodes
    assert network_data.relevant_node_mask.shape == (n_nodes,)
    assert network_data.max_mw_flows.shape == (n_timestep, n_branch)
    assert network_data.max_mw_flows_n_1.shape == (n_timestep, n_branch)
    assert network_data.overload_weights.shape == (n_branch,)
    assert network_data.n0_n1_max_diff_factors.shape == (n_branch,)
    assert network_data.cross_coupler_limits.shape == (sum(network_data.relevant_node_mask),)
    assert network_data.susceptances.shape == (n_branch,)
    assert network_data.from_nodes.shape == (n_branch,)
    assert network_data.to_nodes.shape == (n_branch,)
    assert network_data.shift_angles.shape == (n_timestep, n_branch)
    assert network_data.phase_shift_mask.shape == (n_branch,)
    assert network_data.controllable_phase_shift_mask.shape == (n_branch,)
    assert not np.any(network_data.controllable_phase_shift_mask & ~network_data.phase_shift_mask)
    assert network_data.controllable_pst_node_mask is not None
    assert network_data.controllable_pst_node_mask.shape == (n_nodes,)
    assert np.sum(network_data.controllable_phase_shift_mask) == np.sum(network_data.controllable_pst_node_mask)
    assert len(network_data.phase_shift_taps) == network_data.controllable_phase_shift_mask.sum()
    assert len(network_data.phase_shift_susceptance_taps) == network_data.controllable_phase_shift_mask.sum()
    assert all(len(tap) > 0 for tap in network_data.phase_shift_taps)
    assert all(len(tap) > 0 for tap in network_data.phase_shift_susceptance_taps)
    assert all(
        len(angle_taps) == len(susceptance_taps)
        for angle_taps, susceptance_taps in zip(
            network_data.phase_shift_taps,
            network_data.phase_shift_susceptance_taps,
            strict=True,
        )
    )
    if network_data.parallel_pst_group_mask is not None:
        assert network_data.parallel_pst_group_mask.shape[1] == network_data.controllable_phase_shift_mask.sum()
        if network_data.parallel_pst_group_ids is not None:
            assert len(network_data.parallel_pst_group_ids) == network_data.parallel_pst_group_mask.shape[0]
    assert len(network_data.branch_loading_constraints) == n_branch
    assert network_data.disconnectable_branch_mask.shape == (n_branch,)
    assert network_data.outaged_branch_mask.shape == (n_branch,)
    assert network_data.multi_outage_branch_mask.shape == (n_multi_outage, n_branch)
    if network_data.multi_outage_spared_branch_mask is not None:
        assert network_data.multi_outage_spared_branch_mask.shape == (n_multi_outage, n_branch)
        # A spared branch only ever weakens a group, it never adds one.
        assert not np.any(network_data.multi_outage_spared_branch_mask & ~network_data.multi_outage_branch_mask)
    assert network_data.injection_nodes.shape == (n_injections,)
    assert network_data.mw_injections.shape == (n_timestep, n_injections)
    assert network_data.ac_dc_mismatch.shape == (n_timestep, n_branch)

    assert len(network_data.node_names) == n_nodes
    assert len(network_data.branch_names) == n_branch
    assert len(network_data.injection_names) == n_injections
    assert len(network_data.multi_outage_names) == n_multi_outage
    assert len(network_data.node_types) == n_nodes
    assert len(network_data.branch_types) == n_branch
    assert len(network_data.injection_types) == n_injections
    assert len(network_data.multi_outage_types) == n_multi_outage
    assert len(network_data.node_ids) == n_nodes
    assert len(network_data.branch_ids) == n_branch
    assert len(network_data.injection_ids) == n_injections
    assert len(network_data.multi_outage_ids) == n_multi_outage

    assert network_data.bridging_branch_mask is not None
    assert network_data.bridging_branch_mask.shape == (n_branch,)
    if network_data.bridge_mainland_node_indices is not None:
        assert network_data.bridge_mainland_node_indices.shape == (n_branch,)
    assert network_data.nodal_injection is not None
    assert network_data.nodal_injection.shape == (n_timestep, n_nodes)
    assert len(network_data.branches_at_nodes) == n_rel_subs
    assert network_data.branch_direction is not None
    assert len(network_data.branch_direction) == n_rel_subs
    assert network_data.num_branches_per_node is not None
    assert network_data.num_branches_per_node.shape == (n_rel_subs,)
    assert network_data.injection_idx_at_nodes is not None
    assert len(network_data.injection_idx_at_nodes) == n_rel_subs
    assert network_data.rel_io_local_inj_index is not None
    assert len(network_data.rel_io_local_inj_index) == n_rel_inj_out
    assert network_data.rel_io_sub is not None
    assert len(network_data.rel_io_sub) == n_rel_inj_out
    assert network_data.nonrel_io_node is not None
    assert network_data.nonrel_io_node.shape == (n_nonrel_inj_out,)
    assert network_data.nonrel_io_deltap is not None
    assert network_data.nonrel_io_deltap.shape == (n_timestep, n_nonrel_inj_out)
    assert network_data.num_injections_per_node is not None
    assert network_data.num_injections_per_node.shape == (n_rel_subs,)
    assert network_data.active_injections is not None
    assert len(network_data.active_injections) == n_rel_subs
    assert network_data.split_multi_outage_branches is not None
    assert sum(len(mo) for mo in network_data.split_multi_outage_branches) == n_multi_outage

    assert network_data.branch_action_set is not None
    assert network_data.branch_action_set_switching_distance is not None
    assert network_data.injection_action_set is not None
    for branch_act, inj_act, sw_dist in zip(
        network_data.branch_action_set,
        network_data.injection_action_set,
        network_data.branch_action_set_switching_distance,
        strict=True,
    ):
        assert len(branch_act) == len(inj_act) == len(sw_dist)

    assert network_data.simplified_asset_topology is not None
    assert len(network_data.simplified_asset_topology.bus_groups) == n_rel_subs
    assert network_data.realised_stations is not None
    assert len(network_data.realised_stations) == n_rel_subs
    assert network_data.realised_stations is not None
    for realizations in network_data.realised_stations:
        for realized_station in realizations:
            SimplifiedBusGroup.model_validate(realized_station)
    assert network_data.busbar_a_mappings is not None
    assert len(network_data.busbar_a_mappings) == n_rel_subs
    assert network_data.branch_action_set_switching_distance is not None
    assert len(network_data.branch_action_set_switching_distance) == n_rel_subs


def get_relevant_stations(network_data: NetworkData) -> list[SimplifiedBusGroup]:
    """
    Get the relevant runtime asset-topology stations from the network data.

    Parameters
    ----------
    network_data : NetworkData
        The network data containing the simplified asset topology and relevant node mask.

    Returns
    -------
    list[SimplifiedBusGroup]
        The relevant runtime stations in the same order as the relevant nodes.
    """
    assert network_data.simplified_asset_topology is not None, "Missing runtime asset-topology stations"
    relevant_node_ids = [
        node for node, mask in zip(network_data.node_ids, network_data.relevant_node_mask, strict=True) if mask
    ]
    return [
        network_data.electrical_bus_to_simplified_station[node_id]
        for node_id in relevant_node_ids
        if node_id in network_data.electrical_bus_to_simplified_station
    ]


def _get_station_articulation_busbar_ids(station: SimplifiedBusGroup) -> set[str]:
    """
    Return articulation busbars for a runtime station.

    Parameters
    ----------
    station : SimplifiedBusGroup
        Simplified station whose closed, in-service coupler graph is analysed.

    Returns
    -------
    set[str]
        Grid-model ids of busbars whose removal would disconnect the station coupler graph.
        These busbars are excluded from non-relevant busbar outage export because their outage
        represents a structural station split rather than a simple removable busbar outage.
    """
    busbar_intid_index_mapper = {busbar.int_id: index for index, busbar in enumerate(station.busbars)}
    edges = [
        (
            busbar_intid_index_mapper[coupler.busbar_from_id],
            busbar_intid_index_mapper[coupler.busbar_to_id],
        )
        for coupler in station.couplers
        if (not coupler.open) and coupler.in_service
    ]
    if len(edges) <= 1:
        return set()

    graph = nx.Graph()
    graph.add_nodes_from(range(len(station.busbars)))
    graph.add_edges_from(edges)
    return {station.busbars[node_index].grid_model_id for node_index in nx.articulation_points(graph)}


def _get_representative_station_for_busbar_outages(
    network_data: NetworkData,
    station_index: int,
    station: SimplifiedBusGroup,
) -> SimplifiedBusGroup:
    """Return the realization used to enumerate relevant-station busbar outages.

    Parameters
    ----------
    network_data : NetworkData
        Network data that may contain realized station variants per relevant station.
    station_index : int
        Index of the relevant station in preprocessing order.
        Simplified station that acts as fallback when no realized variant is available.
        Runtime station that acts as fallback when no realized variant is available.
    station : SimplifiedBusGroup
        Simplified station that acts as fallback when no realized variant is available.

    Returns
    -------
    SimplifiedBusGroup
        The first realized station for the given relevant station when present, otherwise
        the simplified station itself.
    """
    if network_data.realised_stations is None or station_index >= len(network_data.realised_stations):
        return station

    representative_realisations = network_data.realised_stations[station_index]
    if not representative_realisations:
        return station

    return representative_realisations[0]


def _get_unsplit_articulation_indices(network_data: NetworkData, station_index: int) -> set[int]:
    """Return busbar indices that are articulation nodes in the unsplit realization.

    Parameters
    ----------
    network_data : NetworkData
        Network data that may contain articulation-node information per branch action.
    station_index : int
        Index of the relevant station in preprocessing order.

    Returns
    -------
    set[int]
        Indices of busbars that are articulation nodes in the unsplit realization
        for the given relevant station.
    """
    if network_data.rel_bb_articulation_nodes is None or station_index >= len(network_data.rel_bb_articulation_nodes):
        return set()

    articulation_by_action = network_data.rel_bb_articulation_nodes[station_index]
    if not articulation_by_action:
        return set()

    return set(articulation_by_action[0])


def _get_non_relevant_busbar_outage_ids(
    network_data: NetworkData,
    relevant_station_ids: set[str],
    relevant_busbar_ids: set[str],
) -> list[str]:
    """Return configured non-relevant busbar outage ids in solver-side order.

    Parameters
    ----------
    network_data : NetworkData
        Network data containing runtime stations and the configured busbar outage map.
    relevant_station_ids : set[str]
        Relevant node ids used to distinguish relevant from non-relevant stations.
    relevant_busbar_ids : set[str]
        Busbar ids already emitted for relevant-station outages and therefore excluded
        from the non-relevant section.

    Returns
    -------
    list[str]
        Non-relevant busbar outage ids appended in the normalized configuration order.
    """
    assert network_data.simplified_bb_outage_topology is not None
    articulation_ids_by_station = {
        station.bus_group_id: _get_station_articulation_busbar_ids(station)
        for station in (
            network_data.simplified_bb_outage_topology.bus_groups
            if network_data.simplified_bb_outage_topology is not None
            else network_data.asset_topology.bus_groups
        )
    }

    non_relevant_busbar_outage_ids: list[str] = []
    for station in network_data.simplified_bb_outage_topology.bus_groups:
        if station.bus_group_id in relevant_station_ids:
            continue
        assert network_data.busbar_outage_map is not None
        configured_busbars = network_data.busbar_outage_map.get(station.bus_group_id, [])
        articulation_ids = articulation_ids_by_station.get(station.bus_group_id, set())
        non_relevant_busbar_outage_ids.extend(
            busbar_id
            for busbar_id in configured_busbars
            if busbar_id not in articulation_ids and busbar_id not in relevant_busbar_ids
        )

    return non_relevant_busbar_outage_ids


def extract_busbar_outage_ids(network_data: NetworkData) -> list[str]:
    """Extract busbar outage ids in the same order used by solver-side N-1 processing.

    Relevant-station busbar outages follow the representative branch-action realization used
    during conversion to JAX. Non-relevant station outages are appended afterward in the
    configured ``busbar_outage_map`` order.
    """
    if network_data.busbar_outage_map is None or network_data.asset_topology is None:
        return []

    busbar_outage_ids: list[str] = []
    relevant_node_ids = [
        node_id
        for node_id, is_relevant in zip(network_data.node_ids, network_data.relevant_node_mask, strict=True)
        if is_relevant
    ]
    relevant_stations = [
        network_data.electrical_bus_to_simplified_bb_outage_station[node_id]
        for node_id in relevant_node_ids
        if node_id in network_data.electrical_bus_to_simplified_bb_outage_station
    ]
    for station_index, station in enumerate(relevant_stations):
        configured_busbars = set(network_data.busbar_outage_map.get(station.bus_group_id, []))
        representative_station = _get_representative_station_for_busbar_outages(network_data, station_index, station)
        unsplit_articulation_indices = _get_unsplit_articulation_indices(network_data, station_index)

        busbar_outage_ids.extend(
            busbar.grid_model_id
            for busbar_index, busbar in enumerate(representative_station.busbars)
            if busbar.grid_model_id in configured_busbars and busbar_index not in unsplit_articulation_indices
        )

    relevant_station_ids = {station.bus_group_id for station in relevant_stations}
    relevant_busbar_ids = set(busbar_outage_ids)
    busbar_outage_ids.extend(_get_non_relevant_busbar_outage_ids(network_data, relevant_station_ids, relevant_busbar_ids))

    return busbar_outage_ids


def map_branch_injection_ids(
    network_data: NetworkData,
) -> tuple[list[list[str]], list[list[str]]]:
    """
    Map the branch and injection IDs for each relevant station.

    Parameters
    ----------
    network_data : NetworkData
        The network data containing branch IDs, injection IDs, and node information.

    Returns
    -------
    list[list[str]]
        Mapped branch IDs for each relevant station.
    list[list[str]]
        Mapped injection IDs for each relevant station.
    """
    branch_ids = network_data.branch_ids
    injection_ids = network_data.injection_ids
    assert network_data.branches_at_nodes is not None
    branch_ids_mapped = [
        [str(branch_ids[branch_id]) for branch_id in branch_ids_at_node]
        for branch_ids_at_node in network_data.branches_at_nodes
    ]
    assert network_data.injection_idx_at_nodes is not None
    injection_ids_mapped = [
        [str(injection_ids[injection_id]) for injection_id in injection_ids_at_node]
        for injection_ids_at_node in network_data.injection_idx_at_nodes
    ]
    return branch_ids_mapped, injection_ids_mapped


def extract_action_set(network_data: NetworkData) -> ActionSet:
    """Extract an action set from filled network data.

    Parameters
    ----------
    network_data : NetworkData
        The network data to extract the action set from.

    Returns
    -------
    ActionSet
        The action set extracted from the network data.
    """
    assert network_data.realised_stations is not None, "No realised stations in network data"
    assert network_data.simplified_asset_topology is not None, "No simplified asset-topology stations in network data"

    local_actions = [station for realised_stations in network_data.realised_stations for station in realised_stations]

    disconnectable_branches = [
        GridElement(id=str(branch_id), type=branch_type, name=branch_name, kind="branch")
        for (branch_id, branch_type, branch_name, disconnectable) in zip(
            network_data.branch_ids,
            network_data.branch_types,
            network_data.branch_names,
            network_data.disconnectable_branch_mask,
            strict=True,
        )
        if disconnectable
    ]

    controllable_pst_indices = np.flatnonzero(network_data.controllable_phase_shift_mask)
    pst_ranges = [
        PSTRange(
            id=network_data.branch_ids[index],
            type=network_data.branch_types[index],
            name=network_data.branch_names[index],
            kind="branch",
            starting_tap=start + low,  # Convert from index to absolute grid model tap position
            low_tap=low,
            high_tap=low + len(taps) - 1,  # The highest tap, the taps run from low to low + len(taps) - 1
            pst_group=_get_parallel_pst_group_id(network_data=network_data, pst_idx=pst_idx, branch_idx=int(index)),
        )
        for pst_idx, (index, start, low, taps) in enumerate(
            zip(
                controllable_pst_indices,
                network_data.phase_shift_starting_tap_idx,
                network_data.phase_shift_low_tap,
                network_data.phase_shift_taps,
                strict=True,
            )
        )
    ]

    assert network_data.asset_topology is not None, "No runtime asset-topology stations in network data"
    return ActionSet(
        starting_bus_groups=network_data.asset_topology.bus_groups,
        simplified_starting_bus_groups=network_data.simplified_asset_topology.bus_groups,
        local_actions=local_actions,
        disconnectable_branches=disconnectable_branches,
        pst_ranges=pst_ranges,
        hvdc_ranges=[],  # Not implemented yet
        connectable_branches=[],  # Not implemented yet
    )


def _get_parallel_pst_group_id(network_data: NetworkData, pst_idx: int, branch_idx: int) -> str:
    """Return the persisted PST group id for one controllable PST.

    If no parallel PST group information is available, or if the PST does not belong to any
    parallel group, return the branch id as default.
    """
    if network_data.parallel_pst_group_mask is None or network_data.parallel_pst_group_ids is None:
        return str(network_data.branch_ids[branch_idx])

    group_membership = network_data.parallel_pst_group_mask[:, pst_idx]
    if not np.any(group_membership):
        return str(network_data.branch_ids[branch_idx])

    group_idx = int(np.argmax(group_membership))
    return network_data.parallel_pst_group_ids[group_idx]


def extract_nminus1_definition(network_data: NetworkData) -> Nminus1Definition:
    """Extract an N-1 definition from a filled network data

    This will read the monitored and outaged elements in the same order as the jax code processes it, i.e. an N-1 analysis
    should be directly comparable to the jax results

    Parameters
    ----------
    network_data : NetworkData
        The network data to extract the N-1 definition from.

    Returns
    -------
    Nminus1Definition
        The N-1 definition extracted from the network data.
    """
    monitored_branches = [
        MonitoredElement(
            id=str(branch_id),
            name=branch_name,
            type=branch_type,
            kind="branch",
            loading_constraint=loading_constraint,
        )
        for (branch_id, branch_type, branch_name, loading_constraint) in zip(
            network_data.branch_ids,
            network_data.branch_types,
            network_data.branch_names,
            network_data.branch_loading_constraints,
            strict=True,
        )
        if loading_constraint in MONITORED_CONSTRAINTS
    ]

    assert network_data.simplified_asset_topology is not None, "No simplified asset-topology stations in network data"
    monitored_stations = get_monitored_station_elements(network_data.simplified_asset_topology.bus_groups)

    basecase_contingency = [Contingency(elements=[], id="BASECASE")]

    id_map = network_data.contingency_id_by_element_id or {}

    branch_contingencies = [
        Contingency(
            elements=[GridElement(id=str(branch_id), name=branch_name or "", type=branch_type, kind="branch")],
            id=str(id_map.get(branch_id, branch_id)),
            name=branch_name,
        )
        for (branch_id, branch_type, branch_name, outage) in zip(
            network_data.branch_ids,
            network_data.branch_types,
            network_data.branch_names,
            network_data.outaged_branch_mask,
            strict=True,
        )
        if outage
    ]

    multi_contingencies = []
    for branch_mask, outage_id, outage_name in zip(
        network_data.multi_outage_branch_mask,
        network_data.multi_outage_ids,
        network_data.multi_outage_names,
        strict=True,
    ):
        elements = [
            GridElement(id=str(branch_id), type=branch_type, name=branch_name or "", kind="branch")
            for (branch_id, branch_type, branch_name, outage) in zip(
                network_data.branch_ids, network_data.branch_types, network_data.branch_names, branch_mask, strict=True
            )
            if outage
        ]
        multi_contingencies.append(Contingency(elements=elements, id=str(outage_id), name=outage_name))

    assert network_data.nonrel_io_global_inj_index is not None
    nonrel_inj_contingencies = [
        Contingency(
            elements=[
                GridElement(
                    id=network_data.injection_ids[index],
                    type=network_data.injection_types[index],
                    name=network_data.injection_names[index],
                    kind="injection",
                )
            ],
            id=id_map.get(network_data.injection_ids[index], network_data.injection_ids[index]),
            name=network_data.injection_names[index],
        )
        for index in network_data.nonrel_io_global_inj_index
    ]
    assert network_data.rel_io_global_inj_index is not None
    rel_inj_contingencies = [
        Contingency(
            elements=[
                GridElement(
                    id=network_data.injection_ids[index],
                    type=network_data.injection_types[index],
                    name=network_data.injection_names[index],
                    kind="injection",
                )
            ],
            id=id_map.get(network_data.injection_ids[index], network_data.injection_ids[index]),
            name=network_data.injection_names[index],
        )
        for index in network_data.rel_io_global_inj_index
    ]

    busbar_contingencies: list[Contingency] = []
    if network_data.asset_topology is not None:
        busbar_lookup = {
            busbar.grid_model_id: busbar
            for bus_group in network_data.asset_topology.bus_groups
            for busbar in bus_group.busbars
        }
        busbar_contingencies = [
            Contingency(
                elements=[
                    GridElement(
                        id=busbar_id,
                        type=busbar_lookup[busbar_id].busbar_type,
                        name=busbar_lookup[busbar_id].name or "",
                        kind="bus",
                    )
                ],
                id=id_map.get(busbar_id, busbar_id),
                name=busbar_lookup[busbar_id].name or "",
            )
            for busbar_id in extract_busbar_outage_ids(network_data)
            if busbar_id in busbar_lookup
        ]

    return Nminus1Definition(
        monitored_elements=monitored_branches + monitored_stations,
        contingencies=basecase_contingency
        + branch_contingencies
        + multi_contingencies
        + nonrel_inj_contingencies
        + rel_inj_contingencies
        + busbar_contingencies,
    )
