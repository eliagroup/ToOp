# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Postprocessing for powsybl based networks.

Provides postprocessing routines for powsybl based networks, including routines for reassigning
busbars of lines, transformers, loads and generators (because it's not supported in powsybl yet) and
routines that help parsing a topology optimization result
"""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np
import pypowsybl
import structlog
from beartype.typing import Iterator, Literal, Optional
from fsspec import AbstractFileSystem
from fsspec.implementations.local import LocalFileSystem
from jaxtyping import Bool, Float
from overrides import overrides
from pypowsybl.network import Network
from toop_engine_contingency_analysis.pypowsybl import (
    PowsyblBranchLimitCache,
    build_branch_limit_cache,
    propagate_busbar_contingencies,
    run_contingency_analysis_powsybl,
)
from toop_engine_contingency_analysis.pypowsybl.powsybl_helpers import (
    fingerprint_current_limits_for_powsybl,
    get_current_branch_limits_for_powsybl,
)
from toop_engine_contingency_analysis.pypowsybl_limit_table import run_contingency_analysis_powsybl_violation_table
from toop_engine_dc_solver.export.export import get_node_breaker_updates_from_action_set
from toop_engine_dc_solver.postprocess.abstract_runner import AbstractLoadflowRunner, AdditionalActionInfo
from toop_engine_dc_solver.postprocess.apply_asset_topo_powsybl import (
    _get_bus_group_voltage_level_id,
    apply_node_breaker_updates,
    apply_topology_bus_branch_bus_groups,
    is_node_breaker_grid,
)
from toop_engine_grid_helpers.asset_topology_helpers import electrical_components
from toop_engine_grid_helpers.powsybl.loadflow_parameters import (
    CONTINGENCY_PROPAGATION,
    get_cgmes_distributed_slack_parameters,
    get_default_security_analysis_parameters,
)
from toop_engine_grid_helpers.powsybl.powsybl_helpers import (
    balance_grid,
    extract_single_branch_loadflow_result,
    extract_single_injection_loadflow_result,
    load_powsybl_from_fs,
)
from toop_engine_interfaces.loadflow_result_filter import LoadflowResultFilter
from toop_engine_interfaces.loadflow_results_polars import LoadflowResultsPolars
from toop_engine_interfaces.nminus1_definition import Contingency, Nminus1Definition
from toop_engine_interfaces.stored_action_set import ActionSet

logger = structlog.get_logger(__name__)


def count_connected_components(net: Network) -> int:
    """Count connected components in a powsybl network.

    Parameters
    ----------
    net : Network
        The powsybl network to analyze

    Returns
    -------
    int
        The number of connected components in the network
    """
    buses = net.get_buses(attributes=["connected_component"])
    if buses.empty:
        return 0
    return int(buses["connected_component"].nunique())


def get_islanding_contingency_ids(net: Network, nminus1_definition: Nminus1Definition) -> set[str]:
    """Return single-outage contingency ids that increase the number of connected components.

    Parameters
    ----------
    net : Network
        The powsybl network to analyze, should be the base grid without any topology applied
    nminus1_definition : Nminus1Definition
        The N-1 definition containing the contingencies to analyze

    Returns
    -------
    set[str]
        The set of contingency ids that lead to islanding in the network.
    """
    base_connected_components = count_connected_components(net)
    branches = net.get_branches(attributes=["connected1", "connected2"])
    islanding_contingency_ids: set[str] = set()

    for contingency in nminus1_definition.contingencies:
        if contingency.is_basecase() or not contingency.is_single_outage():
            continue

        element = contingency.elements[0]
        if element.kind != "branch" or element.id not in branches.index:
            continue

        branch = branches.loc[element.id]
        if not bool(branch["connected1"] or branch["connected2"]):
            continue
        was_connected = net.disconnect(element.id)
        if count_connected_components(net) > base_connected_components:
            islanding_contingency_ids.add(contingency.id)
        if was_connected:
            net.connect(element.id)
    return islanding_contingency_ids


def _get_relevant_voltage_level_id(action_set: Optional[ActionSet]) -> Optional[str]:
    """Return a voltage level id of the relevant bus groups, to detect whether they are node-breaker or bus-branch.

    Parameters
    ----------
    action_set : Optional[ActionSet]
        The action set whose starting bus groups are checked.

    Returns
    -------
    Optional[str]
        The voltage level id of the first starting bus group, or None if there is no action set or it has no bus groups.
    """
    if action_set is None:
        return None

    for bus_groups in (action_set.starting_bus_groups, action_set.simplified_starting_bus_groups):
        if bus_groups:
            return _get_bus_group_voltage_level_id(bus_groups[0])
    return None


def apply_topology(net: Network, actions: list[int], action_set: ActionSet) -> AdditionalActionInfo | None:
    """Apply actions to a powsybl network

    On node-breaker grids, the actions are translated with the export, so the network gets exactly the switch changes
    that are exported for them.

    Parameters
    ----------
    net : Network
        The powsybl network to modify, will be modified in-place
    actions : list[int]
        A list of actions to apply to the network. This is a list of indices into the action set
        local_actions list.
    action_set : ActionSet
        The action set to use for the actions in the form of asset topologies

    Returns
    -------
    AdditionalActionInfo | None
        Additional information about the action, the applied NodeBreakerUpdate on node-breaker grids or a
        RealizedTopology on bus-branch grids. Returns None if no actions are provided.
    """
    if not len(actions):
        return None

    stations = [action_set.local_actions[action] for action in actions]
    relevant_voltage_level_id = stations[0].voltage_level_id if stations else None

    if is_node_breaker_grid(net, relevant_voltage_level_id):
        node_breaker_updates = get_node_breaker_updates_from_action_set(action_set=action_set, actions=actions)
        apply_node_breaker_updates(net, node_breaker_updates)
        return node_breaker_updates
    return apply_topology_bus_branch_bus_groups(net, stations)


def apply_topology_changes(
    net: Network,
    action_set: Optional[ActionSet],
    actions: list[int],
    disconnections: list[int],
    pst_setpoints: Optional[list[int]] = None,
) -> AdditionalActionInfo | None:
    """Apply a topology given in action set terms to a powsybl network.

    On node-breaker grids, the whole topology is translated with the export into one node-breaker update and applied, so
    the network holds exactly the exported switch and PST changes. If the export cannot represent a local action or a
    disconnection as switch changes, it raises, so the topology is not validated as a different one. Bus-branch grids keep
    realizing the bus groups, removing disconnected branches and setting the PST taps directly.

    Parameters
    ----------
    net : Network
        The powsybl network to modify. Will be modified in-place.
    action_set : Optional[ActionSet]
        The action set the indices refer to. Only needed if a change is requested.
    actions : list[int]
        Indices into the action set local_actions list.
    disconnections : list[int]
        Indices into the action set disconnectable_branches list.
    pst_setpoints : Optional[list[int]]
        Absolute PST taps in the order of the action set pst_ranges. If None or empty, the PST taps are not changed.

    Returns
    -------
    AdditionalActionInfo | None
        The applied NodeBreakerUpdate on node-breaker grids, the RealizedTopology of the actions on bus-branch grids, or
        None if nothing was requested or a bus-branch topology has no actions.
    """
    if not len(actions) and not len(disconnections) and not pst_setpoints:
        return None
    assert action_set is not None, "Action set must be stored before applying topology changes"

    if is_node_breaker_grid(net, _get_relevant_voltage_level_id(action_set)):
        node_breaker_updates = get_node_breaker_updates_from_action_set(
            action_set=action_set,
            actions=actions,
            disconnections=disconnections,
            pst_setpoints=pst_setpoints,
        )
        apply_node_breaker_updates(net, node_breaker_updates)
        return node_breaker_updates

    additional_info = apply_topology(net, actions, action_set)
    if len(disconnections):
        apply_disconnections(net, disconnections, action_set)
    if pst_setpoints:
        apply_pst_setpoints(net, pst_setpoints, action_set)
    return additional_info


def apply_disconnections(net: Network, disconnections: list[int], action_set: ActionSet) -> None:
    """Apply static disconnections to a powsybl network.

    Works by removing the elements from the network.

    Parameters
    ----------
    net : Network
        The powsybl network to modify. Will be modified in-place.
    disconnections : list[int]
        A list of disconnections to apply to the network. This is a list of indices into the action set
        disconnectable_branches list.
    action_set : ActionSet
        The action set to use for the disconnections

    Raises
    ------
    RuntimeError
        If an element could not be disconnected


    """
    for disconnection in disconnections:
        assert disconnection < len(action_set.disconnectable_branches), "Disconnection index out of range"
        elem = action_set.disconnectable_branches[disconnection]
        if not net.disconnect(elem.id):
            logger.warning(f"Failed to disconnect element {elem.id} of type {elem.kind} at index {disconnection}")


def apply_pst_setpoints(net: Network, pst_setpoints: list[int], action_set: ActionSet) -> None:
    """Apply phase shift tap setpoints to a powsybl network.

    Works by setting the tap position of the controllable PSTs in the network to the given setpoints.

    Parameters
    ----------
    net : Network
        The powsybl network to modify. Will be modified in-place.
    pst_setpoints : list[int]
        The list of phase shift tap setpoints to be applied.
        The shape should be (n_controllable_psts,) and these are
        assumed to correspond to the range of PSTs in the grid.
    action_set : ActionSet
        The action set to use for the controllable PSTs
    """
    pst_indices = [pst.id for pst in action_set.pst_ranges]
    assert len(pst_setpoints) == len(pst_indices), (
        "Number of PST setpoints must match number of controllable PSTs, "
        f"got {pst_setpoints} setpoints for {pst_indices} PSTs"
    )
    net.update_phase_tap_changers(
        id=pst_indices,
        tap=list(pst_setpoints),
    )


def compute_cross_coupler_flows(
    net: Network,
    actions: list[int],
    action_set: ActionSet,
    lf_params: pypowsybl.loadflow.Parameters,
    method: Literal["ac", "dc"] = "dc",
) -> tuple[
    Float[np.ndarray, " n_splits"],
    Float[np.ndarray, " n_splits"],
    Bool[np.ndarray, " n_splits"],
]:
    """Compute the cross-coupler flows in DC or AC.

    Parameters
    ----------
    net : Network
        The powsybl network to compute the cross-coupler flows for, without any topology applied.
    actions : list[int]
        The list of split substations represented by their action index of length n_splits. The order matters in this case,
        as the return values will be in the same order when opening one switch after the other.
    action_set : ActionSet
        The action set to use for the actions in the form of asset topologies
    lf_params: pypowsybl.loadflow.Parameters,
        Loadflow parameters to use for the computation
    method : Literal["ac", "dc"], optional
        Whether to compute the AC or DC power flow, by default "dc"

    Returns
    -------
    Float[np.ndarray, " n_splits"]
        The absolute N-0 active power flow on the cross-coupler branches, in MW
    Float[np.ndarray, " n_splits"]
        The absolute N-0 reactive power flow on the cross-coupler branches, in MVar. Will be all
        zero for DC power flow.
    Bool[np.ndarray, " n_splits"]
        Whether the power flow was successful for each split
    """
    net = deepcopy(net)
    active_power = []
    reactive_power = []
    success = []

    for split in actions:
        if method == "ac":
            res = pypowsybl.loadflow.run_ac(net, lf_params)
        else:
            res = pypowsybl.loadflow.run_dc(net, lf_params)
        if res[0].status != pypowsybl.loadflow.ComponentStatus.CONVERGED:
            active_power.append(np.nan)
            reactive_power.append(np.nan)
            success.append(False)
            continue

        station = action_set.local_actions[split]
        # Find the two sides of the split
        components = electrical_components(station, min_num_assets=2)
        assert len(components) == 2, "The split station must have exactly two sides"
        busbars_a = list(components[0])

        branch_res = net.get_branches(attributes=["p1", "q1", "p2", "q2"])
        injection_res = net.get_injections(attributes=["p", "q"])

        p_sum = 0.0
        q_sum = 0.0
        for index, asset_connection in enumerate(station.branch_connections):
            if station.branch_switching_table[busbars_a, index].any():
                branch_end = asset_connection.branch_end
                if branch_end is None:
                    raise ValueError("Branch end is None")
                from_end = branch_end in ("from", "hv")
                p, q = extract_single_branch_loadflow_result(branch_res, asset_connection.asset.grid_model_id, from_end)
                p_sum += p
                q_sum += q

        for index, asset_connection in enumerate(station.injection_connections):
            if station.injection_switching_table[busbars_a, index].any():
                p, q = extract_single_injection_loadflow_result(
                    injection_res,
                    asset_connection.asset.grid_model_id,
                )
                p_sum += p
                q_sum += q

        active_power.append(p_sum)
        reactive_power.append(q_sum)
        success.append(True)

        _ = apply_topology(net, [split], action_set)

    return np.array(active_power, dtype=float), np.array(reactive_power, dtype=float), np.array(success, dtype=bool)


class PowsyblRunner(AbstractLoadflowRunner):
    """A runner for powsybl based networks which implements the AbstractLoadflowRunner interface.

    It can run in parallel using ray's remote mechanic.
    """

    def __init__(
        self,
        n_processes: int = 1,
        batch_size: Optional[int] = None,
        lf_params: pypowsybl.loadflow.Parameters | None = None,
        result_filter: Optional[LoadflowResultFilter] = None,
        use_limit_violations: bool = False,
        dc_solver_propagation: bool = False,
    ) -> None:
        """Initialize the runner

        The runner owns the security analysis parameters of its loadflows: they are built here once from the loadflow
        parameters and the number of processes, see ``security_analysis_params``.

        Parameters
        ----------
        n_processes : int, optional
            The number of processes to use for parallel computation, by default 1
        batch_size : Optional[int], optional
            The batch size to use for parallel computation, by default None (auto-determined)
        lf_params: Optional[pypowsybl.loadflow.Parameters], optional
            Loadflow parameters to use for the computation. If None, default parameters are used.
        result_filter: Optional[LoadflowResultFilter], optional
            Policy for dropping result rows that carry no decision value, applied to every full N-1 loadflow this runner
            runs. By default None, which keeps every row. Deliberately not applied to :meth:`run_dc_n_0`, whose whole
            output is the N-0 reference. With ``use_limit_violations``, the N-1 loadflows only use
            ``branch_filters.loading_above``, as the current limit reduction of the limit violation table.
        use_limit_violations : bool, optional
            Whether the N-1 loadflows, AC and DC, read the limit violation table of powsybl instead of monitoring the
            elements for every contingency, see run_contingency_analysis_powsybl_violation_table. By default False.
            The contingencies are then only known by the branches beyond a limit, so a caller that reads the full
            N-1 flows, like validate_loadflow_results, has to use a runner without it. :meth:`run_dc_n_0` is not
            affected, the base case is fully monitored either way.
        dc_solver_propagation : bool, optional
            Whether the busbar contingencies are propagated like the DC solver models busbar outages instead of by
            powsybl, see propagate_busbar_contingencies. By default False, powsybl isolates every contingency with its
            contingency propagation. The AC optimizer sets it from its ``contingency_propagation`` parameter, and it is
            used to compare powsybl with the DC solver, e.g. validate_loadflow_results:
            the contingencies are then propagated after the topology changes of every loadflow, and the contingency
            propagation of powsybl is switched off.
        """
        self.n_processes = n_processes
        self.use_limit_violations = use_limit_violations
        self.dc_solver_propagation = dc_solver_propagation
        self.batch_size = batch_size
        self.result_filter = LoadflowResultFilter() if result_filter is None else result_filter

        self.net = None
        self.action_set: Optional[ActionSet] = None
        self.nminus1_definition: Optional[Nminus1Definition] = None
        self.branch_limit_cache: Optional[PowsyblBranchLimitCache] = None
        self.last_action_info: Optional[AdditionalActionInfo] = None
        self.variant_id = "InitialState"
        self._variant_counter = 0
        if lf_params is None:
            lf_params = get_cgmes_distributed_slack_parameters()
        self.lf_params = deepcopy(lf_params)
        self.security_analysis_params = get_default_security_analysis_parameters(self.lf_params)
        self.security_analysis_params.provider_parameters = {
            **self.security_analysis_params.provider_parameters,
            "threadCount": str(n_processes),
        }
        if dc_solver_propagation:
            self.security_analysis_params.provider_parameters[CONTINGENCY_PROPAGATION] = "false"

    def _refresh_branch_limit_cache(self) -> Optional[PowsyblBranchLimitCache]:
        """Build or clear the cached branch-limit translation for the runner's current state.

        Returns
        -------
        Optional[PowsyblBranchLimitCache]
            The cached branch-limit preparation for the current base grid and N-1 definition,
            or None if the runner does not have enough state yet.
        """
        if self.net is None or self.nminus1_definition is None:
            self.branch_limit_cache = None
            return None

        monitored_branches = [
            element.id for element in self.nminus1_definition.monitored_elements if element.kind == "branch"
        ]

        if self.branch_limit_cache is not None:
            current_limit_fingerprint = fingerprint_current_limits_for_powsybl(
                get_current_branch_limits_for_powsybl(self.net)
            )
            if self.branch_limit_cache.matches(
                monitored_branches=monitored_branches,
                chosen_limit="permanent_limit",
                current_limit_fingerprint=current_limit_fingerprint,
            ):
                return self.branch_limit_cache

        self.branch_limit_cache = build_branch_limit_cache(self.net, monitored_branches=monitored_branches)
        return self.branch_limit_cache

    def _next_temporary_variant_id(self) -> str:
        """Return a unique temporary variant id for an isolated runner invocation.

        Returns
        -------
        str
            A unique temporary variant id that can be used for cloning the base variant
            and applying topology changes in-place.
        """
        self._variant_counter += 1
        return f"{self.variant_id}_runner_tmp_{self._variant_counter}"

    @contextmanager
    def temp_grid(self) -> Iterator[Network]:
        """Yield the base grid with a temporary working variant selected.

        For node-breaker grids, this will clone the base variant and set the clone as the working variant,
        then remove the clone after use.
        For other grids, this will yield a deepcopy of the base grid,
        since only switches and state changes are working with variants.

        Returns
        -------
        Iterator[Network]
            An iterator yielding a powsybl network with the base grid topology,
            which can be modified in-place without affecting the base grid.
            The changes will be discarded after use.
        """
        assert self.net is not None, "Base grid must be loaded before using temporary variants"
        if is_node_breaker_grid(self.net, relevant_voltage_level_id=_get_relevant_voltage_level_id(self.action_set)):
            temporary_variant_id = self._next_temporary_variant_id()
            self.net.clone_variant(self.variant_id, temporary_variant_id)
            self.net.set_working_variant(temporary_variant_id)
            try:
                yield self.net
            finally:
                self.net.remove_variant(temporary_variant_id)
                self.net.set_working_variant(self.variant_id)
        else:
            # For bus-branch grids, we can just deepcopy the network, as the topology application is not in-place
            net_copy = deepcopy(self.net)
            try:
                yield net_copy
            finally:
                del net_copy

    def _apply_requested_changes(
        self,
        net: Network,
        actions: list[int],
        disconnections: list[int],
        pst_setpoints: Optional[list[int]] = None,
    ) -> None:
        """Apply runner-requested changes to a working network in-place.

        Parameters
        ----------
        net : Network
            The powsybl network to apply the changes to. This is a working copy of the base grid,
            so changes will be applied in-place.
        actions : list[int]
            The list of actions to be applied. This is a list of indices into the action set local_actions list.
        disconnections : list[int]
            The list of disconnections to be applied. This is a list of indices
            into the action set disconnectable_branches list.
        pst_setpoints : Optional[list[int]]
            The list of phase shift tap setpoints to be applied. The shape should be (n
            _controllable_psts,) and these are assumed to correspond to the range of PSTs in the grid.
            If None, no tap changes will be applied.

        Returns
        -------
        None
        """
        self.last_action_info = apply_topology_changes(net, self.action_set, actions, disconnections, pst_setpoints)

    def build_topology_network(
        self,
        actions: list[int],
        disconnections: list[int],
        pst_setpoints: Optional[list[int]] = None,
    ) -> Network:
        """Build a fresh network copy with the requested topology applied."""
        assert self.net is not None, "Base grid must be loaded before building a topology network"
        net = deepcopy(self.net)
        _ = apply_topology_changes(net, self.action_set, actions, disconnections, pst_setpoints)
        return net

    @overrides
    def load_base_grid_fs(self, filesystem: AbstractFileSystem, grid_path: Path) -> None:
        """Load the base grid into the loadflow runner, loading from a file system.

        Parameters
        ----------
        filesystem : AbstractFileSystem
            The file system to use to load the grid.
        grid_path : Path
            The path to the grid file
        """
        self.replace_grid(load_powsybl_from_fs(filesystem=filesystem, file_path=grid_path))

    @overrides
    def load_base_grid(self, grid_path: Path) -> None:
        """Load the base grid into the loadflow runner.

        Parameters
        ----------
        grid_path : Path
            The path to the grid file
        """
        self.load_base_grid_fs(LocalFileSystem(), grid_path)

    def replace_grid(self, net: Network) -> None:
        """Apply a base grid to the runner, if you don't want to load it from a file

        Parameters
        ----------
        net : Network
            The powsybl network to use as the base grid
        """
        self.net = net
        self.branch_limit_cache = None
        _ = self._refresh_branch_limit_cache()

    @overrides
    def store_nminus1_definition(self, nminus1_definition: Nminus1Definition) -> None:
        """Store the N-1 definition in the runner."""
        self.nminus1_definition = nminus1_definition
        _ = self._refresh_branch_limit_cache()

    @overrides
    def get_nminus1_definition(self) -> Nminus1Definition:
        """Get the N-1 definition from the runner.

        Returns
        -------
        Nminus1Definition
            The N-1 definition stored in the runner.
        """
        assert self.nminus1_definition is not None, "N-1 definition must be set before getting it"
        return self.nminus1_definition

    @overrides
    def store_action_set(self, action_set: ActionSet) -> None:
        """Store the action set in the runner"""
        self.action_set = action_set

    @overrides
    def run_dc_n_0(
        self, actions: list[int], disconnections: list[int], pst_setpoints: Optional[list[int]] = None
    ) -> LoadflowResultsPolars:
        """Run a single N-0 analysis.

        Note: Currently this does not support multi-timesteps

        Parameters
        ----------
        actions : list[int]
            The list of actions to be applied. This is a list of indices into the action set local_actions list.
        disconnections : list[int]
            The list of disconnections to be applied. This is a list of indices into the action set
            disconnectable_branches list.
        pst_setpoints : Optional[list[int]]
            The list of phase shift tap setpoints to be applied. The shape should be (n_controllable_psts,)
            and these are assumed to correspond to the range of PSTs in the grid. If None, no tap changes will be applied.

        Returns
        -------
        LoadflowResultsPolars
            The loadflow results with exactly one case, the BASECASE only.
        """
        assert self.net is not None, "Base grid must be loaded before running loadflow"

        # Run a "N-1" loadflow with only the BASECASE outage
        nminus1_definition = self.nminus1_definition.model_copy(
            update={"contingencies": [Contingency(elements=[], id="BASECASE")]}
        )
        with self.temp_grid() as net:
            self._apply_requested_changes(net, actions, disconnections, pst_setpoints)
            balance_grid(net, "dc", self.lf_params)
            return run_contingency_analysis_powsybl(
                net=net,
                n_minus_1_definition=nminus1_definition,
                job_id="",
                timestep=0,
                method="dc",
                polars=True,
                security_analysis_params=self.security_analysis_params,
                branch_limit_cache=self.branch_limit_cache,
            )

    @overrides
    def run_dc_loadflow(
        self, actions: list[int], disconnections: list[int], pst_setpoints: Optional[list[int]] = None
    ) -> LoadflowResultsPolars:
        """Run the DC loadflow on the grid.

        Implements run_dc_loadflow from the abstract_runner interface

        Note that this will currently always return n_timesteps=1, as multi-timesteps haven't been
        implemented yet

        Parameters
        ----------
        actions : list[int]
            The list of actions to be applied. This is a list of indices into the action set local_actions list.
        disconnections : list[int]
            The list of disconnections to be applied. This is a list of indices into the action set
            disconnectable_branches list.
        pst_setpoints : Optional[list[int]]
            The list of phase shift tap setpoints to be applied. The shape should be (n_controllable_psts,)
            and these are assumed to correspond to the range of PSTs in the grid

        Returns
        -------
        LoadflowResultsPolars
            The loadflow results with a full N-1 analysis.
        """
        return self.run_loadflow_single_timestep(actions, disconnections, pst_setpoints, method="dc")

    @overrides
    def run_ac_loadflow(
        self, actions: list[int], disconnections: list[int], pst_setpoints: Optional[list[int]] = None
    ) -> LoadflowResultsPolars:
        """Run the AC loadflow on the grid.

        Implements run_ac_loadflow from the abstract runner interface.

        Note that this will currently always return n_timesteps=1, as multi-timesteps haven't been
        implemented yet

        Parameters
        ----------
        actions : list[int]
            The list of actions to be applied. This is a list of indices into the action set local_actions list.
        disconnections : list[int]
            The list of disconnections to be applied. This is a list of indices into the action set
            disconnectable_branches list.
        pst_setpoints : Optional[list[int]]
            The list of phase shift tap setpoints to be applied. The shape should be (n_controllable_psts,)
            and these are assumed to correspond to the range of PSTs in the grid

        Returns
        -------
        LoadflowResultsPolars
            The loadflow results with a full N-1 analysis.
        """
        return self.run_loadflow_single_timestep(actions, disconnections, pst_setpoints, method="ac")

    def run_loadflow_single_timestep(
        self,
        actions: list[int],
        disconnections: list[int],
        pst_setpoints: Optional[list[int]] = None,
        method: Literal["ac", "dc"] = "dc",
    ) -> LoadflowResultsPolars:
        """Run the loadflow for a single timestep with either ac or dc method.

        Parameters
        ----------
        actions : list[int]
            The list of actions to be applied. This is a list of indices into the action set local_actions list.
        disconnections : list[int]
            The list of disconnections to be applied. This is a list of indices into the action set
            disconnectable_branches list.
        pst_setpoints : Optional[list[int]]
            The list of phase shift tap setpoints to be applied. The shape should be (n_controllable_psts,)
            and these are assumed to correspond to the range of PSTs in the grid
        method : Literal["ac", "dc"], optional
            The method to use for the loadflow, by default "dc"

        Returns
        -------
        LoadflowResultsPolars
            The results of the loadflow computation. With ``use_limit_violations``, the contingencies are in the
            limit violation tables only.
        """
        assert self.net is not None, "Base grid must be loaded before running loadflow"
        with self.temp_grid() as net:
            self._apply_requested_changes(net, actions, disconnections, pst_setpoints)
            # Both runners balance the working copy after the topology changes, so they start from the same N-0. The DC
            # solver distributes the slack in N-0 only and leaves the lost injection of a contingency to the slack bus,
            # so the DC contingencies then run without a distributed slack.
            balance_grid(net, method, self.lf_params)
            nminus1_definition = self.nminus1_definition
            if self.dc_solver_propagation:
                # The propagation depends on the switch states, so it follows the topology of this loadflow
                nminus1_definition = propagate_busbar_contingencies(nminus1_definition, net)
            if self.use_limit_violations:
                loading_above = self.result_filter.branch_filters.loading_above
                security_analysis_params = self.security_analysis_params
                if method == "dc":
                    security_analysis_params = deepcopy(security_analysis_params)
                    security_analysis_params.load_flow_parameters.distributed_slack = False
                return run_contingency_analysis_powsybl_violation_table(
                    net=net,
                    n_minus_1_definition=nminus1_definition,
                    job_id="",
                    timestep=0,
                    security_analysis_params=security_analysis_params,
                    # A branch side is reported if its loading is above the reduction, like the filter keeps it
                    current_limit_reduction=1.0 if loading_above is None else loading_above,
                    method=method,
                    polars=True,
                    batch_size=self.batch_size,
                    branch_limit_cache=self.branch_limit_cache,
                )
            return run_contingency_analysis_powsybl(
                net=net,
                n_minus_1_definition=nminus1_definition,
                job_id="",
                timestep=0,
                method=method,
                polars=True,
                security_analysis_params=self.security_analysis_params,
                branch_limit_cache=self.branch_limit_cache,
                result_filter=self.result_filter,
                batch_size=self.batch_size,
            )

    @overrides
    def get_last_action_info(self) -> Optional[AdditionalActionInfo]:
        """Get the additional action info from the last run.

        Returns
        -------
        Optional[AdditionalActionInfo]
            The additional action info, which is the applied NodeBreakerUpdate on node-breaker grids or a
            RealizedTopology on bus-branch grids. If no action was run yet, None is returned.
        """
        return self.last_action_info
