# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""High-level node-breaker update export entrypoints.

The main function to use is ``get_node_breaker_updates_from_action_set``, which translates a topology in stored action set
terms to the switch and PST changes of a node-breaker update, with the local action, disconnection or PST setpoint each
change comes from. It merges the updates of the local actions, the disconnections and the PST setpoints, which can also
be produced on their own.
"""

import numpy as np
import pandas as pd
import pandera.typing as pat
import structlog
from toop_engine_dc_solver.export.disconnection_switch_updates import (
    get_changing_switches_from_disconnections,
)
from toop_engine_dc_solver.export.station_switch_updates import (
    get_changing_switches_from_changed_bus_groups,
)
from toop_engine_interfaces.asset_topology.simplified_runtime_topology import SimplifiedBusGroup
from toop_engine_interfaces.interface_helpers import get_empty_dataframe_from_model
from toop_engine_interfaces.nminus1_definition import GridElement
from toop_engine_interfaces.node_breaker_update import (
    AnnotatedPSTUpdateSchema,
    AnnotatedSwitchUpdateSchema,
    ChangeOrigin,
    NodeBreakerUpdate,
    NodeBreakerUpdateMetadataSchema,
    merge_node_breaker_updates,
)
from toop_engine_interfaces.stored_action_set import ActionSet

logger = structlog.get_logger(__name__)


def _get_changed_bus_groups_from_action_indices(
    action_set: ActionSet,
    actions: list[int],
) -> list[SimplifiedBusGroup]:
    """Resolve action indices to concrete changed bus groups.

    Parameters
    ----------
    action_set : ActionSet
        Stored action set containing local actions.
    actions : list[int]
        Requested indices into ``action_set.local_actions``.

    Returns
    -------
    list[SimplifiedBusGroup]
        Concrete changed bus groups corresponding to ``actions``.

    Raises
    ------
    ValueError
        If any action index is negative or beyond the available range, or two actions change the same bus group, so
        the topology would describe two states of one station.
    """
    changed_bus_groups: list[SimplifiedBusGroup] = []
    action_by_bus_group: dict[str, int] = {}
    for action_index in actions:
        if action_index < 0 or action_index >= len(action_set.local_actions):
            raise ValueError(f"Action index {action_index} is out of bounds for the action set")
        changed_bus_group = action_set.local_actions[action_index]
        if changed_bus_group.bus_group_id in action_by_bus_group:
            raise ValueError(
                f"Local actions {action_by_bus_group[changed_bus_group.bus_group_id]} and {action_index} both change "
                f"bus group {changed_bus_group.bus_group_id}, a topology can only change a bus group once"
            )
        action_by_bus_group[changed_bus_group.bus_group_id] = action_index
        changed_bus_groups.append(changed_bus_group)
    return changed_bus_groups


def _get_disconnections_from_indices(
    action_set: ActionSet,
    disconnections: list[int] | None,
) -> list[GridElement]:
    """Resolve disconnection indices to concrete grid elements.

    Parameters
    ----------
    action_set : ActionSet
        Stored action set containing disconnectable branches.
    disconnections : list[int] | None
        Requested indices into ``action_set.disconnectable_branches``.

    Returns
    -------
    list[GridElement]
        Concrete disconnected branches corresponding to ``disconnections``.

    Raises
    ------
    ValueError
        If any disconnection index is negative or beyond the available range.
    """
    disconnected_branches: list[GridElement] = []
    for disconnection_index in [] if disconnections is None else disconnections:
        if disconnection_index < 0 or disconnection_index >= len(action_set.disconnectable_branches):
            raise ValueError(f"Disconnection index {disconnection_index} is out of bounds for the action set")
        disconnected_branches.append(action_set.disconnectable_branches[disconnection_index])
    return disconnected_branches


def _get_metadata(
    origin: ChangeOrigin,
    action_set_indices: list[int],
    station_names: list[str | None] | None = None,
    voltage_levels: list[float | None] | None = None,
) -> pat.DataFrame[NodeBreakerUpdateMetadataSchema]:
    """Get one metadata row per action set index, with the metadata index counting the rows from 0.

    Parameters
    ----------
    origin : ChangeOrigin
        The origin of all rows.
    action_set_indices : list[int]
        The index into the action set list of the origin, one per row.
    station_names : list[str | None] | None, optional
        The station name of each row, None if no row has a station.
    voltage_levels : list[float | None] | None, optional
        The voltage level of each row, None if no row has a station.

    Returns
    -------
    pat.DataFrame[NodeBreakerUpdateMetadataSchema]
        The metadata rows.
    """
    n_rows = len(action_set_indices)
    return pd.DataFrame(
        {
            "metadata_index": np.arange(n_rows, dtype=np.int64),
            "origin": pd.Series([origin.value] * n_rows, dtype=object),
            "action_set_index": pd.array(action_set_indices, dtype="Int64"),
            "station_name": pd.Series(station_names or [None] * n_rows, dtype=object),
            "voltage_level": pd.Series(voltage_levels or [None] * n_rows, dtype=float),
        }
    )


def _concat_switch_updates(switch_updates: list[pd.DataFrame]) -> pat.DataFrame[AnnotatedSwitchUpdateSchema]:
    """Concatenate annotated switch updates, keeping the schema dtypes also when there are none."""
    if not switch_updates:
        return get_empty_dataframe_from_model(AnnotatedSwitchUpdateSchema)
    return pd.concat(switch_updates, ignore_index=True).astype(
        {"grid_model_id": str, "open": bool, "role": str, "metadata_index": int}
    )


def get_node_breaker_updates_from_local_actions(action_set: ActionSet, actions: list[int]) -> NodeBreakerUpdate:
    """Get the switch changes of the local actions of a topology.

    Each local action gets a metadata row with the name and voltage level of its station.

    Parameters
    ----------
    action_set : ActionSet
        Stored action set containing the simplified starting bus groups and the local actions.
    actions : list[int]
        Indices into ``action_set.local_actions``.

    Returns
    -------
    NodeBreakerUpdate
        The switch changes of the local actions, each pointing to the metadata row of its action.

    Raises
    ------
    ValueError
        If an action index is out of bounds, two actions change the same bus group, or a local action changes no
        switch.
    """
    changed_bus_groups = _get_changed_bus_groups_from_action_indices(action_set=action_set, actions=actions)
    switch_updates = [
        get_changing_switches_from_changed_bus_groups(
            changed_bus_groups=[changed_bus_group],
            starting_bus_groups=action_set.simplified_starting_bus_groups,
        ).assign(metadata_index=metadata_index)
        for metadata_index, changed_bus_group in enumerate(changed_bus_groups)
    ]
    return NodeBreakerUpdate(
        switch_updates=_concat_switch_updates(switch_updates),
        pst_updates=get_empty_dataframe_from_model(AnnotatedPSTUpdateSchema),
        metadata=_get_metadata(
            origin=ChangeOrigin.LOCAL_ACTION,
            action_set_indices=actions,
            station_names=[bus_group.name for bus_group in changed_bus_groups],
            voltage_levels=[bus_group.voltage_level for bus_group in changed_bus_groups],
        ),
    )


def get_node_breaker_updates_from_disconnections(action_set: ActionSet, disconnections: list[int]) -> NodeBreakerUpdate:
    """Get the switch changes of the disconnections of a topology.

    A disconnection opens the breaker in the asset bay of each end of the branch. Its metadata row has no station,
    because a branch connects two stations.

    Parameters
    ----------
    action_set : ActionSet
        Stored action set containing the starting bus groups and the disconnectable branches.
    disconnections : list[int]
        Indices into ``action_set.disconnectable_branches``.

    Returns
    -------
    NodeBreakerUpdate
        The opened breakers, each pointing to the metadata row of its disconnection.

    Raises
    ------
    ValueError
        If a disconnection index is out of bounds or neither end of a disconnected branch has a breaker in an asset bay.
    """
    disconnected_branches = _get_disconnections_from_indices(action_set=action_set, disconnections=disconnections)
    switch_updates = [
        get_changing_switches_from_disconnections(
            starting_bus_groups=action_set.starting_bus_groups,
            disconnections=[branch],
        ).assign(metadata_index=metadata_index)
        for metadata_index, branch in enumerate(disconnected_branches)
    ]
    return NodeBreakerUpdate(
        switch_updates=_concat_switch_updates(switch_updates),
        pst_updates=get_empty_dataframe_from_model(AnnotatedPSTUpdateSchema),
        metadata=_get_metadata(origin=ChangeOrigin.DISCONNECTION, action_set_indices=disconnections),
    )


def get_node_breaker_updates_from_pst_setpoints(
    action_set: ActionSet,
    pst_setpoints: list[int] | None,
) -> NodeBreakerUpdate:
    """Get the PST taps of the PST setpoints of a topology.

    Only the PSTs whose setpoint differs from their starting tap are changed. Each of them gets a metadata row with its
    index in ``action_set.pst_ranges``.

    Parameters
    ----------
    action_set : ActionSet
        Stored action set containing the controllable PSTs.
    pst_setpoints : list[int] | None
        Absolute tap positions in ``action_set.pst_ranges`` order, as stored in a topology. If None or empty, the PST
        taps are not part of the topology and the update is empty.

    Returns
    -------
    NodeBreakerUpdate
        One PST update per controllable PST whose tap changes, with the tap its phase tap changer is set to, and no
        switch changes. Empty if every PST keeps its starting tap.

    Raises
    ------
    ValueError
        If the number of setpoints differs from the number of controllable PSTs, or a setpoint is outside the tap range
        of its PST.
    """
    pst_setpoints = pst_setpoints or []
    if pst_setpoints and len(pst_setpoints) != len(action_set.pst_ranges):
        raise ValueError(
            "Number of PST setpoints must match number of controllable PSTs, "
            f"got {pst_setpoints} setpoints for {[pst.id for pst in action_set.pst_ranges]} PSTs"
        )
    for pst_range, pst_setpoint in zip(action_set.pst_ranges, pst_setpoints, strict=False):
        if not pst_range.low_tap <= pst_setpoint <= pst_range.high_tap:
            raise ValueError(
                f"PST setpoint out of tap range: {pst_setpoint} for {pst_range.id}, "
                f"expected between {pst_range.low_tap} and {pst_range.high_tap}"
            )

    # A PST that keeps its starting tap does not change the grid, so it is left out of the update
    pst_indices = [
        index
        for index, (pst_range, pst_setpoint) in enumerate(zip(action_set.pst_ranges, pst_setpoints, strict=False))
        if pst_setpoint != pst_range.starting_tap
    ]
    return NodeBreakerUpdate(
        switch_updates=get_empty_dataframe_from_model(AnnotatedSwitchUpdateSchema),
        pst_updates=pd.DataFrame(
            {
                "grid_model_id": pd.Series([action_set.pst_ranges[index].id for index in pst_indices], dtype=object),
                "tap": pd.Series([pst_setpoints[index] for index in pst_indices], dtype=int),
                "metadata_index": pd.Series(range(len(pst_indices)), dtype=int),
            }
        ),
        metadata=_get_metadata(origin=ChangeOrigin.PST_SETPOINT, action_set_indices=pst_indices),
    )


def get_node_breaker_updates_from_action_set(
    action_set: ActionSet,
    actions: list[int],
    disconnections: list[int] | None = None,
    pst_setpoints: list[int] | None = None,
) -> NodeBreakerUpdate:
    """Get the node-breaker update of a topology given in stored ActionSet terms.

    The updates of the local actions, the disconnections and the PST setpoints are merged in this order, so a
    disconnection decides the state of a switch that a local action also changes.

    Parameters
    ----------
    action_set : ActionSet
        Stored action set containing the starting bus groups, local actions, disconnectable branches and controllable
        PSTs.
    actions : list[int]
        Indices into ``action_set.local_actions`` describing the selected bus-group actions.
    disconnections : list[int] | None, optional
        Indices into ``action_set.disconnectable_branches`` describing explicit branch disconnections.
    pst_setpoints : list[int] | None, optional
        Absolute PST tap positions in ``action_set.pst_ranges`` order. If None, the PST taps are not changed.

    Returns
    -------
    NodeBreakerUpdate
        The switch and PST tap changes that realize the topology. Each change points to the metadata row of the local
        action, disconnection or PST setpoint it comes from.

    Raises
    ------
    ValueError
        If an action or disconnection index is out of bounds, two actions change the same bus group, a local action
        changes no switch, neither end of a disconnected branch has a breaker in an asset bay, or the PST setpoints do
        not fit the controllable PSTs.
    """
    local_action_updates = get_node_breaker_updates_from_local_actions(action_set=action_set, actions=actions)
    disconnection_updates = get_node_breaker_updates_from_disconnections(
        action_set=action_set, disconnections=disconnections or []
    )
    overlapping_switch_ids = sorted(
        set(local_action_updates.switch_updates["grid_model_id"]).intersection(
            disconnection_updates.switch_updates["grid_model_id"]
        )
    )
    if overlapping_switch_ids:
        logger.warning(
            "Action and disconnection switch updates overlap. Disconnection updates take precedence.",
            overlapping_switch_ids=overlapping_switch_ids,
        )
    return merge_node_breaker_updates(
        [
            local_action_updates,
            disconnection_updates,
            get_node_breaker_updates_from_pst_setpoints(action_set=action_set, pst_setpoints=pst_setpoints),
        ]
    )
