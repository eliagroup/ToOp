# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Low-level node-breaker update of a topology.

A topology found by the optimizer is stored in action-set terms (action indices, disconnections and PST setpoints, see
``stored_action_set``). A node-breaker update is the same topology as raw grid changes: the switches that change their
open state and the PSTs that are set to a tap. It can be applied to a node-breaker grid without the action set, so it
can also describe a topology that is not in the action set, e.g. one that an operator edited by hand. Exports to other
tools, e.g. .dgs for PowerFactory or .json for OpenRAO, are built from it.

Every switch change names the role of its switch in the station, e.g. a busbar disconnector or a coupler breaker, so a
consumer can tell an asset moving to another busbar from a split or a disconnection without the action set.

Every change points to a row of the metadata table. The row says where the change comes from: a local action, a
disconnection or a PST setpoint of the action set, or a human. It can also describe the station, e.g. its name and
voltage level, for display in a UI. The metadata does not change what is applied to the grid.
"""

from enum import StrEnum

import pandas as pd
import pandera.pandas as pa
import pandera.typing as pat
from pydantic import BaseModel, model_validator
from toop_engine_interfaces.types import MetricType


class ChangeOrigin(StrEnum):
    """Where a change of a node-breaker update comes from.

    The members are strings, so they can be written to and compared with the origin column directly.
    """

    LOCAL_ACTION = "local_action"
    """The reassignment and coupler openings of a station, the action set index points into ``ActionSet.local_actions``."""

    DISCONNECTION = "disconnection"
    """A branch disconnection, the action set index points into ``ActionSet.disconnectable_branches``."""

    PST_SETPOINT = "pst_setpoint"
    """A PST tap, the action set index points into ``ActionSet.pst_ranges``."""

    HUMAN = "human"
    """A change that does not come from the action set, e.g. edited by an operator. It has no action set index."""


class SwitchRole(StrEnum):
    """What a switch does in its station: the bay it belongs to and where it sits in that bay.

    The asset roles are the fields ``busbar_disconnector_grid_model_id``, ``breaker_grid_model_id`` and
    ``asset_disconnector_grid_model_id`` of an ``AssetBay``. The coupler roles are the fields
    ``from_busbar_disconnector_ids`` and ``to_busbar_disconnector_ids``, ``coupler_breaker_ids`` and
    ``coupler_disconnector_ids`` of a ``CouplerBay``, and a ``BusbarCoupler`` itself is a coupler breaker or a coupler
    disconnector by its ``coupler_type``.

    The bay matters because only an asset busbar disconnector moves an asset to another busbar. A coupler busbar
    disconnector moves a coupler, which changes which busbars are coupled, like opening or closing the coupler. A
    breaker can open under load, a disconnector only when no current flows, e.g. after a breaker in the same path
    opened. A consumer that switches the grid needs this to order the switching.

    The members are strings, so they can be written to and compared with the role column directly.
    """

    ASSET_BUSBAR_DISCONNECTOR = "asset_busbar_disconnector"
    """Connects an asset bay to a busbar. Changing it moves the asset to another busbar."""

    ASSET_BREAKER = "asset_breaker"
    """The breaker of an asset bay. Opening it disconnects the asset."""

    ASSET_DISCONNECTOR = "asset_disconnector"
    """The disconnector between the breaker of an asset bay and its asset. Unlike the breaker, it cannot interrupt a
    current: it only isolates the asset visibly once the breaker is open. ToOp leaves it as found, but a human change
    may set it."""

    COUPLER_BUSBAR_DISCONNECTOR = "coupler_busbar_disconnector"
    """Connects a side of a coupler bay to a busbar. Changing it moves the coupler to another busbar. ToOp leaves it
    as found, but a human change may set it."""

    COUPLER_BREAKER = "coupler_breaker"
    """A switch between two busbars that can open under load: a ``BusbarCoupler`` of type breaker or load break
    switch, or one of the ``coupler_breaker_ids`` of a coupler bay. Opening it splits the busbars."""

    COUPLER_DISCONNECTOR = "coupler_disconnector"
    """A switch between two busbars that opens only without current: a ``BusbarCoupler`` of type disconnector or one
    of the ``coupler_disconnector_ids`` of a coupler bay. Opening it splits the busbars."""


class SwitchUpdateSchema(pa.DataFrameModel):
    """Schema for switch update dataframes."""

    grid_model_id: pat.Series[str] = pa.Field(nullable=True)
    """The grid_model_id of the switch that was changed."""

    open: pat.Series[bool] = pa.Field(nullable=True)
    """The value to be set for the switch, True for open, False for closed."""


class PSTUpdateSchema(pa.DataFrameModel):
    """Schema for PST update dataframes.

    A row sets the tap of the phase tap changer of a PST, a two-winding phase-shifting transformer.
    """

    grid_model_id: pat.Series[str] = pa.Field(unique=True)
    """The grid model id of the PST, at most one row per PST."""

    tap: pat.Series[int]
    """The tap to set, as the absolute tap position of the grid model.

    In contrast to the solver, where the taps of a PST always start at 0, this tap is within the low and high tap of the
    phase tap changer in the grid model."""


class NodeBreakerUpdateMetadataSchema(pa.DataFrameModel):
    """Schema for the metadata of the changes in a node-breaker update.

    A row describes a group of changes that belong together, e.g. all switch changes of one reassignment+split action.
    Several changes may point to the same row, and every row is referenced by at least one change. A switch or PST has
    at most one change, so it points to exactly one row.
    """

    metadata_index: pat.Series[int] = pa.Field(ge=0, unique=True)
    """The key that the changes point to."""

    origin: pat.Series[str] = pa.Field(isin=tuple(origin.value for origin in ChangeOrigin))
    """Where the changes come from, a ChangeOrigin."""

    action_set_index: pat.Series[pd.Int64Dtype] = pa.Field(nullable=True, ge=0)
    """The index into the list of the action set that the origin names, depending on ChangeOrigin.

    See ChangeOrigin on the details how this index is to be interpreted depending on the origin"""

    station_name: pat.Series[str] = pa.Field(nullable=True)
    """The name of the station that the changes are in, if known."""

    voltage_level: pat.Series[float] = pa.Field(nullable=True, coerce=True)
    """The nominal voltage of the station in kV, if known. A column without any known voltage is converted to float."""


class AnnotatedSwitchUpdateSchema(SwitchUpdateSchema):
    """Schema for switch updates that point to the metadata of each switch change.

    Every annotated switch update is also a valid SwitchUpdateSchema, so it can be applied and exported the same way.
    """

    grid_model_id: pat.Series[str] = pa.Field(unique=True)
    """The grid_model_id of the switch that is changed, at most one row per switch."""

    role: pat.Series[str] = pa.Field(isin=tuple(role.value for role in SwitchRole))
    """What the switch does in its station, a SwitchRole."""

    metadata_index: pat.Series[int] = pa.Field(ge=0)
    """The metadata row of this switch change."""


class AnnotatedPSTUpdateSchema(PSTUpdateSchema):
    """Schema for PST updates that point to the metadata of each PST change."""

    metadata_index: pat.Series[int] = pa.Field(ge=0)
    """The metadata row of this PST change."""


class NodeBreakerUpdate(BaseModel):
    """The switch changes and PST taps that realize a topology on a node-breaker grid, with their metadata."""

    switch_updates: pat.DataFrame[AnnotatedSwitchUpdateSchema]
    """Switches whose open state changes, from reassignments, coupler openings, disconnections and human changes."""

    pst_updates: pat.DataFrame[AnnotatedPSTUpdateSchema]
    """PSTs and the tap their phase tap changer is set to."""

    metadata: pat.DataFrame[NodeBreakerUpdateMetadataSchema]
    """Where the changes come from and, if known, the station they are in."""

    @model_validator(mode="after")
    def _check_metadata(self) -> "NodeBreakerUpdate":
        """Check that the metadata rows from the action set have an index into it and that changes and metadata match.

        Returns
        -------
        NodeBreakerUpdate
            The validated update.

        Raises
        ------
        ValueError
            If a metadata row from the action set has no action set index, a human one has one, a switch or PST
            change points to a metadata index that is not in the metadata, or a metadata row has no changes.
        """
        is_human = self.metadata["origin"] == ChangeOrigin.HUMAN
        if not (self.metadata["action_set_index"].isna() == is_human).all():
            raise ValueError("Metadata rows need an action_set_index exactly when their origin is from the action set")
        metadata_indices = set(self.metadata["metadata_index"].tolist())
        referenced_indices: set[int] = set()
        for name, changes in (("switch_updates", self.switch_updates), ("pst_updates", self.pst_updates)):
            change_indices = set(changes["metadata_index"].tolist())
            missing = sorted(change_indices - metadata_indices)
            if missing:
                raise ValueError(f"{name} point to metadata index {', '.join(map(str, missing))}, which is not in metadata")
            referenced_indices |= change_indices
        unreferenced = sorted(metadata_indices - referenced_indices)
        if unreferenced:
            raise ValueError(f"The metadata row with metadata index {', '.join(map(str, unreferenced))} has no changes")
        return self


def merge_node_breaker_updates(updates: list[NodeBreakerUpdate]) -> NodeBreakerUpdate:
    """Merge node-breaker updates into one, in which later updates take precedence.

    The metadata rows of all updates are kept and renumbered in the order of the updates. If several updates change the
    same switch or PST, only the change of the last one is kept. This is how a disconnection decides a switch that a
    local action also changes: the export merges the disconnections after the local actions, so the switch change
    points to the disconnection.

    Parameters
    ----------
    updates : list[NodeBreakerUpdate]
        The updates to merge, at least one.

    Returns
    -------
    NodeBreakerUpdate
        The changes of all updates, each pointing to its renumbered metadata row.

    Raises
    ------
    ValueError
        If a later update takes all changes of a metadata row of an earlier one, so that the row has no changes left.
    """
    switch_updates, pst_updates, metadata = [], [], []
    n_metadata_rows = 0
    for update in updates:
        renumbered = dict(
            zip(
                update.metadata["metadata_index"],
                range(n_metadata_rows, n_metadata_rows + len(update.metadata)),
                strict=True,
            )
        )
        for merged, frame in (
            (switch_updates, update.switch_updates),
            (pst_updates, update.pst_updates),
            (metadata, update.metadata),
        ):
            merged.append(frame.assign(metadata_index=frame["metadata_index"].map(renumbered).astype("int64")))
        n_metadata_rows += len(update.metadata)
    return NodeBreakerUpdate(
        switch_updates=pd.concat(switch_updates, ignore_index=True).drop_duplicates("grid_model_id", keep="last"),
        pst_updates=pd.concat(pst_updates, ignore_index=True).drop_duplicates("grid_model_id", keep="last"),
        metadata=pd.concat(metadata, ignore_index=True),
    )


def get_topology_size_metrics(update: NodeBreakerUpdate) -> dict[MetricType, int]:
    """Measure the size of the topology that an update realizes, as the DC optimizer counts it.

    The metrics are keyed by their metric name, so a consumer can add them to the other metrics of a topology.

    - ``switching_distance``: the switch changes that move an asset to another busbar, i.e. with the role asset
      busbar disconnector. The other asset switches disconnect an asset and the coupler switches split a station or
      move a coupler, so they are not counted; disconnections and splits have their own metrics.

    Parameters
    ----------
    update : NodeBreakerUpdate
        The update to measure, e.g. the one that was applied to a grid.

    Returns
    -------
    dict[MetricType, int]
        The metrics by name.
    """
    return {"switching_distance": int((update.switch_updates["role"] == SwitchRole.ASSET_BUSBAR_DISCONNECTOR).sum())}
