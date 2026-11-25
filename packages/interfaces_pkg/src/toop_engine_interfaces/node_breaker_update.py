# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Low-level node-breaker update of a topology.

A topology is stored in action-set terms (action indices, disconnections and PST setpoints, see
``stored_action_set``). A node-breaker update is the same topology as raw grid changes: the switches that change their
open state and the PSTs that are set to a tap. It carries no semantics, e.g. whether a switch opening belongs to a
reassignment, a coupler opening or a disconnection, and it does not reference the action set. Exports to other tools,
e.g. .dgs for PowerFactory or .json for OpenRAO, are built from it.
"""

import pandera.pandas as pa
import pandera.typing as pat
from pydantic import BaseModel


class SwitchUpdateSchema(pa.DataFrameModel):
    """Schema for switch update dataframes."""

    grid_model_id: pat.Series[str] = pa.Field(nullable=True)
    """The grid_model_id to be updated."""

    open: pat.Series[bool] = pa.Field(nullable=True)
    """The value to be set for the switch, True for open, False for closed."""


class PSTUpdateSchema(pa.DataFrameModel):
    """Schema for PST tap update dataframes."""

    grid_model_id: pat.Series[str]
    """The grid model id of the PST."""

    tap: pat.Series[int]
    """The tap to set, as the absolute tap position of the grid model.

    In contrast to the solver, where the taps of a PST always start at 0, this tap is within the low and high tap of the
    PST in the grid model."""


class NodeBreakerUpdate(BaseModel):
    """The switch and PST tap changes that realize a topology on a node-breaker grid."""

    switch_updates: pat.DataFrame[SwitchUpdateSchema]
    """Switches whose open state changes, from reassignments, coupler openings and disconnections."""

    pst_updates: pat.DataFrame[PSTUpdateSchema]
    """PSTs and the tap they are set to."""
