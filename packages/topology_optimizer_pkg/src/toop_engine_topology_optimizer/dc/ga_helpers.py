# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Helper functions for genetic algorithms."""

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import TypeVar

import jax
from average import EWMA
from toop_engine_topology_optimizer.dc.repertoire.emitter import EmitterState, init_emitter_state

T = TypeVar("T")


@dataclass
class RunningMeans:
    """A dataclass to hold the running means estimations for the TQDM progress bar."""

    start_time: float
    last_time: float
    time_step: float
    total_branch_combis: int
    total_inj_combis: int
    br_per_sec: EWMA
    inj_per_sec: EWMA
    split_per_iter: EWMA
    last_emitter_state: EmitterState
    n_outages: int
    n_devices: int


def init_running_means(n_outages: int, n_devices: int) -> RunningMeans:
    """Initialize an empty RunningMeans object.

    Parameters
    ----------
    n_outages : int
        The number of outages
    n_devices : int
        The number of devices

    Returns
    -------
    RunningMeans
        The initialized running means
    """
    now = time.time()
    return RunningMeans(
        start_time=now,
        last_time=now,
        time_step=0.0,
        total_branch_combis=0,
        total_inj_combis=0,
        br_per_sec=EWMA(),
        inj_per_sec=EWMA(),
        split_per_iter=EWMA(),
        last_emitter_state=init_emitter_state(),
        n_outages=n_outages,
        n_devices=n_devices,
    )


def update_running_means(running_means: RunningMeans, emitter_state: EmitterState) -> RunningMeans:
    """Aggregate the emitter state statistics into the running means.

    Parameters
    ----------
    running_means : RunningMeans
        The running means to be updated
    emitter_state : EmitterState
        The emitter state of the current iteration

    Returns
    -------
    RunningMeans
        The updated running means
    """
    now = time.time()
    running_means = deepcopy(running_means)
    emitter_state = jax.tree_util.tree_map(lambda x: x * running_means.n_devices, emitter_state)
    last_emitter_state = running_means.last_emitter_state

    branch_diff = emitter_state.total_branch_combis.item() - last_emitter_state.total_branch_combis.item()
    inj_diff = emitter_state.total_inj_combis.item() - last_emitter_state.total_inj_combis.item()
    split_diff = emitter_state.total_num_splits.item() - last_emitter_state.total_num_splits.item()

    # Clip diffs due to sporadic integer overflows
    branch_diff = max(branch_diff, 0)
    inj_diff = max(inj_diff, 0)
    split_diff = max(split_diff, 0)

    running_means.total_branch_combis += branch_diff
    running_means.total_inj_combis += inj_diff

    running_means.time_step = now - running_means.last_time

    running_means.br_per_sec.update(branch_diff / running_means.time_step)
    running_means.inj_per_sec.update(inj_diff / running_means.time_step)
    running_means.split_per_iter.update(split_diff)

    running_means.last_time = now
    running_means.last_emitter_state = emitter_state

    return running_means


def first_device_copy(tree: T, distributed: bool) -> T:
    """Take the first device's copy of a pytree that a distributed run replicated on every device.

    A distributed epoch adds a leading device dimension to the repertoire, the emitter state and the dynamic
    information. All copies are equal after an epoch, so the first one stands for all of them.

    Parameters
    ----------
    tree : T
        The pytree, with a leading device dimension on every leaf if ``distributed`` is True. ``None`` stays ``None``.
    distributed : bool
        Whether the run is distributed over several devices.

    Returns
    -------
    T
        The tree without the device dimension, or the unchanged tree if the run is not distributed.
    """
    if not distributed:
        return tree
    return jax.tree_util.tree_map(lambda leaf: leaf[0], tree)
