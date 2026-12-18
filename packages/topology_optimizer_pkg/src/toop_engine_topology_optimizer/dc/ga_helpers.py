# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Helper functions for genetic algorithms.

TrackingMixingEmitter is adapted from QDax (https://github.com/adaptive-intelligent-robotics/QDax), see
repertoire/LICENSE.qdax.
"""

import time
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import TypeVar

import equinox as eqx
import jax
from average import EWMA
from beartype.typing import Callable, TypedDict
from jax import numpy as jnp
from jaxtyping import Array, Int, PRNGKeyArray
from toop_engine_topology_optimizer.dc.genetic_functions.genotype import Genotype
from toop_engine_topology_optimizer.dc.repertoire.discrete_me_repertoire import DiscreteMapElitesRepertoire

T = TypeVar("T")


class EmitterInfo(TypedDict):
    """What the scoring function reports to the emitter about one scored batch of genotypes."""

    n_branch_combis: Int[Array, " "]
    """The number of branch topologies in the batch"""

    n_inj_combis: Int[Array, " "]
    """The number of injection topologies in the batch"""

    n_split_grids: Int[Array, " "]
    """The number of topologies in the batch whose loadflow failed, e.g. because they split the grid"""


class EmitterState(eqx.Module):
    """The counters of the emitter, summed up over all batches since the start of the optimization.

    If distributed is enabled, every counter has a leading device dimension outside of the pmapped epoch.
    """

    total_branch_combis: Int[Array, " *devices"]
    """The number of branch topologies that were scored"""

    total_inj_combis: Int[Array, " *devices"]
    """The number of injection topologies that were scored"""

    total_num_splits: Int[Array, " *devices"]
    """The number of topologies whose loadflow failed, e.g. because they split the grid"""


def init_emitter_state() -> EmitterState:
    """Create the emitter state from before the first batch, where all counters are zero.

    Returns
    -------
    EmitterState
        The emitter state with all counters at zero
    """
    return EmitterState(
        total_branch_combis=jnp.array(0, dtype=int),
        total_inj_combis=jnp.array(0, dtype=int),
        total_num_splits=jnp.array(0, dtype=int),
    )


class TrackingMixingEmitter:
    """Creates offspring through crossover and mutation, and counts the branch and injection combinations and splits."""

    def __init__(
        self,
        mutation_fn: Callable[[Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]],
        crossover_fn: Callable[[Genotype, Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]],
        crossover_mutation_ratio: float,
        batch_size: int,
    ) -> None:
        """Store the operators and how the batch is split between them.

        Parameters
        ----------
        mutation_fn : Callable[[Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]]
            Mutates a batch of genotypes. Returns the mutated genotypes and a new random key.
        crossover_fn : Callable[[Genotype, Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]]
            Crosses over two batches of genotypes. Returns the new genotypes and a new random key.
        crossover_mutation_ratio : float
            The share of the batch that is created by crossover, between 0 and 1. Mutation creates the rest.
        batch_size : int
            The number of genotypes to emit at once
        """
        self._mutation_fn = mutation_fn
        self._crossover_fn = crossover_fn
        self._crossover_mutation_ratio = crossover_mutation_ratio
        self._batch_size = batch_size

    @partial(
        jax.jit,
        static_argnames=("self",),
    )
    def emit(
        self,
        repertoire: DiscreteMapElitesRepertoire,
        random_key: PRNGKeyArray,
    ) -> tuple[Genotype, PRNGKeyArray]:
        """Emit a batch of offspring from parents that are sampled from the repertoire.

        The crossover offspring come first in the batch, followed by the mutated offspring. A genotype is created by
        one of the two operators, never by both.

        Parameters
        ----------
        repertoire : DiscreteMapElitesRepertoire
            The repertoire to sample the parents from
        random_key : PRNGKeyArray
            The random key to use for the sampling and for the operators

        Returns
        -------
        Genotype
            The offspring, batch_size genotypes
        PRNGKeyArray
            The new random key
        """
        n_crossover = int(self._batch_size * self._crossover_mutation_ratio)
        n_mutation = self._batch_size - n_crossover

        offspring = []
        if n_crossover > 0:
            parents_a, random_key = repertoire.sample(random_key, n_crossover)
            parents_b, random_key = repertoire.sample(random_key, n_crossover)
            crossed_over, random_key = self._crossover_fn(parents_a, parents_b, random_key)
            offspring.append(crossed_over)

        if n_mutation > 0:
            parents, random_key = repertoire.sample(random_key, n_mutation)
            mutated, random_key = self._mutation_fn(parents, random_key)
            offspring.append(mutated)

        genotypes = jax.tree_util.tree_map(lambda *leaves: jnp.concatenate(leaves, axis=0), *offspring)

        return genotypes, random_key

    def state_update(self, emitter_state: EmitterState, emitter_info: EmitterInfo) -> EmitterState:
        """Add the counters of a scored batch to the emitter state.

        Parameters
        ----------
        emitter_state : EmitterState
            The emitter state before the batch
        emitter_info : EmitterInfo
            The counters of the batch, as returned by the scoring function

        Returns
        -------
        EmitterState
            The emitter state including the batch
        """
        return EmitterState(
            total_branch_combis=emitter_state.total_branch_combis + emitter_info["n_branch_combis"],
            total_inj_combis=emitter_state.total_inj_combis + emitter_info["n_inj_combis"],
            total_num_splits=emitter_state.total_num_splits + emitter_info["n_split_grids"],
        )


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
