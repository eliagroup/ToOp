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
from functools import partial
from typing import TypeVar

import jax
from average import EWMA
from beartype.typing import Callable, Optional
from jax import numpy as jnp
from jaxtyping import PRNGKeyArray
from qdax.core.emitters.emitter import EmitterState
from qdax.custom_types import Descriptor, Fitness
from toop_engine_topology_optimizer.dc.genetic_functions.genotype import Genotype
from toop_engine_topology_optimizer.dc.repertoire.discrete_me_repertoire import DiscreteMapElitesRepertoire, ExtraScores

T = TypeVar("T")


class MixingEmitterState(EmitterState):
    """The state of a MixingEmitter.

    It extends the EmitterState with additional fields to track the number of
    branch and injection combinations and splits.
    """

    total_branch_combis: jnp.ndarray
    total_inj_combis: jnp.ndarray
    total_num_splits: jnp.ndarray


class TrackingMixingEmitter:
    """Emit genotypes by mutation and crossover and track the branch and injection combinations and splits.

    The emit, init and state_update methods follow the calling convention of qdax 0.4.1, which DiscreteMapElites uses.
    """

    def __init__(
        self,
        mutation_fn: Callable[[Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]],
        variation_fn: Callable[[Genotype, Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]],
        variation_percentage: float,
        batch_size: int,
    ) -> None:
        """Store the genetic operators and the batch size.

        Parameters
        ----------
        mutation_fn : Callable[[Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]]
            Mutates a batch of genotypes.
        variation_fn : Callable[[Genotype, Genotype, PRNGKeyArray], tuple[Genotype, PRNGKeyArray]]
            Crosses two batches of genotypes over.
        variation_percentage : float
            The share of the batch that is created by crossover, the rest is created by mutation.
        batch_size : int
            The number of genotypes emitted per call.
        """
        self._mutation_fn = mutation_fn
        self._variation_fn = variation_fn
        self._variation_percentage = variation_percentage
        self._batch_size = batch_size

    @property
    def batch_size(self) -> int:
        """The number of genotypes emitted per call."""
        return self._batch_size

    @partial(
        jax.jit,
        static_argnames=("self",),
    )
    def emit(
        self,
        repertoire: DiscreteMapElitesRepertoire,
        emitter_state: Optional[MixingEmitterState],  # noqa: ARG002
        random_key: PRNGKeyArray,
    ) -> tuple[Genotype, ExtraScores, PRNGKeyArray]:
        """Emit a batch of genotypes and track the number of branch and injection combinations and splits.

        Taken from qdax 0.4.1

        Emitter that performs both mutation and variation. Two batches of
        variation_percentage * batch_size genotypes are sampled in the repertoire,
        copied and cross-over to obtain new offsprings. One batch of
        (1.0 - variation_percentage) * batch_size genotypes are sampled in the
        repertoire, copied and mutated.

        Note: this emitter has no state. A fake none state must be added
        through a function redefinition to make this emitter usable with MAP-Elites.

        Params:
            repertoire: the MAP-Elites repertoire to sample from
            emitter_state: void
            random_key: a jax PRNG random key

        Returns
        -------
            a batch of offsprings
            a new jax PRNG key
        """
        n_variation = int(self._batch_size * self._variation_percentage)
        n_mutation = self._batch_size - n_variation

        batches: list[Genotype] = []
        if n_variation > 0:
            x1, random_key = repertoire.sample(random_key, n_variation)
            x2, random_key = repertoire.sample(random_key, n_variation)
            x_variation, random_key = self._variation_fn(x1, x2, random_key)
            batches.append(x_variation)

        if n_mutation > 0:
            x1, random_key = repertoire.sample(random_key, n_mutation)
            x_mutation, random_key = self._mutation_fn(x1, random_key)
            batches.append(x_mutation)

        genotypes: Genotype = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *batches)
        return genotypes, {}, random_key

    def init(
        self,
        random_key: PRNGKeyArray,
        init_genotypes: Optional[Genotype],  # noqa: ARG002
    ) -> tuple[MixingEmitterState, PRNGKeyArray]:
        """Seed an empty MixingEmitterState."""
        return MixingEmitterState(
            total_branch_combis=jnp.array(0, dtype=int),
            total_inj_combis=jnp.array(0, dtype=int),
            total_num_splits=jnp.array(0, dtype=int),
        ), random_key

    def state_update(
        self,
        emitter_state: MixingEmitterState,
        repertoire: Optional[DiscreteMapElitesRepertoire],  # noqa: ARG002
        genotypes: Optional[Genotype],  # noqa: ARG002
        fitnesses: Optional[Fitness],  # noqa: ARG002
        descriptors: Optional[Descriptor],  # noqa: ARG002
        extra_scores: ExtraScores,
    ) -> MixingEmitterState:
        """Add the combinations and splits of the scored batch to the running totals."""
        return MixingEmitterState(
            total_branch_combis=emitter_state.total_branch_combis
            + extra_scores.get("n_branch_combis", jnp.array(0, dtype=int)).astype(int),
            total_inj_combis=emitter_state.total_inj_combis
            + extra_scores.get("n_inj_combis", jnp.array(0, dtype=int)).astype(int),
            total_num_splits=emitter_state.total_num_splits
            + extra_scores.get("n_split_grids", jnp.array(0, dtype=int)).astype(int),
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
    last_emitter_state: Optional[MixingEmitterState]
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
        last_emitter_state=None,
        n_outages=n_outages,
        n_devices=n_devices,
    )


def update_running_means(running_means: RunningMeans, emitter_state: MixingEmitterState) -> RunningMeans:
    """Aggregate the emitter state statistics into the running means.

    Parameters
    ----------
    running_means : RunningMeans
        The running means to be updated
    emitter_state : MixingEmitterState
        The emitter state of the current iteration

    Returns
    -------
    RunningMeans
        The updated running means
    """
    now = time.time()
    running_means = deepcopy(running_means)
    emitter_state = jax.tree_util.tree_map(lambda x: x * running_means.n_devices, emitter_state)
    last_emitter_state = (
        running_means.last_emitter_state
        if running_means.last_emitter_state is not None
        else MixingEmitterState(
            total_branch_combis=jnp.array(0, dtype=int),
            total_inj_combis=jnp.array(0, dtype=int),
            total_num_splits=jnp.array(0, dtype=int),
        )
    )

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
    first_copy: T = jax.tree_util.tree_map(lambda leaf: leaf[0], tree)
    return first_copy
