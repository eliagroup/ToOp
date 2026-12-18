# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Core components of the MAP-Elites algorithm.

Adapted from QDax (https://github.com/adaptive-intelligent-robotics/QDax), see LICENSE.qdax.
"""

from functools import partial

import jax
import jax.numpy as jnp
from beartype.typing import Callable, Tuple, TypeAlias
from jaxtyping import Array, Float, Int, PRNGKeyArray
from pydantic import PositiveInt
from toop_engine_dc_solver.jax.types import DynamicInformation
from toop_engine_topology_optimizer.dc.genetic_functions.genotype import Genotype
from toop_engine_topology_optimizer.dc.repertoire.discrete_me_repertoire import (
    DiscreteMapElitesRepertoire,
    ExtraScores,
    add_to_repertoire,
    init_repertoire,
)
from toop_engine_topology_optimizer.dc.repertoire.emitter import (
    EmitterInfo,
    EmitterState,
    TrackingMixingEmitter,
    init_emitter_state,
)

# Scores a batch of genotypes on the dynamic information of every timestep. Returns the fitness, the descriptors, the
# metrics, the counters for the emitter, the random key and the genotypes, which the scoring can update, e.g. with the
# result of the nodal injection optimization.
ScoringFunction: TypeAlias = Callable[
    [Genotype, PRNGKeyArray, tuple[DynamicInformation, ...]],
    tuple[
        Float[Array, " batch_size"],
        Int[Array, " batch_size n_dims"],
        ExtraScores,
        EmitterInfo,
        PRNGKeyArray,
        Genotype,
    ],
]


class DiscreteMapElites:
    """Discrete MAP-Elites algorithm."""

    def __init__(
        self,
        scoring_function: ScoringFunction,
        emitter: TrackingMixingEmitter,
        n_cells_per_dim: tuple[int, ...],
        cell_depth: PositiveInt = 1,
        distributed: bool = False,
    ) -> None:
        self._scoring_function = scoring_function
        self._emitter = emitter
        self._distributed = distributed
        self._n_cells_per_dim = n_cells_per_dim
        self._cell_depth = cell_depth

    def init(
        self,
        genotypes: Genotype,
        random_key: PRNGKeyArray,
        scoring_data: tuple[DynamicInformation, ...],
    ) -> Tuple[DiscreteMapElitesRepertoire, EmitterState, PRNGKeyArray]:
        """Initialize a Map-Elites repertoire with an initial population of genotypes.

        Requires the definition of centroids that can be computed with any method
        such as CVT or Euclidean mapping.

        Before the repertoire is initialised, individuals are gathered from all the
        devices.

        Args:
            genotypes: initial genotypes, pytree in which leaves
                have shape (batch_size, num_features)
            random_key: a random key used for stochastic operations.
            scoring_data: the dynamic information of every timestep, passed to the scoring function

        Returns
        -------
            An initialized MAP-Elite repertoire with the initial state of the emitter,
            and a random key.
        """
        # score initial genotypes
        (
            fitnesses,
            descriptors,
            extra_scores,
            emitter_info,
            random_key,
            genotypes,
        ) = self._scoring_function(genotypes, random_key, scoring_data)

        # gather across all devices
        if self._distributed:
            (
                genotypes,
                fitnesses,
                descriptors,
                extra_scores,
            ) = jax.tree_util.tree_map(
                lambda x: jnp.concatenate(jax.lax.all_gather(x, axis_name="p"), axis=0),
                (genotypes, fitnesses, descriptors, extra_scores),
            )

        # init the repertoire
        repertoire = init_repertoire(
            genotypes=genotypes,
            descriptors=descriptors,
            fitnesses=fitnesses,
            extra_scores=extra_scores,
            n_cells_per_dim=self._n_cells_per_dim,
            cell_depth=self._cell_depth,
        )

        # count the initial population in the emitter state
        emitter_state = self._emitter.state_update(init_emitter_state(), emitter_info)

        return repertoire, emitter_state, random_key

    @partial(jax.jit, static_argnames=("self",))
    def update(
        self,
        repertoire: DiscreteMapElitesRepertoire,
        emitter_state: EmitterState,
        random_key: PRNGKeyArray,
        scoring_data: tuple[DynamicInformation, ...],
    ) -> Tuple[DiscreteMapElitesRepertoire, EmitterState, PRNGKeyArray]:
        """Perform one iteration of the MAP-Elites algorithm.

        1. A batch of genotypes is sampled in the repertoire and the genotypes
            are copied.
        2. The copies are mutated and crossed-over
        3. The obtained offsprings are scored and then added to the repertoire.

        Before the repertoire is updated, individuals are gathered from all the
        devices.

        Args:
            repertoire: the MAP-Elites repertoire
            emitter_state: state of the emitter
            random_key: a jax PRNG random key
            scoring_data: the dynamic information of every timestep, passed to the scoring function

        Returns
        -------
            the updated MAP-Elites repertoire
            the updated emitter state
            a new jax PRNG key
        """
        # generate offsprings with the emitter
        genotypes, random_key = self._emitter.emit(repertoire, random_key)
        # scores the offsprings
        (
            fitnesses,
            descriptors,
            extra_scores,
            emitter_info,
            random_key,
            genotypes,
        ) = self._scoring_function(genotypes, random_key, scoring_data)

        # gather across all devices
        if self._distributed:
            (
                genotypes,
                fitnesses,
                descriptors,
                extra_scores,
            ) = jax.tree_util.tree_map(
                lambda x: jnp.concatenate(jax.lax.all_gather(x, axis_name="p"), axis=0),
                (genotypes, fitnesses, descriptors, extra_scores),
            )

        # add genotypes in the repertoire
        repertoire = add_to_repertoire(
            repertoire=repertoire,
            batch_of_genotypes=genotypes,
            batch_of_descriptors=descriptors,
            batch_of_fitnesses=fitnesses,
            batch_of_extra_scores=extra_scores,
        )

        # update emitter state after scoring is made
        emitter_state = self._emitter.state_update(emitter_state, emitter_info)

        return repertoire, emitter_state, random_key
