# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
from jaxtyping import PRNGKeyArray
from toop_engine_topology_optimizer.dc import ga_helpers
from toop_engine_topology_optimizer.dc.ga_helpers import (
    EmitterInfo,
    EmitterState,
    TrackingMixingEmitter,
    first_device_copy,
    init_emitter_state,
    init_running_means,
    update_running_means,
)
from toop_engine_topology_optimizer.dc.genetic_functions.genotype import Genotype
from toop_engine_topology_optimizer.dc.repertoire.discrete_me_repertoire import DiscreteMapElitesRepertoire, init_repertoire

PARENT_ACTION = 1
MUTATED_ACTION = 2
CROSSED_ACTION = 3


@pytest.fixture
def repertoire() -> DiscreteMapElitesRepertoire:
    """A repertoire with two cells that both hold the parent action."""
    return init_repertoire(
        genotypes=Genotype(
            action_index=jnp.full((2, 1), PARENT_ACTION, dtype=int),
            disconnections=jnp.zeros((2, 0), dtype=int),
            nodal_injections_optimized=None,
        ),
        fitnesses=jnp.array([-1.0, -2.0]),
        descriptors=jnp.array([[0], [1]]),
        extra_scores={},
        n_cells_per_dim=(2,),
        cell_depth=1,
    )


def _set_action(parents: Genotype, action: int) -> Genotype:
    return Genotype(
        action_index=jnp.where(parents.action_index == PARENT_ACTION, action, -1),
        disconnections=parents.disconnections,
        nodal_injections_optimized=None,
    )


def _mutate(parents: Genotype, random_key: PRNGKeyArray) -> tuple[Genotype, PRNGKeyArray]:
    return _set_action(parents, MUTATED_ACTION), random_key


def _crossover(parents_a: Genotype, parents_b: Genotype, random_key: PRNGKeyArray) -> tuple[Genotype, PRNGKeyArray]:
    assert parents_a.action_index.shape == parents_b.action_index.shape
    return _set_action(parents_a, CROSSED_ACTION), random_key


@pytest.mark.parametrize(
    ("crossover_mutation_ratio", "expected_actions"),
    [
        pytest.param(0.0, [MUTATED_ACTION] * 5, id="only mutation"),
        pytest.param(0.5, [CROSSED_ACTION] * 2 + [MUTATED_ACTION] * 3, id="crossover share rounded down"),
        pytest.param(1.0, [CROSSED_ACTION] * 5, id="only crossover"),
    ],
)
def test_emit_splits_the_batch_between_crossover_and_mutation_when_given_a_crossover_share(
    repertoire: DiscreteMapElitesRepertoire, crossover_mutation_ratio: float, expected_actions: list[int]
) -> None:
    emitter = TrackingMixingEmitter(_mutate, _crossover, crossover_mutation_ratio=crossover_mutation_ratio, batch_size=5)
    random_key = jax.random.PRNGKey(0)

    offspring, next_random_key = emitter.emit(repertoire, random_key)

    assert offspring.action_index.tolist() == [[action] for action in expected_actions]
    assert offspring.disconnections.shape == (5, 0)
    assert not jnp.array_equal(next_random_key, random_key)


def test_state_update_adds_the_batch_counters_when_called_repeatedly() -> None:
    emitter = TrackingMixingEmitter(_mutate, _crossover, crossover_mutation_ratio=0.5, batch_size=5)
    emitter_info = EmitterInfo(n_branch_combis=jnp.array(5), n_inj_combis=jnp.array(4), n_split_grids=jnp.array(1))

    emitter_state = init_emitter_state()
    for _ in range(2):
        emitter_state = emitter.state_update(emitter_state, emitter_info)

    assert emitter_state.total_branch_combis.item() == 10
    assert emitter_state.total_inj_combis.item() == 8
    assert emitter_state.total_num_splits.item() == 2


def test_emitter_info_rejects_counters_with_a_batch_axis() -> None:
    with pytest.raises(Exception, match="n_branch_combis"):
        EmitterInfo(n_branch_combis=jnp.array([5, 5]), n_inj_combis=jnp.array(4), n_split_grids=jnp.array(1))


def test_update_running_means_adds_the_difference_to_the_last_state_when_called_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([100.0, 102.0, 106.0])
    monkeypatch.setattr(ga_helpers, "time", SimpleNamespace(time=lambda: next(clock)))
    running_means = init_running_means(n_outages=3, n_devices=2)

    states = [
        EmitterState(
            total_branch_combis=jnp.array(5 * n_batches),
            total_inj_combis=jnp.array(4 * n_batches),
            total_num_splits=jnp.array(n_batches),
        )
        for n_batches in (1, 2)
    ]
    running_means = update_running_means(running_means, states[0])
    running_means = update_running_means(running_means, states[1])

    # The counters of one device stand for all n_devices devices, the second call adds the difference to the first
    assert running_means.total_branch_combis == 20
    assert running_means.total_inj_combis == 16
    assert running_means.time_step == 4.0
    assert running_means.split_per_iter.get() == pytest.approx(2)
    # Bias-corrected moving averages of 10 / 2 s then 10 / 4 s, and of 8 / 2 s then 8 / 4 s
    assert running_means.br_per_sec.get() == pytest.approx((0.09 * 5 + 0.1 * 2.5) / 0.19)
    assert running_means.inj_per_sec.get() == pytest.approx((0.09 * 4 + 0.1 * 2) / 0.19)


def test_first_device_copy_takes_the_first_copy_of_every_leaf_when_distributed() -> None:
    replicated = {"taps": jnp.array([[1, 2], [1, 2]]), "fitness": jnp.array([0.5, 0.5])}

    copy = first_device_copy(replicated, distributed=True)

    assert jnp.array_equal(copy["taps"], jnp.array([1, 2]))
    assert jnp.array_equal(copy["fitness"], jnp.array(0.5))


def test_first_device_copy_returns_the_tree_unchanged_when_not_distributed() -> None:
    taps = jnp.array([[1, 2], [3, 4]])

    assert first_device_copy(taps, distributed=False) is taps


def test_first_device_copy_keeps_none_when_distributed() -> None:
    assert first_device_copy(None, distributed=True) is None
