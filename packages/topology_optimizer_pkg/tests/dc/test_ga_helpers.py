# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import jax.numpy as jnp
from toop_engine_topology_optimizer.dc.ga_helpers import TrackingMixingEmitter, first_device_copy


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


def test_tracking_mixing_emitter_reports_its_batch_size() -> None:
    emitter = TrackingMixingEmitter(
        mutation_fn=lambda topologies, key: (topologies, key),
        variation_fn=lambda topologies, _others, key: (topologies, key),
        variation_percentage=0.5,
        batch_size=8,
    )

    assert emitter.batch_size == 8
