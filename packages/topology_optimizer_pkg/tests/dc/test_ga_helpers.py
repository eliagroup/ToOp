# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from types import SimpleNamespace

import jax.numpy as jnp
import pytest
from toop_engine_topology_optimizer.dc import ga_helpers
from toop_engine_topology_optimizer.dc.ga_helpers import (
    first_device_copy,
    init_running_means,
    update_running_means,
)
from toop_engine_topology_optimizer.dc.repertoire.emitter import EmitterState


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
