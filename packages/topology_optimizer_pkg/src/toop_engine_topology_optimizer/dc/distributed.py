# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Helpers for the distributed DC optimization, which replicates its state on every device."""

from typing import TypeVar

import jax

T = TypeVar("T")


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
