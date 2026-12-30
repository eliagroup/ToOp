# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Split JAX random keys into separately typed keys."""

import jax
from jaxtyping import PRNGKeyArray


def split_key(random_key: PRNGKeyArray, num: int = 2) -> tuple[PRNGKeyArray, ...]:
    """Split a random key into num new keys.

    jax.random.split returns one array, whose elements are untyped when it is unpacked. The tuple keeps the key type
    for each of them.

    Parameters
    ----------
    random_key : PRNGKeyArray
        The key to split.
    num : int
        The number of keys to create, by default 2.

    Returns
    -------
    tuple[PRNGKeyArray, ...]
        The num new keys.
    """
    keys: tuple[PRNGKeyArray, ...] = tuple(jax.random.split(random_key, num))
    return keys
