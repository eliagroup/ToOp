# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Dummy helper that shows the coverage gate for new code in a review. Remove before merging."""


def clip_loading(loading: float, limit: float) -> float:
    """Clip a branch loading to the range from zero to a limit.

    Parameters
    ----------
    loading : float
        The loading of the branch, in percent.
    limit : float
        The highest loading to return, in percent.

    Returns
    -------
    float
        The loading, clipped to the range from zero to the limit.
    """
    if loading < 0:
        return 0.0
    if loading > limit:
        return limit
    return loading
