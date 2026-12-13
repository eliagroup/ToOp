# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0
"""Internal helpers shared across asset-topology model modules."""

from copy import deepcopy

from beartype.typing import Any, Mapping, Optional
from pydantic import BaseModel


def merged_round_trip_payload(
    model: BaseModel,
    update: Optional[Mapping[str, Any]],
    *,
    deep: bool = False,
) -> dict[str, Any]:
    """Merge model field values and requested updates for revalidation-aware copies.

    Parameters
    ----------
    model : BaseModel
        Model instance that should be copied.
    update : Optional[Mapping[str, Any]]
        Field updates to merge into the copied payload.
    deep : bool, default=False
        Whether nested values should be deep-copied before validation.

    Returns
    -------
    dict[str, Any]
        Payload ready to be passed through ``model_validate``.
    """
    payload = {field_name: getattr(model, field_name) for field_name in type(model).model_fields}
    if deep:
        payload = deepcopy(payload)
    if update:
        payload.update(update)
    return payload
