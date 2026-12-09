# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Shared type aliases for asset topology models."""

from beartype.typing import Literal, TypeAlias

BranchEnd: TypeAlias = Literal["from", "to", "hv", "mv", "lv"]
AssetBranchType: TypeAlias = Literal[
    "LINE",
    "TWO_WINDINGS_TRANSFORMER",
    "THREE_WINDINGS_TRANSFORMER",
    "TIE_LINE",
]
AssetInjectionType: TypeAlias = Literal[
    "LOAD",
    "GENERATOR",
    "BOUNDARY_LINE",
    "HVDC_CONVERTER_STATION",
    "STATIC_VAR_COMPENSATOR",
    "SHUNT_COMPENSATOR",
    "BATTERY",
]
AssetType: TypeAlias = Literal[AssetBranchType, AssetInjectionType]
