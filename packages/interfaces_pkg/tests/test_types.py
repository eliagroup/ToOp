# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import pytest
from toop_engine_interfaces.types import OperationalLimit


@pytest.mark.parametrize(
    ("limit", "dc_limit"),
    [
        (OperationalLimit.ARTIFICIAL_N_0, OperationalLimit.ARTIFICIAL_DC_N_0),
        (OperationalLimit.ARTIFICIAL_N_1, OperationalLimit.ARTIFICIAL_DC_N_1),
        (OperationalLimit.ARTIFICIAL_DC_N_1, OperationalLimit.ARTIFICIAL_DC_N_1),
        (OperationalLimit.PERMANENT, OperationalLimit.PERMANENT),
    ],
)
def test_operational_limit_dc_limit_is_the_artificial_dc_limit_when_artificial_limit(
    limit: OperationalLimit, dc_limit: OperationalLimit
) -> None:
    """An artificial limit has an artificial DC limit for DC loadflows; any other limit is its own DC limit."""
    assert limit.dc_limit is dc_limit
