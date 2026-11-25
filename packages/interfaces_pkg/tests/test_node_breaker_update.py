# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import pandas as pd
import pytest
from pydantic import ValidationError
from toop_engine_interfaces.node_breaker_update import NodeBreakerUpdate


def test_node_breaker_update_keeps_switch_and_pst_rows_when_valid() -> None:
    update = NodeBreakerUpdate(
        switch_updates=pd.DataFrame({"grid_model_id": ["switch-1"], "open": [True]}),
        pst_updates=pd.DataFrame({"grid_model_id": ["pst-1"], "tap": [12]}),
    )

    assert update.switch_updates.to_dict(orient="records") == [{"grid_model_id": "switch-1", "open": True}]
    assert update.pst_updates.to_dict(orient="records") == [{"grid_model_id": "pst-1", "tap": 12}]


def test_node_breaker_update_rejects_pst_updates_when_tap_is_not_an_integer() -> None:
    with pytest.raises(ValidationError):
        NodeBreakerUpdate(
            switch_updates=pd.DataFrame({"grid_model_id": ["switch-1"], "open": [True]}),
            pst_updates=pd.DataFrame({"grid_model_id": ["pst-1"], "tap": ["twelve"]}),
        )
