# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from toop_engine_interfaces.coverage_demo import clip_loading


def test_clip_loading_returns_the_loading_when_it_is_within_the_limit() -> None:
    # Only this branch is tested on purpose, so the coverage gate for new code fails.
    assert clip_loading(42.0, 100.0) == 42.0
