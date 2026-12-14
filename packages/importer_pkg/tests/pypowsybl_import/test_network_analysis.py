# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0


import pypowsybl
import structlog.testing
from toop_engine_importer.pypowsybl_import.network_analysis import (
    remove_branches_across_switch,
    remove_branches_with_same_bus,
)


def test_remove_branches_across_switch(ucte_file):
    # test 1
    network = pypowsybl.network.load(ucte_file)
    initial_branch_count = len(network.get_branches())
    # check starting point
    assert network.get_lines().index.to_list() == [
        "D8SU1_12 D8SU1_11 2",
        "D8SU1_12 D7SU2_11 1",
        "D8SU1_12 D7SU2_11 2",
        "D2SU1_31 D2SU1_31 2",
        "B_SU2_11 B_SU1_11 1",
    ]

    remove_branches_across_switch(network)
    final_branch_count = len(network.get_branches())

    assert final_branch_count + 2 == initial_branch_count
    assert network.get_lines().index.to_list() == [
        "D8SU1_12 D7SU2_11 1",
        "D8SU1_12 D7SU2_11 2",
        "B_SU2_11 B_SU1_11 1",
    ]

    # test 2
    network = pypowsybl.network.load(ucte_file)
    network.remove_elements("D8SU1_12 D8SU1_11 1")
    remove_branches_across_switch(network)
    final_branch_count = len(network.get_branches())
    assert final_branch_count + 1 == initial_branch_count
    assert network.get_lines().index.to_list() == [
        "D8SU1_12 D8SU1_11 2",
        "D8SU1_12 D7SU2_11 1",
        "D8SU1_12 D7SU2_11 2",
        "B_SU2_11 B_SU1_11 1",
    ]


def test_remove_branches_with_same_bus(ucte_file):
    network = pypowsybl.network.load(ucte_file)
    network.create_lines(
        id="TO_BE_REMOVED",
        voltage_level1_id="D8SU1_1",
        bus1_id="D8SU1_12",
        voltage_level2_id="D8SU1_1",
        bus2_id="D8SU1_12",
        b1=1e-6,
        b2=1e-6,
        g1=0,
        g2=0,
        r=0.5,
        x=10,
    )
    branches = network.get_branches()
    with structlog.testing.capture_logs() as cap_logs:
        remove_branches_with_same_bus(network=network)
        assert any(e["log_level"] == "warning" for e in cap_logs)
        assert "branches with the same bus id" in "".join(e["event"] for e in cap_logs)

    removed_branches = network.get_branches()
    assert len(removed_branches) == len(branches) - 3
    assert "D2SU1_31 D2SU1_31 2" not in removed_branches.index
    assert "TO_BE_REMOVED" not in removed_branches.index
    assert "D8SU1_12 D8SU1_11 2" not in removed_branches.index
    assert "D2SU1_31 D2SU1_31 2" in branches.index
    assert "TO_BE_REMOVED" in branches.index
    assert "D8SU1_12 D8SU1_11 2" in branches.index
