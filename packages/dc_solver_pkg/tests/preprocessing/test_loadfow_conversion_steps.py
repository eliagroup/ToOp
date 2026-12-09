# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import numpy as np
from toop_engine_dc_solver.preprocess.helpers.ptdf import get_susceptance_matrices
from toop_engine_dc_solver.preprocess.network_data import NetworkData


def test_ptdf_computation_from_susceptance_matrices(
    network_data_filled: NetworkData,
) -> None:
    # susceptance matrix
    num_branches = len(network_data_filled.branch_ids)
    num_nodes = len(network_data_filled.node_ids)
    b_bus, b_branch = get_susceptance_matrices(
        network_data_filled.from_nodes,
        network_data_filled.to_nodes,
        network_data_filled.susceptances,
        num_branches,
        num_nodes,
    )
    # slack info
    slack = network_data_filled.slack
    non_slack = np.ones(num_nodes, dtype=bool)
    non_slack[slack] = False

    # Invert b_bus
    b_bus_inv_no_slack = b_bus.todense().real[np.ix_(non_slack, non_slack)].I
    b_bus_inv = np.insert(b_bus_inv_no_slack, slack, 0.0, axis=1)
    b_bus_inv = np.insert(b_bus_inv, slack, 0.0, axis=0)
    ptdf = b_branch @ b_bus_inv

    expected_ptdf = network_data_filled.ptdf
    assert np.allclose(ptdf, expected_ptdf, atol=1e-6)
