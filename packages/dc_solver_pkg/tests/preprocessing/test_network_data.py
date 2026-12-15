# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path

import numpy as np
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from pydantic import BaseModel
from toop_engine_dc_solver.preprocess.network_data import (
    NetworkData,
    extract_action_set,
    extract_network_data_from_interface,
    get_relevant_stations,
    map_branch_injection_ids,
)
from toop_engine_dc_solver.preprocess.powsybl.powsybl_backend import PowsyblBackend


def _assert_roundtrip_equal(original: object, loaded: object) -> None:
    """Recursively compare serialized and deserialized network-data payloads."""
    if isinstance(original, np.ndarray):
        assert isinstance(loaded, np.ndarray)
        assert np.array_equal(original, loaded)
        return

    if isinstance(original, BaseModel):
        assert isinstance(loaded, type(original))
        for field_name in original.model_fields:
            _assert_roundtrip_equal(getattr(original, field_name), getattr(loaded, field_name))
        return

    if isinstance(original, list):
        assert isinstance(loaded, list)
        assert len(original) == len(loaded)
        for original_item, loaded_item in zip(original, loaded, strict=True):
            _assert_roundtrip_equal(original_item, loaded_item)
        return

    assert original == loaded


def test_get_relevant_stations_requires_runtime_stations_when_master_asset_topology_exists(
    node_breaker_grid_imported_data_folder: Path,
) -> None:
    """Verify that relevant-station lookup rejects missing runtime stations when master data exists."""
    filesystem_dir = DirFileSystem(str(node_breaker_grid_imported_data_folder))
    backend = PowsyblBackend(filesystem_dir)
    network_data = extract_network_data_from_interface(backend)
    network_data = NetworkData(**{**network_data.__dict__, "asset_topology": None})

    with pytest.raises(AssertionError, match="Missing runtime asset-topology stations"):
        get_relevant_stations(network_data)


def test_map_branch_injection_ids(network_data_preprocessed: NetworkData) -> None:
    branch_ids_mapped, injection_ids_mapped = map_branch_injection_ids(network_data_preprocessed)
    assert len(branch_ids_mapped) == len(network_data_preprocessed.relevant_nodes)
    assert len(injection_ids_mapped) == len(network_data_preprocessed.relevant_nodes)
    for sub_idx, branches_local in enumerate(branch_ids_mapped):
        assert len(branches_local) == len(network_data_preprocessed.branches_at_nodes[sub_idx])
        assert np.all(
            np.array(network_data_preprocessed.branch_ids)[network_data_preprocessed.branches_at_nodes[sub_idx]]
            == branches_local
        )

    for sub_idx, injections_local in enumerate(injection_ids_mapped):
        assert len(injections_local) == len(network_data_preprocessed.injection_idx_at_nodes[sub_idx])
        assert np.all(
            np.array(network_data_preprocessed.injection_ids)[network_data_preprocessed.injection_idx_at_nodes[sub_idx]]
            == injections_local
        )


def test_extract_action_set_requires_realised_stations(
    network_data_preprocessed: NetworkData,
) -> None:
    """Verify that action-set extraction requires realized station payloads."""
    network_data_missing_realisations = NetworkData(**{**network_data_preprocessed.__dict__, "realised_stations": None})
    with pytest.raises(AssertionError, match="No realised stations in network data"):
        extract_action_set(network_data_missing_realisations)


def test_contingency_ids(network_data_preprocessed: NetworkData) -> None:
    contingency_ids = network_data_preprocessed.contingency_ids
    assert len(
        contingency_ids
    ) == network_data_preprocessed.outaged_branch_mask.sum() + network_data_preprocessed.outaged_injection_mask.sum() + len(
        network_data_preprocessed.multi_outage_ids
    )
