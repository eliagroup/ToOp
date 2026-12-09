# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from __future__ import annotations

import base64
import json
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from pypowsybl.network import Network
from sqlmodel import Session
from toop_engine_dc_solver.export.export import get_node_breaker_updates_from_action_set
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_powsybl_from_fs
from toop_engine_interfaces.folder_structure import POSTPROCESSING_PATHS
from toop_engine_interfaces.stored_action_set import ActionSet, PSTRange, load_action_set_fs, random_actions
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology, create_session
from toop_engine_topology_optimizer.ac.summary import (
    db_topology_to_node_breaker_updates,
    export_topology,
    node_breaker_updates_to_orao_dict,
    write_summary,
)
from toop_engine_topology_optimizer.interfaces.messages.commons import Framework, GridFile, OptimizerType
from toop_engine_topology_optimizer.interfaces.models.base_storage import hash_topo_data


@dataclass
class SummaryGridContext:
    """Shared handles for running the summary export against a processed grid."""

    filesystem: DirFileSystem
    grid_file: GridFile
    action_set: ActionSet
    network: Network
    grid_root: Path


@dataclass
class StoredTopologyContext:
    """Database state used to verify accepted vs filtered-out summary exports."""

    session: Session
    accepted_topologies: list[ACOptimTopology]
    rejected_topology: ACOptimTopology
    other_optimization_topology: ACOptimTopology


@pytest.fixture
def complex_grid_summary_context(grid_folder: Path) -> SummaryGridContext:
    """Load the complex-grid snapshot once per test from the copied test data folder."""

    filesystem = DirFileSystem(str(grid_folder))
    grid_file = GridFile(framework=Framework.PYPOWSYBL, grid_folder="complex_grid")
    # The action set and grid file both live under the same processed-grid snapshot.
    action_set = load_action_set_fs(filesystem, grid_file.action_set_file, grid_file.action_set_diff_file)
    network = load_powsybl_from_fs(filesystem, grid_file.grid_file)
    return SummaryGridContext(
        filesystem=filesystem,
        grid_file=grid_file,
        action_set=action_set,
        network=network,
        grid_root=grid_folder,
    )


def _sample_topologies(
    action_set: ActionSet,
    network: Network,
    optimization_id: str,
    rng_seed: int,
    n_topologies: int,
) -> list[ACOptimTopology]:
    """Sample DB topologies from the stored action set whose every action changes a switch."""

    rng = np.random.default_rng(rng_seed)
    sampled_topologies: list[ACOptimTopology] = []
    seen_actions: set[tuple[int, ...]] = set()

    for _ in range(500):
        if len(sampled_topologies) == n_topologies:
            break

        # Sample a small but non-empty set of station actions from the preprocessed action set.
        actions = sorted(
            random_actions(
                action_set=action_set,
                rng=rng,
                n_split_subs=3,
            )
        )
        action_key = tuple(actions)
        if not action_key or action_key in seen_actions:
            continue

        # The DB topology stores only action indices; summary reconstruction expands them again later.
        topology = ACOptimTopology(
            actions=actions,
            disconnections=[],
            pst_setpoints=[],
            unsplit=False,
            timestep=0,
            strategy_hash=hash_topo_data([(actions, [], [])]),
            optimization_id=optimization_id,
            optimizer_type=OptimizerType.AC,
            fitness=float(len(actions)),
            metrics={},
            worst_k_contingency_cases=[],
            acceptance=True,
        )
        # random_actions can pick the unsplit action of a station, which the DC optimizer never stores and the export
        # rejects because it changes no switch.
        try:
            db_topology_to_node_breaker_updates(db_topology=topology, action_set=action_set)
        except ValueError as error:
            if "changes no switch" not in str(error):
                raise
            continue

        sampled_topologies.append(topology)
        seen_actions.add(action_key)

    if len(sampled_topologies) != n_topologies:
        raise RuntimeError("Failed to sample enough topologies with changing switches from the action set.")

    return sampled_topologies


@pytest.fixture
def stored_topologies(complex_grid_summary_context: SummaryGridContext) -> Generator[StoredTopologyContext, None, None]:
    """Populate an in-memory DB with accepted, rejected, and foreign-optimization topologies."""

    session = create_session()

    # Two accepted topologies should end up on disk for the target optimization.
    accepted_topologies = _sample_topologies(
        action_set=complex_grid_summary_context.action_set,
        network=complex_grid_summary_context.network,
        optimization_id="opt-1",
        rng_seed=42,
        n_topologies=2,
    )
    for topology in accepted_topologies:
        topology.acceptance = True

    # This one belongs to the same optimization but should be filtered out by acceptance.
    rejected_topology = _sample_topologies(
        action_set=complex_grid_summary_context.action_set,
        network=complex_grid_summary_context.network,
        optimization_id="opt-1",
        rng_seed=84,
        n_topologies=1,
    )[0]
    rejected_topology.acceptance = False

    # This one is accepted, but belongs to a different optimization run.
    other_optimization_topology = _sample_topologies(
        action_set=complex_grid_summary_context.action_set,
        network=complex_grid_summary_context.network,
        optimization_id="opt-2",
        rng_seed=126,
        n_topologies=1,
    )[0]
    other_optimization_topology.acceptance = True

    for topology in [*accepted_topologies, rejected_topology, other_optimization_topology]:
        session.add(topology)
    session.commit()

    try:
        yield StoredTopologyContext(
            session=session,
            accepted_topologies=accepted_topologies,
            rejected_topology=rejected_topology,
            other_optimization_topology=other_optimization_topology,
        )
    finally:
        session.close()


def _output_path(grid_root: Path, grid_file: GridFile, topology: ACOptimTopology) -> Path:
    """Return the expected JSON export path for a topology hash under the processed grid folder."""

    hash_b64 = base64.urlsafe_b64encode(topology.strategy_hash).decode("utf-8").rstrip("=")
    return (
        grid_root
        / grid_file.grid_folder
        / POSTPROCESSING_PATHS["orao_summary"]
        / f"{hash_b64}_timestep_{topology.timestep}.json"
    )


def test_node_breaker_updates_to_orao_dict_formats_switch_updates(
    complex_grid_summary_context: SummaryGridContext,
    stored_topologies: StoredTopologyContext,
) -> None:
    node_breaker_updates = db_topology_to_node_breaker_updates(
        db_topology=stored_topologies.accepted_topologies[0],
        action_set=complex_grid_summary_context.action_set,
    )

    result = node_breaker_updates_to_orao_dict(node_breaker_updates=node_breaker_updates)

    expected_actions = [
        {
            "type": "SWITCH",
            "id": f"{'Open' if switch_update['open'] else 'Close'} {switch_update['grid_model_id']}",
            "switchId": switch_update["grid_model_id"],
            "open": bool(switch_update["open"]),
        }
        for switch_update in node_breaker_updates.switch_updates.to_dict(orient="records")
    ]
    assert result == {
        "forced-actions": {
            "preventive-actions-list": {
                "version": "1.2",
                "actions": expected_actions,
            }
        }
    }


def test_db_topology_to_node_breaker_updates_matches_direct_export(
    complex_grid_summary_context: SummaryGridContext,
    stored_topologies: StoredTopologyContext,
) -> None:
    db_topology = stored_topologies.accepted_topologies[0]

    result = db_topology_to_node_breaker_updates(
        db_topology=db_topology,
        action_set=complex_grid_summary_context.action_set,
    )
    expected = get_node_breaker_updates_from_action_set(
        action_set=complex_grid_summary_context.action_set,
        actions=db_topology.actions,
        disconnections=db_topology.disconnections,
        pst_setpoints=db_topology.pst_setpoints,
    )

    assert not result.switch_updates.empty
    assert result.switch_updates.reset_index(drop=True).equals(expected.switch_updates.reset_index(drop=True))
    assert result.pst_updates.empty


def test_export_topology_writes_expected_json_for_grid(
    complex_grid_summary_context: SummaryGridContext,
    stored_topologies: StoredTopologyContext,
) -> None:
    db_topology = stored_topologies.accepted_topologies[0]

    # This is the single-topology export path used internally by write_summary.
    export_topology(
        db_topology=db_topology,
        action_set=complex_grid_summary_context.action_set,
        processed_gridfile_fs=complex_grid_summary_context.filesystem,
        root_folder=complex_grid_summary_context.grid_file.grid_folder,
    )

    expected_node_breaker_updates = db_topology_to_node_breaker_updates(
        db_topology=db_topology,
        action_set=complex_grid_summary_context.action_set,
    )
    output_path = _output_path(
        complex_grid_summary_context.grid_root,
        complex_grid_summary_context.grid_file,
        db_topology,
    )

    assert output_path.exists()
    assert json.loads(output_path.read_text()) == node_breaker_updates_to_orao_dict(expected_node_breaker_updates)


def test_export_topology_writes_pst_taps_of_topology_after_its_switch_changes(
    complex_grid_summary_context: SummaryGridContext,
    stored_topologies: StoredTopologyContext,
) -> None:
    action_set = complex_grid_summary_context.action_set.model_copy(
        update={
            "pst_ranges": [
                PSTRange(
                    id="pst-1",
                    type="TWO_WINDINGS_TRANSFORMER",
                    name="",
                    kind="branch",
                    starting_tap=0,
                    low_tap=-5,
                    high_tap=5,
                )
            ]
        }
    )
    db_topology = stored_topologies.accepted_topologies[0].model_copy(update={"pst_setpoints": [-3]})

    export_topology(
        db_topology=db_topology,
        action_set=action_set,
        processed_gridfile_fs=complex_grid_summary_context.filesystem,
        root_folder=complex_grid_summary_context.grid_file.grid_folder,
    )

    output_path = _output_path(
        complex_grid_summary_context.grid_root,
        complex_grid_summary_context.grid_file,
        db_topology,
    )
    actions = json.loads(output_path.read_text())["forced-actions"]["preventive-actions-list"]["actions"]
    switch_actions, pst_actions = actions[:-1], actions[-1:]
    assert switch_actions
    assert {action["type"] for action in switch_actions} == {"SWITCH"}
    assert pst_actions == [
        {
            "type": "PHASE_TAP_CHANGER_TAP_POSITION",
            "id": "Set phase tap of pst-1 to -3",
            "transformerId": "pst-1",
            "tapPosition": -3,
            "relativeValue": False,
        }
    ]


def test_write_summary_exports_only_accepted_topologies(
    complex_grid_summary_context: SummaryGridContext,
    stored_topologies: StoredTopologyContext,
) -> None:
    # This runs the full query + export loop against the grid snapshot and action set.
    write_summary(
        grid_file=complex_grid_summary_context.grid_file,
        db=stored_topologies.session,
        optimization_id="opt-1",
        processed_gridfile_fs=complex_grid_summary_context.filesystem,
        action_set=complex_grid_summary_context.action_set,
    )

    output_dir = (
        complex_grid_summary_context.grid_root
        / complex_grid_summary_context.grid_file.grid_folder
        / POSTPROCESSING_PATHS["orao_summary"]
    )
    written_files = sorted(output_dir.rglob("*.json")) if output_dir.exists() else []

    expected_paths = [
        _output_path(complex_grid_summary_context.grid_root, complex_grid_summary_context.grid_file, topology)
        for topology in stored_topologies.accepted_topologies
    ]
    expected_payloads = {
        path: node_breaker_updates_to_orao_dict(
            db_topology_to_node_breaker_updates(
                db_topology=topology,
                action_set=complex_grid_summary_context.action_set,
            )
        )
        for path, topology in zip(expected_paths, stored_topologies.accepted_topologies, strict=True)
    }

    # Only accepted topologies from the requested optimization should have been exported.
    assert sorted(written_files) == sorted(expected_paths)
    for path in expected_paths:
        assert json.loads(path.read_text()) == expected_payloads[path]

    rejected_path = _output_path(
        complex_grid_summary_context.grid_root,
        complex_grid_summary_context.grid_file,
        stored_topologies.rejected_topology,
    )
    other_optimization_path = _output_path(
        complex_grid_summary_context.grid_root,
        complex_grid_summary_context.grid_file,
        stored_topologies.other_optimization_topology,
    )

    assert not rejected_path.exists()
    assert not other_optimization_path.exists()
