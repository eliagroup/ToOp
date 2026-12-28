# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Run the stages import, DC optimization and AC validation in sequence, without Kafka.

Every stage calls the functions that the production workers call. All stages of a grid share a work directory, which holds
the processed grid in ``processed/grid`` and the loadflow results in ``loadflows``.

The import stage needs ``toop_engine_importer``, which is not a dependency of this package.
"""

import time
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import numpy as np
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_importer.worker.preprocessor import run_preprocessing
from toop_engine_interfaces.messages.lf_service.stored_loadflow_reference import StoredLoadflowReference
from toop_engine_interfaces.messages.preprocess.preprocess_commands import (
    CgmesImporterParameters,
    PreprocessParameters,
    StartPreprocessingCommand,
    UcteImporterParameters,
)
from toop_engine_interfaces.messages.preprocess.preprocess_results import PreprocessingSuccessResult
from toop_engine_interfaces.status_update import empty_status_update_fn
from toop_engine_topology_optimizer.ac.optimizer import initialize_optimization as initialize_ac
from toop_engine_topology_optimizer.ac.storage import convert_message_topo_to_db_topo, create_session
from toop_engine_topology_optimizer.dc.worker.optimizer import extract_topologies, run_epoch
from toop_engine_topology_optimizer.dc.worker.optimizer import initialize_optimization as initialize_dc
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.commons import Framework, GridFile, OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.dc_params import DCOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.results import (
    Metrics,
    Strategy,
    Topology,
    TopologyRejectionReason,
)

jax.config.update("jax_enable_x64", True)

# The processed grid, relative to the ``processed`` folder of the work directory
GRID_FILE = GridFile(framework=Framework.PYPOWSYBL, grid_folder="grid")

OPTIMIZATION_ID = "pipeline"


@dataclass(frozen=True)
class FoundTopology:
    """A topology found by the DC optimization."""

    epoch: int
    """The epoch in which it entered the repertoire, starting at 1."""

    topology: Topology
    """The topology with its DC metrics."""


@dataclass(frozen=True)
class DCSearchResult:
    """The result of the DC optimization."""

    unsplit: Metrics
    """The DC metrics of the unsplit grid."""

    found: list[FoundTopology]
    """All distinct topologies found, in the order of discovery and without the unsplit grid."""

    n_epochs: int
    """How many epochs the optimization ran."""


@dataclass(frozen=True)
class ACScore:
    """The full AC N-1 result of one topology."""

    metrics: Metrics
    """The AC metrics. The fitness is the N-1 overload current in A, lower is better."""

    rejection_reason: TopologyRejectionReason | None
    """Why the AC optimizer would reject the topology, None if it would accept it."""


def _filesystem(folder: Path) -> DirFileSystem:
    folder.mkdir(parents=True, exist_ok=True)
    return DirFileSystem(str(folder))


def import_grid(
    source_dir: Path,
    work_dir: Path,
    importer_parameters: UcteImporterParameters | CgmesImporterParameters,
    preprocess_parameters: PreprocessParameters,
) -> PreprocessingSuccessResult:
    """Import a grid file and preprocess it for the optimization.

    Parameters
    ----------
    source_dir : Path
        The folder that the file paths in the importer parameters are relative to.
    work_dir : Path
        The work directory of the grid.
    importer_parameters : UcteImporterParameters | CgmesImporterParameters
        The importer parameters. The data folder is overwritten with the one of the work directory.
    preprocess_parameters : PreprocessParameters
        The preprocessing parameters.

    Returns
    -------
    PreprocessingSuccessResult
        The statistics of the import and the reference to the initial AC loadflow.

    Raises
    ------
    ValueError
        If the overload of the grid is below the threshold to optimize it.
    """
    result = run_preprocessing(
        start_command=StartPreprocessingCommand(
            importer_parameters=importer_parameters.model_copy(update={"data_folder": Path(GRID_FILE.grid_folder)}),
            preprocess_parameters=preprocess_parameters,
            preprocess_id=OPTIMIZATION_ID,
        ),
        unprocessed_gridfile_fs=_filesystem(source_dir),
        processed_gridfile_fs=_filesystem(work_dir / "processed"),
        loadflow_result_fs=_filesystem(work_dir / "loadflows"),
        status_update_fn=empty_status_update_fn,
    )
    if not isinstance(result, PreprocessingSuccessResult):
        raise ValueError("The overload of the grid is below minimum_initial_ac_overload_current, nothing to optimize.")
    return result


def search_dc(work_dir: Path, params: DCOptimizerParameters, max_epochs: int | None = None) -> DCSearchResult:
    """Run the DC optimization on an imported grid and collect the repertoire after every epoch.

    The DC worker only publishes topologies that improve on the unsplit grid. This returns the worse ones as well, which
    have to be collected in every epoch as better ones replace them in the repertoire.

    Parameters
    ----------
    work_dir : Path
        The work directory that import_grid was called with.
    params : DCOptimizerParameters
        The parameters of the DC optimizer.
    max_epochs : int | None
        Stop after this many epochs, even if the runtime in the parameters is not used up. If None, only the runtime counts.

    Returns
    -------
    DCSearchResult
        The topologies found.
    """
    optimizer_data, _, _ = initialize_dc(
        params=params,
        optimization_id=OPTIMIZATION_ID,
        static_information_files=(GRID_FILE.static_information_file,),
        processed_gridfile_fs=_filesystem(work_dir / "processed"),
    )
    unsplit = Metrics(fitness=optimizer_data.initial_fitness, extra_scores=optimizer_data.initial_metrics)

    found: list[FoundTopology] = []
    epoch = 0
    start = time.perf_counter()
    while epoch == 0 or (epoch != max_epochs and time.perf_counter() - start < params.ga_config.runtime_seconds):
        epoch += 1
        optimizer_data = run_epoch(optimizer_data)
        # extract_topologies returns what is better than the initial fitness and remembers it in sent_topologies
        new_topologies = extract_topologies(replace(optimizer_data, initial_fitness=-np.inf))
        found += [
            FoundTopology(epoch=epoch, topology=topology)
            for topology in new_topologies
            if topology.actions
            or topology.disconnections
            or not np.isclose(topology.metrics.fitness, unsplit.fitness, rtol=1e-9)
        ]
    return DCSearchResult(unsplit=unsplit, found=found, n_epochs=epoch)


def validate_ac(
    work_dir: Path,
    params: ACOptimizerParameters,
    topologies: list[Topology],
    initial_loadflow: StoredLoadflowReference | None = None,
) -> tuple[Metrics, list[ACScore]]:
    """Run the full AC N-1 analysis of every topology, without early stopping.

    Parameters
    ----------
    work_dir : Path
        The work directory that import_grid was called with.
    params : ACOptimizerParameters
        The parameters of the AC optimizer.
    topologies : list[Topology]
        The topologies to validate.
    initial_loadflow : StoredLoadflowReference | None
        The AC loadflow of the unsplit grid from the import. If None, it is computed.

    Returns
    -------
    tuple[Metrics, list[ACScore]]
        The AC metrics of the unsplit grid and the score of every topology, in the order of the input.
    """
    # The worst-k stage is not used, so a single runner saves loading the grid once per worst-k process
    ga_config = params.ga_config.model_copy(update={"worst_k_runner_processes": 1})
    session = create_session()
    optimizer_data, unsplit = initialize_ac(
        params=params.model_copy(update={"ga_config": ga_config, "initial_loadflow": initial_loadflow}),
        session=session,
        optimization_id=OPTIMIZATION_ID,
        grid_file=GRID_FILE,
        loadflow_result_fs=_filesystem(work_dir / "loadflows"),
        processed_gridfile_fs=_filesystem(work_dir / "processed"),
    )
    db_topologies = [
        convert_message_topo_to_db_topo(Strategy(timesteps=[topology]), OPTIMIZATION_ID, OptimizerType.DC)[0]
        for topology in topologies
    ]
    scores: list[ACScore] = []
    # Scored in chunks, as the loadflow results of all topologies together would not fit into memory
    chunk_size = 4 * ga_config.runner_processes
    for start in range(0, len(db_topologies), chunk_size):
        results = optimizer_data.scoring_fn(db_topologies[start : start + chunk_size], None)
        scores += [ACScore(metrics=result.metrics, rejection_reason=result.rejection_reason) for result in results]
    session.close()
    return unsplit.timesteps[0].metrics, scores
