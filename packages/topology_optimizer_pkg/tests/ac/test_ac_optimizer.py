# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from pathlib import Path
from unittest.mock import Mock, patch

import polars as pl
import pytest
from fsspec.implementations.dirfs import DirFileSystem
from sqlmodel import Session, select
from toop_engine_contingency_analysis.ac_loadflow_service.kafka_client import LongRunningKafkaConsumer
from toop_engine_dc_solver.postprocess.postprocess_powsybl import PowsyblRunner
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_lf_params_from_fs
from toop_engine_interfaces.filesystem_helper import load_pydantic_model_fs, save_pydantic_model_fs
from toop_engine_interfaces.loadflow_result_helpers_polars import save_loadflow_results_polars
from toop_engine_interfaces.loadflow_results_polars import LoadflowResultsPolars
from toop_engine_interfaces.messages.lf_service.stored_loadflow_reference import StoredLoadflowReference
from toop_engine_interfaces.nminus1_definition import Nminus1Definition
from toop_engine_interfaces.stored_action_set import load_action_set_fs
from toop_engine_topology_optimizer.ac.optimizer import (
    AcNotConvergedError,
    DcStoppedWithoutResultsError,
    initialize_optimization,
    make_runner,
    persist_topology,
    process_remaining_results,
    run_fast_failing_epoch,
    run_remaining_epoch,
    wait_for_first_dc_results,
)
from toop_engine_topology_optimizer.ac.scoring_functions import (
    compute_loadflow,
)
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology, create_session
from toop_engine_topology_optimizer.ac.types import EarlyStoppingStageResult, OptimizerData, TopologyScoringResult
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACGAParameters, ACOptimizerParameters
from toop_engine_topology_optimizer.interfaces.messages.commons import Framework, GridFile, OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.results import (
    Metrics,
    OptimizationStoppedResult,
)


def test_initialize_optimization(grid_folder: Path, loadflow_result_folder: Path) -> None:
    # Create start parameters
    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            limit_scope="permanent",
            runtime_seconds=10,
            pull_prob=0.9,
            reconnect_prob=0.05,
            close_coupler_prob=0.05,
            seed=42,
        )
    )
    grid_file = GridFile(framework=Framework.PANDAPOWER, grid_folder="case14")

    loadflow_result_fs = DirFileSystem(str(loadflow_result_folder))
    processed_gridfile_fs = DirFileSystem(str(grid_folder))
    # Run the function
    optimizer_data, strategy = initialize_optimization(
        params=params,
        session=create_session(),
        optimization_id="test",
        grid_file=grid_file,
        loadflow_result_fs=loadflow_result_fs,
        processed_gridfile_fs=processed_gridfile_fs,
    )
    assert len(optimizer_data.runners) == 1
    assert len(strategy.timesteps) == 1
    assert strategy.timesteps[0].loadflow_results is not None
    assert strategy.timesteps[0].metrics.extra_scores["max_flow_permanent_n_1"] > 0

    loaded_initial_loadflow = optimizer_data.load_loadflow_fn(strategy.timesteps[0].loadflow_results)
    assert loaded_initial_loadflow is not None
    assert isinstance(loaded_initial_loadflow, LoadflowResultsPolars)


def test_initialize_optimization_reuses_existing_initial_topology(grid_folder: Path, loadflow_result_folder: Path) -> None:
    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            limit_scope="permanent",
            runtime_seconds=10,
            pull_prob=0.9,
            reconnect_prob=0.05,
            close_coupler_prob=0.05,
            seed=42,
        )
    )
    grid_file = GridFile(framework=Framework.PANDAPOWER, grid_folder="case14")
    loadflow_result_fs = DirFileSystem(str(loadflow_result_folder))
    processed_gridfile_fs = DirFileSystem(str(grid_folder))
    session = create_session()

    _, first_strategy = initialize_optimization(
        params=params,
        session=session,
        optimization_id="test_duplicate_init",
        grid_file=grid_file,
        loadflow_result_fs=loadflow_result_fs,
        processed_gridfile_fs=processed_gridfile_fs,
    )
    _, second_strategy = initialize_optimization(
        params=params,
        session=session,
        optimization_id="test_duplicate_init",
        grid_file=grid_file,
        loadflow_result_fs=loadflow_result_fs,
        processed_gridfile_fs=processed_gridfile_fs,
    )

    stored_topologies = session.exec(
        select(ACOptimTopology)
        .where(ACOptimTopology.optimization_id == "test_duplicate_init")
        .where(ACOptimTopology.optimizer_type == OptimizerType.AC)
    ).all()

    assert len(stored_topologies) == 1
    assert len(first_strategy.timesteps) == 1
    assert len(second_strategy.timesteps) == 1
    assert first_strategy.timesteps[0].metrics.fitness == second_strategy.timesteps[0].metrics.fitness


def test_initialize_with_initial_loadflow(grid_folder: Path, tmp_path: Path) -> None:
    grid_file = GridFile(framework=Framework.PANDAPOWER, grid_folder="case14")

    processed_gridfile_fs = DirFileSystem(str(grid_folder))
    # Load the network datas
    action_sets = [
        load_action_set_fs(
            filesystem=processed_gridfile_fs,
            json_file_path=grid_file.action_set_file,
            diff_file_path=grid_file.action_set_diff_file,
        )
        for grid_file in [grid_file]
    ]
    nminus1_definitions = [
        load_pydantic_model_fs(
            filesystem=processed_gridfile_fs, file_path=grid_file.nminus1_definition_file, model_class=Nminus1Definition
        )
        for grid_file in [grid_file]
    ]
    lf_params = [
        load_lf_params_from_fs(filesystem=processed_gridfile_fs, file_path=grid_file.loadflow_parameters_file)
        for grid_file in [grid_file]
    ]

    # Prepare the loadflow runners
    runners = [
        make_runner(
            action_set,
            nminus1_definition,
            grid_file,
            n_processes=1,
            batch_size=None,
            processed_gridfile_fs=processed_gridfile_fs,
            lf_params=lf_param,
        )
        for action_set, nminus1_definition, grid_file, lf_param in zip(
            action_sets, nminus1_definitions, [grid_file], lf_params, strict=True
        )
    ]

    lfs, additional_info = compute_loadflow(
        actions=[],
        disconnections=[],
        pst_setpoints=[],
        runner=runners[0],
    )

    dirfs = DirFileSystem(str(tmp_path))
    ref = save_loadflow_results_polars(dirfs, "test_initial_loadflow", lfs)

    loadflow_result_fs = DirFileSystem(str(tmp_path))
    with pytest.raises(FileNotFoundError):
        params = ACOptimizerParameters(
            ga_config=ACGAParameters(
                limit_scope="permanent",
                runtime_seconds=10,
                pull_prob=0.9,
                reconnect_prob=0.05,
                close_coupler_prob=0.05,
                seed=42,
            ),
            initial_loadflow=StoredLoadflowReference(relative_path="non_existent_file"),
        )
        optimizer_data, strategy = initialize_optimization(
            params=params,
            session=create_session(),
            optimization_id="test",
            grid_file=grid_file,
            loadflow_result_fs=loadflow_result_fs,
            processed_gridfile_fs=processed_gridfile_fs,
        )

    # Create start parameters
    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            limit_scope="permanent",
            runtime_seconds=10,
            pull_prob=0.9,
            reconnect_prob=0.05,
            close_coupler_prob=0.05,
            seed=42,
        ),
        initial_loadflow=ref,
    )
    # Run the function
    optimizer_data, strategy = initialize_optimization(
        params=params,
        session=create_session(),
        optimization_id="test",
        grid_file=grid_file,
        loadflow_result_fs=loadflow_result_fs,
        processed_gridfile_fs=processed_gridfile_fs,
    )
    assert len(optimizer_data.runners) == 1
    assert len(strategy.timesteps) == 1
    assert strategy.timesteps[0].loadflow_results is not None
    assert strategy.timesteps[0].metrics.extra_scores["max_flow_permanent_n_1"] > 0

    loaded_initial_loadflow = optimizer_data.load_loadflow_fn(strategy.timesteps[0].loadflow_results)
    assert loaded_initial_loadflow is not None
    assert isinstance(loaded_initial_loadflow, LoadflowResultsPolars)

    # Default: all branches displayed. Then only some, then none (the AC path stores a missing metric as 0.0)
    assert "max_flow_displayed_permanent_n_1" in strategy.timesteps[0].metrics.extra_scores
    branch_ids = [e.id for e in nminus1_definitions[0].monitored_elements if e.kind == "branch"]
    assert len(branch_ids) > 1
    for displayed_ids in [set(branch_ids[::2]), set()]:
        modified_definition = nminus1_definitions[0].model_copy(
            update={
                "monitored_elements": [
                    e.model_copy(update={"displayed": e.id in displayed_ids}) if e.kind == "branch" else e
                    for e in nminus1_definitions[0].monitored_elements
                ]
            }
        )
        save_pydantic_model_fs(
            filesystem=processed_gridfile_fs,
            file_path=grid_file.nminus1_definition_file,
            pydantic_model=modified_definition,
        )
        _, strategy = initialize_optimization(
            params=params,
            session=create_session(),
            optimization_id="test",
            grid_file=grid_file,
            loadflow_result_fs=loadflow_result_fs,
            processed_gridfile_fs=processed_gridfile_fs,
        )
        assert "max_flow_displayed_permanent_n_1" in strategy.timesteps[0].metrics.extra_scores


def test_initialize_powsybl(grid_folder: Path, loadflow_result_folder: Path) -> None:
    # Create start parameters
    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            runtime_seconds=10,
            seed=42,
            include_non_converging_loadflows_in_worst_k=True,
        )
    )
    grid_file = GridFile(framework=Framework.PYPOWSYBL, grid_folder="case57")

    loadflow_result_fs = DirFileSystem(str(loadflow_result_folder))
    processed_gridfile_fs = DirFileSystem(str(grid_folder))
    # Run the function
    optimizer_data, strategy = initialize_optimization(
        params=params,
        session=create_session(),
        optimization_id="test",
        grid_file=grid_file,
        loadflow_result_fs=loadflow_result_fs,
        processed_gridfile_fs=processed_gridfile_fs,
    )
    assert optimizer_data is not None
    assert strategy is not None
    assert len(optimizer_data.runners) == 1
    assert len(strategy.timesteps) == 1
    assert strategy.timesteps[0].loadflow_results is not None

    loaded_initial_loadflow = optimizer_data.load_loadflow_fn(strategy.timesteps[0].loadflow_results)
    n_non_converging = loaded_initial_loadflow.converged.filter(pl.col("status") != "CONVERGED").collect().shape[0]
    assert loaded_initial_loadflow is not None
    # Query the stored topology using optimizer_data.session
    ac_topos = optimizer_data.session.exec(
        select(ACOptimTopology).where(ACOptimTopology.optimizer_type == OptimizerType.AC)
    ).all()
    assert isinstance(ac_topos, list)
    assert ac_topos[0].metrics["top_k_overloads_artificial_limit_n_1"] is not None
    assert len(ac_topos[0].worst_k_contingency_cases) == params.ga_config.n_worst_contingencies + n_non_converging


@pytest.mark.parametrize("contingency_propagation", [True, False])
@pytest.mark.parametrize("use_limit_violations", [False, True])
def test_initialize_powsybl_use_limit_violations(
    grid_folder: Path, loadflow_result_folder: Path, use_limit_violations: bool, contingency_propagation: bool
) -> None:
    """ACGAParameters.use_limit_violations and contingency_propagation reach every runner.

    The first decides where the initial loadflow comes from, the second whether powsybl or the runner propagates the
    busbar contingencies.
    """
    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            runtime_seconds=10,
            seed=42,
            use_limit_violations=use_limit_violations,
            contingency_propagation=contingency_propagation,
        )
    )
    assert ACGAParameters().use_limit_violations is False, "the limit violation table is opt-in"
    assert ACGAParameters().contingency_propagation is True, "powsybl propagates the contingencies by default"
    optimizer_data, strategy = initialize_optimization(
        params=params,
        session=create_session(),
        optimization_id="test",
        grid_file=GridFile(framework=Framework.PYPOWSYBL, grid_folder="complex_grid"),
        loadflow_result_fs=DirFileSystem(str(loadflow_result_folder)),
        processed_gridfile_fs=DirFileSystem(str(grid_folder)),
    )
    runners = [*optimizer_data.runners, *optimizer_data.worst_k_runner_groups]
    assert runners
    assert all(isinstance(runner, PowsyblRunner) for runner in runners)
    assert all(runner.use_limit_violations is use_limit_violations for runner in runners)
    assert all(runner.dc_solver_propagation is not contingency_propagation for runner in runners)
    assert all(
        runner.security_analysis_params.provider_parameters["contingencyPropagation"] == str(contingency_propagation).lower()
        for runner in runners
    )

    initial_loadflow = optimizer_data.load_loadflow_fn(strategy.timesteps[0].loadflow_results)
    assert initial_loadflow.uses_limit_violations is use_limit_violations, "the table is stored and loaded"
    n_1_branch_rows = initial_loadflow.branch_results.filter(pl.col("contingency") != "BASECASE").collect()
    assert n_1_branch_rows.is_empty() is use_limit_violations, "the contingencies are only in the violation table"

    unsplit = optimizer_data.session.exec(
        select(ACOptimTopology).where(ACOptimTopology.optimizer_type == OptimizerType.AC)
    ).one()
    limit_scope = params.ga_config.limit_scope
    overload_current = unsplit.metrics[f"overload_current_{limit_scope}_n_1"]
    assert overload_current > 0, "the grid is overloaded, so the fitness means something"
    if use_limit_violations:
        assert f"overload_energy_{limit_scope}_n_1" not in unsplit.metrics, "the table has no active power"
    assert unsplit.fitness == pytest.approx(overload_current)
    assert unsplit.metrics["top_k_overloads_artificial_limit_n_1"] > 0
    assert len(unsplit.worst_k_contingency_cases) >= params.ga_config.n_worst_contingencies


def test_make_runner_use_limit_violations_needs_powsybl(grid_folder: Path) -> None:
    """Pandapower has no limit violation table, so the flag is refused instead of silently ignored."""
    grid_file = GridFile(framework=Framework.PANDAPOWER, grid_folder="case14")
    processed_gridfile_fs = DirFileSystem(str(grid_folder))
    action_set = load_action_set_fs(
        filesystem=processed_gridfile_fs,
        json_file_path=grid_file.action_set_file,
        diff_file_path=grid_file.action_set_diff_file,
    )
    nminus1_definition = load_pydantic_model_fs(
        filesystem=processed_gridfile_fs, file_path=grid_file.nminus1_definition_file, model_class=Nminus1Definition
    )
    with pytest.raises(ValueError, match="only supported for powsybl"):
        make_runner(
            action_set,
            nminus1_definition,
            grid_file,
            n_processes=1,
            batch_size=None,
            processed_gridfile_fs=processed_gridfile_fs,
            use_limit_violations=True,
        )


def test_initialize_powsybl_without_non_converging(grid_folder: Path, loadflow_result_folder: Path) -> None:
    # Create start parameters
    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            runtime_seconds=10,
            seed=42,
            include_non_converging_loadflows_in_worst_k=False,
        )
    )
    grid_file = GridFile(framework=Framework.PYPOWSYBL, grid_folder="case57")

    loadflow_result_fs = DirFileSystem(str(loadflow_result_folder))
    processed_gridfile_fs = DirFileSystem(str(grid_folder))
    # Run the function
    optimizer_data, strategy = initialize_optimization(
        params=params,
        session=create_session(),
        optimization_id="test",
        grid_file=grid_file,
        loadflow_result_fs=loadflow_result_fs,
        processed_gridfile_fs=processed_gridfile_fs,
    )
    assert optimizer_data is not None
    assert strategy is not None
    assert len(optimizer_data.runners) == 1
    assert len(strategy.timesteps) == 1
    assert strategy.timesteps[0].loadflow_results is not None

    loaded_initial_loadflow = optimizer_data.load_loadflow_fn(strategy.timesteps[0].loadflow_results)
    assert loaded_initial_loadflow is not None
    # Query the stored topology using optimizer_data.session
    ac_topos = optimizer_data.session.exec(
        select(ACOptimTopology).where(ACOptimTopology.optimizer_type == OptimizerType.AC)
    ).all()
    assert isinstance(ac_topos, list)
    assert ac_topos[0].metrics["top_k_overloads_artificial_limit_n_1"] is not None
    assert len(ac_topos[0].worst_k_contingency_cases) == params.ga_config.n_worst_contingencies


def test_initialize_non_converging(case57_non_converging_path: Path, loadflow_result_folder: Path) -> None:
    params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            limit_scope="permanent",
            runtime_seconds=10,
            pull_prob=0.9,
            reconnect_prob=0.05,
            close_coupler_prob=0.05,
            seed=42,
        )
    )
    grid_file = GridFile(framework=Framework.PANDAPOWER, grid_folder=str(case57_non_converging_path.name))
    loadflow_result_fs = DirFileSystem(str(loadflow_result_folder))
    processed_gridfile_fs = DirFileSystem(str(case57_non_converging_path.parent))
    with pytest.raises(AcNotConvergedError, match="Too many non-converging loadflows in initial loadflow*"):
        optimizer_data, strategy = initialize_optimization(
            params=params,
            session=create_session(),
            optimization_id="test",
            grid_file=grid_file,
            loadflow_result_fs=loadflow_result_fs,
            processed_gridfile_fs=processed_gridfile_fs,
        )


def test_wait_for_first_dc_results_timeout() -> None:
    with patch("toop_engine_topology_optimizer.ac.optimizer.poll_results_topic") as poll_mock:
        poll_mock.return_value = ({}, {})

        heartbeat_counter = 0

        def _heartbeat_fn():
            nonlocal heartbeat_counter
            heartbeat_counter += 1

        with pytest.raises(TimeoutError):
            wait_for_first_dc_results(
                results_consumer=Mock(spec=LongRunningKafkaConsumer),
                session=Mock(spec=Session),
                max_wait_time=1,
                optimization_id="test",
                heartbeat_fn=_heartbeat_fn,
            )
        assert heartbeat_counter > 0


def test_wait_for_first_dc_results_success_with_topology_counts() -> None:
    with patch("toop_engine_topology_optimizer.ac.optimizer.poll_results_topic") as poll_mock:
        poll_mock.return_value = ({"test": 3}, [])

        heartbeat_counter = 0

        def _heartbeat_fn() -> None:
            nonlocal heartbeat_counter
            heartbeat_counter += 1

        wait_for_first_dc_results(
            results_consumer=Mock(spec=LongRunningKafkaConsumer),
            session=Mock(spec=Session),
            max_wait_time=1,
            optimization_id="test",
            heartbeat_fn=_heartbeat_fn,
        )

        assert poll_mock.called
        assert heartbeat_counter == 0


def test_wait_for_first_dc_results_reports_dc_stop_without_results() -> None:
    dc_stop = OptimizationStoppedResult(reason="error", message="JAX initialization failed")
    with patch("toop_engine_topology_optimizer.ac.optimizer.poll_results_topic", return_value=({}, {"test": dc_stop})):
        with pytest.raises(DcStoppedWithoutResultsError, match="reason=error, message=JAX initialization failed"):
            wait_for_first_dc_results(
                results_consumer=Mock(spec=LongRunningKafkaConsumer),
                session=Mock(spec=Session),
                max_wait_time=1,
                optimization_id="test",
                heartbeat_fn=Mock(),
            )


def test_run_fast_failing_epoch_returns_strategies_and_scores() -> None:
    topology_a = ACOptimTopology(id=1, actions=[1], disconnections=[], timestep=0, metrics={})
    topology_b = ACOptimTopology(id=2, actions=[2], disconnections=[], timestep=0, metrics={})

    expected_results = [
        EarlyStoppingStageResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=1.0, extra_scores={}),
            rejection_reason=None,
            cases_subset=["c1"],
        ),
        EarlyStoppingStageResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=2.0, extra_scores={}),
            rejection_reason=None,
            cases_subset=["c2"],
        ),
    ]

    optimizer_data = Mock(spec=OptimizerData)
    optimizer_data.params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            runtime_seconds=10,
            pull_prob=1.0,
            reconnect_prob=0.0,
            close_coupler_prob=0.0,
            seed=42,
            topology_batch_size=2,
        )
    )
    optimizer_data.session = Mock(spec=Session)
    optimizer_data.evolution_fn = Mock(return_value=[topology_a, topology_b])
    optimizer_data.worst_k_scoring_fn = Mock(return_value=expected_results)
    topologies, scoring_results = run_fast_failing_epoch(optimizer_data=optimizer_data)
    assert topologies == [topology_a, topology_b]
    assert scoring_results == expected_results
    optimizer_data.worst_k_scoring_fn.assert_called_once_with([topology_a, topology_b])


def test_run_fast_failing_epoch_returns_empty_when_no_strategy_available() -> None:
    optimizer_data = Mock(spec=OptimizerData)
    optimizer_data.params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            runtime_seconds=10,
            pull_prob=1.0,
            reconnect_prob=0.0,
            close_coupler_prob=0.0,
            seed=42,
            topology_batch_size=2,
        )
    )
    optimizer_data.session = Mock(spec=Session)
    optimizer_data.evolution_fn = Mock(return_value=[])
    optimizer_data.worst_k_scoring_fn = Mock()
    topologies, scoring_results = run_fast_failing_epoch(optimizer_data=optimizer_data)
    assert topologies == []
    assert scoring_results == []
    optimizer_data.worst_k_scoring_fn.assert_not_called()


def test_run_remaining_epoch_returns_strategies_and_scores() -> None:
    topology_a = ACOptimTopology(id=1, actions=[1], disconnections=[], timestep=0, metrics={})
    topology_b = ACOptimTopology(id=2, actions=[2], disconnections=[], timestep=0, metrics={})
    early_stage_results = [
        EarlyStoppingStageResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=1.0, extra_scores={}),
            rejection_reason=None,
            cases_subset=["c1"],
        ),
        EarlyStoppingStageResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=2.0, extra_scores={}),
            rejection_reason=None,
            cases_subset=["c2"],
        ),
    ]
    expected_results = [
        TopologyScoringResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=10.0, extra_scores={}),
            rejection_reason=None,
        ),
        TopologyScoringResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=20.0, extra_scores={}),
            rejection_reason=None,
        ),
    ]

    optimizer_data = Mock(spec=OptimizerData)
    optimizer_data.params = ACOptimizerParameters(ga_config=ACGAParameters())
    optimizer_data.session = Mock(spec=Session)
    optimizer_data.scoring_fn = Mock(return_value=expected_results)
    strategies, scoring_results = run_remaining_epoch(
        optimizer_data=optimizer_data,
        topologies=[topology_a, topology_b],
        early_stage_results=early_stage_results,
    )

    assert strategies == [topology_a, topology_b]
    assert scoring_results == expected_results
    optimizer_data.scoring_fn.assert_called_once_with([topology_a, topology_b], early_stage_results)


def test_run_remaining_epoch_returns_empty_when_no_strategy_available() -> None:
    optimizer_data = Mock(spec=OptimizerData)
    optimizer_data.scoring_fn = Mock()
    results = []

    def mocked_send_result_fn(result):
        results.append(result)

    strategies, scoring_results = run_remaining_epoch(
        optimizer_data=optimizer_data,
        topologies=[],
        early_stage_results=[],
    )

    assert strategies == []
    assert scoring_results == []
    optimizer_data.scoring_fn.assert_not_called()


def test_process_remaining_results_sends_each_topology() -> None:
    results = []

    def mocked_send_result_fn(result):
        results.append(result)

    topology_a = ACOptimTopology(id=1, actions=[1], disconnections=[], timestep=0, metrics={})
    topology_b = ACOptimTopology(id=2, actions=[2], disconnections=[], timestep=0, metrics={})
    topology_c = ACOptimTopology(id=3, actions=[3], disconnections=[], timestep=0, metrics={})

    optimizer_data = Mock(spec=OptimizerData)
    optimizer_data.params = ACOptimizerParameters(
        ga_config=ACGAParameters(
            runtime_seconds=10,
            pull_prob=1.0,
            reconnect_prob=0.0,
            close_coupler_prob=0.0,
            seed=42,
            enable_ac_rejection=False,
            topology_batch_size=3,
            contingency_batch_size=2,
            remaining_loadflow_wait_seconds=60.0,
        )
    )
    optimizer_data.session = Mock(spec=Session)
    optimizer_data.store_loadflow_fn = Mock(return_value=StoredLoadflowReference(relative_path="test"))
    returned_topologies, returned_results = process_remaining_results(
        optimizer_data=optimizer_data,
        topologies=[topology_a, topology_b, topology_c],
        full_results=[
            TopologyScoringResult(
                loadflow_results=Mock(spec=LoadflowResultsPolars),
                metrics=Metrics(fitness=1.0, extra_scores={}),
                rejection_reason=None,
            ),
            TopologyScoringResult(
                loadflow_results=Mock(spec=LoadflowResultsPolars),
                metrics=Metrics(fitness=2.0, extra_scores={}),
                rejection_reason=None,
            ),
            TopologyScoringResult(
                loadflow_results=Mock(spec=LoadflowResultsPolars),
                metrics=Metrics(fitness=3.0, extra_scores={}),
                rejection_reason=None,
            ),
        ],
        send_result_fn=mocked_send_result_fn,
        epoch=0,
    )

    assert returned_topologies == [topology_a, topology_b, topology_c]
    assert len(returned_results) == 3
    assert optimizer_data.store_loadflow_fn.call_count == 3
    assert len(results) == 3


def _persist_with_ac_metrics(ac_extra_scores: dict[str, float]) -> tuple[ACOptimTopology, Metrics]:
    """Persist a topology the DC stage measured a switching distance of 3 for, with the given AC metrics."""
    topology = ACOptimTopology(
        actions=[1],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=bytes.fromhex("abcd1234"),
        optimization_id="test",
        optimizer_type=OptimizerType.DC,
        fitness=-1.0,
        metrics={"fitness_dc": -1.0, "switching_distance": 3, "split_subs": 1},
    )
    optimizer_data = Mock(spec=OptimizerData)
    optimizer_data.session = create_session()
    message_topology, _ = persist_topology(
        topology=topology,
        scoring_result=TopologyScoringResult(
            loadflow_results=None,
            metrics=Metrics(fitness=-2.0, extra_scores=ac_extra_scores),
            rejection_reason=None,
        ),
        optimizer_data=optimizer_data,
    )
    return topology, message_topology.metrics


def test_persist_topology_keeps_the_dc_switching_distance_when_the_ac_validation_measures_none() -> None:
    topology, message_metrics = _persist_with_ac_metrics({"split_subs": 1})

    assert topology.metrics["switching_distance"] == 3
    assert message_metrics.extra_scores["switching_distance"] == 3


def test_persist_topology_keeps_the_ac_switching_distance_when_the_ac_validation_measures_one() -> None:
    topology, message_metrics = _persist_with_ac_metrics({"split_subs": 1, "switching_distance": 2})

    assert topology.metrics["switching_distance"] == 2
    assert message_metrics.extra_scores["switching_distance"] == 2
