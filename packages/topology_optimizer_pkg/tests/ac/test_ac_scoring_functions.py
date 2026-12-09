# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from toop_engine_contingency_analysis.compute_metrics import get_worst_k_contingencies_ac
from toop_engine_dc_solver.jax.inputs import load_static_information
from toop_engine_dc_solver.postprocess.abstract_runner import AbstractLoadflowRunner
from toop_engine_dc_solver.postprocess.postprocess_pandapower import PandapowerRunner
from toop_engine_dc_solver.postprocess.postprocess_powsybl import PowsyblRunner
from toop_engine_dc_solver.preprocess.network_data import load_lf_params
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS
from toop_engine_interfaces.loadflow_results_polars import LoadflowResultsPolars
from toop_engine_interfaces.nminus1_definition import load_nminus1_definition
from toop_engine_interfaces.stored_action_set import load_action_set, random_actions
from toop_engine_topology_optimizer.ac.scoring_functions import (
    ACScoringParameters,
    compute_loadflow,
    compute_loadflow_and_metrics,
    compute_metrics_single_timestep,
    compute_remaining_loadflows,
    evaluate_acceptance,
    score_remaining_contingency_batch,
    score_strategy_full,
    score_strategy_worst_k,
    score_strategy_worst_k_batch,
    score_topology_batch,
)
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology
from toop_engine_topology_optimizer.ac.types import EarlyStoppingStageResult, TopologyScoringResult
from toop_engine_topology_optimizer.interfaces.messages.commons import OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.results import Metrics


def test_score_strategy_worst_k_batch_parallelizes(monkeypatch: pytest.MonkeyPatch) -> None:
    topology_a = ACOptimTopology(
        actions=[1],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"a",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )
    topology_b = ACOptimTopology(
        actions=[1],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"b",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )

    runner_ids = []

    def fake_worst_k(topology, runner, loadflow_results_unsplit, metrics_unsplit, scoring_params):
        del topology, loadflow_results_unsplit, metrics_unsplit, scoring_params
        runner_ids.append(id(runner))
        return EarlyStoppingStageResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=0.0, extra_scores={}),
            rejection_reason=None,
            cases_subset=["c1"],
        )

    monkeypatch.setattr("toop_engine_topology_optimizer.ac.scoring_functions.score_strategy_worst_k", fake_worst_k)

    scoring_params = ACScoringParameters(
        reject_convergence_threshold=1.0,
        reject_overload_threshold=0.95,
        reject_critical_branch_threshold=1.1,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=0.0,
        base_case_id=None,
        early_stop_validation=True,
    )
    worst_k_runner_groups = [Mock(spec=AbstractLoadflowRunner), Mock(spec=AbstractLoadflowRunner)]

    results = score_strategy_worst_k_batch(
        topologies=[topology_a, topology_b],
        worst_k_runner_groups=worst_k_runner_groups,
        loadflow_results_unsplit=Mock(spec=LoadflowResultsPolars),
        metrics_unsplit=Metrics(fitness=0.0, extra_scores={}),
        scoring_params=scoring_params,
    )

    assert len(results) == 2
    assert len(set(runner_ids)) == 2


def test_score_strategy_remaining_batch_chunks_survivors(monkeypatch: pytest.MonkeyPatch) -> None:
    topology_a = ACOptimTopology(
        actions=[1],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"a",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )
    topology_b = ACOptimTopology(
        actions=[2],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"b",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )
    topology_c = ACOptimTopology(
        actions=[3],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"c",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )

    call_sequence = []

    def fake_remaining(topology, runner, metrics_unsplit, scoring_params, early_stage_result):
        del metrics_unsplit, scoring_params, early_stage_result
        call_sequence.append(id(runner))
        return TopologyScoringResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=float(topology.actions[0]), extra_scores={}),
            rejection_reason=None,
        )

    monkeypatch.setattr("toop_engine_topology_optimizer.ac.scoring_functions.score_topology_remaining", fake_remaining)

    early_stage_results = [
        EarlyStoppingStageResult(
            loadflow_results=Mock(spec=LoadflowResultsPolars),
            metrics=Metrics(fitness=0.0, extra_scores={}),
            rejection_reason=None,
            cases_subset=["c1"],
        )
        for _ in range(3)
    ]
    shared_runner = Mock(spec=AbstractLoadflowRunner)
    scoring_params = ACScoringParameters(
        reject_convergence_threshold=1.0,
        reject_overload_threshold=0.95,
        reject_critical_branch_threshold=1.1,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=0.0,
        base_case_id=None,
        early_stop_validation=True,
    )
    remaining_runner_groups = [shared_runner, Mock(spec=AbstractLoadflowRunner)]

    results = score_remaining_contingency_batch(
        topologies=[topology_a, topology_b, topology_c],
        early_stage_results=early_stage_results,
        runner_group=remaining_runner_groups,
        metrics_unsplit=Metrics(fitness=0.0, extra_scores={}),
        scoring_params=scoring_params,
    )

    assert len(results) == 3
    runner_counts = Counter(call_sequence)
    assert set(runner_counts) == {id(shared_runner), id(remaining_runner_groups[1])}
    assert runner_counts[id(shared_runner)] == 2
    assert runner_counts[id(remaining_runner_groups[1])] == 1


def test_score_strategy_batch_without_early_results_uses_full_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    topology_a = ACOptimTopology(
        actions=[1],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"a",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )
    topology_b = ACOptimTopology(
        actions=[2],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"b",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )

    full_eval_calls = []

    def fake_full_batch(topologies, runner_groups, metrics_unsplit, scoring_params):
        del runner_groups, metrics_unsplit, scoring_params
        full_eval_calls.append(len(topologies))
        return [
            TopologyScoringResult(
                loadflow_results=Mock(spec=LoadflowResultsPolars),
                metrics=Metrics(fitness=float(topology.actions[0]), extra_scores={}),
                rejection_reason=None,
            )
            for topology in topologies
        ]

    def fail_worst_k_batch(*args, **kwargs):
        raise AssertionError("worst-k batch should not be used when early-stage results are omitted")

    monkeypatch.setattr("toop_engine_topology_optimizer.ac.scoring_functions.score_strategy_full_batch", fake_full_batch)
    monkeypatch.setattr(
        "toop_engine_topology_optimizer.ac.scoring_functions.score_strategy_worst_k_batch", fail_worst_k_batch
    )

    scoring_params = ACScoringParameters(
        reject_convergence_threshold=1.0,
        reject_overload_threshold=0.95,
        reject_critical_branch_threshold=1.1,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=0.0,
        base_case_id=None,
        early_stop_validation=True,
    )

    results = score_topology_batch(
        topologies=[topology_a, topology_b],
        runner_group=[Mock(spec=AbstractLoadflowRunner), Mock(spec=AbstractLoadflowRunner)],
        metrics_unsplit=Metrics(fitness=0.0, extra_scores={}),
        scoring_params=scoring_params,
    )

    assert full_eval_calls == [2]
    assert [result.metrics.fitness for result in results] == [1.0, 2.0]


def test_compute_loadflow(grid_folder: Path) -> None:
    action_set = load_action_set(
        grid_folder / "case14" / PREPROCESSING_PATHS["action_set_file_path"],
        grid_folder / "case14" / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    nminus1_definition = load_nminus1_definition(
        grid_folder / "case14" / PREPROCESSING_PATHS["nminus1_definition_file_path"]
    )

    runner = PandapowerRunner()
    runner.load_base_grid(grid_folder / "case14" / PREPROCESSING_PATHS["grid_file_path_pandapower"])
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(nminus1_definition)

    ref_loadflow = runner.run_ac_loadflow([], [])

    res, topology_metrics = compute_loadflow(
        actions=[],
        disconnections=[],
        pst_setpoints=None,
        runner=runner,
    )

    assert res == ref_loadflow
    assert np.isclose(res.branch_results.collect()["i"].sum(), ref_loadflow.branch_results.collect()["i"].sum())

    metrics = compute_metrics_single_timestep(
        limit_scope="permanent",
        actions=[],
        disconnections=[],
        loadflow=res,
        topology_metrics=topology_metrics,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=20.0,
    )

    assert metrics is not None
    assert metrics.extra_scores["non_converging_loadflows"] == 0
    assert metrics.extra_scores["disconnected_branches"] == 0
    assert metrics.extra_scores["split_subs"] == 0


def test_scoring_functions_split(grid_folder: Path) -> None:
    action_set = load_action_set(
        grid_folder / "case14" / PREPROCESSING_PATHS["action_set_file_path"],
        grid_folder / "case14" / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    nminus1_definition = load_nminus1_definition(
        grid_folder / "case14" / PREPROCESSING_PATHS["nminus1_definition_file_path"]
    )

    actions = random_actions(
        action_set=action_set,
        rng=np.random.default_rng(42),
        n_split_subs=2,  # Split two substations
    )

    runner = PandapowerRunner()
    runner.load_base_grid(grid_folder / "case14" / PREPROCESSING_PATHS["grid_file_path_pandapower"])
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(nminus1_definition)

    loadflow, topology_metrics = compute_loadflow(actions=actions, disconnections=[], pst_setpoints=None, runner=runner)

    # case14 is bus-branch, so no node-breaker update was applied to measure the topology on
    assert topology_metrics == {}

    metrics = compute_metrics_single_timestep(
        limit_scope="permanent",
        actions=actions,
        disconnections=[],
        loadflow=loadflow,
        topology_metrics=topology_metrics,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=20.0,
    )

    assert metrics.extra_scores["split_subs"] == 2
    assert "switching_distance" not in metrics.extra_scores


def test_compute_loadflow_switching_distance_equals_the_dc_switching_distance_when_the_grid_is_node_breaker(
    grid_folder: Path,
) -> None:
    data_folder = grid_folder / "complex_grid"
    action_set = load_action_set(
        data_folder / PREPROCESSING_PATHS["action_set_file_path"],
        data_folder / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    static_information = load_static_information(data_folder / PREPROCESSING_PATHS["static_information_file_path"])
    dc_distances = [int(distance) for distance in static_information.dynamic_information.action_set.reassignment_distance]
    reassigning_action = next(index for index, distance in enumerate(dc_distances) if distance > 0)
    # An action that only opens a coupler, which the DC does not count as switching
    coupler_only_action = next(
        index
        for index, distance in enumerate(dc_distances)
        if distance == 0 and np.any([coupler.open for coupler in action_set.local_actions[index].couplers])
    )
    runner = PowsyblRunner(lf_params=load_lf_params(data_folder / PREPROCESSING_PATHS["loadflow_parameters_file_path"]))
    runner.load_base_grid(data_folder / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(
        load_nminus1_definition(data_folder / PREPROCESSING_PATHS["nminus1_definition_file_path"])
    )

    for action in [reassigning_action, coupler_only_action]:
        _, topology_metrics = compute_loadflow(actions=[action], disconnections=[], pst_setpoints=None, runner=runner)
        applied_update = runner.get_last_action_info()

        assert applied_update is not None
        assert len(applied_update.switch_updates) > dc_distances[action]
        assert topology_metrics == {"switching_distance": dc_distances[action]}


def test_score_strategy_worst_k_handles_disconnections_sensibly(grid_folder: Path) -> None:
    case_path = grid_folder / "case57"

    action_set = load_action_set(
        case_path / PREPROCESSING_PATHS["action_set_file_path"],
        case_path / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    assert len(action_set.disconnectable_branches) > 2

    nminus1_definition = load_nminus1_definition(case_path / PREPROCESSING_PATHS["nminus1_definition_file_path"])

    scoring_params = ACScoringParameters(
        limit_scope="permanent",
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.0,
        enable_critical_voltage_rejection=False,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=20.0,
        base_case_id="BASECASE",
        early_stop_validation=True,
    )

    unsplit_topology = ACOptimTopology(
        actions=[],
        disconnections=[],
        pst_setpoints=None,
        unsplit=True,
        timestep=0,
        strategy_hash=b"unsplit",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=[],
    )

    unsplit_runner = PowsyblRunner()
    unsplit_runner.load_base_grid(case_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    unsplit_runner.store_action_set(action_set)
    unsplit_runner.store_nminus1_definition(nminus1_definition)

    loadflow_results_unsplit, _, metrics_unsplit = compute_loadflow_and_metrics(
        limit_scope="permanent",
        runner=unsplit_runner,
        topology=unsplit_topology,
        base_case_id=None,
        critical_va_diff_degree=scoring_params.critical_va_diff_degree,
        critical_voltage_jump_percent=scoring_params.critical_voltage_jump_percent,
    )
    worst_k_contingencies, _overload = get_worst_k_contingencies_ac(
        loadflow_results_unsplit.branch_results, loadflow_results_unsplit.converged, k=30
    )

    loadflow_results_unsplit, _, metrics_unsplit_worst_k = compute_loadflow_and_metrics(
        limit_scope="permanent",
        runner=unsplit_runner,
        topology=unsplit_topology,
        base_case_id=None,
        cases_subset=["BASECASE"] + worst_k_contingencies[0] if worst_k_contingencies else [],
        critical_va_diff_degree=scoring_params.critical_va_diff_degree,
        critical_voltage_jump_percent=scoring_params.critical_voltage_jump_percent,
    )
    for disc_idx in range(len(action_set.disconnectable_branches)):
        disconnections = [disc_idx]
        split_topology = ACOptimTopology(
            actions=[],
            disconnections=disconnections,
            pst_setpoints=None,
            unsplit=False,
            timestep=0,
            strategy_hash=b"split",
            optimization_id="test",
            optimizer_type=OptimizerType.AC,
            fitness=0.0,
            metrics={},
            worst_k_contingency_cases=worst_k_contingencies[0] if worst_k_contingencies else [],
        )
        split_result = score_strategy_worst_k(
            topology=split_topology,
            runner=unsplit_runner,
            loadflow_results_unsplit=loadflow_results_unsplit,
            metrics_unsplit=metrics_unsplit,
            scoring_params=scoring_params,
        )
        convergence_success = (
            split_result.metrics.extra_scores["non_converging_loadflows"]
            <= metrics_unsplit_worst_k.extra_scores["non_converging_loadflows"]
        )
        overload_success = (
            split_result.metrics.extra_scores["overload_current_permanent_n_1"]
            <= metrics_unsplit_worst_k.extra_scores["overload_current_permanent_n_1"]
        )
        branch_count_success = (
            split_result.metrics.extra_scores["critical_branch_count_permanent_n_1"]
            <= metrics_unsplit_worst_k.extra_scores["critical_branch_count_permanent_n_1"]
        )
        if all([convergence_success, overload_success, branch_count_success]):
            assert split_result.rejection_reason is None, (
                "Expected split topology to be accepted when unsplit metrics are recomputed correctly."
            )
        elif not convergence_success:
            assert split_result.rejection_reason.criterion == "convergence", (
                "Expected split topology to be rejected due to non-converging cases."
            )
        elif not overload_success:
            assert split_result.rejection_reason.criterion == "overload-current", (
                "Expected split topology to be rejected due to overload energy."
            )
        elif not branch_count_success:
            assert split_result.rejection_reason.criterion == "critical-branch-count", (
                "Expected split topology to be rejected due to critical branch count."
            )
        else:
            assert split_result.rejection_reason is not None, (
                "Expected split topology to be rejected when unsplit metrics are recomputed correctly."
            )


def test_two_stage_scoring_with_violation_table_equals_a_full_run(grid_folder: Path) -> None:
    """Scoring the worst contingencies first and the remaining ones later gives the metrics of one full run.

    The AC optimizer merges the two stages, so the violation tables of both have to be merged without losing a
    contingency, and the base case of the first stage has to stay the N-0 reference.
    """
    case_path = grid_folder / "complex_grid"
    nminus1_definition = load_nminus1_definition(case_path / PREPROCESSING_PATHS["nminus1_definition_file_path"])
    runner = PowsyblRunner(use_limit_violations=True)
    runner.load_base_grid(case_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    runner.store_action_set(
        load_action_set(
            case_path / PREPROCESSING_PATHS["action_set_file_path"],
            case_path / PREPROCESSING_PATHS["action_set_diff_path"],
        )
    )
    runner.store_nminus1_definition(nminus1_definition)
    # With the default Newton-Raphson tolerance a contingency converges to slightly different points (up to ~0.3%)
    # depending on the other contingencies of the run, which is solver noise and not a merge difference.
    for lf_params in (runner.lf_params, runner.security_analysis_params.load_flow_parameters):
        lf_params.provider_parameters["newtonRaphsonConvEpsPerEq"] = "1e-10"
    topology = ACOptimTopology(
        actions=[],
        disconnections=[0],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"split",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=[],
    )
    base_case_id = nminus1_definition.base_case.id
    outage_ids = [contingency.id for contingency in nminus1_definition.contingencies if not contingency.is_basecase()]
    first_stage = [base_case_id, *outage_ids[:5]]
    thresholds = {"critical_voltage_jump_percent": 5.0, "critical_va_diff_degree": 20.0}

    first_stage_loadflow, _, _ = compute_loadflow_and_metrics(
        runner=runner,
        topology=topology,
        base_case_id=base_case_id,
        cases_subset=first_stage,
        limit_scope="permanent",
        **thresholds,
    )
    two_stage_loadflow, two_stage_metrics = compute_remaining_loadflows(
        runner=runner,
        topology=topology,
        base_case_id=base_case_id,
        loadflows_subset=first_stage_loadflow,
        cases_subset=first_stage,
        limit_scope="permanent",
        **thresholds,
    )
    full_loadflow, _, full_metrics = compute_loadflow_and_metrics(
        runner=runner, topology=topology, base_case_id=base_case_id, limit_scope="permanent", **thresholds
    )

    solver_tolerance = 1e-6
    assert full_metrics.extra_scores["overload_current_permanent_n_1"] > 0, "the topology has N-1 overloads to compare"
    assert two_stage_metrics.fitness == pytest.approx(full_metrics.fitness, rel=solver_tolerance)
    assert two_stage_metrics.extra_scores == pytest.approx(full_metrics.extra_scores, rel=solver_tolerance)
    violation_key = ["contingency", "element", "side", "limit_type", "limit_name"]
    pl.testing.assert_frame_equal(
        two_stage_loadflow.branch_violations.collect().sort(violation_key),
        full_loadflow.branch_violations.collect().sort(violation_key),
        rel_tol=solver_tolerance,
    )
    pl.testing.assert_frame_equal(
        two_stage_loadflow.converged.collect().sort("contingency"), full_loadflow.converged.collect().sort("contingency")
    )


def test_compute_metrics_single_timestep_uses_configured_voltage_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    loadflow = Mock(spec=LoadflowResultsPolars)
    loadflow.converged = pl.DataFrame({"status": []}).lazy()
    loadflow.node_results = pl.LazyFrame()
    loadflow.uses_limit_violations = False

    def fake_compute_metrics_lfs(**kwargs):
        assert kwargs["critical_va_diff_threshold"] == 12.0
        return {
            "overload_current_artificial_limit_n_1": 1.0,
            "critical_branch_count_artificial_limit_n_1": 0.0,
            "critical_va_diff_count_n_1": 2.0,
            "voltage_jump_count_n_1": 4.0,
        }

    monkeypatch.setattr("toop_engine_topology_optimizer.ac.scoring_functions.compute_metrics_lfs", fake_compute_metrics_lfs)

    metrics = compute_metrics_single_timestep(
        actions=[],
        disconnections=[],
        loadflow=loadflow,
        topology_metrics={},
        base_case_id="BASECASE",
        critical_voltage_jump_percent=7.5,
        critical_va_diff_degree=12.0,
    )

    assert metrics.extra_scores["voltage_jump_count_n_1"] == 4.0
    assert metrics.extra_scores["critical_va_diff_count_n_1"] == 2.0


def test_compute_metrics_single_timestep_adds_the_topology_metrics_and_prefers_them_to_the_index_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loadflow = Mock(spec=LoadflowResultsPolars)
    loadflow.converged = pl.DataFrame({"status": []}).lazy()
    loadflow.uses_limit_violations = False
    monkeypatch.setattr(
        "toop_engine_topology_optimizer.ac.scoring_functions.compute_metrics_lfs",
        lambda **_kwargs: {
            "overload_current_artificial_limit_n_1": 1.0,
            "critical_branch_count_artificial_limit_n_1": 0.0,
        },
    )

    metrics = compute_metrics_single_timestep(
        actions=[3],
        disconnections=[],
        loadflow=loadflow,
        topology_metrics={"switching_distance": 3.0, "disconnected_branches": 1.0},
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=20.0,
    )

    assert metrics.extra_scores["switching_distance"] == 3
    assert metrics.extra_scores["disconnected_branches"] == 1
    assert metrics.extra_scores["split_subs"] == 1


def test_evaluate_acceptance_compares_overload_current_not_overload_energy() -> None:
    """The acceptance compares the overload current, whether or not the metrics also have an overload energy."""
    metrics_unsplit = Metrics(
        fitness=100.0,
        extra_scores={
            "non_converging_loadflows": 0,
            "overload_energy_artificial_limit_n_1": 10.0,
            "overload_current_artificial_limit_n_1": 100.0,
        },
    )

    def split(overload_current: float, overload_energy: float | None = None) -> Metrics:
        extra_scores = {"non_converging_loadflows": 0, "overload_current_artificial_limit_n_1": overload_current}
        if overload_energy is not None:
            extra_scores["overload_energy_artificial_limit_n_1"] = overload_energy
        return Metrics(fitness=overload_current, extra_scores=extra_scores)

    assert evaluate_acceptance(split(90.0), metrics_unsplit, reject_overload_threshold=0.95) is None
    # An overload energy that got worse does not matter, the current improved
    assert evaluate_acceptance(split(90.0, overload_energy=50.0), metrics_unsplit, reject_overload_threshold=0.95) is None
    rejection = evaluate_acceptance(split(99.0), metrics_unsplit, reject_overload_threshold=0.95)
    assert rejection is not None
    assert (rejection.criterion, rejection.value_after, rejection.value_before) == ("overload-current", 99.0, 100.0)


def test_evaluate_acceptance_skips_voltage_rejection_without_voltage_metrics() -> None:
    """The violation table has no voltage metrics, so the critical voltage rejection is skipped for it."""
    scores = {"non_converging_loadflows": 0, "overload_current_artificial_limit_n_1": 1.0}
    with_voltage = {**scores, "voltage_jump_count_n_1": 0, "critical_va_diff_count_n_1": 0}
    metrics_unsplit = Metrics(fitness=1.0, extra_scores=with_voltage)

    rejection = evaluate_acceptance(
        Metrics(fitness=1.0, extra_scores=scores),
        metrics_unsplit,
        reject_overload_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert rejection is None

    rejection = evaluate_acceptance(
        Metrics(fitness=1.0, extra_scores={**with_voltage, "voltage_jump_count_n_1": 5}),
        metrics_unsplit,
        reject_overload_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert rejection is not None and rejection.criterion == "voltage-magnitude"


def test_evaluate_acceptance_identical_metrics():
    metrics_unsplit = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 5,
            "overload_current_artificial_limit_n_1": 50.0,
            "critical_branch_count_artificial_limit_n_1": 10,
            "voltage_jump_count_n_1": 4,
            "critical_va_diff_count_n_1": 6,
        },
    )
    # Check identical values
    metrics_split = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 5,
            "overload_current_artificial_limit_n_1": 50.0,
            "critical_branch_count_artificial_limit_n_1": 10,
            "voltage_jump_count_n_1": 4,
            "critical_va_diff_count_n_1": 6,
        },
    )
    # Accepted if thresholds == 1.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert reason is None, "Results rejected although they are the same as before and thresholds is exactly 1."
    # Not accepted if any thresholds < 1.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=0.9,
        reject_overload_threshold=0.9,
        reject_critical_branch_threshold=0.9,
        reject_voltage_jump_threshold=0.9,
        reject_critical_va_diff_threshold=0.9,
        enable_critical_voltage_rejection=True,
    )
    assert reason is not None, "Results rejected although they are the same as before and thresholds is below 1."
    assert reason.criterion == "convergence"

    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=0.9,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert reason is not None, "Results rejected although they are just as good and convergence thresholds below 1."
    assert reason.criterion == "convergence"
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=0.9,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert reason is not None, "Results rejected although they are just as good and overload thresholds below 1."
    assert reason.criterion == "overload-current"

    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=0.9,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert reason is not None, "Results rejected although they are just as good and crit branch thresholds below 1."
    assert reason.criterion == "critical-branch-count"

    # Accepted if thresholds > 1.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.1,
        reject_overload_threshold=1.1,
        reject_critical_branch_threshold=1.1,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
    )
    assert reason is None, "Results rejected although they are just as good and thresholds above 1."


def test_evaluate_acceptance_improved_metrics():
    metrics_unsplit = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 10,
            "overload_current_artificial_limit_n_1": 100.0,
            "critical_branch_count_artificial_limit_n_1": 10,
            "voltage_jump_count_n_1": 10,
            "critical_va_diff_count_n_1": 10,
        },
    )
    # Check identical values
    metrics_split = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 9,
            "overload_current_artificial_limit_n_1": 90,
            "critical_branch_count_artificial_limit_n_1": 9,
            "voltage_jump_count_n_1": 9,
            "critical_va_diff_count_n_1": 9,
        },
    )
    # Accepted if thresholds == 1.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert reason is None, "Results rejected although they are the same as before and thresholds is exactly 1."
    # Accepted if all thresholds=0.9.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=0.9,
        reject_overload_threshold=0.9,
        reject_critical_branch_threshold=0.9,
        reject_voltage_jump_threshold=0.9,
        reject_critical_va_diff_threshold=0.9,
        enable_critical_voltage_rejection=True,
    )
    assert reason is None, "Results not accepted although they improved by exactly 10 percent and thresholds is 0.9."

    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=0.8,
        reject_overload_threshold=0.8,
        reject_critical_branch_threshold=0.8,
        reject_voltage_jump_threshold=0.8,
        reject_critical_va_diff_threshold=0.8,
    )
    assert reason is not None, "Results accepted although they only improved by exactly 10 percent and thresholds is 0.8."
    assert reason.criterion == "convergence"

    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=0.8,
        reject_overload_threshold=0.8,
        reject_critical_branch_threshold=0.8,
        reject_voltage_jump_threshold=0.8,
        reject_critical_va_diff_threshold=0.8,
        enable_critical_voltage_rejection=True,
    )
    assert reason is not None, "Results accepted although they only improved by exactly 10 percent and thresholds is 0.8."
    assert reason.criterion == "convergence"

    # Accepted if thresholds > 1.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.1,
        reject_overload_threshold=1.1,
        reject_critical_branch_threshold=1.1,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
    )
    assert reason is None, "Results rejected although they are just as good and thresholds above 1."


def test_evaluate_acceptance_worse_metrics():
    metrics_unsplit = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 10,
            "overload_current_artificial_limit_n_1": 100.0,
            "critical_branch_count_artificial_limit_n_1": 10,
            "voltage_jump_count_n_1": 10,
            "critical_va_diff_count_n_1": 10,
        },
    )
    # Check identical values
    metrics_split = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 11,
            "overload_current_artificial_limit_n_1": 110,
            "critical_branch_count_artificial_limit_n_1": 11,
            "voltage_jump_count_n_1": 11,
            "critical_va_diff_count_n_1": 11,
        },
    )
    # Dont Accept if thresholds == 1.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.0,
        enable_critical_voltage_rejection=True,
    )
    assert reason is not None, "Results accepted although they are worse as before and thresholds is exactly 1."
    assert reason.criterion == "convergence"

    # Not Accepted if all thresholds=0.9.
    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=0.9,
        reject_overload_threshold=0.9,
        reject_critical_branch_threshold=0.9,
        reject_voltage_jump_threshold=0.9,
        reject_critical_va_diff_threshold=0.9,
        enable_critical_voltage_rejection=True,
    )
    assert reason is not None, "Results accepted although they got worse by exactly 10 percent and thresholds is 0.9."
    assert reason.criterion == "convergence"

    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.1,
        reject_overload_threshold=1.1,
        reject_critical_branch_threshold=1.1,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
    )
    assert reason is None, "Results not accepted although they only got worse by exactly 10 percent and thresholds is 1.1."


def test_evaluate_acceptance_rejects_voltage_jump_increase() -> None:
    metrics_unsplit = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 1,
            "overload_current_artificial_limit_n_1": 10.0,
            "critical_branch_count_artificial_limit_n_1": 1,
            "voltage_jump_count_n_1": 2,
            "critical_va_diff_count_n_1": 1,
        },
    )
    metrics_split = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 1,
            "overload_current_artificial_limit_n_1": 10.0,
            "critical_branch_count_artificial_limit_n_1": 1,
            "voltage_jump_count_n_1": 4,
            "critical_va_diff_count_n_1": 1,
        },
    )

    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
    )

    assert reason is not None
    assert reason.criterion == "voltage-magnitude"


def test_evaluate_acceptance_rejects_critical_va_diff_increase() -> None:
    metrics_unsplit = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 1,
            "overload_current_artificial_limit_n_1": 10.0,
            "critical_branch_count_artificial_limit_n_1": 1,
            "voltage_jump_count_n_1": 1,
            "critical_va_diff_count_n_1": 2,
        },
    )
    metrics_split = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 1,
            "overload_current_artificial_limit_n_1": 10.0,
            "critical_branch_count_artificial_limit_n_1": 1,
            "voltage_jump_count_n_1": 1,
            "critical_va_diff_count_n_1": 4,
        },
    )

    reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.1,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
    )

    assert reason is not None
    assert reason.criterion == "voltage-angle"


def test_evaluate_acceptance_zero_baseline_va_diff_respects_toggle() -> None:
    metrics_unsplit = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 1,
            "overload_current_artificial_limit_n_1": 10.0,
            "critical_branch_count_artificial_limit_n_1": 1,
            "voltage_jump_count_n_1": 1,
            "critical_va_diff_count_n_1": 0,
        },
    )
    metrics_split = Metrics(
        fitness=-1.0,
        extra_scores={
            "non_converging_loadflows": 1,
            "overload_current_artificial_limit_n_1": 10.0,
            "critical_branch_count_artificial_limit_n_1": 1,
            "voltage_jump_count_n_1": 1,
            "critical_va_diff_count_n_1": 1,
        },
    )

    accepted_reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=False,
    )

    rejected_reason = evaluate_acceptance(
        metrics_split=metrics_split,
        metrics_unsplit=metrics_unsplit,
        reject_convergence_threshold=1.0,
        reject_overload_threshold=1.0,
        reject_critical_branch_threshold=1.0,
        reject_voltage_jump_threshold=1.0,
        reject_critical_va_diff_threshold=1.1,
        enable_critical_voltage_rejection=True,
    )

    assert accepted_reason is None
    assert rejected_reason is not None
    assert rejected_reason.criterion == "voltage-angle"


def test_score_strategy_full_forwards_thresholds_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    topology = ACOptimTopology(
        actions=[1],
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=b"full-path",
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
        worst_k_contingency_cases=["c1"],
    )
    scoring_params = ACScoringParameters(
        reject_convergence_threshold=1.0,
        reject_overload_threshold=0.95,
        reject_critical_branch_threshold=1.1,
        reject_voltage_jump_threshold=0.7,
        reject_critical_va_diff_threshold=0.85,
        enable_critical_voltage_rejection=True,
        critical_voltage_jump_percent=7.5,
        critical_va_diff_degree=12.0,
        base_case_id="BASECASE",
        early_stop_validation=False,
    )

    split_metrics = Metrics(fitness=1.0, extra_scores={"overload_current_artificial_limit_n_1": 1.0})
    unsplit_metrics = Metrics(fitness=1.0, extra_scores={"overload_current_artificial_limit_n_1": 1.0})

    def fake_compute_loadflow_and_metrics(**kwargs):
        assert kwargs["critical_voltage_jump_percent"] == 7.5
        assert kwargs["critical_va_diff_degree"] == 12.0
        return Mock(spec=LoadflowResultsPolars), None, split_metrics

    def fake_evaluate_acceptance(**kwargs):
        assert kwargs["reject_voltage_jump_threshold"] == 0.7
        assert kwargs["reject_critical_va_diff_threshold"] == 0.85
        assert kwargs["enable_critical_voltage_rejection"] is True

    monkeypatch.setattr(
        "toop_engine_topology_optimizer.ac.scoring_functions.compute_loadflow_and_metrics",
        fake_compute_loadflow_and_metrics,
    )
    monkeypatch.setattr("toop_engine_topology_optimizer.ac.scoring_functions.evaluate_acceptance", fake_evaluate_acceptance)

    result = score_strategy_full(
        topology=topology,
        runner=Mock(spec=AbstractLoadflowRunner),
        metrics_unsplit=unsplit_metrics,
        scoring_params=scoring_params,
    )

    assert result.metrics == split_metrics


def test_compute_remaining_loadflows(grid_folder: Path) -> None:
    """Test the compute_remaining_loadflows function.

    This test verifies:
    1. The function correctly computes only the remaining contingencies not in the subset
    2. The function concatenates subset and remaining loadflows correctly
    3. The metrics are computed on the full combined set of loadflows
    4. All contingencies are present in the final result
    """
    action_set = load_action_set(
        grid_folder / "case14" / PREPROCESSING_PATHS["action_set_file_path"],
        grid_folder / "case14" / PREPROCESSING_PATHS["action_set_diff_path"],
    )
    nminus1_definition = load_nminus1_definition(
        grid_folder / "case14" / PREPROCESSING_PATHS["nminus1_definition_file_path"]
    )

    runner = PandapowerRunner()
    runner.load_base_grid(grid_folder / "case14" / PREPROCESSING_PATHS["grid_file_path_pandapower"])
    runner.store_action_set(action_set)
    runner.store_nminus1_definition(nminus1_definition)

    # Get all contingency IDs
    n_1_def = runner.get_nminus1_definition()
    all_case_ids = [cont.id for cont in n_1_def.contingencies]

    # Select subset of contingencies for the "early stopping" phase
    rng = np.random.default_rng(42)
    n_subset = min(5, len(all_case_ids))
    subset_case_ids = rng.choice(all_case_ids, size=n_subset, replace=False).tolist()

    # Create a strategy with some splits
    actions = random_actions(
        action_set=action_set,
        rng=rng,
        n_split_subs=2,
    )

    topology = ACOptimTopology(
        actions=actions,
        disconnections=[],
        pst_setpoints=None,
        unsplit=False,
        timestep=0,
        strategy_hash=bytes.fromhex("abcd1234"),
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={"overload_energy_permanent_n_1": 50.0},
        worst_k_contingency_cases=subset_case_ids,
    )

    # First compute the subset (simulating early stopping phase)
    lfs_subset, _, _ = compute_loadflow_and_metrics(
        limit_scope="permanent",
        runner=runner,
        topology=topology,
        base_case_id=None,
        cases_subset=subset_case_ids,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=20.0,
    )

    # Verify that subset only contains the specified contingencies
    subset_contingencies = lfs_subset.branch_results.select("contingency").unique().collect()["contingency"].to_list()
    # Remove None/basecase if present
    subset_contingencies = [c for c in subset_contingencies if c is not None]

    assert len(subset_contingencies) == n_subset, (
        f"Subset should contain exactly {n_subset} contingencies, but has {len(subset_contingencies)}"
    )
    for case_id in subset_case_ids:
        assert case_id in subset_contingencies, f"Subset should contain case {case_id}"

    # Now compute the remaining loadflows
    lfs_complete, metrics_complete = compute_remaining_loadflows(
        limit_scope="permanent",
        runner=runner,
        topology=topology,
        base_case_id=None,
        loadflows_subset=lfs_subset,
        cases_subset=subset_case_ids,
        critical_voltage_jump_percent=5.0,
        critical_va_diff_degree=20.0,
    )

    # Verify that the complete result contains all contingencies
    complete_contingencies = lfs_complete.branch_results.select("contingency").unique().collect()["contingency"].to_list()
    # Remove None/basecase if present
    complete_contingencies = [c for c in complete_contingencies if c is not None]

    # Should have all original contingencies
    assert len(complete_contingencies) >= len(all_case_ids), (
        f"Complete result should contain at least {len(all_case_ids)} contingencies, but has {len(complete_contingencies)}"
    )

    # Verify all original contingencies are present
    for case_id in all_case_ids:
        assert case_id in complete_contingencies, f"Complete result should contain case {case_id}"

    # Verify metrics were computed
    assert metrics_complete.fitness is not None, "Metrics should have fitness"
    assert "overload_current_permanent_n_1" in metrics_complete.extra_scores, (
        "Metrics should contain overload_current_permanent_n_1"
    )

    # Verify that the metrics reflect the full set of contingencies, not just the subset
    # The complete metrics should account for all contingencies
    assert "critical_branch_count_permanent_n_1" in metrics_complete.extra_scores
    assert "non_converging_loadflows" in metrics_complete.extra_scores


def test_compute_loadflow_and_metrics_and_compute_remaining_loadflows_restore_the_nminus1_definition_when_the_loadflow_raises(
    grid_folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both stages narrow the N-1 definition of a reused runner, so both must restore it when the loadflow raises."""
    runner = PandapowerRunner()
    runner.load_base_grid(grid_folder / "case14" / PREPROCESSING_PATHS["grid_file_path_pandapower"])
    runner.store_action_set(
        load_action_set(
            grid_folder / "case14" / PREPROCESSING_PATHS["action_set_file_path"],
            grid_folder / "case14" / PREPROCESSING_PATHS["action_set_diff_path"],
        )
    )
    runner.store_nminus1_definition(
        load_nminus1_definition(grid_folder / "case14" / PREPROCESSING_PATHS["nminus1_definition_file_path"])
    )
    all_case_ids = [contingency.id for contingency in runner.get_nminus1_definition().contingencies]

    def raise_error(*_args, **_kwargs) -> None:
        raise ValueError("The topology can not be applied")

    monkeypatch.setattr(runner, "run_ac_loadflow", raise_error)
    topology = ACOptimTopology(
        actions=[],
        disconnections=[],
        pst_setpoints=None,
        unsplit=True,
        timestep=0,
        strategy_hash=bytes.fromhex("abcd1234"),
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=0.0,
        metrics={},
    )

    with pytest.raises(ValueError, match="can not be applied"):
        compute_loadflow_and_metrics(
            runner=runner,
            topology=topology,
            base_case_id=None,
            critical_voltage_jump_percent=5.0,
            critical_va_diff_degree=20.0,
            cases_subset=all_case_ids[:2],
        )
    case_ids_after_worst_k_stage = [contingency.id for contingency in runner.get_nminus1_definition().contingencies]

    with pytest.raises(ValueError, match="can not be applied"):
        compute_remaining_loadflows(
            runner=runner,
            topology=topology,
            base_case_id=None,
            loadflows_subset=Mock(spec=LoadflowResultsPolars),
            cases_subset=all_case_ids[:2],
            critical_voltage_jump_percent=5.0,
            critical_va_diff_degree=20.0,
        )
    case_ids_after_remaining_stage = [contingency.id for contingency in runner.get_nminus1_definition().contingencies]

    assert case_ids_after_worst_k_stage == all_case_ids
    assert case_ids_after_remaining_stage == all_case_ids
