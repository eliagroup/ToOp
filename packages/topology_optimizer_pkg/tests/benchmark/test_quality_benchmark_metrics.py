# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""Unit tests of the evaluation in the quality benchmark, on hand-made strategies."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from toop_engine_topology_optimizer.ac.scoring_functions import INF_FITNESS
from toop_engine_topology_optimizer.interfaces.messages.ac_params import ACGAParameters
from toop_engine_topology_optimizer.interfaces.messages.results import Metrics, Topology, TopologyRejectionReason
from toop_engine_topology_optimizer.pipeline import ACScore, DCSearchResult, FoundTopology

AC_UNSPLIT_FITNESS = 100.0


@pytest.fixture(scope="module")
def benchmark() -> ModuleType:
    """The benchmark script, which is not part of a package."""
    path = Path(__file__).parents[4] / "toop-engine-benchmark" / "quality_benchmark.py"
    spec = importlib.util.spec_from_file_location("quality_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def results() -> tuple[DCSearchResult, list[ACScore]]:
    """Five strategies with the DC/AC improvements 40/10, 20/50, 10/failed, -10/5 and -20/-30."""
    dc_fitness = [-60.0, -80.0, -90.0, -110.0, -120.0]
    ac_fitness = [90.0, 50.0, INF_FITNESS, 95.0, 130.0]
    found = [
        FoundTopology(
            epoch=1,
            topology=Topology(
                actions=[index],
                disconnections=[],
                pst_setpoints=None,
                metrics=Metrics(fitness=fitness, extra_scores={"split_subs": 1}),
            ),
        )
        for index, fitness in enumerate(dc_fitness)
    ]
    error = TopologyRejectionReason(criterion="error", value_after=0.0, value_before=0.0, threshold=0.0)
    scores = [
        ACScore(
            metrics=Metrics(fitness=fitness, extra_scores={"split_subs": 1}),
            rejection_reason=error if fitness == INF_FITNESS else None,
        )
        for fitness in ac_fitness
    ]
    unsplit = Metrics(fitness=-100.0, extra_scores={})
    return DCSearchResult(unsplit=unsplit, found=found, n_epochs=1), scores


def test_mismatch_metrics_counts_failed_validation_as_worse_when_dc_improves(
    benchmark: ModuleType, results: tuple[DCSearchResult, list[ACScore]]
) -> None:
    strategies = benchmark.strategy_table("grid", results[0], AC_UNSPLIT_FITNESS, results[1])

    assert strategies["dc_improvement"].tolist() == [40, 20, 10, -10, -20]
    assert strategies["ac_improvement"].tolist() == pytest.approx([10, 50, float("nan"), 5, -30], nan_ok=True)
    metrics = benchmark.mismatch_metrics(strategies)
    assert metrics["dc_better_ac_better"] == 2
    assert metrics["dc_better_ac_worse"] == 1
    assert metrics["dc_worse_ac_better"] == 1
    assert metrics["dc_worse_ac_worse"] == 1
    assert metrics["confirmed_ratio"] == pytest.approx(2 / 3)
    assert metrics["spearman_dc_better"] == pytest.approx(-1.0)


@pytest.mark.parametrize(("flag", "never_first"), [(True, 0), (False, 2)])
def test_replay_selection_never_starts_with_least_preferred_strategy_when_flag_is_set(
    benchmark: ModuleType, results: tuple[DCSearchResult, list[ACScore]], flag: bool, never_first: int
) -> None:
    """The flag prefers the lowest DC fitness and gives the best DC strategy no weight.

    Without the flag, the scores are shifted by the lowest one, so the worst DC strategy gets no weight.
    """
    orders = [benchmark.replay_selection(*results, ACGAParameters(), flag, seed) for seed in range(50)]

    assert all(sorted(order) == [0, 1, 2] for order in orders)
    assert never_first not in {order[0] for order in orders}


def test_selection_metrics_reports_position_and_reached_share_when_best_is_picked_late(benchmark: ModuleType) -> None:
    strategies = pd.DataFrame({"strategy_id": [0, 1, 2], "ac_improvement": [10.0, 50.0, float("nan")]})
    orders = {True: [2, 0, 1], False: [1, 0, 2]}
    benchmark_replay, benchmark.replay_selection = (
        benchmark.replay_selection,
        lambda _dc, _scores, _config, flag, _seed: orders[flag],
    )
    try:
        table = benchmark.selection_table("grid", None, [], strategies, ACGAParameters(), seeds=2)
    finally:
        benchmark.replay_selection = benchmark_replay

    late = table[(table["lower_scores_are_better"]) & (table["seed"] == 0)]
    assert late["best_share"].tolist() == pytest.approx([0.0, 0.2, 1.0])
    metrics = benchmark.selection_metrics(table)
    assert metrics["lower_scores_are_better"]["median_position_of_best_ac_strategy"] == 3
    assert metrics["higher_scores_are_better"]["median_position_of_best_ac_strategy"] == 1
    assert metrics["higher_scores_are_better"]["mean_best_share_after_picks"][1] == 1.0
