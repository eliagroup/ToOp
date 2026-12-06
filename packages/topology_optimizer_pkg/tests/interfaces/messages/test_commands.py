# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

import json
import math
import warnings
from collections import UserList

import pytest
from toop_engine_topology_optimizer.interfaces.messages.commands import (
    Command,
    StartOptimizationCommand,
)
from toop_engine_topology_optimizer.interfaces.messages.commons import Framework, GridFile, OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.dc_params import (
    BatchedMEParameters,
    DCOptimizerParameters,
    DescriptorDef,
    LoadflowSolverParameters,
    TargetMetric,
)
from toop_engine_topology_optimizer.interfaces.messages.heartbeats import Heartbeat, IdleHeartbeat
from toop_engine_topology_optimizer.interfaces.messages.results import OptimizationStoppedResult, Result


def test_target_metrics_accepts_legacy_pairs() -> None:
    # From a JSON string, as old stored configs and Kafka messages arrive
    params = BatchedMEParameters.model_validate_json(
        '{"target_metrics": [["split_subs", 2.0], ["overload_energy_artificial_limit_n_1", 1]]}'
    )
    assert params.target_metrics == (
        TargetMetric(metric="split_subs", weight=2.0),
        TargetMetric(metric="overload_energy_artificial_limit_n_1", weight=1.0),
    )

    # From python lists and tuples
    params = BatchedMEParameters.model_validate(
        {"target_metrics": [["split_subs", 2.0], ("overload_energy_artificial_limit_n_1", 1)]}
    )
    assert params.target_metrics == (
        TargetMetric(metric="split_subs", weight=2.0),
        TargetMetric(metric="overload_energy_artificial_limit_n_1", weight=1.0),
    )

    # From other sequence types, as handed over by config loaders such as OmegaConf
    params = BatchedMEParameters.model_validate({"target_metrics": UserList([UserList(["split_subs", 2.0])])})
    assert params.target_metrics == (TargetMetric(metric="split_subs", weight=2.0),)


def test_target_metrics_warns_only_when_legacy_pair_given() -> None:
    with pytest.warns(DeprecationWarning, match="pair is deprecated"):
        BatchedMEParameters.model_validate({"target_metrics": [["split_subs", 2.0]]})

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        BatchedMEParameters.model_validate({"target_metrics": [{"metric": "split_subs", "weight": 2.0}]})


def test_target_metrics_serialises_as_objects_when_dumped() -> None:
    params = BatchedMEParameters(target_metrics=(TargetMetric(metric="split_subs", weight=2.0),))

    dumped = json.loads(params.model_dump_json())

    assert dumped["target_metrics"] == [{"metric": "split_subs", "weight": 2.0}]
    assert BatchedMEParameters.model_validate_json(params.model_dump_json()) == params


def test_target_metrics_rejects_unknown_metric_and_wrong_length() -> None:
    with pytest.raises(ValueError):
        BatchedMEParameters.model_validate({"target_metrics": [["not_a_metric", 1.0]]})
    with pytest.raises(ValueError):
        BatchedMEParameters.model_validate({"target_metrics": [["split_subs", 1.0, 2.0]]})


def test_target_metric_tuples_returns_hashable_pairs_when_called() -> None:
    params = BatchedMEParameters(
        target_metrics=(TargetMetric(metric="split_subs", weight=2.0), TargetMetric(metric="fitness", weight=0.5))
    )

    assert params.target_metric_tuples() == (("split_subs", 2.0), ("fitness", 0.5))
    assert isinstance(hash(params.target_metric_tuples()), int)
    assert isinstance(hash(params.target_metrics), int)


def test_infer_missing_observed_metrics():
    # Test case where target metrics are already in observed metrics
    params = BatchedMEParameters(
        target_metrics=(("overload_energy_artificial_limit_n_1", 1.0),),
        observed_metrics=("overload_energy_artificial_limit_n_1", "max_flow_artificial_limit_n_0"),
    )
    assert "overload_energy_artificial_limit_n_1" in params.observed_metrics

    # Test case where target metrics are not in observed metrics
    params = BatchedMEParameters(
        target_metrics=(("overload_energy_artificial_limit_n_1", 1.0),),
        observed_metrics=("max_flow_artificial_limit_n_0",),
    )
    assert "overload_energy_artificial_limit_n_1" in params.observed_metrics

    # Test case where descriptor metrics are not in observed metrics
    params = BatchedMEParameters(
        target_metrics=(("overload_energy_artificial_limit_n_1", 1.0),),
        observed_metrics=("max_flow_artificial_limit_n_0",),
        me_descriptors=(DescriptorDef(metric="underload_energy_artificial_limit_n_0", num_cells=1),),
    )
    assert "underload_energy_artificial_limit_n_0" in params.observed_metrics

    # Test case where both target and descriptor metrics are not in observed metrics
    params = BatchedMEParameters(
        target_metrics=(("overload_energy_artificial_limit_n_1", 1.0),),
        observed_metrics=("max_flow_artificial_limit_n_0",),
        me_descriptors=(DescriptorDef(metric="underload_energy_artificial_limit_n_0", num_cells=1),),
    )
    assert "overload_energy_artificial_limit_n_1" in params.observed_metrics
    assert "underload_energy_artificial_limit_n_0" in params.observed_metrics

    params = BatchedMEParameters(
        target_metrics=(("pst_switching_distance_squared", 1.0),),
        observed_metrics=("max_flow_artificial_limit_n_0",),
    )
    assert "pst_switching_distance_squared" in params.observed_metrics


def test_deserialization():
    with pytest.raises(ValueError):
        StartOptimizationCommand(
            optimization_id="test",
            grid_files=[GridFile(framework=Framework.PANDAPOWER, grid_folder="test", coupling="tight")],
        )

    command = Command(
        command=StartOptimizationCommand(
            optimization_id="test",
            grid_files=[
                GridFile(
                    framework=Framework.PANDAPOWER,
                    grid_folder="test",
                )
            ],
        )
    )

    serialized = command.model_dump()
    del serialized["command"]["dc_params"]["ga_config"]["add_split_prob"]
    json_serialized = json.dumps(serialized)

    parsed = Command.model_validate_json(json_serialized)
    assert isinstance(parsed.command, StartOptimizationCommand)

    result = Result(
        optimization_id="test",
        optimizer_type=OptimizerType.DC,
        instance_id="joghurt",
        result=OptimizationStoppedResult(reason="error", message="JAX initialization failed"),
    )
    serialized = result.model_dump_json()
    parsed = Result.model_validate_json(serialized)
    assert isinstance(parsed.result, OptimizationStoppedResult)
    assert parsed.result.message == "JAX initialization failed"

    heartbeat = Heartbeat(optimizer_type=OptimizerType.DC, instance_id="joghurt", message=IdleHeartbeat())
    serialized = heartbeat.model_dump_json()
    parsed = Heartbeat.model_validate_json(serialized)
    assert isinstance(parsed.message, IdleHeartbeat)


def test_max_num_splits_versus_split_subs_descriptor() -> None:
    # Test validator catches mismatch in max_num_splits versus num_cell-1
    # in MeDescriptor `split_subs`
    params = BatchedMEParameters(
        me_descriptors=(DescriptorDef(metric="split_subs", num_cells=5),),
    )
    lf_params = LoadflowSolverParameters(max_num_splits=3)
    with pytest.raises(ValueError):
        _ = DCOptimizerParameters(ga_config=params, loadflow_solver_config=lf_params)

    # Edge case
    params = BatchedMEParameters(
        me_descriptors=(DescriptorDef(metric="split_subs", num_cells=10),),
    )
    lf_params = LoadflowSolverParameters(max_num_splits=9)
    _ = DCOptimizerParameters(ga_config=params, loadflow_solver_config=lf_params)


def test_me_descriptors_not_empty() -> None:
    # MeDescriptors should not be set to empty set
    with pytest.raises(ValueError):
        _ = BatchedMEParameters(
            me_descriptors=(),
        )


def test_pst_mutation_enabled_consistently() -> None:
    # The PST mutation is enabled by default, so it takes effect as soon as the PSTs are optimized
    defaults = BatchedMEParameters()
    assert defaults.pst_mutation_sigma > 0.0
    assert defaults.pst_mutation_probability > 0.0

    # Fully enabled, with and without resets
    _ = BatchedMEParameters(pst_mutation_sigma=2.0, pst_mutation_probability=0.2)
    _ = BatchedMEParameters(pst_mutation_sigma=2.0, pst_mutation_probability=0.2, pst_reset_probability=0.1)

    # Fully disabled
    _ = BatchedMEParameters(pst_mutation_sigma=0.0, pst_mutation_probability=0.0, pst_reset_probability=0.0)

    # A sigma of 0 disables the mutation, so the other parameters must be 0 as well
    with pytest.raises(ValueError):
        _ = BatchedMEParameters(pst_mutation_sigma=0.0)
    with pytest.raises(ValueError):
        _ = BatchedMEParameters(pst_mutation_sigma=0.0, pst_mutation_probability=0.0, pst_reset_probability=0.1)

    # The same holds for a mutation probability of 0
    with pytest.raises(ValueError):
        _ = BatchedMEParameters(pst_mutation_probability=0.0)
    with pytest.raises(ValueError):
        _ = BatchedMEParameters(pst_mutation_sigma=2.0, pst_mutation_probability=0.0, pst_reset_probability=0.1)


def test_busbar_penalty_overrides_are_serialized() -> None:
    params = BatchedMEParameters(
        enable_bb_outage=True,
        bb_outage_as_nminus1=False,
        clip_bb_outage_penalty=True,
        bb_outage_more_islands_penalty=75.0,
    )

    payload = params.model_dump()

    assert payload["enable_bb_outage"] is True
    assert payload["bb_outage_as_nminus1"] is False
    assert payload["clip_bb_outage_penalty"] is True
    assert math.isclose(payload["bb_outage_more_islands_penalty"], 75.0)
