# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

from copy import deepcopy
from unittest.mock import Mock

import pytest
from sqlmodel import Session, select
from toop_engine_contingency_analysis.ac_loadflow_service.kafka_client import LongRunningKafkaConsumer
from toop_engine_interfaces.messages.preprocess.preprocess_results import DynamicInformationStats
from toop_engine_interfaces.messages.protobuf_message_factory import serialize_message
from toop_engine_topology_optimizer.ac.listener import finish_optimization, poll_results_topic
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology
from toop_engine_topology_optimizer.interfaces.messages.commons import OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.results import (
    Metrics,
    OptimizationStartedResult,
    OptimizationStoppedResult,
    Result,
    Strategy,
    TopologyPushResult,
)
from toop_engine_topology_optimizer.interfaces.messages.results import Topology as MessageTopology


@pytest.fixture
def result() -> Result:
    return Result(
        optimization_id="test",
        optimizer_type=OptimizerType.DC,
        result=TopologyPushResult(
            strategy=Strategy(
                timesteps=[
                    MessageTopology(
                        actions=[1, 2, 555],
                        disconnections=[0, 1],
                        pst_setpoints=[1, 2, 3, 4],
                        metrics=Metrics(
                            fitness=0.5,
                            extra_scores={"overload_energy_artificial_limit_n_1": 123.4},
                        ),
                    ),
                    MessageTopology(
                        actions=[1, 2, 3],
                        disconnections=[0, 1],
                        pst_setpoints=[1, 2, 3, 4],
                        metrics=Metrics(
                            fitness=0.5,
                            extra_scores={"overload_energy_artificial_limit_n_1": 123.4},
                        ),
                    ),
                ],
            )
        ),
    )


def test_finish_optimization(session: Session) -> None:
    # Add a test topology to the database that belongs to the optimization we will finish
    topo = ACOptimTopology(
        actions=[5, 6, 7],
        disconnections=[0, 1],
        pst_setpoints=[0, 0, 0, 0],
        unsplit=False,
        timestep=0,
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        strategy_hash=bytes.fromhex("deadbeef"),
        fitness=0.5,
        metrics={"overload_energy_artificial_limit_n_1": 123.4},
    )
    session.add(topo)
    session.commit()

    # Finish the optimization
    finish_optimization(session, "test", OptimizerType.AC)

    # Check that the topology has been deleted from the database
    topologies = session.exec(select(ACOptimTopology)).all()
    assert len(topologies) == 0


def test_poll_results_topic(result: Result, session: Session) -> None:
    # Add a test topology to possibly confuse the processor
    topo = ACOptimTopology(
        actions=[5, 6, 7],
        disconnections=[0, 1],
        pst_setpoints=[0, 0, 0, 0],
        unsplit=False,
        timestep=0,
        optimization_id="test",
        optimizer_type=OptimizerType.DC,
        strategy_hash=bytes.fromhex("deadbeef"),
        fitness=0.5,
        metrics={"overload_energy_artificial_limit_n_1": 123.4},
    )
    session.add(topo)
    session.commit()

    consumer = Mock(spec=LongRunningKafkaConsumer)
    message = Mock()
    message.value.return_value = serialize_message(result.model_dump_json())
    consumer.consume.return_value = [message]
    processed, _stopped_optimization_ids = poll_results_topic(db=session, consumer=consumer, first_poll=True)
    assert processed == {"test": 2}

    topologies = session.exec(select(ACOptimTopology)).all()
    assert len(topologies) == 3
    assert topologies[1].actions == [1, 2, 555]
    assert topologies[1].disconnections == [0, 1]
    assert topologies[1].pst_setpoints == [1, 2, 3, 4]
    assert topologies[1].fitness == 0.5
    assert topologies[1].metrics == {"overload_energy_artificial_limit_n_1": 123.4}
    assert topologies[1].timestep == 0

    assert topologies[2].actions == [1, 2, 3]
    assert topologies[2].disconnections == [0, 1]
    assert topologies[2].pst_setpoints == [1, 2, 3, 4]
    assert topologies[2].fitness == 0.5
    assert topologies[2].metrics == {"overload_energy_artificial_limit_n_1": 123.4}
    assert topologies[2].timestep == 1

    assert topologies[1].strategy_hash == topologies[2].strategy_hash

    # Running it a second time should not add any new topologies
    processed, _stopped_optimization_ids = poll_results_topic(db=session, consumer=consumer, first_poll=True)
    assert len(processed) == 0
    topologies = session.exec(select(ACOptimTopology)).all()
    assert len(topologies) == 3


def test_poll_results_topic_optimization_started_result(result: Result, session: Session) -> None:
    # Should handle OptimizationStartedResult messages
    result.result = OptimizationStartedResult(
        initial_topology=result.result.strategy, initial_stats=[DynamicInformationStats()]
    )

    consumer = Mock(spec=LongRunningKafkaConsumer)
    message = Mock()
    message.value.return_value = serialize_message(result.model_dump_json())
    consumer.consume.return_value = [message]

    processed, _stopped_optimization_ids = poll_results_topic(db=session, consumer=consumer, first_poll=True)
    assert processed == {"test": 2}

    topologies = session.exec(select(ACOptimTopology)).all()
    assert len(topologies) == 2
    assert topologies[0].actions == [1, 2, 555]
    assert topologies[0].disconnections == [0, 1]
    assert topologies[0].pst_setpoints == [1, 2, 3, 4]
    assert topologies[0].fitness == 0.5
    assert topologies[0].metrics == {"overload_energy_artificial_limit_n_1": 123.4}
    assert topologies[0].timestep == 0

    assert topologies[1].actions == [1, 2, 3]
    assert topologies[1].disconnections == [0, 1]
    assert topologies[1].pst_setpoints == [1, 2, 3, 4]
    assert topologies[1].fitness == 0.5
    assert topologies[1].metrics == {"overload_energy_artificial_limit_n_1": 123.4}
    assert topologies[1].timestep == 1


def test_poll_results_topic_optimization_stopped(result: Result, session: Session) -> None:
    # Should handle OptimizationStoppedResult messages
    result = deepcopy(result)
    result.result = OptimizationStoppedResult(reason="error", initial_stats=[DynamicInformationStats()])
    result.optimization_id = "test_stopped"
    consumer = Mock(spec=LongRunningKafkaConsumer)
    message = Mock()
    message.value.return_value = serialize_message(result.model_dump_json())
    consumer.consume.return_value = [message]

    processed, stopped_optimizations = poll_results_topic(db=session, consumer=consumer, first_poll=True)
    assert stopped_optimizations["test_stopped"].reason == "error"


def test_poll_results_topic_preserves_dc_topology_count_when_optimization_stops_in_same_batch(
    result: Result, session: Session
) -> None:
    stopped_result = deepcopy(result)
    stopped_result.result = OptimizationStoppedResult(reason="converged", message="runtime limit")

    consumer = Mock(spec=LongRunningKafkaConsumer)
    topology_message = Mock()
    topology_message.value.return_value = serialize_message(result.model_dump_json())
    stopped_message = Mock()
    stopped_message.value.return_value = serialize_message(stopped_result.model_dump_json())
    consumer.consume.return_value = [topology_message, stopped_message]

    processed, stopped_optimizations = poll_results_topic(db=session, consumer=consumer, first_poll=True)

    assert processed == {"test": 2}
    assert stopped_optimizations["test"].reason == "converged"


def test_poll_results_topic_discards_ac_topology_count_when_optimization_stops_in_same_batch(
    result: Result, session: Session
) -> None:
    result = deepcopy(result)
    result.optimizer_type = OptimizerType.AC
    stopped_result = deepcopy(result)
    stopped_result.result = OptimizationStoppedResult(reason="converged", message="runtime limit")

    consumer = Mock(spec=LongRunningKafkaConsumer)
    topology_message = Mock()
    topology_message.value.return_value = serialize_message(result.model_dump_json())
    stopped_message = Mock()
    stopped_message.value.return_value = serialize_message(stopped_result.model_dump_json())
    consumer.consume.return_value = [topology_message, stopped_message]

    processed, stopped_optimizations = poll_results_topic(db=session, consumer=consumer, first_poll=True)

    assert processed == {}
    assert stopped_optimizations["test"].reason == "converged"
    assert session.exec(select(ACOptimTopology)).all() == []


def test_poll_results_topic_drops_message_when_payload_is_missing(result: Result, session: Session) -> None:
    empty_message = Mock()
    empty_message.value.return_value = None
    message = Mock()
    message.value.return_value = serialize_message(result.model_dump_json())
    consumer = Mock(spec=LongRunningKafkaConsumer)
    consumer.consume.return_value = [empty_message, message]

    processed, _stopped_optimization_ids = poll_results_topic(db=session, consumer=consumer, first_poll=True)

    assert processed == {"test": 2}
