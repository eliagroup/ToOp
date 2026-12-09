# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

"""A listener that listens for new topologies on a kafka result stream and saves them to db

This is intended for usage both in the AC optimizer and the backend, as they both listen for
topologies on the result kafka stream. The backend has some further logic as it watches all
optimizations and might change the state of the optimization to "running" if it receives a start
optimization result and "stopped" if a stop optimization result is received.

One of the requirements is that the AC listener will only want to listen to a single optimization_id and
not to messages by itself. Hence a filtering mechanic is added.
"""

import structlog
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, delete
from toop_engine_contingency_analysis.ac_loadflow_service.kafka_client import LongRunningKafkaConsumer
from toop_engine_interfaces.messages.protobuf_message_factory import deserialize_message
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology, FinishedOptimizations, convert_message_topo_to_db_topo
from toop_engine_topology_optimizer.interfaces.messages.results import (
    OptimizationStartedResult,
    OptimizationStoppedResult,
    OptimizerType,
    Result,
    TopologyPushResult,
)

logger = structlog.get_logger(__name__)


def finish_optimization(db: Session, optimization_id: str, optimizer_type: OptimizerType) -> None:
    """Mark an optimization as finished in the database.

    If it was a DC optimization, this function just saves an entry to DB.
    If it was an AC optimization, this function also deletes all topologies from the database that belong to this
    optimization, as they are no longer relevant and we don't want to keep them around.

    Parameters
    ----------
    db : Session
        The database session to use for saving the finished optimization
    optimization_id : str
        The optimization ID of the finished optimization as sent via kafka
    optimizer_type : OptimizerType
        Which optimizer type has finished
    """
    if optimizer_type == OptimizerType.AC:
        # For AC optimizations, we delete all topologies that belong to this optimization, as they are no longer relevant
        db.exec(delete(ACOptimTopology).where(col(ACOptimTopology.optimization_id) == optimization_id))
        db.commit()

    # For both AC and DC optimizations, we save an entry to the finished optimizations table to prevent picking up old
    # topologies from previous optimizations
    try:
        finished_optimization = FinishedOptimizations(
            optimization_id=optimization_id,
            optimizer_type=optimizer_type,
        )
        db.add(finished_optimization)
        db.commit()
    except IntegrityError:
        db.rollback()


def poll_results_topic(
    db: Session,
    consumer: LongRunningKafkaConsumer,
    first_poll: bool = True,
) -> tuple[dict[str, int], dict[str, OptimizationStoppedResult]]:
    """Poll the results topic for new topologies to store in the DB

    We store topologies from all optimization jobs, as it could be that we will later optimize the same job in this worker.

    Parameters
    ----------
    db : Session
        The database session to use for saving the topologies
    consumer : LongRunningKafkaConsumer
        The kafka consumer to poll messages from. It should already be subscribed to the result
        topic.
    first_poll : bool, optional
        If True, we assume the optimizatin has just started and we can afford to wait for the first DC results for
        a longer time (30 seconds). If False, we assume the optimization is already running and we don't want to block
        the consumer for too long (100 ms), by default True

    Returns
    -------
    dict[str, int]
        A dictionary with the number of topologies added to the database for each optimization ID
    dict[str, OptimizationStoppedResult]
        Stop results keyed by optimization ID for every optimization that stopped.
    """
    added_topos: dict[str, int] = {}
    finished_optimizations: list[Result] = []
    messages = consumer.consume(timeout=30.0 if first_poll else 0.1, num_messages=10000)
    for message in messages:
        message_value = message.value()
        if message_value is None:
            logger.warning("Received result without payload, dropping message")
            continue
        result = Result.model_validate_json(deserialize_message(message_value))

        strategy = None
        if isinstance(result.result, TopologyPushResult):
            strategy = result.result.strategy
        elif isinstance(result.result, OptimizationStartedResult):
            strategy = result.result.initial_topology
        elif isinstance(result.result, OptimizationStoppedResult):
            finished_optimizations.append(result)
            continue
        else:
            continue

        topologies = convert_message_topo_to_db_topo(strategy, result.optimization_id, result.optimizer_type)

        # Push the topologies to the database, ignoring duplicates
        # Duplicates will trigger an IntegrityError
        for topo in topologies:
            try:
                db.add(topo)
                db.commit()
                added_topos[result.optimization_id] = added_topos.get(result.optimization_id, 0) + 1
            except IntegrityError:
                db.rollback()
                pass

    for result in finished_optimizations:
        finish_optimization(db, result.optimization_id, result.optimizer_type)
        if result.optimizer_type == OptimizerType.AC:
            # AC cleanup deletes the topologies received earlier in this batch, so they cannot unblock a waiter.
            added_topos.pop(result.optimization_id, None)

    stopped_optimizations = {
        result.optimization_id: result.result
        for result in finished_optimizations
        if isinstance(result.result, OptimizationStoppedResult)
    }
    return added_topos, stopped_optimizations
