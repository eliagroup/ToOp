# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0
import logging
import os
import shutil
import time
from pathlib import Path

import chex
import docker
import jax
import jax.numpy as jnp
import numpy as np
import pandera
import pypowsybl
import pytest
from beartype.typing import Generator, Literal, Union
from confluent_kafka import Consumer, Producer
from docker import DockerClient
from docker.models.containers import Container
from fsspec.implementations.dirfs import DirFileSystem
from jaxtyping import Int
from omegaconf import DictConfig
from pypowsybl.network import Network
from sqlmodel import Session, select
from toop_engine_contingency_analysis.ac_loadflow_service.kafka_client import LongRunningKafkaConsumer
from toop_engine_dc_solver.example_grids import (
    case14_powsybl,
    case30_with_psts_powsybl,
    case57_data_powsybl,
    complex_grid_battery_hvdc_svc_3w_trafo_data_folder,
    three_node_pst_example_folder_powsybl,
)
from toop_engine_dc_solver.jax.types import ActionSet, StaticInformation
from toop_engine_dc_solver.preprocess import load_grid
from toop_engine_dc_solver.preprocess.network_data import NetworkData
from toop_engine_grid_helpers.powsybl.example_grids import (
    create_complex_grid_battery_hvdc_svc_3w_trafo,
    create_lu_ucte_grid,
)
from toop_engine_grid_helpers.powsybl.loadflow_parameters import get_cgmes_distributed_slack_parameters
from toop_engine_interfaces.folder_structure import PREPROCESSING_PATHS
from toop_engine_interfaces.messages.preprocess.preprocess_results import DynamicInformationStats
from toop_engine_interfaces.nminus1_definition import Nminus1Definition, load_nminus1_definition
from toop_engine_topology_optimizer.ac.storage import ACOptimTopology, create_session
from toop_engine_topology_optimizer.dc.worker.optimizer import extract_topologies, initialize_optimization, run_epoch
from toop_engine_topology_optimizer.interfaces.messages.commons import DescriptorDef, Framework, GridFile, OptimizerType
from toop_engine_topology_optimizer.interfaces.messages.dc_params import (
    BatchedMEParameters,
    DCOptimizerParameters,
    LoadflowSolverParameters,
)
from toop_engine_topology_optimizer.interfaces.messages.results import Topology
from toop_engine_topology_optimizer.interfaces.models.base_storage import hash_topo_data

config = pandera.config.PanderaConfig(
    validation_enabled=True, validation_depth=pandera.config.ValidationDepth.SCHEMA_AND_DATA
)
pandera.config.reset_config_context(config)

jax.config.update("jax_enable_x64", True)
## Set up loggers
# JAX
jax.config.update("jax_logging_level", "WARNING")

# NUMBA


def pytest_sessionstart(session):
    chex.set_n_cpu_devices(2)


@pytest.fixture(scope="session")
def docker_client() -> Generator[DockerClient, None, None]:
    client = docker.from_env()
    yield client
    kill_all_containers_with_name(client, "test_kafka")


def kill_all_containers_with_name(docker_client: DockerClient, target_name: str) -> None:
    # Get all containers
    containers: list[Container] = docker_client.containers.list()

    containers_to_kill = []
    for container in containers:
        if container.name == target_name:
            containers_to_kill.append(container.id)

    for container_id in set(containers_to_kill):
        container = docker_client.containers.get(container_id)
        container.remove(v=True, force=True)


@pytest.fixture(scope="session")
def kafka_container(docker_client: DockerClient) -> Generator[Container, None, None]:
    # Kill all containers that expose port 9092
    kill_all_containers_with_name(docker_client, "test_kafka")

    container = docker_client.containers.run(
        "apache/kafka:4.0.0",
        detach=True,
        name="test_kafka",
        auto_remove=True,
        ports={"9092/tcp": 9092},
        environment={
            "KAFKA_NODE_ID": "1",
            "KAFKA_PROCESS_ROLES": "broker,controller",
            "KAFKA_LISTENERS": "PLAINTEXT://:9092,CONTROLLER://:9093",
            "KAFKA_ADVERTISED_LISTENERS": "PLAINTEXT://localhost:9092",
            "KAFKA_CONTROLLER_LISTENER_NAMES": "CONTROLLER",
            "KAFKA_LISTENER_SECURITY_PROTOCOL_MAP": "CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT",
            "KAFKA_CONTROLLER_QUORUM_VOTERS": "1@localhost:9093",
            "KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR": "1",
            "KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR": "1",
            "KAFKA_TRANSACTION_STATE_LOG_MIN_ISR": "1",
            "KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS": "0",
            "KAFKA_NUM_PARTITIONS": "1",
            "KAFKA_AUTO_CREATE_TOPICS_ENABLE": "false",
            "KAFKA_DELETE_TOPIC_ENABLE": "true",
        },
    )
    for log_line in container.logs(stream=True):
        if "Kafka Server started" in log_line.decode():
            break
    yield container
    container.remove(v=True, force=True)


@pytest.fixture(
    scope="function",
    params=[
        pytest.param(
            "kafka",
            marks=pytest.mark.xdist_group("kafka"),
        ),
    ],
)
def kafka_connection_str(kafka_container: Container) -> str:
    for _ in range(100):
        kafka_container.reload()
        if kafka_container.status == "running":
            return f"localhost:{kafka_container.ports['9092/tcp'][0]['HostPort']}"

        time.sleep(0.1)
    raise RuntimeError("Could not get Kafka port")


def delete_topic(kafka_container: Container, topic: str) -> None:
    exit_code, output = kafka_container.exec_run(
        f"/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic {topic} --if-exists"
    )
    assert exit_code == 0, output.decode()


def make_topic(kafka_container: Container, topic: str, partitions: int = 1) -> None:
    # Remove existing topic if it exists (due to previous tests)
    exit_code, output = kafka_container.exec_run(
        f"/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic {topic} --if-exists"
    )
    assert exit_code == 0, output.decode()

    # Wait for the topic to be deleted (max 3 seconds)
    for _ in range(30):
        exit_code, output = kafka_container.exec_run(
            f"/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --describe --topic {topic}"
        )
        if exit_code != 0:
            break
        time.sleep(0.1)

    # Create new topic
    exit_code, output = kafka_container.exec_run(
        f"/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic {topic} --partitions {partitions} --replication-factor 1"
    )
    assert exit_code == 0, output.decode()
    # Wait for the topic to be created (max 3 seconds)
    for _ in range(30):
        exit_code, output = kafka_container.exec_run(
            f"/opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --describe --topic {topic}"
        )
        if exit_code == 0:
            break
        time.sleep(0.1)


@pytest.fixture(
    scope="function",
    params=[
        pytest.param(
            "kafka",
            marks=pytest.mark.xdist_group("kafka"),
        ),
    ],
)
def kafka_command_topic(kafka_container: Container) -> Generator[str, None, None]:
    topic = "command_topic" + str(os.urandom(4).hex())
    make_topic(kafka_container, topic)
    yield topic
    delete_topic(kafka_container, topic)


@pytest.fixture(
    scope="function",
    params=[
        pytest.param(
            "kafka",
            marks=pytest.mark.xdist_group("kafka"),
        ),
    ],
)
def kafka_results_topic(kafka_container: Container) -> Generator[str, None, None]:
    topic = "results_topic" + str(os.urandom(4).hex())
    make_topic(kafka_container, topic)
    yield topic
    delete_topic(kafka_container, topic)


@pytest.fixture(
    scope="function",
    params=[
        pytest.param(
            "kafka",
            marks=pytest.mark.xdist_group("kafka"),
        ),
    ],
)
def kafka_heartbeat_topic(kafka_container: Container) -> Generator[str, None, None]:
    topic = "heartbeat_topic" + str(os.urandom(4).hex())
    make_topic(kafka_container, topic)
    yield topic
    delete_topic(kafka_container, topic)


@pytest.fixture(scope="session")
def _grid_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Grid data directory prepared once for each worker (per session scope).

    Returns:
        Path: The path to the grid data directory.
    """

    def initialize_grid_dirs(target_path: Path) -> Path:
        target_path.mkdir(exist_ok=True)

        case14_path = target_path / "case14"
        if not case14_path.exists():
            case14_powsybl(case14_path)
            filesystem_dir = DirFileSystem(str(case14_path))
            load_grid(filesystem_dir, lf_params=get_cgmes_distributed_slack_parameters())

        case57_path = target_path / "case57"
        if not case57_path.exists():
            case57_data_powsybl(case57_path)
            filesystem_dir = DirFileSystem(str(case57_path))
            load_grid(filesystem_dir, lf_params=get_cgmes_distributed_slack_parameters())

        complex_grid_path = target_path / "complex_grid"
        if not complex_grid_path.exists():
            _ = complex_grid_battery_hvdc_svc_3w_trafo_data_folder(
                complex_grid_path,
                linear_pst=np.array([True, False, True]),
            )

        case30_path = target_path / "case30"
        if not case30_path.exists():
            case30_with_psts_powsybl(case30_path)
            filesystem_dir = DirFileSystem(str(case30_path))
            load_grid(filesystem_dir, lf_params=get_cgmes_distributed_slack_parameters())

        return target_path

    data_path = tmp_path_factory.mktemp("data")
    target_path = initialize_grid_dirs(data_path)

    return target_path


@pytest.fixture(scope="session")
def _complex_grid_non_converging_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The preprocessed complex grid, with an AC grid file whose loadflow does not converge but whose DC loadflow does.

    The importer and the DC preprocessing run on the converging grid. Afterwards, every load is scaled by five in the
    stored grid file, so the AC loadflows of the AC optimizer fail while the DC loadflow still converges.
    """
    grid_path = tmp_path_factory.mktemp("complex_grid_non_converging") / "complex_grid_non_converging"
    complex_grid_battery_hvdc_svc_3w_trafo_data_folder(grid_path, linear_pst=np.array([True, False, True]))

    grid_file_path = grid_path / PREPROCESSING_PATHS["grid_file_path_powsybl"]
    net = pypowsybl.network.load(str(grid_file_path))
    loads = net.get_loads()
    net.update_loads(id=loads.index, p0=loads.p0 * 5, q0=loads.q0 * 5)
    lf_params = get_cgmes_distributed_slack_parameters()
    assert pypowsybl.loadflow.run_ac(net, lf_params)[0].status != pypowsybl.loadflow.ComponentStatus.CONVERGED
    assert pypowsybl.loadflow.run_dc(net, lf_params)[0].status == pypowsybl.loadflow.ComponentStatus.CONVERGED
    net.save(grid_file_path)
    return grid_path


@pytest.fixture(scope="function")
def complex_grid_non_converging_path(_complex_grid_non_converging_path: Path, tmp_path: Path) -> Path:
    """Per-test copy of the non-converging complex grid folder."""
    grid_path = tmp_path / _complex_grid_non_converging_path.name
    shutil.copytree(_complex_grid_non_converging_path, grid_path)
    return grid_path


@pytest.fixture(scope="function")
def grid_folder(_grid_folder: Path, tmp_path: Path) -> Path:
    """Copy the content of the _grid_folder fixture to a per-test temporary directory.

    Returns:
        Path: The path to the grid data directory.
    """
    # Copy all contents of grid folder into the tmp_path
    for item in _grid_folder.iterdir():
        dest = tmp_path / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
    return tmp_path


@pytest.fixture(scope="session")
def static_information_file(_grid_folder: Path) -> Path:
    return _grid_folder / "case14" / PREPROCESSING_PATHS["static_information_file_path"]


@pytest.fixture(scope="session")
def static_information_file_complex(_grid_folder: Path) -> Path:
    return _grid_folder / "complex_grid" / PREPROCESSING_PATHS["static_information_file_path"]


@pytest.fixture(scope="session")
def complex_grid_dc_params() -> DCOptimizerParameters:
    """DC parameters with an N-1 focused objective and PST optimization for the complex grid.

    Penalties on the number of splits, disconnections or the switching distance would make the PST-free splits that
    AC accepts on this grid worse than the unsplit grid in DC, so DC would not publish them.
    """
    return DCOptimizerParameters(
        loadflow_solver_config=LoadflowSolverParameters(max_num_splits=3, max_num_disconnections=2, batch_size=64),
        ga_config=BatchedMEParameters(
            iterations_per_epoch=10,
            enable_nodal_inj_optim=True,
            enable_parallel_pst_group_optim=True,
            pst_mutation_sigma=3.0,
            pst_reset_probability=0.05,
            target_metrics=(
                ("overload_energy_artificial_limit_n_1", 1.0),
                ("critical_branch_count_artificial_limit_n_0", 10.0),
                ("critical_branch_count_artificial_limit_n_1", 5.0),
                ("pst_switching_distance", 0.01),
                ("pst_activated", 0.1),
            ),
            observed_metrics=(
                "overload_energy_artificial_limit_n_1",
                "critical_branch_count_artificial_limit_n_0",
                "critical_branch_count_artificial_limit_n_1",
                "split_subs",
                "disconnected_branches",
                "switching_distance",
                "pst_switching_distance",
                "pst_activated",
            ),
            me_descriptors=(
                DescriptorDef(metric="split_subs", num_cells=4),
                DescriptorDef(metric="disconnected_branches", num_cells=3),
                DescriptorDef(metric="pst_activated", num_cells=10),
            ),
        ),
    )


@pytest.fixture(scope="session")
def complex_grid_dc_topologies(
    _grid_folder: Path, complex_grid_dc_params: DCOptimizerParameters
) -> tuple[float, list[Topology]]:
    """Run the DC worker loop on the complex grid for 300 epochs; the unsplit fitness and the published topologies.

    300 epochs are enough for the repertoire to converge on this grid, so the result does not depend on the runtime.
    """
    jax.config.update("jax_enable_x64", True)
    optimizer_data, _, _ = initialize_optimization(
        complex_grid_dc_params,
        "complex_grid_dc",
        (PREPROCESSING_PATHS["static_information_file_path"],),
        DirFileSystem(str(_grid_folder / "complex_grid")),
    )
    published: list[Topology] = []
    for _ in range(300):
        optimizer_data = run_epoch(optimizer_data)
        published.extend(extract_topologies(optimizer_data))
    return optimizer_data.initial_fitness, published


def build_dc_config(base_path: str, static_info_file: Path) -> DictConfig:
    """
    Builds a configuration dictionary for testing purposes.

    Args:
        base_path (str): The base directory path where results and output files will be stored.
        static_info_file (Path): Path to the static information file to include in the configuration.

    Returns
    -------
        DictConfig: The configuration dictionary for testing.
    """
    return DictConfig(
        {
            "task_name": "test",
            "fixed_files": [
                str(static_info_file),
            ],
            "double_precision": None,
            "tensorboard_dir": base_path + "/results/{task_name}",
            "stats_dir": base_path + "/results/{task_name}",
            "summary_frequency": None,
            "checkpoint_frequency": None,
            "stdout": None,
            "num_cuda_devices": 1,
            "omp_num_threads": 1,
            "xla_force_host_platform_device_count": None,
            "output_json": base_path + "/results/output.json",
            "lf_config": {"distributed": False},
            "ga_config": {
                "runtime_seconds": 30,
                "me_descriptors": [{"metric": "split_subs", "num_cells": 5}],
                "observed_metrics": ["overload_energy_artificial_limit_n_1", "split_subs"],
            },
        }
    )


@pytest.fixture(scope="session")
def dc_config(static_information_file_complex: Path, tmp_path_factory: pytest.TempPathFactory) -> DictConfig:
    """ToOp configuration to test the optimiser."""
    base_path = str(tmp_path_factory.mktemp("base"))
    return build_dc_config(base_path, static_information_file_complex)


def build_ac_config() -> DictConfig:
    """AC validation configuration to test the optimiser."""
    return DictConfig(
        {"n_processes": 1, "k_best_topos": 5, "critical_voltage_jump_percent": 5.0, "critical_va_diff_degree": 20.0}
    )


def build_pipeline_cfg(complex_grid_dst: Path, iteration_name: str, file_name: str) -> DictConfig:
    """Builds a pipeline configuration dictionary for testing purposes."""
    return DictConfig({"root_path": complex_grid_dst, "iteration_name": iteration_name, "file_name": file_name})


@pytest.fixture(scope="session")
def pipeline_and_configs(
    tmp_path_factory: pytest.TempPathFactory, _grid_folder: Path
) -> tuple[DictConfig, DictConfig, DictConfig]:
    """Configuration for the end-to-end pipeline tests"""
    tmp_grid_folder = tmp_path_factory.mktemp("pipeline_grid")
    # Copy complex grid data to temporary folder
    complex_grid_src = _grid_folder / "complex_grid"
    complex_grid_dst = tmp_grid_folder / "complex_grid"
    os.makedirs(complex_grid_dst, exist_ok=True)
    shutil.copytree(str(complex_grid_src), str(complex_grid_dst), dirs_exist_ok=True)

    file_name = "grid.xiidm"
    iteration_name = ""
    pipeline_cfg = build_pipeline_cfg(complex_grid_dst, iteration_name, file_name)
    dc_cfg = build_dc_config(
        str(tmp_grid_folder),
        complex_grid_dst / Path(file_name).stem / PREPROCESSING_PATHS["static_information_file_path"],
    )
    ac_cfg = build_ac_config()
    return pipeline_cfg, dc_cfg, ac_cfg


@pytest.fixture(scope="session")
def preprocessing_parameters() -> DictConfig:
    """Preprocessing parameters for the end-to-end pipeline tests"""
    return DictConfig({"action_set_clip": 2**10, "preprocess_bb_outages": True})


@pytest.fixture
def session() -> Generator[Session, None, None]:
    db_session = create_session()
    try:
        yield db_session
    finally:
        db_session.close()


@pytest.fixture
def dc_repertoire_elements_per_sub() -> tuple[Int[np.ndarray, " n_relevant_subs"], Int[np.ndarray, " n_relevant_subs"]]:
    """How many branches and injections are in each relevant substation in the DC repertoire"""
    branches_per_sub = np.array([5, 6, 4, 9])
    injections_per_sub = np.array([2, 12, 3, 1])

    return branches_per_sub, injections_per_sub


@pytest.fixture
def dc_repertoire(session: Session) -> list[ACOptimTopology]:
    """Populate the database with three strategies of 10 random timesteps each"""
    rng = np.random.default_rng(42)
    for _strategy in range(3):
        assignments = []
        for _timestep in range(10):
            # Generate random assignments
            n_splits = int(rng.integers(1, 6))
            n_disconnections = int(rng.integers(0, 3))
            n_psts = 5

            assignments.append(
                (
                    rng.choice(a=5000, size=n_splits, replace=False).tolist(),  # actions
                    rng.choice(a=10, size=n_disconnections, replace=False).tolist(),  # disconnections
                    rng.integers(low=0, high=60, size=n_psts).tolist(),  # pst_setpoints
                )
            )
        strategy_hash = hash_topo_data(assignments)
        for timestep, (actions, disconnections, pst_setpoints) in enumerate(assignments):
            session.add(
                ACOptimTopology(
                    actions=actions,
                    disconnections=disconnections,
                    pst_setpoints=pst_setpoints,
                    unsplit=False,
                    timestep=timestep,
                    strategy_hash=strategy_hash,
                    optimization_id="test",
                    optimizer_type=OptimizerType.DC,
                    fitness=float(rng.random()) * -3000,
                    metrics={
                        "overload_energy_artificial_limit_n_1": float(rng.random()),
                        "switching_distance": int(rng.integers(0, 30)),
                        "split_subs": int(rng.integers(0, 5)),
                        "disconnections": int(rng.integers(0, 10)),
                    },
                )
            )
    session.commit()
    return session.exec(select(ACOptimTopology)).all()


@pytest.fixture
def n_minus1_definitions_case_57(grid_folder: Path) -> list[Nminus1Definition]:
    """N-1 definitions for case57 data"""
    grid_files = [GridFile(framework=Framework.PYPOWSYBL, grid_folder=str(grid_folder / "case57"))]
    return [load_nminus1_definition(grid_file.nminus1_definition_file) for grid_file in grid_files]


@pytest.fixture
def contingency_ids_case_57(n_minus1_definitions_case_57: list[Nminus1Definition]) -> list[str]:
    """Contingnecy ids for case57 data"""
    contingencies = n_minus1_definitions_case_57[0].contingencies
    cont_ids = []
    for cont in contingencies:
        cont_ids.append(cont.id)
    return cont_ids


@pytest.fixture
def create_3_node_pst_example_grid(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[DynamicInformationStats, StaticInformation, NetworkData, Network]:
    """Create a temporary folder with the three node PST example grid and load it into memory."""
    tmp_path = tmp_path_factory.mktemp("three_node_pst_example_grid")

    three_node_pst_example_folder_powsybl(tmp_path)
    filesystem_dir = DirFileSystem(str(tmp_path))
    stats, static_information, network_data = load_grid(filesystem_dir)
    net = pypowsybl.network.load(tmp_path / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    return stats, static_information, network_data, net


@pytest.fixture
def unsplit_ac_dc_repertoire(session: Session, contingency_ids_case_57: list[str]) -> tuple[list[ACOptimTopology], Session]:
    """Populate the database with three strategies of 10 random timesteps each"""
    rng = np.random.default_rng(43)
    contingency_ids_sorted = sorted(contingency_ids_case_57)
    for _strategy in range(3):
        assignments = []
        for _timestep in range(10):
            # Generate random assignments
            n_splits = int(rng.integers(1, 6))
            n_disconnections = int(rng.integers(0, 3))
            n_psts = 5

            assignments.append(
                (
                    rng.choice(a=5000, size=n_splits, replace=False).tolist(),  # actions
                    rng.choice(a=10, size=n_disconnections, replace=False).tolist(),  # disconnections
                    rng.integers(low=0, high=60, size=n_psts).tolist(),  # pst_setpoints
                )
            )
        strategy_hash = hash_topo_data(assignments)
        for timestep, (actions, disconnections, pst_setpoints) in enumerate(assignments):
            case_ids = rng.choice(contingency_ids_sorted, size=min(5, len(contingency_ids_sorted)), replace=False).tolist()
            session.add(
                ACOptimTopology(
                    actions=actions,
                    disconnections=disconnections,
                    pst_setpoints=pst_setpoints,
                    unsplit=False,
                    timestep=timestep,
                    strategy_hash=strategy_hash,
                    optimization_id="test",
                    optimizer_type=OptimizerType.DC,
                    fitness=float(rng.random()),
                    metrics={
                        "overload_energy_artificial_limit_n_1": float(rng.random()),
                        "top_k_overloads_artificial_limit_n_1": float(rng.random()),
                    },
                    worst_k_contingency_cases=case_ids,
                )
            )

    # Add unsplit topology AC topology
    unsplit_strategy_hash = hash_topo_data([([], [], [])])  # Unique hash for unsplit topology
    # Generate unique case_ids for the unsplit topology
    case_ids = rng.choice(contingency_ids_sorted, size=min(5, len(contingency_ids_sorted)), replace=False).tolist()
    unsplit_topology = ACOptimTopology(
        actions=[],
        disconnections=[],
        pst_setpoints=[],
        unsplit=True,
        timestep=0,
        strategy_hash=unsplit_strategy_hash,
        optimization_id="test",
        optimizer_type=OptimizerType.AC,
        fitness=float(rng.random()),
        metrics={
            "overload_energy_artificial_limit_n_1": float(rng.random()),
            "top_k_overloads_artificial_limit_n_1": float(rng.random()),
        },
        worst_k_contingency_cases=case_ids,
    )
    session.add(unsplit_topology)
    session.commit()
    return session.exec(select(ACOptimTopology)).all(), session


@pytest.fixture
def processed_gridfile_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Temporary folder for processed grid files"""
    return tmp_path_factory.mktemp("processed_gridfiles")


@pytest.fixture
def loadflow_result_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Temporary folder for loadflow results"""
    return tmp_path_factory.mktemp("loadflow_results")


@pytest.fixture
def create_producer():
    def _create(kafka_broker: str, instance_id: str, log_level: int = 2) -> Producer:
        return Producer(
            {
                "bootstrap.servers": kafka_broker,
                "client.id": instance_id,
                "log_level": log_level,
            },
            logger=logging.getLogger(f"ac_worker_producer_{instance_id}"),
        )

    return _create


@pytest.fixture
def create_consumer():
    def _create(
        type: Literal["LongRunningKafkaConsumer", "Consumer"],
        topic: str,
        group_id: str,
        bootstrap_servers: str,
        client_id: str,
    ) -> Union[LongRunningKafkaConsumer, Consumer]:
        if type == "LongRunningKafkaConsumer":
            consumer = LongRunningKafkaConsumer(
                topic=topic,
                group_id=group_id,
                bootstrap_servers=bootstrap_servers,
                client_id=client_id,
            )
        elif type == "Consumer":
            consumer = Consumer(
                {
                    "bootstrap.servers": bootstrap_servers,
                    "group.id": group_id,
                    "auto.offset.reset": "earliest",
                    "enable.auto.commit": True,
                    "client.id": client_id,
                }
            )
        else:
            raise ValueError(f"Unknown consumer type: {type}")
        return consumer

    return _create


def _synthetic_action_set(
    n_subs: int,
    n_actions_per_sub: int,
    max_branch_per_sub: int,
    max_inj_per_sub: int,
) -> ActionSet:
    """Build a synthetic action set with one unsplit action and many split actions per substation."""
    assert n_actions_per_sub >= 2

    branch_actions = []
    inj_actions = []
    substation_correspondence = []
    unsplit_mask = []

    for sub_id in range(n_subs):
        for action_local in range(n_actions_per_sub):
            is_unsplit = action_local == 0
            branch_action = np.zeros(max_branch_per_sub, dtype=bool)
            inj_action = np.zeros(max_inj_per_sub, dtype=bool)

            if not is_unsplit:
                # Encode local action id into bit patterns to create many distinct split actions.
                for branch_idx in range(max_branch_per_sub):
                    branch_action[branch_idx] = bool((action_local >> (branch_idx % 8)) & 1)
                for inj_idx in range(max_inj_per_sub):
                    inj_action[inj_idx] = bool((action_local >> ((inj_idx + 3) % 8)) & 1)

            branch_actions.append(branch_action)
            inj_actions.append(inj_action)
            substation_correspondence.append(sub_id)
            unsplit_mask.append(is_unsplit)

    n_total_actions = n_subs * n_actions_per_sub
    n_actions_per_sub_array = jnp.full((n_subs,), n_actions_per_sub, dtype=int)

    return ActionSet(
        branch_actions=jnp.array(branch_actions, dtype=bool),
        inj_actions=jnp.array(inj_actions, dtype=bool),
        n_actions_per_sub=n_actions_per_sub_array,
        action_start_indices=jnp.concatenate(
            [
                jnp.array([0], dtype=n_actions_per_sub_array.dtype),
                jnp.cumsum(n_actions_per_sub_array[:-1]),
            ]
        ),
        substation_correspondence=jnp.array(substation_correspondence, dtype=int),
        unsplit_action_mask=jnp.array(unsplit_mask, dtype=bool),
        reassignment_distance=jnp.arange(n_total_actions, dtype=int),
    )


@pytest.fixture
def synthetic_action_set() -> ActionSet:
    return _synthetic_action_set(
        n_subs=20,
        n_actions_per_sub=100,
        max_branch_per_sub=10,
        max_inj_per_sub=10,
    )


@pytest.fixture(scope="session")
def _complex_grid_merged_with_lu_ucte() -> Network:
    """The complex node-breaker grid merged with the bus-breaker LU UCTE grid, built once per session."""
    net = create_complex_grid_battery_hvdc_svc_3w_trafo()
    net.merge(create_lu_ucte_grid())
    return net
