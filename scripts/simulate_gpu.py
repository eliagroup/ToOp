"""Run a batched DC N-1 simulation of random topologies on the GPU.

Usage: uv run python scripts/simulate_gpu.py [--batch-size 256] [--n-batches 5] [--pandapower]
"""

import argparse
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_dc_solver.example_grids import case57_data_pandapower, case57_data_powsybl
from toop_engine_dc_solver.jax.topology_computations import random_topology
from toop_engine_dc_solver.jax.topology_looper import run_solver
from toop_engine_dc_solver.preprocess.convert_to_jax import load_grid, run_initial_loadflow
from toop_engine_interfaces.messages.preprocess.preprocess_commands import PreprocessParameters

jax.config.update("jax_enable_x64", True)


def main() -> None:
    """Preprocess the IEEE 57 bus grid and time the solver on random topologies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=256, help="Number of topologies per solver call")
    parser.add_argument("--n-batches", type=int, default=5, help="Number of timed solver calls")
    parser.add_argument("--pandapower", action="store_true", help="Use the pandapower instead of the powsybl backend")
    args = parser.parse_args()

    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")  # noqa: T201

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "case57"
        (case57_data_pandapower if args.pandapower else case57_data_powsybl)(folder)
        _, static_information, _ = load_grid(
            DirFileSystem(str(folder)),
            pandapower=args.pandapower,
            parameters=PreprocessParameters(action_set_filter_bsdf_lodf=False, fail_on_non_convergence=False),
        )
    static_information, _ = run_initial_loadflow(static_information)

    dynamic_information = static_information.dynamic_information
    solver_config = static_information.solver_config
    print(  # noqa: T201
        f"Grid: {dynamic_information.n_nodes} nodes, {dynamic_information.n_branches} branches, "
        f"{static_information.n_actions} actions"
    )

    def sample(seed: int) -> object:
        return random_topology(
            jax.random.PRNGKey(seed),
            branch_action_set=dynamic_information.action_set,
            limit_n_subs=solver_config.limit_n_subs,
            batch_size=args.batch_size,
            unsplit_prob=0.0,
        )

    def solve(seed: int) -> object:
        result = run_solver(sample(seed), None, None, dynamic_information, solver_config)
        jax.block_until_ready(result)
        return result

    start = time.perf_counter()
    solve(0)
    print(f"Compile + first run: {time.perf_counter() - start:.2f} s")  # noqa: T201

    start = time.perf_counter()
    for seed in range(1, args.n_batches + 1):
        result = solve(seed)
    elapsed = time.perf_counter() - start
    n_topologies = args.batch_size * args.n_batches

    print(f"Result device: {jax.tree_util.tree_leaves(result)[0].devices()}")  # noqa: T201
    print(f"Successful topologies in last batch: {int(jnp.sum(result.success))}/{args.batch_size}")  # noqa: T201
    print(f"Simulated {n_topologies} topologies in {elapsed:.2f} s ({n_topologies / elapsed:.0f} topologies/s)")  # noqa: T201


if __name__ == "__main__":
    main()
