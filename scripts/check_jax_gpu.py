"""Check that JAX detects a GPU and actually executes computations on it.

Usage: uv run python scripts/check_jax_gpu.py
"""

import sys
import time

import jax
import jax.numpy as jnp


def main() -> int:
    """Run the GPU checks and return a process exit code.

    Returns
    -------
    int
        0 if JAX runs computations on a GPU, 1 otherwise.
    """
    print(f"JAX version:     {jax.__version__}")  # noqa: T201
    print(f"Default backend: {jax.default_backend()}")  # noqa: T201
    print(f"All devices:     {jax.devices()}")  # noqa: T201

    try:
        gpus = jax.devices("gpu")
    except RuntimeError as err:
        print(f"FAIL: no GPU backend available ({err})")  # noqa: T201
        return 1

    if jax.default_backend() != "gpu":
        print(f"FAIL: GPU found ({gpus}) but default backend is '{jax.default_backend()}'")  # noqa: T201
        print("      Check the JAX_PLATFORMS environment variable.")  # noqa: T201
        return 1

    # Run a jitted matmul and check where the result lives
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (4096, 4096))
    matmul = jax.jit(lambda a: a @ a)
    matmul(x).block_until_ready()  # warm-up / compilation

    start = time.perf_counter()
    result = matmul(x).block_until_ready()
    gpu_time = time.perf_counter() - start

    result_devices = result.devices()
    print(f"Result device:   {result_devices}")  # noqa: T201
    print(f"GPU matmul time: {gpu_time * 1000:.2f} ms")  # noqa: T201

    if not all(device.platform == "gpu" for device in result_devices):
        print("FAIL: computation did not run on the GPU")  # noqa: T201
        return 1

    # Compare against CPU for reference and check numerical agreement
    cpu = jax.devices("cpu")[0]
    x_cpu = jax.device_put(x, cpu)
    cpu_matmul = jax.jit(lambda a: a @ a, device=cpu)
    cpu_matmul(x_cpu).block_until_ready()
    start = time.perf_counter()
    cpu_result = cpu_matmul(x_cpu).block_until_ready()
    cpu_time = time.perf_counter() - start
    print(f"CPU matmul time: {cpu_time * 1000:.2f} ms (speedup x{cpu_time / gpu_time:.1f})")  # noqa: T201

    if not jnp.allclose(jax.device_get(result), jax.device_get(cpu_result), rtol=1e-2, atol=1e-2):
        print("FAIL: GPU and CPU results differ")  # noqa: T201
        return 1

    print("OK: JAX uses the GPU")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
