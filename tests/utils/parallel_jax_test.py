# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for parallel JAX utilities, especially process_allgather.

These tests verify that the process_allgather function correctly gathers
distributed arrays from all devices and materializes them on each device.

Test Coverage:
- Single-process multi-device tests (simulated with XLA_FLAGS)
- Multi-process distributed tests (true distributed arrays)
- Comparison with process_allgather (JAX >= 0.8.X)
"""

import io
import multiprocessing
import operator
import os

import numpy as np
import pytest

from jaqmc.utils.runtime import DistributedConfig

from .distributed import find_free_port, redirect_stdout_stderr, setup_envs

# ============================================================================
# Single-process multi-device tests
# ============================================================================


def test_all_gather_single_process():
    """Test all_gather inside shard_map returns the full leading batch."""
    import jax
    from jax import numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec

    from jaqmc.utils.parallel_jax import (
        BATCH_AXIS_NAME,
        all_gather,
        make_mesh,
        shard_map,
    )

    mesh = make_mesh()
    sharding = NamedSharding(mesh, PartitionSpec(BATCH_AXIS_NAME))
    per_device_width = 3
    full_array = jnp.arange(
        jax.device_count() * per_device_width, dtype=jnp.int32
    ).reshape(jax.device_count(), per_device_width)
    sharded = jax.device_put(full_array, sharding)

    gather = shard_map(
        all_gather,
        mesh=mesh,
        in_specs=PartitionSpec(BATCH_AXIS_NAME),
        out_specs=PartitionSpec(),
        check_vma=False,
    )

    result = gather(sharded)

    np.testing.assert_array_equal(np.array(result), np.array(full_array))


def test_pvary_outside_shard_map_is_identity_in_jitted_scan():
    """Test pvary is a no-op without a bound shard_map axis."""
    import jax
    from jax import numpy as jnp

    from jaqmc.utils.parallel_jax import pvary

    @jax.jit
    def scan_sum(values):
        def body(total, value):
            return total + pvary(value), None

        total, _ = jax.lax.scan(body, pvary(jnp.zeros_like(values[0])), values)
        return total

    values = jnp.arange(5, dtype=jnp.float32)
    np.testing.assert_array_equal(scan_sum(values), jnp.sum(values))


def test_pnanmean_weights_finite_values_across_devices():
    """Test pnanmean weights each device by its valid values."""
    import jax
    from jax import numpy as jnp

    from jaqmc.utils import parallel_jax

    if jax.device_count() < 2:
        pytest.skip("requires at least two JAX devices")

    values = np.full((jax.device_count() * 2, 3), np.nan)
    values[:4] = [
        [1.0, np.nan, np.nan],
        [np.nan, 5.0, np.nan],
        [3.0, 7.0, np.nan],
        [np.nan, 9.0, np.nan],
    ]
    sharding = parallel_jax.make_sharding(parallel_jax.DATA_PARTITION)
    reduce_fn = parallel_jax.jit_sharded(
        parallel_jax.pnanmean,
        in_specs=parallel_jax.DATA_PARTITION,
        out_specs=parallel_jax.SHARE_PARTITION,
    )

    result = reduce_fn(jax.device_put(jnp.asarray(values), sharding))

    expected = np.array([2.0, 7.0, np.nan])
    np.testing.assert_allclose(result, expected, equal_nan=True)


def test_shard_rngs_and_jit_sharded_typed_keys():
    """Test shard_rngs and jit_sharded handle typed PRNG keys across devices."""
    import jax

    from jaqmc.utils import parallel_jax

    expected_sharding = parallel_jax.make_sharding(parallel_jax.DATA_PARTITION)
    rngs = parallel_jax.shard_rngs(jax.random.key(0))
    assert rngs.shape == (jax.device_count(),)
    assert rngs.sharding == expected_sharding

    split_rngs = parallel_jax.jit_sharded(
        lambda r: tuple(jax.random.split(r)),
        in_specs=parallel_jax.DATA_PARTITION,
        out_specs=parallel_jax.DATA_PARTITION,
    )
    next_rngs, sub_rngs = split_rngs(rngs)
    assert next_rngs.shape == (jax.device_count(),)
    assert sub_rngs.shape == (jax.device_count(),)
    assert next_rngs.sharding == expected_sharding
    assert sub_rngs.sharding == expected_sharding

    sample_fn = parallel_jax.jit_sharded(
        lambda r: jax.random.normal(r, (2, 3)),
        in_specs=parallel_jax.DATA_PARTITION,
        out_specs=parallel_jax.DATA_PARTITION,
    )
    samples = np.asarray(sample_fn(sub_rngs))
    assert samples.shape == (jax.device_count() * 2, 3)
    if jax.device_count() >= 2:
        assert not np.allclose(samples[:2], samples[2:4])

    # Replicated (SHARE_PARTITION) keys must preserve their shape without
    # spurious squeezing or expanding.
    shared_sharding = parallel_jax.make_sharding(parallel_jax.SHARE_PARTITION)
    shared_scalar_key = jax.device_put(jax.random.key(7), shared_sharding)
    shared_fn = parallel_jax.jit_sharded(
        lambda r: (jax.random.normal(r, (2,)), jax.random.split(r)[0]),
        in_specs=parallel_jax.SHARE_PARTITION,
        out_specs=parallel_jax.SHARE_PARTITION,
    )
    shared_sample, next_shared_key = shared_fn(shared_scalar_key)
    assert shared_sample.shape == (2,)
    assert next_shared_key.shape == ()
    assert next_shared_key.sharding == shared_sharding

    shared_vec_key = jax.device_put(
        jax.random.split(jax.random.key(8), 1), shared_sharding
    )
    vec_fn = parallel_jax.jit_sharded(
        lambda r: r,
        in_specs=parallel_jax.SHARE_PARTITION,
        out_specs=parallel_jax.SHARE_PARTITION,
    )
    assert vec_fn(shared_vec_key).shape == (1,)


def test_process_allgather_single_process():
    """Test process_allgather in single-process multi-device setting.

    Uses XLA_FLAGS to simulate multiple devices on a single machine.
    This tests the basic process_allgather functionality without true distribution,
    including various shapes, dtypes, and pytrees.
    """
    import jax
    from jax import numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec

    from jaqmc.utils.parallel_jax import BATCH_AXIS_NAME, make_mesh, process_allgather

    if jax.device_count() < 2:
        pytest.skip("More than one devices are required to test gathering")
    mesh = make_mesh()

    def shard_array(arr):
        """Helper to shard an array along the batch axis.

        Returns:
            Sharded array.
        """
        sharding = NamedSharding(mesh, PartitionSpec(BATCH_AXIS_NAME))
        return jax.device_put(arr, sharding)

    # Test 1: Various array shapes and dtypes
    test_cases = [
        jnp.arange(20, dtype=jnp.float32).reshape(10, 2),  # 2D array
        jnp.ones((4, 3, 2), dtype=jnp.float32),  # 3D array
        jnp.arange(8, dtype=jnp.int32),  # 1D integer array
        jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32),  # 2D float32
    ]

    for test_array in test_cases:
        sharded = shard_array(test_array)
        result = process_allgather(sharded)
        assert result.shape == test_array.shape
        assert jnp.allclose(test_array, result, rtol=1e-6)

    # Test 2: Pytrees - exact data.py use case
    pytree_test = {
        "positions": jnp.arange(12, dtype=jnp.float32).reshape(6, 2),
        "momenta": jnp.ones((4, 3), dtype=jnp.float32),
        "nested": {
            "field_b": jnp.array([[1.0, 2.0]], dtype=jnp.float32).reshape(2, 1),
        },
    }

    # Shard all arrays in the pytree
    sharded_pytree = jax.tree.map(shard_array, pytree_test)

    # Apply process_allgather to the whole pytree
    result_pytree = jax.tree.map(process_allgather, sharded_pytree)

    # Compare all leaves in the pytree
    leaves_orig, _ = jax.tree.flatten(pytree_test)
    leaves_res, _ = jax.tree.flatten(result_pytree)

    for leaf_orig, leaf_res in zip(leaves_orig, leaves_res, strict=True):
        assert leaf_res.shape == leaf_orig.shape
        assert jnp.allclose(leaf_orig, leaf_res, rtol=1e-6)


# ============================================================================
# Multi-process distributed tests (true distributed arrays)
# ============================================================================


def parallel_jax_worker(
    process_id, num_processes, coordinator_address, queue, env_vars, test_arrays
):
    """Worker function for distributed process_allgather tests.

    Args:
        process_id: Process ID.
        num_processes: Total number of processes.
        coordinator_address: Coordinator address.
        queue: multiprocessing.Queue to send results back.
        env_vars: Dictionary of environment variables to set.
        test_arrays: List of arrays to test process_allgather on.

    Raises:
        AssertionError: If sharding is not working as expected.
    """
    for k, v in env_vars.items():
        os.environ[k] = v

    f = io.StringIO()
    with redirect_stdout_stderr(f):
        try:
            import jax
            from jax.sharding import NamedSharding, PartitionSpec

            from jaqmc.utils.parallel_jax import (
                BATCH_AXIS_NAME,
                make_mesh,
                process_allgather,
            )

            # Initialize distributed runtime
            DistributedConfig(
                coordinator_address=coordinator_address,
                num_processes=num_processes,
                process_id=process_id,
                initialization_timeout=60,
                wait_second_before_connect=0.5,
            ).init_runtime()

            assert jax.process_index() == process_id
            mesh = make_mesh()
            sharding = NamedSharding(mesh, PartitionSpec(BATCH_AXIS_NAME))

            gathered_results = []
            for full_data in test_arrays:
                sharded_data = jax.device_put(full_data, sharding)
                if num_processes > 1:
                    try:
                        _ = np.array(sharded_data)
                        raise AssertionError("Sharding not working!")
                    except RuntimeError:
                        pass
                gathered_results.append(np.array(process_allgather(sharded_data)))

            exit_code = 0
        except Exception:
            import traceback

            traceback.print_exc()
            exit_code = 1
            gathered_results = []

    queue.put((process_id, exit_code, f.getvalue(), gathered_results))


def run_parallel_jax_test(num_processes, test_arrays, mode="cpu"):
    """Run distributed process_allgather test using multiprocessing.

    Returns:
        Sorted list of worker results.
    """
    coordinator_address = f"127.0.0.1:{find_free_port()}"
    queue: multiprocessing.Queue = multiprocessing.Queue()

    processes = []
    for process_id, env_vars in enumerate(setup_envs(num_processes, mode)):
        p = multiprocessing.Process(
            target=parallel_jax_worker,
            args=(
                process_id,
                num_processes,
                coordinator_address,
                queue,
                env_vars,
                test_arrays,
            ),
        )
        p.start()
        processes.append(p)

    try:
        results = [queue.get(timeout=30) for _ in range(num_processes)]
    except Exception:
        pytest.fail("Timed out waiting for worker results")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()

    return sorted(results, key=operator.itemgetter(0))


@pytest.mark.parametrize("mode", ["cpu", "gpu"])
def test_process_allgather_distributed_two_processes(mode: str):
    """Test process_allgather in a true two-process distributed setting."""
    pytest.importorskip("jax", minversion="0.5.0")

    # Verify gathered data
    test_arrays = [
        np.arange(12, dtype=np.float32).reshape(4, 3),
        np.arange(4, dtype=np.int32),
    ]

    results = run_parallel_jax_test(num_processes=2, test_arrays=test_arrays, mode=mode)

    # Verify exit codes and output
    for process_id, exit_code, output, _ in results:
        if exit_code != 0:
            pytest.fail(
                f"Process {process_id} failed with exit code {exit_code}\n"
                f"=== Process {process_id} output ===\n{output}"
            )

    for _, _, _, gathered_list in results:
        assert len(gathered_list) == len(test_arrays)
        for gathered, expected in zip(gathered_list, test_arrays, strict=True):
            assert gathered.shape == expected.shape
            assert np.allclose(gathered, expected, rtol=1e-6)
