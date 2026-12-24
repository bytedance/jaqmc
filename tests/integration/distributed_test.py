# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Distributed multi-process training tests."""

import io
import multiprocessing
import operator
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.utils.distributed import find_free_port, redirect_stdout_stderr, setup_envs


def init_runtime(workflow):
    """Set up typed workflow runtime settings before execution."""
    workflow.initialize_runtime()


def run_hydrogen_atom(distributed, save_path):
    from jaqmc.app.hydrogen_atom import HydrogenAtomTrainWorkflow

    workflow = HydrogenAtomTrainWorkflow.from_config(
        {
            "distributed": distributed,
            "workflow": {"save_path": save_path},
            "train": {"run": {"iterations": 1, "burn_in": 1}},
        }
    )
    init_runtime(workflow)
    workflow()


def run_molecule(distributed, save_path):
    from jaqmc.app.molecule import MoleculeTrainWorkflow

    workflow = MoleculeTrainWorkflow.from_config(
        {
            "distributed": distributed,
            "system": {"module": "atom", "symbol": "H"},
            "wf": {"hidden_dims_single": [4, 4], "hidden_dims_double": [2, 2]},
            "workflow": {
                "save_path": save_path,
                "batch_size": 4,
            },
            "pretrain": {"run": {"iterations": 1, "burn_in": 1}},
            "train": {"run": {"iterations": 1, "burn_in": 1}},
        }
    )
    init_runtime(workflow)
    workflow()


def run_solid(distributed, save_path):
    from jaqmc.app.solid import SolidTrainWorkflow

    workflow = SolidTrainWorkflow.from_config(
        {
            "distributed": distributed,
            "system": {"module": "two_atom_chain", "vacuum_separation": 10.0},
            "wf": {"hidden_dims_single": [4, 4], "hidden_dims_double": [2, 2]},
            "workflow": {
                "save_path": save_path,
                "batch_size": 4,
            },
            "pretrain": {"run": {"iterations": 1, "burn_in": 1}},
            "train": {"run": {"iterations": 1, "burn_in": 1}},
        }
    )
    init_runtime(workflow)
    workflow()


def worker_fn(run, distributed_config, save_path, queue, env_vars):
    """Worker function for multiprocessing distributed tests."""
    coordinator_address, num_processes, process_id = distributed_config
    for k, v in env_vars.items():
        os.environ[k] = v

    f = io.StringIO()
    with redirect_stdout_stderr(f):
        distributed = {
            "coordinator_address": coordinator_address,
            "num_processes": num_processes,
            "process_id": process_id,
            "initialization_timeout": 60,
            "wait_second_before_connect": 0.5,
        }
        try:
            run(distributed, save_path)
            exit_code = 0
        except Exception as e:
            import traceback

            sys.stderr.write(f"Worker {process_id} failed: {e}\n")
            traceback.print_exc()
            exit_code = 1

    queue.put((process_id, exit_code, f.getvalue()))


def run_distributed_test(run, num_processes, tmp_path, mode="cpu"):
    """Run distributed test using multiprocessing.

    Returns:
        Sorted list of worker results.
    """
    coordinator_address = f"127.0.0.1:{find_free_port()}"
    queue: multiprocessing.Queue = multiprocessing.Queue()

    processes = []
    for process_id, env_vars in enumerate(setup_envs(num_processes, mode)):
        distributed = (
            coordinator_address if num_processes > 1 else None,
            num_processes,
            process_id,
        )
        p = multiprocessing.Process(
            target=worker_fn,
            args=(run, distributed, str(tmp_path), queue, env_vars),
        )
        p.start()
        processes.append(p)

    try:
        results = [queue.get(timeout=180) for _ in range(num_processes)]
    except Exception:
        pytest.fail("Timed out waiting for worker results")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()

    return sorted(results, key=operator.itemgetter(0))


@pytest.mark.integration
@pytest.mark.parametrize(
    "run",
    [run_hydrogen_atom, run_molecule, run_solid],
)
@pytest.mark.parametrize(
    ("num_processes", "mode"),
    [(2, "cpu"), (2, "gpu")],
)
def test_distributed_training(tmp_path: Path, run, num_processes, mode):
    """Unified test for distributed training across various configurations."""
    if num_processes != 1:
        # Old JAX version does not have good distributed running support on CPU
        pytest.importorskip("jax", minversion="0.6.0")

    results = run_distributed_test(
        run, num_processes=num_processes, tmp_path=tmp_path, mode=mode
    )

    for process_id, exit_code, output in results:
        if exit_code != 0:
            pytest.fail(
                f"Process {process_id} failed with exit code {exit_code}\n"
                f"=== Process {process_id} output ===\n{output}"
            )

    # Verification
    ckpts = list(tmp_path.glob("train_ckpt_*.npz"))
    assert ckpts, "No checkpoints were created"

    stats_npy = tmp_path / "train_stats.npy"
    assert stats_npy.exists()
    f = np.load(stats_npy)
    assert len(f["loss"]) == 1

    if run in {run_molecule, run_solid}:
        assert (tmp_path / "reference.npz").exists()

    if num_processes > 1:
        found_log = any(
            "server_addr" in out or "num_hosts" in out for _, _, out in results
        )
        assert found_log, "No distributed initialization logs found"
    else:
        assert "2 local XLA devices across 1 processes" in results[0][2]


def run_cache_preload(distributed, save_path):
    import jax
    from upath import UPath

    from jaqmc.utils.compilation_cache import (
        _compilation_cache_namespace,
        compilation_cache_scope,
    )
    from jaqmc.utils.runtime import DistributedConfig

    DistributedConfig(**distributed).init_runtime()
    rank = jax.process_index()
    root = Path(save_path) / str(rank)
    bucket = root / _compilation_cache_namespace()
    bucket.mkdir(parents=True)
    entry = bucket / "entry"
    entry.write_bytes(b"abc")

    with compilation_cache_scope(root):
        local = Path(jax.config.values["jax_compilation_cache_dir"])
        assert (local / "entry").read_bytes() == b"abc"

    from unittest.mock import patch

    previous_enabled = jax.config.values["jax_enable_compilation_cache"]
    previous_dir = jax.config.values["jax_compilation_cache_dir"]

    def expect_disabled():
        with compilation_cache_scope(root):
            assert not jax.config.values["jax_enable_compilation_cache"]
            assert jax.config.values["jax_compilation_cache_dir"] == previous_dir
        assert jax.config.values["jax_enable_compilation_cache"] == previous_enabled

    if rank == 1:
        entry.unlink()
    with jax.disable_jit():
        expect_disabled()

    if rank == 1:
        entry.write_bytes(b"a")
    expect_disabled()

    def interrupted_copy(src, dst):
        dst.write(src.read(1))
        raise OSError("interrupted download")

    if rank == 1:
        entry.write_bytes(b"abc")
        with patch("shutil.copyfileobj", interrupted_copy):
            expect_disabled()
    else:
        expect_disabled()

    if rank == 1:
        with patch(
            "jaqmc.utils.compilation_cache.TemporaryDirectory",
            side_effect=OSError("disk full"),
        ):
            expect_disabled()
    else:
        expect_disabled()

    with (
        patch.object(type(UPath(root)), "open", side_effect=OSError("boom")),
        compilation_cache_scope(root),
    ):
        local = Path(jax.config.values["jax_compilation_cache_dir"])
        assert list(local.rglob("*")) == []

    with (
        patch(
            "jaqmc.utils.compilation_cache.TemporaryDirectory",
            side_effect=OSError("disk full"),
        ),
        compilation_cache_scope(root),
    ):
        assert not jax.config.values["jax_enable_compilation_cache"]


@pytest.mark.integration
def test_multihost_cache_preload(tmp_path):
    pytest.importorskip("jax", minversion="0.6.0")
    for _, code, output in run_distributed_test(run_cache_preload, 2, tmp_path):
        assert code == 0, output
