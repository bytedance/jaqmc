# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
import textwrap
from typing import TypedDict
from unittest.mock import call

from jaqmc.utils.runtime import DistributedConfig, JaxConfig
from jaqmc.workflow.base import Workflow


class RuntimeOutput(TypedDict):
    dtype: str
    warnings: list[str]
    jax_values: dict[str, bool | str | None]
    resolved_jax: dict[str, bool | str | None]


def _run_cli_in_subprocess(
    cli_args: list[str], env_overrides: dict[str, str]
) -> RuntimeOutput:
    script = textwrap.dedent(
        """
        import json
        import sys
        import warnings
        from click.testing import CliRunner
        from jaqmc.utils.cli import make_cli
        from jaqmc.utils.config import config_to_dict
        from jaqmc.workflow.base import Workflow

        result_holder = {}

        @make_cli
        def check_workflow(configs, dotlist, dry_run=False):
            import jax
            import jax.numpy as jnp

            workflow = Workflow.from_config(configs, dotlist)
            workflow.initialize_runtime(dry_run=dry_run)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                arr = jnp.ones(1, dtype=jnp.float64)

            result_holder["dtype"] = str(arr.dtype)
            result_holder["warnings"] = [str(w.message) for w in caught]
            result_holder["jax_values"] = {
                k: jax.config.values[f"jax_{k}"]
                for k in (
                    "enable_x64",
                    "debug_infs",
                    "debug_nans",
                    "disable_jit",
                    "default_matmul_precision",
                    "enable_compilation_cache",
                    "compilation_cache_dir",
                )
            }
            result_holder["resolved_jax"] = config_to_dict(workflow.jax)

        res = CliRunner().invoke(check_workflow, sys.argv[1:])
        assert res.exit_code == 0, res.output
        print(json.dumps(result_holder))
        """
    )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        **env_overrides,
    }
    proc = subprocess.run(
        [sys.executable, "-c", script, *cli_args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_jax_config_apply_updates_enable_x64_and_matmul_precision(mocker):
    update = mocker.patch("jax.config.update")

    JaxConfig(enable_x64=True, default_matmul_precision="highest").apply()

    assert update.mock_calls == [
        call("jax_enable_x64", True),
        call("jax_debug_infs", False),
        call("jax_debug_nans", False),
        call("jax_disable_jit", False),
        call("jax_default_matmul_precision", "highest"),
        call("jax_enable_compilation_cache", True),
    ]


def test_cli_startup_preserves_jax_env_vars_and_allows_cli_overrides(tmp_path):
    out = _run_cli_in_subprocess(
        cli_args=[
            "jax.debug_infs=false",
            "jax.enable_compilation_cache=true",
            "jax.compilation_cache_dir=memory://cli",
        ],
        env_overrides={
            "JAX_ENABLE_X64": "1",
            "JAX_DEBUG_INFS": "1",
            "JAX_DEBUG_NANS": "1",
            "JAX_DISABLE_JIT": "1",
            "JAX_DEFAULT_MATMUL_PRECISION": "highest",
            "JAX_ENABLE_COMPILATION_CACHE": "0",
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "env-cache"),
        },
    )

    expected = {
        "enable_x64": True,
        "debug_infs": False,
        "debug_nans": True,
        "disable_jit": True,
        "default_matmul_precision": "highest",
        "enable_compilation_cache": True,
        "compilation_cache_dir": "memory://cli",
    }
    assert out["dtype"] == "float64"
    assert out["warnings"] == []
    assert out["jax_values"] == {
        **expected,
        "compilation_cache_dir": str(tmp_path / "env-cache"),
    }
    assert out["resolved_jax"] == expected


def test_cli_startup_enables_x64_from_config_without_truncation_warning(tmp_path):
    out = _run_cli_in_subprocess(
        cli_args=["jax.enable_x64=true"],
        env_overrides={
            "JAX_ENABLE_X64": "0",
            "JAX_ENABLE_COMPILATION_CACHE": "0",
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "env-cache"),
        },
    )

    assert out["dtype"] == "float64"
    assert out["warnings"] == []
    assert out["jax_values"] == {
        "enable_x64": True,
        "debug_infs": False,
        "debug_nans": False,
        "disable_jit": False,
        "default_matmul_precision": "float32",
        "enable_compilation_cache": False,
        "compilation_cache_dir": str(tmp_path / "env-cache"),
    }
    assert out["resolved_jax"] == out["jax_values"]


def test_distributed_config_auto_detects_slurm_and_allows_overrides(monkeypatch):
    assert DistributedConfig.from_env() == DistributedConfig()

    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setenv("SLURM_STEP_NODELIST", "node[01-02]")
    monkeypatch.setenv("SLURM_NTASKS", "2")
    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.setenv("SLURM_LOCALID", "0")

    detected = DistributedConfig.from_env()
    assert detected.coordinator_address is not None
    assert detected.coordinator_address.startswith("node01:")
    assert detected.num_processes == 2
    assert detected.process_id == 1

    workflow = Workflow.from_config({}, ["distributed.wait_second_before_connect=2.5"])
    assert workflow.distributed == DistributedConfig(
        coordinator_address=detected.coordinator_address,
        num_processes=2,
        process_id=1,
        wait_second_before_connect=2.5,
    )


def test_distributed_config_prefers_ompi_inside_slurm_allocation(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    monkeypatch.setenv("OMPI_MCA_orte_hnp_uri", "1531576320.0;tcp://10.96.0.1:34911")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "2")
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_RANK", "0")

    detected = DistributedConfig.from_env()
    assert detected.coordinator_address is not None
    assert detected.coordinator_address.startswith("10.96.0.1:")
    assert detected.num_processes == 4
    assert detected.process_id == 2
