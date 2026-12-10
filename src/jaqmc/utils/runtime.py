# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Startup-time runtime configuration for JaQMC applications."""

import logging
import sys
import time
from dataclasses import field
from typing import Literal, Self

import jax
from jax._src import clusters

from jaqmc.utils.config import configurable_dataclass

logger = logging.LoggerAdapter(
    logging.getLogger(__name__), extra={"category": "runtime"}
)


@configurable_dataclass
class LoggingConfig:
    """Configuration for JaQMC logging.

    Args:
        level: Minimum log level to emit. Messages below this severity are hidden.
        stream: Output stream for log messages.
    """

    level: Literal["debug", "info", "warning", "error", "critical"] = "info"
    stream: Literal["stdout", "stderr"] = "stderr"

    @property
    def stream_obj(self):
        if self.stream == "stdout":
            return sys.stdout
        elif self.stream == "stderr":
            return sys.stderr
        else:
            raise ValueError(f"Unknown stream type: {self.stream}")

    def apply(self):
        # JAX has it's own logging handlers and can cause repeated logs
        logging.getLogger("jax").handlers.clear()
        # Absl will pollute the root logger if there's no handler.
        if not logging.root.handlers:
            handler = logging.StreamHandler(self.stream_obj)
            formatter = CategoryFormatter(
                fmt="{levelname:.1} | {asctime} |{category:^10.10}| {message}",
                datefmt="%m-%d %H:%M:%S",
                style="{",
            )
            handler.setFormatter(formatter)
            handler.setLevel(self.level.upper())
            logging.root.addHandler(handler)
        logging.root.setLevel(self.level.upper())


class CategoryFormatter(logging.Formatter):
    def format(self, record):
        if not hasattr(record, "category"):
            record.category = record.name.split(".", 1)[0]
        return super().format(record)


@configurable_dataclass
class JaxConfig:
    """Configuration for JAX global runtime flags.

    Fields default to the active ``jax.config`` state so standard ``JAX_*``
    environment variables work as usual unless overridden in ``jax.*``, except
    ``default_matmul_precision``, which defaults to ``"float32"`` when
    ``JAX_DEFAULT_MATMUL_PRECISION`` is unset.

    Args:
        enable_x64: Whether to allow 64-bit JAX dtypes (``float64`` and
            ``complex128``) instead of truncating them to 32-bit. Built-in
            wavefunction parameters remain ``float32`` by default even when
            ``enable_x64=true``.
        debug_infs: Whether to check every operation for ``inf`` values and
            re-run failing JIT computations without compilation to pinpoint the
            source operation.
        debug_nans: Whether to check every operation for ``NaN`` values and
            re-run failing JIT computations without compilation to pinpoint the
            source operation.
        disable_jit: Whether to disable JIT compilation and execute operations
            in eager Python mode.
        default_matmul_precision: Default matmul precision for 32-bit inputs
            (such as ``"float32"`` / ``"highest"``, ``"tensorfloat32"`` /
            ``"high"``, or ``"bfloat16"`` / ``"fastest"``). Defaults to
            ``"float32"`` when ``JAX_DEFAULT_MATMUL_PRECISION`` is unset so GPUs
            use full single-precision matmuls instead of TensorFloat-32 (TF32) on
            NVIDIA Ampere and newer architectures.
        enable_compilation_cache: Whether to persist compiled executables across
            runs. Defaults to the active JAX setting, normally true. False
            disables JAX caching and all managed cache storage operations.
        compilation_cache_dir: Persistent local path or fsspec URI. Defaults to
            the active JAX cache directory, or ``<workflow.save_path>/jit_cache``
            when unset. An explicit directory shares cache entries across runs.
    """

    enable_x64: bool = field(
        default_factory=lambda: bool(jax.config.values["jax_enable_x64"])
    )
    debug_infs: bool = field(
        default_factory=lambda: bool(jax.config.values["jax_debug_infs"])
    )
    debug_nans: bool = field(
        default_factory=lambda: bool(jax.config.values["jax_debug_nans"])
    )
    disable_jit: bool = field(
        default_factory=lambda: bool(jax.config.values["jax_disable_jit"])
    )
    default_matmul_precision: str = field(
        default_factory=lambda: (
            jax.config.values["jax_default_matmul_precision"] or "float32"
        )
    )

    enable_compilation_cache: bool = field(
        default_factory=lambda: bool(jax.config.values["jax_enable_compilation_cache"])
    )
    compilation_cache_dir: str | None = field(
        default_factory=lambda: (
            str(value)
            if (value := jax.config.values["jax_compilation_cache_dir"])
            else None
        )
    )

    def apply(self) -> None:
        """Apply JAX global configuration flags."""
        jax.config.update("jax_enable_x64", self.enable_x64)
        jax.config.update("jax_debug_infs", self.debug_infs)
        jax.config.update("jax_debug_nans", self.debug_nans)
        jax.config.update("jax_disable_jit", self.disable_jit)
        if self.default_matmul_precision is not None:
            jax.config.update(
                "jax_default_matmul_precision", self.default_matmul_precision
            )

        jax.config.update("jax_enable_compilation_cache", self.enable_compilation_cache)


@configurable_dataclass
class DistributedConfig:
    """Configuration for initializing JAX distributed runtime.

    Args:
        coordinator_address: IP address and port of process 0, the coordinator
            (for example ``192.168.1.10:1234``). Auto-detected under SLURM and
            Open MPI.
        num_processes: Total number of processes across all machines.
            Auto-detected under SLURM and Open MPI.
        process_id: ID of the current process (``0`` to ``num_processes - 1``).
            Auto-detected under SLURM and Open MPI.
        initialization_timeout: Timeout in seconds while waiting for all
            processes to connect.
        wait_second_before_connect: Seconds non-coordinator processes wait
            before connecting, giving the coordinator time to start listening.
    """

    coordinator_address: str | None = None
    num_processes: int = 1
    process_id: int = 0
    initialization_timeout: int = 300
    wait_second_before_connect: float = 10.0

    @classmethod
    def from_env(cls) -> Self:
        """Create a :class:`DistributedConfig` auto-detected from cluster env vars.

        Inspects SLURM and Open MPI environment variables when present and falls
        back to a local single-process configuration.

        Returns:
            A :class:`DistributedConfig` populated from the environment.
        """
        # Explicitly check only Open MPI and SLURM (rather than passing
        # cluster_detection_method=None) so generic K8s/TPU probes do not run
        # on single-node container jobs. initialization_timeout is part of the
        # ClusterEnv interface for K8s/TPU DNS polling and is unused by OMPI/SLURM.
        for detector in (clusters.OmpiCluster, clusters.SlurmCluster):
            if detector.is_env_present():
                coordinator_address, num_processes, process_id, _ = (
                    clusters.ClusterEnv.auto_detect_unset_distributed_params(
                        coordinator_address=None,
                        num_processes=None,
                        process_id=None,
                        local_device_ids=None,
                        cluster_detection_method=detector.name,
                        initialization_timeout=None,
                    )
                )
                if num_processes is not None and process_id is not None:
                    return cls(
                        coordinator_address=coordinator_address,
                        num_processes=num_processes,
                        process_id=process_id,
                    )
        return cls()

    def init_runtime(self) -> None:
        """Initialize JAX distributed runtime for multi-host training."""
        if self.coordinator_address is None or self.num_processes == 1:
            logger.info("Initialize a local runtime.")
            return

        logger.info("server_addr=%s", self.coordinator_address)
        logger.info("num_hosts=%s", self.num_processes)
        logger.info("host_idx=%s", self.process_id)

        if self.process_id > 0:
            logger.info(
                "Sleeping %s seconds before connecting to server...",
                self.wait_second_before_connect,
            )
            time.sleep(self.wait_second_before_connect)
        # Disable JAX's built-in cluster auto-detection because from_env() already
        # resolved the cluster parameters; otherwise, leaving local_device_ids=None
        # causes JAX to restrict visible devices to a single GPU (SLURM_LOCALID /
        # OMPI_COMM_WORLD_LOCAL_RANK) when running one process per multi-GPU node.
        jax.distributed.initialize(
            self.coordinator_address,
            num_processes=self.num_processes,
            process_id=self.process_id,
            cluster_detection_method="deactivate",
            initialization_timeout=self.initialization_timeout,
        )
