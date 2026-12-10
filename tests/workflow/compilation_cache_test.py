# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaqmc.array_types import PRNGKey
from jaqmc.utils.checkpoint import NumPyCheckpointManager
from jaqmc.utils.compilation_cache import compilation_cache_scope
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.jax_dataclass import JAXDataclassMeta
from jaqmc.utils.signal_handler import GracefulKiller
from jaqmc.workflow.base import Workflow
from jaqmc.workflow.stage import base as stage_base
from jaqmc.workflow.stage.base import (
    RunContext,
    StageAbort,
    StageState,
    WorkStage,
    WorkStageConfig,
)
from jaqmc.writer import Writers


def _local_cache_dir() -> Path:
    directory = jax.config.values.get("jax_compilation_cache_dir")
    assert isinstance(directory, str)
    return Path(directory)


def _active_bucket(root: Path) -> Path:
    version = re.sub(r"[^a-zA-Z0-9._-]+", "_", jax.__version__).strip("._-")
    kinds = {
        re.sub(
            r"[^a-z0-9]+",
            "_",
            re.sub(r"^nvidia[\s_-]+", "", device.device_kind.lower().strip()),
        ).strip("_")
        for device in jax.devices()
    }
    kind = ".".join(sorted(kinds))
    return root / f"jax{version}-{kind}-d{jax.device_count()}-p{jax.process_count()}"


@configurable_dataclass
class CacheWorkflow(Workflow):
    def build_runtime(self) -> None:
        self.local_cache_dir = _local_cache_dir()
        self.preloaded: dict[str, bytes] = {
            file.relative_to(self.local_cache_dir).as_posix(): file.read_bytes()
            for file in self.local_cache_dir.rglob("*")
            if file.is_file()
        }

    def run(self) -> None:
        (self.local_cache_dir / "new-entry").write_bytes(b"new executable")


def test_dry_run_leaves_output_and_cache_binding_unchanged(tmp_path: Path) -> None:
    previous_dir = jax.config.values.get("jax_compilation_cache_dir")
    workflow = CacheWorkflow.from_config(
        {
            "workflow": {"save_path": str(tmp_path / "run")},
            "jax": {"enable_compilation_cache": True, "compilation_cache_dir": None},
        }
    )

    assert workflow(dry_run=True) is workflow

    assert not (tmp_path / "run").exists()
    assert jax.config.values.get("jax_compilation_cache_dir") == previous_dir


def test_cross_directory_resume_does_not_preload_restore_cache(tmp_path: Path) -> None:
    restore_dir = tmp_path / "restore"
    (_active_bucket(restore_dir / "jit_cache")).mkdir(parents=True)
    (_active_bucket(restore_dir / "jit_cache") / "restore-only").write_bytes(
        b"old executable"
    )
    save_dir = tmp_path / "save"
    workflow = CacheWorkflow.from_config(
        {
            "workflow": {
                "save_path": str(save_dir),
                "restore_path": str(restore_dir),
            },
            "jax": {"enable_compilation_cache": True, "compilation_cache_dir": None},
        }
    )

    workflow()

    assert workflow.preloaded == {}
    assert (
        _active_bucket(save_dir / "jit_cache") / "new-entry"
    ).read_bytes() == b"new executable"
    assert not (_active_bucket(save_dir / "jit_cache") / "restore-only").exists()
    assert (
        _active_bucket(restore_dir / "jit_cache") / "restore-only"
    ).read_bytes() == b"old executable"


def test_custom_workflows_preload_and_flush_without_stages_sequentially(
    tmp_path: Path,
) -> None:
    previous_dir = jax.config.values.get("jax_compilation_cache_dir")
    previous_enabled = jax.config.values.get("jax_enable_compilation_cache")
    local_dirs: list[Path] = []
    for name in ("first", "second"):
        save_dir = tmp_path / name
        (_active_bucket(save_dir / "jit_cache") / "nested").mkdir(parents=True)
        (_active_bucket(save_dir / "jit_cache") / "nested" / name).write_bytes(
            name.encode()
        )
        workflow = CacheWorkflow.from_config(
            {
                "workflow": {"save_path": str(save_dir)},
                "jax": {
                    "enable_compilation_cache": True,
                    "compilation_cache_dir": None,
                },
            }
        )

        assert workflow() is workflow

        assert workflow.preloaded == {f"nested/{name}": name.encode()}
        assert (
            _active_bucket(save_dir / "jit_cache") / "new-entry"
        ).read_bytes() == b"new executable"
        assert not workflow.local_cache_dir.exists()
        assert jax.config.values.get("jax_compilation_cache_dir") == previous_dir
        assert jax.config.values.get("jax_enable_compilation_cache") == previous_enabled
        local_dirs.append(workflow.local_cache_dir)
    assert local_dirs[0] != local_dirs[1]


class CounterState(StageState, metaclass=JAXDataclassMeta):
    value: jax.Array

    def partition(self) -> Self:
        return jax.tree.map(lambda _: jax.sharding.PartitionSpec(), self)

    def process_allgather(self) -> Self:
        return self


class CounterStage(WorkStage[CounterState]):
    def __init__(self, *, target: Path | None = None, abort: bool = False) -> None:
        self.config = WorkStageConfig(iterations=2)
        self.name = "counter"
        self.writers = Writers()
        self.target = target
        self.abort = abort
        self.__post_init__()

    def create_state(self, rngs: PRNGKey, **kwargs: Any) -> CounterState:
        return CounterState(jnp.asarray(0))

    def loop(
        self, state: CounterState, initial_step: int, rngs: PRNGKey
    ) -> Iterator[tuple[int, CounterState]]:
        for step in range(initial_step, self.config.iterations):
            state = CounterState(state.value + 1)
            if self.target is not None:
                if step:
                    assert (self.target / "step-0").read_bytes() == b"executable"
                local_dir = _local_cache_dir()
                (local_dir / f"step-{step}").write_bytes(b"executable")
            if self.abort:
                raise StageAbort(step, state)
            yield step, state


@pytest.fixture
def signal_handler() -> Iterator[GracefulKiller]:
    handler = GracefulKiller()
    try:
        yield handler
    finally:
        signal.signal(signal.SIGINT, handler.original_int)
        signal.signal(signal.SIGTERM, handler.original_term)


@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "resumed"])
def test_stage_syncs_first_step_and_workflow_exit_flushes(
    tmp_path: Path, signal_handler: GracefulKiller, mocker, resume: bool
) -> None:
    target = tmp_path / "cache"
    bucket = _active_bucket(target)
    context = RunContext(tmp_path / "run", None, signal_handler)
    stage = CounterStage(target=bucket)
    rngs = jax.random.key(0)
    if resume:
        with compilation_cache_scope(target):
            stage.run(stage.create_state(rngs), context, rngs)
        context.restore_path = context.save_path
        stage.config.iterations = 4
    initial_step = 2 if resume else 0
    sync = mocker.spy(stage_base, "sync_compilation_cache")

    with compilation_cache_scope(target):
        result = stage.run(stage.create_state(rngs), context, rngs)
        assert (bucket / f"step-{initial_step}").read_bytes() == b"executable"
        assert not (bucket / f"step-{initial_step + 1}").exists()
        sync.assert_called_once_with()

    assert (bucket / f"step-{initial_step + 1}").read_bytes() == b"executable"
    assert int(result.value) == initial_step + 2


@pytest.mark.parametrize("signal_abort", [False, True], ids=["stage", "signal"])
def test_abort_saves_checkpoint_without_uploading_cache(
    tmp_path: Path, signal_handler: GracefulKiller, signal_abort: bool
) -> None:
    target = tmp_path / "cache"
    context = RunContext(tmp_path / "run", None, signal_handler)
    stage = CounterStage(target=_active_bucket(target), abort=not signal_abort)
    rngs = jax.random.key(0)
    initial_state = stage.create_state(rngs)
    if signal_abort:
        signal_handler.exit_gracefully(signal.SIGTERM, None)
    previous_dir = jax.config.values.get("jax_compilation_cache_dir")

    with pytest.raises(SystemExit, match="ABORT"), compilation_cache_scope(target):
        local_dir = _local_cache_dir()
        stage.run(initial_state, context, rngs)

    step, restored = NumPyCheckpointManager(
        context.save_path, prefix="counter"
    ).restore(initial_state, strict=True)
    assert step == 1
    np.testing.assert_array_equal(restored.value, 1)
    assert not target.exists()
    assert not local_dir.exists()
    assert jax.config.values.get("jax_compilation_cache_dir") == previous_dir


def test_stage_can_run_without_a_workflow_or_cache_scope(
    tmp_path: Path, signal_handler: GracefulKiller
) -> None:
    stage = CounterStage()
    rngs = jax.random.key(0)
    context = RunContext(tmp_path, None, signal_handler)

    result = stage.run(stage.create_state(rngs), context, rngs)

    assert int(result.value) == 2
    assert not (tmp_path / "jit_cache").exists()


WEAK_STATE_RESUME_SCRIPT = """
import json
import logging
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
from jaqmc.utils.checkpoint import NumPyCheckpointManager
from jaqmc.utils.compilation_cache import compilation_cache_scope
from jaqmc.utils.jax_dataclass import JAXDataclassMeta
from jaqmc.utils.signal_handler import GracefulKiller
from jaqmc.workflow.stage.base import RunContext, StageState, WorkStage, WorkStageConfig
from jaqmc.writer import Writers

logging.basicConfig(level=logging.INFO)
logging.getLogger('jax').setLevel(logging.DEBUG)

class WeakState(StageState, metaclass=JAXDataclassMeta):
    counter: jax.Array
    stddev: jax.Array
    values: jax.Array

    def partition(self):
        return jax.tree.map(lambda _: jax.sharding.PartitionSpec(), self)

    def process_allgather(self):
        return self

@jax.jit
def weak_scalar_step(state):
    values = state.values.at[state.counter % state.values.size].add(state.stddev)
    stddev = jnp.where(state.counter % 2 == 0, state.stddev * 1.1, state.stddev * 0.9)
    return WeakState(state.counter + 1, stddev, values)

class WeakStage(WorkStage[WeakState]):
    def __init__(self, iterations):
        self.config = WorkStageConfig(iterations=iterations)
        self.name = 'weak'
        self.writers = Writers()
        self.steps = []
        self.__post_init__()

    def create_state(self, rngs, **kwargs):
        return WeakState(jnp.array(0), jnp.array(0.1), jnp.zeros(4, dtype=jnp.float32))

    def loop(self, state, initial_step, rngs):
        for step in range(initial_step, self.config.iterations):
            self.steps.append(step)
            state = weak_scalar_step(state)
            yield step, state

root = Path(sys.argv[1])
iterations = int(sys.argv[2])
stage = WeakStage(iterations)
rngs = jax.random.key(0)
initial = stage.create_state(rngs)
assert initial.counter.weak_type
assert initial.stddev.weak_type
context = RunContext(
    root / 'run', root / 'run' if iterations == 2 else None, GracefulKiller()
)
with compilation_cache_scope(root / 'cache'):
    result = stage.run(initial, context, rngs)
    if iterations == 1:
        # Isolate resume-step compilation from first-use decoding kernels.
        _, decoded = NumPyCheckpointManager(root / 'run', prefix='weak').restore(
            initial, strict=True
        )
        assert not decoded.counter.weak_type
        assert not decoded.stddev.weak_type
print(json.dumps({
    'steps': stage.steps,
    'counter': int(result.counter),
    'values': result.values.tolist(),
}))
"""


def test_first_checkpoint_resume_reuses_weak_scalar_step_cache(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_ENABLE_X64": "0",
        "JAX_ENABLE_COMPILATION_CACHE": "1",
        "JAX_DISABLE_JIT": "0",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
        "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none",
    }
    first = subprocess.run(
        [sys.executable, "-c", WEAK_STATE_RESUME_SCRIPT, str(tmp_path), "1"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    assert json.loads(first.stdout)["steps"] == [0]
    assert (tmp_path / "run" / "weak_ckpt_000000.npz").is_file()
    entries = {
        file.relative_to(tmp_path / "cache")
        for file in (tmp_path / "cache").rglob("*")
        if file.is_file()
    }
    assert entries
    assert re.search(
        r"Writing (jit_)?weak_scalar_step to persistent compilation cache", first.stderr
    )
    resumed = subprocess.run(
        [sys.executable, "-c", WEAK_STATE_RESUME_SCRIPT, str(tmp_path), "2"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    result = json.loads(resumed.stdout)
    assert result["steps"] == [1]
    assert result["counter"] == 2
    np.testing.assert_allclose(result["values"], [0.1, 0.11, 0.0, 0.0], rtol=1e-6)
    assert re.search(
        r"Persistent compilation cache hit for '(jit_)?weak_scalar_step'",
        resumed.stderr,
    )
    assert {
        file.relative_to(tmp_path / "cache")
        for file in (tmp_path / "cache").rglob("*")
        if file.is_file()
    } == entries
