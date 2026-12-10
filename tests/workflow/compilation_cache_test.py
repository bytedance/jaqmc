# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import signal
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pytest_mock import MockerFixture

from jaqmc.array_types import PRNGKey
from jaqmc.utils.checkpoint import NumPyCheckpointManager
from jaqmc.utils.compilation_cache import (
    _compilation_cache_namespace,
    compilation_cache_scope,
)
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.jax_dataclass import JAXDataclassMeta
from jaqmc.utils.signal_handler import GracefulKiller
from jaqmc.workflow import base as workflow_base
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


@configurable_dataclass
class CacheWorkflow(Workflow):
    def build_runtime(self) -> None:
        self.local_cache_dir = Path(jax.config.values["jax_compilation_cache_dir"])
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
    (restore_dir / "jit_cache" / _compilation_cache_namespace()).mkdir(parents=True)
    (
        (restore_dir / "jit_cache" / _compilation_cache_namespace()) / "restore-only"
    ).write_bytes(b"old executable")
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
        (save_dir / "jit_cache" / _compilation_cache_namespace()) / "new-entry"
    ).read_bytes() == b"new executable"
    assert not (
        (save_dir / "jit_cache" / _compilation_cache_namespace()) / "restore-only"
    ).exists()
    assert (
        (restore_dir / "jit_cache" / _compilation_cache_namespace()) / "restore-only"
    ).read_bytes() == b"old executable"


def test_stageless_workflows_wire_isolated_cache_scopes(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    scope = mocker.spy(workflow_base, "compilation_cache_scope")
    local_dirs: list[Path] = []
    for name in ("first", "second"):
        workflow = CacheWorkflow.from_config(
            {
                "workflow": {"save_path": str(tmp_path / name)},
                "jax": {
                    "enable_compilation_cache": True,
                    "compilation_cache_dir": None,
                },
            }
        )
        assert workflow() is workflow
        scope.assert_called_with(workflow.compilation_cache_dir, enabled=True)
        local_dirs.append(workflow.local_cache_dir)
    assert scope.call_count == 2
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
                local_dir = Path(jax.config.values["jax_compilation_cache_dir"])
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
    tmp_path: Path, signal_handler: GracefulKiller, mocker: MockerFixture, resume: bool
) -> None:
    target = tmp_path / "cache"
    bucket = target / _compilation_cache_namespace()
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
    stage = CounterStage(
        target=(target / _compilation_cache_namespace()), abort=not signal_abort
    )
    rngs = jax.random.key(0)
    initial_state = stage.create_state(rngs)
    if signal_abort:
        signal_handler.exit_gracefully(signal.SIGTERM, None)
    previous_dir = jax.config.values.get("jax_compilation_cache_dir")

    with pytest.raises(SystemExit, match="ABORT"), compilation_cache_scope(target):
        local_dir = Path(jax.config.values["jax_compilation_cache_dir"])
        stage.run(initial_state, context, rngs)

    step, restored = NumPyCheckpointManager(
        context.save_path, prefix="counter"
    ).restore(initial_state, strict=True)
    assert step == 1
    np.testing.assert_array_equal(restored.value, 1)
    assert not target.exists()
    assert not local_dir.exists()
    assert jax.config.values.get("jax_compilation_cache_dir") == previous_dir


class WeakState(StageState, metaclass=JAXDataclassMeta):
    counter: jax.Array
    stddev: jax.Array
    values: jax.Array

    def partition(self) -> Self:
        return jax.tree.map(lambda _: jax.sharding.PartitionSpec(), self)

    def process_allgather(self) -> Self:
        return self


class WeakStage(WorkStage[WeakState]):
    def __init__(self) -> None:
        self.config = WorkStageConfig(iterations=1)
        self.name = "weak"
        self.writers = Writers()
        self.steps: list[int] = []
        self.__post_init__()

    def create_state(self, rngs: PRNGKey, **kwargs: Any) -> WeakState:
        return WeakState(jnp.array(0), jnp.array(0.1), jnp.zeros(4, dtype=jnp.float32))

    def loop(
        self, state: WeakState, initial_step: int, rngs: PRNGKey
    ) -> Iterator[tuple[int, WeakState]]:
        self.steps.append(initial_step)
        yield initial_step, state


def test_fresh_and_resumed_weak_state_lower_identically(
    tmp_path: Path, signal_handler: GracefulKiller
) -> None:
    def weak_scalar_step(state: WeakState) -> WeakState:
        values = state.values.at[state.counter % state.values.size].add(state.stddev)
        stddev = jnp.where(
            state.counter % 2 == 0, state.stddev * 1.1, state.stddev * 0.9
        )
        return WeakState(state.counter + 1, stddev, values)

    step = jax.jit(weak_scalar_step)
    stage = WeakStage()
    rngs = jax.random.key(0)
    initial = stage.create_state(rngs)
    assert initial.counter.weak_type
    assert initial.stddev.weak_type
    context = RunContext(tmp_path, None, signal_handler)
    fresh = stage.run(initial, context, rngs)
    assert (tmp_path / "weak_ckpt_000000.npz").is_file()
    stage.config.iterations = 2
    context.restore_path = tmp_path
    resumed = stage.run(initial, context, rngs)

    assert stage.steps == [0, 1]
    for state in (fresh, resumed):
        assert all(not leaf.weak_type for leaf in jax.tree.leaves(state))
        assert state.counter.dtype == initial.counter.dtype
        assert state.stddev.dtype == initial.stddev.dtype
        np.testing.assert_array_equal(state.values, initial.values)
    assert step.lower(fresh).as_text() == step.lower(resumed).as_text()
