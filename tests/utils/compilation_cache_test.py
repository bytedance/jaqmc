# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import jax
import numpy as np
import pytest
from jax.experimental import multihost_utils
from upath import UPath

from jaqmc.utils.compilation_cache import (
    _compilation_cache_namespace,
    compilation_cache_scope,
    sync_compilation_cache,
)


@pytest.mark.parametrize("protocol", ["file", "simplecache::memory"])
def test_recursive_mirror_and_incremental_upload(tmp_path, mocker, protocol):
    uri = (
        f"file://{tmp_path}/persistent"
        if protocol == "file"
        else f"memory://{uuid4()}/persistent"
    )
    target = UPath(uri) / _compilation_cache_namespace()
    (target / "nested").mkdir(parents=True)
    (target / "nested" / "preloaded").write_bytes(b"opaque\x00bytes")
    previous = jax.config.values.get("jax_compilation_cache_dir")
    root = (
        UPath(uri)
        if protocol == "file"
        else UPath(f"simplecache::{uri}", memory={"auto_mkdir": False})
    )
    remote_open = mocker.spy(type(target), "open")
    with compilation_cache_scope(root):
        local = Path(jax.config.values["jax_compilation_cache_dir"])
        assert (local / "nested" / "preloaded").read_bytes() == b"opaque\x00bytes"
        if protocol == "simplecache::memory":
            opened = [call.args[0] for call in remote_open.call_args_list]
            assert opened
            assert all(
                path.storage_options.get("auto_mkdir") is False for path in opened
            )
        (local / "nested" / "new").write_bytes(b"new executable")
        (local / "existing").write_bytes(b"not overwritten")
        (target / "existing").write_bytes(b"existing executable")
        sync_compilation_cache()
        assert (target / "nested" / "new").read_bytes() == b"new executable"
        assert (target / "existing").read_bytes() == b"existing executable"
        remote_open.reset_mock()
        remote_exists = mocker.spy(type(target), "exists")
        sync_compilation_cache()
        remote_open.assert_not_called()
        remote_exists.assert_not_called()
    assert not local.exists()
    assert jax.config.values.get("jax_compilation_cache_dir") == previous


@pytest.mark.parametrize("rank", [0, 1])
def test_missing_target_is_lazy_and_only_rank_zero_uploads(tmp_path, mocker, rank):
    mocker.patch("jax.process_index", return_value=rank)
    target = tmp_path / "cache"
    with compilation_cache_scope(target):
        assert not target.exists()
        (Path(jax.config.values["jax_compilation_cache_dir"]) / "compiled").write_bytes(
            b"executable"
        )
    assert target.exists() == (rank == 0)
    if rank == 0:
        assert (
            (UPath(target) / _compilation_cache_namespace()) / "compiled"
        ).read_bytes() == b"executable"


def test_one_unreadable_file_does_not_block_other_downloads(mocker, caplog):
    target = UPath(f"memory://{uuid4()}/cache") / _compilation_cache_namespace()
    target.mkdir(parents=True)
    (target / "bad").write_bytes(b"bad")
    (target / "good").write_bytes(b"good")
    original = type(target).open

    def open_file(path, *args, **kwargs):
        if path.name == "bad":
            raise OSError("unreadable")
        return original(path, *args, **kwargs)

    mocker.patch.object(type(target), "open", open_file)
    with compilation_cache_scope(target.parent):
        assert (
            Path(jax.config.values["jax_compilation_cache_dir"]) / "good"
        ).read_bytes() == b"good"
    assert "unreadable" in caplog.text


def test_partial_upload_is_removed_and_retried(monkeypatch, caplog):
    target = UPath(f"memory://{uuid4()}/cache") / _compilation_cache_namespace()
    with compilation_cache_scope(target.parent):
        local = Path(jax.config.values["jax_compilation_cache_dir"])
        (local / "entry").write_bytes(b"complete executable")

        def fail_after_partial_copy(source, destination):
            destination.write(source.read(4))
            raise OSError("interrupted upload")

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfileobj", fail_after_partial_copy)
            sync_compilation_cache()
        assert not (target / "entry").exists()
        sync_compilation_cache()
        assert (target / "entry").read_bytes() == b"complete executable"
    assert "interrupted upload" in caplog.text


@pytest.mark.parametrize("initial", [None, "xla_gpu_per_fusion_autotune_cache_dir"])
def test_xla_cache_policy_and_restoration(tmp_path, monkeypatch, caplog, initial):
    previous = jax.config.values.get("jax_persistent_cache_enable_xla_caches")
    jax.config.update("jax_persistent_cache_enable_xla_caches", initial)
    if initial is None:
        monkeypatch.delenv("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", raising=False)
    else:
        monkeypatch.setenv("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", initial)
    try:
        with compilation_cache_scope(tmp_path / "cache"):
            assert jax.config.values.get("jax_persistent_cache_enable_xla_caches") == (
                initial or "none"
            )
        assert (
            jax.config.values.get("jax_persistent_cache_enable_xla_caches") == initial
        )
        if initial is not None:
            assert "can prevent cross-run executable cache hits" in caplog.text
    finally:
        jax.config.update("jax_persistent_cache_enable_xla_caches", previous)


def test_environment_buckets_isolate_artifacts_and_reuse_previous_environment(
    tmp_path, monkeypatch
):
    root = tmp_path / "cache"
    root.mkdir()
    (root / "old-flat-entry").write_bytes(b"unpartitioned executable")
    baseline = ("0.9.1", ["NVIDIA H20"], 32, 4)
    alternate = (
        "0.9.1+dev/git",
        ["NVIDIA H20", "NVIDIA A100-SXM4-80GB", "NVIDIA H20"],
        16,
        2,
    )
    monkeypatch.setattr(
        multihost_utils,
        "process_allgather",
        lambda token: np.stack([token] * jax.process_count()),
    )
    for index, environment in enumerate((baseline, alternate, baseline)):
        version, kinds, device_count, process_count = environment
        monkeypatch.setattr(jax, "__version__", version)
        monkeypatch.setattr(
            jax,
            "devices",
            lambda kinds=kinds: [SimpleNamespace(device_kind=kind) for kind in kinds],
        )
        monkeypatch.setattr(
            jax, "device_count", lambda device_count=device_count: device_count
        )
        monkeypatch.setattr(
            jax, "process_count", lambda process_count=process_count: process_count
        )
        with compilation_cache_scope(root):
            local = Path(jax.config.values["jax_compilation_cache_dir"])
            preloaded = {
                file.name: file.read_bytes()
                for file in local.rglob("*")
                if file.is_file()
            }
            assert preloaded == ({"entry": b"baseline"} if index == 2 else {})
            artifact = b"alternate" if index == 1 else b"baseline"
            (local / "entry").write_bytes(artifact)
        assert (
            (UPath(root) / _compilation_cache_namespace()) / "entry"
        ).read_bytes() == artifact
    assert (root / "jax0.9.1-h20-d32-p4" / "entry").read_bytes() == b"baseline"
    assert (
        root / "jax0.9.1_dev_git-a100_sxm4_80gb.h20-d16-p2" / "entry"
    ).read_bytes() == b"alternate"


JIT_SCRIPT = """
import logging
import sys
import jax
import jax.numpy as jnp
from jaqmc.utils.compilation_cache import compilation_cache_scope
logging.basicConfig(level=logging.WARNING)
logging.getLogger('jax').setLevel(logging.DEBUG)
with compilation_cache_scope(sys.argv[1]):
    @jax.jit
    def cache_probe(x):
        return jnp.sin(x) + x * x
    result = cache_probe(jnp.arange(128, dtype=jnp.float32)).block_until_ready()
    assert float(result[0]) == 0.0
print('verified')
"""


def test_real_cross_process_jit_cache_hit(tmp_path):
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_ENABLE_COMPILATION_CACHE": "1",
        "JAX_DISABLE_JIT": "0",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
    }
    target = tmp_path / "cache"
    first = subprocess.run(
        [sys.executable, "-c", JIT_SCRIPT, str(target)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    assert first.stdout.strip() == "verified"
    assert any(file.is_file() for file in target.rglob("*"))
    assert re.search(
        r"Writing (jit_)?cache_probe to persistent compilation cache", first.stderr
    )
    second = subprocess.run(
        [sys.executable, "-c", JIT_SCRIPT, str(target)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    assert second.stdout.strip() == "verified"
    assert re.search(
        r"Persistent compilation cache hit for '(jit_)?cache_probe'", second.stderr
    )
    assert not re.search(
        r"Writing (jit_)?cache_probe to persistent compilation cache", second.stderr
    )
