# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Persist JAX cache entries with an opaque mirror that tolerates storage failures."""

import hashlib
import logging
import os
import re
import shutil
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np
from jax.experimental import multihost_utils
from jax.experimental.compilation_cache import compilation_cache
from upath import UPath

logger = logging.LoggerAdapter(
    logging.getLogger(__name__), extra={"category": "jit_cache"}
)


@dataclass
class _JaxCacheSnapshot:
    enabled: bool
    cache_dir: str | None
    xla_caches: str | None


def _snapshot_jax_cache_state() -> _JaxCacheSnapshot:
    return _JaxCacheSnapshot(
        jax.config.values["jax_enable_compilation_cache"],
        jax.config.values["jax_compilation_cache_dir"],
        jax.config.values["jax_persistent_cache_enable_xla_caches"],
    )


def _restore_jax_cache_state(snapshot: _JaxCacheSnapshot) -> None:
    compilation_cache.reset_cache()
    jax.config.update("jax_enable_compilation_cache", snapshot.enabled)
    jax.config.update("jax_compilation_cache_dir", snapshot.cache_dir)
    jax.config.update("jax_persistent_cache_enable_xla_caches", snapshot.xla_caches)


@contextmanager
def _without_compilation_cache() -> Generator[None, None, None]:
    # Temporarily disable JAX's persistent compilation cache and restore on exit.
    snapshot = _snapshot_jax_cache_state()
    try:
        compilation_cache.reset_cache()
        jax.config.update("jax_enable_compilation_cache", False)
        yield
    finally:
        _restore_jax_cache_state(snapshot)


def _bind_jax_cache_dir(local_dir: Path) -> None:
    compilation_cache.reset_cache()
    # JAX hashes the temporary directory into executable keys with XLA sub-caches.
    explicit = os.environ.get("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES")
    if explicit is None:
        jax.config.update("jax_persistent_cache_enable_xla_caches", "none")
    elif explicit.strip().lower() not in {"none", ""}:
        logger.warning(
            "Explicit XLA sub-caches can prevent cross-run executable cache hits: "
            "JAX hashes the local temporary cache directory into executable keys."
        )
    jax.config.update("jax_enable_compilation_cache", True)
    compilation_cache.set_cache_dir(str(local_dir))


def _compilation_cache_namespace() -> str:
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
    return f"jax{version}-{kind}-d{jax.device_count()}-p{jax.process_count()}"


def _unwrap_cache_protocol(path: UPath) -> UPath:
    original = path
    try:
        while path.protocol in {"simplecache", "filecache", "blockcache"}:
            uri = str(path)
            if "::" not in uri:
                raise ValueError(f"Unexpected caching URI: {uri}")
            path = UPath(
                uri.split("::", 1)[1],
                **(path.storage_options.get("target_options") or {}),
            )
        return path
    except Exception as error:
        logger.warning("Cannot unwrap compilation cache path %s: %s", original, error)
        return original


def _upload_cache_file(source: Path, destination: UPath) -> int | None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return None
    with source.open("rb") as src:
        try:
            with destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        except BaseException:
            try:
                destination.unlink(missing_ok=True)
            except Exception as error:
                logger.warning("Cannot remove incomplete cache upload: %s", error)
            raise
    return source.stat().st_size


@dataclass
class _CacheMirror:
    target: UPath
    local: Path
    synced_files: set[str] = field(default_factory=set)

    def download(self) -> list[tuple[str, int]] | None:
        count, size = 0, 0
        files: list[tuple[str, int]] = []
        try:
            pending = (
                [self.target] if self.target.exists() and self.target.is_dir() else []
            )
            while pending:
                directory = pending.pop()
                try:
                    entries = list(directory.iterdir())
                except Exception as error:
                    logger.warning(
                        "Cannot list compilation cache %s: %s", directory, error
                    )
                    continue
                for source in entries:
                    destination: Path | None = None
                    try:
                        if source.is_dir():
                            pending.append(source)
                        elif source.is_file():
                            relative = source.relative_to(self.target).as_posix()
                            destination = self.local / relative
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            with (
                                source.open("rb") as src,
                                destination.open("wb") as dst,
                            ):
                                shutil.copyfileobj(src, dst)
                            file_size = destination.stat().st_size
                            size += file_size
                            count += 1
                            self.synced_files.add(relative)
                            files.append((relative, file_size))
                    except Exception as error:
                        if destination is not None:
                            try:
                                destination.unlink(missing_ok=True)
                            except Exception as cleanup_error:
                                logger.warning(
                                    "Cannot remove incomplete cache download: %s",
                                    cleanup_error,
                                )
                                return None
                        logger.warning(
                            "Cannot download compilation cache %s: %s", source, error
                        )
        except Exception as error:
            logger.warning("Cannot read compilation cache %s: %s", self.target, error)
        logger.info(
            "Cache %s -> %s: preloaded %d files (%d bytes)",
            self.target,
            self.local,
            count,
            size,
        )
        return files

    def upload(self) -> None:
        count, size = 0, 0
        started = time.monotonic()
        try:

            def scan_error(error: OSError) -> None:
                logger.warning("Cannot scan local compilation cache: %s", error)

            for directory, _, filenames in os.walk(self.local, onerror=scan_error):
                for name in filenames:
                    source = Path(directory) / name
                    relative = source.relative_to(self.local).as_posix()
                    if relative in self.synced_files:
                        continue
                    try:
                        if not source.is_file():
                            continue
                        uploaded_bytes = _upload_cache_file(
                            source, self.target / relative
                        )
                        if uploaded_bytes is not None:
                            count += 1
                            size += uploaded_bytes
                        self.synced_files.add(relative)
                    except Exception as error:
                        logger.warning(
                            "Cannot upload compilation cache %s: %s", source, error
                        )
        except Exception as error:
            logger.warning("Cannot sync compilation cache: %s", error)
        if count:
            logger.info(
                "Uploaded %d cache files (%d bytes) to %s in %.3fs",
                count,
                size,
                self.target,
                time.monotonic() - started,
            )


_active_scope: ContextVar[_CacheMirror | None] = ContextVar(
    "compilation_cache_scope", default=None
)


def sync_compilation_cache() -> None:
    """Upload new local cache files on process zero at a synchronous safepoint."""
    active = _active_scope.get()
    if active is not None and jax.process_index() == 0:
        try:
            active.upload()
        except Exception as error:
            logger.warning("Cannot sync compilation cache: %s", error)


def _cleanup_temporary_cache(temporary: TemporaryDirectory[str]) -> None:
    try:
        temporary.cleanup()
    except Exception as error:
        logger.warning("Cannot clean up compilation cache: %s", error)


def _multihost_download_consistent(files: list[tuple[str, int]] | None) -> bool:
    if jax.process_count() <= 1:
        return True
    manifest = hashlib.sha256(b"\x01" if files is not None else b"\x00")
    for relative, file_size in sorted(files or []):
        manifest.update(os.fsencode(relative) + f"\0{file_size}\0".encode())
    token = np.frombuffer(manifest.digest(), dtype=np.uint8)
    # process_allgather JIT-compiles; bypass any unverified ambient cache.
    with _without_compilation_cache(), jax.disable_jit(False):
        gathered = np.asarray(multihost_utils.process_allgather(token))
    return bool(np.all(gathered == gathered[0]))


@contextmanager
def compilation_cache_scope(
    target_dir: str | os.PathLike[str] | UPath | None, *, enabled: bool = True
) -> Generator[None, None, None]:
    """Mirror the current environment's bucket into a private local JAX cache.

    All processes download existing entries and, in multi-process runs, verify
    that they preloaded the same files; if processes diverge, compilation
    caching is disabled for the scope so every rank falls back to ordinary JIT
    compilation. Only process zero uploads, after explicit safepoints and on
    normal exit. Storage and I/O failures never interrupt the caller, and
    exceptional exits skip the final upload.

    Args:
        target_dir: Persistent cache root as a local path or fsspec URI, or
            ``None`` for no mirror.
        enabled: Whether to manage the cache. False disables JAX caching in scope.

    Yields:
        Control to the workflow with the temporary cache bound, if available.
    """
    snapshot = _snapshot_jax_cache_state()
    previous = _active_scope.set(None)
    temporary: TemporaryDirectory[str] | None = None
    try:
        if not enabled:
            jax.config.update("jax_enable_compilation_cache", False)
        elif target_dir is not None:
            namespace = _compilation_cache_namespace()
            files: list[tuple[str, int]] | None = None
            mirror: _CacheMirror | None = None
            try:
                target = _unwrap_cache_protocol(UPath(target_dir)) / namespace
                temporary = TemporaryDirectory(prefix="jaqmc-jit-cache-")
                mirror = _CacheMirror(target, Path(temporary.name))
                files = mirror.download()
            except Exception as error:
                logger.warning("Cannot initialize compilation cache: %s", error)
            consistent = _multihost_download_consistent(files)
            if consistent and mirror is not None and files is not None:
                _bind_jax_cache_dir(mirror.local)
                _active_scope.set(mirror)
            else:
                if not consistent:
                    logger.warning(
                        "Preloaded JAX compilation cache differs across processes; "
                        "disabling compilation cache for this scope."
                    )
                compilation_cache.reset_cache()
                jax.config.update("jax_enable_compilation_cache", False)
        yield
        sync_compilation_cache()
    finally:
        _active_scope.reset(previous)
        try:
            _restore_jax_cache_state(snapshot)
        finally:
            if temporary is not None:
                _cleanup_temporary_cache(temporary)
