# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fail-open persistent JAX cache backed by an opaque directory mirror."""

import ctypes
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
from upath import UPath

logger = logging.LoggerAdapter(
    logging.getLogger(__name__), extra={"category": "jit_cache"}
)


def default_compilation_cache_enabled() -> bool:
    """Return the active JAX setting, defaulting to true."""
    try:
        return bool(jax.config.values.get("jax_enable_compilation_cache", True))
    except Exception as error:
        logger.warning("Cannot read JAX compilation cache setting: %s", error)
        return True


def default_compilation_cache_dir() -> str | None:
    """Return the active JAX cache directory, if configured."""
    try:
        value = jax.config.values.get("jax_compilation_cache_dir")
        return str(value) if value else None
    except Exception as error:
        logger.warning("Cannot read JAX compilation cache directory: %s", error)
        return None


def set_compilation_cache_enabled(enabled: bool) -> None:
    """Apply the JAX cache enable flag without touching storage."""
    try:
        jax.config.update("jax_enable_compilation_cache", enabled)
    except Exception as error:
        logger.warning("Cannot configure JAX compilation cache: %s", error)


_UNSET = object()


@dataclass
class _JaxCacheSnapshot:
    enabled: bool
    cache_dir: str | None
    xla_caches: object


def _snapshot_jax_cache_state() -> _JaxCacheSnapshot:
    try:
        xla_caches = jax.config.values.get(
            "jax_persistent_cache_enable_xla_caches", _UNSET
        )
    except Exception as error:
        logger.warning("Cannot read JAX XLA cache setting: %s", error)
        xla_caches = _UNSET
    return _JaxCacheSnapshot(
        default_compilation_cache_enabled(), default_compilation_cache_dir(), xla_caches
    )


def _reset_jax_cache() -> bool:
    try:
        from jax.experimental.compilation_cache import compilation_cache

        reset = getattr(compilation_cache, "reset_cache", None)
        if reset is None:
            raise AttributeError("JAX compilation cache reset_cache is unavailable")
        reset()
        return True
    except Exception as error:
        logger.warning("Cannot reset JAX compilation cache: %s", error)
        return False


def _restore_jax_cache_state(snapshot: _JaxCacheSnapshot) -> None:
    _reset_jax_cache()
    set_compilation_cache_enabled(snapshot.enabled)
    try:
        jax.config.update("jax_compilation_cache_dir", snapshot.cache_dir)
    except Exception as error:
        logger.warning("Cannot restore JAX compilation cache directory: %s", error)
    if snapshot.xla_caches is not _UNSET:
        try:
            jax.config.update(
                "jax_persistent_cache_enable_xla_caches", snapshot.xla_caches
            )
        except Exception as error:
            logger.warning("Cannot restore JAX XLA cache setting: %s", error)


def _bind_jax_cache_dir(local_dir: Path) -> bool:
    if not _reset_jax_cache():
        return False
    # JAX hashes the temporary directory into executable keys with XLA sub-caches.
    try:
        explicit = os.environ.get("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES")
        if explicit is None:
            if "jax_persistent_cache_enable_xla_caches" in jax.config.values:
                jax.config.update("jax_persistent_cache_enable_xla_caches", "none")
        elif explicit.strip().lower() not in {"none", ""}:
            logger.warning(
                "Explicit XLA sub-caches can prevent cross-run executable cache hits: "
                "JAX hashes the local temporary cache directory into executable keys."
            )
    except Exception as error:
        logger.warning("Cannot configure JAX XLA cache setting: %s", error)
    try:
        from jax.experimental.compilation_cache import compilation_cache

        jax.config.update("jax_enable_compilation_cache", True)
        setter = getattr(compilation_cache, "set_cache_dir", None)
        if setter is not None:
            setter(str(local_dir))
        else:
            jax.config.update("jax_compilation_cache_dir", str(local_dir))
        return True
    except Exception as error:
        logger.warning("Cannot bind JAX compilation cache: %s", error)
        return False


def _compilation_cache_namespace() -> str:
    try:
        devices = jax.devices()
        if not devices:
            raise ValueError("JAX returned no devices")
        version = re.sub(r"[^a-zA-Z0-9._-]+", "_", jax.__version__).strip("._-")
        kinds = {
            re.sub(
                r"[^a-z0-9]+",
                "_",
                re.sub(r"^nvidia[\s_-]+", "", device.device_kind.lower().strip()),
            ).strip("_")
            for device in devices
        }
        if not version or not all(kinds):
            raise ValueError("Empty JAX version or device kind")
        kind = ".".join(sorted(kinds))
        return f"jax{version}-{kind}-d{jax.device_count()}-p{jax.process_count()}"
    except Exception as error:
        logger.warning("Cannot determine compilation cache namespace: %s", error)
        return "default"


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


class _DirectoryWatcher:
    """Nonblocking Linux directory notifications for an opaque local cache."""

    def __init__(self, directory: Path) -> None:
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.inotify_init1.argtypes = [ctypes.c_int]
        self.libc.inotify_init1.restype = ctypes.c_int
        self.libc.inotify_add_watch.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self.libc.inotify_add_watch.restype = ctypes.c_int
        self.fd: int = self.libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "Cannot create cache directory watcher")
        try:
            self.watch(directory)
        except OSError:
            self.close()
            raise

    def watch(self, directory: Path) -> None:
        # Entry creation/removal/moves, write-close, and watched-directory removal.
        mask = 0x100 | 0x200 | 0x40 | 0x80 | 0x8 | 0x400 | 0x800
        if self.libc.inotify_add_watch(self.fd, os.fsencode(directory), mask) < 0:
            raise OSError(ctypes.get_errno(), "Cannot watch cache directory", directory)

    def changed(self) -> bool:
        """Drain pending events, treating overflow and watch removal as changes.

        Returns:
            Whether any directory event was observed.
        """
        changed = False
        for _ in range(32):
            try:
                if not os.read(self.fd, 65536):
                    return True
                changed = True
            except BlockingIOError:
                return changed
        return True

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


@dataclass
class _CacheMirror:
    target: UPath
    local: Path
    synced_files: set[str] = field(default_factory=set)
    watcher: _DirectoryWatcher | None = field(default=None, init=False)
    scanned: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if sys.platform == "linux":
            try:
                self.watcher = _DirectoryWatcher(self.local)
            except (AttributeError, OSError) as error:
                logger.warning("Cannot watch local cache, using full scans: %s", error)

    def close(self) -> None:
        if self.watcher is not None:
            try:
                self.watcher.close()
            except OSError as error:
                logger.warning("Cannot close cache directory watcher: %s", error)
            self.watcher = None

    def download(self) -> None:
        count, size = 0, 0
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
                            size += destination.stat().st_size
                            count += 1
                            self.synced_files.add(relative)
                    except Exception as error:
                        if destination is not None:
                            try:
                                destination.unlink(missing_ok=True)
                            except Exception as cleanup_error:
                                logger.warning(
                                    "Cannot remove incomplete cache download: %s",
                                    cleanup_error,
                                )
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

    def _scan_files(self) -> Iterator[Path]:
        """Watch directories before enumerating their artifacts.

        Yields:
            Local cache files, excluding directory symlinks.
        """
        pending = [self.local]
        complete = True
        while pending:
            directory = pending.pop()
            try:
                if self.watcher is not None:
                    try:
                        self.watcher.watch(directory)
                    except OSError as error:
                        logger.warning(
                            "Cannot watch cache directory, using full scans: %s", error
                        )
                        self.close()
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))
                        elif entry.is_file():
                            yield Path(entry.path)
            except OSError as error:
                complete = False
                logger.warning("Cannot scan local compilation cache: %s", error)
        self.scanned = complete

    def _has_changes(self) -> bool:
        """Poll notifications, falling back to scanning if they are unavailable.

        Returns:
            Whether a full scan is needed.
        """
        if self.watcher is None:
            return True
        try:
            return self.watcher.changed()
        except OSError as error:
            logger.warning("Cannot poll cache watcher, using full scans: %s", error)
            self.close()
            return True

    def upload(self, *, force: bool = False) -> None:
        count, size = 0, 0
        started = time.monotonic()
        failed = False
        try:
            changed = self._has_changes()
            if not force and self.scanned and not changed:
                return
            for source in self._scan_files():
                relative = source.relative_to(self.local).as_posix()
                if relative in self.synced_files:
                    continue
                try:
                    uploaded_bytes = _upload_cache_file(source, self.target / relative)
                    if uploaded_bytes is not None:
                        count += 1
                        size += uploaded_bytes
                    self.synced_files.add(relative)
                except Exception as error:
                    failed = True
                    logger.warning(
                        "Cannot upload compilation cache %s: %s", source, error
                    )
        except Exception as error:
            failed = True
            logger.warning("Cannot sync compilation cache: %s", error)
        if failed:
            self.scanned = False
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


def sync_compilation_cache(*, force: bool = False) -> None:
    """Upload new local cache files on process zero at a synchronous safepoint.

    Args:
        force: Scan all files even if no directory-change notifications are pending.
    """
    try:
        active = _active_scope.get()
        if active is not None and jax.process_index() == 0:
            active.upload(force=force)
    except Exception as error:
        logger.warning("Cannot sync compilation cache: %s", error)


def _cleanup_temporary_cache(temporary: TemporaryDirectory[str]) -> None:
    try:
        temporary.cleanup()
    except Exception as error:
        logger.warning("Cannot clean up compilation cache: %s", error)


@contextmanager
def compilation_cache_scope(
    target_dir: str | os.PathLike[str] | UPath | None, *, enabled: bool = True
) -> Generator[None, None, None]:
    """Mirror the current environment's bucket into a private local JAX cache.

    All processes download existing entries. Only process zero uploads, after
    explicit safepoints and on normal exit. Storage and adapter failures never
    interrupt the caller, and exceptional exits skip the final upload.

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
    mirror: _CacheMirror | None = None
    try:
        if not enabled:
            set_compilation_cache_enabled(False)
        elif target_dir is not None:
            try:
                target = (
                    _unwrap_cache_protocol(UPath(target_dir))
                    / _compilation_cache_namespace()
                )
                temporary = TemporaryDirectory(prefix="jaqmc-jit-cache-")
                mirror = _CacheMirror(target, Path(temporary.name))
                mirror.download()
                if _bind_jax_cache_dir(mirror.local):
                    _active_scope.set(mirror)
                else:
                    _cleanup_temporary_cache(temporary)
                    temporary = None
                    set_compilation_cache_enabled(False)
            except Exception as error:
                logger.warning("Cannot initialize compilation cache: %s", error)
                set_compilation_cache_enabled(False)
        yield
        sync_compilation_cache(force=True)
    finally:
        _active_scope.reset(previous)
        if mirror is not None:
            mirror.close()
        _restore_jax_cache_state(snapshot)
        if temporary is not None:
            _cleanup_temporary_cache(temporary)
