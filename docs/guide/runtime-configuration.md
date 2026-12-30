# Runtime Configuration

Runtime configuration keys live at the root of the config file. JaQMC applies
them before the workflow starts, so they are shared across all system commands
instead of belonging to one system reference page.

These keys configure logging, JAX global flags, and optional JAX distributed
initialization at startup. For workflow, system, optimizer, sampler, and writer
keys, use the command-specific configuration references under each system page.

## Logging (`logging.*`)

```{eval-rst}
.. config-defaults:: jaqmc.utils.runtime.LoggingConfig
   :prefix: logging
```

## JAX runtime (`jax.*`)

Standard JAX environment variables (such as `JAX_ENABLE_X64=1` or
`JAX_DEBUG_NANS=1`) work as usual. Any `jax.*` key left unset in YAML or on the
CLI inherits the active `jax.config` state at startup, while setting a `jax.*`
key explicitly overrides the environment variable. The one exception to JAX's
stock defaults is `jax.default_matmul_precision`, which JaQMC defaults to
`"float32"` when `JAX_DEFAULT_MATMUL_PRECISION` is unset so GPUs do not silently
drop to reduced-precision TensorFloat-32 (TF32).

```{eval-rst}
.. config-defaults:: jaqmc.utils.runtime.JaxConfig
   :prefix: jax
```

(persistent-compilation-cache)=
### Persistent compilation cache

JaQMC persists JAX compilation artifacts in `<workflow.save_path>/jit_cache`
by default, allowing compatible computations to reuse compiled executables
across restarts. An explicit
{cfgkey}`jax.compilation_cache_dir <guide-runtime-configuration-cfg-jax-compilation-cache-dir>`
selects a local directory or a remote URI supported by `UPath`, such as
`hdfs://` or `s3://`. A shared directory enables reuse across runs with different
save paths:

```yaml
jax:
  compilation_cache_dir: /shared/jaqmc/jit_cache
```

Remote URIs require the corresponding filesystem backend in the runtime
environment. HDFS requires `pyarrow`, Hadoop with `libhdfs`, a JVM, and the
cluster's configuration. S3 requires `s3fs` and credentials with access to the
target bucket.

Entries are partitioned into subdirectories by JAX version, device kind, device
count, and process count. Runs rescheduled across GPU models or node counts
preload only the matching environment's entries and reuse earlier buckets when
returning to that environment.

The default reads only the current save directory. Resuming from a different
`workflow.restore_path` or evaluating a `workflow.source_path` does not preload
those directories' caches. Setting `jax.compilation_cache_dir` explicitly
provides cross-directory sharing.

{cfgkey}`jax.enable_compilation_cache <guide-runtime-configuration-cfg-jax-enable-compilation-cache>`
controls persistent caching. `jax.enable_compilation_cache=false` disables it
without creating, reading, or writing cache directories. `--dry-run` also
performs no cache I/O. Missing backend dependencies or storage failures produce
warnings and leave the workflow running with ordinary JIT compilation. An
unavailable backend means no cache persistence to that storage. In
multi-process runs, if processes preload different cache files, JaQMC logs a
warning and disables persistent caching for the scope so every process falls
back to ordinary JIT compilation.

`JAX_ENABLE_COMPILATION_CACHE` and `JAX_COMPILATION_CACHE_DIR` supply defaults
unless overridden in YAML or on the CLI. JAX's native `JAX_*` environment
variables control cache tuning directly, including
`JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` for the minimum compilation time
required to persist an executable. JaQMC defaults
`JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES` to `none` when unset to preserve
cross-run executable reuse. Explicit environment settings are respected,
although enabling XLA caches can prevent persistent executable cache hits
across runs.

For slow first-time GPU JIT compilation on large systems, see
[Slow GPU JIT Compilation](#slow-gpu-jit-compilation) for an `XLA_FLAGS`
workaround.

(distributed-runtime)=
## Distributed runtime (`distributed.*`)

Under SLURM (`srun`) or Open MPI (`mpirun`), `coordinator_address`,
`num_processes`, and `process_id` are detected automatically from the cluster
environment. Set `distributed.*` only when launching manually across machines
or overriding a detected value. For launch examples and cluster setup notes,
see <project:multi-device.md>.

```{eval-rst}
.. config-defaults:: jaqmc.utils.runtime.DistributedConfig
   :prefix: distributed
```

## Next Steps

- See <project:configuration.md> for YAML layering, CLI overrides, and `--dry-run`.
- See <project:running-workflows.md> for stage lifecycle, checkpoints, and output files.
