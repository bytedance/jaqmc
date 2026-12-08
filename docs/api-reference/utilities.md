# Utilities

Helper functions for array manipulation, function transformations, clipping, units, supercell construction, checkpointing, structured NPY storage, runtime setup, signal handling, and multi-device parallelism. For conceptual guides, see <project:../guide/multi-device.md>, <project:../guide/runtime-configuration.md>, and <project:../extending/jax-for-jaqmc.md>.

## Function transforms

Wrappers for extracting real/imaginary parts, chunked vectorization, and handling complex-valued JAX functions.

```{eval-rst}
.. autotype:: jaqmc.utils.func_transform.CompatibleFunc

.. autofunction:: jaqmc.utils.func_transform.with_real
.. autofunction:: jaqmc.utils.func_transform.with_imag
.. autofunction:: jaqmc.utils.func_transform.with_output
.. autofunction:: jaqmc.utils.func_transform.transform_maybe_complex
.. autofunction:: jaqmc.utils.func_transform.linearize_maybe_complex
.. autofunction:: jaqmc.utils.func_transform.grad_maybe_complex
.. autofunction:: jaqmc.utils.func_transform.hessian_maybe_complex
.. autofunction:: jaqmc.utils.func_transform.transform_with_data
.. autofunction:: jaqmc.utils.chunked_vmap.chunked_vmap
```

## Array utilities and JAX dataclasses

```{eval-rst}
.. autofunction:: jaqmc.utils.array.array_partitions
.. autofunction:: jaqmc.utils.array.split_nonempty_channels
.. autofunction:: jaqmc.utils.array.match_first_axis_of
.. autoclass:: jaqmc.utils.jax_dataclass.JAXDataclassMeta
```

## Linear algebra

```{eval-rst}
.. autofunction:: jaqmc.utils.linalg.slogdet_blocks
```

## Clipping

```{eval-rst}
.. autofunction:: jaqmc.utils.clip.clip_observable
.. autofunction:: jaqmc.utils.clip.mad_clip
.. autofunction:: jaqmc.utils.clip.iqr_clip
```

## Units

```{eval-rst}
.. autoclass:: jaqmc.utils.units.LengthUnit
```

## Supercell construction

```{eval-rst}
.. autofunction:: jaqmc.utils.supercell.get_reciprocal_vectors
.. autofunction:: jaqmc.utils.supercell.get_primitive_kpts_for_supercell
.. autofunction:: jaqmc.utils.supercell.get_supercell_copies
.. autofunction:: jaqmc.utils.supercell.fold_to_reciprocal_voronoi
.. autofunction:: jaqmc.utils.supercell.get_supercell_kpts_in_first_bz
.. autofunction:: jaqmc.utils.supercell.supercell_fractional_kpts
```

## Checkpointing

```{eval-rst}
.. autoclass:: jaqmc.utils.checkpoint.NumPyCheckpointManager
   :members:

.. autotype:: jaqmc.utils.checkpoint.PathLike

.. autofunction:: jaqmc.utils.checkpoint.tree_to_npz
.. autofunction:: jaqmc.utils.checkpoint.tree_from_npz
.. autofunction:: jaqmc.utils.checkpoint.from_npz
```

## Structured NPY storage

```{eval-rst}
.. autoclass:: jaqmc.utils.npy.NPYReadWrite
   :members:
```

## Runtime setup

```{eval-rst}
.. autoclass:: jaqmc.utils.runtime.LoggingConfig
   :members:

.. autoclass:: jaqmc.utils.runtime.JaxConfig
   :members:

.. autoclass:: jaqmc.utils.runtime.DistributedConfig
   :members:

.. autoclass:: jaqmc.utils.signal_handler.GracefulKiller
   :members:
```

## Multi-device parallelism

```{eval-rst}
.. autodata:: jaqmc.utils.parallel_jax.BATCH_AXIS_NAME
.. autodata:: jaqmc.utils.parallel_jax.DATA_PARTITION
.. autodata:: jaqmc.utils.parallel_jax.SHARE_PARTITION
.. autofunction:: jaqmc.utils.parallel_jax.make_mesh
.. autofunction:: jaqmc.utils.parallel_jax.make_sharding
.. autofunction:: jaqmc.utils.parallel_jax.shard_rngs
.. autofunction:: jaqmc.utils.parallel_jax.shard_map
.. autofunction:: jaqmc.utils.parallel_jax.jit_sharded
.. autofunction:: jaqmc.utils.parallel_jax.pvary
.. autofunction:: jaqmc.utils.parallel_jax.pmean
.. autofunction:: jaqmc.utils.parallel_jax.psum
.. autofunction:: jaqmc.utils.parallel_jax.pmax
.. autofunction:: jaqmc.utils.parallel_jax.pnanmean
.. autofunction:: jaqmc.utils.parallel_jax.all_gather
.. autofunction:: jaqmc.utils.parallel_jax.process_allgather
.. autofunction:: jaqmc.utils.parallel_jax.addressable_data
```

## Array type aliases

```{eval-rst}
.. autotype:: jaqmc.array_types.PRNGKey
.. autotype:: jaqmc.array_types.Params
.. autotype:: jaqmc.array_types.PyTree
.. autotype:: jaqmc.array_types.ArrayTree
.. autotype:: jaqmc.array_types.ArrayLikeTree
```
