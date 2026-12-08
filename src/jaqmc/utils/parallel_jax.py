# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import logging
from contextlib import suppress
from functools import wraps

import jax
from jax import numpy as jnp

from jaqmc.array_types import PRNGKey, is_jax_key

logger = logging.LoggerAdapter(
    logging.getLogger(__name__), extra={"category": "parallel"}
)

BATCH_AXIS_NAME = "qmc_batch_axis"

DATA_PARTITION = jax.sharding.PartitionSpec(BATCH_AXIS_NAME)
SHARE_PARTITION = jax.sharding.PartitionSpec()


def make_mesh():
    """Create a 1-D device mesh along the batch axis.

    Returns:
        A JAX mesh spanning all available devices.
    """
    return jax.make_mesh((jax.device_count(),), (BATCH_AXIS_NAME,))


def make_sharding(partition):
    """Convert partition specs into NamedSharding objects on the default mesh.

    Returns:
        A pytree of NamedSharding matching the input structure.
    """
    mesh = make_mesh()
    return jax.tree.map(lambda spec: jax.sharding.NamedSharding(mesh, spec), partition)


def _split_rng(rng: PRNGKey) -> PRNGKey:
    return jax.random.split(rng, jax.device_count())


def shard_rngs(rng: PRNGKey) -> PRNGKey:
    """Split a random key across all devices and shard along the batch axis.

    Args:
        rng: Scalar PRNG key to split across devices.

    Returns:
        A 1-D key array of length ``jax.device_count()`` sharded with
        :data:`DATA_PARTITION`.
    """
    # We are not using decorator because `make_sharding` must be called lazily
    return jax.jit(_split_rng, out_shardings=make_sharding(DATA_PARTITION))(rng)


def shard_map(f, /, *, mesh, in_specs, out_specs, check_vma=True):
    """Wrap ``jax.shard_map`` with automatic squeezing of sharded PRNG keys.

    Sharded PRNG keys (mapped with :data:`DATA_PARTITION`) arrive inside ``f``
    as scalar keys and are re-expanded on exit so callers can pass keys created
    by :func:`shard_rngs` directly.

    Args:
        f: Function to execute per device shard.
        mesh: JAX device mesh.
        in_specs: Input partition specs.
        out_specs: Output partition specs.
        check_vma: Whether to enable varying-manual-axes checks.

    Returns:
        A shard-mapped callable wrapping ``f``.
    """

    def map_keys(specs, tree, fn):
        return jax.tree.map(
            lambda s, sub: (
                jax.tree.map(lambda x: fn(x) if is_jax_key(x) else x, sub)
                if s == DATA_PARTITION
                else sub
            ),
            specs,
            tree,
            is_leaf=lambda s: s is None or isinstance(s, jax.sharding.PartitionSpec),
        )

    @wraps(f)
    def wrapped(*args):
        out = f(*map_keys(in_specs, args, lambda x: jnp.squeeze(x, axis=0)))
        return map_keys(out_specs, out, lambda x: jnp.expand_dims(x, axis=0))

    with suppress(AttributeError):
        return jax.shard_map(
            wrapped,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=check_vma,
        )

    from jax.experimental.shard_map import shard_map as exp_shard_map

    return exp_shard_map(wrapped, mesh, in_specs, out_specs, check_rep=check_vma)


def jit_sharded(fn, /, *, in_specs, out_specs, check_vma=True, donate_argnums=None):
    """JIT-compile a function with shard_map in one call.

    Args:
        fn: Function to compile.
        in_specs: Input partition specs for ``shard_map``.
        out_specs: Output partition specs for ``shard_map``.
        check_vma: Whether to enable validity checks during shard_map.
        donate_argnums: Argument indices to donate (passed to ``jax.jit``).

    Returns:
        JIT-compiled, shard-mapped function.
    """
    mesh = make_mesh()
    jit_kwargs = {}
    if donate_argnums is not None:
        jit_kwargs["donate_argnums"] = donate_argnums
    sharded = shard_map(
        fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=check_vma,
    )
    return jax.jit(sharded, **jit_kwargs)


def pvary[ValueT](x: ValueT) -> ValueT:
    """Mark ``x`` as varying across the batch axis inside ``shard_map``.

    Returns:
        The input value annotated as varying, or unchanged outside shard_map.

    Type Parameters:
        ValueT: Arbitrary pytree-like value type preserved across the call.
    """
    if hasattr(jax.lax, "pcast"):
        try:
            return jax.lax.pcast(x, BATCH_AXIS_NAME, to="varying")
        except (ValueError, NameError):
            # Outside a shard_map context (e.g. interactive notebook use).
            logger.warning("Using pvary() outside a shard_map context.")
            return x
    if hasattr(jax.lax, "pvary"):
        try:
            return jax.lax.pvary(x, BATCH_AXIS_NAME)
        except (ValueError, NameError):
            logger.warning("Using pvary() outside a shard_map context.")
            return x
    return x


def pmean[ValueT](x: ValueT) -> ValueT:
    """Average ``x`` across devices along the batch axis.

    Returns:
        The mean of ``x`` across all devices, or ``x`` unchanged outside shard_map.

    Type Parameters:
        ValueT: Arbitrary pytree-like value type preserved across the call.
    """
    try:
        return jax.lax.pmean(x, axis_name=BATCH_AXIS_NAME)
    except NameError:
        # Outside a shard_map context (e.g. interactive notebook use).
        # With a single shard the mean is the identity.
        logger.warning("Using pmean() outside a shard_map context.")
        return x


def psum[ValueT](x: ValueT) -> ValueT:
    """Sum ``x`` across devices along the batch axis.

    Returns:
        The sum of ``x`` across all devices, or ``x`` unchanged outside shard_map.

    Type Parameters:
        ValueT: Arbitrary pytree-like value type preserved across the call.
    """
    try:
        return jax.lax.psum(x, axis_name=BATCH_AXIS_NAME)
    except NameError:
        # With a single shard the sum is also the identity.
        logger.warning("Using psum() outside a shard_map context.")
        return x


def pmax[ValueT](x: ValueT) -> ValueT:
    """Compute maximum of ``x`` across devices along the batch axis.

    Returns:
        The maximum of ``x`` across all devices, or ``x`` unchanged outside shard_map.

    Type Parameters:
        ValueT: Arbitrary pytree-like value type preserved across the call.
    """
    try:
        return jax.lax.pmax(x, axis_name=BATCH_AXIS_NAME)
    except NameError:
        logger.warning("Using pmax() outside a shard_map context.")
        return x


def pnanmean(x):
    """Compute a NaN-aware mean over the leading batch axis and all devices.

    The leading axis of ``x`` must be partitioned across
    :data:`BATCH_AXIS_NAME`.  This reduces that local axis, then weights each
    device's contribution by its number of non-NaN values.  As with
    :func:`jax.numpy.nanmean`, an all-NaN slice produces NaN.

    Returns:
        The mean over the leading batch axis and all devices.
    """
    valid = ~jax.numpy.isnan(x)
    local_sum = jax.numpy.sum(jax.numpy.where(valid, x, 0), axis=0)
    local_count = jax.numpy.sum(valid, axis=0)
    total_sum, total_count = pmean((local_sum, local_count))
    return total_sum / total_count


def all_gather(x):
    """Gather ``x`` from every device along the batch axis and tile the result.

    Args:
        x: Per-device shard to gather across ``BATCH_AXIS_NAME``.

    Returns:
        Array containing the concatenated shards from all devices, with the
        gathered axis merged into the existing leading batch dimension.
    """
    return jax.lax.all_gather(x, axis_name=BATCH_AXIS_NAME, tiled=True)


def process_allgather[ValueT](x: ValueT) -> ValueT:
    """Gather arrays from all devices along the batch axis.

    Collects arrays sharded across devices and materializes the complete
    array on each device. This is useful for checkpointing or when you need
    to access the full dataset on each process.

    This function should mimic the behavior of
    ``jax.experimental.multihost_utils.process_allgather(x, tiled=True)``,
    which is only available for JAX >= 0.8.X

    Args:
        x: Array or pytree of arrays to gather. Each array should be sharded
            along the leading dimension corresponding to BATCH_AXIS_NAME.

    Returns:
        Gathered array or pytree with the same structure and shape as input.
        The sharding is changed from sharded to replicated - each device now
        has a complete copy of the full array instead of just a shard.

    Type Parameters:
        ValueT: Arbitrary pytree-like value type preserved across the call.
    """
    with suppress(ImportError, AttributeError):
        from jax.experimental import multihost_utils

        return multihost_utils.process_allgather(x, tiled=True)

    return shard_map(
        all_gather,
        mesh=make_mesh(),
        # Determine partition specs based on input structure
        in_specs=jax.tree.map(lambda _: jax.sharding.PartitionSpec(BATCH_AXIS_NAME), x),
        out_specs=jax.tree.map(lambda _: jax.sharding.PartitionSpec(), x),
        check_vma=False,
    )(x)


def addressable_data(x):
    """Return the process-local shard of a potentially sharded array.

    For any ``jax.Array`` (sharded or replicated), returns the addressable
    (local) portion as a concrete array without sharding metadata. This is
    needed for init functions (KFAC, samplers) that trace the computation
    and cannot handle arrays with sharding information.

    Args:
        x: Input value, possibly a sharded ``jax.Array``.

    Returns:
        The local (addressable) portion of the array, or *x* unchanged
        if it is not a ``jax.Array``.
    """
    if isinstance(x, jax.Array):
        return x.addressable_data(0)
    return x
