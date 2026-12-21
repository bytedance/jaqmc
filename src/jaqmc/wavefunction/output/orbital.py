# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Sequence

import jax
from flax import linen as nn
from flax.typing import Initializer
from jax import numpy as jnp
from jax.typing import DTypeLike

from jaqmc.array_types import PRNGKey
from jaqmc.utils.array import split_nonempty_channels

__all__ = ["OrbitalProjection", "SplitChannelDense", "approx_equal_det_init"]


def approx_equal_det_init(
    spread: float = 1e-3,
    base_init: Initializer = nn.linear.default_kernel_init,
    *,
    det_axis: int = 0,
    unflatten_shape: Sequence[int] | None = None,
) -> Initializer:
    """Return an initializer interpolating between shared and independent determinants.

    Draws a full parameter tensor using ``base_init``, keeps determinant 0 as
    the base slice, and sets every other determinant slice along ``det_axis``
    to ``sqrt(1 - spread**2) * base + spread * full[d]``. This preserves the
    per-entry variance of ``base_init`` across all determinants for any
    ``spread`` in ``[0, 1]`` while interpolating between identical copies
    (``spread=0.0``) and independent random weights (``spread=1.0``). Small
    positive values such as ``1e-3`` start all determinants with nearly equal
    log-determinant magnitudes while breaking permutation symmetry.

    Args:
        spread: Relative variation across determinants in ``[0, 1]``. ``1.0``
            returns ``base_init`` directly (independent weights per
            determinant); ``0.0`` copies determinant-0 weights identically.
        base_init: Underlying parameter initializer (defaults to LeCun normal).
        det_axis: Axis corresponding to determinants (in ``unflatten_shape``
            when provided, otherwise in ``shape``).
        unflatten_shape: Optional shape used to temporarily unflatten the
            drawn tensor before slicing along ``det_axis`` and reshaping back
            to ``shape``. Pass ``(-1, *features)`` for :class:`flax.linen.DenseGeneral`,
            which flattens kernels to 2-D before calling ``kernel_init``.

    Returns:
        A Flax-compatible parameter initializer.

    Raises:
        ValueError: If ``spread`` is outside ``[0, 1]``.
    """
    if not 0.0 <= spread <= 1.0:
        raise ValueError(f"spread must be in [0, 1], got {spread}.")
    if spread >= 1.0:
        return base_init

    base_scale = math.sqrt(1.0 - spread * spread)

    def init(
        key: PRNGKey, shape: Sequence[int], dtype: DTypeLike = jnp.float32
    ) -> jnp.ndarray:
        full = base_init(key, tuple(shape), dtype)
        if unflatten_shape is not None:
            full = full.reshape(unflatten_shape)
        axis = det_axis % full.ndim
        ndets = full.shape[axis]
        if ndets <= 1:
            return full.reshape(shape)
        base = jax.lax.slice_in_dim(full, 0, 1, axis=axis)
        rest = jax.lax.slice_in_dim(full, 1, ndets, axis=axis)
        perturbed = base_scale * base + spread * rest
        return jnp.concatenate([base, perturbed], axis=axis).reshape(shape)

    return init


class SplitChannelDense(nn.Module):
    """Apply separate dense layers to each spin channel.

    Args:
        channels: Tuple of (num_spin_up, num_spin_down) electrons.
        features: Output feature dimensions for each DenseGeneral layer.
        use_bias: Whether to use bias in dense layers.
        dtype: Projection compute dtype. ``None`` follows the incoming
            activation dtype.
        kernel_init: Initializer for the dense projection kernel.
    """

    channels: tuple[int, int]
    features: list[int]
    use_bias: bool = True
    dtype: DTypeLike | None = None
    kernel_init: Initializer = nn.linear.default_kernel_init

    @nn.compact
    def __call__(self, h_one: jnp.ndarray) -> jnp.ndarray:
        h_in = h_one if self.dtype is None else h_one.astype(self.dtype)
        out = jnp.concatenate(
            [
                nn.DenseGeneral(
                    self.features,
                    use_bias=self.use_bias,
                    dtype=self.dtype,
                    kernel_init=self.kernel_init,
                )(h)
                for h in split_nonempty_channels(h_in, self.channels)
            ]
        )
        if self.dtype is not None:
            return out.astype(jnp.result_type(self.dtype, jnp.float32))
        return out


class OrbitalProjection(nn.Module):
    """Project backbone features to orbital matrix for molecules and solids.

    Handles both spin-split and non-split configurations:

    - When ``orbitals_spin_split=True`` and both spin channels have electrons,
      uses separate DenseGeneral layers per spin channel via
      :class:`SplitChannelDense`.
    - Otherwise, uses a single shared DenseGeneral layer for all electrons.

    Output is transposed to ``(ndets, n_electrons, n_electrons)`` for
    compatibility with determinant calculation.

    Args:
        nspins: Tuple of (num_spin_up, num_spin_down) electrons.
        ndets: Number of determinants.
        orbitals_spin_split: If True, use separate dense layers for each
            spin channel (only effective when both channels have electrons).
        use_bias: Whether to use bias in dense layers.
        dtype: Projection compute dtype. ``None`` follows the incoming
            activation dtype.
        det_init_spread: Relative per-determinant weight variation in
            ``[0, 1]`` passed to :func:`approx_equal_det_init`. ``1.0``
            (default) uses independent random weights per determinant; small
            values such as ``1e-3`` initialize determinants nearly equally
            when training without pretraining.
    """

    nspins: tuple[int, int]
    ndets: int
    orbitals_spin_split: bool = True
    use_bias: bool = False
    dtype: DTypeLike | None = None
    det_init_spread: float = 1.0

    @nn.compact
    def __call__(self, h_one: jnp.ndarray) -> jnp.ndarray:
        """Project single-electron features to orbital matrix.

        Args:
            h_one: Single-electron features of shape ``(n_electrons, hidden_dim)``.

        Returns:
            Orbital matrix of shape ``(ndets, n_electrons, n_electrons)``.
        """
        n_electrons = sum(self.nspins)
        features = [self.ndets, n_electrons]
        kernel_init = approx_equal_det_init(
            self.det_init_spread, det_axis=1, unflatten_shape=(-1, *features)
        )
        active_spins = [s for s in self.nspins if s > 0]
        if self.orbitals_spin_split and len(active_spins) > 1:
            orbitals = SplitChannelDense(
                self.nspins,
                features,
                self.use_bias,
                dtype=self.dtype,
                kernel_init=kernel_init,
            )(h_one)
        else:
            h_in = h_one if self.dtype is None else h_one.astype(self.dtype)
            orbitals = nn.DenseGeneral(
                features,
                use_bias=self.use_bias,
                dtype=self.dtype,
                kernel_init=kernel_init,
            )(h_in)
            if self.dtype is not None:
                orbitals = orbitals.astype(jnp.result_type(self.dtype, jnp.float32))
        return jnp.transpose(orbitals, (1, 0, 2))
