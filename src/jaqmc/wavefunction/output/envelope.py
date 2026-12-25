# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from flax import linen as nn
from flax.typing import Initializer
from jax import Array
from jax import numpy as jnp

__all__ = [
    "Envelope",
    "EnvelopeChannel",
    "EnvelopeInit",
    "EnvelopeInitFn",
    "EnvelopeType",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EnvelopeInit:
    """Flax parameter initializers for one :class:`Envelope` channel.

    Flax invokes ``pi`` with shape ``(n_orbitals, n_atoms, ndets)`` and
    ``sigma`` with shape ``(n_orbitals, n_atoms, ndets)`` for isotropic
    envelopes or ``(n_orbitals, n_atoms, ndim_feat, ndets)`` for diagonal
    envelopes.

    Attributes:
        pi: Flax initializer for envelope weights ``pi``.
        sigma: Flax initializer for envelope decay rates ``sigma``.
    """

    pi: Initializer = nn.initializers.ones
    sigma: Initializer = nn.initializers.ones


type EnvelopeChannel = Literal["shared", "up", "down"]
"""Spin channel requested by :class:`Envelope` during parameter initialization."""

type EnvelopeInitFn = Callable[[tuple[int, int], EnvelopeChannel], EnvelopeInit]
"""Callback returning an :class:`EnvelopeInit` for ``(nspins, channel)``.

Invoked lazily by :class:`Envelope` during parameter initialization only, so
workflows can wire analytical priors without evaluating them on ``apply`` or
when initialization is disabled.
"""


class EnvelopeType(StrEnum):
    r"""Envelope types controlling wavefunction decay near atoms.

    The envelope :math:`E_{ik} = \sum_I \pi_{k, I} \exp(-d_{iIk})` modulates
    orbital output. The effective distance :math:`d_{iIk}` depends on the type.

    Attributes:
        isotropic: Scalar decay rate :math:`d = \sigma \| \mathbf{r} \|`.
            Simple but :math:`\sigma` can go negative.
        abs_isotropic: :math:`d = |\sigma| \| \mathbf{r} \|`.
            Always-decaying variant. Generally preferred.
        diagonal: Per-dimension decay rates
            :math:`d = \| \mathbf{r} \odot \boldsymbol{\sigma} \|`.
        null: No envelope (returns ones).
    """

    isotropic = "isotropic"
    abs_isotropic = "abs_isotropic"
    diagonal = "diagonal"
    null = "null"


class Envelope(nn.Module):
    r"""Envelope function for wavefunctions.

    Computes :math:`E_{ik} = \sum_I \pi_{k, I} \exp(-d_{iIk})` for electron
    :math:`i`, orbital :math:`k`, and atom :math:`I`, where the effective
    distance :math:`d_{iIk}` depends on :class:`EnvelopeType`. Works for both
    OBC (molecules) and PBC (solids).

    Attributes:
        envelope_type: Type of envelope. See :class:`EnvelopeType`.
        ndets: Number of determinants.
        nspins: Tuple of ``(num_spin_up, num_spin_down)`` electrons.
        orbitals_spin_split: If ``True``, uses separate envelope parameters for
            each spin channel (ignored with a warning when either spin channel
            is empty).
        envelope_init: Optional :data:`EnvelopeInitFn` callback invoked lazily
            during parameter initialization. Ignored when ``envelope_type`` is
            :attr:`EnvelopeType.null`. Defaults to uniform ones.
    """

    envelope_type: EnvelopeType
    ndets: int
    nspins: tuple[int, int]
    orbitals_spin_split: bool = False
    envelope_init: EnvelopeInitFn | None = None

    def setup(self):
        """Initialize envelope submodules based on the configuration."""
        n_up, n_down = self.nspins
        common = {"ndets": self.ndets}

        def make_module(n_orbitals: int, env_init: EnvelopeInit) -> nn.Module | None:
            match self.envelope_type:
                case EnvelopeType.isotropic:
                    return _IsotropicEnvelope(
                        n_orbitals=n_orbitals,
                        is_abs=False,
                        pi_init=env_init.pi,
                        sigma_init=env_init.sigma,
                        **common,
                    )
                case EnvelopeType.abs_isotropic:
                    return _IsotropicEnvelope(
                        n_orbitals=n_orbitals,
                        is_abs=True,
                        pi_init=env_init.pi,
                        sigma_init=env_init.sigma,
                        **common,
                    )
                case EnvelopeType.diagonal:
                    return _DiagonalEnvelope(
                        n_orbitals=n_orbitals,
                        pi_init=env_init.pi,
                        sigma_init=env_init.sigma,
                        **common,
                    )
                case EnvelopeType.null:
                    return None
                case _:
                    raise ValueError(f"Unknown envelope: {self.envelope_type!r}")

        self._is_null = self.envelope_type == EnvelopeType.null

        def resolve_init(channel: EnvelopeChannel) -> EnvelopeInit:
            if (
                self._is_null
                or not self.is_initializing()
                or self.envelope_init is None
            ):
                return EnvelopeInit()
            return self.envelope_init(self.nspins, channel)

        if self.orbitals_spin_split and n_up > 0 and n_down > 0:
            self._spin_split = True
            # Each spin channel gets envelope for ALL orbitals
            n_total = sum(self.nspins)
            self._env_up = make_module(n_total, resolve_init("up"))
            self._env_down = make_module(n_total, resolve_init("down"))
        else:
            if self.orbitals_spin_split and self.is_initializing():
                logger.warning(
                    "orbitals_spin_split=True ignored: one spin channel is empty "
                    "(nspins=%s). Using shared envelope parameters.",
                    self.nspins,
                )
            self._spin_split = False
            self._env = make_module(sum(self.nspins), resolve_init("shared"))

    def __call__(self, ae_vectors: Array, r_ae: Array) -> Array:
        """Compute envelope values.

        Args:
            ae_vectors: Atom-electron displacement vectors of shape
                ``(n_elec, n_atoms, ndim_feat)``. For OBC, ``ndim_feat=3``
                (Cartesian). For PBC, ``ndim_feat`` depends on the distance
                function (3 for ``nu_distance``, 6 for ``tri_distance``).
            r_ae: Atom-electron distances of shape ``(n_elec, n_atoms)``.

        Returns:
            Envelope values of shape ``(ndets, n_elec, n_orbitals)`` where
            ``n_orbitals = sum(nspins)``.
        """
        if self._is_null:
            n_elec = ae_vectors.shape[0]
            return jnp.ones((self.ndets, n_elec, n_elec))

        n_up, _ = self.nspins
        if self._spin_split:
            env_up = self._env_up(ae_vectors[:n_up], r_ae[:n_up])
            env_down = self._env_down(ae_vectors[n_up:], r_ae[n_up:])
            return jnp.concatenate([env_up, env_down], axis=1)
        else:
            return self._env(ae_vectors, r_ae)


class _IsotropicEnvelope(nn.Module):
    """Isotropic envelope with scalar sigma per atom-orbital."""

    n_orbitals: int
    ndets: int
    is_abs: bool = False
    pi_init: Initializer = nn.initializers.ones
    sigma_init: Initializer = nn.initializers.ones

    @nn.compact
    def __call__(self, ae_vectors: Array, r_ae: Array) -> Array:
        _, n_atoms = r_ae.shape
        shape = (self.n_orbitals, n_atoms, self.ndets)
        pi = self.param("pi", self.pi_init, shape, jnp.float32)
        sigma = self.param("sigma", self.sigma_init, shape, jnp.float32)

        r = r_ae[:, None, :, None]
        exponent = -jnp.abs(sigma * r) if self.is_abs else sigma * -r
        envelope = jnp.sum(pi * jnp.exp(exponent), axis=2)
        return jnp.transpose(envelope, (2, 0, 1))


class _DiagonalEnvelope(nn.Module):
    """Diagonal envelope with per-dimension decay rates."""

    n_orbitals: int
    ndets: int
    pi_init: Initializer = nn.initializers.ones
    sigma_init: Initializer = nn.initializers.ones

    @nn.compact
    def __call__(self, ae_vectors: Array, r_ae: Array) -> Array:
        _, n_atoms = r_ae.shape
        ndim_feat = ae_vectors.shape[-1]
        pi_shape = (self.n_orbitals, n_atoms, self.ndets)
        sigma_shape = (self.n_orbitals, n_atoms, ndim_feat, self.ndets)
        pi = self.param("pi", self.pi_init, pi_shape, jnp.float32)
        sigma = self.param("sigma", self.sigma_init, sigma_shape, jnp.float32)

        # ae_vectors: (n_elec, n_atoms, ndim_feat) -> (n_elec, 1, n_atoms, ndim_feat, 1)
        ae_expanded = ae_vectors[:, None, :, :, None]
        scaled = sigma * ae_expanded
        r_scaled = jnp.sqrt(jnp.sum(scaled**2, axis=3))
        envelope = jnp.sum(pi * jnp.exp(-r_scaled), axis=2)
        return jnp.transpose(envelope, (2, 0, 1))
