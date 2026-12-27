# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import jax
from flax import linen as nn
from flax.typing import Initializer
from jax import Array, lax
from jax import numpy as jnp

from jaqmc.laplacian import (
    ArrayOrLapTuple,
    AutoLaplacianFallback,
    LapTuple,
    Local1Jacobian,
    custom_laplacian,
)
from jaqmc.laplacian.sparse import OwnerRole, OwnerRoles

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


# Accumulate over atoms via lax.scan instead of a 4D broadcasted jnp.sum:
# - Any jnp.sum over a broadcasted exp routes through XLA GPU's input_reduce_fusion
#   emitter (even when n_atoms is the innermost axis), causing multi-minute compile
#   stalls and slower kernels once n_atoms >= 16.
# - unroll=4 cuts accumulator HBM traffic 4x to reach the GPU exp (SFU) compute roof
#   while staying below JAX's n_atoms // unroll == 1 loop-elision cliff (worst-case
#   flat unroll is 7 iterations, avoiding register spilling at any molecule size).
# - jax.checkpoint on each scan step avoids saving per-atom intermediates onto a
#   (n_atoms, batch, ndets, n_elec, n_orbitals[, ndim_feat]) reverse-mode tape in
#   HBM, preventing multi-GB memory bloat and 2x-5x slower parameter/input grads.
_ATOM_SCAN_UNROLL = 4


def _output_local1_owners(in_jac: Local1Jacobian) -> OwnerRoles:
    """Map an input ``(n_elec, ...)`` owner role to ``(ndets, n_elec, n_orbitals)``.

    Returns:
        Owner roles aligned to the ``(ndets, n_elec, n_orbitals)`` output layout.

    Raises:
        AutoLaplacianFallback: If the input owner axis is not ``0`` or ``None``.
    """
    owner = in_jac.owners[0]
    if owner.axis == 0:
        return OwnerRoles(OwnerRole(axis=1, values=owner.values))
    if owner.axis is None:
        return in_jac.owners
    raise AutoLaplacianFallback(
        f"envelope custom rule requires owner axis 0 or None, got {owner.axis}"
    )


def _scan_local1_laplacian(
    in_jac: Local1Jacobian,
    template: Array,
    ndets: int,
    n_orbitals: int,
    out_dtype: jnp.dtype,
    step: Callable[
        [tuple[Array, Array, Array], tuple[Array, ...]],
        tuple[tuple[Array, Array, Array], None],
    ],
    xs: tuple[Array, ...],
) -> LapTuple[Local1Jacobian]:
    """Run an atom-wise Forward Laplacian scan and pack the ``Local1Jacobian`` result.

    Returns:
        ``LapTuple`` with ``Local1Jacobian`` derivatives aligned to
        ``(ndets, n_elec, n_orbitals)``.
    """
    out_owners = _output_local1_owners(in_jac)
    coord_dim, n_elec = in_jac.blocks[0].shape[:2]
    val_shape = (ndets, n_elec, n_orbitals)
    init = (
        jnp.zeros_like(template, shape=val_shape, dtype=out_dtype),
        jnp.zeros_like(template, shape=(coord_dim, *val_shape), dtype=out_dtype),
        jnp.zeros_like(template, shape=val_shape, dtype=out_dtype),
    )
    (val, jac_blocks, lap), _ = lax.scan(
        jax.checkpoint(step), init, xs, unroll=_ATOM_SCAN_UNROLL
    )
    return LapTuple(
        val,
        Local1Jacobian(
            blocks=jac_blocks[None, ...],
            owners=out_owners,
            input_shape=in_jac.input_shape,
            input_owner_axis=in_jac.input_owner_axis,
        ),
        lap,
    )


class _IsotropicEnvelope(nn.Module):
    """Isotropic envelope with scalar sigma per atom-orbital."""

    n_orbitals: int
    ndets: int
    is_abs: bool = False
    pi_init: Initializer = nn.initializers.ones
    sigma_init: Initializer = nn.initializers.ones

    def _params(self, n_atoms: int) -> tuple[Array, Array]:
        shape = (self.n_orbitals, n_atoms, self.ndets)
        pi = self.param("pi", self.pi_init, shape, jnp.float32)
        sigma = self.param("sigma", self.sigma_init, shape, jnp.float32)
        return pi, sigma

    @nn.compact
    @custom_laplacian
    def __call__(self, ae_vectors: Array, r_ae: Array) -> Array:
        del ae_vectors
        n_elec, n_atoms = r_ae.shape
        pi, sigma = self._params(n_atoms)
        sigma_eff = jnp.abs(sigma) if self.is_abs else sigma

        pi_t = jnp.transpose(pi, (1, 2, 0))  # (n_atoms, ndets, n_orbitals)
        sigma_t = jnp.transpose(sigma_eff, (1, 2, 0))
        r_t = jnp.transpose(r_ae, (1, 0))  # (n_atoms, n_elec)
        init = jnp.zeros_like(
            r_ae,
            shape=(self.ndets, n_elec, self.n_orbitals),
            dtype=jnp.result_type(r_ae, pi, sigma_eff),
        )

        def step(acc: Array, xs: tuple[Array, Array, Array]) -> tuple[Array, None]:
            pi_i, sigma_i, r_i = xs
            exponent = -(sigma_i[:, None, :] * r_i[None, :, None])
            return acc + pi_i[:, None, :] * jnp.exp(exponent), None

        envelope, _ = lax.scan(
            jax.checkpoint(step), init, (pi_t, sigma_t, r_t), unroll=_ATOM_SCAN_UNROLL
        )
        return envelope

    @__call__.def_laplacian_rule
    def _call_rule(
        self,
        ae_vectors: ArrayOrLapTuple,
        r_ae: ArrayOrLapTuple,
    ) -> LapTuple[Local1Jacobian]:
        del ae_vectors
        if not isinstance(r_ae, LapTuple) or not isinstance(
            r_ae.jacobian, Local1Jacobian
        ):
            raise AutoLaplacianFallback("isotropic envelope requires Local1 r_ae")

        r = r_ae.x
        pi, sigma = self._params(r.shape[1])
        if isinstance(pi, LapTuple) or isinstance(sigma, LapTuple):
            raise AutoLaplacianFallback("isotropic envelope requires untracked params")
        sigma_eff = jnp.abs(sigma) if self.is_abs else sigma

        dr = r_ae.jacobian.blocks[0]  # (coord_dim, n_elec, n_atoms)
        lap_r = r_ae.laplacian  # (n_elec, n_atoms)
        dr_sq = jnp.sum(dr**2, axis=0)  # (n_elec, n_atoms)

        xs = (
            jnp.transpose(pi, (1, 2, 0)),  # (n_atoms, ndets, n_orbitals)
            jnp.transpose(sigma_eff, (1, 2, 0)),
            jnp.transpose(r, (1, 0)),  # (n_atoms, n_elec)
            jnp.transpose(dr, (2, 0, 1)),  # (n_atoms, coord_dim, n_elec)
            jnp.transpose(lap_r, (1, 0)),  # (n_atoms, n_elec)
            jnp.transpose(dr_sq, (1, 0)),  # (n_atoms, n_elec)
        )

        def step(
            acc: tuple[Array, Array, Array],
            xs_i: tuple[Array, ...],
        ) -> tuple[tuple[Array, Array, Array], None]:
            val_acc, jac_acc, lap_acc = acc
            pi_i, sigma_i, r_i, dr_i, lap_r_i, dr_sq_i = xs_i
            s = sigma_i[:, None, :]
            f = pi_i[:, None, :] * jnp.exp(-(s * r_i[None, :, None]))
            df = -s * f
            d2f = -s * df
            return (
                val_acc + f,
                jac_acc + df[None, ...] * dr_i[:, None, :, None],
                lap_acc + df * lap_r_i[None, :, None] + d2f * dr_sq_i[None, :, None],
            ), None

        return _scan_local1_laplacian(
            r_ae.jacobian,
            r,
            self.ndets,
            self.n_orbitals,
            jnp.result_type(r, pi, sigma_eff),
            step,
            xs,
        )


class _DiagonalEnvelope(nn.Module):
    """Diagonal envelope with per-dimension decay rates."""

    n_orbitals: int
    ndets: int
    pi_init: Initializer = nn.initializers.ones
    sigma_init: Initializer = nn.initializers.ones

    def _params(self, n_atoms: int, ndim_feat: int) -> tuple[Array, Array]:
        pi_shape = (self.n_orbitals, n_atoms, self.ndets)
        sigma_shape = (self.n_orbitals, n_atoms, ndim_feat, self.ndets)
        pi = self.param("pi", self.pi_init, pi_shape, jnp.float32)
        sigma = self.param("sigma", self.sigma_init, sigma_shape, jnp.float32)
        return pi, sigma

    @nn.compact
    @custom_laplacian
    def __call__(self, ae_vectors: Array, r_ae: Array) -> Array:
        del r_ae
        n_elec, n_atoms, ndim_feat = ae_vectors.shape
        pi, sigma = self._params(n_atoms, ndim_feat)

        pi_t = jnp.transpose(pi, (1, 2, 0))  # (n_atoms, ndets, n_orbitals)
        sigma_t = jnp.transpose(
            sigma, (1, 3, 0, 2)
        )  # (n_atoms, ndets, n_orbitals, ndim_feat)
        ae_t = jnp.transpose(ae_vectors, (1, 0, 2))  # (n_atoms, n_elec, ndim_feat)
        init = jnp.zeros_like(
            ae_vectors,
            shape=(self.ndets, n_elec, self.n_orbitals),
            dtype=jnp.result_type(ae_vectors, pi, sigma),
        )

        def step(acc: Array, xs: tuple[Array, Array, Array]) -> tuple[Array, None]:
            pi_i, sigma_i, ae_i = xs
            scaled = sigma_i[:, None, :, :] * ae_i[None, :, None, :]
            r_scaled = jnp.sqrt(jnp.sum(scaled**2, axis=-1))
            return acc + pi_i[:, None, :] * jnp.exp(-r_scaled), None

        envelope, _ = lax.scan(
            jax.checkpoint(step), init, (pi_t, sigma_t, ae_t), unroll=_ATOM_SCAN_UNROLL
        )
        return envelope

    @__call__.def_laplacian_rule
    def _call_rule(
        self,
        ae_vectors: ArrayOrLapTuple,
        r_ae: ArrayOrLapTuple,
    ) -> LapTuple[Local1Jacobian]:
        del r_ae
        if not isinstance(ae_vectors, LapTuple) or not isinstance(
            ae_vectors.jacobian, Local1Jacobian
        ):
            raise AutoLaplacianFallback("diagonal envelope requires Local1 ae_vectors")

        ae = ae_vectors.x  # (n_elec, n_atoms, ndim_feat)
        _, n_atoms, ndim_feat = ae.shape
        pi, sigma = self._params(n_atoms, ndim_feat)
        if isinstance(pi, LapTuple) or isinstance(sigma, LapTuple):
            raise AutoLaplacianFallback("diagonal envelope requires untracked params")

        dae = ae_vectors.jacobian.blocks[0]  # (coord_dim, n_elec, n_atoms, ndim_feat)
        lap_ae = ae_vectors.laplacian  # (n_elec, n_atoms, ndim_feat)
        dae_sq = jnp.sum(dae**2, axis=0)  # (n_elec, n_atoms, ndim_feat)

        xs = (
            jnp.transpose(pi, (1, 2, 0)),  # (n_atoms, ndets, n_orbitals)
            jnp.transpose(sigma, (1, 3, 0, 2)),  # (n_atoms, ndets, n_orb, ndim_feat)
            jnp.transpose(ae, (1, 0, 2)),  # (n_atoms, n_elec, ndim_feat)
            jnp.transpose(dae, (2, 0, 1, 3)),  # (n_atoms, coord_dim, n_elec, ndim_feat)
            jnp.transpose(lap_ae, (1, 0, 2)),  # (n_atoms, n_elec, ndim_feat)
            jnp.transpose(dae_sq, (1, 0, 2)),  # (n_atoms, n_elec, ndim_feat)
        )

        def step(
            acc: tuple[Array, Array, Array],
            xs_i: tuple[Array, ...],
        ) -> tuple[tuple[Array, Array, Array], None]:
            val_acc, jac_acc, lap_acc = acc
            pi_i, sigma_i, ae_i, dae_i, lap_ae_i, dae_sq_i = xs_i
            sigma_sq = sigma_i**2
            scaled = sigma_i[:, None, :, :] * ae_i[None, :, None, :]
            d = jnp.sqrt(jnp.sum(scaled**2, axis=-1))
            inv_d = jnp.where(d > 0, 1.0 / jnp.where(d > 0, d, 1.0), 0.0)
            f = pi_i[:, None, :] * jnp.exp(-d)

            # g = (u / d) * sigma = (sigma^2 * ae) / d = dd / dae
            g = (sigma_sq[:, None, :, :] * ae_i[None, :, None, :]) * inv_d[..., None]
            dd = jnp.einsum("deof,cef->cdeo", g, dae_i)
            dd_sq = jnp.sum(dd**2, axis=0)
            v_sq = jnp.einsum("dof,ef->deo", sigma_sq, dae_sq_i)
            g_dot_lap = jnp.einsum("deof,ef->deo", g, lap_ae_i)
            lap_d = (v_sq - dd_sq) * inv_d + g_dot_lap
            return (
                val_acc + f,
                jac_acc - f[None, ...] * dd,
                lap_acc + f * (dd_sq - lap_d),
            ), None

        return _scan_local1_laplacian(
            ae_vectors.jacobian,
            ae,
            self.ndets,
            self.n_orbitals,
            jnp.result_type(ae, pi, sigma),
            step,
            xs,
        )
