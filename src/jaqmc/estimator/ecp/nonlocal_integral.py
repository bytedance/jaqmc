# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

r"""Nonlocal ECP integration using spherical quadrature.

.. seealso:: :doc:`/guide/estimators/ecp` for formulas and background.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
from jax import numpy as jnp

from jaqmc.array_types import PRNGKey
from jaqmc.geometry.pbc import wrap_positions
from jaqmc.utils import parallel_jax

from .quadrature import Quadrature

__all__ = ["make_nonlocal_integral"]


def make_nonlocal_integral(
    num_channels: int,
    quadrature: Quadrature | Sequence[Quadrature],
    lattice: jnp.ndarray | None = None,
    twist: jnp.ndarray | None = None,
    *,
    max_points_per_electron: int | None = None,
    tile_size: int | None = None,
) -> Callable[..., jnp.ndarray]:
    """Create a tiled evaluator of nonlocal ECP angular integrals.

    Args:
        num_channels: Number of ECP channels, including the local channel.
        quadrature: One rule, or the rules indexed by ``quadrature_indices``.
        lattice: PBC lattice vectors. ``None`` selects OBC.
        twist: Fractional twist angles used for the Bloch phase.
        max_points_per_electron: Static upper bound on the sum of point counts
            over selected cores. Must be positive and bound every possible
            selected combination, not serve as a truncation budget. Defaults to
            ``n_atoms * max_rule_points``.
        tile_size: Number of displaced configurations evaluated together per
            walker. Defaults to ``n_atoms * max_rule_points``. This low-level
            override supports benchmarking without changing estimator config.
            A final tile is shortened to the remaining static capacity.

    Returns:
        An evaluator returning ``(n_elec, n_atoms, num_channels - 1)`` integrals.
        Multiply these by the nonlocal radial potentials and sum for energy.
        The dynamic loop supports forward evaluation and JVP. Reverse-mode AD
        requires concrete tile counts, which can become traced under
        ``jit``, ``vmap``, and ``shard_map``.

    Raises:
        ValueError: If no rules are supplied, or an explicit ``tile_size`` or
            ``max_points_per_electron`` is nonpositive.
    """
    quadratures = (
        (quadrature,) if isinstance(quadrature, Quadrature) else tuple(quadrature)
    )
    if not quadratures:
        raise ValueError("At least one quadrature rule is required")
    if any(
        value is not None and value <= 0
        for value in (tile_size, max_points_per_electron)
    ):
        raise ValueError("tile_size and max_points_per_electron must be positive")
    n_nonlocal = num_channels - 1
    q_max = max(q.n_points for q in quadratures)
    rotation_dtype = jnp.result_type(*(q.pts.dtype for q in quadratures))
    coefs = jnp.stack([jnp.pad(q.coefs, (0, q_max - q.n_points)) for q in quadratures])
    counts = jnp.array([q.n_points for q in quadratures], dtype=jnp.int32)

    def evaluate(
        phase_wf: Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]],
        electrons: jnp.ndarray,
        atom_positions: jnp.ndarray,
        key: PRNGKey,
        pair_indices: jnp.ndarray | None = None,
        *,
        quadrature_indices: jnp.ndarray | None = None,
        active_pair_mask: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Integrate the selected electron-core pairs for a single walker.

        Args:
            phase_wf: Function returning phase and log magnitude.
            electrons: Electron coordinates, shape ``(n_elec, 3)``.
            atom_positions: Selected nearest images, ``(n_elec, n_atoms, 3)``.
            key: Key for one independent rotation per electron, shared by all
                quadrature rules.
            pair_indices: Optional ordered request into flattened electron-core
                pairs. The request length bounds the static point capacity.
            quadrature_indices: Rule index per selected pair. Defaults to zero.
            active_pair_mask: Walker-dependent activity mask with shape
                ``(n_elec, n_atoms)``. Inactive pairs have zero integrals and
                contribute no packed points. Defaults to all pairs active.

        Returns:
            Integrals including the :math:`2l+1` factors, shaped
            ``(n_elec, n_atoms, n_nonlocal)`` or
            ``(len(pair_indices), n_nonlocal)`` when selecting pairs.
        """
        n_elec, n_atoms = atom_positions.shape[:2]
        output_shape = (
            (n_elec, n_atoms, n_nonlocal)
            if pair_indices is None
            else (pair_indices.size, n_nonlocal)
        )
        if n_atoms == 0 or n_nonlocal == 0 or output_shape[0] == 0:
            return jnp.zeros(output_shape, dtype=electrons.dtype)
        quadrature_indices = (
            jnp.zeros((n_elec, n_atoms), dtype=jnp.int32)
            if quadrature_indices is None
            else quadrature_indices
        )
        active_pair_mask = (
            jnp.ones((n_elec, n_atoms), dtype=bool)
            if active_pair_mask is None
            else active_pair_mask
        )

        upper = n_elec * (max_points_per_electron or n_atoms * q_max)
        if pair_indices is not None:
            requested_pair_mask = (
                jnp.zeros(n_elec * n_atoms, dtype=bool).at[pair_indices].set(True)
            ).reshape(n_elec, n_atoms)
            active_pair_mask = active_pair_mask & requested_pair_mask
            upper = min(upper, pair_indices.size * q_max)
        width = min(upper, tile_size or n_atoms * q_max)
        capacity = upper
        rotations = Quadrature.sample_rotation_matrices(
            n_elec, key, dtype=rotation_dtype
        )
        # Rotate each rule's whole grid before packing to preserve the FP32
        # arithmetic used by Quadrature.sample_rotated_points.
        rotated_points = jnp.stack(
            [
                jnp.pad(
                    jnp.einsum("ijk,lk->ilj", rotations, q.pts),
                    ((0, 0), (0, q_max - q.n_points), (0, 0)),
                )
                for q in quadratures
            ],
            axis=1,
        )
        points = _prepare_integration_points(
            electrons,
            atom_positions,
            quadrature_indices,
            active_pair_mask,
            rotated_points,
            coefs,
            counts,
            n_nonlocal,
            capacity,
            lattice,
            twist,
        )
        ref_phase, ref_log_psi = phase_wf(electrons)

        @jax.vmap
        def wf_ratio(displaced_electrons: jnp.ndarray) -> jnp.ndarray:
            phase, log_psi = phase_wf(displaced_electrons)
            return phase * jnp.conj(ref_phase) * jnp.exp(log_psi - ref_log_psi)

        pair_sums = jnp.zeros(
            (n_elec * n_atoms, n_nonlocal),
            dtype=jnp.result_type(ref_phase, ref_log_psi, points.weights),
        )
        full_end = (upper // width) * width
        blocks = [(0, full_end, width)]
        if full_end < upper:
            blocks.append((full_end, upper, upper - full_end))
        for begin, end, block_width in blocks:

            def eval_tile(
                tile_idx: jnp.ndarray,
                acc: jnp.ndarray,
                *,
                begin: int = begin,
                block_width: int = block_width,
            ) -> jnp.ndarray:
                start = begin + tile_idx * block_width
                t_elec, t_pos, t_weights, t_pairs = (
                    jax.lax.dynamic_slice_in_dim(x, start, block_width)
                    for x in (
                        points.electron_indices,
                        points.positions,
                        points.weights,
                        points.pair_indices,
                    )
                )
                displaced = jnp.broadcast_to(electrons, (block_width, *electrons.shape))
                displaced = displaced.at[jnp.arange(block_width), t_elec].set(
                    t_pos.astype(electrons.dtype)
                )
                ratios = wf_ratio(displaced)
                t_valid = start + jnp.arange(block_width) < points.n_active
                contribs = jnp.where(t_valid[:, None], t_weights * ratios[:, None], 0)
                return acc.at[t_pairs].add(contribs, mode="drop")

            # Full tiles retain their parallel width. A separate dynamic loop
            # skips the short tail even under walker vmap when its chunk is empty.
            stop = jnp.minimum(points.n_active, end) if end < upper else points.n_active
            count = jnp.maximum(stop - begin, 0) if begin else stop
            n_tiles = (count + block_width - 1) // block_width
            pair_sums = _sum_tiles(
                eval_tile, pair_sums, n_tiles, (end - begin) // block_width
            )
        angular_factors = 2 * jnp.arange(n_nonlocal) + 1
        integrals = pair_sums * angular_factors
        return (
            integrals.reshape(output_shape)
            if pair_indices is None
            else integrals[pair_indices]
        )

    return evaluate


def _sum_tiles(
    eval_tile: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    pair_sums: jnp.ndarray,
    n_tiles: jnp.ndarray,
    tile_capacity: int,
) -> jnp.ndarray:
    # An unbound pvary axis can fail during reverse-mode AD.
    try:
        jax.lax.axis_index(parallel_jax.BATCH_AXIS_NAME)
    except NameError:
        return jax.lax.fori_loop(0, n_tiles, eval_tile, pair_sums)

    # The legacy shard_map checker lacks a replication rule for while.
    if not (hasattr(jax.lax, "pcast") or hasattr(jax.lax, "pvary")):
        return jax.lax.fori_loop(0, tile_capacity, eval_tile, pair_sums)

    return jax.lax.fori_loop(
        parallel_jax.pvary(jnp.int32(0)),
        parallel_jax.pvary(n_tiles),
        eval_tile,
        parallel_jax.pvary(pair_sums),
    )


class _IntegrationPoints(NamedTuple):
    """Packed point data, with the active prefix followed by safe padding."""

    electron_indices: jnp.ndarray
    positions: jnp.ndarray
    weights: jnp.ndarray
    pair_indices: jnp.ndarray
    n_active: jnp.ndarray


def _prepare_integration_points(
    electrons: jnp.ndarray,
    atom_positions: jnp.ndarray,
    quadrature_indices: jnp.ndarray,
    active_pair_mask: jnp.ndarray,
    rotated_points: jnp.ndarray,
    coefs: jnp.ndarray,
    counts: jnp.ndarray,
    n_nonlocal: int,
    capacity: int,
    lattice: jnp.ndarray | None,
    twist: jnp.ndarray | None,
) -> _IntegrationPoints:
    """Pack rule-specific points before generating displaced configurations.

    Args:
        electrons: Electron coordinates, shape ``(n_elec, 3)``.
        atom_positions: Selected core images, shape ``(n_elec, n_atoms, 3)``.
        quadrature_indices: Rule index for each electron-core pair.
        active_pair_mask: Electron-core pairs that need angular integration.
        rotated_points: Per-electron, per-rule directions padded to ``q_max``.
        coefs: Quadrature weights, shape ``(n_rules, q_max)``.
        counts: Number of points in each rule.
        n_nonlocal: Number of nonlocal angular momentum channels.
        capacity: Strict static point-buffer bound, without tile alignment padding.
        lattice: PBC lattice vectors, or ``None`` for OBC.
        twist: Fractional twist angles, or ``None`` for no Bloch phase.

    Returns:
        A static-size point buffer whose capacity bounds every selected pair.
    """
    n_elec, n_atoms = atom_positions.shape[:2]
    q_max = rotated_points.shape[2]
    mask = active_pair_mask[..., None] & (
        jnp.arange(q_max) < counts[quadrature_indices][..., None]
    )
    n_active = jnp.sum(mask, dtype=jnp.int32)
    flat_indices = jnp.nonzero(mask.reshape(-1), size=capacity, fill_value=0)[0]
    valid = jnp.arange(capacity) < n_active
    pair_indices, q_indices = jnp.divmod(flat_indices, q_max)
    elec_indices, atom_indices = jnp.divmod(pair_indices, n_atoms)
    rules = quadrature_indices[elec_indices, atom_indices]

    directions = rotated_points[elec_indices, rules, q_indices]
    centers = atom_positions[elec_indices, atom_indices]
    vectors = electrons[elec_indices] - centers
    vectors = jnp.where(valid[:, None], vectors, jnp.array([1, 0, 0], vectors.dtype))
    distances = jnp.linalg.norm(vectors, axis=-1)
    cos_theta = jnp.sum(directions * (vectors / distances[:, None]), axis=-1)
    positions = centers + distances[:, None] * directions
    weights = (
        legendre_polynomials(cos_theta, n_nonlocal).T * coefs[rules, q_indices, None]
    )
    if lattice is not None:
        positions, bloch_phase = _wrap_with_bloch_phase(positions, lattice, twist)
        weights = weights * bloch_phase[:, None]
    return _IntegrationPoints(
        elec_indices,
        jnp.where(valid[:, None], positions, electrons[elec_indices]),
        jnp.where(valid[:, None], weights, 0),
        jnp.where(valid, pair_indices, n_elec * n_atoms),
        n_active,
    )


def _wrap_with_bloch_phase(
    positions: jnp.ndarray,
    lattice: jnp.ndarray,
    twist: jnp.ndarray | None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Wrap positions into primary cell and compute Bloch phase.

    Returns:
        (wrapped_positions, bloch_phase) tuple.
    """
    wrapped_positions = wrap_positions(positions, lattice)
    if twist is not None:
        lattice_shift = positions - wrapped_positions
        fractional_shift = lattice_shift @ jnp.linalg.inv(lattice)
        kdot = 2 * jnp.pi * jnp.dot(fractional_shift, jnp.mod(twist, 1.0))
        bloch_phase = jnp.exp(1j * kdot)
    else:
        bloch_phase = jnp.ones(positions.shape[:-1], dtype=positions.dtype)
    return wrapped_positions, bloch_phase


def legendre_polynomials(x: jnp.ndarray, num_l: int) -> jnp.ndarray:
    r"""Evaluate Legendre polynomials :math:`P_0(x), P_1(x), \ldots, P_{n-1}(x)`.

    Args:
        x: Evaluation points (typically :math:`\cos\theta`).
        num_l: Number of Legendre polynomials to evaluate.

    Returns:
        Array of shape (num_l, *x.shape).

    Raises:
        ValueError: If ``num_l`` exceeds the number of hardcoded polynomials.
    """
    if num_l > 3:
        raise ValueError(
            f"Legendre polynomials up to l=2 are supported, "
            f"but num_l={num_l} was requested."
        )
    if num_l <= 0:
        return jnp.zeros((0, *x.shape), dtype=x.dtype)

    all_polys = [
        jnp.ones_like(x),
        x,
        (3 * x**2 - 1) / 2,
    ]
    return jnp.stack(all_polys[:num_l], axis=0)
