# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Physics-informed envelope initializers for atomic systems."""

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from jax import Array
from jax import numpy as jnp
from jax.typing import DTypeLike

from jaqmc.array_types import PRNGKey
from jaqmc.wavefunction.output.envelope import (
    EnvelopeChannel,
    EnvelopeInit,
    EnvelopeInitFn,
)

__all__ = [
    "make_atomic_shell_envelope_init",
    "make_gto_envelope_init",
]

# Full-spin Madelung subshells: (n, 2 * (2 * ell + 1)) sorted by (n + ell, n)
# up to n = 7 (168 spin-orbitals per atom).
_MAX_SHELL_N = 7
_MADELUNG_SUBSHELLS = tuple(
    (n, 2 * (2 * ell + 1))
    for _, n, ell in sorted(
        (n + ell, n, ell) for n in range(1, _MAX_SHELL_N + 1) for ell in range(n)
    )
)
_MADELUNG_SHELL_N = tuple(n for n, cap in _MADELUNG_SUBSHELLS for _ in range(cap))


def _build_slater_sigma_table(max_z: int = 120) -> np.ndarray:
    r"""Precompute radius-matched Slater decay rates.

    Fills neutral atomic shells in Madelung :math:`(n + \ell, n)` order and
    evaluates :math:`\max(1, Z_{\mathrm{eff}} / n^2)` using Slater's
    :math:`n`-grouped shielding for every ``(Z, n)`` pair.

    Returns:
        Array of shape ``(max_z + 1, _MAX_SHELL_N + 1)`` with shell decay rates.
    """
    table = np.ones((max_z + 1, _MAX_SHELL_N + 1), dtype=np.float32)
    for z in range(1, max_z + 1):
        rem = z
        el_by_n = [0] * (_MAX_SHELL_N + 1)
        for n, cap in _MADELUNG_SUBSHELLS:
            if rem <= 0:
                break
            take = min(rem, cap)
            el_by_n[n] += take
            rem -= take
        for n in range(1, _MAX_SHELL_N + 1):
            same_n = max(el_by_n[n] - 1, 0)
            prev_n = el_by_n[n - 1]
            inner_n = sum(el_by_n[: n - 1])
            shielding = 0.35 * same_n + 0.85 * prev_n + 1.00 * inner_n
            z_eff = max(float(z) - shielding, 1.0)
            table[z, n] = max(1.0, z_eff / (n * n))
    return table


# Keep as a NumPy array so importing this module does not initialize JAX
# before Workflow.initialize_runtime() configures distributed/device settings.
_SLATER_SIGMA_TABLE = _build_slater_sigma_table()


def _make_broadcast_envelope_init(
    pi_2d: np.ndarray, sigma_2d: np.ndarray
) -> EnvelopeInit:
    """Wrap 2-D ``(n_orbitals, n_atoms)`` arrays as broadcast Flax initializers.

    Returns:
        An :class:`~jaqmc.wavefunction.output.envelope.EnvelopeInit`
        broadcasting ``pi_2d`` and ``sigma_2d`` to parameter shapes.
    """

    def pi_init(
        key: PRNGKey, shape: Sequence[int], dtype: DTypeLike = jnp.float32
    ) -> Array:
        del key
        return jnp.broadcast_to(jnp.asarray(pi_2d, dtype=dtype)[..., None], shape)

    def sigma_init(
        key: PRNGKey, shape: Sequence[int], dtype: DTypeLike = jnp.float32
    ) -> Array:
        del key
        base = jnp.asarray(sigma_2d, dtype=dtype)
        while base.ndim < len(shape):
            base = base[..., None]
        return jnp.broadcast_to(base, shape)

    return EnvelopeInit(pi=pi_init, sigma=sigma_init)


def make_atomic_shell_envelope_init(
    atomic_numbers: Sequence[int],
    core_electrons: Sequence[int] | None = None,
    *,
    scale: int = 1,
) -> EnvelopeInitFn:
    r"""Build Slater-shielded atomic-shell envelope initializers.

    Designed for training without pretraining on molecules or periodic solids
    with tight core or semi-core shells, where uniform initialization
    (:math:`\sigma = 1`, :math:`\pi = 1`) places inner-shell orbitals far from
    the nuclear cusp and yields high initial local energies. Because
    determinant magnitudes are invariant to column permutation, orbitals are
    assigned in atom order rather than canonical molecular-orbital order. For
    pretraining against a Gaussian-orbital reference, see
    :func:`make_gto_envelope_init`.

    **Shell assignment and ECP handling**

    Each atom :math:`I` with atomic number :math:`Z_I` and
    :math:`N_{\mathrm{core}, I}` pseudopotential core electrons receives
    :math:`Z_I - N_{\mathrm{core}, I}` neutral valence slots (repeated
    ``scale`` times for periodic supercells). Slots are filled in Madelung
    :math:`(n + \ell, n)` spin-orbital order (principal quantum number
    :math:`n`, angular momentum :math:`\ell`) after skipping the first
    :math:`N_{\mathrm{core}, I}` slots. Skipping removed core slots prevents
    ECP atoms from receiving unphysical :math:`1s` spikes while retaining
    physically shielded semi-core shells (such as :math:`n = 3` on Ne-core Fe).

    **Radius-matched Slater decay rates**

    All lengths are in atomic units (Bohr, :math:`a_0 = 1`). The effective
    nuclear charge for shell :math:`n` uses :math:`n`-grouped Slater shielding
    computed from the neutral all-electron occupation :math:`N_m(Z)` of each
    principal shell :math:`m` (with :math:`N_0 = 0`):

    .. math::

        Z_{\mathrm{eff}}(Z, n) = \max\!\left(
            1,\;
            Z - 0.35\,\max(N_n - 1, 0)
              - 0.85\,N_{n-1}
              - \sum_{m=1}^{n-2} N_m
        \right).

    A nodeless exponential envelope :math:`\exp(-\sigma r)` lacks the
    hydrogenic :math:`r^{n-1}` radial prefactor and has squared-amplitude mean
    radius

    .. math::

        \langle r \rangle_{\mathrm{env}}
        = \frac{\int_0^\infty r^3 e^{-2\sigma r}\,dr}
               {\int_0^\infty r^2 e^{-2\sigma r}\,dr}
        = \frac{3}{2\sigma}.

    Equating this to the :math:`\ell = 0` hydrogenic shell mean radius
    :math:`\langle r \rangle_{n, 0} = \frac{3n^2}{2Z_{\mathrm{eff}}}`
    (dropping the subshell :math:`-\ell(\ell + 1)` term in
    :math:`\langle r \rangle_{n\ell} = \frac{3n^2 - \ell(\ell + 1)}{2Z_{\mathrm{eff}}}`)
    gives :math:`\sigma = Z_{\mathrm{eff}} / n^2` rather than the asymptotic
    tail rate :math:`Z_{\mathrm{eff}} / n`.

    **Envelope parameters**

    Each localized orbital :math:`k` centered on its home atom :math:`I(k)` in
    shell :math:`n_k` is initialized with

    .. math::

        \sigma_{k, I(k)} = \max\!\left(
            1,\; \frac{Z_{\mathrm{eff}}(Z_{I(k)}, n_k)}{n_k^2}
        \right),
        \qquad
        \pi_{k, I(k)} = \sigma_{k, I(k)},

    and :math:`\pi_{k, I} = 0`, :math:`\sigma_{k, I} = 1` on every non-home
    atom :math:`I \neq I(k)`. Flooring :math:`\sigma` at :math:`1` prevents
    diffuse valence shells from losing radial decay or shrinking :math:`\pi`
    below :math:`1`, while scaling :math:`\pi_{k, I(k)}` by
    :math:`\sigma_{k, I(k)}` compensates for the smaller spatial volume of
    tight core exponentials without the steeper :math:`\sigma^{3/2}` dynamic
    range of full 3-D :math:`L^2` normalization.

    This adapts the atomic-shell initialization idea of Gerard et al.,
    "Gold-standard solutions to the Schrödinger equation using deep learning:
    How much physics do we need?",
    `NeurIPS 35, 10282 (2022) <https://arxiv.org/abs/2205.09438>`_ and Foster
    et al., "An Ab Initio Foundation Model of Wavefunctions That Accurately
    Describes Chemical Bond Breaking",
    `Nat. Commun. 17, 9976 (2026) <https://doi.org/10.1038/s41467-026-76604-2>`_.

    **Charged systems**

    - Cations (fewer orbitals than neutral valence slots) retain the
      ``n_orbitals`` most tightly bound slots, ranked by descending
      :math:`\sigma`, then descending :math:`Z_I / n_k` and ascending
      :math:`n_k` (breaking ties among valence shells clamped at
      :math:`\sigma = 1`), and restored to atom order.
    - Anions (more orbitals than neutral valence slots) initialize surplus
      orbitals as delocalized valence orbitals (:math:`\pi = 1`,
      :math:`\sigma = 1` on all atoms).

    Args:
        atomic_numbers: Nuclear atomic numbers :math:`Z_I` in envelope atom
            order (all atoms for molecules, primitive-cell atoms for solids).
        core_electrons: Optional number of core electrons replaced by a
            pseudopotential on each atom (defaults to all zeros).
        scale: Supercell multiplicity (number of primitive cells per simulation
            cell, ``1`` for molecules).

    Returns:
        An :data:`~jaqmc.wavefunction.output.envelope.EnvelopeInitFn` callback
        that lazily constructs
        :class:`~jaqmc.wavefunction.output.envelope.EnvelopeInit` for
        ``sum(nspins)`` orbitals when
        :class:`~jaqmc.wavefunction.output.envelope.Envelope` initializes
        parameters (falling back to uniform ones when ``sum(nspins) <= 0`` or
        ``atomic_numbers`` is empty).

    Raises:
        ValueError: If ``scale < 1`` or ``core_electrons`` length mismatches
            ``atomic_numbers``.
    """
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}.")
    atoms = tuple(int(z) for z in atomic_numbers)
    n_atoms = len(atoms)
    cores = (
        (0,) * n_atoms
        if core_electrons is None
        else tuple(int(c) for c in core_electrons)
    )
    if len(cores) != n_atoms:
        raise ValueError(
            f"core_electrons length ({len(cores)}) must match "
            f"atomic_numbers length ({n_atoms})."
        )

    def _init(nspins: tuple[int, int], channel: EnvelopeChannel) -> EnvelopeInit:
        del channel
        n_orbitals = sum(nspins)
        if n_atoms == 0 or n_orbitals <= 0:
            return EnvelopeInit()

        max_z = _SLATER_SIGMA_TABLE.shape[0] - 1
        max_slot = len(_MADELUNG_SHELL_N) - 1
        slots: list[tuple[int, int, float, float, int]] = []
        for atom_idx, (raw_z, raw_core) in enumerate(zip(atoms, cores, strict=True)):
            z = min(max(raw_z, 0), max_z)
            core = min(max(raw_core, 0), z)
            for madelung_idx in range(core, z):
                n = _MADELUNG_SHELL_N[min(madelung_idx, max_slot)]
                sigma = float(_SLATER_SIGMA_TABLE[z, n])
                z_over_n = float(z) / float(n)
                base = len(slots)
                slots.extend(
                    (base + rep, atom_idx, sigma, z_over_n, n) for rep in range(scale)
                )

        if len(slots) > n_orbitals:
            slots.sort(key=lambda s: (-s[2], -s[3], s[4], s[0]))
            slots = sorted(slots[:n_orbitals], key=operator.itemgetter(0))

        pi_2d = np.ones((n_orbitals, n_atoms), dtype=np.float32)
        sigma_2d = np.ones((n_orbitals, n_atoms), dtype=np.float32)
        for orb_idx, (_, atom_idx, sigma, _, _) in enumerate(slots):
            pi_2d[orb_idx, :] = 0.0
            pi_2d[orb_idx, atom_idx] = sigma
            sigma_2d[orb_idx, atom_idx] = sigma

        return _make_broadcast_envelope_init(pi_2d, sigma_2d)

    return _init


def _gto_shell_moments(
    shells: list[tuple[np.ndarray, np.ndarray]], ell: int
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute exact radial overlap and first-moment matrices for contracted GTOs.

    For contracted radial shells
    :math:`R_s(r) = r^{\ell} \sum_a w_{sa} e^{-\alpha_{sa} r^2}`, evaluates

    .. math::

        (I_p)_{st}
        = \int_0^\infty R_s(r)\,R_t(r)\,r^{2 + p}\,dr
        = \frac{\Gamma(\ell + \tfrac{3 + p}{2})}{2}
          \sum_{a, b}
          \frac{w_{sa}\,w_{tb}}{(\alpha_{sa} + \alpha_{tb})^{\ell + (3 + p)/2}}

    for :math:`p \in \{0, 1\}`.

    Returns:
        Tuple ``(i0, i1)`` of symmetric ``(n_shells, n_shells)`` integral matrices.
    """
    n_shells = len(shells)
    i0 = np.zeros((n_shells, n_shells), dtype=np.float64)
    i1 = np.zeros((n_shells, n_shells), dtype=np.float64)
    c0 = 0.5 * math.gamma(ell + 1.5)
    c1 = 0.5 * math.gamma(ell + 2.0)
    p0 = ell + 1.5
    p1 = ell + 2.0
    for s, (a_s, w_s) in enumerate(shells):
        for t in range(s, n_shells):
            a_t, w_t = shells[t]
            a_sum = a_s[:, None] + a_t[None, :]
            w_prod = w_s[:, None] * w_t[None, :]
            v0 = float(c0 * np.sum(w_prod / (a_sum**p0)))
            v1 = float(c1 * np.sum(w_prod / (a_sum**p1)))
            i0[s, t] = i0[t, s] = v0
            i1[s, t] = i1[t, s] = v1
    return i0, i1


def _gto_channel_envelope(
    symbols: Sequence[str],
    basis: Mapping[str, Any],
    coeffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(pi_2d, sigma_2d)`` of shape ``(n_mo, n_atoms)`` for one spin.

    Returns:
        Tuple ``(pi_2d, sigma_2d)`` of ``float32`` arrays.

    Raises:
        ValueError: If ``coeffs`` row count does not match the AO basis size.
    """
    n_atoms = len(symbols)
    n_mo = coeffs.shape[1]
    if n_atoms == 0 or n_mo == 0:
        return (
            np.ones((n_mo, n_atoms), dtype=np.float32),
            np.ones((n_mo, n_atoms), dtype=np.float32),
        )

    m0 = np.zeros((n_mo, n_atoms), dtype=np.float64)
    m1 = np.zeros((n_mo, n_atoms), dtype=np.float64)
    ao_offset = 0
    for atom_idx, symbol in enumerate(symbols):
        by_ell: dict[int, list[tuple[np.ndarray, np.ndarray, int]]] = {}
        for spec in basis[symbol]:
            ell = int(spec[0])
            n_contr = len(spec[1]) - 1
            n_m = 2 * ell + 1
            for w_idx in range(n_contr):
                alphas: list[float] = []
                weights: list[float] = []
                for prim in spec[1:]:
                    w = float(prim[w_idx + 1])
                    if abs(w) > 1e-12:
                        alphas.append(float(prim[0]))
                        weights.append(w)
                if alphas:
                    by_ell.setdefault(ell, []).append(
                        (
                            np.asarray(alphas, dtype=np.float64),
                            np.asarray(weights, dtype=np.float64),
                            ao_offset,
                        )
                    )
                    ao_offset += n_m
        for ell, entries in by_ell.items():
            n_m = 2 * ell + 1
            i0, i1 = _gto_shell_moments([(a, w) for a, w, _ in entries], ell)
            c_block = np.stack(
                [coeffs[start : start + n_m, :] for _, _, start in entries],
                axis=0,
            )
            m0[:, atom_idx] += np.einsum(
                "smk,st,tmk->k", np.conj(c_block), i0, c_block
            ).real
            m1[:, atom_idx] += np.einsum(
                "smk,st,tmk->k", np.conj(c_block), i1, c_block
            ).real

    if ao_offset != coeffs.shape[0]:
        raise ValueError(
            f"GTO basis has {ao_offset} atomic orbitals, but coeffs has "
            f"{coeffs.shape[0]} rows."
        )

    m0 = np.maximum(m0, 0.0)
    total_m0 = np.sum(m0, axis=1, keepdims=True)
    active = (total_m0 > 0.0) & (m0 > 1e-8 * total_m0) & (m1 > 0.0)
    safe_m1 = np.where(active, m1, 1.0)
    safe_total = np.where(total_m0 > 0.0, total_m0, 1.0)

    sigma_2d = np.where(active, np.maximum(0.1, 1.5 * m0 / safe_m1), 1.0)
    weights_2d = np.where(active, np.sqrt(m0 / safe_total), 0.0)
    pi_2d = np.where(total_m0 > 0.0, weights_2d * np.maximum(1.0, sigma_2d), 1.0)
    return pi_2d.astype(np.float32), sigma_2d.astype(np.float32)


def make_gto_envelope_init(
    symbols: Sequence[str],
    basis: Mapping[str, Any],
    alpha_coeffs: np.ndarray,
    beta_coeffs: np.ndarray,
) -> EnvelopeInitFn:
    r"""Build analytical envelope initializers from a Gaussian-orbital reference.

    Designed for orbital-matching pretraining against a Gaussian-orbital
    reference (:class:`~jaqmc.app.molecule.reference.MoleculeReference` or
    :class:`~jaqmc.app.solid.reference.GaussianSolidReference`). During
    pretraining, each orbital column :math:`k` is matched elementwise to a
    canonical reference MO whose ordering, multi-atom delocalization, and ECP
    pseudo-orbital structure cannot be predicted reliably from nuclear charges
    alone. Deriving :math:`(\pi_{k, I}, \sigma_{k, I})` directly from the
    reference basis and MO coefficients places steep core envelopes on the
    exact columns and atoms where core orbitals live, accelerating pretraining
    convergence without numerical grids or nonlinear fitting. For training
    without pretraining, see :func:`make_atomic_shell_envelope_init`.

    **On-site radial moments**

    All lengths are in atomic units (Bohr, :math:`a_0 = 1`). Each occupied
    reference MO :math:`k` is decomposed into its atom-centered contracted-GTO
    components centered at nuclear position :math:`\mathbf{R}_I`:

    .. math::

        \phi_{k, I}(\mathbf{r})
        = \sum_{\ell, m} Y_{\ell m}(\hat{\mathbf{r}})\,r^{\ell}
          \sum_{s \in (I, \ell)} c_{s, m, k}\,
          \sum_a w_{sa}\,e^{-\alpha_{sa} r^2},

    where :math:`\hat{\mathbf{r}} = \mathbf{r} / r`, :math:`s` indexes the
    contracted shells of angular momentum :math:`\ell` on atom :math:`I`,
    :math:`c_{s, m, k}` is the MO coefficient for shell :math:`s` and magnetic
    quantum number :math:`m`, and :math:`(w_{sa}, \alpha_{sa})` are the
    normalized contraction weights and primitive Gaussian exponents.

    By orthonormality of the real spherical harmonics :math:`Y_{\ell m}`, the
    on-site radial moments
    :math:`M_p(k, I) = \int r^p |\phi_{k, I}(\mathbf{r})|^2 d^3r` for
    :math:`p \in \{0, 1\}` decouple across :math:`(\ell, m)` channels and
    reduce to exact Gamma-function integrals:

    .. math::

        M_p(k, I)
        = \sum_{\ell, m} \mathbf{c}_{I, \ell, m, k}^{\dagger}\,
          \mathbf{I}_p^{(I, \ell)}\,\mathbf{c}_{I, \ell, m, k},
        \qquad
        \bigl(\mathbf{I}_p^{(I, \ell)}\bigr)_{st}
        = \frac{\Gamma(\ell + \tfrac{3 + p}{2})}{2}
          \sum_{a, b}
          \frac{w_{sa}\,w_{tb}}{(\alpha_{sa} + \alpha_{tb})^{\ell + (3 + p)/2}},

    where :math:`\mathbf{c}_{I, \ell, m, k}` collects the coefficients across
    shells :math:`s \in (I, \ell)`. The Hermitian quadratic form handles both
    real molecular MOs and complex periodic Bloch coefficients while remaining
    invariant to overall orbital phases. Neglecting two-center inter-atomic
    and periodic-image overlaps is accurate for tightly localized core
    orbitals, whereas delocalized valence and ECP orbitals naturally clamp
    near :math:`\sigma = 1`.

    **Envelope parameters**

    Equating the squared-amplitude mean radius of a single exponential
    envelope :math:`\exp(-\sigma r)`,
    :math:`\langle r \rangle_{\mathrm{env}} = \frac{3}{2\sigma}`, to the
    on-site radial mean :math:`M_1(k, I) / M_0(k, I)` yields

    .. math::

        \sigma_{k, I} = \max\!\left(
            0.1,\; \frac{3 M_0(k, I)}{2 M_1(k, I)}
        \right),
        \qquad
        \pi_{k, I} = \sqrt{\frac{M_0(k, I)}{\sum_J M_0(k, J)}}\,\max(1, \sigma_{k, I}).

    Here :math:`\sqrt{M_0(k, I) / \sum_J M_0(k, J)}` converts the per-atom
    squared norm into a normalized amplitude weight, and multiplying by
    :math:`\sigma_{k, I}` compensates for the smaller spatial volume of tight
    core exponentials. For any MO with positive total norm
    :math:`\sum_J M_0(k, J) > 0`, atoms with negligible contribution
    (:math:`M_0(k, I) \le 10^{-8} \sum_J M_0(k, J)`) are masked to
    :math:`\pi_{k, I} = 0` and :math:`\sigma_{k, I} = 1`. An all-zero MO falls
    back to uniform ones (:math:`\pi_{k, I} = 1`, :math:`\sigma_{k, I} = 1`).

    **Spin-split full-determinant layout**

    Full-determinant wavefunctions stack :math:`n_\uparrow` spin-up columns
    before :math:`n_\downarrow` spin-down columns. The returned callback
    evaluates only the channel requested by
    :class:`~jaqmc.wavefunction.output.envelope.Envelope`:

    - ``"shared"`` concatenates the ``[alpha, beta]`` initializers.
    - ``"up"`` and ``"down"`` place reference-derived parameters on the active
      spin block and uniform ones (:math:`\pi = 1`, :math:`\sigma = 1`) on the
      cross-spin columns. Because off-diagonal full-determinant pretraining
      targets are zero, leaving cross-spin columns smooth avoids placing stiff
      core spikes on zero-target columns.

    Args:
        symbols: Atomic symbols in envelope atom order (all atoms for molecules,
            primitive-cell atoms for solids).
        basis: Normalized spherical contracted-GTO basis mapping
            ``symbol -> specs`` (:math:`2\ell + 1` AOs per contracted shell),
            in the format stored on
            :class:`~jaqmc.app.molecule.reference.MoleculeReference` or
            :class:`~jaqmc.app.solid.reference.GaussianSolidReference`.
        alpha_coeffs: Occupied alpha MO coefficients of shape ``(n_ao, n_up)``
            (for solids, ``n_ao`` is the primitive-cell spherical AO count and
            ``n_up`` is the supercell occupied count across k-points).
            ``(n_up, n_down)`` must match ``Envelope.nspins``.
        beta_coeffs: Occupied beta MO coefficients of shape ``(n_ao, n_down)``.

    Returns:
        An :data:`~jaqmc.wavefunction.output.envelope.EnvelopeInitFn` callback
        supporting both shared and spin-split
        :class:`~jaqmc.wavefunction.output.envelope.Envelope` configurations.
    """
    atom_symbols = tuple(symbols)

    def _init(nspins: tuple[int, int], channel: EnvelopeChannel) -> EnvelopeInit:
        n_atoms = len(atom_symbols)
        n_up = alpha_coeffs.shape[1]
        n_down = beta_coeffs.shape[1]
        if (n_up, n_down) != nspins:
            raise ValueError(
                f"GTO reference spin counts {(n_up, n_down)} must match "
                f"Envelope.nspins {nspins}."
            )
        if n_atoms == 0 or (n_up + n_down) == 0:
            return EnvelopeInit()

        match channel:
            case "up":
                pi_up, sig_up = _gto_channel_envelope(atom_symbols, basis, alpha_coeffs)
                ones_dn = np.ones((n_down, n_atoms), dtype=np.float32)
                return _make_broadcast_envelope_init(
                    np.concatenate([pi_up, ones_dn], axis=0),
                    np.concatenate([sig_up, ones_dn], axis=0),
                )
            case "down":
                pi_dn, sig_dn = _gto_channel_envelope(atom_symbols, basis, beta_coeffs)
                ones_up = np.ones((n_up, n_atoms), dtype=np.float32)
                return _make_broadcast_envelope_init(
                    np.concatenate([ones_up, pi_dn], axis=0),
                    np.concatenate([ones_up, sig_dn], axis=0),
                )
            case "shared":
                pi_up, sig_up = _gto_channel_envelope(atom_symbols, basis, alpha_coeffs)
                pi_dn, sig_dn = _gto_channel_envelope(atom_symbols, basis, beta_coeffs)
                return _make_broadcast_envelope_init(
                    np.concatenate([pi_up, pi_dn], axis=0),
                    np.concatenate([sig_up, sig_dn], axis=0),
                )

    return _init
