# Copyright 2023 DeepMind Technologies Limited. All Rights Reserved.
# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates. on 2025.
#
# Original file was released under Apache-2.0, with the full license text
# available at https://github.com/google-deepmind/ferminet/blob/main/LICENSE.
#
# This modified file is released under the same license.

"""Evaluate Gaussian-Type Orbitals on a grid using JAX."""

import collections
from collections.abc import Mapping, Sequence
from typing import Any, Self

import jax
import jax.scipy.special as jss
import numpy as np
import pyscf.gto
import pyscf.pbc.gto
from jax import numpy as jnp
from pyscf.lib import exceptions


def normalize_primitive_weights(basis_list):
    """Correctly handle the primitive weighting and normalization.

    A general basis_list specification for a cGTO of the form
        [L, [alpha_1, w_1], [alpha_2, w_2], ...]
    may not correspond to a basis function that square integrates to 1 unless the
    w_i's are correctly scaled. pyscf.gto.mole.make_bas_env performs the
    necessary scaling of the w_i's, so we execute make_bas_env and read back the
    correctly scaled basis_list from the output.

    Args:
        basis_list: a list of cGTO basis specifications of the form
            [L, [alpha_1, w_1], [alpha_2, w_2], ...]

    Returns:
        a basis_list where all w_i's are correctly scaled to ensure that the cGTOs
        square integrate to 1.
    """
    bas, env = pyscf.gto.mole.make_bas_env(basis_list)
    bas = np.array(bas)
    angl = bas[:, 1]
    start_ptrs = bas[:, 5]
    spec_shape = bas[:, 3:1:-1] + [[1, 0]]
    stop_ptrs = start_ptrs + spec_shape[:, 0] * spec_shape[:, 1]
    basis_list = []
    for ell, start, stop, shape in zip(
        angl, start_ptrs, stop_ptrs, spec_shape, strict=True
    ):
        basis_list.append([ell, *env[start:stop].reshape(shape).T.tolist()])
    return basis_list


def get_basis_for_atom(mol_basis, atom):
    if isinstance(mol_basis, str):
        atom_basis = pyscf.gto.basis.load(mol_basis, atom)
    elif isinstance(mol_basis, dict) and isinstance(mol_basis[atom], str):
        try:
            atom_basis = pyscf.gto.basis.load(mol_basis[atom], atom)
        except exceptions.BasisNotFoundError:
            atom_basis = mol_basis[atom]
    else:
        atom_basis = mol_basis[atom]
    return normalize_primitive_weights(atom_basis)


def cart2sph(r: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Convert Cartesian coordinates to spherical coordinates.

    Args:
        r: Cartesian coordinates with ``x``, ``y``, and ``z`` on the last axis.

    Returns:
        Tuple ``(rho, phi, theta)`` where ``rho`` is the radial distance,
        ``phi`` is the azimuthal angle in the ``xy`` plane, and ``theta`` is
        the polar angle measured from the positive ``z`` axis.
    """
    rho = jnp.linalg.norm(r, axis=-1)
    phi = jnp.arctan2(r[..., 1], r[..., 0])
    theta = jnp.arctan2(jnp.linalg.norm(r[..., :2], axis=-1), r[..., 2])
    return rho, phi, theta


def solid_harmonic(r: jnp.ndarray, l_max: int) -> jnp.ndarray:
    """Computes all solid harmonics r**ell Y_{ell, m} for all ell <= l_max.

    Returns:
        jnp.ndarray: all solid harmonics r**ell Y_{ell, m} for all ell <= l_max.
    """
    r_scalar, phi, theta = cart2sph(r)
    cos_theta = jnp.cos(theta)
    legendre = jss.lpmn_values(l_max, l_max, cos_theta, True)

    m = jnp.arange(l_max + 1)[:, None, None]
    angle = m * phi[None, None, :]
    sign = (-1) ** m[1:]
    positive_harmonics = np.sqrt(2) * (legendre[1:] * jnp.cos(angle[1:])) * sign
    zero_harmonics = legendre[0:1]
    negative_harmonics = np.sqrt(2) * ((legendre[1:] * jnp.sin(angle[1:])) * sign)[::-1]
    harmonics = jnp.concatenate(
        [negative_harmonics, zero_harmonics, positive_harmonics], axis=0
    )

    ell = jnp.arange(l_max + 1)[None, :, None]
    return harmonics * (r_scalar[None, None, :] ** ell)


def _unroll_basis_shells(basis_list: Sequence[Any]) -> list[list[Any]]:
    """Return single-contraction shells unrolled from general contractions."""
    shells: list[list[Any]] = []
    for basis in basis_list:
        ell = basis[0]
        n_weights = len(basis[1]) - 1
        for w in range(n_weights):
            prims = [
                [info[0], info[w + 1]] for info in basis[1:] if abs(info[w + 1]) > 1e-12
            ]
            if prims:
                shells.append([ell, *prims])
    return shells


class AtomicOrbitalEvaluator:
    """An atomic orbital evaluator using GTO basis in JAX.

    Attributes:
        atom_list: A list of tuples (Z, [x, y, z]) that specifies the atom types (Z)
            and positions (x,y,z) in Bohr for the Mol
        basis_dict: A dictionary of cGTO specifications of the form
            {"Z": [[L, [alpha_1, w_1], [alpha_2, w_2], ...], ...], ...}
        spec: The dict returned by _get_orbital_construction_dict().
    """

    def __init__(self, atom_list, basis_dict):
        self.atom_list = atom_list
        self.basis_dict = basis_dict
        self._spec = self._get_orbital_construction_dict()
        # Needed to provide a concrete value to segment_sum in eval_gto,
        # otherwise tracing + pmap will not work properly
        self._num_segments = self._spec["cshell_id"].max() + 1

    @property
    def spec(self) -> Mapping[str, Any]:
        return self._spec

    @classmethod
    def from_pyscf(cls, mol: pyscf.gto.Mole) -> Self:
        """Initialize from a pyscf.gto.Mole.

        Returns:
            The initialized instance.
        """
        atom_list = pyscf.gto.format_atom(mol.atom, unit=mol.unit)
        basis_dict = {
            atom: get_basis_for_atom(mol.basis, atom)
            for atom in set(next(zip(*atom_list, strict=True)))
        }
        return cls(atom_list, basis_dict)

    def _get_max_l(self):
        return np.max(
            [
                basis[0]  # pylint: disable=g-complex-comprehension
                for atom in self.atom_list
                for basis in self.basis_dict[atom[0]]
            ]
        )

    def _get_orbital_construction_dict(self):
        """Creates description of all primitive orbitals to be constructed.

        Specifically, this function unravels a contracted basis set description into
        a number of lists that organize construction of pGTOs and contraction to
        cGTOs

        We define 3 concepts:
            pGTO: a primitive GTO of rhe form N exp(-alpha r^2) r^l Y_lm(r)
            cGTO: a contracted GTO which consists of a sum of pGTOs with the same l
                and m but different gaussian precisions a and weightings N
            pShell: a set of all pGTOs consisting of all possible m for orbitals with
                a fixed radial part and angular momentum l
            cShell: like a pShell but made from cGTOs with all m.

        Note that every pGTO requires specification of a radial part and an angular
        part. The radial part is identical for all pGTOs in a pShell.

        The lists are as follows:
            alpha[i]: the precision of the gaussian part of the i^th pShell
            primitive_weights[i]: the weighting N of the i^th pShell including any
                factor needed to normalize the cGTOs to square integrate to 1 after
                contraction.
            atom_id[i]: the index of the atom on which the i^th pShell sits
            cshell_id[i]: the index of the cShell into which the i^th pShell will be
                contracted
            l[i]: the orbital angular momentum of the i^th pShell
            radial_index[i]: the index of the cShell to use for the radial part of
                the i^th cGTO
            angular_index[i]: a tuple containing of the orbital angular momentum, the
                azimuthal quantum number and the atom_id of the i^th cGTO

        Additionally the dictionary contains
            atom_centres[i]: the x,y,z, coordinate of the i^th atom
            l_max: the largest orbital angular momentum in the basis

        Returns:
            A dictionary of the construction lists described above
        """
        construction_spec = collections.defaultdict(list)
        cshell_id = 0
        for atom_id, atom in enumerate(self.atom_list):
            for shell in _unroll_basis_shells(self.basis_dict[atom[0]]):
                ell = shell[0]
                for alpha, weight in shell[1:]:
                    construction_spec["alpha"].append(alpha)
                    construction_spec["primitive_weights"].append(weight)
                    construction_spec["atom_id"].append(atom_id)
                    construction_spec["cshell_id"].append(cshell_id)
                    construction_spec["l"].append(ell)
                construction_spec["radial_index"] += [
                    cshell_id for _ in range(2 * ell + 1)
                ]
                ms = (
                    [1, -1, 0] if ell == 1 else range(-ell, ell + 1)
                )  # pyscf reorders p orbitals
                for m in ms:
                    construction_spec["angular_index"].append((ell, m, atom_id))
                cshell_id += 1
        construction_spec["atom_centres"] = np.array(
            list(zip(*self.atom_list, strict=True))[1]
        )
        for k, v in construction_spec.items():
            construction_spec[k] = np.array(v)
        return construction_spec

    def __call__(self, coords: jnp.ndarray) -> jnp.ndarray:
        r"""Computes all gtos on the grid of coords.

        A primitive GTO consists of the product of a gaussian radial part and a
        solid harmonic angular part

            N exp(-alpha r^2) r^l Y_lm(r)
            \--------------/  \--------/
                radial part     angular part

        The radial part is the same for all elements in a cShell, so we first
        construct all radial part for all cShells and then join these with the
        angular parts as dictated by the lists in self._spec.

        Args:
            coords: a [G, 3] array containing the xyz coords at which to evaluate the
                GTOs

        Returns:
            A [G, CGTO] array of the evaluated GTOs.

        Notes:
            Shape annotations:
                G = len(coords),
                A = number of atoms
                L = max_l
                PGTO = number of primitive GTOs
                CGTO = mol.nao_nr() (number of contrated GTOs)
                CSHELL = mol.nbas = number of contracted shells
        """
        # construct copies of the grid centred on each atom [G, A, 3]
        dr = coords[:, None, :] - self._spec["atom_centres"]
        flat_dr = dr.reshape(-1, 3)
        # construct all solid harmonics [2L+1, L, (G*A)]
        max_l = self._get_max_l()
        sh = solid_harmonic(flat_dr, max_l)
        sh = sh.reshape(sh.shape[0], sh.shape[1], dr.shape[0], dr.shape[1])

        # construct the radial part
        r_sqr = jnp.linalg.norm(dr, axis=-1) ** 2  # [G, A]
        g = (
            jnp.exp(-self._spec["alpha"][None, :] * r_sqr[:, self._spec["atom_id"]])
            * self._spec["primitive_weights"][None, :]
        )  # [G, PGTO]

        # contract the primitives
        g = jax.ops.segment_sum(  # [CSHELL, G]
            g.T, self._spec["cshell_id"], num_segments=self._num_segments
        )
        radial_part = g[self._spec["radial_index"]]  # [CGTO, G]

        angular_part = sh[
            self._spec["angular_index"][:, 1] + max_l,
            self._spec["angular_index"][:, 0],
            :,
            self._spec["angular_index"][:, 2],
        ]

        return (angular_part * radial_part).T  # [G, CGTO]


def _estimate_shell_rcut(shell: Sequence[Any], precision: float = 1e-8) -> float:
    """Return a conservative one-center pointwise cutoff in Bohr for one shell."""
    ell = int(shell[0])
    prims = np.asarray(shell[1:], dtype=float)
    alphas = prims[:, 0]
    weights = np.abs(prims[:, 1]) * np.sqrt((2 * ell + 1) / (4 * np.pi))
    eps = precision / len(alphas)
    if ell == 0:
        return float(np.sqrt(np.maximum(0.0, np.log(weights / eps)) / alphas).max())
    r_peak_sq = ell / (2.0 * alphas)
    log_fmax = np.log(weights) + 0.5 * ell * (np.log(r_peak_sq) - 1.0)
    sigma = (2.0 / ell) * (log_fmax - np.log(eps))
    active = sigma > 0.0
    if not np.any(active):
        return 0.0
    # Upper bound on u - ln(u) = 1 + s (u = (r / r_peak)^2 >= 1):
    # since 1 + s + sqrt(2s) <= exp(sqrt(2s)), u0 >= u* and one fixed-point
    # step remains a tight, conservative bound.
    s = sigma[active]
    u = 1.0 + s + np.log(1.0 + s + np.sqrt(2.0 * s))
    return float(np.sqrt(r_peak_sq[active] * u).max())


def _find_lattice_images(
    lattice: np.ndarray,
    atom_centres: np.ndarray,
    atom_rcuts: np.ndarray,
) -> np.ndarray:
    """Return sorted lattice vectors whose atom images reach ``[0, 1]^3 @ lattice``."""
    inv_lat = np.linalg.inv(lattice)
    norm_b = np.linalg.norm(inv_lat, axis=0)
    atom_frac = atom_centres @ inv_lat
    pad = float(atom_rcuts.max(initial=0.0)) * norm_b
    n_min = np.floor(-atom_frac.max(axis=0) - pad).astype(int)
    n_max = np.ceil(1.0 - atom_frac.min(axis=0) + pad).astype(int)
    grids = np.meshgrid(
        *(np.arange(lo, hi + 1) for lo, hi in zip(n_min, n_max, strict=True)),
        indexing="ij",
    )
    images = np.stack([g.ravel() for g in grids], axis=-1) @ lattice
    pts = images[:, None, :] + atom_centres[None, :, :]
    center = 0.5 * lattice.sum(axis=0)
    corners = (
        np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ lattice
    )
    r_cell = float(np.linalg.norm(corners - center, axis=-1).max())
    d_sphere = np.linalg.norm(pts - center, axis=-1) - r_cell
    frac = pts @ inv_lat
    d_slab = (np.maximum(0.0, np.maximum(-frac, frac - 1.0)) / norm_b).max(axis=-1)
    active = np.any(np.maximum(d_sphere, d_slab) < atom_rcuts[None, :], axis=1)
    if not np.any(active):
        active[np.argmin(np.linalg.norm(images, axis=-1))] = True
    images = images[active]
    return images[np.argsort(np.linalg.norm(images, axis=-1))]


def _build_shell_tiers(
    atom_list: Sequence[Any],
    basis_dict: Mapping[str, Sequence[Any]],
    lattice: np.ndarray,
    precision: float,
) -> tuple[
    tuple[tuple[AtomicOrbitalEvaluator, jnp.ndarray], ...],
    jnp.ndarray | None,
]:
    """Return ``(tiers, restore_idx)`` splitting shells into compact/diffuse tiers."""
    unrolled = {
        sym: _unroll_basis_shells(basis_dict[sym])
        for sym in dict.fromkeys(sym for sym, _ in atom_list)
    }
    rcuts = {
        sym: [_estimate_shell_rcut(sh, precision) for sh in shells]
        for sym, shells in unrolled.items()
    }
    # In 3D, image count scales as r^3, so 2**(-1/3) splits at ~half the images.
    split = max((r for rs in rcuts.values() for r in rs), default=0.0) * 2.0 ** (
        -1.0 / 3.0
    )

    tiers: list[tuple[AtomicOrbitalEvaluator, jnp.ndarray]] = []
    for is_diffuse in (False, True):
        tier_basis = {
            sym: [
                sh
                for sh, r in zip(unrolled[sym], rcuts[sym], strict=True)
                if (r > split) == is_diffuse
            ]
            for sym in unrolled
        }
        tier_basis = {sym: shells for sym, shells in tier_basis.items() if shells}
        if not tier_basis:
            continue
        tier_atoms = [atom for atom in atom_list if atom[0] in tier_basis]
        tier_eval = AtomicOrbitalEvaluator(tier_atoms, tier_basis)
        atom_rcuts = np.array(
            [
                max(r for r in rcuts[sym] if (r > split) == is_diffuse)
                for sym, _ in tier_atoms
            ],
            dtype=float,
        )
        images = _find_lattice_images(
            lattice, np.asarray(tier_eval.spec["atom_centres"], dtype=float), atom_rcuts
        )
        tiers.append((tier_eval, jnp.asarray(images)))

    if len(tiers) == 1:
        return tuple(tiers), None

    ao_is_diffuse = [
        r > split
        for sym, _ in atom_list
        for sh, r in zip(unrolled[sym], rcuts[sym], strict=True)
        for _ in range(2 * int(sh[0]) + 1)
    ]
    ao_order = np.argsort(ao_is_diffuse, kind="stable")
    return tuple(tiers), jnp.asarray(np.argsort(ao_order))


class PBCAtomicOrbitalEvaluator:
    r"""Evaluator for Bloch-summed Gaussian-type orbitals in periodic systems.

    This class constructs crystal orbitals suitable for periodic boundary
    conditions by summing localized atomic orbitals over lattice translation
    vectors with k-point-dependent phase factors. The resulting orbitals
    satisfy Bloch's theorem and can be used for k-point sampling in solid-state
    calculations.

    Localized GTOs are evaluated with :class:`AtomicOrbitalEvaluator` and summed
    over lattice images pruned for coordinates in the primitive unit cell
    ``[0, 1]^3 @ lattice``, with contracted shells partitioned into compact and
    diffuse tiers when beneficial. Arbitrary input coordinates are wrapped into
    the primitive cell before evaluation with the corresponding Bloch phase
    factor restored.

    Example::

        cell = pyscf.pbc.gto.Cell(atom="H 0 0 0", a=np.eye(3) * 4, basis="sto-3g")
        cell.build()
        kpts = cell.make_kpts([2, 2, 2])
        evaluator = PBCAtomicOrbitalEvaluator.from_pyscf(cell)
        aos = evaluator(coords, kpts=kpts)  # shape: [nk, ncoords, nao]
    """

    def __init__(
        self,
        atom_list,
        basis_dict,
        lattice: np.ndarray | jnp.ndarray,
        *,
        precision: float = 1e-8,
    ):
        if precision <= 0.0:
            raise ValueError(f"precision must be positive, got {precision}.")
        lat = np.asarray(lattice, dtype=float)
        self._lattice = jnp.asarray(lat)
        self._inv_lattice = jnp.asarray(np.linalg.inv(lat))
        self._tiers, self._ao_restore_indices = _build_shell_tiers(
            atom_list, basis_dict, lat, precision
        )

    @classmethod
    def from_pyscf(cls, cell: pyscf.pbc.gto.Cell) -> Self:
        """Initialize from a 3D ``pyscf.pbc.gto.Cell``.

        Args:
            cell: Periodic PySCF cell with ``dimension == 3``.

        Returns:
            The initialized instance.

        Raises:
            ValueError: If ``cell.dimension != 3``.
        """
        if getattr(cell, "dimension", 3) != 3:
            raise ValueError("PBCAtomicOrbitalEvaluator only supports 3D cells.")
        atom_list = pyscf.gto.format_atom(cell.atom, unit=cell.unit)
        basis_dict = {
            atom: get_basis_for_atom(cell.basis, atom)
            for atom in set(next(zip(*atom_list, strict=True)))
        }
        precision = float(getattr(cell, "precision", 1e-8))
        return cls(
            atom_list,
            basis_dict,
            np.asarray(cell.lattice_vectors(), dtype=float),
            precision=precision,
        )

    def __call__(self, coords: jnp.ndarray, kpts: jnp.ndarray) -> jnp.ndarray:
        r"""Evaluate Bloch-summed atomic orbitals at given coordinates and k-points.

        Constructs crystal orbitals by summing atomic orbitals over all periodic
        images with appropriate phase factors:

        .. math::

            \phi_{\mathbf{k}}(\mathbf{r}) = \sum_{\mathbf{L}}
                e^{i\mathbf{k} \cdot \mathbf{L}} \chi(\mathbf{r} - \mathbf{L})

        where :math:`\mathbf{L}` are lattice translation vectors and
        :math:`\chi(\mathbf{r} - \mathbf{L})` is the atomic orbital centered at
        :math:`\mathbf{L}`. The resulting Bloch orbital satisfies
        :math:`\phi_{\mathbf{k}}(\mathbf{r} + \mathbf{R}) =
        e^{i\mathbf{k} \cdot \mathbf{R}} \phi_{\mathbf{k}}(\mathbf{r})`.

        Args:
            coords: Electron coordinates with shape ``[ncoords, 3]``.
            kpts: K-points with shape ``[nk, 3]``.

        Returns:
            Complex array of shape ``[nk, ncoords, nao]`` containing the Bloch-summed
            atomic orbitals evaluated at each k-point.
        """
        shift = jnp.floor(coords @ self._inv_lattice) @ self._lattice
        wrapped_coords = coords - shift
        tier_outputs = [
            jnp.einsum(
                "kl,lna->kna",
                jnp.exp(1j * kpts @ images.T),
                jax.vmap(eval_aos)(wrapped_coords[None, :, :] - images[:, None, :]),
            )
            for eval_aos, images in self._tiers
        ]
        aos = (
            tier_outputs[0]
            if self._ao_restore_indices is None
            else jnp.concatenate(tier_outputs, axis=-1)[..., self._ao_restore_indices]
        )
        return aos * jnp.exp(1j * (kpts @ shift.T))[..., None]
