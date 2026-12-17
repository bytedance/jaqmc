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

import jax
import numpy as np
import pyscf.gto
import pyscf.lib
import pyscf.pbc
import pytest

from jaqmc.utils.atomic.gto import AtomicOrbitalEvaluator, PBCAtomicOrbitalEvaluator


@pytest.fixture(autouse=True)
def no_temp_file():
    pyscf.lib.param.TMPDIR = None


def test_eval_gto():
    mol = pyscf.gto.M(atom="Na 0 0 -1; F 0 0 1", basis="def2-qzvp", unit="bohr")

    coords = np.random.default_rng(seed=42).uniform(-2, 2, size=(10, 3))
    aos_pyscf = mol.eval_gto("GTOval_sph", coords)

    eval_aos = AtomicOrbitalEvaluator.from_pyscf(mol)
    aos_jax = jax.jit(eval_aos)(coords)

    # Loose tolerances due to float32
    np.testing.assert_allclose(aos_pyscf, aos_jax, atol=4.0e-4, rtol=2.0e-4)


@pytest.mark.parametrize("twist", [np.zeros(3), np.array([0.5, 0.5, 0])])
def test_eval_gto_cell(twist):
    cell = pyscf.pbc.gto.Cell(atom="Li 0 0 0; H 1 1 1", a=np.eye(3) * 2, basis="ccpvdz")
    cell.build()
    coords = np.random.default_rng(seed=42).uniform(0, 2, size=(10, 3))
    scale = [2, 2, 2]
    twist_ks = np.dot(np.linalg.inv(cell.a), np.mod(twist, 1.0)) * 2 * np.pi
    kpts = cell.make_kpts(scale) + twist_ks

    aos_pyscf = cell.eval_gto("PBCGTOval_sph", coords, kpts=kpts)

    eval_aos = PBCAtomicOrbitalEvaluator.from_pyscf(cell)
    aos_jax = jax.jit(eval_aos)(coords, kpts=kpts)

    # Loose tolerances due to float32
    np.testing.assert_allclose(aos_jax, aos_pyscf, atol=4.0e-4, rtol=2.0e-4)


def test_pbc_eval_gto_skewed_cell():
    lattice = np.array(
        [
            [5.62823512, 0.0, 0.0],
            [2.81411756, 4.87419459, 0.0],
            [2.81411756, 1.62473153, 4.59543473],
        ]
    )
    cell = pyscf.pbc.gto.Cell(
        atom=[
            ["Mg", [0.0, 0.0, 0.0]],
            ["O", (0.5 * lattice.sum(axis=0)).tolist()],
        ],
        a=lattice,
        unit="Bohr",
        basis={"Mg": "cc-pVDZ", "O": "cc-pVDZ"},
        verbose=0,
    )
    cell.build()

    rng = np.random.default_rng(seed=7)
    coords = rng.uniform(0.0, 1.0, size=(12, 3)) @ lattice
    kpts = cell.make_kpts([2, 1, 1]) + np.array([0.1, -0.15, 0.05])
    aos_pyscf = cell.eval_gto("PBCGTOval_sph", coords, kpts=kpts)

    eval_aos = PBCAtomicOrbitalEvaluator.from_pyscf(cell)
    aos_jax = jax.jit(eval_aos)(coords, kpts=kpts)
    np.testing.assert_allclose(aos_jax, aos_pyscf, atol=1.0e-5, rtol=1.0e-4)

    # Unwrapped coordinates shifted by arbitrary integer lattice vectors must
    # satisfy Bloch's theorem: phi_k(r + R) = exp(i k . R) phi_k(r).
    shifts = np.array([[2, -3, 1], [-4, 0, 5], [1, 2, -2]]) @ lattice
    shifted_coords = coords[:3] + shifts
    aos_shifted = jax.jit(eval_aos)(shifted_coords, kpts=kpts)
    expected_phases = np.exp(1j * (kpts @ shifts.T))
    np.testing.assert_allclose(
        aos_shifted,
        aos_jax[:, :3, :] * expected_phases[..., None],
        atol=1.0e-5,
        rtol=1.0e-4,
    )


def test_pbc_eval_gto_diffuse_high_l_shell():
    # A diffuse g-shell (l=4, alpha=0.01) at precision=1e-5 has W < precision
    # even though its radial peak at r_peak = sqrt(l / (2*alpha)) ~ 14.1 Bohr
    # is ~1.9e-2 >> precision.
    lattice = np.eye(3) * 10.0
    cell = pyscf.pbc.gto.Cell(
        atom=[["H", [0.0, 0.0, 0.0]]],
        a=lattice,
        unit="Bohr",
        spin=1,
        basis={"H": [[0, [1.0, 1.0]], [4, [0.01, 1.0]]]},
        precision=1e-5,
        verbose=0,
    )
    cell.build()

    rng = np.random.default_rng(seed=11)
    coords = rng.uniform(0.0, 1.0, size=(8, 3)) @ lattice
    kpts = cell.make_kpts([2, 1, 1]) + np.array([0.05, 0.1, -0.05])
    aos_pyscf = cell.eval_gto("PBCGTOval_sph", coords, kpts=kpts)

    eval_aos = PBCAtomicOrbitalEvaluator.from_pyscf(cell)
    aos_jax = jax.jit(eval_aos)(coords, kpts=kpts)

    np.testing.assert_allclose(aos_jax, aos_pyscf, atol=1.0e-4, rtol=1.0e-4)
