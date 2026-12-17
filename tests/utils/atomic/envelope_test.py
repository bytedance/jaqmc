# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for atomic-shell and GTO envelope initializers."""

import math
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pyscf.gto
import pyscf.scf
import pytest

from jaqmc.utils.atomic.envelope import (
    make_atomic_shell_envelope_init,
    make_gto_envelope_init,
)
from jaqmc.utils.atomic.gto import AtomicOrbitalEvaluator
from jaqmc.wavefunction.output.envelope import Envelope, EnvelopeType

TEST_KEY = jax.random.key(42)


@pytest.mark.parametrize(
    "envelope_type",
    [
        EnvelopeType.isotropic,
        EnvelopeType.abs_isotropic,
        EnvelopeType.diagonal,
    ],
)
def test_atomic_shell_envelope_init_with_envelope_module(envelope_type):
    """Atomic-shell initializer populates atom-localized Slater-shielded shells."""
    nspins = (5, 5)
    ndets = 2
    env_init = make_atomic_shell_envelope_init(atomic_numbers=(6, 1, 1, 1, 1))
    k1, k2 = jax.random.split(TEST_KEY)
    electrons = jax.random.normal(k1, (10, 3))
    atoms = jax.random.normal(k2, (5, 3))
    ae_vectors = electrons[:, None, :] - atoms[None, :, :]
    r_ae = jnp.linalg.norm(ae_vectors, axis=-1)

    module = Envelope(
        envelope_type=envelope_type,
        ndets=ndets,
        nspins=nspins,
        orbitals_spin_split=False,
        envelope_init=env_init,
    )
    params = jax.jit(module.init)(TEST_KEY, ae_vectors, r_ae)
    env_params = params["params"]["_env"]
    pi = env_params["pi"]
    sigma = env_params["sigma"]

    # 6 Carbon orbitals (1s x2: 5.65, 2s2p x4: 1.0) on atom 0; 4 H on atoms 1..4.
    expected_c_sigma = jnp.array([5.65, 5.65, 1.0, 1.0, 1.0, 1.0])
    sigma_c = sigma[:6, 0, 0] if sigma.ndim == 3 else sigma[:6, 0, 0, 0]
    np.testing.assert_allclose(sigma_c, expected_c_sigma)

    expected_c_pi = jnp.zeros((6, 5), dtype=jnp.float32).at[:, 0].set(expected_c_sigma)
    np.testing.assert_allclose(pi[:6, :, 0], expected_c_pi)
    np.testing.assert_allclose(pi[6:, :, 0], jnp.eye(4, 5, k=1, dtype=jnp.float32))


def test_make_atomic_shell_envelope_init_ecp_ions_and_supercell():
    """ECP core skipping, ions, open-shell atoms, and supercells work."""
    # 1. Cation (LiH+, Z=(3, 1), 3 orbitals): Li 1s (2.65 x2) and 2s (1.0).
    cat = make_atomic_shell_envelope_init(atomic_numbers=(3, 1))((2, 1), "shared")
    pi_cat = cat.pi(TEST_KEY, (3, 2, 1))[:, :, 0]
    sigma_cat = cat.sigma(TEST_KEY, (3, 2, 1))[:, :, 0]
    np.testing.assert_allclose(
        pi_cat, jnp.array([[2.65, 0.0], [2.65, 0.0], [1.0, 0.0]])
    )
    np.testing.assert_allclose(
        sigma_cat, jnp.array([[2.65, 1.0], [2.65, 1.0], [1.0, 1.0]])
    )

    # 2. Anion (H2- with Z=(1, 1), 3 orbitals): surplus orbital is delocalized ones.
    an = make_atomic_shell_envelope_init(atomic_numbers=(1, 1))((2, 1), "shared")
    pi_an = an.pi(TEST_KEY, (3, 2, 1))[:, :, 0]
    sigma_an = an.sigma(TEST_KEY, (3, 2, 1))[:, :, 0]
    np.testing.assert_allclose(pi_an, jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    np.testing.assert_allclose(sigma_an, jnp.ones((3, 2)))

    # 3. Supercell with scale=2 (14 orbitals, 2 primitive atoms Z=(6, 1)):
    #    4 Carbon 1s (5.65), 8 Carbon 2s/2p (1.0), 2 H 1s (1.0).
    sc = make_atomic_shell_envelope_init(atomic_numbers=(6, 1), scale=2)(
        (7, 7), "shared"
    )
    pi_sc = sc.pi(TEST_KEY, (14, 2, 1))[:, :, 0]
    sigma_sc = sc.sigma(TEST_KEY, (14, 2, 1))[:12, 0, 0]
    np.testing.assert_allclose(pi_sc[:12, 1], jnp.zeros(12))
    np.testing.assert_allclose(pi_sc[12:, 0], jnp.zeros(2))
    np.testing.assert_allclose(sigma_sc, jnp.array([5.65] * 4 + [1.0] * 8))

    # 3b. Positively charged supercell with scale=3 (atomic_numbers=(6, 1),
    #     18 C slots + 3 H slots = 21 neutral slots, keep 19 orbitals):
    #     drops 2 H slots (lowest Z/n) and preserves atom order (18 C then 1 H).
    sc_cat = make_atomic_shell_envelope_init(atomic_numbers=(6, 1), scale=3)(
        (10, 9), "shared"
    )
    pi_sc_cat = sc_cat.pi(TEST_KEY, (19, 2, 1))[:, :, 0]
    sigma_sc_cat = sc_cat.sigma(TEST_KEY, (19, 2, 1))[:, 0, 0]
    np.testing.assert_allclose(pi_sc_cat[:18, 1], jnp.zeros(18))
    np.testing.assert_allclose(pi_sc_cat[18:, 0], jnp.zeros(1))
    np.testing.assert_allclose(sigma_sc_cat[:18], jnp.array([5.65] * 6 + [1.0] * 12))

    # 4. All-electron Fe (Z=26): 1s (25.65 x2), 2s2p (21.85/4 x8),
    #    3s3p (12.65/9 x8), 4s (1.0 x2), 3d (12.65/9 x6).
    fe = make_atomic_shell_envelope_init(atomic_numbers=(26,))((13, 13), "shared")
    sigma_fe = fe.sigma(TEST_KEY, (26, 1, 1))[:, 0, 0]
    pi_fe = fe.pi(TEST_KEY, (26, 1, 1))[:, 0, 0]
    np.testing.assert_allclose(sigma_fe, pi_fe)
    np.testing.assert_allclose(sigma_fe[0:2], jnp.full(2, 25.65), rtol=1e-5)
    np.testing.assert_allclose(sigma_fe[2:10], jnp.full(8, 21.85 / 4.0), rtol=1e-5)
    np.testing.assert_allclose(sigma_fe[10:18], jnp.full(8, 12.65 / 9.0), rtol=1e-5)
    np.testing.assert_allclose(sigma_fe[18:20], jnp.ones(2), rtol=1e-5)
    np.testing.assert_allclose(sigma_fe[20:26], jnp.full(6, 12.65 / 9.0), rtol=1e-5)

    # 5. ECP atoms skip removed inner shells instead of assigning fake 1s spikes:
    #    He-core C (Z=6, core=2) -> 4 valence 2s/2p slots at sigma=1.0;
    #    Ne-core Fe (Z=26, core=10) -> 16 slots matching Fe's 3s3p, 4s, 3d shells.
    ecp_c = make_atomic_shell_envelope_init(atomic_numbers=(6,), core_electrons=(2,))(
        (2, 2), "shared"
    )
    np.testing.assert_allclose(ecp_c.sigma(TEST_KEY, (4, 1, 1))[:, 0, 0], 1.0)

    ecp_fe = make_atomic_shell_envelope_init(
        atomic_numbers=(26,), core_electrons=(10,)
    )((8, 8), "shared")
    sigma_ecp_fe = ecp_fe.sigma(TEST_KEY, (16, 1, 1))[:, 0, 0]
    np.testing.assert_allclose(sigma_ecp_fe, sigma_fe[10:26], rtol=1e-5)


def test_import_does_not_initialize_jax_backend():
    """Importing atomic envelope module must not initialize JAX before runtime setup."""
    code = (
        "import jax._src.xla_bridge as xb; "
        "import jaqmc.utils.atomic.envelope; "
        "assert not xb.backends_are_initialized()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_make_gto_envelope_init_analytic_moments_and_phase_invariance():
    """GTO moment formula matches exact s/p integrals and is phase-invariant."""
    alpha_s = 10.0
    alpha_p = 4.0
    # Normalized basis specs: 1 s-shell and 1 p-shell on atom A.
    basis = {"A": [[0, [alpha_s, 1.0]], [1, [alpha_p, 1.0]]]}
    # Two MOs: MO 0 is pure s, MO 1 is pure p_z.
    coeffs = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Complex Bloch phase must not change real (pi, sigma).
    complex_coeffs = coeffs * np.exp(1j * np.array([0.7, -1.3]))[None, :]

    shared = make_gto_envelope_init(("A",), basis, coeffs, complex_coeffs)(
        (2, 2), "shared"
    )
    sigma = shared.sigma(TEST_KEY, (4, 1, 1))[:, 0, 0]
    pi = shared.pi(TEST_KEY, (4, 1, 1))[:, 0, 0]

    expected_s = 1.5 * math.sqrt(math.pi * alpha_s / 2.0)
    expected_p = (9.0 / 8.0) * math.sqrt(math.pi * alpha_p / 2.0)
    np.testing.assert_allclose(
        sigma, [expected_s, expected_p, expected_s, expected_p], rtol=1e-5
    )
    np.testing.assert_allclose(pi, sigma, rtol=1e-5)

    # General contraction with an all-zero column is skipped (matching gto.py).
    basis_empty_col = {"A": [[0, [alpha_s, 1.0, 0.0]], [1, [alpha_p, 1.0]]]}
    empty_col_init = make_gto_envelope_init(
        ("A",), basis_empty_col, coeffs, complex_coeffs
    )((2, 2), "shared")
    np.testing.assert_allclose(
        empty_col_init.sigma(TEST_KEY, (4, 1, 1))[:, 0, 0], sigma, rtol=1e-5
    )

    # Mismatched spin counts raise ValueError instead of misaligning columns.
    with pytest.raises(ValueError, match="nspins"):
        make_gto_envelope_init(("A",), basis, coeffs[:, :1], coeffs)((2, 1), "up")


def test_make_gto_envelope_init_heteronuclear_hf_and_spin_split():
    """HF CO puts O 1s on MO 0 (atom 1), C 1s on MO 1 (atom 0), cross-spin ones."""
    mol = pyscf.gto.M(atom="C 0 0 0; O 0 0 2.13", basis="sto-3g", unit="Bohr")
    mf = pyscf.scf.RHF(mol).run(verbose=0)
    n_occ = mol.nelec[0]
    mo_occ = np.asarray(mf.mo_coeff[:, :n_occ])
    evaluator = AtomicOrbitalEvaluator.from_pyscf(mol)

    env_init_fn = make_gto_envelope_init(
        ("C", "O"), evaluator.basis_dict, mo_occ, mo_occ
    )
    up_init = env_init_fn((n_occ, n_occ), "up")
    dn_init = env_init_fn((n_occ, n_occ), "down")
    sigma_up = up_init.sigma(TEST_KEY, (2 * n_occ, 2, 1))[:, :, 0]
    pi_up = up_init.pi(TEST_KEY, (2 * n_occ, 2, 1))[:, :, 0]
    sigma_dn = dn_init.sigma(TEST_KEY, (2 * n_occ, 2, 1))[:, :, 0]
    pi_dn = dn_init.pi(TEST_KEY, (2 * n_occ, 2, 1))[:, :, 0]

    # MO 0 is O 1s (atom 1, sigma ~ 7.7), MO 1 is C 1s (atom 0, sigma ~ 5.7).
    assert 7.0 < float(sigma_up[0, 1]) < 8.5
    assert float(pi_up[0, 0]) < 0.1
    assert 5.0 < float(sigma_up[1, 0]) < 6.5
    assert float(pi_up[1, 1]) < 0.1

    # Cross-spin columns are ones on each spin channel.
    np.testing.assert_allclose(pi_up[n_occ:], 1.0)
    np.testing.assert_allclose(sigma_up[n_occ:], 1.0)
    np.testing.assert_allclose(pi_dn[:n_occ], 1.0)
    np.testing.assert_allclose(sigma_dn[:n_occ], 1.0)
    np.testing.assert_allclose(sigma_dn[n_occ:], sigma_up[:n_occ])
