# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import jax
import numpy as np
import pyscf.gto
from jax import numpy as jnp

from jaqmc.app.molecule.data import MoleculeData
from jaqmc.estimator.base import EstimatorStats
from jaqmc.estimator.ecp import ECPEnergy
from jaqmc.estimator.ph import PHEnergy
from jaqmc.estimator.total_energy import TotalEnergy


def _gaussian_logpsi(
    params: Any, data: MoleculeData, *, precision: str | None = None
) -> jnp.ndarray:
    del params, precision
    return -0.3 * jnp.sum(data.electrons**2)


def _gaussian_phase_logpsi(
    params: Any, data: MoleculeData, *, precision: str | None = None
) -> tuple[jnp.ndarray, jnp.ndarray]:
    return jnp.array(1.0), _gaussian_logpsi(params, data, precision=precision)


def _li_ecp_coefficients() -> dict[str, object]:
    mol = pyscf.gto.Mole(atom=[["Li", [0.0, 0.0, 0.0]]], unit="bohr")
    mol.basis = "sto-3g"
    mol.ecp = {"Li": "ccecp"}
    mol.spin = 1
    mol.build()
    return mol._ecp


def test_mixed_ph_ecp_all_electron_path_is_finite():
    """Smoke-test composed PH, ECP, and all-electron local-energy evaluation."""
    data = MoleculeData(
        electrons=jnp.array([[0.4, -0.2, 0.3]]),
        atoms=jnp.array(
            [
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
            ]
        ),
        charges=jnp.array([16.0, 1.0, 1.0]),
    )
    rng = jax.random.key(0)

    ph = PHEnergy(
        f_log_psi=_gaussian_logpsi,
        atom_symbols=["Fe", "Li", "H"],
        ph=["Fe"],
    )
    ecp = ECPEnergy(
        ecp_coefficients=_li_ecp_coefficients(),
        atom_symbols=["Fe", "Li", "H"],
        phase_logpsi=_gaussian_phase_logpsi,
    )
    total = TotalEnergy()

    ph.init(data, rng)
    ecp.init(data, rng)

    @jax.jit
    def run(d):
        ph_s, _ = ph.evaluate_single_walker({}, d, EstimatorStats(), None, rng)
        ecp_s, _ = ecp.evaluate_single_walker(
            {}, d, EstimatorStats(local=ph_s), None, rng
        )
        tot_s, _ = total.evaluate_single_walker(
            {}, d, EstimatorStats(local={**ph_s, **ecp_s}), None, rng
        )
        return ph_s, ecp_s, tot_s

    ph_stats, ecp_stats, total_stats = run(data)

    for value in (
        ph_stats["energy:kinetic"],
        ph_stats["energy:ph"],
        ecp_stats["energy:ecp"],
        total_stats["total_energy"],
    ):
        assert jnp.isscalar(value)
        np.testing.assert_allclose(jnp.isfinite(value), True)
