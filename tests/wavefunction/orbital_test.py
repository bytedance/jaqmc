# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for orbital projection layers and determinant initialization."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaqmc.wavefunction.output.orbital import OrbitalProjection, approx_equal_det_init


def test_approx_equal_det_init_preserves_variance_and_endpoints():
    """Variance-preserving interpolation matches endpoints and keeps equal scale."""
    shape = (8, 1024)
    key = jax.random.key(0)
    base_init = jax.nn.initializers.normal(stddev=1.0)

    # spread=0.0 copies determinant 0 identically across all determinants.
    w0 = approx_equal_det_init(0.0, base_init)(key, shape)
    np.testing.assert_allclose(w0, jnp.broadcast_to(w0[0:1], shape))

    # spread=1.0 returns base_init directly.
    w1 = approx_equal_det_init(1.0, base_init)(key, shape)
    np.testing.assert_allclose(w1, base_init(key, shape))

    # Intermediate spread keeps variance equal across det 0 and dets d >= 1.
    w_mid = approx_equal_det_init(0.5, base_init)(key, shape)
    np.testing.assert_allclose(w_mid[0], w1[0])
    det_vars = jnp.var(w_mid, axis=-1)
    np.testing.assert_allclose(det_vars, jnp.ones(8), rtol=0.15)

    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="spread"):
            approx_equal_det_init(bad)


def test_orbital_projection_approx_equal_det_init():
    """Near-equal determinant init keeps logdets close while breaking symmetry."""
    h_one = jax.random.normal(jax.random.key(0), (6, 32))

    proj_equal = OrbitalProjection(nspins=(3, 3), ndets=8, det_init_spread=1e-3)
    params_equal = proj_equal.init(jax.random.key(1), h_one)
    orbs_equal = jnp.asarray(proj_equal.apply(params_equal, h_one))
    _, logdets_equal = jnp.linalg.slogdet(orbs_equal)

    proj_indep = OrbitalProjection(nspins=(3, 3), ndets=8, det_init_spread=1.0)
    params_indep = proj_indep.init(jax.random.key(1), h_one)
    orbs_indep = jnp.asarray(proj_indep.apply(params_indep, h_one))
    _, logdets_indep = jnp.linalg.slogdet(orbs_indep)

    spread_equal = float(jnp.max(logdets_equal) - jnp.min(logdets_equal))
    spread_indep = float(jnp.max(logdets_indep) - jnp.min(logdets_indep))
    assert spread_equal < 0.05
    assert spread_indep > 1.0
    assert not jnp.allclose(orbs_equal[0], orbs_equal[1])
