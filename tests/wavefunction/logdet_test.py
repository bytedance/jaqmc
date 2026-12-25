# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaqmc.wavefunction.output.logdet import (
    ComplexLogDetOutput,
    LogDet,
    RealLogDetOutput,
)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_logdet_all_zero_determinants_returns_neginf(dtype: type) -> None:
    """Singular orbital matrices (logmax == -inf) return -inf instead of NaN."""
    xs = jnp.zeros((2, 3, 3), dtype=dtype)
    out = jax.jit(lambda m: LogDet().apply({}, m))(xs)

    if jnp.issubdtype(dtype, jnp.complexfloating):
        cplx_out = cast(ComplexLogDetOutput, out)
        assert jnp.isneginf(cplx_out["logpsi"].real)
        np.testing.assert_array_equal(cplx_out["logpsi"].imag, 0.0)
    else:
        real_out = cast(RealLogDetOutput, out)
        assert jnp.isneginf(real_out["logpsi"])
        np.testing.assert_array_equal(real_out["sign_logpsi"], 0.0)
