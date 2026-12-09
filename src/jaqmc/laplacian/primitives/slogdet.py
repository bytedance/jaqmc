# Copyright 2023 Microsoft Corporation
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates. on 2026.
#
# Original file was released under MIT, with the full license text
# available at licenses/folx_MIT.txt
#
# This file is distributed under the Apache License 2.0,
# with portions originally licensed under the MIT License.

"""Forward Laplacian rules for linear algebra primitives."""

from typing import Any

import jax
import jax.numpy as jnp
from jax.extend.core import Primitive

from jaqmc.laplacian.guards import is_sparse_laptuple
from jaqmc.laplacian.types import ArrayOrLapTuple, LaplacianHandler, LapTuple

from .core import log_dense_fallback


def handle_slogdet(
    args: tuple[ArrayOrLapTuple, ...],
    kwargs: dict[str, Any],
) -> (
    tuple[jnp.ndarray, jnp.ndarray | LapTuple[jnp.ndarray]]
    | list[LapTuple[jnp.ndarray]]
):
    del kwargs
    x = args[0]

    if is_sparse_laptuple(x):
        log_dense_fallback(
            site="slogdet",
            kind="unrepresentable",
            reason="determinant output has global input dependence",
        )
        x = x.to_dense()

    orig_dtype = x.x.dtype if isinstance(x, LapTuple) else x.dtype
    det_dtype = jnp.result_type(orig_dtype, jnp.float32)
    if not isinstance(x, LapTuple):
        with jax.default_matmul_precision("float32"):
            sign, logdet = jnp.linalg.slogdet(x.astype(det_dtype))
        return sign.astype(x.dtype), logdet.astype(x.real.dtype)

    lap_orig_dtype = x.laplacian.real.dtype
    A = x.x.astype(det_dtype)
    J = x.jacobian.astype(det_dtype)
    L = x.laplacian.astype(det_dtype)
    with jax.default_matmul_precision("float32"):
        sign_val, logdet_val = jnp.linalg.slogdet(A)
        A_inv = jnp.linalg.inv(A)
        # Matrix identities:
        #   d log det(A) = tr(A^{-1} dA)
        #   d^2 log det(A)[H, H] contributes -tr(A^{-1} H A^{-1} H).
        Ainv_J = jnp.einsum(
            "...ab,k...bc->k...ac", A_inv, J, preferred_element_type=det_dtype
        )
        full_jac = jnp.trace(Ainv_J, axis1=-1, axis2=-2)
        full_lapl_jvp = jnp.trace(
            jnp.matmul(A_inv, L, preferred_element_type=det_dtype),
            axis1=-1,
            axis2=-2,
        )
        hess_trace = -jnp.sum(Ainv_J * jnp.swapaxes(Ainv_J, -1, -2), axis=(0, -1, -2))
    logdet_dtype = x.x.real.dtype
    logdet_jac = full_jac.real.astype(logdet_dtype)
    logdet_lapl = (full_lapl_jvp.real + hess_trace.real).astype(lap_orig_dtype)
    logdet = LapTuple(logdet_val.astype(logdet_dtype), logdet_jac, logdet_lapl)

    if not jnp.iscomplexobj(A):
        return sign_val.astype(orig_dtype), logdet

    # For complex matrices, sign = exp(i theta) with theta = Im(log det(A)),
    # so the phase path is differentiated through that scalar angle.
    theta_grad = full_jac.imag
    theta_lapl = full_lapl_jvp.imag + hess_trace.imag
    sign_jac = 1j * sign_val * theta_grad
    sign_lapl = sign_val * (1j * theta_lapl - jnp.sum(theta_grad * theta_grad, axis=0))
    sign = LapTuple(sign_val, sign_jac, sign_lapl)
    return [sign, logdet]


# JAX internally JITs `slogdet` so a string match can work
SLOGDET_HANDLERS: dict[Primitive | str, LaplacianHandler] = {
    "slogdet": handle_slogdet,
}
