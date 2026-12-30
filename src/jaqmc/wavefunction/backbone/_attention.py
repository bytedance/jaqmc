# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Private unmasked attention shared by PsiformerLayer and LapNet.

Centering avoids FP32 second-derivative cancellation under large common offsets
and FP16 overflow of intermediate attention-weight second derivatives in
``fp16_mixed``. Sensitive contractions default to HIGHEST precision so enclosing
bfloat16 matmul scopes do not reduce their accuracy.
"""

import jax
from flax.linen.dtypes import promote_dtype
from jax import numpy as jnp
from jax.typing import DTypeLike

from jaqmc.laplacian import ArrayOrLapTuple, LapTuple, custom_laplacian
from jaqmc.laplacian.guards import is_sparse_laptuple


def center_keys(key: jnp.ndarray, *, axis: int = -3) -> jnp.ndarray:
    """Subtract a stopped key mean without introducing dense derivatives.

    Returns:
        Centered keys in the original dtype, with at least FP32 mean accumulation.
    """
    reduce_dtype = jnp.promote_types(key.dtype, jnp.float32)
    key_mean = jnp.mean(
        jax.lax.stop_gradient(key), axis=axis, dtype=reduce_dtype, keepdims=True
    ).astype(key.dtype)
    return key - key_mean


@custom_laplacian
def _centered_softmax_last(logits: jnp.ndarray) -> jnp.ndarray:
    softmax_dtype = jnp.promote_types(logits.dtype, jnp.float32)
    x = logits.astype(softmax_dtype)
    u = x - jnp.max(jax.lax.stop_gradient(x), axis=-1, keepdims=True)
    w0 = jax.nn.softmax(jax.lax.stop_gradient(u), axis=-1)
    safe_u = jnp.where(jnp.isfinite(jax.lax.stop_gradient(u)), u, 0.0)
    shift = jnp.sum(w0 * safe_u, axis=-1, keepdims=True)
    return jax.nn.softmax(u - shift, axis=-1)


@_centered_softmax_last.def_laplacian_rule
def _centered_softmax_last_rule(
    logits: ArrayOrLapTuple,
) -> jnp.ndarray | LapTuple[jnp.ndarray]:
    if not isinstance(logits, LapTuple):
        return _centered_softmax_last(logits)
    if is_sparse_laptuple(logits):
        logits = logits.to_dense()

    softmax_dtype = jnp.promote_types(logits.x.dtype, jnp.float32)
    x = logits.x.astype(softmax_dtype)
    u = x - jnp.max(jax.lax.stop_gradient(x), axis=-1, keepdims=True)
    w = jax.nn.softmax(u, axis=-1)
    jac = logits.jacobian.astype(softmax_dtype)
    lapl = logits.laplacian.astype(softmax_dtype)

    # For w = softmax(x):
    #   d_k w_j = w_j * (d_k x_j - sum_m w_m d_k x_m) = w_j * dJ_{k, j}
    #   lap(w_j) = w_j * ((L_j - <L>_w) + (S_j - <S>_w)), S_j = sum_k dJ_{k, j}^2
    jac_mean = jnp.sum(w[None, ...] * jac, axis=-1, keepdims=True)
    d_jac = jac - jac_mean
    out_jac = w[None, ...] * d_jac

    lapl_mean = jnp.sum(w * lapl, axis=-1, keepdims=True)
    sq_norm = jnp.sum(d_jac * d_jac, axis=0)
    sq_norm_mean = jnp.sum(w * sq_norm, axis=-1, keepdims=True)
    out_lapl = w * ((lapl - lapl_mean) + (sq_norm - sq_norm_mean))
    return LapTuple(w, out_jac, out_lapl)


def centered_softmax(logits: jnp.ndarray, *, axis: int = -1) -> jnp.ndarray:
    """Center logits by their weighted mean before normalization.

    Uses an analytical Forward Laplacian rule along the normalized axis to
    avoid differentiating through ``exp`` / ``sum`` / ``div`` on dense
    attention Jacobian tensors.

    Returns:
        Softmax weights in at least FP32, preserving FP64 inputs.
    """
    norm_axis = axis % logits.ndim
    if norm_axis == logits.ndim - 1:
        return _centered_softmax_last(logits)
    moved = jnp.moveaxis(logits, norm_axis, -1)
    return jnp.moveaxis(_centered_softmax_last(moved), -1, norm_axis)


def stable_dot_product_attention(
    query: jnp.ndarray,
    key: jnp.ndarray,
    value: jnp.ndarray,
    *,
    dtype: DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> jnp.ndarray:
    """Evaluate private unmasked attention in at least FP32 before final cast.

    Key and weighted-logit centering remove common offsets. A weighted value
    center shared across queries uses their active keys to reduce FP32
    second-derivative cancellation and FP16 intermediate overflow. Contractions
    default to HIGHEST, independent of enclosing bfloat16 matmul scopes. Explicit
    ``precision`` overrides this default.

    ``PsiformerLayer`` and ``lapnet_sparse_attention``, including its ``Local1``
    Forward Laplacian rule, share this unmasked kernel's across-query value
    centering boundary. Query groups with opposing value offsets or large shared
    value-Jacobian cancellation do not receive additional cubic contractions for
    stronger cancellation protection.

    Returns:
        Attention output in the promoted QKV dtype.
    """
    query, key, value = promote_dtype(query, key, value, dtype=dtype)
    out_dtype = query.dtype
    attn_dtype = jnp.promote_types(out_dtype, jnp.float32)
    q = query.astype(attn_dtype) / jnp.sqrt(
        jnp.asarray(query.shape[-1], dtype=attn_dtype)
    )
    k = center_keys(key.astype(attn_dtype), axis=-3)
    attn_prec = jax.lax.Precision.HIGHEST if precision is None else precision
    logits = jnp.einsum("...qhd,...khd->...hqk", q, k, precision=attn_prec)
    weights = centered_softmax(logits, axis=-1)
    v = value.astype(attn_dtype)
    w_stop = jax.lax.stop_gradient(weights)
    active_k = jnp.swapaxes(jnp.max(w_stop, axis=-2) > 0, -2, -1)[..., None]
    w_bar = jnp.mean(w_stop, axis=-2)
    v_center = jnp.einsum(
        "...hk,...khd->...hd", w_bar, jax.lax.stop_gradient(v), precision=attn_prec
    )[..., None, :, :]
    v_centered = jnp.where(active_k, v - v_center, jnp.zeros((), dtype=attn_dtype))
    out = v_center + jnp.einsum(
        "...hqk,...khd->...qhd", weights, v_centered, precision=attn_prec
    )
    return out.astype(out_dtype)
