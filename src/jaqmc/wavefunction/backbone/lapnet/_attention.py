# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""LapNet attention helper and its Forward Laplacian specialization."""

from functools import partial

import jax
import numpy as np
from jax import numpy as jnp

from jaqmc.laplacian import (
    ArrayOrLapTuple,
    AutoLaplacianFallback,
    LapTuple,
    Local1Jacobian,
    custom_laplacian,
    is_local1_laptuple,
)
from jaqmc.laplacian.precision import (
    scaled_einsum,
)
from jaqmc.wavefunction.backbone._attention import stable_dot_product_attention


@custom_laplacian
def lapnet_sparse_attention(
    query: jnp.ndarray,
    key: jnp.ndarray,
    value: jnp.ndarray,
) -> jnp.ndarray:
    """Compute LapNet attention values before the output projection.

    Key centering and weighted-mean-centered softmax run in at least FP32.
    Primal evaluation and dense fallback share an across-query value center.
    The specialized ``Local1`` Forward Laplacian rule uses the same active-key
    value center and quotient-free anchor-centered derivatives. A single cubic
    value-Jacobian contraction is reused by the Jacobian and Laplacian, using
    scaled FP16 when selected. Only the final output is cast to the input dtype.

    Returns:
        Attention output with shape ``(n_electrons, num_heads, heads_dim)``.
    """
    return stable_dot_product_attention(query, key, value, dtype=query.dtype)


def _as_dense_laptuple(
    arg: ArrayOrLapTuple,
    tracked_size: int,
) -> LapTuple[jnp.ndarray]:
    if isinstance(arg, LapTuple):
        dense = arg.to_dense()
        if dense.dense_jacobian.shape[0] != tracked_size:
            raise ValueError(
                "Incompatible LapNet attention tracked input sizes: "
                f"{dense.dense_jacobian.shape[0]} vs {tracked_size}."
            )
        return dense
    arr = jnp.asarray(arg)
    return LapTuple(
        arr,
        jnp.zeros((tracked_size, *arr.shape), dtype=arr.dtype),
        jnp.zeros_like(arr),
    )


def _local1_owner_matches_sparse_axis(
    jacobian: Local1Jacobian,
    *,
    n_electrons: int,
) -> bool:
    owner = jacobian.owners[0]
    return owner.axis == 0 and np.array_equal(
        owner.values, np.arange(n_electrons, dtype=np.int32)
    )


def _supports_local1_attention(
    query: LapTuple[Local1Jacobian],
    key: LapTuple[Local1Jacobian],
) -> bool:
    """Return whether the LapNet Local1 fast path applies."""
    n_electrons = query.x.shape[0]
    return (
        query.shape == key.shape
        and query.jacobian.input_n_particles == n_electrons
        and key.jacobian.input_n_particles == n_electrons
        and query.jacobian.input_coord_dim == key.jacobian.input_coord_dim
        and query.jacobian.owners == key.jacobian.owners
        and _local1_owner_matches_sparse_axis(query.jacobian, n_electrons=n_electrons)
        and _local1_owner_matches_sparse_axis(key.jacobian, n_electrons=n_electrons)
    )


def _lapnet_sparse_attention_local1_rule(
    query: LapTuple[Local1Jacobian],
    key: LapTuple[Local1Jacobian],
    value: ArrayOrLapTuple,
) -> LapTuple[jnp.ndarray]:
    """Evaluate quotient-free centered Forward Laplacian for ``Local1`` Q, K.

    Across-query active-key value centering keeps value contractions in three
    dimensions. Quotient-free anchor-centered derivatives avoid intermediate
    attention-weight second-derivative overflow. The Jacobian and Laplacian reuse
    one cubic value-Jacobian contraction under the active contraction mode.
    Primal arithmetic remains at least FP32, preserving FP64 inputs, with output
    cast to ``query.x.dtype`` only at the boundary.

    Returns:
        Dense-output ``LapTuple`` with shape ``(n_electrons, num_heads, heads_dim)``.
    """
    n_electrons = query.x.shape[0]
    tracked_size = query.jacobian.input_n_particles * query.jacobian.input_coord_dim
    compute_dtype = jnp.promote_types(query.x.dtype, jnp.float32)

    primal_prec = jax.lax.Precision.HIGHEST
    primal_einsum = partial(
        jnp.einsum, precision=primal_prec, preferred_element_type=compute_dtype
    )
    primal_matmul = partial(
        jnp.matmul, precision=primal_prec, preferred_element_type=compute_dtype
    )
    jac_einsum = partial(
        scaled_einsum, precision=primal_prec, preferred_element_type=compute_dtype
    )

    v = _as_dense_laptuple(value, tracked_size)
    coord_dim = query.jacobian.input_coord_dim
    num_heads = query.x.shape[1]
    eye = jnp.eye(n_electrons, dtype=compute_dtype)
    idx = jnp.arange(n_electrons)
    zero = jnp.zeros((), dtype=compute_dtype)

    q_x = query.x.astype(compute_dtype)
    k_x = key.x.astype(compute_dtype)
    q_l = query.laplacian.astype(compute_dtype)
    k_l = key.laplacian.astype(compute_dtype)
    q_blocks = query.jacobian.blocks[0].astype(compute_dtype)
    k_blocks = key.jacobian.blocks[0].astype(compute_dtype)
    v_x = v.x.astype(compute_dtype)
    v_h = jnp.transpose(v_x, (1, 0, 2))
    v_l_h_first = jnp.transpose(v.laplacian.astype(compute_dtype), (1, 0, 2))
    v_jac_raw = v.jacobian.reshape(n_electrons, coord_dim, *v.x.shape).astype(
        compute_dtype
    )

    # Step 1: Center keys by their stopped mean and compute softmax weights.
    scale = jnp.sqrt(jnp.asarray(q_x.shape[-1], dtype=compute_dtype))
    k_c = k_x - jnp.mean(jax.lax.stop_gradient(k_x), axis=0, keepdims=True)
    logits_x = primal_einsum("ihd,jhd->hij", q_x, k_c) / scale
    w = jax.nn.softmax(logits_x, axis=-1)

    # Step 2: Across-query active-key center and pure GEMM anchor offsets.
    anchor = jnp.argmax(jax.lax.stop_gradient(logits_x), axis=-1)
    is_anchor = idx[None, None, :] == anchor[:, :, None]
    anchor_oh = jax.lax.stop_gradient(is_anchor.astype(compute_dtype))
    not_anchor = ~is_anchor
    w_na = jnp.where(not_anchor, w, zero)

    w_stop = jax.lax.stop_gradient(w)
    active_k = (jnp.max(w_stop, axis=-2) > 0)[..., None]
    w_bar = jnp.mean(w_stop, axis=-2)
    v_center = primal_einsum("hj,hjd->hd", w_bar, jax.lax.stop_gradient(v_h))[
        :, None, :
    ]
    v_c = jnp.where(active_k, v_h - v_center, zero)
    v_a_c = primal_matmul(anchor_oh, v_c)
    s_na = jnp.sum(w_na, axis=-1, keepdims=True)
    y_off = primal_matmul(w_na, v_c) - s_na * v_a_c
    values_x = v_center + v_a_c + y_off

    # Step 3: Local logit derivatives (a_raw for i, b_grad for j) and
    # anchor-centered weighted-mean shifts (a_tilde, l_c).
    a_raw = jac_einsum("cihd,jhd->chij", q_blocks, k_c) / scale
    a_anchor = jnp.sum(anchor_oh[None, ...] * a_raw, axis=-1, keepdims=True)
    u_a = a_raw - a_anchor
    a_tilde = u_a - jnp.sum(w_na[None, ...] * u_a, axis=-1, keepdims=True)

    b_grad = jac_einsum("ihd,cjhd->chij", q_x, k_blocks) / scale

    logits_cross = (2.0 * jac_einsum("cihd,cihd->chi", q_blocks, k_blocks) / scale).sum(
        axis=0
    )
    l_raw = (
        primal_einsum("ihd,jhd->hij", q_l, k_c)
        + primal_einsum("ihd,jhd->hij", q_x, k_l)
    ) / scale + logits_cross[:, :, None] * eye[None, :, :]
    l_a = jnp.sum(anchor_oh * l_raw, axis=-1, keepdims=True)
    u_l = l_raw - l_a
    l_c = u_l - jnp.sum(w_na * u_l, axis=-1, keepdims=True)

    # Step 4: Pre-weighted derivative tables.
    w_a = w[None, ...] * a_tilde
    w_a_na = w_na[None, ...] * a_tilde  # (C, H, N, N)
    w_b = w[None, ...] * b_grad  # (C, H, N, N)
    w_b_pcih = jnp.transpose(w_b, (3, 0, 2, 1))  # (N_p, C, N_i, H)
    non_anchor_f = jnp.transpose(not_anchor, (2, 1, 0)).astype(compute_dtype)
    w_b_na_pcih = w_b_pcih * non_anchor_f[:, None, :, :]

    s_wa_na = jnp.sum(w_a_na, axis=-1, keepdims=True)
    grad_i_local = (
        jac_einsum("chij,hjd->chid", w_a_na, v_c) - s_wa_na * v_a_c[None, ...]
    )

    # Step 5: Quotient-free Laplacian terms (Ia-Ic, Id, IIa, IIb, III).
    r_diag_free = (
        l_c + jnp.sum(a_tilde**2, axis=0) + (1.0 - 2.0 * w) * jnp.sum(b_grad**2, axis=0)
    )
    r_w = w * r_diag_free
    r_w_na = jnp.where(not_anchor, r_w, zero)
    s_r = jnp.sum(r_w, axis=-1, keepdims=True)
    s_rna = jnp.sum(r_w_na, axis=-1, keepdims=True)
    term_i_abc = primal_matmul(r_w_na, v_c) - s_rna * v_a_c - s_r * y_off

    w_ii = jnp.diagonal(w, axis1=-2, axis2=-1)
    a_ii = jnp.diagonal(a_tilde, axis1=-2, axis2=-1)
    b_ii = jnp.diagonal(b_grad, axis1=-2, axis2=-1)
    dv_ii = (v_c - v_a_c) - y_off
    term_i_d = (
        2.0
        * w_ii[..., None]
        * (
            jnp.sum(a_ii * b_ii, axis=0)[..., None] * dv_ii
            - primal_einsum("chi,chid->hid", b_ii, grad_i_local)
        )
    )

    term_ii_a = (2.0 * jac_einsum("chij,icjhd->chid", w_a, v_jac_raw)).sum(axis=0)
    # Reuse the single cubic value-Jacobian contraction in (p, c, i, h, d)
    # layout so values_j needs no trailing 5D transpose.
    grad_v = jac_einsum("hij,pcjhd->pcihd", w, v_jac_raw)
    v_diag = primal_einsum("pj,pcjhd->pchd", eye, v_jac_raw)
    term_ii_b = 2.0 * (
        primal_einsum("pcih,pchd->hid", w_b_pcih, v_diag)
        - primal_einsum("pcih,pcihd->hid", w_b_pcih, grad_v)
    )
    term_iii = primal_matmul(w, v_l_h_first)
    values_l = term_i_abc + term_i_d + term_ii_a + term_ii_b + term_iii

    # Step 6: Centered values and reused grad_v form the output Jacobian directly
    # in (tracked_size, n_electrons, num_heads, heads_dim) layout.
    v_x_c = jnp.transpose(v_c, (1, 0, 2))  # (N_p, H, d)
    v_a_c_ihd = jnp.transpose(v_a_c, (1, 0, 2))  # (N_i, H, d)
    y_off_ihd = jnp.transpose(y_off, (1, 0, 2))  # (N_i, H, d)
    grad_i_cihd = jnp.transpose(grad_i_local, (0, 2, 1, 3))  # (C, N_i, H, d)
    values_j = (
        grad_v
        + w_b_na_pcih[..., None]
        * (v_x_c[:, None, None, :, :] - v_a_c_ihd[None, None, :, :, :])
        - w_b_pcih[..., None] * y_off_ihd[None, None, :, :, :]
        + eye[:, None, :, None, None] * grad_i_cihd[None, :, :, :, :]
    ).reshape(tracked_size, n_electrons, num_heads, v_x.shape[-1])

    values_x = jnp.transpose(values_x, (1, 0, 2))
    values_l = jnp.transpose(values_l, (1, 0, 2))
    if values_x.dtype != query.x.dtype:
        return LapTuple(
            values_x.astype(query.x.dtype),
            values_j.astype(query.x.dtype),
            values_l.astype(query.x.dtype),
        )
    return LapTuple(values_x, values_j, values_l)


@lapnet_sparse_attention.def_laplacian_rule
def _lapnet_sparse_attention_rule(
    query: ArrayOrLapTuple,
    key: ArrayOrLapTuple,
    value: ArrayOrLapTuple,
) -> LapTuple[jnp.ndarray]:
    """Manual Forward Laplacian rule for LapNet attention.

    Returns:
        Dense-output ``LapTuple`` for the attention values.

    Raises:
        AutoLaplacianFallback: query or key is not sparse.
            Keeps as an handler for the dense Forward Laplacian scenario.
    """
    if (
        is_local1_laptuple(query)
        and is_local1_laptuple(key)
        and _supports_local1_attention(query, key)
    ):
        return _lapnet_sparse_attention_local1_rule(query, key, value)
    raise AutoLaplacianFallback("LapNet attention dense boundary")
