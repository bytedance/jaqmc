# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Numerical regression gates for private unmasked attention Laplacians."""

from collections.abc import Callable
from typing import cast

import jax
import numpy as np
import pytest
from flax import linen as nn
from jax import numpy as jnp

from jaqmc.laplacian import (
    LapTuple,
    Local1Jacobian,
    forward_laplacian,
    make_laplacian_input,
)
from jaqmc.laplacian.precision import ContractionMode, jacobian_contraction_scope
from jaqmc.wavefunction.backbone._attention import (
    centered_softmax,
    stable_dot_product_attention,
)
from jaqmc.wavefunction.backbone.lapnet import lapnet_sparse_attention
from jaqmc.wavefunction.backbone.psiformer import PsiformerLayer
from tests.laplacian.helpers import brute_force_oracle

type Attention = Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]


def _compare(actual: LapTuple, expected: LapTuple, tolerance: float) -> None:
    for a, e in (
        (actual.x, expected.x),
        (actual.dense_jacobian, expected.dense_jacobian),
        (actual.laplacian, expected.laplacian),
    ):
        np.testing.assert_allclose(a, e, rtol=tolerance, atol=tolerance)


def _local_qk(
    x: jnp.ndarray,
    shifts: jnp.ndarray,
    slopes: jnp.ndarray,
    q_signs: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    q_base = jnp.ones_like(shifts) if q_signs is None else q_signs
    return q_base + 0.0 * x[:, None, :], shifts + slopes * x[:, None, :]


@pytest.mark.requires_x64
def test_psiformer_layer_large_logit_shift_fp32_vs_x64() -> None:
    layer = PsiformerLayer(num_heads=2, heads_dim=4, mlp_hidden_dims=(8,))
    x = jax.random.normal(jax.random.key(202), (4, 8), dtype=jnp.float64)
    params = jax.tree.map(
        lambda a: a.astype(jnp.float64), layer.init(jax.random.key(203), x)
    )
    attn = params["params"]["MultiHeadDotProductAttention_0"]
    attn["query"]["kernel"] *= 20.0
    attn["key"]["kernel"] *= 0.001
    attn["query"]["bias"] = jnp.full_like(attn["query"]["bias"], 250.0)
    attn["key"]["bias"] = jnp.full_like(attn["key"]["bias"], 100.0)
    ref = brute_force_oracle(lambda y: cast(jnp.ndarray, layer.apply(params, y)), x)
    params32 = jax.tree.map(lambda a: a.astype(jnp.float32), params)
    actual = jax.jit(
        lambda y: forward_laplacian(
            lambda z: cast(jnp.ndarray, layer.apply(params32, z))
        )(make_laplacian_input(y, sparse_axis=0))
    )(x.astype(jnp.float32))
    _compare(actual, ref, 2e-3)


@pytest.mark.requires_x64
@pytest.mark.parametrize(("sign", "sparse_axis"), [(1.0, 0), (-1.0, None)])
def test_lapnet_attention_large_logit_shift_fp32_vs_x64(
    sign: float, sparse_axis: int | None
) -> None:
    x = jax.random.normal(jax.random.key(101), (4, 3), dtype=jnp.float64)
    wq, wk, wv = jax.random.normal(jax.random.key(102), (3, 3, 2, 4), dtype=jnp.float64)

    def evaluate(coords: jnp.ndarray) -> jnp.ndarray:
        dt = coords.dtype
        q = jnp.einsum("ic,chd->ihd", jnp.tanh(coords), wq.astype(dt)) + 250.0
        k = jnp.einsum("ic,chd->ihd", jnp.sin(coords), wk.astype(dt)) + sign * 100.0
        v = jnp.einsum("ic,chd->ihd", jnp.cos(coords), wv.astype(dt))
        v = v + 0.3 * jnp.mean(v, axis=0, keepdims=True) + 200.0
        return lapnet_sparse_attention(q, k, v)

    ref = brute_force_oracle(evaluate, x)
    actual = jax.jit(
        lambda y: forward_laplacian(evaluate)(
            make_laplacian_input(y, sparse_axis=sparse_axis)
        )
    )(x.astype(jnp.float32))
    _compare(actual, ref, 2e-3)


@pytest.mark.parametrize(
    "attention", [lapnet_sparse_attention, stable_dot_product_attention]
)
def test_one_hot_value_difference(attention: Attention) -> None:
    x = jnp.zeros((2, 1), dtype=jnp.float32)
    shifts = jnp.array([20.0, 0.0], dtype=x.dtype)[:, None, None]
    slopes = jnp.array([10000.0, 0.0], dtype=x.dtype)[:, None, None]
    q, k = forward_laplacian(lambda y: _local_qk(y, shifts, slopes))(
        make_laplacian_input(x, sparse_axis=0)
    )
    assert isinstance(q.jacobian, Local1Jacobian)
    assert isinstance(k.jacobian, Local1Jacobian)
    actual = jax.jit(
        lambda y: forward_laplacian(
            lambda z: attention(
                *_local_qk(z, shifts, slopes), jnp.array([[[1.0]], [[0.0]]])
            )
        )(make_laplacian_input(y, sparse_axis=0))
    )(x)
    np.testing.assert_allclose(actual.laplacian, -0.20611536, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("weights", "mode", "expected"),
    [
        ([1 / 3, 1 / 3, 1 / 3, 0.0], ContractionMode.SCALED_FP16, 0.0),
        ([0.7, 0.3 - 1e-7, 1e-7], ContractionMode.STANDARD, 1e-4),
    ],
)
def test_grad_v_unattended_electron_no_ghost_gradient(
    weights: list[float], mode: ContractionMode, expected: float
) -> None:
    n = len(weights)
    x = jnp.zeros((n, 1), dtype=jnp.float32)
    shifts = jnp.array([np.log(w) if w else -200.0 for w in weights], dtype=x.dtype)[
        :, None, None
    ]
    slopes = jnp.zeros_like(shifts)
    v_scale = jnp.zeros_like(shifts).at[-1].set(1000.0)

    def evaluate(y: jnp.ndarray) -> jnp.ndarray:
        with jacobian_contraction_scope(mode):
            return lapnet_sparse_attention(
                *_local_qk(y, shifts, slopes), v_scale * y[:, None, :]
            )

    actual = forward_laplacian(evaluate)(make_laplacian_input(x, sparse_axis=0))
    if mode is ContractionMode.SCALED_FP16:
        np.testing.assert_array_equal(actual.dense_jacobian[-1], 0.0)
    else:
        np.testing.assert_allclose(
            actual.dense_jacobian[-1], expected, rtol=1e-5, atol=1e-8
        )


@pytest.mark.requires_x64
@pytest.mark.parametrize(
    ("attention", "sparse_axis"),
    [(lapnet_sparse_attention, 0), (stable_dot_product_attention, None)],
)
def test_x64_oracle_and_parameter_gradients(
    attention: Attention, sparse_axis: int | None
) -> None:
    x = jax.random.normal(jax.random.key(501), (3, 3), dtype=jnp.float64)
    params = (
        jax.random.normal(jax.random.key(502), (3, 2, 3), dtype=x.dtype),
        jax.random.normal(jax.random.key(503), (3, 2, 3), dtype=x.dtype),
        jax.random.normal(jax.random.key(504), (3, 2, 2), dtype=x.dtype),
    )
    mix = jnp.eye(3, dtype=x.dtype) + jnp.full((3, 3), 0.25 / 3, dtype=x.dtype)

    def qkv(
        p: tuple[jnp.ndarray, ...], y: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        q = jnp.einsum("ic,chd->ihd", jnp.tanh(y), p[0]) + 2.5
        k = jnp.einsum("ic,chd->ihd", jnp.sin(y), p[1]) - 4.0
        v = jnp.einsum(
            "ij,jhd->ihd", mix, jnp.einsum("ic,chd->ihd", jnp.cos(y), p[2]) + 3.0
        )
        return q, k, v

    def oracle(p: tuple[jnp.ndarray, ...]) -> LapTuple:
        return brute_force_oracle(
            lambda y: nn.attention.dot_product_attention(*qkv(p, y)), x
        )

    def loss(result: LapTuple) -> jnp.ndarray:
        return jnp.sum(result.laplacian**2) + jnp.sum(result.dense_jacobian**2)

    ref = oracle(params)
    ref_output_grad = jax.grad(
        lambda p: jnp.sum(nn.attention.dot_product_attention(*qkv(p, x)) ** 2)
    )(params)
    ref_lap_grad = jax.grad(lambda p: loss(oracle(p)))(params)

    def run(p: tuple[jnp.ndarray, ...]) -> LapTuple:
        return forward_laplacian(lambda y: attention(*qkv(p, y)))(
            make_laplacian_input(x, sparse_axis=sparse_axis)
        )

    actual = run(params)
    assert (
        actual.x.dtype
        == actual.dense_jacobian.dtype
        == actual.laplacian.dtype
        == jnp.float64
    )
    _compare(actual, ref, 1e-11)
    out_grad = jax.grad(lambda p: jnp.sum(attention(*qkv(p, x)) ** 2))(params)
    lap_grad = jax.grad(lambda p: loss(run(p)))(params)
    for a, e in zip(
        jax.tree.leaves((out_grad, lap_grad)),
        jax.tree.leaves((ref_output_grad, ref_lap_grad)),
        strict=True,
    ):
        np.testing.assert_allclose(a, e, rtol=1e-10, atol=1e-10)

    tangents = jax.tree.map(jnp.ones_like, params)
    _, actual_jvp = jax.jvp(lambda p: loss(run(p)), (params,), (tangents,))
    _, oracle_jvp = jax.jvp(lambda p: loss(oracle(p)), (params,), (tangents,))
    grad_direction = sum(
        jnp.sum(g * t) for g, t in zip(ref_lap_grad, tangents, strict=True)
    )
    np.testing.assert_allclose(actual_jvp, oracle_jvp, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(actual_jvp, grad_direction, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "attention", [stable_dot_product_attention, lapnet_sparse_attention]
)
def test_fp16_zero_mean_large_qk_no_overflow(attention: Attention) -> None:
    x = jnp.zeros((2, 1), dtype=jnp.float16)
    shifts = jnp.array([300.0, -300.0], dtype=x.dtype)[:, None, None]
    v = jnp.array([[[2.0]], [[-3.0]]], dtype=x.dtype)

    def evaluate(y: jnp.ndarray) -> jnp.ndarray:
        with jacobian_contraction_scope(ContractionMode.SCALED_FP16):
            q = jnp.full_like(shifts, 300.0) + y[:, None, :]
            k = shifts + y[:, None, :]
            return attention(q, k, v)

    actual = forward_laplacian(evaluate)(make_laplacian_input(x, sparse_axis=0))
    assert actual.x.dtype == jnp.float16
    np.testing.assert_array_equal(actual.x, jnp.full_like(v, 2.0))
    assert jnp.all(jnp.isfinite(actual.dense_jacobian))
    assert jnp.all(jnp.isfinite(actual.laplacian))


@pytest.mark.parametrize(
    "attention", [stable_dot_product_attention, lapnet_sparse_attention]
)
def test_fp16_unsaturated_weight_laplacian_no_overflow(attention: Attention) -> None:
    x = jnp.zeros((2, 1), dtype=jnp.float16)
    shifts = jnp.array([1.0, 0.0], dtype=x.dtype)[:, None, None]
    slopes = jnp.array([1000.0, 0.0], dtype=x.dtype)[:, None, None]
    v = jnp.ones_like(shifts)

    def evaluate(y: jnp.ndarray) -> jnp.ndarray:
        with (
            jacobian_contraction_scope(ContractionMode.SCALED_FP16),
            jax.default_matmul_precision("bfloat16"),
        ):
            return attention(*_local_qk(y, shifts, slopes), v)

    actual = jax.jit(
        lambda y: forward_laplacian(evaluate)(make_laplacian_input(y, sparse_axis=0))
    )(x)
    assert actual.x.dtype == jnp.float16
    np.testing.assert_allclose(actual.x, 1.0, rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(actual.laplacian, 0.0)


@pytest.mark.parametrize(
    "attention", [lapnet_sparse_attention, stable_dot_product_attention]
)
def test_large_common_value_offset_fp32(attention: Attention) -> None:
    x = jnp.zeros((3, 1), dtype=jnp.float32)
    q_signs = jnp.ones((3, 1, 1), dtype=x.dtype)
    shifts = jnp.array([1.0, 0.0, -80.0], dtype=x.dtype)[:, None, None]
    slopes = jnp.array([10000.0, 0.0, 0.0], dtype=x.dtype)[:, None, None]
    v = jnp.array([[[1000.0]], [[1000.0 + 2.0**-10]], [[0.0]]], dtype=x.dtype)
    actual = jax.jit(
        lambda y: forward_laplacian(
            lambda z: attention(*_local_qk(z, shifts, slopes, q_signs), v)
        )(make_laplacian_input(y, sparse_axis=0))
    )(x)
    expected = np.full((3, 1, 1), 8872.827)
    np.testing.assert_allclose(actual.laplacian, expected, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("track_qk", [True, False])
def test_fp16_mixed_attention_preserves_f32_primal_and_laplacian_precision(
    track_qk: bool,
) -> None:
    x = jnp.ones((4, 2, 4), dtype=jnp.float16)
    const_qk = jnp.ones_like(x)

    def evaluate(z: jnp.ndarray) -> jnp.ndarray:
        q = z if track_qk else const_qk
        with (
            jacobian_contraction_scope(ContractionMode.SCALED_FP16),
            jax.default_matmul_precision("bfloat16"),
        ):
            return stable_dot_product_attention(q, q, z)

    hlo = (
        jax.jit(lambda y: forward_laplacian(evaluate)(make_laplacian_input(y)))
        .lower(x)
        .as_text()
    )
    dot_lines = [line for line in hlo.splitlines() if "stablehlo.dot_general" in line]
    assert any("xf16>" in line.split("->")[0] for line in dot_lines)
    assert not any(
        "precision = [DEFAULT, DEFAULT]" in line and "xf32>" in line.split("->")[0]
        for line in dot_lines
    )


@pytest.mark.parametrize(
    "mode", [ContractionMode.STANDARD, ContractionMode.SCALED_FP16]
)
def test_lapnet_attention_contraction_precision(mode: ContractionMode) -> None:
    x = jnp.ones((4, 2, 4), dtype=jnp.float16)

    def evaluate_lapnet(z: jnp.ndarray) -> jnp.ndarray:
        with (
            jacobian_contraction_scope(mode),
            jax.default_matmul_precision("bfloat16"),
        ):
            return lapnet_sparse_attention(z, z, z)

    lapnet_hlo = (
        jax.jit(
            lambda y: forward_laplacian(evaluate_lapnet)(
                make_laplacian_input(y, sparse_axis=0)
            )
        )
        .lower(x)
        .as_text()
    )
    assert not any(
        "precision = [DEFAULT, DEFAULT]" in line and "xf32>" in line.split("->")[0]
        for line in lapnet_hlo.splitlines()
        if "stablehlo.dot_general" in line
    )

    if mode is ContractionMode.SCALED_FP16:
        assert any(
            "xf16>" in line.split("->")[0]
            for line in lapnet_hlo.splitlines()
            if "stablehlo.dot_general" in line
        )


@pytest.mark.parametrize("precision", [None, jax.lax.Precision.DEFAULT])
def test_attention_precision_passthrough(precision: jax.lax.PrecisionLike) -> None:
    x = jnp.ones((4, 2, 4), dtype=jnp.float32)
    hlo = (
        jax.jit(lambda z: stable_dot_product_attention(z, z, z, precision=precision))
        .lower(x)
        .as_text()
    )
    default_dots = [
        line
        for line in hlo.splitlines()
        if "stablehlo.dot_general" in line
        and "xf32>" in line.split("->")[0]
        and "precision = [DEFAULT, DEFAULT]" in line
    ]
    assert bool(default_dots) == (precision is jax.lax.Precision.DEFAULT)


@pytest.mark.requires_x64
@pytest.mark.parametrize(
    ("axis", "sparse_axis"),
    [(-1, None), (-1, 0), (1, None)],
)
def test_centered_softmax_custom_laplacian_oracle_and_vjp(
    axis: int, sparse_axis: int | None
) -> None:
    x = jax.random.normal(jax.random.key(303), (3, 4), dtype=jnp.float64)
    w = jax.random.normal(jax.random.key(304), (4, 5), dtype=jnp.float64)

    def fn(coords: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
        logits = jnp.sin(coords) @ weights
        return centered_softmax(logits, axis=axis)

    ref = brute_force_oracle(lambda y: fn(y, w), x)
    actual = jax.jit(
        lambda y: forward_laplacian(lambda z: fn(z, w))(
            make_laplacian_input(y, sparse_axis=sparse_axis)
        )
    )(x)
    _compare(actual, ref, 1e-11)

    def loss_custom(weights: jnp.ndarray) -> jnp.ndarray:
        res = forward_laplacian(lambda z: fn(z, weights))(
            make_laplacian_input(x, sparse_axis=sparse_axis)
        )
        return jnp.sum(res.x**2 + res.laplacian)

    def loss_oracle(weights: jnp.ndarray) -> jnp.ndarray:
        res = brute_force_oracle(lambda z: fn(z, weights), x)
        return jnp.sum(res.x**2 + res.laplacian)

    grad_custom = jax.grad(loss_custom)(w)
    grad_oracle = jax.grad(loss_oracle)(w)
    np.testing.assert_allclose(grad_custom, grad_oracle, rtol=1e-10, atol=1e-10)
