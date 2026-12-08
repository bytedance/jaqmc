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

"""Shared test utilities for Forward Laplacian tests."""

import operator
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.laplacian import LapTuple, forward_laplacian, make_laplacian_input


def assert_allclose(actual, expected, rtol=1e-5, atol=1e-10):
    """Assert arrays share shape and are numerically close."""
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)
    assert actual_np.shape == expected_np.shape, (
        f"Shape mismatch:\n  actual:   {actual_np.shape}\n"
        f"  expected: {expected_np.shape}"
    )
    assert np.allclose(actual_np, expected_np, rtol=rtol, atol=atol), (
        f"Not close:\n  actual:   {actual_np}\n  expected: {expected_np}\n"
        f"  max diff: {np.max(np.abs(actual_np - expected_np))}"
    )


def assert_laptuple_allclose(actual, expected, rtol=1e-5, atol=1e-10):
    """Assert two LapTuples agree on value, dense Jacobian, and Laplacian."""
    assert_allclose(actual.x, expected.x, rtol=rtol, atol=atol)
    assert_allclose(
        actual.dense_jacobian, expected.dense_jacobian, rtol=rtol, atol=atol
    )
    assert_allclose(actual.laplacian, expected.laplacian, rtol=rtol, atol=atol)


def brute_force_oracle(
    fn: Callable, *args, expected_fn: Callable | None = None
) -> LapTuple:
    """Return the dense chain-rule oracle for ``fn(*args)``.

    Plain-array calls cover simple top-level auto-seeding. Dedicated public and
    PyTree tests own more complex seeding behavior. Once any argument is
    already a ``LapTuple``, remaining plain arrays are constants.
    """
    if expected_fn is None:
        expected_fn = fn
    oracle_args = args
    if not any(isinstance(arg, LapTuple) for arg in args):
        oracle_args = tuple(make_laplacian_input(args))

    tracked_args = [arg for arg in oracle_args if isinstance(arg, LapTuple)]
    basis_size = tracked_args[0].dense_jacobian.shape[0]
    for arg in tracked_args:
        assert arg.dense_jacobian.shape[0] == basis_size

    primals = tuple(arg.x if isinstance(arg, LapTuple) else arg for arg in oracle_args)
    tracked_indices = [
        i for i, arg in enumerate(oracle_args) if isinstance(arg, LapTuple)
    ]
    tracked_primals = tuple(primals[i] for i in tracked_indices)
    jacobian_tangents = tuple(oracle_args[i].dense_jacobian for i in tracked_indices)
    laplacian_tangents = tuple(oracle_args[i].laplacian for i in tracked_indices)

    def tracked_fn(*t_primals):
        full_args = list(primals)
        for i, val in zip(tracked_indices, t_primals, strict=True):
            full_args[i] = val
        return expected_fn(*full_args)

    expected_x, linear_laplacian = jax.jvp(
        tracked_fn, tracked_primals, laplacian_tangents
    )

    if any(
        jnp.iscomplexobj(leaf) for leaf in jax.tree.leaves(tracked_primals)
    ) and not all(jnp.iscomplexobj(leaf) for leaf in jax.tree.leaves(expected_x)):
        raise TypeError(
            "brute_force_oracle does not support real-valued outputs "
            "with complex-valued inputs; use a packed-real oracle or "
            "explicit contract assertions instead."
        )

    def directional_derivs(*tangents):
        def first_deriv(*p):
            return jax.jvp(tracked_fn, p, tangents)[1]

        return jax.jvp(first_deriv, tracked_primals, tangents)

    expected_jacobian, second_derivs = jax.vmap(directional_derivs)(*jacobian_tangents)
    hessian_laplacian = jax.tree.map(lambda d: jnp.sum(d, axis=0), second_derivs)
    expected_laplacian = jax.tree.map(operator.add, linear_laplacian, hessian_laplacian)
    return LapTuple(expected_x, expected_jacobian, expected_laplacian)


def check_sparse_jacobian(
    fn: Callable,
    *args,
    expected_jacobian: type,
    actual_result: LapTuple | None = None,
    rtol=1e-5,
    atol=1e-10,
    jit: bool = False,
) -> LapTuple:
    """Run ``forward_laplacian``, assert sparse Jacobian type, and oracle-check."""
    if actual_result is None:
        if jit:
            actual_result, expected = jax.jit(
                lambda *a: (forward_laplacian(fn)(*a), brute_force_oracle(fn, *a))
            )(*args)
            assert isinstance(actual_result.jacobian, expected_jacobian)
            assert_laptuple_allclose(actual_result, expected, rtol=rtol, atol=atol)
            return actual_result
        actual_result = forward_laplacian(fn)(*args)
    assert isinstance(actual_result.jacobian, expected_jacobian)
    check_with_brute_force(
        fn, *args, actual_result=actual_result, rtol=rtol, atol=atol, jit=jit
    )
    return actual_result


def check_with_brute_force(
    fn: Callable,
    *args,
    expected_fn: Callable | None = None,
    actual_result: LapTuple | None = None,
    rtol=1e-5,
    atol=1e-10,
    jit: bool = False,
):
    """Check ``forward_laplacian(fn)(*args)`` against the dense chain rule.

    Plain-array calls cover simple top-level auto-seeding. Dedicated public and
    PyTree tests own more complex seeding behavior. Once any argument is
    already a ``LapTuple``, remaining plain arrays are constants.

    When ``actual_result`` is provided, compare that precomputed result against
    the oracle instead of rerunning ``forward_laplacian``. Pass ``jit=True``
    for large multi-op functions (such as neural wavefunctions) where fusing
    the forward-Laplacian and oracle graphs into one XLA compilation avoids
    per-primitive overhead.

    Current limitations (use direct assertions instead):
    - nested PyTree container inputs with selectively seeded leaves
    - PyTree-structured outputs from a single ``forward_laplacian`` call
    - batched ``vmap`` / ``shard_map`` layouts that only expose ``.laplacian``
    """
    if actual_result is None:
        if jit:
            actual_result, expected = jax.jit(
                lambda *a: (
                    forward_laplacian(fn)(*a),
                    brute_force_oracle(fn, *a, expected_fn=expected_fn),
                )
            )(*args)
            assert_laptuple_allclose(actual_result, expected, rtol=rtol, atol=atol)
            return
        actual_result = forward_laplacian(fn)(*args)
    if jit:
        expected = jax.jit(
            lambda *a: brute_force_oracle(fn, *a, expected_fn=expected_fn)
        )(*args)
    else:
        expected = brute_force_oracle(fn, *args, expected_fn=expected_fn)
    assert_laptuple_allclose(actual_result, expected, rtol=rtol, atol=atol)
