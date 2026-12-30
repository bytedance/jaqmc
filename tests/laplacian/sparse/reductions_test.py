# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Sparse reduction Jacobian behavior."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaqmc.laplacian import (
    LapTuple,
    Local1Jacobian,
    Local2Jacobian,
    OwnerRole,
    OwnerRoles,
    forward_laplacian,
    make_laplacian_input,
)
from tests.laplacian.helpers import check_sparse_jacobian
from tests.laplacian.input_fixtures import (
    make_local1_input,
    make_local2_input,
    sparse_local1_input,
    sparse_local2_input,
)


@pytest.mark.parametrize(
    ("fn", "make_seed", "expected_jacobian"),
    (
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(1, np.array([0, 1], dtype=np.int32)),
                output_shape=(4, 2, 3),
                input_shape=(2, 3),
                broadcast_blocks=True,
            ),
            Local1Jacobian,
            id="broadcast_local1_sum",
        ),
        pytest.param(
            lambda value: jnp.max(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(1, np.array([0, 1], dtype=np.int32)),
                output_shape=(4, 2, 3),
                input_shape=(2, 3),
                broadcast_blocks=True,
            ),
            Local1Jacobian,
            id="broadcast_local1_max",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(None, np.array([1], dtype=np.int32)),
            ),
            Local1Jacobian,
            id="constant_owner_sum",
        ),
        pytest.param(
            lambda value: jnp.max(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(None, np.array([1], dtype=np.int32)),
            ),
            Local1Jacobian,
            id="constant_owner_max",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(0, np.array([2, 2], dtype=np.int32)),
                output_shape=(2, 2),
                input_shape=(3, 2),
            ),
            Local1Jacobian,
            id="repeated_owner_sum",
        ),
        pytest.param(
            lambda value: jnp.max(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(0, np.array([2, 2], dtype=np.int32)),
                output_shape=(2, 2),
                input_shape=(3, 2),
            ),
            Local1Jacobian,
            id="repeated_owner_max",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=1),
            lambda: make_laplacian_input(
                jnp.arange(12.0, dtype=jnp.float32).reshape(4, 3),
                sparse_axis=0,
            ),
            Local1Jacobian,
            id="local1_non_owner_axis_sum",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=2),
            sparse_local2_input,
            Local2Jacobian,
            id="local2_feature_axis_sum",
        ),
        pytest.param(
            lambda value: jnp.max(value, axis=2),
            sparse_local2_input,
            Local2Jacobian,
            id="local2_feature_axis_max",
        ),
    ),
)
def test_sparse_reductions(fn, make_seed, expected_jacobian):
    seed = make_seed()
    check_sparse_jacobian(fn, seed, expected_jacobian=expected_jacobian)


@pytest.mark.parametrize(
    ("fn", "make_seed"),
    (
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(0, np.array([0, 2, 1], dtype=np.int32)),
                output_shape=(3, 4),
                input_shape=(4, 3),
            ),
            id="local1_unique_owners",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: sparse_local1_input(
                OwnerRole(0, np.array([0, 2, 0], dtype=np.int32)),
                output_shape=(3, 4),
                input_shape=(3, 2),
            ),
            id="local1_duplicate_owners",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=(0, 2)),
            lambda: sparse_local1_input(
                OwnerRole(0, np.array([1, 0, 2], dtype=np.int32)),
                output_shape=(3, 2, 4),
                input_shape=(3, 2),
            ),
            id="local1_owner_and_non_owner_axes",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=1),
            sparse_local2_input,
            id="local2_one_owner_axis",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=(0, 1)),
            sparse_local2_input,
            id="local2_both_owner_axes",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: sparse_local2_input(
                OwnerRoles(
                    OwnerRole(None, np.array([1], dtype=np.int32)),
                    OwnerRole(0, np.array([0, 2, 0], dtype=np.int32)),
                ),
                output_shape=(3, 3, 2),
                input_shape=(3, 2),
            ),
            id="local2_constant_and_duplicate_owner",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: make_local1_input(
                jnp.arange(12.0, dtype=jnp.float32).reshape(3, 4),
                blocks=jnp.arange(48.0, dtype=jnp.float32).reshape(1, 4, 3, 4),
                owners=OwnerRoles(OwnerRole(0, np.array([2, 0, 1], dtype=np.int32))),
                input_shape=(2, 3, 2),
                input_owner_axis=1,
            ),
            id="local1_nonzero_input_owner_axis",
        ),
        pytest.param(
            lambda value: jnp.sum(value, axis=0),
            lambda: make_local2_input(
                jnp.zeros((2, 0), dtype=jnp.float32),
                blocks=jnp.zeros((2, 2, 2, 0), dtype=jnp.float32),
                owners=OwnerRoles(
                    OwnerRole(0, np.array([0, 1], dtype=np.int32)),
                    OwnerRole(1, np.array([], dtype=np.int32)),
                ),
                input_shape=(3, 2),
            ),
            id="local2_with_empty_owner_axis",
        ),
    ),
)
def test_sparse_reduce_sum_dense_fallback(fn, make_seed):
    """Dense-fallback reduce_sum matches the dense reference."""
    seed = make_seed()
    check_sparse_jacobian(fn, seed, expected_jacobian=jnp.ndarray)


@pytest.mark.parametrize(
    "owner_values",
    (
        pytest.param(np.array([0, 2, 1], dtype=np.int32), id="unique_owners"),
        pytest.param(np.array([0, 2, 0], dtype=np.int32), id="duplicate_owners"),
    ),
)
def test_sparse_reduce_sum_dense_fallback_vjp(owner_values):
    """Reverse-mode AD through reduce_sum_to_dense matches the dense path."""
    seed = sparse_local1_input(
        OwnerRole(0, owner_values),
        output_shape=(3, 4),
        input_shape=(3, 2),
    )
    dense_seed = LapTuple(seed.x, seed.jacobian.to_dense(), seed.laplacian)
    weights = jnp.arange(24.0, dtype=jnp.float32).reshape(6, 4)

    def _loss(scale: jnp.ndarray, inp: LapTuple) -> jnp.ndarray:
        out = forward_laplacian(lambda v: jnp.sum(v * scale, axis=0))(inp)
        return jnp.sum(out.jacobian * weights) + jnp.sum(out.laplacian)

    scale = jnp.arange(1.0, 13.0, dtype=jnp.float32).reshape(3, 4)
    actual_grad = jax.grad(_loss)(scale, seed)
    expected_grad = jax.grad(_loss)(scale, dense_seed)
    np.testing.assert_allclose(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)
