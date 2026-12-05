# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared test helpers for estimator tests."""

from collections.abc import Mapping
from typing import Any

import jax

from jaqmc.array_types import Params, PRNGKey
from jaqmc.data import Data
from jaqmc.estimator.base import PerWalkerEstimator


def eval_single_walker[DataT: Data](
    estimator: PerWalkerEstimator[DataT],
    params: Params,
    data: DataT,
    *,
    prev_stats: Mapping[str, Any] | None = None,
    state: Any = None,
    rngs: PRNGKey | None = None,
) -> tuple[dict[str, Any], Any]:
    """Evaluate a per-walker estimator under ``jax.jit``."""
    prev = {} if prev_stats is None else prev_stats
    key = jax.random.key(0) if rngs is None else rngs
    return jax.jit(estimator.evaluate_single_walker)(params, data, prev, state, key)
