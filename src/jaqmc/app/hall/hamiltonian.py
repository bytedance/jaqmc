# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Potential energy estimator for the Haldane sphere."""

from collections.abc import Mapping
from typing import Any

from jax import numpy as jnp

from jaqmc.array_types import Params, PRNGKey
from jaqmc.data import Data
from jaqmc.estimator.base import PerWalkerEstimator
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.wiring import runtime_dep


@configurable_dataclass
class SpherePotential(PerWalkerEstimator):
    r"""Potential energy on the Haldane sphere.

    Converts spherical coordinates to Cartesian and computes pairwise
    Coulomb repulsion from the chord distance.

    Args:
        interaction_strength: Overall Coulomb scaling factor (runtime dep).
        monopole_strength: :math:`Q = \text{flux}/2` (runtime dep).
        radius: Sphere radius (runtime dep).
    """

    interaction_strength: float = runtime_dep(default=1.0)
    monopole_strength: float = runtime_dep(default=1.0)
    radius: float = runtime_dep(default=1.0)

    def evaluate_single_walker(
        self,
        params: Params,
        data: Data,
        prev_walker_stats: Mapping[str, Any],
        state: None,
        rngs: PRNGKey,
    ) -> tuple[dict[str, Any], None]:
        del params, prev_walker_stats, rngs
        electrons = data["electrons"]
        theta, phi = electrons[..., 0], electrons[..., 1]

        # Convert to Cartesian on the unit sphere
        xyz = jnp.stack(
            [
                jnp.sin(theta) * jnp.cos(phi),
                jnp.sin(theta) * jnp.sin(phi),
                jnp.cos(theta),
            ],
            axis=-1,
        )
        i, j = jnp.triu_indices(xyz.shape[0], k=1)
        r_ee = jnp.linalg.norm(xyz[i] - xyz[j], axis=-1) * self.radius
        potential = jnp.sum(1 / r_ee)

        return {"energy:potential": potential * self.interaction_strength}, state
