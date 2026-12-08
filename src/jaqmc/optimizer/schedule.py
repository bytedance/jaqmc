# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from jax import numpy as jnp

from jaqmc.utils.config import configurable_dataclass


@configurable_dataclass
class Standard:
    r"""Standard learning rate schedule.

    For :math:`\text{warmup} > 0`:

    .. math::
        \text{lr}(t) = \text{rate} \cdot \min\!\left(1,\;
            \frac{t}{\text{warmup}}\right) \cdot \left(
            \frac{1}{1+t/\text{delay}}\right
        )^\text{decay}

    When ``warmup <= 0`` (including the default ``0``), the warmup factor is
    omitted (multiplier ``1``).

    Args:
        rate: Initial learning rate.
        delay: Delay in steps before decay starts.
        decay: Decay rate exponent.
        warmup: Linear warmup period in steps; 0 disables warmup.
    """

    rate: float = 0.05
    delay: float = 2000
    decay: float = 1
    warmup: float = 0

    def __call__(self, t: int | jnp.ndarray) -> float | jnp.ndarray:
        lr = self.rate * (1.0 / (1.0 + (t / self.delay))) ** self.decay
        if self.warmup > 0:
            lr = lr * jnp.minimum(1.0, t / self.warmup)
        return lr


@configurable_dataclass
class Constant:
    """Constant schedule.

    Args:
        rate: The constant rate.
    """

    rate: float = 0.05

    def __call__(self, t):
        return self.rate
