# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaqmc.array_types import PyTree
from jaqmc.sampler.mcmc import MCMCSampler


def _flat_log_prob(data: PyTree) -> jax.Array:
    return jnp.zeros(data["electrons"].shape[0])


def _reject_all_log_prob(data: PyTree) -> jax.Array:
    at_origin = jnp.all(jnp.abs(data["electrons"]) < 1e-12, axis=(-2, -1))
    return jnp.where(at_origin, 0.0, -jnp.inf)


def _standard_normal_log_prob(data: PyTree) -> jax.Array:
    return -0.5 * jnp.sum(data["electrons"] ** 2, axis=(-2, -1))


def test_mh_samples_standard_normal():
    """Verify Metropolis-Hastings converges to the target stationary distribution."""
    sampler = MCMCSampler(steps=10, initial_width=0.5, adapt_frequency=20)
    data = {"electrons": jnp.full((512, 2, 3), 2.0)}
    rng = jax.random.key(0)
    rng, init_rng = jax.random.split(rng)
    state = sampler.init(data, init_rng)

    def body(carry, step_rng):
        d, s = carry
        d, stats, s = sampler.step(_standard_normal_log_prob, d, s, step_rng)
        return (d, s), stats["pmove"]

    keys = jax.random.split(rng, 30)
    (data, _), pmoves = jax.jit(lambda c, ks: jax.lax.scan(body, c, ks))(
        (data, state), keys
    )

    samples = np.asarray(data["electrons"])
    np.testing.assert_allclose(samples.mean(), 0.0, atol=0.1)
    np.testing.assert_allclose(samples.var(), 1.0, atol=0.15)
    assert 0.0 < float(pmoves[-1]) < 1.0


@pytest.mark.parametrize(
    ("log_prob", "expected_scale"),
    [
        (_flat_log_prob, 1.5),
        (_reject_all_log_prob, 1.0 / 1.5),
    ],
)
def test_width_adaptation_timing_and_clipping(log_prob, expected_scale):
    """Width stays fixed within a window and clips to [1/1.5, 1.5] at the boundary."""
    sampler = MCMCSampler(steps=1, initial_width=0.2, adapt_frequency=4)
    data = {"electrons": jnp.zeros((8, 2, 3))}
    rng = jax.random.key(0)
    state = sampler.init(data, rng)
    step_fn = jax.jit(lambda d, s, r: sampler.step(log_prob, d, s, r))

    for i in range(4):
        rng, step_rng = jax.random.split(rng)
        data, _, state = step_fn(data, state, step_rng)
        if i < 3:
            np.testing.assert_allclose(float(state.stddev), 0.2)

    np.testing.assert_allclose(float(state.stddev), 0.2 * expected_scale)


def test_width_adaptation_window_mean_deadband_and_proportionality():
    """Adaptation uses the window mean, respects the deadband, and scales with error."""
    data = {"electrons": jnp.zeros((8, 2, 3))}
    rng = jax.random.key(0)

    def run_sequence(log_probs, *, adapt_frequency):
        sampler = MCMCSampler(
            steps=1,
            initial_width=0.2,
            adapt_frequency=adapt_frequency,
            pmove_range=(0.45, 0.55),
        )
        d = data
        r = rng
        s = sampler.init(d, r)
        for lp in log_probs:
            r, step_rng = jax.random.split(r)
            d, _, s = sampler.step(lp, d, s, step_rng)
            # Keep walkers at origin so _reject_all_log_prob always has log_prob == 0
            d = data
        return float(s.stddev)

    # Mean pmove = 0.5 is inside (0.45, 0.55) -> no change
    deadband_width = run_sequence(
        [_flat_log_prob, _reject_all_log_prob], adapt_frequency=2
    )
    np.testing.assert_allclose(deadband_width, 0.2)

    # Mean pmove = 2/3 (small error) vs 1.0 (large error) -> proportional increase
    small_err_width = run_sequence(
        [_flat_log_prob, _flat_log_prob, _reject_all_log_prob], adapt_frequency=3
    )
    large_err_width = run_sequence(
        [_flat_log_prob, _flat_log_prob, _flat_log_prob], adapt_frequency=3
    )
    assert 0.2 < small_err_width < large_err_width
    np.testing.assert_allclose(large_err_width, 0.3)


@pytest.mark.parametrize("initial_width", [0.05, 5.0])
def test_width_adaptation_converges(initial_width):
    """Adaptive width drives pmove toward pmove_range from mismatched initial widths."""
    sampler = MCMCSampler(
        steps=10,
        initial_width=initial_width,
        adapt_frequency=5,
        pmove_range=(0.5, 0.55),
    )
    rng = jax.random.key(42)
    rng, init_rng, data_rng = jax.random.split(rng, 3)
    data = {"electrons": jax.random.normal(data_rng, (128, 2, 3))}
    state = sampler.init(data, init_rng)

    def body(carry, step_rng):
        d, s = carry
        d, stats, s = sampler.step(_standard_normal_log_prob, d, s, step_rng)
        return (d, s), stats["pmove"]

    keys = jax.random.split(rng, 60)
    _, pmoves = jax.jit(lambda c, ks: jax.lax.scan(body, c, ks))((data, state), keys)

    mean_final_pmove = float(jnp.mean(pmoves[-5:]))
    assert 0.45 <= mean_final_pmove <= 0.60


def test_adapt_frequency_handoff_to_smaller_window():
    """Lowering adapt_frequency below the current counter still triggers adaptation."""
    data = {"electrons": jnp.zeros((8, 2, 3))}
    rng = jax.random.key(0)
    sampler_a = MCMCSampler(steps=1, initial_width=0.2, adapt_frequency=10)
    state = sampler_a.init(data, rng)
    for step_rng in jax.random.split(rng, 5):
        data, _, state = sampler_a.step(_flat_log_prob, data, state, step_rng)

    sampler_b = MCMCSampler(steps=1, initial_width=0.9, adapt_frequency=3)
    _, _, state = sampler_b.step(_flat_log_prob, data, state, rng)
    np.testing.assert_allclose(float(state.stddev), 0.3)
