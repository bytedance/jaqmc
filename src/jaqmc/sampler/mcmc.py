# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax
from jax import lax
from jax import numpy as jnp

from jaqmc.array_types import PRNGKey, PyTree
from jaqmc.utils import parallel_jax
from jaqmc.utils.array import match_first_axis_of
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.wiring import runtime_dep

from .base import BatchLogProb, SamplerLike

__all__ = ["MCMCSampler"]  # Keep it as the "default export"
__all__ += ["MCMCState", "SamplingProposal"]


@runtime_checkable
class SamplingProposal[StateT: PyTree](Protocol):
    def __call__(self, rngs: PRNGKey, x: StateT, stddev: float | jnp.ndarray) -> StateT:
        """Propose a new sample from the current state.

        Args:
            rngs: Random state.
            x: Current sample/state.
            stddev: Proposal width parameter.

        Returns:
            Proposed sample/state with the same structure as ``x``.

        Type Parameters:
            StateT: PyTree sample/state type preserved by the proposal.
        """


class MCMCState(NamedTuple):
    """State carried by the adaptive Metropolis-Hastings sampler.

    Attributes:
        stddev: Current proposal width.
        pmoves: Running mean acceptance rate over the current adaptation window.
        counter: Number of sampler steps accumulated in the current window.
    """

    stddev: jnp.ndarray
    pmoves: jnp.ndarray
    counter: jnp.ndarray


def gaussian_proposal(rngs: PRNGKey, x, stddev: float | jnp.ndarray):
    return jax.tree.map(lambda a: a + jax.random.normal(rngs, a.shape) * stddev, x)


@configurable_dataclass
class MCMCSampler(SamplerLike[MCMCState]):
    """Metropolis-Hastings MCMC sampler.

    Args:
        steps: Number of Metropolis-Hastings updates per sample draw.
            Controls decorrelation between consecutive samples. Also
            determines the granularity of burn-in (see
            ``WorkStageConfig.burn_in``).
        initial_width: Initial width (stddev) of the Gaussian proposal.
        adapt_frequency: Frequency of adaptive width updates.
        pmove_range: Target range for acceptance rate.
        wavefunction_precision: Wavefunction-defined precision mode passed to
            wavefunction evaluation. ``None`` inherits the wavefunction default.
        sampling_proposal: Proposal function for MCMC moves.
    """

    steps: int = 10
    initial_width: float = 0.1
    adapt_frequency: int = 20
    pmove_range: tuple[float, float] = (0.5, 0.55)
    wavefunction_precision: str | None = None
    sampling_proposal: SamplingProposal = runtime_dep(default=gaussian_proposal)

    def init(self, data, rngs):
        """Initialize adaptive Metropolis-Hastings sampler state.

        Args:
            data: Current sample data. Not used.
            rngs: Random key. Not used.

        Returns:
            Initial :class:`MCMCState` containing proposal width, acceptance
            history, and adaptation counter.
        """
        del data, rngs
        return MCMCState(
            stddev=jnp.array(self.initial_width),
            pmoves=jnp.array(0.0),
            counter=jnp.array(0),
        )

    def _mh_update[StateT: PyTree](
        self,
        batch_log_prob: BatchLogProb,
        x1: StateT,
        rngs: PRNGKey,
        log_prob_1: jnp.ndarray,
        num_accepts: jnp.ndarray,
        *,
        stddev: float | jnp.ndarray = 0.02,
    ) -> tuple[StateT, PRNGKey, jnp.ndarray, jnp.ndarray]:
        """Performs one Metropolis-Hastings step using an all-electron move.

        Args:
            batch_log_prob: Function to sample returning the log probability.
            x1: Initial MCMC configurations.
            rngs: Random state.
            log_prob_1: Log probability of f evaluated at x1.
            num_accepts: Number of MH move proposals accepted.
            stddev: Width of Gaussian move proposal.

        Returns:
            (x, rngs, log_prob, num_accepts), where:
            - x: Updated MCMC configurations.
            - rngs: Random state.
            - log_prob: Log probability of wf evaluated at x.
            - num_accepts: Update running total of number of accepted MH moves.

        Type Parameters:
            StateT: PyTree state/data type for the proposed and accepted samples.
        """
        rng_new, rng_sample, rng_cond = jax.random.split(rngs, 3)
        x2 = self.sampling_proposal(rng_sample, x1, stddev)
        log_prob_2 = batch_log_prob(x2).real
        ratio = log_prob_2 - log_prob_1

        rnd = jnp.log(jax.random.uniform(rng_cond, shape=log_prob_1.shape))
        cond = ratio > rnd
        x_new = jax.tree.map(
            lambda x1, x2: jnp.where(match_first_axis_of(cond, x1), x2, x1), x1, x2
        )
        log_prob_new = jnp.where(cond, log_prob_2, log_prob_1)
        num_accepts += jnp.sum(cond)
        return x_new, rng_new, log_prob_new, num_accepts

    def step[StateT: PyTree](
        self,
        batch_log_prob: BatchLogProb,
        data: StateT,
        state: MCMCState,
        rngs: PRNGKey,
    ) -> tuple[StateT, dict[str, Any], MCMCState]:
        """Run multiple MH updates and adapt proposal width.

        Args:
            batch_log_prob: Log-probability function over a batch.
            data: Current MCMC configurations.
            state: Sampler state.
            rngs: Random state.

        Returns:
            Tuple of ``(data, stats, new_state)`` after one sampler step.

        Type Parameters:
            StateT: PyTree sample/state type threaded through the step.

        Raises:
            ValueError: If ``batch_log_prob(data)`` does not return shape
                ``(batch_size,)``.
        """
        if self.steps == 0:
            return data, {"pmove": jnp.array(0.0)}, state

        logprob = batch_log_prob(data).real
        if logprob.ndim != 1:
            raise ValueError(
                f"log_amplitude should return a scalar, got shape {logprob.shape[1:]}."
            )
        num_accepts = parallel_jax.pvary(jnp.array(0.0))
        data, _, _, num_accepts = lax.fori_loop(
            0,
            self.steps,
            lambda _, x: self._mh_update(batch_log_prob, *x, stddev=state.stddev),
            (data, rngs, logprob, num_accepts),
        )
        pmove = jnp.sum(num_accepts) / (self.steps * logprob.shape[0])
        pmove = parallel_jax.pmean(pmove)

        # Adaptive MCMC move width
        stddev, pmoves, counter = state
        counter = counter + 1
        mean_pmove = pmoves + (pmove - pmoves) / counter
        should_update = counter >= self.adapt_frequency
        p_min, p_max = self.pmove_range
        p_target = 0.5 * (p_min + p_max)
        scale = jnp.clip(4.0 ** (mean_pmove - p_target), 1.0 / 1.5, 1.5)
        stddev = jnp.where(
            should_update & ((mean_pmove < p_min) | (mean_pmove > p_max)),
            stddev * scale,
            stddev,
        )
        pmoves = jnp.where(
            should_update, jnp.array(0.0, dtype=pmoves.dtype), mean_pmove
        )
        counter = jnp.where(should_update, jnp.array(0, dtype=counter.dtype), counter)
        new_state = MCMCState(stddev=stddev, pmoves=pmoves, counter=counter)
        return data, {"pmove": pmove}, new_state
