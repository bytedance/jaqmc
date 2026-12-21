# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

r"""Determinant balancing estimator and regularization penalty.

Prevents determinant collapse when training multi-determinant wavefunctions
by penalizing unequal determinant magnitudes
(Foster et al., `Nat. Commun. 17, 9976 (2026) <https://doi.org/10.1038/s41467-026-76604-2>`_):

.. math::

    \text{det\_balance}(\mathbf{x})
        = -\frac{1}{D}\sum_{d=1}^{D} \left(\log \pi_d + \log D\right)
        = D_{\mathrm{KL}}(\mathrm{Uniform}(D) \parallel \pi) \ge 0,
    \qquad
    \log \pi_d = \log|\det M_d| - \operatorname{logsumexp}_{d'}(\log|\det M_{d'}|).

While the penalty is active, the unnormalized sum
:math:`D\,\langle\text{det\_balance}(\mathbf{x})\rangle` is scaled by
:math:`\lambda_{\text{det}}` so each dying determinant receives an :math:`O(1)`
restoring gradient regardless of :math:`D`. Once training reaches ``min_steps``
and the batch-mean ``det_balance`` drops at or below ``tolerance``, the penalty
permanently latches off so late-stage optimization converges to the unpenalized
variational energy minimum.

.. seealso:: :doc:`/guide/estimators/det-balance` for background on determinant
   collapse, orbital initialization, and penalty configuration.
"""

from functools import partial
from typing import Any, TypedDict

import jax
from jax import numpy as jnp

from jaqmc import citations
from jaqmc.array_types import Params, PRNGKey
from jaqmc.data import BatchedData, Data
from jaqmc.estimator.base import Estimator, EstimatorStats, mean_reduce
from jaqmc.estimator.loss_grad import direct_loss_term
from jaqmc.utils import parallel_jax
from jaqmc.utils.chunked_vmap import chunked_vmap
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.wiring import runtime_dep
from jaqmc.wavefunction.base import WavefunctionEvaluate

__all__ = ["DeterminantBalance", "DeterminantBalanceState"]


class DeterminantBalanceState(TypedDict):
    """State for :class:`DeterminantBalance` one-way penalty release."""

    step: jnp.ndarray
    active: jnp.ndarray


@configurable_dataclass
class DeterminantBalance[DataT: Data](Estimator[DataT]):
    r"""Estimator and direct-gradient penalty for determinant balancing.

    Evaluates ``abs_logdets`` from the wavefunction output and computes the
    per-determinant KL divergence from a uniform determinant distribution:

    .. math::

        \text{det\_balance}(\mathbf{x})
            = -\frac{1}{D}\sum_{d=1}^{D} \left(
                \operatorname{log\_softmax}(\ell)_d + \log D
              \right) \ge 0,

    where :math:`\ell_d = \log|\det M_d(\mathbf{x})|`. When ``loss_weight`` is
    positive and :math:`D > 1`, differentiates the unnormalized sum
    :math:`D\,\text{det\_balance}(\mathbf{x})` via a single batched
    :func:`jax.vjp` pass over the walker batch without adding a score-function
    term to the local Hamiltonian. Once the VMC step count reaches
    ``min_steps`` and the batch-mean ``det_balance`` drops at or below
    ``tolerance``, the penalty permanently latches off (``loss:det_balance``
    becomes ``0.0``).

    Args:
        loss_weight: Regularization weight :math:`\lambda_{\text{det}}`
            applied to the unnormalized determinant balancing sum
            :math:`D\,\langle\text{det\_balance}\rangle`. Set to ``0.0`` to
            monitor ``det_balance`` without applying a gradient penalty.
        min_steps: Minimum number of VMC steps to keep the penalty active
            before checking ``tolerance`` for one-way release.
        tolerance: Per-determinant KL divergence threshold (in nats) at or
            below which the penalty permanently releases once
            ``step >= min_steps``. Set to ``0.0`` to keep the penalty active
            indefinitely.
        wavefunction_precision: Wavefunction-defined precision mode passed to
            wavefunction evaluation. ``None`` inherits the wavefunction default.
        vmap_chunk_size: Number of walkers to evaluate per ``vmap`` chunk.
        evaluate_fn: Structured wavefunction evaluation callable returning a
            mapping with ``"abs_logdets"`` (runtime dep).
    """

    loss_weight: float = 1e-3
    min_steps: int = 1000
    tolerance: float = 0.2
    wavefunction_precision: str | None = None
    vmap_chunk_size: int | None = None
    evaluate_fn: WavefunctionEvaluate[DataT, Any] = runtime_dep()

    @property
    def citations(self) -> set[citations.Citation]:
        if (self.loss_weight or 0.0) > 0:
            return {citations.orbformer}
        return set()

    def init(self, data: DataT, rngs: PRNGKey) -> DeterminantBalanceState:
        del data, rngs
        return {
            "step": jnp.array(0, dtype=jnp.int32),
            "active": jnp.array(True),
        }

    def _det_balance_single(self, params: Params, data: DataT) -> jnp.ndarray:
        out = self.evaluate_fn(params, data, precision=self.wavefunction_precision)
        abs_logdets = out["abs_logdets"]
        ndets = abs_logdets.shape[-1]
        all_finite = jnp.all(jnp.isfinite(abs_logdets), axis=-1, keepdims=True)
        safe_logdets = jnp.where(all_finite, abs_logdets, 0.0)
        log_pi = jax.nn.log_softmax(safe_logdets, axis=-1)
        val = -jnp.mean(log_pi + jnp.log(ndets), axis=-1)
        return jnp.where(jnp.squeeze(all_finite, axis=-1), val, jnp.nan)

    def evaluate_batch(
        self,
        params: Params,
        batched_data: BatchedData[DataT],
        prev_stats: EstimatorStats,
        state: DeterminantBalanceState,
        rngs: PRNGKey,
    ) -> tuple[EstimatorStats, DeterminantBalanceState]:
        del prev_stats, rngs
        example_out = jax.eval_shape(
            partial(self.evaluate_fn, precision=self.wavefunction_precision),
            params,
            batched_data.unbatched_example(),
        )
        ndets = example_out["abs_logdets"].shape[-1]
        if ndets <= 1:
            zeros = jnp.zeros(
                (batched_data.batch_size,),
                dtype=example_out["abs_logdets"].dtype,
            )
            return EstimatorStats(
                local={"det_balance": zeros},
                step_reduced=mean_reduce({"det_balance": zeros}),
            ), state

        batch_fn = chunked_vmap(
            self._det_balance_single,
            in_axes=(None, batched_data.vmap_axis),
            out_axes=0,
            chunk_size=self.vmap_chunk_size,
        )
        if not self.loss_weight:
            local_val = batch_fn(params, batched_data.data)
            return EstimatorStats(
                local={"det_balance": local_val},
                step_reduced=mean_reduce({"det_balance": local_val}),
            ), state

        # Rematerialize each chunk during reverse-mode AD so chunked_vmap's
        # lax.scan bounds backward-pass memory to O(vmap_chunk_size).
        active_batch_fn = (
            chunked_vmap(
                jax.checkpoint(self._det_balance_single),
                in_axes=(None, batched_data.vmap_axis),
                out_axes=0,
                chunk_size=self.vmap_chunk_size,
            )
            if self.vmap_chunk_size is not None
            and self.vmap_chunk_size < batched_data.batch_size
            else batch_fn
        )

        def _eval_active(
            _: None,
        ) -> tuple[
            jnp.ndarray, dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, Params
        ]:
            local_val, vjp_fn = jax.vjp(
                lambda p: active_batch_fn(p, batched_data.data),
                parallel_jax.pvary(params),
            )
            reduced = mean_reduce({"det_balance": local_val})
            mean_db = reduced["det_balance"]
            should_release = (
                (self.tolerance > 0.0)
                & (state["step"] >= self.min_steps)
                & (mean_db <= self.tolerance)
            )
            active_flag = ~should_release
            scale = jnp.where(
                active_flag,
                jnp.asarray(float(ndets), dtype=local_val.dtype),
                jnp.asarray(0.0, dtype=local_val.dtype),
            )
            valid = ~jnp.isnan(local_val)
            n_valid = parallel_jax.psum(jnp.sum(valid))
            cotangent = jnp.where(valid, scale / n_valid, 0.0)
            (direct_grad,) = vjp_fn(cotangent)
            direct_grad = parallel_jax.psum(direct_grad)
            return local_val, reduced, active_flag, scale * mean_db, direct_grad

        def _eval_inactive(
            _: None,
        ) -> tuple[
            jnp.ndarray, dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, Params
        ]:
            local_val = batch_fn(params, batched_data.data)
            reduced = mean_reduce({"det_balance": local_val})
            # Anchor literal False/zeros to replicated inputs so JAX 0.4.x
            # shard_map check_rep sees matching replication types across branches.
            active = state["active"]
            loss_val = jnp.where(
                active,
                reduced["det_balance"],
                jnp.zeros_like(reduced["det_balance"]),
            )
            zero_grad = jax.tree.map(
                lambda p: jnp.where(active, p, jnp.zeros_like(p)), params
            )
            return local_val, reduced, active, loss_val, zero_grad

        local_val, reduced, active_flag, loss_val, direct_grad = jax.lax.cond(
            state["active"], _eval_active, _eval_inactive, None
        )
        next_state: DeterminantBalanceState = {
            "step": state["step"] + 1,
            "active": active_flag,
        }

        return EstimatorStats(
            local={"det_balance": local_val},
            step_reduced={
                **reduced,
                **direct_loss_term(
                    "det_balance",
                    loss_val,
                    direct_grad,
                    weight=self.loss_weight,
                    sr_mode="null_space",
                ),
            },
        ), next_state
