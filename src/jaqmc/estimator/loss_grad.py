# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

r"""Shared VMC loss and covariance-gradient helpers.

Provides :func:`loss_term`, :func:`direct_loss_term`, and :class:`LossGrad`
used by estimators and :class:`~jaqmc.workflow.stage.vmc.VMCWorkStage` to
compute VMC parameter gradients. For a Hermitian operator
:math:`\hat{\mathcal{O}}` with local value
:math:`\mathcal{O}_L = \hat{\mathcal{O}}\psi_\theta / \psi_\theta`,

.. math::

    \nabla_\theta \langle \hat{\mathcal{O}} \rangle
      = 2 \operatorname{Re} \left\langle
          (\nabla_\theta \log\psi_\theta)^*
          (\mathcal{O}_L - \langle \mathcal{O}_L \rangle)
      \right\rangle
      + \langle \nabla_\theta \hat{\mathcal{O}} \rangle,

where :math:`\langle \nabla_\theta \hat{\mathcal{O}} \rangle = 0` for
:math:`\theta`-independent operators. For a real-valued local objective
:math:`\mathcal{O}_L(x; \theta) \in \mathbb{R}` averaged over
:math:`|\psi_\theta|^2`, passing per-walker :math:`\nabla_\theta \mathcal{O}_L`
as ``direct_grad`` evaluates

.. math::

    \nabla_\theta \langle \mathcal{O}_L \rangle
      = 2 \left\langle
          (\operatorname{Re} \nabla_\theta \log\psi_\theta)
          (\mathcal{O}_L - \langle \mathcal{O}_L \rangle)
      \right\rangle
      + \langle \nabla_\theta \mathcal{O}_L \rangle.

Note:
    :class:`LossGrad` sums all per-walker :math:`\partial \mathcal{L} /
    \partial \log\psi` terms into one effective local Hamiltonian, clips
    and centers it once per step, and contracts the centered weights in a
    single batched :func:`jax.vjp` backward pass. As a consequence, averaging
    ``step_reduced`` outputs across multiple steps is not mathematically valid
    for covariance centering or nonlinear ``loss_fn`` penalties; multi-step
    gradient accumulation requires separate handling.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial, reduce
from typing import Any, Literal

import jax
import optax
from jax import numpy as jnp

from jaqmc.array_types import Params, PRNGKey
from jaqmc.data import BatchedData, Data
from jaqmc.estimator.base import Estimator, EstimatorStats
from jaqmc.utils import parallel_jax
from jaqmc.utils.array import match_first_axis_of
from jaqmc.utils.clip import clip_observable
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.wiring import runtime_dep
from jaqmc.wavefunction.base import NumericWavefunctionEvaluate

__all__ = ["LossGrad", "direct_loss_term", "loss_term"]

SRMode = Literal["fisher", "null_space"]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["loss", "dloss_dlogpsi", "direct_grad"],
    meta_fields=["sr_mode"],
)
@dataclass(frozen=True)
class _LossTerm:
    """Internal JAX pytree payload passed to :class:`LossGrad`."""

    loss: jnp.ndarray
    dloss_dlogpsi: jnp.ndarray | None = None
    direct_grad: Params | None = None
    sr_mode: SRMode = "fisher"


def loss_term(
    tag: str,
    local_val: jnp.ndarray,
    *,
    weight: float | None = 1.0,
    direct_grad: Params | None = None,
    loss_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
) -> dict[str, Any]:
    r"""Build per-walker auxiliary loss and gradient statistics for a loss term.

    Args:
        tag: Identifier for this loss term (reported under ``loss:{tag}``).
        local_val: Per-walker local observable values.
        weight: Multiplier applied to this term's loss and parameter gradient.
            ``0.0`` or ``None`` disables gradient computation for this term.
        direct_grad: Optional per-walker parameter gradient (scaled
            automatically by ``weight`` and ``loss_fn``'s derivative) added
            directly to the covariance term: :math:`\nabla_\theta
            \hat{\mathcal{O}}` for a :math:`\theta`-dependent Hermitian
            operator, or :math:`\nabla_\theta \mathcal{O}_L` for a real-valued
            local objective :math:`\mathcal{O}_L(x; \theta) \in \mathbb{R}`.
        loss_fn: Optional scalar function :math:`f(\langle \operatorname{Re}
            \mathcal{O}_L \rangle)` wrapping the batch expectation value.
            Because it averages across walkers, pass ``loss_fn`` from
            ``evaluate_batch`` rather than ``evaluate_single_walker``.

    Returns:
        Dictionary with an auxiliary ``aux:loss_term:{tag}`` payload consumed
        by :class:`LossGrad`, or an empty dict when ``weight`` is zero or
        ``None``.
    """
    if not weight:
        return {}
    real_local = jnp.real(local_val)
    if loss_fn is None:
        loss = weight * real_local
        grad_scale: float | jnp.ndarray = weight
    else:
        mean_local = parallel_jax.pnanmean(real_local)
        loss = jnp.where(jnp.isnan(real_local), jnp.nan, weight * loss_fn(mean_local))
        grad_scale = weight * jax.grad(loss_fn)(mean_local)

    scaled_direct = (
        jax.tree.map(lambda x: grad_scale * x, direct_grad)
        if direct_grad is not None
        else None
    )
    return {
        f"aux:loss_term:{tag}": _LossTerm(
            loss=loss,
            dloss_dlogpsi=grad_scale * local_val,
            direct_grad=scaled_direct,
        )
    }


def direct_loss_term(
    tag: str,
    loss: jnp.ndarray,
    grad: Params,
    *,
    weight: float | None = 1.0,
    sr_mode: SRMode = "fisher",
) -> dict[str, Any]:
    r"""Build a direct-gradient-only auxiliary loss-term entry for :class:`LossGrad`.

    Unlike :func:`loss_term`, this omits the score-function covariance term
    (:math:`\nabla_\theta \log\psi`), differentiating only at fixed walker
    positions (for example in orbital pretraining or
    :class:`~jaqmc.estimator.det_balance.DeterminantBalance`). Place the
    returned dictionary in
    :attr:`EstimatorStats.local <jaqmc.estimator.EstimatorStats.local>` for
    per-walker values or in
    :attr:`EstimatorStats.step_reduced <jaqmc.estimator.EstimatorStats.step_reduced>`
    for already-reduced batch values.

    Args:
        tag: Identifier for this loss term (reported under ``loss:{tag}``).
        loss: Loss value (per-walker or globally reduced).
        grad: Parameter gradient pytree (scaled automatically by ``weight``).
        weight: Multiplier applied to ``loss`` and ``grad``. ``0.0`` or
            ``None`` disables gradient computation for this term.
        sr_mode: How :class:`~jaqmc.optimizer.sr.SROptimizer` handles ``grad``.
            ``"fisher"`` (default) preconditions it through the robust SR
            operator; ``"null_space"`` projects it into the score null space
            scaled by the diagonal metric rather than amplifying it through
            the Fisher inverse.

    Returns:
        Dictionary with an auxiliary ``aux:loss_term:{tag}`` payload consumed
        by :class:`LossGrad`, or an empty dict when ``weight`` is zero or
        ``None``.
    """
    if not weight:
        return {}
    return {
        f"aux:loss_term:{tag}": _LossTerm(
            loss=weight * jnp.real(loss),
            direct_grad=jax.tree.map(lambda x: weight * x, grad),
            sr_mode=sr_mode,
        )
    }


def _extract_loss_terms(
    prev_stats: EstimatorStats,
) -> tuple[dict[str, _LossTerm], dict[str, _LossTerm]]:
    """Extract and validate ``aux:loss_term:*`` entries.

    Returns:
        Tuple ``(local_terms, reduced_terms)`` mapping tag names to
        :class:`_LossTerm` payloads.

    Raises:
        ValueError: If a tag appears in both ``local`` and ``step_reduced``, or
            if a ``step_reduced`` term carries a non-``None`` ``dloss_dlogpsi``.
    """
    local_terms: dict[str, _LossTerm] = {
        k.removeprefix("aux:loss_term:"): v
        for k, v in prev_stats.local.items()
        if k.startswith("aux:loss_term:")
    }
    reduced_terms: dict[str, _LossTerm] = {
        k.removeprefix("aux:loss_term:"): v
        for k, v in prev_stats.step_reduced.items()
        if k.startswith("aux:loss_term:")
    }
    if overlap := local_terms.keys() & reduced_terms.keys():
        raise ValueError(
            "Duplicate loss term tag(s) in both local and step_reduced: "
            f"{sorted(overlap)}."
        )
    for tag, term in reduced_terms.items():
        if term.dloss_dlogpsi is not None:
            raise ValueError(
                f"Loss term {tag!r} in step_reduced cannot carry per-walker "
                "dloss_dlogpsi; place loss_term(...) outputs in "
                "EstimatorStats.local."
            )
    return local_terms, reduced_terms


def _add_trees(*trees: Params | None) -> Params | None:
    present = [t for t in trees if t is not None]
    if not present:
        return None
    return present[0] if len(present) == 1 else optax.tree.add(*present)


def _collect_direct_grads(
    terms: Iterable[_LossTerm],
    *,
    separate_momentum: bool,
    keep: jnp.ndarray | None = None,
    n_valid: jnp.ndarray | None = None,
) -> tuple[Params | None, Params | None]:
    """Sum direct gradients by SR mode, optionally masking and reducing walkers.

    Returns:
        Tuple ``(fisher_grad, momentum_grad)`` of summed parameter-gradient
        pytrees (or ``None`` when no term contributes to that slot).
    """
    fisher: list[Params] = []
    momentum: list[Params] = []
    for term in terms:
        if term.direct_grad is None:
            continue
        if separate_momentum and term.sr_mode == "null_space":
            momentum.append(term.direct_grad)
        else:
            fisher.append(term.direct_grad)

    def _reduce(grads: list[Params]) -> Params | None:
        total = _add_trees(*grads)
        if total is None or keep is None:
            return total
        assert n_valid is not None
        # Only mask walkers by observable validity/clipping (keep); do not mask
        # NaNs in direct_grad itself so wavefunction gradient NaNs propagate.
        local_mean = jax.tree.map(
            lambda x: (
                jnp.sum(jnp.where(match_first_axis_of(keep, x), x, 0.0), axis=0)
                / n_valid
            ),
            total,
        )
        return parallel_jax.psum(local_mean)

    return _reduce(fisher), _reduce(momentum)


@configurable_dataclass
class LossGrad[DataT: Data](Estimator[DataT]):
    r"""Assemble :func:`loss_term` and :func:`direct_loss_term` entries.

    Reads ``aux:loss_term:*`` entries from ``prev_stats.local`` (per-walker)
    and ``prev_stats.step_reduced`` (already globally reduced). Sums all
    per-walker ``dloss_dlogpsi`` terms into one effective local Hamiltonian,
    clips and centers it over valid walkers, contracts the centered sensitivity
    vector with :math:`\nabla_\theta\log\psi` in a single batched
    :func:`jax.vjp` backward pass, reduces device-local contributions across
    walkers and devices, and adds any step-reduced losses and direct gradients.

    In ``mode="sr"``, direct gradients with ``sr_mode="null_space"`` are
    returned separately under ``momentum_grads`` so
    :class:`~jaqmc.optimizer.sr.SROptimizer` can project them into the score
    null space rather than amplifying their null-space components through
    the Fisher inverse. In ``mode="standard"``, they are folded into ``grads``.

    Args:
        wavefunction_precision: Wavefunction-defined precision mode passed to
            wavefunction evaluation. ``None`` inherits the wavefunction default.
        clip_method: Outlier clipping rule applied to the combined effective
            local Hamiltonian before gradient centering. ``"iqr"`` clips to
            :math:`[Q_1 - s \cdot \text{IQR},\; Q_3 + s \cdot \text{IQR}]`.
            ``"mad"`` clips to :math:`\mathrm{median}(x) \pm s \cdot
            \mathrm{median}(|x - \mathrm{median}(x)|)`. ``"none"`` disables
            clipping.
        clip_scale: Width multiplier for the selected clipping window.
            Smaller values clip more aggressively, which stabilises
            gradients but biases the estimator. Ignored when
            ``clip_method="none"``.
        mode: Gradient evaluation mode (runtime dep). ``"standard"`` contracts
            centered ``dloss_dlogpsi`` weights with :math:`\nabla_\theta\log\psi`
            via :func:`jax.vjp` and returns ``grads``. ``"sr"`` skips the VJP
            and returns centered per-walker ``dloss_dlogpsi`` weights for
            :class:`~jaqmc.optimizer.sr.SROptimizer` to contract with its
            score matrix.
        f_log_psi: Log-psi function to differentiate (runtime dep).
    """

    clip_method: Literal["iqr", "mad", "none"] = "mad"
    clip_scale: float = 5.0
    wavefunction_precision: str | None = None
    mode: Literal["standard", "sr"] = runtime_dep(default="standard")
    f_log_psi: NumericWavefunctionEvaluate[DataT] = runtime_dep()

    def _vjp_log_psi(
        self,
        params: Params,
        batched_data: BatchedData[DataT],
        dloss_dlogpsi: jnp.ndarray,
    ) -> Params:
        batch_log_psi = jax.vmap(
            partial(self.f_log_psi, precision=self.wavefunction_precision),
            in_axes=(None, batched_data.vmap_axis),
        )
        # Wrap params with pvary so grads inherit the correct (varying) sharding.
        # Without this, JAX assumes grads share params' non-varying sharding,
        # which confuses the compiler (known bug in JAX 0.8.1).
        log_psi, vjp_fn = jax.vjp(
            lambda p: batch_log_psi(p, batched_data.data),
            parallel_jax.pvary(params),
        )
        # JAX's complex VJP computes Re(cotangent * d(log_psi)), so conjugate
        # the weights to obtain Re(conj(grad log_psi) * weights).
        cotangent = jnp.conj(dloss_dlogpsi)
        if jnp.isrealobj(log_psi):
            cotangent = cotangent.real
        (local_grads,) = vjp_fn(cotangent.astype(log_psi.dtype))
        return local_grads

    def evaluate_batch(
        self,
        params: Params,
        batched_data: BatchedData[DataT],
        prev_stats: EstimatorStats,
        state: None,
        rngs: PRNGKey,
    ) -> tuple[EstimatorStats, None]:
        del rngs
        local_terms, reduced_terms = _extract_loss_terms(prev_stats)
        if not local_terms and not reduced_terms:
            return EstimatorStats(), state

        dloss_terms = [
            term.dloss_dlogpsi
            for term in local_terms.values()
            if term.dloss_dlogpsi is not None
        ]
        if dloss_terms:
            total_dloss = reduce(jnp.add, dloss_terms)
            clipped = clip_observable(
                total_dloss, self.clip_method, scale=self.clip_scale
            )
            valid = ~jnp.isnan(clipped)
            # In IEEE-754, NaN == NaN is False, so keep is False for both NaN
            # walkers and clipped outlier walkers.
            keep: jnp.ndarray | None = clipped == total_dloss
            n_valid: jnp.ndarray | None = parallel_jax.psum(jnp.sum(valid))
            # Two-pass centering: shifting by the initial mean cancels large
            # constant offsets (e.g. heavy-atom total energies) before
            # computing the residual mean, avoiding float32 ULP bias in
            # dloss_dlogpsi that would otherwise leak into E[grad log psi].
            shifted = clipped - parallel_jax.pnanmean(clipped)
            centered = shifted - parallel_jax.pnanmean(shifted)
            dloss_dlogpsi: jnp.ndarray | None = jnp.where(
                valid, 2.0 * centered / n_valid, 0.0
            )
        elif local_terms:
            valid = keep = ~jnp.isnan(
                reduce(jnp.add, (term.loss for term in local_terms.values()))
            )
            n_valid = parallel_jax.psum(jnp.sum(valid))
            dloss_dlogpsi = None
        else:
            keep = None
            n_valid = None
            dloss_dlogpsi = None

        local_grad, local_momentum = _collect_direct_grads(
            local_terms.values(),
            separate_momentum=self.mode == "sr",
            keep=keep,
            n_valid=n_valid,
        )
        reduced_grad, reduced_momentum = _collect_direct_grads(
            reduced_terms.values(),
            separate_momentum=self.mode == "sr",
        )
        vjp_grad = (
            parallel_jax.psum(self._vjp_log_psi(params, batched_data, dloss_dlogpsi))
            if self.mode != "sr" and dloss_dlogpsi is not None
            else None
        )
        grads = _add_trees(local_grad, reduced_grad, vjp_grad)
        if grads is None:
            grads = jax.tree.map(jnp.zeros_like, params)

        losses = {
            **{
                f"loss:{tag}": parallel_jax.pnanmean(term.loss)
                for tag, term in local_terms.items()
            },
            **{f"loss:{tag}": term.loss for tag, term in reduced_terms.items()},
        }
        out: dict[str, Any] = {
            **losses,
            "loss": reduce(jnp.add, losses.values()),
            "grads": grads,
        }
        if self.mode == "sr":
            out["dloss_dlogpsi"] = dloss_dlogpsi
            momentum_grads = _add_trees(local_momentum, reduced_momentum)
            if momentum_grads is not None:
                out["momentum_grads"] = momentum_grads
        return EstimatorStats(step_reduced=out), state

    def finalize_stats(
        self, batched_stats: Mapping[str, Any], state: None
    ) -> dict[str, Any]:
        del state
        return jax.tree.map(lambda x: jnp.mean(x, axis=0), dict(batched_stats))
