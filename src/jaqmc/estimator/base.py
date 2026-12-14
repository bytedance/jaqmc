# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, fields
from functools import partial
from typing import Any, cast

import jax
from jax import numpy as jnp
from pydantic import Field, GetCoreSchemaHandler, SerializerFunctionWrapHandler
from pydantic_core import CoreSchema, core_schema

from jaqmc.array_types import Params, PRNGKey
from jaqmc.data import BatchedData, Data
from jaqmc.utils import parallel_jax
from jaqmc.utils.chunked_vmap import chunked_vmap
from jaqmc.utils.config import configurable_dataclass


@configurable_dataclass
class EstimatorCollection(Mapping):
    """Nested group of estimators that can be flattened for runtime use.

    The mapping view contains only estimators that are enabled (along with
    their enclosing groups). Workflows and parent collections configure which
    child fields expose a user-togglable ``enabled`` key via
    :func:`WithToggles`, can omit VMC ``loss_weight`` fields during evaluation
    via :func:`HideLoss`, and can toggle children programmatically via
    :meth:`set_enabled`.
    """

    def __post_init__(self) -> None:
        self._enabled: dict[str, bool] = {}
        for _ in self._items(enabled_only=False):
            pass

    def _items(
        self, enabled_only: bool = True, prefix: str = ""
    ) -> Iterator[tuple[str, "Estimator"]]:
        for f in fields(cast(Any, self)):
            if enabled_only and not getattr(self, "_enabled", {}).get(f.name, True):
                continue
            key = f"{prefix}.{f.name}" if prefix else f.name
            value = getattr(self, f.name)
            if isinstance(value, EstimatorCollection):
                yield from value._items(enabled_only, prefix=key)
            elif isinstance(value, Estimator):
                yield key, value
            else:
                raise TypeError(
                    f"{type(self).__name__}.{f.name} must be an "
                    f"Estimator or EstimatorCollection; got {type(value)}."
                )

    def set_enabled(self, **kwargs: bool) -> None:
        """Set the runtime enabled state for direct child estimators or subgroups.

        Raises:
            AttributeError: If any keyword does not match a field on this
                collection.
            ValueError: If any enabled state is not a boolean.
        """
        if unknown := set(kwargs) - {f.name for f in fields(cast(Any, self))}:
            raise AttributeError(
                f"{type(self).__name__} has no estimator field(s) {sorted(unknown)}."
            )
        if not all(isinstance(v, bool) for v in kwargs.values()):
            raise ValueError("Estimator enabled state must be a boolean.")
        if not hasattr(self, "_enabled"):
            self._enabled = {}
        self._enabled.update(kwargs)

    def is_enabled(self, key: str) -> bool:
        """Return whether the named estimator and its parent groups are enabled."""
        return key in self

    def __getitem__(self, key: str) -> "Estimator":
        return dict(self._items())[key]

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items())

    def __len__(self) -> int:
        return sum(1 for _ in self._items())


def _wrap_schema(
    validate: Any, serialize: Any, expected_fields: Iterable[str] = ()
) -> Any:
    class _Schema:
        @staticmethod
        def __get_pydantic_core_schema__(
            source_type: Any, handler: GetCoreSchemaHandler
        ) -> CoreSchema:
            if unknown := set(expected_fields) - {f.name for f in fields(source_type)}:
                raise ValueError(
                    f"{source_type.__name__} enabled keys {sorted(unknown)} "
                    "do not match any field."
                )
            return core_schema.no_info_wrap_validator_function(
                validate,
                handler(source_type),
                serialization=core_schema.wrap_serializer_function_ser_schema(
                    serialize, info_arg=False
                ),
            )

    f = Field(validate_default=True)
    f.metadata.append(_Schema)
    return f


def WithToggles(**enabled: bool) -> Any:
    """Configure user-togglable estimators on an :class:`EstimatorCollection` field.

    Use with :data:`typing.Annotated` on an :class:`EstimatorCollection` field
    to declare which child estimators or subgroups expose an inline ``enabled``
    boolean configuration key and what their default state is.

    Args:
        **enabled: Mapping from child estimator or subgroup field name to its
            default ``enabled`` boolean state.

    Returns:
        A Pydantic field annotation attaching the toggle schema.
    """

    def validate(raw: Any, nxt: Any) -> Any:
        overrides: dict[str, bool] = {}
        if isinstance(raw, dict):
            raw = dict(raw)
            for k in enabled.keys() & raw.keys():
                if isinstance(raw[k], dict) and "enabled" in raw[k]:
                    raw[k] = dict(raw[k])
                    overrides[k] = raw[k].pop("enabled")
        instance: EstimatorCollection = nxt(raw)
        instance.set_enabled(**(enabled | overrides))
        return instance

    def serialize(
        value: EstimatorCollection, nxt: SerializerFunctionWrapHandler
    ) -> Any:
        d = nxt(value)
        for k, default in enabled.items():
            d[k] = {"enabled": value._enabled.get(k, default), **d[k]}
        return d

    return _wrap_schema(validate, serialize, enabled)


def HideLoss() -> Any:
    """Omit and reject ``loss_weight`` fields on estimators in evaluation workflows.

    Use with :data:`typing.Annotated` on evaluation workflow estimator fields to
    disable VMC loss/penalty computation (``loss_weight=None`` at runtime), strip
    ``loss_weight`` from serialized configuration, and reject ``loss_weight``
    overrides.

    Returns:
        A Pydantic field annotation hiding ``loss_weight`` configuration.
    """

    def pop_loss_weight(d: Any) -> bool:
        if not isinstance(d, dict):
            return False
        popped = "loss_weight" in d
        d.pop("loss_weight", None)
        for v in d.values():
            popped |= pop_loss_weight(v)
        return popped

    def validate(raw: Any, nxt: Any) -> Any:
        if pop_loss_weight(raw):
            raise ValueError("Unexpected keyword argument 'loss_weight'")
        instance: EstimatorCollection = nxt(raw)
        for _, est in instance._items(enabled_only=False):
            est.loss_weight = None  # type: ignore[attr-defined]
        return instance

    def serialize(value: Any, nxt: SerializerFunctionWrapHandler) -> Any:
        d = nxt(value)
        pop_loss_weight(d)
        return d

    return _wrap_schema(validate, serialize)


def mean_reduce(
    walker_stats: Mapping[str, Any], include_variance: bool = True
) -> dict[str, Any]:
    """Reduce per-walker values to step-level mean (and variance).

    Computes the mean over walkers and across devices.  When
    ``include_variance`` is True, appends ``{key}_var`` entries with
    the mean of squared deviations from that mean.  Deviations are
    centered before squaring so the result stays accurate in float32
    when the walker values lie far from zero.

    Args:
        walker_stats: Per-walker values (leading walker dimension).
        include_variance: Whether to include ``_var`` keys.

    Returns:
        Step-level statistics (walker dimension consumed). Keys starting with
        ``"aux:"`` are skipped so estimators can pass auxiliary per-walker
        values to downstream estimators without reducing them.
    """
    walker_stats = {k: v for k, v in walker_stats.items() if not k.startswith("aux:")}
    stats = jax.tree.map(parallel_jax.pnanmean, walker_stats)
    if include_variance:
        var_stats = jax.tree.map(
            lambda x, mean_x: parallel_jax.pnanmean((x - mean_x) ** 2),
            walker_stats,
            stats,
        )
        stats.update({f"{k}_var": v for k, v in var_stats.items()})
    return stats


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["local", "step_reduced"],
    meta_fields=[],
)
@dataclass(frozen=True)
class EstimatorStats:
    """Outputs of an estimator for one step.

    Attributes:
        local: Per-walker values with a leading walker axis ``(B_local, ...)``.
            When passed to a downstream :class:`PerWalkerEstimator`, these
            values are vmapped over axis ``0``.
        step_reduced: Globally reduced values with the walker axis consumed
            ``(...)``. Written to writers and passed to
            :meth:`~Estimator.finalize_stats`. When passed to a downstream
            :class:`PerWalkerEstimator`, these values are broadcast across
            walkers (``vmap_axis=None``).
    """

    local: dict[str, Any] = field(default_factory=dict)
    step_reduced: dict[str, Any] = field(default_factory=dict)

    @property
    def vmap_axis(self) -> Any:
        """``in_axes`` spec for :func:`jax.vmap` over walkers."""
        return EstimatorStats(local=0, step_reduced=None)  # type: ignore[arg-type]


@configurable_dataclass
class Estimator[DataT: Data](ABC):
    """Abstract base class for estimators.

    An estimator computes an observable quantity through a lifecycle
    with two output paths:

    **Stats path** (per-step statistics → final values):

    1. **evaluate** (:meth:`evaluate_batch`) — compute per-walker values
       (``local``) and/or per-step statistics (``step_reduced``) returned in
       an :class:`EstimatorStats`. Most estimators inherit from
       :class:`PerWalkerEstimator`, which implements :meth:`evaluate_batch`
       by vmapping :meth:`~PerWalkerEstimator.evaluate_single_walker` over
       walkers and aggregating ``local`` into ``step_reduced`` via
       :meth:`~PerWalkerEstimator.reduce` (defaulting to ``mean_reduce``).
       Public ``step_reduced`` keys are written to disk at each step.

    2. **finalize_stats** — combine per-step statistics (with a leading
       step dimension) into final physical quantities.  This exists
       because some observables cannot be expressed as a single
       expectation — they require ratios, products, or other nonlinear
       combinations of step-level averages (e.g. overlap, polarization,
       energy gradients).

    **State path** (accumulated state → final values):

    3. **finalize_state** — extract final observables from accumulated
       estimator state.  Used by estimators that accumulate results
       directly in state (e.g. histograms) rather than through per-step
       statistics.  Called only during evaluation digest, never inside
       JIT.

    Subclass and override only the methods you need. Most estimators should
    inherit from :class:`PerWalkerEstimator`, which batches single-walker
    :meth:`~PerWalkerEstimator.evaluate_single_walker` implementations
    automatically. Inherit directly from this class when the estimator owns
    full-batch logic through :meth:`evaluate_batch`.

    Runtime dependencies should be declared as
    :func:`~jaqmc.utils.wiring.runtime_dep` fields.
    They can be provided in two ways:

    1. **Programmatic**: pass directly in the constructor::

        estimator = EuclideanKinetic(f_log_psi=wf.evaluate)

    2. **Config-driven**: use ``wire(estimator, **context)``::

        wire(estimator, f_log_psi=wf.evaluate)

    Subclasses that need to compute derived state from runtime deps
    should do so in :meth:`init`.

    Type Parameters:
        DataT: Concrete one-walker ``Data`` subtype consumed by this estimator.
    """

    def init(self, data: DataT, rngs: PRNGKey) -> Any:
        """Initialize estimator state from an example data point.

        Called once before the first ``evaluate_batch`` call.

        Returns:
            State to thread through evaluation calls, or ``None``
            if no state is needed.
        """
        return None

    @abstractmethod
    def evaluate_batch(
        self,
        params: Params,
        batched_data: BatchedData[DataT],
        prev_stats: EstimatorStats,
        state: Any,
        rngs: PRNGKey,
    ) -> tuple[EstimatorStats, Any]:
        """Compute per-walker and/or step-reduced outputs over a batch of walkers.

        Subclasses must implement this method. Override it directly for
        estimators that own full-batch logic (e.g. histogram aggregation,
        batched VJP gradients), or inherit from
        :class:`~jaqmc.estimator.PerWalkerEstimator` for the common pattern
        where ``evaluate_single_walker`` is vmapped over walkers and reduced
        via :meth:`~jaqmc.estimator.PerWalkerEstimator.reduce`.

        Args:
            params: Wavefunction parameters.
            batched_data: Batched sampled data.
            prev_stats: Outputs produced by earlier estimators in the pipeline
                (``local`` has a leading walker axis; ``step_reduced`` has the
                walker axis consumed).
            state: Estimator state.
            rngs: Random state.

        Returns:
            A tuple ``(stats, state)`` where ``stats`` is an
            :class:`~jaqmc.estimator.EstimatorStats` instance.
        """

    def finalize_stats(
        self, batched_stats: Mapping[str, Any], state: Any
    ) -> dict[str, Any]:
        """Combine per-step statistics into final physical quantities.

        Receives this estimator's public ``step_reduced`` output accumulated
        over multiple steps, with a leading step dimension on every value.
        Produces the final observable values.

        Override this when the observable requires nonlinear
        combinations of step-level averages (ratios, products, etc.).
        The default simply averages over steps.

        Args:
            batched_stats: This estimator's public ``step_reduced`` output
                stacked over steps (values have a leading step dimension).
            state: Estimator state.

        Returns:
            Final observable values (step dimension consumed).
        """
        return jax.tree.map(lambda x: jnp.nanmean(x, axis=0), batched_stats)

    def finalize_state(self, state: Any, *, n_steps: int) -> dict[str, Any]:
        """Extract final observables from accumulated estimator state.

        Override this for estimators that accumulate results directly
        in state rather than through per-step statistics (e.g. histogram
        estimators).  Called only during evaluation digest, never inside
        JIT.

        Args:
            state: Estimator state after all evaluation steps.
            n_steps: Total number of evaluation steps completed.

        Returns:
            Final observable values derived from state.
        """
        return {}


@configurable_dataclass
class PerWalkerEstimator[DataT: Data](Estimator[DataT], ABC):
    """Estimator whose ``evaluate_single_walker`` is batched over walkers by vmap.

    Args:
        vmap_chunk_size: Number of walkers to evaluate per vmap chunk. Set to
            ``None`` to evaluate the full batch at once.
    """

    vmap_chunk_size: int | None = None

    @abstractmethod
    def evaluate_single_walker(
        self,
        params: Params,
        data: DataT,
        prev_stats: EstimatorStats,
        state: Any,
        rngs: PRNGKey,
    ) -> tuple[dict[str, Any], Any]:
        """Compute per-walker values for a single walker.

        This is the main method to override when inheriting from
        :class:`PerWalkerEstimator`, which vmaps it over the walker dimension.

        Args:
            params: Wavefunction parameters.
            data: Data for a single walker.
            prev_stats: Outputs produced by earlier estimators in the pipeline
                (``prev_stats.local`` is sliced to the current walker;
                ``prev_stats.step_reduced`` is broadcast across walkers).
            state: Estimator state from ``init`` or previous step.
            rngs: Random state.

        Returns:
            A tuple ``(local_stats, state)`` where ``local_stats`` maps string
            keys to per-walker scalar or array values.
        """

    def reduce(self, local_stats: Mapping[str, Any]) -> dict[str, Any]:
        """Aggregate per-walker values into per-step statistics.

        Called once per step by :meth:`evaluate_batch` on the non-``"aux:"``
        outputs of :meth:`evaluate_single_walker`. The output becomes
        ``step_reduced`` and is what gets recorded by writers at each step.

        The default computes the mean (and variance) over walkers via
        ``mean_reduce``.

        Args:
            local_stats: This estimator's per-walker outputs with ``"aux:"``
                keys already excluded (values have a leading walker dimension).

        Returns:
            Step-level statistics (walker dimension consumed).
        """
        return mean_reduce(local_stats)

    def evaluate_batch(
        self,
        params: Params,
        batched_data: BatchedData[DataT],
        prev_stats: EstimatorStats,
        state: Any,
        rngs: PRNGKey,
    ) -> tuple[EstimatorStats, Any]:
        """Vmap ``evaluate_single_walker`` over walkers and reduce to step stats.

        Returns:
            A tuple ``(stats, state)`` where ``stats.local`` has a leading
            walker dimension and ``stats.step_reduced`` holds the output of
            :meth:`reduce`.
        """
        rngs = jax.random.split(rngs, batched_data.batch_size)
        local, state = chunked_vmap(
            self.evaluate_single_walker,
            in_axes=(None, batched_data.vmap_axis, prev_stats.vmap_axis, None, 0),
            out_axes=(0, None),
            chunk_size=self.vmap_chunk_size,
        )(params, batched_data.data, prev_stats, state, rngs)
        reduced = self.reduce(
            {k: v for k, v in local.items() if not k.startswith("aux:")}
        )
        return EstimatorStats(local=local, step_reduced=reduced), state


class EstimatorPipeline:
    """Chains named estimators into an evaluate → finalize pipeline.

    Each estimator runs in insertion order. Later estimators can read
    earlier estimators' per-walker and step-reduced values via ``prev_stats``.
    Keys prefixed with ``"aux:"`` are pipeline-internal: they are forwarded to
    downstream estimators in ``prev_stats`` but excluded from returned
    ``step_stats`` and :meth:`finalize_stats`. Key ownership is tracked so that
    :meth:`finalize_stats` dispatches each subset of statistics to the correct
    estimator.

    Args:
        estimators: Mapping from estimator name to :class:`Estimator` instances.
    """

    def __init__(
        self, estimators: EstimatorCollection | Mapping[str, Estimator]
    ) -> None:
        if not all(
            isinstance(estimator, Estimator) for estimator in estimators.values()
        ):
            raise TypeError("EstimatorPipeline accepts Estimator instances only.")
        self.estimators = dict(estimators.items())
        self._reduce_keys: dict[str, frozenset[str]] = {}

    def init(self, batched_data: BatchedData, rngs: PRNGKey) -> dict[str, Any]:
        """Initialize per-estimator state.

        Returns:
            ``{name: state}`` dict threaded through :meth:`evaluate`
            and :meth:`finalize_stats`.
        """
        data = batched_data.unbatched_example()
        return {
            name: estimator.init(data, sub_rngs)
            for (name, estimator), sub_rngs in zip(
                self.estimators.items(),
                jax.random.split(rngs, len(self.estimators)),
                strict=True,
            )
        }

    def evaluate(
        self,
        params: Params,
        batched_data: BatchedData,
        state: dict[str, Any],
        rngs: PRNGKey,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Compute step-reduced statistics for all estimators in the pipeline.

        Args:
            params: Wavefunction parameters.
            batched_data: Batched sampled data.
            state: Evaluator state.
            rngs: Random state.

        Returns:
            A tuple ``(step_stats, state)``, where ``step_stats`` is a flat
            dictionary merging each estimator's ``step_reduced`` output.
        """
        stats = EstimatorStats()
        for name, estimator in self.estimators.items():
            rngs, sub_rngs = jax.random.split(rngs)
            out, state[name] = estimator.evaluate_batch(
                params, batched_data, stats, state[name], sub_rngs
            )
            stats.local.update(out.local)
            stats.step_reduced.update(out.step_reduced)
            self._reduce_keys[name] = frozenset(
                k for k in out.step_reduced if not k.startswith("aux:")
            )
        step_stats = {
            k: v for k, v in stats.step_reduced.items() if not k.startswith("aux:")
        }
        return step_stats, state

    def finalize_stats(
        self, batched_stats: Mapping[str, Any], state: dict[str, Any]
    ) -> dict[str, Any]:
        """Finalize observables from per-step statistics.

        ``batched_stats`` must have a leading batch/step dimension on every
        value.  This method splits the result by key ownership and dispatches
        to each estimator's :meth:`~Estimator.finalize_stats`.

        In VMC, pass single-step stats with a batch dimension of 1
        (e.g. via ``tree.map(lambda x: x[None], step_stats)``).
        In evaluation, pass the stacked multi-step stats directly.

        Args:
            batched_stats: Flat statistics with a leading batch dimension.
            state: Evaluator state.

        Returns:
            Final values for the observables.

        Raises:
            RuntimeError: If :meth:`evaluate` was never called (key ownership
                is unknown).
        """
        if not self._reduce_keys:
            raise RuntimeError(
                "finalize_stats() called before evaluate(); key ownership is unknown."
            )
        final_stats: dict[str, Any] = {}
        for name, estimator in self.estimators.items():
            est_stats = {
                k: batched_stats[k]
                for k in self._reduce_keys[name]
                if k in batched_stats
            }
            final_stats.update(estimator.finalize_stats(est_stats, state[name]))
        return final_stats

    def digest(
        self,
        batched_stats: Mapping[str, Any],
        state: dict[str, Any],
        *,
        n_steps: int,
    ) -> dict[str, Any]:
        """Produce the full evaluation digest.

        Combines :meth:`finalize_stats` (from per-step statistics) with
        each estimator's :meth:`~Estimator.finalize_state` (from
        accumulated state).  Call this in evaluation digest, not inside
        JIT.

        Args:
            batched_stats: Flat statistics with a leading batch dimension.
            state: Evaluator state after all steps.
            n_steps: Total number of evaluation steps completed.

        Returns:
            Merged final values from both stats and state paths.
        """
        result = self.finalize_stats(batched_stats, state) if batched_stats else {}
        for name, estimator in self.estimators.items():
            result.update(estimator.finalize_state(state[name], n_steps=n_steps))
        return result
