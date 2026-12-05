# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from typing import Protocol, TypedDict, runtime_checkable

from flax import linen as nn
from jax import numpy as jnp

from jaqmc.array_types import Params, PRNGKey
from jaqmc.data import Data
from jaqmc.utils.config import configurable_dataclass


@runtime_checkable
class WavefunctionInit[DataT: Data](Protocol):
    def __call__(self, data: DataT, rngs: PRNGKey) -> Params:
        """Initialize wavefunction parameters from one walker sample.

        Returns:
            A PyTree representing the initial wavefunction parameters.
        """


@runtime_checkable
class WavefunctionEvaluate[DataT: Data, OutputT](Protocol):
    def __call__(
        self, params: Params, data: DataT, *, precision: str | None = None
    ) -> OutputT:
        """Evaluate a wavefunction with explicit parameters.

        Args:
            params: Parameter PyTree to evaluate.
            data: One-walker input sample.
            precision: Wavefunction-specific evaluation mode. ``None`` inherits
                the configured default.

        Returns:
            Model output for this walker (scalar or structured output).
        """


type NumericWavefunctionEvaluate[DataT: Data] = WavefunctionEvaluate[DataT, jnp.ndarray]
"""Callable protocol for one-walker numeric wavefunction evaluation.

This alias specializes :class:`WavefunctionEvaluate` to scalar-array outputs,
which are typically log-amplitude values such as ``log|psi|``.
"""


@runtime_checkable
class SpinorWavefunctionEvaluate(Protocol):
    """Callable protocol for evaluating log-psi from local monopole spinors."""

    def __call__(
        self,
        params: Params,
        u: jnp.ndarray,
        v: jnp.ndarray,
        *,
        precision: str | None = None,
    ) -> jnp.ndarray:
        """Evaluate log-psi from spinor coordinates ``(u, v)``.

        Args:
            params: Parameter PyTree to evaluate.
            u: First spinor coordinate for every electron.
            v: Second spinor coordinate for every electron.
            precision: Wavefunction-specific evaluation mode. ``None`` inherits
                the configured default.

        Returns:
            Complex log-wavefunction value for this walker.
        """


@runtime_checkable
class WavefunctionLike[DataT: Data, OutputT](Protocol):
    """Minimal wavefunction interface required by framework components.

    App-level protocols can extend this with domain-specific methods such as
    ``logpsi``, ``phase_logpsi``, or ``orbitals``.
    """

    @property
    def init_params(self) -> WavefunctionInit[DataT]: ...

    @property
    def evaluate(self) -> WavefunctionEvaluate[DataT, OutputT]: ...


class Wavefunction[DataT: Data, OutputT](
    nn.Module, WavefunctionLike[DataT, OutputT], ABC
):
    """Base class for JaQMC wavefunctions.

    A ``Wavefunction`` is a Flax ``nn.Module`` with three complementary
    execution interfaces:

    - ``__call__(data)``: model definition for one walker (implemented by subclasses).
    - ``apply(params, data, ...)``: Flax runtime API that executes methods with explicit
      variables.
    - ``evaluate(params, data, *, precision=None)``: JaQMC wrapper over ``apply``
      that provides a stable typed contract for framework consumers.

    """

    def init_params(self, data: DataT, rngs: PRNGKey) -> Params:
        """Initialize parameters from one sample walker.

        JaQMC wrapper over :meth:`~flax.linen.Module.init` that provides a stable typed
        contract, following the signature of :class:`WavefunctionInit`.

        Returns:
            A PyTree containing the initialized wavefunction parameters.
        """
        return self.init(rngs, data)

    @abstractmethod
    def __call__(self, data: DataT) -> OutputT:
        """Define the forward pass for one walker.

        This method should be written in standard Flax style and does not take
        explicit parameters.
        """

    @nn.nowrap
    def evaluate(
        self, params: Params, data: DataT, *, precision: str | None = None
    ) -> OutputT:
        """Framework-level execution entrypoint.

        JaQMC wrapper over :meth:`~flax.linen.Module.apply` that provides a stable typed
        contract, following the signature of :class:`WavefunctionEvaluate`.

        Args:
            params: Parameter PyTree to evaluate.
            data: One-walker input sample.
            precision: Evaluation mode. ``None`` inherits the configured default.
                Wavefunctions without configurable precision reject explicit modes.

        Returns:
            The wavefunction output for the provided parameters and data.

        Raises:
            ValueError: If an explicit precision mode is requested.
        """
        if precision is not None:
            raise ValueError(
                f"{type(self).__name__} does not support precision mode {precision!r}."
            )
        return self.apply(params, data)  # type: ignore[arg-type, return-value]

    @classmethod
    def __init_subclass__(cls):
        """Auto-register subclass for config serialization.

        Wavefunction subclasses do not need ``@configurable_dataclass``:
        this hook marks Flax internal fields as ``exclude`` and applies the
        standard serialization settings.
        """
        super().__init_subclass__(cls)
        cls.__dataclass_fields__["parent"].metadata = {
            "exclude": True,
            "validation_alias": "",
        }
        cls.__dataclass_fields__["name"].metadata = {
            "exclude": True,
            "validation_alias": "",
        }
        configurable_dataclass(cls)


class LogPsiWFOutput(TypedDict):
    """Minimal structured wavefunction output containing ``logpsi``."""

    logpsi: jnp.ndarray
    "Log wavefunction value or log amplitude for one walker."


class ComplexWFOutput(LogPsiWFOutput, TypedDict):
    """Structured output for complex-valued wavefunctions."""


class RealWFOutput(LogPsiWFOutput, TypedDict):
    """Structured output for real-valued wavefunctions."""

    sign_logpsi: jnp.ndarray
    "Sign of the wavefunction value for one walker."
