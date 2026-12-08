# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Copyright 2022 DeepMind Technologies Limited.

r"""Make kfac_jax be able to handle stochastic reconfiguration.

The KFAC algorithm itself is only applicable with real-valued outputs. But it
can be used to calculate the S matrix in stochastic reconfiguration method:

    S_{ij} = \langle
        \frac{\partial \log \psi^*}{\partial \theta_i}
        \frac{\partial \log \psi}{\partial \theta_j}
    \rangle

We only show the uncentered version for simplicity. After that, the parameters
($\theta$) will be updated following:

    \delta \theta = - Re[S]^{-1} Re[f]

where $f$ is the gradient of the loss function (total energy). The reason why we
are using $Re$ for $S$ and $f$ is that the parameter updates must be real. See
"Complex neural networks" paragraph of https://doi.org/10.1038/s41567-024-02566-1
[Nat. Phys. 20, 1476-1481 (2024)].

The above process is pretty much similar to the natural gradient decent (NGD).
In NGD, the gradients are pre-conditioned with the Fisher information matrix (FIM).
The first type of emperical FIM is defined as (following arXiv.2507.05127):

    \begin{aligned}
        F(\theta)=\frac{1}{N} \sum_n & (\mathrm{J}_{\theta} f_n)^{\top} \\
            & \mathbb{E}_{r(y \mid f_n)}[(-\nabla_{f_n} \log r(y \mid f_n)) \\
            & \quad(-\nabla_{f_n} \log r(y \mid f_n))^{\top}] \\
            & \mathrm{J}_{\theta} f_n
    \end{aligned}

After setting the entire $\mathbb{E}_{r(y \mid f_n)}[...]$ part as an constant and
setting $f_n$ as $\psi(x)$ (right) and $\psi^*(x)$ (left), the FIM will exactly become
the S matrix. It's easy to set the expectation part as an constant by using Gaussian
distribution (`register_normal_predictive_distribution` provided by kfac_jax). However,
setting $f_n$ as the complex wavefunction is a little bit tricky, as kfac_jax is written
for real-valued functions.

The key problem we need to solve is VJP for function with real inputs and complex
outputs. Reverse-mode autodiff (VJP) is used to calculate the Jacobian of outputs
$f$ with respect to the parameters of each layer. See `vjp_rc_with_aux` for details.

Setting the left one $f_n$ as $\psi^*(x)$ is handled in curvature_tags_and_blocks.py.
"""

from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any

import jax
import jax.extend as jex
import jax.numpy as jnp
from kfac_jax import BlockDiagonalCurvature
from kfac_jax._src import layers_and_loss_tags as tags
from kfac_jax._src import tag_graph_matcher as tgm
from kfac_jax._src.tracer import (
    LayerTagVjp,
    LayerVjpData,
    LossFunctionInputs,
    ProcessedJaxpr,
    cached_transformation,
)

jax_vjp = jax.vjp  # Native VJP for the real and imaginary components.


def tree_complex(re_tree, im_tree):
    return jax.tree.map(lambda re, im: re + 1j * im, re_tree, im_tree)


def vjp_rc_with_aux(fun: Callable, *primals, has_aux=True) -> tuple[Any, Callable, Any]:
    """Returns the VJP product for a function with real inputs and complex outputs.

    If you try `jax.vjp` with R->C functions and a complex vector, you will find JAX
    having real-valued outputs instead of complex-valued. This is understandable in the
    context of reverse-mode autodifferenciation, but is not what we want in mathematics.

    To fix this and get mathematically meaningful results, we need to split the real and
    imaginary part of the outputs and do VJP separately for them.
    """
    if not has_aux:
        raise NotImplementedError("kfac_jax only uses has_aux=True variant")

    def real_fun(*primals):
        val, aux = fun(*primals)
        return jax.tree.map(jnp.real, val), aux

    def imag_fun(*primals):
        val, aux = fun(*primals)
        return jax.tree.map(jnp.imag, val), aux

    vals_real, vjp_real_fun, aux = jax_vjp(real_fun, *primals, has_aux=True)
    if jnp.iscomplexobj(jax.tree.leaves(jax.eval_shape(fun, *primals))[0]):
        vals_imag, vjp_imag_fun, _ = jax_vjp(imag_fun, *primals, has_aux=True)

        def vjp_fun_rc(y):
            return tree_complex(vjp_real_fun(y), vjp_imag_fun(y))  # y is always real

        return tree_complex(vals_real, vals_imag), vjp_fun_rc, aux
    else:
        return vals_real, vjp_real_fun, aux


class _OrderedVarMap:
    """Auxiliary values in deterministic first-appearance variable order."""

    def __init__(
        self, variables: Sequence[jex.core.Var], values: Iterable[Any]
    ) -> None:
        self._vars = tuple(variables)
        self._vals = tuple(values)
        self._indices = {variable: index for index, variable in enumerate(self._vars)}

    def __contains__(self, variable: jex.core.Var) -> bool:
        return variable in self._indices

    def __getitem__(self, variable: jex.core.Var) -> Any:
        return self._vals[self._indices[variable]]

    def get(self, variable: jex.core.Var) -> Any:
        return self[variable]


jax.tree_util.register_pytree_node(
    _OrderedVarMap,
    lambda mapping: (mapping._vals, mapping._vars),
    _OrderedVarMap,
)


def _evaluate_tagged_jaxpr(
    processed_jaxpr: ProcessedJaxpr,
    primal_func_args: Sequence[Any],
    aux: _OrderedVarMap | None = None,
) -> tuple[
    dict[jex.core.Var, Any],
    tuple[LossFunctionInputs, ...],
    tuple[LossFunctionInputs, ...],
]:
    """Evaluate up to the final loss tag, optionally perturbing layer variables.

    Returns:
        Variable values, loss parameter dependants, and all loss tag inputs.
    """
    env: dict[jex.core.Var, Any] = {}
    read = partial(tgm.read_env, env)

    def write(variables: list[jex.core.Var], values: list[Any]) -> None:
        tgm.write_env(env, variables, values)
        if aux is not None:
            for variable in variables:
                if not isinstance(variable, jex.core.Literal) and variable in aux:
                    env[variable] = env[variable] + aux[variable]

    write(processed_jaxpr.jaxpr.invars, jax.tree.leaves(primal_func_args))
    write(processed_jaxpr.jaxpr.constvars, processed_jaxpr.consts)
    dependants: list[LossFunctionInputs] = []
    inputs_values: list[LossFunctionInputs] = []
    for eqn in processed_jaxpr.jaxpr.eqns:
        inputs = read(eqn.invars)
        if isinstance(eqn.primitive, tags.LossTag):
            inputs_values.append(tuple(inputs))
            if aux is not None:
                loss = tags.loss_eqn_construct_loss(eqn, *inputs)
                dependants.append(loss.parameter_dependants)
            if len(inputs_values) == len(processed_jaxpr.loss_tags):
                break
        else:
            write(eqn.outvars, tgm.eval_jaxpr_eqn(eqn, inputs))
    assert len(inputs_values) == len(processed_jaxpr.loss_tags)
    return env, tuple(dependants), tuple(inputs_values)


def patched_layer_tag_vjp(
    processed_jaxpr: ProcessedJaxpr, primal_func_args: Sequence[Any]
) -> LayerTagVjp:
    """Compute layer primals and tangents with stable real-to-complex VJP tracing.

    Adapted from kfac-jax 0.0.8's layer-tag VJP. Auxiliary variables retain their
    first appearance order instead of inheriting process-specific heap order.

    Args:
        processed_jaxpr: The processed model Jaxpr, including at least one loss tag.
        primal_func_args: Function arguments at which to evaluate the VJP.

    Returns:
        The computed ``losses`` and ``vjp_func`` pair.
    """
    layer_tag_invars = jax.tree.leaves(
        [tag.invars for tag in processed_jaxpr.layer_tags]
    )
    layer_tag_invars = list(
        dict.fromkeys(
            variable
            for variable in layer_tag_invars
            if not isinstance(variable, jex.core.Literal)
        )
    )

    def forward_aux(
        aux: _OrderedVarMap,
    ) -> tuple[tuple[LossFunctionInputs, ...], tuple[LossFunctionInputs, ...]]:
        _, dependants, inputs = _evaluate_tagged_jaxpr(
            processed_jaxpr, primal_func_args, aux
        )
        return dependants, inputs

    env, _, _ = _evaluate_tagged_jaxpr(processed_jaxpr, primal_func_args)
    layer_input_values = tuple(tgm.read_env(env, layer_tag_invars))
    primals_dict = dict(zip(layer_tag_invars, layer_input_values, strict=True))
    primals_dict.update(
        zip(
            processed_jaxpr.jaxpr.invars, jax.tree.leaves(primal_func_args), strict=True
        )
    )
    aux_dict = _OrderedVarMap(
        layer_tag_invars, jax.tree.map(jnp.zeros_like, layer_input_values)
    )
    _, aux_vjp, losses_inputs = vjp_rc_with_aux(forward_aux, aux_dict, has_aux=True)
    losses = tuple(
        tags.loss_eqn_construct_loss(tag, *inputs)
        for tag, inputs in zip(processed_jaxpr.loss_tags, losses_inputs, strict=True)
    )

    def vjp_func(
        tangents: tuple[LossFunctionInputs, ...],
    ) -> tuple[LayerVjpData[jax.Array], ...]:
        (tangents_dict,) = aux_vjp(tangents)
        read_primals = partial(tgm.read_env, primals_dict)
        read_tangents = partial(tgm.read_env, tangents_dict)
        layers = []
        for tag in processed_jaxpr.layer_tags:
            variables = tags.layer_eqn_data(tag)
            # Shared or literal inputs do not have valid layer-local tangents.
            tangent_variables = tags.LayerData(
                inputs=(), outputs=variables.outputs, params=variables.params
            )
            layers.append(
                LayerVjpData(
                    primals=jax.tree.map(
                        lambda variable: read_primals([variable])[0], variables
                    ),
                    tangents=jax.tree.map(
                        lambda variable: read_tangents([variable])[0], tangent_variables
                    ),
                )
            )
        return tuple(layers)

    return losses, vjp_func


def patch_block_diagonal_curvature(estimator: BlockDiagonalCurvature):
    # use VJP transformation from our patched version
    estimator._vjp, estimator._jaxpr_extractor = cached_transformation(
        func=estimator.func,  # type: ignore[arg-type]
        transformation=patched_layer_tag_vjp,
        params_index=0,
        auto_register_tags=True,
        allow_left_out_params=False,
        raise_error_on_diff_jaxpr=True,
        **estimator._auto_register_kwargs,
    )


class PatchedBlockDiagonalCurvature(BlockDiagonalCurvature):
    """Block diagonal curvature estimator class with R->C VJP support."""

    def __init__(self, func, *args, **kwargs):
        super().__init__(func, *args, **kwargs)
        patch_block_diagonal_curvature(self)
