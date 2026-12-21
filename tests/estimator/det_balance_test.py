# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for the determinant balancing estimator and penalty."""

import jax
import numpy as np
from jax import numpy as jnp

from jaqmc import citations
from jaqmc.data import BatchedData, Data
from jaqmc.estimator.base import EstimatorStats
from jaqmc.estimator.det_balance import DeterminantBalance
from jaqmc.estimator.loss_grad import LossGrad, loss_term


class _DummyData(Data):
    x: jnp.ndarray


def test_det_balance_values_and_analytic_gradients():
    """DeterminantBalance reports 1/D-normalized KL and unnormalized sum gradient."""
    batched = BatchedData(_DummyData(x=jnp.array([1.0, 2.0])), ["x"])
    ndets = 4

    def evaluate_fn(params, data, *, precision=None):
        del precision
        abs_logdets = params["ell"] * data.x
        return {
            "logpsi": jax.nn.logsumexp(abs_logdets),
            "sign_logpsi": jnp.array(1.0),
            "sign_logdets": jnp.array([1.0, -1.0, 1.0, -1.0]),
            "abs_logdets": abs_logdets,
        }

    # 1. Equal logdets -> det_balance == 0 and gradient == 0.
    est = DeterminantBalance(loss_weight=0.01, evaluate_fn=evaluate_fn)
    init_state = est.init(batched.unbatched_example(), jax.random.key(0))
    params_equal = {"ell": jnp.array([2.0, 2.0, 2.0, 2.0])}
    stats_eq, _ = est.evaluate_batch(
        params_equal, batched, EstimatorStats(), init_state, jax.random.key(0)
    )
    np.testing.assert_allclose(stats_eq.local["det_balance"], jnp.zeros(2), atol=1e-6)
    eq_term = stats_eq.step_reduced["aux:loss_term:det_balance"]
    assert eq_term.sr_mode == "null_space"
    np.testing.assert_allclose(eq_term.direct_grad["ell"], jnp.zeros(ndets), atol=1e-6)

    # 2. Unequal logdets -> det_balance is 1/D mean, loss/grad use unnormalized sum.
    params_unequal = {"ell": jnp.array([0.0, 1.0, 2.0, 5.0])}
    stats_un, _ = est.evaluate_batch(
        params_unequal, batched, EstimatorStats(), init_state, jax.random.key(0)
    )

    def expected_loss(p):
        ell = p["ell"][None, :] * batched.data.x[:, None]
        log_pi = jax.nn.log_softmax(ell, axis=-1)
        per_walker_sum = -jnp.sum(log_pi + jnp.log(ndets), axis=-1)
        return 0.01 * jnp.mean(per_walker_sum)

    expected_val, expected_grad = jax.value_and_grad(expected_loss)(params_unequal)
    un_term = stats_un.step_reduced["aux:loss_term:det_balance"]
    un_grad = un_term.direct_grad["ell"]
    np.testing.assert_allclose(
        0.01 * ndets * stats_un.step_reduced["det_balance"],
        expected_val,
        rtol=1e-6,
    )
    np.testing.assert_allclose(un_term.loss, expected_val, rtol=1e-6)
    np.testing.assert_allclose(un_grad, expected_grad["ell"], rtol=1e-6)
    # Dying determinant (index 0) gets negative loss gradient -> positive pull.
    assert un_grad[0] < 0.0
    # Dominant determinant (index 3) gets positive loss gradient -> negative push.
    assert un_grad[3] > 0.0

    # Chunked evaluation with jax.checkpoint matches unchunked values and grads.
    chunked_est = DeterminantBalance(
        loss_weight=0.01, vmap_chunk_size=1, evaluate_fn=evaluate_fn
    )
    stats_chunked, _ = chunked_est.evaluate_batch(
        params_unequal, batched, EstimatorStats(), init_state, jax.random.key(0)
    )
    chunked_term = stats_chunked.step_reduced["aux:loss_term:det_balance"]
    np.testing.assert_allclose(chunked_term.loss, expected_val, rtol=1e-6)
    np.testing.assert_allclose(
        chunked_term.direct_grad["ell"], expected_grad["ell"], rtol=1e-6
    )

    # 3. Duplicating determinants (D -> 2D) leaves det_balance invariant.
    def evaluate_fn_dup(params, data, *, precision=None):
        del precision
        ell_dup = jnp.concatenate([params["ell"], params["ell"]], axis=-1)
        abs_logdets = ell_dup * data.x
        return {
            "logpsi": jax.nn.logsumexp(abs_logdets),
            "abs_logdets": abs_logdets,
        }

    est_dup = DeterminantBalance(loss_weight=0.0, evaluate_fn=evaluate_fn_dup)
    stats_dup, _ = est_dup.evaluate_batch(
        params_unequal, batched, EstimatorStats(), init_state, jax.random.key(0)
    )
    np.testing.assert_allclose(
        stats_dup.local["det_balance"], stats_un.local["det_balance"], rtol=1e-6
    )

    # 4. Zero loss_weight logs the diagnostic without emitting loss/grad.
    monitor = DeterminantBalance(loss_weight=0.0, evaluate_fn=evaluate_fn)
    stats_zero, _ = monitor.evaluate_batch(
        params_unequal, batched, EstimatorStats(), init_state, jax.random.key(0)
    )
    assert set(stats_zero.local.keys()) == {"det_balance"}
    assert set(stats_zero.step_reduced.keys()) == {"det_balance", "det_balance_var"}
    np.testing.assert_allclose(
        stats_zero.local["det_balance"], stats_un.local["det_balance"], rtol=1e-6
    )


def test_det_balance_single_determinant_skips_evaluation():
    """When ndets == 1, DeterminantBalance returns 0 without emitting loss/grad."""
    batched = BatchedData(_DummyData(x=jnp.array([1.0, 2.0])), ["x"])

    def evaluate_fn(params, data, *, precision=None):
        del precision
        return {
            "logpsi": params["w"] * data.x,
            "abs_logdets": jnp.array([params["w"] * data.x]),
        }

    est = DeterminantBalance(loss_weight=1e-3, evaluate_fn=evaluate_fn)
    init_state = est.init(batched.unbatched_example(), jax.random.key(0))
    stats, _ = est.evaluate_batch(
        {"w": jnp.array(1.0)}, batched, EstimatorStats(), init_state, jax.random.key(0)
    )
    assert set(stats.local.keys()) == {"det_balance"}
    assert set(stats.step_reduced.keys()) == {"det_balance", "det_balance_var"}
    np.testing.assert_allclose(stats.local["det_balance"], jnp.zeros(2))


def test_det_balance_combines_with_loss_grad_standard_and_sr():
    """LossGrad combines energy covariance grads with DeterminantBalance grad."""
    batched = BatchedData(_DummyData(x=jnp.array([1.0, 3.0])), ["x"])
    params = {"ell": jnp.array([0.0, 2.0])}
    energy = jnp.array([2.0, 4.0])

    def evaluate_fn(p, d, *, precision=None):
        del precision
        abs_logdets = p["ell"] * d.x
        return {
            "logpsi": jax.nn.logsumexp(abs_logdets),
            "abs_logdets": abs_logdets,
        }

    def f_log_psi(p, d, *, precision=None):
        return evaluate_fn(p, d, precision=precision)["logpsi"]

    det_est = DeterminantBalance(loss_weight=0.1, evaluate_fn=evaluate_fn)
    assert det_est.citations == {citations.orbformer}
    assert (
        DeterminantBalance(loss_weight=0.0, evaluate_fn=evaluate_fn).citations == set()
    )

    energy_stats = EstimatorStats(local=loss_term("total_energy", energy, weight=1.0))
    det_state = det_est.init(batched.unbatched_example(), jax.random.key(0))
    det_stats, _ = det_est.evaluate_batch(
        params, batched, energy_stats, det_state, jax.random.key(0)
    )
    combined_stats = EstimatorStats(
        local={**energy_stats.local, **det_stats.local},
        step_reduced={**energy_stats.step_reduced, **det_stats.step_reduced},
    )

    # Reference energy covariance gradient without det_balance.
    lg_energy = LossGrad(clip_method="none", mode="standard", f_log_psi=f_log_psi)
    energy_lg, _ = lg_energy.evaluate_batch(
        params, batched, energy_stats, None, jax.random.key(0)
    )
    energy_grad = energy_lg.step_reduced["grads"]["ell"]
    det_grad = det_stats.step_reduced["aux:loss_term:det_balance"].direct_grad["ell"]

    # Standard mode folds det_balance into grads; SR mode routes it to momentum_grads.
    lg_std = LossGrad(clip_method="none", mode="standard", f_log_psi=f_log_psi)
    std_out, _ = lg_std.evaluate_batch(
        params, batched, combined_stats, None, jax.random.key(0)
    )
    std_reduced = std_out.step_reduced
    assert "loss:det_balance" in std_reduced
    assert "momentum_grads" not in std_reduced
    np.testing.assert_allclose(
        std_reduced["grads"]["ell"], energy_grad + det_grad, rtol=1e-6
    )

    lg_sr = LossGrad(clip_method="none", mode="sr", f_log_psi=f_log_psi)
    sr_out, _ = lg_sr.evaluate_batch(
        params, batched, combined_stats, None, jax.random.key(0)
    )
    sr_reduced = sr_out.step_reduced
    assert "loss:det_balance" in sr_reduced
    np.testing.assert_allclose(sr_reduced["grads"]["ell"], jnp.zeros(2), atol=1e-6)
    np.testing.assert_allclose(sr_reduced["momentum_grads"]["ell"], det_grad, rtol=1e-6)


def test_det_balance_one_way_latch_under_jit():
    """One-way latch honors min_steps, tolerance, and tolerance=0.0 under jax.jit."""

    def evaluate_fn(p, d, *, precision=None):
        del precision
        abs_logdets = p["ell"] * d.x
        return {
            "logpsi": jax.nn.logsumexp(abs_logdets),
            "abs_logdets": abs_logdets,
        }

    batched = BatchedData(_DummyData(x=jnp.array([1.0, 2.0])), ["x"])
    params_eq = {"ell": jnp.array([1.0, 1.0, 1.0])}
    params_un = {"ell": jnp.array([0.0, 1.0, 4.0])}
    est = DeterminantBalance(
        loss_weight=0.05, min_steps=1, tolerance=0.2, evaluate_fn=evaluate_fn
    )
    jit_eval = jax.jit(est.evaluate_batch)
    state = est.init(batched.unbatched_example(), jax.random.key(0))

    # Step 0 (< min_steps=1): stays active even though det_balance == 0 <= tolerance.
    _, state = jit_eval(params_eq, batched, EstimatorStats(), state, jax.random.key(0))
    assert bool(state["active"])
    # Step 1 (>= min_steps=1, det_balance > tolerance): stays active with nonzero loss.
    s1, state = jit_eval(params_un, batched, EstimatorStats(), state, jax.random.key(0))
    assert bool(state["active"])
    assert float(s1.step_reduced["aux:loss_term:det_balance"].loss) > 0.0
    # Step 2 (>= min_steps=1, det_balance == 0 <= tolerance): latches off permanently.
    s2, state = jit_eval(params_eq, batched, EstimatorStats(), state, jax.random.key(0))
    assert not bool(state["active"])
    np.testing.assert_allclose(
        s2.step_reduced["aux:loss_term:det_balance"].loss, 0.0, atol=1e-7
    )
    # Step 3 (inactive branch with unbalanced params): stays off with zero loss/grad.
    s3, state = jit_eval(params_un, batched, EstimatorStats(), state, jax.random.key(0))
    assert not bool(state["active"])
    assert float(s3.step_reduced["det_balance"]) > est.tolerance
    np.testing.assert_allclose(
        s3.step_reduced["aux:loss_term:det_balance"].loss, 0.0, atol=1e-7
    )
    np.testing.assert_allclose(
        s3.step_reduced["aux:loss_term:det_balance"].direct_grad["ell"],
        jnp.zeros(3),
        atol=1e-7,
    )

    # tolerance=0.0 keeps the penalty active indefinitely even at det_balance == 0.
    est_no_release = DeterminantBalance(
        loss_weight=0.05, min_steps=0, tolerance=0.0, evaluate_fn=evaluate_fn
    )
    jit_no_release = jax.jit(est_no_release.evaluate_batch)
    st = est_no_release.init(batched.unbatched_example(), jax.random.key(0))
    _, st = jit_no_release(params_eq, batched, EstimatorStats(), st, jax.random.key(0))
    assert bool(st["active"])
    s_after, st = jit_no_release(
        params_un, batched, EstimatorStats(), st, jax.random.key(0)
    )
    assert bool(st["active"])
    assert float(s_after.step_reduced["aux:loss_term:det_balance"].loss) > 0.0


def test_det_balance_masks_nonfinite_walkers():
    """Walkers with non-finite abs_logdets yield NaN locally and are excluded."""

    def evaluate_fn(p, d, *, precision=None):
        del precision
        abs_logdets = jnp.where(d.x < 0.0, -jnp.inf, p["ell"] * d.x)
        return {
            "logpsi": jax.nn.logsumexp(abs_logdets),
            "abs_logdets": abs_logdets,
        }

    params_un = {"ell": jnp.array([0.0, 1.0, 4.0])}
    est = DeterminantBalance(
        loss_weight=0.05, min_steps=1, tolerance=0.2, evaluate_fn=evaluate_fn
    )
    jit_eval = jax.jit(est.evaluate_batch)

    batched_clean = BatchedData(_DummyData(x=jnp.array([1.0, 2.0])), ["x"])
    batched_nan = BatchedData(_DummyData(x=jnp.array([1.0, -1.0, 2.0])), ["x"])
    state_clean = est.init(batched_clean.unbatched_example(), jax.random.key(0))
    state_nan = est.init(batched_nan.unbatched_example(), jax.random.key(0))

    s_clean, _ = jit_eval(
        params_un, batched_clean, EstimatorStats(), state_clean, jax.random.key(0)
    )
    s_nan, _ = jit_eval(
        params_un, batched_nan, EstimatorStats(), state_nan, jax.random.key(0)
    )
    assert jnp.isnan(s_nan.local["det_balance"][1])
    np.testing.assert_allclose(
        s_nan.step_reduced["det_balance"],
        s_clean.step_reduced["det_balance"],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        s_nan.step_reduced["aux:loss_term:det_balance"].direct_grad["ell"],
        s_clean.step_reduced["aux:loss_term:det_balance"].direct_grad["ell"],
        rtol=1e-6,
    )


def test_det_balance_vmc_stage_with_sr_check_vma():
    """DeterminantBalance + SROptimizer momentum_grads works under check_vma=True."""
    from flax import linen as nn

    from jaqmc.app.hydrogen_atom import HydrogenAtomData, PotentialEnergy, data_init
    from jaqmc.estimator.total_energy import TotalEnergy
    from jaqmc.optimizer.sr import SROptimizer
    from jaqmc.sampler.mcmc import MCMCSampler
    from jaqmc.utils import parallel_jax
    from jaqmc.wavefunction import Wavefunction
    from jaqmc.workflow.base import init_batched_data
    from jaqmc.workflow.stage.vmc import VMCWorkStage, VMCWorkStageConfig

    class _TwoDetWavefunction(Wavefunction[HydrogenAtomData, dict[str, jnp.ndarray]]):
        @nn.compact
        def __call__(self, data: HydrogenAtomData) -> dict[str, jnp.ndarray]:
            ell = self.param("ell", lambda *_: jnp.array([0.0, 4.0], dtype=jnp.float32))
            r = jnp.linalg.norm(data.electrons)
            abs_logdets = -0.8 * r + ell
            return {
                "logpsi": jax.nn.logsumexp(abs_logdets),
                "abs_logdets": abs_logdets,
            }

    wf = _TwoDetWavefunction()

    def f_log_psi(params, data, *, precision=None):
        return wf.evaluate(params, data, precision=precision)["logpsi"]

    rng = jax.random.key(0)
    batched_data = init_batched_data(data_init, 4, rng)
    sub_rngs = jax.device_put(
        jax.random.split(rng, jax.device_count()),
        parallel_jax.make_sharding(parallel_jax.DATA_PARTITION),
    )

    def run_steps(loss_weight: float):
        builder = VMCWorkStage.builder(VMCWorkStageConfig(), wf, name="train")
        builder.configure_sample_plan(f_log_psi, {"electrons": MCMCSampler()})
        builder.configure_optimizer(
            SROptimizer(gram_dot_prec="F32", gram_solve_prec="F32"),
            f_log_psi=f_log_psi,
        )
        builder.configure_estimators(
            {
                "potential": PotentialEnergy(),
                "total": TotalEnergy(),
                "det_balance": DeterminantBalance(
                    loss_weight=loss_weight,
                    min_steps=1,
                    tolerance=10.0,
                    vmap_chunk_size=1,
                    evaluate_fn=wf.evaluate,
                ),
            }
        )
        builder.configure_writers({})
        stage = builder.build()
        state = stage.create_state(rng, batched_data=batched_data)
        compute = parallel_jax.jit_sharded(
            stage.compute_step,
            in_specs=(state.partition(), parallel_jax.DATA_PARTITION),
            out_specs=(state.partition(), parallel_jax.SHARE_PARTITION),
            check_vma=True,
        )
        state1, stats1 = compute(state, sub_rngs)
        state2, stats2 = compute(state1, sub_rngs)
        return state1, stats1, state2, stats2

    state1, stats1, state2, stats2 = run_steps(loss_weight=0.1)
    state1_zero, _, _, _ = run_steps(loss_weight=0.0)

    # Step 0 (< min_steps=1): active penalty reaches SROptimizer via momentum_grads.
    assert float(stats1["loss:det_balance"]) > 0.0
    assert bool(state1.estimator_state["det_balance"]["active"])
    assert not np.allclose(
        state1.params["params"]["ell"], state1_zero.params["params"]["ell"]
    )
    # Step 1 (>= min_steps=1, det_balance <= tolerance=10.0): latches off under VMA.
    assert not bool(state2.estimator_state["det_balance"]["active"])
    np.testing.assert_allclose(stats2["loss:det_balance"], 0.0, atol=1e-7)
