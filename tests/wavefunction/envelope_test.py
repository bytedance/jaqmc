# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Envelope Flax output layer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn

from jaqmc.laplacian import Local1Jacobian, forward_laplacian, make_laplacian_input
from jaqmc.utils import parallel_jax
from jaqmc.wavefunction.output.envelope import (
    Envelope,
    EnvelopeChannel,
    EnvelopeInit,
    EnvelopeType,
)

TEST_KEY = jax.random.key(42)


def make_test_inputs(n_elec: int, n_atoms: int, key: jax.Array = TEST_KEY):
    k1, k2 = jax.random.split(key)
    electrons = jax.random.normal(k1, (n_elec, 3))
    atoms = jax.random.normal(k2, (n_atoms, 3))
    ae_vectors = electrons[:, None, :] - atoms[None, :, :]
    r_ae = jnp.linalg.norm(ae_vectors, axis=-1)
    return ae_vectors, r_ae


def _direct_sum_channel(
    envelope_type: EnvelopeType,
    ae_vectors: jax.Array,
    r_ae: jax.Array,
    channel_params: dict[str, jax.Array],
) -> jax.Array:
    pi, sigma = channel_params["pi"], channel_params["sigma"]
    if envelope_type == EnvelopeType.diagonal:
        scaled = sigma * ae_vectors[:, None, :, :, None]
        r_scaled = jnp.sqrt(jnp.sum(scaled**2, axis=3))
        env = jnp.sum(pi * jnp.exp(-r_scaled), axis=2)
    else:
        r_exp = r_ae[:, None, :, None]
        exponent = (
            -jnp.abs(sigma * r_exp)
            if envelope_type == EnvelopeType.abs_isotropic
            else sigma * -r_exp
        )
        env = jnp.sum(pi * jnp.exp(exponent), axis=2)
    return jnp.transpose(env, (2, 0, 1))


def _direct_sum_envelope(
    envelope_type: EnvelopeType,
    params,
    ae_vectors: jax.Array,
    r_ae: jax.Array,
    nspins: tuple[int, int],
    *,
    orbitals_spin_split: bool,
) -> jax.Array:
    p = params["params"]
    if orbitals_spin_split:
        n_up = nspins[0]
        ref_up = _direct_sum_channel(
            envelope_type, ae_vectors[:n_up], r_ae[:n_up], p["_env_up"]
        )
        ref_dn = _direct_sum_channel(
            envelope_type, ae_vectors[n_up:], r_ae[n_up:], p["_env_down"]
        )
        return jnp.concatenate([ref_up, ref_dn], axis=1)
    return _direct_sum_channel(envelope_type, ae_vectors, r_ae, p["_env"])


def _random_envelope_init(
    _nspins: tuple[int, int], _ch: EnvelopeChannel
) -> EnvelopeInit:
    return EnvelopeInit(
        pi=nn.initializers.normal(stddev=1.0),
        sigma=nn.initializers.normal(stddev=1.0),
    )


class TestEnvelope:
    """Tests for Envelope Flax module."""

    @pytest.mark.parametrize("orbitals_spin_split", [False, True])
    @pytest.mark.parametrize(
        "envelope_type",
        [
            EnvelopeType.isotropic,
            EnvelopeType.abs_isotropic,
            EnvelopeType.diagonal,
        ],
    )
    def test_output_shape(self, envelope_type, orbitals_spin_split):
        nspins = (2, 1)
        ndets = 4
        n_atoms = 2
        n_elec = sum(nspins)

        module = Envelope(
            envelope_type=envelope_type,
            ndets=ndets,
            nspins=nspins,
            orbitals_spin_split=orbitals_spin_split,
        )
        ae_vectors, r_ae = make_test_inputs(n_elec, n_atoms)

        params = module.init(TEST_KEY, ae_vectors, r_ae)
        output: jax.Array = module.apply(params, ae_vectors, r_ae)  # type: ignore[assignment]

        assert output.shape == (ndets, n_elec, n_elec)
        assert jnp.all(jnp.isfinite(output))

    @pytest.mark.parametrize("orbitals_spin_split", [False, True])
    def test_null_envelope_returns_ones(self, orbitals_spin_split):
        nspins = (2, 1)
        ndets = 4
        n_atoms = 2
        n_elec = sum(nspins)

        module = Envelope(
            envelope_type=EnvelopeType.null,
            ndets=ndets,
            nspins=nspins,
            orbitals_spin_split=orbitals_spin_split,
        )
        ae_vectors, r_ae = make_test_inputs(n_elec, n_atoms)

        params = module.init(TEST_KEY, ae_vectors, r_ae)
        output: jax.Array = module.apply(params, ae_vectors, r_ae)  # type: ignore[assignment]

        assert output.shape == (ndets, n_elec, n_elec)
        assert jnp.allclose(output, 1.0)

    @pytest.mark.parametrize(
        "envelope_type",
        [
            EnvelopeType.isotropic,
            EnvelopeType.abs_isotropic,
            EnvelopeType.diagonal,
        ],
    )
    def test_envelope_varies_with_position(self, envelope_type):
        """Non-null envelopes produce different values for different positions."""
        nspins = (2, 1)
        ndets = 4
        n_atoms = 2
        n_elec = sum(nspins)

        module = Envelope(
            envelope_type=envelope_type,
            ndets=ndets,
            nspins=nspins,
            orbitals_spin_split=False,
        )
        ae_vectors_a, r_ae_a = make_test_inputs(n_elec, n_atoms, jax.random.key(0))
        ae_vectors_b, r_ae_b = make_test_inputs(n_elec, n_atoms, jax.random.key(99))

        params = module.init(TEST_KEY, ae_vectors_a, r_ae_a)
        out_a: jax.Array = module.apply(params, ae_vectors_a, r_ae_a)  # type: ignore[assignment]
        out_b: jax.Array = module.apply(params, ae_vectors_b, r_ae_b)  # type: ignore[assignment]

        # Different positions must produce different envelope values
        assert not jnp.allclose(out_a, out_b)

    @pytest.mark.parametrize(
        "envelope_type",
        [
            EnvelopeType.isotropic,
            EnvelopeType.abs_isotropic,
            EnvelopeType.diagonal,
        ],
    )
    def test_custom_envelope_init(self, envelope_type):
        """Envelope applies custom EnvelopeInit initializers under jax.jit."""
        nspins = (2, 1)
        ndets = 2
        ae_vectors, r_ae = make_test_inputs(sum(nspins), 2)

        def env_init(nspins: tuple[int, int], channel: EnvelopeChannel) -> EnvelopeInit:
            del nspins, channel
            return EnvelopeInit(
                pi=nn.initializers.constant(2.5),
                sigma=nn.initializers.constant(3.5),
            )

        module = Envelope(
            envelope_type=envelope_type,
            ndets=ndets,
            nspins=nspins,
            orbitals_spin_split=False,
            envelope_init=env_init,
        )
        params = jax.jit(module.init)(TEST_KEY, ae_vectors, r_ae)
        env_params = params["params"]["_env"]
        np.testing.assert_allclose(env_params["pi"], 2.5)
        np.testing.assert_allclose(env_params["sigma"], 3.5)

    def test_per_spin_envelope_init(self):
        """Envelope invokes EnvelopeInitFn lazily with the active channel on init."""
        calls: list[tuple[tuple[int, int], EnvelopeChannel]] = []
        by_channel = {
            "up": EnvelopeInit(
                pi=nn.initializers.constant(2.0),
                sigma=nn.initializers.constant(3.0),
            ),
            "down": EnvelopeInit(
                pi=nn.initializers.constant(4.0),
                sigma=nn.initializers.constant(5.0),
            ),
            "shared": EnvelopeInit(
                pi=nn.initializers.constant(7.0),
                sigma=nn.initializers.constant(8.0),
            ),
        }

        def env_init(nspins: tuple[int, int], channel: EnvelopeChannel) -> EnvelopeInit:
            calls.append((nspins, channel))
            return by_channel[channel]

        ae_vectors, r_ae = make_test_inputs(4, 2)

        split_mod = Envelope(
            envelope_type=EnvelopeType.abs_isotropic,
            ndets=2,
            nspins=(2, 2),
            orbitals_spin_split=True,
            envelope_init=env_init,
        )
        split_params = split_mod.init(TEST_KEY, ae_vectors, r_ae)
        assert calls == [((2, 2), "up"), ((2, 2), "down")]
        np.testing.assert_allclose(split_params["params"]["_env_up"]["pi"], 2.0)
        np.testing.assert_allclose(split_params["params"]["_env_up"]["sigma"], 3.0)
        np.testing.assert_allclose(split_params["params"]["_env_down"]["pi"], 4.0)
        np.testing.assert_allclose(split_params["params"]["_env_down"]["sigma"], 5.0)
        # apply() must not re-invoke the initializer callback.
        split_mod.apply(split_params, ae_vectors, r_ae)
        assert calls == [((2, 2), "up"), ((2, 2), "down")]

        calls.clear()
        shared_mod = Envelope(
            envelope_type=EnvelopeType.abs_isotropic,
            ndets=2,
            nspins=(2, 2),
            orbitals_spin_split=False,
            envelope_init=env_init,
        )
        shared_params = shared_mod.init(TEST_KEY, ae_vectors, r_ae)
        assert calls == [((2, 2), "shared")]
        np.testing.assert_allclose(shared_params["params"]["_env"]["pi"], 7.0)
        np.testing.assert_allclose(shared_params["params"]["_env"]["sigma"], 8.0)

        calls.clear()
        null_mod = Envelope(
            envelope_type=EnvelopeType.null,
            ndets=2,
            nspins=(2, 2),
            orbitals_spin_split=True,
            envelope_init=env_init,
        )
        null_mod.init(TEST_KEY, ae_vectors, r_ae)
        assert calls == []

    def test_isotropic_scan_matches_direct_sum(self):
        """Isotropic scan preserves signed sigma and handles n_atoms < unroll."""
        nspins = (2, 1)
        ndets = 2
        k1, k2 = jax.random.split(jax.random.key(101))
        ae_vectors, r_ae = make_test_inputs(sum(nspins), n_atoms=1, key=k1)

        module = Envelope(
            envelope_type=EnvelopeType.isotropic,
            ndets=ndets,
            nspins=nspins,
            orbitals_spin_split=True,
            envelope_init=_random_envelope_init,
        )
        params = module.init(k2, ae_vectors, r_ae)
        out: jax.Array = jax.jit(module.apply)(params, ae_vectors, r_ae)
        expected = _direct_sum_envelope(
            EnvelopeType.isotropic,
            params,
            ae_vectors,
            r_ae,
            nspins,
            orbitals_spin_split=True,
        )
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize(
        ("envelope_type", "orbitals_spin_split", "pbc_6d"),
        [
            (EnvelopeType.abs_isotropic, True, False),
            (EnvelopeType.diagonal, False, True),
        ],
    )
    def test_scan_grad_and_forward_laplacian(
        self, envelope_type, orbitals_spin_split, pbc_6d
    ):
        """Forward, parameter/electron grads, and sparse forward_laplacian match ref."""
        nspins = (2, 1)
        ndets = 2
        n_atoms = 5
        n_elec = sum(nspins)
        k1, k2, k3 = jax.random.split(jax.random.key(109), 3)
        atoms = jax.random.normal(k3, (n_atoms, 3))
        electrons = jax.random.normal(k1, (n_elec, 3))

        def features(e: jax.Array) -> tuple[jax.Array, jax.Array]:
            disp = e[:, None, :] - atoms[None, :, :]
            if pbc_6d:
                ae = jnp.concatenate([jnp.sin(disp), jnp.cos(disp)], axis=-1)
            else:
                ae = disp
            r = jnp.sqrt(jnp.sum(ae**2, axis=-1) + 1e-6)
            return ae, r

        ae_vectors, r_ae = features(electrons)
        module = Envelope(
            envelope_type=envelope_type,
            ndets=ndets,
            nspins=nspins,
            orbitals_spin_split=orbitals_spin_split,
            envelope_init=_random_envelope_init,
        )
        params = module.init(k2, ae_vectors, r_ae)

        def scan_loss(p):
            val: jax.Array = module.apply(p, ae_vectors, r_ae)  # type: ignore[assignment]
            return jnp.sum(val**2)

        def ref_loss(p):
            val = _direct_sum_envelope(
                envelope_type,
                p,
                ae_vectors,
                r_ae,
                nspins,
                orbitals_spin_split=orbitals_spin_split,
            )
            return jnp.sum(val**2)

        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5),
            jax.grad(scan_loss)(params),
            jax.grad(ref_loss)(params),
        )

        def scan_elec_loss(e: jax.Array) -> jax.Array:
            val: jax.Array = module.apply(params, *features(e))  # type: ignore[assignment]
            return jnp.sum(val**2)

        def ref_elec_loss(e: jax.Array) -> jax.Array:
            val = _direct_sum_envelope(
                envelope_type,
                params,
                *features(e),
                nspins,
                orbitals_spin_split=orbitals_spin_split,
            )
            return jnp.sum(val**2)

        np.testing.assert_allclose(
            jax.grad(scan_elec_loss)(electrons),
            jax.grad(ref_elec_loss)(electrons),
            rtol=1e-5,
            atol=1e-5,
        )

        lap_in = make_laplacian_input(electrons, sparse_axis=0)
        lap_out = forward_laplacian(lambda e: module.apply(params, *features(e)))(
            lap_in
        )
        lap_ref = forward_laplacian(
            lambda e: _direct_sum_envelope(
                envelope_type,
                params,
                *features(e),
                nspins,
                orbitals_spin_split=orbitals_spin_split,
            )
        )(lap_in)
        assert isinstance(lap_out.jacobian, Local1Jacobian)
        np.testing.assert_allclose(lap_out.x, lap_ref.x, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            lap_out.dense_jacobian, lap_ref.dense_jacobian, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            lap_out.laplacian, lap_ref.laplacian, rtol=1e-4, atol=1e-4
        )

    def test_scan_in_shard_map(self):
        """Scan envelope works under shard_map for forward, grad, and laplacian."""
        nspins = (2, 2)
        ndets = 2
        n_atoms = 5
        n_elec = sum(nspins)
        k1, k2, k3 = jax.random.split(jax.random.key(21), 3)
        atoms = jax.random.normal(k3, (n_atoms, 3))
        electrons = jax.random.normal(k1, (jax.device_count() * 2, n_elec, 3))
        sharded_e = jax.device_put(
            electrons, parallel_jax.make_sharding(parallel_jax.DATA_PARTITION)
        )

        def displacements(e: jax.Array) -> tuple[jax.Array, jax.Array]:
            ae = e[:, None, :] - atoms[None, :, :]
            r = jnp.sqrt(jnp.sum(ae**2, axis=-1) + 1e-6)
            return ae, r

        module = Envelope(
            envelope_type=EnvelopeType.abs_isotropic,
            ndets=ndets,
            nspins=nspins,
            orbitals_spin_split=True,
            envelope_init=_random_envelope_init,
        )
        params = module.init(k2, *displacements(electrons[0]))

        def sharded_step(p, e_batch):
            def eval_one(pp, e):
                return module.apply(pp, *displacements(e))

            fwd = jax.vmap(eval_one, in_axes=(None, 0))(p, e_batch)
            grad = parallel_jax.pmean(
                jax.grad(
                    lambda pp: jnp.sum(
                        jax.vmap(eval_one, in_axes=(None, 0))(pp, e_batch) ** 2
                    )
                )(parallel_jax.pvary(p))
            )
            lap = jax.vmap(
                lambda e: (
                    forward_laplacian(lambda pos: eval_one(p, pos))(
                        make_laplacian_input(e, sparse_axis=0)
                    ).laplacian
                )
            )(e_batch)
            return fwd, grad, lap

        run = parallel_jax.jit_sharded(
            sharded_step,
            in_specs=(parallel_jax.SHARE_PARTITION, parallel_jax.DATA_PARTITION),
            out_specs=(
                parallel_jax.DATA_PARTITION,
                parallel_jax.SHARE_PARTITION,
                parallel_jax.DATA_PARTITION,
            ),
            check_vma=True,
        )
        fwd, grad, lap = run(params, sharded_e)
        assert fwd.shape == (electrons.shape[0], ndets, n_elec, n_elec)
        assert lap.shape == fwd.shape
        assert jnp.all(jnp.isfinite(fwd))
        assert jnp.all(jnp.isfinite(lap))
        for leaf in jax.tree.leaves(grad):
            assert jnp.all(jnp.isfinite(leaf))
