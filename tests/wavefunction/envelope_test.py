# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Envelope Flax output layer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn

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
