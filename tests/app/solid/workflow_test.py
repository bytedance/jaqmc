# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaqmc.app.solid.config.base import (
    LatticeParameters,
    SolidAtomConfig,
    SolidConfig,
)
from jaqmc.app.solid.data import SolidData
from jaqmc.app.solid.reference import GaussianSolidReference
from jaqmc.app.solid.wavefunction import SolidWavefunction
from jaqmc.app.solid.workflow import (
    SolidEvalWorkflow,
    SolidPretrainConfig,
    SolidTrainWorkflow,
)
from jaqmc.data import BatchedData
from jaqmc.geometry.pbc import DistanceType
from jaqmc.wavefunction.output.envelope import EnvelopeType
from jaqmc.workflow.stage.vmc import VMCWorkStageConfig
from tests.utils.reference_fixtures import make_dummy_solid_reference


def _build_eval_with_fake_reference(tmp_path, monkeypatch, restore_dir, source_dir):
    reference = SimpleNamespace(
        get_orbital_kpoints=lambda: np.asarray([[0.25, 0.0, 0.0]]),
        get_kpoint_occupancies=lambda: [(np.asarray([0.25, 0.0, 0.0]), 1, 0)],
    )
    loaded_paths = []

    def load_reference(path, _system):
        loaded_paths.append(path)
        return reference

    monkeypatch.setattr("jaqmc.app.solid.workflow.load_reference", load_reference)
    monkeypatch.setattr(
        "jaqmc.app.solid.workflow.auto_generate_reference",
        lambda **_: pytest.fail("an existing reference should be reused"),
    )
    workflow = SolidEvalWorkflow.from_config(
        {
            "workflow": {
                "save_path": str(tmp_path / "evaluation"),
                "restore_path": str(restore_dir),
                "source_path": str(source_dir),
            },
            "wf": {"hidden_dims_single": [2], "hidden_dims_double": [2]},
        }
    )
    workflow.build_runtime()
    np.testing.assert_allclose(workflow.wf.klist, [[0.25, 0.0, 0.0]])
    return loaded_paths


def test_solid_eval_restore_reference_precedes_source_reference(tmp_path, monkeypatch):
    restore_dir = tmp_path / "restore"
    source_dir = tmp_path / "source"
    restore_dir.mkdir()
    source_dir.mkdir()
    (restore_dir / "reference.npz").touch()
    (source_dir / "reference.npz").touch()

    loaded_paths = _build_eval_with_fake_reference(
        tmp_path, monkeypatch, restore_dir, source_dir
    )

    assert loaded_paths == [restore_dir / "reference.npz"]


def test_solid_eval_reuses_source_reference_when_restore_is_missing(
    tmp_path, monkeypatch
):
    restore_dir = tmp_path / "restore"
    source_dir = tmp_path / "source"
    restore_dir.mkdir()
    source_dir.mkdir()
    (source_dir / "reference.npz").touch()

    loaded_paths = _build_eval_with_fake_reference(
        tmp_path, monkeypatch, restore_dir, source_dir
    )

    assert loaded_paths == [source_dir / "reference.npz"]


def test_solid_workflow_enables_ecp_estimator_only_when_system_has_ecp():
    all_electron = SolidTrainWorkflow.from_config(
        {"system": {"module": "rock_salt", "symbol_a": "Li", "symbol_b": "H"}}
    )
    ecp = SolidTrainWorkflow.from_config(
        {
            "system": {
                "module": "rock_salt",
                "symbol_a": "Li",
                "symbol_b": "H",
                "pp": {"Li": "ccecp"},
            }
        }
    )

    assert not all_electron.estimators.is_enabled("energy.ecp")
    assert ecp.estimators.is_enabled("energy.ecp")


def test_solid_standalone_defaults_to_ones_envelope_init():
    """Standalone SolidWavefunction defaults auto_envelope_init to uniform ones."""
    key = jax.random.key(42)
    lattice = jnp.eye(3) * 8.0
    data = SolidData(
        electrons=jax.random.normal(key, (4, 3)),
        primitive_atoms=jnp.zeros((1, 3)),
        atoms=jnp.zeros((1, 3)),
        charges=jnp.array([4.0]),
    )
    wf = SolidWavefunction(
        nspins=(2, 2),
        klist=jnp.zeros((4, 3)),
        simulation_lattice=lattice,
        primitive_lattice=lattice,
        ndets=2,
        hidden_dims_single=[8],
        hidden_dims_double=[4],
    )
    params = cast(dict[str, Any], wf.init_params(data, key))
    np.testing.assert_allclose(
        params["params"]["envelope_layer"]["_env_up"]["sigma"], 1.0
    )
    assert jnp.isfinite(wf.logpsi(params, data))


@pytest.mark.parametrize(
    ("distance_type", "envelope_type", "expected_core_sigma"),
    [
        (DistanceType.tri, EnvelopeType.diagonal, 1.0),
        (DistanceType.tri, EnvelopeType.abs_isotropic, 5.65),
        (DistanceType.nu, EnvelopeType.diagonal, 5.65),
    ],
)
def test_solid_workflow_auto_envelope_skips_tri_diagonal(
    monkeypatch, distance_type, envelope_type, expected_core_sigma
):
    """Solid auto envelope keeps ones for tri + diagonal and applies otherwise."""
    key = jax.random.key(42)
    system = SolidConfig(
        atoms=[SolidAtomConfig(symbol="C", frac_coords=[0.0, 0.0, 0.0])],
        lattice=LatticeParameters(a=8.0, b=8.0, c=8.0),
    )
    fake_ref = SimpleNamespace(
        get_orbital_kpoints=lambda: jnp.zeros((sum(system.electron_spins), 3)),
        get_kpoint_occupancies=lambda: [
            (np.zeros(3), *system.electron_spins),
        ],
    )
    monkeypatch.setattr("jaqmc.app.solid.workflow._load_reference", lambda *_: fake_ref)
    workflow = SolidTrainWorkflow(
        system=system,
        wf=SolidWavefunction(
            ndets=2,
            hidden_dims_single=[8],
            hidden_dims_double=[4],
            distance_type=distance_type,
            envelope_type=envelope_type,
        ),
        pretrain=SolidPretrainConfig(run=VMCWorkStageConfig(iterations=0)),
    )
    workflow.build_runtime()
    batched = workflow.data_init(1, key)
    assert isinstance(batched, BatchedData)
    single = dataclasses.replace(batched.data, electrons=batched.data.electrons[0])
    params = cast(dict[str, Any], workflow.wf.init_params(single, key))
    sigma = params["params"]["envelope_layer"]["_env_up"]["sigma"]
    core_sigma = sigma[0, 0, 0] if sigma.ndim == 3 else sigma[0, 0, 0, 0]
    np.testing.assert_allclose(core_sigma, expected_core_sigma, rtol=1e-5)
    assert jnp.isfinite(workflow.wf.logpsi(params, single))


def test_solid_eval_workflow_uses_ones_envelope_init(monkeypatch):
    """SolidEvalWorkflow uses uniform-ones envelope initialization."""
    key = jax.random.key(42)
    system = SolidConfig(
        atoms=[SolidAtomConfig(symbol="C", frac_coords=[0.0, 0.0, 0.0])],
        lattice=LatticeParameters(a=8.0, b=8.0, c=8.0),
    )
    n_elec = sum(system.electron_spins)
    fake_ref = SimpleNamespace(
        get_orbital_kpoints=lambda: jnp.zeros((n_elec, 3)),
        get_kpoint_occupancies=lambda: [
            (np.zeros(3), *system.electron_spins),
        ],
    )
    monkeypatch.setattr("jaqmc.app.solid.workflow._load_reference", lambda *_: fake_ref)
    solid_eval = SolidEvalWorkflow(
        system=system,
        wf=SolidWavefunction(
            ndets=2,
            hidden_dims_single=[8],
            hidden_dims_double=[4],
        ),
    )
    solid_eval.build_runtime()
    batched = solid_eval.data_init(1, key)
    assert isinstance(batched, BatchedData)
    single = dataclasses.replace(batched.data, electrons=batched.data.electrons[0])
    params = cast(dict[str, Any], solid_eval.wf.init_params(single, key))
    np.testing.assert_allclose(
        params["params"]["envelope_layer"]["_env_up"]["sigma"], 1.0
    )


def test_solid_workflow_wires_gto_and_pw_pretrain_envelopes(monkeypatch):
    """Pretraining wires GTO envelopes for Gaussian refs and ones for PW refs."""
    key = jax.random.key(42)
    system = SolidConfig(
        atoms=[SolidAtomConfig(symbol="H", frac_coords=[0.0, 0.0, 0.0])],
        lattice=LatticeParameters(a=8.0, b=8.0, c=8.0),
        s_z=0.5,
    )
    pw_ref = make_dummy_solid_reference(system)
    gto_ref = GaussianSolidReference(
        symbols=pw_ref.symbols,
        atom_coords=pw_ref.atom_coords,
        lattice=pw_ref.lattice,
        kpoints=pw_ref.kpoints,
        alpha_counts=pw_ref.alpha_counts,
        beta_counts=pw_ref.beta_counts,
        alpha_coeffs=np.ones((1, 1), dtype=complex),
        beta_coeffs=np.zeros((1, 0), dtype=complex),
        basis={"H": [[0, [10.0, 1.0]]]},
    )

    for ref, expect_gto in [(gto_ref, True), (pw_ref, False)]:
        monkeypatch.setattr(
            "jaqmc.app.solid.workflow._load_reference", lambda *_, r=ref: r
        )
        workflow = SolidTrainWorkflow(
            system=system,
            wf=SolidWavefunction(
                ndets=2,
                hidden_dims_single=[8],
                hidden_dims_double=[4],
            ),
            pretrain=SolidPretrainConfig(run=VMCWorkStageConfig(iterations=1)),
        )
        workflow.build_runtime()
        batched = workflow.data_init(1, key)
        assert isinstance(batched, BatchedData)
        single = dataclasses.replace(batched.data, electrons=batched.data.electrons[0])
        params = cast(dict[str, Any], workflow.wf.init_params(single, key))
        sigma = params["params"]["envelope_layer"]["_env"]["sigma"]
        if expect_gto:
            assert float(sigma[0, 0, 0]) > 5.0
        else:
            np.testing.assert_allclose(sigma, 1.0)
