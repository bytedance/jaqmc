# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Tests for molecule workflow runtime wiring."""

from typing import Any, cast

import jax
import numpy as np

from jaqmc.app.molecule.config.base import AtomConfig, MoleculeConfig
from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc.app.molecule.workflow import (
    MoleculeEvalWorkflow,
    MoleculePretrainConfig,
    MoleculeTrainWorkflow,
)
from jaqmc.data import BatchedData
from jaqmc.workflow.stage.vmc import VMCWorkStageConfig
from tests.utils.reference_fixtures import write_molecule_pyscf_reference

TEST_KEY = jax.random.key(42)
TINY_FERMINET_KWARGS: dict[str, Any] = {
    "ndets": 2,
    "hidden_dims_single": [8],
    "hidden_dims_double": [4],
}


def test_molecule_workflow_wires_atomic_shell_envelope_without_pretrain():
    """No-pretrain workflow applies atomic-shell envelope init automatically."""
    workflow = MoleculeTrainWorkflow(
        system=MoleculeConfig(atoms=[AtomConfig(symbol="C", coords=[0.0, 0.0, 0.0])]),
        wf=FermiNetWavefunction(**TINY_FERMINET_KWARGS),
        pretrain=MoleculePretrainConfig(run=VMCWorkStageConfig(iterations=0)),
    )
    workflow.build_runtime()
    batched = workflow.data_init(1, TEST_KEY)
    assert isinstance(batched, BatchedData)
    params = cast(
        dict[str, Any], workflow.wf.init_params(batched.unbatched_example(), TEST_KEY)
    )
    sigma = params["params"]["envelope_layer"]["_env_up"]["sigma"]
    np.testing.assert_allclose(sigma[0, 0, 0], 5.65, rtol=1e-5)


def test_molecule_workflow_wires_gto_envelope_with_pretrain(tmp_path):
    """Pretraining workflow wires GTO-derived envelopes from the HF reference."""
    reference = tmp_path / "reference.npz"
    write_molecule_pyscf_reference(reference, atom="C 0 0 0", spin=0, method="RHF")
    workflow = MoleculeTrainWorkflow(
        system=MoleculeConfig(atoms=[AtomConfig(symbol="C", coords=[0.0, 0.0, 0.0])]),
        wf=FermiNetWavefunction(**TINY_FERMINET_KWARGS),
        reference=str(reference),
        pretrain=MoleculePretrainConfig(run=VMCWorkStageConfig(iterations=1)),
    )
    workflow.build_runtime()
    batched = workflow.data_init(1, TEST_KEY)
    assert isinstance(batched, BatchedData)
    params = cast(
        dict[str, Any], workflow.wf.init_params(batched.unbatched_example(), TEST_KEY)
    )
    sigma = params["params"]["envelope_layer"]["_env_up"]["sigma"]
    # C 1s core MO gets a steep GTO-derived decay rate (~5.7), while cross-spin
    # columns remain uniform ones.
    assert 5.0 < float(sigma[0, 0, 0]) < 6.5
    np.testing.assert_allclose(sigma[3:], 1.0)


def test_molecule_eval_workflow_uses_ones_envelope_init():
    """MoleculeEvalWorkflow uses uniform-ones envelope initialization."""
    mol_eval = MoleculeEvalWorkflow(
        system=MoleculeConfig(atoms=[AtomConfig(symbol="C", coords=[0.0, 0.0, 0.0])]),
        wf=FermiNetWavefunction(**TINY_FERMINET_KWARGS),
    )
    mol_eval.build_runtime()
    batched = mol_eval.data_init(1, TEST_KEY)
    assert isinstance(batched, BatchedData)
    params = cast(
        dict[str, Any], mol_eval.wf.init_params(batched.unbatched_example(), TEST_KEY)
    )
    np.testing.assert_allclose(
        params["params"]["envelope_layer"]["_env_up"]["sigma"], 1.0
    )
