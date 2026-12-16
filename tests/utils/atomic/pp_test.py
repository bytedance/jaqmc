# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from pyscf import gto

from jaqmc.app.molecule.config import AtomConfig, MoleculeConfig
from jaqmc.app.molecule.config.diatomic import DiatomicBuilder
from jaqmc.utils.atomic import PP_PH, Atom, core_electrons_by_pp
from jaqmc.utils.atomic.pyscf import resolve_pyscf_basis, translate_pp_to_pyscf


def test_core_electrons_by_pp_routes_all_electron_ecp_and_ph():
    assert core_electrons_by_pp("H", None) == 0
    assert core_electrons_by_pp("Li", "ccecp") == 2
    assert core_electrons_by_pp("Fe", PP_PH) == 10


def test_core_electrons_by_pp_rejects_unsupported_ph_symbol():
    with pytest.raises(ValueError, match="PH is not available for element O"):
        core_electrons_by_pp("O", PP_PH)


def test_core_electrons_by_pp_rejects_unknown_ecp_name():
    with pytest.raises(
        ValueError, match="ECP 'definitely-not-an-ecp' is not supported for element Li"
    ):
        core_electrons_by_pp("Li", "definitely-not-an-ecp")


def test_atomic_system_config_mixes_ph_ecp_and_all_electron():
    """Protect integrated PH/ECP/all-electron routing and SCF surrogate ECP."""
    cfg = MoleculeConfig(
        atoms=[
            AtomConfig(symbol="Fe", coords=[0.0, 0.0, 0.0]),
            AtomConfig(symbol="Li", coords=[1.0, 0.0, 0.0]),
            AtomConfig(symbol="H", coords=[2.0, 0.0, 0.0]),
        ],
        pp={"Fe": "ph", "Li": "ccecp"},
        s_z=0,
    )

    assert [atom.charge for atom in cfg.atoms] == [16, 1, 1]
    assert cfg.ph_elements == {"Fe"}
    assert sorted(cfg.ecp_coefficients) == ["Li"]


def test_atomic_system_config_rejects_unsupported_ph_symbol():
    with pytest.raises(ValueError, match="PH is not available for element O"):
        MoleculeConfig(
            atoms=[AtomConfig(symbol="O", coords=[0.0, 0.0, 0.0])],
            pp={"O": "ph"},
        )


def test_atomic_system_config_rejects_unused_pp_mapping_entries():
    with pytest.raises(ValueError, match="not used"):
        MoleculeConfig(
            atoms=[AtomConfig(symbol="Fe", coords=[0.0, 0.0, 0.0])],
            pp={"Fe": "ph", "Q": "ph"},
            s_z=2,
        )


def test_atomic_system_config_rejects_string_ph_with_unsupported_atom():
    with pytest.raises(ValueError, match="PH is not available for element H"):
        MoleculeConfig(
            atoms=[
                AtomConfig(symbol="Fe", coords=[0.0, 0.0, 0.0]),
                AtomConfig(symbol="H", coords=[1.0, 0.0, 0.0]),
            ],
            pp="ph",
            s_z=8.5,
        )


def test_atomic_system_config_supports_ph_only_without_runtime_ecp():
    cfg = MoleculeConfig(
        atoms=[
            AtomConfig(symbol="Fe", coords=[0.0, 0.0, 0.0]),
            AtomConfig(symbol="S", coords=[1.0, 0.0, 0.0]),
        ],
        pp={"Fe": "ph", "S": "ph"},
        s_z=0,
    )

    assert cfg.ph_elements == {"Fe", "S"}
    assert cfg.ecp_coefficients == {}


def test_diatomic_config_supports_ph_treatment():
    """Guard PH valence charge propagation in mixed molecule config factories."""
    cfg = DiatomicBuilder(formula="FeH", pp={"Fe": "ph"}, s_z=0.5)()

    assert cfg.pp == {"Fe": "ph"}
    assert cfg.atoms[0].charge == 16
    assert cfg.atoms[1].charge == 1
    assert sum(cfg.electron_spins) == 17


@pytest.mark.parametrize(
    ("symbol", "core", "spin"),
    [
        ("Mo", 28, 6),
        ("Bi", 78, 3),
        ("Ce", 46, 2),
    ],
)
def test_heavy_element_ccecp_and_default_spin(symbol, core, spin):
    """Heavy ccECP atoms resolve core counts, default spins, and PySCF bases."""
    atom = Atom(symbol, [0.0, 0.0, 0.0], pp="ccecp")
    assert atom.core_electrons == core
    assert atom.spin_config == ((atom.charge + spin) // 2, (atom.charge - spin) // 2)
    basis = resolve_pyscf_basis([atom], None)
    assert basis == {symbol: "ccecpccpvdz"}
    mol = gto.M(
        atom=[[symbol, atom.coords]],
        basis=basis,
        ecp=translate_pp_to_pyscf([atom], {}).ecp,
        spin=spin,
        verbose=0,
    )
    assert mol.nelec == atom.spin_config
    assert np.isfinite(mol.intor("ECPscalar")).all()


def test_heavy_ccecp_and_ph_mixture():
    """Heavy ccECP elements compose cleanly with PH treatments."""
    cfg = MoleculeConfig(
        atoms=[
            AtomConfig(symbol=s, coords=[0.0, 0.0, float(i)])
            for i, s in enumerate(("Mo", "Fe", "S"))
        ],
        pp={"Mo": "ccecp", "Fe": "ph", "S": "ph"},
        s_z=0,
    )
    assert [atom.charge for atom in cfg.atoms] == [14, 16, 6]
    assert cfg.electron_spins == (18, 18)
    assert cfg.ph_elements == {"Fe", "S"}
    assert sorted(cfg.ecp_coefficients) == ["Mo"]
    assert translate_pp_to_pyscf(cfg.atoms, {}).ecp == {
        "Mo": "ccecp",
        "Fe": "ccecp",
        "S": "ccecp",
    }
    assert resolve_pyscf_basis(cfg.atoms, {}) == {
        "Mo": "ccecpccpvdz",
        "Fe": "ccecpccpvdz",
        "S": "ccecpccpvdz",
    }
